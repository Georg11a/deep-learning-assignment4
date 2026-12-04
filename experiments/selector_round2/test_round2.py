import copy,tempfile,unittest
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from speechlab.common import seed_all,write_json,read_json,signature,digest
from speechlab.models import SpeechModel
from experiments.hard_readout_round1.model import hard_forward
from experiments.hard_readout_round1.data import Frames,audit_data,collate
from experiments.hard_readout_round1 import engine as old
from experiments.selector_round2.model import forward,noise_at,candidates
from experiments.selector_round2.engine import run_one,load_parent
HERE=Path(__file__).resolve().parent


class RoundTwoContracts(unittest.TestCase):
    def setUp(self):seed_all(23)

    def test_extension_noise_one_matches_original_sampler(self):
        m=SpeechModel(16,'recurrent',4,0);h=torch.randn(3,13,16);mask=torch.ones(3,13,dtype=torch.bool);mask[1,9:]=False
        seed_all(81);a=hard_forward(m,h,mask,stochastic=True,tau=.5)
        seed_all(81);b=forward(m,h,mask,'L_MORE',training=True,noise_scale=1.,tau=.5)
        self.assertTrue(torch.equal(a['actions'],b['actions']));torch.testing.assert_close(a['logits'],b['logits'],atol=0,rtol=0)

    def test_zero_noise_forward_matches_greedy_and_has_selector_gradients(self):
        for variant in ['L_ALIGN','L_COVER']:
            m=SpeechModel(16,'recurrent',4,0);h=torch.randn(3,13,16);mask=torch.ones(3,13,dtype=torch.bool)
            a=forward(m,h,mask,variant,training=True,noise_scale=0.)
            b=forward(m,h,mask,variant)
            self.assertTrue(torch.equal(a['actions'],b['actions']));torch.testing.assert_close(a['logits'],b['logits'],atol=1e-6,rtol=1e-5)
            torch.nn.functional.cross_entropy(a['logits'],torch.tensor([0,1,2])).backward()
            self.assertGreater(m.queries.grad.abs().sum().item(),0.)

    def test_coverage_masks_lengths_padding_and_schedule(self):
        m=SpeechModel(16,'recurrent',4,0).eval();h=torch.randn(3,15,16);mask=torch.arange(15)[None]<torch.tensor([4,7,15])[:,None]
        for noise in [0.,.4,1.]:
            a=forward(m,h,mask,'L_COVER',training=True,noise_scale=noise)
            for step in range(4):self.assertTrue(candidates(mask,step,4,True).gather(1,a['actions'][:,step,None]).all())
            self.assertTrue(all(len(set(row))==4 for row in a['actions'].tolist()))
        a=forward(m,h,mask,'L_COVER');b=forward(m,torch.cat([h,torch.randn(3,9,16)*100],1),torch.cat([mask,torch.zeros(3,9,dtype=torch.bool)],1),'L_COVER')
        torch.testing.assert_close(a['logits'],b['logits']);self.assertTrue(torch.equal(a['actions'],b['actions']))
        self.assertEqual([noise_at('L_ALIGN',i,10) for i in [0,9,19]],[1.,0.,0.]);self.assertEqual(noise_at('L_MORE',19,10),1.)

    def test_optimizer_continuation_resume_and_source_preservation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);cache=root/'cache';(cache/'frames').mkdir(parents=True);rng=np.random.default_rng(9)
            np.savez(cache/'pca.npz',mean=np.zeros(16),components=np.eye(16));pca=dict(dim=16,fit_split='train',sha256=digest(cache/'pca.npz'));rows=[]
            for split,actor in [('train','A'),('val','B')]:
                for i in range(12):
                    name=f'{actor}_{i}';rows.append(dict(name=name,actor=actor,split=split,y=i%6,audio_sha256='fixture'));np.savez(cache/'frames'/f'{name}.npz',h=rng.standard_normal((9+i%5,16)).astype(np.float16))
            manifest=dict(config={'fixture':True},rows=rows);write_json(cache/'manifest.json',manifest);write_json(cache/'pca_info.json',pca)
            identity=signature(dict(config=manifest['config'],pca=pca,rows=[(r['name'],r['audio_sha256']) for r in rows]))
            m=SpeechModel(16,'recurrent',4,0);teacher=root/'teacher.pt';torch.save(dict(state=m.state_dict(),model=dict(dim=16,kind='recurrent',k=4,dropout=0),config={'seed':23},cache_identity=identity),teacher)
            tr=Frames(cache,'train',True);va=Frames(cache,'val',True);audit=audit_data(tr,va)
            c1=read_json(HERE.parent/'hard_readout_round1/config.json');c1.update(epochs=2,batch_size=6);parent=root/'L_CE_s23'
            old.run_one(tr,va,audit,teacher,parent,'L_CE',23,c1,torch.device('cpu'),True)
            parent_sha=digest(parent/'last.pt');meta,state=load_parent(parent,True)
            c2=read_json(HERE/'config.json');c2.update(additional_epochs=2,anneal_epochs=2,batch_size=6)
            args=(tr,va,audit,parent)
            self.assertTrue(run_one(*args,root/'continuous','L_ALIGN',23,c2,torch.device('cpu'),True))
            self.assertFalse(run_one(*args,root/'resumed','L_ALIGN',23,c2,torch.device('cpu'),True,1))
            self.assertTrue(run_one(*args,root/'resumed','L_ALIGN',23,c2,torch.device('cpu'),True))
            a=torch.load(root/'continuous/last.pt',weights_only=False);b=torch.load(root/'resumed/last.pt',weights_only=False)
            for name in a['student_state']:self.assertTrue(torch.equal(a['student_state'][name],b['student_state'][name]),name)
            self.assertEqual(a['history'],b['history']);self.assertEqual(digest(parent/'last.pt'),parent_sha)
            key=next(iter(state['optimizer']['state']))
            self.assertEqual(a['optimizer']['state'][key]['step'].item(),state['optimizer']['state'][key]['step'].item()+4)
            changed=copy.deepcopy(c2);changed['tau']=.9
            with self.assertRaisesRegex(ValueError,'changed'):run_one(*args,root/'resumed','L_ALIGN',23,changed,torch.device('cpu'),True)

if __name__=='__main__':unittest.main()
