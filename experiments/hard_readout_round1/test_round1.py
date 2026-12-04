"""Meaningful contracts: discrete-forward gradients, masks, and exact epoch resume."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from speechlab.common import read_json, write_json, digest, signature, seed_all
from speechlab.models import SpeechModel
from experiments.hard_readout_round1.model import hard_forward, uniform_actions, supervised_loss
from experiments.hard_readout_round1.data import Frames, audit_data
from experiments.hard_readout_round1.engine import run_one

HERE=Path(__file__).resolve().parent


class Contracts(unittest.TestCase):
    def setUp(self): seed_all(23)

    def test_hard_forward_matches_native_rollout_and_ignores_padding(self):
        m=SpeechModel(16,'recurrent',4,0).eval();h=torch.randn(2,13,16);mask=torch.ones(2,13,dtype=torch.bool);mask[1,9:]=False
        ours=hard_forward(m,h,mask);native=m.rollout(h,mask,greedy=True)
        self.assertTrue(torch.equal(ours['actions'],native['actions']))
        torch.testing.assert_close(ours['logits'],native['logits'])
        for mode in ['uniform','learned']:
            one=hard_forward(m,h,mask,mode)
            two=hard_forward(m,torch.cat([h,torch.randn(2,6,16)*100],1),torch.cat([mask,torch.zeros(2,6,dtype=torch.bool)],1),mode)
            torch.testing.assert_close(one['logits'],two['logits']);self.assertTrue(torch.equal(one['actions'],two['actions']))
            self.assertTrue(mask.gather(1,one['actions']).all())

    def test_st_forward_is_discrete_but_selector_gets_ce_kd_gradients(self):
        m=SpeechModel(16,'recurrent',4,0).train();teacher=copy.deepcopy(m).eval()
        for p in teacher.parameters():p.requires_grad_(False)
        h=torch.randn(3,11,16);mask=torch.ones(3,11,dtype=torch.bool);y=torch.tensor([0,1,2])
        out=hard_forward(m,h,mask,stochastic=True,tau=.8)
        replay=m.rollout(h,mask,actions=out['actions'],greedy=True)
        torch.testing.assert_close(out['logits'],replay['logits'],atol=1e-6,rtol=1e-5)
        targets=teacher(h,mask)['logits'];loss,_,_=supervised_loss(out['logits'],y,targets,2,1)
        loss.backward();self.assertGreater(float(m.queries.grad.abs().sum()),0.)
        self.assertTrue(all(p.grad is None for p in teacher.parameters()))

    def test_uniform_is_temporal_not_energy_based(self):
        mask=torch.tensor([[True]*8+[False]*4,[True]*12]);a=uniform_actions(mask,4)
        self.assertEqual(a.tolist(),[[1,3,5,7],[1,4,7,10]])

    def test_epoch_resume_is_identical_and_changed_protocol_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);cache=root/'cache';(cache/'frames').mkdir(parents=True)
            np.savez(cache/'pca.npz',mean=np.zeros(16),components=np.eye(16))
            pca=dict(dim=16,fit_split='train',sha256=digest(cache/'pca.npz'));rows=[]
            rng=np.random.default_rng(4)
            for split,actor in [('train','A'),('val','B')]:
                for i in range(12):
                    name=f'{actor}_{i}';rows.append(dict(name=name,actor=actor,split=split,y=i%6,audio_sha256='fixture'))
                    np.savez(cache/'frames'/f'{name}.npz',h=rng.standard_normal((9+i%5,16)).astype(np.float16))
            manifest=dict(config={'fixture':True},rows=rows);write_json(cache/'manifest.json',manifest);write_json(cache/'pca_info.json',pca)
            identity=signature(dict(config=manifest['config'],pca=pca,rows=[(r['name'],r['audio_sha256']) for r in rows]))
            m=SpeechModel(16,'recurrent',4,0);parent=root/'parent.pt'
            torch.save(dict(state=m.state_dict(),model=dict(dim=16,kind='recurrent',k=4,dropout=0),config={'seed':23},cache_identity=identity),parent)
            train=Frames(cache,'train',True);val=Frames(cache,'val',True);audit=audit_data(train,val)
            cfg=read_json(HERE/'config.json');cfg.update(epochs=2,batch_size=6)
            args=(train,val,audit,parent)
            self.assertTrue(run_one(*args,root/'continuous','L_KD',23,cfg,torch.device('cpu'),True))
            self.assertFalse(run_one(*args,root/'resume','L_KD',23,cfg,torch.device('cpu'),True,max_epochs_this_call=1))
            self.assertTrue(run_one(*args,root/'resume','L_KD',23,cfg,torch.device('cpu'),True))
            a=torch.load(root/'continuous'/'last.pt',weights_only=False);b=torch.load(root/'resume'/'last.pt',weights_only=False)
            for name in a['student_state']:self.assertTrue(torch.equal(a['student_state'][name],b['student_state'][name]),name)
            self.assertEqual(a['history'],b['history']);self.assertEqual(a['best_epoch'],b['best_epoch'])
            cfg['lr']*=2
            with self.assertRaisesRegex(ValueError,'changed'):
                run_one(*args,root/'resume','L_KD',23,cfg,torch.device('cpu'),True)
            with self.assertRaisesRegex(ValueError,'train and val'):
                Frames(cache,'test',True)
            with self.assertRaisesRegex(ValueError,'5235/732'):
                Frames(cache,'train',False)

if __name__=='__main__':unittest.main()
