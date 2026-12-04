import argparse
import copy
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from speechlab.common import digest, signature, write_json
from speechlab.metrics import metrics
from speechlab.models import SpeechModel
from experiments.hard_readout_round1.data import collate
from experiments.inference_round3.run import evaluate, tasks, run_evaluations, load_completed
from experiments.inference_round3.reporting import summarize, actor_interval


class InferenceTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(79)
        self.kw = dict(dim=8, kind='recurrent', k=4, dropout=0.)
        self.model = SpeechModel(**self.kw)
        self.data = [(torch.randn(9+i,8),dict(y=i%6,name=f'a{i}',actor=str(i//6))) for i in range(12)]
        self.loader = DataLoader(self.data,batch_size=32,shuffle=False,collate_fn=collate)
        self.protocol = dict(training_seeds=[23],noise_scales=[0.,.1],repeats=2,
            val_actors=['0','1'],smoke=True,checkpoints={})

    def test_sampling_is_reproducible_frozen_and_valid(self):
        before = copy.deepcopy(self.model.state_dict())
        for variant in ['L_MORE','L_COVER']:
            _, a = evaluate(self.model,self.loader,torch.device('cpu'),variant,1.,1001)
            _, b = evaluate(self.model,self.loader,torch.device('cpu'),variant,1.,1001)
            _, c = evaluate(self.model,self.loader,torch.device('cpu'),variant,1.,1002)
            np.testing.assert_array_equal(a['prob'],b['prob'])
            np.testing.assert_array_equal(a['actions'],b['actions'])
            self.assertTrue(np.any(a['actions']!=c['actions']))
            self.assertTrue((a['actions']<a['lengths'][:,None]).all())
            if variant=='L_COVER':
                for actions,n in zip(a['actions'],a['lengths']):
                    np.testing.assert_array_equal(np.searchsorted(np.arange(1,4)*n//4,actions,side='right'),np.arange(4))
        for k,v in self.model.state_dict().items():self.assertTrue(torch.equal(v,before[k]))
        self.assertTrue(all(p.grad is None for p in self.model.parameters()))
        self.assertFalse(self.model.training)
        _, a = evaluate(self.model,self.loader,torch.device('cpu'),'L_MORE',0.,1001)
        _, b = evaluate(self.model,self.loader,torch.device('cpu'),'L_MORE',0.,1002)
        np.testing.assert_array_equal(a['prob'],b['prob'])
        np.testing.assert_array_equal(a['actions'],b['actions'])

    def test_noise_one_matches_original_sampler(self):
        from experiments.selector_round2.model import forward
        batch = next(iter(self.loader)); self.model.eval()
        with torch.inference_mode():
            # DataLoader construction/iteration consumes one torch base-seed
            # draw, just as evaluate does before calling the selector.
            torch.manual_seed(1001)
            bb=next(iter(self.loader))
            expected=forward(self.model,bb['h'],bb['mask'],'L_MORE',training=True,noise_scale=1.,tau=.5)
        _, actual=evaluate(self.model,self.loader,torch.device('cpu'),'L_MORE',1.,1001)
        np.testing.assert_array_equal(actual['actions'],expected['actions'].numpy())
        np.testing.assert_array_equal(actual['prob'],expected['logits'].softmax(-1).numpy())

    def test_resume_is_exact_and_sources_unchanged(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); source=root/'source'; protocol=copy.deepcopy(self.protocol)
            for v in ['U_MORE','L_MORE','L_ALIGN','L_COVER']:
                d=source/(v+'_s23');(d/'val_final').mkdir(parents=True)
                torch.save(dict(model_kwargs=self.kw,student_state=self.model.state_dict()),d/'final.pt')
                protocol['checkpoints'][v+'_s23']=dict(sha256=digest(d/'final.pt'))
                _,p=evaluate(self.model,self.loader,torch.device('cpu'),v,0.,1001)
                np.savez_compressed(d/'val_final/predictions.npz',**p)
            args=argparse.Namespace(out=str(root/'continuous'),source=str(source),device='cpu',max_minutes=5)
            Path(args.out).mkdir();run_evaluations(args,protocol,self.data)
            args.out=str(root/'resumed');Path(args.out).mkdir()
            self.assertEqual(run_evaluations(args,protocol,self.data,stop_after=3),3)
            self.assertEqual(run_evaluations(args,protocol,self.data),7)
            self.assertEqual(run_evaluations(args,protocol,self.data),0)
            for task in tasks(protocol):
                with np.load(root/'continuous'/task['name']/'predictions.npz') as a,np.load(root/'resumed'/task['name']/'predictions.npz') as b:
                    for k in a.files:np.testing.assert_array_equal(a[k],b[k])
            t=tasks(protocol)[0];folder=root/'resumed'/t['name']
            with self.assertRaises(ValueError):load_completed(folder,'changed')
            (folder/'predictions.npz').write_bytes(b'corrupted')
            with self.assertRaises(ValueError):load_completed(folder,signature(dict(protocol=signature(protocol),task=t)))

    def test_reports_average_metrics_not_probabilities(self):
        with tempfile.TemporaryDirectory() as td:
            out=Path(td);protocol=copy.deepcopy(self.protocol);write_json(out/'protocol.json',protocol)
            y=np.tile(np.arange(6),2);actors=np.array(['0']*6+['1']*6); names=np.array([f'x{i}' for i in range(12)])
            for task in tasks(protocol):
                p=np.zeros((12,6))
                if task['noise_scale']==0:p[np.arange(12),y]=1.
                else:
                    high=np.arange(12)<6
                    if task['repeat']==1:high=~high
                    p[np.arange(12),y]=np.where(high,.99,.4)
                    p[np.arange(12),(y+1)%6]=np.where(high,.01,.6)
                d=out/task['name'];d.mkdir(parents=True)
                np.savez_compressed(d/'predictions.npz',prob=p,y=y,actors=actors,names=names,
                    actions=np.tile(np.arange(4),(12,1)),lengths=np.full(12,8))
                write_json(d/'evaluation.json',dict(task=task,signature=signature(dict(protocol=signature(protocol),task=task)),
                    prediction_sha256=digest(d/'predictions.npz'),metrics=metrics(p,y),diagnostics=dict(quarters=4.,unique_frames=4.)))
            status=summarize(out);self.assertTrue(status['complete'])
            import csv
            with open(out/'summary/aggregate.csv') as f:
                aggregate=list(csv.DictReader(f))
            for r in aggregate:
                if float(r['noise_scale'])>0:
                    self.assertAlmostEqual(float(r['accuracy_mean']),.5)
                    self.assertAlmostEqual(float(r['f1_mean']),.5)
            # Each actor is correct in exactly one draw; averaging the two
            # probability vectors would incorrectly yield 100% accuracy.
            mean,ci=actor_interval(np.array([.1,.1]));self.assertAlmostEqual(mean,.1)
            np.testing.assert_allclose(ci,[.1,.1])


if __name__=='__main__':unittest.main()
