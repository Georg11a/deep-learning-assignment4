"""Synthetic engineering checks; no real speech performance claims."""
import argparse,csv,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from speechlab.common import read_json,digest
from experiments.cross_actor_round4.test_round4 import fixture
from experiments.cross_actor_round4.run import execute
from experiments.cross_actor_round4.data import FoldFrames,atomic_json
from experiments.controlled_rl_round5.run import preflight as r5_preflight,operate
from experiments.controlled_rl_round5.reporting import summarize as r5_summary
from experiments.controlled_rl_round5.engine import load_model
from experiments.final_sampling_round6.run import preflight,run,checkpoint,frozen_evaluate
from experiments.final_sampling_round6.reporting import summarize

class FrozenDiagnosisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
        cls.tmp=tempfile.TemporaryDirectory();root=Path(cls.tmp.name);a4,p4=fixture(root/'parents')
        p4['torch_version']=str(torch.__version__);atomic_json(Path(a4.out)/'protocol.json',p4);assert execute(a4,p4,float('inf'))
        a5=argparse.Namespace(source=a4.out,out=str(root/'r5'),device='cpu',smoke=True,stage='run')
        p5=r5_preflight(a5);Path(a5.out).mkdir();atomic_json(Path(a5.out)/'protocol.json',p5)
        assert operate(a5,p5,float('inf'));assert r5_summary(a5.out)['complete']
        cls.args=argparse.Namespace(source=a5.out,round4=a4.out,out=str(root/'r6'),device='cpu',smoke=True)
        cls.p=preflight(cls.args)

    @classmethod
    def tearDownClass(cls):cls.tmp.cleanup()

    def test_inner_only_and_all_parameters_frozen(self):
        a=self.args;p=self.p;f=p['folds'][0];ck=checkpoint(a,0,23,'RL');model,_=load_model(ck,torch.device('cpu'))
        before={k:v.clone() for k,v in model.state_dict().items()}
        outer=FoldFrames(Path(a.round4)/'fold_cache/fold0',f,'outer')
        with self.assertRaises(ValueError):frozen_evaluate(model,outer,torch.device('cpu'),.1,1001)
        inner=FoldFrames(Path(a.round4)/'fold_cache/fold0',f,'inner')
        frozen_evaluate(model,inner,torch.device('cpu'),.1,1001)
        self.assertTrue(all(not v.requires_grad and v.grad is None for v in model.parameters()))
        for k,v in before.items():self.assertTrue(torch.equal(v,model.state_dict()[k]))
        self.assertEqual(ck.name,'final.pt')

    def test_resume_replay_no_optimizer_and_pairing(self):
        a=self.args;p=self.p;out=Path(a.out);out.mkdir();atomic_json(out/'protocol.json',p)
        paths=[checkpoint(a,f['fold'],s,m) for f in p['folds'] for s in p['seeds'] for m in ['BASE','CE','RL']]
        before={str(x):digest(x) for x in paths}
        with patch('torch.optim.AdamW',side_effect=AssertionError('No optimizer permitted')),patch.object(torch.Tensor,'backward',side_effect=AssertionError('No backward permitted')):
            self.assertFalse(run(a,p,max_new=4));partial=summarize(out);self.assertEqual(partial['completed'],4);self.assertFalse(partial['complete'])
            old={str(x):digest(x) for x in out.rglob('predictions.npz')}
            self.assertTrue(run(a,p));s=summarize(out)
            self.assertTrue(s['complete']);self.assertTrue(s['no_training']);self.assertEqual(s['completed'],27)
            for x,h in old.items():self.assertEqual(digest(x),h)
            old={str(x):digest(x) for x in out.rglob('predictions.npz')};self.assertTrue(run(a,p))
            self.assertEqual(old,{str(x):digest(x) for x in out.rglob('predictions.npz')})
        self.assertEqual(before,{str(x):digest(x) for x in paths})
        self.assertEqual(len(list(out.rglob('replay.json'))),15) # BASE 3 passes + CE/RL greedy, times 3 folds.
        with open(out/'summary/per_draw.csv') as h:rows=list(csv.DictReader(h))
        with open(out/'summary/paired.csv') as h:paired=list(csv.DictReader(h))
        for pair in paired:
            aa,bb=pair['comparison'].split(' minus ');t=float(pair['temperature'])
            vals=lambda m:[float(r['f1']) for r in rows if r['method']==m and float(r['temperature'])==t]
            self.assertAlmostEqual(float(pair['f1_difference']),np.mean(vals(aa))-np.mean(vals(bb)),places=12)
        target=out/'fold0/seed23/BASE/temp_0/draw0/predictions.npz';raw=target.read_bytes();target.write_bytes(raw+b'corrupt')
        with self.assertRaises(ValueError):run(a,p)
        target.write_bytes(raw)

    def test_source_checkpoint_mutation_is_rejected(self):
        a=self.args;target=checkpoint(a,0,23,'CE');raw=target.read_bytes()
        try:
            target.write_bytes(raw+b'changed')
            with self.assertRaises(ValueError):preflight(a)
        finally:target.write_bytes(raw)

if __name__=='__main__':unittest.main()
