"""Synthetic engineering checks; no real-speech performance claims."""
import argparse
import copy
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from speechlab.models import SpeechModel
from speechlab.common import read_json,digest,signature
from experiments.cross_actor_round4.test_round4 import fixture
from experiments.cross_actor_round4.run import execute
from experiments.cross_actor_round4.data import atomic_json,FoldFrames
from experiments.selector_round2.model import forward
from experiments.controlled_rl_round5.policy import selector_only,frozen_hash,rollout,loo_advantage,rl_objective
from experiments.controlled_rl_round5.engine import train,load_model
from experiments.controlled_rl_round5.run import preflight,operate,outer_eval,status
from experiments.controlled_rl_round5.reporting import summarize


class PolicyTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2);torch.use_deterministic_algorithms(True);torch.manual_seed(37)
        self.m=selector_only(SpeechModel(8,kind='recurrent',k=4));self.h=torch.randn(5,11,8)
        self.mask=torch.arange(11)[None]<torch.tensor([4,6,8,10,11])[:,None]

    def test_greedy_and_replay_are_identical_to_previous_selector(self):
        a=rollout(self.m,self.h,self.mask,greedy=True)
        b=forward(self.m,self.h,self.mask,'L_ALIGN')
        torch.testing.assert_close(a['logits'],b['logits'],rtol=0,atol=0)
        self.assertTrue(torch.equal(a['actions'],b['actions']))
        torch.manual_seed(12);a=rollout(self.m,self.h,self.mask,.1)
        b=rollout(self.m,self.h,self.mask,.1,actions=a['actions'])
        for key in ['logits','log_prob','distributions']:torch.testing.assert_close(a[key],b[key],rtol=0,atol=0)
        self.assertTrue(self.mask.gather(1,a['actions']).all())
        chosen=a['distributions'].gather(2,a['actions'][:,:,None]).squeeze(-1)
        torch.testing.assert_close(a['log_prob'],chosen.log().sum(1))
        self.assertEqual(a['actions'].shape,(5,4)) # No fifth emotion-answer action.
        self.assertTrue((a['distributions']*~self.mask[:,None,:]).sum()==0)

    def test_leave_one_out_gradient_matches_exact_expected_reward(self):
        logits=torch.tensor([-.3,.7],requires_grad=True);p=logits.softmax(0)
        exact=torch.autograd.grad(-p[1],logits,retain_graph=True)[0]
        estimate=torch.zeros(2)
        # Enumerate every two-trajectory group; expectation of LOO estimator is unbiased.
        for i in range(2):
            for j in range(2):
                actions=torch.tensor([i,j]);rewards=actions.float()[None]
                a=loo_advantage(rewards)[0]
                loss=-(a*logits.log_softmax(0)[actions]).mean()
                g=torch.autograd.grad(loss,logits,retain_graph=True)[0]
                estimate+=p[i].detach()*p[j].detach()*g
        torch.testing.assert_close(estimate,exact)
        self.assertTrue(torch.equal(loo_advantage(torch.ones(2,8)),torch.zeros(2,8)))

    def test_rl_freezes_classifier_and_uses_deterministic_class_reward(self):
        ref=copy.deepcopy(self.m);before=frozen_hash(self.m)
        cfg=dict(group=8,temperature=.1,kl_weight=.02)
        y=torch.arange(5)%6
        torch.manual_seed(51)
        with torch.no_grad():
            r=rollout(self.m,self.h.repeat_interleave(8,0),self.mask.repeat_interleave(8,0),.1)
            expected=float((r['logits'].argmax(1)==y.repeat_interleave(8)).float().mean())
        torch.manual_seed(51);loss,log=rl_objective(self.m,ref,self.h,self.mask,y,cfg)
        self.assertEqual(log['reward'],expected);self.assertAlmostEqual(log['kl'],0.,places=6)
        opt=torch.optim.AdamW([self.m.queries],lr=.0001,weight_decay=0);loss.backward();opt.step()
        self.assertEqual(frozen_hash(self.m),before)
        self.assertIsNotNone(self.m.queries.grad)
        self.assertTrue(all(p.grad is None for name,p in self.m.named_parameters() if name!='queries'))


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
        cls.tmp=tempfile.TemporaryDirectory();args,p=fixture(cls.tmp.name)
        p['torch_version']=str(torch.__version__);atomic_json(Path(args.out)/'protocol.json',p)
        assert execute(args,p,float('inf'))
        cls.source=Path(args.out)
        cls.args=argparse.Namespace(source=str(cls.source),out=str(Path(cls.tmp.name)/'round5'),stage='run',device='cpu',smoke=True)
        cls.p=preflight(cls.args)

    @classmethod
    def tearDownClass(cls):cls.tmp.cleanup()

    def test_ce_rl_resume_exact_and_frozen_source(self):
        p=self.p;fold=p['folds'][0];fd=self.source/'fold_cache/fold0'
        tr=FoldFrames(fd,fold,'train');inner=FoldFrames(fd,fold,'inner');outer=FoldFrames(fd,fold,'outer')
        parent=self.source/'fold0/seed23/L_ALIGN/best.pt';sha=digest(parent)
        original,_=load_model(parent,torch.device('cpu'));frozen=frozen_hash(original)
        root=Path(self.tmp.name)/'resume';sig=signature(p)
        with self.assertRaises(ValueError):train(parent,tr,outer,root/'forbidden','RL',23,0,p['cfg'],torch.device('cpu'),sig)
        for method in ['CE','RL']:
            a=root/(method+'_continuous');b=root/(method+'_resumed')
            self.assertTrue(train(parent,tr,inner,a,method,23,0,p['cfg'],torch.device('cpu'),sig))
            self.assertFalse(train(parent,tr,inner,b,method,23,0,p['cfg'],torch.device('cpu'),sig,max_epochs=1))
            self.assertTrue(train(parent,tr,inner,b,method,23,0,p['cfg'],torch.device('cpu'),sig))
            for endpoint in ['final','best']:
                ma,_=load_model(a/(endpoint+'.pt'),torch.device('cpu'));mb,_=load_model(b/(endpoint+'.pt'),torch.device('cpu'))
                for key in ma.state_dict():self.assertTrue(torch.equal(ma.state_dict()[key],mb.state_dict()[key]),key)
                self.assertEqual(frozen_hash(ma),frozen)
            self.assertEqual(read_json(a/'history.json'),read_json(b/'history.json'))
            self.assertTrue(train(parent,tr,inner,a,method,23,0,p['cfg'],torch.device('cpu'),sig))
        self.assertEqual(digest(parent),sha)

    def test_end_to_end_gate_replay_oof_and_resume(self):
        args=self.args;p=self.p;out=Path(args.out);out.mkdir();atomic_json(out/'protocol.json',p)
        with self.assertRaises(ValueError):outer_eval(args,p,float('inf'))
        self.assertFalse((out/'outer_gate.json').exists())
        self.assertTrue(operate(args,p,float('inf')))
        s=summarize(out);self.assertTrue(s['complete'])
        self.assertEqual((s['diagnostics'],s['trained'],s['outer_evaluations']),(3,6,18))
        gate=read_json(out/'outer_gate.json')
        self.assertTrue(operate(args,p,float('inf')));self.assertEqual(gate,read_json(out/'outer_gate.json'))
        for m in ['BASE','CE','RL']:
            with np.load(out/'oof'/f'{m}_s23_final.npz') as a:
                self.assertEqual(len(set(a['names'])),108);self.assertEqual(len(set(a['actors'])),18)
        for f in range(3):
            d=out/f'fold{f}/seed23/diagnosis'
            self.assertEqual(len(read_json(d/'complete.json')['rows']),5)
            self.assertLessEqual(read_json(d/'replay.json')['max_difference'],1e-5)
        # Cached evaluation integrity must be checked on continuation.
        target=out/'fold0/seed23/diagnosis/temp_0/draw0/predictions.npz'
        old=target.read_bytes();target.write_bytes(old+b'corrupt')
        with self.assertRaises(ValueError):operate(args,p,float('inf'))
        target.write_bytes(old)


if __name__=='__main__':unittest.main()
