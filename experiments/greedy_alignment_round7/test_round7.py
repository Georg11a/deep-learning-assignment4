import argparse,copy,tempfile,unittest
from pathlib import Path
import numpy as np
import torch
from speechlab.models import SpeechModel
from speechlab.common import read_json,digest,signature
from experiments.cross_actor_round4.test_round4 import fixture
from experiments.cross_actor_round4.run import execute
from experiments.cross_actor_round4.data import atomic_json,FoldFrames
from experiments.controlled_rl_round5.run import preflight as p5flight,operate as p5run
from experiments.controlled_rl_round5.reporting import summarize as p5summary
from experiments.controlled_rl_round5.policy import selector_only,rollout,frozen_hash
from experiments.controlled_rl_round5.engine import load_model
from experiments.greedy_alignment_round7.objectives import choose_targets,action_terms,prefix_logits,objective
from experiments.greedy_alignment_round7 import bank
from experiments.greedy_alignment_round7.engine import train,METHODS
from experiments.greedy_alignment_round7.run import preflight,operate,outer_eval
from experiments.greedy_alignment_round7.reporting import summarize

class ObjectiveTests(unittest.TestCase):
    def setUp(self):torch.set_num_threads(2);torch.manual_seed(27)
    def test_target_selection_preserves_correct_and_filters_unsupported(self):
        probs=torch.tensor([[[.6,.4],[.9,.1],[.1,.9]],[[.2,.8],[.8,.2],[.9,.1]],[[.1,.9],[.2,.8],[.3,.7]]])
        idx,kind=choose_targets(probs,torch.zeros(3,dtype=torch.long))
        self.assertEqual(idx.tolist(),[0,2,0]);self.assertEqual(kind.tolist(),[1,2,0])

    def test_margin_gradient_targets_greedy_competitor(self):
        scores=torch.tensor([[[0.,2.,-1.,-2.]]],requires_grad=True);actions=torch.tensor([[0]])
        _,h=action_terms(scores,actions,.1);h.sum().backward()
        torch.testing.assert_close(scores.grad,torch.tensor([[[-1.,1.,0.,0.]]]))
        updated=scores.detach()-2*scores.grad
        self.assertEqual(updated.argmax(2).item(),0);self.assertEqual(action_terms(updated,actions,.1)[1].item(),0)

    def test_prefix_replay_and_queries_only_gradient(self):
        model=selector_only(SpeechModel(8,kind='recurrent',k=4));ref=copy.deepcopy(model);ref.requires_grad_(False)
        h=torch.randn(3,9,8);mask=torch.arange(9)[None]<torch.tensor([5,7,9])[:,None]
        with torch.no_grad():r=rollout(model,h,mask,.1);actions=r['actions']
        scores=prefix_logits(model,h,mask,actions,.1)
        torch.testing.assert_close(scores.softmax(2),r['distributions'],atol=1e-6,rtol=1e-6)
        cfg=dict(temperature=.1,kl_weight=.02,margin=.1);before=frozen_hash(model)
        for method in ['IMITATE','RANK']:
            model.zero_grad(set_to_none=True);loss,_=objective(model,ref,h,mask,actions,torch.ones(3,dtype=torch.bool),method,cfg)
            loss.backward();self.assertIsNotNone(model.queries.grad)
            self.assertTrue(all(p.grad is None for n,p in model.named_parameters() if n!='queries'))
        self.assertEqual(before,frozen_hash(model))
        loss,_=objective(model,ref,h,mask,actions,torch.zeros(3,dtype=torch.bool),'RANK',cfg);self.assertAlmostEqual(loss.item(),0.,places=6)
        # When every target-prefix action is top-ranked, recursive greedy follows that same path.
        g=rollout(model,h,mask,.1,greedy=True);teacher=prefix_logits(model,h,mask,g['actions'],.1)
        self.assertTrue(torch.equal(teacher.argmax(2),g['actions']))

class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
        cls.tmp=tempfile.TemporaryDirectory();root=Path(cls.tmp.name);a4,p4=fixture(root/'parents')
        p4['torch_version']=str(torch.__version__);atomic_json(Path(a4.out)/'protocol.json',p4);assert execute(a4,p4,float('inf'))
        a5=argparse.Namespace(source=a4.out,out=str(root/'r5'),smoke=True,device='cpu',stage='run');p5=p5flight(a5)
        Path(a5.out).mkdir();atomic_json(Path(a5.out)/'protocol.json',p5);assert p5run(a5,p5,float('inf'));assert p5summary(a5.out)['complete']
        cls.args=argparse.Namespace(source=a5.out,round4=a4.out,out=str(root/'r7'),smoke=True,device='cpu',stage='run');cls.p=preflight(cls.args)
    @classmethod
    def tearDownClass(cls):cls.tmp.cleanup()

    def test_bank_resume_and_all_three_training_methods_resume_exactly(self):
        p=self.p;a=self.args;f=p['folds'][0];fd=Path(a.round4)/'fold_cache/fold0';tr=FoldFrames(fd,f,'train');inner=FoldFrames(fd,f,'inner');outer=FoldFrames(fd,f,'outer')
        parent=Path(a.source)/'fold0/seed23/RL/final.pt';sha=digest(parent);sig=signature(p);dev=torch.device('cpu');root=Path(self.tmp.name)/'continuation'
        with self.assertRaises(ValueError):bank.prepare(parent,inner,root/'forbidden',p['cfg'],dev,sig,0,23)
        b1=root/'bank1';b2=root/'bank2'
        self.assertTrue(bank.prepare(parent,tr,b1,p['cfg'],dev,sig,0,23))
        self.assertFalse(bank.prepare(parent,tr,b2,p['cfg'],dev,sig,0,23,max_batches=1));self.assertTrue(bank.prepare(parent,tr,b2,p['cfg'],dev,sig,0,23))
        with np.load(b1/'candidates.npz') as x,np.load(b2/'candidates.npz') as y:
            for k in x.files:np.testing.assert_array_equal(x[k],y[k])
        with self.assertRaises(ValueError):train(parent,tr,outer,b1,root/'bad','RANK',0,23,p['cfg'],dev,sig)
        original,_=load_model(parent,dev);frozen=frozen_hash(original)
        for method in METHODS:
            c=root/(method+'_continuous');r=root/(method+'_resumed')
            self.assertTrue(train(parent,tr,inner,b1,c,method,0,23,p['cfg'],dev,sig))
            self.assertFalse(train(parent,tr,inner,b1,r,method,0,23,p['cfg'],dev,sig,max_epochs=1))
            self.assertTrue(train(parent,tr,inner,b1,r,method,0,23,p['cfg'],dev,sig))
            cm,_=load_model(c/'final.pt',dev);rm,_=load_model(r/'final.pt',dev)
            for k,v in cm.state_dict().items():self.assertTrue(torch.equal(v,rm.state_dict()[k]),k)
            self.assertEqual(read_json(c/'history.json'),read_json(r/'history.json'));self.assertEqual(frozen_hash(cm),frozen)
        self.assertEqual(digest(parent),sha)

    def test_end_to_end_gate_bank_sharing_and_oof(self):
        a=self.args;p=self.p;out=Path(a.out);out.mkdir();atomic_json(out/'protocol.json',p)
        with self.assertRaises(ValueError):outer_eval(a,p)
        self.assertFalse((out/'outer_gate.json').exists());self.assertTrue(operate(a,p))
        s=summarize(out);self.assertTrue(s['complete']);self.assertEqual((s['banks_completed'],s['trained'],s['outer_evaluations']),(3,9,12))
        for f in range(3):
            ds=out/f'fold{f}/seed23';configs=[read_json(ds/m/'config.json') for m in METHODS]
            self.assertEqual(len({c['bank_sha256'] for c in configs}),1)
            for m in ['BASE']+METHODS:
                with np.load(out/f'oof/{m}_s23_final.npz') as z:self.assertEqual(len(set(z['names'])),108)
        gate=read_json(out/'outer_gate.json');self.assertTrue(operate(a,p));self.assertEqual(gate,read_json(out/'outer_gate.json'))
        bad=out/'fold0/seed23/bank/candidates.npz';old=bad.read_bytes()
        try:
            bad.write_bytes(old+b'changed')
            with self.assertRaises(ValueError):operate(a,p)
        finally:bad.write_bytes(old)

if __name__=='__main__':unittest.main()
