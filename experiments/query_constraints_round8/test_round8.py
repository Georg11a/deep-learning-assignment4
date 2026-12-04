import argparse,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import torch
from speechlab.common import read_json,digest,signature
from experiments.query_constraints_round8 import linear,geometry,replay
from experiments.query_constraints_round8.run import preflight,operate,cases
from experiments.query_constraints_round8.reporting import summarize
from experiments.cross_actor_round4.data import atomic_json,FoldFrames

CFG=dict(solver_seconds=3.,validation_tolerance=1e-6,solver_tolerance=1e-8)

class LinearTests(unittest.TestCase):
    def solve(self,C,b,owner,radius=1.,polish=False):
        C=np.array(C,dtype=float);return linear.solve(C,np.array(b,dtype=float),np.array(owner),max(owner)+1,radius,CFG,np.zeros(C.shape[1]),polish)
    def test_negative_query_and_polish(self):
        r,d,l=self.solve([[1]],[-.5],[0],polish=True)
        self.assertEqual(r['classification'],'verified_feasible');self.assertLessEqual(d[0],-.5+1e-6)
    def test_individually_feasible_but_shared_conflict(self):
        for c in [1,-1]:self.assertEqual(self.solve([[c]],[-.5],[0])[0]['classification'],'verified_feasible')
        r,d,l=self.solve([[1],[-1]],[-.5,-.5],[0,1])
        self.assertEqual(r['classification'],'verified_infeasible_within_box');self.assertGreater(r['certificate']['dual_lower_bound'],.49)
    def test_box_and_margin_are_distinct(self):
        self.assertEqual(self.solve([[-1]],[-.5],[0],.1)[0]['classification'],'verified_infeasible_within_box')
        self.assertEqual(self.solve([[-1]],[-.5],[0],1.)[0]['classification'],'verified_feasible')
        self.assertEqual(self.solve([[-1]],[-.0001],[0],.1)[0]['classification'],'verified_feasible')
    def test_timeout_not_infeasibility(self):
        with patch.object(linear,'linprog',return_value=SimpleNamespace(status=1,message='time limit',x=None,ineqlin=None)):
            r,d,l=self.solve([[1]],[-.5],[0]);self.assertEqual(r['classification'],'unresolved');self.assertIsNone(d)
    def test_dual_projection_is_valid_lower_bound(self):
        rng=np.random.default_rng(8);C=rng.normal(size=(20,4));b=rng.normal(size=20);owner=np.repeat(np.arange(5),4)
        lam,c=linear.dual_bound(C,b,owner,rng.normal(size=20)*100,5,.7)
        self.assertTrue((lam>=0).all());self.assertLessEqual(np.bincount(owner,weights=lam).max(),.2+1e-14)
        for d in rng.uniform(-.7,.7,size=(100,4)):
            self.assertLessEqual(c['dual_lower_bound'],linear.hinge_values(C,b,owner,d,5)['mean_hinge'])
    def test_constraints_match_direct_scores(self):
        rng=np.random.default_rng(22);v=rng.normal(size=(7,5));s=rng.normal(size=(2,4,5));q=rng.normal(size=(4,5));actions=np.array([[1,2,3,4],[3,2,1,0]])
        C,b,owner,frames=linear.constraints([dict(v=v,states=s,actions=actions)],[0],2,True,q,.1,.1)
        d=rng.normal(size=5);score=v@(q[2]+d+s[1,2])/(np.sqrt(5)*.1)
        np.testing.assert_allclose(C@d-b,.1+score[frames]-score[actions[1,2]])
    def test_train_only_guards(self):
        data=SimpleNamespace(role='outer')
        with self.assertRaises(ValueError):geometry.extract(None,None,data,None,None,None,None,None)
        with self.assertRaises(ValueError):replay.evaluate(None,None,data,None,None,None,None,None,None,None)

class PipelineTests(unittest.TestCase):
    def test_end_to_end_resume_and_no_optimizer(self):
        from experiments.cross_actor_round4.test_round4 import fixture
        from experiments.cross_actor_round4.run import execute
        from experiments.controlled_rl_round5.run import preflight as p5flight,operate as p5run
        from experiments.controlled_rl_round5.reporting import summarize as p5summary
        from experiments.greedy_alignment_round7.run import preflight as p7flight,operate as p7run
        from experiments.greedy_alignment_round7.reporting import summarize as p7summary
        torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);a4,p4=fixture(root/'parents');p4['torch_version']=str(torch.__version__)
            atomic_json(Path(a4.out)/'protocol.json',p4);self.assertTrue(execute(a4,p4,float('inf')))
            a5=argparse.Namespace(source=a4.out,out=str(root/'r5'),smoke=True,device='cpu',stage='run');p5=p5flight(a5)
            Path(a5.out).mkdir();atomic_json(Path(a5.out)/'protocol.json',p5);self.assertTrue(p5run(a5,p5,float('inf')));self.assertTrue(p5summary(a5.out)['complete'])
            a7=argparse.Namespace(source=a5.out,round4=a4.out,out=str(root/'r7'),smoke=True,device='cpu',stage='run');p7=p7flight(a7)
            Path(a7.out).mkdir();atomic_json(Path(a7.out)/'protocol.json',p7);self.assertTrue(p7run(a7,p7,float('inf')));self.assertTrue(p7summary(a7.out)['complete'])
            a=argparse.Namespace(source=a7.out,parent=a5.out,round4=a4.out,out=str(root/'r8'),smoke=True,device='cpu',stage='run');p=preflight(a)
            Path(a.out).mkdir();atomic_json(Path(a.out)/'protocol.json',p)
            before={str(x):digest(x) for folder in [a4.out,a5.out,a7.out] for x in Path(folder).rglob('*.pt')}
            # Any SGD, backprop or non-TRAIN data access after sources exist is a bug.
            original_init=FoldFrames.__init__
            def train_only(obj,*args,**kwargs):
                role=args[2] if len(args)>2 else kwargs.get('role')
                if role!='train':raise AssertionError('Non-TRAIN data access')
                return original_init(obj,*args,**kwargs)
            with patch.object(torch.optim,'AdamW',side_effect=AssertionError('No optimizer allowed')),patch.object(torch.Tensor,'backward',side_effect=AssertionError('No backward allowed')),patch.object(FoldFrames,'__init__',train_only):
                self.assertTrue(operate(a,p));st=summarize(a.out);self.assertTrue(st['complete']);self.assertEqual(st['lp_completed'],240);self.assertEqual(st['train_replays_completed'],12)
                self.assertFalse(st['warnings']);saved={str(x):digest(x) for x in Path(a.out).rglob('*.npz')}
                self.assertTrue(operate(a,p));self.assertEqual(saved,{str(x):digest(x) for x in Path(a.out).rglob('*.npz')})
            self.assertEqual(before,{x:digest(x) for x in before})
            # Independently recompute every stored primary certificate/witness.
            for key,selected in p['selections'].items():
                geoms,q0,qr=geometry.load(Path(a.out)/key/'geometry')
                for spec in cases(selected,p['cfg']):
                    d=Path(a.out)/key/'lp'/spec['id'];r=read_json(d/'result.json')
                    C,b,owner,_=linear.constraints(geoms,spec['ids'],spec['step'],spec['alternate'],q0,p['cfg']['temperature'],spec['margin'])
                    with np.load(d/'witness.npz') as z:
                        lam,cert=linear.dual_bound(C,b,owner,z['multipliers'],len(spec['ids']),spec['radius'])
                        if r['certificate']:self.assertAlmostEqual(cert['dual_lower_bound'],r['certificate']['dual_lower_bound'],places=6)
                        if r['classification']=='verified_feasible':self.assertLessEqual(linear.hinge_values(C,b,owner,z['delta'],len(spec['ids']))['max_violation'],1e-6)
                        if r['classification']=='verified_infeasible_within_box':self.assertGreater(cert['dual_lower_bound'],1e-6)

if __name__=='__main__':unittest.main()
