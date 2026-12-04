import argparse,tempfile,time,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import torch
from scipy.optimize import linprog as real_linprog
from speechlab.common import read_json,digest
from experiments.cross_actor_round4.data import atomic_json,FoldFrames
from experiments.full_constraints_round9 import solver,cores
from experiments.full_constraints_round9.run import preflight,operate
from experiments.full_constraints_round9.reporting import summarize
from experiments.query_constraints_round8 import linear
from experiments.hard_readout_round1 import engine as storage
CFG=dict(temperature=.1,solver_seconds=3.,solver_tolerance=1e-8,validation_tolerance=1e-6,gap_absolute=1e-6,gap_relative=1e-5,max_iterations=30,radius=1.,core_sizes=[2],core_solver_seconds=3.,individual_solver_seconds=3.)

class SolverTests(unittest.TestCase):
    def setUp(self):storage.STOP=False
    def test_cached_selection_preserves_all_target_and_order_rules(self):
        from contextlib import nullcontext
        from experiments.full_constraints_round9.selection import selection
        from experiments.query_constraints_round8.geometry import selection as old_selection
        rng=np.random.default_rng(4);n=50
        b=dict(names=np.array([f'clip{i}' for i in range(n)]),actors=np.array(['actor']*n),y=np.zeros(n,dtype=int),kind=np.tile([1,2],25),target_index=np.zeros(n,dtype=int),actions=rng.integers(0,7,size=(n,9,4)),prob=rng.random((n,9,6)))
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'bank.npz';np.savez_compressed(path,**b);got=selection(path)
            with patch('experiments.query_constraints_round8.geometry.np.load',return_value=nullcontext(b)):expected=old_selection(path,10**9)
            self.assertEqual(got,expected)
    def test_all_competitors_are_scanned_and_conflict_certified(self):
        C=np.array([[1.],[-1.]]);b=np.array([-.5,-.5]);owner=np.zeros(2,dtype=int)
        with tempfile.TemporaryDirectory() as td:
            self.assertTrue(solver.solve(C,b,owner,np.arange(2),1,1.,CFG,np.zeros(1),td,{'case':'toy'}))
            r=read_json(Path(td)/'result.json');self.assertEqual(r['classification'],'verified_infeasible_within_box');self.assertTrue(r['converged']);self.assertGreaterEqual(len(r['history']),2)
            self.assertAlmostEqual(r['upper'],.5);self.assertGreater(r['lower'],.4999)
    def test_dense_optimum_agrees_with_generated_rows(self):
        rng=np.random.default_rng(9);C=rng.normal(size=(70,4));b=rng.normal(size=70);owner=np.repeat(np.arange(10),7)
        dense,_,_=linear.solve(C,b,owner,10,1.,CFG,np.zeros(4))
        with tempfile.TemporaryDirectory() as td:
            solver.solve(C,b,owner,np.arange(70),10,1.,CFG,np.zeros(4),td,{'case':'random'})
            r=read_json(Path(td)/'result.json');self.assertTrue(r['converged']);self.assertAlmostEqual(r['upper'],dense['candidate']['mean_hinge'],places=5)
    def test_feasible_negative_query_not_default_nonnegative(self):
        with tempfile.TemporaryDirectory() as td:
            solver.solve(np.array([[1.]]),np.array([-.5]),np.array([0]),np.array([0]),1,1.,CFG,np.zeros(1),td,{'case':'negative'})
            r=read_json(Path(td)/'result.json');self.assertEqual(r['classification'],'verified_feasible')
            with np.load(Path(td)/'witness.npz') as z:self.assertLessEqual(z['delta'][0],-.5+1e-6)
    def test_timeout_is_not_infeasibility_or_convergence(self):
        with tempfile.TemporaryDirectory() as td,patch.object(solver,'linprog',return_value=SimpleNamespace(status=1,message='time limit',x=None,ineqlin=None)) as mocked:
            solver.solve(np.array([[1.]]),np.array([-.5]),np.array([0]),np.array([0]),1,1.,dict(CFG,retry_solver_seconds=6.),np.zeros(1),td,{'case':'timeout'})
            r=read_json(Path(td)/'result.json');self.assertEqual(r['classification'],'unresolved');self.assertFalse(r['converged'])
            self.assertEqual(mocked.call_count,2);self.assertEqual([x['solver_seconds_limit'] for x in r['history']],[3.,6.])
    def test_resume_from_committed_master_iteration(self):
        with tempfile.TemporaryDirectory() as td:
            args=(np.array([[1.],[-1.]]),np.array([-.5,-.5]),np.zeros(2,dtype=int),np.arange(2),1,1.,CFG,np.zeros(1),td,{'case':'resume'})
            def interrupt(*a,**kw):
                r=real_linprog(*a,**kw);storage.STOP=True;return r
            with patch.object(solver,'linprog',side_effect=interrupt):self.assertFalse(solver.solve(*args))
            self.assertTrue((Path(td)/'iterations/iter000/complete.json').exists());storage.STOP=False
            self.assertTrue(solver.solve(*args));before=digest(Path(td)/'witness.npz');self.assertTrue(solver.solve(*args));self.assertEqual(before,digest(Path(td)/'witness.npz'))
    def test_shared_core_individually_feasible_and_alternate_resolves(self):
        geoms=[dict(v=np.array([[-1.],[1.]],dtype=np.float32),states=np.zeros((2,4,1),dtype=np.float32),actions=np.full((2,4),i,dtype=int)) for i in [0,1]]
        geoms[1]['actions'][1]=0;q=np.zeros((4,1));items=[dict(name='a',kind=1),dict(name='b',kind=2)]
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            for k in range(4):
                C,b,o,f=linear.constraints(geoms,[0,1],k,False,q,.1,.1)
                solver.solve(C,b,o,f,2,1.,CFG,np.zeros(1),root/'lp'/f'original/step{k}',dict(case=k))
            self.assertTrue(cores.run(root,geoms,items,q,q,CFG,'test',float('inf')))
            self.assertEqual(read_json(root/'core/complete.json')['outcome'],'shared_conflict_individually_feasible')
            C,b,o,f=linear.constraints(geoms,[0,1],0,True,q,.1,.1)
            self.assertEqual(linear.solve(C,b,o,2,1.,CFG,np.zeros(1))[0]['classification'],'verified_feasible')

class PipelineTests(unittest.TestCase):
    def test_all_eligible_train_targets_no_optimizer_and_resume(self):
        from experiments.cross_actor_round4.test_round4 import fixture
        from experiments.cross_actor_round4.run import execute
        from experiments.controlled_rl_round5.run import preflight as p5flight,operate as p5run
        from experiments.controlled_rl_round5.reporting import summarize as p5summary
        from experiments.greedy_alignment_round7.run import preflight as p7flight,operate as p7run
        from experiments.greedy_alignment_round7.reporting import summarize as p7summary
        from experiments.query_constraints_round8.run import preflight as p8flight,operate as p8run
        from experiments.query_constraints_round8.reporting import summarize as p8summary
        storage.STOP=False;torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);a4,p4=fixture(root/'parents');p4['torch_version']=str(torch.__version__)
            atomic_json(Path(a4.out)/'protocol.json',p4);self.assertTrue(execute(a4,p4,float('inf')))
            a5=argparse.Namespace(source=a4.out,out=str(root/'r5'),smoke=True,device='cpu',stage='run');p5=p5flight(a5)
            Path(a5.out).mkdir();atomic_json(Path(a5.out)/'protocol.json',p5);self.assertTrue(p5run(a5,p5,float('inf')));self.assertTrue(p5summary(a5.out)['complete'])
            a7=argparse.Namespace(source=a5.out,round4=a4.out,out=str(root/'r7'),smoke=True,device='cpu',stage='run');p7=p7flight(a7)
            Path(a7.out).mkdir();atomic_json(Path(a7.out)/'protocol.json',p7);self.assertTrue(p7run(a7,p7,float('inf')));self.assertTrue(p7summary(a7.out)['complete'])
            a8=argparse.Namespace(source=a7.out,parent=a5.out,round4=a4.out,out=str(root/'r8'),smoke=True,device='cpu',stage='run');p8=p8flight(a8)
            Path(a8.out).mkdir();atomic_json(Path(a8.out)/'protocol.json',p8);self.assertTrue(p8run(a8,p8));self.assertTrue(p8summary(a8.out)['complete'])
            a=argparse.Namespace(source=a7.out,parent=a5.out,round4=a4.out,round8=a8.out,out=str(root/'r9'),smoke=True,device='cpu',stage='run');p=preflight(a)
            Path(a.out).mkdir();atomic_json(Path(a.out)/'protocol.json',p)
            self.assertGreater(sum(map(len,p['selected'].values())),sum(map(len,p8['selections'].values())))
            before={str(x):digest(x) for folder in [a4.out,a5.out,a7.out,a8.out] for x in Path(folder).rglob('*.pt')}
            original_init=FoldFrames.__init__
            def train_only(obj,*args,**kwargs):
                if (args[2] if len(args)>2 else kwargs.get('role'))!='train':raise AssertionError('Non-TRAIN access')
                return original_init(obj,*args,**kwargs)
            with patch.object(torch.optim,'AdamW',side_effect=AssertionError('No optimizer')),patch.object(torch.Tensor,'backward',side_effect=AssertionError('No backward')),patch.object(FoldFrames,'__init__',train_only):
                self.assertTrue(operate(a,p));st=summarize(a.out);self.assertTrue(st['complete']);self.assertEqual(st['global_steps_completed'],36);self.assertEqual(st['train_replays_completed'],12);self.assertFalse(st['warnings'])
                saved={str(x):digest(x) for x in Path(a.out).rglob('*.npz')};self.assertTrue(operate(a,p));self.assertEqual(saved,{str(x):digest(x) for x in Path(a.out).rglob('*.npz')})
            self.assertEqual(before,{x:digest(x) for x in before})
            for rp in Path(a.out).glob('fold*/seed*/lp/*/step*/result.json'):
                r=read_json(rp)
                with np.load(rp.parent/'witness.npz') as z:
                    if len(z['multipliers']):
                        _,lb,_=solver.certificate(z['C'],z['b'],z['owner'],z['multipliers'],r['n_examples'],r['radius']);self.assertAlmostEqual(lb,r['lower'],places=7)
                    else:self.assertEqual(r['lower'],0.)
                    self.assertLessEqual(abs(z['delta']).max(),r['radius'])
                self.assertLessEqual(r['upper'],r['rank']['mean_hinge']+1e-9)

if __name__=='__main__':unittest.main()
