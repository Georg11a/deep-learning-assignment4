import argparse
import copy
from pathlib import Path
import tempfile
import time
import unittest
import numpy as np
import torch
from speechlab.common import read_json,write_json,digest,signature
from experiments.cross_actor_round4.data import make_plan,fit_train_pca,prepare_fold,FoldFrames,atomic_npz,atomic_json,audit_raw
from experiments.cross_actor_round4.engine import train_one,schedule,METHODS
from experiments.cross_actor_round4.run import execute,evaluate_all,status


def fixture(root):
    root=Path(root);cache=root/'raw_cache';(cache/'raw').mkdir(parents=True)
    cfg=dict(seeds=[23],dim=8,pca_max_frames=600,batch_size=16,warmup_epochs=2,warmup_lr=.001,
             adapt_epochs=3,adapt_lr=.0001,weight_decay=.0001,hard_initial_epochs=1,hard_anneal_epochs=2)
    rng=np.random.default_rng(19);rows=[];raw_hashes={}
    for actor in range(18):
        for y in range(6):
            name=f'synthetic_{actor:02d}_{y}';h=rng.normal(size=(8+y,32)).astype(np.float32);h[:,y]+=1.
            r=dict(name=name,actor=f'synthetic{actor:02d}',y=y,split='train',audio_sha256='synthetic-only')
            rows.append(r);path=cache/'raw'/(name+'.npz');atomic_npz(path,h=h)
            raw_hashes[name]=digest(path)
    manifest=dict(config=dict(purpose='SYNTHETIC_ENGINEERING_FIXTURE'),rows=rows)
    plan=make_plan(manifest,smoke=True)
    audit=dict(raw_sha256=raw_hashes,raw_fingerprint=signature(raw_hashes),raw_dim=32,n=len(rows))
    protocol=dict(smoke=True,config=cfg,plan=plan,raw_audit=audit,purpose='SYNTHETIC ENGINEERING CHECK; NOT SPEECH PERFORMANCE')
    out=root/'output';out.mkdir()
    atomic_json(out/'protocol.json',protocol)
    args=argparse.Namespace(cache=str(cache),out=str(out),stage='run',device='cpu')
    return args,protocol


class CrossActorTests(unittest.TestCase):
    def setUp(self):torch.set_num_threads(2);torch.use_deterministic_algorithms(True)

    def test_real_partition_has_no_actor_overlap_and_excludes_old_test(self):
        root=Path(__file__).resolve().parents[2]
        p=make_plan(read_json(root/'cache/full/manifest.json'))
        seen=[]
        for f in p['folds']:
            sets=[set(f[k+'_actors']) for k in ['train','inner','outer']]
            self.assertFalse(sets[0]&sets[1] or sets[0]&sets[2] or sets[1]&sets[2])
            self.assertEqual(len(set.union(*sets)),73);seen+=f['outer_actors']
            self.assertEqual(len([r for r in f['rows'] if r['role']=='outer']),sum(r['actor'] in sets[2] for r in f['rows']))
        self.assertEqual(len(seen),73);self.assertEqual(len(set(seen)),73)
        self.assertFalse(set(seen)&set(p['old_test_actors_excluded']))
        self.assertEqual(len(p['folds'][0]['rows']),5967)

    def test_pca_cannot_see_inner_or_outer_values(self):
        with tempfile.TemporaryDirectory() as td:
            args,p=fixture(td);f=p['plan']['folds'][0]
            a=fit_train_pca(args.cache,f,8,600)
            for r in f['rows']:
                if r['role']!='train':atomic_npz(Path(args.cache)/'raw'/(r['name']+'.npz'),h=np.full((12,32),100000.,dtype=np.float32))
            b=fit_train_pca(args.cache,f,8,600)
            np.testing.assert_array_equal(a['mean'],b['mean']);np.testing.assert_array_equal(a['components'],b['components'])
            self.assertEqual(set(a['train_names']),{r['name'] for r in f['rows'] if r['role']=='train'})

    def test_schedule_preserves_initial_adaptation_then_noise_decay(self):
        cfg=dict(hard_initial_epochs=10,hard_anneal_epochs=10)
        self.assertEqual(schedule('L_ALIGN',0,cfg),(1.,2.))
        self.assertEqual(schedule('L_ALIGN',9,cfg),(1.,.5))
        self.assertEqual(schedule('L_ALIGN',10,cfg),(1.,.5))
        self.assertEqual(schedule('L_ALIGN',19,cfg),(0.,.5))
        self.assertEqual(schedule('L_ALIGN',29,cfg),(0.,.5))

    def test_raw_audit_requires_original_dimension_and_metadata(self):
        with tempfile.TemporaryDirectory() as td:
            args,p=fixture(td);manifest=dict(config=dict(purpose='SYNTHETIC_RAW_METADATA_TEST'))
            for r in p['plan']['folds'][0]['rows']:
                atomic_npz(Path(args.cache)/'raw'/(r['name']+'.npz'),h=np.zeros((5,768),dtype=np.float16),
                    audio_sha256=r['audio_sha256'],config_hash=signature(manifest['config']))
            a=audit_raw(args.cache,manifest,p['plan']);self.assertEqual(a['n'],108);self.assertEqual(a['raw_dim'],768)
            r=p['plan']['folds'][0]['rows'][0]
            atomic_npz(Path(args.cache)/'raw'/(r['name']+'.npz'),h=np.zeros((5,768),dtype=np.float16),
                audio_sha256=r['audio_sha256'],config_hash='stale')
            with self.assertRaises(ValueError):audit_raw(args.cache,manifest,p['plan'])

    def test_resume_exact_and_outer_dataset_rejected_by_trainer(self):
        with tempfile.TemporaryDirectory() as td:
            args,p=fixture(td);out=Path(args.out);f=p['plan']['folds'][0];cfg=p['config'];fd=out/'cache'
            self.assertTrue(prepare_fold(args.cache,fd,f,cfg,p['raw_audit']))
            tr=FoldFrames(fd,f,'train');inner=FoldFrames(fd,f,'inner');outer=FoldFrames(fd,f,'outer')
            provenance=read_json(fd/'prepared.json');sig=signature(p);dev=torch.device('cpu')
            with self.assertRaises(ValueError):train_one(tr,outer,out/'forbidden','WARMUP',23,0,cfg,provenance,dev,sig)
            warmup=out/'parent'
            self.assertTrue(train_one(tr,inner,warmup,'WARMUP',23,0,cfg,provenance,dev,sig))
            warmup_resumed=out/'parent_resumed'
            self.assertFalse(train_one(tr,inner,warmup_resumed,'WARMUP',23,0,cfg,provenance,dev,sig,max_epochs_this_call=1))
            self.assertTrue(train_one(tr,inner,warmup_resumed,'WARMUP',23,0,cfg,provenance,dev,sig))
            ca=torch.load(warmup/'final.pt',map_location='cpu',weights_only=False)
            cb=torch.load(warmup_resumed/'final.pt',map_location='cpu',weights_only=False)
            for key in ca['student_state']:self.assertTrue(torch.equal(ca['student_state'][key],cb['student_state'][key]))
            original=digest(warmup/'best.pt')
            a=out/'full';b=out/'resumed'
            self.assertTrue(train_one(tr,inner,a,'L_ALIGN',23,0,cfg,provenance,dev,sig,warmup))
            self.assertFalse(train_one(tr,inner,b,'L_ALIGN',23,0,cfg,provenance,dev,sig,warmup,max_epochs_this_call=1))
            self.assertTrue(train_one(tr,inner,b,'L_ALIGN',23,0,cfg,provenance,dev,sig,warmup))
            for endpoint in ['best','final']:
                ca=torch.load(a/(endpoint+'.pt'),map_location='cpu',weights_only=False)
                cb=torch.load(b/(endpoint+'.pt'),map_location='cpu',weights_only=False)
                for key in ca['student_state']:self.assertTrue(torch.equal(ca['student_state'][key],cb['student_state'][key]))
            self.assertEqual(read_json(a/'history.json'),read_json(b/'history.json'))
            self.assertEqual(digest(warmup/'best.pt'),original)
            changed=copy.deepcopy(cfg);changed['adapt_lr']=.0002
            with self.assertRaises(ValueError):train_one(tr,inner,b,'L_ALIGN',23,0,changed,provenance,dev,sig,warmup)

    def test_full_synthetic_pipeline_and_outer_gate(self):
        from experiments.cross_actor_round4.reporting import summarize
        with tempfile.TemporaryDirectory() as td:
            args,p=fixture(td)
            with self.assertRaises(ValueError):evaluate_all(args,p)
            self.assertFalse((Path(args.out)/'outer_gate.json').exists())
            self.assertTrue(execute(args,p,time.monotonic()+60))
            s=summarize(args.out)
            self.assertTrue(s['complete']);self.assertEqual(s['warmup_completed'],3)
            self.assertEqual(s['branches_completed'],9);self.assertEqual(s['outer_evaluations_completed'],18)
            for method in METHODS:
                with np.load(Path(args.out)/'oof'/f'{method}_s23_best.npz') as a:
                    self.assertEqual(len(a['names']),108);self.assertEqual(len(set(a['names'])),108)
                    self.assertEqual(len(set(a['actors'])),18)
                    self.assertEqual(set(a['fold']),{0,1,2})
            # Repeat with completed runs: all hashes/outer gate remain stable.
            gate=read_json(Path(args.out)/'outer_gate.json')
            self.assertTrue(execute(args,p,time.monotonic()+60))
            self.assertEqual(gate,read_json(Path(args.out)/'outer_gate.json'))


if __name__=='__main__':unittest.main()
