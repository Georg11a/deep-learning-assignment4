"""Audit uploaded cross-actor artifacts without training or outer-set tuning."""
import csv,json,sys,tempfile
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from speechlab.common import read_json,digest,signature,write_json
from speechlab.metrics import metrics
from experiments.cross_actor_round4.data import make_plan
from experiments.cross_actor_round4.engine import METHODS,schedule
from experiments.cross_actor_round4.reporting import summarize
I=ROOT/'verification/imports/round4_20261128_024358';R=I/'runs/round4_cross_actor_v1'
P=read_json(R/'protocol.json');cfg=P['config'];sig=signature(P)
assert not P['smoke'] and not P['old_test_evaluated'] and not P['outer_used_for_training_or_selection']
assert cfg==read_json(ROOT/'experiments/cross_actor_round4/config.json')
assert P['plan']==make_plan(read_json(ROOT/'cache/full/manifest.json'))
assert signature(P['raw_audit']['raw_sha256'])==P['raw_audit']['raw_fingerprint']
for name,sha in P['code_hashes'].items():
    assert digest(ROOT/name)==sha,name
    if (I/name).exists():assert digest(I/name)==sha,name
def eq(a,b,label,tol=2e-6):
    if isinstance(a,dict):
        assert set(a)==set(b),label
        for k in a:eq(a[k],b[k],label+'/'+k,tol)
    elif isinstance(a,(list,tuple)):
        assert len(a)==len(b),label
        for i,(x,z) in enumerate(zip(a,b)):eq(x,z,label+'/'+str(i),tol)
    elif isinstance(a,(float,int,np.number)):assert abs(a-b)<=tol,(label,a,b)
    else:assert a==b,(label,a,b)
count=0;epochs=0;checkpoints=0;selected=[];pca_audit=[];oof_extra=[]
for fold in P['plan']['folds']:
    f=fold['fold'];fd=R/'fold_cache'/f'fold{f}'
    prep=read_json(fd/'prepared.json');pi=read_json(fd/'pca_info.json')
    assert digest(fd/'pca.npz')==prep['pca_sha256']==pi['sha256']
    assert pi['fit_role']=='train' and pi['train_actors']==fold['train_actors']
    assert signature(prep['frame_sha256'])==prep['frame_fingerprint']
    assert set(prep['frame_sha256'])=={r['name'] for r in fold['rows']}
    ident=signature(dict(fold=fold,dim=cfg['dim'],max_frames=cfg['pca_max_frames'],raw_fingerprint=P['raw_audit']['raw_fingerprint']))
    assert prep['identity']==pi['identity']==ident
    with np.load(fd/'pca.npz',allow_pickle=False) as a:
        assert a['components'].shape==(256,768)
        assert set(a['train_names'])=={r['name'] for r in fold['rows'] if r['role']=='train'}
        assert list(a['train_actors'])==fold['train_actors']
        for k in ['mean','components','explained_variance']:assert np.isfinite(a[k]).all()
        assert int(a['n_fit_frames'])==pi['n_fit_frames']
    pca_audit.append(dict(fold=f,train=len(fold['train_actors']),inner=len(fold['inner_actors']),outer=len(fold['outer_actors']),fit_frames=pi['n_fit_frames'],sha256=pi['sha256']))
    for seed in cfg['seeds']:
        parent=R/f'fold{f}'/f'seed{seed}'/'WARMUP'
        for method in ['WARMUP']+METHODS:
            d=R/f'fold{f}'/f'seed{seed}'/method;c=read_json(d/'config.json');info=read_json(d/'run_info.json');h=read_json(d/'history.json')
            assert c['config']==cfg and c['suite_signature']==sig and info['run_signature']==signature(c)
            assert info['complete'] and not c['outer_used_for_training_or_selection'] and not info['outer_used_for_training_or_selection']
            assert c['fold_provenance']['prepared_sha256']==digest(fd/'prepared.json')
            assert c['fold_provenance']['pca_sha256']==digest(fd/'pca.npz')
            for role in ['train','inner','outer']:assert c['fold_provenance'][role+'_actors']==fold[role+'_actors']
            n=40 if method=='WARMUP' else 30
            assert [x['epoch'] for x in h]==list(range(1,n+1));epochs+=n
            scores=[(x['epoch'],x['inner_f1']) for x in h]
            if method!='WARMUP':
                assert c['parent_sha256']==info['parent_sha256']==digest(parent/'best.pt')
                scores.insert(0,(0,read_json(d/'inner_initial/evaluation.json')['metrics']['macro_f1']))
            else:assert c['parent_sha256'] is None
            be,bf=max(scores,key=lambda t:(t[1],-t[0]));assert be==info['best_epoch'];eq(bf,info['best_inner_f1'],'selected score')
            for row in h:
                ns,tau=schedule(method,row['epoch']-1,cfg);eq(ns,row['noise_scale'],'noise');eq(tau,row['tau'],'tau')
            for ep in ['best','final']:
                assert digest(d/(ep+'.pt'))==info[ep+'_sha256'];checkpoints+=1
                ev=read_json(d/('inner_'+ep)/'evaluation.json')
                eq(ev['metrics']['macro_f1'],bf if ep=='best' else h[-1]['inner_f1'],'inner endpoint')
            selected.append(dict(fold=f,seed=seed,method=method,best_epoch=be,inner_f1=bf))
            for path in d.rglob('predictions.npz'):
                role='outer' if path.parent.name.startswith('outer') else 'inner'
                expected=[r for r in fold['rows'] if r['role']==role]
                with np.load(path,allow_pickle=False) as a:z={k:a[k].copy() for k in a.files}
                for k,col in [('names','name'),('y','y'),('actors','actor')]:assert np.array_equal(z[k],[r[col] for r in expected]),str(path)
                assert z['prob'].shape==(len(expected),6) and np.isfinite(z['prob']).all() and (z['prob']>=0).all()
                np.testing.assert_allclose(z['prob'].sum(1),1,atol=2e-6)
                ev=read_json(path.parent/'evaluation.json');assert digest(path)==ev['prediction_sha256']
                eq(metrics(z['prob'],z['y']),ev['metrics'],str(path));count+=1
# Rebuild OOF predictions and summary tables in an isolated temporary tree.
tables={};maxdiff={}
with tempfile.TemporaryDirectory(prefix='round4-audit-') as td:
    t=Path(td)
    for name in ['protocol.json','outer_gate.json']:(t/name).write_bytes((R/name).read_bytes())
    for f in range(3):(t/f'fold{f}').symlink_to(R/f'fold{f}',target_is_directory=True)
    s=summarize(t);assert s==read_json(R/'summary/status.json')
    for path in (t/'summary').glob('*.csv'):
        with open(path) as f:aa=list(csv.DictReader(f))
        with open(R/'summary'/path.name) as f:bb=list(csv.DictReader(f))
        assert len(aa)==len(bb);tables[path.name]=len(aa);maxdiff[path.name]=0.
        for x,z in zip(aa,bb):
            assert set(x)==set(z)
            for k in x:
                try:a,b=float(x[k]),float(z[k])
                except (ValueError,TypeError):assert x[k]==z[k]
                else:
                    eq(a,b,path.name+'/'+k,2e-6 if 'nll' in k else 1e-10)
                    maxdiff[path.name]=max(maxdiff[path.name],abs(a-b))
    assert (t/'summary/RUN_REPORT.md').read_bytes()==(R/'summary/RUN_REPORT.md').read_bytes()
    for path in (t/'oof').glob('*.npz'):
        with np.load(path) as a,np.load(R/'oof'/path.name) as b:
            for k in a.files:np.testing.assert_array_equal(a[k],b[k])
            m=metrics(a['prob'],a['y']);oof_extra.append(dict(file=path.name,ece=m['ece_10_bins'],recall=m['recall']))
result=dict(status='PASS',archive_sha256=digest('/Users/georgia/Downloads/hw4-round4-cross-actor-results-20261128_024358UTC.zip'),
    runs=36,epochs=epochs,checkpoints_checked=checkpoints,prediction_sets_recomputed=count,oof_arrays_rebuilt=18,
    source_matches_release=True,fold_pca_audit=pca_audit,selection_checked=selected,tables_recomputed=tables,max_table_numeric_difference=maxdiff,oof_extra=oof_extra,
    limits='Recomputed saved predictions, OOF arrays, selections, tables and conditional actor intervals. Raw 768-dimensional features and optimizer checkpoints are not in the archive: PCA fitting was checked through saved train names, hashes and source, not independently refitted. No neural inference replay performed. Fixed-fold exploratory replication, not independent confirmatory data.')
write_json(ROOT/'verification/round4_audit.json',result)
print('PASS',json.dumps({k:result[k] for k in ['runs','epochs','checkpoints_checked','prediction_sets_recomputed','oof_arrays_rebuilt','tables_recomputed']}))
for method in ['WARMUP']+METHODS:
    print(method,'best epochs',[r['best_epoch'] for r in selected if r['method']==method])
    if method!='WARMUP':
        q=[z for z in oof_extra if z['file'].startswith(method+'_') and z['file'].endswith('_best.npz')]
        print('ECE',np.mean([z['ece'] for z in q]),'recall',{k:float(np.mean([z['recall'][k] for z in q])) for k in q[0]['recall']})
