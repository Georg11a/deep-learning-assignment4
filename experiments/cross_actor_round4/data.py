"""Actor-disjoint folds and fold-specific PCA fitted on raw frozen SSL features."""
import hashlib
import time
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch
from sklearn.decomposition import PCA
from torch.utils.data import Dataset
from speechlab.common import read_json, write_json, digest, signature


def atomic_json(path, value):
    path=Path(path);temp=path.with_name(path.name+'.tmp');write_json(temp,value);temp.replace(path)


def atomic_npz(path, **values):
    path=Path(path);temp=path.with_name(path.name+'.tmp')
    with open(temp,'wb') as f:np.savez_compressed(f,**values)
    temp.replace(path)


def source_identity(manifest):
    return signature(dict(config=manifest['config'],rows=[{k:r[k] for k in ['name','actor','y','split','audio_sha256']} for r in manifest['rows']]))


def ranked(actors, salt):
    return sorted(actors,key=lambda a:hashlib.sha256((salt+':'+a).encode()).hexdigest())


def make_plan(manifest, smoke=False):
    eligible=[r for r in manifest['rows'] if r['split'] in ['train','val']]
    old_test=sorted({r['actor'] for r in manifest['rows'] if r['split']=='test'})
    actors=ranked(sorted({r['actor'] for r in eligible}),'cross_actor_20261127_outer')
    if smoke:
        actors=actors[:18]
        # One existing recording per actor and emotion; metadata only, no score selection.
        selected=[]
        for actor in actors:
            for label in range(6):
                candidates=sorted([r for r in eligible if r['actor']==actor and r['y']==label],key=lambda r:r['name'])
                if not candidates:raise ValueError('Missing emotion in smoke actor '+actor)
                selected.append(candidates[0])
        eligible=sorted(selected,key=lambda r:r['name'])
    else:eligible=sorted(eligible,key=lambda r:r['name'])
    folds=[]
    for i,outer in enumerate(np.array_split(np.array(actors),3)):
        outer=sorted(outer.tolist());remaining=set(actors)-set(outer)
        inner=sorted(ranked(remaining,f'cross_actor_20261127_inner_{i}')[:2 if smoke else 8])
        train=sorted(remaining-set(inner))
        roles={a:role for role,ids in [('train',train),('inner',inner),('outer',outer)] for a in ids}
        rows=[dict(r,role=roles[r['actor']],original_split=r['split']) for r in eligible]
        for role in ['train','inner','outer']:
            if {r['y'] for r in rows if r['role']==role}!=set(range(6)):raise ValueError('A fold role lacks an emotion')
        folds.append(dict(fold=i,train_actors=train,inner_actors=inner,outer_actors=outer,rows=rows))
    all_outer=[a for f in folds for a in f['outer_actors']]
    assert sorted(all_outer)==sorted(actors) and len(all_outer)==len(set(all_outer))
    assert not set(all_outer)&set(old_test)
    return dict(smoke=smoke,source_identity=source_identity(manifest),eligible_actors=sorted(actors),
                old_test_actors_excluded=old_test,folds=folds)


def audit_raw(cache, manifest, plan):
    cache=Path(cache);rows=plan['folds'][0]['rows'];hashes={};dims=set()
    missing=[r['name'] for r in rows if not (cache/'raw'/(r['name']+'.npz')).exists()]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} raw SSL files under {cache/'raw'}. Need original 768-dimensional WavLM features, not old PCA frames. Examples: {missing[:3]}")
    cfg_hash=signature(manifest['config'])
    for i,r in enumerate(rows):
        p=cache/'raw'/(r['name']+'.npz')
        with np.load(p,allow_pickle=False) as a:
            h=a['h'];dims.add(h.shape[1] if h.ndim==2 else -1)
            if h.ndim!=2 or len(h)<4 or not np.isfinite(h).all():raise ValueError('Invalid raw features: '+r['name'])
            if str(a['audio_sha256'])!=r['audio_sha256'] or str(a['config_hash'])!=cfg_hash:raise ValueError('Stale raw features: '+r['name'])
        hashes[r['name']]=digest(p)
        if (i+1)%1000==0:print(f'Raw audit {i+1}/{len(rows)}',flush=True)
    if dims!={768}:raise ValueError('Expected original 768-dimensional WavLM features, got '+str(dims))
    return dict(raw_sha256=hashes,raw_fingerprint=signature(hashes),raw_dim=768,n=len(rows))


def fit_train_pca(cache, fold, dim, max_frames):
    train=[r for r in fold['rows'] if r['role']=='train']
    assert {r['actor'] for r in train}==set(fold['train_actors'])
    assert not set(fold['train_actors'])&(set(fold['inner_actors'])|set(fold['outer_actors']))
    rng=np.random.default_rng(7+fold['fold']);per=max(1,max_frames//len(train));samples=[]
    for r in train:
        with np.load(Path(cache)/'raw'/(r['name']+'.npz'),allow_pickle=False) as a:
            h=a['h'].astype(np.float32)
        samples.append(h[rng.choice(len(h),min(per,len(h)),replace=False)])
    x=np.concatenate(samples)
    if dim>min(x.shape):raise ValueError('Insufficient PCA training frames')
    pca=PCA(n_components=dim,svd_solver='randomized',random_state=7+fold['fold']).fit(x)
    result=dict(mean=pca.mean_.astype(np.float32),components=pca.components_.astype(np.float32),
                explained_variance=pca.explained_variance_ratio_,train_names=np.array([r['name'] for r in train]),
                train_actors=np.array(fold['train_actors']),n_fit_frames=np.array(len(x)))
    if not all(np.isfinite(result[k]).all() for k in ['mean','components','explained_variance']):raise FloatingPointError('PCA nonfinite')
    return result


def prepare_fold(cache, dest, fold, cfg, raw_audit, deadline=float('inf')):
    dest=Path(dest);dest.mkdir(parents=True,exist_ok=True);frames=dest/'frames';frames.mkdir(exist_ok=True)
    ident=signature(dict(fold=fold,dim=cfg['dim'],max_frames=cfg['pca_max_frames'],raw_fingerprint=raw_audit['raw_fingerprint']))
    marker=dest/'prepared.json'
    if marker.exists():
        info=read_json(marker)
        if info['identity']!=ident or digest(dest/'pca.npz')!=info['pca_sha256']:raise ValueError('Prepared fold differs')
        for name,sha in info['frame_sha256'].items():
            if digest(frames/(name+'.npz'))!=sha:raise ValueError('Projected frame changed: '+name)
        return True
    if time.monotonic()>=deadline:return False
    pca_info=dest/'pca_info.json'
    if pca_info.exists():
        info=read_json(pca_info)
        if info['identity']!=ident or digest(dest/'pca.npz')!=info['sha256']:raise ValueError('PCA provenance mismatch')
    else:
        print(f"Fitting fold {fold['fold']} PCA on {len(fold['train_actors'])} TRAIN actors only",flush=True)
        p=fit_train_pca(cache,fold,cfg['dim'],cfg['pca_max_frames'])
        atomic_npz(dest/'pca.npz',**p)
        atomic_json(pca_info,dict(identity=ident,sha256=digest(dest/'pca.npz'),fit_role='train',
            train_actors=fold['train_actors'],n_fit_frames=int(p['n_fit_frames']),retained_variance=float(p['explained_variance'].sum())))
    with np.load(dest/'pca.npz',allow_pickle=False) as a:
        mean=torch.from_numpy(a['mean'].copy());components=torch.from_numpy(a['components'].copy())
        assert set(a['train_names'].tolist())=={r['name'] for r in fold['rows'] if r['role']=='train'}
    pca_sha=digest(dest/'pca.npz');hashes={}
    for i,r in enumerate(fold['rows']):
        if time.monotonic()>=deadline:return False
        path=frames/(r['name']+'.npz');raw_sha=raw_audit['raw_sha256'][r['name']]
        if path.exists():
            with np.load(path,allow_pickle=False) as a:
                if str(a['pca_sha256'])!=pca_sha or str(a['raw_sha256'])!=raw_sha:raise ValueError('Projected frame provenance mismatch')
        else:
            with np.load(Path(cache)/'raw'/(r['name']+'.npz'),allow_pickle=False) as a:h=torch.from_numpy(a['h'].astype(np.float32))
            z=(h-mean)@components.T
            if not torch.isfinite(z).all():raise FloatingPointError('Projection nonfinite')
            atomic_npz(path,h=z.numpy().astype(np.float16),pca_sha256=pca_sha,raw_sha256=raw_sha)
        hashes[r['name']]=digest(path)
        if (i+1)%1000==0:print(f"Fold {fold['fold']} projection {i+1}/{len(fold['rows'])}",flush=True)
    atomic_json(marker,dict(identity=ident,pca_sha256=pca_sha,frame_sha256=hashes,frame_fingerprint=signature(hashes),
        train_actors=fold['train_actors'],inner_actors=fold['inner_actors'],outer_actors=fold['outer_actors']))
    return True


class FoldFrames(Dataset):
    def __init__(self, folder, fold, role):
        if role not in ['train','inner','outer']:raise ValueError(role)
        self.folder=Path(folder);self.role=role
        self.rows=[r for r in fold['rows'] if r['role']==role]
        assert {r['actor'] for r in self.rows}==set(fold[role+'_actors'])
    def __len__(self):return len(self.rows)
    @lru_cache(maxsize=8192)
    def read(self,i):
        with np.load(self.folder/'frames'/(self.rows[i]['name']+'.npz'),allow_pickle=False) as a:h=a['h'].astype(np.float32)
        return torch.from_numpy(h)
    def __getitem__(self,i):return self.read(i),self.rows[i]
    def release(self):self.read.cache_clear()
