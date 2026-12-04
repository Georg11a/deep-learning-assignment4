from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .common import read_json, signature


class Corpus(Dataset):
    def __init__(self, cache, split=None, evidence='dtw'):
        self.cache=Path(cache);self.manifest=read_json(self.cache/'manifest.json')
        self.all_rows=self.manifest['rows']
        self.rows=[r for r in self.all_rows if split is None or r['split']==split]
        self.evidence=evidence
        self.pca_info=read_json(self.cache/'pca_info.json')
        self.identity=signature(dict(config=self.manifest['config'],pca=self.pca_info,
                                      rows=[(r['name'],r['audio_sha256']) for r in self.all_rows]))
        self.dim=self.pca_info['dim']
        self.prototypes=[]
        for r in self.rows:
            h,w,_=self.record(r['name'])
            self.prototypes.append((h*w[:,None]).sum(0))
        self.prototypes=np.stack(self.prototypes)
        self.candidates=[]
        for r in self.rows:
            self.candidates.append(np.array([i for i,s in enumerate(self.rows)
                       if s['actor']==r['actor'] and s['sentence']==r['sentence'] and s['y']!=r['y']],dtype=int))

    @lru_cache(maxsize=128)
    def record(self,name):
        with np.load(self.cache/'frames'/f'{name}.npz') as d:
            h=d['h'].astype(np.float32);times=d['times'].copy()
        if self.evidence=='whole':
            w=np.ones(len(h),np.float32)/len(h)
        else:
            with np.load(self.cache/'evidence'/f'{name}.npz') as d:w=d['weights'].copy()
        if len(h)!=len(w) or not np.isfinite(h).all():raise ValueError('Invalid feature cache')
        return h,w,times

    def __len__(self):return len(self.rows)

    def __getitem__(self,i):
        r=self.rows[i];h,w,t=self.record(r['name'])
        return dict(h=h,w=w,y=r['y'],index=i,name=r['name'],times=t)

    def negative_bank(self, indices, mode, rng, count=8):
        bank=np.zeros((len(indices),count,self.dim),np.float32)
        valid=np.zeros((len(indices),count),bool)
        for b,i in enumerate(indices):
            if mode=='hard': candidates=self.candidates[i]
            elif mode=='random':candidates=np.array([j for j,r in enumerate(self.rows) if r['y']!=self.rows[i]['y']])
            else:raise ValueError(mode)
            if len(candidates):
                pick=rng.choice(candidates,size=min(count,len(candidates)),replace=False)
                bank[b,:len(pick)]=self.prototypes[pick];valid[b,:len(pick)]=True
        return bank,valid


def collate(items):
    n=max(len(x['h']) for x in items);d=items[0]['h'].shape[1]
    h=torch.zeros(len(items),n,d);mask=torch.zeros(len(items),n,dtype=torch.bool)
    w=torch.zeros(len(items),n)
    for i,x in enumerate(items):
        k=len(x['h']);h[i,:k]=torch.from_numpy(x['h']);mask[i,:k]=True;w[i,:k]=torch.from_numpy(x['w'])
    return dict(h=h,mask=mask,w=w,y=torch.tensor([x['y'] for x in items]),
                index=[x['index'] for x in items],name=[x['name'] for x in items])
