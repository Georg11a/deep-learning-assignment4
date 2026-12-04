from pathlib import Path

import numpy as np
import torch

from .common import read_json,signature
from .features import Extractor,project
from .train import load_checkpoint


def cache_for_checkpoint(ck,root):
    for path in Path(root).glob('*/pca_info.json'):
        cache=path.parent
        if not (cache/'manifest.json').exists():continue
        m=read_json(cache/'manifest.json');p=read_json(path)
        ident=signature(dict(config=m['config'],pca=p,rows=[(r['name'],r['audio_sha256']) for r in m['rows']]))
        if ident==ck['cache_identity']:return cache
    raise FileNotFoundError('Matching feature cache / PCA is missing. Copy the cache with the checkpoint.')


class Predictor:
    def __init__(self,checkpoint,cache_root='cache',device='cpu'):
        self.model,self.ck=load_checkpoint(checkpoint,device)
        self.cache=cache_for_checkpoint(self.ck,cache_root)
        self.manifest=read_json(self.cache/'manifest.json');cfg=self.manifest['config']
        self.extractor=Extractor(cfg['model'],cfg['revision'],cfg['layer'],device)
        with np.load(self.cache/'pca.npz') as d:self.pca={k:d[k].copy() for k in ['mean','components']}
        self.device=device

    @torch.no_grad()
    def __call__(self,y):
        if len(y)<2400:raise ValueError('Please provide at least 0.15 seconds of audio.')
        if len(y)>16000*30:raise ValueError('Please use an audio clip of at most 30 seconds.')
        if not np.isfinite(y).all() or np.sqrt(np.mean(y**2))<1e-6:raise ValueError('The clip is silent or invalid.')
        h,t,info=self.extractor.waveform(y)
        h=project(h.astype(np.float16),self.pca).astype(np.float16).astype(np.float32)
        x=torch.tensor(h,device=self.device)[None];mask=torch.ones(x.shape[:2],dtype=torch.bool,device=self.device)
        hard=self.ck.get('inference')=='hard'
        out=self.model.rollout(x,mask,greedy=True) if hard else self.model(x,mask)
        a=out['frame_attention'][0].cpu().numpy()
        if hard:a=np.eye(len(h),dtype=np.float32)[out['actions'][0].cpu().numpy()]
        return dict(prob=out['logits'].softmax(-1)[0].cpu().numpy(),attention=a,times=t,info=info)
