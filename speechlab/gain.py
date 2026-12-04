"""Re-extract SSL and HW3 acoustic features after waveform gain, without clipping."""
import argparse
from pathlib import Path

import numpy as np
import torch

from .common import read_json,write_json
from .features import Extractor,load_audio,project
from vendor.hw3.features import extract as acoustic_extract


def build(cache,audio,split,dev):
    cache=Path(cache);manifest=read_json(cache/'manifest.json');cfg=manifest['config']
    ex=Extractor(cfg['model'],cfg['revision'],cfg['layer'],dev);pca=np.load(cache/'pca.npz')
    rows=[r for r in manifest['rows'] if r['split']==split]
    for i,r in enumerate(rows):
        # Save fresh clean too, to avoid mixing an old extraction path with new gain conditions.
        y=load_audio(Path(audio)/(r['name']+'.wav'))
        for db in [0,-6,6]:
            dest=cache/f'gain_{db}'/(r['name']+'.npz');dest.parent.mkdir(exist_ok=True)
            if dest.exists():continue
            yy=y*10**(db/20);h,t,info=ex.waveform(yy)
            np.savez(dest,h=project(h.astype(np.float16),pca).astype(np.float16),times=t,
                     acoustic=acoustic_extract(yy),peak=info['peak'])
        if (i+1)%20==0:print('gain',i+1,'/',len(rows),flush=True)
    write_json(cache/f'gain_{split}_info.json',dict(n=len(rows),db=[0,-6,6],clipping=False,
                   baseline_f0='recomputed; differs from HW3 frozen-F0 diagnostic'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--cache',required=True);p.add_argument('--audio',required=True)
    p.add_argument('--split',choices=['val','test'],default='test');p.add_argument('--device',default='auto')
    a=p.parse_args();torch.set_num_threads(4);build(a.cache,a.audio,a.split,a.device)
