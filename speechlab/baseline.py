"""Load the user's actual HW3 B/C weights; do not relabel a retrained model as HW3."""
import numpy as np
import torch
from torch import nn

from .common import ROOT
from vendor.hw3.pooled import PooledSegmentModel
from vendor.hw3.baseline_model import SegmentMLP
from vendor.hw3 import features


class LevelModel(SegmentMLP):
    def __init__(self):
        super().__init__(88,dropout=.5)
        self.level_net=nn.Sequential(nn.Linear(2,16,bias=False),nn.ReLU(),nn.Linear(16,6,bias=False))
        self.gate=nn.Linear(64,1)

    def forward(self,x):
        mu=x[:,:,[0,84]].mean(1);rel=x.clone();rel[:,:,[0,84]]-=mu[:,None]
        z=self.encoder(rel)
        return self.classify(z)+torch.sigmoid(self.gate(z.mean(1)))*self.level_net(mu)


def load(kind='B',seed=7):
    ck=torch.load(ROOT/f'assets/baselines/B_s{seed}.pt',map_location='cpu',weights_only=False)
    if kind=='B':
        m=PooledSegmentModel(88,k=8,pooling='concat_rel',level_idx=ck['level_idx']);m.load_state_dict(ck['state_dict'])
    else:
        m=LevelModel();m.load_state_dict(torch.load(ROOT/f'assets/baselines/C_s{seed}.pt',map_location='cpu',weights_only=True))
    return m.eval(),np.asarray(ck['mean']),np.asarray(ck['std'])


@torch.no_grad()
def predict_features(x,kind='B',seed=7):
    m,mean,std=load(kind,seed)
    return m(torch.tensor((x-mean)/std,dtype=torch.float32)).softmax(-1).numpy()


def predict_audio(y,kind='B',seed=7):
    return predict_features(features.extract(y)[None],kind,seed)[0]


def cached(names,kind='B',seed=7):
    with np.load(ROOT/'assets/baselines/features_K8.npz') as d:
        index={str(n).removesuffix('.wav'):i for i,n in enumerate(d['fname'])}
        x=d['X'][[index[n] for n in names]]
    return predict_features(x,kind,seed)
