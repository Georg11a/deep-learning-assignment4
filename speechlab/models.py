import math

import torch
from torch import nn
import torch.nn.functional as F


class ClassReadout(nn.Module):
    def __init__(self,d):
        super().__init__();self.queries=nn.Parameter(torch.randn(6,d)*.02)
        self.weights=nn.Parameter(torch.randn(6,d)*.02);self.bias=nn.Parameter(torch.zeros(6))

    def forward(self,z):
        r=torch.softmax(torch.einsum('cd,bkd->bck',self.queries,z)/math.sqrt(z.shape[-1]),dim=-1)
        pooled=torch.einsum('bck,bkd->bcd',r,z)
        return (pooled*self.weights[None]).sum(-1)+self.bias,r


def positions(mask):
    # Relative time positions use each utterance's valid length, not padded batch length.
    n=mask.sum(1).clamp_min(1)
    return torch.arange(mask.shape[1],device=mask.device)[None]/n[:,None]


class SpeechModel(nn.Module):
    def __init__(self,dim,kind='slots',k=4,dropout=.2):
        super().__init__();self.dim=dim;self.kind=kind;self.k=k
        self.project=nn.Sequential(nn.Linear(dim,dim),nn.GELU(),nn.Dropout(dropout))
        self.pos=nn.Linear(2,dim,bias=False)
        if kind in ('mean','attention'):
            self.score=nn.Linear(dim,1);self.classifier=nn.Linear(dim,6)
        else:
            self.queries=nn.Parameter(torch.randn(k,dim)*.02)
            self.norm=nn.LayerNorm(dim);self.readout=ClassReadout(dim)
            if kind=='recurrent':self.cell=nn.GRUCell(dim,dim)

    def features(self,h,mask):
        t=positions(mask)
        pos=self.pos(torch.stack([torch.sin(2*math.pi*t),torch.cos(2*math.pi*t)],-1))
        return self.project(h)+pos

    def classify_slots(self,z):return self.readout(z)

    def forward(self,h,mask):
        v=self.features(h,mask)
        if self.kind in ('mean','attention'):
            a=mask.float()/mask.sum(1,keepdim=True) if self.kind=='mean' else torch.softmax(self.score(v).squeeze(-1).masked_fill(~mask,-1e9),-1)
            z=(a[:,:,None]*v).sum(1)
            return dict(logits=self.classifier(z),z=z[:,None],frame_attention=a[:,None],readout=None)
        if self.kind=='slots':
            scores=torch.einsum('kd,btd->bkt',self.queries,v)/math.sqrt(self.dim)
            a=torch.softmax(scores.masked_fill(~mask[:,None],-1e9),-1)
            z=self.norm(torch.einsum('bkt,btd->bkd',a,v)+self.queries[None])
        else:
            state=torch.zeros(len(h),self.dim,device=h.device);zs=[];ats=[]
            for i in range(self.k):
                scores=torch.einsum('bd,btd->bt',state+self.queries[i],v)/math.sqrt(self.dim)
                at=torch.softmax(scores.masked_fill(~mask,-1e9),-1)
                state=self.cell((at[:,:,None]*v).sum(1),state)
                zs.append(self.norm(state));ats.append(at)
            z=torch.stack(zs,1);a=torch.stack(ats,1)
        logits,r=self.readout(z)
        return dict(logits=logits,z=z,frame_attention=a,readout=r)

    def rollout(self,h,mask,actions=None,answer=None,greedy=False):
        """Discrete frame-location policy. All actions are saved for exact policy replay."""
        if self.kind!='recurrent':raise ValueError('RL requires recurrent model')
        v=self.features(h,mask);state=torch.zeros(len(h),self.dim,device=h.device)
        zs=[];ats=[];chosen=[];logs=[];entropy=[];distributions=[]
        for i in range(self.k):
            scores=torch.einsum('bd,btd->bt',state+self.queries[i],v)/math.sqrt(self.dim)
            dist=torch.distributions.Categorical(logits=scores.masked_fill(~mask,-1e9))
            action=actions[:,i] if actions is not None else (scores.masked_fill(~mask,-1e9).argmax(-1) if greedy else dist.sample())
            take=v[torch.arange(len(h),device=h.device),action]
            state=self.cell(take,state);zs.append(self.norm(state));ats.append(dist.probs)
            chosen.append(action);logs.append(dist.log_prob(action));entropy.append(dist.entropy());distributions.append(dist.probs)
        z=torch.stack(zs,1);logits,r=self.readout(z);dist=torch.distributions.Categorical(logits=logits)
        ans=answer if answer is not None else (logits.argmax(-1) if greedy else dist.sample())
        logs.append(dist.log_prob(ans));entropy.append(dist.entropy());distributions.append(dist.probs)
        return dict(logits=logits,z=z,readout=r,frame_attention=torch.stack(ats,1),
                    actions=torch.stack(chosen,1),answer=ans,log_probs=torch.stack(logs,1),
                    entropy=torch.stack(entropy,1),distributions=distributions)


def evidence_loss(output,positive,negative,valid,y,margin=.2,routing='uniform',eta=.5):
    z=F.normalize(output['z'],dim=-1);pos=F.normalize(positive.detach(),dim=-1)
    neg=F.normalize(negative.detach(),dim=-1)
    simpos=torch.einsum('bkd,bd->bk',z,pos)
    simneg=torch.einsum('bkd,bnd->bkn',z,neg).masked_fill(~valid[:,None],-1e4).max(-1).values
    eligible=valid.any(1)
    k=z.shape[1];w=torch.full_like(simpos,1/k)
    if routing=='contrast':
        r=output['readout'];wrong=output['logits'].detach().clone()
        wrong[torch.arange(len(y),device=y.device),y]=-1e9;wrong=wrong.argmax(1)
        gamma=(r[torch.arange(len(y),device=y.device),y]-r[torch.arange(len(y),device=y.device),wrong]).clamp_min(0)
        w=eta/k+(1-eta)*gamma
        w=w/w.sum(1,keepdim=True).clamp_min(1e-8) # mass matched to uniform baseline
    per=(w.detach()*F.relu(margin-simpos+simneg)).sum(1)
    loss=(per*eligible).sum()/eligible.sum().clamp_min(1)
    return loss,dict(eligible_fraction=float(eligible.float().mean().detach()))
