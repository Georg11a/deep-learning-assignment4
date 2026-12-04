"""Separate Gumbel noise amplitude from backward temperature; optional temporal coverage."""
import math
import torch
import torch.nn.functional as F
from experiments.hard_readout_round1.model import uniform_actions


def candidates(mask, step, k, coverage):
    if not coverage: return mask
    n=mask.sum(-1);t=torch.arange(mask.shape[1],device=mask.device)[None]
    lo=(step*n)//k;hi=((step+1)*n)//k
    return mask & (t>=lo[:,None]) & (t<hi[:,None])


def forward(model,h,mask,variant,training=False,noise_scale=0.,tau=.5,actions=None):
    if model.kind!='recurrent' or model.k!=4 or (mask.sum(-1)<4).any():raise ValueError('Requires four-step recurrent model and at least four valid frames.')
    coverage=variant=='L_COVER';v=model.features(h,mask);state=h.new_zeros(len(h),model.dim)
    zs=[];ats=[];chosen=[];gaps=[];ent=[];mass=[]
    if variant=='U_MORE' and actions is None:actions=uniform_actions(mask,model.k)
    for step in range(model.k):
        valid=candidates(mask,step,model.k,coverage)
        scores=torch.einsum('bd,btd->bt',state+model.queries[step],v)/math.sqrt(model.dim)
        scores=scores.masked_fill(~valid,-1e9);probs=scores.softmax(-1);ats.append(probs)
        n=valid.sum(-1);entropy=-(probs*probs.clamp_min(1e-9).log()).sum(-1)/n.float().log().clamp_min(1e-9)
        ent.append(entropy);mass.append(probs.max(-1).values)
        top=scores.topk(2,-1).values;gaps.append(torch.where(n>1,top[:,0]-top[:,1],torch.zeros_like(top[:,0])))
        if actions is not None:
            action=actions[:,step];take=v[torch.arange(len(h),device=h.device),action]
        elif training:
            if noise_scale==1.:
                # Exact round-one sampler for the extension control.
                weights=F.gumbel_softmax(scores,tau=tau,hard=True,dim=-1)
            else:
                noise=-torch.empty_like(scores,memory_format=torch.legacy_contiguous_format).exponential_().log() if noise_scale>0 else torch.zeros_like(scores)
                soft=((scores+noise_scale*noise)/tau).softmax(-1)
                hard=torch.zeros_like(soft).scatter_(1,soft.argmax(-1,keepdim=True),1.)
                weights=hard-soft.detach()+soft
            action=weights.argmax(-1);take=(weights[:,:,None]*v).sum(1)
        else:
            action=scores.argmax(-1);take=v[torch.arange(len(h),device=h.device),action]
        state=model.cell(take,state);zs.append(model.norm(state));chosen.append(action)
    z=torch.stack(zs,1);logits,readout=model.readout(z)
    return dict(logits=logits,z=z,actions=torch.stack(chosen,1),frame_attention=torch.stack(ats,1),
                entropy=torch.stack(ent,1),top1_mass=torch.stack(mass,1),score_gap=torch.stack(gaps,1),readout=readout)


def noise_at(variant,local_epoch,anneal_epochs):
    if variant=='U_MORE':return 0.
    if variant=='L_MORE':return 1.
    return max(0.,1.-local_epoch/max(1,anneal_epochs-1))
