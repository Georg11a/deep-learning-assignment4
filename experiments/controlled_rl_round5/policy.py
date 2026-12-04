"""Frame-only on-policy REINFORCE with a leave-one-out baseline."""
import math,hashlib
import torch
from speechlab.models import SpeechModel


def selector_only(model):
    model.eval()
    for p in model.parameters():p.requires_grad_(False)
    model.queries.requires_grad_(True)
    return model


def frozen_hash(model):
    h=hashlib.sha256()
    for k,v in sorted(model.state_dict().items()):
        if k!='queries':h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def rollout(model,h,mask,temperature=.1,greedy=False,actions=None):
    if temperature<=0:raise ValueError('Policy temperature must be positive')
    if model.kind!='recurrent' or model.k!=4 or (mask.sum(1)<4).any():raise ValueError('Requires four-step recurrent selector and at least four valid frames')
    v=model.features(h,mask);state=h.new_zeros(len(h),model.dim)
    zs=[];logs=[];dists=[];chosen=[];ent=[]
    for k in range(4):
        scores=torch.einsum('bd,btd->bt',state+model.queries[k],v)/math.sqrt(model.dim)
        logits=(scores/temperature).masked_fill(~mask,-1e9)
        dist=torch.distributions.Categorical(logits=logits)
        a=actions[:,k] if actions is not None else logits.argmax(-1) if greedy else dist.sample()
        take=v[torch.arange(len(h),device=h.device),a]
        state=model.cell(take,state);zs.append(model.norm(state));chosen.append(a)
        logs.append(dist.log_prob(a));dists.append(dist.probs);ent.append(dist.entropy())
    logits,_=model.readout(torch.stack(zs,1))
    return dict(logits=logits,actions=torch.stack(chosen,1),log_prob=torch.stack(logs,1).sum(1),
                distributions=torch.stack(dists,1),entropy=torch.stack(ent,1).mean())


def loo_advantage(rewards):
    g=rewards.shape[1]
    if g<2:raise ValueError('At least two trajectories required')
    return rewards-(rewards.sum(1,keepdim=True)-rewards)/(g-1)


def rl_objective(model,reference,h,mask,y,cfg):
    g=cfg['group'];hh=h.repeat_interleave(g,0);mm=mask.repeat_interleave(g,0)
    with torch.no_grad():
        sampled=rollout(model,hh,mm,cfg['temperature'])
        reward=(sampled['logits'].argmax(1)==y.repeat_interleave(g)).float().view(len(y),g)
        advantage=loo_advantage(reward).flatten()
        ref=rollout(reference,hh,mm,cfg['temperature'],actions=sampled['actions'])
    # One update per on-policy batch; no stale trajectories or PPO epochs.
    cur=rollout(model,hh,mm,cfg['temperature'],actions=sampled['actions'])
    policy=-(advantage.detach()*cur['log_prob']).mean()
    p=cur['distributions'];q=ref['distributions']
    kl=(p*(p.clamp_min(1e-9).log()-q.clamp_min(1e-9).log())).sum(-1).mean()
    loss=policy+cfg['kl_weight']*kl
    return loss,dict(reward=float(reward.mean()),zero_variance_groups=float((reward.max(1).values==reward.min(1).values).float().mean()),
                     policy_loss=float(policy.detach()),kl=float(kl.detach()),entropy=float(cur['entropy'].detach()))
