"""Fixed-prefix action imitation versus top-one margin; not gradients through argmax."""
import math
import torch
import torch.nn.functional as F

def prefix_logits(model,h,mask,actions,temperature=.1):
    # With fixed actions and frozen encoder/GRU, prefix states do not depend on queries.
    with torch.no_grad():
        v=model.features(h,mask);state=h.new_zeros(len(h),model.dim);states=[]
        for k in range(4):
            states.append(state)
            state=model.cell(v[torch.arange(len(h),device=h.device),actions[:,k]],state)
        states=torch.stack(states,1)
    return (torch.einsum('bkd,btd->bkt',states+model.queries[None],v)/(math.sqrt(model.dim)*temperature)).masked_fill(~mask[:,None,:],-1e9)

def action_terms(logits,actions,margin):
    target=logits.gather(2,actions[:,:,None]).squeeze(2)
    competitors=logits.scatter(2,actions[:,:,None],-1e9).max(2).values
    hinge=(margin+competitors-target).clamp_min(0)
    ce=F.cross_entropy(logits.flatten(0,1),actions.flatten(),reduction='none').view_as(actions)
    return ce,hinge

def objective(model,reference,h,mask,actions,eligible,method,cfg):
    logits=prefix_logits(model,h,mask,actions,cfg['temperature'])
    with torch.no_grad():ref=prefix_logits(reference,h,mask,actions,cfg['temperature'])
    ce,hinge=action_terms(logits,actions,cfg['margin']);w=eligible.float()
    if method not in ['IMITATE','RANK']:raise ValueError(method)
    term=ce if method=='IMITATE' else hinge
    supervised=(term.mean(1)*w).sum()/w.sum().clamp_min(1)
    lp=logits.log_softmax(2);lq=ref.log_softmax(2)
    kl=(lp.exp()*(lp-lq)).sum(2).mean()
    loss=supervised+cfg['kl_weight']*kl
    return loss,dict(action_loss=float(supervised.detach()),kl=float(kl.detach()),eligible_fraction=float(w.mean()))

def choose_targets(probs,y):
    """0=unsupported; 1=preserve correct greedy; 2=correct sampled rescue. TRAIN only."""
    correct=probs.argmax(2)==y[:,None]
    gold=probs.gather(2,y[:,None,None].expand(-1,probs.shape[1],1)).squeeze(2)
    index=gold.masked_fill(~correct,-1).argmax(1)
    index=torch.where(correct[:,0],torch.zeros_like(index),index)
    eligible=correct.any(1);index=torch.where(eligible,index,torch.zeros_like(index))
    kind=torch.where(correct[:,0],torch.ones_like(index),torch.where(eligible,torch.full_like(index,2),torch.zeros_like(index)))
    return index,kind
