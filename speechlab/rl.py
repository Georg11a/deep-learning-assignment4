"""GRPO-inspired discrete evidence selection, NOT an exact ReaLVR reproduction.

Actions: frame locations followed by a sampled class. Group-normalized terminal accuracy
reward; clipped per-action policy ratio; exact categorical KL to frozen SFT reference
on the same action prefixes. Evidence branch uses a differentiable SOFT recurrence.
"""
import argparse
import copy
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .common import code_hashes,device,seed_all,versions,write_json
from .data import Corpus,collate
from .metrics import metrics
from .train import batch_device,evidence_for_batch,load_checkpoint,predict,save_checkpoint


def advantages(rewards):
    return (rewards-rewards.mean(1,keepdim=True))/(rewards.std(1,keepdim=True,unbiased=False)+1e-6)


def clipped_loss(new_log,old_log,adv,clip=.2):
    ratio=(new_log-old_log).exp()
    return -torch.minimum(ratio*adv[:,None],ratio.clamp(1-clip,1+clip)*adv[:,None]).mean()


def run(args):
    seed_all(args.seed);dev=device(args.device);rng=np.random.default_rng(args.seed)
    out=Path(args.out)
    if out.exists():raise FileExistsError(f'Preserving {out}')
    out.mkdir(parents=True)
    model,ck=load_checkpoint(args.init,dev)
    if model.kind!='recurrent':raise ValueError('Initialize from a supervised recurrent checkpoint')
    ref=copy.deepcopy(model).eval()
    for p in ref.parameters():p.requires_grad_(False)
    cfg=dict(ck['config'],seed=args.seed,kind='recurrent',lambda_ev=args.lambda_ev,routing='uniform',
             negatives='hard',group=args.group,policy_epochs=2,lr=args.lr,kl=args.kl,clip=.2,
             stage='rl',epochs=args.epochs)
    tr=Corpus(args.cache,'train');val=Corpus(args.cache,'val')
    if ck['cache_identity']!=tr.identity:raise ValueError('Initialization/cache mismatch')
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr)
    history=[];start=time.time();best=-1
    write_json(out/'config.json',cfg)
    # Evaluate hard-policy initial state explicitly; do not silently replace this baseline with soft SFT.
    p,y,n=predict(model,val,dev,hard=True);write_json(out/'initial_hard_val_metrics.json',metrics(p,y))
    for ep in range(args.epochs):
        logs=[]
        for b in DataLoader(tr,batch_size=args.batch_size,shuffle=True,collate_fn=collate):
            b=batch_device(b,dev);g=args.group;bs=len(b['y'])
            h=b['h'].repeat_interleave(g,0);mask=b['mask'].repeat_interleave(g,0)
            target=b['y'].repeat_interleave(g,0)
            # eval disables dropout during both rollout and replay while preserving gradients.
            model.eval()
            with torch.no_grad():
                old=model.rollout(h,mask)
                reward=(old['answer']==target).float().view(bs,g)
                adv=advantages(reward).reshape(-1)
                ref_out=ref.rollout(h,mask,old['actions'],old['answer'])
            for _ in range(2):
                cur=model.rollout(h,mask,old['actions'],old['answer'])
                policy=clipped_loss(cur['log_probs'],old['log_probs'],adv)
                kl=torch.stack([(a*(a.clamp_min(1e-9).log()-q.clamp_min(1e-9).log())).sum(-1)
                                 for a,q in zip(cur['distributions'],ref_out['distributions'])],1).mean()
                ev=policy*0
                if args.lambda_ev:
                    soft=model(b['h'],b['mask']);ev,_=evidence_for_batch(soft,b,tr,cfg,rng,dev)
                loss=policy+args.kl*kl+args.lambda_ev*ev
                opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
            logs.append([float(reward.mean()),float((reward.std(1,unbiased=False)==0).float().mean()),
                         policy.item(),kl.item(),ev.item()])
        p,y,n=predict(model,val,dev,hard=True);m=metrics(p,y);avg=np.mean(logs,0)
        row=dict(epoch=ep+1,reward=float(avg[0]),zero_variance_groups=float(avg[1]),policy_loss=float(avg[2]),
                 kl=float(avg[3]),evidence=float(avg[4]),val_macro_f1=m['macro_f1'],val_accuracy=m['accuracy'])
        history.append(row);write_json(out/'history.json',history);print(row,flush=True)
        if m['macro_f1']>best:
            best=m['macro_f1'];save_checkpoint(out/'best.pt',model,cfg,tr,history,dict(stage='rl',inference='hard'))
            write_json(out/'val_metrics.json',m)
    write_json(out/'run_info.json',dict(device=str(dev),versions=versions(),code_hashes=code_hashes(),seconds=time.time()-start,
               purpose=tr.manifest['purpose'],cache_identity=tr.identity,initial_checkpoint=str(args.init),
               parameters=sum(p.numel() for p in model.parameters()),selection='validation macro-F1, greedy hard policy'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--cache',required=True);p.add_argument('--init',required=True)
    p.add_argument('--out',required=True);p.add_argument('--seed',type=int,default=7)
    p.add_argument('--group',type=int,default=8);p.add_argument('--epochs',type=int,default=10)
    p.add_argument('--batch-size',type=int,default=8);p.add_argument('--lr',type=float,default=1e-4)
    p.add_argument('--kl',type=float,default=.02);p.add_argument('--lambda-ev',type=float,default=0)
    p.add_argument('--device',default='auto');run(p.parse_args())
