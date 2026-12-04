import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .common import code_hashes,device,read_json,seed_all,versions,write_json
from .data import Corpus,collate
from .metrics import metrics
from .models import SpeechModel,evidence_loss


def batch_device(batch,dev):
    return {k:v.to(dev) if isinstance(v,torch.Tensor) else v for k,v in batch.items()}


@torch.no_grad()
def predict(model,corpus,dev,batch_size=32,hard=False):
    model.eval();probs=[];ys=[];names=[]
    for b in DataLoader(corpus,batch_size=batch_size,collate_fn=collate):
        b=batch_device(b,dev)
        out=model.rollout(b['h'],b['mask'],greedy=True) if hard else model(b['h'],b['mask'])
        probs.append(out['logits'].softmax(-1).cpu().numpy());ys.extend(b['y'].cpu().tolist());names.extend(b['name'])
    return np.concatenate(probs),np.array(ys),np.array(names)


def evidence_for_batch(model_out,batch,train,cfg,rng,dev):
    neg,valid=train.negative_bank(batch['index'],cfg.get('negatives','hard'),rng)
    pos=torch.tensor(train.prototypes[batch['index']],device=dev)
    return evidence_loss(model_out,pos,torch.tensor(neg,device=dev),torch.tensor(valid,device=dev),batch['y'],
                         margin=cfg.get('margin',.2),routing=cfg.get('routing','uniform'))


def save_checkpoint(path,model,cfg,corpus,history,extra=None):
    torch.save(dict(state={k:v.detach().cpu() for k,v in model.state_dict().items()},
                    model=dict(dim=corpus.dim,kind=cfg['kind'],k=cfg.get('k',4),dropout=cfg.get('dropout',.2)),
                    config=cfg,cache_identity=corpus.identity,history=history,**(extra or {})),path)


def load_checkpoint(path,dev='cpu'):
    # Load only checkpoints produced by this package or trusted HW3 files.
    ck=torch.load(path,map_location='cpu',weights_only=False)
    model=SpeechModel(**ck['model']).to(dev);model.load_state_dict(ck['state']);model.eval()
    return model,ck


def train(cache,config,out,seed=7,epochs=None,devname='auto'):
    cfg=read_json(config);cfg.update(seed=seed)
    if epochs is not None:cfg['epochs']=epochs
    out=Path(out)
    if out.exists():raise FileExistsError(f'Preserving existing run: {out}')
    out.mkdir(parents=True);seed_all(seed);dev=device(devname);rng=np.random.default_rng(seed)
    tr=Corpus(cache,'train',cfg.get('evidence','dtw'));val=Corpus(cache,'val',cfg.get('evidence','dtw'))
    model=SpeechModel(tr.dim,cfg['kind'],cfg.get('k',4),cfg.get('dropout',.2)).to(dev)
    optimizer=torch.optim.AdamW(model.parameters(),lr=cfg.get('lr',.001),weight_decay=cfg.get('weight_decay',.0001))
    count=cfg.get('epochs',40);scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,count)
    loader=DataLoader(tr,batch_size=cfg.get('batch_size',32),shuffle=True,collate_fn=collate,num_workers=0)
    best=-1;history=[];start=time.time();stale=0
    write_json(out/'config.json',cfg)
    for ep in range(count):
        model.train();tot=ce_sum=ev_sum=0.;eligible=[]
        for b in loader:
            b=batch_device(b,dev);r=model(b['h'],b['mask']);ce=F.cross_entropy(r['logits'],b['y'])
            ev=ce*0
            if cfg.get('lambda_ev',0)>0:
                ev,info=evidence_for_batch(r,b,tr,cfg,rng,dev);eligible.append(info['eligible_fraction'])
            loss=ce+cfg.get('lambda_ev',0)*ev
            optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
            n=len(b['y']);tot+=n;ce_sum+=ce.item()*n;ev_sum+=ev.item()*n
        scheduler.step();prob,y,names=predict(model,val,dev);score=metrics(prob,y)
        row=dict(epoch=ep+1,ce=ce_sum/tot,evidence=ev_sum/tot,val_macro_f1=score['macro_f1'],
                 val_accuracy=score['accuracy'],eligible_fraction=float(np.mean(eligible)) if eligible else None,seconds=time.time()-start)
        history.append(row);write_json(out/'history.json',history);print(row,flush=True)
        if score['macro_f1']>best:
            best=score['macro_f1'];stale=0
            save_checkpoint(out/'best.pt',model,cfg,tr,history,dict(stage='supervised',inference='soft'))
            write_json(out/'val_metrics.json',score)
        else:stale+=1
        if stale>=cfg.get('patience',10):break
    write_json(out/'run_info.json',dict(device=str(dev),versions=versions(),code_hashes=code_hashes(),seconds=time.time()-start,
               n_train=len(tr),n_val=len(val),purpose=tr.manifest['purpose'],cache_identity=tr.identity,
               parameters=sum(p.numel() for p in model.parameters()),selection='validation macro-F1 only'))
    print('Saved',out/'best.pt',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--cache',required=True);p.add_argument('--config',required=True)
    p.add_argument('--out',required=True);p.add_argument('--seed',type=int,default=7);p.add_argument('--epochs',type=int)
    p.add_argument('--device',default='auto');a=p.parse_args()
    train(a.cache,a.config,a.out,a.seed,a.epochs,a.device)
