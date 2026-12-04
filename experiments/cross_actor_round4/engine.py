"""Fresh fold-local warmup and three matched-budget continuations."""
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from speechlab.common import digest, read_json, seed_all, signature
from speechlab.metrics import metrics
from speechlab.models import SpeechModel
from experiments.hard_readout_round1.data import collate
from experiments.hard_readout_round1 import engine as storage
from experiments.selector_round2.model import forward
from experiments.cross_actor_round4.data import atomic_json, atomic_npz

METHODS=['SOFT','UNIFORM','L_ALIGN']


def schedule(method,epoch,cfg):
    if method!='L_ALIGN':return 0.,.5
    initial=cfg['hard_initial_epochs'];anneal=cfg['hard_anneal_epochs']
    if epoch<initial:return 1.,2.-1.5*epoch/max(1,initial-1)
    return max(0.,1.-(epoch-initial)/max(1,anneal-1)),.5


@torch.no_grad()
def predict(model,corpus,device,method,batch_size=32):
    model.eval();prob=[];ys=[];names=[];actors=[];actions=[]
    for b in DataLoader(corpus,batch_size=batch_size,collate_fn=collate,shuffle=False,num_workers=0):
        b=storage.to_device(b,device)
        out=model(b['h'],b['mask']) if method in ['WARMUP','SOFT'] else forward(model,b['h'],b['mask'],'U_MORE' if method=='UNIFORM' else 'L_ALIGN')
        prob.append(out['logits'].softmax(-1).cpu().numpy());ys.extend(b['y'].cpu().tolist());names.extend(b['names']);actors.extend(b['actors'])
        if 'actions' in out:actions.extend(out['actions'].cpu().tolist())
    arrays=dict(prob=np.concatenate(prob),y=np.array(ys),names=np.array(names),actors=np.array(actors),
                actions=np.array(actions,dtype=np.int64).reshape(len(ys),4) if actions else np.empty((len(ys),0),dtype=np.int64))
    return metrics(arrays['prob'],arrays['y']),arrays


def save_predictions(folder,score,arrays,provenance):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    atomic_npz(folder/'predictions.npz',**arrays)
    atomic_json(folder/'evaluation.json',dict(metrics=score,provenance=provenance,prediction_sha256=digest(folder/'predictions.npz')))


def completed(folder,expected=None):
    folder=Path(folder)
    if not (folder/'run_info.json').exists():return False
    info=read_json(folder/'run_info.json')
    if not info['complete']:return False
    if expected is not None and info['run_signature']!=expected:raise ValueError('Completed run protocol changed')
    for ep in ['best','final']:
        if digest(folder/(ep+'.pt'))!=info[ep+'_sha256']:raise ValueError('Completed checkpoint changed')
    return True


def train_one(train,inner,out,method,seed,fold_id,cfg,fold_provenance,device,suite_signature,parent=None,
              deadline=float('inf'),max_epochs_this_call=None):
    if train.role!='train' or inner.role!='inner':raise ValueError('Training accepts only train and inner roles, never outer')
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    warmup=method=='WARMUP';count=cfg['warmup_epochs'] if warmup else cfg['adapt_epochs']
    parent_sha=None if warmup else digest(Path(parent)/'best.pt')
    kwargs=dict(dim=cfg['dim'],kind='recurrent',k=4,dropout=.2 if warmup else 0.)
    config=dict(method=method,seed=seed,fold=fold_id,config=cfg,suite_signature=suite_signature,
                fold_provenance=fold_provenance,parent_sha256=parent_sha,model_kwargs=kwargs,
                torch_version=str(torch.__version__),selection='inner macro-F1 only; earliest tie; branch initialization eligible',
                n_train=len(train),n_inner=len(inner),outer_used_for_training_or_selection=False)
    sig=signature(config)
    if (out/'config.json').exists() and read_json(out/'config.json')!=config:raise ValueError('Run settings changed')
    atomic_json(out/'config.json',config)
    if completed(out,sig):return True
    if time.monotonic()>=deadline:return False
    rng_seed=seed+fold_id*10000;seed_all(rng_seed)
    model=SpeechModel(**kwargs).to(device)
    if not warmup:
        ck=torch.load(Path(parent)/'best.pt',map_location='cpu',weights_only=False)
        if ck['config']['fold']!=fold_id or ck['config']['seed']!=seed or ck['config']['method']!='WARMUP':raise ValueError('Wrong fold-local parent')
        model.load_state_dict(ck['student_state'])
    if method=='UNIFORM':model.queries.requires_grad_(False)
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=cfg['warmup_lr'] if warmup else cfg['adapt_lr'],weight_decay=cfg['weight_decay'])
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,count) if warmup else None
    state=dict(epoch=0,best_epoch=0,best_score=-1.,history=[],best_state=None,seconds=0.)
    if (out/'last.pt').exists():
        state=torch.load(out/'last.pt',map_location='cpu',weights_only=False)
        if state['run_signature']!=sig:raise ValueError('Resume protocol mismatch')
        model.load_state_dict(state['student_state']);opt.load_state_dict(state['optimizer'])
        for entry in opt.state.values():
            for k,v in entry.items():
                if torch.is_tensor(v) and k!='step':entry[k]=v.to(device)
        if sched is not None:sched.load_state_dict(state['scheduler'])
        storage.restore_rng(state['rng'])
        print(f'RESUME fold{fold_id} s{seed} {method}: {state["epoch"]}/{count}',flush=True)
    elif not warmup:
        score,arrays=predict(model,inner,device,method,cfg['batch_size'])
        state.update(best_score=score['macro_f1'],best_state=storage.cpu_tree(model.state_dict()))
        save_predictions(out/'inner_initial',score,arrays,dict(run_signature=sig,epoch=0,role='inner'))
        # Each branch gets the same fresh AdamW initialization and RNG seed.
        # The common soft warmup is also included in every method's budget.
        seed_all(rng_seed)
    start_epoch=state['epoch'];started=time.monotonic();previous_seconds=state['seconds']
    for ep in range(start_epoch,count):
        if time.monotonic()>=deadline or (max_epochs_this_call is not None and ep-start_epoch>=max_epochs_this_call):return False
        model.train();noise,tau=schedule(method,ep,cfg);total=0.;n=0
        generator=torch.Generator().manual_seed(rng_seed*1000+ep)
        for b in DataLoader(train,batch_size=cfg['batch_size'],shuffle=True,generator=generator,collate_fn=collate,num_workers=0):
            b=storage.to_device(b,device)
            if method in ['WARMUP','SOFT']:output=model(b['h'],b['mask'])
            else:output=forward(model,b['h'],b['mask'],'U_MORE' if method=='UNIFORM' else 'L_ALIGN',training=method=='L_ALIGN',noise_scale=noise,tau=tau)
            loss=F.cross_entropy(output['logits'],b['y'])
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite CE')
            opt.zero_grad(set_to_none=True);loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            if not torch.isfinite(norm):raise FloatingPointError('Nonfinite gradient')
            opt.step();total+=float(loss.detach())*len(b['y']);n+=len(b['y'])
        if sched is not None:sched.step()
        score,_=predict(model,inner,device,method,cfg['batch_size'])
        row=dict(epoch=ep+1,ce=total/n,inner_f1=score['macro_f1'],inner_nll=score['nll'],noise_scale=noise,tau=tau)
        state['history'].append(row)
        if row['inner_f1']>state['best_score']:
            state.update(best_score=row['inner_f1'],best_epoch=ep+1,best_state=storage.cpu_tree(model.state_dict()))
        state.update(epoch=ep+1,student_state=storage.cpu_tree(model.state_dict()),optimizer=opt.state_dict(),
            scheduler=sched.state_dict() if sched else None,rng=storage.rng_state(),run_signature=sig,seconds=previous_seconds+time.monotonic()-started)
        storage.atomic_save(out/'last.pt',state);atomic_json(out/'history.json',state['history'])
        print(dict(fold=fold_id,seed=seed,method=method,**row),flush=True)
        if storage.STOP:return False
    for endpoint,weights,epoch in [('best',state['best_state'],state['best_epoch']),('final',state['student_state'],state['epoch'])]:
        storage.atomic_save(out/(endpoint+'.pt'),dict(student_state=weights,model_kwargs=kwargs,epoch=epoch,config=config))
        model.load_state_dict(weights);score,arrays=predict(model,inner,device,method,cfg['batch_size'])
        save_predictions(out/('inner_'+endpoint),score,arrays,dict(run_signature=sig,epoch=epoch,role='inner'))
    if parent_sha is not None and digest(Path(parent)/'best.pt')!=parent_sha:raise ValueError('Shared parent changed')
    atomic_json(out/'run_info.json',dict(complete=True,run_signature=sig,method=method,fold=fold_id,seed=seed,
        final_epoch=count,best_epoch=state['best_epoch'],best_inner_f1=state['best_score'],seconds=state['seconds'],
        best_sha256=digest(out/'best.pt'),final_sha256=digest(out/'final.pt'),parent_sha256=parent_sha,
        outer_used_for_training_or_selection=False))
    print(f"COMPLETE fold{fold_id} seed{seed} {method}: {state['seconds']:.1f}s; inner-selected epoch {state['best_epoch']}",flush=True)
    return True


def evaluate_outer(run,outer,device,suite_signature):
    if outer.role!='outer':raise ValueError('Outer evaluator requires outer dataset')
    run=Path(run);info=read_json(run/'run_info.json')
    if not completed(run):raise ValueError('Incomplete model')
    for endpoint in ['best','final']:
        ckpath=run/(endpoint+'.pt');dest=run/('outer_'+endpoint)
        provenance=dict(checkpoint_sha256=digest(ckpath),suite_signature=suite_signature,role='outer',
            endpoint=endpoint,selection='inner only',names=[r['name'] for r in outer.rows])
        if (dest/'evaluation.json').exists():
            saved=read_json(dest/'evaluation.json')
            if saved['provenance']!=provenance or digest(dest/'predictions.npz')!=saved['prediction_sha256']:raise ValueError('Outer predictions/protocol changed')
            continue
        ck=torch.load(ckpath,map_location='cpu',weights_only=False)
        model=SpeechModel(**ck['model_kwargs']).to(device);model.load_state_dict(ck['student_state'])
        score,arrays=predict(model,outer,device,info['method'])
        save_predictions(dest,score,arrays,provenance)
