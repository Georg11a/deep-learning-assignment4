import time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from speechlab.common import read_json,digest,signature,seed_all
from experiments.hard_readout_round1 import engine as storage
from experiments.hard_readout_round1.data import collate
from experiments.cross_actor_round4.data import atomic_json
from experiments.controlled_rl_round5.engine import load_model,evaluate,replay_check,save_eval
from experiments.controlled_rl_round5.policy import frozen_hash,rl_objective
from experiments.greedy_alignment_round7.objectives import objective
from experiments.greedy_alignment_round7.bank import Bank,diagnose

METHODS=['CONT_RL','IMITATE','RANK']

def complete(out,csig=None):
    out=Path(out)
    if not (out/'run_info.json').exists():return False
    info=read_json(out/'run_info.json')
    if csig is not None and info['config_signature']!=csig:raise ValueError('Run config changed')
    if digest(out/'final.pt')!=info['final_sha256']:raise ValueError('Final checkpoint changed')
    return True

def train(parent,tr,inner,bank_path,out,method,fold,seed,cfg,device,protocol,deadline=float('inf'),max_epochs=None):
    if tr.role!='train' or inner.role!='inner':raise ValueError('TRAIN/INNER required; OUTER forbidden')
    if method not in METHODS:raise ValueError(method)
    out=Path(out);out.mkdir(parents=True,exist_ok=True);bank=Bank(bank_path,tr)
    config=dict(protocol=protocol,cfg=cfg,method=method,fold=fold,seed=seed,parent_sha256=digest(parent),bank_sha256=bank.sha,trainable='queries only')
    csig=signature(config)
    if (out/'config.json').exists() and read_json(out/'config.json')!=config:raise ValueError('Run config changed')
    atomic_json(out/'config.json',config)
    if complete(out,csig):return True
    if storage.STOP or time.monotonic()>=deadline:return False
    m,ck=load_model(parent,device);ref,_=load_model(parent,device);ref.requires_grad_(False);frozen=frozen_hash(ref)
    opt=torch.optim.AdamW([m.queries],lr=cfg['lr'],weight_decay=0.)
    if (out/'last.pt').exists():
        state=torch.load(out/'last.pt',map_location='cpu',weights_only=False)
        if state['config_signature']!=csig:raise ValueError('Resume config differs')
        m.load_state_dict(state['student_state']);opt.load_state_dict(state['optimizer'])
        for entry in opt.state.values():
            for k,v in entry.items():
                if torch.is_tensor(v) and k!='step':entry[k]=v.to(device)
        storage.restore_rng(state['rng']);print(f"RESUME f{fold} s{seed} {method} epoch {state['epoch']}",flush=True)
    else:
        score,a=evaluate(m,inner,device);replay_check(a,Path(parent).parent/'inner_final/predictions.npz')
        save_eval(out/'inner_initial',score,a,dict(config_signature=csig,epoch=0))
        state=dict(epoch=0,history=[],seconds=0.,initial_train_mechanism=diagnose(m,tr,bank,cfg,device));seed_all(seed+fold*10000)
    with np.load(out/'inner_initial/predictions.npz') as z:initial_pred=z['prob'].argmax(1);initial_actions=z['actions'].copy()
    first=state['epoch'];previous=state['seconds'];started=time.monotonic()
    for epoch in range(first,cfg['epochs']):
        if storage.STOP or time.monotonic()>=deadline or (max_epochs is not None and epoch-first>=max_epochs):return False
        sums={};n=0;generator=torch.Generator().manual_seed((seed+fold*10000)*1000+epoch)
        for b in DataLoader(tr,batch_size=cfg['batch_size'],shuffle=True,generator=generator,collate_fn=collate):
            b=storage.to_device(b,device);m.eval()
            if method=='CONT_RL':loss,log=rl_objective(m,ref,b['h'],b['mask'],b['y'],cfg)
            else:
                actions,kind=bank.batch(b['names'],device)
                loss,log=objective(m,ref,b['h'],b['mask'],actions,kind>0,method,cfg)
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss')
            opt.zero_grad(set_to_none=True);loss.backward();norm=torch.nn.utils.clip_grad_norm_([m.queries],1.)
            if not torch.isfinite(norm):raise FloatingPointError('Nonfinite gradient')
            opt.step();log.update(gradient_norm=float(norm),gradient_clipped=float(norm>1));size=len(b['y']);n+=size
            for k,v in log.items():sums[k]=sums.get(k,0.)+v*size
        rng=storage.rng_state();score,a=evaluate(m,inner,device);storage.restore_rng(rng)
        if frozen_hash(m)!=frozen:raise ValueError('Frozen parameters changed')
        row=dict(epoch=epoch+1,inner_f1=score['macro_f1'],inner_accuracy=score['accuracy'],inner_nll=score['nll'],
            inner_prediction_flip=float(np.mean(a['prob'].argmax(1)!=initial_pred)),inner_action_change=float(np.mean(a['actions']!=initial_actions)),
            query_l2_from_initial=float((m.queries.detach()-ref.queries).norm()),**{k:v/n for k,v in sums.items()})
        state['history'].append(row);state.update(epoch=epoch+1,seconds=previous+time.monotonic()-started,config_signature=csig,
            student_state=storage.cpu_tree(m.state_dict()),optimizer=opt.state_dict(),rng=storage.rng_state())
        storage.atomic_save(out/'last.pt',state);atomic_json(out/'history.json',state['history']);print(dict(fold=fold,seed=seed,method=method,**row),flush=True)
        if storage.STOP:return False
    storage.atomic_save(out/'final.pt',dict(student_state=state['student_state'],model_kwargs=ck['model_kwargs'],epoch=state['epoch'],config=config))
    score,a=evaluate(m,inner,device);save_eval(out/'inner_final',score,a,dict(config_signature=csig,epoch=state['epoch']))
    final_mechanism=diagnose(m,tr,bank,cfg,device)
    if digest(parent)!=config['parent_sha256']:raise ValueError('Source checkpoint changed')
    atomic_json(out/'run_info.json',dict(config_signature=csig,complete=True,final_epoch=state['epoch'],final_sha256=digest(out/'final.pt'),
        parent_sha256=config['parent_sha256'],frozen_sha256=frozen,seconds=state['seconds'],trainable_parameters=m.queries.numel(),
        updates=cfg['epochs']*((len(tr)+cfg['batch_size']-1)//cfg['batch_size']),initial_train_mechanism=state['initial_train_mechanism'],
        final_train_mechanism=final_mechanism,outer_used_for_training_or_selection=False))
    return True
