import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from speechlab.common import read_json,digest,signature,seed_all
from speechlab.models import SpeechModel
from speechlab.metrics import metrics
from experiments.hard_readout_round1 import engine as storage
from experiments.hard_readout_round1.data import collate
from experiments.selector_round2.model import forward
from experiments.cross_actor_round4.data import atomic_json,atomic_npz
from experiments.controlled_rl_round5.policy import selector_only,frozen_hash,rollout,rl_objective


def load_model(path,device):
    ck=torch.load(path,map_location='cpu',weights_only=False)
    m=SpeechModel(**ck['model_kwargs']).to(device);m.load_state_dict(ck['student_state']);selector_only(m)
    return m,ck


@torch.no_grad()
def evaluate(model,data,device,temperature=0.,sampling_seed=1001):
    model.eval();seed_all(sampling_seed);probs=[];ys=[];names=[];actors=[];acts=[]
    for b in DataLoader(data,batch_size=32,collate_fn=collate,shuffle=False):
        b=storage.to_device(b,device)
        r=rollout(model,b['h'],b['mask'],max(temperature,.1),greedy=temperature==0)
        probs.append(r['logits'].softmax(-1).cpu().numpy());ys.extend(b['y'].cpu().tolist());names.extend(b['names']);actors.extend(b['actors']);acts.extend(r['actions'].cpu().tolist())
    a=dict(prob=np.concatenate(probs),y=np.array(ys),names=np.array(names),actors=np.array(actors),actions=np.array(acts))
    return metrics(a['prob'],a['y']),a


def save_eval(folder,score,arrays,provenance):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True);atomic_npz(folder/'predictions.npz',**arrays)
    atomic_json(folder/'evaluation.json',dict(metrics=score,provenance=provenance,prediction_sha256=digest(folder/'predictions.npz')))


def existing_eval(folder,provenance):
    folder=Path(folder)
    if not (folder/'evaluation.json').exists():return False
    e=read_json(folder/'evaluation.json')
    if e['provenance']!=provenance or digest(folder/'predictions.npz')!=e['prediction_sha256']:raise ValueError('Evaluation protocol/hash mismatch')
    return True


def replay_check(arrays,reference):
    with np.load(reference,allow_pickle=False) as a:
        for k in ['names','y','actors','actions']:np.testing.assert_array_equal(arrays[k],a[k])
        np.testing.assert_array_equal(arrays['prob'].argmax(1),a['prob'].argmax(1))
        np.testing.assert_allclose(arrays['prob'],a['prob'],atol=1e-5,rtol=1e-5)
        return float(np.max(abs(arrays['prob']-a['prob'])))


def diagnose(parent,inner,out,cfg,device,sig,deadline):
    if inner.role!='inner':raise ValueError('Diagnostics use INNER only')
    out=Path(out);m,_=load_model(parent,device);rows=[]
    for temp in cfg['diagnostic_temperatures']:
        for draw in range(1 if temp==0 else cfg['diagnostic_repeats']):
            d=out/f'temp_{temp:g}'/f'draw{draw}'
            prov=dict(protocol=sig,parent_sha256=digest(parent),temperature=temp,sampling_seed=1001+draw,role='inner')
            if not existing_eval(d,prov):
                if time.monotonic()>=deadline:return False
                score,a=evaluate(m,inner,device,temp,1001+draw)
                if temp==0:prov['replay_max_difference']=replay_check(a,Path(parent).parent/'inner_best/predictions.npz')
                # Keep replay statistic separate so provenance is stable on resume.
                if 'replay_max_difference' in prov:
                    out.mkdir(parents=True,exist_ok=True);atomic_json(out/'replay.json',dict(max_difference=prov.pop('replay_max_difference')))
                save_eval(d,score,a,prov)
            e=read_json(d/'evaluation.json');rows.append(dict(temperature=temp,draw=draw,**e['metrics']))
    atomic_json(out/'complete.json',dict(protocol=sig,rows=rows,parent_sha256=digest(parent)))
    return True


def complete(out,sig=None):
    out=Path(out)
    if not (out/'run_info.json').exists():return False
    i=read_json(out/'run_info.json')
    if sig is not None and i['config_signature']!=sig:raise ValueError('Run protocol changed')
    for ep in ['final','best']:
        if digest(out/(ep+'.pt'))!=i[ep+'_sha256']:raise ValueError('Checkpoint changed')
    return True


def train(parent,train_data,inner,out,method,seed,fold,cfg,device,protocol_sig,deadline=float('inf'),max_epochs=None):
    if train_data.role!='train' or inner.role!='inner':raise ValueError('No OUTER data in training')
    if method not in ['CE','RL']:raise ValueError(method)
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    config=dict(method=method,fold=fold,seed=seed,cfg=cfg,protocol=protocol_sig,parent_sha256=digest(parent),
                trainable='queries only',trainable_parameters=1024 if cfg.get('dim',256)==256 else 4*cfg['dim'])
    csig=signature(config)
    if (out/'config.json').exists() and read_json(out/'config.json')!=config:raise ValueError('Config changed')
    atomic_json(out/'config.json',config)
    if complete(out,csig):return True
    if time.monotonic()>=deadline:return False
    m,ck=load_model(parent,device);ref,_=load_model(parent,device)
    for p in ref.parameters():p.requires_grad_(False)
    frozen=frozen_hash(m);opt=torch.optim.AdamW([m.queries],lr=cfg['lr'],weight_decay=0.)
    state=dict(epoch=0,history=[],best_epoch=0,seconds=0.)
    if (out/'last.pt').exists():
        state=torch.load(out/'last.pt',map_location='cpu',weights_only=False)
        if state['config_signature']!=csig:raise ValueError('Resume mismatch')
        m.load_state_dict(state['student_state']);opt.load_state_dict(state['optimizer'])
        for entry in opt.state.values():
            for k,v in entry.items():
                if torch.is_tensor(v) and k!='step':entry[k]=v.to(device)
        storage.restore_rng(state['rng']);print(f'RESUME f{fold} s{seed} {method} {state["epoch"]}/{cfg["epochs"]}',flush=True)
    else:
        score,a=evaluate(m,inner,device)
        replay_check(a,Path(parent).parent/'inner_best/predictions.npz')
        state.update(best_score=score['macro_f1'],best_state=storage.cpu_tree(m.state_dict()))
        save_eval(out/'inner_initial',score,a,dict(config_signature=csig,epoch=0))
        seed_all(seed+fold*10000)
    first=state['epoch'];started=time.monotonic();previous=state['seconds']
    with np.load(out/'inner_initial/predictions.npz') as initial:
        initial_class=initial['prob'].argmax(1);initial_actions=initial['actions'].copy()
    for epoch in range(first,cfg['epochs']):
        if time.monotonic()>=deadline or (max_epochs is not None and epoch-first>=max_epochs):return False
        sums={};n=0
        generator=torch.Generator().manual_seed((seed+fold*10000)*1000+epoch)
        for b in DataLoader(train_data,batch_size=cfg['batch_size'],shuffle=True,generator=generator,collate_fn=collate):
            b=storage.to_device(b,device);m.eval()
            if method=='CE':
                r=forward(m,b['h'],b['mask'],'L_ALIGN',training=True,noise_scale=0.,tau=.5)
                loss=F.cross_entropy(r['logits'],b['y']);log=dict(ce=float(loss.detach()))
            else:loss,log=rl_objective(m,ref,b['h'],b['mask'],b['y'],cfg)
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite objective')
            opt.zero_grad(set_to_none=True);loss.backward()
            if not torch.isfinite(torch.nn.utils.clip_grad_norm_([m.queries],1.)):raise FloatingPointError('Nonfinite gradient')
            opt.step();size=len(b['y']);n+=size
            for k,v in log.items():sums[k]=sums.get(k,0.)+v*size
        # Evaluation seeds are isolated from training RNG for exact continuation.
        rng=storage.rng_state();score,a=evaluate(m,inner,device);storage.restore_rng(rng)
        row=dict(epoch=epoch+1,inner_f1=score['macro_f1'],inner_nll=score['nll'],
            inner_prediction_flip=float(np.mean(a['prob'].argmax(1)!=initial_class)),
            inner_action_change=float(np.mean(a['actions']!=initial_actions)),
            query_l2_from_initial=float((m.queries.detach()-ref.queries).norm()),**{k:v/n for k,v in sums.items()})
        if frozen_hash(m)!=frozen:raise ValueError('Frozen parameters changed')
        if score['macro_f1']>state['best_score']:state.update(best_score=score['macro_f1'],best_epoch=epoch+1,best_state=storage.cpu_tree(m.state_dict()))
        state['history'].append(row)
        state.update(epoch=epoch+1,student_state=storage.cpu_tree(m.state_dict()),optimizer=opt.state_dict(),rng=storage.rng_state(),
                     config_signature=csig,seconds=previous+time.monotonic()-started)
        storage.atomic_save(out/'last.pt',state);atomic_json(out/'history.json',state['history']);print(dict(fold=fold,seed=seed,method=method,**row),flush=True)
        if storage.STOP:return False
    for ep,weights,index in [('final',state['student_state'],state['epoch']),('best',state['best_state'],state['best_epoch'])]:
        storage.atomic_save(out/(ep+'.pt'),dict(student_state=weights,model_kwargs=ck['model_kwargs'],epoch=index,config=config))
        m.load_state_dict(weights);score,a=evaluate(m,inner,device);save_eval(out/('inner_'+ep),score,a,dict(config_signature=csig,epoch=index))
    if digest(parent)!=config['parent_sha256']:raise ValueError('Source changed')
    atomic_json(out/'run_info.json',dict(config_signature=csig,complete=True,best_epoch=state['best_epoch'],final_epoch=state['epoch'],
        seconds=state['seconds'],frozen_sha256=frozen,parent_sha256=config['parent_sha256'],
        best_sha256=digest(out/'best.pt'),final_sha256=digest(out/'final.pt'),
        updates=cfg['epochs']*((len(train_data)+cfg['batch_size']-1)//cfg['batch_size']),trajectories_per_clip=cfg['group'] if method=='RL' else 1))
    return True
