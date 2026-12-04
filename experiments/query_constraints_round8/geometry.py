import hashlib
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader,Subset
from speechlab.common import read_json,digest
from experiments.cross_actor_round4.data import atomic_json,atomic_npz
from experiments.hard_readout_round1.data import collate
from experiments.hard_readout_round1.engine import to_device
from experiments.controlled_rl_round5.engine import load_model
from experiments.controlled_rl_round5.policy import frozen_hash
from experiments.greedy_alignment_round7.objectives import prefix_logits

def selection(bank_path,per_kind):
    with np.load(bank_path,allow_pickle=False) as b:
        selected=[]
        for kind in [1,2]:
            ids=np.flatnonzero(b['kind']==kind).tolist()
            ids=sorted(ids,key=lambda i:hashlib.sha256(('round8-fixed-v1:'+str(b['names'][i])).encode()).hexdigest())[:per_kind]
            if not ids:raise ValueError('Need both preserve and rescue examples for this diagnosis')
            for i in ids:
                target=int(b['target_index'][i]);alt=target
                if kind==2:
                    correct=np.flatnonzero(b['prob'][i].argmax(1)==b['y'][i]).tolist()
                    alternatives=[j for j in correct if j!=target and not np.array_equal(b['actions'][i,j],b['actions'][i,target])]
                    if alternatives:alt=sorted(alternatives,key=lambda j:(-float(b['prob'][i,j,int(b['y'][i])]),j))[0]
                selected.append(dict(index=i,name=str(b['names'][i]),actor=str(b['actors'][i]),y=int(b['y'][i]),kind=kind,
                    target_index=target,alternate_index=alt,alternate_changed=alt!=target,
                    actions=[b['actions'][i,target].tolist(),b['actions'][i,alt].tolist()]))
    return selected

def valid(out,protocol):
    out=Path(out)
    if not (out/'complete.json').exists():return False
    info=read_json(out/'complete.json')
    if info['protocol']!=protocol:raise ValueError('Geometry protocol changed')
    for name,sha in info['hashes'].items():
        if digest(out/name)!=sha:raise ValueError('Geometry changed: '+name)
    return True

@torch.no_grad()
def extract(parent,rank,data,selected,out,cfg,device,protocol):
    if data.role!='train':raise ValueError('TRAIN geometry only')
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    if valid(out,protocol):return
    m,_=load_model(parent,device);r,_=load_model(rank,device);m.requires_grad_(False);r.requires_grad_(False)
    if frozen_hash(m)!=frozen_hash(r):raise ValueError('Source models differ beyond queries')
    atomic_npz(out/'queries.npz',q0=m.queries.cpu().numpy(),qrank=r.queries.cpu().numpy())
    loader=DataLoader(Subset(data,[s['index'] for s in selected]),batch_size=cfg['batch_size'],shuffle=False,collate_fn=collate)
    offset=0;max_error=0.
    for b in loader:
        b=to_device(b,device);v=m.features(b['h'],b['mask']);n=len(b['y']);items=selected[offset:offset+n]
        np.testing.assert_array_equal(b['names'],[x['name'] for x in items])
        variants=[]
        for variant in [0,1]:
            actions=torch.tensor([s['actions'][variant] for s in items],device=device);state=b['h'].new_zeros(n,m.dim);states=[];zs=[]
            if not b['mask'].gather(1,actions).all():raise ValueError('Target action outside valid frames')
            for k in range(4):
                states.append(state);state=m.cell(v[torch.arange(n,device=device),actions[:,k]],state);zs.append(m.norm(state))
            logits,_=m.readout(torch.stack(zs,1))
            if not (logits.argmax(1)==b['y']).all():raise ValueError('A selected correct path no longer classifies correctly')
            states=torch.stack(states,1)
            manual=torch.einsum('bkd,btd->bkt',states+m.queries[None],v)/(np.sqrt(m.dim)*cfg['temperature'])
            actual=prefix_logits(m,b['h'],b['mask'],actions,cfg['temperature']);mask=b['mask'][:,None,:].expand_as(actual)
            error=float((manual[mask]-actual[mask]).abs().max());max_error=max(max_error,error)
            torch.testing.assert_close(manual[mask],actual[mask],atol=1e-5,rtol=1e-5)
            variants.append(states.cpu().numpy())
        for j,item in enumerate(items):
            length=int(b['mask'][j].sum());atomic_npz(out/f'clip{offset+j:03d}.npz',v=v[j,:length].cpu().numpy(),
                states=np.stack([variants[0][j],variants[1][j]]),actions=np.array(item['actions'],dtype=np.int64))
        offset+=n
    hashes={p.name:digest(p) for p in out.glob('*.npz')}
    atomic_json(out/'complete.json',dict(protocol=protocol,hashes=hashes,n=len(selected),max_float32_prefix_logit_difference=max_error,
        parent_sha256=digest(parent),rank_sha256=digest(rank),role='train'))

def load(out):
    out=Path(out);info=read_json(out/'complete.json');result=[]
    for i in range(info['n']):
        with np.load(out/f'clip{i:03d}.npz',allow_pickle=False) as z:result.append({k:z[k].copy() for k in z.files})
    with np.load(out/'queries.npz',allow_pickle=False) as z:q0=z['q0'].astype(np.float64);qrank=z['qrank'].astype(np.float64)
    return result,q0,qrank
