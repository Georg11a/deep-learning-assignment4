"""TRAIN-only checks of source/RANK and auxiliary LP query vectors; never deployment selection."""
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from speechlab.common import digest,read_json
from speechlab.metrics import metrics
from experiments.cross_actor_round4.data import atomic_json,atomic_npz
from experiments.hard_readout_round1.data import collate
from experiments.hard_readout_round1.engine import to_device
from experiments.controlled_rl_round5.engine import load_model
from experiments.controlled_rl_round5.policy import rollout,frozen_hash
from experiments.greedy_alignment_round7.bank import Bank
from experiments.greedy_alignment_round7.objectives import prefix_logits,action_terms

def valid(out,provenance):
    out=Path(out)
    if not (out/'evaluation.json').exists():return False
    e=read_json(out/'evaluation.json')
    if e['provenance']!=provenance:raise ValueError('TRAIN replay protocol changed')
    if not e.get('skipped'):
        for name,sha in e['hashes'].items():
            if digest(out/name)!=sha:raise ValueError('TRAIN replay artifact changed')
    return True

@torch.no_grad()
def evaluate(parent,rank_info,data,bank_path,queries,selected,out,cfg,device,provenance,source_key=None,feasible_steps=None):
    if data.role!='train':raise ValueError('Only TRAIN replay permitted')
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    if valid(out,provenance):return
    if queries is None:
        atomic_json(out/'evaluation.json',dict(provenance=provenance,skipped=True,reason='One or more LP steps returned no finite candidate'));return
    model,_=load_model(parent,device);reference,_=load_model(parent,device);model.requires_grad_(False);reference.requires_grad_(False)
    original=frozen_hash(model);model.queries.copy_(torch.tensor(queries,dtype=model.queries.dtype,device=device));bank=Bank(bank_path,data)
    count=dict(n=0,correct=0,eligible=0,target_match=0,prefix_matches=0,rescuable=0,rescued=0,preserve=0,preserved=0)
    margin_sum=kl_sum=0.;parts=[]
    for b in DataLoader(data,batch_size=cfg['batch_size'],shuffle=False,collate_fn=collate):
        b=to_device(b,device);actions,kind=bank.batch(b['names'],device);eligible=kind>0;n=len(kind)
        actual=rollout(model,b['h'],b['mask'],cfg['temperature'],greedy=True);correct=actual['logits'].argmax(1)==b['y']
        logits=prefix_logits(model,b['h'],b['mask'],actions,cfg['temperature']);base=prefix_logits(reference,b['h'],b['mask'],actions,cfg['temperature'])
        _,hinge=action_terms(logits,actions,.1);lp=logits.log_softmax(2);lq=base.log_softmax(2)
        margin_sum+=float((hinge.mean(1)*eligible).sum());kl_sum+=float((lp.exp()*(lp-lq)).sum(2).mean(1).sum())
        count['n']+=n;count['correct']+=int(correct.sum());count['eligible']+=int(eligible.sum())
        count['target_match']+=int(((actual['actions']==actions).all(1)&eligible).sum());count['prefix_matches']+=int(((logits.argmax(2)==actions)&eligible[:,None]).sum())
        count['rescuable']+=int((kind==2).sum());count['rescued']+=int((correct&(kind==2)).sum())
        count['preserve']+=int((kind==1).sum());count['preserved']+=int((correct&(kind==1)).sum())
        parts.append(dict(prob=actual['logits'].softmax(1).cpu().numpy(),y=b['y'].cpu().numpy(),names=np.array(b['names']),actors=np.array(b['actors']),actions=actual['actions'].cpu().numpy()))
    merged={k:np.concatenate([a[k] for a in parts]) for k in parts[0]};score=metrics(merged['prob'],merged['y'])
    hinge=margin_sum/max(1,count['eligible']);kl=kl_sum/count['n']
    if source_key:
        old=read_json(rank_info)[source_key]
        for k in count:
            if count[k]!=old[k]:raise ValueError('TRAIN source replay count mismatch '+k)
        if abs(hinge-old['mean_margin_violation'])>1e-5:raise ValueError('TRAIN source margin replay differs')
    lookup={str(n):i for i,n in enumerate(merged['names'])};ix=[lookup[s['name']] for s in selected];targets=np.array([s['actions'][0] for s in selected])
    agreement=float(np.mean((merged['actions'][ix]==targets).all(1)))
    if frozen_hash(model)!=original:raise ValueError('Non-query parameters changed')
    atomic_npz(out/'predictions.npz',**merged);atomic_npz(out/'diagnostic_queries.npz',queries=queries)
    atomic_json(out/'evaluation.json',dict(provenance=provenance,skipped=False,metrics=score,counts=count,
        mean_hinge=hinge,kl=kl,dataset_objective=hinge+.02*kl,selected_target_sequence_agreement=agreement,
        selected_accuracy=float(np.mean(merged['prob'][ix].argmax(1)==merged['y'][ix])),
        selected_all_steps_lp_feasible=feasible_steps,
        float32_greedy_matches_feasible_witness=(agreement==1.) if feasible_steps else None,
        hashes={n:digest(out/n) for n in ['predictions.npz','diagnostic_queries.npz']}))
