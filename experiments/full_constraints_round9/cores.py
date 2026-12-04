"""Predeclared dual-guided conflict subset, then four-step per-example feasibility."""
from pathlib import Path
import time
import numpy as np
from speechlab.common import read_json,digest
from experiments.cross_actor_round4.data import atomic_json,atomic_npz
from experiments.query_constraints_round8 import linear
from experiments.hard_readout_round1 import engine as storage

def checked(out,prov):
    out=Path(out)
    if not (out/'result.json').exists():return False
    r=read_json(out/'result.json')
    if r['provenance']!=prov or digest(out/'witness.npz')!=r['witness_sha256']:raise ValueError('Core artifact mismatch')
    return True

def single(geoms,ids,step,q0,qr,cfg,out,prov):
    out=Path(out)
    if checked(out,prov):return read_json(out/'result.json')
    C,b,owner,frames=linear.constraints(geoms,ids,step,False,q0,cfg['temperature'],.1)
    result,delta,lam=linear.solve(C,b,owner,len(ids),cfg['radius'],cfg,qr[step]-q0[step])
    out.mkdir(parents=True,exist_ok=True)
    atomic_npz(out/'witness.npz',delta=np.array([]) if delta is None else delta,C=C,b=b,owner=owner,frames=frames,multipliers=lam)
    r=dict(provenance=prov,witness_sha256=digest(out/'witness.npz'),**result);atomic_json(out/'result.json',r);return r

def run(root,geoms,selected,q0,qr,cfg,sig,deadline):
    root=Path(root);out=root/'core';out.mkdir(exist_ok=True);parents=[root/'lp'/f'original/step{k}/result.json' for k in range(4)]
    parenthash=[digest(x) for x in parents];prov=dict(protocol=sig,parent_results=parenthash)
    if (out/'complete.json').exists():
        r=read_json(out/'complete.json')
        if r['provenance']!=prov:raise ValueError('Core source changed')
        for path,sha in r['hashes'].items():
            if digest(out/path)!=sha:raise ValueError('Core evidence changed')
        return True
    rr=[read_json(x) for x in parents];bad=[i for i,r in enumerate(rr) if r['classification']=='verified_infeasible_within_box']
    if not bad:
        atomic_json(out/'complete.json',dict(provenance=prov,outcome='no_primary_infeasibility_certificate',hashes={}));return True
    step=sorted(bad,key=lambda i:(-rr[i]['lower'],i))[0]
    with np.load(parents[step].parent/'witness.npz',allow_pickle=False) as w:mass=np.bincount(w['owner'],weights=w['multipliers'],minlength=len(selected))
    ranked=sorted(np.flatnonzero(mass>0).tolist(),key=lambda i:(-mass[i],selected[i]['name']))
    chosen=None;attempts=[]
    for size in sorted(set(min(n,len(ranked)) for n in cfg['core_sizes'])):
        ids=sorted(ranked[:size]);case=dict(**prov,ids=ids,step=step,role='train',margin=.1,radius=cfg['radius'])
        if storage.STOP or time.monotonic()>=deadline:return False
        r=single(geoms,ids,step,q0,qr,dict(cfg,solver_seconds=cfg['core_solver_seconds']),out/f'shared_{size}',case)
        attempts.append(dict(size=size,classification=r['classification']))
        if r['classification']=='verified_infeasible_within_box':chosen=ids;break
    results=[]
    if chosen is not None:
        for idx in chosen:
            status=[]
            for k in range(4):
                if storage.STOP or time.monotonic()>=deadline:return False
                case=dict(**prov,ids=[idx],step=k,role='train',margin=.1,radius=cfg['radius'])
                r=single(geoms,[idx],k,q0,qr,dict(cfg,solver_seconds=cfg['individual_solver_seconds']),out/f'individual/clip{idx:05d}/step{k}',case)
                status.append(r['classification'])
            results.append(dict(index=idx,name=selected[idx]['name'],kind=selected[idx]['kind'],steps=status,
                all_steps_feasible=all(x=='verified_feasible' for x in status)))
    hashes={str(x.relative_to(out)):digest(x) for x in out.rglob('*') if x.is_file() and x.name!='complete.json'}
    outcome='no_small_core_certified' if chosen is None else ('shared_conflict_individually_feasible' if all(x['all_steps_feasible'] for x in results) else 'shared_conflict_individual_feasibility_not_established')
    atomic_json(out/'complete.json',dict(provenance=prov,outcome=outcome,selected_step=step,attempts=attempts,core_ids=chosen,individuals=results,hashes=hashes,
        interpretation='Input-dependent queries are a representational relaxation, not proof a learnable conditional predictor will generalize; alternative correct targets may also resolve the conflict.'))
    return True
