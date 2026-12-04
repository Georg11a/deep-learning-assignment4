"""Row generation with full-constraint upper bounds and checked subset dual bounds."""
import time
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.optimize import linprog
from speechlab.common import read_json,digest
from experiments.cross_actor_round4.data import atomic_json,atomic_npz
from experiments.hard_readout_round1 import engine as storage

def scan(C,b,owner,x,n):
    residual=C@x-b
    if not np.isfinite(residual).all():raise ValueError('Nonfinite full constraint scan')
    starts=np.r_[0,np.flatnonzero(np.diff(owner))+1];ends=np.r_[starts[1:],len(owner)]
    assert len(starts)==n and np.array_equal(owner[starts],np.arange(n))
    worst=np.array([i+np.argmax(residual[i:j]) for i,j in zip(starts,ends)])
    hinges=np.maximum(0.,residual[worst])
    return dict(mean_hinge=float(hinges.mean()),max_violation=float(hinges.max())),worst

def certificate(C,b,owner,lam,n,radius):
    lam=np.maximum(np.asarray(lam,dtype=float),0.)
    mass=np.bincount(owner,weights=lam,minlength=n);lam*=np.minimum(1.,(1./n)/(mass+1e-300))[owner]
    raw=float(-b@lam-radius*abs(C.T@lam).sum())
    guard=float(1e-8*(1+abs(b*lam).sum()+radius*(abs(C).T@lam).sum()))
    if not np.isfinite(raw+guard):raise ValueError('Nonfinite dual evidence')
    # Zero is independently a lower bound because hinge is nonnegative.
    return lam,max(0.,raw-guard),dict(raw_bound=raw,numerical_guard=guard)

def finished(out,provenance):
    out=Path(out)
    if not (out/'result.json').exists():return False
    r=read_json(out/'result.json')
    if r['provenance']!=provenance or digest(out/'witness.npz')!=r['witness_sha256']:raise ValueError('Finished LP provenance/hash mismatch')
    return True

def solve(C,b,owner,frames,n,radius,cfg,reference,out,provenance,deadline=float('inf')):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    if finished(out,provenance):return True
    dim=C.shape[1];tol=cfg['validation_tolerance'];ref=np.asarray(reference,dtype=float)
    assert C.shape==(len(b),dim) and (np.diff(owner)>=0).all()
    if abs(ref).max()>radius+tol:raise ValueError('Reference outside declared box')
    source,ws=scan(C,b,owner,np.zeros(dim),n);rank,wr=scan(C,b,owner,ref,n)
    best=ref.copy() if rank['mean_hinge']<=source['mean_hinge'] else np.zeros(dim)
    upper,_=scan(C,b,owner,best,n);active=np.unique(np.r_[ws,wr]);lower=0.;dualids=np.zeros(0,dtype=int);duallam=np.zeros(0);history=[];iteration=0
    for i in range(cfg['max_iterations']):
        loc=out/f'iterations/iter{i:03d}'
        if not (loc/'complete.json').exists():break
        j=read_json(loc/'complete.json')
        if j['provenance']!=provenance or digest(loc/'state.npz')!=j['sha256']:raise ValueError('LP resume hash/provenance mismatch')
        with np.load(loc/'state.npz',allow_pickle=False) as a:
            active=a['active'].copy();best=a['best'].copy();dualids=a['dualids'].copy();duallam=a['duallam'].copy()
        lower=j['lower'];history=j['history'];iteration=i+1
    upper,_=scan(C,b,owner,best,n)
    if len(dualids):
        _,check,_=certificate(C[dualids],b[dualids],owner[dualids],duallam,n,radius)
        if abs(check-lower)>1e-7:raise ValueError('Resumed dual bound differs')
    def converged():return upper['mean_hinge']-lower<=cfg['gap_absolute']+cfg['gap_relative']*upper['mean_hinge']
    reason='gap_tolerance' if converged() else 'iteration_limit'
    while iteration<cfg['max_iterations'] and not converged():
        if storage.STOP or time.monotonic()>=deadline:return False
        old_active=active.copy();ca=C[old_active];ba=b[old_active];oa=owner[old_active]
        retry=bool(history and history[-1]['added_rows']==0 and history[-1]['solver_status']!=0)
        seconds_limit=cfg.get('retry_solver_seconds',cfg['solver_seconds']) if retry else cfg['solver_seconds']
        slack=sparse.coo_matrix((-np.ones(len(ba)),(np.arange(len(ba)),oa)),shape=(len(ba),n)).tocsr()
        A=sparse.hstack([sparse.csr_matrix(ca),slack],format='csr');start=time.monotonic()
        result=linprog(np.r_[np.zeros(dim),np.full(n,1./n)],A_ub=A,b_ub=ba,
            bounds=[(-radius,radius)]*dim+[(0.,None)]*n,method='highs-ds',
            options=dict(time_limit=seconds_limit,primal_feasibility_tolerance=cfg['solver_tolerance'],dual_feasibility_tolerance=cfg['solver_tolerance']))
        candidate=best;cu=upper
        if result.x is not None and np.isfinite(result.x[:dim]).all():
            candidate=np.clip(result.x[:dim],-radius,radius);cu,worst=scan(C,b,owner,candidate,n)
            if cu['mean_hinge']<upper['mean_hinge']:
                best=candidate.copy();upper=cu
        else:_,worst=scan(C,b,owner,best,n)
        marg=getattr(getattr(result,'ineqlin',None),'marginals',None)
        if marg is not None and len(marg)==len(ba) and np.isfinite(marg).all():
            lam,lb,_=certificate(ca,ba,oa,-np.asarray(marg),n,radius)
            if lb>lower:
                nz=lam>0;dualids=old_active[nz];duallam=lam[nz];lower=lb
        if lower>upper['mean_hinge']+tol:raise ValueError('Invalid lower/upper bound ordering')
        active=np.unique(np.r_[old_active,worst]);added=len(active)-len(old_active)
        row=dict(iteration=iteration+1,master_rows=len(old_active),added_rows=added,solver_status=int(result.status),solver_message=str(result.message),seconds=time.monotonic()-start,solver_seconds_limit=seconds_limit,
            candidate_full_hinge=cu['mean_hinge'],upper=upper['mean_hinge'],lower=lower,gap=upper['mean_hinge']-lower)
        history.append(row);loc=out/f'iterations/iter{iteration:03d}';loc.mkdir(parents=True,exist_ok=True)
        atomic_npz(loc/'state.npz',active=active,best=best,dualids=dualids,duallam=duallam)
        atomic_json(loc/'complete.json',dict(provenance=provenance,sha256=digest(loc/'state.npz'),lower=lower,history=history));iteration+=1
        print(dict(case=provenance['case'],**row),flush=True)
        if converged():reason='gap_tolerance';break
        if not added:
            if result.status!=0 and seconds_limit<cfg.get('retry_solver_seconds',seconds_limit):continue
            reason='no_new_rows_without_gap_certificate';break
    if upper['max_violation']<=tol:classification='verified_feasible'
    elif lower>tol:classification='verified_infeasible_within_box'
    else:classification='unresolved'
    # Retain only nonzero dual support; sufficient to independently check the lower bound.
    atomic_npz(out/'witness.npz',delta=best,C=C[dualids],b=b[dualids],owner=owner[dualids],frames=frames[dualids],multipliers=duallam,row_ids=dualids)
    atomic_json(out/'result.json',dict(provenance=provenance,witness_sha256=digest(out/'witness.npz'),classification=classification,
        converged=converged(),stop_reason=reason,n_examples=n,n_constraints=len(b),dimension=dim,radius=radius,
        upper=upper['mean_hinge'],max_violation=upper['max_violation'],lower=lower,gap=upper['mean_hinge']-lower,
        source=source,rank=rank,rank_suboptimality_lower_bound=max(0.,rank['mean_hinge']-upper['mean_hinge']),
        rank_suboptimality_upper_bound=max(0.,rank['mean_hinge']-lower),history=history))
    return True
