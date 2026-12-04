"""Bounded mean-hinge LPs and independently checked dual lower bounds."""
import time
import numpy as np
from scipy import sparse
from scipy.optimize import linprog

def constraints(geometries,ids,step,alternate,q0,temperature,margin):
    matrices=[];rhs=[];owners=[];frames=[]
    dim=q0.shape[1];scale=np.sqrt(dim)*temperature
    for local,idx in enumerate(ids):
        g=geometries[idx];variant=1 if alternate else 0;v=g['v'].astype(np.float64);a=int(g['actions'][variant,step]);state=g['states'][variant,step].astype(np.float64)
        js=np.flatnonzero(np.arange(len(v))!=a);C=(v[js]-v[a])/scale
        matrices.append(C);rhs.append(-margin-C@(q0[step]+state));owners.extend([local]*len(js));frames.extend(js.tolist())
    return np.concatenate(matrices),np.concatenate(rhs),np.array(owners,dtype=np.int64),np.array(frames,dtype=np.int64)

def hinge_values(C,b,owner,delta,n):
    residual=C@delta-b;values=np.zeros(n,dtype=np.float64);np.maximum.at(values,owner,residual)
    return dict(mean_hinge=float(values.mean()),max_violation=float(max(0.,residual.max())))

def dual_bound(C,b,owner,multipliers,n,radius):
    # Projection onto lambda >= 0 and per-example sum(lambda) <= 1/n.
    lam=np.maximum(np.asarray(multipliers,dtype=np.float64),0.)
    mass=np.bincount(owner,weights=lam,minlength=n)
    factors=np.minimum(1.,(1./n)/(mass+1e-300));lam*=factors[owner]
    residual=C.T@lam
    raw=float(-b@lam-radius*np.abs(residual).sum())
    # Conservative floating-point allowance, not an exact rational certificate.
    guard=float(1e-8*(1+np.abs(b*lam).sum()+radius*(np.abs(C).T@lam).sum()))
    return lam,dict(dual_lower_bound=raw-guard,dual_raw_bound=raw,numerical_guard=guard,
        dual_max_group_mass=float(np.bincount(owner,weights=lam,minlength=n).max()))

def solve(C,b,owner,n,radius,cfg,reference_delta,polish=False):
    started=time.monotonic();dim=C.shape[1];tol=cfg['validation_tolerance'];rows=np.arange(len(b))
    slack=sparse.coo_matrix((-np.ones(len(b)),(rows,owner)),shape=(len(b),n)).tocsr()
    A=sparse.hstack([sparse.csr_matrix(C),slack],format='csr')
    result=linprog(np.r_[np.zeros(dim),np.full(n,1./n)],A_ub=A,b_ub=b,
        bounds=[(-radius,radius)]*dim+[(0.,None)]*n,method='highs-ds',
        options=dict(time_limit=cfg['solver_seconds'],primal_feasibility_tolerance=cfg['solver_tolerance'],dual_feasibility_tolerance=cfg['solver_tolerance']))
    delta=None;lam=np.zeros(len(b));info=dict(solver_status=int(result.status),solver_message=str(result.message),
        seconds=time.monotonic()-started,classification='unresolved',radius=radius,n_examples=n,n_constraints=len(b),dimension=dim,
        source=hinge_values(C,b,owner,np.zeros(dim),n),round7=hinge_values(C,b,owner,reference_delta,n),
        round7_inside_box=bool(np.max(abs(reference_delta))<=radius+tol),candidate=None,certificate=None)
    if result.x is not None and np.isfinite(result.x[:dim]).all():
        # Clipping gives an exactly box-bounded candidate for independent checking.
        delta=np.clip(result.x[:dim],-radius,radius);info['candidate']=hinge_values(C,b,owner,delta,n)
        if polish and result.status==0:
            # For full-query diagnostic replay, avoid arbitrary extreme-point ties.
            # Attempt the nearest-to-RANK solution at the same optimal mean hinge.
            start2=time.monotonic();base=sparse.hstack([A,sparse.csr_matrix((len(b),1))],format='csr')
            budget=sparse.csr_matrix(np.r_[np.zeros(dim),np.full(n,1./n),0.][None])
            ident=sparse.eye(dim,format='csr');empty=sparse.csr_matrix((dim,n));minus_one=sparse.csr_matrix(-np.ones((dim,1)))
            upper=sparse.hstack([ident,empty,minus_one]);lower=sparse.hstack([-ident,empty,minus_one])
            mat=sparse.vstack([base,budget,upper,lower],format='csr')
            rhs=np.r_[b,float(result.fun)+tol,reference_delta,-reference_delta]
            polished=linprog(np.r_[np.zeros(dim+n),1.],A_ub=mat,b_ub=rhs,
                bounds=[(-radius,radius)]*dim+[(0.,None)]*(n+1),method='highs-ds',
                options=dict(time_limit=cfg['solver_seconds'],primal_feasibility_tolerance=cfg['solver_tolerance'],dual_feasibility_tolerance=cfg['solver_tolerance']))
            info.update(polish_status=int(polished.status),polish_seconds=time.monotonic()-start2,polish_candidate_used=False)
            if polished.x is not None and np.isfinite(polished.x[:dim]).all():
                trial=np.clip(polished.x[:dim],-radius,radius);hv=hinge_values(C,b,owner,trial,n)
                if hv['mean_hinge']<=float(result.fun)+2*tol and (info['candidate']['max_violation']>tol or hv['max_violation']<=tol):
                    delta=trial;info['candidate']=hv;info['polish_candidate_used']=True
        if info['candidate']['max_violation']<=tol:info['classification']='verified_feasible'
    marg=getattr(getattr(result,'ineqlin',None),'marginals',None)
    if marg is not None and len(marg)==len(b) and np.isfinite(marg).all():
        lam,certificate=dual_bound(C,b,owner,-np.asarray(marg),n,radius);info['certificate']=certificate
        if certificate['dual_lower_bound']>tol:
            if info['classification']=='verified_feasible':raise ValueError('Primal and dual conclusions contradict')
            info['classification']='verified_infeasible_within_box'
        if info['candidate'] is not None:
            gap=info['candidate']['mean_hinge']-certificate['dual_lower_bound']
            if gap < -tol:raise ValueError('Invalid dual lower bound')
            info['checked_primal_dual_gap']=gap
    return info,delta,lam
