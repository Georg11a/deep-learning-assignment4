"""Independent R8 saved-geometry/certificate/prediction audit; no new fitting or test inference."""
from pathlib import Path
import sys,json,csv,hashlib
from collections import Counter,defaultdict
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from speechlab.common import digest,signature,read_json
from speechlab.metrics import metrics
from experiments.controlled_rl_round5.engine import load_model
from experiments.query_constraints_round8.geometry import selection
from experiments.query_constraints_round8.run import cases
IMPORT=ROOT/'verification/imports/round8_20261129_165047'
R=IMPORT/'runs/round8_query_constraints_v1'
R7=ROOT/'verification/imports/round7_20261128_134229/runs/round7_greedy_alignment_v1'
R5=ROOT/'verification/imports/round5_20261128_035258/runs/round5_controlled_rl_v1'
p=read_json(R/'protocol.json');sig=signature(p);torch.set_num_threads(2)
assert not p['smoke'] and not any(p[k] for k in ['inner_evaluated','outer_evaluated','test_evaluated'])
assert p['source_signature']==signature(read_json(R7/'protocol.json'))
for name,h in p['code_hashes'].items():assert digest(ROOT/name)==h,name
for line in (IMPORT/'experiments/query_constraints_round8/release_sha256.txt').read_text().splitlines():
    sha,name=line.split('  ',1);assert digest(IMPORT/name)==sha
def arrays(path):
    with np.load(path,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
classes=Counter();solver=Counter();rows=[];lp_rows=[];state_error=0.;feasible_max=0.;min_infeasible=float('inf');max_gap=0.;nc=0;stats=defaultdict(list);greedy_error=0.;selected_greedy_checked=0;near_tie_replays=[]
def mv(a,x):return np.einsum('ij,j->i',a,x,optimize=False)
for key,selected in p['selections'].items():
    d=R/key;bank=arrays(R7/key/'bank/candidates.npz');info7=read_json(R7/key/'RANK/run_info.json')
    assert selected==selection(R7/key/'bank/candidates.npz',16)
    assert p['assets'][key]==dict(parent=digest(R5/key/'RL/final.pt'),rank=digest(R7/key/'RANK/final.pt'),bank=digest(R7/key/'bank/candidates.npz'),rank_info=digest(R7/key/'RANK/run_info.json'))
    gi=read_json(d/'geometry/complete.json');assert gi['protocol']==sig and gi['role']=='train'
    for name,sha in gi['hashes'].items():assert digest(d/'geometry'/name)==sha
    qs=arrays(d/'geometry/queries.npz');q0=qs['q0'].astype(float);qr=qs['qrank'].astype(float)
    m,_=load_model(R5/key/'RL/final.pt','cpu');mr,_=load_model(R7/key/'RANK/final.pt','cpu')
    np.testing.assert_array_equal(q0,m.queries.detach().numpy());np.testing.assert_array_equal(qr,mr.queries.detach().numpy())
    stats['rank_max_coordinate_delta'].append(float(abs(qr-q0).max()))
    gg=[arrays(d/'geometry'/f'clip{i:03d}.npz') for i in range(len(selected))]
    # Validate saved recurrent states directly from saved v, independent of constraints code.
    with torch.no_grad():
        for item,g in zip(selected,gg):
            np.testing.assert_array_equal(g['actions'],item['actions'])
            for variant in range(2):
                state=torch.zeros(1,m.dim);zs=[]
                for k in range(4):
                    error=float(np.max(abs(state.numpy()[0]-g['states'][variant,k])));state_error=max(state_error,error)
                    np.testing.assert_allclose(state.numpy()[0],g['states'][variant,k],atol=2e-5,rtol=2e-5)
                    state=m.cell(torch.from_numpy(g['v'][g['actions'][variant,k]][None]),state);zs.append(m.norm(state))
                logits,_=m.readout(torch.stack(zs,1));assert logits.argmax(1).item()==item['y']
    for spec in cases(selected,p['cfg']):
        dest=d/'lp'/spec['id'];r=read_json(dest/'result.json');w=arrays(dest/'witness.npz')
        assert r['provenance']==dict(protocol=sig,geometry_sha256=digest(d/'geometry/complete.json'),case=spec)
        assert digest(dest/'witness.npz')==r['witness_sha256']
        matrices=[];rhs=[];owner=[]
        for local,idx in enumerate(spec['ids']):
            g=gg[idx];v=g['v'].astype(float);variant=int(spec['alternate']);a=int(g['actions'][variant,spec['step']]);state=g['states'][variant,spec['step']].astype(float)
            other=np.delete(np.arange(len(v)),a);mat=(v[other]-v[a])/(np.sqrt(q0.shape[1])*p['cfg']['temperature'])
            matrices.append(mat);rhs.append(-spec['margin']-mv(mat,q0[spec['step']]+state));owner.extend([local]*len(other))
        C=np.concatenate(matrices);b=np.concatenate(rhs);owner=np.array(owner);n=len(spec['ids']);delta=w['delta'];lam=w['multipliers'];radius=spec['radius']
        assert np.isfinite(delta).all() and np.isfinite(lam).all();assert (lam>=0).all()
        assert np.bincount(owner,weights=lam,minlength=n).max()<=1/n+1e-12
        raw=float(-np.sum(b*lam)-radius*abs(mv(C.T,lam)).sum());guard=float(1e-8*(1+abs(b*lam).sum()+radius*mv(abs(C).T,lam).sum()));lb=raw-guard
        assert np.isfinite(C).all() and np.isfinite(b).all() and np.isfinite(lb)
        if r['certificate']:assert abs(lb-r['certificate']['dual_lower_bound'])<1e-8
        def check_point(x,saved):
            residual=mv(C,x)-b;hi=np.zeros(n);np.maximum.at(hi,owner,residual);assert np.isfinite(residual).all()
            assert abs(hi.mean()-saved['mean_hinge'])<1e-9
            assert abs(max(0.,residual.max())-saved['max_violation'])<1e-9
            return float(hi.mean()),float(max(0.,residual.max()))
        check_point(np.zeros(C.shape[1]),r['source']);check_point(qr[spec['step']]-q0[spec['step']],r['round7'])
        if delta.size:
            assert abs(delta).max()<=radius+1e-12
            val,violation=check_point(delta,r['candidate']);assert val>=lb-1e-6
            max_gap=max(max_gap,val-lb)
        if r['classification']=='verified_feasible':assert violation<=1e-6;feasible_max=max(feasible_max,violation)
        elif r['classification']=='verified_infeasible_within_box':assert lb>1e-6;min_infeasible=min(min_infeasible,lb)
        else:raise AssertionError('Unexpected unresolved case')
        classes[r['classification']]+=1;solver[r['solver_status']]+=1;nc+=1
        lp_rows.append(dict(model=key,group=spec['group'],margin=spec['margin'],radius=radius,step=spec['step'],classification=r['classification'],candidate_hinge=val,lower_bound=lb,round7_hinge=r['round7']['mean_hinge'],polish_used=r.get('polish_candidate_used')))
    fold=next(x for x in p['folds'] if f"fold{x['fold']}"==key.split('/')[0]);train=[x for x in fold['rows'] if x['role']=='train'];targets=bank['actions'][np.arange(len(train)),bank['target_index']];kind=bank['kind'];eligible=kind>0
    for method in ['SOURCE','RANK','LP_radius_0.1','LP_radius_1']:
        ed=d/'train_replay'/method;e=read_json(ed/'evaluation.json');assert not e['skipped'];assert e['provenance']['role']=='train' and e['provenance']['protocol']==sig and e['provenance']['assets']==p['assets'][key]
        for name,sha in e['hashes'].items():assert digest(ed/name)==sha
        a=arrays(ed/'predictions.npz');q=arrays(ed/'diagnostic_queries.npz')['queries'];correct=a['prob'].argmax(1)==a['y']
        if method=='SOURCE':np.testing.assert_array_equal(q,q0)
        elif method=='RANK':np.testing.assert_array_equal(q,qr)
        else:
            rad=float(method.split('_')[-1]);want=np.stack([q0[k]+arrays(d/'lp'/f'shared/joint/margin_0.1/radius_{rad:g}/step{k}/witness.npz')['delta'] for k in range(4)])
            np.testing.assert_array_equal(q,want);stats[method+'_max_coordinate_delta'].append(float(abs(q-q0).max()))
        for k,rk in [('names','name'),('actors','actor'),('y','y')]:np.testing.assert_array_equal(a[k],[x[rk] for x in train])
        assert np.isfinite(a['prob']).all() and (a['prob']>=0).all();np.testing.assert_allclose(a['prob'].sum(1),1,atol=2e-6)
        met=metrics(a['prob'],a['y'])
        for k in ['accuracy','macro_f1','nll','uar','ece_10_bins']:assert abs(met[k]-e['metrics'][k])<2e-6
        assert met['confusion']==e['metrics']['confusion']
        counts=dict(n=len(train),correct=int(correct.sum()),eligible=int(eligible.sum()),target_match=int(((a['actions']==targets).all(1)&eligible).sum()),rescuable=int((kind==2).sum()),rescued=int((correct&(kind==2)).sum()),preserve=int((kind==1).sum()),preserved=int((correct&(kind==1)).sum()))
        for k,v in counts.items():assert e['counts'][k]==v
        ix=np.array([s['index'] for s in selected]);sel_match=float((a['actions'][ix]==np.array([s['actions'][0] for s in selected])).all(1).mean());sel_acc=float(correct[ix].mean())
        assert sel_match==e['selected_target_sequence_agreement'] and sel_acc==e['selected_accuracy']
        # Independent CPU greedy rollout from extracted v, without original rollout helper.
        with torch.no_grad():
            qt=torch.from_numpy(q).float()
            for local,g in enumerate(gg):
                v=torch.from_numpy(g['v']);state=torch.zeros(1,m.dim);acts=[];zs=[];first_gap=None
                for k in range(4):
                    score=(v*(state+qt[k])).sum(1)/np.sqrt(m.dim)/p['cfg']['temperature'];act=score.argmax().item()
                    if first_gap is None and act!=a['actions'][ix[local],k]:first_gap=float(score[act]-score[a['actions'][ix[local],k]])
                    acts.append(act)
                    state=m.cell(v[act:act+1],state);zs.append(m.norm(state))
                logits,_=m.readout(torch.stack(zs,1));prob=logits.softmax(1).numpy()[0]
                if first_gap is None:
                    np.testing.assert_allclose(prob,a['prob'][ix[local]],atol=2e-5,rtol=2e-5)
                    greedy_error=max(greedy_error,float(abs(prob-a['prob'][ix[local]]).max()))
                else:
                    assert first_gap<1e-4,(key,method,selected[local]['name'],first_gap)
                    assert method!='LP_radius_1','Positive-margin witness should not have a near-tie target divergence'
                    near_tie_replays.append(dict(model=key,method=method,name=selected[local]['name'],first_divergence_logit_gap=first_gap,prediction_changed=int(prob.argmax())!=int(a['prob'][ix[local]].argmax())))
                selected_greedy_checked+=1
        assert abs(e['dataset_objective']-e['mean_hinge']-.02*e['kl'])<1e-12
        if method in ['SOURCE','RANK']:
            old=info7['initial_train_mechanism' if method=='SOURCE' else 'final_train_mechanism'];assert e['counts']=={k:old[k] for k in e['counts']}
            assert abs(e['mean_hinge']-old['mean_margin_violation'])<1e-5
        mask=np.ones(len(train),dtype=bool);mask[ix]=False
        rows.append(dict(model=key,method=method,accuracy=met['accuracy'],macro_f1=met['macro_f1'],nll=met['nll'],objective=e['dataset_objective'],hinge=e['mean_hinge'],kl=e['kl'],selected_agreement=sel_match,selected_accuracy=sel_acc,remaining_train_f1=metrics(a['prob'][mask],a['y'][mask])['macro_f1'],harmed=counts['preserve']-counts['preserved'],unsupported_correct=int((correct&(kind==0)).sum()),**counts))
    print('Audited '+key,flush=True)
agg={}
for method in ['SOURCE','RANK','LP_radius_0.1','LP_radius_1']:
    rr=[x for x in rows if x['method']==method]
    agg[method]={k:float(np.mean([x[k] for x in rr])) for k in ['accuracy','macro_f1','nll','objective','hinge','kl','selected_agreement','selected_accuracy','remaining_train_f1']}
    agg[method].update({k+'_sum':sum(x[k] for x in rr) for k in ['n','correct','rescued','harmed','unsupported_correct','preserve']})
    agg[method]['models_lower_objective_than_rank']=sum(x['objective']<next(a['objective'] for a in rows if a['model']==x['model'] and a['method']=='RANK')-1e-8 for x in rr)
    agg[method]['models_higher_f1_than_rank']=sum(x['macro_f1']>next(a['macro_f1'] for a in rows if a['model']==x['model'] and a['method']=='RANK') for x in rr)
audit=dict(audit_pass=True,source_models=9,lp_cases_recomputed=nc,classifications=dict(classes),solver_statuses=dict(solver),saved_predictions_recomputed=len(rows),recurrent_state_max_abs_error=state_error,
    selected_greedy_replays_checked=selected_greedy_checked,selected_greedy_max_probability_error_same_path=greedy_error,cross_compute_near_tie_replays=near_tie_replays,
    feasible_max_violation=feasible_max,min_infeasible_dual_lower_bound=min_infeasible,max_primal_dual_gap=max_gap,query_delta_ranges={k:[min(v),max(v)] for k,v in stats.items()},
    aggregate_model_means=agg,per_model_train=rows,unique_selected_clips=len({x['name'] for s in p['selections'].values() for x in s}),
    limitations=['Means are across nine overlapping TRAIN fold/seed sets, not OOF or test performance.', 'No raw TRAIN features in this result bundle: full-TRAIN hinge/KL not independently rerun. Their source/RANK values checked against R7, arithmetic checked; LP certificates independently recomputed from supplied geometry.', 'Stored geometry state recurrence checked against frozen checkpoint; raw encoder feature extraction not independently rerun.', 'Feasible subset does not imply feasible full TRAIN set.', '53/288 selected LP_radius_0.1 CPU geometry rollouts chose a different action at a first-divergence logit gap below 6e-7; 24 changed class. Stored GPU metrics remain as reported; this is cross-computation sensitivity, not an exact CPU reproduction. All 288 LP_radius_1 positive-margin witness paths reproduced.'])
assert nc==1728 and len(rows)==36
(ROOT/'verification/round8_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
print(json.dumps({k:v for k,v in audit.items() if k!='per_model_train'},indent=2))
