"""Round 7 artifact audit, independent prediction/bank recomputation; no GPU inference."""
from pathlib import Path
import sys,json,csv
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from speechlab.common import read_json,digest,signature
from speechlab.metrics import metrics
from experiments.controlled_rl_round5.engine import load_model
from experiments.controlled_rl_round5.policy import frozen_hash
R=ROOT/'verification/imports/round7_20261128_134229/runs/round7_greedy_alignment_v1'
P=ROOT/'verification/imports/round5_20261128_035258/runs/round5_controlled_rl_v1'
R4=ROOT/'verification/imports/round4_20261128_024358/runs/round4_cross_actor_v1'
p=read_json(R/'protocol.json');sig=signature(p);gate=read_json(R/'outer_gate.json')
assert gate['protocol']==sig and not p['smoke'] and not p['old_test_evaluated']
assert p['source_signature']==signature(read_json(P/'protocol.json'))
assert p['cfg']==dict(epochs=10,batch_size=32,bank_batch_size=16,lr=.0001,group=8,temperature=.1,kl_weight=.02,margin=.1,dim=256)
for k,v in p['code_hashes'].items():assert digest(ROOT/k)==v,k
def arrays(path):
    with np.load(path,allow_pickle=False) as a:return {k:a[k].copy() for k in a.files}
eval_count=0
for path in R.rglob('evaluation.json'):
    e=read_json(path);a=arrays(path.parent/'predictions.npz');assert digest(path.parent/'predictions.npz')==e['prediction_sha256']
    assert np.isfinite(a['prob']).all() and (a['prob']>=0).all();np.testing.assert_allclose(a['prob'].sum(1),1,atol=2e-6)
    score=metrics(a['prob'],a['y'])
    for k in ['accuracy','macro_f1','nll','uar','ece_10_bins']:assert abs(score[k]-e['metrics'][k])<2e-6
    assert score['confusion']==e['metrics']['confusion'];eval_count+=1
assert eval_count==90,eval_count
banks=[];runs=[];history=[];outer_actors=[];n_ck=0
methods=['CONT_RL','IMITATE','RANK']
for fold in p['folds']:
    f=fold['fold'];sets=[set(fold[role+'_actors']) for role in ['train','inner','outer']]
    assert all(not sets[i]&sets[j] for i in range(3) for j in range(i+1,3))
    assert not set.union(*sets)&set(read_json(R4/'protocol.json')['plan']['old_test_actors_excluded']);outer_actors+=fold['outer_actors']
    for s in p['seeds']:
        sub=f'fold{f}/seed{s}';d=R/sub;parent=P/sub/'RL/final.pt';assert digest(parent)==p['parents'][sub]==gate['parents'][sub]
        original,_=load_model(parent,torch.device('cpu'));frozen=frozen_hash(original)
        bi=read_json(d/'bank/complete.json');assert bi['protocol']==sig and bi['parent_sha256']==digest(parent) and bi['role']=='train'
        assert bi['sha256']==digest(d/'bank/candidates.npz');b=arrays(d/'bank/candidates.npz');rows=[r for r in fold['rows'] if r['role']=='train']
        for k,rk in [('names','name'),('actors','actor'),('y','y')]:np.testing.assert_array_equal(b[k],[r[rk] for r in rows])
        n=len(rows);assert b['prob'].shape==(n,9,6) and b['actions'].shape==(n,9,4)
        assert np.isfinite(b['prob']).all() and (b['prob']>=0).all() and (b['actions']>=0).all();np.testing.assert_allclose(b['prob'].sum(2),1,atol=2e-6)
        correct=b['prob'].argmax(2)==b['y'][:,None];gold=np.take_along_axis(b['prob'],np.broadcast_to(b['y'][:,None,None],(n,9,1)),axis=2).squeeze(2)
        target=np.where(correct[:,0]|~correct.any(1),0,np.where(correct,gold,-1).argmax(1))
        kind=np.where(correct[:,0],1,np.where(correct.any(1),2,0))
        np.testing.assert_array_equal(target,b['target_index']);np.testing.assert_array_equal(kind,b['kind'])
        for k,v in [('n',n),('preserve_correct',int((kind==1).sum())),('rescuable_wrong',int((kind==2).sum())),('unsupported_wrong',int((kind==0).sum()))]:assert bi[k]==v
        banks.append(dict(fold=f,seed=s,**bi))
        for m in methods:
            dest=d/m;info=read_json(dest/'run_info.json');cfg=read_json(dest/'config.json');h=read_json(dest/'history.json')
            assert cfg['protocol']==sig and cfg['cfg']==p['cfg'] and cfg['parent_sha256']==digest(parent) and cfg['bank_sha256']==bi['sha256']
            assert info['config_signature']==signature(cfg) and info['trainable_parameters']==1024 and not info['outer_used_for_training_or_selection']
            assert info['final_epoch']==10 and [r['epoch'] for r in h]==list(range(1,11)) and info['updates']==10*((n+31)//32)
            ck=dest/'final.pt';assert digest(ck)==info['final_sha256']==gate['hashes'][str(ck.relative_to(R))]
            model,_=load_model(ck,torch.device('cpu'));assert frozen_hash(model)==frozen==info['frozen_sha256']
            for k,v in original.state_dict().items():
                if k!='queries':assert torch.equal(v,model.state_dict()[k])
            n_ck+=1
            for ep in ['initial','final']:
                a=arrays(dest/f'inner_{ep}/predictions.npz');rows_inner=[r for r in fold['rows'] if r['role']=='inner']
                for k,rk in [('names','name'),('actors','actor'),('y','y')]:np.testing.assert_array_equal(a[k],[r[rk] for r in rows_inner])
                ev=read_json(dest/f'inner_{ep}/evaluation.json');assert ev['provenance']==dict(config_signature=signature(cfg),epoch=0 if ep=='initial' else 10)
                if ep=='initial':
                    old=arrays(parent.parent/'inner_final/predictions.npz')
                    np.testing.assert_array_equal(a['actions'],old['actions']);np.testing.assert_array_equal(a['prob'].argmax(1),old['prob'].argmax(1));np.testing.assert_allclose(a['prob'],old['prob'],atol=1e-5,rtol=1e-5)
                mech=info[ep+'_train_mechanism'];assert mech['n']==n and mech['eligible']==int((kind>0).sum())
                assert mech['rescuable']==bi['rescuable_wrong'] and mech['preserve']==bi['preserve_correct']
                for name,aa,bb in [('greedy_train_accuracy','correct','n'),('target_sequence_agreement','target_match','eligible'),('target_prefix_top1','prefix_matches','eligible'),('rescue_realization','rescued','rescuable'),('preserved_correct_fraction','preserved','preserve')]:
                    factor=4 if name=='target_prefix_top1' else 1;assert abs(mech[name]-mech[aa]/(factor*mech[bb]))<1e-12
            runs.append(dict(fold=f,seed=s,method=m,**info));history.extend(dict(fold=f,seed=s,method=m,**r) for r in h)
        for m in ['BASE']+methods:
            dest=d/m/'outer_final';ev=read_json(dest/'evaluation.json');ck=parent if m=='BASE' else d/m/'final.pt'
            assert ev['provenance']==dict(protocol=sig,checkpoint_sha256=digest(ck),method=m,role='outer',endpoint='final')
            a=arrays(dest/'predictions.npz');rows_outer=[r for r in fold['rows'] if r['role']=='outer']
            for k,rk in [('names','name'),('actors','actor'),('y','y')]:np.testing.assert_array_equal(a[k],[r[rk] for r in rows_outer])
            if m=='BASE':
                old=arrays(parent.parent/'outer_final/predictions.npz')
                for k in ['actions','y','names','actors']:np.testing.assert_array_equal(a[k],old[k])
                np.testing.assert_allclose(a['prob'],old['prob'],atol=1e-5,rtol=1e-5)
assert len(outer_actors)==len(set(outer_actors))==73
oof={};agg={};f1_fold={}
for m in ['BASE']+methods:
    scores=[]
    for s in p['seeds']:
        pieces=[]
        for f in range(3):
            a=arrays(R/f'fold{f}/seed{s}/{m}/outer_final/predictions.npz');f1_fold[m,s,f]=metrics(a['prob'],a['y'])['macro_f1'];pieces.append(a)
        merged={k:np.concatenate([a[k] for a in pieces]) for k in pieces[0]};ix=np.argsort(merged['names']);merged={k:v[ix] for k,v in merged.items()}
        saved=arrays(R/f'oof/{m}_s{s}_final.npz')
        for k,v in merged.items():np.testing.assert_array_equal(v,saved[k])
        assert len(set(merged['names']))==5967 and len(set(merged['actors']))==73
        oof[m,s]=merged;scores.append(metrics(merged['prob'],merged['y']))
    agg[m]={k:float(np.mean([v[k] for v in scores])) for k in ['macro_f1','accuracy','nll']};agg[m]['f1_sd']=float(np.std([v['macro_f1'] for v in scores],ddof=1));agg[m]['seed_f1']=[v['macro_f1'] for v in scores]
pairs=[]
for a,b in [('RANK','IMITATE'),('RANK','CONT_RL'),('RANK','BASE'),('CONT_RL','BASE')]:
    delta=[];repaired=broken=0
    for actor in sorted(outer_actors):
        vals=[]
        for s in p['seeds']:
            aa=oof[a,s];bb=oof[b,s];mask=aa['actors']==actor;ca=aa['prob'][mask].argmax(1)==aa['y'][mask];cb=bb['prob'][mask].argmax(1)==bb['y'][mask]
            vals.append(ca.mean()-cb.mean());repaired+=int((ca&~cb).sum());broken+=int((~ca&cb).sum())
        delta.append(np.mean(vals))
    delta=np.array(delta);rng=np.random.default_rng(123);ci=np.quantile(delta[rng.integers(0,73,(5000,73))].mean(1),[.025,.975])
    fd=[f1_fold[a,s,f]-f1_fold[b,s,f] for s in p['seeds'] for f in range(3)]
    pairs.append(dict(comparison=a+' minus '+b,f1_difference_pp=100*(agg[a]['macro_f1']-agg[b]['macro_f1']),seed_differences_pp=(100*(np.array(agg[a]['seed_f1'])-np.array(agg[b]['seed_f1']))).tolist(),
        fold_seed_wins=int((np.array(fd)>0).sum()),fold_seed_differences_pp=(100*np.array(fd)).tolist(),actor_accuracy_ci_pp=(100*ci).tolist(),actors_improved=int((delta>1e-12).sum()),actors_declined=int((delta< -1e-12).sum()),repaired_prediction_cases=repaired,broken_prediction_cases=broken))
mechs={}
for m in methods:
    rr=[r for r in runs if r['method']==m];h=[r for r in history if r['method']==m]
    stat={}
    for k in ['greedy_train_accuracy','target_sequence_agreement','target_prefix_top1','mean_margin_violation','rescue_realization','preserved_correct_fraction']:
        stat[k]=[float(np.mean([r[e+'_train_mechanism'][k] for r in rr])) for e in ['initial','final']]
    totals={k:sum(r['final_train_mechanism'][k] for r in rr) for k in ['n','correct','rescued','preserve','preserved','rescuable']}
    totals.update(original_correct=sum(r['initial_train_mechanism']['correct'] for r in rr),harmed_preserved=totals['preserve']-totals['preserved'],unsupported_now_correct=totals['correct']-totals['preserved']-totals['rescued'])
    stat['counts_across_fold_seed_cases']=totals;stat['training_seconds_sum']=sum(r['seconds'] for r in rr)
    stat['gradient_clipping_mean']=float(np.mean([r['gradient_clipped'] for r in h]));stat['final_query_norm_mean']=float(np.mean([r['query_l2_from_initial'] for r in h if r['epoch']==10]))
    mechs[m]=stat
result=dict(audit_pass=True,zip_sha256=digest('/Users/georgia/Downloads/hw4-round7-greedy-alignment-results-20261128_134229UTC.zip'),
    candidate_banks_verified=9,candidate_clip_fold_seed_cases=sum(b['n'] for b in banks),candidate_trajectories=sum(b['n']*9 for b in banks),
    candidate_correct_fraction_mean=float(np.mean([b['candidate_correct_fraction'] for b in banks])),rescuable_wrong_total=sum(b['rescuable_wrong'] for b in banks),
    checkpoints_verified=n_ck,training_epochs_verified=len(history),evaluations_recomputed=eval_count,source_parents_verified=9,frozen_parameters_exactly_unchanged=True,
    old_test_excluded=True,aggregate=agg,paired=pairs,train_mechanisms=mechs,practical_threshold_met=agg['RANK']['macro_f1']-agg['BASE']['macro_f1']>=.005 and agg['RANK']['macro_f1']>max(agg['CONT_RL']['macro_f1'],agg['IMITATE']['macro_f1']),
    limits='Prediction/bank and checkpoint artifact audit. Training mechanism counts/formulas checked, not rerun from features; raw frame caches absent. Reused actor folds, conditional Accuracy intervals, not independent confirmation.')
(ROOT/'verification/round7_audit.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
