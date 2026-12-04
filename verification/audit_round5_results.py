"""Audit uploaded Round 5 artifacts without executing their bundled code."""
from pathlib import Path
import json,sys,csv
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from speechlab.common import read_json,digest,signature
from speechlab.metrics import metrics
from experiments.controlled_rl_round5.policy import frozen_hash
from experiments.controlled_rl_round5.engine import load_model

R=ROOT/'verification/imports/round5_20261128_035258/runs/round5_controlled_rl_v1'
P=ROOT/'verification/imports/round4_20261128_024358/runs/round4_cross_actor_v1'
p=read_json(R/'protocol.json');sig=signature(p);gate=read_json(R/'outer_gate.json')
assert gate['protocol']==sig and not p['smoke'] and not p['old_test_evaluated']
assert p['source_protocol_signature']==signature(read_json(P/'protocol.json'))
assert p['cfg']==dict(epochs=10,batch_size=32,lr=.0001,group=8,temperature=.1,kl_weight=.02,diagnostic_temperatures=[0.,.1,1.],diagnostic_repeats=20,dim=256)
for name,sha in p['code_hashes'].items():assert digest(ROOT/name)==sha,name
def arrays(path):
    with np.load(path,allow_pickle=False) as a:return {k:a[k].copy() for k in a.files}
count=0
for file in R.rglob('evaluation.json'):
    e=read_json(file);a=arrays(file.parent/'predictions.npz')
    assert e['prediction_sha256']==digest(file.parent/'predictions.npz')
    assert np.isfinite(a['prob']).all() and (a['prob']>=0).all()
    np.testing.assert_allclose(a['prob'].sum(1),1.,atol=2e-6)
    s=metrics(a['prob'],a['y'])
    for k in ['accuracy','macro_f1','uar','nll','ece_10_bins']:assert abs(s[k]-e['metrics'][k])<2e-6,(file,k)
    assert s['confusion']==e['metrics']['confusion'];count+=1
assert count==477,count
history=[];runs=[];seen=[];diag=[]
for f in p['folds']:
    fi=f['fold'];sets=[set(f[r+'_actors']) for r in ['train','inner','outer']]
    assert all(not sets[i]&sets[j] for i in range(3) for j in range(i+1,3))
    assert not set.union(*sets)&set(read_json(P/'protocol.json')['plan']['old_test_actors_excluded'])
    seen.extend(f['outer_actors'])
    for seed in p['seeds']:
        sub=f'fold{fi}/seed{seed}';d=R/sub;parent=P/sub/'L_ALIGN/best.pt'
        assert digest(parent)==p['parents'][sub]==gate['parents'][sub]
        original,_=load_model(parent,torch.device('cpu'));frozen=frozen_hash(original)
        z=arrays(d/'diagnosis/temp_0/draw0/predictions.npz');prev=arrays(parent.parent/'inner_best/predictions.npz')
        for k in ['names','y','actors','actions']:np.testing.assert_array_equal(z[k],prev[k])
        np.testing.assert_allclose(z['prob'],prev['prob'],atol=1e-5,rtol=1e-5)
        c=read_json(d/'diagnosis/complete.json');assert c['protocol']==sig and c['parent_sha256']==digest(parent) and len(c['rows'])==41
        for row in c['rows']:
            dd=d/f"diagnosis/temp_{row['temperature']:g}/draw{row['draw']}"
            ev=read_json(dd/'evaluation.json');assert ev['provenance']==dict(protocol=sig,parent_sha256=digest(parent),temperature=row['temperature'],sampling_seed=1001+row['draw'],role='inner')
            assert row['macro_f1']==ev['metrics']['macro_f1'];diag.append(dict(fold=fi,seed=seed,**row))
        for method in ['CE','RL']:
            dest=d/method;i=read_json(dest/'run_info.json');cfg=read_json(dest/'config.json');h=read_json(dest/'history.json')
            assert i['config_signature']==signature(cfg) and cfg['protocol']==sig and cfg['parent_sha256']==digest(parent)
            assert cfg['trainable']=='queries only' and cfg['cfg']==p['cfg']
            assert [x['epoch'] for x in h]==list(range(1,11)) and i['final_epoch']==10 and i['frozen_sha256']==frozen
            assert i['updates']==10*((sum(r['role']=='train' for r in f['rows'])+31)//32)
            scores=[read_json(dest/'inner_initial/evaluation.json')['metrics']['macro_f1']]+[r['inner_f1'] for r in h]
            assert i['best_epoch']==int(np.argmax(scores))
            for ep in ['best','final']:
                ck=dest/(ep+'.pt');assert digest(ck)==i[ep+'_sha256']==gate['hashes'][str(ck.relative_to(R))]
                model,_=load_model(ck,torch.device('cpu'));assert frozen_hash(model)==frozen
                for key,value in original.state_dict().items():
                    if key!='queries':assert torch.equal(value,model.state_dict()[key])
            runs.append(dict(fold=fi,seed=seed,method=method,**i))
            history.extend(dict(fold=fi,seed=seed,method=method,**row) for row in h)
        for method in ['BASE','CE','RL']:
            for ep in ['best','final']:
                ev=read_json(d/method/f'outer_{ep}/evaluation.json')
                ck=parent if method=='BASE' else d/method/(ep+'.pt')
                assert ev['provenance']==dict(protocol=sig,checkpoint_sha256=digest(ck),method=method,endpoint=ep,role='outer')
                a=arrays(d/method/f'outer_{ep}/predictions.npz');rows=[r for r in f['rows'] if r['role']=='outer']
                for k,rk in [('names','name'),('y','y'),('actors','actor')]:np.testing.assert_array_equal(a[k],[r[rk] for r in rows])
                if method=='BASE':
                    old=arrays(parent.parent/'outer_best/predictions.npz')
                    for k in ['names','y','actors','actions']:np.testing.assert_array_equal(a[k],old[k])
                    np.testing.assert_allclose(a['prob'],old['prob'],atol=1e-5,rtol=1e-5)
assert len(seen)==len(set(seen))==73
oof={};aggregates={};folds={}
for method in ['BASE','CE','RL']:
    for ep in ['final','best']:
        vals=[]
        for seed in p['seeds']:
            parts=[arrays(R/f"fold{f['fold']}/seed{seed}/{method}/outer_{ep}/predictions.npz") for f in p['folds']]
            for f,a in zip(p['folds'],parts):folds[(method,ep,seed,f['fold'])]=metrics(a['prob'],a['y'])['macro_f1']
            merged={k:np.concatenate([a[k] for a in parts]) for k in ['prob','y','names','actors','actions']}
            idx=np.argsort(merged['names']);merged={k:v[idx] for k,v in merged.items()}
            stored=arrays(R/f'oof/{method}_s{seed}_{ep}.npz')
            for k,v in merged.items():np.testing.assert_array_equal(v,stored[k])
            assert len(set(merged['names']))==5967 and len(set(merged['actors']))==73
            oof[(method,ep,seed)]=merged;vals.append(metrics(merged['prob'],merged['y']))
        aggregates[method+'_'+ep]={k:float(np.mean([v[k] for v in vals])) for k in ['accuracy','macro_f1','nll']}
        aggregates[method+'_'+ep]['f1_sd']=float(np.std([v['macro_f1'] for v in vals],ddof=1))
pairs=[]
for a,b in [('RL','CE'),('RL','BASE'),('CE','BASE')]:
    delta=[folds[a,'final',s,f]-folds[b,'final',s,f] for s in p['seeds'] for f in range(3)]
    actors=[];repaired=broken=flip=0
    for actor in sorted(seen):
        ds=[]
        for seed in p['seeds']:
            aa=oof[a,'final',seed];bb=oof[b,'final',seed];mask=aa['actors']==actor
            ca=aa['prob'][mask].argmax(1)==aa['y'][mask];cb=bb['prob'][mask].argmax(1)==bb['y'][mask]
            ds.append(float(ca.mean()-cb.mean()));repaired+=int((ca&~cb).sum());broken+=int((~ca&cb).sum())
            flip+=int((aa['prob'][mask].argmax(1)!=bb['prob'][mask].argmax(1)).sum())
        actors.append(np.mean(ds))
    aa=np.array(actors);rng=np.random.default_rng(123);ci=np.quantile(aa[rng.integers(0,73,(5000,73))].mean(1),[.025,.975])
    pairs.append(dict(comparison=a+' minus '+b,f1_difference_pp=100*(aggregates[a+'_final']['macro_f1']-aggregates[b+'_final']['macro_f1']),
        fold_seed_wins=int((np.array(delta)>0).sum()),fold_seed_differences_pp=(100*np.array(delta)).tolist(),
        actor_accuracy_ci_pp=(100*ci).tolist(),actors_win=int((aa>1e-12).sum()),actors_lose=int((aa< -1e-12).sum()),
        repaired_prediction_cases=repaired,broken_prediction_cases=broken,changed_predictions=flip,total_prediction_cases=5967*3))
stats={}
for method in ['CE','RL']:
    hs=[r for r in history if r['method']==method];first=[r for r in hs if r['epoch']==1];last=[r for r in hs if r['epoch']==10]
    keys=['inner_f1','inner_prediction_flip','inner_action_change','query_l2_from_initial']+(['reward','zero_variance_groups','kl','entropy'] if method=='RL' else ['ce'])
    stats[method]={k:[float(np.mean([r[k] for r in part])) for part in [first,last]] for k in keys}
    stats[method]['training_seconds_sum']=sum(r['seconds'] for r in runs if r['method']==method)
    stats[method]['best_epochs']=[r['best_epoch'] for r in runs if r['method']==method]
    stats[method]['best_at_initial']=sum(r['best_epoch']==0 for r in runs if r['method']==method)
result=dict(audit_pass=True,evaluations_recomputed=count,checkpoints_checked=36,training_epochs_checked=len(history),
    source_parents_checked=9,frozen_parameters_exactly_unchanged=True,old_test_excluded=True,n_actors=73,n_utterances_per_seed=5967,
    aggregates=aggregates,paired_primary=pairs,training_first_vs_last_epoch=stats,
    initial_inner_mean_f1={str(t):float(np.mean([r['macro_f1'] for r in diag if r['temperature']==t])) for t in [0.,.1,1.]},
    limits='No raw frames or final stochastic evaluations in archive; cannot independently rerun inference or establish post-training sampling-greedy gap.')
(ROOT/'verification/round5_audit.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
