"""Independently recompute Round 6 uploaded predictions; never execute bundled code."""
from pathlib import Path
import sys,json,csv
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from speechlab.common import read_json,digest,signature
from speechlab.metrics import metrics
R=ROOT/'verification/imports/round6_20261128_115636/runs/round6_final_sampling_v1'
R5=ROOT/'verification/imports/round5_20261128_035258/runs/round5_controlled_rl_v1'
R4=ROOT/'verification/imports/round4_20261128_024358/runs/round4_cross_actor_v1'
p=read_json(R/'protocol.json');sig=signature(p);expected=read_json(ROOT/'experiments/final_sampling_round6/expected_source.json')
assert not p['smoke'] and p['no_training'] and not p['outer_evaluated'] and not p['test_evaluated']
assert p['repeats']==20 and p['seeds']==[7,11,23] and p['temperatures']==[0.,.1]
assert p['source_signature']==signature(read_json(R5/'protocol.json'))==expected['round5_signature']
assert p['round4_signature']==signature(read_json(R4/'protocol.json'))
assert p['checkpoints']==expected['checkpoints'] and p['references']==expected['references']
for name,sha in p['code_hashes'].items():assert digest(ROOT/name)==sha,name
for k,sha in p['checkpoints'].items():
    f,s,m=k.split('/');path=R4/f/s/'L_ALIGN/best.pt' if m=='BASE' else R5/k/'final.pt'
    assert digest(path)==sha
def arrays(path):
    with np.load(path,allow_pickle=False) as a:return {k:a[k].copy() for k in a.files}
data={};refs=0;max_diff=0.;actors=[];recomputed=0
for fold in p['folds']:
    f=fold['fold'];rows=[r for r in fold['rows'] if r['role']=='inner'];actors.extend(fold['inner_actors'])
    assert not set(fold['inner_actors'])&set(fold['train_actors']) and not set(fold['inner_actors'])&set(fold['outer_actors'])
    assert not set(fold['inner_actors'])&set(read_json(R4/'protocol.json')['plan']['old_test_actors_excluded'])
    for s in p['seeds']:
        for m in ['BASE','CE','RL']:
            for t in [0.,.1]:
                for d in range(1 if t==0 else 20):
                    k=f'fold{f}/seed{s}/{m}';rk=f'{k}/temp_{t:g}/draw{d}';folder=R/rk
                    e=read_json(folder/'evaluation.json');a=arrays(folder/'predictions.npz')
                    assert digest(folder/'predictions.npz')==e['prediction_sha256']
                    assert e['provenance']==dict(protocol=sig,checkpoint_sha256=p['checkpoints'][k],fold=f,seed=s,method=m,temperature=t,draw=d,sampling_seed=1001+d,role='inner',no_training=True)
                    for ak,rname in [('names','name'),('y','y'),('actors','actor')]:np.testing.assert_array_equal(a[ak],[r[rname] for r in rows])
                    assert np.isfinite(a['prob']).all() and (a['prob']>=0).all();np.testing.assert_allclose(a['prob'].sum(1),1,atol=2e-6)
                    score=metrics(a['prob'],a['y'])
                    for name in ['macro_f1','accuracy','nll','uar','ece_10_bins']:assert abs(score[name]-e['metrics'][name])<2e-6
                    assert score['confusion']==e['metrics']['confusion'];data[f,s,m,t,d]=score;recomputed+=1
                    if rk in p['references']:
                        ref=R5/f'fold{f}/seed{s}/diagnosis/temp_{t:g}/draw{d}/predictions.npz' if m=='BASE' else R5/k/'inner_final/predictions.npz'
                        assert digest(ref)==p['references'][rk];b=arrays(ref)
                        for name in ['names','y','actors','actions']:np.testing.assert_array_equal(a[name],b[name])
                        np.testing.assert_array_equal(a['prob'].argmax(1),b['prob'].argmax(1));np.testing.assert_allclose(a['prob'],b['prob'],atol=1e-5,rtol=1e-5)
                        max_diff=max(max_diff,float(abs(a['prob']-b['prob']).max()));refs+=1
assert recomputed==567 and refs==207
units=[(f['fold'],s) for f in p['folds'] for s in p['seeds']];aggs=[];pairs=[]
for m in ['BASE','CE','RL']:
    for t in [0.,.1]:
        a=dict(method=m,temperature=t)
        for k in ['macro_f1','accuracy','nll']:a[k]=float(np.mean([data[f,s,m,t,d][k] for f,s in units for d in range(1 if t==0 else 20)]))
        aggs.append(a)
for a,b in [('RL','BASE'),('RL','CE'),('CE','BASE')]:
    for t in [0.,.1]:
        nd=1 if t==0 else 20;row=dict(comparison=a+' minus '+b,temperature=t)
        for k in ['macro_f1','accuracy','nll']:
            delta=np.array([[data[f,s,a,t,d][k]-data[f,s,b,t,d][k] for d in range(nd)] for f,s in units]);means=delta.mean(1)
            row[k+'_difference']=float(delta.mean());row[k+'_paired_sampling_mcse']=float(delta.mean(0).std(ddof=1)/np.sqrt(nd)) if nd>1 else 0.
            if k=='macro_f1':row.update(unit_differences_pp=(100*means).tolist(),units_positive=int((means>1e-12).sum()),units_negative=int((means< -1e-12).sum()),draw_averages_positive=int((delta.mean(0)>0).sum()))
        pairs.append(row)
with open(R/'summary/aggregate.csv') as h:
    for row in csv.DictReader(h):
        calc=next(r for r in aggs if r['method']==row['method'] and r['temperature']==float(row['temperature']))
        for k,key in [('macro_f1','f1_mean'),('accuracy','accuracy_mean'),('nll','nll_mean')]:assert abs(calc[k]-float(row[key]))<2e-6
with open(R/'summary/paired.csv') as h:
    for row in csv.DictReader(h):
        calc=next(r for r in pairs if r['comparison']==row['comparison'] and r['temperature']==float(row['temperature']))
        for k,key in [('macro_f1','f1'),('accuracy','accuracy'),('nll','nll')]:
            for suffix in ['_difference','_paired_sampling_mcse']:assert abs(calc[k+suffix]-float(row[key+suffix]))<2e-6
sample=next(r for r in pairs if r['comparison']=='RL minus BASE' and r['temperature']==.1)['macro_f1_difference']
greedy=next(r for r in pairs if r['comparison']=='RL minus BASE' and r['temperature']==0.)['macro_f1_difference']
result=dict(audit_pass=True,zip_sha256=digest('/Users/georgia/Downloads/hw4-round6-final-sampling-results-20261128_115636UTC.zip'),evaluations_recomputed=recomputed,
    source_checkpoint_hashes_matched=27,prior_predictions_reproduced=refs,max_replay_probability_difference=max_diff,inner_actor_fold_memberships=len(actors),unique_inner_actors=len(set(actors)),
    no_outer_or_test_predictions=True,aggregates=aggs,paired=pairs,gap_reduction=dict(total_pp=100*(sample-greedy),sampling_improvement_pp=100*sample,greedy_decline_pp=-100*greedy,fraction_from_greedy_decline=-greedy/(sample-greedy)),
    limits='Artifact audit and metric recomputation, not fresh GPU inference. MC SE conditional on fixed models and reused INNER data; not actor/generalization uncertainty.')
(ROOT/'verification/round6_audit.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
