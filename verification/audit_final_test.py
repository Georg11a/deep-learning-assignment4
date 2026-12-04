"""Audit frozen-model final test artifacts; recompute, without changing selection."""
import ast
import csv
import json
from pathlib import Path

import numpy as np

from speechlab.common import digest,read_json,signature,write_json,EMOTIONS
from speechlab.metrics import metrics,paired_actor_bootstrap

ROOT=Path(__file__).resolve().parents[1]
RUNS=ROOT/'runs/full';REPORT=ROOT/'reports/test_full'
protocol=read_json(RUNS/'FINAL_TEST_PROTOCOL.json')
selection=read_json(RUNS/'FINAL_SELECTION.json')
plan=read_json(ROOT/'verification/validation_selection_plan.json')
old=read_json(ROOT/'verification/extended_results_audit.json')
manifest=read_json(ROOT/'cache/full/manifest.json');pca=read_json(ROOT/'cache/full/pca_info.json')
identity=signature(dict(config=manifest['config'],pca=pca,rows=[(r['name'],r['audio_sha256']) for r in manifest['rows']]))
assert identity==protocol['cache_identity']==plan['cache_identity']
assert selection['checkpoint']==protocol['deployment_checkpoint']==plan['checkpoint']
assert selection['checkpoint_sha256']==protocol['deployment_checkpoint_sha256']==plan['checkpoint_sha256']
for name,sha in protocol['checkpoint_hashes'].items():assert digest(ROOT/name)==sha,name
for name,sha in protocol['source_hashes'].items():assert digest(ROOT/name)==sha,name
for run in old['training']:assert digest(RUNS/run['run']/'best.pt')==run['checkpoint_sha256']
assert digest(ROOT/'cache/full/pca.npz')==pca['sha256']
assert digest(ROOT/'configs/split.json')==manifest['config']['split_sha256']
with np.load(ROOT/'cache/full/pca.npz',allow_pickle=False) as p:
    assert set(p['train_names'].tolist())=={r['name'] for r in manifest['rows'] if r['split']=='train'}
rows=[r for r in manifest['rows'] if r['split']=='test']
names,y,actors=[np.array([r[k] for r in rows]) for k in ['name','y','actor']]
assert len(rows)==1475 and len(np.unique(actors))==18
models=protocol['models'];seeds=protocol['seeds']
expected={f'{m}_s{s}' for m in models for s in seeds}
paths=sorted(RUNS.glob('*/eval_test/evaluation.json'))
assert {p.parents[1].name for p in paths}==expected and len(expected)==42
evaluations={};predictions={}
for path in paths:
    name=path.parents[1].name;d=read_json(path)
    assert d['purpose']=='full' and d['split']=='test' and d['cache_identity']==identity
    with np.load(path.parent/'predictions.npz',allow_pickle=False) as pr:
        for key,v in [('names',names),('y',y),('actors',actors)]:assert np.array_equal(pr[key],v),(name,key)
        prob=pr['prob'].copy()
    assert prob.shape==(1475,6) and np.isfinite(prob).all() and (prob>=0).all()
    assert np.allclose(prob.sum(1),1,atol=1e-6)
    cm=np.zeros((6,6),int);np.add.at(cm,(y,prob.argmax(1)),1)
    assert cm.tolist()==d['metrics']['confusion']
    assert np.isclose(np.mean(2*cm.diagonal()/(cm.sum(1)+cm.sum(0))),d['metrics']['macro_f1'])
    recomputed=metrics(prob,y)
    for key in ['accuracy','macro_f1','uar','ece_10_bins','nll']:
        assert np.isclose(recomputed[key],d['metrics'][key],rtol=1e-6,atol=1e-7),(name,key)
    assert recomputed['recall']==d['metrics']['recall']
    assert set(d['gain'])=={'-6','6'} and all(g['n']==1475 and np.isfinite(g['flip']) for g in d['gain'].values())
    if name.startswith(('R0_hard','R1_','R2_')):assert d['inference']=='hard'
    elif d['baseline'] is None:assert d['inference']=='soft'
    if d['baseline'] is None:
        ck_name=name.replace('R0_hard','R0_recurrent')
        assert d['checkpoint']==f'runs/full/{ck_name}/best.pt'
    evaluations[name],predictions[name]=d,prob

agg={r['model']:r for r in csv.DictReader(open(REPORT/'aggregate.csv'))}
per={r['run']:r for r in csv.DictReader(open(REPORT/'per_run.csv'))}
assert set(agg)==set(models) and set(per)==expected
for model,row in agg.items():
    assert int(row['n_seeds'])==3 and int(row['n_samples'])==1475
    for key in ['accuracy','macro_f1','uar','ece','gain_flip','enrichment','enrichment_shuffle',
                'utility_top_drop','utility_random_drop','emotion_pair_both_correct','actor_pair_both_correct']:
        vals=[]
        for seed in seeds:
            name=f'{model}_s{seed}';d=evaluations[name];diag=d['diagnostics']
            if key in ['accuracy','macro_f1','uar','ece']:v=d['metrics']['ece_10_bins' if key=='ece' else key]
            elif key=='gain_flip':v=float(np.mean([g['flip'] for g in d['gain'].values()]))
            elif key.startswith('enrichment'):v=diag.get('circular_shift_control' if key.endswith('shuffle') else 'weak_evidence_enrichment')
            elif key.startswith('utility'):v=(diag.get('top_random_probability_drop') or [None,None])[int(key=='utility_random_drop')]
            else:v=d.get('pairs',{}).get('change_emotion' if key.startswith('emotion') else 'change_actor',{}).get('both_correct')
            if v is not None:
                assert np.isclose(float(per[name][key]),v);vals.append(v)
            else:assert per[name][key]==''
        if vals:
            assert np.isclose(float(row[key+'_mean']),np.mean(vals))
            assert np.isclose(float(row[key+'_sd']),np.std(vals,ddof=1))
        else:assert row[key+'_mean']==row[key+'_sd']==''
intervals=read_json(REPORT/'paired_actor_intervals.json')
for name,original in intervals.items():
    a,b=name.split('__vs__')
    fresh=paired_actor_bootstrap(y,predictions[a].argmax(1),predictions[b].argmax(1),actors)
    assert np.allclose(fresh['ci95'],original['ci95'])
    assert np.isclose(fresh['actor_equal_accuracy_difference'],original['actor_equal_accuracy_difference'])
comparisons={}
for a,b in [('M1_mean','M0_B'),('M1_mean','M4_evidence'),('M4_evidence','M3_slots'),('R1_reward','R0_hard'),('R2_reward_evidence','R1_reward')]:
    comp={}
    for s in seeds:
        an,bn=f'{a}_s{s}',f'{b}_s{s}'
        d=paired_actor_bootstrap(y,predictions[an].argmax(1),predictions[bn].argmax(1),actors)
        d['macro_f1_difference']=evaluations[an]['metrics']['macro_f1']-evaluations[bn]['metrics']['macro_f1']
        comp[str(s)]=d
    comparisons[a+'__vs__'+b]=comp

deployment=evaluations['M1_mean_s23']
contrast=[]
for seed in seeds:
    a,b=predictions[f'A_contrast_s{seed}'],predictions[f'M4_evidence_s{seed}']
    disagreements=int(np.sum(a.argmax(1)!=b.argmax(1)))
    assert disagreements==0
    contrast.append(dict(seed=seed,prediction_disagreements=disagreements,maximum_probability_difference=float(np.max(np.abs(a-b)))))
for model in ['M3_slots','M4_evidence']:
    for seed in seeds:
        diag=evaluations[f'{model}_s{seed}']['diagnostics']
        assert diag['grounding_n']==1255 and diag['replacement_n']==1475
assert deployment['metrics']==read_json(REPORT/'FINAL_TEST_CHECK.json')['deployment_metrics']
actor_rows=[]
for actor in np.unique(actors):
    take=actors==actor;m=metrics(predictions['M1_mean_s23'][take],y[take])
    actor_rows.append(dict(actor=str(actor),n=int(take.sum()),accuracy=m['accuracy'],macro_f1=m['macro_f1']))
with open(REPORT/'deployment_by_actor.csv','w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(actor_rows[0]));w.writeheader();w.writerows(actor_rows)
cases=list(csv.DictReader(open(RUNS/'M1_mean_s23/eval_test/cases.csv')))
chosen=[]
for emotion in EMOTIONS:
    for correct in ['1','0']:
        items=[r for r in cases if r['true']==emotion and r['correct']==correct]
        if items:chosen.append(max(items,key=lambda r:(float(r['confidence']),r['name'])))
with open(REPORT/'qualitative_cases_m1_seed23.csv','w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(cases[0]));w.writeheader();w.writerows(chosen)
repeat_logs=[]
for p in sorted((ROOT/'logs/remote_final_test_20261127').glob('evaluate_test_*.log')):
    values=[]
    for line in p.read_text().splitlines():
        if line.startswith("{'n':"):values.append(ast.literal_eval(line))
    repeat_logs.append((p.name,values))
repeat_identical=(len(repeat_logs)==2 and len(repeat_logs[0][1])==len(repeat_logs[1][1])==42 and
                  all(a['confusion']==b['confusion'] for a,b in zip(repeat_logs[0][1],repeat_logs[1][1])))
audit=dict(status='passed',archive=read_json(ROOT/'verification/final_test_import.json'),
           evaluation_records=42,test_recordings=1475,test_actors=18,training_records=33,
           selected_checkpoint_preserved=True,all_checkpoint_hashes_match_pretest_archive=True,
           source_hashes_match=True,pca_training_names_verified=True,classification_metrics_recomputed=True,
           aggregate_means_and_sample_sd_verified=True,stored_bootstrap_intervals_recomputed=len(intervals),
           gain_complete=True,cache_identity=identity,comparisons=comparisons,
           repeated_test_evaluations=dict(logs=[(n,len(v)) for n,v in repeat_logs],confusion_matrices_identical=repeat_identical),
           deployment=deployment,by_actor=actor_rows,contrast_vs_uniform=contrast,
           notes=['All effects below are descriptive on historically examined HW3 test speakers, not an untouched external benchmark.',
                  'Actor intervals estimate equal-actor accuracy differences, not macro-F1 uncertainty.',
                  'Three-seed SD is initialization variability, not a population confidence interval.',
                  'The archive excludes audio and frame/evidence/gain caches; waveform diagnostics were not re-extracted and inference was not rerun locally.',
                  'Earlier RL metadata caveat remains: inherited batch/weight-decay fields differ from the executed RL defaults.'])
write_json(ROOT/'verification/final_test_audit.json',audit)
print('AUDIT PASSED: 42 test prediction files, 45 stored intervals, all frozen model hashes.')
print('COMPARISONS',json.dumps(comparisons,indent=2))
for m in ['M1_mean','M3_slots','M4_evidence','R1_reward','R2_reward_evidence']:
    ds=[evaluations[f'{m}_s{s}'] for s in seeds]
    print('RECALL',m,{e:100*float(np.mean([d['metrics']['recall'][e] for d in ds])) for e in EMOTIONS})
print('DIAGNOSTIC',json.dumps(evaluations['M4_evidence_s23']['diagnostics']))
print('PAIR_COUNTS',{k:v['n'] for k,v in evaluations['M4_evidence_s23']['pairs'].items()})
print('DEPLOYMENT_ACTOR_RANGE',min(actor_rows,key=lambda r:r['accuracy']),max(actor_rows,key=lambda r:r['accuracy']))
print('CASE_FAILURES',[c for c in chosen if c['correct']=='0'])
print('REPEATED_LOGS',audit['repeated_test_evaluations'])
