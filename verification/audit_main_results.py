"""Audit the imported validation results without re-running training or inference."""
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from speechlab.common import EMOTIONS, digest, read_json, signature, write_json
from speechlab.metrics import metrics, paired_actor_bootstrap

ROOT = Path(__file__).resolve().parents[1]
cache = ROOT / 'cache/full'
runs = ROOT / 'runs/full'
report = ROOT / 'reports/val_full'
manifest = read_json(cache / 'manifest.json')
pca = read_json(cache / 'pca_info.json')
splits = read_json(ROOT / 'configs/split.json')
assert manifest['purpose'] == 'full'
assert len(manifest['rows']) == 7442
assert Counter(r['split'] for r in manifest['rows']) == dict(train=5235, val=732, test=1475)
assert [len(splits[s]) for s in ['train', 'val', 'test']] == [64, 9, 18]
assert len(set(sum(splits.values(), []))) == 91
assert digest(ROOT / 'configs/split.json') == manifest['config']['split_sha256']
assert digest(cache / 'pca.npz') == pca['sha256']
with np.load(cache / 'pca.npz', allow_pickle=False) as p:
    expected_train = {r['name'] for r in manifest['rows'] if r['split'] == 'train'}
    assert set(p['train_names'].tolist()) == expected_train
    assert p['components'].shape == (256, 768)
identity = signature(dict(config=manifest['config'], pca=pca,
                          rows=[(r['name'], r['audio_sha256']) for r in manifest['rows']]))
rows = [r for r in manifest['rows'] if r['split'] == 'val']
names = np.array([r['name'] for r in rows])
y = np.array([r['y'] for r in rows])
actors = np.array([r['actor'] for r in rows])
assert len(np.unique(actors)) == 9
models = ['M0_B', 'M0_C', 'M1_mean', 'M2_attention', 'M3_slots', 'M4_evidence']
expected = {f'{m}_s{s}' for m in models for s in [7, 11, 23]}
paths = list(runs.glob('*/eval_val/evaluation.json'))
assert {p.parents[1].name for p in paths} == expected
evaluations = {}; predictions = {}; training = []
for path in paths:
    name = path.parents[1].name
    d = read_json(path)
    assert d['purpose'] == 'full' and d['split'] == 'val' and d['cache_identity'] == identity
    with np.load(path.parent / 'predictions.npz', allow_pickle=False) as pr:
        assert np.array_equal(pr['names'], names)
        assert np.array_equal(pr['y'], y) and np.array_equal(pr['actors'], actors)
        prob = pr['prob'].copy()
    assert prob.shape == (732, 6) and np.isfinite(prob).all()
    assert np.allclose(prob.sum(1), 1, atol=1e-6) and (prob >= 0).all()
    recomputed = metrics(prob, y)
    for key in ['accuracy', 'macro_f1', 'uar', 'ece_10_bins', 'nll']:
        assert np.isclose(recomputed[key], d['metrics'][key], atol=1e-7), (name, key)
    assert recomputed['confusion'] == d['metrics']['confusion']
    assert set(d['gain']) == {'-6', '6'}
    assert all(g['n'] == 732 and np.isfinite(g['flip']) for g in d['gain'].values())
    evaluations[name] = d; predictions[name] = prob
    if d['baseline'] is None:
        info = read_json(path.parents[1] / 'run_info.json')
        assert info['n_train'] == 5235 and info['n_val'] == 732 and info['cache_identity'] == identity
        for filename, sha in info['code_hashes'].items():
            assert digest(ROOT / filename) == sha, filename
        history = read_json(path.parents[1] / 'history.json')
        best = max(history, key=lambda h: h['val_macro_f1'])
        assert np.isclose(best['val_macro_f1'], d['metrics']['macro_f1'])
        training.append(dict(run=name, best_epoch=best['epoch'], epochs=len(history),
                             seconds=info['seconds'], parameters=info['parameters']))
aggregate = {r['model']: r for r in csv.DictReader(open(report / 'aggregate.csv'))}
per_run = {r['run']: r for r in csv.DictReader(open(report / 'per_run.csv'))}
assert set(per_run) == expected and set(aggregate) == set(models)
for model, row in aggregate.items():
    assert int(row['n_seeds']) == 3 and int(row['n_samples']) == 732
    for key, target in [('accuracy','accuracy'), ('macro_f1','macro_f1'), ('uar','uar'), ('ece','ece_10_bins'), ('gain_flip',None)]:
        values = []
        for seed in [7, 11, 23]:
            name = f'{model}_s{seed}'; d = evaluations[name]
            val = np.mean([g['flip'] for g in d['gain'].values()]) if key == 'gain_flip' else d['metrics'][target]
            assert np.isclose(float(per_run[name][key]), val)
            values.append(val)
        assert np.isclose(float(row[key + '_mean']), np.mean(values))
        assert np.isclose(float(row[key + '_sd']), np.std(values, ddof=1))
intervals = read_json(report / 'paired_actor_intervals.json')
for model in models[2:]:
    for key, source in [('enrichment','weak_evidence_enrichment'),('enrichment_shuffle','circular_shift_control')]:
        values=[evaluations[f'{model}_s{s}']['diagnostics'][source] for s in [7,11,23]]
        assert np.isclose(float(aggregate[model][key+'_mean']),np.mean(values))
        assert np.isclose(float(aggregate[model][key+'_sd']),np.std(values,ddof=1))
    for pair, key in [('change_emotion','emotion_pair_both_correct'),('change_actor','actor_pair_both_correct')]:
        values=[evaluations[f'{model}_s{s}']['pairs'][pair]['both_correct'] for s in [7,11,23]]
        assert np.isclose(float(aggregate[model][key+'_mean']),np.mean(values))
        assert np.isclose(float(aggregate[model][key+'_sd']),np.std(values,ddof=1))
    for s in [7,11,23]:
        assert evaluations[f'{model}_s{s}']['diagnostics']['grounding_n']==625
for model in ['M3_slots','M4_evidence']:
    for i,key in enumerate(['utility_top_drop','utility_random_drop']):
        values=[evaluations[f'{model}_s{s}']['diagnostics']['top_random_probability_drop'][i] for s in [7,11,23]]
        assert np.isclose(float(aggregate[model][key+'_mean']),np.mean(values))
        assert np.isclose(float(aggregate[model][key+'_sd']),np.std(values,ddof=1))
    assert all(evaluations[f'{model}_s{s}']['diagnostics']['replacement_n']==732 for s in [7,11,23])
for name, original in intervals.items():
    a, b = name.split('__vs__')
    result = paired_actor_bootstrap(y, predictions[a].argmax(1), predictions[b].argmax(1), actors)
    assert np.allclose(result['ci95'], original['ci95'])
    assert np.isclose(result['actor_equal_accuracy_difference'], original['actor_equal_accuracy_difference'])
audit = dict(status='passed', archive_integrity='passed at import',
             split_counts=dict(Counter(r['split'] for r in manifest['rows'])),
             validation_actors=9, training_records=len(training), evaluation_records=len(evaluations),
             metrics_recomputed_from_saved_probabilities=True, aggregate_means_and_sd_verified=True,
             bootstrap_intervals_recomputed=len(intervals), saved_pca_training_names_verified=True,
             source_code_hashes_match=True, cache_identity=identity,
             limits=['Audio, full frame cache, evidence weights and gain feature cache were not included in the archive.',
                     'Gain and evidence diagnostics were checked for completeness and aggregation, not re-extracted locally.',
                     'Checkpoint tensors were not re-run; prediction files and logged metrics were audited.',
                     'No full ablation, RL, or final test results are present.'], training=sorted(training,key=lambda x:x['run']))
write_json(ROOT / 'verification/main_results_audit.json', audit)
for model in models:
    a=aggregate[model]
    print(model, 'F1 %.2f (%.2f), gain flip %.3f (%.3f)' % tuple(100*float(a[k]) for k in ['macro_f1_mean','macro_f1_sd','gain_flip_mean','gain_flip_sd']))
for key in ['accuracy', 'macro_f1']:
    print(key, 'M1-B pp:', 100*(float(aggregate['M1_mean'][key+'_mean'])-float(aggregate['M0_B'][key+'_mean'])),
          'M4-M3 pp:',100*(float(aggregate['M4_evidence'][key+'_mean'])-float(aggregate['M3_slots'][key+'_mean'])))
print('M1 recall means:',{c:float(np.mean([evaluations[f'M1_mean_s{s}']['metrics']['recall'][c] for s in [7,11,23]])) for c in EMOTIONS})
for s in [7,11,23]:
    a=evaluations[f'M3_slots_s{s}'];b=evaluations[f'M4_evidence_s{s}']
    print('M4-M3 seed',s,'F1 pp:',100*(b['metrics']['macro_f1']-a['metrics']['macro_f1']))
cases=list(csv.DictReader(open(runs/'M1_mean_s7/eval_val/cases.csv')))
chosen=[]
for emotion in EMOTIONS:
    for correct in ['1','0']:
        candidates=[c for c in cases if c['true']==emotion and c['correct']==correct]
        if candidates:chosen.append(max(candidates,key=lambda c:(float(c['confidence']),c['name'])))
with open(report/'qualitative_cases_m1_seed7.csv','w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(cases[0]));w.writeheader();w.writerows(chosen)
print('Disgust example:',[c for c in chosen if c['true']=='DIS' and c['correct']=='0'])
print('AUDIT PASSED:',len(evaluations),'evaluations;',len(training),'training records.')
