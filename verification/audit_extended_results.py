"""Audit the supplied extended validation archive without rerunning inference."""
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from speechlab.common import digest, read_json, signature, write_json
from speechlab.metrics import metrics, paired_actor_bootstrap

ROOT = Path(__file__).resolve().parents[1]
CACHE, RUNS, REPORT = [ROOT / p for p in ('cache/full', 'runs/full', 'reports/val_full')]
SEEDS = [7, 11, 23]
MODELS = ['M0_B', 'M0_C', 'M1_mean', 'M2_attention', 'M3_slots', 'M4_evidence',
          'A_whole', 'A_random_neg', 'A_contrast', 'A_k8', 'R0_recurrent', 'R0_hard',
          'R1_reward', 'R2_reward_evidence']
TRAINED = [m for m in MODELS if m not in ('M0_B', 'M0_C', 'R0_hard')]
manifest, pca = read_json(CACHE/'manifest.json'), read_json(CACHE/'pca_info.json')
split = read_json(ROOT/'configs/split.json')
assert manifest['purpose'] == 'full'
assert Counter(r['split'] for r in manifest['rows']) == dict(train=5235, val=732, test=1475)
assert [len(split[s]) for s in ['train', 'val', 'test']] == [64, 9, 18]
assert len(set(sum(split.values(), []))) == 91
assert digest(ROOT/'configs/split.json') == manifest['config']['split_sha256']
assert digest(CACHE/'pca.npz') == pca['sha256']
with np.load(CACHE/'pca.npz', allow_pickle=False) as p:
    assert set(p['train_names'].tolist()) == {r['name'] for r in manifest['rows'] if r['split']=='train'}
    assert p['components'].shape == (256,768)
identity = signature(dict(config=manifest['config'], pca=pca,
                          rows=[(r['name'],r['audio_sha256']) for r in manifest['rows']]))
rows = [r for r in manifest['rows'] if r['split']=='val']
names, y, actors = [np.array([r[k] for r in rows]) for k in ['name','y','actor']]
expected = {f'{m}_s{s}' for m in MODELS for s in SEEDS}
paths = sorted(RUNS.glob('*/eval_val/evaluation.json'))
assert {p.parents[1].name for p in paths} == expected
evaluations, predictions, checkpoints, training = {}, {}, {}, []
for path in paths:
    name = path.parents[1].name
    d = read_json(path)
    assert d['purpose']=='full' and d['split']=='val' and d['cache_identity']==identity
    with np.load(path.parent/'predictions.npz', allow_pickle=False) as pr:
        for k, a in [('names',names),('y',y),('actors',actors)]:
            assert np.array_equal(pr[k],a), (name,k)
        prob = pr['prob'].copy()
    assert prob.shape==(732,6) and np.isfinite(prob).all() and (prob>=0).all()
    assert np.allclose(prob.sum(1),1,atol=1e-6)
    m = metrics(prob,y)
    for k in ['accuracy','macro_f1','uar','ece_10_bins','nll']:
        assert np.isclose(m[k],d['metrics'][k],rtol=1e-6,atol=1e-7),(name,k)
    assert m['confusion']==d['metrics']['confusion'] and m['recall']==d['metrics']['recall']
    # An additional direct confusion-matrix F1 calculation checks the metric convention.
    cm=np.zeros((6,6),dtype=int); np.add.at(cm,(y,prob.argmax(1)),1)
    assert np.isclose(np.mean(2*cm.diagonal()/(cm.sum(0)+cm.sum(1))),m['macro_f1'])
    assert set(d['gain'])=={'-6','6'}
    assert all(v['n']==732 and np.isfinite(v['flip']) for v in d['gain'].values())
    if d['baseline'] is None:
        assert d['diagnostics']['grounding_n']==625
        assert d['pairs']['change_emotion']['n']==2415
        assert d['pairs']['change_actor']['n']==2904
    evaluations[name],predictions[name]=d,prob

for model in TRAINED:
    for seed in SEEDS:
        name=f'{model}_s{seed}'; run=RUNS/name
        info,cfg,hist=[read_json(run/f'{f}.json') for f in ['run_info','config','history']]
        assert info['cache_identity']==identity and info['purpose']=='full' and info['device']=='cuda'
        for file, sha in info['code_hashes'].items():
            assert digest(ROOT/file)==sha,(name,file)
        ck=torch.load(run/'best.pt',map_location='cpu',weights_only=True)
        assert ck['cache_identity']==identity and ck['config']==cfg and cfg['seed']==seed
        assert all(torch.isfinite(t).all().item() for t in ck['state'].values())
        best=max(hist,key=lambda h:h['val_macro_f1'])
        assert ck['history'][-1]['epoch']==best['epoch']
        assert np.isclose(best['val_macro_f1'],evaluations[name]['metrics']['macro_f1'])
        assert np.isclose(read_json(run/'val_metrics.json')['macro_f1'],best['val_macro_f1'])
        item=dict(run=name,best_epoch=best['epoch'],epochs=len(hist),parameters=info['parameters'],
                  seconds=info['seconds'],checkpoint_sha256=digest(run/'best.pt'))
        if model.startswith(('R1_','R2_')):
            assert len(hist)==10 and ck['inference']=='hard'
            assert info['initial_checkpoint']==f'runs/full/R0_recurrent_s{seed}/best.pt'
            initial=read_json(run/'initial_hard_val_metrics.json')
            assert initial['confusion']==evaluations[f'R0_hard_s{seed}']['metrics']['confusion']
            item['initial_hard_f1']=initial['macro_f1']
            item['final_epoch_reward']=hist[-1]['reward']
            item['final_epoch_zero_variance_groups']=hist[-1]['zero_variance_groups']
            item['final_epoch_kl']=hist[-1]['kl']
            item['best_epoch_zero_variance_groups']=best['zero_variance_groups']
        else:
            assert info['n_train']==5235 and info['n_val']==732 and ck['inference']=='soft'
        checkpoints[name]=ck;training.append(item)
assert len(list(RUNS.glob('*/best.pt')))==33
assert not list(RUNS.glob('*/eval_test/evaluation.json'))

aggregate={r['model']:r for r in csv.DictReader(open(REPORT/'aggregate.csv'))}
per_run={r['run']:r for r in csv.DictReader(open(REPORT/'per_run.csv'))}
assert set(aggregate)==set(MODELS) and set(per_run)==expected
for model in MODELS:
    row=aggregate[model]; assert int(row['n_seeds'])==3 and int(row['n_samples'])==732
    for key in ['accuracy','macro_f1','uar','ece','gain_flip','enrichment','enrichment_shuffle',
                'utility_top_drop','utility_random_drop','emotion_pair_both_correct','actor_pair_both_correct']:
        vals=[]
        for seed in SEEDS:
            name=f'{model}_s{seed}';d=evaluations[name];diag=d['diagnostics']
            if key in ['accuracy','macro_f1','uar','ece']:
                v=d['metrics']['ece_10_bins' if key=='ece' else key]
            elif key=='gain_flip':v=float(np.mean([g['flip'] for g in d['gain'].values()]))
            elif key.startswith('enrichment'):
                v=diag.get('circular_shift_control' if key.endswith('shuffle') else 'weak_evidence_enrichment')
            elif key.startswith('utility'):
                v=(diag.get('top_random_probability_drop') or [None,None])[int(key=='utility_random_drop')]
            else:
                pair='change_emotion' if key.startswith('emotion') else 'change_actor'
                v=d.get('pairs',{}).get(pair,{}).get('both_correct')
            if v is not None:
                assert np.isclose(float(per_run[name][key]),v);vals.append(v)
            else:assert per_run[name][key]==''
        if vals:
            assert np.isclose(float(row[key+'_mean']),np.mean(vals))
            assert np.isclose(float(row[key+'_sd']),np.std(vals,ddof=1))
        else:assert row[key+'_mean']==row[key+'_sd']==''

intervals=read_json(REPORT/'paired_actor_intervals.json')
for name,old in intervals.items():
    a,b=name.split('__vs__')
    new=paired_actor_bootstrap(y,predictions[a].argmax(1),predictions[b].argmax(1),actors)
    assert np.allclose(old['ci95'],new['ci95'])
    assert np.isclose(old['actor_equal_accuracy_difference'],new['actor_equal_accuracy_difference'])
comparisons={}
for a,b in [('M4_evidence','M3_slots'),('R2_reward_evidence','R1_reward'),('R1_reward','R0_hard')]:
    comparisons[a+'__vs__'+b]={}
    for seed in SEEDS:
        an,bn=f'{a}_s{seed}',f'{b}_s{seed}'
        v=paired_actor_bootstrap(y,predictions[an].argmax(1),predictions[bn].argmax(1),actors)
        v['macro_f1_difference']=evaluations[an]['metrics']['macro_f1']-evaluations[bn]['metrics']['macro_f1']
        comparisons[a+'__vs__'+b][str(seed)]=v

# A_contrast has identical argmax labels to M4: verify it is not a copied checkpoint.
contrast=[]
for seed in SEEDS:
    a,b=f'A_contrast_s{seed}',f'M4_evidence_s{seed}'
    sa,sb=checkpoints[a]['state'],checkpoints[b]['state']
    changed=sum(not torch.equal(sa[k],sb[k]) for k in sa)
    assert changed>0 and checkpoints[a]['config']['routing']=='contrast'
    contrast.append(dict(seed=seed,changed_tensors=changed,
                         prediction_disagreements=int(np.sum(predictions[a].argmax(1)!=predictions[b].argmax(1))),
                         maximum_probability_difference=float(np.max(np.abs(predictions[a]-predictions[b])))))

ranking=sorted(MODELS,key=lambda m:float(aggregate[m]['macro_f1_mean']),reverse=True)
family=ranking[0]
seed_order=sorted(SEEDS,key=lambda s:(evaluations[f'{family}_s{s}']['metrics']['macro_f1'],s))
seed=seed_order[1]; rel=f'runs/full/{family}_s{seed}/best.pt'
selection=dict(model=family,seed=seed,checkpoint=rel,checkpoint_sha256=digest(ROOT/rel),
               cache_identity=identity,validation_macro_f1=evaluations[f'{family}_s{seed}']['metrics']['macro_f1'],
               reason='Choose the model family with highest mean validation macro-F1 over seeds 7, 11, 23; deploy its median-validation-F1 seed (23). Evaluate the fixed 14 conditions and all 3 seeds on test; do not reselect or retrain using test.',
               evaluation_models=MODELS,seeds=SEEDS,n_test=1475,test_actors=18)
write_json(ROOT/'verification/validation_selection_plan.json',selection)
notes=[
    'RL config.json inherits batch_size=32 and weight_decay=0.0001 from supervised training. The executed CLI default is batch_size=8; the RL optimizer leaves weight_decay at the AdamW default. Do not report inherited fields as effective RL settings.',
    'A_contrast and M4 have distinct checkpoint tensors and probabilities but identical validation argmax predictions for each seed.',
    'Archive excludes original audio, frame/evidence/gain caches. Gain and evidence diagnostics were checked for presence and aggregation, not recomputed from audio.',
    'All checkpoint tensors were safely loaded and checked for finiteness and selection metadata; model inference was not rerun.',
    'No final test evaluations are present. Historical HW3 test inspection limits subsequent test claims.'
]
audit=dict(status='passed_with_documented_metadata_caveat',evaluation_records=42,training_records=33,
           predictions_per_evaluation=732,validation_actors=9,cache_identity=identity,
           metrics_recomputed=True,aggregate_means_and_sample_sd_verified=True,
           bootstrap_intervals_recomputed=len(intervals),pca_training_names_verified=True,
           source_code_hashes_match=True,gain_complete=True,checkpoint_metadata_and_finiteness_verified=True,
           comparisons=comparisons,contrast_vs_uniform=contrast,notes=notes,training=training,selection=selection)
write_json(ROOT/'verification/extended_results_audit.json',audit)
for model in MODELS:
    a=aggregate[model]
    print(f"{model}: F1 {100*float(a['macro_f1_mean']):.4f} +/- {100*float(a['macro_f1_sd']):.4f}; gain {100*float(a['gain_flip_mean']):.4f}; enrichment {a['enrichment_mean']}")
print('COMPARISONS',json.dumps(comparisons,indent=2))
print('CONTRAST',json.dumps(contrast,indent=2))
for model in ['R1_reward','R2_reward_evidence']:
    t=[r for r in training if r['run'].startswith(model+'_s')]
    print('RL_FINAL',model,{k:float(np.mean([r[k] for r in t])) for k in ['final_epoch_reward','final_epoch_zero_variance_groups','final_epoch_kl']})
print('SELECTION',json.dumps(selection,indent=2))
print('AUDIT PASSED WITH DOCUMENTED METADATA CAVEAT')
