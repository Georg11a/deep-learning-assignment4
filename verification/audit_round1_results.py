"""Independent audit of the uploaded round-one artifact; no training/test inference."""
import csv,json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from speechlab.common import read_json,digest,signature,write_json
from speechlab.metrics import metrics,paired_actor_bootstrap
I=ROOT/'verification/imports/round1_20261127_130423';R=I/'runs/round1_hard_v1';S=read_json(R/'suite.json')
rows=[r for r in read_json(ROOT/'cache/full/manifest.json')['rows'] if r['split']=='val'];names=np.array([r['name'] for r in rows]);ys=np.array([r['y'] for r in rows]);actors=np.array([r['actor'] for r in rows]);assert len(rows)==732 and len(set(actors))==9
errors=[];count=0;allp={}
def equal(a,b,label,tol=2e-6):
 if isinstance(a,dict):
  assert set(a)==set(b),label
  for k in a:equal(a[k],b[k],label+'/'+k,tol)
 elif isinstance(a,(list,tuple)):
  assert len(a)==len(b),label
  for j,(x,y) in enumerate(zip(a,b)):equal(x,y,label+'/'+str(j),tol)
 elif isinstance(a,(float,int,np.number)):
  assert abs(a-b)<=tol,(label,a,b)
 else:assert a==b,(label,a,b)
for f in R.rglob('predictions.npz'):
 with np.load(f,allow_pickle=False) as a:p={k:a[k].copy() for k in a.files}
 assert np.array_equal(p['names'],names) and np.array_equal(p['y'],ys) and np.array_equal(p['actors'],actors),f
 assert p['prob'].shape==(732,6) and np.isfinite(p['prob']).all() and (p['prob']>=0).all()
 np.testing.assert_allclose(p['prob'].sum(1),1,atol=2e-6)
 equal(metrics(p['prob'],p['y']),read_json(f.parent/'evaluation.json')['metrics'],str(f));count+=1
 allp[str(f.parent.relative_to(R))]=p
base=read_json(R/'data_audit.json');assert base['n_train']==5235 and base['n_val']==732
assert len(base['frame_hashes'])==5967 and signature(base['frame_hashes'])==base['feature_fingerprint']==S['feature_fingerprint']
expectedtrainval={r['name'] for r in read_json(ROOT/'cache/full/manifest.json')['rows'] if r['split'] in ['train','val']};assert set(base['frame_hashes'])==expectedtrainval
for name,sha in S['code_hashes'].items():assert digest(ROOT/name)==sha,(name,'local source changed')
for f in (I/'experiments/hard_readout_round1').glob('*.py'):assert digest(f)==digest(ROOT/f.relative_to(I)),f
parentchecks={};per=[];controls=[]
for seed in S['config']['seeds']:
 assert digest(ROOT/f'runs/full/R0_recurrent_s{seed}/best.pt')==S['parent_sha256'][str(seed)]
 for variant in S['config']['variants']:
  d=R/f'{variant}_s{seed}';info=read_json(d/'run_info.json');cfg=read_json(d/'config.json');h=read_json(d/'history.json');c=read_json(d/'controls.json')
  assert info['complete'] and not info['smoke'] and not info['test_evaluated'] and info['teacher_unchanged']
  assert digest(d/'best.pt')==info['best_sha256'];assert info['teacher_sha256']==cfg['parent_sha256']==S['parent_sha256'][str(seed)]
  assert cfg['config']==S['config'] and cfg['code_hashes']==S['code_hashes'] and cfg['feature_fingerprint']==base['feature_fingerprint']
  assert [x['epoch'] for x in h]==list(range(1,11))
  best=max(h,key=lambda x:(x['val_macro_f1'],-x['epoch']));assert best['epoch']==info['best_epoch']
  bestmetric=read_json(d/'val_best/evaluation.json')['metrics'];finalmetric=read_json(d/'val_final/evaluation.json')['metrics']
  equal(best['val_macro_f1'],bestmetric['macro_f1'],'best');equal(h[-1]['val_macro_f1'],finalmetric['macro_f1'],'final')
  p=allp[d.name+'/val_best'];q=allp[d.name+'/control_uniform'];stat=paired_actor_bootstrap(ys,p['prob'].argmax(1),q['prob'].argmax(1),actors)
  equal(stat,c['greedy_or_native_vs_uniform'],'control interval',1e-10)
  equal(c['uniform'],read_json(d/'control_uniform/evaluation.json'),'uniform')
  vals=[]
  for rr in c['random']:
   ref=read_json(d/f"control_random_{rr['seed']}"/'evaluation.json');equal({k:v for k,v in rr.items() if k!='seed'},ref,'random');vals.append(ref['metrics']['macro_f1'])
  equal(float(np.mean(vals)),c['random_macro_f1_mean'],'random mean');equal(float(np.std(vals,ddof=1)),c['random_macro_f1_sd'],'random SD')
  # Temporal coverage is computed from cached PCA frame counts, not waveform duration.
  lengths=np.array([len(np.load(ROOT/'experiments/improvement_pilot_20261127/features'/f"{r['name']}_0.npz")['h']) for r in rows])
  actions=p['actions'];assert actions.shape==(732,4) and (actions>=0).all() and (actions<lengths[:,None]).all()
  bins=np.minimum(3,actions*4//lengths[:,None]);quarters=np.array([len(set(a)) for a in bins]);span=(actions.max(1)-actions.min(1))/lengths
  per.append(dict(variant=variant,seed=seed,best_epoch=best['epoch'],f1=bestmetric['macro_f1'],final_f1=finalmetric['macro_f1'],
   final_minus_epoch6=h[-1]['val_macro_f1']-h[5]['val_macro_f1'],entropy=h[-1]['policy_entropy_normalized'],
   quarter_coverage_mean=float(quarters.mean()),time_span_fraction_mean=float(span.mean()),n_unique_frames=float(np.mean([len(set(a)) for a in actions])),
   training_seconds=info['train_seconds']))
  controls.append(dict(variant=variant,seed=seed,**stat))
  parentchecks[d.name]=info['best_sha256']
for r in csv.DictReader(open(R/'summary/paired_comparisons.csv')):
 a,b=r['comparison'].split(' minus ');seed=int(r['seed']);p=allp[f'{a}_s{seed}/val_best'];q=allp[f'{b}_s{seed}/val_best'];stat=paired_actor_bootstrap(ys,p['prob'].argmax(1),q['prob'].argmax(1),actors)
 equal(float(r['actor_equal_accuracy_difference']),stat['actor_equal_accuracy_difference'],'paired',1e-10)
 equal([float(r['actor_accuracy_ci_low']),float(r['actor_accuracy_ci_high'])],stat['ci95'],'paired ci',1e-10)
 equal(float(r['f1_difference']),metrics(p['prob'],ys)['macro_f1']-metrics(q['prob'],ys)['macro_f1'],'paired F1')
for r in csv.DictReader(open(R/'summary/aggregate.csv')):
 vs=[x for x in per if x['variant']==r['variant']];equal(float(r['val_f1_mean']),np.mean([x['f1'] for x in vs]),'aggregate F1');equal(float(r['val_f1_sd']),np.std([x['f1'] for x in vs],ddof=1),'aggregate SD')
assert (R/'summary/RUN_REPORT.md').read_bytes()==Path('/Users/georgia/Downloads/RUN_REPORT.md').read_bytes()
result=dict(status='PASS',zip_sha256=digest('/Users/georgia/Downloads/hw4-round1-hard-results-20261127_130423UTC.zip'),
 n_runs=12,n_epochs=120,n_prediction_sets_recomputed=count,n_val=732,n_val_actors=9,all_rows_val_only=True,source_matches_release=True,
 checkpoint_sha256=parentchecks,per_seed=per,paired_native_vs_uniform=controls,
 limits='Metrics/paired intervals recomputed from saved predictions; frame hashes checked for internal consistency, not against all remote training files. CPU replay recorded separately.')
write_json(ROOT/'verification/round1_audit.json',result)
for v in S['config']['variants']:
 a=[r for r in per if r['variant']==v];print(v,{k:round(float(np.mean([x[k] for x in a])),5) for k in ['f1','final_minus_epoch6','quarter_coverage_mean','time_span_fraction_mean','n_unique_frames','training_seconds']})
print('PASS',count,'prediction sets; 12 checkpoints; 120 epochs; paired CIs; report identity.')
