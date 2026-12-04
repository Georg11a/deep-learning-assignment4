"""Read-only audit of uploaded GPU inference predictions and their summaries."""
import csv
import json
from pathlib import Path
import sys
import tempfile
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from speechlab.common import read_json,write_json,digest,signature
from speechlab.metrics import metrics
from experiments.inference_round3.run import tasks,load_completed
from experiments.inference_round3.reporting import summarize

I=ROOT/'verification/imports/round3_20261127_145103'
R=I/'runs/round3_inference_v1'
R2=ROOT/'verification/imports/round2_20261127_141605/runs/round2_selector_v1'
P=read_json(R/'protocol.json')
assert P['training_seeds']==[7,11,23] and P['noise_scales']==[0.,.1,.3,1.] and P['repeats']==20
assert P['no_training'] and P['no_probability_ensemble'] and not P['smoke'] and not P['test_evaluated']
assert digest(R2/'suite.json')==P['source_suite_sha256']
manifest=read_json(ROOT/'cache/full/manifest.json')['rows']
val=[r for r in manifest if r['split']=='val']
names=np.array([r['name'] for r in val]); y=np.array([r['y'] for r in val]); actors=np.array([r['actor'] for r in val])
assert len(val)==732 and len(set(actors))==9
assert sorted(set(actors))==P['val_actors']
assert sorted({r['actor'] for r in manifest if r['split']=='train'})==P['train_actors']
assert not set(P['train_actors']) & set(P['val_actors'])
for path,sha in P['code_hashes'].items():
    assert digest(ROOT/path)==sha,path
    if (I/path).exists(): assert digest(I/path)==sha,path
for run,meta in P['checkpoints'].items():
    assert meta['epoch']==30 and digest(R2/run/'final.pt')==meta['sha256'],run

def equal(a,b,label,tol=2e-6):
    if isinstance(a,dict):
        assert set(a)==set(b),label
        for k in a:equal(a[k],b[k],label+'/'+k,tol)
    elif isinstance(a,(list,tuple)):
        assert len(a)==len(b),label
        for j,(x,z) in enumerate(zip(a,b)):equal(x,z,label+'/'+str(j),tol)
    elif isinstance(a,(int,float,np.number)):
        assert abs(a-b)<=tol,(label,a,b)
    else:assert a==b,(label,a,b)

work=tasks(P);assert len(work)==552
assert len(list(R.rglob('predictions.npz')))==552
groups={};all_seconds=0.;replay={}
for task in work:
    folder=R/task['name'];item=load_completed(folder,signature(dict(protocol=signature(P),task=task)))
    assert item is not None
    with np.load(folder/'predictions.npz',allow_pickle=False) as z:a={k:z[k].copy() for k in z.files}
    assert np.array_equal(a['names'],names) and np.array_equal(a['y'],y) and np.array_equal(a['actors'],actors)
    assert a['prob'].shape==(732,6) and np.isfinite(a['prob']).all() and (a['prob']>=0).all()
    np.testing.assert_allclose(a['prob'].sum(1),1,atol=2e-6)
    equal(metrics(a['prob'],y),item['metrics'],task['name'])
    act,n=a['actions'],a['lengths']
    assert act.shape==(732,4) and (act>=0).all() and (act<n[:,None]).all()
    bins=np.stack([np.searchsorted(np.arange(1,4)*nn//4,aa,side='right') for aa,nn in zip(act,n)])
    for k,v in dict(quarters=np.mean([len(set(b)) for b in bins]),unique_frames=np.mean([len(set(b)) for b in act]),span=np.mean(np.ptp(act,axis=1)/n)).items():
        equal(float(v),item['diagnostics'][k],task['name']+'/'+k)
    if task['variant']=='L_COVER': assert np.array_equal(bins,np.broadcast_to(np.arange(4),bins.shape))
    key=(task['variant'],task['training_seed'],task['noise_scale'])
    groups.setdefault(key,[]).append((item,a))
    all_seconds+=item['seconds']
    if task['noise_scale']==0:
        run=f"{task['variant']}_s{task['training_seed']}"
        with np.load(R2/run/'val_final/predictions.npz') as old:
            for k in a:np.testing.assert_array_equal(a[k],old[k],err_msg=run+'/'+k)
        replay[run]=dict(action_agreement=1.,prediction_agreement=1.,max_probability_difference=0.)
equal(replay,read_json(R/'greedy_replay.json'),'replay')

# Rebuild every report table in a temporary directory; keep original artifacts untouched.
with tempfile.TemporaryDirectory(prefix='hw4-round3-audit-') as td:
    temp=Path(td);write_json(temp/'protocol.json',P)
    for name in P['checkpoints']:(temp/name).symlink_to(R/name,target_is_directory=True)
    status=summarize(temp)
    equal(status,read_json(R/'summary/status.json'),'status')
    counts={};table_max_difference={}
    for filename in ['per_draw.csv','per_seed.csv','aggregate.csv','per_actor.csv','actor_aggregate.csv','paired_actor.csv']:
        with open(R/'summary'/filename) as f:original=list(csv.DictReader(f))
        with open(temp/'summary'/filename) as f:recomputed=list(csv.DictReader(f))
        assert len(original)==len(recomputed),filename
        max_difference=0.
        for i,(a,b) in enumerate(zip(original,recomputed)):
            assert set(a)==set(b)
            for k in a:
                try:x,z=float(a[k]),float(b[k])
                except (ValueError,TypeError):assert a[k]==b[k],(filename,i,k)
                else:
                    max_difference=max(max_difference,abs(x-z))
                    # NumPy versions can differ slightly in float32 NLL
                    # reductions, while label-derived metrics should match.
                    equal(x,z,filename+'/'+str(i)+'/'+k,2e-6 if 'nll' in k else 1e-10)
        counts[filename]=len(original)
        table_max_difference[filename]=max_difference
    assert (temp/'summary/RUN_REPORT.md').read_bytes()==(R/'summary/RUN_REPORT.md').read_bytes()

transitions=[]
actor_deltas=[]
for (variant,seed,scale),items in groups.items():
    greedy=groups[(variant,seed,0.)][0][1]
    gpred=greedy['prob'].argmax(1);gc=gpred==y
    pred=np.stack([a['prob'].argmax(1) for _,a in items]);correct=pred==y[None]
    good_to_bad=(gc[None]&~correct).mean();bad_to_good=(~gc[None]&correct).mean()
    wrong_to_wrong=((pred!=gpred[None])&~correct&~gc[None]).mean()
    same_wrong=((pred==gpred[None])&~gc[None]).mean()
    assert abs((good_to_bad+bad_to_good+wrong_to_wrong)-np.mean(pred!=gpred[None]))<1e-12
    transitions.append(dict(variant=variant,training_seed=seed,noise_scale=scale,
        original_correct_to_wrong=float(good_to_bad),original_wrong_to_correct=float(bad_to_good),
        wrong_to_other_wrong=float(wrong_to_wrong),same_wrong=float(same_wrong),
        accuracy_delta=float(correct.mean()-gc.mean()),
        f1_delta=float(np.mean([i['metrics']['macro_f1'] for i,_ in items])-metrics(greedy['prob'],y)['macro_f1']),
        nll_delta=float(np.mean([i['metrics']['nll'] for i,_ in items])-metrics(greedy['prob'],y)['nll'])))
    for actor in P['val_actors']:
        m=actors==actor
        actor_deltas.append(dict(variant=variant,training_seed=seed,noise_scale=scale,actor=actor,
            accuracy_delta=float(correct[:,m].mean()-gc[m].mean())))
transition_means=[]
for variant in ['L_MORE','L_ALIGN','L_COVER']:
    for scale in [0.,.1,.3,1.]:
        rs=[r for r in transitions if r['variant']==variant and r['noise_scale']==scale]
        transition_means.append(dict(variant=variant,noise_scale=scale,**{k:float(np.mean([r[k] for r in rs])) for k in rs[0] if k not in ['variant','training_seed','noise_scale']}))
result=dict(status='PASS',archive_sha256=digest('/Users/georgia/Downloads/hw4-round3-inference-results-20261127_145103UTC.zip'),
    n_evaluations=552,n_val=732,n_actors=9,n_frozen_checkpoints=12,greedy_replay_exact=True,
    source_matches_released_code=True,summary_tables_recomputed=counts,table_max_numeric_difference=table_max_difference,evaluation_seconds_sum=all_seconds,
    transitions=transitions,transition_means=transition_means,actor_deltas=actor_deltas,
    limits='Metrics and summaries recomputed from saved GPU predictions; this audit does not rerun checkpoint inference. Greedy predictions exactly match audited round-two artifacts. Sampling repeats are not independent validation subjects; all evaluations remain exploratory on previously used validation actors.')
write_json(ROOT/'verification/round3_audit.json',result)
print('PASS: 552 prediction sets, 12 greedy replays, checkpoint/code provenance, all six tables and report.')
print('TABLE COUNTS',counts)
print('SUM OF MEASURED EVALUATION SECONDS',all_seconds)
for r in transition_means:
    if r['noise_scale'] in [.1,1.]:print(r)
