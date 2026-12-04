"""Pool actor-disjoint outer predictions; keep inner-selected and final endpoints separate."""
import csv
from pathlib import Path
import numpy as np
from speechlab.common import read_json,digest,signature
from speechlab.metrics import metrics
from experiments.cross_actor_round4.data import atomic_json,atomic_npz
from experiments.cross_actor_round4.engine import METHODS


def actor_interval(delta):
    delta=np.asarray(delta);rng=np.random.default_rng(123)
    sampled=delta[rng.integers(0,len(delta),size=(5000,len(delta)))].mean(1)
    return np.quantile(sampled,[.025,.975]).tolist()


def summarize(out):
    from experiments.cross_actor_round4.run import status,run_folder
    out=Path(out);p=read_json(out/'protocol.json');s=status(out,p);summary=out/'summary';summary.mkdir(exist_ok=True)
    atomic_json(summary/'status.json',s)
    lines=['# Cross-actor replication', '',
        '**SMOKE: engineering validation only.**' if p['smoke'] else '**POST-TEST EXPLORATORY: new actor partitions of previously studied train/validation data.**','',
        f"Warmups {s['warmup_completed']}/{s['warmup_expected']}; branches {s['branches_completed']}/{s['branches_expected']}; outer evaluations {s['outer_evaluations_completed']}/{s['outer_evaluations_expected']}.",
        'Old test actors are excluded. Each fold has disjoint TRAIN, INNER, and OUTER actors. PCA is fitted only on TRAIN. All neural models start with a freshly trained fold-local soft warmup.',
        'Each branch receives the same additional training budget. PRIMARY uses checkpoint selection on INNER only; fixed final epoch is SECONDARY.',
        'Outer evaluation is gated until all warmups and branches finish. No outer scores are used for early stopping or checkpoint choice.','']
    if not s['complete']:
        lines+=['INCOMPLETE. Resume the same command. No partial outer aggregate is reported.']
        (summary/'RUN_REPORT.md').write_text('\n'.join(lines)+'\n');return s
    gate=read_json(out/'outer_gate.json');assert gate['protocol_signature']==signature(p)
    fold_rows=[];actor_rows=[];oof_rows=[];arrays={}
    expected=sorted(p['plan']['folds'][0]['rows'],key=lambda r:r['name'])
    expected_names=np.array([r['name'] for r in expected]);expected_y=np.array([r['y'] for r in expected]);expected_actors=np.array([r['actor'] for r in expected])
    assert len(set(expected_names))==len(expected_names)
    for method in METHODS:
        for seed in p['config']['seeds']:
            for ep in ['best','final']:
                parts=[]
                for fold in p['plan']['folds']:
                    d=run_folder(out,fold['fold'],seed,method);ev=d/('outer_'+ep)
                    info=read_json(d/'run_info.json');cfg=read_json(d/'config.json');saved=read_json(ev/'evaluation.json')
                    assert cfg['suite_signature']==signature(p) and cfg['fold']==fold['fold'] and cfg['seed']==seed
                    assert not info['outer_used_for_training_or_selection']
                    assert gate['checkpoint_sha256'][str(d.relative_to(out))][ep]==digest(d/(ep+'.pt'))==saved['provenance']['checkpoint_sha256']
                    assert saved['provenance']['suite_signature']==signature(p)
                    assert digest(ev/'predictions.npz')==saved['prediction_sha256']
                    with np.load(ev/'predictions.npz',allow_pickle=False) as a:z={k:a[k].copy() for k in a.files}
                    outer_rows=[r for r in fold['rows'] if r['role']=='outer']
                    assert np.array_equal(z['names'],[r['name'] for r in outer_rows])
                    assert np.array_equal(z['y'],[r['y'] for r in outer_rows])
                    assert set(z['actors'])==set(fold['outer_actors'])
                    m=metrics(z['prob'],z['y'])
                    if abs(m['macro_f1']-saved['metrics']['macro_f1'])>1e-10:raise ValueError('Saved outer metrics differ')
                    z['fold']=np.full(len(z['y']),fold['fold']);parts.append(z)
                    fold_rows.append(dict(method=method,seed=seed,endpoint=ep,fold=fold['fold'],n=m['n'],
                        n_outer_actors=len(fold['outer_actors']),selected_epoch=info[ep+'_epoch'] if ep=='best' else info['final_epoch'],
                        f1=m['macro_f1'],accuracy=m['accuracy'],uar=m['uar'],nll=m['nll']))
                merged={k:np.concatenate([z[k] for z in parts]) for k in parts[0]}
                order=np.argsort(merged['names']);merged={k:v[order] for k,v in merged.items()}
                assert np.array_equal(merged['names'],expected_names) and np.array_equal(merged['y'],expected_y) and np.array_equal(merged['actors'],expected_actors)
                arrays[(method,seed,ep)]=merged
                dest=out/'oof';dest.mkdir(exist_ok=True)
                atomic_npz(dest/f'{method}_s{seed}_{ep}.npz',**merged)
                m=metrics(merged['prob'],merged['y'])
                oof_rows.append(dict(method=method,seed=seed,endpoint=ep,f1=m['macro_f1'],accuracy=m['accuracy'],uar=m['uar'],nll=m['nll'],n=m['n']))
                for actor in p['plan']['eligible_actors']:
                    mask=merged['actors']==actor;am=metrics(merged['prob'][mask],merged['y'][mask])
                    actor_rows.append(dict(method=method,seed=seed,endpoint=ep,actor=actor,fold=int(merged['fold'][mask][0]),n=int(mask.sum()),
                        accuracy=am['accuracy'],f1=am['macro_f1'],nll=am['nll']))
    aggregate=[];actor_aggregate=[];paired=[];fold_paired=[]
    for method in METHODS:
        for ep in ['best','final']:
            rs=[r for r in oof_rows if r['method']==method and r['endpoint']==ep]
            a=dict(method=method,endpoint=ep,seeds=len(rs))
            for k in ['f1','accuracy','uar','nll']:
                vals=[r[k] for r in rs];a[k+'_mean']=float(np.mean(vals));a[k+'_sd']=float(np.std(vals,ddof=1)) if len(vals)>1 else None
            vals=[]
            for actor in p['plan']['eligible_actors']:
                r=[x for x in actor_rows if x['method']==method and x['endpoint']==ep and x['actor']==actor]
                val=float(np.mean([x['accuracy'] for x in r]));vals.append(val)
                actor_aggregate.append(dict(method=method,endpoint=ep,actor=actor,fold=r[0]['fold'],accuracy_mean=val,
                    f1_mean=float(np.mean([x['f1'] for x in r]))))
            a.update(actor_equal_accuracy=float(np.mean(vals)),worst_actor_accuracy=float(min(vals)),actor_accuracy_p10=float(np.quantile(vals,.1)))
            aggregate.append(a)
    for a,b in [('L_ALIGN','UNIFORM'),('L_ALIGN','SOFT'),('SOFT','UNIFORM')]:
        for ep in ['best','final']:
            delta=[]
            for actor in p['plan']['eligible_actors']:
                aa=next(x['accuracy_mean'] for x in actor_aggregate if x['method']==a and x['endpoint']==ep and x['actor']==actor)
                bb=next(x['accuracy_mean'] for x in actor_aggregate if x['method']==b and x['endpoint']==ep and x['actor']==actor)
                delta.append(aa-bb)
            aa=next(x for x in aggregate if x['method']==a and x['endpoint']==ep);bb=next(x for x in aggregate if x['method']==b and x['endpoint']==ep)
            ci=actor_interval(delta)
            paired.append(dict(comparison=a+' minus '+b,endpoint=ep,oof_f1_difference=aa['f1_mean']-bb['f1_mean'],
                actor_accuracy_difference=float(np.mean(delta)),conditional_actor_ci_low=ci[0],conditional_actor_ci_high=ci[1],
                actors_improved=int(np.sum(np.array(delta)>1e-12)),actors_declined=int(np.sum(np.array(delta)<-1e-12)),actors_tied=int(np.sum(abs(np.array(delta))<=1e-12))))
            for seed in p['config']['seeds']:
                for fold in p['plan']['folds']:
                    ar=next(x for x in fold_rows if x['method']==a and x['endpoint']==ep and x['seed']==seed and x['fold']==fold['fold'])
                    br=next(x for x in fold_rows if x['method']==b and x['endpoint']==ep and x['seed']==seed and x['fold']==fold['fold'])
                    fold_paired.append(dict(comparison=a+' minus '+b,endpoint=ep,seed=seed,fold=fold['fold'],f1_difference=ar['f1']-br['f1'],accuracy_difference=ar['accuracy']-br['accuracy']))
    def save(name,rows):
        with open(summary/name,'w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    for filename,rows in [('fold_seed.csv',fold_rows),('oof_per_seed.csv',oof_rows),('per_actor.csv',actor_rows),('aggregate.csv',aggregate),('actor_aggregate.csv',actor_aggregate),('paired_actor.csv',paired),('paired_fold_seed.csv',fold_paired)]:save(filename,rows)
    lines+=['| Method | OOF F1 selected on INNER (%) | Final-epoch OOF F1 (%) | Equal-actor Accuracy (%) | Actor Accuracy 10th percentile (%) |',
            '|---|---:|---:|---:|---:|']
    for method in METHODS:
        a=next(x for x in aggregate if x['method']==method and x['endpoint']=='best');b=next(x for x in aggregate if x['method']==method and x['endpoint']=='final')
        sd='' if a['f1_sd'] is None else f" ± {100*a['f1_sd']:.2f}"
        lines.append(f"| {method} | {100*a['f1_mean']:.2f}{sd} | {100*b['f1_mean']:.2f} | {100*a['actor_equal_accuracy']:.2f} | {100*a['actor_accuracy_p10']:.2f} |")
    lines+=['','Interpretation:',
        '- OOF F1 pools all three outer folds for each training seed, then averages across seeds. It is not an unweighted average of fold F1 values.',
        '- PRIMARY checkpoints use INNER only; fixed final-epoch results are secondary. Report both without choosing the better endpoint after seeing OUTER.',
        '- The same fold-local warmup is shared by all three branches. SOFT also gets the 30 additional epochs and may retain initialization if INNER prefers it.',
        '- PCA never sees INNER or OUTER actors during fitting. Frozen pretrained WavLM raw extraction is reused; old PCA frames and old neural checkpoints are not used.',
        '- Actor intervals resample actors conditional on these fitted models and fixed partitions. They are accuracy intervals, not F1 intervals; overlapping fold training sets and full retraining uncertainty are not captured.',
        '- Inspect paired_fold_seed.csv: three folds and three seeds are not nine independent populations. Do not infer broad population significance from small seed SD.',
        '- These are previously studied data, repartitioned after earlier experiments. This is exploratory replication, not an independent confirmatory test or a new dataset.',
        '- Old test actors and FINAL_SELECTION remain unchanged. No ROI/evidence grounding or RL effectiveness claim follows from actor classification accuracy alone.']
    (summary/'RUN_REPORT.md').write_text('\n'.join(lines)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(1,2,figsize=(11,4.5))
    prim=[next(x for x in aggregate if x['method']==m and x['endpoint']=='best') for m in METHODS]
    ax[0].bar(np.arange(3),[r['f1_mean']*100 for r in prim],yerr=[(r['f1_sd'] or 0)*100 for r in prim],capsize=4,color=['#6b7280','#d97706','#2563eb'])
    ax[0].set(xticks=np.arange(3),xticklabels=METHODS,ylabel='Pooled outer-fold Macro-F1 (%)',title='Inner-selected checkpoints; mean +/- seed SD')
    deltas=[]
    for actor in p['plan']['eligible_actors']:
        get=lambda m:next(x['accuracy_mean'] for x in actor_aggregate if x['method']==m and x['endpoint']=='best' and x['actor']==actor)
        deltas.append((get('L_ALIGN')-get('UNIFORM'))*100)
    ds=np.sort(deltas);ax[1].bar(np.arange(len(ds)),ds,color=np.where(ds>=0,'#2563eb','#d97706'));ax[1].axhline(0,color='#555',lw=1)
    ax[1].set(xlabel='Held-out actors, ordered by difference',ylabel='Accuracy difference (percentage points)',title='L_ALIGN minus UNIFORM, per actor')
    fig.suptitle('SMOKE only' if p['smoke'] else 'Exploratory cross-actor replication; old test excluded')
    fig.tight_layout();fig.savefig(summary/'cross_actor_results.png',dpi=160);plt.close(fig)
    return s
