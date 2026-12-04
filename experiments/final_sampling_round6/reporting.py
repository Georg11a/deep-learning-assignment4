"""Equal-weight INNER fold/seed summaries. Sampling uncertainty is not generalization uncertainty."""
import csv
from pathlib import Path
import numpy as np
from speechlab.common import read_json,signature
from speechlab.metrics import metrics
from experiments.cross_actor_round4.data import atomic_json

def read_arrays(path):
    with np.load(path,allow_pickle=False) as a:return {k:a[k].copy() for k in a.files}

def sd(values):return float(np.std(values,ddof=1)) if len(values)>1 else 0.

def summarize(out):
    from experiments.final_sampling_round6.run import cases,location,provenance,existing_eval,validate_rows
    out=Path(out).resolve();p=read_json(out/'protocol.json');psig=signature(p);dest=out/'summary';dest.mkdir(exist_ok=True)
    rows=[];missing=[];records={};greedy={}
    for fold,s,m,t,d in cases(p):
        f=fold['fold'];loc=location(out,f,s,m,t,d)
        if not existing_eval(loc,provenance(p,f,s,m,t,d,psig)):
            missing.append(str(loc.relative_to(out)));continue
        a=read_arrays(loc/'predictions.npz');validate_rows(a,fold)
        if not np.isfinite(a['prob']).all() or (a['prob']<0).any():raise ValueError('Invalid probabilities')
        np.testing.assert_allclose(a['prob'].sum(1),1.,atol=2e-6)
        score=metrics(a['prob'],a['y']);stored=read_json(loc/'evaluation.json')['metrics']
        for k in ['accuracy','macro_f1','nll']:
            if abs(score[k]-stored[k])>2e-6:raise ValueError('Metrics do not match saved predictions')
        group=(f,s,m)
        if t==0:greedy[group]=a
        g=greedy.get(group)
        row=dict(fold=f,seed=s,method=m,temperature=t,draw=d,n=score['n'],accuracy=score['accuracy'],f1=score['macro_f1'],nll=score['nll'],
            prediction_flip_vs_greedy=float(np.mean(a['prob'].argmax(1)!=g['prob'].argmax(1))) if g is not None else None,
            action_change_vs_greedy=float(np.mean(a['actions']!=g['actions'])) if g is not None else None)
        rows.append(row);records[f,s,m,t,d]=row
    status=dict(complete=not missing,completed=len(rows),expected=len(rows)+len(missing),smoke=p['smoke'],no_training=True,
        outer_evaluated=False,test_evaluated=False,missing=missing)
    atomic_json(dest/'status.json',status)
    def save(name,rs):
        if not rs:return
        with open(dest/name,'w',newline='') as h:
            w=csv.DictWriter(h,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
    save('per_draw.csv',rows)
    lines=['# Frozen final sampling diagnosis','',
        '**SMOKE: engineering check only.**' if p['smoke'] else '**Post-test exploratory, INNER-only diagnosis on actors already used for model selection.**','',
        f"Completed {len(rows)}/{len(rows)+len(missing)} evaluations. No training, optimizer, gradient updates, OUTER or test inference.",
        'BASE is the original round-four L_ALIGN best checkpoint; CE and RL are the fixed round-five final checkpoints.',
        'All table metrics are equal-weight means over fold/seed units, not pooled OOF performance.',
        'Temperature 0.1: independent single-trajectory passes, paired random seeds across methods. No probability ensemble.','']
    if missing:
        lines+=['INCOMPLETE. Resume the same command. No partial aggregate conclusions.']
        (dest/'RUN_REPORT.md').write_text('\n'.join(lines)+'\n');return status
    units=[(fold['fold'],s) for fold in p['folds'] for s in p['seeds']];unitrows=[];agg=[]
    for m in ['BASE','CE','RL']:
        for t in [0.,.1]:
            for f,s in units:
                rr=[records[f,s,m,t,d] for d in range(1 if t==0 else p['repeats'])];g=records[f,s,m,0.,0]
                row=dict(fold=f,seed=s,method=m,temperature=t,n_draws=len(rr))
                for k in ['f1','accuracy','nll']:
                    vals=[r[k] for r in rr];row[k+'_mean']=float(np.mean(vals));row[k+'_sampling_sd']=sd(vals)
                    row[k+'_minus_greedy']=row[k+'_mean']-g[k]
                for k in ['prediction_flip_vs_greedy','action_change_vs_greedy']:row[k]=float(np.mean([r[k] for r in rr]))
                unitrows.append(row)
            us=[r for r in unitrows if r['method']==m and r['temperature']==t];a=dict(method=m,temperature=t,fold_seed_units=len(us))
            for k in ['f1','accuracy','nll']:
                a[k+'_mean']=float(np.mean([r[k+'_mean'] for r in us]));a[k+'_minus_greedy']=float(np.mean([r[k+'_minus_greedy'] for r in us]))
                a[k+'_mean_sampling_sd']=float(np.mean([r[k+'_sampling_sd'] for r in us]))
                per_seed=[np.mean([r[k+'_mean'] for r in us if r['seed']==s]) for s in p['seeds']]
                a[k+'_sd_across_seed_fold_means']=sd(per_seed) if len(per_seed)>1 else None
            a['prediction_flip_vs_greedy']=float(np.mean([r['prediction_flip_vs_greedy'] for r in us]));agg.append(a)
    paired=[];paired_units=[];gap_changes=[]
    for a,b in [('RL','BASE'),('RL','CE'),('CE','BASE')]:
        bytemp={}
        for t in [0.,.1]:
            nd=1 if t==0 else p['repeats'];delta={k:np.array([[records[f,s,a,t,d][k]-records[f,s,b,t,d][k] for d in range(nd)] for f,s in units]) for k in ['f1','accuracy','nll']}
            pair=dict(comparison=a+' minus '+b,temperature=t)
            for k,mat in delta.items():
                pair[k+'_difference']=float(mat.mean());pair[k+'_paired_sampling_mcse']=sd(mat.mean(0))/np.sqrt(nd)
            means=delta['f1'].mean(1);pair.update(f1_units_positive=int((means>1e-12).sum()),f1_units_negative=int((means< -1e-12).sum()),f1_units_tied=int((abs(means)<=1e-12).sum()))
            paired.append(pair);bytemp[t]=pair
            for i,(f,s) in enumerate(units):
                row=dict(comparison=a+' minus '+b,temperature=t,fold=f,seed=s)
                for k,mat in delta.items():row[k+'_difference']=float(mat[i].mean());row[k+'_paired_sampling_mcse']=sd(mat[i])/np.sqrt(nd)
                paired_units.append(row)
        gap_changes.append(dict(comparison=a+' minus '+b,**{k+'_sampled_effect_minus_greedy_effect':bytemp[.1][k+'_difference']-bytemp[0.][k+'_difference'] for k in ['f1','accuracy','nll']}))
    for name,rs in [('per_fold_seed.csv',unitrows),('aggregate.csv',agg),('paired.csv',paired),('paired_fold_seed.csv',paired_units),('gap_change.csv',gap_changes)]:save(name,rs)
    lines+=['| Model | Decode | F1 (%) | Accuracy (%) | NLL | F1 vs own greedy (pp) | Prediction flips (%) |',
        '|---|---|---:|---:|---:|---:|---:|']
    for a in agg:lines.append(f"| {a['method']} | {'greedy' if a['temperature']==0 else 'sample T=0.1'} | {a['f1_mean']*100:.2f} | {a['accuracy_mean']*100:.2f} | {a['nll_mean']:.4f} | {a['f1_minus_greedy']*100:+.2f} | {a['prediction_flip_vs_greedy']*100:.2f} |")
    lines+=['','| Comparison | Decode | F1 difference (pp) | Paired sampling MC SE (pp) | Accuracy difference (pp) | NLL difference |',
        '|---|---|---:|---:|---:|---:|']
    for a in paired:lines.append(f"| {a['comparison']} | {'greedy' if a['temperature']==0 else 'sample T=0.1'} | {a['f1_difference']*100:+.3f} | {a['f1_paired_sampling_mcse']*100:.3f} | {a['accuracy_difference']*100:+.3f} | {a['nll_difference']:+.4f} |")
    lines+=['','Interpretation limits:',
        '- Sampling MC SE reflects only finite stochastic draws at these fixed weights and data. It is not a training-seed, actor-generalization, or population confidence interval.',
        '- Greedy MC SE is zero because it is deterministic, not because its performance has zero uncertainty.',
        '- Fold/seed units share actors and training data; 20 draws and 9 units are not 180 independent replications. INNER actors may overlap across folds. No OOF or new cross-actor claim.',
        '- A sampled-only gain supports a discrepancy between sampled and greedy outcomes at fixed weights; it does not isolate the causal effect of the reward or prove RL improves deployment.',
        '- If both sampled and greedy effects are small, the current adaptation has limited observed benefit; reward, trainable capacity and optimization remain competing explanations.',
        '- Higher F1/Accuracy is better; lower NLL is better. RL reward was classification correctness, not directly Macro-F1.',
        '- gap_change.csv is sampled method effect minus greedy method effect. A smaller sampling deficit can arise because greedy got worse; check both absolute changes.',
        '- No tuning, checkpoint selection, training extension, or original deployment selection is performed.']
    (dest/'RUN_REPORT.md').write_text('\n'.join(lines)+'\n');return status
