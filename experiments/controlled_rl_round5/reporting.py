import csv
from pathlib import Path
import numpy as np
from speechlab.common import read_json,digest,signature
from speechlab.metrics import metrics
from experiments.cross_actor_round4.data import atomic_json,atomic_npz
from experiments.cross_actor_round4.reporting import actor_interval

def summarize(out):
    from experiments.controlled_rl_round5.run import status,folder
    out=Path(out);p=read_json(out/'protocol.json');s=status(out,p);dest=out/'summary';dest.mkdir(exist_ok=True)
    atomic_json(dest/'status.json',s)
    def csvsave(name,rows):
        if not rows:return
        with open(dest/name,'w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    diag=[]
    for fold in p['folds']:
        for seed in p['seeds']:
            d=folder(out,fold['fold'],seed)/'diagnosis'
            if not (d/'complete.json').exists():continue
            c=read_json(d/'complete.json')
            if c['protocol']!=signature(p):raise ValueError('Diagnostic protocol changed')
            base=next(x['macro_f1'] for x in c['rows'] if x['temperature']==0)
            for temp in p['cfg']['diagnostic_temperatures']:
                rs=[r for r in c['rows'] if r['temperature']==temp]
                diag.append(dict(fold=fold['fold'],seed=seed,temperature=temp,n_draws=len(rs),
                    f1_mean=float(np.mean([r['macro_f1'] for r in rs])),f1_sampling_sd=float(np.std([r['macro_f1'] for r in rs],ddof=1)) if len(rs)>1 else 0.,
                    f1_minus_greedy=float(np.mean([r['macro_f1'] for r in rs])-base),nll_mean=float(np.mean([r['nll'] for r in rs]))))
    csvsave('initial_gap.csv',diag)
    lines=['# Controlled frame-selector RL','', '**SMOKE: engineering check only.**' if p['smoke'] else '**Exploratory reuse of round-four actor folds; not an independent confirmatory test.**','',
        f"Diagnostics {s['diagnostics']}/{s['expected_diagnostics']}; trained {s['trained']}/{s['expected_trained']}; outer predictions {s['outer_evaluations']}/{s['expected_outer_evaluations']}.",
        'Both CE and RL update ONLY frame-selector queries. The projector, GRU and classifier are frozen.',
        'Same data passes and optimizer update counts; RL samples multiple trajectories and uses more compute. No sampled emotion answer.',
        'PRIMARY: fixed final additional epoch. SECONDARY: inner-selected checkpoint including initialization.','']
    initial=['# Initial INNER sampling-versus-greedy diagnosis','',
        'All models are frozen. Report independent draw metrics, not probability ensembles. Temperature 0.1 is fixed in advance for RL.',
        '| Fold | Train seed | Temperature | Mean F1 (%) | Difference vs greedy (pp) | Sampling SD (pp) |',
        '|---|---:|---:|---:|---:|---:|']
    for r in diag:initial.append(f"| {r['fold']} | {r['seed']} | {r['temperature']:g} | {r['f1_mean']*100:.2f} | {r['f1_minus_greedy']*100:+.2f} | {r['f1_sampling_sd']*100:.2f} |")
    (dest/'INITIAL_GAP.md').write_text('\n'.join(initial)+'\n')
    if not s['complete']:
        lines+=['INCOMPLETE. No partial outer aggregate. See INITIAL_GAP.md; resume the same protocol.']
        (dest/'RUN_REPORT.md').write_text('\n'.join(lines)+'\n');return s
    gate=read_json(out/'outer_gate.json');assert gate['protocol']==signature(p)
    fold_rows=[];oof_rows=[];actor_rows=[];timing=[]
    expected=sorted(p['folds'][0]['rows'],key=lambda r:r['name'])
    for method in ['BASE','CE','RL']:
        for seed in p['seeds']:
            for endpoint in ['final','best']:
                parts=[]
                for fold in p['folds']:
                    d=folder(out,fold['fold'],seed)/method;ev=d/('outer_'+endpoint);e=read_json(ev/'evaluation.json')
                    assert e['provenance']['protocol']==signature(p) and digest(ev/'predictions.npz')==e['prediction_sha256']
                    parent_key=f"fold{fold['fold']}/seed{seed}"
                    expected_sha=p['parents'][parent_key] if method=='BASE' else gate['hashes'][str((d/(endpoint+'.pt')).relative_to(out))]
                    assert e['provenance']['checkpoint_sha256']==expected_sha
                    if method!='BASE':assert digest(d/(endpoint+'.pt'))==expected_sha
                    with np.load(ev/'predictions.npz') as a:z={k:a[k].copy() for k in a.files}
                    rows=[r for r in fold['rows'] if r['role']=='outer']
                    assert np.array_equal(z['names'],[r['name'] for r in rows]);assert np.array_equal(z['y'],[r['y'] for r in rows])
                    assert set(z['actors'])==set(fold['outer_actors'])
                    score=metrics(z['prob'],z['y'])
                    assert abs(score['macro_f1']-e['metrics']['macro_f1'])<1e-10
                    z['fold']=np.full(len(z['y']),fold['fold']);parts.append(z)
                    fold_rows.append(dict(method=method,seed=seed,endpoint=endpoint,fold=fold['fold'],f1=score['macro_f1'],accuracy=score['accuracy']))
                merged={k:np.concatenate([a[k] for a in parts]) for k in parts[0]};order=np.argsort(merged['names']);merged={k:v[order] for k,v in merged.items()}
                assert np.array_equal(merged['names'],[r['name'] for r in expected]);assert len(set(merged['names']))==len(expected)
                assert np.array_equal(merged['y'],[r['y'] for r in expected]) and np.array_equal(merged['actors'],[r['actor'] for r in expected])
                score=metrics(merged['prob'],merged['y']);(out/'oof').mkdir(exist_ok=True);atomic_npz(out/'oof'/f'{method}_s{seed}_{endpoint}.npz',**merged)
                oof_rows.append(dict(method=method,seed=seed,endpoint=endpoint,f1=score['macro_f1'],accuracy=score['accuracy'],nll=score['nll']))
                for actor in sorted(set(merged['actors'])):
                    mask=merged['actors']==actor
                    actor_rows.append(dict(method=method,seed=seed,endpoint=endpoint,actor=actor,accuracy=float(np.mean(merged['prob'][mask].argmax(1)==merged['y'][mask]))))
    agg=[];pairs=[];actor_ids=sorted({r['actor'] for r in expected})
    for method in ['BASE','CE','RL']:
        for ep in ['final','best']:
            rr=[r for r in oof_rows if r['method']==method and r['endpoint']==ep]
            agg.append(dict(method=method,endpoint=ep,f1_mean=float(np.mean([r['f1'] for r in rr])),f1_sd=float(np.std([r['f1'] for r in rr],ddof=1)) if len(rr)>1 else None,
                accuracy=float(np.mean([r['accuracy'] for r in rr])),nll=float(np.mean([r['nll'] for r in rr]))))
    for a,b in [('RL','CE'),('RL','BASE'),('CE','BASE')]:
        for ep in ['final','best']:
            delta=[]
            for actor in actor_ids:
                values=lambda m:[r['accuracy'] for r in actor_rows if r['method']==m and r['endpoint']==ep and r['actor']==actor]
                delta.append(float(np.mean(values(a))-np.mean(values(b))))
            aa=next(r for r in agg if r['method']==a and r['endpoint']==ep);bb=next(r for r in agg if r['method']==b and r['endpoint']==ep);ci=actor_interval(delta)
            pairs.append(dict(comparison=a+' minus '+b,endpoint=ep,f1_difference=aa['f1_mean']-bb['f1_mean'],actor_accuracy_difference=float(np.mean(delta)),
                conditional_actor_ci_low=ci[0],conditional_actor_ci_high=ci[1],actors_improved=int(np.sum(np.array(delta)>1e-12)),actors_declined=int(np.sum(np.array(delta)<-1e-12))))
    for fold in p['folds']:
        for seed in p['seeds']:
            for method in ['CE','RL']:
                d=folder(out,fold['fold'],seed)/method;i=read_json(d/'run_info.json');h=read_json(d/'history.json')
                timing.append(dict(fold=fold['fold'],seed=seed,method=method,seconds=i['seconds'],updates=i['updates'],trajectories_per_clip=i['trajectories_per_clip'],
                    zero_variance_groups_mean=float(np.mean([r['zero_variance_groups'] for r in h])) if method=='RL' else None))
    for name,rs in [('fold_seed.csv',fold_rows),('oof_per_seed.csv',oof_rows),('per_actor.csv',actor_rows),('aggregate.csv',agg),('paired_actor.csv',pairs),('compute.csv',timing)]:csvsave(name,rs)
    lines+=['| Method | Fixed endpoint F1 (%) PRIMARY | Inner-selected F1 (%) SECONDARY |','|---|---:|---:|']
    for method in ['BASE','CE','RL']:
        a=next(r for r in agg if r['method']==method and r['endpoint']=='final');b=next(r for r in agg if r['method']==method and r['endpoint']=='best')
        sd='' if a['f1_sd'] is None else f" ± {a['f1_sd']*100:.2f}"
        lines.append(f"| {method} | {a['f1_mean']*100:.2f}{sd} | {b['f1_mean']*100:.2f} |")
    lines+=['','Interpretation:',
        '- Compare RL versus CE, not only RL versus unchanged BASE. No RL benefit is established by improvement over BASE alone.',
        '- Accuracy reward optimizes sampled classification correctness, not directly macro-F1; show F1, accuracy and actor results together.',
        '- A high zero-variance-group fraction indicates little terminal-reward learning signal. Check KL and update histories before interpreting a null result.',
        '- Query-only CE is a controlled selector adaptation, not full-network continued CE. Conclusions do not cover every RL method or full-model fine-tuning.',
        '- CE uses deterministic straight-through selection; RL uses sampled score-function gradients. This comparison tests the RL training procedure, not the isolated causal effect of reward alone.',
        '- The KL term discourages rapid policy drift; it does not guarantee stable greedy accuracy.',
        '- Actor intervals are conditional accuracy intervals, not F1 intervals; they do not capture overlapping-fold training dependence or full retraining uncertainty.',
        '- The initial diagnostic uses INNER only. No temperature search, outer-driven reward selection, evidence loss, answer sampling, or old test evaluation is included.']
    (dest/'RUN_REPORT.md').write_text('\n'.join(lines)+'\n');return s
