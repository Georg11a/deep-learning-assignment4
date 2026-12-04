"""Separate fixed-budget primary results from best-checkpoint secondary results."""
import csv
from pathlib import Path
import numpy as np
from speechlab.common import read_json,write_json,digest
from speechlab.metrics import paired_actor_bootstrap


def summarize(root):
    root=Path(root);suite=read_json(root/'suite.json');cfg=suite['config'];out=root/'summary';out.mkdir(exist_ok=True)
    rows=[];missing=[];arrays={}
    for seed in cfg['seeds']:
        for v in cfg['variants']:
            d=root/f'{v}_s{seed}'
            if not (d/'run_info.json').exists():missing.append(d.name);continue
            info=read_json(d/'run_info.json');protocol=read_json(d/'config.json')
            if not info['complete']:missing.append(d.name);continue
            src=('U_CE' if v=='U_MORE' else 'L_CE')+f'_s{seed}'
            if protocol['config']!=cfg or protocol['code_hashes']!=suite['code_hashes'] or protocol['parent']!=suite['parents'][src] or protocol['feature_fingerprint']!=suite['feature_fingerprint']:raise ValueError('Run/suite mismatch: '+d.name)
            for ep in ['final','best']:
                if digest(d/(ep+'.pt'))!=info[ep+'_sha256']:raise ValueError('Checkpoint hash mismatch')
            a=read_json(d/'val_final/evaluation.json');b=read_json(d/'val_best/evaluation.json');initial=read_json(d/'val_initial/evaluation.json');c=read_json(d/'controls_final.json')
            rows.append(dict(variant=v,seed=seed,initial_f1=initial['metrics']['macro_f1'],final_f1=a['metrics']['macro_f1'],best_f1=b['metrics']['macro_f1'],
                best_epoch=info['best_epoch'],final_epoch=info['final_epoch'],final_accuracy=a['metrics']['accuracy'],final_nll=a['metrics']['nll'],final_ece=a['metrics']['ece_10_bins'],
                uniform_f1=c['uniform']['metrics']['macro_f1'],matched_random_f1=c['random_f1_mean'],
                quarters=a['diagnostics']['mean_quarters_covered'],unique_frames=a['diagnostics']['mean_unique_actions'],span=a['diagnostics']['mean_time_span_fraction'],
                entropy=a['diagnostics']['entropy_over_allowed_frames'],score_gap=a['diagnostics']['mean_top1_top2_score_gap']))
            with np.load(d/'val_final/predictions.npz',allow_pickle=False) as f:arrays[(v,seed)]={k:f[k].copy() for k in f.files}
    def write_csv(name,entries):
        if not entries:return
        with open(out/name,'w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(entries[0]));w.writeheader();w.writerows(entries)
    write_csv('per_seed.csv',rows);agg=[]
    for v in cfg['variants']:
        rs=[r for r in rows if r['variant']==v]
        if not rs:continue
        z=dict(variant=v,n_seeds=len(rs))
        for m in ['initial_f1','final_f1','best_f1','final_accuracy','final_nll','final_ece','uniform_f1','matched_random_f1','quarters','unique_frames','span','entropy','score_gap']:
            vals=[r[m] for r in rs];z[m+'_mean']=float(np.mean(vals));z[m+'_sd']=float(np.std(vals,ddof=1)) if len(vals)>1 else None
        agg.append(z)
    write_csv('aggregate.csv',agg);pairs=[]
    for a,b in [('L_ALIGN','L_MORE'),('L_COVER','L_ALIGN'),('L_COVER','U_MORE'),('L_ALIGN','U_MORE'),('L_MORE','U_MORE')]:
        for seed in cfg['seeds']:
            if (a,seed) not in arrays or (b,seed) not in arrays:continue
            pa,pb=arrays[(a,seed)],arrays[(b,seed)]
            if not np.array_equal(pa['names'],pb['names']) or not np.array_equal(pa['y'],pb['y']):raise ValueError('Pair order mismatch')
            stat=paired_actor_bootstrap(pa['y'],pa['prob'].argmax(1),pb['prob'].argmax(1),pa['actors'])
            ar=next(r for r in rows if r['variant']==a and r['seed']==seed);br=next(r for r in rows if r['variant']==b and r['seed']==seed)
            pairs.append(dict(comparison=a+' minus '+b,seed=seed,final_f1_difference=ar['final_f1']-br['final_f1'],actor_accuracy_difference=stat['actor_equal_accuracy_difference'],actor_accuracy_ci_low=stat['ci95'][0],actor_accuracy_ci_high=stat['ci95'][1]))
    write_csv('paired_final.csv',pairs)
    status=dict(complete=not missing,completed=len(rows),expected=len(cfg['seeds'])*len(cfg['variants']),missing=missing,smoke=suite['smoke'],test_evaluated=False)
    write_json(out/'status.json',status)
    lines=['# Round two — selector diagnosis','', '**SMOKE: not performance evidence.**' if suite['smoke'] else '**POST-TEST EXPLORATORY: validation only.**','',
        f"Completed {len(rows)}/{status['expected']} runs. PRIMARY: fixed final epoch. SECONDARY: best validation checkpoint including initialization.",
        'All arms fork round-one CE optimizer/RNG checkpoints. No KD, RL, new audio extraction, or test selection.',
        'U_MORE: uniform extension; L_MORE: unchanged Gumbel noise; L_ALIGN: noise decays to zero; L_COVER: same decay plus one chosen frame per quarter.', '',
        '| Arm | Seeds | Initial F1 (%) | Final F1 (%) — primary | Best F1 (%) — secondary | Final uniform override (%) | Matched random (%) |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for r in agg:
        sd=f" ± {100*r['final_f1_sd']:.2f}" if r['n_seeds']>1 else ' (SD unavailable)'
        lines.append(f"| {r['variant']} | {r['n_seeds']} | {100*r['initial_f1_mean']:.2f} | {100*r['final_f1_mean']:.2f}{sd} | {100*r['best_f1_mean']:.2f} | {100*r['uniform_f1_mean']:.2f} | {100*r['matched_random_f1_mean']:.2f} |")
    lines += ['', 'Interpretation:',
        '- U_MORE/L_MORE final versus their own initial values: gain from 20 more epochs.',
        '- L_ALIGN minus L_MORE: effect of reducing train/eval sampling mismatch at equal budget.',
        '- L_COVER minus L_ALIGN: effect of enforcing temporal coverage with the same noise schedule.',
        '- L_COVER/L_ALIGN minus U_MORE: do learned positions beat the simple fixed-budget control?',
        '- L_COVER random controls choose one random position in each quarter; other arms sample across the full sequence. Do not mix these random columns as if their search spaces were identical.',
        '- Paired intervals describe actor-equal ACCURACY, not macro-F1; all remain exploratory on previously used validation actors.',
        '- Do not pick the best seed, run the old test for tuning, or overwrite FINAL_SELECTION.',
        '- If learned selection still has no consistent advantage, stop adding complexity for HW4 and report this negative result.']
    if missing:lines+=['','INCOMPLETE: '+', '.join(missing)]
    (out/'RUN_REPORT.md').write_text('\n'.join(lines)+'\n')
    if rows:
        import matplotlib;matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(1,2,figsize=(11,4))
        for v in cfg['variants']:
            histories=[read_json(root/f'{v}_s{s}'/'history.json') for s in cfg['seeds'] if (root/f'{v}_s{s}'/'history.json').exists()]
            if histories:
                n=min(map(len,histories));x=[h['epoch'] for h in histories[0][:n]];vals=np.array([[h['val_macro_f1']*100 for h in a[:n]] for a in histories])
                axes[0].plot(x,vals.mean(0),label=v)
                if len(vals)>1:axes[0].fill_between(x,vals.mean(0)-vals.std(0,ddof=1),vals.mean(0)+vals.std(0,ddof=1),alpha=.12)
        axes[0].legend();axes[0].set(xlabel='Total epoch',ylabel='Validation macro-F1 (%)')
        x=np.arange(len(agg));axes[1].bar(x,[100*r['final_f1_mean'] for r in agg],yerr=[100*(r['final_f1_sd'] or 0) for r in agg],capsize=3)
        axes[1].set(xticks=x,xticklabels=[r['variant'] for r in agg],ylabel='Fixed final-epoch F1 (%)')
        fig.suptitle('SMOKE only' if suite['smoke'] else 'Round two — primary endpoint, validation only');fig.tight_layout();fig.savefig(out/'round2_validation.png',dpi=160);plt.close(fig)
    return dict(**status,report=str(out/'RUN_REPORT.md'))
