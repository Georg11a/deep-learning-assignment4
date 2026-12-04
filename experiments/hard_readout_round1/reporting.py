"""Summaries of actual validation outputs, with complete-suite checks."""
import csv
from pathlib import Path
import numpy as np
from speechlab.common import read_json, write_json, digest
from speechlab.metrics import paired_actor_bootstrap


def summarize(root):
    root = Path(root); suite = read_json(root/'suite.json'); cfg = suite['config']
    out = root/'summary'; out.mkdir(exist_ok=True); rows=[]; missing=[]; loaded={}
    for seed in cfg['seeds']:
        for variant in cfg['variants']:
            path=root/f'{variant}_s{seed}'
            if not (path/'run_info.json').exists(): missing.append(path.name); continue
            info=read_json(path/'run_info.json')
            if not info.get('complete'): missing.append(path.name); continue
            config=read_json(path/'config.json')
            if config['config']!=cfg or config['seed']!=seed or config['variant']!=variant or config['parent_sha256']!=suite['parent_sha256'][str(seed)] or config['feature_fingerprint']!=suite['feature_fingerprint'] or config['code_hashes']!=suite['code_hashes']:
                raise ValueError('Run protocol does not match suite: '+str(path))
            if digest(path/'best.pt')!=info['best_sha256']:raise ValueError('Checkpoint hash mismatch: '+str(path))
            best=read_json(path/'val_best/evaluation.json'); final=read_json(path/'val_final/evaluation.json'); c=read_json(path/'controls.json')
            rows.append(dict(variant=variant,seed=seed,best_epoch=info['best_epoch'],
                val_f1=best['metrics']['macro_f1'],final_f1=final['metrics']['macro_f1'],
                accuracy=best['metrics']['accuracy'],uar=best['metrics']['uar'],nll=best['metrics']['nll'],
                ece=best['metrics']['ece_10_bins'],uniform_f1=c['uniform']['metrics']['macro_f1'],
                random_f1_mean=c['random_macro_f1_mean'],random_f1_sd=c['random_macro_f1_sd'],
                entropy=best['diagnostics']['policy_entropy_normalized'],
                unique_frames=best['diagnostics']['mean_unique_frame_actions'],
                teacher_kl_T2=best['diagnostics']['teacher_KL_T2_scaled']))
            with np.load(path/'val_best/predictions.npz',allow_pickle=False) as f: loaded[(variant,seed)]={k:f[k].copy() for k in f.files}
    def csv_write(name,data):
        if not data:return
        with open(out/name,'w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    csv_write('per_seed.csv',rows)
    aggregate=[]
    for variant in cfg['variants']:
        subset=[r for r in rows if r['variant']==variant]
        if not subset:continue
        row=dict(variant=variant,n_seeds=len(subset),expected_seeds=len(cfg['seeds']))
        for metric in ['val_f1','final_f1','accuracy','uar','nll','ece','uniform_f1','random_f1_mean','entropy','unique_frames','teacher_kl_T2']:
            a=[r[metric] for r in subset];row[metric+'_mean']=float(np.mean(a));row[metric+'_sd']=float(np.std(a,ddof=1)) if len(a)>1 else None
        aggregate.append(row)
    csv_write('aggregate.csv',aggregate)
    refs=[]
    for seed in cfg['seeds']:
        for mode in ['soft','greedy','uniform']:
            rp=root/f'references_s{seed}'/mode/'evaluation.json'
            if rp.exists():refs.append(dict(seed=seed,mode=mode,**{k:read_json(rp)['metrics'][k] for k in ['macro_f1','accuracy','uar']}))
    csv_write('references.csv',refs)
    comparisons=[]
    for a,b in [('L_KD','U_KD'),('L_CE','U_CE'),('L_KD','L_CE'),('U_KD','U_CE')]:
        for seed in cfg['seeds']:
            if (a,seed) not in loaded or (b,seed) not in loaded:continue
            pa,pb=loaded[(a,seed)],loaded[(b,seed)]
            if not np.array_equal(pa['names'],pb['names']) or not np.array_equal(pa['y'],pb['y']):raise ValueError('Prediction order mismatch')
            stat=paired_actor_bootstrap(pa['y'],pa['prob'].argmax(1),pb['prob'].argmax(1),pa['actors'])
            ar=next(r for r in rows if r['variant']==a and r['seed']==seed);br=next(r for r in rows if r['variant']==b and r['seed']==seed)
            comparisons.append(dict(comparison=a+' minus '+b,seed=seed,f1_difference=ar['val_f1']-br['val_f1'],
                actor_equal_accuracy_difference=stat['actor_equal_accuracy_difference'],
                actor_accuracy_ci_low=stat['ci95'][0],actor_accuracy_ci_high=stat['ci95'][1]))
    csv_write('paired_comparisons.csv',comparisons)
    write_json(out/'status.json',dict(complete=not missing,smoke=suite['smoke'],completed=len(rows),expected=len(cfg['seeds'])*len(cfg['variants']),missing=missing,test_evaluated=False))
    lines=['# Hard readout round 1 — execution report','',
        '**SMOKE: engineering checks only.**' if suite['smoke'] else '**POST-TEST EXPLORATORY: train/validation only.**','',
        f'Completed {len(rows)}/{len(cfg["seeds"])*len(cfg["variants"])} runs. Test evaluated: NO.',
        'Fixed teacher and initialization: matching-seed R0 soft checkpoint. Four single-frame reads; full WavLM is already cached.',
        'Every condition trains all 10 epochs in full runs. Primary checkpoint: best native hard validation F1; also report final epoch. No early stopping.',
        'U = uniform temporal positions; L = learned straight-through Gumbel selector. KD = CE plus frozen-teacher KL. All students use dropout 0.', '',
        '| Variant | Seeds | Best val F1 (%) | Final val F1 (%) | Same-weight uniform F1 (%) | Random F1 (%) |',
        '|---|---:|---:|---:|---:|---:|']
    for r in aggregate:
        sd_text=f" ± {100*r['val_f1_sd']:.2f}" if r['n_seeds']>1 else ' (SD unavailable)'
        lines.append(f"| {r['variant']} | {r['n_seeds']} | {100*r['val_f1_mean']:.2f}{sd_text} | {100*r['final_f1_mean']:.2f} | {100*r['uniform_f1_mean']:.2f} | {100*r['random_f1_mean_mean']:.2f} |")
    lines += ['', '| Fixed R0 reference | Seeds | Validation F1 (%) |', '|---|---:|---:|']
    for mode in ['soft','greedy','uniform']:
        values=[r['macro_f1'] for r in refs if r['mode']==mode]
        if values:
            suffix=f' ± {100*np.std(values,ddof=1):.2f}' if len(values)>1 else ' (SD unavailable)'
            lines.append(f'| {mode} | {len(values)} | {100*np.mean(values):.2f}{suffix} |')
    lines += ['', 'Seed SD is across training seeds. Random controls use five independent single-trajectory inference seeds per checkpoint, not ensembles.',
              'CSV probability-scale metrics are fractions: 0.01 = 1 percentage point. Paired intervals are actor-equal ACCURACY intervals, not F1 intervals.', '',
              '## What to inspect',
              '1. L_KD minus L_CE and U_KD minus U_CE: does distillation help each selector?',
              '2. L_KD minus U_KD and L_CE minus U_CE: does learned selection help at the same read budget?',
              '3. Same-checkpoint uniform/random overrides: does the trained model actually use useful selected positions?',
              '4. R0 references in references_s*/ and final-epoch scores: how much soft/hard mismatch remains?',
              '5. Teacher KL, ECE/NLL, entropy and unique frame actions are diagnostics, not evidence of correctness by themselves.',
              '6. Do not tune against the old test or overwrite FINAL_SELECTION. Full runs still need multi-seed interpretation; smoke scores are not results.']
    if missing:lines += ['', 'INCOMPLETE: '+', '.join(missing)]
    (out/'RUN_REPORT.md').write_text('\n'.join(lines)+'\n')
    if rows:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, axes=plt.subplots(1,2,figsize=(11,4))
        for variant in cfg['variants']:
            histories=[]
            for seed in cfg['seeds']:
                p=root/f'{variant}_s{seed}'/'history.json'
                if p.exists():histories.append(read_json(p))
            if histories:
                length=min(len(h) for h in histories)
                a=np.array([[h[i]['val_macro_f1']*100 for i in range(length)] for h in histories]);x=np.arange(1,length+1)
                axes[0].plot(x,a.mean(0),label=variant)
                if len(a)>1:axes[0].fill_between(x,a.mean(0)-a.std(0,ddof=1),a.mean(0)+a.std(0,ddof=1),alpha=.1)
        axes[0].set(xlabel='Epoch',ylabel='Validation macro-F1 (%)');axes[0].legend()
        x=np.arange(len(aggregate));axes[1].bar(x,[100*r['val_f1_mean'] for r in aggregate],yerr=[100*(r['val_f1_sd'] or 0.) for r in aggregate],capsize=3)
        axes[1].set(xticks=x,xticklabels=[r['variant'] for r in aggregate],ylabel='Best validation macro-F1 (%)')
        fig.suptitle('SMOKE — not performance evidence' if suite['smoke'] else 'Round 1: validation only; post-test exploratory')
        fig.tight_layout();fig.savefig(out/'round1_validation.png',dpi=170);plt.close(fig)
    return dict(complete=not missing,completed=len(rows),missing=missing,report=str(out/'RUN_REPORT.md'))
