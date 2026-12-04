"""Separate sampling variation, training-seed variation, and actor uncertainty."""
import csv
from pathlib import Path
import numpy as np
from speechlab.common import read_json, write_json, signature
from speechlab.metrics import metrics


def actor_interval(delta):
    """Conditional on the fitted models/draws; resampling unit is actor."""
    delta = np.asarray(delta, dtype=float)
    rng = np.random.default_rng(123)
    boot = delta[rng.integers(len(delta), size=(2000, len(delta)))].mean(1)
    return float(delta.mean()), np.quantile(boot, [.025, .975]).tolist()


def summarize(out):
    from experiments.inference_round3.run import tasks, load_completed
    out = Path(out)
    protocol = read_json(out / 'protocol.json'); work = tasks(protocol)
    sig = signature(protocol)
    groups = {}; missing = []; draw_rows = []; actor_rows = []
    reference_names = None
    for task in work:
        item = load_completed(out / task['name'], signature(dict(protocol=sig, task=task)))
        if item is None: missing.append(task['name']); continue
        with np.load(out / task['name'] / 'predictions.npz', allow_pickle=False) as f:
            a = {k: f[k].copy() for k in f.files}
        if reference_names is None: reference_names = a['names']
        if not np.array_equal(reference_names, a['names']): raise ValueError('Prediction order mismatch')
        key = (task['variant'], task['training_seed'], task['noise_scale'])
        groups.setdefault(key, []).append((item, a))
        draw_rows.append(dict(variant=key[0], training_seed=key[1], noise_scale=key[2], repeat=task['repeat'],
            sampling_seed=task['sampling_seed'], f1=item['metrics']['macro_f1'], accuracy=item['metrics']['accuracy'],
            nll=item['metrics']['nll'], quarters=item['diagnostics']['quarters'], unique_frames=item['diagnostics']['unique_frames']))
    out_summary = out / 'summary'; out_summary.mkdir(exist_ok=True)
    def save(name, rows):
        if not rows: return
        with open(out_summary / name, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    per_seed = []; actor_vectors = {}; correct_vectors = {}
    actor_ids = protocol['val_actors']
    for key, items in sorted(groups.items()):
        v, seed, scale = key
        required = 1 if scale == 0 else protocol['repeats']
        if len(items) != required: continue  # no silent mean over an unfinished block
        greedy_key = (v, seed, 0.)
        if greedy_key not in groups: continue
        greedy = groups[greedy_key][0][1]
        acc = []; f1 = []; nll = []; flip = []; action_change = []; quarters = []
        for item, a in items:
            pred = a['prob'].argmax(1); gp = greedy['prob'].argmax(1)
            acc.append(item['metrics']['accuracy']); f1.append(item['metrics']['macro_f1']); nll.append(item['metrics']['nll'])
            flip.append(float(np.mean(pred != gp))); action_change.append(float(np.mean(a['actions'] != greedy['actions'])))
            quarters.append(item['diagnostics']['quarters'])
        per_seed.append(dict(variant=v, training_seed=seed, noise_scale=scale, draws=len(items),
            f1_mean=float(np.mean(f1)), f1_sampling_sd=float(np.std(f1, ddof=1)) if len(f1)>1 else 0.,
            accuracy_mean=float(np.mean(acc)), nll_mean=float(np.mean(nll)), prediction_flip_vs_greedy=float(np.mean(flip)),
            action_change_vs_greedy=float(np.mean(action_change)), quarters_mean=float(np.mean(quarters))))
        correctness = np.stack([(a['prob'].argmax(1) == a['y']).astype(float) for _, a in items]).mean(0)
        correct_vectors[key] = correctness
        av = []
        for actor in actor_ids:
            m = greedy['actors'] == actor
            actor_metrics = [metrics(a['prob'][m], a['y'][m]) for _, a in items]
            amean = float(correctness[m].mean()); av.append(amean)
            actor_rows.append(dict(variant=v, training_seed=seed, noise_scale=scale, actor=actor, n=int(m.sum()), draws=len(items),
                accuracy_mean=amean, macro_f1_mean=float(np.mean([x['macro_f1'] for x in actor_metrics])),
                nll_mean=float(np.mean([x['nll'] for x in actor_metrics])),
                f1_sampling_sd=float(np.std([x['macro_f1'] for x in actor_metrics], ddof=1)) if len(items)>1 else 0.))
        actor_vectors[key] = np.array(av)
    aggregates = []; pairs = []; actor_agg = []
    for v in ['U_MORE', 'L_MORE', 'L_ALIGN', 'L_COVER']:
        scales = [0.] if v == 'U_MORE' else protocol['noise_scales']
        for scale in scales:
            rs = [r for r in per_seed if r['variant']==v and r['noise_scale']==scale]
            if len(rs) != len(protocol['training_seeds']): continue
            agg = dict(variant=v, noise_scale=scale, training_seeds=len(rs), draws_per_seed=rs[0]['draws'])
            for field in ['f1_mean', 'accuracy_mean', 'nll_mean', 'prediction_flip_vs_greedy', 'action_change_vs_greedy', 'quarters_mean']:
                vals = [r[field] for r in rs]
                agg[field] = float(np.mean(vals))
                if field == 'f1_mean': agg['f1_training_seed_sd'] = float(np.std(vals, ddof=1)) if len(vals)>1 else None
            agg['mean_f1_sampling_sd'] = float(np.mean([r['f1_sampling_sd'] for r in rs]))
            av = np.stack([actor_vectors[(v, seed, scale)] for seed in protocol['training_seeds']]).mean(0)
            agg['actor_equal_accuracy'] = float(av.mean()); agg['worst_actor_accuracy'] = float(av.min())
            aggregates.append(agg)
            for actor, value in zip(actor_ids, av):
                actor_agg.append(dict(variant=v, noise_scale=scale, actor=actor, accuracy_mean=float(value)))
            for ref_v, ref_scale, label in [(v, 0., 'same checkpoint greedy'), ('U_MORE', 0., 'uniform trained baseline')]:
                if v == ref_v and scale == ref_scale: continue
                if not all((ref_v, s, ref_scale) in actor_vectors for s in protocol['training_seeds']): continue
                ref = np.stack([actor_vectors[(ref_v, s, ref_scale)] for s in protocol['training_seeds']]).mean(0)
                delta, ci = actor_interval(av-ref)
                reference_f1 = np.mean([r['f1_mean'] for r in per_seed if r['variant']==ref_v and r['noise_scale']==ref_scale])
                pairs.append(dict(variant=v, noise_scale=scale, reference=label, reference_variant=ref_v,
                    mean_f1_difference=agg['f1_mean']-float(reference_f1), actor_equal_accuracy_difference=delta,
                    actor_accuracy_ci_low=ci[0], actor_accuracy_ci_high=ci[1], n_actors=len(actor_ids),
                    actors_improved=int(np.sum(av>ref+1e-12)), actors_declined=int(np.sum(av<ref-1e-12))))
    save('per_draw.csv', draw_rows); save('per_seed.csv', per_seed); save('aggregate.csv', aggregates)
    save('per_actor.csv', actor_rows); save('actor_aggregate.csv', actor_agg); save('paired_actor.csv', pairs)
    status = dict(complete=not missing, completed=len(work)-len(missing), expected=len(work),
                  smoke=protocol['smoke'], no_training=True, test_evaluated=False, missing=missing)
    write_json(out_summary / 'status.json', status)
    lines = ['# Frozen selector inference diagnosis', '',
        '**SMOKE: engineering check only.**' if protocol['smoke'] else '**POST-TEST EXPLORATORY: previously used validation actors only.**', '',
        f"Completed {status['completed']}/{status['expected']} evaluations. Frozen final checkpoints; no optimizer, gradients, training or test inference.",
        'Primary contrast: original noise amplitude 1 versus greedy on the same L_MORE checkpoint. Low-noise settings and other arms are secondary diagnostics.',
        'Each noisy draw is one independent single-trajectory inference pass. Metrics are averaged across draws; probabilities are NEVER ensembled.', '',
        '| Model | Noise amplitude | F1 mean (%) | SD across training seeds (pp) | Mean sampling SD (pp) | NLL | Prediction flips vs greedy (%) |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for r in aggregates:
        sd = '-' if r['f1_training_seed_sd'] is None else f"{100*r['f1_training_seed_sd']:.2f}"
        lines.append(f"| {r['variant']} | {r['noise_scale']:g} | {r['f1_mean']*100:.2f} | {sd} | {r['mean_f1_sampling_sd']*100:.2f} | {r['nll_mean']:.4f} | {100*r['prediction_flip_vs_greedy']:.2f} |")
    lines += ['', 'Interpretation limits:',
        '- Noisy L_MORE beating its own greedy evaluation supports a readout-mismatch contribution at frozen weights. Similar/worse noisy performance weakens that explanation for these checkpoints; it does not prove that training-time noise had no effect.',
        '- L_ALIGN/L_COVER worsening with noise indicates dependence on deterministic selections. It is not itself proof of emotion grounding.',
        '- Loss (expected per-draw NLL) and F1 need not move together; report both.',
        '- Actor intervals resample 9 actors, keeping paired models and utterances together. They are accuracy intervals, conditional on this fixed model/seed set; sampling repetitions do not create new independent actors.',
        '- Multiple noise settings are exploratory, without multiple-comparison correction. Do not select a winning setting and call this a new independent test result.',
        '- No new actors or folds have been trained. Speaker-disjoint validation is already present, but these actors were used for model selection.',
        '- Keep original M1 FINAL_SELECTION and old test unchanged.']
    if missing: lines += ['', 'INCOMPLETE: aggregate rows include only complete blocks; resume the same command.']
    (out_summary / 'RUN_REPORT.md').write_text('\n'.join(lines)+'\n')
    if aggregates:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
        colors = dict(U_MORE='#6b7280', L_MORE='#d97706', L_ALIGN='#2563eb', L_COVER='#059669')
        for v in colors:
            rs = sorted([r for r in aggregates if r['variant']==v], key=lambda x:x['noise_scale'])
            if not rs: continue
            if v=='U_MORE': axes[0].axhline(rs[0]['f1_mean']*100,color=colors[v],ls='--',label=v)
            else: axes[0].errorbar([r['noise_scale'] for r in rs],[r['f1_mean']*100 for r in rs],yerr=[(r['f1_training_seed_sd'] or 0)*100 for r in rs],marker='o',capsize=3,color=colors[v],label=v)
        labels = [f"{r['variant']} / {r['noise_scale']:g}" for r in aggregates]
        matrix = np.array([[next(x['accuracy_mean'] for x in actor_agg if x['variant']==r['variant'] and x['noise_scale']==r['noise_scale'] and x['actor']==a) for a in actor_ids] for r in aggregates])
        im = axes[1].imshow(matrix*100, aspect='auto', vmin=30, vmax=90, cmap='viridis')
        axes[1].set(yticks=np.arange(len(labels)),yticklabels=labels,xticks=np.arange(len(actor_ids)),xticklabels=actor_ids,title='Per-actor accuracy (%)')
        axes[1].tick_params(axis='x',rotation=60,labelsize=8); axes[1].tick_params(axis='y',labelsize=8)
        fig.colorbar(im,ax=axes[1])
        axes[0].set(xlabel='Gumbel noise amplitude (0 = greedy)',ylabel='Validation macro-F1 (%)',title='Frozen weights; single-trajectory metrics')
        axes[0].legend(fontsize=8);axes[0].grid(alpha=.2)
        fig.suptitle('SMOKE only' if protocol['smoke'] else 'Frozen inference / exploratory validation only')
        fig.tight_layout();fig.savefig(out_summary/'inference_diagnosis.png',dpi=160);plt.close(fig)
    return status
