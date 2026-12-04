"""Audit uploaded round-two artifacts without training or test inference."""
import csv
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from speechlab.common import read_json, write_json, digest, signature
from speechlab.metrics import metrics, paired_actor_bootstrap

IMP = ROOT / 'verification/imports/round2_20261127_141605'
R = IMP / 'runs/round2_selector_v1'
R1 = ROOT / 'verification/imports/round1_20261127_130423/runs/round1_hard_v1'
S = read_json(R / 'suite.json')
CFG = S['config']
VS = CFG['variants']
SEEDS = CFG['seeds']
rows = [r for r in read_json(ROOT / 'cache/full/manifest.json')['rows'] if r['split'] == 'val']
names = np.array([r['name'] for r in rows])
y = np.array([r['y'] for r in rows])
actors = np.array([r['actor'] for r in rows])
assert len(rows) == 732 and len(set(actors)) == 9
assert SEEDS == [7, 11, 23] and CFG['additional_epochs'] == 20 and CFG['anneal_epochs'] == 10
assert not S['smoke'] and not S['test_evaluated']

def equal(a, b, label, tol=2e-6):
    if isinstance(a, dict):
        assert set(a) == set(b), label
        for k in a: equal(a[k], b[k], label + '/' + k, tol)
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), label
        for j, (x, z) in enumerate(zip(a, b)): equal(x, z, label + '/' + str(j), tol)
    elif isinstance(a, (float, int, np.number)):
        assert abs(a - b) <= tol, (label, a, b)
    else:
        assert a == b, (label, a, b)

P = {}
for f in sorted(R.rglob('predictions.npz')):
    with np.load(f, allow_pickle=False) as a: p = {k: a[k].copy() for k in a.files}
    for key, reference in [('names', names), ('y', y), ('actors', actors)]:
        assert np.array_equal(p[key], reference), (f, key)
    prob = p['prob']
    assert prob.shape == (732, 6) and np.isfinite(prob).all() and (prob >= 0).all()
    np.testing.assert_allclose(prob.sum(1), 1, atol=2e-6)
    ev = read_json(f.parent / 'evaluation.json')
    equal(metrics(prob, y), ev['metrics'], str(f))
    a, n = p['actions'], p['lengths']
    assert a.shape == (732, 4) and (a >= 0).all() and (a < n[:, None]).all()
    bins = np.stack([np.searchsorted(np.arange(1, 4) * l // 4, z, side='right') for z, l in zip(a, n)])
    computed = dict(mean_unique_actions=float(np.mean([len(set(z)) for z in a])),
                    mean_quarters_covered=float(np.mean([len(set(z)) for z in bins])),
                    mean_time_span_fraction=float(np.mean((a.max(1) - a.min(1)) / n)))
    for k, v in computed.items(): equal(v, ev['diagnostics'][k], str(f) + k)
    if f.parent.parent.name.startswith('L_COVER') and not f.parent.name.startswith('control_uniform'):
        assert np.array_equal(bins, np.broadcast_to(np.arange(4), bins.shape)), f
    P[str(f.parent.relative_to(R))] = p

audit = read_json(R / 'data_audit.json')
equal(audit, read_json(R1 / 'data_audit.json'), 'data audit unchanged')
assert len(audit['frame_hashes']) == 5967
assert signature(audit['frame_hashes']) == S['feature_fingerprint']
for path, sha in S['code_hashes'].items():
    assert digest(ROOT / path) == sha, path
    if (IMP / path).exists(): assert digest(IMP / path) == sha, path
for name, parent in S['parents'].items():
    assert parent['source_epoch'] == 10
    assert digest(R1 / name / 'best.pt') == parent['best_sha256']
    equal(parent['original_config'], read_json(R1 / name / 'config.json'), 'parent config')

per = []
curves = {}
controls = []
checkpoint_hashes = {}
for seed in SEEDS:
    for v in VS:
        name = f'{v}_s{seed}'
        d = R / name
        info = read_json(d / 'run_info.json')
        config = read_json(d / 'config.json')
        history = read_json(d / 'history.json')
        parent_name = ('U_CE' if v == 'U_MORE' else 'L_CE') + f'_s{seed}'
        assert info['complete'] and info['source_unchanged'] and not info['smoke'] and not info['test_evaluated']
        assert info['parent_epoch'] == 10 and info['additional_epochs'] == 20 and info['final_epoch'] == 30
        equal(config['parent'], S['parents'][parent_name], 'parent')
        equal(config['config'], CFG, 'config')
        equal(config['code_hashes'], S['code_hashes'], 'code hashes')
        assert config['feature_fingerprint'] == S['feature_fingerprint']
        assert [h['epoch'] for h in history] == list(range(11, 31))
        assert [h['additional_epoch'] for h in history] == list(range(1, 21))
        for j, h in enumerate(history):
            expected_noise = 0 if v == 'U_MORE' else 1 if v == 'L_MORE' else max(0, 1 - j / 9)
            equal(h['noise_scale'], expected_noise, 'noise')
            equal(h['tau'], .5, 'tau')
        evs = {ep: read_json(d / ('val_' + ep) / 'evaluation.json') for ep in ['initial', 'final', 'best']}
        candidates = [(10, evs['initial']['metrics']['macro_f1'])] + [(h['epoch'], h['val_macro_f1']) for h in history]
        be, bf = max(candidates, key=lambda t: (t[1], -t[0]))
        assert be == info['best_epoch']
        equal(bf, evs['best']['metrics']['macro_f1'], 'best F1')
        equal(history[-1]['val_macro_f1'], evs['final']['metrics']['macro_f1'], 'final F1')
        if v != 'L_COVER':
            with np.load(R1 / parent_name / 'val_final/predictions.npz') as old:
                np.testing.assert_allclose(P[name + '/val_initial']['prob'], old['prob'], atol=1e-6, rtol=1e-5)
                assert np.array_equal(P[name + '/val_initial']['actions'], old['actions'])
        for ep in ['final', 'best']:
            sha = digest(d / (ep + '.pt'))
            assert sha == info[ep + '_sha256']
            checkpoint_hashes[name + '/' + ep] = sha
            c = read_json(d / ('controls_' + ep + '.json'))
            equal(c['uniform'], read_json(d / ('control_uniform_' + ep) / 'evaluation.json'), 'uniform control')
            vals = []
            for item in c['random']:
                ref = read_json(d / f"control_random_{ep}_{item['seed']}" / 'evaluation.json')
                equal({k: z for k, z in item.items() if k != 'seed'}, ref, 'random control')
                vals.append(ref['metrics']['macro_f1'])
            equal(c['random_f1_mean'], np.mean(vals), 'random mean')
            equal(c['random_f1_sd'], np.std(vals, ddof=1), 'random SD')
            a, b = P[name + '/val_' + ep], P[name + '/control_uniform_' + ep]
            stat = paired_actor_bootstrap(y, a['prob'].argmax(1), b['prob'].argmax(1), actors)
            equal(stat, c['native_vs_uniform'], 'native control interval', 1e-10)
            controls.append(dict(run=name, endpoint=ep, **stat))
        c = read_json(d / 'controls_final.json')
        m, diag = evs['final']['metrics'], evs['final']['diagnostics']
        r = dict(variant=v, seed=seed, initial_f1=evs['initial']['metrics']['macro_f1'], final_f1=m['macro_f1'], best_f1=bf,
                 best_epoch=be, final_epoch=30, final_accuracy=m['accuracy'], final_nll=m['nll'], final_ece=m['ece_10_bins'],
                 uniform_f1=c['uniform']['metrics']['macro_f1'], matched_random_f1=c['random_f1_mean'],
                 quarters=diag['mean_quarters_covered'], unique_frames=diag['mean_unique_actions'], span=diag['mean_time_span_fraction'],
                 entropy=diag['entropy_over_allowed_frames'], score_gap=diag['mean_top1_top2_score_gap'])
        per.append(r)
        curves[name] = history

for original in csv.DictReader(open(R / 'summary/per_seed.csv')):
    r = next(z for z in per if z['variant'] == original['variant'] and z['seed'] == int(original['seed']))
    for k, v in r.items(): equal(v, original[k] if isinstance(v, str) else float(original[k]), 'per-seed ' + k)

aggregate = []
for original in csv.DictReader(open(R / 'summary/aggregate.csv')):
    group = [r for r in per if r['variant'] == original['variant']]
    z = dict(variant=original['variant'], n_seeds=3)
    assert int(original['n_seeds']) == 3
    for k in original:
        if k in ['variant', 'n_seeds']: continue
        field, typ = k.rsplit('_', 1)
        values = [r[field] for r in group]
        z[k] = float(np.mean(values) if typ == 'mean' else np.std(values, ddof=1))
        equal(z[k], float(original[k]), 'aggregate ' + k)
    aggregate.append(z)

pairs = []
for r in csv.DictReader(open(R / 'summary/paired_final.csv')):
    a, b = r['comparison'].split(' minus ')
    seed = int(r['seed'])
    pa, pb = P[f'{a}_s{seed}/val_final'], P[f'{b}_s{seed}/val_final']
    stat = paired_actor_bootstrap(y, pa['prob'].argmax(1), pb['prob'].argmax(1), actors)
    equal(float(r['actor_accuracy_difference']), stat['actor_equal_accuracy_difference'], 'pair delta', 1e-10)
    equal([float(r['actor_accuracy_ci_low']), float(r['actor_accuracy_ci_high'])], stat['ci95'], 'pair CI', 1e-10)
    delta = metrics(pa['prob'], y)['macro_f1'] - metrics(pb['prob'], y)['macro_f1']
    equal(float(r['final_f1_difference']), delta, 'pair F1')
    pairs.append(dict(comparison=r['comparison'], seed=seed, f1_difference=delta, **stat))

details = {}
for v in VS:
    group = [r for r in per if r['variant'] == v]
    h = [curves[f'{v}_s{s}'] for s in SEEDS]
    p = [P[f'{v}_s{s}/val_final'] for s in SEEDS]
    details[v] = dict(
        final_minus_initial=float(np.mean([r['final_f1'] - r['initial_f1'] for r in group])),
        best_minus_final=float(np.mean([r['best_f1'] - r['final_f1'] for r in group])),
        best_epochs=[r['best_epoch'] for r in group],
        mean_epoch_20={k: float(np.mean([x[9][k] for x in h])) for k in ['ce', 'val_macro_f1', 'val_nll']},
        mean_epoch_30={k: float(np.mean([x[-1][k] for x in h])) for k in ['ce', 'val_macro_f1', 'val_nll']},
        recall_mean={label: float(np.mean([metrics(x['prob'], y)['recall'][label] for x in p])) for label in ['ANG', 'DIS', 'FEA', 'HAP', 'NEU', 'SAD']},
        actor_accuracy_mean={a: float(np.mean([(x['prob'].argmax(1)[actors == a] == y[actors == a]).mean() for x in p])) for a in np.unique(actors)},
    )

result = dict(status='PASS', zip_sha256=digest('/Users/georgia/Downloads/hw4-round2-selector-results-20261127_141605UTC.zip'),
              n_runs=12, n_added_epochs=240, n_prediction_sets_recomputed=len(P), n_val=732, n_val_actors=9,
              source_matches_release=True, original_round1_parents_match=True, data_hash_manifest_unchanged=True,
              checkpoint_sha256=checkpoint_hashes, per_seed=per, aggregate=aggregate, pairs=pairs, control_intervals=controls, details=details,
              limits='Recomputed metrics and intervals from saved GPU predictions; no checkpoint inference replay. Remote last.pt optimizer contents and training frame files are not included. Data hash manifest and code checked against prior audited artifacts. All results are post-test exploratory validation results, not fresh test estimates.')
write_json(ROOT / 'verification/round2_audit.json', result)
print('PASS:', len(P), 'prediction sets, 24 checkpoints, 240 added epochs, all summary fields and paired intervals.')
for r in aggregate:
    print(r['variant'], {k: round(r[k] * 100, 3) for k in ['initial_f1_mean', 'final_f1_mean', 'best_f1_mean', 'uniform_f1_mean', 'matched_random_f1_mean']})
print('DETAILS', json.dumps(details, indent=2))

# Standalone scientific plot: all figures use saved GPU results only.
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
colors = dict(U_MORE='#6b7280', L_MORE='#d97706', L_ALIGN='#2563eb', L_COVER='#059669')
fig, ax = plt.subplots(2, 2, figsize=(12, 8.5))
for v in VS:
    h = [curves[f'{v}_s{s}'] for s in SEEDS]
    x = np.arange(11, 31)
    vals = np.array([[z['val_macro_f1'] * 100 for z in hh] for hh in h])
    ax[0, 0].plot(x, vals.mean(0), color=colors[v], label=v)
    ax[0, 0].fill_between(x, vals.mean(0)-vals.std(0, ddof=1), vals.mean(0)+vals.std(0, ddof=1), color=colors[v], alpha=.08)
    ax[1, 1].plot(x, np.mean([[z['val_nll'] for z in hh] for hh in h], axis=0), color=colors[v], label=v)
ax[0, 0].axvline(20, color='#aaa', ls=':', lw=1)
ax[0, 0].set(title='Learning curves: mean +/- seed SD', xlabel='Total training epoch', ylabel='Validation macro-F1 (%)')
ax[0, 0].legend(fontsize=9)
x = np.arange(4)
for i, r in enumerate(aggregate):
    ax[0, 1].errorbar(i, r['final_f1_mean']*100, yerr=r['final_f1_sd']*100, fmt='o', color=colors[r['variant']], capsize=5, ms=7)
    ax[0, 1].scatter(i+.16, r['best_f1_mean']*100, marker='D', facecolors='none', edgecolors=colors[r['variant']], s=38)
    ax[0, 1].annotate(f"{r['final_f1_mean']*100:.2f}", (i, r['final_f1_mean']*100), xytext=(0,-18), textcoords='offset points', ha='center', fontsize=9)
ax[0, 1].set(xticks=x, xticklabels=VS, ylabel='Validation macro-F1 (%)', title='Primary: epoch 30 (filled); best epoch (hollow)', ylim=(56, 66), xlim=(-.45, 3.55))
comparisons = [('L_ALIGN', 'L_MORE'), ('L_COVER', 'L_ALIGN'), ('L_ALIGN', 'U_MORE'), ('L_COVER', 'U_MORE')]
for j, seed in enumerate(SEEDS):
    deltas = [next(z['f1_difference']*100 for z in pairs if z['comparison']==a+' minus '+b and z['seed']==seed) for a,b in comparisons]
    ax[1, 0].scatter(np.arange(4)+(j-1)*.15, deltas, label=f'Seed {seed}', s=40)
ax[1, 0].axhline(0, color='#666', lw=1)
ax[1, 0].set(xticks=np.arange(4), xticklabels=['ALIGN - MORE', 'COVER - ALIGN', 'ALIGN - U', 'COVER - U'], ylabel='Epoch-30 F1 difference (percentage points)', title='Matched-seed comparisons')
ax[1, 0].tick_params(axis='x', labelsize=9)
ax[1, 0].legend(fontsize=9)
ax[1, 1].set(title='Validation loss: later training is not always better', xlabel='Total training epoch', ylabel='Validation negative log-likelihood')
for a in ax.flat:
    a.spines[['top', 'right']].set_visible(False)
    a.grid(axis='y', alpha=.15)
fig.suptitle('Round 2 selector diagnosis | 732 validation recordings, 9 actors, 3 seeds', fontsize=14)
fig.text(.5,.014,'Post-test exploratory validation only. Seed SD is not a confidence interval. No new test evaluation.',ha='center',fontsize=10)
fig.tight_layout(rect=(0,.04,1,.96))
fig.savefig(ROOT / 'verification/round2_analysis.png', dpi=170)
plt.close(fig)
