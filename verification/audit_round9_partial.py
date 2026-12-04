"""Audit a partial Round 9 archive without executing its packaged code.

Checks saved dual rows; cannot reconstruct full constraints without geometry.
"""
import argparse
import collections
import hashlib
import io
import json
import zipfile
from pathlib import Path
import numpy as np


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('archive', type=Path)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    root = Path(__file__).resolve().parents[1]
    with zipfile.ZipFile(a.archive) as z:
        assert z.testzip() is None
        prefix = 'runs/round9_full_constraints_v1/'
        read = lambda n: json.loads(z.read(prefix + n))
        p = read('protocol.json')
        sig = sha(json.dumps(p, sort_keys=True).encode())
        status = read('summary/status.json')
        assert not p['smoke'] and not p['inner_evaluated'] and not p['outer_evaluated'] and not p['test_evaluated']
        code_checked = []
        for name, expected in p['code_hashes'].items():
            assert sha((root / name).read_bytes()) == expected, name
            if name in z.namelist():
                assert sha(z.read(name)) == expected, name
            code_checked.append(name)
        assert json.loads((root / 'experiments/full_constraints_round9/expected_source.json').read_text())['round8_signature'] == p['round8_signature']
        rows = []
        geom_checked = 0
        for model, items in p['selected'].items():
            assert len({x['index'] for x in items}) == len(items)
            gp = model + '/geometry/complete.json'
            g = read(gp)
            assert g['protocol'] == sig
            assert sha(z.read(prefix + model + '/geometry/queries.npz')) == g['hashes']['queries.npz']
            geom_checked += 1
            for family, margin in [('original', .1), ('alternate', .1), ('weak_margin', .0001)]:
                for step in range(4):
                    path = model + f'/lp/{family}/step{step}/'
                    if prefix + path + 'result.json' not in z.namelist():
                        continue
                    r = read(path + 'result.json')
                    assert r['provenance'] == dict(protocol=sig, geometry_sha256=sha(z.read(prefix + gp)), case=dict(id=f'{family}/step{step}', family=family, alternate=family == 'alternate', margin=margin, step=step))
                    raw = z.read(prefix + path + 'witness.npz')
                    assert sha(raw) == r['witness_sha256']
                    with np.load(io.BytesIO(raw), allow_pickle=False) as w:
                        C, b, owner, lam, delta = [w[k].copy() for k in ['C', 'b', 'owner', 'multipliers', 'delta']]
                    n, radius = r['n_examples'], r['radius']
                    assert n == len(items) and radius == p['cfg']['radius']
                    assert C.shape == (len(b), r['dimension'])
                    assert all(np.isfinite(x).all() for x in [C, b, lam, delta])
                    assert lam.min() >= 0 and owner.min() >= 0 and owner.max() < n
                    assert np.bincount(owner, weights=lam, minlength=n).max() <= 1 / n + 1e-12
                    assert abs(delta).max() <= radius + 1e-10
                    # Explicit reductions avoid platform BLAS floating-point flag noise.
                    ctlam = np.einsum('ij,i->j', C, lam, optimize=False)
                    bound = -(b * lam).sum() - radius * abs(ctlam).sum()
                    guard = 1e-8 * (1 + abs(b * lam).sum() + radius * np.einsum('ij,i->j', abs(C), lam, optimize=False).sum())
                    assert np.isfinite(bound) and np.isfinite(guard)
                    lower = max(0., float(bound - guard))
                    assert abs(lower - r['lower']) < 1e-8
                    assert lower > p['cfg']['validation_tolerance']
                    assert r['classification'] == 'verified_infeasible_within_box'
                    assert r['lower'] <= r['upper'] + 1e-8
                    assert abs(r['gap'] - (r['upper'] - r['lower'])) < 1e-10
                    converged = r['gap'] <= p['cfg']['gap_absolute'] + p['cfg']['gap_relative'] * r['upper']
                    assert converged == r['converged']
                    assert r['upper'] <= min(r['rank']['mean_hinge'], r['source']['mean_hinge']) + 1e-10
                    rows.append(dict(model=model, family=family, step=step, lower=lower, upper=r['upper'], gap=r['gap'], converged=converged, stop_reason=r['stop_reason'], rank_hinge=r['rank']['mean_hinge'], source_hinge=r['source']['mean_hinge'], solver_seconds=sum(x['seconds'] for x in r['history'])))
        assert len(rows) == status['global_steps_completed']
        assert sum(x['converged'] for x in rows) == status['global_steps_converged']
        assert sum(x['family'] == 'original' for x in rows) == status['primary_steps_completed']
        assert geom_checked == status['geometry_completed']
        assert sum(map(len, p['selected'].values())) == status['eligible_model_clip_instances']
        family_stats = {}
        for family in ['original', 'alternate', 'weak_margin']:
            rr = [x for x in rows if x['family'] == family]
            family_stats[family] = dict(completed=len(rr), converged=sum(x['converged'] for x in rr), min_lower=min(x['lower'] for x in rr), max_gap=max(x['gap'] for x in rr), stop_reasons=dict(collections.Counter(x['stop_reason'] for x in rr)))
        original = [x for x in rows if x['family'] == 'original']
        report = dict(artifact_audit_pass=True, archive=str(a.archive), archive_sha256=sha(a.archive.read_bytes()), protocol_signature=sig, experiment_complete=status['complete'], code_files_checked=len(code_checked), geometry_metadata_checked=geom_checked, dual_certificates_recomputed=len(rows), convergence_flags_checked=len(rows), status=status, family_stats=family_stats, original_hinge_means={key:float(np.mean([x[key] for x in original])) for key in ['source_hinge', 'rank_hinge', 'lower', 'upper']}, completed_lp_solver_seconds=sum(x['solver_seconds'] for x in rows), rows=rows, limitations=['Dual feasibility and positive bounds recomputed from saved constraint rows; these rows were not independently reconstructed from raw audio/frame geometry.', 'Full geometry is omitted: full-scan upper bounds and convergence flags are internally checked, not independently re-scanned.', 'No core evidence or TRAIN replay exists in this partial archive; no new Accuracy/F1 or architecture-necessity conclusion.', 'Bounds concern fixed target paths and prescribed margins within a +/-1 coordinate box; not all parameter values or possible correct paths.'])
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(report, indent=2, allow_nan=False))
        print(json.dumps({k:v for k,v in report.items() if k not in ['rows','status']}, indent=2))


if __name__ == '__main__':
    main()
