#!/usr/bin/env bash
# Run from the existing cluster project. --check-only does not freeze or run test.
# Re-running reuses valid gain files and reruns evaluation from fixed checkpoints.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -f "$HERE/scripts/pipeline.sh" ]]; then
  cd "$HERE"
  HW4_RUNNER_REL="$(basename "${BASH_SOURCE[0]}")"
elif [[ -f "$HERE/../scripts/pipeline.sh" ]]; then
  cd "$HERE/.."
  HW4_RUNNER_REL="scripts/$(basename "${BASH_SOURCE[0]}")"
else
  echo 'Place this script in hw4-speech-lab or hw4-speech-lab/scripts.' >&2
  exit 2
fi
MODE="${1:-run}"
[[ "$MODE" == run || "$MODE" == --check-only ]] || { echo 'Usage: bash run_final_test.sh [--check-only]' >&2; exit 2; }
export HF_HOME="$PWD/cache/huggingface"
export HW4_AUDIO="${HW4_AUDIO:-$PWD/data/crema}"
export HW4_CACHE=cache/full HW4_RUNS=runs/full HW4_SEEDS='7 11 23' HW4_EVAL_SPLIT=test
export PYTHONUNBUFFERED=1
PYTHON="${HW4_PYTHON:-python}"

"$PYTHON" - "$MODE" <<'PY'
import json,sys
from pathlib import Path
import torch
from speechlab.common import digest,read_json,signature,write_json

models=['M1_mean','M2_attention','M3_slots','M4_evidence','A_whole','A_random_neg','A_contrast','A_k8','R0_recurrent','R1_reward','R2_reward_evidence']
seeds=[7,11,23]
chosen=Path('runs/full/M1_mean_s23/best.pt')
expected_sha='b26b184d25168c0019887b0fc0059c95bf00f07b9d09cc5d8435f6a1eba6c127'
expected_identity='00f36aa2b4433954cf913a651ac4ce5220ce7c57b8f6b604533126dc6087b799'
assert digest(chosen)==expected_sha,'Selected checkpoint differs from the audited validation archive.'
m=read_json('cache/full/manifest.json');p=read_json('cache/full/pca_info.json')
identity=signature(dict(config=m['config'],pca=p,rows=[(r['name'],r['audio_sha256']) for r in m['rows']]))
assert m['purpose']=='full' and identity==expected_identity,'Feature-cache identity changed.'
assert digest('cache/full/pca.npz')==p['sha256']
assert digest('configs/split.json')==m['config']['split_sha256']
test_rows=[r for r in m['rows'] if r['split']=='test']
assert len(test_rows)==1475 and len({r['actor'] for r in test_rows})==18
files={};source={}
for model in models:
    for seed in seeds:
        d=Path('runs/full')/f'{model}_s{seed}'
        info=read_json(d/'run_info.json')
        assert info['purpose']=='full' and info['cache_identity']==identity
        files[str(d/'best.pt')]=digest(d/'best.pt')
        for name,sha in info['code_hashes'].items():
            assert digest(name)==sha,f'Training/evaluation source changed: {name}'
            source[name]=sha
assert {str(p) for p in Path('runs/full').glob('*/best.pt')}==set(files),'Unexpected or missing trained model.'
for seed in seeds:
    for model in ['B','C']:
        name=f'assets/baselines/{model}_s{seed}.pt';files[name]=digest(name)
name='assets/baselines/features_K8.npz';files[name]=digest(name)
protocol=dict(cache_identity=identity,checkpoint_hashes=files,source_hashes=source,
              seeds=seeds,models=['M0_B','M0_C']+models+['R0_hard'],n=1475,
              deployment_checkpoint=str(chosen),deployment_checkpoint_sha256=expected_sha,
              decision_rule='Highest three-seed mean validation macro-F1 family; median validation-F1 seed within M1. No model reselection or training after test.')
sel=Path('runs/full/FINAL_SELECTION.json');lock=Path('runs/full/FINAL_TEST_PROTOCOL.json')
if sel.exists():
    old=read_json(sel)
    assert old['checkpoint']==str(chosen) and old['checkpoint_sha256']==expected_sha,'A different selection is already frozen; preserve it and inspect before proceeding.'
if lock.exists():assert read_json(lock)==protocol,'The frozen test protocol or weights changed.'
print('Preflight passed: 33 trained checkpoints; 14 evaluation conditions x 3 seeds; 1475 test clips / 18 actors.')
print('Selected deployment checkpoint:',chosen)
print('CUDA available:',torch.cuda.is_available())
if sys.argv[1]=='--check-only':
    print('CHECK ONLY: no selection was written and no test evaluation was run.');sys.exit(0)
assert torch.cuda.is_available(),'Reconnect to a GPU allocation and rerun this script.'
for r in test_rows:
    for folder in ['frames','evidence']:
        assert (Path('cache/full')/folder/(r['name']+'.npz')).is_file(),f'Missing {folder} for {r["name"]}'
if not sel.exists():
    import subprocess
    subprocess.run([sys.executable,'scripts/freeze_selection.py','--runs','runs/full','--checkpoint',str(chosen),
                    '--reason',protocol['decision_rule']],check=True)
if not lock.exists():write_json(lock,protocol)
print('Selection and test protocol recorded. Training will not run.')
PY

if [[ "$MODE" == --check-only ]]; then exit 0; fi
mkdir -p logs
HW4_TEST_STAMP="$(date +%Y%m%d_%H%M%S)"

# A disconnect can truncate a gain NPZ. Preserve damaged files outside the cache,
# then let the original gain command regenerate only absent files.
"$PYTHON" - "$HW4_TEST_STAMP" <<'PY'
import json,sys,zipfile
from pathlib import Path
import numpy as np
cache=Path('cache/full');backup=Path('runs/interrupted')/('test_gain_'+sys.argv[1])
rows=[r for r in json.loads((cache/'manifest.json').read_text())['rows'] if r['split']=='test']
valid=0
for r in rows:
    for db in [0,-6,6]:
        p=cache/f'gain_{db}'/(r['name']+'.npz')
        if not p.exists():continue
        try:
            with zipfile.ZipFile(p) as z:
                if z.testzip() is not None:raise ValueError('CRC failure')
            with np.load(p,allow_pickle=False) as d:
                assert {'h','times','acoustic','peak'}<=set(d.files)
                assert len(d['h'])==len(d['times']) and len(d['h'])>0
                assert np.isfinite(d['h']).all() and np.isfinite(d['acoustic']).all()
            valid+=1
        except (OSError,ValueError,EOFError,zipfile.BadZipFile,AssertionError):
            dest=backup/p.parent.name/p.name;dest.parent.mkdir(parents=True,exist_ok=True)
            p.rename(dest);print('Preserved incomplete gain file:',dest)
print('Reusable test gain files:',valid,'/',3*len(rows))
PY

bash scripts/pipeline.sh gain 2>&1 | tee "logs/gain_test_${HW4_TEST_STAMP}.log"
bash scripts/pipeline.sh evaluate 2>&1 | tee "logs/evaluate_test_${HW4_TEST_STAMP}.log"
bash scripts/pipeline.sh summarize 2>&1 | tee "logs/summarize_test_${HW4_TEST_STAMP}.log"

"$PYTHON" - <<'PY'
import json
from pathlib import Path
import numpy as np
from speechlab.common import read_json,write_json
from speechlab.metrics import metrics
p=read_json('runs/full/FINAL_TEST_PROTOCOL.json')
expected={f'{m}_s{s}' for m in p['models'] for s in p['seeds']}
paths=list(Path('runs/full').glob('*/eval_test/evaluation.json'))
assert {f.parents[1].name for f in paths}==expected
rows=[r for r in read_json('cache/full/manifest.json')['rows'] if r['split']=='test']
for f in paths:
    d=read_json(f)
    assert d['purpose']=='full' and d['split']=='test' and d['cache_identity']==p['cache_identity']
    assert d['metrics']['n']==1475 and set(d['gain'] or {})=={'-6','6'}
    assert all(v['n']==1475 for v in d['gain'].values())
    with np.load(f.parent/'predictions.npz',allow_pickle=False) as pr:
        for key,src in [('names','name'),('y','y'),('actors','actor')]:
            assert np.array_equal(pr[key],np.array([r[src] for r in rows]))
        assert pr['prob'].shape==(1475,6) and np.isfinite(pr['prob']).all()
        assert np.allclose(pr['prob'].sum(1),1,atol=1e-6)
        recomputed=metrics(pr['prob'],pr['y'])
    for key in ['accuracy','macro_f1','uar','ece_10_bins','nll']:
        assert np.isclose(recomputed[key],d['metrics'][key],rtol=1e-6,atol=1e-7)
selected=read_json('runs/full/M1_mean_s23/eval_test/evaluation.json')
write_json('reports/test_full/FINAL_TEST_CHECK.json',dict(status='passed',evaluations=42,n=1475,actors=18,
    deployment_checkpoint=p['deployment_checkpoint'],deployment_metrics=selected['metrics']))
print('FINAL TEST CHECK PASSED: 42 evaluations, each with 1475 clips and both gain conditions.')
print('Fixed deployment model (M1 seed 23):',selected['metrics'])
PY

RESULTS_ZIP="hw4-final-test-results-${HW4_TEST_STAMP}.zip"
zip -rq "$RESULTS_ZIP" \
  "$HW4_RUNNER_REL" \
  reports/test_full reports/val_full runs/full logs configs \
  speechlab scripts vendor requirements.txt app.py \
  cache/full/manifest.json cache/full/extract_config.json \
  cache/full/pca.npz cache/full/pca_info.json cache/full/evidence_audit.json \
  cache/full/gain_val_info.json cache/full/gain_test_info.json \
  -x '*/__pycache__/*' '*.pyc'
unzip -t "$RESULTS_ZIP" > "logs/package_test_${HW4_TEST_STAMP}.log"
tail -n 1 "logs/package_test_${HW4_TEST_STAMP}.log"
ls -lh "$RESULTS_ZIP"
echo "DONE. Download this ZIP from Jupyter: $RESULTS_ZIP"
