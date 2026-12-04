"""Frozen-checkpoint, validation-only selector-noise audit. Never trains a model."""
import argparse
import datetime
import fcntl
import json
import os
from pathlib import Path
import sys
import time
import zipfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / 'cache/matplotlib'))
import numpy as np
import torch
from torch.utils.data import DataLoader
from speechlab.common import read_json, write_json, digest, signature, versions
from speechlab.metrics import metrics
from speechlab.models import SpeechModel
from experiments.hard_readout_round1.data import Frames, collate
from experiments.selector_round2.model import forward

HERE = Path(__file__).resolve().parent
VARIANTS = ['U_MORE', 'L_MORE', 'L_ALIGN', 'L_COVER']


def source_hashes():
    paths = list(HERE.glob('*.py'))
    paths += [ROOT / p for p in read_json(HERE / 'base_contract.json')]
    return {str(p.relative_to(ROOT)): digest(p) for p in sorted(paths)}


def task_name(variant, seed, scale, repeat):
    label = format(scale, '.2f').replace('.', 'p')
    return f'{variant}_s{seed}/noise_{label}/draw_{repeat:02d}'


def tasks(protocol):
    result = []
    for seed in protocol['training_seeds']:
        for variant in VARIANTS:
            scales = [0.] if variant == 'U_MORE' else protocol['noise_scales']
            for scale in scales:
                for repeat in range(1 if scale == 0 else protocol['repeats']):
                    result.append(dict(variant=variant, training_seed=seed, noise_scale=scale,
                                       repeat=repeat, sampling_seed=1001 + repeat,
                                       name=task_name(variant, seed, scale, repeat)))
    return result


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    write_json(temporary, value)
    temporary.replace(path)


def load_completed(folder, expected_signature):
    folder = Path(folder)
    marker = folder / 'evaluation.json'
    if not marker.exists(): return None
    item = read_json(marker)
    if item['signature'] != expected_signature:
        raise ValueError('Evaluation protocol changed: ' + str(folder))
    if not (folder / 'predictions.npz').exists() or digest(folder / 'predictions.npz') != item['prediction_sha256']:
        raise ValueError('Saved predictions hash mismatch: ' + str(folder))
    return item


@torch.inference_mode()
def evaluate(model, loader, device, variant, scale, sampling_seed):
    # model.eval is independent of forward(training=True): the latter only
    # chooses the original Gumbel hard sampler. Autograd is disabled throughout.
    model.eval()
    torch.manual_seed(sampling_seed)
    if device.type == 'cuda': torch.cuda.manual_seed_all(sampling_seed)
    probs, actions, lengths, ys, names, actors = [], [], [], [], [], []
    entropy, gaps = [], []
    start = time.perf_counter()
    for batch in loader:
        h = batch['h'].to(device)
        mask = batch['mask'].to(device)
        result = forward(model, h, mask, variant, training=(scale > 0), noise_scale=scale, tau=.5)
        probs.append(result['logits'].softmax(-1).cpu().numpy())
        actions.append(result['actions'].cpu().numpy())
        lengths.extend(mask.sum(-1).cpu().tolist())
        ys.extend(batch['y'].tolist()); names.extend(batch['names']); actors.extend(batch['actors'])
        entropy.extend(result['entropy'].flatten().cpu().tolist())
        gaps.extend(result['score_gap'].flatten().cpu().tolist())
    a = dict(prob=np.concatenate(probs), actions=np.concatenate(actions), lengths=np.array(lengths),
             y=np.array(ys), names=np.array(names), actors=np.array(actors))
    bins = [np.searchsorted(np.arange(1, 4) * n // 4, choices, side='right')
            for choices, n in zip(a['actions'], a['lengths'])]
    diag = dict(quarters=float(np.mean([len(set(b)) for b in bins])),
                unique_frames=float(np.mean([len(set(b)) for b in a['actions']])),
                span=float(np.mean(np.ptp(a['actions'], axis=1) / a['lengths'])),
                entropy_over_candidate_frames=float(np.mean(entropy)), mean_score_gap=float(np.mean(gaps)))
    return dict(metrics=metrics(a['prob'], a['y']), diagnostics=diag, seconds=time.perf_counter()-start), a


def greedy_reference(arrays, source_dir, tolerance=1e-5):
    with np.load(source_dir / 'val_final/predictions.npz', allow_pickle=False) as f:
        idx = {str(n): i for i, n in enumerate(f['names'])}
        order = np.array([idx[str(n)] for n in arrays['names']])
        if not np.array_equal(arrays['y'], f['y'][order]): raise ValueError('Reference labels differ')
        if not np.array_equal(arrays['actors'], f['actors'][order]): raise ValueError('Reference actors differ')
        a0, p0 = f['actions'][order], f['prob'][order]
    stat = dict(action_agreement=float(np.mean(arrays['actions'] == a0)),
                prediction_agreement=float(np.mean(arrays['prob'].argmax(1) == p0.argmax(1))),
                max_probability_difference=float(np.max(abs(arrays['prob'] - p0))))
    # Different batching (smoke) is allowed numerically, but no hard decisions
    # may change. Full protocol uses the original batch size of 32.
    if not np.array_equal(arrays['actions'], a0) or not np.array_equal(arrays['prob'].argmax(1), p0.argmax(1)) or stat['max_probability_difference'] > tolerance:
        raise ValueError('Greedy replay differs from original checkpoint evaluation; keep this error and inspect environment: ' + json.dumps(stat))
    return stat


def build_protocol(args):
    source = Path(args.source).resolve()
    suite = read_json(source / 'suite.json')
    data = Frames(args.cache, 'val', args.smoke)
    original_audit = read_json(source / 'data_audit.json')
    manifest = read_json(Path(args.cache) / 'manifest.json')
    train_actors = sorted({r['actor'] for r in manifest['rows'] if r['split'] == 'train'})
    val_actors = sorted({r['actor'] for r in data.rows})
    if set(train_actors) & set(val_actors): raise ValueError('Train/validation actor overlap')
    if data.identity != suite['cache_identity']: raise ValueError('Cache/PCA identity mismatch')
    for rel, sha in read_json(HERE / 'base_contract.json').items():
        if digest(ROOT / rel) != sha: raise ValueError('Base source changed: ' + rel)
    for row in data.rows:
        path = Path(args.cache) / 'frames' / (row['name'] + '.npz')
        if digest(path) != original_audit['frame_hashes'][row['name']]:
            raise ValueError('Validation feature hash mismatch: ' + row['name'])
    # Warm/cache validation features only, never load training or test frames.
    for i in range(len(data)): data.read(i)
    seeds = [23] if args.smoke else [7, 11, 23]
    expected = read_json(HERE / 'expected_source.json')
    checkpoints = {}
    for seed in seeds:
        for variant in VARIANTS:
            name = f'{variant}_s{seed}'; d = source / name
            info = read_json(d / 'run_info.json')
            cfg = read_json(d / 'config.json')
            if not info['complete'] or info['test_evaluated']: raise ValueError('Invalid source run')
            sha = digest(d / 'final.pt')
            if sha != info['final_sha256']: raise ValueError('Checkpoint hash mismatch')
            if str(torch.__version__) != cfg['torch_version']:
                raise ValueError('Use the original round-two PyTorch environment: ' + cfg['torch_version'])
            if not args.smoke and (suite['smoke'] or info['final_epoch'] != 30 or sha != expected[name]):
                raise ValueError('Full inference requires the audited epoch-30 model: ' + name)
            checkpoints[name] = dict(sha256=sha, epoch=info['final_epoch'])
    protocol = dict(version='frozen_inference_round3_v1', smoke=args.smoke, endpoint='final',
        training_seeds=seeds, noise_scales=[0., .1, 1.] if args.smoke else [0., .1, .3, 1.],
        repeats=3 if args.smoke else 20, batch_size=32, backward_tau=.5,
        sampling_seeds=list(range(1001, 1004 if args.smoke else 1021)),
        n_val=len(data), val_actors=val_actors, train_actors=train_actors, cache_identity=data.identity,
        checkpoints=checkpoints, source_suite_sha256=digest(source / 'suite.json'), code_hashes=source_hashes(),
        device=args.device, torch_version=str(torch.__version__),
        source_reference='Original round-two val_final predictions, replay checked before noisy evaluation',
        primary_comparison='Noise 1 vs greedy, same L_MORE checkpoint. Low noise and other arms are secondary diagnostics.',
        actor_analysis='Previously used validation actors; conditional paired actor bootstrap, not independent external generalization.',
        no_training=True, no_probability_ensemble=True, test_evaluated=False)
    return protocol, data


def run_evaluations(args, protocol, data, stop_after=None):
    out, source = Path(args.out).resolve(), Path(args.source).resolve()
    loader = DataLoader(data, batch_size=32, shuffle=False, collate_fn=collate, num_workers=0)
    work = tasks(protocol)
    sig = signature(protocol)
    started = time.perf_counter(); computed = 0; replay = {}; current = None; model = None
    old_replay = read_json(out / 'greedy_replay.json') if (out / 'greedy_replay.json').exists() else {}
    replay.update(old_replay)
    for i, task in enumerate(work):
        folder = out / task['name']; expected = signature(dict(protocol=sig, task=task))
        if load_completed(folder, expected) is not None: continue
        if time.perf_counter()-started >= args.max_minutes*60 or (stop_after is not None and computed >= stop_after):
            print('TIME/TEST LIMIT: saved completed evaluations; rerun unchanged command to continue.', flush=True)
            break
        name = f"{task['variant']}_s{task['training_seed']}"
        if name != current:
            ckpt = torch.load(source / name / 'final.pt', map_location='cpu', weights_only=False)
            model = SpeechModel(**ckpt['model_kwargs']).to(args.device)
            model.load_state_dict(ckpt['student_state']); model.eval()
            for parameter in model.parameters(): parameter.requires_grad_(False)
            current = name
        result, arrays = evaluate(model, loader, torch.device(args.device), task['variant'], task['noise_scale'], task['sampling_seed'])
        if task['noise_scale'] == 0:
            replay[name] = greedy_reference(arrays, source / name)
            atomic_json(out / 'greedy_replay.json', replay)
        elif name not in replay:
            raise ValueError('Greedy reference must pass first')
        folder.mkdir(parents=True, exist_ok=True)
        temp = folder / 'predictions.npz.tmp'
        with open(temp, 'wb') as f: np.savez_compressed(f, **arrays)
        temp.replace(folder / 'predictions.npz')
        result.update(task=task, signature=expected, prediction_sha256=digest(folder / 'predictions.npz'))
        atomic_json(folder / 'evaluation.json', result)
        computed += 1
        if task['noise_scale'] == 0 or computed % 10 == 0 or i == len(work)-1:
            elapsed = time.perf_counter()-started
            print(json.dumps(dict(progress=f'{i+1}/{len(work)}', run=name, noise=task['noise_scale'], draw=task['repeat'],
                f1=result['metrics']['macro_f1'], elapsed_minutes=round(elapsed/60, 2),
                approximate_remaining_minutes=round((len(work)-i-1)*elapsed/computed/60, 2))), flush=True)
    for name, meta in protocol['checkpoints'].items():
        if digest(source / name / 'final.pt') != meta['sha256']: raise ValueError('Source checkpoint changed during evaluation')
    return computed


def package(out, allow_partial=False):
    from experiments.inference_round3.reporting import summarize
    status = summarize(out)
    if not status['complete'] and not allow_partial: raise ValueError('Incomplete: resume run, or use package --allow-partial for diagnosis.')
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d_%H%M%SUTC')
    path = ROOT / f'hw4-round3-inference-results-{stamp}.zip'
    files = [p for p in Path(out).rglob('*') if p.is_file() and p.name != '.lock' and '.tmp' not in p.name]
    files += [p for p in HERE.rglob('*') if p.is_file() and '__pycache__' not in p.parts]
    files += [ROOT / 'scripts/run_round3_inference.sh']
    files += list((ROOT / 'logs').glob('round3_inference_*'))
    with zipfile.ZipFile(path, 'x', zipfile.ZIP_DEFLATED) as z:
        for f in files:
            arc = str(f.relative_to(ROOT)) if f.is_relative_to(ROOT) else 'external_runs/' + str(f.relative_to(out))
            z.write(f, arc)
    print('DOWNLOAD ' + str(path), flush=True)
    return path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=['preflight', 'run', 'summarize', 'package'])
    p.add_argument('--source', default='runs/round2_selector_v1'); p.add_argument('--cache', default='cache/full')
    p.add_argument('--out', default='runs/round3_inference_v1'); p.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    p.add_argument('--smoke', action='store_true'); p.add_argument('--max-minutes', type=float, default=150.)
    p.add_argument('--allow-partial', action='store_true'); args = p.parse_args(); os.chdir(ROOT)
    out, source = Path(args.out).resolve(), Path(args.source).resolve()
    if out == source or out.is_relative_to(source) or source.is_relative_to(out) or out.is_relative_to(ROOT / 'runs/full'):
        raise ValueError('Use a separate inference output directory')
    if args.stage in ['summarize', 'package']:
        if args.stage == 'package': package(out, args.allow_partial)
        else:
            from experiments.inference_round3.reporting import summarize
            print(json.dumps(summarize(out), indent=2))
        return 0
    if args.device == 'cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA not available')
    torch.set_num_threads(4); torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False; torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    protocol, data = build_protocol(args)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / '.lock', 'a') as lock:
        try: fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError: raise RuntimeError('Another process owns this output directory')
        if (out / 'protocol.json').exists() and read_json(out / 'protocol.json') != protocol:
            raise ValueError('Protocol or environment changed; restore original settings or use a new directory')
        atomic_json(out / 'protocol.json', protocol)
        print(json.dumps(dict(preflight='PASS', val=len(data), val_actors=len(protocol['val_actors']),
            train_actors=len(protocol['train_actors']), expected_evaluations=len(tasks(protocol)), no_training=True, test_evaluated=False)), flush=True)
        if args.stage == 'preflight': return 0
        run_evaluations(args, protocol, data)
        from experiments.inference_round3.reporting import summarize
        print(json.dumps(summarize(out), indent=2), flush=True)
    return 0


if __name__ == '__main__': sys.exit(main())
