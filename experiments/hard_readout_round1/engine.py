"""Matched-budget training with atomic epoch checkpoints and RNG/optimizer resume."""
import copy
import fcntl
import json
import os
import random
import signal
import time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from speechlab.common import digest, read_json, seed_all, signature, versions, write_json
from speechlab.models import SpeechModel
from speechlab.train import load_checkpoint
from speechlab.metrics import metrics, paired_actor_bootstrap
from experiments.hard_readout_round1.data import collate
from experiments.hard_readout_round1.model import hard_forward, supervised_loss

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STOP = False


def request_stop(signum, frame):
    global STOP
    STOP = True
    print('Stop requested: finish this epoch, save atomic checkpoint, then exit. Rerun to resume.', flush=True)


def register_signals():
    signal.signal(signal.SIGTERM, request_stop)
    if hasattr(signal, 'SIGUSR1'): signal.signal(signal.SIGUSR1, request_stop)


def cpu_tree(value):
    if torch.is_tensor(value): return value.detach().cpu().clone()
    if isinstance(value, dict): return {k: cpu_tree(v) for k, v in value.items()}
    if isinstance(value, list): return [cpu_tree(v) for v in value]
    if isinstance(value, tuple): return tuple(cpu_tree(v) for v in value)
    return value


def atomic_save(path, data):
    path = Path(path); tmp = path.with_suffix(path.suffix + '.tmp')
    with open(tmp, 'wb') as f:
        torch.save(cpu_tree(data), f); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def restore_rng(rng):
    random.setstate(rng['python']); np.random.set_state(rng['numpy']); torch.set_rng_state(rng['torch'])
    if rng['cuda'] and torch.cuda.is_available(): torch.cuda.set_rng_state_all(rng['cuda'])


def code_hashes():
    paths = [HERE / f for f in ['engine.py', 'model.py', 'data.py']]
    paths += [ROOT / 'speechlab' / f for f in ['models.py', 'common.py', 'metrics.py', 'train.py']]
    return {str(p.relative_to(ROOT)): digest(p) for p in paths}


def to_device(batch, device):
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}


@torch.no_grad()
def evaluate(model, corpus, device, mode, batch_size, teacher=None, random_seed=None):
    model.eval()
    if teacher is not None: teacher.eval()
    probs, ys, names, actors, actions_all = [], [], [], [], []
    entropies, masses, unique, kls = [], [], [], []
    random_gen = np.random.default_rng(random_seed)
    for b in DataLoader(corpus, batch_size=batch_size, collate_fn=collate, shuffle=False):
        b = to_device(b, device); h, mask = b['h'], b['mask']
        if mode == 'soft': out = model(h, mask)
        else:
            actions = None
            if mode == 'random':
                n = mask.sum(-1).cpu().numpy()
                actions = torch.tensor(np.stack([random_gen.integers(0, int(t), model.k) for t in n]), device=device)
            out = hard_forward(model, h, mask, selector='uniform' if mode == 'uniform' else 'learned', actions=actions)
            acts = out['actions'].cpu().numpy(); actions_all.extend(acts.tolist())
            unique.extend([len(np.unique(a)) for a in acts])
        a = out['frame_attention']
        entropies.extend((-(a * a.clamp_min(1e-9).log()).sum(-1) / mask.sum(-1).float().log()[:, None]).flatten().cpu().tolist())
        masses.extend(a.max(-1).values.flatten().cpu().tolist())
        if teacher is not None:
            t = teacher(h, mask)['logits']; logp = (out['logits'] / 2).log_softmax(-1)
            q = (t / 2).softmax(-1)
            kls.extend((4 * (q * (q.clamp_min(1e-9).log() - logp)).sum(-1)).cpu().tolist())
        probs.append(out['logits'].softmax(-1).cpu().numpy()); ys.extend(b['y'].cpu().tolist())
        names.extend(b['names']); actors.extend(b['actors'])
    prob = np.concatenate(probs); y = np.asarray(ys)
    diagnostic = dict(mode=mode, policy_entropy_normalized=float(np.mean(entropies)),
                      policy_mean_top1_mass=float(np.mean(masses)),
                      note='Policy scores before sampling; uniform override ignores these scores.')
    if unique: diagnostic['mean_unique_frame_actions'] = float(np.mean(unique))
    if kls: diagnostic['teacher_KL_T2_scaled'] = float(np.mean(kls))
    return dict(metrics=metrics(prob, y), diagnostics=diagnostic), dict(prob=prob, y=y,
            names=np.array(names), actors=np.array(actors), actions=np.array(actions_all, dtype=np.int64))


def save_evaluation(folder, result, arrays):
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    tmp = folder / 'predictions.tmp.npz'; np.savez_compressed(tmp, **arrays); tmp.replace(folder / 'predictions.npz')
    write_json(folder / 'evaluation.json', result)


def references(parent, corpus, device, out, batch_size):
    out = Path(out); model, ck = load_checkpoint(parent, device)
    protocol = dict(parent_sha256=digest(parent), cache_identity=corpus.identity,
                    names=[r['name'] for r in corpus.rows], code_hashes=code_hashes())
    if (out / 'protocol.json').exists() and read_json(out / 'protocol.json') != protocol:
        raise ValueError('Reference protocol changed: use a new output directory.')
    write_json(out / 'protocol.json', protocol)
    for mode in ['soft', 'greedy', 'uniform']:
        result, arrays = evaluate(model, corpus, device, mode, batch_size)
        save_evaluation(out / mode, result, arrays)


def run_one(train, val, audit, parent, out, variant, seed, cfg, device,
            smoke=False, max_epochs_this_call=None):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    with open(out / '.lock', 'a') as lock:
        try: fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError: raise RuntimeError('Another process owns ' + str(out))
        return _run_locked(train, val, audit, parent, out, variant, seed, cfg, device, smoke, max_epochs_this_call)


def _run_locked(train, val, audit, parent, out, variant, seed, cfg, device, smoke, max_epochs_this_call):
    seed_all(seed)
    teacher, parent_ck = load_checkpoint(parent, device)
    if teacher.kind != 'recurrent' or teacher.k != 4 or parent_ck['cache_identity'] != audit['identity']:
        raise ValueError('Parent architecture/cache mismatch')
    teacher.eval()
    for p in teacher.parameters(): p.requires_grad_(False)
    student = copy.deepcopy(teacher)
    for p in student.parameters(): p.requires_grad_(True)
    student.project[2].p = cfg['student_dropout']
    selector = 'uniform' if variant.startswith('U_') else 'learned'
    # Unused selector queries must not drift under AdamW in the uniform control.
    if selector == 'uniform': student.queries.requires_grad_(False)
    kd_weight = cfg['kd_weight'] if variant.endswith('_KD') else 0.
    kwargs = dict(parent_ck['model'], dropout=cfg['student_dropout'])
    config = dict(config=cfg, variant=variant, seed=seed, smoke=smoke,
                  parent_sha256=digest(parent), cache_identity=audit['identity'],
                  feature_fingerprint=audit['feature_fingerprint'], model_kwargs=kwargs,
                  n_train=len(train), n_val=len(val), selector=selector, kd_weight=kd_weight,
                  code_hashes=code_hashes(), torch_version=torch.__version__,
                  status='Post-test exploratory train/val only; no change to frozen deployment.')
    config_path = out / 'config.json'
    if config_path.exists() and read_json(config_path) != config:
        raise ValueError('Configuration/code/data changed; choose a new run directory instead of resuming.')
    write_json(config_path, config)
    if (out / 'run_info.json').exists():
        info = read_json(out / 'run_info.json')
        if info.get('complete') and info['best_sha256'] == digest(out / 'best.pt'):
            print('KEEP completed ' + str(out), flush=True); return True
        raise ValueError('Completed run integrity mismatch')
    optimizer = torch.optim.AdamW([p for p in student.parameters() if p.requires_grad],
                                lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    state = dict(epoch=0, history=[], best_score=-1., best_epoch=0, best_state=None, train_seconds=0.)
    if (out / 'last.pt').exists():
        state = torch.load(out / 'last.pt', map_location='cpu', weights_only=False)
        if state['config_signature'] != signature(config): raise ValueError('Resume identity mismatch')
        student.load_state_dict(state['student_state']); optimizer.load_state_dict(state['optimizer'])
        for entry in optimizer.state.values():
            for k, v in entry.items():
                if torch.is_tensor(v) and k != 'step': entry[k] = v.to(device)
        restore_rng(state['rng'])
        print(f'RESUME {variant} s{seed}: {state["epoch"]}/{cfg["epochs"]} completed epochs', flush=True)
    epoch_start = state['epoch']; local_start = time.perf_counter(); elapsed_before = state['train_seconds']
    for ep in range(epoch_start, cfg['epochs']):
        if max_epochs_this_call is not None and ep - epoch_start >= max_epochs_this_call: return False
        student.train(); teacher.eval()
        tau = cfg['gumbel_tau_start'] + (cfg['gumbel_tau_end'] - cfg['gumbel_tau_start']) * ep / max(1, cfg['epochs'] - 1)
        # Same per-epoch ordering in every condition, independent of Gumbel RNG.
        generator = torch.Generator().manual_seed(seed * 10000 + ep)
        loader = DataLoader(train, batch_size=cfg['batch_size'], shuffle=True,
                            generator=generator, collate_fn=collate, num_workers=0)
        ce_sum = kd_sum = loss_sum = count = 0
        for b in loader:
            b = to_device(b, device)
            with torch.no_grad(): targets = teacher(b['h'], b['mask'])['logits']
            out_student = hard_forward(student, b['h'], b['mask'], selector,
                                      stochastic=selector == 'learned', tau=tau)
            loss, ce, kd = supervised_loss(out_student['logits'], b['y'], targets,
                                           cfg['teacher_temperature'], kd_weight)
            if not torch.isfinite(loss): raise FloatingPointError('Nonfinite loss')
            optimizer.zero_grad(set_to_none=True); loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(student.parameters(), cfg['clip_grad_norm'])
            if not torch.isfinite(norm): raise FloatingPointError('Nonfinite gradient')
            optimizer.step(); n = len(b['y']); count += n
            loss_sum += float(loss.detach()) * n; ce_sum += float(ce.detach()) * n; kd_sum += float(kd.detach()) * n
        result, _ = evaluate(student, val, device, 'uniform' if selector == 'uniform' else 'greedy', cfg['batch_size'], teacher)
        row = dict(epoch=ep + 1, tau=tau, loss=loss_sum/count, ce=ce_sum/count, kd=kd_sum/count,
                   val_macro_f1=result['metrics']['macro_f1'], val_accuracy=result['metrics']['accuracy'],
                   val_nll=result['metrics']['nll'], **result['diagnostics'])
        state['history'].append(row)
        if row['val_macro_f1'] > state['best_score']:
            state.update(best_score=row['val_macro_f1'], best_epoch=ep + 1, best_state=cpu_tree(student.state_dict()))
        state.update(epoch=ep + 1, student_state=cpu_tree(student.state_dict()),
                     optimizer=optimizer.state_dict(), rng=rng_state(), config_signature=signature(config),
                     train_seconds=elapsed_before + time.perf_counter() - local_start)
        atomic_save(out / 'last.pt', state)
        write_json(out / 'history.json', state['history'])
        print(json.dumps(dict(run=out.name, **row)), flush=True)
        if STOP: return False
    # Export separate files; last.pt remains the authoritative resume transaction.
    # These can be regenerated after a crash during final diagnostics.
    for which, weights, epoch in [('best', state['best_state'], state['best_epoch']),
                                  ('final', state['student_state'], state['epoch'])]:
        export = dict(format='hw4_round1_v1', student_state=weights, model_kwargs=kwargs,
                      selector=selector, epoch=epoch, config=config)
        atomic_save(out / (which + '.pt'), export)
        student.load_state_dict(weights)
        result, arrays = evaluate(student, val, device, 'uniform' if selector == 'uniform' else 'greedy', cfg['batch_size'], teacher)
        save_evaluation(out / ('val_' + which), result, arrays)
    student.load_state_dict(state['best_state'])
    chosen = np.load(out / 'val_best/predictions.npz', allow_pickle=False)
    uniform_result, uniform_arrays = evaluate(student, val, device, 'uniform', cfg['batch_size'], teacher)
    save_evaluation(out / 'control_uniform', uniform_result, uniform_arrays)
    controls = dict(uniform=uniform_result,
        greedy_or_native_vs_uniform=paired_actor_bootstrap(chosen['y'], chosen['prob'].argmax(1),
                                        uniform_arrays['prob'].argmax(1), chosen['actors']), random=[])
    for random_seed in cfg['random_eval_seeds']:
        result, arrays = evaluate(student, val, device, 'random', cfg['batch_size'], teacher, random_seed=random_seed)
        save_evaluation(out / ('control_random_' + str(random_seed)), result, arrays)
        controls['random'].append(dict(seed=random_seed, **result))
    scores = [r['metrics']['macro_f1'] for r in controls['random']]
    controls.update(random_macro_f1_mean=float(np.mean(scores)), random_macro_f1_sd=float(np.std(scores, ddof=1)))
    write_json(out / 'controls.json', controls)
    write_json(out / 'run_info.json', dict(complete=True, variant=variant, seed=seed, smoke=smoke,
        best_epoch=state['best_epoch'], epochs=cfg['epochs'], best_sha256=digest(out/'best.pt'),
        teacher_sha256=digest(parent), teacher_unchanged=digest(parent)==config['parent_sha256'],
        n_train=len(train), n_val=len(val), trained_parameters=sum(p.numel() for p in student.parameters() if p.requires_grad),
        train_seconds=state['train_seconds'], device=str(device), versions=versions(),
        selection=cfg['selection'], test_evaluated=False))
    print('COMPLETE ' + str(out), flush=True)
    return True
