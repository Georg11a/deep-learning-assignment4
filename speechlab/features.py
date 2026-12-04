"""Resumable single-layer SSL extraction; saved train-only PCA and true frame centers."""
import argparse
import time
from pathlib import Path

import librosa
import numpy as np
import torch
from sklearn.decomposition import PCA

from .common import ROOT, device, digest, metadata, read_json, signature, split_map, versions, write_json

SR = 16000


def load_audio(path):
    y, _ = librosa.load(path, sr=SR, mono=True)
    if len(y) == 0 or not np.isfinite(y).all():
        raise ValueError('Empty or non-finite audio')
    return y.astype(np.float32)


def trim_audio(y):
    z, bounds = librosa.effects.trim(y, top_db=30)
    if len(z) > SR // 10:
        return z, int(bounds[0])
    return y, 0


def frame_centers(n, kernels, strides, sr=SR):
    receptive, jump = 1, 1
    for kernel, stride in zip(kernels, strides):
        receptive += (kernel - 1) * jump
        jump *= stride
    return (np.arange(n) * jump + (receptive - 1) / 2) / sr


class Extractor:
    def __init__(self, model='microsoft/wavlm-base-plus', revision='main', layer=9, dev='auto'):
        from transformers import AutoFeatureExtractor, AutoModel
        self.dev = device(dev)
        self.processor = AutoFeatureExtractor.from_pretrained(model, revision=revision)
        self.model = AutoModel.from_pretrained(model, revision=revision).to(self.dev).eval()
        if not 0 <= layer <= self.model.config.num_hidden_layers:
            raise ValueError('Requested layer is outside this model')
        self.layer = layer
        resolved = getattr(self.model.config, '_commit_hash', None)
        if resolved is None and Path(model).is_dir():
            resolved = digest(Path(model) / 'config.json')
        self.config = dict(model=model, revision=resolved or revision, requested_revision=revision,
                           layer=layer, sr=SR, pair_pool=2, trim_top_db=30,
                           do_normalize=self.processor.do_normalize,
                           conv_kernel=list(self.model.config.conv_kernel),
                           conv_stride=list(self.model.config.conv_stride))

    @torch.no_grad()
    def waveform(self, y):
        z, offset = trim_audio(y)
        padded = max(0, 800 - len(z))
        if padded:
            z = np.pad(z, (0, padded))
        inputs = self.processor(z, sampling_rate=SR, return_tensors='pt')
        inputs = {k: v.to(self.dev) for k, v in inputs.items()}
        hs = self.model(**inputs, output_hidden_states=True).hidden_states[self.layer][0]
        h = hs.float().cpu().numpy()
        t = frame_centers(len(h), self.config['conv_kernel'], self.config['conv_stride'])
        hp = np.stack([h[i:i + 2].mean(0) for i in range(0, len(h), 2)])
        tp = np.array([t[i:i + 2].mean() for i in range(0, len(t), 2)]) + offset / SR
        return hp, tp, dict(trim_start_samples=offset, padded_samples=padded,
                            duration_seconds=len(y) / SR, peak=float(np.abs(y).max()),
                            rms=float(np.sqrt(np.mean(y ** 2))))


def project(h, pca):
    # Explicit contraction also avoids spurious floating-point flags in some macOS BLAS builds.
    z = np.einsum('td,kd->tk', h.astype(np.float32) - pca['mean'], pca['components'], optimize=False)
    if not np.isfinite(z).all():
        raise ValueError('Non-finite PCA projection')
    return z


def select_files(files, splits, limit_actors):
    # Keep whole actor-sentence groups so the smoke run exercises real hard negatives.
    if not limit_actors:
        return files
    chosen = set()
    for part in ['train', 'val', 'test']:
        actors = sorted({p.stem.split('_')[0] for p in files if splits[p.stem.split('_')[0]] == part})
        chosen.update(actors[:limit_actors])
    return [p for p in files if p.stem.split('_')[0] in chosen and p.stem.split('_')[1] == 'DFA']


def extract(args):
    out = Path(args.out); raw = out / 'raw'; raw.mkdir(parents=True, exist_ok=True)
    splits = split_map(args.split)
    files = select_files(sorted(Path(args.audio).glob('*.wav')), splits, args.smoke_actors)
    if not files:
        raise ValueError('No WAV files found')
    if not args.smoke_actors:
        expected={Path(n.strip()).stem for n in (ROOT/'data/crema_files.txt').read_text().splitlines() if n.strip()}
        actual={p.stem for p in files}
        if expected!=actual:
            raise ValueError(f'Full run requires the exact CREMA-D file list: missing {len(expected-actual)}, extra {len(actual-expected)}. Use --smoke-actors for a labeled smoke run.')
    ex = Extractor(args.model, args.revision, args.layer, args.device)
    cfg = dict(ex.config, split_sha256=digest(args.split), smoke_actors=args.smoke_actors)
    config_path = out / 'extract_config.json'
    if config_path.exists() and read_json(config_path) != cfg:
        raise ValueError('Existing cache uses different settings; choose a new --out')
    write_json(config_path, cfg)
    rows = []; started = time.time()
    for i, f in enumerate(files):
        dest = raw / (f.stem + '.npz'); sha = digest(f)
        if dest.exists():
            with np.load(dest) as d:
                if str(d['audio_sha256']) != sha or str(d['config_hash']) != signature(cfg):
                    raise ValueError(f'Stale cache: {dest}')
                info = {k: float(d[k]) for k in ['duration_seconds', 'peak', 'rms']}
                info.update(trim_start_samples=int(d['trim_start_samples']), padded_samples=int(d['padded_samples']))
        else:
            h, t, info = ex.waveform(load_audio(f))
            tmp = dest.with_suffix('.tmp.npz')
            np.savez(tmp, h=h.astype(np.float16), times=t.astype(np.float32),
                     audio_sha256=sha, config_hash=signature(cfg), **info)
            tmp.replace(dest)
        rows.append(dict(metadata(f, splits), audio_sha256=sha, **info))
        if (i + 1) % 25 == 0 or i == len(files) - 1:
            print(f'extract {i+1}/{len(files)} {time.time()-started:.1f}s', flush=True)
    write_json(out / 'manifest.json', dict(config=cfg, rows=rows, versions=versions(),device=str(ex.dev),
                                           seconds=time.time()-started, purpose='smoke' if args.smoke_actors else 'full'))


def fit_pca(args):
    out = Path(args.cache); manifest = read_json(out / 'manifest.json')
    if (out / 'pca.npz').exists():
        raise FileExistsError('PCA already exists; use a new cache to refit, or continue to evidence')
    rng = np.random.default_rng(7); samples = []
    train = [r for r in manifest['rows'] if r['split'] == 'train']
    per_clip = max(1, args.max_frames // max(len(train), 1))
    for r in train:
        with np.load(out / 'raw' / (r['name'] + '.npz')) as d:
            h = d['h'].astype(np.float32)
            samples.append(h[rng.choice(len(h), min(per_clip, len(h)), replace=False)])
    if not samples:
        raise ValueError('No training frames; do not fit PCA on validation/test data')
    x = np.concatenate(samples)
    if args.dim > min(x.shape):
        raise ValueError(f'PCA dimension {args.dim} exceeds available matrix {x.shape}; lower --dim for smoke')
    p = PCA(n_components=args.dim, svd_solver='randomized', random_state=7).fit(x)
    if not all(np.isfinite(v).all() for v in [p.mean_, p.components_, p.explained_variance_ratio_]):
        raise ValueError('PCA produced non-finite values')
    np.savez(out / 'pca.npz', mean=p.mean_, components=p.components_,
             explained_variance=p.explained_variance_ratio_, train_names=np.array([r['name'] for r in train]))
    dest = out / 'frames'; dest.mkdir(exist_ok=True)
    for r in manifest['rows']:
        with np.load(out / 'raw' / (r['name'] + '.npz')) as d:
            h = project(d['h'], {'mean': p.mean_, 'components': p.components_})
            np.savez(dest / (r['name'] + '.npz'), h=h.astype(np.float16), times=d['times'])
    write_json(out / 'pca_info.json', dict(dim=args.dim, fit_split='train', n_fit_frames=len(x),
               explained_variance=float(p.explained_variance_ratio_.sum()), sha256=digest(out/'pca.npz')))
    print('PCA saved; retained variance', p.explained_variance_ratio_.sum(), flush=True)


def main():
    p = argparse.ArgumentParser(); sub = p.add_subparsers(dest='cmd', required=True)
    e = sub.add_parser('extract')
    e.add_argument('--audio', required=True); e.add_argument('--out', required=True)
    e.add_argument('--model', default='microsoft/wavlm-base-plus'); e.add_argument('--revision', default='main')
    e.add_argument('--layer', type=int, default=9); e.add_argument('--device', default='auto')
    e.add_argument('--split', default=str(ROOT/'configs/split.json'))
    e.add_argument('--smoke-actors', type=int, default=0)
    q = sub.add_parser('pca'); q.add_argument('--cache', required=True)
    q.add_argument('--dim', type=int, default=256); q.add_argument('--max-frames', type=int, default=60000)
    args = p.parse_args(); torch.set_num_threads(4)
    extract(args) if args.cmd == 'extract' else fit_pca(args)


if __name__ == '__main__':
    main()
