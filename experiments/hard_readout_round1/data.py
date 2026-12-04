"""Reads only train/validation PCA features. No audio, DTW, test evaluation or downloads."""
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from speechlab.common import read_json, signature, digest


class Frames(Dataset):
    def __init__(self, cache, split, smoke=False):
        if split not in ('train', 'val'):
            raise ValueError('Round 1 permits train and val only.')
        self.cache = Path(cache)
        manifest = read_json(self.cache / 'manifest.json')
        pca = read_json(self.cache / 'pca_info.json')
        self.identity = signature(dict(config=manifest['config'], pca=pca,
            rows=[(r['name'], r['audio_sha256']) for r in manifest['rows']]))
        if pca['fit_split'] != 'train' or digest(self.cache / 'pca.npz') != pca['sha256']:
            raise ValueError('Train-only PCA metadata/hash mismatch')
        self.dim = pca['dim']; self.split = split
        self.rows = [r for r in manifest['rows'] if r['split'] == split]
        if not smoke and len(self.rows) != {'train': 5235, 'val': 732}[split]:
            raise ValueError('Full run requires the original 5235/732 train/val split.')
        if smoke:
            rng = np.random.default_rng(23); selected = []
            for label in range(6):
                candidates = [r for r in self.rows if r['y'] == label]
                ids = rng.choice(len(candidates), min(8, len(candidates)), replace=False)
                selected.extend(candidates[int(i)] for i in ids)
            self.rows = sorted(selected, key=lambda r: r['name'])
        if not self.rows or {r['y'] for r in self.rows} != set(range(6)):
            raise ValueError('All six labels must be present.')
        if len({r['name'] for r in self.rows}) != len(self.rows):
            raise ValueError('Duplicate utterance names')

    def __len__(self): return len(self.rows)

    @lru_cache(maxsize=8192)
    def read(self, i):
        p = self.cache / 'frames' / (self.rows[i]['name'] + '.npz')
        with np.load(p, allow_pickle=False) as d:
            h = d['h'].astype(np.float32)
        if h.ndim != 2 or h.shape[1] != self.dim or len(h) < 4 or not np.isfinite(h).all():
            raise ValueError('Invalid feature shape/value: ' + str(p))
        return torch.from_numpy(h)

    def __getitem__(self, i): return self.read(i), self.rows[i]


def collate(items):
    seq, rows = zip(*items)
    h = torch.nn.utils.rnn.pad_sequence(seq, batch_first=True)
    mask = torch.arange(h.shape[1])[None] < torch.tensor([len(x) for x in seq])[:, None]
    return dict(h=h, mask=mask, y=torch.tensor([r['y'] for r in rows]),
                names=[r['name'] for r in rows], actors=[r['actor'] for r in rows])


def audit_data(train, val):
    if train.identity != val.identity or train.dim != val.dim:
        raise ValueError('Cache identities differ')
    if {r['actor'] for r in train.rows} & {r['actor'] for r in val.rows}:
        raise ValueError('Train/validation actor overlap')
    hashes = {}
    for corpus in (train, val):
        for i, r in enumerate(corpus.rows):
            corpus.read(i)
            hashes[r['name']] = digest(corpus.cache / 'frames' / (r['name'] + '.npz'))
    return dict(identity=train.identity, dim=train.dim, n_train=len(train), n_val=len(val),
                train_actors=len({r['actor'] for r in train.rows}),
                val_actors=len({r['actor'] for r in val.rows}),
                frame_hashes=hashes, feature_fingerprint=signature(hashes))
