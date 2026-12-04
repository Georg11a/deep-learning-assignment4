import hashlib
import importlib.metadata
import json
import platform
import random
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
EMOTIONS = ['ANG', 'DIS', 'FEA', 'HAP', 'NEU', 'SAD']


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))
    tmp.replace(path)


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def signature(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(4)


def device(name='auto'):
    if name != 'auto':
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def versions():
    out = {'python': platform.python_version(), 'platform': platform.platform()}
    for m in ['torch', 'numpy', 'scipy', 'scikit-learn', 'transformers', 'librosa', 'soundfile', 'streamlit']:
        try:
            out[m] = importlib.metadata.version(m)
        except importlib.metadata.PackageNotFoundError:
            out[m] = None
    return out


def code_hashes():
    paths=list((ROOT/'speechlab').glob('*.py'))+list((ROOT/'vendor/hw3').glob('*.py'))
    return {str(p.relative_to(ROOT)):digest(p) for p in sorted(paths)}


def split_map(path=None):
    groups = read_json(path or ROOT / 'configs/split.json')
    flat = [s for v in groups.values() for s in v]
    if len(flat) != len(set(flat)) or set(groups) != {'train', 'val', 'test'}:
        raise ValueError('Speaker splits must be disjoint train/val/test sets')
    return {speaker: k for k, v in groups.items() for speaker in v}


def metadata(path, splits):
    actor, sentence, emotion, level = Path(path).stem.split('_')
    return dict(name=Path(path).stem, actor=actor, sentence=sentence, emotion=emotion,
                y=EMOTIONS.index(emotion), level=level, split=splits[actor])
