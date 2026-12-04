"""Acoustic DTW supplies a weak target, never a ground-truth emotion annotation."""
import argparse
from collections import defaultdict
from pathlib import Path

import librosa
import numpy as np
from scipy.ndimage import gaussian_filter1d

from .common import read_json, write_json
from .features import SR, load_audio, trim_audio


def acoustic(y):
    z, offset = trim_audio(y)
    z = np.pad(z, (0, max(0, 1024-len(z))))
    mel = librosa.feature.melspectrogram(y=z, sr=SR, n_fft=512, hop_length=160, n_mels=40)
    logmel = np.log(mel + 1e-8).T
    mfcc = librosa.feature.mfcc(S=librosa.power_to_db(mel), n_mfcc=13)[1:].T
    # Remove each clip's constant cepstral offsets for alignment only.
    align = mfcc - mfcc.mean(0)
    align /= np.maximum(align.std(0), 1.0)
    energy = np.log(librosa.feature.rms(y=z, frame_length=512, hop_length=160)[0] + 1e-5)
    f0 = librosa.yin(z, fmin=65, fmax=500, sr=SR, frame_length=1024, hop_length=160)
    n = min(len(logmel), len(energy), len(f0)); energy = energy[:n]
    voiced = (energy > np.percentile(energy, 30)) & (f0[:n] > 68) & (f0[:n] < 475)
    return dict(align=align[:n], mel=logmel[:n] - logmel[:n].mean(1, keepdims=True),
                energy=energy-energy.mean(), pitch=np.log(f0[:n]), voiced=voiced,
                times=offset/SR+np.arange(n)*.01)


def difference(a, b):
    if max(len(a['times']), len(b['times'])) / min(len(a['times']), len(b['times'])) > 3:
        raise ValueError('duration_ratio_above_3')
    cost, path = librosa.sequence.dtw(X=a['align'].T, Y=b['align'].T, metric='euclidean',
                                    global_constraints=True, band_rad=.25)
    ia, ib = path[:, 0], path[:, 1]
    mel = np.mean(np.abs(a['mel'][ia] - b['mel'][ib]), axis=1)
    energy = np.abs(a['energy'][ia] - b['energy'][ib])
    pitch = np.abs(a['pitch'][ia] - b['pitch'][ib]) * (a['voiced'][ia] & b['voiced'][ib])
    delta = mel + .5*energy + .5*pitch
    summed = np.bincount(ia, weights=delta, minlength=len(a['times']))
    count = np.bincount(ia, minlength=len(a['times']))
    score = gaussian_filter1d(summed / np.maximum(count, 1), sigma=2)
    return score, float(cost[-1, -1] / len(path))


def build(cache, audio):
    cache = Path(cache); manifest = read_json(cache/'manifest.json'); rows = manifest['rows']
    groups = defaultdict(list)
    for row in rows:
        groups[(row['actor'], row['sentence'])].append(row)
    out = cache/'evidence'; out.mkdir(exist_ok=True)
    counts = defaultdict(int); audits = []; acoustics = {}
    # Process a complete actor/sentence group at a time, retaining no corpus-wide audio.
    for key, members in groups.items():
        neutral = next((r for r in members if r['emotion']=='NEU'), None)
        acoustics.clear()
        for r in members:
            with np.load(cache/'frames'/f"{r['name']}.npz") as d:
                times=d['times']; n=len(times)
            status='dtw'; score=np.zeros(n, np.float32); quality=None
            if r['emotion']=='NEU':
                status='neutral_uniform'
            elif neutral is None:
                status='missing_neutral_uniform'
            elif r['rms'] < 1e-6 or neutral['rms'] < 1e-6:
                status='near_silent_uniform'
            else:
                try:
                    for q in [r,neutral]:
                        if q['name'] not in acoustics:
                            acoustics[q['name']]=acoustic(load_audio(Path(audio)/(q['name']+'.wav')))
                    a,b=acoustics[r['name']],acoustics[neutral['name']]
                    diff,quality=difference(a,b)
                    score=np.interp(times,a['times'],diff).astype(np.float32)
                    if not np.isfinite(score).all():
                        raise ValueError('nonfinite_dtw')
                except (ValueError, librosa.util.exceptions.ParameterError) as e:
                    status='alignment_failed_uniform'; quality=None
            if status=='dtw':
                lo,hi=np.quantile(score,[.1,.9])
                weights=.1+np.clip((score-lo)/max(float(hi-lo),1e-6),0,1)
            else:
                weights=np.ones(n,np.float32)
            weights=(weights/weights.sum()).astype(np.float32)
            np.savez(out/f"{r['name']}.npz",weights=weights,score=score,status=status)
            counts[status]+=1
            audits.append(dict(name=r['name'],neutral=neutral['name'] if neutral else None,
                               status=status,alignment_cost=quality))
    write_json(cache/'evidence_audit.json',dict(counts=dict(counts),rows=audits,
               note='Weak acoustic difference, not verified emotion evidence; global/contextual SSL frames.'))
    print(dict(counts),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--cache',required=True);p.add_argument('--audio',required=True)
    a=p.parse_args();build(a.cache,a.audio)
