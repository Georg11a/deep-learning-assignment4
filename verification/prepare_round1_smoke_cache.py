"""Local engineering fixture: real train/val audio only, full checkpoint/PCA."""
import os,sys,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));os.chdir(ROOT)
for k,v in [('HF_HOME','huggingface'),('NUMBA_CACHE_DIR','numba')]:os.environ[k]=str(ROOT/'cache'/v)
os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
import numpy as np
from speechlab.common import seed_all,digest,write_json
from speechlab.features import load_audio,project
from speechlab.inference import Predictor
from experiments.hard_readout_round1.data import Frames
seed_all(23);dest=ROOT/'verification/round1_local_cache';(dest/'frames').mkdir(parents=True,exist_ok=True)
for name in ['manifest.json','pca_info.json','pca.npz']:shutil.copy2(ROOT/'cache/full'/name,dest/name)
rows=Frames(dest,'train',True).rows+Frames(dest,'val',True).rows
engine=None;from_pilot=extracted=0
for row in rows:
    name=row['name'];target=dest/'frames'/f'{name}.npz'
    if target.exists():continue
    pilot=ROOT/'experiments/improvement_pilot_20261127/features'/f'{name}_0.npz'
    if pilot.exists():shutil.copy2(pilot,target);from_pilot+=1;continue
    if engine is None:engine=Predictor(ROOT/'runs/full/R0_recurrent_s23/best.pt',ROOT/'cache',device='cpu')
    path=Path('/Users/georgia/Downloads/deep-learning-assignment2/data/crema')/f'{name}.wav'
    assert digest(path)==row['audio_sha256'];h,_,_=engine.extractor.waveform(load_audio(path));h=project(h.astype(np.float16),engine.pca).astype(np.float16)
    np.savez_compressed(target,h=h);extracted+=1
write_json(ROOT/'verification/round1_smoke_fixture.json',dict(train=48,val=48,test=0,from_previous_pilot=from_pilot,newly_extracted=extracted,names=[r['name'] for r in rows]))
print('Fixture ready:',dest,flush=True)
