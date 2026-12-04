"""Real model checks for final demo; no mocks and no model selection."""
import io,json,os,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));os.chdir(ROOT)
for k,v in [('HF_HOME','huggingface'),('NUMBA_CACHE_DIR','numba'),('MPLCONFIGDIR','matplotlib')]:os.environ[k]=str(ROOT/'cache'/v)
os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
import numpy as np
import torch
from streamlit.testing.v1 import AppTest
from speechlab.common import read_json,write_json
from speechlab.features import load_audio
from speechlab.inference import Predictor
at=AppTest.from_file('app.py',default_timeout=60).run();assert not at.exception
at.button[0].click().run();assert not at.exception
assert at.metric[0].value=='Happiness'
at.button[1].click().run();assert not at.exception
assert len(at.session_state.volume_comparison['table'])==3
volume=at.session_state.volume_comparison['table'];at.run();assert len(at.session_state.volume_comparison['table'])==3
next(w for w in at.selectbox if w.label=='Example').select(read_json(ROOT/'assets/demo/manifest.json')[1]).run();assert len(at.info)>0
at.button[0].click().run();assert not at.exception and at.metric[0].value=='Anger' and len(at.warning)>0
at.radio[0].set_value('Upload audio').run();assert not at.exception
at.radio[0].set_value('Record microphone').run();assert not at.exception
engine=Predictor(ROOT/'runs/full/M1_mean_s23/best.pt',ROOT/'cache',device='cpu');cases=[]
for item in read_json(ROOT/'assets/demo/manifest.json'):
    payload=(ROOT/'assets/demo'/item['file']).read_bytes();y=load_audio(io.BytesIO(payload));t=time.perf_counter();r=engine(y)
    cases.append(dict(name=item['name'],label=item['label'],prediction=['ANG','DIS','FEA','HAP','NEU','SAD'][r['prob'].argmax()],probability=float(r['prob'].max()),duration=len(y)/16000,inference_seconds=time.perf_counter()-t))
rejected=[]
for kind,y in [('silence',np.zeros(16000,dtype=np.float32)),('too_short',np.ones(1000,dtype=np.float32)),('too_long',np.ones(16000*31,dtype=np.float32))]:
    try:engine(y)
    except ValueError:rejected.append(kind)
assert len(rejected)==3
out=dict(model='M1_mean_s23',app_test='passed',tests=['success','volume comparison','volume persists on rerun','changed input hides stale result','confident error','upload UI','microphone UI','BytesIO audio inference','silent/short/long rejection'],microphone_recording='Not performed; requires the user speaking and browser permission.',cases=cases,volume_example=volume,latency_note='CPU, 4 torch threads; measured while extraction pilot was running; timings are observations, not a representative benchmark.')
write_json(ROOT/'verification/final_app_checks.json',out);print(json.dumps(out,indent=2))
