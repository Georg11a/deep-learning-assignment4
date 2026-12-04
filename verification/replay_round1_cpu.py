import sys
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset,DataLoader
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from speechlab.common import read_json,write_json,seed_all
from speechlab.models import SpeechModel
from speechlab.metrics import metrics
from experiments.hard_readout_round1.data import collate
from experiments.hard_readout_round1.engine import evaluate
from experiments.hard_readout_round1.model import hard_forward
R=ROOT/'verification/imports/round1_20261127_130423/runs/round1_hard_v1';seed_all(23)
class Val(Dataset):
 def __init__(self):
  self.rows=[r for r in read_json(ROOT/'cache/full/manifest.json')['rows'] if r['split']=='val']
  self.frames=[torch.from_numpy(np.load(ROOT/'experiments/improvement_pilot_20261127/features'/f"{r['name']}_0.npz")['h'].astype(np.float32)) for r in self.rows]
 def __len__(self):return len(self.rows)
 def __getitem__(self,i):return self.frames[i],self.rows[i]
val=Val();out=[]
for path in sorted(R.glob('*/best.pt')):
 ck=torch.load(path,map_location='cpu',weights_only=False);model=SpeechModel(**ck['model_kwargs']);model.load_state_dict(ck['student_state']);model.eval();name=path.parent.name
 mode='uniform' if ck['selector']=='uniform' else 'greedy'
 result,a=evaluate(model,val,'cpu',mode,32)
 with np.load(path.parent/'val_best/predictions.npz') as old:
  row=dict(run=name,max_probability_difference=float(np.abs(a['prob']-old['prob']).max()),prediction_agreement=float(np.mean(a['prob'].argmax(1)==old['prob'].argmax(1))),action_agreement=float(np.mean(a['actions']==old['actions'])),cpu_f1=result['metrics']['macro_f1'])
 if mode=='greedy':
  scores=[]
  for seed in [101,102,103,104,105]:
   seed_all(seed);probs=[];y=[]
   with torch.no_grad():
    for b in DataLoader(val,batch_size=32,collate_fn=collate):
     r=hard_forward(model,b['h'],b['mask'],stochastic=True,tau=.5)
     probs.append(r['logits'].softmax(-1).numpy());y.extend(b['y'].tolist())
   scores.append(metrics(np.concatenate(probs),np.array(y))['macro_f1'])
  row.update(sampled_policy_f1_mean=float(np.mean(scores)),sampled_policy_f1_sd=float(np.std(scores,ddof=1)))
 out.append(row);print(row,flush=True)
write_json(ROOT/'verification/round1_cpu_replay.json',dict(validation_only=True,rows=out,source='Cached independent CPU WavLM/PCA val features; frozen uploaded weights. Stochastic samples are a new diagnostic, not replacements for GPU results.'))
