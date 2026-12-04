import time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from speechlab.common import read_json,digest,seed_all
from experiments.hard_readout_round1 import engine as storage
from experiments.hard_readout_round1.data import collate
from experiments.cross_actor_round4.data import atomic_npz,atomic_json
from experiments.controlled_rl_round5.engine import load_model
from experiments.controlled_rl_round5.policy import rollout
from experiments.greedy_alignment_round7.objectives import choose_targets,prefix_logits,action_terms

def done(out,protocol=None):
    out=Path(out)
    if not (out/'complete.json').exists():return False
    i=read_json(out/'complete.json')
    if protocol is not None and i['protocol']!=protocol:raise ValueError('Candidate bank protocol differs')
    if digest(out/'candidates.npz')!=i['sha256']:raise ValueError('Candidate bank changed')
    return True

@torch.no_grad()
def prepare(parent,data,out,cfg,device,protocol,fold,seed,deadline=float('inf'),max_batches=None):
    if data.role!='train':raise ValueError('Label-guided candidate generation uses TRAIN only')
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    if done(out,protocol):return True
    sha=digest(parent);m,_=load_model(parent,device);m.requires_grad_(False);parts=[];new=0;started=time.monotonic()
    for ix,b in enumerate(DataLoader(data,batch_size=cfg['bank_batch_size'],shuffle=False,collate_fn=collate)):
        path=out/f'chunk{ix:04d}.npz';meta=path.with_suffix('.json')
        prov=dict(protocol=protocol,parent_sha256=sha,batch=ix,seed=700000+fold*100000+seed*1000+ix,role='train')
        if meta.exists():
            saved=read_json(meta)
            if saved['provenance']!=prov or digest(path)!=saved['sha256']:raise ValueError('Candidate chunk changed')
        else:
            if storage.STOP or time.monotonic()>=deadline or (max_batches is not None and new>=max_batches):return False
            seed_all(prov['seed']);b=storage.to_device(b,device);g=cfg['group'];n=len(b['y'])
            greedy=rollout(m,b['h'],b['mask'],cfg['temperature'],greedy=True)
            sampled=rollout(m,b['h'].repeat_interleave(g,0),b['mask'].repeat_interleave(g,0),cfg['temperature'])
            probs=torch.cat([greedy['logits'].softmax(1)[:,None],sampled['logits'].softmax(1).view(n,g,6)],1)
            actions=torch.cat([greedy['actions'][:,None],sampled['actions'].view(n,g,4)],1)
            index,kind=choose_targets(probs,b['y'])
            atomic_npz(path,names=np.array(b['names']),actors=np.array(b['actors']),y=b['y'].cpu().numpy(),prob=probs.cpu().numpy(),
                actions=actions.cpu().numpy(),target_index=index.cpu().numpy(),kind=kind.cpu().numpy())
            atomic_json(meta,dict(provenance=prov,sha256=digest(path)));new+=1
        with np.load(path,allow_pickle=False) as z:parts.append({k:z[k].copy() for k in z.files})
    merged={k:np.concatenate([a[k] for a in parts]) for k in parts[0]}
    np.testing.assert_array_equal(merged['names'],[r['name'] for r in data.rows]);np.testing.assert_array_equal(merged['y'],[r['y'] for r in data.rows])
    idx,kind=choose_targets(torch.from_numpy(merged['prob']),torch.from_numpy(merged['y']))
    np.testing.assert_array_equal(idx.numpy(),merged['target_index']);np.testing.assert_array_equal(kind.numpy(),merged['kind'])
    atomic_npz(out/'candidates.npz',**merged)
    if digest(parent)!=sha:raise ValueError('Parent checkpoint changed')
    info=dict(protocol=protocol,sha256=digest(out/'candidates.npz'),parent_sha256=sha,n=len(kind),role='train',
        preserve_correct=int((kind==1).sum()),rescuable_wrong=int((kind==2).sum()),unsupported_wrong=int((kind==0).sum()),
        original_greedy_accuracy=float((kind==1).float().mean()),candidate_correct_fraction=float((kind>0).float().mean()),
        elapsed_seconds_this_call=time.monotonic()-started)
    atomic_json(out/'complete.json',info);print(dict(candidate_bank=str(out),**{k:info[k] for k in ['n','preserve_correct','rescuable_wrong','unsupported_wrong']}),flush=True)
    return True

class Bank:
    def __init__(self,path,data):
        if data.role!='train':raise ValueError('Targets cannot be attached to validation data')
        if not done(path):raise ValueError('Incomplete bank')
        self.sha=digest(Path(path)/'candidates.npz')
        with np.load(Path(path)/'candidates.npz',allow_pickle=False) as a:
            np.testing.assert_array_equal(a['names'],[r['name'] for r in data.rows]);np.testing.assert_array_equal(a['y'],[r['y'] for r in data.rows])
            self.names=a['names'].copy();self.kind=a['kind'].copy();self.actions=a['actions'][np.arange(len(self.names)),a['target_index']].copy()
        self.lookup={str(n):i for i,n in enumerate(self.names)}
    def batch(self,names,device):
        ix=[self.lookup[str(n)] for n in names]
        return torch.tensor(self.actions[ix],device=device),torch.tensor(self.kind[ix],device=device)

@torch.no_grad()
def diagnose(model,data,bank,cfg,device):
    if data.role!='train':raise ValueError('Candidate mechanism metrics use TRAIN only')
    counts=dict(n=0,correct=0,eligible=0,target_match=0,prefix_matches=0,rescuable=0,rescued=0,preserve=0,preserved=0);hinge_sum=0.
    for b in DataLoader(data,batch_size=cfg['batch_size'],shuffle=False,collate_fn=collate):
        b=storage.to_device(b,device);actions,kind=bank.batch(b['names'],device);eligible=kind>0
        r=rollout(model,b['h'],b['mask'],cfg['temperature'],greedy=True);correct=r['logits'].argmax(1)==b['y']
        scores=prefix_logits(model,b['h'],b['mask'],actions,cfg['temperature']);_,hinge=action_terms(scores,actions,cfg['margin'])
        counts['n']+=len(kind);counts['correct']+=int(correct.sum());counts['eligible']+=int(eligible.sum())
        counts['target_match']+=int(((r['actions']==actions).all(1)&eligible).sum())
        counts['prefix_matches']+=int(((scores.argmax(2)==actions)&eligible[:,None]).sum())
        counts['rescuable']+=int((kind==2).sum());counts['rescued']+=int((correct&(kind==2)).sum())
        counts['preserve']+=int((kind==1).sum());counts['preserved']+=int((correct&(kind==1)).sum())
        hinge_sum+=float((hinge.mean(1)*eligible).sum())
    div=lambda a,b:a/b if b else None
    return dict(**counts,greedy_train_accuracy=div(counts['correct'],counts['n']),target_sequence_agreement=div(counts['target_match'],counts['eligible']),
        target_prefix_top1=div(counts['prefix_matches'],4*counts['eligible']),mean_margin_violation=div(hinge_sum,counts['eligible']),
        rescue_realization=div(counts['rescued'],counts['rescuable']),preserved_correct_fraction=div(counts['preserved'],counts['preserve']))
