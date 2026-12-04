import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .common import EMOTIONS,device,seed_all,write_json
from .data import Corpus,collate
from .metrics import metrics
from .train import batch_device,load_checkpoint,predict


def pair_metrics(rows,prob,representations):
    pred=prob.argmax(1);y=np.array([r['y'] for r in rows]);rng=np.random.default_rng(7)
    result={};norm=representations/(np.linalg.norm(representations,axis=1,keepdims=True)+1e-9)
    for kind in ['change_emotion','change_actor']:
        pairs=[]
        for i,a in enumerate(rows):
            for j in range(i+1,len(rows)):
                b=rows[j]
                if a['sentence']!=b['sentence']:continue
                good=(a['actor']==b['actor'] and a['y']!=b['y']) if kind=='change_emotion' else (
                    a['actor']!=b['actor'] and a['y']==b['y'] and a['level']==b['level'])
                if good:pairs.append((i,j))
        if not pairs:result[kind]={'n':0};continue
        pairs=np.array(pairs)
        if len(pairs)>5000:pairs=pairs[rng.choice(len(pairs),5000,replace=False)]
        a,b=pairs.T
        # Preserve each class's predictions and latent distribution while destroying matching.
        perm=np.arange(len(rows))
        for label in range(6):
            ii=np.where(y==label)[0];perm[ii]=rng.permutation(ii)
        result[kind]=dict(n=len(pairs),prediction_flip=float((pred[a]!=pred[b]).mean()),
            both_correct=float(((pred[a]==y[a])&(pred[b]==y[b])).mean()),
            cosine_distance=float((1-(norm[a]*norm[b]).sum(1)).mean()),
            class_conditional_shuffle_distance=float((1-(norm[perm[a]]*norm[perm[b]]).sum(1)).mean()),
            note='Matched observational pairs, not isolated causal interventions; overlapping pairs are not independent.')
    return result


@torch.no_grad()
def diagnostics(model,corpus,dev,hard=False):
    rng=np.random.default_rng(17);representations=[];ground=[];shuffled=[];drops=[];drops_correct=[]
    model.eval()
    for i in range(len(corpus)):
        item=corpus[i];b=batch_device(collate([item]),dev)
        r=model.rollout(b['h'],b['mask'],greedy=True) if hard else model(b['h'],b['mask'])
        representations.append(r['z'].mean(1)[0].cpu().numpy())
        with np.load(corpus.cache/'evidence'/f"{item['name']}.npz") as ev:
            is_dtw=str(ev['status'])=='dtw'
        if is_dtw:
            if hard:
                attention=torch.nn.functional.one_hot(r['actions'],num_classes=len(item['h'])).float().mean(1)[0]
            else:attention=r['frame_attention'].mean(1)[0]
            a=attention.cpu().numpy();w=item['w'];ground.append(float(len(w)*np.dot(a,w)))
            shift=int(rng.integers(1,len(w))) if len(w)>1 else 0
            shuffled.append(float(len(w)*np.dot(a,np.roll(w,shift))))
        if model.kind not in ['slots','recurrent'] or len(corpus.candidates[i])==0:continue
        donor=int(rng.choice(corpus.candidates[i]));db=batch_device(collate([corpus[donor]]),dev)
        dr=model.rollout(db['h'],db['mask'],greedy=True) if hard else model(db['h'],db['mask'])
        cls=r['logits'].argmax(-1).item();top=r['readout'][0,cls].argmax().item()
        random=int(rng.integers(model.k));y=item['y'];base=r['logits'].softmax(-1)[0,y].item();ds=[]
        for k in [top,random]:
            z=r['z'].clone();replacement=dr['z'][0,k]
            replacement=replacement*torch.linalg.vector_norm(z[0,k])/torch.linalg.vector_norm(replacement).clamp_min(1e-8)
            z[0,k]=replacement
            changed,_=model.classify_slots(z);ds.append(base-changed.softmax(-1)[0,y].item())
        drops.append(ds)
        if cls==y:drops_correct.append(ds)
    def mean_pair(x):return np.mean(x,axis=0).tolist() if x else None
    return np.stack(representations),dict(grounding_n=len(ground),
        weak_evidence_enrichment=float(np.mean(ground)) if ground else None,
        circular_shift_control=float(np.mean(shuffled)) if shuffled else None,
        replacement_n=len(drops),top_random_probability_drop=mean_pair(drops),
        correct_only_top_random_drop=mean_pair(drops_correct),
        intervention='Norm-matched same-actor/sentence different-label donor, fixed other slots, recomputed class readout. Model-level dependence, not proof of causal acoustic evidence.')


@torch.no_grad()
def gain_results(model,corpus,dev,hard=False,baseline=None,seed=7):
    p={}
    for db in [0,-6,6]:
        preds=[]
        for i,r in enumerate(corpus.rows):
            path=corpus.cache/f'gain_{db}'/(r['name']+'.npz')
            if not path.exists():return None
            with np.load(path) as d:
                if baseline:
                    from .baseline import predict_features
                    pr=predict_features(d['acoustic'][None],baseline,seed)[0]
                else:
                    h=torch.tensor(d['h'].astype(np.float32),device=dev)[None];mask=torch.ones(h.shape[:2],dtype=torch.bool,device=dev)
                    out=model.rollout(h,mask,greedy=True) if hard else model(h,mask)
                    pr=out['logits'].softmax(-1)[0].cpu().numpy()
            preds.append(pr)
        p[db]=np.stack(preds)
    y=np.array([r['y'] for r in corpus.rows]);clean=p[0]
    return {str(db):dict(metrics(p[db],y),flip=float((p[db].argmax(1)!=clean.argmax(1)).mean()),
                       probability_tv=float((np.abs(p[db]-clean).sum(1)/2).mean())) for db in [-6,6]}


def run(args):
    seed_all(args.seed);dev=device(args.device);corpus=Corpus(args.cache,args.split)
    hard=args.hard;model=None;ck={}
    if args.baseline:
        from .baseline import cached
        names=np.array([r['name'] for r in corpus.rows]);y=np.array([r['y'] for r in corpus.rows])
        prob=cached(names,args.baseline,args.seed);diag={};pairs={}
    else:
        model,ck=load_checkpoint(args.checkpoint,dev)
        if ck['cache_identity']!=corpus.identity:raise ValueError('Checkpoint and cache identity differ')
        hard=hard or ck.get('inference')=='hard'
        prob,y,names=predict(model,corpus,dev,hard=hard)
        rep,diag=diagnostics(model,corpus,dev,hard);pairs=pair_metrics(corpus.rows,prob,rep)
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    np.savez(out/'predictions.npz',prob=prob,y=y,names=names,actors=np.array([r['actor'] for r in corpus.rows]))
    with open(out/'cases.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(['name','actor','true','predicted','correct','confidence']+[f'p_{c}' for c in EMOTIONS])
        for r,p in zip(corpus.rows,prob):w.writerow([r['name'],r['actor'],r['emotion'],EMOTIONS[p.argmax()],int(p.argmax()==r['y']),float(p.max()),*p.tolist()])
    result=dict(metrics=metrics(prob,y),diagnostics=diag,pairs=pairs,
                gain=gain_results(model,corpus,dev,hard,args.baseline,args.seed) if args.gain else None,
                split=args.split,purpose=corpus.manifest['purpose'],seed=args.seed,cache_identity=corpus.identity,
                baseline=args.baseline,inference='hard' if hard else 'soft',checkpoint=str(args.checkpoint))
    write_json(out/'evaluation.json',result);print(result['metrics'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--cache',required=True);p.add_argument('--checkpoint')
    p.add_argument('--baseline',choices=['B','C']);p.add_argument('--seed',type=int,default=7)
    p.add_argument('--split',choices=['val','test'],default='val');p.add_argument('--out',required=True)
    p.add_argument('--device',default='auto');p.add_argument('--hard',action='store_true');p.add_argument('--gain',action='store_true')
    a=p.parse_args()
    if bool(a.checkpoint)==bool(a.baseline):p.error('Specify exactly one of --checkpoint / --baseline')
    run(a)
