"""Frozen INNER-only diagnosis. No training, optimizer, gradients or checkpoint writes."""
import argparse,datetime,fcntl,json,os,signal,sys,time,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'cache/matplotlib'))
import numpy as np
import torch
from speechlab.common import read_json,digest,signature
from experiments.cross_actor_round4.data import FoldFrames,atomic_json
from experiments.controlled_rl_round5.engine import load_model,evaluate,save_eval,existing_eval,replay_check
HERE=Path(__file__).resolve().parent
STOP=False

def stop(signum,frame):
    global STOP
    STOP=True

def key(f,s,m):return f'fold{f}/seed{s}/{m}'

def checkpoint(args,f,s,m):
    if m=='BASE':return Path(args.round4)/f'fold{f}/seed{s}/L_ALIGN/best.pt'
    return Path(args.source)/key(f,s,m)/'final.pt'

def reference(args,f,s,m,temp,draw):
    d=Path(args.source)/f'fold{f}/seed{s}'
    if m=='BASE':return d/f'diagnosis/temp_{temp:g}/draw{draw}/predictions.npz'
    if temp==0:return d/m/'inner_final/predictions.npz'
    return None

def cases(p):
    for fold in p['folds']:
        for seed in p['seeds']:
            for method in ['BASE','CE','RL']:
                for temp in [0.,.1]:
                    for draw in range(1 if temp==0 else p['repeats']):
                        yield fold,seed,method,temp,draw

def location(out,f,s,m,temp,draw):return Path(out)/key(f,s,m)/f'temp_{temp:g}/draw{draw}'

def provenance(p,f,s,m,temp,draw,psig=None):
    return dict(protocol=psig or signature(p),checkpoint_sha256=p['checkpoints'][key(f,s,m)],fold=f,seed=s,
        method=m,temperature=temp,draw=draw,sampling_seed=1001+draw,role='inner',no_training=True)

def preflight(args):
    r4=Path(args.round4);r5=Path(args.source);p4=read_json(r4/'protocol.json');p5=read_json(r5/'protocol.json')
    if bool(p4['smoke'])!=args.smoke or bool(p5['smoke'])!=args.smoke:raise ValueError('Use matching smoke or full source directories')
    if signature(p4)!=p5['source_protocol_signature']:raise ValueError('Round-four source protocol differs')
    if str(torch.__version__)!=p5['torch_version']:raise ValueError('Use original round-five PyTorch '+p5['torch_version'])
    expected=read_json(HERE/'expected_source.json')
    if not args.smoke and signature(p5)!=expected['round5_signature']:raise ValueError('Use audited full round-five results')
    contract=read_json(HERE/'base_contract.json')
    for name,sha in contract.items():
        if digest(ROOT/name)!=sha:raise ValueError('Dependency code changed: '+name)
    if any(contract.get(k)!=v for k,v in p5['code_hashes'].items()):raise ValueError('Round-five code contract differs')
    if not read_json(r5/'summary/status.json')['complete']:raise ValueError('Round five must be complete')
    seeds=[23] if args.smoke else [7,11,23];folds=p5['folds'];checkpoints={};refs={};features={}
    for fold in folds:
        f=fold['fold'];fd=r4/f'fold_cache/fold{f}';info=read_json(fd/'prepared.json')
        if digest(fd/'prepared.json')!=p5['fold_features'][str(f)]:raise ValueError('Fold cache manifest differs')
        if digest(fd/'pca.npz')!=info['pca_sha256']:raise ValueError('Fold PCA changed')
        names=[r['name'] for r in fold['rows'] if r['role']=='inner']
        for name in names:
            path=fd/'frames'/(name+'.npz')
            if not path.exists():raise FileNotFoundError('Need original GPU round-four INNER frame cache: '+str(path))
            if digest(path)!=info['frame_sha256'][name]:raise ValueError('INNER features changed: '+name)
        features[str(f)]=signature({n:info['frame_sha256'][n] for n in names})
        for s in seeds:
            for m in ['BASE','CE','RL']:
                ck=checkpoint(args,f,s,m);sha=digest(ck);k=key(f,s,m)
                target=p5['parents'][f'fold{f}/seed{s}'] if m=='BASE' else read_json(r5/k/'run_info.json')['final_sha256']
                if sha!=target:raise ValueError('Checkpoint changed: '+str(ck))
                if not args.smoke and sha!=expected['checkpoints'][k]:raise ValueError('Not the audited final checkpoint')
                checkpoints[k]=sha
                for temp in [0.,.1]:
                    for draw in range(1 if temp==0 else (2 if args.smoke else 20)):
                        ref=reference(args,f,s,m,temp,draw)
                        if ref is None:continue
                        rk=f'{k}/temp_{temp:g}/draw{draw}';rsha=digest(ref)
                        if not args.smoke and rsha!=expected['references'][rk]:raise ValueError('Round-five reference predictions changed')
                        refs[rk]=rsha
    hashes={str(x.relative_to(ROOT)):digest(x) for x in HERE.glob('*.py')};hashes.update(contract)
    return dict(version='final_sampling_round6_v1',smoke=args.smoke,folds=folds,seeds=seeds,repeats=2 if args.smoke else 20,
        temperatures=[0.,.1],checkpoints=checkpoints,references=refs,inner_features=features,code_hashes=hashes,
        source_signature=signature(p5),round4_signature=signature(p4),torch_version=str(torch.__version__),numpy_version=np.__version__,device=args.device,
        no_training=True,outer_evaluated=False,test_evaluated=False,
        scope='Post-test exploratory INNER-only diagnosis; existing actors used for model selection, not independent validation',
        primary='RL-final minus BASE and CE-final at temperature 0.1; compare the corresponding greedy differences',
        aggregation='Equal mean of fold/seed metrics; no probability ensemble, no OOF interpretation',
        pairing='Same draw seeds 1001..1020, batch size 32, order and categorical sampler across models; paired random streams, not identical actions')

def validate_rows(a,fold):
    rows=[r for r in fold['rows'] if r['role']=='inner']
    for k,rk in [('names','name'),('y','y'),('actors','actor')]:np.testing.assert_array_equal(a[k],[r[rk] for r in rows])

def frozen_evaluate(model,data,device,temp,seed):
    if data.role!='inner':raise ValueError('This experiment permits INNER only')
    model.eval()
    for param in model.parameters():param.requires_grad_(False)
    if any(param.requires_grad or param.grad is not None for param in model.parameters()):raise ValueError('Expected fully frozen clean model')
    with torch.no_grad():return evaluate(model,data,device,temp,seed)

def run(args,p,deadline=float('inf'),max_new=None):
    out=Path(args.out);last=None;model=data=None;new=0;psig=signature(p)
    try:
        for fold,s,m,temp,draw in cases(p):
            f=fold['fold'];dest=location(out,f,s,m,temp,draw);prov=provenance(p,f,s,m,temp,draw,psig)
            if existing_eval(dest,prov):continue
            if STOP or time.monotonic()>=deadline or (max_new is not None and new>=max_new):return False
            ck=checkpoint(args,f,s,m)
            if digest(ck)!=p['checkpoints'][key(f,s,m)]:raise ValueError('Checkpoint changed during diagnosis')
            if last!=(f,s,m):
                if data is not None:data.release()
                model,_=load_model(ck,torch.device(args.device));data=FoldFrames(Path(args.round4)/f'fold_cache/fold{f}',fold,'inner');last=(f,s,m)
            score,a=frozen_evaluate(model,data,torch.device(args.device),temp,1001+draw);validate_rows(a,fold)
            ref=reference(args,f,s,m,temp,draw)
            if ref is not None:
                rk=f'{key(f,s,m)}/temp_{temp:g}/draw{draw}'
                if digest(ref)!=p['references'][rk]:raise ValueError('Reference predictions changed')
                diff=replay_check(a,ref)
                dest.mkdir(parents=True,exist_ok=True);atomic_json(dest/'replay.json',dict(max_probability_difference=diff,actions_and_classes_equal=True))
            save_eval(dest,score,a,prov);new+=1
            if draw==0 or draw==p['repeats']-1:print(dict(fold=f,seed=s,method=m,temperature=temp,draw=draw,f1=score['macro_f1']),flush=True)
        for fold in p['folds']:
            for s in p['seeds']:
                for m in ['BASE','CE','RL']:
                    if digest(checkpoint(args,fold['fold'],s,m))!=p['checkpoints'][key(fold['fold'],s,m)]:raise ValueError('Input checkpoint changed')
        return True
    finally:
        if data is not None:data.release()

def package(out,allow_partial=False):
    from experiments.final_sampling_round6.reporting import summarize
    s=summarize(out)
    if not s['complete'] and not allow_partial:raise ValueError('Incomplete; resume or use package --allow-partial')
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d_%H%M%SUTC');target=ROOT/f'hw4-round6-final-sampling-results-{stamp}.zip'
    files=[x for x in Path(out).rglob('*') if x.is_file() and x.name!='.lock' and '.tmp' not in x.name]
    files += [x for x in HERE.rglob('*') if x.is_file() and '__pycache__' not in x.parts]
    files += [ROOT/'scripts/run_round6_final_sampling.sh']+list((ROOT/'logs').glob('round6_final_sampling_*'))
    with zipfile.ZipFile(target,'x',zipfile.ZIP_DEFLATED) as z:
        for x in files:z.write(x,str(x.relative_to(ROOT)) if x.is_relative_to(ROOT) else 'external/'+str(x.relative_to(out)))
    print('DOWNLOAD '+str(target));return target

def main():
    pa=argparse.ArgumentParser();pa.add_argument('stage',choices=['preflight','run','summarize','package'])
    pa.add_argument('--source',default='runs/round5_controlled_rl_v1');pa.add_argument('--round4',default='runs/round4_cross_actor_v1')
    pa.add_argument('--out',default='runs/round6_final_sampling_v1');pa.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    pa.add_argument('--smoke',action='store_true');pa.add_argument('--max-minutes',type=float,default=120);pa.add_argument('--allow-partial',action='store_true')
    a=pa.parse_args();os.chdir(ROOT);out=Path(a.out).resolve()
    for src in [Path(a.source).resolve(),Path(a.round4).resolve(),ROOT/'runs/full']:
        if out==src or out.is_relative_to(src) or src.is_relative_to(out):raise ValueError('Use separate output directory')
    from experiments.final_sampling_round6.reporting import summarize
    if a.stage=='summarize':print(json.dumps(summarize(out),indent=2));return
    if a.stage=='package':package(out,a.allow_partial);return
    if a.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    p=preflight(a);out.mkdir(parents=True,exist_ok=True)
    with open(out/'.lock','a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('Another process owns this output')
        if (out/'protocol.json').exists() and read_json(out/'protocol.json')!=p:raise ValueError('Output protocol changed')
        atomic_json(out/'protocol.json',p);print(json.dumps(dict(preflight='PASS',models=len(p['checkpoints']),evaluations=len(list(cases(p))),smoke=a.smoke,no_training=True)),flush=True)
        if a.stage=='preflight':return
        signal.signal(signal.SIGTERM,stop)
        if hasattr(signal,'SIGUSR1'):signal.signal(signal.SIGUSR1,stop)
        done=run(a,p,time.monotonic()+60*a.max_minutes)
        print(json.dumps(summarize(out),indent=2))
        if not done:print('Progress saved. Rerun the same command to continue.')
if __name__=='__main__':main()
