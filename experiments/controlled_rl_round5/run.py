import argparse,datetime,fcntl,json,os,sys,time,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8');os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'cache/matplotlib'))
import torch,numpy as np
from speechlab.common import read_json,digest,signature
from experiments.cross_actor_round4.data import FoldFrames,atomic_json
from experiments.hard_readout_round1 import engine as storage
from experiments.controlled_rl_round5.engine import diagnose,train,complete,load_model,evaluate,save_eval,existing_eval,replay_check
HERE=Path(__file__).resolve().parent

def folder(out,f,s):return Path(out)/f'fold{f}'/f'seed{s}'

def status(out,p):
    n=len(p['seeds'])*len(p['folds']);diagnostics=trained=outer=0
    for f in p['folds']:
        for s in p['seeds']:
            d=folder(out,f['fold'],s)
            diagnostics+=int((d/'diagnosis/complete.json').exists())
            trained+=sum(complete(d/m) for m in ['CE','RL'])
            outer+=sum((d/m/('outer_'+e)/'evaluation.json').exists() for m in ['BASE','CE','RL'] for e in ['final','best'])
    return dict(complete=diagnostics==n and trained==2*n and outer==6*n,diagnostics=diagnostics,expected_diagnostics=n,
        trained=trained,expected_trained=2*n,outer_evaluations=outer,expected_outer_evaluations=6*n,smoke=p['smoke'],old_test_evaluated=False)

def preflight(args):
    source=Path(args.source).resolve();sp=read_json(source/'protocol.json');cfg=read_json(HERE/'config.json')
    if bool(sp['smoke'])!=bool(args.smoke):raise ValueError('Smoke requires round-four smoke source; full requires full source')
    if not args.smoke and signature(sp)!=read_json(HERE/'expected_source.json')['protocol_signature']:raise ValueError('Use original audited round-four output')
    if str(torch.__version__)!=sp['torch_version']:raise ValueError('Use round-four PyTorch environment '+sp['torch_version'])
    for name,sha in read_json(HERE/'base_contract.json').items():
        if digest(ROOT/name)!=sha:raise ValueError('Base source changed '+name)
    seeds=[23] if args.smoke else [7,11,23];cfg['dim']=sp['config']['dim']
    if args.smoke:cfg.update(epochs=2,group=4,diagnostic_repeats=2)
    folds=sp['plan']['folds'];parents={};features={}
    for f in folds:
        fd=source/'fold_cache'/f"fold{f['fold']}";info=read_json(fd/'prepared.json')
        if not args.smoke and digest(fd/'prepared.json')!=read_json(HERE/'expected_source.json')['fold_features'][str(f['fold'])]:raise ValueError('Original fold feature manifest changed')
        if digest(fd/'pca.npz')!=info['pca_sha256']:raise ValueError('Fold PCA changed')
        for name,sha in info['frame_sha256'].items():
            path=fd/'frames'/(name+'.npz')
            if not path.exists():raise FileNotFoundError('Need original GPU round-four fold_cache/frames; result ZIP alone is insufficient: '+str(path))
            if digest(path)!=sha:raise ValueError('Fold features changed '+name)
        features[str(f['fold'])]=digest(fd/'prepared.json')
        for s in seeds:
            d=folder(source,f['fold'],s)/'L_ALIGN';meta=read_json(d/'run_info.json')
            sha=digest(d/'best.pt')
            if sha!=meta['best_sha256']:raise ValueError('Parent changed')
            if not args.smoke and sha!=read_json(HERE/'expected_source.json')['parents'][f"fold{f['fold']}/seed{s}"]:raise ValueError('Wrong parent')
            parents[f"fold{f['fold']}/seed{s}"]=sha
    hashes={str(x.relative_to(ROOT)):digest(x) for x in sorted(HERE.glob('*.py'))}
    hashes.update(read_json(HERE/'base_contract.json'))
    return dict(version='controlled_rl_round5_v1',smoke=args.smoke,cfg=cfg,seeds=seeds,folds=folds,parents=parents,fold_features=features,
        source_protocol_signature=signature(sp),code_hashes=hashes,torch_version=str(torch.__version__),numpy_version=np.__version__,device=args.device,
        primary='Fixed 10 additional epochs; compare RL minus CE on pooled outer predictions',secondary='Inner-selected checkpoint including initialization',
        budget='Same unique train clips, epochs, batches, optimizer updates; RL uses more trajectory compute',
        trainable='Frame selector queries only in both CE and RL; frozen projector, GRU and classifier',
        reward='1 if deterministic class argmax after sampled frames equals training label, otherwise 0',
        status='Post-test exploratory reuse of existing actor folds; not independent confirmatory evaluation',old_test_evaluated=False)

def operate(args,p,deadline):
    out=Path(args.out).resolve();src=Path(args.source).resolve();sig=signature(p);dev=torch.device(args.device)
    for f in p['folds']:
        inner=FoldFrames(src/'fold_cache'/f"fold{f['fold']}",f,'inner')
        for seed in p['seeds']:
            d=folder(out,f['fold'],seed);parent=folder(src,f['fold'],seed)/'L_ALIGN/best.pt'
            if not diagnose(parent,inner,d/'diagnosis',p['cfg'],dev,sig,deadline):return False
        inner.release()
    if args.stage=='diagnose':return True
    for f in p['folds']:
        fd=src/'fold_cache'/f"fold{f['fold']}";tr=FoldFrames(fd,f,'train');inner=FoldFrames(fd,f,'inner')
        for seed in p['seeds']:
            d=folder(out,f['fold'],seed);parent=folder(src,f['fold'],seed)/'L_ALIGN/best.pt'
            for method in ['CE','RL']:
                if not train(parent,tr,inner,d/method,method,seed,f['fold'],p['cfg'],dev,sig,deadline):return False
        tr.release();inner.release()
    if args.stage=='train':return True
    return outer_eval(args,p,deadline)

def outer_eval(args,p,deadline):
    out=Path(args.out).resolve();src=Path(args.source).resolve();state=status(out,p);sig=signature(p)
    if state['trained']!=state['expected_trained'] or state['diagnostics']!=state['expected_diagnostics']:raise ValueError('Outer evaluation locked until all diagnostics and training finish')
    hashes={}
    for f in p['folds']:
        for s in p['seeds']:
            d=folder(out,f['fold'],s)
            for method in ['CE','RL']:
                for ep in ['final','best']:hashes[str((d/method/(ep+'.pt')).relative_to(out))]=digest(d/method/(ep+'.pt'))
    gate=dict(protocol=sig,hashes=hashes,parents=p['parents'])
    if (out/'outer_gate.json').exists() and read_json(out/'outer_gate.json')!=gate:raise ValueError('Outer-gated models changed')
    atomic_json(out/'outer_gate.json',gate)
    for f in p['folds']:
        data=FoldFrames(src/'fold_cache'/f"fold{f['fold']}",f,'outer')
        for s in p['seeds']:
            for method in ['BASE','CE','RL']:
                for ep in ['final','best']:
                    if time.monotonic()>=deadline:return False
                    parent=folder(src,f['fold'],s)/'L_ALIGN/best.pt'
                    path=parent if method=='BASE' else folder(out,f['fold'],s)/method/(ep+'.pt')
                    dest=folder(out,f['fold'],s)/method/('outer_'+ep)
                    prov=dict(protocol=sig,checkpoint_sha256=digest(path),method=method,endpoint=ep,role='outer')
                    if existing_eval(dest,prov):continue
                    model,_=load_model(path,torch.device(args.device));score,a=evaluate(model,data,torch.device(args.device))
                    if method=='BASE':replay_check(a,parent.parent/'outer_best/predictions.npz')
                    save_eval(dest,score,a,prov)
        data.release()
    return True

def package(out,partial):
    from experiments.controlled_rl_round5.reporting import summarize
    s=summarize(out)
    if not s['complete'] and not partial:raise ValueError('Incomplete: resume or package --allow-partial')
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d_%H%M%SUTC');target=ROOT/f'hw4-round5-controlled-rl-results-{stamp}.zip'
    paths=[x for x in Path(out).rglob('*') if x.is_file() and x.name not in ['last.pt','.lock'] and '.tmp' not in x.name]
    paths += [x for x in HERE.rglob('*') if x.is_file() and '__pycache__' not in x.parts]
    paths += [ROOT/'scripts/run_round5_controlled_rl.sh']+list((ROOT/'logs').glob('round5_controlled_rl_*'))
    with zipfile.ZipFile(target,'x',zipfile.ZIP_DEFLATED) as z:
        for x in paths:z.write(x,str(x.relative_to(ROOT)) if x.is_relative_to(ROOT) else 'external/'+str(x.relative_to(out)))
    print('DOWNLOAD '+str(target))

def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['preflight','diagnose','train','evaluate','run','summarize','package'])
    parser.add_argument('--source',default='runs/round4_cross_actor_v1');parser.add_argument('--out',default='runs/round5_controlled_rl_v1')
    parser.add_argument('--device',choices=['cpu','cuda'],default='cuda');parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--max-minutes',type=float,default=120);parser.add_argument('--allow-partial',action='store_true');a=parser.parse_args();os.chdir(ROOT)
    out=Path(a.out).resolve();src=Path(a.source).resolve()
    if out==src or out.is_relative_to(src) or src.is_relative_to(out) or out.is_relative_to(ROOT/'runs/full'):raise ValueError('Use separate output directory')
    if a.stage in ['summarize','package']:
        if a.stage=='package':package(out,a.allow_partial)
        else:
            from experiments.controlled_rl_round5.reporting import summarize
            print(json.dumps(summarize(out),indent=2))
        return
    if a.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    p=preflight(a);out.mkdir(parents=True,exist_ok=True)
    with open(out/'.lock','a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('Another job owns output')
        if (out/'protocol.json').exists() and read_json(out/'protocol.json')!=p:raise ValueError('Protocol changed')
        atomic_json(out/'protocol.json',p);print(json.dumps(dict(preflight='PASS',source_models=len(p['parents']),training_runs=2*len(p['parents']),smoke=a.smoke)),flush=True)
        if a.stage=='preflight':return
        storage.register_signals();deadline=time.monotonic()+a.max_minutes*60
        done=outer_eval(a,p,deadline) if a.stage=='evaluate' else operate(a,p,deadline)
        from experiments.controlled_rl_round5.reporting import summarize
        print(json.dumps(summarize(out),indent=2))
        if not done:print('Saved progress. Rerun same command to resume.')
if __name__=='__main__':main()
