import argparse,datetime,fcntl,json,os,sys,time,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8');os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'cache/matplotlib'))
import torch,numpy as np
from speechlab.common import read_json,digest,signature
from experiments.cross_actor_round4.data import FoldFrames,atomic_json
from experiments.hard_readout_round1 import engine as storage
from experiments.controlled_rl_round5.engine import load_model,evaluate,save_eval,existing_eval,replay_check
from experiments.greedy_alignment_round7 import bank
from experiments.greedy_alignment_round7.engine import METHODS,train,complete
HERE=Path(__file__).resolve().parent

def folder(root,f,s):return Path(root)/f'fold{f}/seed{s}'

def preflight(a):
    p5=read_json(Path(a.source)/'protocol.json');p4=read_json(Path(a.round4)/'protocol.json');expected=read_json(HERE/'expected_source.json')
    if p5['smoke']!=a.smoke or p4['smoke']!=a.smoke:raise ValueError('Use matching smoke/full source directories')
    if signature(p4)!=p5['source_protocol_signature']:raise ValueError('Wrong round-four source')
    if not a.smoke and signature(p5)!=expected['source_signature']:raise ValueError('Use audited round-five results')
    if str(torch.__version__)!=p5['torch_version']:raise ValueError('Use original PyTorch environment '+p5['torch_version'])
    if not read_json(Path(a.source)/'summary/status.json')['complete']:raise ValueError('Round five incomplete')
    contract=read_json(HERE/'base_contract.json')
    for name,sha in contract.items():
        if digest(ROOT/name)!=sha:raise ValueError('Dependency changed '+name)
    cfg=read_json(HERE/'config.json');cfg['dim']=p5['cfg']['dim'];seeds=[23] if a.smoke else [7,11,23]
    if a.smoke:cfg.update(epochs=2,group=4)
    parents={};refs={};features={}
    for fold in p5['folds']:
        f=fold['fold'];fd=Path(a.round4)/f'fold_cache/fold{f}';info=read_json(fd/'prepared.json')
        if digest(fd/'prepared.json')!=p5['fold_features'][str(f)] or digest(fd/'pca.npz')!=info['pca_sha256']:raise ValueError('Fold cache changed')
        for n,sha in info['frame_sha256'].items():
            path=fd/'frames'/(n+'.npz')
            if not path.exists():raise FileNotFoundError('Need original GPU round-four frame cache: '+str(path))
            if digest(path)!=sha:raise ValueError('Frame changed: '+n)
        features[str(f)]=digest(fd/'prepared.json')
        for s in seeds:
            d=folder(a.source,f,s)/'RL';k=f'fold{f}/seed{s}';sha=digest(d/'final.pt')
            if sha!=read_json(d/'run_info.json')['final_sha256']:raise ValueError('Parent changed')
            if not a.smoke and sha!=expected['parents'][k]:raise ValueError('Not the audited RL-final parent')
            parents[k]=sha
            for role in ['inner','outer']:
                rsha=digest(d/(role+'_final')/'predictions.npz');rk=k+'/'+role
                if not a.smoke and rsha!=expected['references'][rk]:raise ValueError('Source predictions changed')
                refs[rk]=rsha
    hashes={str(x.relative_to(ROOT)):digest(x) for x in HERE.glob('*.py')};hashes.update(contract)
    return dict(version='greedy_alignment_round7_v1',smoke=a.smoke,cfg=cfg,seeds=seeds,folds=p5['folds'],parents=parents,references=refs,fold_features=features,
        source_signature=signature(p5),code_hashes=hashes,torch_version=str(torch.__version__),numpy_version=np.__version__,device=a.device,
        primary='Fixed additional epoch 10 greedy OUTER OOF Macro-F1; primary contrast RANK minus IMITATE',
        controls='RANK versus continued original RL and unchanged RL-final; all use same initial weights',
        trainable='queries only',target_data='TRAIN only; fixed parent greedy plus eight sampled trajectories; preserve correct greedy, rescue incorrect greedy when a correct sample exists',
        budget='Same data, epochs and optimizer update counts; not equal compute. IMITATE and RANK share bank, prefix states, KL and optimizer settings.',
        limitations='Post-test exploratory reuse of actor folds; ranking is a local fixed-prefix surrogate, not a guarantee of greedy generalization.',old_test_evaluated=False)

def status(out,p):
    n=len(p['folds'])*len(p['seeds']);banks=trained=outer=0;sig=signature(p)
    for f in p['folds']:
        for s in p['seeds']:
            d=folder(out,f['fold'],s);banks+=int(bank.done(d/'bank',sig));trained+=sum(complete(d/m) for m in METHODS)
            outer+=sum((d/m/'outer_final/evaluation.json').exists() for m in ['BASE']+METHODS)
    return dict(complete=banks==n and trained==3*n and outer==4*n,banks_completed=banks,banks_expected=n,trained=trained,expected_trained=3*n,
        outer_evaluations=outer,expected_outer_evaluations=4*n,smoke=p['smoke'],old_test_evaluated=False)

def operate(a,p,deadline=float('inf')):
    sig=signature(p);dev=torch.device(a.device)
    for fold in p['folds']:
        f=fold['fold'];tr=FoldFrames(Path(a.round4)/f'fold_cache/fold{f}',fold,'train')
        for s in p['seeds']:
            parent=folder(a.source,f,s)/'RL/final.pt';dest=folder(a.out,f,s)
            if not bank.prepare(parent,tr,dest/'bank',p['cfg'],dev,sig,f,s,deadline):return False
        tr.release()
    if a.stage=='bank':return True
    for fold in p['folds']:
        f=fold['fold'];fd=Path(a.round4)/f'fold_cache/fold{f}';tr=FoldFrames(fd,fold,'train');inner=FoldFrames(fd,fold,'inner')
        for s in p['seeds']:
            parent=folder(a.source,f,s)/'RL/final.pt';dest=folder(a.out,f,s)
            for m in METHODS:
                if not train(parent,tr,inner,dest/'bank',dest/m,m,f,s,p['cfg'],dev,sig,deadline):return False
        tr.release();inner.release()
    if a.stage=='train':return True
    return outer_eval(a,p,deadline)

def outer_eval(a,p,deadline=float('inf')):
    out=Path(a.out);sig=signature(p);st=status(out,p)
    if st['trained']!=st['expected_trained'] or st['banks_completed']!=st['banks_expected']:raise ValueError('OUTER locked until all banks and training finish')
    hashes={}
    for f in p['folds']:
        for s in p['seeds']:
            for m in METHODS:
                d=folder(out,f['fold'],s)/m;hashes[str((d/'final.pt').relative_to(out))]=digest(d/'final.pt')
    gate=dict(protocol=sig,hashes=hashes,parents=p['parents'])
    if (out/'outer_gate.json').exists() and read_json(out/'outer_gate.json')!=gate:raise ValueError('Outer-gated weights changed')
    atomic_json(out/'outer_gate.json',gate)
    for fold in p['folds']:
        f=fold['fold'];data=FoldFrames(Path(a.round4)/f'fold_cache/fold{f}',fold,'outer')
        for s in p['seeds']:
            for m in ['BASE']+METHODS:
                if storage.STOP or time.monotonic()>=deadline:return False
                parent=folder(a.source,f,s)/'RL/final.pt';ck=parent if m=='BASE' else folder(out,f,s)/m/'final.pt'
                if digest(parent)!=p['parents'][f'fold{f}/seed{s}']:raise ValueError('Parent changed')
                dest=folder(out,f,s)/m/'outer_final';prov=dict(protocol=sig,checkpoint_sha256=digest(ck),method=m,role='outer',endpoint='final')
                if existing_eval(dest,prov):continue
                model,_=load_model(ck,torch.device(a.device));model.requires_grad_(False);score,arrays=evaluate(model,data,torch.device(a.device))
                if m=='BASE':
                    ref=parent.parent/'outer_final/predictions.npz'
                    if digest(ref)!=p['references'][f'fold{f}/seed{s}/outer']:raise ValueError('Source OUTER reference changed')
                    replay_check(arrays,ref)
                save_eval(dest,score,arrays,prov)
        data.release()
    return True

def package(out,partial=False):
    from experiments.greedy_alignment_round7.reporting import summarize
    s=summarize(out)
    if not s['complete'] and not partial:raise ValueError('Incomplete; resume or package --allow-partial')
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d_%H%M%SUTC');target=ROOT/f'hw4-round7-greedy-alignment-results-{stamp}.zip'
    paths=[x for x in Path(out).rglob('*') if x.is_file() and x.name not in ['last.pt','.lock'] and '.tmp' not in x.name and not x.name.startswith('chunk')]
    paths += [x for x in HERE.rglob('*') if x.is_file() and '__pycache__' not in x.parts]
    paths += [ROOT/'scripts/run_round7_greedy_alignment.sh']+list((ROOT/'logs').glob('round7_greedy_alignment_*'))
    with zipfile.ZipFile(target,'x',zipfile.ZIP_DEFLATED) as z:
        for x in paths:z.write(x,str(x.relative_to(ROOT)) if x.is_relative_to(ROOT) else 'external/'+str(x.relative_to(out)))
    print('DOWNLOAD '+str(target));return target

def main():
    pa=argparse.ArgumentParser();pa.add_argument('stage',choices=['preflight','bank','train','evaluate','run','summarize','package'])
    pa.add_argument('--source',default='runs/round5_controlled_rl_v1');pa.add_argument('--round4',default='runs/round4_cross_actor_v1')
    pa.add_argument('--out',default='runs/round7_greedy_alignment_v1');pa.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    pa.add_argument('--smoke',action='store_true');pa.add_argument('--max-minutes',type=float,default=120);pa.add_argument('--allow-partial',action='store_true')
    a=pa.parse_args();os.chdir(ROOT);out=Path(a.out).resolve();a.out=str(out)
    for source in [Path(a.source).resolve(),Path(a.round4).resolve(),ROOT/'runs/full']:
        if out==source or out.is_relative_to(source) or source.is_relative_to(out):raise ValueError('Use separate output directory')
    from experiments.greedy_alignment_round7.reporting import summarize
    if a.stage=='summarize':print(json.dumps(summarize(out),indent=2));return
    if a.stage=='package':package(out,a.allow_partial);return
    if a.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    p=preflight(a);out.mkdir(parents=True,exist_ok=True)
    with open(out/'.lock','a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('Another job owns output')
        if (out/'protocol.json').exists() and read_json(out/'protocol.json')!=p:raise ValueError('Output protocol changed')
        atomic_json(out/'protocol.json',p);print(json.dumps(dict(preflight='PASS',source_models=len(p['parents']),training_runs=3*len(p['parents']),smoke=a.smoke)),flush=True)
        if a.stage=='preflight':return
        storage.register_signals();deadline=time.monotonic()+60*a.max_minutes
        done=outer_eval(a,p,deadline) if a.stage=='evaluate' else operate(a,p,deadline)
        print(json.dumps(summarize(out),indent=2))
        if not done:print('Saved progress. Rerun the same command to continue.')
if __name__=='__main__':main()
