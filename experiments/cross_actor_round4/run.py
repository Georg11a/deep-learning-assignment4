"""Three actor folds; nested checkpoint selection; frozen protocol and resumable training."""
import argparse
import datetime
import fcntl
import json
import os
from pathlib import Path
import sys
import time
import zipfile
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'cache/matplotlib'))
import torch
import numpy as np
import sklearn
from speechlab.common import read_json,digest,signature
from experiments.hard_readout_round1 import engine as storage
from experiments.cross_actor_round4.data import make_plan,source_identity,audit_raw,prepare_fold,FoldFrames,atomic_json
from experiments.cross_actor_round4.engine import METHODS,train_one,completed,evaluate_outer
HERE=Path(__file__).resolve().parent


def code_hashes():
    paths=list(HERE.glob('*.py'))+[ROOT/p for p in read_json(HERE/'base_contract.json')]
    return {str(p.relative_to(ROOT)):digest(p) for p in sorted(paths)}


def run_folder(out,fold,seed,method):return Path(out)/f'fold{fold}'/f'seed{seed}'/method


def status(out,protocol):
    warmup=branches=outer=0;missing=[]
    for f in protocol['plan']['folds']:
        for seed in protocol['config']['seeds']:
            for method in ['WARMUP']+METHODS:
                d=run_folder(out,f['fold'],seed,method)
                if completed(d):
                    if method=='WARMUP':warmup+=1
                    else:
                        branches+=1
                        for ep in ['best','final']:
                            if (d/('outer_'+ep)/'evaluation.json').exists():outer+=1
                else:missing.append(str(d.relative_to(out)))
    expected=len(protocol['plan']['folds'])*len(protocol['config']['seeds'])
    return dict(complete=branches==expected*3 and warmup==expected and outer==expected*6,
        warmup_completed=warmup,warmup_expected=expected,branches_completed=branches,branches_expected=expected*3,
        outer_evaluations_completed=outer,outer_evaluations_expected=expected*6,training_complete=not missing,
        smoke=protocol['smoke'],old_test_evaluated=False,missing_training=missing)


def build_protocol(args):
    manifest=read_json(Path(args.cache)/'manifest.json')
    expected=read_json(HERE/'expected_source.json')
    if source_identity(manifest)!=expected['manifest_identity']:raise ValueError('Original CREMA-D manifest/extractor identity differs')
    for p,sha in read_json(HERE/'base_contract.json').items():
        if digest(ROOT/p)!=sha:raise ValueError('Released base source differs: '+p)
    plan=make_plan(manifest,args.smoke)
    if not args.smoke and (len(plan['eligible_actors'])!=73 or len(plan['folds'][0]['rows'])!=5967):raise ValueError('Requires original 73 train/val actors, 5967 clips')
    cfg=read_json(HERE/'config.json')
    if args.smoke:cfg.update(seeds=[23],dim=16,pca_max_frames=1000,warmup_epochs=2,adapt_epochs=3,hard_initial_epochs=1,hard_anneal_epochs=2)
    print(f"Auditing raw frozen SSL: {len(plan['folds'][0]['rows'])} clips; no old test files",flush=True)
    audit=audit_raw(args.cache,manifest,plan)
    protocol=dict(version='cross_actor_round4_v1',smoke=args.smoke,config=cfg,plan=plan,raw_audit=audit,
        code_hashes=code_hashes(),torch_version=str(torch.__version__),numpy_version=np.__version__,sklearn_version=sklearn.__version__,device=args.device,
        primary_endpoint='Outer predictions from inner-selected checkpoints, pooled out-of-fold Macro-F1 per training seed',
        secondary_endpoint='Fixed final adaptation epoch outer predictions',
        outer_used_for_training_or_selection=False,old_test_evaluated=False,
        status='Post-test exploratory repartitioning of previously studied train+validation actors; not a new independent dataset.')
    return protocol


def execute(args,protocol,deadline):
    out=Path(args.out).resolve();cfg=protocol['config'];sig=signature(protocol);dev=torch.device(args.device)
    for fold in protocol['plan']['folds']:
        fd=out/'fold_cache'/f"fold{fold['fold']}"
        if not prepare_fold(args.cache,fd,fold,cfg,protocol['raw_audit'],deadline):return False
        if args.stage=='prepare':continue
        train=FoldFrames(fd,fold,'train');inner=FoldFrames(fd,fold,'inner')
        provenance=read_json(fd/'prepared.json')
        # Compact identity binds PCA, input frames and actor partition.
        fid=dict(prepared_sha256=digest(fd/'prepared.json'),pca_sha256=provenance['pca_sha256'],
                 train_actors=fold['train_actors'],inner_actors=fold['inner_actors'],outer_actors=fold['outer_actors'])
        for seed in cfg['seeds']:
            parent=run_folder(out,fold['fold'],seed,'WARMUP')
            if not train_one(train,inner,parent,'WARMUP',seed,fold['fold'],cfg,fid,dev,sig,deadline=deadline):return False
            for method in METHODS:
                if not train_one(train,inner,run_folder(out,fold['fold'],seed,method),method,seed,fold['fold'],cfg,fid,dev,sig,parent,deadline):return False
        train.release();inner.release()
    if args.stage in ['prepare','train']:return True
    return evaluate_all(args,protocol,deadline)


def evaluate_all(args,protocol,deadline=float('inf')):
    out=Path(args.out).resolve();s=status(out,protocol)
    if not s['training_complete']:raise ValueError('Outer evaluation is locked until ALL warmups and branches finish; resume run.')
    sig=signature(protocol)
    frozen={}
    for fold in protocol['plan']['folds']:
        for seed in protocol['config']['seeds']:
            for method in METHODS:
                d=run_folder(out,fold['fold'],seed,method)
                frozen[str(d.relative_to(out))]={ep:digest(d/(ep+'.pt')) for ep in ['best','final']}
    gate=dict(protocol_signature=sig,checkpoint_sha256=frozen,all_training_complete=True,selection_uses_inner_only=True)
    if (out/'outer_gate.json').exists() and read_json(out/'outer_gate.json')!=gate:raise ValueError('Models changed after opening outer evaluation')
    atomic_json(out/'outer_gate.json',gate)
    for fold in protocol['plan']['folds']:
        fd=out/'fold_cache'/f"fold{fold['fold']}"
        if not prepare_fold(args.cache,fd,fold,protocol['config'],protocol['raw_audit'],deadline):return False
        outer=FoldFrames(fd,fold,'outer')
        for seed in protocol['config']['seeds']:
            for method in METHODS:
                if time.monotonic()>=deadline:return False
                evaluate_outer(run_folder(out,fold['fold'],seed,method),outer,torch.device(args.device),sig)
                print(f"Outer evaluated: fold{fold['fold']} seed{seed} {method}",flush=True)
        outer.release()
    return True


def package(out,allow_partial=False):
    from experiments.cross_actor_round4.reporting import summarize
    state=summarize(out)
    if not state['complete'] and not allow_partial:raise ValueError('Incomplete; resume or package --allow-partial for diagnosis')
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d_%H%M%SUTC')
    path=ROOT/f'hw4-round4-cross-actor-results-{stamp}.zip'
    files=[p for p in Path(out).rglob('*') if p.is_file() and p.name not in ['last.pt','.lock'] and '.tmp' not in p.name and 'frames' not in p.parts]
    files += [p for p in HERE.rglob('*') if p.is_file() and '__pycache__' not in p.parts]
    files += [ROOT/'scripts/run_round4_cross_actor.sh']+list((ROOT/'logs').glob('round4_cross_actor_*'))
    with zipfile.ZipFile(path,'x',zipfile.ZIP_DEFLATED) as z:
        for p in files:
            arc=str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else 'external_runs/'+str(p.relative_to(out));z.write(p,arc)
    print('DOWNLOAD '+str(path),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['preflight','prepare','train','evaluate','run','summarize','package'])
    p.add_argument('--cache',default='cache/full');p.add_argument('--out',default='runs/round4_cross_actor_v1')
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda');p.add_argument('--smoke',action='store_true')
    p.add_argument('--max-minutes',type=float,default=120.);p.add_argument('--allow-partial',action='store_true')
    args=p.parse_args();os.chdir(ROOT);out=Path(args.out).resolve();cache=Path(args.cache).resolve()
    protected=[ROOT/'runs/full',ROOT/'runs/round1_hard_v1',ROOT/'runs/round2_selector_v1',ROOT/'runs/round3_inference_v1',cache]
    if any(out==q or out.is_relative_to(q) or q.is_relative_to(out) for q in protected):raise ValueError('Use a separate round-four output directory')
    if args.stage in ['summarize','package']:
        if args.stage=='package':package(out,args.allow_partial)
        else:
            from experiments.cross_actor_round4.reporting import summarize
            print(json.dumps(summarize(out),indent=2))
        return 0
    if args.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    protocol=build_protocol(args);out.mkdir(parents=True,exist_ok=True)
    with open(out/'.lock','a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('Another job owns this output directory')
        if (out/'protocol.json').exists() and read_json(out/'protocol.json')!=protocol:raise ValueError('Protocol/cache/code/environment changed; do not mix runs')
        atomic_json(out/'protocol.json',protocol)
        print(json.dumps(dict(preflight='PASS',smoke=args.smoke,folds=3,seeds=protocol['config']['seeds'],
            expected_warmups=3*len(protocol['config']['seeds']),expected_branches=9*len(protocol['config']['seeds']),
            fold_actor_counts=[{k:len(f[k+'_actors']) for k in ['train','inner','outer']} for f in protocol['plan']['folds']],
            old_test_excluded=18)),flush=True)
        if args.stage=='preflight':return 0
        storage.register_signals();deadline=time.monotonic()+args.max_minutes*60
        done=evaluate_all(args,protocol,deadline) if args.stage=='evaluate' else execute(args,protocol,deadline)
        from experiments.cross_actor_round4.reporting import summarize
        print(json.dumps(summarize(out),indent=2),flush=True)
        if not done:print('Saved progress. Resume unchanged run command; outer evaluation stays locked until training completes.',flush=True)
    return 0


if __name__=='__main__':sys.exit(main())
