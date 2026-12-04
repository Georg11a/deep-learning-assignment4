import argparse,datetime,fcntl,json,os,sys,time,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8');os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'cache/matplotlib'))
import numpy as np
import torch,scipy
from speechlab.common import read_json,digest,signature
from experiments.cross_actor_round4.data import FoldFrames,atomic_json,atomic_npz
from experiments.hard_readout_round1 import engine as storage
from experiments.query_constraints_round8 import geometry,linear,replay
HERE=Path(__file__).resolve().parent

def folder(root,f,s):return Path(root)/f'fold{f}/seed{s}'

def preflight(a):
    p7=read_json(Path(a.source)/'protocol.json');p5=read_json(Path(a.parent)/'protocol.json');p4=read_json(Path(a.round4)/'protocol.json')
    expected=read_json(HERE/'expected_source.json');contract=read_json(HERE/'base_contract.json')
    if any(bool(p['smoke'])!=a.smoke for p in [p7,p5,p4]):raise ValueError('Use matching smoke/full source directories')
    if p7['source_signature']!=signature(p5) or p5['source_protocol_signature']!=signature(p4):raise ValueError('Source chain differs')
    if not a.smoke and signature(p7)!=expected['round7_signature']:raise ValueError('Use audited round-seven source')
    if str(torch.__version__)!=p7['torch_version']:raise ValueError('Use original PyTorch '+p7['torch_version'])
    if not read_json(Path(a.source)/'summary/status.json')['complete']:raise ValueError('Round seven incomplete')
    for name,sha in contract.items():
        if digest(ROOT/name)!=sha:raise ValueError('Dependency changed '+name)
    cfg=read_json(HERE/'config.json')
    if a.smoke:cfg.update(per_kind=2,solver_seconds=3.)
    seeds=[23] if a.smoke else [7,11,23];selections={};assets={};features={}
    for fold in p7['folds']:
        f=fold['fold'];fd=Path(a.round4)/f'fold_cache/fold{f}';info=read_json(fd/'prepared.json')
        if digest(fd/'prepared.json')!=p7['fold_features'][str(f)] or digest(fd/'pca.npz')!=info['pca_sha256']:raise ValueError('Fold metadata changed')
        rows=[r for r in fold['rows'] if r['role']=='train']
        if set(fold['train_actors']) & (set(fold['inner_actors'])|set(fold['outer_actors'])|set(p4['plan']['old_test_actors_excluded'])):raise ValueError('Actor overlap')
        for r in rows:
            path=fd/'frames'/(r['name']+'.npz')
            if not path.exists():raise FileNotFoundError('Need original TRAIN frame cache: '+str(path))
            if digest(path)!=info['frame_sha256'][r['name']]:raise ValueError('TRAIN features changed')
        features[str(f)]=signature({r['name']:info['frame_sha256'][r['name']] for r in rows})
        for s in seeds:
            k=f'fold{f}/seed{s}';d=folder(a.source,f,s);parent=folder(a.parent,f,s)/'RL/final.pt'
            aa=dict(parent=digest(parent),rank=digest(d/'RANK/final.pt'),bank=digest(d/'bank/candidates.npz'),rank_info=digest(d/'RANK/run_info.json'))
            if aa['parent']!=p7['parents'][k] or aa['rank']!=read_json(d/'RANK/run_info.json')['final_sha256'] or aa['bank']!=read_json(d/'bank/complete.json')['sha256']:raise ValueError('Source assets changed')
            if not a.smoke and aa!=expected['assets'][k]:raise ValueError('Not the audited source assets')
            with np.load(d/'bank/candidates.npz',allow_pickle=False) as b:
                np.testing.assert_array_equal(b['names'],[r['name'] for r in rows]);np.testing.assert_array_equal(b['y'],[r['y'] for r in rows])
            assets[k]=aa;selections[k]=geometry.selection(d/'bank/candidates.npz',cfg['per_kind'])
    hashes={str(x.relative_to(ROOT)):digest(x) for x in HERE.glob('*.py')};hashes.update(contract)
    return dict(version='query_constraints_round8_v1',smoke=a.smoke,cfg=cfg,folds=p7['folds'],seeds=seeds,selections=selections,assets=assets,
        feature_hashes=features,source_signature=signature(p7),torch_version=str(torch.__version__),numpy_version=np.__version__,scipy_version=scipy.__version__,device=a.device,code_hashes=hashes,
        no_sgd=True,fits_diagnostic_queries=True,inner_evaluated=False,outer_evaluated=False,test_evaluated=False,
        scope='TRAIN-only diagnostic on preselected fixed targets; auxiliary LP fitting is not a deployable or independently validated model',
        bounds='coordinatewise query delta from round-five RL-final: +/-0.1 and +/-1.0; no unbounded-capacity claim',
        objective='minimum mean per-example hinge at each fixed target prefix, without KL; nearest-to-round7 tie-break attempted for joint margin 0.1 witnesses',
        limits='Feasibility applies to sampled path constraints and stored float32 geometry evaluated in float64; infeasibility is numerically checked within the stated box. Timeouts remain unresolved without a checked witness/certificate.')

def cases(selected,cfg):
    groups=dict(preserve=[i for i,x in enumerate(selected) if x['kind']==1],rescue=[i for i,x in enumerate(selected) if x['kind']==2],joint=list(range(len(selected))),alternate=list(range(len(selected))))
    for group,ids in groups.items():
        for margin in cfg['margins']:
            for radius in cfg['radii']:
                for step in range(4):
                    yield dict(id=f'shared/{group}/margin_{margin:g}/radius_{radius:g}/step{step}',group=group,ids=ids,alternate=group=='alternate',margin=margin,radius=radius,step=step,
                        polish=group=='joint' and margin==.1)
    for i in range(len(selected)):
        for step in range(4):yield dict(id=f'individual/clip{i:03d}/step{step}',group='individual',ids=[i],alternate=False,margin=.1,radius=1.,step=step,polish=False)

def case_provenance(protocol,manifest,spec):return dict(protocol=protocol,geometry_sha256=manifest,case=spec)

def valid_case(out,prov):
    out=Path(out)
    if not (out/'result.json').exists():return False
    r=read_json(out/'result.json')
    if r['provenance']!=prov or digest(out/'witness.npz')!=r['witness_sha256']:raise ValueError('LP artifact/protocol changed')
    return True

def solve_model(out,selected,cfg,sig,deadline):
    out=Path(out);geoms,q0,qrank=geometry.load(out/'geometry');manifest=digest(out/'geometry/complete.json')
    for spec in cases(selected,cfg):
        dest=out/'lp'/spec['id'];prov=case_provenance(sig,manifest,spec)
        if valid_case(dest,prov):continue
        if storage.STOP or time.monotonic()>=deadline:return False
        C,b,owner,frames=linear.constraints(geoms,spec['ids'],spec['step'],spec['alternate'],q0,cfg['temperature'],spec['margin'])
        result,delta,lam=linear.solve(C,b,owner,len(spec['ids']),spec['radius'],cfg,qrank[spec['step']]-q0[spec['step']],spec['polish'])
        support=[]
        for j in np.argsort(-lam)[:16]:
            if lam[j]<=0:continue
            item=selected[spec['ids'][int(owner[j])]];support.append(dict(name=item['name'],kind=item['kind'],competitor_frame=int(frames[j]),multiplier=float(lam[j])))
        dest.mkdir(parents=True,exist_ok=True);atomic_npz(dest/'witness.npz',delta=np.array([]) if delta is None else delta,multipliers=lam)
        atomic_json(dest/'result.json',dict(provenance=prov,witness_sha256=digest(dest/'witness.npz'),support=support,**result))
        if spec['group']!='individual' and spec['step']==3:print(dict(case=spec['id'],classification=result['classification'],solver_status=result['solver_status']),flush=True)
    return True

def run_replays(a,p,fold,s,out,deadline):
    f=fold['fold'];k=f'fold{f}/seed{s}';sig=signature(p);selected=p['selections'][k];_,q0,qrank=geometry.load(out/'geometry')
    parent=folder(a.parent,f,s)/'RL/final.pt';rank_info=folder(a.source,f,s)/'RANK/run_info.json';bank_path=folder(a.source,f,s)/'bank'
    data=FoldFrames(Path(a.round4)/f'fold_cache/fold{f}',fold,'train')
    candidates=[('SOURCE',q0,'initial_train_mechanism',None,[]),('RANK',qrank,'final_train_mechanism',None,[])]
    for radius in p['cfg']['radii']:
        vectors=[];feasible=True;casehashes=[]
        for step in range(4):
            d=out/'lp'/f'shared/joint/margin_0.1/radius_{radius:g}/step{step}';r=read_json(d/'result.json');casehashes.append(digest(d/'result.json'))
            with np.load(d/'witness.npz',allow_pickle=False) as z:delta=z['delta'].copy()
            if delta.shape!=(q0.shape[1],):vectors=[];feasible=False;break
            vectors.append(q0[step]+delta);feasible &= r['classification']=='verified_feasible'
        candidates.append((f'LP_radius_{radius:g}',np.stack(vectors) if len(vectors)==4 else None,None,bool(feasible),casehashes))
    try:
        for name,q,source_key,feasible,ch in candidates:
            if storage.STOP or time.monotonic()>=deadline:return False
            prov=dict(protocol=sig,method=name,assets=p['assets'][k],case_hashes=ch,role='train')
            replay.evaluate(parent,rank_info,data,bank_path,q,selected,out/'train_replay'/name,p['cfg'],torch.device(a.device),prov,source_key,feasible)
        return True
    finally:data.release()

def operate(a,p,deadline=float('inf')):
    sig=signature(p)
    for fold in p['folds']:
        f=fold['fold'];data=FoldFrames(Path(a.round4)/f'fold_cache/fold{f}',fold,'train')
        for s in p['seeds']:
            if storage.STOP or time.monotonic()>=deadline:return False
            k=f'fold{f}/seed{s}';out=folder(a.out,f,s);parent=folder(a.parent,f,s)/'RL/final.pt';rank=folder(a.source,f,s)/'RANK/final.pt'
            geometry.extract(parent,rank,data,p['selections'][k],out/'geometry',p['cfg'],torch.device(a.device),sig)
        data.release()
    if a.stage=='extract':return True
    for fold in p['folds']:
        for s in p['seeds']:
            k=f"fold{fold['fold']}/seed{s}"
            if not solve_model(folder(a.out,fold['fold'],s),p['selections'][k],p['cfg'],sig,deadline):return False
    if a.stage=='solve':return True
    for fold in p['folds']:
        for s in p['seeds']:
            if not run_replays(a,p,fold,s,folder(a.out,fold['fold'],s),deadline):return False
    return True

def package(out,partial=False):
    from experiments.query_constraints_round8.reporting import summarize
    st=summarize(out)
    if not st['complete'] and not partial:raise ValueError('Incomplete; resume or package --allow-partial')
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d_%H%M%SUTC');target=ROOT/f'hw4-round8-query-constraints-results-{stamp}.zip'
    files=[x for x in Path(out).rglob('*') if x.is_file() and x.name!='.lock' and '.tmp' not in x.name]
    files += [x for x in HERE.rglob('*') if x.is_file() and '__pycache__' not in x.parts]
    files += [ROOT/'scripts/run_round8_query_constraints.sh']+list((ROOT/'logs').glob('round8_query_constraints_*'))
    with zipfile.ZipFile(target,'x',zipfile.ZIP_DEFLATED) as z:
        for x in files:z.write(x,str(x.relative_to(ROOT)) if x.is_relative_to(ROOT) else 'external/'+str(x.relative_to(out)))
    print('DOWNLOAD '+str(target));return target

def main():
    pa=argparse.ArgumentParser();pa.add_argument('stage',choices=['preflight','extract','solve','run','summarize','package'])
    pa.add_argument('--source',default='runs/round7_greedy_alignment_v1');pa.add_argument('--parent',default='runs/round5_controlled_rl_v1');pa.add_argument('--round4',default='runs/round4_cross_actor_v1')
    pa.add_argument('--out',default='runs/round8_query_constraints_v1');pa.add_argument('--device',choices=['cpu','cuda'],default='cuda');pa.add_argument('--smoke',action='store_true')
    pa.add_argument('--max-minutes',type=float,default=120);pa.add_argument('--allow-partial',action='store_true');a=pa.parse_args();os.chdir(ROOT);a.out=str(Path(a.out).resolve())
    for path in [a.source,a.parent,a.round4,str(ROOT/'runs/full')]:
        src=Path(path).resolve();out=Path(a.out)
        if out==src or out.is_relative_to(src) or src.is_relative_to(out):raise ValueError('Use separate output directory')
    from experiments.query_constraints_round8.reporting import summarize
    if a.stage=='summarize':print(json.dumps(summarize(a.out),indent=2));return
    if a.stage=='package':package(a.out,a.allow_partial);return
    if a.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    p=preflight(a);out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    with open(out/'.lock','a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('Another process owns this output')
        if (out/'protocol.json').exists() and read_json(out/'protocol.json')!=p:raise ValueError('Output protocol changed')
        atomic_json(out/'protocol.json',p);ncase=sum(len(list(cases(v,p['cfg']))) for v in p['selections'].values())
        print(json.dumps(dict(preflight='PASS',source_models=len(p['assets']),lp_cases=ncase,smoke=a.smoke,no_sgd=True,fits_diagnostic_queries=True)),flush=True)
        if a.stage=='preflight':return
        storage.register_signals();done=operate(a,p,time.monotonic()+60*a.max_minutes)
        print(json.dumps(summarize(out),indent=2))
        if not done:print('Saved progress. Rerun the same command. GPU may be idle while HiGHS solves on CPU.')
if __name__=='__main__':main()
