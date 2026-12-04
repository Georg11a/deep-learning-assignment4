import argparse,datetime,fcntl,os,sys,time,zipfile,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT));HERE=Path(__file__).resolve().parent
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8');os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'cache/matplotlib'))
import torch,numpy as np,scipy
from speechlab.common import read_json,digest,signature
from experiments.cross_actor_round4.data import FoldFrames,atomic_json
from experiments.hard_readout_round1 import engine as storage
from experiments.query_constraints_round8 import geometry,linear,replay
from experiments.query_constraints_round8.run import preflight as p8_preflight
from experiments.full_constraints_round9 import solver,cores
from experiments.full_constraints_round9.selection import selection

def specs():
    for family,alternate,margin in [('original',False,.1),('alternate',True,.1),('weak_margin',False,.0001)]:
        for step in range(4):yield dict(id=f'{family}/step{step}',family=family,alternate=alternate,margin=margin,step=step)

def preflight(a):
    base=p8_preflight(a);old=read_json(Path(a.round8)/'protocol.json');expected=read_json(HERE/'expected_source.json')
    if not read_json(Path(a.round8)/'summary/status.json')['complete'] or old['smoke']!=a.smoke:raise ValueError('Need matching completed Round8')
    if not a.smoke and signature(old)!=expected['round8_signature']:raise ValueError('Use audited Round8 run')
    for k in ['source_signature','assets','feature_hashes','folds','seeds']:
        if old[k]!=base[k]:raise ValueError('Round8 source chain differs: '+k)
    for name,sha in read_json(HERE/'base_contract.json').items():
        if digest(ROOT/name)!=sha:raise ValueError('Dependency changed: '+name)
    cfg=read_json(HERE/'config.json')
    if a.smoke:cfg.update(max_iterations=12,solver_seconds=3.,retry_solver_seconds=6.,core_sizes=[4,8,16],core_solver_seconds=3.,individual_solver_seconds=2.)
    selected={k:selection(Path(a.source)/k/'bank/candidates.npz') for k in base['assets']}
    for key,items in selected.items():
        with np.load(Path(a.source)/key/'bank/candidates.npz') as b:
            assert {x['index'] for x in items}==set(np.flatnonzero(b['kind']>0))
    code={str(x.relative_to(ROOT)):digest(x) for x in HERE.glob('*.py')};code.update(read_json(HERE/'base_contract.json'))
    return dict(version='full_constraints_round9_v1',cfg=cfg,smoke=a.smoke,device=a.device,torch_version=str(torch.__version__),numpy_version=np.__version__,scipy_version=scipy.__version__,
        folds=base['folds'],seeds=base['seeds'],assets=base['assets'],feature_hashes=base['feature_hashes'],source_signature=base['source_signature'],round8_signature=signature(old),
        selected=selected,replay_selected=old['selections'],code_hashes=code,inner_evaluated=False,outer_evaluated=False,test_evaluated=False,no_sgd=True,fits_diagnostic_queries=True,
        scope='ALL eligible TRAIN fixed targets (unsupported clips have no correct bank target); all TRAIN clips still enter deployment replay and KL.',
        objective='Mean fixed-prefix hinge, separately per step, bounded +/-1 from Round5 RL-final. No KL in LP; original hinge+0.02 KL is measured in replay only.',
        termination='Full constraint upper bound minus checked dual lower bound <= gap_absolute + gap_relative*upper; completeness and convergence are separate.',
        decision='A certified shared conflict plus individually feasible core motivates testing input conditioning, not architectural necessity. A feasible alternative assignment proves target choice matters; one failed alternative cannot rule out multipath solutions.')

def operate(a,p,deadline=float('inf')):
    sig=signature(p);out=Path(a.out)
    for fold in p['folds']:
        data=FoldFrames(Path(a.round4)/f"fold_cache/fold{fold['fold']}",fold,'train')
        try:
            for s in p['seeds']:
                if storage.STOP or time.monotonic()>=deadline:return False
                key=f"fold{fold['fold']}/seed{s}"
                geometry.extract(Path(a.parent)/key/'RL/final.pt',Path(a.source)/key/'RANK/final.pt',data,p['selected'][key],out/key/'geometry',p['cfg'],torch.device(a.device),sig)
        finally:data.release()
    if a.stage=='extract':return True
    # All primary models first; secondary target/margin controls follow.
    for family in ['original','alternate','weak_margin']:
        for key,items in p['selected'].items():
            if storage.STOP or time.monotonic()>=deadline:return False
            root=out/key;gm=digest(root/'geometry/complete.json');ss=[s for s in specs() if s['family']==family]
            if all(solver.finished(root/'lp'/s['id'],dict(protocol=sig,geometry_sha256=gm,case=s)) for s in ss):continue
            geoms,q0,qr=geometry.load(root/'geometry')
            for spec in ss:
                prov=dict(protocol=sig,geometry_sha256=gm,case=spec)
                if solver.finished(root/'lp'/spec['id'],prov):continue
                if storage.STOP or time.monotonic()>=deadline:return False
                C,b,owner,frames=linear.constraints(geoms,list(range(len(items))),spec['step'],spec['alternate'],q0,p['cfg']['temperature'],spec['margin'])
                if not solver.solve(C,b,owner,frames,len(items),p['cfg']['radius'],p['cfg'],qr[spec['step']]-q0[spec['step']],root/'lp'/spec['id'],prov,deadline):return False
                del C,b,owner,frames
            del geoms
    if a.stage=='solve':return True
    for key,items in p['selected'].items():
        if storage.STOP or time.monotonic()>=deadline:return False
        root=out/key;geoms,q0,qr=geometry.load(root/'geometry')
        if not cores.run(root,geoms,items,q0,qr,p['cfg'],sig,deadline):return False
        del geoms
    if a.stage=='cores':return True
    for fold in p['folds']:
        for s in p['seeds']:
            key=f"fold{fold['fold']}/seed{s}";root=out/key
            with np.load(root/'geometry/queries.npz') as z:q0=z['q0'].astype(float);qr=z['qrank'].astype(float)
            methods=[('SOURCE',q0,'initial_train_mechanism',None,[]),('RANK',qr,'final_train_mechanism',None,[])]
            for family,method in [('original','FULL_LP'),('alternate','ALT_LP')]:
                q=[];hashes=[];feasible=True
                for k in range(4):
                    dest=root/'lp'/f'{family}/step{k}';r=read_json(dest/'result.json');hashes.append(digest(dest/'result.json'))
                    with np.load(dest/'witness.npz') as z:q.append(q0[k]+z['delta'])
                    feasible &= r['classification']=='verified_feasible'
                # Only original targets match R8's selected-path replay diagnostic.
                methods.append((method,np.stack(q),None,feasible if family=='original' else None,hashes))
            data=FoldFrames(Path(a.round4)/f"fold_cache/fold{fold['fold']}",fold,'train')
            try:
                for name,q,sourcekey,feasible,hashes in methods:
                    if storage.STOP or time.monotonic()>=deadline:return False
                    prov=dict(protocol=sig,method=name,assets=p['assets'][key],case_hashes=hashes,role='train')
                    replay.evaluate(Path(a.parent)/key/'RL/final.pt',Path(a.source)/key/'RANK/run_info.json',data,Path(a.source)/key/'bank',q,p['replay_selected'][key],root/'train_replay'/name,p['cfg'],torch.device(a.device),prov,sourcekey,feasible)
                    e=read_json(root/'train_replay'/name/'evaluation.json')
                    if name=='FULL_LP':
                        hinge=np.mean([read_json(root/'lp'/f'original/step{k}/result.json')['upper'] for k in range(4)])
                        if abs(e['mean_hinge']-hinge)>2e-5:raise ValueError('Full TRAIN geometry versus actual hinge replay differs')
                        if feasible and e['counts']['target_match']!=e['counts']['eligible']:raise ValueError('Full feasible path witness not reproduced in actual greedy')
            finally:data.release()
    return True

def package(out,partial=False,include_geometry=False):
    from experiments.full_constraints_round9.reporting import summarize
    status=summarize(out)
    if not status['complete'] and not partial:raise ValueError('Incomplete: resume or explicitly package --allow-partial')
    target=ROOT/('hw4-round9-full-constraints-results-'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d_%H%M%SUTC')+'.zip')
    files=[]
    for x in Path(out).rglob('*'):
        if not x.is_file() or x.name=='.lock' or '.tmp' in x.name or 'iterations' in x.parts:continue
        if not include_geometry and x.parent.name=='geometry' and x.name.startswith('clip'):continue
        files.append(x)
    files += [x for x in HERE.rglob('*') if x.is_file() and '__pycache__' not in x.parts]+[ROOT/'scripts/run_round9_full_constraints.sh']+list((ROOT/'logs').glob('round9_full_constraints_*'))
    with zipfile.ZipFile(target,'x',zipfile.ZIP_DEFLATED) as z:
        for x in files:z.write(x,x.relative_to(ROOT) if x.is_relative_to(ROOT) else Path('external')/x.relative_to(out))
    print('DOWNLOAD '+str(target));return target

def main():
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['preflight','extract','solve','cores','run','summarize','package'])
    for name,default in [('source','runs/round7_greedy_alignment_v1'),('parent','runs/round5_controlled_rl_v1'),('round4','runs/round4_cross_actor_v1'),('round8','runs/round8_query_constraints_v1'),('out','runs/round9_full_constraints_v1')]:ap.add_argument('--'+name,default=default)
    ap.add_argument('--device',choices=['cpu','cuda'],default='cuda');ap.add_argument('--smoke',action='store_true');ap.add_argument('--max-minutes',type=float,default=120);ap.add_argument('--allow-partial',action='store_true');ap.add_argument('--include-geometry',action='store_true');a=ap.parse_args();os.chdir(ROOT);a.out=str(Path(a.out).resolve())
    for path in [a.source,a.parent,a.round4,a.round8,str(ROOT/'runs/full')]:
        src=Path(path).resolve();dest=Path(a.out)
        if src==dest or src.is_relative_to(dest) or dest.is_relative_to(src):raise ValueError('Use a separate output directory')
    from experiments.full_constraints_round9.reporting import summarize
    if a.stage=='summarize':print(json.dumps(summarize(a.out),indent=2));return
    if a.stage=='package':package(a.out,a.allow_partial,a.include_geometry);return
    if a.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    p=preflight(a);out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    with open(out/'.lock','a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('Output already owned by another process')
        if (out/'protocol.json').exists() and read_json(out/'protocol.json')!=p:raise ValueError('Protocol changed; cannot mix results')
        atomic_json(out/'protocol.json',p)
        print(json.dumps(dict(preflight='PASS',models=len(p['assets']),primary_steps=4*len(p['assets']),total_global_steps=12*len(p['assets']),eligible_model_clip_instances=sum(map(len,p['selected'].values())),smoke=a.smoke)),flush=True)
        if a.stage=='preflight':return
        storage.register_signals();done=operate(a,p,time.monotonic()+60*a.max_minutes);print(json.dumps(summarize(out),indent=2))
        if not done:print('Progress saved; rerun the same command. Complete and convergence are separate.')
if __name__=='__main__':main()
