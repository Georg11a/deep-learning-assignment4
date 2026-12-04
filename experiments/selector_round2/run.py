import argparse,datetime,json,os,sys,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8');os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'cache/matplotlib'))
import torch
from speechlab.common import read_json,write_json,digest
from experiments.hard_readout_round1.data import Frames,audit_data
from experiments.hard_readout_round1.engine import register_signals
from experiments.selector_round2.engine import load_parent,code_hashes,run_one
from experiments.selector_round2.reporting import summarize


def main():
    p=argparse.ArgumentParser(description='Round two: matched continuation/selector controls; no test command.')
    p.add_argument('stage',choices=['preflight','run','summarize','package'])
    p.add_argument('--source',default='runs/round1_hard_v1');p.add_argument('--cache',default='cache/full');p.add_argument('--out',default='runs/round2_selector_v1')
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda');p.add_argument('--smoke',action='store_true');p.add_argument('--seeds',nargs='+',type=int)
    p.add_argument('--max-epochs-this-call',type=int);p.add_argument('--allow-partial',action='store_true');a=p.parse_args();os.chdir(ROOT)
    out=Path(a.out).resolve();source=Path(a.source).resolve()
    if out==source or out.is_relative_to(source) or source.is_relative_to(out) or out.is_relative_to(ROOT/'runs/full'):raise ValueError('Round two requires a separate output directory.')
    if a.stage in ['summarize','package']:
        status=summarize(out);print(json.dumps(status,indent=2))
        if a.stage=='summarize':return 0
        if not status['complete'] and not a.allow_partial:raise ValueError('Incomplete suite; --allow-partial is only for a debug package.')
        stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d_%H%M%SUTC');target=ROOT/f'hw4-round2-selector-results-{stamp}.zip'
        paths=[f for f in out.rglob('*') if f.is_file() and f.name not in ['last.pt','.lock'] and '.tmp' not in f.name]
        paths += [f for f in (ROOT/'experiments/selector_round2').rglob('*') if f.is_file() and '__pycache__' not in f.parts]
        paths += [ROOT/'scripts/run_round2_selector.sh',ROOT/'slurm/round2_selector.sbatch',ROOT/'slurm/submit_round2_selector.sh']
        paths += list((ROOT/'logs').glob('round2_selector*'))
        with zipfile.ZipFile(target,'x',zipfile.ZIP_DEFLATED) as z:
            for f in paths:
                arc=str(f.relative_to(ROOT)) if f.is_relative_to(ROOT) else 'external_runs/'+str(f.relative_to(out));z.write(f,arc)
        print('DOWNLOAD '+str(target));return 0
    if a.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('No CUDA: reconnect/request a GPU allocation.')
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    for name,sha in read_json(ROOT/'experiments/selector_round2/base_contract.json').items():
        if digest(ROOT/name)!=sha:raise ValueError('Audited base code differs: '+name)
    cfg=read_json(ROOT/'experiments/selector_round2/config.json')
    if a.smoke:cfg.update(additional_epochs=2,anneal_epochs=2,seeds=[23])
    seeds=a.seeds or cfg['seeds']
    if not set(seeds)<=set(cfg['seeds']):raise ValueError('Unexpected seed')
    original=read_json(source/'suite.json')
    if original['smoke'] and not a.smoke:raise ValueError('Cannot use smoke parent for full training')
    train=Frames(a.cache,'train',a.smoke);val=Frames(a.cache,'val',a.smoke)
    print(f'Auditing {len(train)} train / {len(val)} val frames and round-one optimizer checkpoints.',flush=True)
    audit=audit_data(train,val);old=read_json(source/'data_audit.json')
    if audit['identity']!=old['identity']:raise ValueError('PCA/cache identity changed')
    if any(old['frame_hashes'].get(n)!=sha for n,sha in audit['frame_hashes'].items()):raise ValueError('Features changed from round one')
    parents={}
    expected=read_json(ROOT/'experiments/selector_round2/expected_round1_parents.json')
    for seed in cfg['seeds']:
        for prefix in ['U_CE','L_CE']:
            name=f'{prefix}_s{seed}';meta,last=load_parent(source/name,a.smoke);parents[name]=meta
            if not a.smoke and meta['original_config']['feature_fingerprint']!=audit['feature_fingerprint']:raise ValueError('Parent feature fingerprint differs')
            if not a.smoke and meta['best_sha256']!=expected[name]:raise ValueError('Parent does not match the uploaded/audited epoch-10 checkpoint: '+name)
    suite=dict(config=cfg,smoke=a.smoke,parents=parents,cache_identity=audit['identity'],feature_fingerprint=audit['feature_fingerprint'],code_hashes=code_hashes(),test_evaluated=False)
    out.mkdir(parents=True,exist_ok=True)
    if (out/'suite.json').exists() and read_json(out/'suite.json')!=suite:raise ValueError('Suite changed; restore its original settings or use a new directory.')
    write_json(out/'suite.json',suite);write_json(out/'data_audit.json',audit)
    print(json.dumps(dict(preflight='PASS',smoke=a.smoke,train=len(train),val=len(val),expected_runs=len(cfg['seeds'])*4,inherited_optimizer=True)),flush=True)
    if a.stage=='preflight':return 0
    register_signals()
    for seed in seeds:
        for variant in cfg['variants']:
            src=source/(('U_CE' if variant=='U_MORE' else 'L_CE')+f'_s{seed}')
            done=run_one(train,val,audit,src,out/f'{variant}_s{seed}',variant,seed,cfg,torch.device(a.device),a.smoke,a.max_epochs_this_call)
            if not done:print('Saved epoch checkpoint; rerun the same command to resume.',flush=True);return 75
    print(json.dumps(summarize(out),indent=2));return 0
if __name__=='__main__':sys.exit(main())
