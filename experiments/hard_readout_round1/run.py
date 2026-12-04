"""CLI: preflight | run | summarize | package. No test-evaluation command."""
import argparse
import datetime
import json
import os
import sys
import zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'cache/matplotlib'))
import torch
from speechlab.common import read_json,write_json,digest
from speechlab.train import load_checkpoint
from experiments.hard_readout_round1.data import Frames,audit_data
from experiments.hard_readout_round1.engine import code_hashes,references,register_signals,run_one
from experiments.hard_readout_round1.reporting import summarize


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['preflight','run','summarize','package'])
    p.add_argument('--cache',default='cache/full');p.add_argument('--parents',default='runs/full')
    p.add_argument('--out',default='runs/round1_hard_v1');p.add_argument('--device',default='cuda',choices=['cpu','cuda'])
    p.add_argument('--seeds',nargs='+',type=int);p.add_argument('--variants',nargs='+',choices=['U_CE','U_KD','L_CE','L_KD'])
    p.add_argument('--smoke',action='store_true');p.add_argument('--max-epochs-this-call',type=int)
    p.add_argument('--allow-partial',action='store_true');args=p.parse_args()
    os.chdir(ROOT);out=Path(args.out).resolve();parents=Path(args.parents).resolve()
    if out==parents or out.is_relative_to(parents) or parents.is_relative_to(out):
        raise ValueError('Use a separate new runs directory; the original model directory is read-only.')
    if args.stage in ['summarize','package']:
        status=summarize(out);print(json.dumps(status,indent=2))
        if args.stage=='summarize':return 0
        if not status['complete'] and not args.allow_partial:raise ValueError('Incomplete suite. Resume runs, or explicitly use --allow-partial for a debug package.')
        stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d_%H%M%SUTC')
        target=ROOT/f'hw4-round1-hard-results-{stamp}.zip'
        files=[f for f in out.rglob('*') if f.is_file() and f.name not in ['last.pt','final.pt','.lock'] and '.tmp' not in f.name]
        files += list((ROOT/'experiments/hard_readout_round1').glob('*.py'))+[ROOT/'experiments/hard_readout_round1/config.json',ROOT/'experiments/hard_readout_round1/base_contract.json',ROOT/'experiments/hard_readout_round1/README_ZH.md']
        files += [ROOT/'scripts/run_round1_hard.sh',ROOT/'slurm/round1_hard.sbatch',ROOT/'slurm/submit_round1_hard.sh']
        files += list((ROOT/'logs').glob('round1_hard*'))
        with zipfile.ZipFile(target,'x',zipfile.ZIP_DEFLATED) as z:
            for f in files:
                arc=str(f.relative_to(ROOT)) if f.is_relative_to(ROOT) else 'external_runs/'+str(f.relative_to(out))
                z.write(f,arc)
        print('DOWNLOAD '+str(target));return 0
    if args.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('No CUDA detected. Request/reconnect a GPU allocation; CPU checks require --device cpu explicitly.')
    device=torch.device(args.device);torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    contract=read_json(ROOT/'experiments/hard_readout_round1/base_contract.json')
    for filename,expected in contract.items():
        if digest(ROOT/filename)!=expected:raise ValueError('Existing model code differs from the audited base: '+filename)
    cfg=read_json(ROOT/'experiments/hard_readout_round1/config.json')
    if args.smoke:cfg.update(epochs=2,seeds=[23])
    seeds=args.seeds or cfg['seeds'];variants=args.variants or cfg['variants']
    if not set(seeds)<=set(cfg['seeds']):raise ValueError('Seeds must match the declared suite.')
    train=Frames(args.cache,'train',args.smoke);val=Frames(args.cache,'val',args.smoke)
    print(f'Checking {len(train)} train + {len(val)} val feature files; no test frames.',flush=True)
    audit=audit_data(train,val)
    parent_hashes={}
    for seed in cfg['seeds']:
        path=parents/f'R0_recurrent_s{seed}'/'best.pt'
        model,ck=load_checkpoint(path)
        if ck['cache_identity']!=audit['identity'] or model.kind!='recurrent' or model.k!=4 or ck['config']['seed']!=seed:
            raise ValueError('R0 checkpoint/split/seed mismatch: '+str(path))
        parent_hashes[str(seed)]=digest(path)
    suite=dict(config=cfg,smoke=args.smoke,parent_sha256=parent_hashes,
               feature_fingerprint=audit['feature_fingerprint'],cache_identity=audit['identity'],
               code_hashes=code_hashes(),test_evaluated=False)
    out.mkdir(parents=True,exist_ok=True)
    if (out/'suite.json').exists() and read_json(out/'suite.json')!=suite:
        raise ValueError('Suite protocol changed. Resume with the original settings, or use a new output directory.')
    write_json(out/'suite.json',suite);write_json(out/'data_audit.json',audit)
    print(json.dumps(dict(preflight='PASS',device=str(device),n_train=len(train),n_val=len(val),
              train_actors=audit['train_actors'],val_actors=audit['val_actors'],smoke=args.smoke,expected_runs=len(cfg['seeds'])*len(cfg['variants']))),flush=True)
    if args.stage=='preflight':return 0
    register_signals()
    for seed in seeds:
        parent=parents/f'R0_recurrent_s{seed}'/'best.pt'
        references(parent,val,device,out/f'references_s{seed}',cfg['batch_size'])
        for variant in variants:
            complete=run_one(train,val,audit,parent,out/f'{variant}_s{seed}',variant,seed,cfg,device,args.smoke,args.max_epochs_this_call)
            if not complete:
                print('Saved resumable epoch checkpoint. Run the same command to continue.',flush=True);return 75
    print(json.dumps(summarize(out),indent=2));return 0

if __name__=='__main__':sys.exit(main())
