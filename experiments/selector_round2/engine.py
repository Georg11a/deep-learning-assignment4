"""Fork round-one epoch-10 optimizer checkpoints; never mutate round one."""
import copy,fcntl,json,time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from speechlab.common import read_json,write_json,digest,signature,seed_all,versions
from speechlab.models import SpeechModel
from speechlab.metrics import metrics,paired_actor_bootstrap
from experiments.hard_readout_round1.data import collate
from experiments.hard_readout_round1 import engine as storage
from experiments.selector_round2.model import forward,noise_at,candidates
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]


def code_hashes():
    paths=list(HERE.glob('*.py'))
    paths += [ROOT/'experiments/hard_readout_round1'/f for f in ['engine.py','model.py','data.py']]
    paths += [ROOT/'speechlab'/f for f in ['models.py','common.py','metrics.py']]
    return {str(p.relative_to(ROOT)):digest(p) for p in sorted(paths)}


def load_parent(folder,smoke=False):
    folder=Path(folder);config=read_json(folder/'config.json');info=read_json(folder/'run_info.json')
    if not info['complete'] or config['variant'] not in ['U_CE','L_CE']:raise ValueError('Requires completed CE round-one parent')
    if str(torch.__version__)!=config['torch_version']:raise ValueError('Resume with the same PyTorch version as round one: '+config['torch_version'])
    if not (folder/'last.pt').exists():raise FileNotFoundError('Missing '+str(folder/'last.pt')+'; use the original GPU directory. The downloaded results ZIP intentionally excludes optimizer checkpoints.')
    last=torch.load(folder/'last.pt',map_location='cpu',weights_only=False)
    best=torch.load(folder/'best.pt',map_location='cpu',weights_only=False)
    if last['config_signature']!=signature(config) or digest(folder/'best.pt')!=info['best_sha256']:raise ValueError('Parent checkpoint/config hash mismatch')
    if last['epoch']!=config['config']['epochs']:raise ValueError('Parent training incomplete')
    if not smoke:
        if info['smoke'] or last['epoch']!=10 or info['best_epoch']!=10:raise ValueError('Full round two requires audited CE parents ending/best at epoch 10')
        if any(not torch.equal(last['student_state'][k],best['student_state'][k]) for k in last['student_state']):raise ValueError('Parent last state differs from audited epoch-10 best')
    meta=dict(source_run=folder.name,source_epoch=last['epoch'],last_sha256=digest(folder/'last.pt'),best_sha256=digest(folder/'best.pt'),
              original_config=config,model_kwargs=best['model_kwargs'])
    return meta,last


@torch.no_grad()
def evaluate(model,val,device,variant,batch_size,override=None,random_seed=101):
    model.eval();probs=[];ys=[];names=[];actors=[];actions=[];lengths=[];entropy=[];mass=[];gaps=[]
    rng=np.random.default_rng(random_seed)
    for b in DataLoader(val,batch_size=batch_size,collate_fn=collate,shuffle=False):
        b=storage.to_device(b,device);h,mask=b['h'],b['mask'];n=mask.sum(-1);forced=None
        if override=='uniform':
            from experiments.hard_readout_round1.model import uniform_actions
            forced=uniform_actions(mask,4)
        elif override=='random':
            # Matched action space: coverage model samples within each time bin.
            columns=[]
            for step in range(4):
                valid=candidates(mask,step,4,variant=='L_COVER').cpu().numpy()
                columns.append([int(rng.choice(np.flatnonzero(v))) for v in valid])
            forced=torch.tensor(np.array(columns).T,device=device)
        # Forced actions bypass U_MORE's uniform selection and coverage mask.
        r=forward(model,h,mask,variant,actions=forced)
        probs.append(r['logits'].softmax(-1).cpu().numpy());ys.extend(b['y'].cpu().tolist());names.extend(b['names']);actors.extend(b['actors'])
        actions.extend(r['actions'].cpu().tolist());lengths.extend(n.cpu().tolist());entropy.extend(r['entropy'].flatten().cpu().tolist());mass.extend(r['top1_mass'].flatten().cpu().tolist());gaps.extend(r['score_gap'].flatten().cpu().tolist())
    p=np.concatenate(probs);acts=np.array(actions);lens=np.array(lengths);bins=np.minimum(3,acts*4//lens[:,None]);y=np.array(ys)
    # Count coverage using the exact integer boundaries used by the candidate mask.
    bins=np.stack([np.searchsorted(np.floor(np.arange(1,4)*n/4).astype(int),a,side='right') for a,n in zip(acts,lens)])
    diag=dict(mode=override or 'native',entropy_over_allowed_frames=float(np.mean(entropy)),top1_mass=float(np.mean(mass)),mean_top1_top2_score_gap=float(np.mean(gaps)),
              mean_unique_actions=float(np.mean([len(set(a)) for a in acts])),mean_quarters_covered=float(np.mean([len(set(a)) for a in bins])),mean_time_span_fraction=float(np.mean((acts.max(1)-acts.min(1))/lens)),
              random_action_space='one per temporal quarter' if variant=='L_COVER' else 'all frames with replacement')
    return dict(metrics=metrics(p,y),diagnostics=diag),dict(prob=p,y=y,names=np.array(names),actors=np.array(actors),actions=acts,lengths=lens)


def save_eval(path,r,a):storage.save_evaluation(path,r,a)


def run_one(train,val,audit,source,out,variant,seed,cfg,device,smoke=False,max_epochs_this_call=None):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    with open(out/'.lock','a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('Another job owns '+str(out))
        return train_locked(train,val,audit,source,out,variant,seed,cfg,device,smoke,max_epochs_this_call)


def train_locked(train,val,audit,source,out,variant,seed,cfg,device,smoke,max_epochs_this_call):
    seed_all(seed);meta,parent=load_parent(source,smoke)
    if meta['original_config']['seed']!=seed or meta['original_config']['cache_identity']!=audit['identity']:raise ValueError('Parent seed/cache mismatch')
    expected='U_CE' if variant=='U_MORE' else 'L_CE'
    if meta['original_config']['variant']!=expected:raise ValueError('Wrong parent for '+variant)
    model=SpeechModel(**meta['model_kwargs']).to(device);model.load_state_dict(parent['student_state'])
    if variant=='U_MORE':model.queries.requires_grad_(False)
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=1e-4)
    optimizer.load_state_dict(parent['optimizer'])
    for entry in optimizer.state.values():
        for k,v in entry.items():
            if torch.is_tensor(v) and k!='step':entry[k]=v.to(device)
    config=dict(config=cfg,variant=variant,seed=seed,smoke=smoke,parent=meta,cache_identity=audit['identity'],feature_fingerprint=audit['feature_fingerprint'],
                code_hashes=code_hashes(),torch_version=str(torch.__version__),test_evaluated=False)
    if (out/'config.json').exists() and read_json(out/'config.json')!=config:raise ValueError('Run configuration/source changed; use a new output directory')
    write_json(out/'config.json',config)
    if (out/'run_info.json').exists():
        info=read_json(out/'run_info.json')
        if info['complete'] and digest(out/'best.pt')==info['best_sha256'] and digest(out/'final.pt')==info['final_sha256']:
            print('KEEP '+str(out),flush=True);return True
        raise ValueError('Completed run hash mismatch')
    state=dict(done=0,history=[],best_epoch=meta['source_epoch'],best_state=storage.cpu_tree(model.state_dict()),seconds=0.)
    if (out/'last.pt').exists():
        state=torch.load(out/'last.pt',map_location='cpu',weights_only=False)
        if state['config_signature']!=signature(config):raise ValueError('Resume protocol mismatch')
        model.load_state_dict(state['student_state']);optimizer.load_state_dict(state['optimizer'])
        for entry in optimizer.state.values():
            for k,v in entry.items():
                if torch.is_tensor(v) and k!='step':entry[k]=v.to(device)
        storage.restore_rng(state['rng']);print(f'RESUME {out.name}: {state["done"]}/{cfg["additional_epochs"]} added epochs',flush=True)
    else:
        initial,arrays=evaluate(model,val,device,variant,cfg['batch_size']);save_eval(out/'val_initial',initial,arrays)
        state['best_score']=initial['metrics']['macro_f1']
        # Restore AFTER initialization evaluation so extension starts with the
        # exact RNG state saved by round one, not an evaluation-consumed state.
        storage.restore_rng(parent['rng'])
    start_done=state['done'];clock=time.perf_counter();elapsed=state['seconds']
    for ep in range(start_done,cfg['additional_epochs']):
        if max_epochs_this_call is not None and ep-start_done>=max_epochs_this_call:return False
        model.train();noise=noise_at(variant,ep,cfg['anneal_epochs']);global_zero_epoch=meta['source_epoch']+ep
        generator=torch.Generator().manual_seed(seed*10000+global_zero_epoch)
        count=0;total=0.
        for b in DataLoader(train,batch_size=cfg['batch_size'],shuffle=True,generator=generator,collate_fn=collate,num_workers=0):
            b=storage.to_device(b,device);r=forward(model,b['h'],b['mask'],variant,training=variant!='U_MORE',noise_scale=noise,tau=cfg['tau'])
            loss=F.cross_entropy(r['logits'],b['y'])
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite CE')
            optimizer.zero_grad(set_to_none=True);loss.backward();grad=torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['clip_grad_norm'])
            if not torch.isfinite(grad):raise FloatingPointError('Nonfinite gradient')
            optimizer.step();count+=len(b['y']);total+=float(loss.detach())*len(b['y'])
        result,_=evaluate(model,val,device,variant,cfg['batch_size'])
        row=dict(epoch=global_zero_epoch+1,additional_epoch=ep+1,ce=total/count,noise_scale=noise,tau=cfg['tau'],val_macro_f1=result['metrics']['macro_f1'],val_nll=result['metrics']['nll'],**result['diagnostics'])
        state['history'].append(row)
        if row['val_macro_f1']>state['best_score']:
            state.update(best_score=row['val_macro_f1'],best_epoch=row['epoch'],best_state=storage.cpu_tree(model.state_dict()))
        state.update(done=ep+1,student_state=storage.cpu_tree(model.state_dict()),optimizer=optimizer.state_dict(),rng=storage.rng_state(),config_signature=signature(config),seconds=elapsed+time.perf_counter()-clock)
        storage.atomic_save(out/'last.pt',state);write_json(out/'history.json',state['history']);print(json.dumps(dict(run=out.name,**row)),flush=True)
        if storage.STOP:return False
    # The fixed final epoch is PRIMARY; best validation checkpoint is secondary.
    for endpoint,weights,epoch in [('final',state['student_state'],meta['source_epoch']+state['done']),('best',state['best_state'],state['best_epoch'])]:
        storage.atomic_save(out/(endpoint+'.pt'),dict(format='hw4_round2_v1',student_state=weights,model_kwargs=meta['model_kwargs'],variant=variant,epoch=epoch,config=config))
        model.load_state_dict(weights);result,p=evaluate(model,val,device,variant,cfg['batch_size']);save_eval(out/('val_'+endpoint),result,p)
        uni,up=evaluate(model,val,device,variant,cfg['batch_size'],override='uniform');save_eval(out/('control_uniform_'+endpoint),uni,up)
        controls=dict(uniform=uni,native_vs_uniform=paired_actor_bootstrap(p['y'],p['prob'].argmax(1),up['prob'].argmax(1),p['actors']),random=[])
        for rs in cfg['random_eval_seeds']:
            rr,rp=evaluate(model,val,device,variant,cfg['batch_size'],override='random',random_seed=rs)
            save_eval(out/f'control_random_{endpoint}_{rs}',rr,rp);controls['random'].append(dict(seed=rs,**rr))
        vals=[x['metrics']['macro_f1'] for x in controls['random']]
        controls['random_f1_mean']=float(np.mean(vals));controls['random_f1_sd']=float(np.std(vals,ddof=1));write_json(out/('controls_'+endpoint+'.json'),controls)
    if digest(Path(source)/'last.pt')!=meta['last_sha256'] or digest(Path(source)/'best.pt')!=meta['best_sha256']:raise ValueError('Parent changed during run')
    write_json(out/'run_info.json',dict(complete=True,variant=variant,seed=seed,smoke=smoke,parent_epoch=meta['source_epoch'],additional_epochs=state['done'],
        final_epoch=meta['source_epoch']+state['done'],best_epoch=state['best_epoch'],final_sha256=digest(out/'final.pt'),best_sha256=digest(out/'best.pt'),source_unchanged=True,
        seconds=state['seconds'],device=str(device),versions=versions(),test_evaluated=False))
    print('COMPLETE '+str(out),flush=True);return True
