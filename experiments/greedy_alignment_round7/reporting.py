import csv
from pathlib import Path
import numpy as np
from speechlab.common import read_json,digest,signature
from speechlab.metrics import metrics
from experiments.cross_actor_round4.data import atomic_json,atomic_npz
from experiments.cross_actor_round4.reporting import actor_interval

def summarize(out):
    from experiments.greedy_alignment_round7.run import status,folder
    from experiments.greedy_alignment_round7.engine import METHODS
    out=Path(out);p=read_json(out/'protocol.json');sig=signature(p);st=status(out,p);dest=out/'summary';dest.mkdir(exist_ok=True);atomic_json(dest/'status.json',st)
    def save(name,rs):
        if not rs:return
        with open(dest/name,'w',newline='') as h:
            w=csv.DictWriter(h,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
    banks=[];mechanisms=[];timing=[]
    for f in p['folds']:
        for s in p['seeds']:
            d=folder(out,f['fold'],s)
            if (d/'bank/complete.json').exists():
                b=read_json(d/'bank/complete.json')
                banks.append(dict(fold=f['fold'],seed=s,**{k:b[k] for k in ['n','preserve_correct','rescuable_wrong','unsupported_wrong','original_greedy_accuracy','candidate_correct_fraction']}))
            for m in METHODS:
                if not (d/m/'run_info.json').exists():continue
                i=read_json(d/m/'run_info.json');config=read_json(d/m/'config.json')
                assert config['protocol']==sig and i['config_signature']==signature(config) and not i['outer_used_for_training_or_selection']
                for endpoint in ['initial','final']:mechanisms.append(dict(fold=f['fold'],seed=s,method=m,endpoint=endpoint,**i[endpoint+'_train_mechanism']))
                timing.append(dict(fold=f['fold'],seed=s,method=m,seconds=i['seconds'],updates=i['updates']))
    save('candidate_banks.csv',banks);save('train_mechanisms.csv',mechanisms);save('compute.csv',timing)
    lines=['# Greedy-aligned action supervision','', '**SMOKE: engineering only.**' if p['smoke'] else '**POST-TEST EXPLORATORY: reused actor folds, not a new independent test.**','',
        f"Banks {st['banks_completed']}/{st['banks_expected']}; trained {st['trained']}/{st['expected_trained']}; OUTER {st['outer_evaluations']}/{st['expected_outer_evaluations']}.",
        'BASE is round-five RL-final. All branches start there and update only queries. Fixed final additional epoch; no best-checkpoint selection.',
        'Primary contrast: RANK minus IMITATE. Controls: CONT_RL and BASE. All deployment predictions use greedy.',
        'Targets are chosen using TRAIN labels only. IMITATE and RANK share exactly the same fixed candidate bank.',
        'Same unique clips/epochs/updates, not matched compute. Loss scales and gradient estimators differ.','']
    banklines=['# TRAIN candidate availability','',
        'Greedy-correct clips keep their original path. Otherwise select a correctly classified sampled path if available. Unsupported clips get no supervised action loss.',
        'Candidate correct fraction is a label-assisted TRAIN search result with finite sampling budget, not deployable accuracy or an OUTER upper bound.','',
        '| Fold | Seed | Clips | Preserve correct | Rescuable wrong | Unsupported wrong | Greedy accuracy (%) | Candidate correct fraction (%) |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for b in banks:banklines.append(f"| {b['fold']} | {b['seed']} | {b['n']} | {b['preserve_correct']} | {b['rescuable_wrong']} | {b['unsupported_wrong']} | {b['original_greedy_accuracy']*100:.2f} | {b['candidate_correct_fraction']*100:.2f} |")
    (dest/'BANK_REPORT.md').write_text('\n'.join(banklines)+'\n')
    if not st['complete']:
        lines+=['INCOMPLETE. No partial OUTER aggregate. Resume the same protocol.'];(dest/'RUN_REPORT.md').write_text('\n'.join(lines)+'\n');return st
    gate=read_json(out/'outer_gate.json');assert gate['protocol']==sig
    oofrows=[];foldrows=[];actorrows=[];aggs=[];pairs=[]
    expected=sorted(p['folds'][0]['rows'],key=lambda r:r['name'])
    for m in ['BASE']+METHODS:
        for s in p['seeds']:
            parts=[]
            for f in p['folds']:
                d=folder(out,f['fold'],s)/m;ev=d/'outer_final';e=read_json(ev/'evaluation.json')
                sha=p['parents'][f"fold{f['fold']}/seed{s}"] if m=='BASE' else gate['hashes'][str((d/'final.pt').relative_to(out))]
                if m!='BASE':assert digest(d/'final.pt')==sha
                assert e['provenance']==dict(protocol=sig,checkpoint_sha256=sha,method=m,role='outer',endpoint='final')
                assert digest(ev/'predictions.npz')==e['prediction_sha256']
                with np.load(ev/'predictions.npz',allow_pickle=False) as z:a={k:z[k].copy() for k in z.files}
                rows=[r for r in f['rows'] if r['role']=='outer']
                for k,rk in [('names','name'),('y','y'),('actors','actor')]:np.testing.assert_array_equal(a[k],[r[rk] for r in rows])
                score=metrics(a['prob'],a['y']);assert abs(score['macro_f1']-e['metrics']['macro_f1'])<2e-6
                a['fold']=np.full(len(a['y']),f['fold']);parts.append(a)
                foldrows.append(dict(method=m,seed=s,fold=f['fold'],f1=score['macro_f1'],accuracy=score['accuracy'],nll=score['nll']))
            a={k:np.concatenate([z[k] for z in parts]) for k in parts[0]};order=np.argsort(a['names']);a={k:v[order] for k,v in a.items()}
            for k,rk in [('names','name'),('y','y'),('actors','actor')]:np.testing.assert_array_equal(a[k],[r[rk] for r in expected])
            assert len(set(a['names']))==len(expected);(out/'oof').mkdir(exist_ok=True);atomic_npz(out/'oof'/f'{m}_s{s}_final.npz',**a)
            score=metrics(a['prob'],a['y']);oofrows.append(dict(method=m,seed=s,f1=score['macro_f1'],accuracy=score['accuracy'],nll=score['nll']))
            for actor in sorted(set(a['actors'])):
                mask=a['actors']==actor;actorrows.append(dict(method=m,seed=s,actor=actor,accuracy=float(np.mean(a['prob'][mask].argmax(1)==a['y'][mask]))))
        rr=[r for r in oofrows if r['method']==m]
        aggs.append(dict(method=m,f1_mean=float(np.mean([r['f1'] for r in rr])),f1_sd=float(np.std([r['f1'] for r in rr],ddof=1)) if len(rr)>1 else None,
            accuracy=float(np.mean([r['accuracy'] for r in rr])),nll=float(np.mean([r['nll'] for r in rr]))))
    for a,b in [('RANK','IMITATE'),('RANK','CONT_RL'),('RANK','BASE'),('IMITATE','BASE'),('CONT_RL','BASE')]:
        deltas=[]
        for actor in sorted({r['actor'] for r in actorrows}):
            mean=lambda m:np.mean([r['accuracy'] for r in actorrows if r['method']==m and r['actor']==actor])
            deltas.append(float(mean(a)-mean(b)))
        ci=actor_interval(deltas);aa=next(r for r in aggs if r['method']==a);bb=next(r for r in aggs if r['method']==b)
        fd=[]
        for f in p['folds']:
            for s in p['seeds']:
                val=lambda m:next(r['f1'] for r in foldrows if r['method']==m and r['fold']==f['fold'] and r['seed']==s)
                fd.append(val(a)-val(b))
        pairs.append(dict(comparison=a+' minus '+b,f1_difference=aa['f1_mean']-bb['f1_mean'],fold_seed_wins=int((np.array(fd)>0).sum()),
            actor_accuracy_difference=float(np.mean(deltas)),conditional_actor_ci_low=ci[0],conditional_actor_ci_high=ci[1],actors_improved=int((np.array(deltas)>1e-12).sum()),actors_declined=int((np.array(deltas)<-1e-12).sum())))
    for name,rs in [('aggregate.csv',aggs),('paired.csv',pairs),('fold_seed.csv',foldrows),('oof_per_seed.csv',oofrows),('per_actor.csv',actorrows)]:save(name,rs)
    lines+=['| Method | Greedy OUTER F1 (%) | Accuracy (%) | NLL |','|---|---:|---:|---:|']
    for a in aggs:
        sd='' if a['f1_sd'] is None else f" ± {a['f1_sd']*100:.2f}"
        lines.append(f"| {a['method']} | {a['f1_mean']*100:.2f}{sd} | {a['accuracy']*100:.2f} | {a['nll']:.4f} |")
    lines+=['','Decision guide:',
        '- First inspect BANK_REPORT.md. Few rescuable training clips means this fixed candidate search supplied little corrective supervision.',
        '- train_mechanisms.csv separates target-prefix ranking, actual greedy target-path agreement, rescue realization, and preservation of originally correct examples.',
        '- Better TRAIN target ranking without better greedy target agreement points to remaining prefix/constraint conflicts. Better TRAIN greedy without OUTER gain points to limited transfer, not a successful generalization result.',
        '- RANK beating BASE alone does not establish a margin-specific benefit: compare IMITATE and CONT_RL.',
        '- Practical follow-up threshold fixed before this run: at least +0.5 percentage points OUTER F1 over BASE, and positive differences over both IMITATE and CONT_RL. This is a resource-allocation threshold, not a significance test.',
        '- Actor intervals are conditional Accuracy intervals, not F1 intervals. Reused actors and overlapping training folds preclude a new independent confirmatory claim.',
        '- Positive margins at every target prefix imply the target greedy path for that example; optimizing the surrogate does not guarantee all margins are satisfied or that it generalizes.',
        '- IMITATE and RANK are supervised action learning, not new RL reward functions or exact structured-SVM implementations. Gradient scales differ at the fixed hyperparameters.',
        '- No best checkpoint, temperature search, new test evaluation, or change to original M1 deployment.']
    (dest/'RUN_REPORT.md').write_text('\n'.join(lines)+'\n');return st
