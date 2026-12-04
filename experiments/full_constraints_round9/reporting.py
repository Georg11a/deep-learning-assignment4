import csv
from pathlib import Path
from collections import Counter
import numpy as np
from speechlab.common import read_json,digest,signature
from experiments.cross_actor_round4.data import atomic_json
from experiments.full_constraints_round9.solver import finished

def csvwrite(path,rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with open(path,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)

def path_verdict(rows):
    if any(r['classification']=='verified_infeasible_within_box' for r in rows):return 'infeasible_in_box'
    if len(rows)==4 and all(r['classification']=='verified_feasible' for r in rows):return 'feasible'
    return 'unresolved'

def summarize(out):
    from experiments.full_constraints_round9.run import specs
    out=Path(out);p=read_json(out/'protocol.json');sig=signature(p);summary=out/'summary';summary.mkdir(exist_ok=True)
    lp=[];paths=[];train=[];decisions=[];missing=[];warnings=[];ng=nc=0;corecounts=Counter()
    for key,selected in p['selected'].items():
        root=out/key;gd=root/'geometry';gm=digest(gd/'complete.json') if (gd/'complete.json').exists() else None
        if gm:
            gi=read_json(gd/'complete.json')
            if gi['protocol']!=sig:raise ValueError('Geometry protocol mismatch')
            ng+=1
        else:missing.append(key+'/geometry')
        local={}
        for spec in specs():
            dest=root/'lp'/spec['id'];prov=dict(protocol=sig,geometry_sha256=gm,case=spec)
            if not gm or not finished(dest,prov):missing.append(key+'/lp/'+spec['id']);continue
            r=read_json(dest/'result.json');local.setdefault(spec['family'],[]).append(r)
            lp.append(dict(model=key,case=spec['id'],classification=r['classification'],converged=r['converged'],upper=r['upper'],lower=r['lower'],gap=r['gap'],max_violation=r['max_violation'],rank_hinge=r['rank']['mean_hinge'],source_hinge=r['source']['mean_hinge'],iterations=len(r['history']),stop_reason=r['stop_reason'],n_examples=r['n_examples'],n_constraints=r['n_constraints']))
        verdicts={f:path_verdict(local.get(f,[])) for f in ['original','alternate','weak_margin']}
        for family in verdicts:
            rr=local.get(family,[])
            paths.append(dict(model=key,family=family,verdict=verdicts[family],steps_completed=len(rr),all_steps_converged=len(rr)==4 and all(r['converged'] for r in rr),
                hinge_upper=np.mean([r['upper'] for r in rr]) if len(rr)==4 else None,hinge_lower=np.mean([r['lower'] for r in rr]) if len(rr)==4 else None,
                rank_hinge=np.mean([r['rank']['mean_hinge'] for r in rr]) if len(rr)==4 else None))
        cp=root/'core/complete.json';core='pending'
        if cp.exists():
            c=read_json(cp)
            if c['provenance']!=dict(protocol=sig,parent_results=[digest(root/'lp'/f'original/step{k}/result.json') for k in range(4)]):raise ValueError('Core provenance changed')
            for name,sha in c['hashes'].items():
                if digest(cp.parent/name)!=sha:raise ValueError('Core evidence changed')
            core=c['outcome'];nc+=1;corecounts[core]+=1
        else:missing.append(key+'/core')
        decisions.append(dict(model=key,original=verdicts['original'],alternate=verdicts['alternate'],weak_margin=verdicts['weak_margin'],core=core,
            fixed_target_choice_has_constructive_evidence=verdicts['original']=='infeasible_in_box' and verdicts['alternate']=='feasible',
            shared_parameter_conflict_has_core_evidence=core=='shared_conflict_individually_feasible',
            smaller_margin_resolves=verdicts['original']=='infeasible_in_box' and verdicts['weak_margin']=='feasible'))
        for method in ['SOURCE','RANK','FULL_LP','ALT_LP']:
            ed=root/'train_replay'/method
            if not (ed/'evaluation.json').exists():missing.append(key+'/train_replay/'+method);continue
            e=read_json(ed/'evaluation.json');casehash=[]
            if method in ['FULL_LP','ALT_LP']:
                family='original' if method=='FULL_LP' else 'alternate';casehash=[digest(root/'lp'/f'{family}/step{k}/result.json') for k in range(4)]
            if e['provenance']!=dict(protocol=sig,method=method,assets=p['assets'][key],case_hashes=casehash,role='train'):raise ValueError('Replay provenance changed')
            for name,sha in e['hashes'].items():
                if digest(ed/name)!=sha:raise ValueError('Replay changed')
            train.append(dict(model=key,method=method,macro_f1=e['metrics']['macro_f1'],accuracy=e['metrics']['accuracy'],nll=e['metrics']['nll'],original_hinge=e['mean_hinge'],original_kl=e['kl'],original_regularized_objective=e['dataset_objective'],**e['counts']))
            if method=='FULL_LP' and verdicts['original']=='feasible' and e['counts']['target_match']!=e['counts']['eligible']:warnings.append(key+': full feasible target witness not reproduced')
    for x in train:
        rank=next((r for r in train if r['model']==x['model'] and r['method']=='RANK'),None)
        if rank:
            x['regularized_objective_minus_rank']=x['original_regularized_objective']-rank['original_regularized_objective'];x['f1_minus_rank_pp']=100*(x['macro_f1']-rank['macro_f1'])
    status=dict(complete=not missing,smoke=p['smoke'],geometry_completed=ng,geometry_expected=len(p['assets']),global_steps_completed=len(lp),global_steps_expected=12*len(p['assets']),
        primary_steps_completed=sum(r['case'].startswith('original/') for r in lp),primary_steps_expected=4*len(p['assets']),global_steps_converged=sum(r['converged'] for r in lp),
        classifications=dict(Counter(r['classification'] for r in lp)),cores_completed=nc,cores_expected=len(p['assets']),core_outcomes=dict(corecounts),train_replays_completed=len(train),train_replays_expected=4*len(p['assets']),
        eligible_model_clip_instances=sum(map(len,p['selected'].values())),inner_evaluated=False,outer_evaluated=False,test_evaluated=False,no_sgd=True,fits_diagnostic_queries=True,warnings=warnings,missing=missing)
    atomic_json(summary/'status.json',status)
    for name,rows in [('global_steps',lp),('full_paths',paths),('architecture_evidence',decisions),('train_replay',train)]:csvwrite(summary/(name+'.csv'),rows)
    lines=['# Full TRAIN fixed-target feasibility and convergence','',
        '**SMOKE: engineering validation only.**' if p['smoke'] else '**POST-TEST EXPLORATORY: TRAIN only. No new generalization or test result.**','',
        f"Completed {len(lp)}/{12*len(p['assets'])} global step problems; {status['global_steps_converged']} have a checked convergence gap. Complete is NOT convergence.",
        f"{nc}/{len(p['assets'])} core diagnoses, {len(train)}/{4*len(p['assets'])} TRAIN replays.",'',
        '| Model | Original targets | Alternative targets | Weak margin | Core outcome |','|---|---|---|---|---|']
    for x in decisions:lines.append(f"| {x['model']} | {x['original']} | {x['alternate']} | {x['weak_margin']} | {x['core']} |")
    lines+=['','Interpretation:',
        '- The optimization certificate applies to bounded full-eligible-TRAIN fixed-prefix hinge only. It does not certify convergence of the original hinge+KL objective, or optimality for Accuracy/F1.',
        '- Full scan upper bounds use every valid competing frame for every eligible TRAIN clip. Positive checked dual lower bounds certify infeasibility within the declared box even when the optimum gap is unresolved.',
        '- With converged bounds, compare RANK hinge against [lower, upper]. A lower actual replayed hinge+0.02 KL supplies a better point for the original regularized training objective. Larger hinge-only gains do not by themselves do so.',
        '- A certified shared conflict with individually feasible four-step core paths demonstrates a representational restriction for those fixed targets. It motivates a controlled input-conditioned query trial; it does not prove conditioning is necessary, learnable or generalizable.',
        '- Original infeasible but alternate feasible gives constructive evidence for changing target choice. One infeasible alternate assignment cannot rule out other correct-path combinations or multipath objectives.',
        '- Weak-margin feasibility implicates the required margin. Both margins failing still concerns these paths and +/-1 box, not all parameters or all correct answers.',
        '- No certified small core / unresolved per-example solves are inconclusive. The core is dual-guided TRAIN evidence, not a held-out evaluation or a minimal conflict set.',
        '- Unsupported TRAIN clips lack a correct bank candidate, so they do not enter fixed-path hinge LPs; they still enter greedy evaluation and KL. No dataset subsampling of eligible targets.',
        '- Saved geometry is float32; LP checks use float64. Near ties can change greedy actions across arithmetic implementations. Feasible 0.1-margin witnesses receive full-TRAIN greedy replay checks.',
        '- Default result packages omit full geometry and intermediate solver state to control size. They include checked dual constraint rows, primal vectors, history, source hashes, core evidence and predictions. Use --include-geometry for independent reconstruction of all constraints.',
        '- Do not change architecture solely because an LP timed out, full TRAIN F1 differs, or a bound has not converged.','',
        'Files: global_steps.csv, full_paths.csv, architecture_evidence.csv, train_replay.csv. The actual queries are diagnostic artifacts, not selected deployment checkpoints.']
    if warnings:lines+=['','Warnings:']+warnings
    (summary/'RUN_REPORT.md').write_text('\n'.join(lines)+'\n');return status
