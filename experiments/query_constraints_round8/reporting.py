"""Report attempted solves separately from mathematically resolved constraints."""
import csv
from collections import Counter,defaultdict
from pathlib import Path
from speechlab.common import read_json,digest,signature
from experiments.cross_actor_round4.data import atomic_json
from experiments.query_constraints_round8 import geometry,replay

def write_csv(path,rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with open(path,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)

def verdict(values):
    if 'verified_infeasible_within_box' in values:return 'infeasible_in_box'
    if len(values)==4 and all(v=='verified_feasible' for v in values):return 'feasible'
    return 'unresolved'

def summarize(out):
    from experiments.query_constraints_round8.run import cases,case_provenance,valid_case
    out=Path(out);p=read_json(out/'protocol.json');sig=signature(p);summary=out/'summary';summary.mkdir(exist_ok=True)
    lp=[];feas=[];patterns=[];tr=[];missing=[];classes=Counter();ng=expected=0;replay_skips=0;warnings=[]
    unique=set()
    for key,selected in p['selections'].items():
        unique.update(x['name'] for x in selected);root=out/key;geom=root/'geometry';grouped=defaultdict(list)
        ready=geometry.valid(geom,sig)
        if ready:ng+=1
        else:missing.append(key+'/geometry')
        manifest=digest(geom/'complete.json') if ready else None
        for spec in cases(selected,p['cfg']):
            expected+=1;dest=root/'lp'/spec['id'];prov=case_provenance(sig,manifest,spec)
            sub=spec['group'] if spec['group']!='individual' else 'individual_'+str(spec['ids'][0])
            gkey=(sub,spec['margin'],spec['radius'])
            if not ready or not valid_case(dest,prov):
                missing.append(key+'/lp/'+spec['id']);grouped[gkey].append('missing');continue
            r=read_json(dest/'result.json');classes[r['classification']]+=1;grouped[gkey].append(r['classification'])
            c=r['candidate'] or {};cert=r['certificate'] or {}
            lp.append(dict(model=key,case=spec['id'],group=sub,margin=spec['margin'],radius=spec['radius'],step=spec['step'],
                classification=r['classification'],solver_status=r['solver_status'],seconds=r['seconds'],
                source_hinge=r['source']['mean_hinge'],rank_hinge=r['round7']['mean_hinge'],rank_inside_box=r['round7_inside_box'],
                candidate_hinge=c.get('mean_hinge'),max_violation=c.get('max_violation'),dual_lower_bound=cert.get('dual_lower_bound'),
                primal_dual_gap=r.get('checked_primal_dual_gap'),polish_used=r.get('polish_candidate_used',False)))
        outcomes={k:verdict(v) for k,v in grouped.items()}
        for (g,m,r),v in outcomes.items():feas.append(dict(model=key,group=g,margin=m,radius=r,verdict=v))
        def get(g,m=.1,r=1.):return outcomes.get((g,m,r),'unresolved')
        for radius in p['cfg']['radii']:
            for margin in p['cfg']['margins']:
                a,b,j,alt=[get(g,margin,radius) for g in ['preserve','rescue','joint','alternate']]
                patterns.append(dict(model=key,margin=margin,radius=radius,preserve=a,rescue=b,joint=j,alternate=alt,
                    separately_feasible_but_joint_infeasible=a==b=='feasible' and j=='infeasible_in_box',
                    alternate_assignment_resolves=alt=='feasible' and j=='infeasible_in_box',
                    alternative_targets_changed=sum(x['alternate_changed'] for x in selected)))
        indiv=[get('individual_'+str(i)) for i in range(len(selected))]
        patterns.append(dict(model=key,margin=.1,radius=1.,
            all_individual_feasible=all(x=='feasible' for x in indiv),individual_infeasible=sum(x=='infeasible_in_box' for x in indiv),
            individual_unresolved=sum(x=='unresolved' for x in indiv),joint=get('joint'),
            individual_feasible_shared_infeasible=all(x=='feasible' for x in indiv) and get('joint')=='infeasible_in_box',
            wider_box_resolves=get('joint',.1,.1)=='infeasible_in_box' and get('joint',.1,1.)=='feasible',
            weaker_margin_resolves=get('joint',.1,1.)=='infeasible_in_box' and get('joint',.0001,1.)=='feasible'))
        for method in ['SOURCE','RANK']+[f'LP_radius_{r:g}' for r in p['cfg']['radii']]:
            dest=root/'train_replay'/method
            if not (dest/'evaluation.json').exists():missing.append(key+'/train_replay/'+method);continue
            e=read_json(dest/'evaluation.json');ch=[]
            if method.startswith('LP_'):
                radius=float(method.split('_')[-1])
                for step in range(4):
                    d=root/'lp'/f'shared/joint/margin_0.1/radius_{radius:g}/step{step}'
                    ch.append(digest(d/'result.json'))
                    import numpy as np
                    with np.load(d/'witness.npz',allow_pickle=False) as z:
                        if z['delta'].size==0:break
            prov=dict(protocol=sig,method=method,assets=p['assets'][key],case_hashes=ch,role='train')
            replay.valid(dest,prov)
            if e.get('skipped'):
                replay_skips+=1;tr.append(dict(model=key,method=method,skipped=True,reason=e['reason']));continue
            tr.append(dict(model=key,method=method,skipped=False,accuracy=e['metrics']['accuracy'],macro_f1=e['metrics']['macro_f1'],nll=e['metrics']['nll'],
                full_train_objective=e['dataset_objective'],mean_hinge=e['mean_hinge'],kl=e['kl'],selected_target_agreement=e['selected_target_sequence_agreement'],
                selected_accuracy=e['selected_accuracy'],selected_all_steps_lp_feasible=e['selected_all_steps_lp_feasible'],
                float32_witness_matches=e['float32_greedy_matches_feasible_witness'],**e['counts']))
            if e['float32_greedy_matches_feasible_witness'] is False:warnings.append(key+'/'+method+': float32 greedy did not reproduce feasible LP witness')
    for row in tr:
        base=next((x for x in tr if x['model']==row['model'] and x['method']=='RANK' and not x['skipped']),None)
        if base and not row['skipped']:
            row['full_train_objective_minus_rank']=row['full_train_objective']-base['full_train_objective']
            row['train_f1_minus_rank_pp']=100*(row['macro_f1']-base['macro_f1'])
    st=dict(complete=not missing,smoke=p['smoke'],geometry_completed=ng,geometry_expected=len(p['assets']),lp_completed=len(lp),lp_expected=expected,
        classifications=dict(classes),train_replays_completed=len(tr),train_replays_expected=4*len(p['assets']),train_replays_skipped=replay_skips,
        unique_selected_clips=len(unique),selected_model_clip_instances=sum(map(len,p['selections'].values())),
        no_sgd=True,fits_diagnostic_queries=True,inner_evaluated=False,outer_evaluated=False,test_evaluated=False,warnings=warnings,missing=missing)
    atomic_json(summary/'status.json',st)
    for name,rows in [('lp_cases',lp),('feasibility',feas),('conflict_patterns',patterns),('train_replay',tr)]:write_csv(summary/(name+'.csv'),rows)
    lines=['# Fixed-target query feasibility diagnosis','',
        '**SYNTHETIC/SMOKE — not a research result.**' if p['smoke'] else '**POST-TEST EXPLORATORY. TRAIN-only auxiliary fitting; no INNER, OUTER or old-test evaluation.**','',
        f"Attempted {len(lp)}/{expected} LP cases; {len(tr)}/{4*len(p['assets'])} TRAIN replays ({replay_skips} skipped). Complete means attempted, not all resolved.",
        f"LP classifications: {dict(classes)}.",f"Selected {st['selected_model_clip_instances']} model/clip instances, {len(unique)} unique clips; these are not independent trials.",'',
        '| Model | Joint .1 margin, radius .1 | Joint .1 margin, radius 1 | Joint .0001 margin, radius 1 | Individually feasible / clips (radius 1) |','|---|---|---|---|---|']
    for key,selected in p['selections'].items():
        def fv(g,m,r):return next((x['verdict'] for x in feas if x['model']==key and x['group']==g and x['margin']==m and x['radius']==r),'unresolved')
        ni=sum(fv('individual_'+str(i),.1,1.)=='feasible' for i in range(len(selected)))
        lines.append(f"| {key} | {fv('joint',.1,.1)} | {fv('joint',.1,1.)} | {fv('joint',.0001,1.)} | {ni}/{len(selected)} |")
    lines+=['','## Interpretation rules','',
        '- Individually feasible but jointly infeasible: conflict under shared queries for these particular fixed paths and the stated box. This does not show the emotion task itself needs larger capacity.',
        '- Preserve and rescue groups separately feasible but jointly infeasible: evidence of between-group constraint conflict. See conflict_patterns.csv.',
        '- A wider box resolving infeasibility implicates the parameter bound; a smaller margin resolving it implicates the margin requirement.',
        '- Alternative assignment resolving infeasibility implicates target choice. Failure of one alternative does not rule out other correct paths.',
        '- A feasible LP witness that RANK missed shows unrealized path feasibility on this subset. It does NOT prove failure to optimize the full regularized objective.',
        '- Only a lower full-TRAIN objective (hinge + 0.02 KL, measured with common dataset-level denominators) supplies a better training point for that objective. This still says nothing about held-out accuracy.',
        '- Expected dimensions and all frame competitors are included. Bounds are explicit, relative to the original Round5 RL-final query; certificates apply only within those boxes.',
        '- Dual lower bounds are independently checked with a floating-point allowance, not exact rational proofs. Timeouts without checked evidence are unresolved.',
        '- The geometry is stored float32, solved in float64. Actual float32 greedy replay is checked separately. A mismatch is flagged, not hidden.',
        '- No new generalization claim, deployment selection or test result. A fixed label-assisted target may be harder than choosing ANY correctly classifying path.',
        '- SOURCE and RANK full-TRAIN counts and hinge are checked against Round7; neural parameters other than diagnostic queries remain frozen.',
        '- Global TRAIN objective differs from a mean of per-batch normalized losses in old online training logs. Subset LPs omit KL.','',
        'Files: lp_cases.csv (each solve), feasibility.csv (four-step path feasibility), conflict_patterns.csv (paired evidence), train_replay.csv (actual greedy and global training objective).']
    if warnings:lines+=['','## Warnings']+['- '+w for w in warnings]
    (summary/'RUN_REPORT.md').write_text('\n'.join(lines)+'\n');return st
