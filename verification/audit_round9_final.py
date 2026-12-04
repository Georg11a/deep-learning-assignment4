"""Recompute final Round 9 saved proofs and predictions, without archive imports."""
import io,json,sys,zipfile,hashlib,collections
from pathlib import Path
import numpy as np
import audit_round9_partial

archive=Path(sys.argv[1]); out=Path(sys.argv[2])
sys.argv=[sys.argv[0],str(archive),'--out',str(out)]
audit_round9_partial.main()
report=json.loads(out.read_text())
sha=lambda b:hashlib.sha256(b).hexdigest()
with zipfile.ZipFile(archive) as z:
    pre='runs/round9_full_constraints_v1/'
    read=lambda n:json.loads(z.read(pre+n))
    arr=lambda n:{k:v for k,v in np.load(io.BytesIO(z.read(pre+n)),allow_pickle=False).items()}
    p=read('protocol.json'); sig=report['protocol_signature']; tol=p['cfg']['validation_tolerance']
    assert report['status']['complete'] and report['status']['missing']==[]
    core_results={}; core_checks=[]; replay_rows=[]
    for key,items in p['selected'].items():
        q=arr(key+'/geometry/queries.npz'); core=read(key+'/core/complete.json')
        parents=[sha(z.read(pre+key+f'/lp/original/step{k}/result.json')) for k in range(4)]
        assert core['provenance']==dict(protocol=sig,parent_results=parents)
        for n,h in core['hashes'].items():assert sha(z.read(pre+key+'/core/'+n))==h
        for n in z.namelist():
            if not n.startswith(pre+key+'/core/') or not n.endswith('/result.json'):continue
            r=json.loads(z.read(n)); base=n[len(pre):-len('result.json')]
            wbytes=z.read(pre+base+'witness.npz');assert sha(wbytes)==r['witness_sha256']
            w=arr(base+'witness.npz'); C,b,owner,lam,delta=[w[k] for k in ['C','b','owner','multipliers','delta']]
            ids=r['provenance']['ids']; step=r['provenance']['step']; N=len(ids); radius=r['radius']
            assert r['provenance']==dict(protocol=sig,parent_results=parents,ids=ids,step=step,role='train',margin=.1,radius=radius)
            assert N==r['n_examples'] and C.shape==(r['n_constraints'],r['dimension'])
            assert all(np.isfinite(x).all() for x in [C,b,lam,delta])
            assert (lam>=0).all() and owner.min()>=0 and owner.max()<N
            assert np.bincount(owner,weights=lam,minlength=N).max()<=1/N+1e-12
            raw=-(b*lam).sum()-radius*abs(np.einsum('ij,i->j',C,lam,optimize=False)).sum()
            guard=1e-8*(1+abs(b*lam).sum()+radius*np.einsum('ij,i->j',abs(C),lam,optimize=False).sum())
            lb=float(raw-guard); hv=None
            if len(delta):
                assert abs(delta).max()<=radius+1e-10
                residual=np.einsum('ij,j->i',C,delta,optimize=False)-b
                hv=np.zeros(N);np.maximum.at(hv,owner,residual)
                assert abs(float(hv.mean())-r['candidate']['mean_hinge'])<1e-8
                assert abs(float(max(0,residual.max()))-r['candidate']['max_violation'])<1e-8
            if r['certificate']:assert abs(lb-r['certificate']['dual_lower_bound'])<1e-8
            if r['classification']=='verified_feasible':assert hv is not None and hv.max()<=tol
            if r['classification']=='verified_infeasible_within_box':assert lb>tol
            core_results[base]=r['classification']
        for attempt in core['attempts']:
            assert core_results[key+f"/core/shared_{attempt['size']}/"]==attempt['classification']
        if core['outcome']=='shared_conflict_individually_feasible':
            assert core_results[key+f"/core/shared_{len(core['core_ids'])}/"]=='verified_infeasible_within_box'
            assert [x['index'] for x in core['individuals']]==core['core_ids']
            for i in core['core_ids']:
                assert all(core_results[key+f'/core/individual/clip{i:05d}/step{k}/']=='verified_feasible' for k in range(4))
        else:assert core['outcome']=='no_small_core_certified' and all(a['classification']!='verified_infeasible_within_box' for a in core['attempts'])
        core_checks.append(dict(model=key,outcome=core['outcome'],size=len(core['core_ids'] or []),attempts=core['attempts']))
        fold=next(f for f in p['folds'] if f"fold{f['fold']}"==key.split('/')[0])
        train={r['name']:r for r in fold['rows'] if r['role']=='train'}
        selected={x['name']:x for x in items}; source=None
        for method in ['SOURCE','RANK','FULL_LP','ALT_LP']:
            path=key+'/train_replay/'+method+'/'; e=read(path+'evaluation.json')
            assert not e['skipped'] and e['provenance']['protocol']==sig and e['provenance']['role']=='train'
            for n,h in e['hashes'].items():assert sha(z.read(pre+path+n))==h
            a=arr(path+'predictions.npz'); probs,y,names,actors,actions=[a[k] for k in ['prob','y','names','actors','actions']]
            assert len(set(names))==len(names) and set(names)==set(train)
            assert all(train[str(n)]['y']==int(label) and str(train[str(n)]['actor'])==str(actor) for n,label,actor in zip(names,y,actors))
            assert np.isfinite(probs).all() and (probs>=0).all() and np.allclose(probs.sum(1),1,atol=1e-6)
            pred=probs.argmax(1); cm=np.zeros((6,6),int);np.add.at(cm,(y,pred),1)
            f1=float(np.mean(2*np.diag(cm)/(cm.sum(0)+cm.sum(1))));acc=float((pred==y).mean());nll=float(-np.log(probs[np.arange(len(y)),y].clip(1e-9)).mean())
            assert np.array_equal(cm,np.array(e['metrics']['confusion']))
            for k,v in [('macro_f1',f1),('accuracy',acc),('nll',nll)]:assert abs(v-e['metrics'][k])<1e-7
            kind=np.array([selected[str(n)]['kind'] if str(n) in selected else 0 for n in names]); eligible=kind>0
            target=np.array([selected[str(n)]['actions'][0] if str(n) in selected else [-1]*4 for n in names])
            correct=pred==y
            counts=dict(n=len(y),correct=int(correct.sum()),eligible=int(eligible.sum()),target_match=int(((actions==target).all(1)&eligible).sum()),rescuable=int((kind==2).sum()),rescued=int((correct&(kind==2)).sum()),preserve=int((kind==1).sum()),preserved=int((correct&(kind==1)).sum()))
            for k,v in counts.items():assert v==e['counts'][k],(key,method,k)
            assert abs(e['dataset_objective']-e['mean_hinge']-.02*e['kl'])<1e-9
            saved_q=arr(path+'diagnostic_queries.npz')['queries']
            if method in ['SOURCE','RANK']:expected=q['q0' if method=='SOURCE' else 'qrank']
            else:
                fam='original' if method=='FULL_LP' else 'alternate'
                expected=np.stack([q['q0'][k].astype(float)+arr(key+f'/lp/{fam}/step{k}/witness.npz')['delta'] for k in range(4)])
            assert np.array_equal(saved_q,expected)
            if method=='FULL_LP':assert abs(e['mean_hinge']-np.mean([read(key+f'/lp/original/step{k}/result.json')['upper'] for k in range(4)]))<2e-5
            if method=='SOURCE':source=(names.copy(),correct.copy())
            assert np.array_equal(names,source[0])
            replay_rows.append(dict(model=key,method=method,f1=f1,accuracy=acc,nll=nll,hinge=e['mean_hinge'],kl=e['kl'],objective=e['dataset_objective'],rescued=counts['rescued'],harmed=counts['preserve']-counts['preserved'],target_agreement=counts['target_match']/counts['eligible'],**{'n':len(y)}))
    aggregates={}
    for method in ['SOURCE','RANK','FULL_LP','ALT_LP']:
        rows=[r for r in replay_rows if r['method']==method]
        aggregates[method]={k:float(np.mean([r[k] for r in rows])) for k in ['f1','accuracy','nll','hinge','kl','objective','target_agreement']}
        aggregates[method].update(rescued=sum(r['rescued'] for r in rows),harmed=sum(r['harmed'] for r in rows),model_cases=sum(r['n'] for r in rows))
    comparisons=[]
    for m in ['FULL_LP','ALT_LP']:
        for key in p['selected']:
            a=next(r for r in replay_rows if r['method']==m and r['model']==key);b=next(r for r in replay_rows if r['method']=='RANK' and r['model']==key)
            comparisons.append(dict(model=key,method=m,f1_delta_pp=100*(a['f1']-b['f1']),objective_delta=a['objective']-b['objective']))
    report.update(core_lp_certificates_recomputed=len(core_results),core_classifications=dict(collections.Counter(core_results.values())),core_checks=core_checks,prediction_sets_recomputed=len(replay_rows),replay_rows=replay_rows,train_aggregates=aggregates,comparisons_vs_rank=comparisons)
    report['limitations']=['Global dual bounds recomputed from saved support rows; full geometry omitted, so rows and global upper bounds not independently reconstructed from frames.', 'Core primal/dual checks recomputed against all saved core constraints; independent raw-feature reconstruction not performed.', '36 classification predictions and selected count fields recomputed; hinge and KL checked algebraically and against global bounds, not re-inferred from raw frames.', 'TRAIN model means overlap across folds/seeds; these are diagnostic fits, not new generalization or test scores.', 'Bounded fixed-target feasibility does not prove architectural necessity or convergence of hinge+KL.']
    out.write_text(json.dumps(report,indent=2,allow_nan=False))
    print(json.dumps({k:report[k] for k in ['core_lp_certificates_recomputed','core_classifications','core_checks','prediction_sets_recomputed','train_aggregates','comparisons_vs_rank']},indent=2))
