"""Create tables, figures and a factual execution report from saved evaluations only."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from .common import EMOTIONS,read_json,write_json
from .metrics import paired_actor_bootstrap


def summarize(runs,out,split):
    runs=Path(runs);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    rows=[];items={};identities=set();purposes=set()
    for path in sorted(runs.glob(f'*/eval_{split}/evaluation.json')):
        d=read_json(path);name=path.parents[1].name
        m=d['metrics'];diag=d['diagnostics'];gain=d.get('gain')
        row=dict(run=name,seed=d['seed'],purpose=d['purpose'],n=m['n'],accuracy=m['accuracy'],
                 macro_f1=m['macro_f1'],uar=m['uar'],ece=m['ece_10_bins'],
                 gain_flip=float(np.mean([v['flip'] for v in gain.values()])) if gain else None,
                 enrichment=diag.get('weak_evidence_enrichment'),enrichment_shuffle=diag.get('circular_shift_control'),
                 utility_top_drop=(diag.get('top_random_probability_drop') or [None,None])[0],
                 utility_random_drop=(diag.get('top_random_probability_drop') or [None,None])[1],
                 emotion_pair_both_correct=d.get('pairs',{}).get('change_emotion',{}).get('both_correct'),
                 actor_pair_both_correct=d.get('pairs',{}).get('change_actor',{}).get('both_correct'))
        rows.append(row);items[name]=(d,path);identities.add(d['cache_identity']);purposes.add(d['purpose'])
    if not rows:raise ValueError(f'No eval_{split}/evaluation.json files under {runs}')
    if len(identities)>1 or len(purposes)>1:raise ValueError('Do not combine different caches or smoke and full runs')
    fields=list(rows[0])
    with open(out/'per_run.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    groups=defaultdict(list)
    for r in rows:groups[r['run'].rsplit('_s',1)[0]].append(r)
    aggregate=[]
    for name,rs in groups.items():
        row=dict(model=name,n_seeds=len(rs),n_samples=rs[0]['n'])
        for key in ['accuracy','macro_f1','uar','ece','gain_flip','enrichment','enrichment_shuffle',
                    'utility_top_drop','utility_random_drop','emotion_pair_both_correct','actor_pair_both_correct']:
            vals=[r[key] for r in rs if r[key] is not None]
            row[key+'_mean']=float(np.mean(vals)) if vals else None
            row[key+'_sd']=float(np.std(vals,ddof=1)) if len(vals)>1 else None
        aggregate.append(row)
    with open(out/'aggregate.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(aggregate[0]));w.writeheader();w.writerows(aggregate)
    fig,ax=plt.subplots(figsize=(10,4));x=np.arange(len(aggregate))
    ax.bar(x,[a['macro_f1_mean'] for a in aggregate],yerr=[a['macro_f1_sd'] or 0 for a in aggregate],capsize=3,color='#2a6f97')
    ax.set_xticks(x,[a['model'] for a in aggregate],rotation=30,ha='right');ax.set_ylim(0,1)
    ax.set_ylabel('Macro-F1');ax.set_title(f'{split.upper()} | {next(iter(purposes)).upper()} | see seed counts')
    fig.tight_layout();fig.savefig(out/'macro_f1.png',dpi=170);plt.close(fig)
    for name,(d,path) in items.items():
        cm=np.array(d['metrics']['confusion']);fig,ax=plt.subplots(figsize=(5,4))
        im=ax.imshow(cm,cmap='Blues');ax.set_xticks(range(6),EMOTIONS);ax.set_yticks(range(6),EMOTIONS)
        ax.set_xlabel('Predicted');ax.set_ylabel('Actor-intended label');ax.set_title(name)
        for i in range(6):
            for j in range(6):ax.text(j,i,str(cm[i,j]),ha='center',va='center',fontsize=8)
        fig.colorbar(im,ax=ax);fig.tight_layout();fig.savefig(out/f'{name}_confusion.png',dpi=150);plt.close(fig)
        with np.load(path.parent/'predictions.npz') as pr:
            confidence=pr['prob'].max(1);correct=pr['prob'].argmax(1)==pr['y']
            bx=[];by=[]
            for lo,hi in zip(np.linspace(0,1,11)[:-1],np.linspace(0,1,11)[1:]):
                take=(confidence>=lo)&(confidence<hi if hi<1 else confidence<=hi)
                if take.any():bx.append(confidence[take].mean());by.append(correct[take].mean())
        fig,ax=plt.subplots(figsize=(4,4));ax.plot([0,1],[0,1],'--',color='gray');ax.plot(bx,by,'o-')
        ax.set(xlim=(0,1),ylim=(0,1),xlabel='Mean predicted probability',ylabel='Empirical accuracy',title=name)
        fig.tight_layout();fig.savefig(out/f'{name}_calibration.png',dpi=130);plt.close(fig)
        history=path.parents[1]/'history.json'
        if history.exists():
            hs=read_json(history);fig,axes=plt.subplots(1,2,figsize=(8,3))
            epochs=[h['epoch'] for h in hs]
            axes[0].plot(epochs,[h['val_macro_f1'] for h in hs]);axes[0].set(xlabel='Epoch',ylabel='Validation macro-F1')
            for key in ['ce','evidence','reward','kl','zero_variance_groups']:
                if key in hs[0]:axes[1].plot(epochs,[h[key] for h in hs],label=key)
            axes[1].legend(fontsize=7);axes[1].set_xlabel('Epoch');fig.suptitle(name);fig.tight_layout()
            fig.savefig(out/f'{name}_learning.png',dpi=130);plt.close(fig)
    cis={}
    for name,(d,path) in items.items():
        controls=[f"M0_B_s{d['seed']}"]
        if name.startswith('M4_'):controls.append(f"M3_slots_s{d['seed']}")
        if name.startswith('R2_'):controls.append(f"R1_reward_s{d['seed']}")
        for base in controls:
            if base not in items or name==base:continue
            with np.load(path.parent/'predictions.npz') as a,np.load(items[base][1].parent/'predictions.npz') as b:
                if not np.array_equal(a['names'],b['names']):raise ValueError('Prediction names differ')
                cis[name+'__vs__'+base]=paired_actor_bootstrap(a['y'],a['prob'].argmax(1),b['prob'].argmax(1),a['actors'])
    write_json(out/'paired_actor_intervals.json',cis)
    purpose=next(iter(purposes));lines=['# Execution report', '',f'Run type: **{purpose.upper()}**. Evaluation split: **{split}**.',
      'Smoke results validate software only and must not be presented as final scientific results.' if purpose=='smoke' else
      'These experiments reuse historically examined CREMA-D speakers and are exploratory.', '',
      '| Model | Seeds | N | Accuracy | Macro-F1 | UAR |', '|---|---:|---:|---:|---:|---:|']
    for a in aggregate:lines.append(f"| {a['model']} | {a['n_seeds']} | {a['n_samples']} | {a['accuracy_mean']:.4f} | {a['macro_f1_mean']:.4f} | {a['uar_mean']:.4f} |")
    lines += ['', '## Interpretation boundaries',
      '- A larger score here does not establish statistical superiority. Use paired actor intervals and seed variability.',
      '- DTW enrichment measures agreement with a weak training target; it does not validate emotion localization.',
      '- Gain metrics are absent until actual waveform re-extraction has completed.',
      '- RL uses discrete frame selection and sampled class actions; this is not a ReaLVR reproduction.',
      '- Actor-intended labels differ from listener judgments.', '', '## Artifacts',
      '- per_run.csv and aggregate.csv: measured scores, missing values left blank.',
      '- paired_actor_intervals.json: equal-actor accuracy differences against B, separately by seed.',
      '- *_confusion.png: raw counts; cases.csv in each evaluation directory contains successes and failures.',
      '- Original checkpoints and histories remain in each run folder.']
    (out/'RUN_REPORT.md').write_text('\n'.join(lines)+'\n')
    print('Wrote',out,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--runs',required=True);p.add_argument('--out',required=True)
    p.add_argument('--split',choices=['val','test'],default='test');a=p.parse_args();summarize(a.runs,a.out,a.split)
