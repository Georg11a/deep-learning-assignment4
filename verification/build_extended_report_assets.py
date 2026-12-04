"""Build ACL tables and a scientific figure from the audited validation artifacts."""
import csv
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/acl_report'
A={r['model']:r for r in csv.DictReader(open(ROOT/'reports/val_full/aggregate.csv'))}
P={r['run']:r for r in csv.DictReader(open(ROOT/'reports/val_full/per_run.csv'))}
assert json.loads((ROOT/'verification/extended_results_audit.json').read_text())['metrics_recomputed']
def cell(model,key,digits=2):
    return f"{100*float(A[model][key+'_mean']):.{digits}f} ({100*float(A[model][key+'_sd']):.{digits}f})"

main=[]
for m,label in [('M0_B','HW3 B'),('M0_C','HW3 C'),('M1_mean','M1 mean'),('M2_attention','M2 attention'),('M3_slots','M3 slots'),('M4_evidence','M4 evidence')]:
    main.append(label+' & '+' & '.join(cell(m,k,3 if k=='gain_flip' and m.startswith('M0') else 2) for k in ['accuracy','macro_f1','uar','gain_flip'])+r' \\')
(OUT/'table_main.tex').write_text('\n'.join(main)+'\n')
abl=[]
for m,label in [('M4_evidence','M4 reference'),('A_whole','Whole-clip target'),('A_random_neg','Random negatives'),('A_contrast','Answer-contrast weights'),('A_k8','Eight slots')]:
    abl.append(label+' & '+cell(m,'macro_f1')+' & '+f"{100*(float(A[m]['macro_f1_mean'])-float(A['M4_evidence']['macro_f1_mean'])):+.2f}"+r' \\')
(OUT/'table_ablation.tex').write_text('\n'.join(abl)+'\n')
rl=[]
for m,label in [('R0_recurrent','R0 soft CE'),('R0_hard','R0 hard (same weights)'),('R1_reward','R1 reward'),('R2_reward_evidence','R2 reward + evidence')]:
    rl.append(label+' & '+' & '.join(cell(m,k) for k in ['accuracy','macro_f1','gain_flip'])+' & '+f"{float(A[m]['ece_mean']):.3f}"+r' \\')
(OUT/'table_rl.tex').write_text('\n'.join(rl)+'\n')
tex=(OUT/'main.tex').read_text()
for name,lines in [('main',main),('ablation',abl),('rl',rl)]:
    block=f'% BEGIN_AUTO_{name}\n'+ '\n'.join(lines)+f'\n% END_AUTO_{name}'
    tex=tex.replace('\\input{table_'+name+'}',block)
    tex=re.sub(f'% BEGIN_AUTO_{name}.*?% END_AUTO_{name}',lambda _:block,tex,flags=re.S)
(OUT/'main.tex').write_text(tex)

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
fig,axes=plt.subplots(1,2,figsize=(7,2.5),gridspec_kw={'width_ratios':[.93,1.07]})
mods=['A_whole','A_random_neg','A_contrast','A_k8'];labels=['Whole clip','Random negatives','Answer contrast','Eight slots']
for i,(s,c) in enumerate(zip([7,11,23],['#176B87','#BA4A00','#725AC1'])):
    delta=[100*(float(P[f'{m}_s{s}']['macro_f1'])-float(P[f'M4_evidence_s{s}']['macro_f1'])) for m in mods]
    axes[0].scatter(delta,np.arange(4)+(i-1)*.14,s=24,color=c,label=f'Seed {s}',zorder=3)
axes[0].axvline(0,color='#777777',lw=.8)
axes[0].set_yticks(range(4),labels);axes[0].invert_yaxis()
axes[0].set_xlabel('Macro-F1 difference from M4 (pp)')
axes[0].set_title('(a) Ablation changes by seed',loc='left',fontsize=9)
axes[0].legend(loc='upper right',fontsize=6.8,frameon=False)
axes[0].grid(axis='x',alpha=.15)
for model,label,c in [('R1_reward','R1 reward','#176B87'),('R2_reward_evidence','R2 + evidence','#BA4A00')]:
    ys=np.array([[r['val_macro_f1']*100 for r in json.loads((ROOT/f'runs/full/{model}_s{s}/history.json').read_text())] for s in [7,11,23]])
    x=np.arange(1,11);mu=ys.mean(0);sd=ys.std(0,ddof=1)
    axes[1].plot(x,mu,color=c,label=label,lw=1.5)
    axes[1].fill_between(x,mu-sd,mu+sd,color=c,alpha=.13,lw=0)
for model,label,ls in [('R0_recurrent','R0 soft','--'),('R0_hard','R0 hard',':')]:
    axes[1].axhline(100*float(A[model]['macro_f1_mean']),color='#555555',ls=ls,lw=1,label=label)
axes[1].set(xlabel='RL epoch',ylabel='Validation macro-F1 (%)',xticks=[1,3,5,7,10],ylim=(25,80))
axes[1].set_title('(b) RL recovers part of the hard-read loss',loc='left',fontsize=9)
axes[1].legend(loc='lower right',fontsize=6.8,frameon=True,facecolor='white',edgecolor='none',framealpha=1,ncol=2)
fig.tight_layout(w_pad=1.8)
(OUT/'figures').mkdir(exist_ok=True)
fig.savefig(OUT/'figures/report_extended.pdf',bbox_inches='tight')
fig.savefig(ROOT/'reports/val_full/report_extended.png',dpi=200,bbox_inches='tight')
plt.close(fig)
print('Wrote three tables and extended-results figure.')
