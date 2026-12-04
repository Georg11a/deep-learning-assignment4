"""Build test-result tables and validation/test comparison from audited artifacts."""
import csv,json,re
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'reports/acl_report'
assert json.loads((ROOT/'verification/final_test_audit.json').read_text())['status']=='passed'
A={r['model']:r for r in csv.DictReader(open(ROOT/'reports/test_full/aggregate.csv'))}
V={r['model']:r for r in csv.DictReader(open(ROOT/'reports/val_full/aggregate.csv'))}
def cell(model,key,digits=2,scale=100):
    return f"{scale*float(A[model][key+'_mean']):.{digits}f} ({scale*float(A[model][key+'_sd']):.{digits}f})"
main=[]
for m,label in [('M0_B','HW3 B'),('M0_C','HW3 C'),('M1_mean','M1 mean'),('M2_attention','M2 attention'),('M3_slots','M3 slots'),('M4_evidence','M4 evidence')]:
    main.append(label+' & '+' & '.join(cell(m,k,3 if k=='gain_flip' and m.startswith('M0') else 2) for k in ['accuracy','macro_f1','uar','gain_flip'])+r' \\')
abl=[]
for m,label in [('M4_evidence','M4 reference'),('A_whole','Whole-clip target'),('A_random_neg','Random negatives'),('A_contrast','Answer contrast'),('A_k8','Eight slots')]:
    abl.append(label+' & '+cell(m,'macro_f1')+' & '+f"{100*(float(A[m]['macro_f1_mean'])-float(A['M4_evidence']['macro_f1_mean'])):+.2f}"+r' \\')
rl=[]
for m,label in [('R0_recurrent','R0 soft CE'),('R0_hard','R0 hard (same weights)'),('R1_reward','R1 reward'),('R2_reward_evidence','R2 reward + evidence')]:
    rl.append(label+' & '+' & '.join(cell(m,k) for k in ['accuracy','macro_f1','gain_flip'])+' & '+f"{float(A[m]['ece_mean']):.3f}"+r' \\')
diag=[]
for m,label in [('M3_slots','M3 slots'),('M4_evidence','M4 evidence')]:
    diag.append(label+' & '+cell(m,'enrichment',4,1)+' & '+cell(m,'enrichment_shuffle',5,1)+' & '+cell(m,'utility_top_drop')+' & '+cell(m,'utility_random_drop')+r' \\')
tex=(OUT/'main.tex').read_text()
for name,lines in [('main',main),('ablation',abl),('rl',rl),('diag',diag)]:
    block=f'% BEGIN_AUTO_{name}\n'+'\n'.join(lines)+f'\n% END_AUTO_{name}'
    assert f'% BEGIN_AUTO_{name}' in tex,name
    tex=re.sub(f'% BEGIN_AUTO_{name}.*?% END_AUTO_{name}',lambda _:block,tex,flags=re.S)
    (OUT/f'table_{name}.tex').write_text('\n'.join(lines)+'\n')
(OUT/'main.tex').write_text(tex)

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
fig,axes=plt.subplots(1,2,figsize=(7,2.55))
groups=[(['M0_B','M0_C','M1_mean','M2_attention','M3_slots','M4_evidence'],['HW3 B','HW3 C','M1 mean','M2 attention','M3 slots','M4 evidence']),
        (['R0_recurrent','R0_hard','R1_reward','R2_reward_evidence'],['R0 soft','R0 hard','R1 reward','R2 + evidence'])]
for ax,(models,labels) in zip(axes,groups):
    y=np.arange(len(models))
    for data,label,shift,color,marker in [(V,'Validation',-.13,'#176B87','o'),(A,'Test',.13,'#BA4A00','s')]:
        ax.errorbar([100*float(data[m]['macro_f1_mean']) for m in models],y+shift,
                    xerr=[100*float(data[m]['macro_f1_sd']) for m in models],fmt=marker,ms=4,capsize=2,color=color,label=label,lw=1)
    ax.set_yticks(y,labels);ax.invert_yaxis();ax.set_xlabel('Macro-F1 (%)')
    ax.grid(axis='x',alpha=.15);ax.legend(loc='lower left',fontsize=7,frameon=True,facecolor='white',edgecolor='none',framealpha=1)
axes[0].set_xlim(48,80);axes[1].set_xlim(25,80)
axes[0].set_title('(a) Main models',loc='left',fontsize=9)
axes[1].set_title('(b) Recurrent and RL controls',loc='left',fontsize=9)
fig.tight_layout(w_pad=2)
fig.savefig(OUT/'figures/report_final_test.pdf',bbox_inches='tight')
fig.savefig(ROOT/'reports/test_full/report_final_test.png',dpi=200,bbox_inches='tight')
plt.close(fig)
print('Built final-test tables and validation/test figure.')
