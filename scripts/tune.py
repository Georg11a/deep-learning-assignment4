"""Optional bounded validation-only search. No test-set reads or automatic conclusions."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

p=argparse.ArgumentParser();p.add_argument('--cache',required=True);p.add_argument('--out',default='runs/tuning')
p.add_argument('--config',default='configs/M4_evidence.json');p.add_argument('--epochs',type=int,default=30)
a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True);records=[]
base=json.loads(Path(a.config).read_text())
for lr in [.0003,.001]:
    for weight in [.03,.1]:
        name=f'lr{lr}_ev{weight}';config=out/(name+'.json');run=out/name
        config.write_text(json.dumps(dict(base,lr=lr,lambda_ev=weight,epochs=a.epochs),indent=2))
        if not (run/'run_info.json').exists():
            subprocess.run([sys.executable,'-m','speechlab.train','--cache',a.cache,'--config',str(config),'--out',str(run),'--seed','7'],check=True)
        metric=json.loads((run/'val_metrics.json').read_text())
        records.append(dict(config=str(config),validation_macro_f1=metric['macro_f1']))
best=max(records,key=lambda r:r['validation_macro_f1'])
(out/'selected_config.json').write_text(Path(best['config']).read_text())
(out/'selection.json').write_text(json.dumps(dict(rule='max validation macro-F1, seed 7, four fixed candidates',candidates=records,selected=best),indent=2))
print('Selected config:',out/'selected_config.json')
