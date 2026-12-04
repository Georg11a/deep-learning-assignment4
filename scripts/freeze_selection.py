"""Record a validation-based deployment choice before opening test results."""
import argparse
import hashlib
import json
from datetime import datetime,timezone
from pathlib import Path

p=argparse.ArgumentParser();p.add_argument('--runs',default='runs/full');p.add_argument('--checkpoint',required=True)
p.add_argument('--reason',required=True);a=p.parse_args();runs=Path(a.runs)
target=runs/'FINAL_SELECTION.json'
if target.exists():raise SystemExit('Selection already frozen; retain this audit record.')
ck=Path(a.checkpoint)
if not ck.exists() or not (ck.parent/'val_metrics.json').exists():raise SystemExit('Checkpoint/validation metrics missing.')
target.write_text(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),checkpoint=str(ck),
    checkpoint_sha256=hashlib.sha256(ck.read_bytes()).hexdigest(),reason=a.reason,
    validation_metrics=json.loads((ck.parent/'val_metrics.json').read_text()),
    note='Historical HW3 test inspection still makes this exploratory; freezing now does not undo it.'),indent=2))
print(target)
