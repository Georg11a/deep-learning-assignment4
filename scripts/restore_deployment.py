"""Restore the frozen M1 demo assets from the versioned submission bundle."""
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / 'assets' / 'deployment'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    manifest = json.loads((BUNDLE / 'manifest.json').read_text())
    planned = []
    for entry in manifest['files']:
        source = (BUNDLE / entry['file']).resolve()
        target = (ROOT / entry['target']).resolve()
        if BUNDLE.resolve() not in source.parents or ROOT not in target.parents:
            raise ValueError('Unexpected deployment path')
        if digest(source) != entry['sha256']:
            raise ValueError('Bundled asset hash mismatch: ' + entry['file'])
        if target.exists() and digest(target) != entry['sha256']:
            raise ValueError('Existing file differs; preserve it before restoring: ' + entry['target'])
        planned.append((source, target))
    # Check every hash and collision before writing any target.
    for source, target in planned:
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            shutil.copy2(source, target)
    print(f'Restored/verified {len(planned)} deployment files for M1 seed 23.')
    print('Next: python -m streamlit run app.py')
    print('First analysis downloads the pinned WavLM backbone if it is not cached.')


if __name__ == '__main__':
    main()
