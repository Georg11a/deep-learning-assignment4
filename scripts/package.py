"""Create a portable source package, excluding environments, audio, model downloads and runs."""
import hashlib
from pathlib import Path
import zipfile

root=Path(__file__).resolve().parents[1]
archive=root.parent/'hw4-speech-lab.zip'
excluded={'.venv','cache','runs','.git','__pycache__'}
files=[]
for p in root.rglob('*'):
    rel=p.relative_to(root)
    if any(part in excluded for part in rel.parts) or p.name=='.DS_Store' or p.suffix in {'.pyc','.zip'}:
        continue
    if p.is_file() and p.name!='MANIFEST.sha256':files.append(p)
files.sort()
manifest='\n'.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.relative_to(root).as_posix() for p in files)+'\n'
(root/'MANIFEST.sha256').write_text(manifest)
files.append(root/'MANIFEST.sha256')
with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for p in files:z.write(p,root.name+'/'+p.relative_to(root).as_posix())
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
print(archive, len(files),'files',round(archive.stat().st_size/1024/1024,2),'MiB')
