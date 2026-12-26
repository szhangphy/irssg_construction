"""Check all distributed files against SHA256SUMS before loading the catalogue."""
from tqc import _compat
from pathlib import Path
from hashlib import sha256
base=Path(__file__).resolve().parent
seen=set()
for line in (base/'SHA256SUMS').read_text().splitlines():
    digest,name=line.split('  ',1)
    path=base/name
    if name in seen or not _compat.is_relative_to(path.resolve(), base) or path.is_symlink():
        raise ValueError(name)
    seen.add(name)
    if sha256(path.read_bytes()).hexdigest()!=digest:
        raise ValueError('Checksum mismatch: '+name)
actual={p.relative_to(base).as_posix() for p in base.rglob('*') if p.is_file()
        and '__pycache__' not in p.parts and p!=base/'SHA256SUMS' and p.name!='.DS_Store'}
if actual!=seen:
    raise ValueError('inventory mismatch: '+str(actual^seen))
def ids(f):
    numbers=(base/'tests'/(f+'.txt')).read_text().split()
    if not numbers or len(numbers)!=len(set(numbers)):
        raise ValueError('empty or duplicated IDs: '+f)
    return set(numbers)
parts=[ids(f) for f in ('priority','earlier','matched','extra','joint')]
if sum(map(len,parts))!=len(ids('all')) or set.union(*parts)!=ids('all') or ids('stratified')!=parts[-1]|parts[-2]:
    raise ValueError('inconsistent test partitions')
print('Verified',len(seen),'files; inputs:',list(map(len,parts)),'total',len(ids('all')),flush=True)
