"""Guard against unintended Python writes outside the current new group directory."""
import os,sys
from pathlib import Path
if os.getenv("GMTQC_WRITE_ROOT"):
    root=Path(os.environ["GMTQC_WRITE_ROOT"]).resolve()
    def check(path):
        if not isinstance(path,(str,bytes,os.PathLike)):
            return
        f=Path(os.fsdecode(path)).resolve()
        if root not in f.parents and root!=f:
            raise PermissionError(str(f))
    def protect(event,args):
        if event=='open' and args[2] & (os.O_RDWR|os.O_WRONLY|os.O_TRUNC|os.O_APPEND|os.O_CREAT):
            check(args[0])
            if isinstance(args[0],(str,bytes,os.PathLike)) and os.path.lexists(args[0]):
                raise FileExistsError(args[0])
        if event in ('os.remove','os.rename','os.link','os.symlink','os.rmdir','os.truncate'):
            raise PermissionError(event)
        if event in ('os.mkdir','os.chmod','os.chown','os.utime'):
            check(args[0])
    sys.addaudithook(protect)
