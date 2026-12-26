"""Restore only the pinned, native IRSSG catalogue for a wheel build."""
import hashlib
from pathlib import Path
import sys
import tarfile

expected = "550690ba538a972e57cbf564ac72219465ea8997cfc857a9f7ee219e1a0ab96f"
archive, output = map(Path, sys.argv[1:])
with tarfile.open(archive, "r:gz") as stream:
    entry = stream.getmember("identify.pkl")
    if not entry.isfile() or entry.size != 106644212:
        raise ValueError("Invalid IRSSG catalogue member")
    data = stream.extractfile(entry).read()
if hashlib.sha256(data).hexdigest() != expected:
    raise ValueError("IRSSG catalogue checksum mismatch")
output.write_bytes(data)
