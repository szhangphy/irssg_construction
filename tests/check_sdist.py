"""Verify the distributed solver before starting the Linux wheel matrix."""
import hashlib
from pathlib import Path
import sys
import tarfile
import tempfile

with tempfile.TemporaryDirectory() as folder:
    with tarfile.open(sys.argv[1], "r:gz") as archive:
        archive.extractall(folder, filter="data")
    base, = Path(folder).resolve().iterdir()
    engine = base / "irssg/engine"
    if (base / "irssg/data/atomic_basis").exists() or any(base.rglob("*.so")):
        raise ValueError("Private calculation data or prebuilt library in source archive")
    database = engine / "GMTQC/src/identify.pkl"
    with tarfile.open(base / "src_mom2ssg/ssg_data/identify.pkl.tar.gz") as compressed:
        member = compressed.getmember("identify.pkl")
        if not member.isfile() or member.size != 106644212:
            raise ValueError("Invalid catalogue")
        catalogue_digest = hashlib.file_digest(compressed.extractfile(member), "sha256").hexdigest()
    for root in (engine, engine / "GMTQC"):
        inventory = set()
        for line in (root / "SHA256SUMS").read_text().splitlines():
            digest, name = line.split("  ", 1)
            path = root / name
            if path in inventory or not path.resolve().is_relative_to(root):
                raise ValueError(name)
            inventory.add(path)
            actual = catalogue_digest if path == database else hashlib.sha256(path.read_bytes()).hexdigest()
            if actual != digest:
                raise ValueError(f"Invalid checksum: {name}")
        found = {path for path in root.rglob("*") if path.is_file()}
        found.remove(root / "SHA256SUMS")
        if found | {database} != inventory:
            raise ValueError(f"Invalid solver inventory: {inventory ^ (found | {database})}")
        print("Verified", root.name, len(inventory), "files")
