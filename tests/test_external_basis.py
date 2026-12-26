"""Supplemental tables must be opt-in, match their input and pass integrity checks."""
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from irssg.wave_audit import external_basis


class ExternalBasis(unittest.TestCase):
    def test_opt_in(self):
        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ):
            source = Path(root) / "tqc.data"
            source.write_bytes(b"input")
            key = "ssg_" + sha256(source.read_bytes()).hexdigest()
            table = Path(root) / (key + ".data")
            table.write_bytes(b"supplement")
            manifest = {key: {"augmented": sha256(table.read_bytes()).hexdigest()}}
            (Path(root) / "manifest.json").write_text(json.dumps(manifest))
            os.environ.pop("IRSSG_ATOMIC_BASIS", None)
            self.assertEqual(external_basis(source, "ssg"), [])
            os.environ["IRSSG_ATOMIC_BASIS"] = root
            self.assertEqual(external_basis(source, "msg"), [])
            self.assertEqual(external_basis(source, "ssg"), [table])
            table.write_bytes(b"wrong")
            with self.assertRaisesRegex((ValueError, RuntimeError, AssertionError), "checksum"):
                external_basis(source, "ssg")
