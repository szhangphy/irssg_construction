"""Usage: python -I -B tests/test_legacy_ssg.py"""
from pathlib import Path
from unittest.mock import patch
import tempfile
import unittest
import os
import struct

from irssg import cli
from irssg.legacy_ssg import tagged_ssg


def stream(serial=b"1.1.1.1"):
    rotation = (1,0,0,0,1,0,0,0,1)
    block = struct.pack("=17di", *rotation, 1,0,0,0,0,0,1,0, 1)
    return (struct.pack("=i",len(serial)) + serial + struct.pack("=i",1) + block +
            struct.pack("=i",1) + block + struct.pack("=9i3d", *rotation, 0,0,0))


class Legacy(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(directory.name)
        self.raw = stream()
        Path("irssg.in").write_bytes(self.raw)

    def test_untouched_payload(self):
        self.assertEqual(cli._ensure_symmetry_data([]), 0)
        self.assertEqual(Path("irssg.in").read_bytes(), self.raw)
        self.assertEqual(Path("ssg.data").read_bytes(), b"SSG " + struct.pack("=i", 1) + self.raw)

    def test_existing_takes_priority(self):
        Path("ssg.data").write_bytes(b"already present")
        self.assertEqual(cli._ensure_symmetry_data([]), 0)
        self.assertEqual(Path("ssg.data").read_bytes(), b"already present")

    def test_dangling_link_is_not_a_destination(self):
        Path("ssg.data").symlink_to("not-created")
        self.assertNotEqual(cli._ensure_symmetry_data([]), 0)
        self.assertTrue(Path("ssg.data").is_symlink())
        self.assertFalse(Path("not-created").exists())

    def test_soc_does_not_consume_ssg(self):
        with patch.object(cli, "_run_ssg", return_value=17) as run:
            self.assertEqual(cli._ensure_symmetry_data([], prefer_msg=True), 17)
            run.assert_called_once_with([])
        self.assertFalse(Path("ssg.data").exists())
        self.assertFalse(Path("msg.data").exists())

    def test_explicit_structure_takes_priority(self):
        with patch.object(cli, "_run_ssg", return_value=0) as run:
            self.assertEqual(cli._ensure_symmetry_data(["-c","POSCAR"]), 0)
            run.assert_called_once_with(["-c","POSCAR"])
        self.assertFalse(Path("ssg.data").exists())

    def test_bad_input_no_fallback(self):
        with patch.object(cli, "_run_ssg") as run, patch("irssg.legacy_ssg.tagged_ssg", side_effect=ValueError("bad stream")):
            self.assertNotEqual(cli._ensure_symmetry_data([]), 0)
            run.assert_not_called()
        self.assertFalse(Path("ssg.data").exists())

    def test_bounds(self):
        body = self.raw
        for n in range(len(body)):
            with self.assertRaises(ValueError):
                tagged_ssg(body[:n])
        for bad in (body+b"!",stream(b"0.1.1.1"),stream(b"231.1.1.1"),stream(b"not a group"),
                    stream(b"1.1.1.1.MSG"), b"SSG "+body, b"MSG "+body,
                    body[:-8]+struct.pack("=d",float("nan"))):
            with self.assertRaises(ValueError):
                tagged_ssg(bad)
        for at, value in ((0, -1), (0, 101), (11, 0), (11, 5), (151, 0), (155, 0), (155, 2401)):
            with self.assertRaises(ValueError):
                tagged_ssg(body[:at]+struct.pack("=i",value)+body[at+4:])


if __name__ == "__main__":
    unittest.main(verbosity=2)
