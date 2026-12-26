"""Read the pre-header IRSSG binary SSG stream without changing its payload."""
from pathlib import Path
import math
import re
import struct

# Native stream layout and bounds in lib/get_ssg.f90 (get_ssg_op).
_INT = struct.Struct("=i")
_LABEL_LIMIT = 100
_SPIN_LIMIT = 4
_OPERATION_LIMIT = 2400
# O(3) (9 doubles), SU(2) (4 complex doubles), time sign (int32).
_SPIN_BYTES = 9 * 8 + 4 * 16 + 4
# Each spatial operation adds a lattice rotation and a translation.
_OPERATION_BYTES = _SPIN_BYTES + 9 * 4 + 3 * 8
_MAX_BYTES = 3 * 4 + _LABEL_LIMIT + _SPIN_LIMIT * _SPIN_BYTES + _OPERATION_LIMIT * _OPERATION_BYTES


def _check_spin(block: bytes, count: int) -> None:
    values = struct.unpack_from(f"={17 * count}d", block)
    signs = struct.unpack_from(f"={count}i", block, count * 17 * 8)
    if not all(map(math.isfinite, values)) or any(s not in (-1, 1) for s in signs):
        raise ValueError("non-finite spin matrix or invalid time-reversal sign")


def tagged_ssg(raw: bytes) -> bytes:
    """Validate a serial-first SSG stream, then prepend the native header."""
    if len(raw) < 12 or len(raw) > _MAX_BYTES:
        raise ValueError("invalid legacy stream size")
    length, = _INT.unpack_from(raw)
    if not 1 <= length <= _LABEL_LIMIT or len(raw) < 12 + length:
        raise ValueError("invalid legacy SSG serial length")
    serial = raw[4:4 + length]
    match = re.fullmatch(rb"([1-9][0-9]*)(?:\.[1-9][0-9]*){3}(?:\.[LPN])?", serial)
    if not match or int(match[1]) > 230:
        raise ValueError("expected a legacy SSG serial with a parent space-group number")
    nspin, = _INT.unpack_from(raw, 4 + length)
    if not 1 <= nspin <= _SPIN_LIMIT:
        raise ValueError("invalid spin-only operation count")
    start = 8 + length
    offset = start + nspin * _SPIN_BYTES
    if len(raw) < offset + 4:
        raise ValueError("incomplete spin-only operation block")
    nraw, = _INT.unpack_from(raw, offset)
    if nraw <= 0 or nspin * nraw > _OPERATION_LIMIT:
        raise ValueError("invalid expanded operation count")
    if len(raw) != offset + 4 + nraw * _OPERATION_BYTES:
        raise ValueError("operation counts and legacy stream length disagree")
    _check_spin(raw[start:offset], nspin)
    _check_spin(raw[offset + 4:], nraw)
    if not all(map(math.isfinite, struct.unpack_from(f"={3 * nraw}d", raw, len(raw) - 24 * nraw))):
        raise ValueError("non-finite spatial translation")
    return b"SSG " + _INT.pack(int(match[1])) + raw


def import_legacy_ssg(source: Path, target: Path) -> None:
    if not source.is_file():
        raise ValueError("expected a regular binary input")
    with source.open("rb") as reader:
        data = tagged_ssg(reader.read(_MAX_BYTES + 1))
    with target.open("xb") as writer:
        writer.write(data)
