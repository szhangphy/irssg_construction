from __future__ import annotations

import re

CRYSTAL_SCH = {
    "C1", "Ci", "C2", "Cs", "C2h", "D2", "C2v", "D2h",
    "C4", "S4", "C4h", "D4", "C4v", "D2d", "D4h",
    "C3", "C3i", "D3", "C3v", "D3d",
    "C6", "C3h", "C6h", "D6", "C6v", "D3h", "D6h",
    "T", "Th", "O", "Td", "Oh",
    "S2", "S6", "C1h", "C1v", "D1", "D1h", "D1d",
}


def _unique_rotation_count(rot_list, tol=1e-4):
    unique = []
    if rot_list is None:
        return None
    for rot in rot_list:
        try:
            import numpy as np
            arr = np.asarray(rot, dtype=float)
        except Exception:
            return None
        if arr.shape != (3, 3):
            continue
        if not any(np.max(np.abs(arr - old)) < tol for old in unique):
            unique.append(arr)
    return len(unique)


def normalize_eqv_pg_label(pg_label, spin_rot_list=None):
    """Canonical HM for crystallographic types, Schoenflies otherwise."""
    if not isinstance(pg_label, str) or not pg_label.strip():
        raise KeyError("A non-empty point-group symbol is required")
    raw = pg_label.strip().replace(" ", "").replace(".", "")
    hm, sch = get_std_pg(raw)
    # A bare cyclic order can coincide with a polyhedral HM symbol.
    if (raw.isdigit() and not sch.startswith("C")
            and _unique_rotation_count(spin_rot_list) == int(raw)):
        return f"C{int(raw)}"
    improper = re.fullmatch(r"S(\d+)", sch)
    if improper and int(improper.group(1)) % 2:
        sch = hm_to_schoenflies(hm)
    return schoenflies_to_hm(sch) if sch in CRYSTAL_SCH else sch

def _normalize_hm_label(hm: str) -> tuple[str, str]:
    raw = hm.strip()
    if raw == "":
        raise KeyError("Unknown or unsupported HM point-group label: ''")
    s = raw.replace(" ", "").replace(".", "").lower()

    # Match the complete axis order, including noncrystallographic multi-digit axes.
    s = re.sub(r"(\d+)bar", r"-\1", s)
    s = re.sub(r"bar(\d+)", r"-\1", s)

    if s == "m3m":
        s = "m-3m"
    if s in {"2mm", "m2m"}:
        s = "mm2"
    if s in {"-6m2", "-62m"}:
        s = "-6m2"
    if s in {"-4m2", "-42m"}:
        s = "-42m"
    if s in {"31m", "3m1"}:
        s = "3m"
    if s in {"312", "321"}:
        s = "32"
    if s in {"-31m", "-3m1"}:
        s = "-3m"
    return raw, s


def _hm_to_schoenflies_irssg(s: str):
    hm2sch = {
        "1": "C1",
        "-1": "Ci",
        "-2": "Cs",
        "2": "C2",
        "m": "Cs",
        "2/m": "C2h",
        "222": "D2",
        "mm2": "C2v",
        "mmm": "D2h",
        "4": "C4",
        "-4": "S4",
        "4/m": "C4h",
        "422": "D4",
        "4mm": "C4v",
        "-42m": "D2d",
        "4/mmm": "D4h",
        "3": "C3",
        "-3": "C3i",
        "32": "D3",
        "3m": "C3v",
        "-3m": "D3d",
        "6": "C6",
        "-6": "C3h",
        "6/m": "C6h",
        "622": "D6",
        "6mm": "C6v",
        "-6m2": "D3h",
        "6/mmm": "D6h",
        "23": "T",
        "m-3": "Th",
        "-43m": "Td",
        "-4m3": "Td",
        "432": "O",
        "m-3m": "Oh",
        "532": "I",
        "m-3-5": "Ih",
        "m-35": "Ih",
        "-5-3m": "Ih",
    }
    if s in hm2sch:
        return hm2sch[s]

    m = re.fullmatch(r"(\d+)mm", s)
    if m:
        n = int(m.group(1))
        return f"C{n}v" if n >= 1 else None
    m = re.fullmatch(r"(\d+)m", s)
    if m:
        n = int(m.group(1))
        return f"C{n}v" if n >= 1 else None
    m = re.fullmatch(r"(\d+)/m", s)
    if m:
        n = int(m.group(1))
        return f"C{n}h" if n >= 1 else None

    m = re.fullmatch(r"(\d+)22", s)
    if m:
        n = int(m.group(1))
        return f"D{n}" if n >= 1 else None
    m = re.fullmatch(r"(\d+)2", s)
    if m:
        n = int(m.group(1))
        if n >= 3 and n % 2 == 1:
            return f"D{n}"

    m = re.fullmatch(r"(\d+)/mmm", s)
    if m:
        n = int(m.group(1))
        return f"D{n}h" if n >= 1 else None
    # Both settings describe Dnd for even n and Dnh for odd n.
    m = re.fullmatch(r"-(\d+)(?:m2|2m)", s)
    if m:
        k = int(m.group(1))
        if k % 2 == 0 and k >= 4:
            n = k // 2
            return f"D{n}d" if n % 2 == 0 else f"D{n}h"
        if k >= 3 and k % 2:
            return f"D{k}d"
    m = re.fullmatch(r"-(\d+)m", s)
    if m:
        n = int(m.group(1))
        if n >= 3 and n % 2 == 1:
            return f"D{n}d"

    m = re.fullmatch(r"(\d+)", s)
    if m:
        n = int(m.group(1))
        return f"C{n}" if n >= 1 else None

    m = re.fullmatch(r"-(\d+)", s)
    if m:
        k = int(m.group(1))
        if k == 1:
            return "Ci"
        if k == 3:
            return "C3i"
        if k == 4:
            return "S4"
        if k < 1:
            return None
        if k % 2 == 0:
            n = k // 2
            return f"C{n}h" if n % 2 == 1 else f"S{k}"
        # Odd-order rotoinversion is a 2k-order rotoreflection group.
        return f"S{2*k}"

    return None


def _schoenflies_to_hm_irssg(s: str):
    exact = {
        "C1": "1",
        "Ci": "-1",
        "Cs": "m",
        "C2": "2",
        "C2h": "2/m",
        "D2": "222",
        "C2v": "mm2",
        "D2h": "mmm",
        "C3": "3",
        "C3i": "-3",
        "D3": "32",
        "C3v": "3m",
        "D3d": "-3m",
        "C4": "4",
        "S4": "-4",
        "C4h": "4/m",
        "D4": "422",
        "C4v": "4mm",
        "D2d": "-42m",
        "D4h": "4/mmm",
        "C6": "6",
        "C3h": "-6",
        "C6h": "6/m",
        "D6": "622",
        "C6v": "6mm",
        "D3h": "-6m2",
        "D6h": "6/mmm",
        "T": "23",
        "Td": "-43m",
        "Th": "m-3",
        "O": "432",
        "Oh": "m-3m",
        "I": "532",
        "Ih": "-5-3m",
        "S1": "m",
        "C1h": "m",
        "C1v": "m",
        "D1": "2",
        "D1h": "mm2",
        "D1d": "2/m",
    }
    if s in exact:
        return exact[s]

    m = re.fullmatch(r"([CDS])(\d+)([hvd]?|i)", s)
    if not m:
        return None
    prefix, n_str, suffix = m.groups()
    n = int(n_str)
    suffix = (suffix or "").lower()
    if n < 1:
        return None

    if prefix == "C":
        if suffix == "":
            return str(n)
        if suffix == "v":
            return f"{n}mm" if n % 2 == 0 else f"{n}m"
        if suffix == "h":
            return f"{n}/m" if n % 2 == 0 else f"-{2*n}"
        if suffix == "i" and n == 3:
            return "-3"
        raise KeyError(f"Unknown or unsupported Schoenflies label: '{s}'")

    if prefix == "S":
        if suffix:
            return None
        if n % 2:
            return f"-{2*n}"
        # Sn is rotation + reflection; HM bar(k) is rotation + inversion.
        return f"-{n}" if n % 4 == 0 else f"-{n//2}"

    if prefix == "D":
        if suffix == "":
            return f"{n}22" if n % 2 == 0 else f"{n}2"
        if suffix == "h":
            return f"{n}/mmm" if n % 2 == 0 else f"-{2*n}m2"
        if suffix == "d":
            if n == 2:
                return "-42m"
            return f"-{2*n}2m" if n % 2 == 0 else f"-{n}m"
    return None


def hm_to_schoenflies(hm: str) -> str:
    """
    Convert Hermann–Mauguin (international) point-group symbol to Schoenflies.
    Use the IRSSG finite-group rules first, then try pymatgen for other labels.
    """
    if hm is None:
        raise ValueError("hm must be a non-empty string")
    if not isinstance(hm, str):
        # For non-string labels, behave as unsupported (KeyError).
        raise KeyError(f"Unknown or unsupported HM point-group label: '{hm}'")

    # ---------- 1) Preprocessing and synonyms ----------
    raw, s = _normalize_hm_label(hm)

    manual = _hm_to_schoenflies_irssg(s)
    if manual is not None:
        return manual

    # Optional parser for labels outside the supported finite-group rules.
    try:
        from pymatgen.symmetry.groups import PointGroup

        # 2a) Direct construction; handle attribute-name differences across versions
        for candidate in (s, raw):
            try:
                pg = PointGroup(candidate)
            except Exception:
                continue
            for attr in ("sch_symbol", "schoenflies_symbol", "schoenflies"):
                if hasattr(pg, attr):
                    val = getattr(pg, attr)
                    if val:
                        return str(val)

        # 2b) Iterate all point groups and match by international symbol
        try:
            from pymatgen.symmetry.groups import all_pointgroups

            def norm(x: str) -> str:
                return x.replace(" ", "").replace(".", "").lower()

            target = norm(s)
            for pg in all_pointgroups:
                intl = getattr(pg, "intl_symbol", None)
                if intl and norm(str(intl)) == target:
                    for attr in ("sch_symbol", "schoenflies_symbol", "schoenflies"):
                        if hasattr(pg, attr):
                            val = getattr(pg, attr)
                            if val:
                                return str(val)
        except Exception:
            pass
    except Exception:
        pass

    # If neither path works, raise a unified error
    raise KeyError(
        f"Unsupported or ambiguous HM point-group symbol: {raw!r}. "
        "Try installing pymatgen (pip install pymatgen) for broader parsing."
    )


def schoenflies_to_hm(sch: str) -> str:
    """
    Convert Schoenflies notation to Hermann–Mauguin (international) symbol.
    - Prefer crystallographic canonical HM where applicable.
    - Handle common non-crystallographic groups (I, Ih) approximately.

    Exceptions align with hm_to_schoenflies:
      - None -> ValueError("...non-empty string")
      - Non-string/unsupported -> KeyError
    """
    if sch is None:
        raise ValueError("sch must be a non-empty string")
    if not isinstance(sch, str):
        raise KeyError(f"Unknown or unsupported Schoenflies label: '{sch}'")

    raw = sch.strip()
    if raw == "":
        raise KeyError("Unknown or unsupported Schoenflies label: ''")

    # Canonicalize basic casing like C2v, D3h, Td, Oh, etc.
    s = raw.replace(" ", "").replace(".", "")

    manual = _schoenflies_to_hm_irssg(s)
    if manual is not None:
        return manual

    # Try to use pymatgen if available by inverting the point-group list
    try:
        from pymatgen.symmetry.groups import all_pointgroups

        def norm(x: str) -> str:
            return x.replace(" ", "").replace(".", "")

        target = norm(s)
        for pg in all_pointgroups:
            for attr in ("sch_symbol", "schoenflies_symbol", "schoenflies"):
                if hasattr(pg, attr):
                    sch_sym = getattr(pg, attr)
                    if sch_sym and norm(str(sch_sym)) == target:
                        intl = getattr(pg, "intl_symbol", None)
                        if intl:
                            return str(intl)
        # If not matched, continue to manual rules
    except Exception:
        pass

    # No rule matched
    raise KeyError(f"Unknown or unsupported Schoenflies label: '{sch}'")




def get_std_pg(pg_label):
    cry_TF = True
    check_set = {"C", "S", "D", "T", "O", "I"}
    if any(ch in pg_label for ch in check_set):
        cry_TF = False
    # print(pg_label, cry_TF)
    if cry_TF:
        sch_label = hm_to_schoenflies(pg_label)
    else:
        sch_label = pg_label
    # print(sch_label)
    # get the H-M label
    if cry_TF:
        HM_label =pg_label
    else:
        HM_label = schoenflies_to_hm(pg_label)
    return HM_label, sch_label



if __name__ == '__main__':
    print(get_std_pg('32'))
