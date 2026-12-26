"""Consistency checks shared by the producer and the SI reader."""
import hashlib
import json
from pathlib import Path


def file_id(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _digest(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def _binding(table_id, branch, kind):
    return dict(schema="irssg_si_binding_v1", kind=kind, table=table_id,
                ordered_operations=_digest(branch["operations"]["operations"]),
                representations=_digest(branch["representation_tables"]),
                requirements=_digest([branch["compatibility_requirements"],
                                      branch["required_k_representations"]]))


def seal(packed, table_id, branch):
    packed["basis_binding"] = _binding(table_id, branch, packed["operation_kind"])
    packed["payload_sha256"] = _digest(packed)


def check(packed, table_id, branch, kind, selected):
    if not packed.get("basis_binding"):
        raise ValueError("Unbound representations: regenerate from the original traces with --at-filling")
    if packed.get("operation_kind") != kind or packed["basis_binding"] != _binding(table_id, branch, kind):
        raise ValueError("tqc.data, operation order or representation basis differs from the trace decomposition")
    if _digest({k:v for k,v in packed.items() if k != "payload_sha256"}) != packed.get("payload_sha256"):
        raise ValueError("Inconsistent packed representation data")
    if packed["status"] != "ok":
        return
    from irssg.electron_filling import state_count
    cutoff, _ = state_count(packed["electron_info"])
    cr = branch["compatibility_requirements"]["k_representations"]
    required = branch["required_k_representations"]["k_representations"]
    for name in (list(cr) if selected == "all" else [selected]):
        if name not in cr or name not in required or name not in packed["groups"]:
            raise ValueError("Representation branch missing: " + name)
        table = cr[name]
        fields = [v["label"] for v in table["variables"]]
        if fields != table["variable_order"] or len(set(fields)) != len(fields) or not fields:
            raise ValueError("Invalid or ambiguous compatibility variable order")
        data = packed["groups"][name]
        labels, displays = data["by_label"], data["by_display_label"]
        for v in table["variables"] + required[name]["variables"]:
            label = v["label"]
            display = v.get("display_label")
            if label not in labels or type(labels[label]) is not int or labels[label] < 0:
                raise ValueError("Missing or invalid multiplicity: " + label)
            if display and displays.get(display) != labels[label]:
                raise ValueError("Missing or inconsistent display multiplicity: " + display)
        for point in table["required_k"] + required[name]["required_k"]:
            dimension = sum(int(v["rep_degree"]) * displays[v["display_label"]]
                            for v in point["available_irreps"])
            if dimension != cutoff:
                raise ValueError("Wrong representation dimension at " + point["k_label"])


def physical_columns(indicator, branch):
    """Use induced, nonnegative columns; a lattice basis is not a monoid basis."""
    from sympy import Matrix
    from sympy.matrices.normalforms import hermite_normal_form
    variables = [v["label"] for v in indicator["variables"]]
    order = branch["variable_order"]
    pos = {label:i for i,label in enumerate(variables)}
    generators = indicator["atomic_generators"]
    raw = indicator["atomic_generator_columns_in_variables"]
    if (len(pos) != len(variables) or len(set(order)) != len(order) or
        set(pos) != set(order) or not raw or len(generators) != len(raw) or
        indicator["rejected_atomic_generator_count"] or
        len(raw) != indicator["raw_atomic_generator_count"]):
        raise ValueError("Incomplete induced BRs or mismatched variable basis")
    if any(len(row) != len(variables) or not any(row) or
           any(type(v) is not int or v < 0 for v in row) for row in raw):
        raise ValueError("Invalid physical BR column")
    columns = [[row[pos[label]] for label in order] for row in raw]
    B = Matrix(branch["compatibility_check"]["integer_lattice_basis_columns"]).T
    A = Matrix(columns).T
    if hermite_normal_form(B.row_join(A)) != hermite_normal_form(B):
        raise ValueError("Induced BR outside the compatible integer lattice")
    return dict(schema="irssg_physical_atomic_generators_v1", status="complete",
                variable_order=order, generators=generators, columns=columns)
