"""Bind the retained checked basis-conversion functions without shared imports."""
import ast
import hashlib
from pathlib import Path
import struct
from types import SimpleNamespace

import numpy as np

from stable_spin_basis import stable_spinor
import ssg_input_base
from tqc import irssg_data, material_topology
import nominal_filling_SSG_postprocess_20261015 as nominal

HERE = Path(__file__).resolve().parent
SOURCE = HERE / 'retained_collinear_hook.py'
SOURCE_SHA = 'ba99ee61668e681103fdb4243aea894eea516553caef8639a30a6adc894c9778'


def load_data(path):
    data = nominal.bands._load_material_topology_data(path)
    data['operations'].setdefault('msg', {})
    return data


def write_data(path, data):
    if data['operations'].get('msg') == {}: del data['operations']['msg']
    return material_topology.write_material_topology_data(path, data)


def functions():
    source = SOURCE.read_bytes()
    if hashlib.sha256(source).hexdigest() != SOURCE_SHA:
        raise ValueError('Retained basis-conversion source changed')
    tree = ast.parse(source)
    tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                 and node.name in ('spin_basis_data', 'spin_basis_topology')]
    namespace = dict(np=np, struct=struct, hashlib=hashlib, SU2=stable_spinor,
        col=SimpleNamespace(base=ssg_input_base),
        read_irssg_data_operations=irssg_data.read_irssg_data_operations,
        _load_material_topology_data=load_data,
        _material_operation_table_audit=nominal.bands._material_operation_table_audit,
        _complex_matrix_from_json=nominal.bands._complex_matrix_from_json,
        _jsonable=material_topology._jsonable, write_material_topology_data=write_data)
    exec(compile(tree, str(SOURCE), 'exec'), namespace)
    return namespace['spin_basis_data'], namespace['spin_basis_topology']


spin_basis_data, spin_basis_topology = functions()
