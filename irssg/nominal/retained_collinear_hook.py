def spin_basis_data(source, target, axis):
    """Conjugate proper spin factors; time reversal retains its SU(2) convention."""
    original = read_irssg_data_operations(source)
    basis = col.base.saxis_basis(axis)
    spinor = SU2(basis)
    raw = bytearray(source.read_bytes())
    if raw[:4] != b'SSG ':
        raise ValueError('Expected tagged SSG operation data')
    label_len = struct.unpack_from('<i', raw, 8)[0]
    offset = 12 + label_len
    count = struct.unpack_from('<i', raw, offset)[0]
    offset += 4
    for group in range(2):
        for dtype, shape in [('<f8', (count, 3, 3)), ('<c16', (count, 2, 2))]:
            values = np.ndarray(shape, dtype=dtype, buffer=raw, offset=offset)
            if shape[-1] == 3:
                values[:] = basis.T @ values.copy() @ basis
            else:
                values[:] = spinor.conj().T @ values.copy() @ spinor
            offset += values.nbytes
        offset += count * 4
        if group == 0:
            count = struct.unpack_from('<i', raw, offset)[0]
            offset += 4
    target.write_bytes(raw)
    actual = read_irssg_data_operations(target)
    for key in ('spg', 'label', 'operation_count', 'raw_operation_count'):
        if original[key] != actual[key]:
            raise ValueError('Spin-basis change altered the operation inventory')
    for key in ('rotations', 'translations', 'time_reversal'):
        np.testing.assert_allclose(actual[key], original[key], rtol=0, atol=1e-12)
    np.testing.assert_allclose(actual['spin_o3'], basis.T @ original['spin_o3'] @ basis,
                               rtol=0, atol=1e-10)
    np.testing.assert_allclose(actual['su2'], spinor.conj().T @ original['su2'] @ spinor,
                               rtol=0, atol=1e-10)
    np.testing.assert_allclose(np.trace(actual['su2'], axis1=1, axis2=2),
                               np.trace(original['su2'], axis1=1, axis2=2), rtol=0, atol=1e-10)
    flipped = actual['spin_o3'] @ np.array([0., 0., 1.])
    if abs(flipped[:, :2]).max() > 1e-6:
        raise ValueError('Spin factors do not preserve the longitudinal axis')
    # For antiunitary operators Q*T, transform the complete Q*(-i*sigma_y)*K.
    j = np.array([[0., -1.], [1., 0.]], dtype=complex)
    anti = actual['time_reversal'] < 0
    np.testing.assert_allclose(actual['su2'][anti] @ j,
        spinor.conj().T @ (original['su2'][anti] @ j) @ spinor.conj(), rtol=0, atol=1e-10)
    return {'axis_Cartesian': axis.tolist(), 'spatial_operations_unchanged': True,
            'unitary_characters_unchanged': True, 'antiunitary_basis_change_checked': True,
            'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
            'output_sha256': hashlib.sha256(target.read_bytes()).hexdigest()}

def spin_basis_topology(source, target, original_operations, transformed_operations, axis):
    data = _load_material_topology_data(source)
    branch = data['operations']['ssg']
    before = _material_operation_table_audit(operation_kind='ssg', data_file=original_operations,
        material_operations_json=None, material_operations_payload=branch['operations'], tolerance=1e-7)
    if before['status'] != 'matched':
        raise ValueError('Original first-step operation table is already inconsistent')
    unchanged = {key: json.dumps(value, sort_keys=True) for key, value in branch.items()
                 if key not in ('operations', 'material_operations')}
    msg = json.dumps(data['operations']['msg'], sort_keys=True)
    basis = col.base.saxis_basis(axis)
    spinor = SU2(basis)
    for key in ('operations', 'material_operations'):
        for item in branch[key]['operations']:
            item['spin_o3'] = _jsonable(basis.T @ np.array(item['spin_o3'], dtype=float) @ basis)
            if 'su2' in item:
                q = _complex_matrix_from_json(item['su2'])
                item['su2'] = _jsonable(spinor.conj().T @ q @ spinor)
    for key, encoded in unchanged.items():
        assert json.dumps(branch[key], sort_keys=True) == encoded
    assert json.dumps(data['operations']['msg'], sort_keys=True) == msg
    after = _material_operation_table_audit(operation_kind='ssg', data_file=transformed_operations,
        material_operations_json=None, material_operations_payload=branch['operations'], tolerance=1e-7)
    if after['status'] != 'matched':
        raise ValueError('Spin-basis operation table does not match transformed SSG data')
    data['summary']['collinear_spin_basis'] = {'axis_Cartesian': axis.tolist(),
        'representation_tables_and_CR_BR_data_unchanged': True, 'MSG_data_unchanged': True}
    write_material_topology_data(target, data)
    return {'original_operation_audit': before['status'], 'transformed_operation_audit': after['status'],
            'classification_and_representation_tables_unchanged': True,
            'compatibility_and_EBR_data_unchanged': True, 'MSG_data_unchanged': True}
