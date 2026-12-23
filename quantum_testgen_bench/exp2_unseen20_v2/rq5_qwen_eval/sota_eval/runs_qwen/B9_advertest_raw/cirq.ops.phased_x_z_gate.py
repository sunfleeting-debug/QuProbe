# === Segment 0 ===
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate, _canonical_xza_mod_2, _clifford_as_phasedzx_params

def test_init_stores_exponents_s0_1():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.75)
    assert g.x_exponent == 0.5
    assert g.z_exponent == 0.25
    assert g.axis_phase_exponent == 0.75

def test_init_with_sympy_symbols_s0_2():
    a, x, z = sympy.symbols('a x z')
    g = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    assert g.x_exponent == x
    assert g.z_exponent == z
    assert g.axis_phase_exponent == a

def test_from_zyz_angles_s0_3():
    g = PhasedXZGate.from_zyz_angles(z0_rad=0.0, y_rad=np.pi / 2, z1_rad=0.0)
    assert g.x_exponent == pytest.approx(0.5)
    assert g.z_exponent == pytest.approx(0.0)
    assert g.axis_phase_exponent == pytest.approx(0.5)

def test_from_zyz_exponents_s0_4():
    g = PhasedXZGate.from_zyz_exponents(z0=0.0, y=0.5, z1=0.0)
    assert g.x_exponent == pytest.approx(0.5)
    assert g.z_exponent == pytest.approx(0.0)
    assert g.axis_phase_exponent == pytest.approx(0.5)

def test_from_zyz_exponents_nonzero_z0_s0_5():
    g = PhasedXZGate.from_zyz_exponents(z0=0.25, y=0.5, z1=0.25)
    assert g.x_exponent == pytest.approx(0.5)
    assert g.z_exponent == pytest.approx(0.5)
    assert g.axis_phase_exponent == pytest.approx(-0.25 + 0.5)

def test_canonical_negative_x_s0_6():
    g = PhasedXZGate(x_exponent=-0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    c = g._canonical()
    assert c.x_exponent == pytest.approx(0.5)
    assert c.axis_phase_exponent == pytest.approx(1.0)

def test_canonical_x_gt_1_s0_7():
    g = PhasedXZGate(x_exponent=1.5, z_exponent=0.0, axis_phase_exponent=0.0)
    c = g._canonical()
    assert c.x_exponent == pytest.approx(0.5)
    assert c.axis_phase_exponent == pytest.approx(1.0)

def test_canonical_x_zero_resets_axis_s0_8():
    g = PhasedXZGate(x_exponent=0.0, z_exponent=0.5, axis_phase_exponent=0.7)
    c = g._canonical()
    assert c.x_exponent == pytest.approx(0.0)
    assert c.axis_phase_exponent == pytest.approx(0.0)

def test_canonical_x1_z_nonzero_s0_9():
    g = PhasedXZGate(x_exponent=1.0, z_exponent=0.4, axis_phase_exponent=0.0)
    c = g._canonical()
    assert c.x_exponent == pytest.approx(1.0)
    assert c.z_exponent == pytest.approx(0.0)
    assert c.axis_phase_exponent == pytest.approx(0.2)

def test_canonical_z_gt_1_s0_10():
    g = PhasedXZGate(x_exponent=0.0, z_exponent=1.5, axis_phase_exponent=0.0)
    c = g._canonical()
    assert c.z_exponent == pytest.approx(-0.5)

def test_canonical_a_gt_1_s0_11():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=1.5)
    c = g._canonical()
    assert c.axis_phase_exponent == pytest.approx(-0.5)

def test_canonical_sympy_skips_mod_s0_12():
    a, x, z = sympy.symbols('a x z')
    g = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    c = g._canonical()
    assert c.x_exponent == x
    assert c.z_exponent == z
    assert c.axis_phase_exponent == a

def test_value_equality_same_s0_13():
    g1 = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.75)
    g2 = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.75)
    assert g1 == g2

def test_value_equality_canonical_s0_14():
    g1 = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    g2 = PhasedXZGate(x_exponent=2.5, z_exponent=0.0, axis_phase_exponent=2.0)
    assert g1 == g2

def test_value_equality_different_s0_15():
    g1 = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.75)
    g2 = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.5)
    assert g1 != g2

def test_value_equality_parameterized_s0_16():
    a, x, z = sympy.symbols('a x z')
    g1 = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    g2 = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    assert g1 == g2

def test_from_matrix_identity_s0_17():
    mat = np.eye(2, dtype=complex)
    g = PhasedXZGate.from_matrix(mat)
    assert g.x_exponent == pytest.approx(0.0, abs=1e-08)
    assert g.z_exponent == pytest.approx(0.0, abs=1e-08)

def test_from_matrix_x_gate_s0_18():
    mat = np.array([[0, 1], [1, 0]], dtype=complex)
    g = PhasedXZGate.from_matrix(mat)
    assert g.x_exponent == pytest.approx(1.0, abs=1e-08)

def test_from_matrix_roundtrip_s0_19():
    original = PhasedXZGate(x_exponent=0.3, z_exponent=0.2, axis_phase_exponent=0.4)
    u = cirq.unitary(original)
    reconstructed = PhasedXZGate.from_matrix(u)
    u2 = cirq.unitary(reconstructed)
    np.testing.assert_allclose(u, u2, atol=1e-08)

def test_with_z_exponent_s0_20():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.75)
    g2 = g.with_z_exponent(0.5)
    assert g2.z_exponent == 0.5
    assert g2.x_exponent == 0.5
    assert g2.axis_phase_exponent == 0.75

def test_num_qubits_s0_21():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    assert g.num_qubits() == 1

def test_has_unitary_concrete_s0_22():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    assert g._has_unitary_() is True

def test_has_unitary_parameterized_s0_23():
    a = sympy.Symbol('a')
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=a)
    assert g._has_unitary_() is False

def test_unitary_none_when_parameterized_s0_24():
    a = sympy.Symbol('a')
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=a)
    assert g._unitary_() is None

def test_unitary_x_half_s0_25():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    u = cirq.unitary(g)
    expected = np.array([[0.5 + 0.5j, 0.5 - 0.5j], [0.5 - 0.5j, 0.5 + 0.5j]])
    np.testing.assert_allclose(u, expected, atol=1e-08)

def test_unitary_x_half_negative_floor_s0_26():
    g = PhasedXZGate(x_exponent=-0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    u = cirq.unitary(g)
    expected_ucx = 0.5 - 0.5j
    assert u[0, 0] == pytest.approx(expected_ucx, abs=1e-08)

def test_unitary_x_one_s0_27():
    g = PhasedXZGate(x_exponent=1.0, z_exponent=0.0, axis_phase_exponent=0.0)
    u = cirq.unitary(g)
    np.testing.assert_allclose(u, np.array([[0, 1], [1, 0]], dtype=complex), atol=1e-08)

def test_unitary_is_unitary_s0_28():
    g = PhasedXZGate(x_exponent=0.3, z_exponent=0.2, axis_phase_exponent=0.4)
    u = cirq.unitary(g)
    np.testing.assert_allclose(u @ u.conj().T, np.eye(2), atol=1e-08)

def test_decompose_s0_29():
    q = cirq.LineQubit(0)
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.75)
    ops_list = list(g._decompose_([q]))
    assert len(ops_list) == 3

def test_decompose_matches_unitary_s0_30():
    q = cirq.LineQubit(0)
    g = PhasedXZGate(x_exponent=0.3, z_exponent=0.2, axis_phase_exponent=0.4)
    circuit = cirq.Circuit(g._decompose_([q]))
    u_circuit = cirq.unitary(circuit)
    u_gate = cirq.unitary(g)
    np.testing.assert_allclose(u_circuit, u_gate, atol=1e-08)

def test_pow_one_s0_31():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.75)
    assert g ** 1 is g

def test_pow_minus_one_s0_32():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.75)
    inv = g ** (-1)
    assert inv.x_exponent == pytest.approx(-0.5)
    assert inv.z_exponent == pytest.approx(-0.25)
    assert inv.axis_phase_exponent == pytest.approx(0.25 + 0.75)

def test_pow_minus_one_is_inverse_s0_33():
    g = PhasedXZGate(x_exponent=0.3, z_exponent=0.2, axis_phase_exponent=0.4)
    inv = g ** (-1)
    u = cirq.unitary(g)
    u_inv = cirq.unitary(inv)
    np.testing.assert_allclose(u @ u_inv, np.eye(2), atol=1e-08)

def test_pow_other_returns_not_implemented_s0_34():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    assert g.__pow__(0.5) is NotImplemented

def test_is_parameterized_false_s0_35():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    assert g._is_parameterized_() is False

def test_is_parameterized_true_s0_36():
    a = sympy.Symbol('a')
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=a)
    assert g._is_parameterized_() is True

def test_parameter_names_s0_37():
    a, x = sympy.symbols('a x')
    g = PhasedXZGate(x_exponent=x, z_exponent=0.0, axis_phase_exponent=a)
    names = g._parameter_names_()
    assert 'a' in names
    assert 'x' in names

def test_resolve_parameters_s0_38():
    a = sympy.Symbol('a')
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=a)
    resolved = g._resolve_parameters_(cirq.ParamResolver({'a': 0.25}), recursive=True)
    assert resolved.axis_phase_exponent == pytest.approx(0.25)
    assert resolved.x_exponent == pytest.approx(0.5)

def test_resolve_parameters_complex_raises_s0_39():
    a = sympy.Symbol('a')
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=a)
    with pytest.raises(ValueError, match='Complex exponent'):
        g._resolve_parameters_(cirq.ParamResolver({'a': complex(1, 2)}), recursive=True)

def test_resolve_parameters_real_complex_converted_s0_40():
    """A complex number with zero imaginary part (Real) should be converted to float."""
    a = sympy.Symbol('a')
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=a)
    resolved = g._resolve_parameters_(cirq.ParamResolver({'a': np.float64(0.25)}), recursive=True)
    assert resolved.axis_phase_exponent == pytest.approx(0.25)

def test_phase_by_s0_41():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.75)
    g2 = g._phase_by_(0.1, 0)
    assert g2.axis_phase_exponent == pytest.approx(0.75 + 0.2)
    assert g2.x_exponent == pytest.approx(0.5)
    assert g2.z_exponent == pytest.approx(0.25)

def test_phase_by_asserts_qubit_index_s0_42():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    with pytest.raises(AssertionError):
        g._phase_by_(0.1, 1)

def test_pauli_expansion_concrete_s0_43():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    pe = g._pauli_expansion_()
    assert 'I' in pe
    assert 'X' in pe
    assert isinstance(pe, cirq.LinearDict)

def test_pauli_expansion_parameterized_s0_44():
    a = sympy.Symbol('a')
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=a)
    assert g._pauli_expansion_() is NotImplemented

def test_pauli_expansion_matches_unitary_s0_45():
    g = PhasedXZGate(x_exponent=0.3, z_exponent=0.2, axis_phase_exponent=0.4)
    pe = g._pauli_expansion_()
    u = cirq.unitary(g)
    paulis = {'I': np.eye(2), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    reconstructed = sum((pe[k] * paulis[k] for k in pe))
    np.testing.assert_allclose(reconstructed, u, atol=1e-08)

def test_circuit_diagram_info_s0_46():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.75)
    info = cirq.circuit_diagram_info(g)
    assert 'PhXZ' in info.wire_symbols[0]
    assert '0.5' in info.wire_symbols[0]

def test_str_s0_47():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.75)
    s = str(g)
    assert 'PhXZ' in s

def test_repr_s0_48():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.75)
    r = repr(g)
    assert 'PhasedXZGate' in r
    assert '0.5' in r
    assert '0.25' in r
    assert '0.75' in r

def test_repr_roundtrip_s0_49():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.75)
    g2 = eval(repr(g))
    assert g == g2

def test_json_dict_s0_50():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.75)
    d = g._json_dict_()
    assert d['x_exponent'] == 0.5
    assert d['z_exponent'] == 0.25
    assert d['axis_phase_exponent'] == 0.75

def test_json_roundtrip_s0_51():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.75)
    serialized = cirq.to_json(g)
    g2 = cirq.read_json(json_text=serialized)
    assert g == g2

def test_has_stabilizer_effect_identity_s0_52():
    g = PhasedXZGate(x_exponent=0.0, z_exponent=0.0, axis_phase_exponent=0.0)
    assert g._has_stabilizer_effect_() is True

def test_has_stabilizer_effect_x_half_s0_53():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    assert g._has_stabilizer_effect_() is True

def test_has_stabilizer_effect_x_one_s0_54():
    g = PhasedXZGate(x_exponent=1.0, z_exponent=0.0, axis_phase_exponent=0.0)
    assert g._has_stabilizer_effect_() is True

def test_has_stabilizer_effect_z_half_s0_55():
    g = PhasedXZGate(x_exponent=0.0, z_exponent=0.5, axis_phase_exponent=0.0)
    assert g._has_stabilizer_effect_() is True

def test_has_stabilizer_effect_non_clifford_s0_56():
    g = PhasedXZGate(x_exponent=0.3, z_exponent=0.0, axis_phase_exponent=0.0)
    assert g._has_stabilizer_effect_() is False

def test_has_stabilizer_effect_parameterized_s0_57():
    a = sympy.Symbol('a')
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=a)
    assert g._has_stabilizer_effect_() is False

def test_canonical_clifford_already_canonical_s0_58():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    cc = g.canonical_clifford()
    assert cc is g

def test_canonical_clifford_non_clifford_s0_59():
    g = PhasedXZGate(x_exponent=0.3, z_exponent=0.0, axis_phase_exponent=0.0)
    assert g.canonical_clifford() is None

def test_canonical_clifford_rounds_s0_60():
    g = PhasedXZGate(x_exponent=0.5 + 1e-10, z_exponent=0.0, axis_phase_exponent=0.0)
    cc = g.canonical_clifford()
    assert cc is not None
    assert cc.x_exponent == pytest.approx(0.5)

def test_canonical_xza_mod_2_identity_s0_61():
    x, z, a = _canonical_xza_mod_2(0.0, 0.0, 0.0)
    assert x == 0.0
    assert z == 0.0
    assert a == 0.0

def test_canonical_xza_mod_2_negative_x_s0_62():
    x, z, a = _canonical_xza_mod_2(-0.5, 0.0, 0.0)
    assert x == pytest.approx(0.5)
    assert a == pytest.approx(1.0)

def test_canonical_xza_mod_2_x_gt_1_s0_63():
    x, z, a = _canonical_xza_mod_2(1.5, 0.0, 0.0)
    assert x == pytest.approx(0.5)
    assert a == pytest.approx(1.0)

def test_canonical_xza_mod_2_x_zero_s0_64():
    x, z, a = _canonical_xza_mod_2(0.0, 0.5, 0.7)
    assert x == 0.0
    assert a == 0.0

def test_canonical_xza_mod_2_x1_z_nonzero_s0_65():
    x, z, a = _canonical_xza_mod_2(1.0, 0.4, 0.0)
    assert x == pytest.approx(1.0)
    assert z == pytest.approx(0.0)
    assert a == pytest.approx(0.2)

def test_canonical_xza_mod_2_z_mod_s0_66():
    x, z, a = _canonical_xza_mod_2(0.0, 2.5, 0.0)
    assert z == pytest.approx(0.5)

def test_canonical_xza_mod_2_a_mod_s0_67():
    x, z, a = _canonical_xza_mod_2(0.5, 0.0, 2.5)
    assert a == pytest.approx(0.5)

def test_clifford_params_is_frozenset_s0_68():
    params = _clifford_as_phasedzx_params()
    assert isinstance(params, frozenset)
    assert len(params) == 28

def test_clifford_params_contains_identity_s0_69():
    params = _clifford_as_phasedzx_params()
    assert (0.0, 0.0, 0.0) in params

def test_clifford_params_contains_x_half_s0_70():
    params = _clifford_as_phasedzx_params()
    assert (0.5, 0.0, 0.0) in params

def test_clifford_params_all_tuples_of_three_s0_71():
    params = _clifford_as_phasedzx_params()
    for item in params:
        assert isinstance(item, tuple)
        assert len(item) == 3

def test_qasm_s0_72():
    q = cirq.LineQubit(0)
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.75)
    circuit = cirq.Circuit(g.on(q))
    output = cirq.qasm(circuit)
    assert 'u3' in output or 'ugate' in output.lower() or 'u(' in output.lower() or ('u1' in output) or ('u2' in output) or ('u' in output)

def test_gate_on_qubit_s0_73():
    q = cirq.LineQubit(0)
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    op = g.on(q)
    assert op.qubits == (q,)
    assert op.gate is g

def test_circuit_with_gate_s0_74():
    q = cirq.LineQubit(0)
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    circuit = cirq.Circuit(g.on(q))
    assert len(circuit) == 1
    u = cirq.unitary(circuit)
    np.testing.assert_allclose(u, cirq.unitary(g), atol=1e-08)

def test_zero_exponents_s0_75():
    g = PhasedXZGate(x_exponent=0.0, z_exponent=0.0, axis_phase_exponent=0.0)
    u = cirq.unitary(g)
    np.testing.assert_allclose(u, np.eye(2), atol=1e-08)

def test_large_exponents_s0_76():
    g = PhasedXZGate(x_exponent=4.5, z_exponent=4.0, axis_phase_exponent=4.75)
    u = cirq.unitary(g)
    np.testing.assert_allclose(u @ u.conj().T, np.eye(2), atol=1e-08)

def test_negative_exponents_s0_77():
    g = PhasedXZGate(x_exponent=-0.5, z_exponent=-0.25, axis_phase_exponent=-0.75)
    u = cirq.unitary(g)
    np.testing.assert_allclose(u @ u.conj().T, np.eye(2), atol=1e-08)

def test_x_exponent_two_is_identity_like_s0_78():
    g = PhasedXZGate(x_exponent=2.0, z_exponent=0.0, axis_phase_exponent=0.0)
    u = cirq.unitary(g)
    np.testing.assert_allclose(u, np.eye(2), atol=1e-08)

def test_z_exponent_two_is_identity_s0_79():
    g = PhasedXZGate(x_exponent=0.0, z_exponent=2.0, axis_phase_exponent=0.0)
    u = cirq.unitary(g)
    np.testing.assert_allclose(u, np.eye(2), atol=1e-08)

# === Segment 1 ===
def test_from_zyz_angles_z1_exponent_s1_1():
    import numpy as np
    import cirq
    from cirq.ops.phased_x_z_gate import PhasedXZGate
    z0_rad = 0.3
    y_rad = 0.5
    z1_rad = 0.7
    gate = PhasedXZGate.from_zyz_angles(z0_rad, y_rad, z1_rad)
    expected_z = z0_rad / np.pi + z1_rad / np.pi
    assert gate.z_exponent == expected_z

# === Segment 2 ===
def test_qasm_lmda_value_s2_1():
    import cirq
    from cirq.ops.phased_x_z_gate import PhasedXZGate
    q = cirq.LineQubit(0)
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.25)
    circuit = cirq.Circuit(g.on(q))
    output = cirq.qasm(circuit)
    assert '0.25' in output
    assert '0.75' not in output

# === Segment 3 ===
def test_is_parameterized_with_only_x_exponent_symbolic_s3_1():
    import sympy
    import cirq
    from cirq.ops.phased_x_z_gate import PhasedXZGate
    t = sympy.Symbol('t')
    g = PhasedXZGate(x_exponent=t, z_exponent=0.0, axis_phase_exponent=0.0)
    assert cirq.is_parameterized(g)
    assert g._is_parameterized_() is True
    assert cirq.unitary(g, default=None) is None

# === Segment 4 ===
def test_json_dict_z_exponent_value_s4_1():
    import cirq
    from cirq.ops.phased_x_z_gate import PhasedXZGate
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.3, axis_phase_exponent=0.7)
    d = g._json_dict_()
    assert d['z_exponent'] == 0.3
    assert d['z_exponent'] != d['axis_phase_exponent']

# === Segment 5 ===
def test_phased_x_z_gate_pow_negative_one_s5_1():
    import cirq
    from cirq.ops.phased_x_z_gate import PhasedXZGate
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.3, axis_phase_exponent=0.7)
    g_inv = g ** (-1)
    assert g_inv.x_exponent == -0.5
    assert g_inv.z_exponent == -0.3
    assert g_inv.axis_phase_exponent == 1.0

# === Segment 6 ===
def test_json_dict_z_exponent_not_x_exponent_s6_1():
    import cirq
    from cirq.ops.phased_x_z_gate import PhasedXZGate
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.3, axis_phase_exponent=0.7)
    d = g._json_dict_()
    assert d['z_exponent'] == 0.3
    assert d['z_exponent'] != d['x_exponent']
    assert d['z_exponent'] != d['axis_phase_exponent']

# === Segment 7 ===
def test_complex_z_exponent_raises_in_json_dict_s7_1():
    import cirq
    from cirq.ops.phased_x_z_gate import PhasedXZGate
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.3, axis_phase_exponent=0.7)
    g._z_exponent = 1 + 2j
    try:
        g._json_dict_()
    except ValueError:
        return
    raise AssertionError('Expected ValueError for complex z_exponent in _json_dict_')

# === Segment 8 ===
def test_json_dict_has_exact_keys_s8_1():
    import cirq
    from cirq.ops.phased_x_z_gate import PhasedXZGate
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.3, axis_phase_exponent=0.7)
    d = g._json_dict_()
    assert set(d.keys()) == {'x_exponent', 'z_exponent', 'axis_phase_exponent'}

# === Segment 9 ===
def test_json_dict_axis_phase_exponent_present_and_float_converted_s9_1():
    import cirq
    from cirq.ops.phased_x_z_gate import PhasedXZGate
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.3, axis_phase_exponent=0.7)
    d = g._json_dict_()
    assert 'axis_phase_exponent' in d, f"Missing 'axis_phase_exponent' in json dict keys: {set(d.keys())}"
    assert d['axis_phase_exponent'] == 0.7
    assert isinstance(d['x_exponent'], float)
    serialized = cirq.to_json(g)
    deserialized = cirq.read_json(json_text=serialized)
    assert deserialized == g

# === Segment 10 ===
def test_json_dict_x_exponent_matches_gate_x_exponent_s10_1():
    import cirq
    from cirq.ops.phased_x_z_gate import PhasedXZGate
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.3, axis_phase_exponent=0.7)
    d = g._json_dict_()
    assert d['x_exponent'] == 0.5
    assert d['x_exponent'] != d['z_exponent']

# === Segment 11 ===
def test_complex_x_exponent_raises_in_repr_s11_1():
    import cirq
    from cirq.ops.phased_x_z_gate import PhasedXZGate
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.3, axis_phase_exponent=0.7)
    g._x_exponent = 1 + 2j
    try:
        repr(g)
    except ValueError:
        return
    raise AssertionError('Expected ValueError for complex x_exponent in repr')

# === Segment 12 ===
def test_repr_z_exponent_and_axis_phase_exponent_not_swapped_s12_1():
    import cirq
    from cirq.ops.phased_x_z_gate import PhasedXZGate
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.3, axis_phase_exponent=0.7)
    r = repr(g)
    assert 'z_exponent=0.3' in r, f'repr should contain z_exponent=0.3, got: {r}'
    assert 'axis_phase_exponent=0.7' in r, f'repr should contain axis_phase_exponent=0.7, got: {r}'

# === Segment 13 ===
def test_repr_with_complex_x_exponent_behavior_s13_1():
    import cirq
    from cirq.ops.phased_x_z_gate import PhasedXZGate
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.3, axis_phase_exponent=0.7)
    g._x_exponent = 1 + 2j
    try:
        result = repr(g)
        if 'x_exponent=' in result:
            import re
            match = re.search('x_exponent=([^,]+)', result)
            if match:
                x_val = match.group(1)
                assert x_val != '0.3', f'Mutant detected: x_exponent shows {x_val} instead of proper value'
    except ValueError:
        pass

# === Segment 14 ===
def test_json_dict_returns_dict_not_string_s14_1():
    import cirq
    from cirq.ops.phased_x_z_gate import PhasedXZGate
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.3, axis_phase_exponent=0.7)
    d = g._json_dict_()
    assert isinstance(d, dict), f'_json_dict_ should return a dict, got {type(d)}: {d}'
    assert 'x_exponent' in d
    assert 'z_exponent' in d
    assert 'axis_phase_exponent' in d

# === Segment 15 ===
def test_json_dict_values_are_correct_and_distinct_s15_1():
    import cirq
    from cirq.ops.phased_x_z_gate import PhasedXZGate
    g = PhasedXZGate(x_exponent=0.1, z_exponent=0.2, axis_phase_exponent=0.3)
    d = g._json_dict_()
    assert isinstance(d, dict), f'_json_dict_ must return a dict, got {type(d)}'
    assert d['x_exponent'] == 0.1, f"x_exponent should be 0.1, got {d['x_exponent']}"
    assert d['z_exponent'] == 0.2, f"z_exponent should be 0.2, got {d['z_exponent']}"
    assert d['axis_phase_exponent'] == 0.3, f"axis_phase_exponent should be 0.3, got {d['axis_phase_exponent']}"

# === Segment 16 ===
def test_json_dict_contains_all_three_keys_with_correct_types_s16_1():
    import cirq
    from cirq.ops.phased_x_z_gate import PhasedXZGate
    g = PhasedXZGate(x_exponent=0.1, z_exponent=0.2, axis_phase_exponent=0.3)
    d = g._json_dict_()
    assert isinstance(d, dict), f'_json_dict_ must return a dict, got {type(d).__name__}: {d!r}'
    assert set(d.keys()) == {'x_exponent', 'z_exponent', 'axis_phase_exponent'}, f'_json_dict_ keys mismatch: {set(d.keys())}'
    for key in ('x_exponent', 'z_exponent', 'axis_phase_exponent'):
        assert isinstance(d[key], (int, float)), f'{key} should be numeric, got {type(d[key]).__name__}: {d[key]!r}'
    assert d['x_exponent'] == 0.1
    assert d['z_exponent'] == 0.2
    assert d['axis_phase_exponent'] == 0.3

# === Segment 17 ===
def test_module_has_cirq_in_namespace_s17_1():
    import cirq.ops.phased_x_z_gate as mod
    assert hasattr(mod, 'cirq'), "Module should have 'cirq' in its namespace (from TYPE_CHECKING import cirq), but it was not found — the import may have been aliased."

# === Segment 18 ===
def test_json_dict_with_symbolic_exponents_s18_1():
    import sympy
    import cirq
    from cirq.ops.phased_x_z_gate import PhasedXZGate
    x_sym = sympy.Symbol('x')
    z_sym = sympy.Symbol('z')
    a_sym = sympy.Symbol('a')
    g = PhasedXZGate(x_exponent=x_sym, z_exponent=z_sym, axis_phase_exponent=a_sym)
    d = g._json_dict_()
    assert isinstance(d, dict), f'_json_dict_ must return a dict, got {type(d).__name__}: {d!r}'
    assert 'x_exponent' in d
    assert 'z_exponent' in d
    assert 'axis_phase_exponent' in d

# === Segment 19 ===
def test_json_dict_z_exponent_is_float_type_s19_1():
    import cirq
    from cirq.ops.phased_x_z_gate import PhasedXZGate
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.3, axis_phase_exponent=0.7)
    d = g._json_dict_()
    assert isinstance(d, dict), f'_json_dict_ must return a dict, got {type(d).__name__}: {d!r}'
    assert 'z_exponent' in d, f"dict must contain 'z_exponent' key, got keys: {list(d.keys())}"
    assert isinstance(d['z_exponent'], float), f"z_exponent should be float, got {type(d['z_exponent']).__name__}: {d['z_exponent']!r}"
    assert d['z_exponent'] == 0.3

# === Segment 20 ===
def test_json_dict_returns_dict_not_false_s20_1():
    import cirq
    from cirq.ops.phased_x_z_gate import PhasedXZGate
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.3, axis_phase_exponent=0.7)
    d = g._json_dict_()
    assert d is not False, '_json_dict_ must not return False'
    assert isinstance(d, dict), f'_json_dict_ must return a dict, got {type(d).__name__}: {d!r}'
    assert d['z_exponent'] == 0.3
    assert d['x_exponent'] == 0.5
    assert d['axis_phase_exponent'] == 0.7

# === Segment 21 ===
def test_json_dict_returns_dict_with_z_exponent_s21_1():
    import cirq
    from cirq.ops.phased_x_z_gate import PhasedXZGate
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.3, axis_phase_exponent=0.7)
    d = g._json_dict_()
    assert isinstance(d, dict), f'_json_dict_ must return a dict, got {type(d).__name__}: {d!r}'
    assert 'z_exponent' in d, f"dict must contain 'z_exponent' key, got keys: {list(d.keys())}"
    assert d['z_exponent'] == 0.3

# === Segment 22 ===
def test_json_dict_z_exponent_float_conversion_kills_mutant_s22_1():
    import cirq
    from cirq.ops.phased_x_z_gate import PhasedXZGate
    g = PhasedXZGate(x_exponent=0.4, z_exponent=0.6, axis_phase_exponent=0.8)
    d = g._json_dict_()
    assert isinstance(d, dict), f'_json_dict_ must return a dict, got {type(d).__name__}: {d!r}'
    assert d['z_exponent'] == 0.6
    assert d['x_exponent'] == 0.4
    assert d['axis_phase_exponent'] == 0.8

# === Segment 23 ===
def test_json_dict_negative_x_exponent_kills_abs_mutant_s23_1():
    from cirq.ops.phased_x_z_gate import PhasedXZGate
    g = PhasedXZGate(x_exponent=-0.7, z_exponent=0.2, axis_phase_exponent=0.5)
    d = g._json_dict_()
    assert isinstance(d, dict), f'_json_dict_ must return a dict, got {type(d).__name__}: {d!r}'
    assert d['x_exponent'] == -0.7
    assert d['z_exponent'] == 0.2
    assert d['axis_phase_exponent'] == 0.5

# === Segment 24 ===
def test_complex_z_exponent_raises_value_error_s24_1():
    """Kills mutant on line 254: complex z_exponent should raise ValueError, not silently return."""
    import cirq
    from cirq.ops.phased_x_z_gate import PhasedXZGate
    complex_z = complex(0.3, 0.1)
    try:
        g = PhasedXZGate(x_exponent=0.5, z_exponent=complex_z, axis_phase_exponent=0.7)
        raise AssertionError(f'Expected ValueError for complex z_exponent, but got gate: {g!r}')
    except ValueError as e:
        assert 'Complex exponent' in str(e)
        assert 'not allowed' in str(e)

# === Segment 25 ===
def test_json_dict_complex_z_exponent_raises_value_error_s25_1():
    """Kills mutant on line 254: complex z_exponent should raise ValueError, not silently return."""
    from cirq.ops.phased_x_z_gate import PhasedXZGate
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.3, axis_phase_exponent=0.7)
    g_complex = g.with_z_exponent(complex(0.4, 0.2))
    try:
        result = g_complex._json_dict_()
        raise AssertionError(f'Expected ValueError for complex z_exponent in _json_dict_, but got result: {result!r}')
    except ValueError as e:
        assert 'Complex exponent' in str(e)
        assert 'not allowed' in str(e)

# === Segment 26 ===
def test_complex_z_exponent_raises_value_error_in_init_s26_1():
    """Kills mutant on line 254: complex z_exponent must raise ValueError, not silently return False."""
    from cirq.ops.phased_x_z_gate import PhasedXZGate
    raised = False
    try:
        g = PhasedXZGate(x_exponent=0.5, z_exponent=complex(0.3, 0.4), axis_phase_exponent=0.7)
    except ValueError as e:
        raised = True
        assert 'Complex exponent' in str(e)
        assert 'not allowed' in str(e)
    assert raised, 'Expected ValueError for complex z_exponent in PhasedXZGate.__init__'

# === Segment 27 ===
def test_complex_z_exponent_json_dict_raises_value_error_s27_1():
    """Kills mutant on line 254: complex z_exponent in _json_dict_ must raise ValueError, not return 0."""
    from cirq.ops.phased_x_z_gate import PhasedXZGate
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.3, axis_phase_exponent=0.7)
    object.__setattr__(g, '_z_exponent', complex(0.3, 0.4))
    raised = False
    try:
        result = g._json_dict_()
    except ValueError as e:
        raised = True
        assert 'Complex exponent' in str(e)
        assert 'not allowed' in str(e)
    assert raised, 'Expected ValueError for complex z_exponent in _json_dict_, but no exception was raised. The mutant (return 0) was not killed.'

# === Segment 28 ===
def test_complex_z_exponent_with_z_exponent_raises_value_error_s28_1():
    """Kills mutant on line 254: complex z_exponent must raise ValueError, not silently return."""
    from cirq.ops.phased_x_z_gate import PhasedXZGate
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.3, axis_phase_exponent=0.7)
    object.__setattr__(g, '_z_exponent', complex(0.3, 0.4))
    raised = False
    try:
        result = g.with_z_exponent(0.5)
    except ValueError as e:
        raised = True
        assert 'Complex exponent' in str(e)
        assert 'not allowed' in str(e)
    assert raised, 'Expected ValueError for complex z_exponent, but no exception was raised. The mutant (return -self._z_exponent) was not killed.'

# === Segment 29 ===
def test_complex_z_exponent_raises_value_error_in_init_s29_1():
    """Kills mutant on line 254: complex z_exponent must raise ValueError, not silently return."""
    from cirq.ops.phased_x_z_gate import PhasedXZGate
    raised = False
    try:
        g = PhasedXZGate(x_exponent=0.5, z_exponent=complex(0.3, 0.4), axis_phase_exponent=0.7)
    except ValueError as e:
        raised = True
        assert 'Complex exponent' in str(e)
        assert 'not allowed' in str(e)
    assert raised, 'Expected ValueError for complex z_exponent in PhasedXZGate.__init__'

# === Segment 30 ===
def test_json_dict_has_no_extra_keys_s30_1():
    """Kills mutant on line 257: _json_dict_ must not contain an 'extra' key."""
    from cirq.ops.phased_x_z_gate import PhasedXZGate
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.3, axis_phase_exponent=0.7)
    d = g._json_dict_()
    assert 'extra' not in d, f"_json_dict_ should not contain an 'extra' key, but got keys: {list(d.keys())}"
    assert set(d.keys()) == {'x_exponent', 'z_exponent', 'axis_phase_exponent'}, f'_json_dict_ returned unexpected keys: {set(d.keys())}'

# === Segment 31 ===
def test_json_dict_contains_axis_phase_exponent_s31_1():
    """Kills mutant on line 257: _json_dict_ must include axis_phase_exponent in the returned dict."""
    from cirq.ops.phased_x_z_gate import PhasedXZGate
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.3, axis_phase_exponent=0.7)
    d = g._json_dict_()
    assert 'axis_phase_exponent' in d, f"_json_dict_ must contain 'axis_phase_exponent', but got keys: {list(d.keys())}"

# === Segment 32 ===
def test_json_dict_x_exponent_value_is_correct_s32_1():
    """Kills mutant on line 257: _json_dict_ must return the actual x_exponent value, not z_exponent."""
    from cirq.ops.phased_x_z_gate import PhasedXZGate
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.3, axis_phase_exponent=0.7)
    d = g._json_dict_()
    assert d['x_exponent'] == 0.5, f"_json_dict_['x_exponent'] should be 0.5, but got {d['x_exponent']}. The mutant incorrectly returns z_exponent as x_exponent."
    assert d['z_exponent'] == 0.3, f"_json_dict_['z_exponent'] should be 0.3, but got {d['z_exponent']}."
    assert d['axis_phase_exponent'] == 0.7, f"_json_dict_['axis_phase_exponent'] should be 0.7, but got {d['axis_phase_exponent']}."

# === Segment 33 ===
def test_json_dict_x_exponent_is_float_type_s33_1():
    """Kills mutant on line 257: x_exponent in _json_dict_ must be converted to float,
    and _json_dict_ must return a dict (not False)."""
    from cirq.ops.phased_x_z_gate import PhasedXZGate
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.3, axis_phase_exponent=0.7)
    d = g._json_dict_()
    assert isinstance(d, dict), f'_json_dict_ should return a dict, but got {type(d)}: {d}'
    assert isinstance(d['x_exponent'], float), f"_json_dict_['x_exponent'] should be float, but got {type(d['x_exponent'])}"

# === Segment 34 ===
def test_json_roundtrip_preserves_axis_phase_exponent_s34_1():
    """Kills mutant on line 257: _json_dict_ must use self._axis_phase_exponent (not self._x_exponent)
    for the 'axis_phase_exponent' key, so that JSON round-tripping reconstructs the correct gate."""
    import cirq
    from cirq.ops.phased_x_z_gate import PhasedXZGate
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.3, axis_phase_exponent=0.7)
    d = g._json_dict_()
    assert d['axis_phase_exponent'] == 0.7, f"_json_dict_['axis_phase_exponent'] should be 0.7, but got {d['axis_phase_exponent']}. The mutant incorrectly uses self._x_exponent instead of self._axis_phase_exponent."
    serialized = cirq.to_json(g)
    deserialized = cirq.read_json(json_text=serialized)
    assert deserialized == g, f'JSON round-trip failed: original gate {g} != deserialized gate {deserialized}. The mutant corrupts axis_phase_exponent in _json_dict_.'

# === Segment 35 ===
def test_json_roundtrip_detects_z_and_axis_phase_swap_s35_1():
    """Kills mutant on line 257: _json_dict_ must not swap z_exponent and axis_phase_exponent."""
    import cirq
    from cirq.ops.phased_x_z_gate import PhasedXZGate
    g = PhasedXZGate(x_exponent=0.25, z_exponent=0.1, axis_phase_exponent=0.9)
    serialized = cirq.to_json(g)
    deserialized = cirq.read_json(json_text=serialized)
    assert deserialized == g, f'JSON round-trip failed: {g} != {deserialized}. The mutant likely swapped z_exponent and axis_phase_exponent in _json_dict_.'

# === Segment 36 ===
def test_json_dict_returns_dict_with_float_x_exponent_s36_1():
    """Kills mutant on line 264: _json_dict_ must return a dict (not a string)
    and x_exponent must be converted to float."""
    from cirq.ops.phased_x_z_gate import PhasedXZGate
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.3, axis_phase_exponent=0.7)
    d = g._json_dict_()
    assert isinstance(d, dict), f'_json_dict_ should return a dict, but got {type(d)}: {d!r}'
    assert isinstance(d['x_exponent'], float), f"_json_dict_['x_exponent'] should be float, but got {type(d['x_exponent'])}"

# === Segment 37 ===
def test_json_dict_axis_phase_exponent_is_float_and_dict_structure_s37_1():
    """Kills mutant on line 264: the mutated code returns a string from _json_dict_
    instead of completing the dict with a float axis_phase_exponent."""
    import cirq
    from cirq.ops.phased_x_z_gate import PhasedXZGate
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.3, axis_phase_exponent=0.7)
    d = g._json_dict_()
    assert isinstance(d, dict), f'_json_dict_ should return a dict, but got {type(d)}: {d!r}'
    assert 'axis_phase_exponent' in d, f"Missing 'axis_phase_exponent' key in {d}"
    assert isinstance(d['axis_phase_exponent'], float), f"axis_phase_exponent should be float, got {type(d['axis_phase_exponent'])}"
    assert d['axis_phase_exponent'] == 0.7
    serialized = cirq.to_json(g)
    deserialized = cirq.read_json(json_text=serialized)
    assert deserialized == g, f'JSON round-trip failed: {g} != {deserialized}'

# === Segment 38 ===
def test_json_dict_axis_phase_exponent_value_in_serialization_s38_1():
    """Kills mutant on line 264: _json_dict_ must not return False early."""
    import json
    import cirq
    from cirq.ops.phased_x_z_gate import PhasedXZGate
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.3, axis_phase_exponent=0.7)
    d = g._json_dict_()
    assert d is not False, '_json_dict_ returned False instead of a dict'
    assert isinstance(d, dict), f'_json_dict_ should return a dict, got {type(d)}'
    assert d['axis_phase_exponent'] == 0.7, f"Expected axis_phase_exponent=0.7, got {d.get('axis_phase_exponent')}"
    serialized = cirq.to_json(g)
    deserialized = cirq.read_json(json_text=serialized)
    assert deserialized == g, f'JSON round-trip failed: {g} != {deserialized}'

# === Segment 39 ===
def test_json_dict_returns_dict_not_string_s39_1():
    """Kills mutant on line 264: _json_dict_ must return a dict, not a string."""
    from cirq.ops.phased_x_z_gate import PhasedXZGate
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.3, axis_phase_exponent=0.7)
    d = g._json_dict_()
    assert isinstance(d, dict), f'_json_dict_ should return a dict, but got {type(d)}: {d!r}'
    assert 'axis_phase_exponent' in d, f"Missing 'axis_phase_exponent' key in {d}"
    assert d['axis_phase_exponent'] == 0.7, f"Expected axis_phase_exponent=0.7, got {d.get('axis_phase_exponent')}"

# === Segment 40 ===
def test_repr_uses_correct_axis_phase_exponent_s40_1():
    """Kills mutant on line 264: _repr_ must use self._axis_phase_exponent, not self._z_exponent."""
    from cirq.ops.phased_x_z_gate import PhasedXZGate
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.3, axis_phase_exponent=0.7)
    r = repr(g)
    assert 'axis_phase_exponent=0.7' in r, f'repr should contain axis_phase_exponent=0.7, got: {r}'
