# === Segment 0 ===
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate, _canonical_xza_mod_2, _clifford_as_phasedzx_params

def test_basic_construction_and_properties_s0_1():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.75)
    assert g.x_exponent == 0.5
    assert g.z_exponent == 0.25
    assert g.axis_phase_exponent == 0.75

def test_num_qubits_s0_2():
    g = PhasedXZGate(x_exponent=1.0, z_exponent=0.0, axis_phase_exponent=0.0)
    assert g.num_qubits() == 1

def test_unitary_identity_s0_3():
    """x=0, z=0, a=0 should give the identity matrix."""
    g = PhasedXZGate(x_exponent=0.0, z_exponent=0.0, axis_phase_exponent=0.0)
    u = cirq.unitary(g)
    np.testing.assert_allclose(u, np.eye(2), atol=1e-12)

def test_unitary_x_half_s0_4():
    """x=0.5, z=0, a=0 should give sqrt(X) = [[0.5+0.5j, 0.5-0.5j],[0.5-0.5j, 0.5+0.5j]]."""
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    u = cirq.unitary(g)
    expected = np.array([[0.5 + 0.5j, 0.5 - 0.5j], [0.5 - 0.5j, 0.5 + 0.5j]])
    np.testing.assert_allclose(u, expected, atol=1e-12)

def test_unitary_z_half_s0_5():
    """x=0, z=0.5, a=0 should give S gate = diag(1, i)."""
    g = PhasedXZGate(x_exponent=0.0, z_exponent=0.5, axis_phase_exponent=0.0)
    u = cirq.unitary(g)
    expected = np.array([[1, 0], [0, 1j]])
    np.testing.assert_allclose(u, expected, atol=1e-12)

def test_unitary_x_full_s0_6():
    """x=1, z=0, a=0 should give Pauli X."""
    g = PhasedXZGate(x_exponent=1.0, z_exponent=0.0, axis_phase_exponent=0.0)
    u = cirq.unitary(g)
    expected = np.array([[0, 1], [1, 0]])
    np.testing.assert_allclose(u, expected, atol=1e-12)

def test_unitary_z_full_s0_7():
    """x=0, z=1, a=0 should give Pauli Z."""
    g = PhasedXZGate(x_exponent=0.0, z_exponent=1.0, axis_phase_exponent=0.0)
    u = cirq.unitary(g)
    expected = np.array([[1, 0], [0, -1]])
    np.testing.assert_allclose(u, expected, atol=1e-12)

def test_unitary_is_unitary_random_s0_8():
    """For random parameters the unitary should be unitary."""
    rng = np.random.default_rng(42)
    for _ in range(5):
        x, z, a = rng.uniform(-2, 2, size=3)
        g = PhasedXZGate(x_exponent=float(x), z_exponent=float(z), axis_phase_exponent=float(a))
        u = cirq.unitary(g)
        np.testing.assert_allclose(u @ u.conj().T, np.eye(2), atol=1e-10)
        np.testing.assert_allclose(u.conj().T @ u, np.eye(2), atol=1e-10)

def test_unitary_matches_decomposition_s0_9():
    """Unitary should match the circuit Z^{-a} X^x Z^{a+z}."""
    g = PhasedXZGate(x_exponent=0.3, z_exponent=0.7, axis_phase_exponent=0.4)
    u_direct = cirq.unitary(g)
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit([cirq.Z(q) ** (-g.axis_phase_exponent), cirq.X(q) ** g.x_exponent, cirq.Z(q) ** (g.axis_phase_exponent + g.z_exponent)])
    u_circuit = cirq.unitary(circuit)
    np.testing.assert_allclose(u_direct, u_circuit, atol=1e-10)

def test_from_matrix_roundtrip_s0_10():
    """from_matrix(unitary(g)) should reproduce the same unitary."""
    g = PhasedXZGate(x_exponent=0.3, z_exponent=0.7, axis_phase_exponent=0.4)
    u = cirq.unitary(g)
    g2 = PhasedXZGate.from_matrix(u)
    u2 = cirq.unitary(g2)
    np.testing.assert_allclose(u, u2, atol=1e-10)

def test_from_matrix_identity_s0_11():
    g2 = PhasedXZGate.from_matrix(np.eye(2, dtype=complex))
    np.testing.assert_allclose(cirq.unitary(g2), np.eye(2), atol=1e-10)

def test_from_zyz_exponents_s0_12():
    g = PhasedXZGate.from_zyz_exponents(z0=0.1, y=0.5, z1=0.2)
    assert g.x_exponent == pytest.approx(0.5)
    assert g.axis_phase_exponent == pytest.approx(-0.1 + 0.5)
    assert g.z_exponent == pytest.approx(0.1 + 0.2)

def test_from_zyz_angles_s0_13():
    g = PhasedXZGate.from_zyz_angles(z0_rad=0.1 * np.pi, y_rad=0.5 * np.pi, z1_rad=0.2 * np.pi)
    assert g.x_exponent == pytest.approx(0.5)
    assert g.axis_phase_exponent == pytest.approx(-0.1 + 0.5)
    assert g.z_exponent == pytest.approx(0.3)

def test_with_z_exponent_s0_14():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.2, axis_phase_exponent=0.3)
    g2 = g.with_z_exponent(0.8)
    assert g2.x_exponent == 0.5
    assert g2.z_exponent == 0.8
    assert g2.axis_phase_exponent == 0.3

def test_pow_one_returns_self_s0_15():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.3, axis_phase_exponent=0.1)
    assert g ** 1 is g

def test_pow_minus_one_inverse_s0_16():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.3, axis_phase_exponent=0.1)
    g_inv = g ** (-1)
    u = cirq.unitary(g)
    u_inv = cirq.unitary(g_inv)
    np.testing.assert_allclose(u @ u_inv, np.eye(2), atol=1e-10)

def test_pow_other_returns_not_implemented_s0_17():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.3, axis_phase_exponent=0.1)
    assert g.__pow__(0.5) is NotImplemented

def test_value_equality_same_s0_18():
    g1 = PhasedXZGate(x_exponent=0.5, z_exponent=0.3, axis_phase_exponent=0.1)
    g2 = PhasedXZGate(x_exponent=0.5, z_exponent=0.3, axis_phase_exponent=0.1)
    assert g1 == g2

def test_value_equality_different_s0_19():
    g1 = PhasedXZGate(x_exponent=0.5, z_exponent=0.3, axis_phase_exponent=0.1)
    g2 = PhasedXZGate(x_exponent=0.6, z_exponent=0.3, axis_phase_exponent=0.1)
    assert g1 != g2

def test_is_parameterized_false_s0_20():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.3, axis_phase_exponent=0.1)
    assert not cirq.is_parameterized(g)

def test_is_parameterized_true_s0_21():
    g = PhasedXZGate(x_exponent=sympy.Symbol('t'), z_exponent=0.3, axis_phase_exponent=0.1)
    assert cirq.is_parameterized(g)

def test_parameter_names_s0_22():
    g = PhasedXZGate(x_exponent=sympy.Symbol('t'), z_exponent=sympy.Symbol('s'), axis_phase_exponent=0.1)
    names = cirq.parameter_names(g)
    assert names == {'t', 's'}

def test_resolve_parameters_s0_23():
    g = PhasedXZGate(x_exponent=sympy.Symbol('t'), z_exponent=0.3, axis_phase_exponent=0.1)
    resolved = cirq.resolve_parameters(g, {'t': 0.5})
    assert resolved.x_exponent == pytest.approx(0.5)
    assert resolved.z_exponent == pytest.approx(0.3)
    assert resolved.axis_phase_exponent == pytest.approx(0.1)

def test_resolve_parameters_complex_raises_s0_24():
    g = PhasedXZGate(x_exponent=sympy.Symbol('t'), z_exponent=0.3, axis_phase_exponent=0.1)
    with pytest.raises(ValueError, match='Complex exponent'):
        cirq.resolve_parameters(g, {'t': complex(1, 2)})

def test_has_unitary_false_when_parameterized_s0_25():
    g = PhasedXZGate(x_exponent=sympy.Symbol('t'), z_exponent=0.3, axis_phase_exponent=0.1)
    assert not cirq.has_unitary(g)
    assert cirq.unitary(g, default=None) is None

def test_phase_by_s0_26():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.3, axis_phase_exponent=0.1)
    g2 = cirq.phase_by(g, 0.25, 0)
    assert g2.axis_phase_exponent == pytest.approx(0.1 + 0.5)
    assert g2.x_exponent == pytest.approx(0.5)
    assert g2.z_exponent == pytest.approx(0.3)

def test_pauli_expansion_identity_s0_27():
    g = PhasedXZGate(x_exponent=0.0, z_exponent=0.0, axis_phase_exponent=0.0)
    pe = cirq.pauli_expansion(g)
    assert pe['I'] == pytest.approx(1.0)
    assert abs(pe['X']) < 1e-10
    assert abs(pe['Y']) < 1e-10
    assert abs(pe['Z']) < 1e-10

def test_pauli_expansion_sums_to_unitary_s0_28():
    """Reconstruct unitary from Pauli expansion and compare."""
    g = PhasedXZGate(x_exponent=0.3, z_exponent=0.7, axis_phase_exponent=0.4)
    pe = cirq.pauli_expansion(g)
    u_reconstructed = pe['I'] * np.eye(2) + pe['X'] * np.array([[0, 1], [1, 0]]) + pe['Y'] * np.array([[0, -1j], [1j, 0]]) + pe['Z'] * np.array([[1, 0], [0, -1]])
    np.testing.assert_allclose(u_reconstructed, cirq.unitary(g), atol=1e-10)

def test_circuit_diagram_info_s0_29():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.3, axis_phase_exponent=0.1)
    info = cirq.circuit_diagram_info(g)
    assert 'PhXZ' in info.wire_symbols[0]
    assert '0.5' in info.wire_symbols[0]

def test_str_s0_30():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.3, axis_phase_exponent=0.1)
    s = str(g)
    assert 'PhXZ' in s

def test_repr_roundtrip_s0_31():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.3, axis_phase_exponent=0.1)
    r = repr(g)
    assert 'PhasedXZGate' in r
    g2 = eval(r)
    assert g2 == g

def test_json_serialization_roundtrip_s0_32():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.3, axis_phase_exponent=0.1)
    serialized = cirq.to_json(g)
    g2 = cirq.read_json(json_text=serialized)
    assert g2 == g

def test_has_stabilizer_effect_identity_s0_33():
    g = PhasedXZGate(x_exponent=0.0, z_exponent=0.0, axis_phase_exponent=0.0)
    assert g._has_stabilizer_effect_()

def test_has_stabilizer_effect_x_s0_34():
    g = PhasedXZGate(x_exponent=1.0, z_exponent=0.0, axis_phase_exponent=0.0)
    assert g._has_stabilizer_effect_()

def test_has_stabilizer_effect_s_s0_35():
    g = PhasedXZGate(x_exponent=0.0, z_exponent=0.5, axis_phase_exponent=0.0)
    assert g._has_stabilizer_effect_()

def test_has_stabilizer_effect_h_s0_36():
    """H = PhasedXZ(x=1, z=0, a=0.5) should be a Clifford."""
    g = PhasedXZGate(x_exponent=1.0, z_exponent=0.0, axis_phase_exponent=0.5)
    assert g._has_stabilizer_effect_()

def test_has_stabilizer_effect_non_clifford_s0_37():
    """T gate (x=0, z=0.25) is not Clifford."""
    g = PhasedXZGate(x_exponent=0.0, z_exponent=0.25, axis_phase_exponent=0.0)
    assert not g._has_stabilizer_effect_()

def test_has_stabilizer_effect_parameterized_s0_38():
    g = PhasedXZGate(x_exponent=sympy.Symbol('t'), z_exponent=0.0, axis_phase_exponent=0.0)
    assert not g._has_stabilizer_effect_()

def test_canonical_clifford_identity_s0_39():
    g = PhasedXZGate(x_exponent=0.0, z_exponent=0.0, axis_phase_exponent=0.0)
    cc = g.canonical_clifford()
    assert cc is not None
    assert cc == g

def test_canonical_clifford_non_clifford_s0_40():
    g = PhasedXZGate(x_exponent=0.0, z_exponent=0.25, axis_phase_exponent=0.0)
    assert g.canonical_clifford() is None

def test_canonical_clifford_rounds_s0_41():
    """A gate with exponents very close to Clifford values should be recognized."""
    g = PhasedXZGate(x_exponent=0.0, z_exponent=0.5 + 1e-10, axis_phase_exponent=0.0)
    cc = g.canonical_clifford()
    assert cc is not None
    assert cc.z_exponent == pytest.approx(0.5, abs=1e-08)

def test_canonical_xza_mod_2_basic_s0_42():
    x, z, a = _canonical_xza_mod_2(0.5, 0.3, 0.1)
    assert x == pytest.approx(0.5)
    assert z == pytest.approx(0.3)
    assert a == pytest.approx(0.1)

def test_canonical_xza_mod_2_negative_x_s0_43():
    x, z, a = _canonical_xza_mod_2(-0.5, 0.0, 0.0)
    assert x == pytest.approx(0.5)
    assert a == pytest.approx(1.0)

def test_canonical_xza_mod_2_x_gt_1_s0_44():
    x, z, a = _canonical_xza_mod_2(1.5, 0.0, 0.0)
    assert x == pytest.approx(0.5)
    assert a == pytest.approx(1.0)

def test_canonical_xza_mod_2_x_zero_s0_45():
    x, z, a = _canonical_xza_mod_2(0.0, 0.5, 0.3)
    assert x == 0.0
    assert a == 0.0

def test_canonical_xza_mod_2_x1_z_nonzero_s0_46():
    x, z, a = _canonical_xza_mod_2(1.0, 0.4, 0.0)
    assert x == 1.0
    assert z == 0.0
    assert a == pytest.approx(0.2)

def test_clifford_params_is_frozenset_s0_47():
    params = _clifford_as_phasedzx_params()
    assert isinstance(params, frozenset)
    assert len(params) == 28
    assert (0.0, 0.0, 0.0) in params
    assert (0.5, 0.0, 0.0) in params
    assert (1.0, 0.0, 0.5) in params

def test_unitary_x_half_integer_floor_s0_48():
    """x=1.5 should hit the x%1==0.5 branch with floor(x)=1."""
    g = PhasedXZGate(x_exponent=1.5, z_exponent=0.0, axis_phase_exponent=0.0)
    u = cirq.unitary(g)
    ucx = 0.5 - 0.5j
    usx = 0.5 + 0.5j
    expected = np.array([[ucx, usx], [usx, ucx]])
    np.testing.assert_allclose(u, expected, atol=1e-12)

def test_unitary_x_half_floor_even_s0_49():
    """x=0.5 should hit the x%1==0.5 branch with floor(x)=0."""
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    u = cirq.unitary(g)
    ucx = 0.5 + 0.5j
    usx = 0.5 - 0.5j
    expected = np.array([[ucx, usx], [usx, ucx]])
    np.testing.assert_allclose(u, expected, atol=1e-12)

def test_unitary_determinant_s0_50():
    """For random params, det(U) should have magnitude 1."""
    rng = np.random.default_rng(42)
    for _ in range(5):
        x, z, a = rng.uniform(-2, 2, size=3)
        g = PhasedXZGate(x_exponent=float(x), z_exponent=float(z), axis_phase_exponent=float(a))
        u = cirq.unitary(g)
        det = np.linalg.det(u)
        assert abs(abs(det) - 1.0) < 1e-10

def test_sympy_gate_no_unitary_s0_51():
    t = sympy.Symbol('t')
    g = PhasedXZGate(x_exponent=t, z_exponent=0.0, axis_phase_exponent=0.0)
    assert cirq.unitary(g, default=None) is None

def test_sympy_gate_resolve_all_s0_52():
    t, s, a_sym = sympy.symbols('t s a')
    g = PhasedXZGate(x_exponent=t, z_exponent=s, axis_phase_exponent=a_sym)
    resolved = cirq.resolve_parameters(g, {t: 0.5, s: 0.3, a_sym: 0.1})
    assert resolved.x_exponent == pytest.approx(0.5)
    assert resolved.z_exponent == pytest.approx(0.3)
    assert resolved.axis_phase_exponent == pytest.approx(0.1)
    assert not cirq.is_parameterized(resolved)

def test_json_dict_keys_s0_53():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.3, axis_phase_exponent=0.1)
    d = g._json_dict_()
    assert 'axis_phase_exponent' in d
    assert 'x_exponent' in d
    assert 'z_exponent' in d
    assert d['x_exponent'] == 0.5
    assert d['z_exponent'] == 0.3
    assert d['axis_phase_exponent'] == 0.1

def test_all_clifford_params_are_stabilizers_s0_54():
    """Every entry in _clifford_as_phasedzx_params should be a stabilizer gate."""
    for x, z, a in _clifford_as_phasedzx_params():
        g = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
        assert g._has_stabilizer_effect_(), f'Expected Clifford for ({x}, {z}, {a})'
        cc = g.canonical_clifford()
        assert cc is not None

def test_non_clifford_params_s0_55():
    """T gate and sqrt-T should not be Clifford."""
    for z in [0.25, 0.75, 0.125]:
        g = PhasedXZGate(x_exponent=0.0, z_exponent=z, axis_phase_exponent=0.0)
        assert not g._has_stabilizer_effect_(), f'Expected non-Clifford for z={z}'
        assert g.canonical_clifford() is None

# === Segment 1 ===
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate, _canonical_xza_mod_2, _clifford_as_phasedzx_params

def test_qasm_output_s1_1():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.3, axis_phase_exponent=0.1)
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit(g.on(q))
    qasm = cirq.qasm(circuit)
    assert 'u3(' in qasm or 'u(' in qasm or 'U(' in qasm

# === Segment 2 ===
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate, _canonical_xza_mod_2, _clifford_as_phasedzx_params

def test_decompose_s2_1():
    """_decompose_ should return a circuit with 3 operations."""
    g = PhasedXZGate(x_exponent=0.3, z_exponent=0.7, axis_phase_exponent=0.4)
    q = cirq.LineQubit(0)
    decomp = g._decompose_((q,))
    assert decomp is not None
    circuit = cirq.Circuit(decomp)
    ops_list = list(circuit.all_operations())
    assert len(ops_list) == 3
    assert ops_list[0].gate == cirq.Z ** (-0.4)
    assert ops_list[1].gate == cirq.X ** 0.3
    assert ops_list[2].gate == cirq.Z ** (0.4 + 0.7)

# === Segment 3 ===
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate

def test_canonical_x_equals_one_with_nonzero_z_s3_1():
    """Lines 111-112: x == 1 and z != 0 triggers a += z/2 and z = 0."""
    gate = PhasedXZGate(x_exponent=1.0, z_exponent=0.4, axis_phase_exponent=0.2)
    c = gate._canonical()
    assert c.x_exponent == pytest.approx(1.0)
    assert c.axis_phase_exponent == pytest.approx(0.4)
    assert c.z_exponent == pytest.approx(0.0)

def test_canonical_z_greater_than_one_s3_2():
    """Line 118: z > 1.0 triggers z -= 2."""
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=1.5, axis_phase_exponent=0.3)
    c = gate._canonical()
    assert c.z_exponent == pytest.approx(-0.5)

def test_canonical_axis_phase_greater_than_one_s3_3():
    """Line 124: a > 1.0 triggers a -= 2."""
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.1, axis_phase_exponent=1.5)
    c = gate._canonical()
    assert c.axis_phase_exponent == pytest.approx(-0.5)

def test_canonical_x_zero_resets_axis_phase_s3_4():
    """Line 104: x == 0 sets a = 0."""
    gate = PhasedXZGate(x_exponent=0.0, z_exponent=0.3, axis_phase_exponent=0.7)
    c = gate._canonical()
    assert c.x_exponent == pytest.approx(0.0)
    assert c.axis_phase_exponent == pytest.approx(0.0)
    assert c.z_exponent == pytest.approx(0.3)

def test_canonical_x_equals_two_becomes_zero_s3_5():
    """x=2 should mod to 0, then axis phase is reset."""
    gate = PhasedXZGate(x_exponent=2.0, z_exponent=0.5, axis_phase_exponent=0.3)
    c = gate._canonical()
    assert c.x_exponent == pytest.approx(0.0)
    assert c.axis_phase_exponent == pytest.approx(0.0)

def test_canonical_sympy_expr_skips_canonicalization_s3_6():
    """When x is a sympy expression, the numeric canonicalization branches are skipped."""
    t = sympy.Symbol('t')
    gate = PhasedXZGate(x_exponent=t, z_exponent=0.5, axis_phase_exponent=0.3)
    c = gate._canonical()
    assert c.x_exponent is t

def test_resolve_parameters_complex_z_exponent_raises_s3_7():
    """Line 254: complex (non-real) z_exponent raises ValueError."""
    z_sym = sympy.Symbol('z')
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=z_sym, axis_phase_exponent=0.3)
    resolver = cirq.ParamResolver({'z': complex(1, 2)})
    with pytest.raises(ValueError, match='Complex exponent'):
        cirq.resolve_parameters(gate, resolver)

def test_resolve_parameters_complex_x_exponent_raises_s3_8():
    """Line 259: complex (non-real) x_exponent raises ValueError."""
    x_sym = sympy.Symbol('x')
    gate = PhasedXZGate(x_exponent=x_sym, z_exponent=0.5, axis_phase_exponent=0.3)
    resolver = cirq.ParamResolver({'x': complex(3, 4)})
    with pytest.raises(ValueError, match='Complex exponent'):
        cirq.resolve_parameters(gate, resolver)

def test_resolve_parameters_complex_axis_phase_exponent_raises_s3_9():
    """Line 266: complex (non-real) axis_phase_exponent raises ValueError."""
    a_sym = sympy.Symbol('a')
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.5, axis_phase_exponent=a_sym)
    resolver = cirq.ParamResolver({'a': complex(1, 1)})
    with pytest.raises(ValueError, match='Complex exponent'):
        cirq.resolve_parameters(gate, resolver)

def test_resolve_parameters_real_but_not_float_z_exponent_s3_10():
    """Lines 251-252: z_exponent is a Real (e.g. int) but not float, gets converted."""
    z_sym = sympy.Symbol('z')
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=z_sym, axis_phase_exponent=0.3)
    resolver = cirq.ParamResolver({'z': np.float64(0.7)})
    resolved = cirq.resolve_parameters(gate, resolver)
    assert isinstance(resolved.z_exponent, float)
    assert resolved.z_exponent == pytest.approx(0.7)

def test_resolve_parameters_real_but_not_float_x_exponent_s3_11():
    """Lines 256-257: x_exponent is a Real but not float, gets converted."""
    x_sym = sympy.Symbol('x')
    gate = PhasedXZGate(x_exponent=x_sym, z_exponent=0.5, axis_phase_exponent=0.3)
    resolver = cirq.ParamResolver({'x': np.float64(0.4)})
    resolved = cirq.resolve_parameters(gate, resolver)
    assert isinstance(resolved.x_exponent, float)
    assert resolved.x_exponent == pytest.approx(0.4)

def test_resolve_parameters_real_but_not_float_axis_phase_s3_12():
    """Lines 263-264: axis_phase_exponent is a Real but not float, gets converted."""
    a_sym = sympy.Symbol('a')
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.5, axis_phase_exponent=a_sym)
    resolver = cirq.ParamResolver({'a': np.float64(0.6)})
    resolved = cirq.resolve_parameters(gate, resolver)
    assert isinstance(resolved.axis_phase_exponent, float)
    assert resolved.axis_phase_exponent == pytest.approx(0.6)

def test_resolve_parameters_all_floats_no_conversion_needed_s3_13():
    """When all resolved values are already float, no conversion branches are hit."""
    x_sym = sympy.Symbol('x')
    gate = PhasedXZGate(x_exponent=x_sym, z_exponent=0.5, axis_phase_exponent=0.3)
    resolver = cirq.ParamResolver({'x': 0.8})
    resolved = cirq.resolve_parameters(gate, resolver)
    assert resolved.x_exponent == pytest.approx(0.8)
    assert resolved.z_exponent == pytest.approx(0.5)
    assert resolved.axis_phase_exponent == pytest.approx(0.3)

def test_value_equality_values_parameterized_returns_raw_exponents_s3_14():
    """Line 144: parameterized gate returns raw exponents tuple, not PeriodicValues."""
    t = sympy.Symbol('t')
    s = sympy.Symbol('s')
    gate = PhasedXZGate(x_exponent=t, z_exponent=s, axis_phase_exponent=0.3)
    vals = gate._value_equality_values_()
    assert len(vals) == 3
    assert vals[0] is t
    assert vals[1] is s
    assert vals[2] == 0.3

def test_value_equality_values_non_parameterized_returns_periodic_s3_15():
    """Non-parameterized gate returns PeriodicValue tuples."""
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.3, axis_phase_exponent=0.1)
    vals = gate._value_equality_values_()
    assert len(vals) == 3
    for v in vals:
        assert isinstance(v, cirq.value.PeriodicValue)

def test_value_equality_values_parameterized_equality_s3_16():
    """Two parameterized gates with same symbols should be equal."""
    t = sympy.Symbol('t')
    g1 = PhasedXZGate(x_exponent=t, z_exponent=0.5, axis_phase_exponent=0.3)
    g2 = PhasedXZGate(x_exponent=t, z_exponent=0.5, axis_phase_exponent=0.3)
    assert g1 == g2

def test_value_equality_values_parameterized_inequality_s3_17():
    """Two parameterized gates with different symbols should not be equal."""
    t = sympy.Symbol('t')
    s = sympy.Symbol('s')
    g1 = PhasedXZGate(x_exponent=t, z_exponent=0.5, axis_phase_exponent=0.3)
    g2 = PhasedXZGate(x_exponent=s, z_exponent=0.5, axis_phase_exponent=0.3)
    assert g1 != g2

def test_value_equality_values_non_parameterized_canonical_equality_s3_18():
    """Non-parameterized gates that canonicalize to same values should be equal."""
    g1 = PhasedXZGate(x_exponent=0.5, z_exponent=0.3, axis_phase_exponent=0.1)
    g2 = PhasedXZGate(x_exponent=2.5, z_exponent=0.3, axis_phase_exponent=0.1)
    assert g1 == g2

# === Segment 4 ===
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate

def test_canonical_negative_x_exponent_s4_1():
    """Lines 100-101: x < 0 triggers x *= -1 and a += 1.
    After canonicalization, a is also normalized to (-1, +1]."""
    gate = PhasedXZGate(x_exponent=-0.3, z_exponent=0.2, axis_phase_exponent=0.5)
    c = gate._canonical()
    assert c.x_exponent == pytest.approx(0.3)
    assert c.axis_phase_exponent == pytest.approx(-0.5)
    assert c.z_exponent == pytest.approx(0.2)

def test_canonical_x_greater_than_one_s4_2():
    """Lines 106-107: x > 1.0 triggers x = 2 - x and a += 1.
    After canonicalization, a is also normalized to (-1, +1]."""
    gate = PhasedXZGate(x_exponent=1.5, z_exponent=0.1, axis_phase_exponent=0.3)
    c = gate._canonical()
    assert c.x_exponent == pytest.approx(0.5)
    assert c.axis_phase_exponent == pytest.approx(-0.7)
    assert c.z_exponent == pytest.approx(0.1)

def test_canonical_x_equals_one_with_nonzero_z_s4_3():
    """Lines 111-112: x == 1 and z != 0 triggers a += z/2 and z = 0."""
    gate = PhasedXZGate(x_exponent=1.0, z_exponent=0.4, axis_phase_exponent=0.2)
    c = gate._canonical()
    assert c.x_exponent == pytest.approx(1.0)
    assert c.axis_phase_exponent == pytest.approx(0.4)
    assert c.z_exponent == pytest.approx(0.0)

def test_canonical_z_greater_than_one_s4_4():
    """Line 118: z > 1.0 triggers z -= 2."""
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=1.5, axis_phase_exponent=0.3)
    c = gate._canonical()
    assert c.z_exponent == pytest.approx(-0.5)

def test_canonical_axis_phase_greater_than_one_s4_5():
    """Line 124: a > 1.0 triggers a -= 2."""
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.1, axis_phase_exponent=1.5)
    c = gate._canonical()
    assert c.axis_phase_exponent == pytest.approx(-0.5)

def test_canonical_x_zero_resets_axis_phase_s4_6():
    """Line 104: x == 0 sets a = 0."""
    gate = PhasedXZGate(x_exponent=0.0, z_exponent=0.3, axis_phase_exponent=0.7)
    c = gate._canonical()
    assert c.x_exponent == pytest.approx(0.0)
    assert c.axis_phase_exponent == pytest.approx(0.0)
    assert c.z_exponent == pytest.approx(0.3)

def test_canonical_x_equals_two_becomes_zero_s4_7():
    """x=2 should mod to 0, then axis phase is reset."""
    gate = PhasedXZGate(x_exponent=2.0, z_exponent=0.5, axis_phase_exponent=0.3)
    c = gate._canonical()
    assert c.x_exponent == pytest.approx(0.0)
    assert c.axis_phase_exponent == pytest.approx(0.0)

def test_canonical_sympy_expr_skips_canonicalization_s4_8():
    """When x is a sympy expression, the numeric canonicalization branches are skipped."""
    t = sympy.Symbol('t')
    gate = PhasedXZGate(x_exponent=t, z_exponent=0.5, axis_phase_exponent=0.3)
    c = gate._canonical()
    assert c.x_exponent is t

def test_resolve_parameters_complex_z_exponent_raises_s4_9():
    """Line 254: complex (non-real) z_exponent raises ValueError."""
    z_sym = sympy.Symbol('z')
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=z_sym, axis_phase_exponent=0.3)
    resolver = cirq.ParamResolver({'z': complex(1, 2)})
    with pytest.raises(ValueError, match='Complex exponent'):
        cirq.resolve_parameters(gate, resolver)

def test_resolve_parameters_complex_x_exponent_raises_s4_10():
    """Line 259: complex (non-real) x_exponent raises ValueError."""
    x_sym = sympy.Symbol('x')
    gate = PhasedXZGate(x_exponent=x_sym, z_exponent=0.5, axis_phase_exponent=0.3)
    resolver = cirq.ParamResolver({'x': complex(3, 4)})
    with pytest.raises(ValueError, match='Complex exponent'):
        cirq.resolve_parameters(gate, resolver)

def test_resolve_parameters_complex_axis_phase_exponent_raises_s4_11():
    """Line 266: complex (non-real) axis_phase_exponent raises ValueError."""
    a_sym = sympy.Symbol('a')
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.5, axis_phase_exponent=a_sym)
    resolver = cirq.ParamResolver({'a': complex(1, 1)})
    with pytest.raises(ValueError, match='Complex exponent'):
        cirq.resolve_parameters(gate, resolver)

def test_resolve_parameters_real_but_not_float_z_exponent_s4_12():
    """Lines 251-252: z_exponent is a Real (e.g. numpy float64) but not float, gets converted."""
    z_sym = sympy.Symbol('z')
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=z_sym, axis_phase_exponent=0.3)
    resolver = cirq.ParamResolver({'z': np.float64(0.7)})
    resolved = cirq.resolve_parameters(gate, resolver)
    assert isinstance(resolved.z_exponent, float)
    assert resolved.z_exponent == pytest.approx(0.7)

def test_resolve_parameters_real_but_not_float_x_exponent_s4_13():
    """Lines 256-257: x_exponent is a Real but not float, gets converted."""
    x_sym = sympy.Symbol('x')
    gate = PhasedXZGate(x_exponent=x_sym, z_exponent=0.5, axis_phase_exponent=0.3)
    resolver = cirq.ParamResolver({'x': np.float64(0.4)})
    resolved = cirq.resolve_parameters(gate, resolver)
    assert isinstance(resolved.x_exponent, float)
    assert resolved.x_exponent == pytest.approx(0.4)

def test_resolve_parameters_real_but_not_float_axis_phase_s4_14():
    """Lines 263-264: axis_phase_exponent is a Real but not float, gets converted."""
    a_sym = sympy.Symbol('a')
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.5, axis_phase_exponent=a_sym)
    resolver = cirq.ParamResolver({'a': np.float64(0.6)})
    resolved = cirq.resolve_parameters(gate, resolver)
    assert isinstance(resolved.axis_phase_exponent, float)
    assert resolved.axis_phase_exponent == pytest.approx(0.6)

def test_resolve_parameters_all_floats_no_conversion_needed_s4_15():
    """When all resolved values are already float, no conversion branches are hit."""
    x_sym = sympy.Symbol('x')
    gate = PhasedXZGate(x_exponent=x_sym, z_exponent=0.5, axis_phase_exponent=0.3)
    resolver = cirq.ParamResolver({'x': 0.8})
    resolved = cirq.resolve_parameters(gate, resolver)
    assert resolved.x_exponent == pytest.approx(0.8)
    assert resolved.z_exponent == pytest.approx(0.5)
    assert resolved.axis_phase_exponent == pytest.approx(0.3)

def test_value_equality_values_parameterized_returns_raw_exponents_s4_16():
    """Line 144: parameterized gate returns raw exponents tuple, not PeriodicValues."""
    t = sympy.Symbol('t')
    s = sympy.Symbol('s')
    gate = PhasedXZGate(x_exponent=t, z_exponent=s, axis_phase_exponent=0.3)
    vals = gate._value_equality_values_()
    assert len(vals) == 3
    assert vals[0] is t
    assert vals[1] is s
    assert vals[2] == 0.3

def test_value_equality_values_non_parameterized_returns_periodic_s4_17():
    """Non-parameterized gate returns PeriodicValue tuples."""
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.3, axis_phase_exponent=0.1)
    vals = gate._value_equality_values_()
    assert len(vals) == 3
    for v in vals:
        assert isinstance(v, cirq.value.PeriodicValue)

def test_value_equality_values_parameterized_equality_s4_18():
    """Two parameterized gates with same symbols should be equal."""
    t = sympy.Symbol('t')
    g1 = PhasedXZGate(x_exponent=t, z_exponent=0.5, axis_phase_exponent=0.3)
    g2 = PhasedXZGate(x_exponent=t, z_exponent=0.5, axis_phase_exponent=0.3)
    assert g1 == g2

def test_value_equality_values_parameterized_inequality_s4_19():
    """Two parameterized gates with different symbols should not be equal."""
    t = sympy.Symbol('t')
    s = sympy.Symbol('s')
    g1 = PhasedXZGate(x_exponent=t, z_exponent=0.5, axis_phase_exponent=0.3)
    g2 = PhasedXZGate(x_exponent=s, z_exponent=0.5, axis_phase_exponent=0.3)
    assert g1 != g2

def test_value_equality_values_non_parameterized_canonical_equality_s4_20():
    """Non-parameterized gates that canonicalize to same values should be equal."""
    g1 = PhasedXZGate(x_exponent=0.5, z_exponent=0.3, axis_phase_exponent=0.1)
    g2 = PhasedXZGate(x_exponent=2.5, z_exponent=0.3, axis_phase_exponent=0.1)
    assert g1 == g2

# === Segment 5 ===
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate, _canonical_xza_mod_2, _clifford_as_phasedzx_params

def test_qsc_noobs_r1_inverse_nontrivial_s5_1():
    """__pow__(-1) on a non-Clifford gate produces a genuinely different gate."""
    g = cirq.PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    g_inv = g ** (-1)
    assert g_inv.x_exponent != g.x_exponent
    assert g_inv.z_exponent != g.z_exponent
    assert g_inv.axis_phase_exponent != g.axis_phase_exponent
    u = cirq.unitary(g)
    u_inv = cirq.unitary(g_inv)
    product = u @ u_inv
    overlap = np.abs(np.trace(product)) / 2.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(g_inv.x_exponent, -0.37, rtol=1e-12)
    np.testing.assert_allclose(g_inv.z_exponent, -0.73, rtol=1e-12)
    np.testing.assert_allclose(g_inv.axis_phase_exponent, 0.73 + 0.19, rtol=1e-12)

def test_qsc_noobs_r1_pow_one_identity_s5_2():
    """__pow__(1) returns self."""
    g = cirq.PhasedXZGate(x_exponent=0.3, z_exponent=0.7, axis_phase_exponent=0.1)
    assert g ** 1 is g

def test_qsc_noobs_r1_with_z_exponent_s5_3():
    """with_z_exponent replaces z_exponent, keeps others."""
    g = cirq.PhasedXZGate(x_exponent=0.3, z_exponent=0.7, axis_phase_exponent=0.1)
    g2 = g.with_z_exponent(1.3)
    np.testing.assert_allclose(g2.x_exponent, 0.3, rtol=1e-12)
    np.testing.assert_allclose(g2.z_exponent, 1.3, rtol=1e-12)
    np.testing.assert_allclose(g2.axis_phase_exponent, 0.1, rtol=1e-12)
    assert not np.allclose(cirq.unitary(g), cirq.unitary(g2))

def test_qsc_noobs_r1_canonical_negative_x_s5_4():
    """_canonical flips sign of negative x and adjusts axis."""
    g = cirq.PhasedXZGate(x_exponent=-0.3, z_exponent=0.5, axis_phase_exponent=0.2)
    c = g._canonical()
    assert c.x_exponent > 0
    np.testing.assert_allclose(c.axis_phase_exponent % 2, (0.2 + 1) % 2, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(np.abs(np.trace(cirq.unitary(g).conj().T @ cirq.unitary(c))) / 2, 1.0, rtol=1e-10)

def test_qsc_noobs_r1_canonical_x_gt_1_s5_5():
    """_canonical folds x > 1 back: x -> 2-x, a -> a+1."""
    g = cirq.PhasedXZGate(x_exponent=1.5, z_exponent=0.3, axis_phase_exponent=0.1)
    c = g._canonical()
    np.testing.assert_allclose(c.x_exponent, 0.5, rtol=1e-10)
    np.testing.assert_allclose(np.abs(np.trace(cirq.unitary(g).conj().T @ cirq.unitary(c))) / 2, 1.0, rtol=1e-10)

def test_qsc_noobs_r1_canonical_x_equals_1_s5_6():
    """When x==1 and z!=0, canonical absorbs z into axis: a += z/2, z=0."""
    g = cirq.PhasedXZGate(x_exponent=1.0, z_exponent=0.4, axis_phase_exponent=0.2)
    c = g._canonical()
    np.testing.assert_allclose(c.x_exponent, 1.0, rtol=1e-10)
    np.testing.assert_allclose(c.z_exponent, 0.0, atol=1e-12)
    np.testing.assert_allclose(np.abs(np.trace(cirq.unitary(g).conj().T @ cirq.unitary(c))) / 2, 1.0, rtol=1e-10)

def test_qsc_noobs_r1_canonical_x_zero_resets_axis_s5_7():
    """When x==0, axis is set to 0."""
    g = cirq.PhasedXZGate(x_exponent=0.0, z_exponent=0.5, axis_phase_exponent=0.7)
    c = g._canonical()
    np.testing.assert_allclose(c.x_exponent, 0.0, atol=1e-12)
    np.testing.assert_allclose(c.axis_phase_exponent, 0.0, atol=1e-12)

def test_qsc_noobs_r1_from_matrix_roundtrip_s5_8():
    """from_matrix(unitary(g)) should produce a gate with the same unitary (up to global phase)."""
    g = cirq.PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    u = cirq.unitary(g)
    g2 = cirq.PhasedXZGate.from_matrix(u)
    u2 = cirq.unitary(g2)
    overlap = np.abs(np.trace(u.conj().T @ u2)) / 2.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-08, atol=1e-10)

def test_qsc_noobs_r1_from_matrix_identity_s5_9():
    """from_matrix(I) should give identity gate."""
    g = cirq.PhasedXZGate.from_matrix(np.eye(2, dtype=complex))
    u = cirq.unitary(g)
    np.testing.assert_allclose(u, np.eye(2), atol=1e-10)

def test_qsc_noobs_r1_from_matrix_x_gate_s5_10():
    """from_matrix(X) should produce a gate equivalent to X."""
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    g = cirq.PhasedXZGate.from_matrix(X)
    u = cirq.unitary(g)
    overlap = np.abs(np.trace(X.conj().T @ u)) / 2.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-08, atol=1e-10)

def test_qsc_noobs_r1_from_zyz_angles_roundtrip_s5_11():
    """from_zyz_angles -> unitary matches ZYZ decomposition."""
    z0, y, z1 = (0.3, 0.7, 0.2)
    g = cirq.PhasedXZGate.from_zyz_angles(z0, y, z1)
    u = cirq.unitary(g)
    g2 = cirq.PhasedXZGate.from_zyz_exponents(z0 / np.pi, y / np.pi, z1 / np.pi)
    np.testing.assert_allclose(cirq.unitary(g), cirq.unitary(g2), rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r1_from_zyz_exponents_params_s5_12():
    """Verify the parameter mapping: a=-z0+0.5, x=y, z=z0+z1."""
    z0, y, z1 = (0.3, 0.7, 0.2)
    g = cirq.PhasedXZGate.from_zyz_exponents(z0, y, z1)
    np.testing.assert_allclose(g.axis_phase_exponent, -z0 + 0.5, rtol=1e-12)
    np.testing.assert_allclose(g.x_exponent, y, rtol=1e-12)
    np.testing.assert_allclose(g.z_exponent, z0 + z1, rtol=1e-12)

def test_qsc_noobs_r1_stabilizer_effect_clifford_s5_13():
    """Clifford gates should have stabilizer effect."""
    g = cirq.PhasedXZGate(x_exponent=1.0, z_exponent=0.0, axis_phase_exponent=0.0)
    assert g._has_stabilizer_effect_() is True
    cc = g.canonical_clifford()
    assert cc is not None
    np.testing.assert_allclose(cirq.unitary(cc), cirq.unitary(cirq.X), atol=1e-10)

def test_qsc_noobs_r1_stabilizer_effect_nonclifford_s5_14():
    """Non-Clifford gate should NOT have stabilizer effect."""
    g = cirq.PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    assert g._has_stabilizer_effect_() is False
    assert g.canonical_clifford() is None

def test_qsc_noobs_r1_canonical_clifford_already_canonical_s5_15():
    """If gate is already canonical Clifford, canonical_clifford returns self."""
    g = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.5)
    cc = g.canonical_clifford()
    assert cc is g

def test_qsc_noobs_r1_canonical_clifford_noncanonical_s5_16():
    """Non-canonical Clifford params get canonicalized."""
    g = cirq.PhasedXZGate(x_exponent=1.0, z_exponent=0.0, axis_phase_exponent=0.0)
    cc = g.canonical_clifford()
    assert cc is not None
    np.testing.assert_allclose(np.abs(np.trace(cirq.unitary(g).conj().T @ cirq.unitary(cc))) / 2, 1.0, rtol=1e-10)

def test_qsc_noobs_r1_stabilizer_effect_parameterized_s5_17():
    """Parameterized gate has no stabilizer effect."""
    g = cirq.PhasedXZGate(x_exponent=sympy.Symbol('t'), z_exponent=0.0, axis_phase_exponent=0.0)
    assert g._has_stabilizer_effect_() is False

def test_qsc_noobs_r1_canonical_xza_mod2_negative_x_s5_18():
    """Negative x gets sign-flipped, axis adjusted."""
    x, z, a = _canonical_xza_mod_2(-0.3, 0.5, 0.2)
    assert x > 0
    np.testing.assert_allclose(x, 0.3, rtol=1e-10)
    np.testing.assert_allclose(a, 1.2, rtol=1e-10)

def test_qsc_noobs_r1_canonical_xza_mod2_x_gt_1_s5_19():
    """x > 1 folds to 2-x, axis adjusted."""
    x, z, a = _canonical_xza_mod_2(1.5, 0.3, 0.1)
    np.testing.assert_allclose(x, 0.5, rtol=1e-10)
    np.testing.assert_allclose(a, 1.1, rtol=1e-10)

def test_qsc_noobs_r1_canonical_xza_mod2_x_zero_s5_20():
    """x == 0 resets axis to 0."""
    x, z, a = _canonical_xza_mod_2(0.0, 0.5, 0.7)
    np.testing.assert_allclose(x, 0.0, atol=1e-12)
    np.testing.assert_allclose(a, 0.0, atol=1e-12)

def test_qsc_noobs_r1_canonical_xza_mod2_x_one_z_nonzero_s5_21():
    """x == 1, z != 0: a += z/2, z = 0."""
    x, z, a = _canonical_xza_mod_2(1.0, 0.4, 0.2)
    np.testing.assert_allclose(x, 1.0, rtol=1e-10)
    np.testing.assert_allclose(z, 0.0, atol=1e-12)
    np.testing.assert_allclose(a, 0.4, rtol=1e-10)

def test_qsc_noobs_r1_canonical_xza_mod2_z_gt_1_s5_22():
    """z > 1 gets reduced mod 2."""
    x, z, a = _canonical_xza_mod_2(0.5, 2.3, 0.1)
    np.testing.assert_allclose(z, 0.3, rtol=1e-10)

def test_qsc_noobs_r1_clifford_table_size_s5_23():
    """The Clifford table has exactly 28 entries."""
    table = _clifford_as_phasedzx_params()
    assert len(table) == 28

def test_qsc_noobs_r1_clifford_table_all_unitary_s5_24():
    """Every entry in the Clifford table produces a unitary gate."""
    table = _clifford_as_phasedzx_params()
    for x, z, a in table:
        g = cirq.PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
        u = cirq.unitary(g)
        np.testing.assert_allclose(u.conj().T @ u, np.eye(2), atol=1e-10)

def test_qsc_noobs_r1_clifford_table_all_stabilizer_s5_25():
    """Every entry in the Clifford table has stabilizer effect."""
    table = _clifford_as_phasedzx_params()
    for x, z, a in table:
        g = cirq.PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
        assert g._has_stabilizer_effect_(), f'({x},{z},{a}) should be Clifford'

def test_qsc_noobs_r1_is_parameterized_s5_26():
    """Parameterized vs non-parameterized detection."""
    g1 = cirq.PhasedXZGate(x_exponent=0.3, z_exponent=0.7, axis_phase_exponent=0.1)
    assert cirq.is_parameterized(g1) is False
    g2 = cirq.PhasedXZGate(x_exponent=sympy.Symbol('t'), z_exponent=0.7, axis_phase_exponent=0.1)
    assert cirq.is_parameterized(g2) is True
    g3 = cirq.PhasedXZGate(x_exponent=0.3, z_exponent=sympy.Symbol('s'), axis_phase_exponent=0.1)
    assert cirq.is_parameterized(g3) is True

def test_qsc_noobs_r1_parameter_names_s5_27():
    """_parameter_names_ collects all sympy symbols."""
    t, s = (sympy.Symbol('t'), sympy.Symbol('s'))
    g = cirq.PhasedXZGate(x_exponent=t, z_exponent=s, axis_phase_exponent=0.1)
    names = cirq.parameter_names(g)
    assert names == {'t', 's'}

def test_qsc_noobs_r1_resolve_parameters_s5_28():
    """_resolve_parameters_ substitutes symbols with values."""
    t = sympy.Symbol('t')
    g = cirq.PhasedXZGate(x_exponent=t, z_exponent=0.7, axis_phase_exponent=0.1)
    resolved = cirq.resolve_parameters(g, cirq.ParamResolver({'t': 0.37}))
    np.testing.assert_allclose(resolved.x_exponent, 0.37, rtol=1e-12)
    np.testing.assert_allclose(resolved.z_exponent, 0.7, rtol=1e-12)
    np.testing.assert_allclose(resolved.axis_phase_exponent, 0.1, rtol=1e-12)

def test_qsc_noobs_r1_resolve_parameters_complex_raises_s5_29():
    """Resolving to a complex exponent raises ValueError."""
    t = sympy.Symbol('t')
    g = cirq.PhasedXZGate(x_exponent=t, z_exponent=0.7, axis_phase_exponent=0.1)
    with pytest.raises(ValueError, match='Complex exponent'):
        cirq.resolve_parameters(g, cirq.ParamResolver({'t': 1 + 2j}))

def test_qsc_noobs_r1_has_unitary_parameterized_s5_30():
    """Parameterized gate has no unitary."""
    g = cirq.PhasedXZGate(x_exponent=sympy.Symbol('t'), z_exponent=0.7, axis_phase_exponent=0.1)
    assert cirq.has_unitary(g) is False
    assert cirq.unitary(g, default=None) is None

def test_qsc_noobs_r1_decompose_unitary_equivalence_s5_31():
    """Decomposed circuit unitary matches gate unitary."""
    g = cirq.PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit(g.on(q))
    u_circuit = cirq.unitary(circuit)
    u_gate = cirq.unitary(g)
    overlap = np.abs(np.trace(u_gate.conj().T @ u_circuit)) / 2.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-08, atol=1e-10)

def test_qsc_noobs_r1_decompose_structure_s5_32():
    """Decomposition yields Z^{-a}, X^x, Z^{a+z}."""
    g = cirq.PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    q = cirq.LineQubit(0)
    ops_list = list(cirq.decompose(g.on(q)))
    assert len(ops_list) == 3
    assert isinstance(ops_list[0].gate, cirq.ZPowGate)
    np.testing.assert_allclose(ops_list[0].gate.exponent, -0.19, rtol=1e-12)
    assert isinstance(ops_list[1].gate, cirq.XPowGate)
    np.testing.assert_allclose(ops_list[1].gate.exponent, 0.37, rtol=1e-12)
    assert isinstance(ops_list[2].gate, cirq.ZPowGate)
    np.testing.assert_allclose(ops_list[2].gate.exponent, 0.19 + 0.73, rtol=1e-12)

def test_qsc_noobs_r1_equality_same_params_s5_33():
    """Two gates with same params are equal."""
    g1 = cirq.PhasedXZGate(x_exponent=0.3, z_exponent=0.7, axis_phase_exponent=0.1)
    g2 = cirq.PhasedXZGate(x_exponent=0.3, z_exponent=0.7, axis_phase_exponent=0.1)
    assert g1 == g2

def test_qsc_noobs_r1_inequality_different_params_s5_34():
    """Gates with different params are not equal."""
    g1 = cirq.PhasedXZGate(x_exponent=0.3, z_exponent=0.7, axis_phase_exponent=0.1)
    g2 = cirq.PhasedXZGate(x_exponent=0.4, z_exponent=0.7, axis_phase_exponent=0.1)
    assert g1 != g2

def test_qsc_noobs_r1_repr_s5_35():
    """repr contains the class name and parameters."""
    g = cirq.PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    r = repr(g)
    assert 'PhasedXZGate' in r
    assert '0.37' in r
    assert '0.73' in r
    assert '0.19' in r

def test_qsc_noobs_r1_str_s5_36():
    """str contains PhXZ and parameter values."""
    g = cirq.PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    s = str(g)
    assert 'PhXZ' in s

def test_qsc_noobs_r1_num_qubits_s5_37():
    """PhasedXZGate is always 1 qubit."""
    g = cirq.PhasedXZGate(x_exponent=0.3, z_exponent=0.7, axis_phase_exponent=0.1)
    assert g.num_qubits() == 1
    assert g._num_qubits_() == 1

def test_qsc_noobs_r1_unitary_is_unitary_s5_38():
    """Unitary matrix is actually unitary for various params."""
    params = [(0.0, 0.0, 0.0), (0.5, 0.0, 0.0), (1.0, 0.0, 0.0), (0.37, 0.73, 0.19), (0.5, 0.5, 0.5), (1.0, 0.25, 0.0)]
    for x, z, a in params:
        g = cirq.PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
        u = cirq.unitary(g)
        np.testing.assert_allclose(u.conj().T @ u, np.eye(2), atol=1e-10, err_msg=f'Failed for ({x},{z},{a})')

def test_qsc_noobs_r1_unitary_half_x_special_case_s5_39():
    """x=0.5 triggers the special ucx/usx branch in _unitary_."""
    g = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.3, axis_phase_exponent=0.1)
    u = cirq.unitary(g)
    np.testing.assert_allclose(u.conj().T @ u, np.eye(2), atol=1e-10)
    q = cirq.LineQubit(0)
    u_dec = cirq.unitary(cirq.Circuit(cirq.decompose(g.on(q))))
    overlap = np.abs(np.trace(u.conj().T @ u_dec)) / 2.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-08, atol=1e-10)

def test_qsc_noobs_r1_unitary_x_equals_1_5_s5_40():
    """x=1.5 also triggers the special branch (x%1==0.5)."""
    g = cirq.PhasedXZGate(x_exponent=1.5, z_exponent=0.3, axis_phase_exponent=0.1)
    u = cirq.unitary(g)
    np.testing.assert_allclose(u.conj().T @ u, np.eye(2), atol=1e-10)

def test_qsc_noobs_r1_action_on_statevector_s5_41():
    """Gate action on a complex statevector matches matrix multiplication."""
    g = cirq.PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi /= np.linalg.norm(psi)
    u = cirq.unitary(g)
    psi_out = u @ psi
    np.testing.assert_allclose(np.linalg.norm(psi_out), 1.0, atol=1e-12)
    np.testing.assert_allclose(psi_out, u @ psi, atol=1e-12)

def test_qsc_noobs_r1_inverse_roundtrip_s5_42():
    """g ** -1 applied after g gives identity (up to global phase)."""
    g = cirq.PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    g_inv = g ** (-1)
    u = cirq.unitary(g)
    u_inv = cirq.unitary(g_inv)
    product = u @ u_inv
    phase = product[0, 0] / abs(product[0, 0])
    np.testing.assert_allclose(product, phase * np.eye(2), atol=1e-10)

def test_qsc_noobs_r1_dagger_equivalence_s5_43():
    """cirq.unitary(g**-1) == cirq.unitary(g).conj().T (up to global phase)."""
    g = cirq.PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    u = cirq.unitary(g)
    u_inv = cirq.unitary(g ** (-1))
    u_dag = u.conj().T
    overlap = np.abs(np.trace(u_dag.conj().T @ u_inv)) / 2.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-08, atol=1e-10)

def test_qsc_noobs_r1_value_equality_values_nonparam_s5_44():
    """Non-parameterized gate returns PeriodicValue tuple."""
    g = cirq.PhasedXZGate(x_exponent=0.3, z_exponent=0.7, axis_phase_exponent=0.1)
    vals = g._value_equality_values_()
    assert len(vals) == 3
    for v in vals:
        assert isinstance(v, cirq.value.PeriodicValue)

def test_qsc_noobs_r1_value_equality_values_param_s5_45():
    """Parameterized gate returns raw exponent tuple."""
    t = sympy.Symbol('t')
    g = cirq.PhasedXZGate(x_exponent=t, z_exponent=0.7, axis_phase_exponent=0.1)
    vals = g._value_equality_values_()
    assert len(vals) == 3
    assert vals[0] == t

def test_qsc_noobs_r1_qasm_output_s5_46():
    """QASM output is a non-empty string containing 'u' gate."""
    g = cirq.PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit(g.on(q))
    qasm = cirq.qasm(circuit)
    assert isinstance(qasm, str)
    assert len(qasm) > 0

def test_qsc_noobs_r1_circuit_diagram_info_s5_47():
    """Circuit diagram info contains PhXZ label."""
    g = cirq.PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    info = cirq.circuit_diagram_info(g)
    assert 'PhXZ' in info.wire_symbols[0]

def test_qsc_noobs_r1_json_dict_s5_48():
    """_json_dict_ contains the three exponent keys."""
    g = cirq.PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    d = g._json_dict_()
    assert 'axis_phase_exponent' in d
    assert 'x_exponent' in d
    assert 'z_exponent' in d
    np.testing.assert_allclose(d['x_exponent'], 0.37, rtol=1e-12)
    np.testing.assert_allclose(d['z_exponent'], 0.73, rtol=1e-12)
    np.testing.assert_allclose(d['axis_phase_exponent'], 0.19, rtol=1e-12)

def test_qsc_noobs_r1_pauli_expansion_parameterized_s5_49():
    """Parameterized gate returns NotImplemented for pauli_expansion."""
    g = cirq.PhasedXZGate(x_exponent=sympy.Symbol('t'), z_exponent=0.7, axis_phase_exponent=0.1)
    result = g._pauli_expansion_()
    assert result is NotImplemented

def test_qsc_noobs_r1_resolve_complex_z_raises_s5_50():
    """Complex z_exponent raises ValueError."""
    s = sympy.Symbol('s')
    g = cirq.PhasedXZGate(x_exponent=0.3, z_exponent=s, axis_phase_exponent=0.1)
    with pytest.raises(ValueError, match='Complex exponent'):
        cirq.resolve_parameters(g, cirq.ParamResolver({'s': 1 + 1j}))

def test_qsc_noobs_r1_resolve_complex_axis_raises_s5_51():
    """Complex axis_phase_exponent raises ValueError."""
    a = sympy.Symbol('a')
    g = cirq.PhasedXZGate(x_exponent=0.3, z_exponent=0.7, axis_phase_exponent=a)
    with pytest.raises(ValueError, match='Complex exponent'):
        cirq.resolve_parameters(g, cirq.ParamResolver({'a': 2 + 3j}))

def test_qsc_noobs_r1_canonical_idempotent_s5_52():
    """Applying _canonical twice gives the same result as once."""
    g = cirq.PhasedXZGate(x_exponent=-0.3, z_exponent=1.5, axis_phase_exponent=1.8)
    c1 = g._canonical()
    c2 = c1._canonical()
    np.testing.assert_allclose(c1.x_exponent, c2.x_exponent, rtol=1e-10)
    np.testing.assert_allclose(c1.z_exponent, c2.z_exponent, rtol=1e-10)
    np.testing.assert_allclose(c1.axis_phase_exponent, c2.axis_phase_exponent, rtol=1e-10)

def test_qsc_noobs_r1_unitary_determinant_s5_53():
    """det(U) should have magnitude 1 for all unitary gates."""
    params = [(0.37, 0.73, 0.19), (0.5, 0.5, 0.5), (1.0, 0.25, 0.0), (0.0, 0.5, 0.0)]
    for x, z, a in params:
        g = cirq.PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
        u = cirq.unitary(g)
        det = np.linalg.det(u)
        np.testing.assert_allclose(np.abs(det), 1.0, atol=1e-10, err_msg=f'det magnitude != 1 for ({x},{z},{a})')

def test_qsc_noobs_r1_from_matrix_z_gate_s5_54():
    """from_matrix(Z) produces a gate equivalent to Z."""
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    g = cirq.PhasedXZGate.from_matrix(Z)
    u = cirq.unitary(g)
    overlap = np.abs(np.trace(Z.conj().T @ u)) / 2.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-08, atol=1e-10)

def test_qsc_noobs_r1_from_matrix_s_gate_s5_55():
    """from_matrix(S) produces a gate equivalent to S."""
    S = np.array([[1, 0], [0, 1j]], dtype=complex)
    g = cirq.PhasedXZGate.from_matrix(S)
    u = cirq.unitary(g)
    overlap = np.abs(np.trace(S.conj().T @ u)) / 2.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-08, atol=1e-10)

def test_qsc_noobs_r1_stabilizer_near_clifford_s5_56():
    """Params very close to Clifford (within 1e-8) should still be Clifford."""
    g = cirq.PhasedXZGate(x_exponent=0.5 + 1e-09, z_exponent=0.0, axis_phase_exponent=0.0)
    assert g._has_stabilizer_effect_() is True
    cc = g.canonical_clifford()
    assert cc is not None

def test_qsc_noobs_r1_stabilizer_just_outside_tol_s5_57():
    """Params just outside tolerance should NOT be Clifford."""
    g = cirq.PhasedXZGate(x_exponent=0.5 + 0.01, z_exponent=0.0, axis_phase_exponent=0.0)
    assert g._has_stabilizer_effect_() is False

# === Segment 6 ===
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate, _canonical_xza_mod_2, _clifford_as_phasedzx_params

def test_qsc_noobs_r1_pow_other_notimplemented_s6_1():
    """__pow__ with exponent != 1, -1 raises TypeError."""
    g = cirq.PhasedXZGate(x_exponent=0.3, z_exponent=0.7, axis_phase_exponent=0.1)
    with pytest.raises(TypeError):
        g ** 0.5
    with pytest.raises(TypeError):
        g ** 2

def test_qsc_noobs_r1_phase_by_changes_axis_s6_2():
    """_phase_by_ shifts axis_phase_exponent by phase_turns*2."""
    g = cirq.PhasedXZGate(x_exponent=0.3, z_exponent=0.7, axis_phase_exponent=0.1)
    g2 = cirq.phase_by(g, 0.25, 0)
    np.testing.assert_allclose(g2.axis_phase_exponent, 0.1 + 0.5, rtol=1e-12)
    np.testing.assert_allclose(g2.x_exponent, 0.3, rtol=1e-12)
    np.testing.assert_allclose(g2.z_exponent, 0.7, rtol=1e-12)
    u1 = cirq.unitary(g)
    u2 = cirq.unitary(g2)
    assert not np.allclose(u1, u2)

def test_qsc_noobs_r1_pauli_expansion_exact_s6_3():
    """Verify Pauli expansion coefficients against first-principles formula."""
    x, z, a = (0.37, 0.73, 0.19)
    g = cirq.PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    pe = cirq.pauli_expansion(g)
    x_angle = np.pi * x / 2
    z_angle = np.pi * z / 2
    axis_angle = np.pi * a
    phase = np.exp(1j * (x_angle + z_angle))
    cx = np.cos(x_angle)
    sx = np.sin(x_angle)
    expected = {'I': phase * cx * np.cos(z_angle), 'X': -1j * phase * sx * np.cos(z_angle + axis_angle), 'Y': -1j * phase * sx * np.sin(z_angle + axis_angle), 'Z': -1j * phase * cx * np.sin(z_angle)}
    for k, v in expected.items():
        np.testing.assert_allclose(pe[k], v, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r1_pauli_expansion_unitary_consistency_s6_4():
    """Pauli expansion reconstructs the unitary: U = sum(coeff * P) up to global phase."""
    g = cirq.PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    pe = cirq.pauli_expansion(g)
    u = cirq.unitary(g)
    paulis = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    u_reconstructed = sum((pe[k] * paulis[k] for k in paulis))
    overlap = np.abs(np.trace(u.conj().T @ u_reconstructed)) / 2.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-08, atol=1e-10)

# === Segment 7 ===
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate, _canonical_xza_mod_2, _clifford_as_phasedzx_params

def test_qsc_noobs_r2_resolve_numpy_int_real_s7_1():
    """numpy integer is numbers.Real but not float → triggers float() conversion."""
    t = sympy.Symbol('t')
    gate = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=t, axis_phase_exponent=0.0)
    resolver = cirq.ParamResolver({'t': np.int64(1)})
    resolved = gate._resolve_parameters_(resolver, False)
    assert type(resolved.z_exponent) is float
    np.testing.assert_allclose(resolved.z_exponent, 1.0, rtol=1e-12)

def test_qsc_noobs_r2_resolve_complex_exponent_raises_s7_2():
    """Complex (non-real) exponent should raise ValueError."""
    t = sympy.Symbol('t')
    gate = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=t, axis_phase_exponent=0.0)
    resolver = cirq.ParamResolver({'t': complex(1.0, 2.0)})
    with pytest.raises(ValueError, match='Complex exponent'):
        gate._resolve_parameters_(resolver, False)

def test_qsc_noobs_r2_resolve_complex_x_exponent_raises_s7_3():
    """Complex x_exponent should raise ValueError."""
    t = sympy.Symbol('t')
    gate = cirq.PhasedXZGate(x_exponent=t, z_exponent=0.2, axis_phase_exponent=0.1)
    resolver = cirq.ParamResolver({'t': complex(0.5, 0.3)})
    with pytest.raises(ValueError, match='Complex exponent'):
        gate._resolve_parameters_(resolver, False)

def test_qsc_noobs_r2_resolve_complex_axis_phase_raises_s7_4():
    """Complex axis_phase_exponent should raise ValueError."""
    t = sympy.Symbol('t')
    gate = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.3, axis_phase_exponent=t)
    resolver = cirq.ParamResolver({'t': complex(0.0, 1.0)})
    with pytest.raises(ValueError, match='Complex exponent'):
        gate._resolve_parameters_(resolver, False)

def test_qsc_noobs_r2_pow_one_returns_self_s7_5():
    """gate ** 1 returns the same gate object."""
    gate = cirq.PhasedXZGate(x_exponent=0.3, z_exponent=0.7, axis_phase_exponent=0.2)
    assert gate ** 1 is gate

def test_qsc_noobs_r2_pow_other_returns_not_implemented_s7_6():
    """gate ** 0.5 returns NotImplemented."""
    gate = cirq.PhasedXZGate(x_exponent=0.3, z_exponent=0.7, axis_phase_exponent=0.2)
    assert gate.__pow__(0.5) is NotImplemented

def test_qsc_noobs_r2_phase_by_shifts_axis_s7_7():
    """_phase_by_ adds phase_turns*2 to axis_phase_exponent."""
    gate = cirq.PhasedXZGate(x_exponent=0.3, z_exponent=0.7, axis_phase_exponent=0.2)
    shifted = gate._phase_by_(0.25, 0)
    np.testing.assert_allclose(shifted.axis_phase_exponent, 0.2 + 0.5, rtol=1e-12)
    np.testing.assert_allclose(shifted.x_exponent, 0.3, rtol=1e-12)
    np.testing.assert_allclose(shifted.z_exponent, 0.7, rtol=1e-12)

def test_qsc_noobs_r2_with_z_exponent_s7_8():
    """with_z_exponent replaces z_exponent, keeps others."""
    gate = cirq.PhasedXZGate(x_exponent=0.3, z_exponent=0.7, axis_phase_exponent=0.2)
    new_gate = gate.with_z_exponent(1.5)
    np.testing.assert_allclose(new_gate.z_exponent, 1.5, rtol=1e-12)
    np.testing.assert_allclose(new_gate.x_exponent, 0.3, rtol=1e-12)
    np.testing.assert_allclose(new_gate.axis_phase_exponent, 0.2, rtol=1e-12)

def test_qsc_noobs_r2_canonical_x_equals_zero_forces_axis_zero_s7_9():
    """When x_exponent is 0 (mod 2), axis_phase_exponent is forced to 0."""
    gate = cirq.PhasedXZGate(x_exponent=0.0, z_exponent=0.5, axis_phase_exponent=0.7)
    c = gate._canonical()
    np.testing.assert_allclose(c.axis_phase_exponent, 0.0, rtol=1e-12)

def test_qsc_noobs_r2_has_stabilizer_effect_clifford_s7_10():
    """Known Clifford gates have stabilizer effect."""
    assert cirq.PhasedXZGate(x_exponent=1.0, z_exponent=0.0, axis_phase_exponent=0.0)._has_stabilizer_effect_()
    assert cirq.PhasedXZGate(x_exponent=0.0, z_exponent=1.0, axis_phase_exponent=0.0)._has_stabilizer_effect_()
    assert cirq.PhasedXZGate(x_exponent=0.0, z_exponent=0.5, axis_phase_exponent=0.0)._has_stabilizer_effect_()
    assert cirq.PhasedXZGate(x_exponent=1.0, z_exponent=0.0, axis_phase_exponent=0.5)._has_stabilizer_effect_()

def test_qsc_noobs_r2_no_stabilizer_effect_non_clifford_s7_11():
    """Non-Clifford gates do not have stabilizer effect."""
    assert not cirq.PhasedXZGate(x_exponent=0.0, z_exponent=0.25, axis_phase_exponent=0.0)._has_stabilizer_effect_()
    assert not cirq.PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)._has_stabilizer_effect_()

def test_qsc_noobs_r2_canonical_clifford_returns_self_or_none_s7_12():
    """canonical_clifford returns the gate itself if already canonical Clifford, else None."""
    gate = cirq.PhasedXZGate(x_exponent=1.0, z_exponent=0.0, axis_phase_exponent=0.0)
    cc = gate.canonical_clifford()
    assert cc is not None
    np.testing.assert_allclose(cc.x_exponent, 1.0, rtol=1e-12)
    gate2 = cirq.PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    assert gate2.canonical_clifford() is None

def test_qsc_noobs_r2_parameterized_has_no_unitary_s7_13():
    """Parameterized gate has no unitary."""
    t = sympy.Symbol('t')
    gate = cirq.PhasedXZGate(x_exponent=t, z_exponent=0.5, axis_phase_exponent=0.0)
    assert gate._is_parameterized_()
    assert not gate._has_unitary_()
    assert gate._unitary_() is None

def test_qsc_noobs_r2_parameter_names_s7_14():
    """_parameter_names_ collects all symbol names."""
    t1, t2 = (sympy.Symbol('alpha'), sympy.Symbol('beta'))
    gate = cirq.PhasedXZGate(x_exponent=t1, z_exponent=t2, axis_phase_exponent=0.0)
    names = gate._parameter_names_()
    assert 'alpha' in names
    assert 'beta' in names
    assert len(names) == 2

def test_qsc_noobs_r2_repr_roundtrip_s7_15():
    """repr → eval round-trips correctly."""
    gate = cirq.PhasedXZGate(x_exponent=0.3, z_exponent=0.7, axis_phase_exponent=0.2)
    r = repr(gate)
    gate2 = eval(r)
    assert gate == gate2

def test_qsc_noobs_r2_num_qubits_s7_16():
    """_num_qubits_ returns 1."""
    gate = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.5, axis_phase_exponent=0.5)
    assert gate._num_qubits_() == 1
    assert cirq.num_qubits(gate) == 1

def test_qsc_noobs_r2_pauli_expansion_parameterized_returns_not_implemented_s7_17():
    """Parameterized gate returns NotImplemented for Pauli expansion."""
    t = sympy.Symbol('t')
    gate = cirq.PhasedXZGate(x_exponent=t, z_exponent=0.5, axis_phase_exponent=0.0)
    result = gate._pauli_expansion_()
    assert result is NotImplemented

def test_qsc_noobs_r2_circuit_diagram_info_s7_18():
    """Circuit diagram info contains expected format."""
    gate = cirq.PhasedXZGate(x_exponent=0.3, z_exponent=0.7, axis_phase_exponent=0.2)
    info = cirq.circuit_diagram_info(gate)
    wire_sym = info.wire_symbols[0]
    assert 'PhXZ' in wire_sym
    assert '0.3' in wire_sym or '0.30' in wire_sym

def test_qsc_noobs_r2_str_method_s7_19():
    """__str__ returns the wire symbol."""
    gate = cirq.PhasedXZGate(x_exponent=0.3, z_exponent=0.7, axis_phase_exponent=0.2)
    s = str(gate)
    assert 'PhXZ' in s

def test_qsc_noobs_r2_has_stabilizer_effect_parameterized_s7_20():
    """Parameterized gate does not have stabilizer effect."""
    t = sympy.Symbol('t')
    gate = cirq.PhasedXZGate(x_exponent=t, z_exponent=0.5, axis_phase_exponent=0.0)
    assert not gate._has_stabilizer_effect_()

def test_qsc_noobs_r2_resolve_with_recursive_flag_s7_21():
    """_resolve_parameters_ works with recursive=True."""
    t = sympy.Symbol('t')
    gate = cirq.PhasedXZGate(x_exponent=t, z_exponent=0.5, axis_phase_exponent=0.0)
    resolver = cirq.ParamResolver({'t': 0.4})
    resolved = gate._resolve_parameters_(resolver, True)
    np.testing.assert_allclose(resolved.x_exponent, 0.4, rtol=1e-12)
    assert not resolved._is_parameterized_()

def test_qsc_noobs_r2_value_equality_parameterized_s7_22():
    """Parameterized gates compare by raw exponent values."""
    t = sympy.Symbol('t')
    gate1 = cirq.PhasedXZGate(x_exponent=t, z_exponent=0.5, axis_phase_exponent=0.0)
    gate2 = cirq.PhasedXZGate(x_exponent=t, z_exponent=0.5, axis_phase_exponent=0.0)
    assert gate1 == gate2
    gate3 = cirq.PhasedXZGate(x_exponent=t, z_exponent=0.6, axis_phase_exponent=0.0)
    assert gate1 != gate3

def test_qsc_noobs_r2_from_zyz_exponents_formula_s7_23():
    """from_zyz_exponents produces correct axis_phase, x, z."""
    z0, y, z1 = (0.3, 0.7, 0.2)
    gate = cirq.PhasedXZGate.from_zyz_exponents(z0, y, z1)
    np.testing.assert_allclose(gate.axis_phase_exponent, -z0 + 0.5, rtol=1e-12)
    np.testing.assert_allclose(gate.x_exponent, y, rtol=1e-12)
    np.testing.assert_allclose(gate.z_exponent, z0 + z1, rtol=1e-12)

def test_qsc_noobs_r2_qasm_output_s7_24():
    """QASM output is generated without error."""
    gate = cirq.PhasedXZGate(x_exponent=0.3, z_exponent=0.7, axis_phase_exponent=0.2)
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit(gate.on(q))
    qasm = cirq.qasm(circuit)
    assert 'ugate' in qasm.lower() or 'u(' in qasm.lower() or 'phasedxz' in qasm.lower() or (len(qasm) > 0)

# === Segment 8 ===
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate, _canonical_xza_mod_2, _clifford_as_phasedzx_params

def test_qsc_noobs_r2_resolve_numpy_real_z_exponent_s8_1():
    """z_exponent resolved from np.float64 yields correct numeric value."""
    t = sympy.Symbol('t')
    gate = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=t, axis_phase_exponent=0.0)
    resolver = cirq.ParamResolver({'t': np.float64(0.3)})
    resolved = gate._resolve_parameters_(resolver, False)
    assert isinstance(resolved.z_exponent, (float, np.floating))
    np.testing.assert_allclose(resolved.z_exponent, 0.3, rtol=1e-12)
    expected = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.3, axis_phase_exponent=0.0)
    np.testing.assert_allclose(cirq.unitary(resolved), cirq.unitary(expected), rtol=1e-12)

def test_qsc_noobs_r2_resolve_numpy_real_x_exponent_s8_2():
    """x_exponent resolved from np.float64 yields correct numeric value."""
    t = sympy.Symbol('t')
    gate = cirq.PhasedXZGate(x_exponent=t, z_exponent=0.2, axis_phase_exponent=0.1)
    resolver = cirq.ParamResolver({'t': np.float64(0.7)})
    resolved = gate._resolve_parameters_(resolver, False)
    assert isinstance(resolved.x_exponent, (float, np.floating))
    np.testing.assert_allclose(resolved.x_exponent, 0.7, rtol=1e-12)
    expected = cirq.PhasedXZGate(x_exponent=0.7, z_exponent=0.2, axis_phase_exponent=0.1)
    np.testing.assert_allclose(cirq.unitary(resolved), cirq.unitary(expected), rtol=1e-12)

def test_qsc_noobs_r2_resolve_numpy_real_axis_phase_exponent_s8_3():
    """axis_phase_exponent resolved from np.float64 yields correct numeric value."""
    t = sympy.Symbol('t')
    gate = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.3, axis_phase_exponent=t)
    resolver = cirq.ParamResolver({'t': np.float64(0.15)})
    resolved = gate._resolve_parameters_(resolver, False)
    assert isinstance(resolved.axis_phase_exponent, (float, np.floating))
    np.testing.assert_allclose(resolved.axis_phase_exponent, 0.15, rtol=1e-12)
    expected = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.3, axis_phase_exponent=0.15)
    np.testing.assert_allclose(cirq.unitary(resolved), cirq.unitary(expected), rtol=1e-12)

def test_qsc_noobs_r2_resolve_all_three_numpy_real_s8_4():
    """All three exponents resolved from numpy float64 simultaneously."""
    t1, t2, t3 = (sympy.Symbol('t1'), sympy.Symbol('t2'), sympy.Symbol('t3'))
    gate = cirq.PhasedXZGate(x_exponent=t1, z_exponent=t2, axis_phase_exponent=t3)
    resolver = cirq.ParamResolver({'t1': np.float64(0.37), 't2': np.float64(0.73), 't3': np.float64(0.19)})
    resolved = gate._resolve_parameters_(resolver, False)
    for attr in ('x_exponent', 'z_exponent', 'axis_phase_exponent'):
        val = getattr(resolved, attr)
        assert isinstance(val, (float, np.floating)), f'{attr} should be float or np.floating, got {type(val)}'
    np.testing.assert_allclose(resolved.x_exponent, 0.37, rtol=1e-12)
    np.testing.assert_allclose(resolved.z_exponent, 0.73, rtol=1e-12)
    np.testing.assert_allclose(resolved.axis_phase_exponent, 0.19, rtol=1e-12)
    expected = cirq.PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    np.testing.assert_allclose(cirq.unitary(resolved), cirq.unitary(expected), rtol=1e-12)

def test_qsc_noobs_r2_unitary_matches_decomposition_s8_5():
    """Unitary from gate matches circuit decomposition Z^{-a} X^x Z^{a+z}."""
    q = cirq.LineQubit(0)
    for x_exp, z_exp, a_exp in [(0.3, 0.7, 0.2), (0.5, 0.0, 0.5), (1.0, 0.0, 0.25), (0.17, 0.73, 0.37)]:
        gate = cirq.PhasedXZGate(x_exponent=x_exp, z_exponent=z_exp, axis_phase_exponent=a_exp)
        u_direct = cirq.unitary(gate)
        circ = cirq.Circuit(cirq.Z(q) ** (-a_exp), cirq.X(q) ** x_exp, cirq.Z(q) ** (a_exp + z_exp))
        u_circuit = cirq.unitary(circ)
        np.testing.assert_allclose(u_direct, u_circuit, rtol=1e-10, atol=1e-12, err_msg=f'Mismatch for x={x_exp}, z={z_exp}, a={a_exp}')

def test_qsc_noobs_r2_unitary_is_unitary_s8_6():
    """Verify U†U = I for several parameterized gates."""
    for x_exp, z_exp, a_exp in [(0.3, 0.7, 0.2), (0.5, 0.5, 0.5), (0.17, 0.73, 0.37), (1.0, 0.0, 0.0)]:
        gate = cirq.PhasedXZGate(x_exponent=x_exp, z_exponent=z_exp, axis_phase_exponent=a_exp)
        u = cirq.unitary(gate)
        product = u.conj().T @ u
        np.testing.assert_allclose(product, np.eye(2), rtol=1e-12, atol=1e-14)
