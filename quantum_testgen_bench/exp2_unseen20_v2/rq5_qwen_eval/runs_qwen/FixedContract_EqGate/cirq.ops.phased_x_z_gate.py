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

def test_fceg_r1_canonical_xza_mod_2_function_s5_1():
    """[O4] Verify _canonical_xza_mod_2 helper function."""
    x, z, a = _canonical_xza_mod_2(-0.5, 0.3, 0.2)
    assert x == 0.5
    assert a == 1.2
    x, z, a = _canonical_xza_mod_2(1.5, 0.3, 0.2)
    assert x == 0.5
    assert a == 1.2
    x, z, a = _canonical_xza_mod_2(0.0, 0.3, 0.7)
    assert x == 0.0
    assert a == 0.0
    x, z, a = _canonical_xza_mod_2(1.0, 0.4, 0.3)
    assert x == 1.0
    assert z == 0.0
    assert a == 0.5

# === Segment 6 ===
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate, _canonical_xza_mod_2, _clifford_as_phasedzx_params

def test_fceg_r1_unitary_first_principles_s6_1():
    """[O1] Verify _unitary_ against explicit textbook formula for non-trivial params."""
    a, x, z = (0.37, 0.73, 0.41)
    gate = cirq.PhasedXZGate(axis_phase_exponent=a, x_exponent=x, z_exponent=z)
    U = cirq.unitary(gate)
    cpxh = 1j ** x
    ucx = cpxh * cpxh.real
    usx = -1j * cpxh * cpxh.imag
    U_ref = np.array([[ucx, usx * 1j ** (-2 * a)], [usx * 1j ** (2 * (z + a)), ucx * 1j ** (2 * z)]])
    np.testing.assert_allclose(U, U_ref, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(U @ U.conj().T, np.eye(2), rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(U.conj().T @ U, np.eye(2), rtol=1e-12, atol=1e-14)

def test_fceg_r1_decompose_matches_unitary_s6_2():
    """[O1] Verify _decompose_ circuit produces the same unitary as _unitary_."""
    a, x, z = (0.23, 0.67, 0.89)
    gate = cirq.PhasedXZGate(axis_phase_exponent=a, x_exponent=x, z_exponent=z)
    U_direct = cirq.unitary(gate)
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit(gate.on(q))
    U_circuit = cirq.unitary(circuit)
    np.testing.assert_allclose(U_direct, U_circuit, rtol=1e-10, atol=1e-12)

def test_fceg_r1_pauli_expansion_consistency_s6_3():
    """[O1] Verify Pauli expansion reconstructs the unitary matrix."""
    a, x, z = (0.15, 0.45, 0.75)
    gate = cirq.PhasedXZGate(axis_phase_exponent=a, x_exponent=x, z_exponent=z)
    U = cirq.unitary(gate)
    expansion = cirq.pauli_expansion(gate)
    I = np.eye(2, dtype=complex)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    paulis = {'I': I, 'X': X, 'Y': Y, 'Z': Z}
    U_reconstructed = np.zeros((2, 2), dtype=complex)
    for pauli_str, coeff in expansion.items():
        U_reconstructed += coeff * paulis[pauli_str]
    np.testing.assert_allclose(U, U_reconstructed, rtol=1e-10, atol=1e-12)

def test_fceg_r1_inverse_gate_property_s6_4():
    """[O3] Verify __pow__(-1) gives the inverse gate."""
    a, x, z = (0.3, 0.6, 0.4)
    gate = cirq.PhasedXZGate(axis_phase_exponent=a, x_exponent=x, z_exponent=z)
    U = cirq.unitary(gate)
    inv_gate = gate ** (-1)
    U_inv = cirq.unitary(inv_gate)
    np.testing.assert_allclose(U @ U_inv, np.eye(2), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(U_inv @ U, np.eye(2), rtol=1e-10, atol=1e-12)

def test_fceg_r1_from_matrix_roundtrip_s6_5():
    """[O3] Verify from_matrix -> unitary roundtrip."""
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U_orig = Q * ph
    gate = cirq.PhasedXZGate.from_matrix(U_orig)
    U_reconstructed = cirq.unitary(gate)
    overlap = np.abs(np.trace(U_orig.conj().T @ U_reconstructed))
    np.testing.assert_allclose(overlap, 2.0, rtol=1e-08, atol=1e-10)

# === Segment 7 ===
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate, _canonical_xza_mod_2, _clifford_as_phasedzx_params

def test_fceg_r2_resolve_parameters_complex_exponent_raises_s7_1():
    """[O4] Documented exception: complex exponent in _resolve_parameters_ raises ValueError."""
    t = sympy.Symbol('t')
    gate = cirq.PhasedXZGate(x_exponent=t, z_exponent=0.5, axis_phase_exponent=0.0)
    resolver = cirq.ParamResolver({'t': 1 + 2j})
    with pytest.raises(ValueError, match='Complex exponent'):
        cirq.resolve_parameters(gate, resolver)

# === Segment 8 ===
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate, _canonical_xza_mod_2, _clifford_as_phasedzx_params

def test_fceg_r2_unitary_matches_decomposition_s8_1():
    """[O4] Differential cross-check: _unitary_ vs circuit decomposition for non-trivial params."""
    gate = cirq.PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit(gate.on(q))
    u_circuit = cirq.unitary(circuit)
    u_direct = cirq.unitary(gate)
    np.testing.assert_allclose(u_direct, u_circuit, rtol=1e-12, atol=1e-14)

def test_fceg_r2_from_matrix_roundtrip_s8_2():
    """[O3] Round-trip: from_matrix(unitary(gate)) should reproduce equivalent gate."""
    gate = cirq.PhasedXZGate(x_exponent=0.3, z_exponent=0.7, axis_phase_exponent=0.2)
    u = cirq.unitary(gate)
    recovered = cirq.PhasedXZGate.from_matrix(u)
    u_recovered = cirq.unitary(recovered)
    overlap = np.trace(u.conj().T @ u_recovered) / 2.0
    np.testing.assert_allclose(abs(overlap), 1.0, rtol=1e-06, atol=1e-07)

def test_fceg_r2_pow_inverse_roundtrip_s8_3():
    """[O3] gate**(-1) applied after gate returns identity (up to global phase)."""
    gate = cirq.PhasedXZGate(x_exponent=0.35, z_exponent=0.65, axis_phase_exponent=0.15)
    inv_gate = gate ** (-1)
    u = cirq.unitary(gate)
    u_inv = cirq.unitary(inv_gate)
    product = u @ u_inv
    np.testing.assert_allclose(product, np.eye(2), rtol=1e-12, atol=1e-14)

def test_fceg_r2_has_stabilizer_effect_and_canonical_clifford_s8_4():
    """[O4] Verify _has_stabilizer_effect_ and canonical_clifford for known Clifford and non-Clifford."""
    cliff_gate = cirq.PhasedXZGate(x_exponent=1.0, z_exponent=0.0, axis_phase_exponent=0.0)
    assert cliff_gate._has_stabilizer_effect_() is True
    cc = cliff_gate.canonical_clifford()
    assert cc is not None
    u = cirq.unitary(cc)
    x_mat = np.array([[0, 1], [1, 0]])
    z_mat = np.array([[1, 0], [0, -1]])
    result = u @ x_mat @ u.conj().T
    assert abs(abs(result[0, 1]) - 1.0) < 1e-10 or abs(abs(result[1, 1]) - 1.0) < 1e-10
    non_cliff = cirq.PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    assert non_cliff._has_stabilizer_effect_() is False
    assert non_cliff.canonical_clifford() is None
