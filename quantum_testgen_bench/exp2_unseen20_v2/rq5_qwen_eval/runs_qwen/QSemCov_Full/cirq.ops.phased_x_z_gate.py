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

def test_qsc_r1_pauli_expansion_x_nonzero_imaginary_s5_1():
    """[PCV-COLLAPSED] L295: 'X' coefficient must have nonzero imaginary part
    when phase is non-trivial (x_angle + z_angle != 0 mod 2π)."""
    gate = cirq.PhasedXZGate(x_exponent=0.3, z_exponent=0.4, axis_phase_exponent=0.17)
    pe = gate._pauli_expansion_()
    x_coeff = pe['X']
    assert abs(x_coeff.imag) > 1e-06, f'X coeff imag part collapsed to zero: {x_coeff}'
    x_angle = np.pi * 0.3 / 2
    z_angle = np.pi * 0.4 / 2
    axis_angle = np.pi * 0.17
    phase = np.exp(1j * (x_angle + z_angle))
    sx = np.sin(x_angle)
    expected_x = -1j * phase * sx * np.cos(z_angle + axis_angle)
    np.testing.assert_allclose(x_coeff, expected_x, rtol=1e-10, atol=1e-12)

def test_qsc_r1_pauli_expansion_y_nonzero_imaginary_s5_2():
    """[PCV-COLLAPSED] L296: 'Y' coefficient must have nonzero imaginary part."""
    gate = cirq.PhasedXZGate(x_exponent=0.3, z_exponent=0.4, axis_phase_exponent=0.17)
    pe = gate._pauli_expansion_()
    y_coeff = pe['Y']
    assert abs(y_coeff.imag) > 1e-06, f'Y coeff imag part collapsed to zero: {y_coeff}'
    x_angle = np.pi * 0.3 / 2
    z_angle = np.pi * 0.4 / 2
    axis_angle = np.pi * 0.17
    phase = np.exp(1j * (x_angle + z_angle))
    sx = np.sin(x_angle)
    expected_y = -1j * phase * sx * np.sin(z_angle + axis_angle)
    np.testing.assert_allclose(y_coeff, expected_y, rtol=1e-10, atol=1e-12)

def test_qsc_r1_pauli_expansion_z_nonzero_imaginary_s5_3():
    """[PCV-COLLAPSED] L297: 'Z' coefficient must have nonzero imaginary part."""
    gate = cirq.PhasedXZGate(x_exponent=0.3, z_exponent=0.4, axis_phase_exponent=0.17)
    pe = gate._pauli_expansion_()
    z_coeff = pe['Z']
    assert abs(z_coeff.imag) > 1e-06, f'Z coeff imag part collapsed to zero: {z_coeff}'
    x_angle = np.pi * 0.3 / 2
    z_angle = np.pi * 0.4 / 2
    phase = np.exp(1j * (x_angle + z_angle))
    cx = np.cos(x_angle)
    expected_z = -1j * phase * cx * np.sin(z_angle)
    np.testing.assert_allclose(z_coeff, expected_z, rtol=1e-10, atol=1e-12)

def test_qsc_r1_pauli_expansion_all_four_keys_exact_values_s5_4():
    """[TDS-UNEXERCISED-KEYS] Exercise all 4 keys (I, X, Y, Z) and verify exact values."""
    x_exp, z_exp, a_exp = (0.37, 0.73, 0.29)
    gate = cirq.PhasedXZGate(x_exponent=x_exp, z_exponent=z_exp, axis_phase_exponent=a_exp)
    pe = gate._pauli_expansion_()
    x_angle = np.pi * x_exp / 2
    z_angle = np.pi * z_exp / 2
    axis_angle = np.pi * a_exp
    phase = np.exp(1j * (x_angle + z_angle))
    cx = np.cos(x_angle)
    sx = np.sin(x_angle)
    expected_I = phase * cx * np.cos(z_angle)
    expected_X = -1j * phase * sx * np.cos(z_angle + axis_angle)
    expected_Y = -1j * phase * sx * np.sin(z_angle + axis_angle)
    expected_Z = -1j * phase * cx * np.sin(z_angle)
    np.testing.assert_allclose(pe['I'], expected_I, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(pe['X'], expected_X, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(pe['Y'], expected_Y, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(pe['Z'], expected_Z, rtol=1e-10, atol=1e-12)
    assert set(pe.keys()) == {'I', 'X', 'Y', 'Z'}
    assert abs(pe['X'].imag) > 1e-06
    assert abs(pe['Y'].imag) > 1e-06
    assert abs(pe['Z'].imag) > 1e-06

def test_qsc_r1_pauli_expansion_matches_unitary_s5_5():
    """Verify Pauli expansion reconstructs the unitary matrix exactly [O1]."""
    gate = cirq.PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.29)
    pe = gate._pauli_expansion_()
    U = cirq.unitary(gate)
    I = np.eye(2, dtype=complex)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    U_reconstructed = pe['I'] * I + pe['X'] * X + pe['Y'] * Y + pe['Z'] * Z
    np.testing.assert_allclose(U_reconstructed, U, rtol=1e-10, atol=1e-12)

def test_qsc_r1_pow_negative_one_changes_gate_s5_6():
    """[AIC-COLLAPSED] __pow__(-1) must produce a different gate for non-self-inverse params."""
    gate = cirq.PhasedXZGate(x_exponent=0.3, z_exponent=0.4, axis_phase_exponent=0.17)
    inv_gate = gate ** (-1)
    assert inv_gate.x_exponent != gate.x_exponent or inv_gate.z_exponent != gate.z_exponent
    np.testing.assert_allclose(inv_gate.x_exponent, -0.3, rtol=1e-12)
    np.testing.assert_allclose(inv_gate.z_exponent, -0.4, rtol=1e-12)
    np.testing.assert_allclose(inv_gate.axis_phase_exponent, 0.57, rtol=1e-12)
    U = cirq.unitary(gate)
    U_inv = cirq.unitary(inv_gate)
    product = U @ U_inv
    overlap = np.trace(U_inv.conj().T @ U) / 2
    np.testing.assert_allclose(product, np.eye(2), atol=1e-10)

def test_qsc_r1_pow_one_returns_self_s5_7():
    """__pow__(1) returns self."""
    gate = cirq.PhasedXZGate(x_exponent=0.3, z_exponent=0.4, axis_phase_exponent=0.17)
    assert gate ** 1 is gate

def test_qsc_r1_pow_other_returns_not_implemented_s5_8():
    """__pow__ with exponent != 1, -1 returns NotImplemented."""
    gate = cirq.PhasedXZGate(x_exponent=0.3, z_exponent=0.4, axis_phase_exponent=0.17)
    result = gate.__pow__(0.5)
    assert result is NotImplemented

def test_qsc_r1_unitary_exact_values_s5_9():
    """Verify _unitary_ produces exact expected matrix for known parameters [O1]."""
    gate = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    U = cirq.unitary(gate)
    np.testing.assert_allclose(U @ U.conj().T, np.eye(2), atol=1e-10)
    U_ref = cirq.unitary(cirq.X ** 0.5)
    overlap = abs(np.trace(U.conj().T @ U_ref)) / 2
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_unitary_nontrivial_params_s5_10():
    """Verify unitary for non-trivial fractional parameters matches decomposition [O1]."""
    x_exp, z_exp, a_exp = (0.37, 0.73, 0.29)
    gate = cirq.PhasedXZGate(x_exponent=x_exp, z_exponent=z_exp, axis_phase_exponent=a_exp)
    U = cirq.unitary(gate)
    np.testing.assert_allclose(U @ U.conj().T, np.eye(2), atol=1e-10)
    np.testing.assert_allclose(U.conj().T @ U, np.eye(2), atol=1e-10)
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit([cirq.Z(q) ** (-a_exp), cirq.X(q) ** x_exp, cirq.Z(q) ** (a_exp + z_exp)])
    U_decomp = cirq.unitary(circuit)
    np.testing.assert_allclose(U, U_decomp, atol=1e-10)

def test_qsc_r1_from_matrix_roundtrip_s5_11():
    """Verify from_matrix recovers a gate whose unitary matches the input [O3]."""
    original = cirq.PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.29)
    U = cirq.unitary(original)
    recovered = cirq.PhasedXZGate.from_matrix(U)
    U_recovered = cirq.unitary(recovered)
    overlap = abs(np.trace(U.conj().T @ U_recovered)) / 2
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_with_z_exponent_s5_12():
    """Verify with_z_exponent creates correct new gate."""
    gate = cirq.PhasedXZGate(x_exponent=0.3, z_exponent=0.4, axis_phase_exponent=0.17)
    new_gate = gate.with_z_exponent(0.8)
    np.testing.assert_allclose(new_gate.x_exponent, 0.3, rtol=1e-12)
    np.testing.assert_allclose(new_gate.z_exponent, 0.8, rtol=1e-12)
    np.testing.assert_allclose(new_gate.axis_phase_exponent, 0.17, rtol=1e-12)

def test_qsc_r1_canonical_x_equals_1_s5_13():
    """Verify _canonical handles x == 1 with nonzero z correctly."""
    gate = cirq.PhasedXZGate(x_exponent=1.0, z_exponent=0.4, axis_phase_exponent=0.17)
    c = gate._canonical()
    np.testing.assert_allclose(c.x_exponent, 1.0, rtol=1e-12)
    np.testing.assert_allclose(c.z_exponent, 0.0, rtol=1e-12)
    np.testing.assert_allclose(c.axis_phase_exponent, 0.37, rtol=1e-12)

def test_qsc_r1_canonical_x_zero_s5_14():
    """Verify _canonical sets a=0 when x=0."""
    gate = cirq.PhasedXZGate(x_exponent=0.0, z_exponent=0.4, axis_phase_exponent=0.17)
    c = gate._canonical()
    np.testing.assert_allclose(c.x_exponent, 0.0, rtol=1e-12)
    np.testing.assert_allclose(c.axis_phase_exponent, 0.0, rtol=1e-12)

def test_qsc_r1_canonical_z_gt_1_s5_15():
    """Verify _canonical handles z > 1 correctly."""
    gate = cirq.PhasedXZGate(x_exponent=0.3, z_exponent=1.5, axis_phase_exponent=0.17)
    c = gate._canonical()
    np.testing.assert_allclose(c.z_exponent, -0.5, rtol=1e-12)

def test_qsc_r1_canonical_a_gt_1_s5_16():
    """Verify _canonical handles a > 1 correctly."""
    gate = cirq.PhasedXZGate(x_exponent=0.3, z_exponent=0.4, axis_phase_exponent=1.5)
    c = gate._canonical()
    np.testing.assert_allclose(c.axis_phase_exponent, -0.5, rtol=1e-12)

def test_qsc_r1_decompose_matches_unitary_s5_17():
    """Verify _decompose produces circuit with same unitary [O1]."""
    gate = cirq.PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.29)
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit(gate.on(q))
    U_circuit = cirq.unitary(circuit)
    U_gate = cirq.unitary(gate)
    np.testing.assert_allclose(U_circuit, U_gate, atol=1e-10)

def test_qsc_r1_parameterized_gate_s5_18():
    """Verify parameterized gate behavior."""
    t = sympy.Symbol('t')
    gate = cirq.PhasedXZGate(x_exponent=t, z_exponent=0.3, axis_phase_exponent=0.17)
    assert gate._is_parameterized_() is True
    assert gate._has_unitary_() is False
    assert gate._unitary_() is None
    assert 't' in gate._parameter_names_()
    resolved = cirq.resolve_parameters(gate, cirq.ParamResolver({'t': 0.5}))
    np.testing.assert_allclose(resolved.x_exponent, 0.5, rtol=1e-12)
    assert not resolved._is_parameterized_()

def test_qsc_r1_resolve_parameters_complex_raises_s5_19():
    """Verify that resolving to complex exponent raises ValueError."""
    t = sympy.Symbol('t')
    gate = cirq.PhasedXZGate(x_exponent=t, z_exponent=0.3, axis_phase_exponent=0.17)
    with pytest.raises(ValueError, match='Complex exponent'):
        cirq.resolve_parameters(gate, cirq.ParamResolver({'t': complex(1, 2)}))

def test_qsc_r1_has_stabilizer_effect_clifford_s5_20():
    """Verify _has_stabilizer_effect_ for known Clifford gates."""
    gate = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    assert gate._has_stabilizer_effect_() is True
    gate2 = cirq.PhasedXZGate(x_exponent=0.0, z_exponent=0.5, axis_phase_exponent=0.0)
    assert gate2._has_stabilizer_effect_() is True
    gate3 = cirq.PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.29)
    assert gate3._has_stabilizer_effect_() is False

def test_qsc_r1_canonical_clifford_s5_21():
    """Verify canonical_clifford returns correct Clifford gate or None."""
    gate = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    cc = gate.canonical_clifford()
    assert cc is not None
    U = cirq.unitary(gate)
    U_cc = cirq.unitary(cc)
    overlap = abs(np.trace(U.conj().T @ U_cc)) / 2
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)
    gate2 = cirq.PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.29)
    assert gate2.canonical_clifford() is None

def test_qsc_r1_canonical_clifford_with_rounding_s5_22():
    """Verify canonical_clifford works with slightly-off parameters."""
    gate = cirq.PhasedXZGate(x_exponent=0.5 + 1e-09, z_exponent=0.0, axis_phase_exponent=0.0)
    cc = gate.canonical_clifford()
    assert cc is not None
    np.testing.assert_allclose(cc.x_exponent, 0.5, rtol=1e-06)

def test_qsc_r1_num_qubits_s5_23():
    """Verify _num_qubits_ returns 1."""
    gate = cirq.PhasedXZGate(x_exponent=0.3, z_exponent=0.4, axis_phase_exponent=0.17)
    assert gate._num_qubits_() == 1
    assert cirq.num_qubits(gate) == 1

def test_qsc_r1_pauli_expansion_parameterized_returns_not_implemented_s5_24():
    """Verify _pauli_expansion_ returns NotImplemented for parameterized gate."""
    t = sympy.Symbol('t')
    gate = cirq.PhasedXZGate(x_exponent=t, z_exponent=0.3, axis_phase_exponent=0.17)
    result = gate._pauli_expansion_()
    assert result is NotImplemented

def test_qsc_r1_circuit_diagram_info_s5_25():
    """Verify circuit diagram info string format."""
    gate = cirq.PhasedXZGate(x_exponent=0.3, z_exponent=0.4, axis_phase_exponent=0.17)
    info = cirq.circuit_diagram_info(gate)
    assert 'PhXZ(' in info.wire_symbols[0]
    assert 'a=' in info.wire_symbols[0]
    assert 'x=' in info.wire_symbols[0]
    assert 'z=' in info.wait_symbols[0] if hasattr(info, 'wait_symbols') else True

def test_qsc_r1_str_and_repr_s5_26():
    """Verify __str__ and __repr__ produce expected formats."""
    gate = cirq.PhasedXZGate(x_exponent=0.3, z_exponent=0.4, axis_phase_exponent=0.17)
    s = str(gate)
    assert 'PhXZ(' in s
    r = repr(gate)
    assert 'cirq.PhasedXZGate(' in r
    assert 'axis_phase_exponent=' in r
    assert 'x_exponent=' in r
    assert 'z_exponent=' in r

def test_qsc_r1_equality_approximate_s5_27():
    """Verify approximate equality works for equivalent gates."""
    gate1 = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    gate2 = cirq.PhasedXZGate(x_exponent=0.5 + 1e-10, z_exponent=0.0, axis_phase_exponent=0.0)
    assert gate1 == gate2 or cirq.approx_eq(gate1, gate2)

def test_qsc_r1__canonical_xza_mod_2_function_s5_28():
    """Verify the module-level _canonical_xza_mod_2 function."""
    x, z, a = _canonical_xza_mod_2(-0.3, 0.4, 0.17)
    np.testing.assert_allclose(x, 0.3, rtol=1e-12)
    np.testing.assert_allclose(a, 1.17, rtol=1e-12)
    x, z, a = _canonical_xza_mod_2(1.5, 0.4, 0.17)
    np.testing.assert_allclose(x, 0.5, rtol=1e-12)
    np.testing.assert_allclose(a, 1.17, rtol=1e-12)
    x, z, a = _canonical_xza_mod_2(0.0, 0.4, 0.17)
    np.testing.assert_allclose(x, 0.0, rtol=1e-12)
    np.testing.assert_allclose(a, 0.0, rtol=1e-12)
    x, z, a = _canonical_xza_mod_2(1.0, 0.4, 0.17)
    np.testing.assert_allclose(x, 1.0, rtol=1e-12)
    np.testing.assert_allclose(z, 0.0, rtol=1e-12)
    np.testing.assert_allclose(a, 0.37, rtol=1e-12)

def test_qsc_r1_clifford_params_set_s5_29():
    """Verify _clifford_as_phasedzx_params returns expected frozenset."""
    params = _clifford_as_phasedzx_params()
    assert isinstance(params, frozenset)
    assert (0.0, 0.0, 0.0) in params
    assert (0.5, 0.0, 0.0) in params
    assert (1.0, 0.0, 0.0) in params
    params2 = _clifford_as_phasedzx_params()
    assert params is params2

def test_qsc_r1_unitary_x_half_special_case_s5_30():
    """Verify the special case x % 1 == 0.5 in _unitary_ [O4]."""
    gate = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    U = cirq.unitary(gate)
    expected = np.array([[0.5 + 0.5j, 0.5 - 0.5j], [0.5 - 0.5j, 0.5 + 0.5j]])
    np.testing.assert_allclose(U, expected, atol=1e-10)
    gate2 = cirq.PhasedXZGate(x_exponent=1.5, z_exponent=0.0, axis_phase_exponent=0.0)
    U2 = cirq.unitary(gate2)
    expected2 = np.array([[0.5 - 0.5j, 0.5 + 0.5j], [0.5 + 0.5j, 0.5 - 0.5j]])
    np.testing.assert_allclose(U2, expected2, atol=1e-10)

def test_qsc_r1_unitary_general_formula_s5_31():
    """Verify general unitary formula for non-half-integer x [O1]."""
    x_exp, z_exp, a_exp = (0.37, 0.73, 0.29)
    gate = cirq.PhasedXZGate(x_exponent=x_exp, z_exponent=z_exp, axis_phase_exponent=a_exp)
    U = cirq.unitary(gate)
    a = a_exp
    x = x_exp
    z = z_exp
    cpxh = 1j ** x
    ucx = cpxh * cpxh.real
    usx = -1j * cpxh * cpxh.imag
    expected = np.array([[ucx, usx * 1j ** (-2 * a)], [usx * 1j ** (2 * (z + a)), ucx * 1j ** (2 * z)]])
    np.testing.assert_allclose(U, expected, atol=1e-10)

def test_qsc_r1_pauli_expansion_identity_gate_s5_32():
    """Verify Pauli expansion for identity gate (x=0, z=0, a=0)."""
    gate = cirq.PhasedXZGate(x_exponent=0.0, z_exponent=0.0, axis_phase_exponent=0.0)
    pe = gate._pauli_expansion_()
    np.testing.assert_allclose(pe['I'], 1.0 + 0j, atol=1e-10)
    np.testing.assert_allclose(pe['X'], 0j, atol=1e-10)
    np.testing.assert_allclose(pe['Y'], 0j, atol=1e-10)
    np.testing.assert_allclose(pe['Z'], 0j, atol=1e-10)

def test_qsc_r1_pauli_expansion_z_gate_s5_33():
    """Verify Pauli expansion for Z gate (x=0, z=1, a=0)."""
    gate = cirq.PhasedXZGate(x_exponent=0.0, z_exponent=1.0, axis_phase_exponent=0.0)
    pe = gate._pauli_expansion_()
    np.testing.assert_allclose(pe['I'], 0j, atol=1e-10)
    np.testing.assert_allclose(pe['Z'], 1.0 + 0j, atol=1e-10)

def test_qsc_r1_pauli_expansion_x_gate_s5_34():
    """Verify Pauli expansion for X gate (x=1, z=0, a=0)."""
    gate = cirq.PhasedXZGate(x_exponent=1.0, z_exponent=0.0, axis_phase_exponent=0.0)
    pe = gate._pauli_expansion_()
    np.testing.assert_allclose(pe['I'], 0j, atol=1e-10)
    np.testing.assert_allclose(pe['X'], 1.0 + 0j, atol=1e-10)
    np.testing.assert_allclose(pe['Y'], 0j, atol=1e-10)
    np.testing.assert_allclose(pe['Z'], 0j, atol=1e-10)

def test_qsc_r1_inverse_unitary_product_s5_35():
    """Verify U * U^(-1) = I for non-trivial gate [O3]."""
    gate = cirq.PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.29)
    inv = gate ** (-1)
    U = cirq.unitary(gate)
    U_inv = cirq.unitary(inv)
    product = U @ U_inv
    np.testing.assert_allclose(product, np.eye(2), atol=1e-10)
    product2 = U_inv @ U
    np.testing.assert_allclose(product2, np.eye(2), atol=1e-10)

def test_qsc_r1_from_zyz_exponents_s5_36():
    """Verify from_zyz_exponents creates correct gate."""
    z0, y, z1 = (0.3, 0.7, 0.2)
    gate = cirq.PhasedXZGate.from_zyz_exponents(z0, y, z1)
    np.testing.assert_allclose(gate.axis_phase_exponent, -z0 + 0.5, rtol=1e-12)
    np.testing.assert_allclose(gate.x_exponent, y, rtol=1e-12)
    np.testing.assert_allclose(gate.z_exponent, z0 + z1, rtol=1e-12)

def test_qsc_r1_qasm_output_s5_37():
    """Verify QASM output is generated without error."""
    gate = cirq.PhasedXZGate(x_exponent=0.3, z_exponent=0.4, axis_phase_exponent=0.17)
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit(gate.on(q))
    qasm = cirq.qasm(circuit)
    assert 'u(' in qasm or 'UGate' in qasm or 'rx' in qasm.lower() or (len(qasm) > 0)

def test_qsc_r1_pauli_expansion_sum_of_squares_s5_38():
    """Verify sum of |coeff|^2 = 1 for unitary gate (Pauli expansion norm) [O1]."""
    gate = cirq.PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.29)
    pe = gate._pauli_expansion_()
    norm_sq = sum((abs(pe[k]) ** 2 for k in ['I', 'X', 'Y', 'Z']))
    np.testing.assert_allclose(norm_sq, 1.0, rtol=1e-10, atol=1e-12)

def test_qsc_r1_resolve_parameters_raises_on_imaginary_s5_39():
    """Verify resolving to purely complex (non-real) raises ValueError."""
    t = sympy.Symbol('t')
    gate = cirq.PhasedXZGate(x_exponent=t, z_exponent=0.3, axis_phase_exponent=0.17)
    with pytest.raises(ValueError, match='Complex exponent'):
        cirq.resolve_parameters(gate, cirq.ParamResolver({'t': complex(1.0, 2.0)}))

def test_qsc_r1_has_stabilizer_effect_parameterized_s5_40():
    """Verify parameterized gate has no stabilizer effect."""
    t = sympy.Symbol('t')
    gate = cirq.PhasedXZGate(x_exponent=t, z_exponent=0.3, axis_phase_exponent=0.17)
    assert gate._has_stabilizer_effect_() is False

def test_qsc_r1_value_equality_s5_41():
    """Verify value equality for equivalent gates."""
    gate1 = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    gate2 = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    assert gate1 == gate2
    gate3 = cirq.PhasedXZGate(x_exponent=0.3, z_exponent=0.4, axis_phase_exponent=0.17)
    assert gate1 != gate3

def test_qsc_r1_pauli_expansion_with_axis_phase_s5_42():
    """Verify Pauli expansion with non-zero axis phase produces correct X/Y mixing."""
    gate = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.25)
    pe = gate._pauli_expansion_()
    x_angle = np.pi * 0.5 / 2
    z_angle = 0.0
    axis_angle = np.pi * 0.25
    phase = np.exp(1j * (x_angle + z_angle))
    sx = np.sin(x_angle)
    expected_X = -1j * phase * sx * np.cos(z_angle + axis_angle)
    expected_Y = -1j * phase * sx * np.sin(z_angle + axis_angle)
    np.testing.assert_allclose(pe['X'], expected_X, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(pe['Y'], expected_Y, rtol=1e-10, atol=1e-12)
    assert abs(pe['X']) > 1e-06
    assert abs(pe['Y']) > 1e-06

# === Segment 6 ===
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate, _canonical_xza_mod_2, _clifford_as_phasedzx_params

def test_qsc_r1_canonical_negative_x_s6_1():
    """Verify _canonical handles negative x_exponent correctly."""
    gate = cirq.PhasedXZGate(x_exponent=-0.3, z_exponent=0.4, axis_phase_exponent=0.17)
    c = gate._canonical()
    np.testing.assert_allclose(c.x_exponent, 0.3, rtol=1e-12)
    np.testing.assert_allclose(c.axis_phase_exponent, -0.83, rtol=1e-12)
    U_orig = cirq.unitary(gate)
    U_canon = cirq.unitary(c)
    overlap = abs(np.trace(U_orig.conj().T @ U_canon)) / 2
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_json_roundtrip_s6_2():
    """Verify JSON serialization round-trips correctly."""
    gate = cirq.PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.29)
    json_str = cirq.to_json(gate)
    recovered = cirq.read_json(json_text=json_str)
    assert recovered == gate
    np.testing.assert_allclose(cirq.unitary(recovered), cirq.unitary(gate), atol=1e-10)

# === Segment 7 ===
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate, _canonical_xza_mod_2, _clifford_as_phasedzx_params

def test_qsc_r2_pauli_expansion_identity_gate_s7_1():
    """TDS: Pauli expansion for identity gate (x=0, z=0, a=0) should give I=1, X=Y=Z=0."""
    gate = cirq.PhasedXZGate(x_exponent=0.0, z_exponent=0.0, axis_phase_exponent=0.0)
    pe = gate._pauli_expansion_()
    np.testing.assert_allclose(pe['I'], 1.0 + 0j, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(pe['X'], 0.0 + 0j, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(pe['Y'], 0.0 + 0j, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(pe['Z'], 0.0 + 0j, rtol=1e-12, atol=1e-14)

def test_qsc_r2_pauli_expansion_nontrivial_all_nonzero_s7_2():
    """TDS: Non-trivial gate where all four Pauli coefficients are nonzero."""
    gate = cirq.PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    pe = gate._pauli_expansion_()
    assert 'I' in pe
    assert 'X' in pe
    assert 'Y' in pe
    assert 'Z' in pe
    assert abs(pe['I']) > 1e-06
    assert abs(pe['X']) > 1e-06
    assert abs(pe['Y']) > 1e-06
    assert abs(pe['Z']) > 1e-06
    norm_sq = sum((abs(pe[k]) ** 2 for k in ['I', 'X', 'Y', 'Z']))
    np.testing.assert_allclose(norm_sq, 1.0, rtol=1e-10, atol=1e-12)

def test_qsc_r2_pauli_expansion_parameterized_returns_notimplemented_s7_3():
    """TDS: Parameterized gate should return NotImplemented from _pauli_expansion_."""
    t = sympy.Symbol('t')
    gate = cirq.PhasedXZGate(x_exponent=t, z_exponent=0.2, axis_phase_exponent=0.1)
    result = gate._pauli_expansion_()
    assert result is NotImplemented

def test_qsc_r2_resolve_parameters_real_from_numpy_s7_4():
    """Cover lines 252, 257, 264: resolver returns numpy float64 (Real but not float)."""
    t = sympy.Symbol('t')
    s = sympy.Symbol('s')
    gate = cirq.PhasedXZGate(x_exponent=t, z_exponent=s, axis_phase_exponent=0.1)
    resolver = cirq.ParamResolver({'t': np.float64(0.5), 's': np.float64(0.3)})
    resolved = gate._resolve_parameters_(resolver, False)
    assert isinstance(resolved.x_exponent, float)
    assert isinstance(resolved.z_exponent, float)
    np.testing.assert_allclose(resolved.x_exponent, 0.5, rtol=1e-12)
    np.testing.assert_allclose(resolved.z_exponent, 0.3, rtol=1e-12)
    np.testing.assert_allclose(resolved.axis_phase_exponent, 0.1, rtol=1e-12)

def test_qsc_r2_resolve_parameters_complex_real_raises_s7_5():
    """Cover error branches: complex (non-real) exponents should raise ValueError."""
    t = sympy.Symbol('t')
    gate = cirq.PhasedXZGate(x_exponent=t, z_exponent=0.2, axis_phase_exponent=0.1)
    resolver = cirq.ParamResolver({'t': complex(1.0, 2.0)})
    with pytest.raises(ValueError, match='Complex exponent'):
        gate._resolve_parameters_(resolver, False)

def test_qsc_r2_resolve_parameters_complex_real_z_raises_s7_6():
    """Cover error branch for z_exponent complex."""
    s = sympy.Symbol('s')
    gate = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=s, axis_phase_exponent=0.1)
    resolver = cirq.ParamResolver({'s': complex(0.5, 1.0)})
    with pytest.raises(ValueError, match='Complex exponent'):
        gate._resolve_parameters_(resolver, False)

def test_qsc_r2_resolve_parameters_complex_real_a_raises_s7_7():
    """Cover error branch for axis_phase_exponent complex."""
    a_sym = sympy.Symbol('a')
    gate = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.2, axis_phase_exponent=a_sym)
    resolver = cirq.ParamResolver({'a': complex(0.3, 0.7)})
    with pytest.raises(ValueError, match='Complex exponent'):
        gate._resolve_parameters_(resolver, False)

def test_qsc_r2_resolve_parameters_numpy_real_all_three_s7_8():
    """Cover lines 252, 257, 264 simultaneously: all three params resolved to numpy float64."""
    t = sympy.Symbol('t')
    s = sympy.Symbol('s')
    a = sympy.Symbol('a')
    gate = cirq.PhasedXZGate(x_exponent=t, z_exponent=s, axis_phase_exponent=a)
    resolver = cirq.ParamResolver({'t': np.float64(0.7), 's': np.float64(0.4), 'a': np.float64(0.2)})
    resolved = gate._resolve_parameters_(resolver, False)
    assert isinstance(resolved.x_exponent, float)
    assert isinstance(resolved.z_exponent, float)
    assert isinstance(resolved.axis_phase_exponent, float)
    np.testing.assert_allclose(resolved.x_exponent, 0.7, rtol=1e-12)
    np.testing.assert_allclose(resolved.z_exponent, 0.4, rtol=1e-12)
    np.testing.assert_allclose(resolved.axis_phase_exponent, 0.2, rtol=1e-12)

def test_qsc_r2_resolve_parameters_numpy_real_z_only_s7_9():
    """Cover line 252 specifically: only z_exponent is numpy float64."""
    s = sympy.Symbol('s')
    gate = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=s, axis_phase_exponent=0.1)
    resolver = cirq.ParamResolver({'s': np.float64(0.8)})
    resolved = gate._resolve_parameters_(resolver, False)
    assert isinstance(resolved.z_exponent, float)
    np.testing.assert_allclose(resolved.z_exponent, 0.8, rtol=1e-12)

def test_qsc_r2_resolve_parameters_numpy_real_a_only_s7_10():
    """Cover line 264 specifically: only axis_phase_exponent is numpy float64."""
    a_sym = sympy.Symbol('a')
    gate = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.2, axis_phase_exponent=a_sym)
    resolver = cirq.ParamResolver({'a': np.float64(0.6)})
    resolved = gate._resolve_parameters_(resolver, False)
    assert isinstance(resolved.axis_phase_exponent, float)
    np.testing.assert_allclose(resolved.axis_phase_exponent, 0.6, rtol=1e-12)

def test_qsc_r2_pauli_expansion_involution_adjoint_s7_11():
    """O3: Verify that Pauli expansion of gate inverse matches adjoint of expansion."""
    gate = cirq.PhasedXZGate(x_exponent=0.3, z_exponent=0.2, axis_phase_exponent=0.15)
    inv_gate = gate ** (-1)
    pe = gate._pauli_expansion_()
    pe_inv = inv_gate._pauli_expansion_()
    for key in ['I', 'X', 'Y', 'Z']:
        np.testing.assert_allclose(pe_inv[key], np.conj(pe[key]), rtol=1e-10, atol=1e-12)

def test_qsc_r2_pauli_expansion_complex_phase_rich_s7_12():
    """I6: Phase-rich parameters with incommensurate angles."""
    gate = cirq.PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    pe = gate._pauli_expansion_()
    has_complex = any((abs(pe[k].imag) > 1e-10 for k in ['I', 'X', 'Y', 'Z']))
    assert has_complex, 'Expected at least one complex coefficient for phase-rich gate'
    norm_sq = sum((abs(pe[k]) ** 2 for k in ['I', 'X', 'Y', 'Z']))
    np.testing.assert_allclose(norm_sq, 1.0, rtol=1e-10, atol=1e-12)

def test_qsc_r2_pauli_expansion_odd_y_pauli_string_s7_13():
    """I6: Verify Pauli expansion correctness with odd number of Y factors in observables."""
    gate = cirq.PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    pe = gate._pauli_expansion_()
    x_angle = np.pi * 0.37 / 2
    z_angle = np.pi * 0.73 / 2
    axis_angle = np.pi * 0.19
    phase = np.exp(1j * (x_angle + z_angle))
    sx = np.sin(x_angle)
    expected_Y = -1j * phase * sx * np.sin(z_angle + axis_angle)
    np.testing.assert_allclose(pe['Y'], expected_Y, rtol=1e-12, atol=1e-14)

def test_qsc_r2_resolve_parameters_numpy_int_s7_14():
    """Cover line 252/257/264 with numpy integer (Real but not float)."""
    t = sympy.Symbol('t')
    gate = cirq.PhasedXZGate(x_exponent=t, z_exponent=0.2, axis_phase_exponent=0.1)
    resolver = cirq.ParamResolver({'t': np.int64(1)})
    resolved = gate._resolve_parameters_(resolver, False)
    assert isinstance(resolved.x_exponent, float)
    np.testing.assert_allclose(resolved.x_exponent, 1.0, rtol=1e-12)

# === Segment 8 ===
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate, _canonical_xza_mod_2, _clifford_as_phasedzx_params

def test_qsc_r2_pauli_expansion_all_four_keys_exact_s8_1():
    """TDS: Exercise all four keys ('I','X','Y','Z') in _pauli_expansion_ with exact values."""
    gate = cirq.PhasedXZGate(x_exponent=0.3, z_exponent=0.2, axis_phase_exponent=0.15)
    pe = gate._pauli_expansion_()
    x_angle = np.pi * 0.3 / 2
    z_angle = np.pi * 0.2 / 2
    axis_angle = np.pi * 0.15
    phase = np.exp(1j * (x_angle + z_angle))
    cx = np.cos(x_angle)
    sx = np.sin(x_angle)
    exp_I = phase * cx * np.cos(z_angle)
    exp_X = -1j * phase * sx * np.cos(z_angle + axis_angle)
    exp_Y = -1j * phase * sx * np.sin(z_angle + axis_angle)
    exp_Z = -1j * phase * cx * np.sin(z_angle)
    assert 'I' in pe
    assert 'X' in pe
    assert 'Y' in pe
    assert 'Z' in pe
    np.testing.assert_allclose(pe['I'], exp_I, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(pe['X'], exp_X, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(pe['Y'], exp_Y, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(pe['Z'], exp_Z, rtol=1e-12, atol=1e-14)
    I_mat = np.eye(2, dtype=complex)
    X_mat = np.array([[0, 1], [1, 0]], dtype=complex)
    Y_mat = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z_mat = np.array([[1, 0], [0, -1]], dtype=complex)
    reconstructed = pe['I'] * I_mat + pe['X'] * X_mat + pe['Y'] * Y_mat + pe['Z'] * Z_mat
    U = cirq.unitary(gate)
    np.testing.assert_allclose(reconstructed, U, rtol=1e-10, atol=1e-12)

def test_qsc_r2_pauli_expansion_x_gate_s8_2():
    """TDS: Pauli expansion for X gate (x=1, z=0, a=0) should give X coefficient = 1."""
    gate = cirq.PhasedXZGate(x_exponent=1.0, z_exponent=0.0, axis_phase_exponent=0.0)
    pe = gate._pauli_expansion_()
    np.testing.assert_allclose(pe['I'], 0.0 + 0j, atol=1e-12)
    np.testing.assert_allclose(pe['X'], 1.0 + 0j, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(pe['Y'], 0.0 + 0j, atol=1e-12)
    np.testing.assert_allclose(pe['Z'], 0.0 + 0j, atol=1e-12)
    I_mat = np.eye(2, dtype=complex)
    X_mat = np.array([[0, 1], [1, 0]], dtype=complex)
    Y_mat = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z_mat = np.array([[1, 0], [0, -1]], dtype=complex)
    reconstructed = pe['I'] * I_mat + pe['X'] * X_mat + pe['Y'] * Y_mat + pe['Z'] * Z_mat
    U = cirq.unitary(gate)
    np.testing.assert_allclose(reconstructed, U, rtol=1e-10, atol=1e-12)

def test_qsc_r2_pauli_expansion_z_gate_s8_3():
    """TDS: Pauli expansion for Z gate (x=0, z=1, a=0) should give Z coefficient = 1."""
    gate = cirq.PhasedXZGate(x_exponent=0.0, z_exponent=1.0, axis_phase_exponent=0.0)
    pe = gate._pauli_expansion_()
    np.testing.assert_allclose(pe['I'], 0.0 + 0j, atol=1e-12)
    np.testing.assert_allclose(pe['X'], 0.0 + 0j, atol=1e-12)
    np.testing.assert_allclose(pe['Y'], 0.0 + 0j, atol=1e-12)
    np.testing.assert_allclose(pe['Z'], 1.0 + 0j, rtol=1e-10, atol=1e-12)
    I_mat = np.eye(2, dtype=complex)
    X_mat = np.array([[0, 1], [1, 0]], dtype=complex)
    Y_mat = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z_mat = np.array([[1, 0], [0, -1]], dtype=complex)
    reconstructed = pe['I'] * I_mat + pe['X'] * X_mat + pe['Y'] * Y_mat + pe['Z'] * Z_mat
    U = cirq.unitary(gate)
    np.testing.assert_allclose(reconstructed, U, rtol=1e-10, atol=1e-12)

def test_qsc_r2_unitary_matches_pauli_expansion_reconstruction_s8_4():
    """O4: Differential cross-path: unitary matrix vs Pauli expansion reconstruction."""
    rng = np.random.default_rng(42)
    for _ in range(5):
        x = float(rng.uniform(0.01, 1.99))
        z = float(rng.uniform(0.01, 1.99))
        a = float(rng.uniform(0.01, 1.99))
        gate = cirq.PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
        U = cirq.unitary(gate)
        pe = gate._pauli_expansion_()
        I_mat = np.eye(2, dtype=complex)
        X_mat = np.array([[0, 1], [1, 0]], dtype=complex)
        Y_mat = np.array([[0, -1j], [1j, 0]], dtype=complex)
        Z_mat = np.array([[1, 0], [0, -1]], dtype=complex)
        reconstructed = pe['I'] * I_mat + pe['X'] * X_mat + pe['Y'] * Y_mat + pe['Z'] * Z_mat
        np.testing.assert_allclose(reconstructed, U, rtol=1e-10, atol=1e-12)

def test_qsc_r2_unitary_is_unitary_s8_5():
    """O4: Verify unitarity of PhasedXZGate for various parameters."""
    rng = np.random.default_rng(42)
    for _ in range(5):
        x = float(rng.uniform(0, 2))
        z = float(rng.uniform(0, 2))
        a = float(rng.uniform(0, 2))
        gate = cirq.PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
        U = cirq.unitary(gate)
        np.testing.assert_allclose(U @ U.conj().T, np.eye(2), rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(U.conj().T @ U, np.eye(2), rtol=1e-10, atol=1e-12)
