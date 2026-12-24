# === Segment 0 ===
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate, _canonical_xza_mod_2, _clifford_as_phasedzx_params

def test_construction_stores_exponents_s0_1():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.75)
    assert g.x_exponent == 0.5
    assert g.z_exponent == 0.25
    assert g.axis_phase_exponent == 0.75

def test_num_qubits_s0_2():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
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
    """x=0, z=0.5, a=0 should give S = diag(1, i)."""
    g = PhasedXZGate(x_exponent=0.0, z_exponent=0.5, axis_phase_exponent=0.0)
    u = cirq.unitary(g)
    expected = np.array([[1, 0], [0, 1j]])
    np.testing.assert_allclose(u, expected, atol=1e-12)

def test_unitary_x_full_s0_6():
    """x=1, z=0, a=0 should give X gate."""
    g = PhasedXZGate(x_exponent=1.0, z_exponent=0.0, axis_phase_exponent=0.0)
    u = cirq.unitary(g)
    expected = np.array([[0, 1], [1, 0]])
    np.testing.assert_allclose(u, expected, atol=1e-12)

def test_unitary_z_full_s0_7():
    """x=0, z=1, a=0 should give Z gate."""
    g = PhasedXZGate(x_exponent=0.0, z_exponent=1.0, axis_phase_exponent=0.0)
    u = cirq.unitary(g)
    expected = np.array([[1, 0], [0, -1]])
    np.testing.assert_allclose(u, expected, atol=1e-12)

def test_unitary_is_unitary_s0_8():
    """For random parameters the matrix should be unitary."""
    rng = np.random.default_rng(42)
    for _ in range(5):
        x, z, a = rng.uniform(-2, 2, size=3)
        g = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
        u = cirq.unitary(g)
        np.testing.assert_allclose(u @ u.conj().T, np.eye(2), atol=1e-10)
        np.testing.assert_allclose(u.conj().T @ u, np.eye(2), atol=1e-10)

def test_unitary_axis_phase_rotates_x_axis_s0_9():
    """axis_phase_exponent=0.5 with x=1 should give Y gate (up to global phase)."""
    g = PhasedXZGate(x_exponent=1.0, z_exponent=0.0, axis_phase_exponent=0.5)
    u = cirq.unitary(g)
    y_gate = np.array([[0, -1j], [1j, 0]])
    ratio = u / y_gate
    nonzero = ratio[np.abs(y_gate) > 1e-10]
    np.testing.assert_allclose(nonzero, nonzero[0], atol=1e-10)
    assert abs(abs(nonzero[0]) - 1.0) < 1e-10

def test_decompose_matches_unitary_s0_10():
    """The circuit decomposition should reproduce the unitary."""
    g = PhasedXZGate(x_exponent=0.3, z_exponent=0.7, axis_phase_exponent=0.4)
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit(g.on(q))
    u_circuit = cirq.unitary(circuit)
    u_gate = cirq.unitary(g)
    np.testing.assert_allclose(u_circuit, u_gate, atol=1e-10)

def test_pow_one_returns_self_s0_11():
    g = PhasedXZGate(x_exponent=0.3, z_exponent=0.7, axis_phase_exponent=0.4)
    assert g ** 1 is g

def test_pow_minus_one_inverse_s0_12():
    """g ** -1 should be the inverse gate."""
    g = PhasedXZGate(x_exponent=0.3, z_exponent=0.7, axis_phase_exponent=0.4)
    g_inv = g ** (-1)
    u = cirq.unitary(g)
    u_inv = cirq.unitary(g_inv)
    np.testing.assert_allclose(u @ u_inv, np.eye(2), atol=1e-10)

def test_pow_other_returns_not_implemented_s0_13():
    g = PhasedXZGate(x_exponent=0.3, z_exponent=0.7, axis_phase_exponent=0.4)
    assert g.__pow__(0.5) is NotImplemented

def test_from_zyz_exponents_s0_14():
    g = PhasedXZGate.from_zyz_exponents(z0=0.1, y=0.5, z1=0.2)
    assert g.x_exponent == 0.5
    assert g.z_exponent == pytest.approx(0.3)
    assert g.axis_phase_exponent == pytest.approx(0.4)

def test_from_zyz_angles_s0_15():
    g = PhasedXZGate.from_zyz_angles(z0_rad=0.1 * np.pi, y_rad=0.5 * np.pi, z1_rad=0.2 * np.pi)
    assert g.x_exponent == pytest.approx(0.5)
    assert g.z_exponent == pytest.approx(0.3)
    assert g.axis_phase_exponent == pytest.approx(0.4)

def test_from_matrix_identity_s0_16():
    g = PhasedXZGate.from_matrix(np.eye(2, dtype=complex))
    u = cirq.unitary(g)
    np.testing.assert_allclose(u, np.eye(2), atol=1e-10)

def test_from_matrix_x_gate_s0_17():
    x_mat = np.array([[0, 1], [1, 0]], dtype=complex)
    g = PhasedXZGate.from_matrix(x_mat)
    u = cirq.unitary(g)
    ratio = u / x_mat
    nonzero = ratio[np.abs(x_mat) > 1e-10]
    np.testing.assert_allclose(nonzero, nonzero[0], atol=1e-10)

def test_from_matrix_roundtrip_s0_18():
    """from_matrix(unitary(g)) should produce an equivalent gate."""
    g = PhasedXZGate(x_exponent=0.3, z_exponent=0.7, axis_phase_exponent=0.4)
    u = cirq.unitary(g)
    g2 = PhasedXZGate.from_matrix(u)
    u2 = cirq.unitary(g2)
    ratio = u2 / u
    nonzero = ratio[np.abs(u) > 1e-10]
    np.testing.assert_allclose(nonzero, nonzero[0], atol=1e-10)

def test_with_z_exponent_s0_19():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.75)
    g2 = g.with_z_exponent(0.5)
    assert g2.x_exponent == 0.5
    assert g2.z_exponent == 0.5
    assert g2.axis_phase_exponent == 0.75

def test_value_equality_same_s0_20():
    g1 = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.75)
    g2 = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.75)
    assert g1 == g2

def test_value_equality_different_s0_21():
    g1 = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.75)
    g2 = PhasedXZGate(x_exponent=0.3, z_exponent=0.25, axis_phase_exponent=0.75)
    assert g1 != g2

def test_value_equality_modulo_2_s0_22():
    """Gates differing by integer shifts in exponents should be equal."""
    g1 = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.75)
    g2 = PhasedXZGate(x_exponent=2.5, z_exponent=2.25, axis_phase_exponent=2.75)
    assert g1 == g2

def test_value_equality_negative_x_s0_23():
    """Negative x_exponent should be equivalent to positive with shifted axis."""
    g1 = PhasedXZGate(x_exponent=-0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    g2 = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=1.0)
    assert g1 == g2

def test_is_parameterized_false_s0_24():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.75)
    assert not cirq.is_parameterized(g)

def test_is_parameterized_true_s0_25():
    g = PhasedXZGate(x_exponent=sympy.Symbol('t'), z_exponent=0.25, axis_phase_exponent=0.75)
    assert cirq.is_parameterized(g)

def test_parameter_names_s0_26():
    t = sympy.Symbol('t')
    s = sympy.Symbol('s')
    g = PhasedXZGate(x_exponent=t, z_exponent=s, axis_phase_exponent=0.0)
    names = cirq.parameter_names(g)
    assert names == {'t', 's'}

def test_resolve_parameters_s0_27():
    t = sympy.Symbol('t')
    g = PhasedXZGate(x_exponent=t, z_exponent=0.25, axis_phase_exponent=0.75)
    resolved = cirq.resolve_parameters(g, {'t': 0.5})
    assert resolved.x_exponent == 0.5
    assert resolved.z_exponent == 0.25
    assert resolved.axis_phase_exponent == 0.75

def test_resolve_parameters_complex_raises_s0_28():
    t = sympy.Symbol('t')
    g = PhasedXZGate(x_exponent=t, z_exponent=0.25, axis_phase_exponent=0.75)
    with pytest.raises(ValueError, match='Complex exponent'):
        cirq.resolve_parameters(g, {'t': complex(1, 2)})

def test_has_unitary_false_when_parameterized_s0_29():
    t = sympy.Symbol('t')
    g = PhasedXZGate(x_exponent=t, z_exponent=0.25, axis_phase_exponent=0.75)
    assert not cirq.has_unitary(g)
    assert cirq.unitary(g, default=None) is None

def test_phase_by_s0_30():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.75)
    g2 = cirq.phase_by(g, 0.25, 0)
    assert g2.axis_phase_exponent == pytest.approx(0.75 + 0.5)
    assert g2.x_exponent == 0.5
    assert g2.z_exponent == 0.25

def test_pauli_expansion_identity_s0_31():
    g = PhasedXZGate(x_exponent=0.0, z_exponent=0.0, axis_phase_exponent=0.0)
    pe = cirq.pauli_expansion(g)
    assert pe['I'] == pytest.approx(1.0, abs=1e-10)
    assert abs(pe['X']) < 1e-10
    assert abs(pe['Y']) < 1e-10
    assert abs(pe['Z']) < 1e-10

def test_pauli_expansion_x_gate_s0_32():
    g = PhasedXZGate(x_exponent=1.0, z_exponent=0.0, axis_phase_exponent=0.0)
    pe = cirq.pauli_expansion(g)
    assert abs(pe['X'] - 1.0) < 1e-10
    assert abs(pe['I']) < 1e-10
    assert abs(pe['Y']) < 1e-10
    assert abs(pe['Z']) < 1e-10

def test_pauli_expansion_z_gate_s0_33():
    g = PhasedXZGate(x_exponent=0.0, z_exponent=1.0, axis_phase_exponent=0.0)
    pe = cirq.pauli_expansion(g)
    assert abs(pe['Z'] - -1j * 1j) < 1e-10
    assert abs(pe['Z'] - 1.0) < 1e-10
    assert abs(pe['I']) < 1e-10

def test_pauli_expansion_sums_to_unitary_s0_34():
    """Reconstructing from Pauli expansion should match the unitary."""
    g = PhasedXZGate(x_exponent=0.3, z_exponent=0.7, axis_phase_exponent=0.4)
    pe = cirq.pauli_expansion(g)
    u = cirq.unitary(g)
    paulis = {'I': np.eye(2), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    reconstructed = sum((pe[k] * paulis[k] for k in pe))
    np.testing.assert_allclose(reconstructed, u, atol=1e-10)

def test_str_s0_35():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.75)
    s = str(g)
    assert 'PhXZ' in s
    assert '0.5' in s
    assert '0.25' in s
    assert '0.75' in s

def test_repr_s0_36():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.75)
    r = repr(g)
    assert 'PhasedXZGate' in r
    assert '0.5' in r
    assert '0.25' in r
    assert '0.75' in r

def test_json_roundtrip_s0_37():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.75)
    serialized = cirq.to_json(g)
    g2 = cirq.read_json(json_text=serialized)
    assert g == g2

def test_has_stabilizer_effect_identity_s0_38():
    g = PhasedXZGate(x_exponent=0.0, z_exponent=0.0, axis_phase_exponent=0.0)
    assert g._has_stabilizer_effect_()

def test_has_stabilizer_effect_x_s0_39():
    g = PhasedXZGate(x_exponent=1.0, z_exponent=0.0, axis_phase_exponent=0.0)
    assert g._has_stabilizer_effect_()

def test_has_stabilizer_effect_z_s0_40():
    g = PhasedXZGate(x_exponent=0.0, z_exponent=1.0, axis_phase_exponent=0.0)
    assert g._has_stabilizer_effect_()

def test_has_stabilizer_effect_sqrt_x_s0_41():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    assert g._has_stabilizer_effect_()

def test_has_stabilizer_effect_s_s0_42():
    g = PhasedXZGate(x_exponent=0.0, z_exponent=0.5, axis_phase_exponent=0.0)
    assert g._has_stabilizer_effect_()

def test_has_stabilizer_effect_h_s0_43():
    """H = PhasedXZ(x=1, z=0, a=0.5) up to phase."""
    g = PhasedXZGate(x_exponent=1.0, z_exponent=0.0, axis_phase_exponent=0.5)
    assert g._has_stabilizer_effect_()

def test_has_stabilizer_effect_non_clifford_s0_44():
    """T gate (x=0.25, z=0, a=0) is not Clifford."""
    g = PhasedXZGate(x_exponent=0.25, z_exponent=0.0, axis_phase_exponent=0.0)
    assert not g._has_stabilizer_effect_()

def test_has_stabilizer_effect_parameterized_s0_45():
    t = sympy.Symbol('t')
    g = PhasedXZGate(x_exponent=t, z_exponent=0.0, axis_phase_exponent=0.0)
    assert not g._has_stabilizer_effect_()

def test_canonical_clifford_identity_s0_46():
    g = PhasedXZGate(x_exponent=0.0, z_exponent=0.0, axis_phase_exponent=0.0)
    cc = g.canonical_clifford()
    assert cc is not None
    assert cc == g

def test_canonical_clifford_non_clifford_s0_47():
    g = PhasedXZGate(x_exponent=0.25, z_exponent=0.0, axis_phase_exponent=0.0)
    assert g.canonical_clifford() is None

def test_canonical_clifford_rounds_s0_48():
    """Slightly off Clifford params should still be detected."""
    g = PhasedXZGate(x_exponent=0.5 + 1e-10, z_exponent=0.0, axis_phase_exponent=0.0)
    cc = g.canonical_clifford()
    assert cc is not None
    assert cc.x_exponent == 0.5

def test_canonical_xza_mod_2_basic_s0_49():
    x, z, a = _canonical_xza_mod_2(0.5, 0.25, 0.75)
    assert x == 0.5
    assert z == 0.25
    assert a == 0.75

def test_canonical_xza_mod_2_negative_x_s0_50():
    x, z, a = _canonical_xza_mod_2(-0.5, 0.0, 0.0)
    assert x == 0.5
    assert a == pytest.approx(1.0)

def test_canonical_xza_mod_2_x_gt_1_s0_51():
    x, z, a = _canonical_xza_mod_2(1.5, 0.0, 0.0)
    assert x == 0.5
    assert a == pytest.approx(1.0)

def test_canonical_xza_mod_2_x_zero_s0_52():
    x, z, a = _canonical_xza_mod_2(0.0, 0.5, 0.75)
    assert x == 0.0
    assert a == 0.0

def test_canonical_xza_mod_2_x1_z_nonzero_s0_53():
    x, z, a = _canonical_xza_mod_2(1.0, 0.5, 0.0)
    assert x == 1.0
    assert z == 0.0
    assert a == pytest.approx(0.25)

def test_clifford_params_count_s0_54():
    params = _clifford_as_phasedzx_params()
    assert len(params) == 28

def test_clifford_params_contains_identity_s0_55():
    params = _clifford_as_phasedzx_params()
    assert (0.0, 0.0, 0.0) in params

def test_gate_applied_to_state_s0_56():
    """Apply PhasedXZ to |0> and verify the resulting state vector."""
    g = PhasedXZGate(x_exponent=1.0, z_exponent=0.0, axis_phase_exponent=0.0)
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit(g.on(q))
    result = cirq.Simulator(seed=42).simulate(circuit)
    state = result.final_state_vector
    expected = np.array([0, 1], dtype=complex)
    np.testing.assert_allclose(np.abs(state), np.abs(expected), atol=1e-10)

def test_gate_applied_to_state_sqrt_x_s0_57():
    """sqrt(X)|0> should give (|0> + i|1>) / sqrt(2) up to phase."""
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit(g.on(q))
    result = cirq.Simulator(seed=42).simulate(circuit)
    state = result.final_state_vector
    expected = np.array([0.5 + 0.5j, 0.5 - 0.5j])
    np.testing.assert_allclose(state, expected, atol=1e-10)

def test_zero_gate_s0_58():
    """All zeros should be identity."""
    g = PhasedXZGate(x_exponent=0.0, z_exponent=0.0, axis_phase_exponent=0.0)
    u = cirq.unitary(g)
    np.testing.assert_allclose(u, np.eye(2), atol=1e-12)

def test_large_exponents_s0_59():
    """Large exponents should still produce valid unitaries."""
    g = PhasedXZGate(x_exponent=10.5, z_exponent=-7.25, axis_phase_exponent=13.75)
    u = cirq.unitary(g)
    np.testing.assert_allclose(u @ u.conj().T, np.eye(2), atol=1e-10)

def test_sympy_exponent_not_resolved_s0_60():
    """Gate with sympy exponents should not have a unitary."""
    t = sympy.Symbol('t')
    g = PhasedXZGate(x_exponent=t, z_exponent=0.0, axis_phase_exponent=0.0)
    assert cirq.unitary(g, default=None) is None
    assert cirq.is_parameterized(g)

def test_resolve_all_params_s0_61():
    """Resolve all three parameters."""
    t, s, r = (sympy.Symbol('t'), sympy.Symbol('s'), sympy.Symbol('r'))
    g = PhasedXZGate(x_exponent=t, z_exponent=s, axis_phase_exponent=r)
    resolved = cirq.resolve_parameters(g, {'t': 0.5, 's': 0.25, 'r': 0.75})
    assert resolved.x_exponent == 0.5
    assert resolved.z_exponent == 0.25
    assert resolved.axis_phase_exponent == 0.75
    assert not cirq.is_parameterized(resolved)

def test_pauli_expansion_parameterized_returns_not_implemented_s0_62():
    t = sympy.Symbol('t')
    g = PhasedXZGate(x_exponent=t, z_exponent=0.0, axis_phase_exponent=0.0)
    assert cirq.pauli_expansion(g, default=None) is None

def test_json_dict_s0_63():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.75)
    d = g._json_dict_()
    assert d['x_exponent'] == 0.5
    assert d['z_exponent'] == 0.25
    assert d['axis_phase_exponent'] == 0.75

def test_compose_two_gates_s0_64():
    """Composing two PhasedXZ gates should match matrix multiplication."""
    g1 = PhasedXZGate(x_exponent=0.3, z_exponent=0.2, axis_phase_exponent=0.1)
    g2 = PhasedXZGate(x_exponent=0.7, z_exponent=0.4, axis_phase_exponent=0.6)
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit([g1.on(q), g2.on(q)])
    u_circuit = cirq.unitary(circuit)
    u1 = cirq.unitary(g1)
    u2 = cirq.unitary(g2)
    np.testing.assert_allclose(u_circuit, u2 @ u1, atol=1e-10)

# === Segment 1 ===
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate, _canonical_xza_mod_2, _clifford_as_phasedzx_params

def test_decompose_structure_s1_1():
    """Decomposition should contain Z, X, Z operations."""
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.75)
    q = cirq.LineQubit(0)
    ops_list = list(cirq.decompose(g.on(q)))
    assert len(ops_list) == 3
    for op in ops_list:
        assert isinstance(op, cirq.GateOperation)

def test_qasm_output_s1_2():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.75)
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit(g.on(q))
    qasm = cirq.qasm(circuit)
    assert 'u3(' in qasm

# === Segment 2 ===
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate, _canonical_xza_mod_2, _clifford_as_phasedzx_params

def test_unitary_determinant_one_s2_1():
    """PhasedXZGate is in U(2) but not necessarily SU(2); verify unitarity and |det|==1."""
    g = PhasedXZGate(x_exponent=0.3, z_exponent=0.7, axis_phase_exponent=0.4)
    u = cirq.unitary(g)
    np.testing.assert_allclose(u.conj().T @ u, np.eye(2), atol=1e-10)
    det = np.linalg.det(u)
    assert abs(abs(det) - 1.0) < 1e-10

# === Segment 3 ===
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate

def test_resolve_parameters_real_complex_z_exponent_s3_1():
    """Lines 251-252: z_exponent is a Real complex number (e.g. numpy float64) gets converted to float."""
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.3, axis_phase_exponent=0.2)
    z_val = np.float64(0.7)
    resolver = cirq.ParamResolver({'z': z_val})
    gate_with_sym_z = PhasedXZGate(x_exponent=0.5, z_exponent=sympy.Symbol('z'), axis_phase_exponent=0.2)
    resolved = cirq.resolve_parameters(gate_with_sym_z, resolver)
    assert isinstance(resolved.z_exponent, float)
    assert resolved.z_exponent == pytest.approx(0.7)
    assert resolved.x_exponent == 0.5
    assert resolved.axis_phase_exponent == 0.2

def test_resolve_parameters_complex_z_exponent_raises_s3_2():
    """Line 254: z_exponent is a non-real complex number raises ValueError."""
    gate_with_sym_z = PhasedXZGate(x_exponent=0.5, z_exponent=sympy.Symbol('z'), axis_phase_exponent=0.2)
    resolver = cirq.ParamResolver({'z': complex(1.0, 2.0)})
    with pytest.raises(ValueError, match='Complex exponent'):
        cirq.resolve_parameters(gate_with_sym_z, resolver)

def test_resolve_parameters_real_complex_x_exponent_s3_3():
    """Lines 256-257: x_exponent is a Real complex number gets converted to float."""
    gate_with_sym_x = PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=0.3, axis_phase_exponent=0.2)
    resolver = cirq.ParamResolver({'x': np.float64(0.9)})
    resolved = cirq.resolve_parameters(gate_with_sym_x, resolver)
    assert isinstance(resolved.x_exponent, float)
    assert resolved.x_exponent == pytest.approx(0.9)

def test_resolve_parameters_complex_x_exponent_raises_s3_4():
    """Line 259: x_exponent is a non-real complex number raises ValueError."""
    gate_with_sym_x = PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=0.3, axis_phase_exponent=0.2)
    resolver = cirq.ParamResolver({'x': complex(3.0, 1.0)})
    with pytest.raises(ValueError, match='Complex exponent'):
        cirq.resolve_parameters(gate_with_sym_x, resolver)

def test_resolve_parameters_real_complex_axis_phase_exponent_s3_5():
    """Lines 263-264: axis_phase_exponent is a Real complex number gets converted to float."""
    gate_with_sym_a = PhasedXZGate(x_exponent=0.5, z_exponent=0.3, axis_phase_exponent=sympy.Symbol('a'))
    resolver = cirq.ParamResolver({'a': np.float64(0.4)})
    resolved = cirq.resolve_parameters(gate_with_sym_a, resolver)
    assert isinstance(resolved.axis_phase_exponent, float)
    assert resolved.axis_phase_exponent == pytest.approx(0.4)

def test_resolve_parameters_complex_axis_phase_exponent_raises_s3_6():
    """Lines 266-267: axis_phase_exponent is a non-real complex number raises ValueError."""
    gate_with_sym_a = PhasedXZGate(x_exponent=0.5, z_exponent=0.3, axis_phase_exponent=sympy.Symbol('a'))
    resolver = cirq.ParamResolver({'a': complex(0.0, 5.0)})
    with pytest.raises(ValueError, match='Complex exponent'):
        cirq.resolve_parameters(gate_with_sym_a, resolver)

def test_resolve_parameters_all_three_complex_real_s3_7():
    """All three exponents are numpy float64 (Real complex) and get converted."""
    gate = PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=sympy.Symbol('z'), axis_phase_exponent=sympy.Symbol('a'))
    resolver = cirq.ParamResolver({'x': np.float64(0.1), 'z': np.float64(0.2), 'a': np.float64(0.3)})
    resolved = cirq.resolve_parameters(gate, resolver)
    assert isinstance(resolved.x_exponent, float)
    assert isinstance(resolved.z_exponent, float)
    assert isinstance(resolved.axis_phase_exponent, float)
    assert resolved.x_exponent == pytest.approx(0.1)
    assert resolved.z_exponent == pytest.approx(0.2)
    assert resolved.axis_phase_exponent == pytest.approx(0.3)

def test_canonical_x_gt_1_reflects_s3_8():
    """Lines 106-107: x > 1.0 triggers x = 2 - x and a += 1."""
    gate = PhasedXZGate(x_exponent=1.5, z_exponent=0.0, axis_phase_exponent=0.0)
    canonical = gate._canonical()
    assert canonical.x_exponent == pytest.approx(0.5)
    assert canonical.axis_phase_exponent == pytest.approx(1.0)
    assert canonical.z_exponent == pytest.approx(0.0)

def test_canonical_x_gt_1_with_nonzero_a_s3_9():
    """Lines 106-107 with non-zero axis_phase_exponent."""
    gate = PhasedXZGate(x_exponent=1.3, z_exponent=0.0, axis_phase_exponent=0.5)
    canonical = gate._canonical()
    assert canonical.x_exponent == pytest.approx(0.7)
    assert canonical.axis_phase_exponent == pytest.approx(-0.5)

def test_canonical_z_gt_1_subtracts_2_s3_10():
    """Line 118: z > 1.0 after mod 2 triggers z -= 2."""
    gate = PhasedXZGate(x_exponent=0.0, z_exponent=1.5, axis_phase_exponent=0.0)
    canonical = gate._canonical()
    assert canonical.z_exponent == pytest.approx(-0.5)

def test_canonical_a_gt_1_subtracts_2_s3_11():
    """Line 124: a > 1.0 after mod 2 triggers a -= 2."""
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=1.5)
    canonical = gate._canonical()
    assert canonical.axis_phase_exponent == pytest.approx(-0.5)

def test_canonical_x_zero_resets_a_s3_12():
    """Line 104: when x == 0, a is set to 0."""
    gate = PhasedXZGate(x_exponent=0.0, z_exponent=0.3, axis_phase_exponent=0.7)
    canonical = gate._canonical()
    assert canonical.x_exponent == pytest.approx(0.0)
    assert canonical.axis_phase_exponent == pytest.approx(0.0)
    assert canonical.z_exponent == pytest.approx(0.3)

def test_canonical_x_1_with_nonzero_z_s3_13():
    """Lines 110-112: x == 1 and z != 0 causes a += z/2, z = 0."""
    gate = PhasedXZGate(x_exponent=1.0, z_exponent=0.4, axis_phase_exponent=0.2)
    canonical = gate._canonical()
    assert canonical.x_exponent == pytest.approx(1.0)
    assert canonical.z_exponent == pytest.approx(0.0)
    assert canonical.axis_phase_exponent == pytest.approx(0.4)

def test_value_equality_values_parameterized_s3_14():
    """Line 144: parameterized gate returns raw exponents without canonicalization."""
    x_sym = sympy.Symbol('x')
    z_sym = sympy.Symbol('z')
    a_sym = sympy.Symbol('a')
    gate = PhasedXZGate(x_exponent=x_sym, z_exponent=z_sym, axis_phase_exponent=a_sym)
    vals = gate._value_equality_values_()
    assert vals == (x_sym, z_sym, a_sym)
    assert not isinstance(vals[0], cirq.PeriodicValue)

def test_value_equality_values_non_parameterized_s3_15():
    """Non-parameterized gate returns PeriodicValue-wrapped canonical exponents."""
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.3, axis_phase_exponent=0.2)
    vals = gate._value_equality_values_()
    assert len(vals) == 3
    assert isinstance(vals[0], cirq.PeriodicValue)
    assert isinstance(vals[1], cirq.PeriodicValue)
    assert isinstance(vals[2], cirq.PeriodicValue)
    assert vals[0].period == 2
    assert vals[1].period == 2
    assert vals[2].period == 2

def test_resolve_parameters_mixed_types_s3_16():
    """Mix of float, sympy symbol resolved to int-like, and numpy float."""
    gate = PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=0.1, axis_phase_exponent=sympy.Symbol('a'))
    resolver = cirq.ParamResolver({'x': np.float64(0.8), 'a': np.float64(0.6)})
    resolved = cirq.resolve_parameters(gate, resolver)
    assert isinstance(resolved.x_exponent, float)
    assert isinstance(resolved.axis_phase_exponent, float)
    assert resolved.z_exponent == 0.1
    np.testing.assert_allclose(cirq.unitary(resolved), cirq.unitary(PhasedXZGate(x_exponent=0.8, z_exponent=0.1, axis_phase_exponent=0.6)), atol=1e-10)

def test_canonical_complex_scenario_s3_17():
    """Test canonical with x negative, x > 1, z > 1, a > 1 all at once."""
    gate = PhasedXZGate(x_exponent=-1.5, z_exponent=1.8, axis_phase_exponent=1.9)
    canonical = gate._canonical()
    np.testing.assert_allclose(cirq.unitary(gate), cirq.unitary(canonical), atol=1e-10)
    assert canonical.x_exponent == pytest.approx(0.5)
    assert canonical.z_exponent == pytest.approx(-0.2)
    assert canonical.axis_phase_exponent == pytest.approx(-0.1)

# === Segment 4 ===
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate, _canonical_xza_mod_2, _clifford_as_phasedzx_params

def test_qsc_r1_pauli_expansion_nonzero_imaginary_x_y_z_s4_1():
    """
    [PCV-COLLAPSED] L295-297: Exercise _pauli_expansion_ with non-trivial parameters
    so that X, Y, Z coefficients have nonzero imaginary parts.
    Uses x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19 (incommensurate angles).
    """
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    pe = gate._pauli_expansion_()
    x_angle = np.pi * 0.37 / 2
    z_angle = np.pi * 0.73 / 2
    axis_angle = np.pi * 0.19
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
    assert abs(pe['X'].imag) > 1e-06, f"X coeff imag part collapsed: {pe['X'].imag}"
    assert abs(pe['Y'].imag) > 1e-06, f"Y coeff imag part collapsed: {pe['Y'].imag}"
    assert abs(pe['Z'].imag) > 1e-06, f"Z coeff imag part collapsed: {pe['Z'].imag}"

def test_qsc_r1_pauli_expansion_all_keys_exact_values_s4_2():
    """
    [TDS-UNEXERCISED-KEYS] L293: Invoke public API to exercise EVERY key
    ('I', 'X', 'Y', 'Z') and assert exact matrix/phase/gate semantics.
    Uses a second set of parameters to provide independent coverage.
    """
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.75)
    pe = gate._pauli_expansion_()
    x_angle = np.pi * 0.5 / 2
    z_angle = np.pi * 0.25 / 2
    axis_angle = np.pi * 0.75
    phase = np.exp(1j * (x_angle + z_angle))
    cx = np.cos(x_angle)
    sx = np.sin(x_angle)
    exp_I = phase * cx * np.cos(z_angle)
    exp_X = -1j * phase * sx * np.cos(z_angle + axis_angle)
    exp_Y = -1j * phase * sx * np.sin(z_angle + axis_angle)
    exp_Z = -1j * phase * cx * np.sin(z_angle)
    np.testing.assert_allclose(pe['I'], exp_I, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(pe['X'], exp_X, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(pe['Y'], exp_Y, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(pe['Z'], exp_Z, rtol=1e-12, atol=1e-14)
    I_mat = np.eye(2, dtype=complex)
    X_mat = np.array([[0, 1], [1, 0]], dtype=complex)
    Y_mat = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z_mat = np.array([[1, 0], [0, -1]], dtype=complex)
    U_reconstructed = pe['I'] * I_mat + pe['X'] * X_mat + pe['Y'] * Y_mat + pe['Z'] * Z_mat
    U_actual = cirq.unitary(gate)
    np.testing.assert_allclose(U_reconstructed, U_actual, rtol=1e-10, atol=1e-12)

def test_qsc_r1_pauli_expansion_imaginary_nonzero_with_complex_phase_s4_3():
    """
    [PCV-COLLAPSED] Additional test: use parameters that produce a complex phase
    with significant imaginary component in the overall phase factor, ensuring
    X, Y, Z coefficients have nonzero imaginary parts.
    """
    gate = PhasedXZGate(x_exponent=0.3, z_exponent=0.6, axis_phase_exponent=0.4)
    pe = gate._pauli_expansion_()
    x_angle = np.pi * 0.3 / 2
    z_angle = np.pi * 0.6 / 2
    axis_angle = np.pi * 0.4
    phase = np.exp(1j * (x_angle + z_angle))
    cx = np.cos(x_angle)
    sx = np.sin(x_angle)
    exp_X = -1j * phase * sx * np.cos(z_angle + axis_angle)
    exp_Y = -1j * phase * sx * np.sin(z_angle + axis_angle)
    exp_Z = -1j * phase * cx * np.sin(z_angle)
    assert abs(pe['X'].imag) > 0.01, f"X imag too small: {pe['X'].imag}"
    assert abs(pe['Y'].imag) > 0.01, f"Y imag too small: {pe['Y'].imag}"
    assert abs(pe['Z'].imag) > 0.01, f"Z imag too small: {pe['Z'].imag}"
    np.testing.assert_allclose(pe['X'], exp_X, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(pe['Y'], exp_Y, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(pe['Z'], exp_Z, rtol=1e-12, atol=1e-14)

def test_qsc_r1_pauli_expansion_parameterized_returns_not_implemented_s4_4():
    """When gate is parameterized, _pauli_expansion_ returns NotImplemented."""
    t = sympy.Symbol('t')
    gate = PhasedXZGate(x_exponent=t, z_exponent=0.5, axis_phase_exponent=0.0)
    result = gate._pauli_expansion_()
    assert result is NotImplemented

def test_qsc_r1_unitary_exact_values_nontrivial_params_s4_5():
    """
    Verify _unitary_ produces exact expected matrix for non-trivial parameters.
    Uses x=0.37, z=0.73, a=0.19 to exercise the general (non-half-integer) branch.
    """
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    U = cirq.unitary(gate)
    a = 0.19
    x = 0.37
    z = 0.73
    cpxh = 1j ** x
    ucx = cpxh * cpxh.real
    usx = -1j * cpxh * cpxh.imag
    U_expected = np.array([[ucx, usx * 1j ** (-2 * a)], [usx * 1j ** (2 * (z + a)), ucx * 1j ** (2 * z)]])
    np.testing.assert_allclose(U, U_expected, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(U @ U.conj().T, np.eye(2), rtol=1e-12, atol=1e-14)

def test_qsc_r1_unitary_half_integer_x_exponent_s4_6():
    """
    Verify _unitary_ for x_exponent = 0.5 (half-integer branch, L198-200).
    """
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.75)
    U = cirq.unitary(gate)
    a = 0.75
    z = 0.25
    ucx = 0.5 + 0.5j
    usx = 0.5 - 0.5j
    U_expected = np.array([[ucx, usx * 1j ** (-2 * a)], [usx * 1j ** (2 * (z + a)), ucx * 1j ** (2 * z)]])
    np.testing.assert_allclose(U, U_expected, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(U @ U.conj().T, np.eye(2), rtol=1e-12, atol=1e-14)

def test_qsc_r1_dag_inverse_nontrivial_s4_7():
    """
    [AIC-COLLAPSED] Test __pow__(-1) (inverse/dag) with non-trivial parameters
    so the result is strictly different from the original gate.
    """
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    inv_gate = gate ** (-1)
    assert inv_gate.x_exponent == -0.37
    assert inv_gate.z_exponent == -0.73
    assert inv_gate.axis_phase_exponent == 0.73 + 0.19
    U = cirq.unitary(gate)
    U_inv = cirq.unitary(inv_gate)
    product = U @ U_inv
    phase = product[0, 0]
    np.testing.assert_allclose(product / phase, np.eye(2), rtol=1e-10, atol=1e-12)

def test_qsc_r1_dag_roundtrip_s4_8():
    """
    [O3] Involution: gate ** -1 ** -1 should recover original gate (up to equivalence).
    """
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    inv_inv = (gate ** (-1)) ** (-1)
    U = cirq.unitary(gate)
    U_inv_inv = cirq.unitary(inv_inv)
    overlap = np.trace(U.conj().T @ U_inv_inv) / 2
    np.testing.assert_allclose(abs(overlap), 1.0, rtol=1e-10, atol=1e-12)

def test_qsc_r1_conjugate_transpose_action_s4_9():
    """
    [AIC-COLLAPSED] Test that conjugate transpose (dag) of unitary is distinct
    from the original for non-self-inverse gates.
    """
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    U = cirq.unitary(gate)
    U_dag = U.conj().T
    assert not np.allclose(U, U_dag, atol=1e-06), 'Gate should not be self-inverse'
    np.testing.assert_allclose(U_dag @ U, np.eye(2), rtol=1e-10, atol=1e-12)

def test_qsc_r1_from_matrix_roundtrip_s4_10():
    """
    [O3] from_matrix round-trip: construct gate from unitary matrix, verify
    the reconstructed unitary matches.
    """
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    U = cirq.unitary(gate)
    gate2 = PhasedXZGate.from_matrix(U)
    U2 = cirq.unitary(gate2)
    overlap = np.trace(U.conj().T @ U2) / 2
    np.testing.assert_allclose(abs(overlap), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_from_zyz_angles_roundtrip_s4_11():
    """
    [O3] from_zyz_angles round-trip with non-trivial angles.
    """
    z0_rad = 0.37
    y_rad = 0.73
    z1_rad = 0.19
    gate = PhasedXZGate.from_zyz_angles(z0_rad, y_rad, z1_rad)
    U = cirq.unitary(gate)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    from scipy.linalg import expm
    U_ref = expm(-1j * z1_rad / 2 * Z) @ expm(-1j * y_rad / 2 * Y) @ expm(-1j * z0_rad / 2 * Z)
    overlap = np.trace(U.conj().T @ U_ref) / 2
    np.testing.assert_allclose(abs(overlap), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_decompose_matches_unitary_s4_12():
    """
    [O1] Verify decomposition circuit produces the same unitary as _unitary_.
    """
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit(gate.on(q))
    U_circuit = cirq.unitary(circuit)
    U_direct = cirq.unitary(gate)
    np.testing.assert_allclose(U_circuit, U_direct, rtol=1e-10, atol=1e-12)

def test_qsc_r1_phase_by_shifts_axis_phase_s4_13():
    """
    Verify _phase_by_ correctly shifts axis_phase_exponent by 2*phase_turns.
    """
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    shifted = gate._phase_by_(0.25, 0)
    assert shifted.x_exponent == 0.37
    assert shifted.z_exponent == 0.73
    assert shifted.axis_phase_exponent == pytest.approx(0.19 + 0.5)

def test_qsc_r1_with_z_exponent_s4_14():
    """
    Verify with_z_exponent creates new gate with only z_exponent changed.
    """
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    new_gate = gate.with_z_exponent(0.5)
    assert new_gate.x_exponent == 0.37
    assert new_gate.z_exponent == 0.5
    assert new_gate.axis_phase_exponent == 0.19

def test_qsc_r1_canonical_clifford_hadamard_s4_15():
    """
    Verify canonical_clifford for a known Clifford gate (Hadamard-like).
    x=1, z=0, a=0.25 should be a Clifford gate.
    """
    gate = PhasedXZGate(x_exponent=1.0, z_exponent=0.0, axis_phase_exponent=0.25)
    cc = gate.canonical_clifford()
    assert cc is not None
    U = cirq.unitary(gate)
    U_cc = cirq.unitary(cc)
    overlap = np.trace(U.conj().T @ U_cc) / 2
    np.testing.assert_allclose(abs(overlap), 1.0, rtol=1e-10, atol=1e-12)

def test_qsc_r1_canonical_clifford_non_clifford_s4_16():
    """
    Verify canonical_clifford returns None for non-Clifford gates.
    """
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    cc = gate.canonical_clifford()
    assert cc is None

def test_qsc_r1_has_stabilizer_effect_clifford_s4_17():
    """
    Verify _has_stabilizer_effect_ returns True for Clifford gates.
    """
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    assert gate._has_stabilizer_effect_() is True

def test_qsc_r1_has_stabilizer_effect_non_clifford_s4_18():
    """
    Verify _has_stabilizer_effect_ returns False for non-Clifford gates.
    """
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    assert gate._has_stabilizer_effect_() is False

def test_qsc_r1_canonical_xza_mod_2_basic_s4_19():
    """
    Test _canonical_xza_mod_2 with various inputs.
    """
    x, z, a = _canonical_xza_mod_2(-0.5, 0.3, 0.1)
    assert x == pytest.approx(0.5)
    assert a == pytest.approx(1.1)
    x, z, a = _canonical_xza_mod_2(1.5, 0.3, 0.1)
    assert x == pytest.approx(0.5)
    assert a == pytest.approx(1.1)
    x, z, a = _canonical_xza_mod_2(0.0, 0.5, 0.7)
    assert x == pytest.approx(0.0)
    assert a == pytest.approx(0.0)
    x, z, a = _canonical_xza_mod_2(1.0, 0.5, 0.0)
    assert x == pytest.approx(1.0)
    assert z == pytest.approx(0.0)
    assert a == pytest.approx(0.25)

def test_qsc_r1_clifford_params_set_s4_20():
    """
    Verify _clifford_as_phasedzx_params returns expected frozenset.
    """
    params = _clifford_as_phasedzx_params()
    assert isinstance(params, frozenset)
    assert (0.0, 0.0, 0.0) in params
    assert (0.5, 0.0, 0.0) in params
    assert (1.0, 0.0, 0.25) in params
    assert len(params) == 28

def test_qsc_r1_parameterized_gate_s4_21():
    """
    Test parameterized gate behavior: _is_parameterized_, _parameter_names_,
    _resolve_parameters_, and _has_unitary_.
    """
    t = sympy.Symbol('t')
    gate = PhasedXZGate(x_exponent=t, z_exponent=0.5, axis_phase_exponent=0.0)
    assert gate._is_parameterized_() is True
    assert gate._has_unitary_() is False
    assert cirq.unitary(gate, default=None) is None
    assert 't' in gate._parameter_names_()
    resolver = cirq.ParamResolver({'t': 0.37})
    resolved = cirq.resolve_parameters(gate, resolver)
    assert resolved.x_exponent == 0.37
    assert resolved.z_exponent == 0.5
    assert resolved.axis_phase_exponent == 0.0
    assert resolved._is_parameterized_() is False

def test_qsc_r1_resolve_parameters_complex_exponent_raises_s4_22():
    """
    Test that resolving to a complex (non-real) exponent raises ValueError.
    """
    t = sympy.Symbol('t')
    gate = PhasedXZGate(x_exponent=t, z_exponent=0.5, axis_phase_exponent=0.0)
    resolver = cirq.ParamResolver({'t': complex(1, 2)})
    with pytest.raises(ValueError, match='Complex exponent'):
        cirq.resolve_parameters(gate, resolver)

def test_qsc_r1_circuit_diagram_info_s4_23():
    """
    Test circuit diagram info string generation.
    """
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    info = cirq.circuit_diagram_info(gate)
    assert 'PhXZ' in info.wire_symbols[0]
    assert '0.37' in info.wire_symbols[0]
    assert '0.73' in info.wire_symbols[0]
    assert '0.19' in info.wire_symbols[0]

def test_qsc_r1_repr_roundtrip_s4_24():
    """
    Test repr produces valid Python that reconstructs the gate.
    """
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    r = repr(gate)
    gate2 = eval(r)
    assert gate2.x_exponent == gate.x_exponent
    assert gate2.z_exponent == gate.z_exponent
    assert gate2.axis_phase_exponent == gate.axis_phase_exponent

def test_qsc_r1_pauli_expansion_reconstructs_unitary_multiple_params_s4_25():
    """
    [O1] For multiple parameter sets, verify Pauli expansion reconstructs unitary.
    """
    test_cases = [(0.37, 0.73, 0.19), (0.5, 0.25, 0.75), (0.1, 0.9, 0.3), (0.8, 0.4, 0.6)]
    for x, z, a in test_cases:
        gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
        pe = gate._pauli_expansion_()
        I_mat = np.eye(2, dtype=complex)
        X_mat = np.array([[0, 1], [1, 0]], dtype=complex)
        Y_mat = np.array([[0, -1j], [1j, 0]], dtype=complex)
        Z_mat = np.array([[1, 0], [0, -1]], dtype=complex)
        U_reconstructed = pe['I'] * I_mat + pe['X'] * X_mat + pe['Y'] * Y_mat + pe['Z'] * Z_mat
        U_actual = cirq.unitary(gate)
        np.testing.assert_allclose(U_reconstructed, U_actual, rtol=1e-10, atol=1e-12, err_msg=f'Failed for x={x}, z={z}, a={a}')

def test_qsc_r1_pauli_expansion_exact_values_independent_verification_s4_26():
    """
    [O1] Independently verify Pauli expansion coefficients using a different
    parameter set and cross-check against unitary matrix elements.
    """
    x_exp, z_exp, a_exp = (0.23, 0.61, 0.47)
    gate = PhasedXZGate(x_exponent=x_exp, z_exponent=z_exp, axis_phase_exponent=a_exp)
    pe = gate._pauli_expansion_()
    U = cirq.unitary(gate)
    I_mat = np.eye(2, dtype=complex)
    X_mat = np.array([[0, 1], [1, 0]], dtype=complex)
    Y_mat = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z_mat = np.array([[1, 0], [0, -1]], dtype=complex)
    coeff_I = np.trace(I_mat @ U) / 2
    coeff_X = np.trace(X_mat @ U) / 2
    coeff_Y = np.trace(Y_mat @ U) / 2
    coeff_Z = np.trace(Z_mat @ U) / 2
    np.testing.assert_allclose(pe['I'], coeff_I, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(pe['X'], coeff_X, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(pe['Y'], coeff_Y, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(pe['Z'], coeff_Z, rtol=1e-10, atol=1e-12)

def test_qsc_r1_pow_1_returns_self_s4_27():
    """gate ** 1 should return self."""
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    assert gate ** 1 is gate

def test_qsc_r1_str_method_s4_28():
    """Test __str__ method."""
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    s = str(gate)
    assert 'PhXZ' in s

def test_qsc_r1_num_qubits_s4_29():
    """Test _num_qubits_ returns 1."""
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    assert gate._num_qubits_() == 1
    assert cirq.num_qubits(gate) == 1

def test_qsc_r1_qid_shape_s4_30():
    """Test qid shape is (2,)."""
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    assert cirq.qid_shape(gate) == (2,)

def test_qsc_r1_value_equality_s4_31():
    """Test value equality for equivalent gates."""
    gate1 = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    gate2 = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    assert gate1 == gate2
    gate3 = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    assert gate1 != gate3

def test_qsc_r1_from_zyz_exponents_s4_32():
    """Test from_zyz_exponents class method."""
    gate = PhasedXZGate.from_zyz_exponents(z0=0.1, y=0.5, z1=0.2)
    assert gate.axis_phase_exponent == pytest.approx(0.4)
    assert gate.x_exponent == pytest.approx(0.5)
    assert gate.z_exponent == pytest.approx(0.3)

def test_qsc_r1_pauli_expansion_identity_gate_s4_33():
    """
    [TDS-UNEXERCISED-KEYS] Test Pauli expansion for identity gate (x=0, z=0, a=0).
    Should give I coefficient = 1, X=Y=Z=0.
    """
    gate = PhasedXZGate(x_exponent=0.0, z_exponent=0.0, axis_phase_exponent=0.0)
    pe = gate._pauli_expansion_()
    np.testing.assert_allclose(pe['I'], 1.0 + 0j, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(pe['X'], 0j, atol=1e-14)
    np.testing.assert_allclose(pe['Y'], 0j, atol=1e-14)
    np.testing.assert_allclose(pe['Z'], 0j, atol=1e-14)

def test_qsc_r1_pauli_expansion_x_gate_s4_34():
    """
    [TDS-UNEXERCISED-KEYS] Test Pauli expansion for X gate (x=1, z=0, a=0).
    X gate: U = [[0,1],[1,0]], Pauli expansion should be just 'X': 1.
    """
    gate = PhasedXZGate(x_exponent=1.0, z_exponent=0.0, axis_phase_exponent=0.0)
    pe = gate._pauli_expansion_()
    np.testing.assert_allclose(pe['I'], 0j, atol=1e-14)
    np.testing.assert_allclose(pe['X'], 1.0 + 0j, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(pe['Y'], 0j, atol=1e-14)
    np.testing.assert_allclose(pe['Z'], 0j, atol=1e-14)

def test_qsc_r1_pauli_expansion_z_gate_s4_35():
    """
    [TDS-UNEXERCISED-KEYS] Test Pauli expansion for Z gate (x=0, z=1, a=0).
    Z gate: U = [[1,0],[0,-1]], Pauli expansion should be just 'Z': -1j * ... 
    Actually Z = exp(i*pi/2 * Z) up to phase... Let's compute directly.
    """
    gate = PhasedXZGate(x_exponent=0.0, z_exponent=1.0, axis_phase_exponent=0.0)
    pe = gate._pauli_expansion_()
    np.testing.assert_allclose(pe['I'], 0j, atol=1e-14)
    np.testing.assert_allclose(pe['X'], 0j, atol=1e-14)
    np.testing.assert_allclose(pe['Y'], 0j, atol=1e-14)
    np.testing.assert_allclose(pe['Z'], 1.0 + 0j, rtol=1e-12, atol=1e-14)

def test_qsc_r1_pauli_expansion_sqrt_x_gate_s4_36():
    """
    [TDS-UNEXERCISED-KEYS] Test Pauli expansion for sqrt(X) gate (x=0.5, z=0, a=0).
    """
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    pe = gate._pauli_expansion_()
    x_angle = np.pi * 0.5 / 2
    z_angle = 0.0
    axis_angle = 0.0
    phase = np.exp(1j * (x_angle + z_angle))
    cx = np.cos(x_angle)
    sx = np.sin(x_angle)
    exp_I = phase * cx * np.cos(z_angle)
    exp_X = -1j * phase * sx * np.cos(z_angle + axis_angle)
    exp_Y = -1j * phase * sx * np.sin(z_angle + axis_angle)
    exp_Z = -1j * phase * cx * np.sin(z_angle)
    np.testing.assert_allclose(pe['I'], exp_I, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(pe['X'], exp_X, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(pe['Y'], exp_Y, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(pe['Z'], exp_Z, rtol=1e-12, atol=1e-14)
    U = cirq.unitary(gate)
    I_mat = np.eye(2, dtype=complex)
    X_mat = np.array([[0, 1], [1, 0]], dtype=complex)
    Y_mat = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z_mat = np.array([[1, 0], [0, -1]], dtype=complex)
    U_recon = pe['I'] * I_mat + pe['X'] * X_mat + pe['Y'] * Y_mat + pe['Z'] * Z_mat
    np.testing.assert_allclose(U_recon, U, rtol=1e-10, atol=1e-12)

def test_qsc_r1_decompose_structure_s4_37():
    """
    Verify decomposition yields Z^(-a), X^x, Z^(a+z) in order.
    """
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    q = cirq.LineQubit(0)
    decomposed = list(cirq.decompose(gate.on(q)))
    assert len(decomposed) == 3
    assert isinstance(decomposed[0].gate, cirq.ZPowGate)
    assert decomposed[0].gate.exponent == pytest.approx(-0.19)
    assert isinstance(decomposed[1].gate, cirq.XPowGate)
    assert decomposed[1].gate.exponent == pytest.approx(0.37)
    assert isinstance(decomposed[2].gate, cirq.ZPowGate)
    assert decomposed[2].gate.exponent == pytest.approx(0.92)

def test_qsc_r1_unitary_half_integer_x_odd_floor_s4_38():
    """
    Verify _unitary_ for x_exponent = 1.5 (half-integer with odd floor).
    floor(1.5) = 1, so (-1)^1 = -1, ucx = 0.5 - 0.5j.
    """
    gate = PhasedXZGate(x_exponent=1.5, z_exponent=0.3, axis_phase_exponent=0.7)
    U = cirq.unitary(gate)
    import math
    a = 0.7
    x = 1.5
    z = 0.3
    ucx = 0.5 + 0.5j * (-1) ** math.floor(x)
    usx = ucx.conjugate()
    U_expected = np.array([[ucx, usx * 1j ** (-2 * a)], [usx * 1j ** (2 * (z + a)), ucx * 1j ** (2 * z)]])
    np.testing.assert_allclose(U, U_expected, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(U @ U.conj().T, np.eye(2), rtol=1e-12, atol=1e-14)

def test_qsc_r1_pauli_expansion_z_coeff_nonzero_imag_s4_39():
    """
    [PCV-COLLAPSED] L297 specifically: ensure Z coefficient has nonzero imaginary part.
    Use parameters where sin(z_angle) is nonzero and phase has complex component.
    """
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    pe = gate._pauli_expansion_()
    z_coeff = pe['Z']
    assert abs(z_coeff.imag) > 0.01, f'Z coeff imag part is {z_coeff.imag}, expected nonzero'
    assert abs(z_coeff.real) > 0.01 or abs(z_coeff.imag) > 0.01

def test_qsc_r1_pauli_expansion_y_coeff_nonzero_imag_s4_40():
    """
    [PCV-COLLAPSED] L296 specifically: ensure Y coefficient has nonzero imaginary part.
    """
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    pe = gate._pauli_expansion_()
    y_coeff = pe['Y']
    assert abs(y_coeff.imag) > 0.01, f'Y coeff imag part is {y_coeff.imag}, expected nonzero'

def test_qsc_r1_pauli_expansion_x_coeff_nonzero_imag_s4_41():
    """
    [PCV-COLLAPSED] L295 specifically: ensure X coefficient has nonzero imaginary part.
    """
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    pe = gate._pauli_expansion_()
    x_coeff = pe['X']
    assert abs(x_coeff.imag) > 0.01, f'X coeff imag part is {x_coeff.imag}, expected nonzero'

# === Segment 5 ===
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate, _canonical_xza_mod_2, _clifford_as_phasedzx_params

def test_qsc_r1_qasm_output_s5_1():
    """
    Test QASM output generation for a non-trivial gate.
    """
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit(gate.on(q))
    qasm = cirq.qasm(circuit)
    qasm_lower = qasm.lower()
    assert 'u(' in qasm_lower or 'u3(' in qasm_lower or 'rx' in qasm_lower or ('rz' in qasm_lower)

def test_qsc_r1_json_roundtrip_s5_2():
    """
    Test JSON serialization round-trip.
    """
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    json_str = cirq.to_json(gate)
    gate2 = cirq.read_json(json_text=json_str)
    assert gate2.x_exponent == pytest.approx(0.37)
    assert gate2.z_exponent == pytest.approx(0.73)
    assert gate2.axis_phase_exponent == pytest.approx(0.19)

def test_qsc_r1_pauli_expansion_imaginary_parts_nonzero_multiple_params_s5_3():
    """
    Verify X, Y, Z coefficients have nonzero imaginary parts
    for parameter sets where the Pauli expansion genuinely has imaginary components.
    """
    test_cases = [(0.37, 0.73, 0.19), (0.3, 0.6, 0.4)]
    for x, z, a in test_cases:
        gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
        pe = gate._pauli_expansion_()
        has_imag = abs(pe['X'].imag) > 1e-06 or abs(pe['Y'].imag) > 1e-06 or abs(pe['Z'].imag) > 1e-06
        assert has_imag, f"No imaginary parts in Pauli expansion for x={x}, z={z}, a={a}: X={pe['X']}, Y={pe['Y']}, Z={pe['Z']}"

def test_qsc_r1_pow_other_returns_not_implemented_s5_4():
    """gate ** 0.5 should raise TypeError since PhasedXZGate does not support pow."""
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    with pytest.raises(TypeError):
        gate ** 0.5

# === Segment 6 ===
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate, _canonical_xza_mod_2, _clifford_as_phasedzx_params

def test_qsc_r2_pauli_expansion_all_four_keys_exact_s6_1():
    """TDS: Exercise all four keys ('I','X','Y','Z') in _pauli_expansion_ with exact values."""
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    pe = gate._pauli_expansion_()
    x_angle = np.pi * 0.37 / 2
    z_angle = np.pi * 0.73 / 2
    axis_angle = np.pi * 0.19
    phase = np.exp(1j * (x_angle + z_angle))
    cx = np.cos(x_angle)
    sx = np.sin(x_angle)
    expected_I = phase * cx * np.cos(z_angle)
    expected_X = -1j * phase * sx * np.cos(z_angle + axis_angle)
    expected_Y = -1j * phase * sx * np.sin(z_angle + axis_angle)
    expected_Z = -1j * phase * cx * np.sin(z_angle)
    assert 'I' in pe
    assert 'X' in pe
    assert 'Y' in pe
    assert 'Z' in pe
    np.testing.assert_allclose(pe['I'], expected_I, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(pe['X'], expected_X, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(pe['Y'], expected_Y, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(pe['Z'], expected_Z, rtol=1e-12, atol=1e-14)

def test_qsc_r2_pauli_expansion_identity_gate_s6_2():
    """TDS: Identity gate (x=0,z=0,a=0) should give Pauli expansion = I with coeff 1."""
    gate = PhasedXZGate(x_exponent=0.0, z_exponent=0.0, axis_phase_exponent=0.0)
    pe = gate._pauli_expansion_()
    np.testing.assert_allclose(pe['I'], 1.0 + 0j, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(pe['X'], 0.0 + 0j, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(pe['Y'], 0.0 + 0j, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(pe['Z'], 0.0 + 0j, rtol=1e-12, atol=1e-14)

def test_qsc_r2_pauli_expansion_parameterized_returns_not_implemented_s6_3():
    """Boundary: parameterized gate should return NotImplemented from _pauli_expansion_."""
    t = sympy.Symbol('t')
    gate = PhasedXZGate(x_exponent=t, z_exponent=0.5, axis_phase_exponent=0.0)
    result = gate._pauli_expansion_()
    assert result is NotImplemented

def test_qsc_r2_resolve_parameters_real_complex_z_exponent_s6_4():
    """Cover line 252: z_exponent is a complex number that is Real (e.g., numpy float64)."""
    z_val = np.float64(0.73)
    x_val = 0.5
    a_val = 0.25
    gate = PhasedXZGate(x_exponent=x_val, z_exponent=z_val, axis_phase_exponent=a_val)
    resolver = cirq.ParamResolver({})
    resolved = gate._resolve_parameters_(resolver, recursive=False)
    assert isinstance(resolved.z_exponent, float)
    np.testing.assert_allclose(resolved.z_exponent, 0.73, rtol=1e-12)
    np.testing.assert_allclose(resolved.x_exponent, 0.5, rtol=1e-12)
    np.testing.assert_allclose(resolved.axis_phase_exponent, 0.25, rtol=1e-12)

def test_qsc_r2_resolve_parameters_real_complex_x_exponent_s6_5():
    """Cover line 257: x_exponent is a complex number that is Real."""
    x_val = np.float64(0.37)
    gate = PhasedXZGate(x_exponent=x_val, z_exponent=0.5, axis_phase_exponent=0.25)
    resolver = cirq.ParamResolver({})
    resolved = gate._resolve_parameters_(resolver, recursive=False)
    assert isinstance(resolved.x_exponent, float)
    np.testing.assert_allclose(resolved.x_exponent, 0.37, rtol=1e-12)

def test_qsc_r2_resolve_parameters_real_complex_axis_phase_exponent_s6_6():
    """Cover line 264: axis_phase_exponent is a complex number that is Real."""
    a_val = np.float64(0.19)
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.5, axis_phase_exponent=a_val)
    resolver = cirq.ParamResolver({})
    resolved = gate._resolve_parameters_(resolver, recursive=False)
    assert isinstance(resolved.axis_phase_exponent, float)
    np.testing.assert_allclose(resolved.axis_phase_exponent, 0.19, rtol=1e-12)

def test_qsc_r2_resolve_parameters_complex_z_raises_s6_7():
    """Boundary: complex (non-real) z_exponent should raise ValueError."""
    t = sympy.Symbol('t')
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=t, axis_phase_exponent=0.25)
    resolver = cirq.ParamResolver({t: complex(1.0, 2.0)})
    with pytest.raises(ValueError, match='Complex exponent'):
        gate._resolve_parameters_(resolver, recursive=False)

def test_qsc_r2_resolve_parameters_complex_x_raises_s6_8():
    """Boundary: complex (non-real) x_exponent should raise ValueError."""
    t = sympy.Symbol('t')
    gate = PhasedXZGate(x_exponent=t, z_exponent=0.5, axis_phase_exponent=0.25)
    resolver = cirq.ParamResolver({t: complex(3.0, 4.0)})
    with pytest.raises(ValueError, match='Complex exponent'):
        gate._resolve_parameters_(resolver, recursive=False)

def test_qsc_r2_resolve_parameters_complex_axis_phase_raises_s6_9():
    """Boundary: complex (non-real) axis_phase_exponent should raise ValueError."""
    t = sympy.Symbol('t')
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.5, axis_phase_exponent=t)
    resolver = cirq.ParamResolver({t: complex(1.0, -1.0)})
    with pytest.raises(ValueError, match='Complex exponent'):
        gate._resolve_parameters_(resolver, recursive=False)

def test_qsc_r2_resolve_parameters_all_three_real_complex_s6_10():
    """Cover lines 252, 257, 264 simultaneously: all three exponents are numpy reals."""
    gate = PhasedXZGate(x_exponent=np.float64(0.37), z_exponent=np.float64(0.73), axis_phase_exponent=np.float64(0.19))
    resolver = cirq.ParamResolver({})
    resolved = gate._resolve_parameters_(resolver, recursive=False)
    assert isinstance(resolved.x_exponent, float)
    assert isinstance(resolved.z_exponent, float)
    assert isinstance(resolved.axis_phase_exponent, float)
    np.testing.assert_allclose(resolved.x_exponent, 0.37, rtol=1e-12)
    np.testing.assert_allclose(resolved.z_exponent, 0.73, rtol=1e-12)
    np.testing.assert_allclose(resolved.axis_phase_exponent, 0.19, rtol=1e-12)

def test_qsc_r2_pauli_expansion_trace_preservation_s6_11():
    """O1: Pauli expansion coefficients should satisfy |coeff|^2 sum = 1 for unitary."""
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    pe = gate._pauli_expansion_()
    sum_sq = sum((abs(pe[k]) ** 2 for k in ['I', 'X', 'Y', 'Z']))
    np.testing.assert_allclose(sum_sq, 1.0, rtol=1e-10, atol=1e-12)

def test_qsc_r2_pauli_expansion_hermiticity_check_s6_12():
    """O3: For self-adjoint gates, Pauli coefficients should satisfy conjugation symmetry."""
    gate = PhasedXZGate(x_exponent=0.0, z_exponent=1.0, axis_phase_exponent=0.0)
    pe = gate._pauli_expansion_()
    np.testing.assert_allclose(pe['I'].imag, 0.0, atol=1e-12)
    np.testing.assert_allclose(pe['X'].imag, 0.0, atol=1e-12)
    np.testing.assert_allclose(pe['Y'].imag, 0.0, atol=1e-12)
    np.testing.assert_allclose(pe['Z'].imag, 0.0, atol=1e-12)
    np.testing.assert_allclose(pe['Z'].real, 1.0, atol=1e-12)

def test_qsc_r2_pauli_expansion_inverse_gate_s6_13():
    """O3: Pauli expansion of inverse gate should be conjugate of original."""
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    pe = gate._pauli_expansion_()
    inv_gate = gate ** (-1)
    pe_inv = inv_gate._pauli_expansion_()
    for key in ['I', 'X', 'Y', 'Z']:
        np.testing.assert_allclose(pe_inv[key], pe[key].conj(), rtol=1e-10, atol=1e-12)

def test_qsc_r2_pauli_expansion_all_keys_nonzero_for_generic_s6_14():
    """TDS: For generic non-trivial parameters, all four Pauli keys should be nonzero."""
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    pe = gate._pauli_expansion_()
    for key in ['I', 'X', 'Y', 'Z']:
        assert abs(pe[key]) > 1e-10, f"Coefficient '{key}' is unexpectedly zero"
        assert pe[key] != 0

def test_qsc_r2_pauli_expansion_cirq_protocol_s6_15():
    """O4: Verify cirq.pauli_expansion protocol gives same result as _pauli_expansion_."""
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    pe_direct = gate._pauli_expansion_()
    pe_protocol = cirq.pauli_expansion(gate)
    for key in ['I', 'X', 'Y', 'Z']:
        assert key in pe_protocol
        np.testing.assert_allclose(pe_protocol[key], pe_direct[key], rtol=1e-12, atol=1e-14)

def test_qsc_r2_pauli_expansion_apply_unitary_protocol_s6_16():
    """O4: cirq.apply_unitary with Pauli expansion should match cirq.unitary."""
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    U = cirq.unitary(gate)
    pe = gate._pauli_expansion_()
    I2 = np.eye(2, dtype=complex)
    X2 = np.array([[0, 1], [1, 0]], dtype=complex)
    Y2 = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z2 = np.array([[1, 0], [0, -1]], dtype=complex)
    U_from_pe = pe['I'] * I2 + pe['X'] * X2 + pe['Y'] * Y2 + pe['Z'] * Z2
    np.testing.assert_allclose(U_from_pe, U, rtol=1e-10, atol=1e-12)

# === Segment 7 ===
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate, _canonical_xza_mod_2, _clifford_as_phasedzx_params

def test_qsc_r2_pauli_expansion_z_gate_s7_1():
    """TDS: Z gate (x=0,z=1,a=0) should give Pauli expansion with Z coefficient = 1."""
    gate = PhasedXZGate(x_exponent=0.0, z_exponent=1.0, axis_phase_exponent=0.0)
    pe = gate._pauli_expansion_()
    np.testing.assert_allclose(pe['I'], 0.0 + 0j, atol=1e-12)
    np.testing.assert_allclose(pe['X'], 0.0 + 0j, atol=1e-12)
    np.testing.assert_allclose(pe['Y'], 0.0 + 0j, atol=1e-12)
    np.testing.assert_allclose(pe['Z'], 1.0 + 0j, atol=1e-12)
    U = cirq.unitary(gate)
    np.testing.assert_allclose(U, np.array([[1, 0], [0, -1]], dtype=complex), atol=1e-12)
    I2 = np.eye(2, dtype=complex)
    X2 = np.array([[0, 1], [1, 0]], dtype=complex)
    Y2 = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z2 = np.array([[1, 0], [0, -1]], dtype=complex)
    reconstructed = pe['I'] * I2 + pe['X'] * X2 + pe['Y'] * Y2 + pe['Z'] * Z2
    np.testing.assert_allclose(reconstructed, U, rtol=1e-10, atol=1e-12)

def test_qsc_r2_pauli_expansion_reconstructs_unitary_nontrivial_s7_2():
    """O4: Pauli expansion must reconstruct the unitary for non-trivial parameters."""
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    pe = gate._pauli_expansion_()
    U = cirq.unitary(gate)
    assert 'I' in pe
    assert 'X' in pe
    assert 'Y' in pe
    assert 'Z' in pe
    I2 = np.eye(2, dtype=complex)
    X2 = np.array([[0, 1], [1, 0]], dtype=complex)
    Y2 = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z2 = np.array([[1, 0], [0, -1]], dtype=complex)
    reconstructed = pe['I'] * I2 + pe['X'] * X2 + pe['Y'] * Y2 + pe['Z'] * Z2
    np.testing.assert_allclose(reconstructed, U, rtol=1e-10, atol=1e-12)

def test_qsc_r2_resolve_parameters_unitary_matches_s7_3():
    """O4: Resolved gate unitary must match original gate unitary."""
    gate = PhasedXZGate(x_exponent=np.float64(0.37), z_exponent=np.float64(0.73), axis_phase_exponent=np.float64(0.19))
    resolver = cirq.ParamResolver({})
    resolved = gate._resolve_parameters_(resolver, recursive=False)
    U_orig = cirq.unitary(gate)
    U_resolved = cirq.unitary(resolved)
    np.testing.assert_allclose(U_resolved, U_orig, rtol=1e-12, atol=1e-14)

def test_qsc_r2_pauli_expansion_multiple_parameter_sets_s7_4():
    """O4: Verify Pauli expansion for multiple non-trivial parameter sets."""
    test_cases = [(0.25, 0.5, 0.0), (0.5, 0.25, 0.75), (0.73, 0.37, 0.19), (1.0, 0.5, 0.25)]
    I2 = np.eye(2, dtype=complex)
    X2 = np.array([[0, 1], [1, 0]], dtype=complex)
    Y2 = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z2 = np.array([[1, 0], [0, -1]], dtype=complex)
    for x, z, a in test_cases:
        gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
        pe = gate._pauli_expansion_()
        U = cirq.unitary(gate)
        for key in ['I', 'X', 'Y', 'Z']:
            assert key in pe, f"Missing key '{key}' for params ({x},{z},{a})"
        reconstructed = pe['I'] * I2 + pe['X'] * X2 + pe['Y'] * Y2 + pe['Z'] * Z2
        np.testing.assert_allclose(reconstructed, U, rtol=1e-10, atol=1e-12, err_msg=f'Pauli expansion mismatch for ({x},{z},{a})')
