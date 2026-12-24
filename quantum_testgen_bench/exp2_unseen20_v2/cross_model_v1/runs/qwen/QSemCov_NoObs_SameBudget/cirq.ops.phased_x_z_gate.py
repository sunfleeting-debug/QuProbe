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

def test_qsc_noobs_r1_canonical_negative_x_s4_1():
    """Negative x_exponent should be folded: x -> -x, a -> a+1."""
    gate = cirq.PhasedXZGate(x_exponent=-0.3, z_exponent=0.5, axis_phase_exponent=0.2)
    c = gate._canonical()
    np.testing.assert_allclose(c.x_exponent, 0.3, atol=1e-12)
    np.testing.assert_allclose(c.axis_phase_exponent % 2, 1.2 % 2, atol=1e-12)

def test_qsc_noobs_r1_canonical_x_gt_1_s4_2():
    """x_exponent > 1 should be folded: x -> 2-x, a -> a+1."""
    gate = cirq.PhasedXZGate(x_exponent=1.5, z_exponent=0.0, axis_phase_exponent=0.0)
    c = gate._canonical()
    np.testing.assert_allclose(c.x_exponent, 0.5, atol=1e-12)
    np.testing.assert_allclose(c.axis_phase_exponent % 2, 1.0 % 2, atol=1e-12)

def test_qsc_noobs_r1_canonical_x1_z_nonzero_s4_3():
    """x=1, z!=0 should fold z into a: a += z/2, z=0."""
    gate = cirq.PhasedXZGate(x_exponent=1.0, z_exponent=0.5, axis_phase_exponent=0.0)
    c = gate._canonical()
    np.testing.assert_allclose(c.x_exponent, 1.0, atol=1e-12)
    np.testing.assert_allclose(c.z_exponent, 0.0, atol=1e-12)
    np.testing.assert_allclose(c.axis_phase_exponent % 2, 0.25 % 2, atol=1e-12)

def test_qsc_noobs_r1_canonical_x0_resets_a_s4_4():
    """x=0 should reset axis_phase_exponent to 0."""
    gate = cirq.PhasedXZGate(x_exponent=0.0, z_exponent=0.5, axis_phase_exponent=0.7)
    c = gate._canonical()
    np.testing.assert_allclose(c.x_exponent, 0.0, atol=1e-12)
    np.testing.assert_allclose(c.axis_phase_exponent, 0.0, atol=1e-12)

def test_qsc_noobs_r1_pow_one_identity_s4_5():
    """gate**1 should return self."""
    gate = cirq.PhasedXZGate(x_exponent=0.3, z_exponent=0.5, axis_phase_exponent=0.2)
    assert gate ** 1 is gate

def test_qsc_noobs_r1_pauli_expansion_general_s4_6():
    """Verify Pauli expansion coefficients against explicit formula."""
    a, x, z = (0.37, 0.73, 0.41)
    gate = cirq.PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    pe = gate._pauli_expansion_()
    x_angle = np.pi * x / 2
    z_angle = np.pi * z / 2
    axis_angle = np.pi * a
    phase = np.exp(1j * (x_angle + z_angle))
    cx = np.cos(x_angle)
    sx = np.sin(x_angle)
    expected = {'I': phase * cx * np.cos(z_angle), 'X': -1j * phase * sx * np.cos(z_angle + axis_angle), 'Y': -1j * phase * sx * np.sin(z_angle + axis_angle), 'Z': -1j * phase * cx * np.sin(z_angle)}
    for k, v in expected.items():
        np.testing.assert_allclose(pe[k], v, rtol=1e-10, atol=1e-12)
    norm_sq = sum((abs(pe[k]) ** 2 for k in ['I', 'X', 'Y', 'Z']))
    np.testing.assert_allclose(norm_sq, 1.0, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r1_pauli_expansion_identity_s4_7():
    """Identity gate (x=0, z=0, a=0) should give Pauli expansion = I."""
    gate = cirq.PhasedXZGate(x_exponent=0.0, z_exponent=0.0, axis_phase_exponent=0.0)
    pe = gate._pauli_expansion_()
    np.testing.assert_allclose(pe['I'], 1.0, atol=1e-12)
    np.testing.assert_allclose(abs(pe['X']), 0.0, atol=1e-12)
    np.testing.assert_allclose(abs(pe['Y']), 0.0, atol=1e-12)
    np.testing.assert_allclose(abs(pe['Z']), 0.0, atol=1e-12)

def test_qsc_noobs_r1_stabilizer_effect_clifford_s4_8():
    """Known Clifford params should have stabilizer effect."""
    gate = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    assert gate._has_stabilizer_effect_() is True
    cc = gate.canonical_clifford()
    assert cc is not None
    np.testing.assert_allclose(cc.x_exponent, 0.5, atol=1e-12)

def test_qsc_noobs_r1_stabilizer_effect_non_clifford_s4_9():
    """Non-Clifford params should NOT have stabilizer effect."""
    gate = cirq.PhasedXZGate(x_exponent=0.37, z_exponent=0.41, axis_phase_exponent=0.29)
    assert gate._has_stabilizer_effect_() is False
    assert gate.canonical_clifford() is None

def test_qsc_noobs_r1_canonical_clifford_already_canonical_s4_10():
    """If gate is already canonical Clifford, canonical_clifford returns self."""
    gate = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    cc = gate.canonical_clifford()
    assert cc is gate

def test_qsc_noobs_r1_canonical_clifford_non_canonical_s4_11():
    """Non-canonical Clifford should be mapped to canonical form."""
    gate = cirq.PhasedXZGate(x_exponent=-0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    cc = gate.canonical_clifford()
    assert cc is not None
    np.testing.assert_allclose(cc.x_exponent, 0.5, atol=1e-12)
    np.testing.assert_allclose(cc.axis_phase_exponent % 2, 1.0 % 2, atol=1e-12)

def test_qsc_noobs_r1_clifford_set_size_s4_12():
    """The Clifford set should have exactly 28 entries."""
    clifford_set = _clifford_as_phasedzx_params()
    assert len(clifford_set) == 28
    for entry in clifford_set:
        assert len(entry) == 3
        assert all((isinstance(v, float) for v in entry))

def test_qsc_noobs_r1_is_parameterized_s4_13():
    """Gate with sympy symbols should be parameterized."""
    t = sympy.Symbol('t')
    gate = cirq.PhasedXZGate(x_exponent=t, z_exponent=0.5, axis_phase_exponent=0.2)
    assert gate._is_parameterized_() is True
    assert gate._has_unitary_() is False
    assert gate._unitary_() is None

def test_qsc_noobs_r1_parameter_names_s4_14():
    """_parameter_names_ should collect all sympy symbols."""
    t = sympy.Symbol('t')
    s = sympy.Symbol('s')
    gate = cirq.PhasedXZGate(x_exponent=t, z_exponent=s, axis_phase_exponent=0.2)
    names = gate._parameter_names_()
    assert 't' in names
    assert 's' in names
    assert len(names) == 2

def test_qsc_noobs_r1_resolve_parameters_s4_15():
    """Resolving parameters should produce a concrete gate."""
    t = sympy.Symbol('t')
    gate = cirq.PhasedXZGate(x_exponent=t, z_exponent=0.5, axis_phase_exponent=0.2)
    resolver = cirq.ParamResolver({t: 0.37})
    resolved = gate._resolve_parameters_(resolver, False)
    assert resolved._is_parameterized_() is False
    np.testing.assert_allclose(resolved.x_exponent, 0.37, atol=1e-12)

def test_qsc_noobs_r1_resolve_parameters_complex_raises_s4_16():
    """Resolving to a complex (non-real) value should raise ValueError."""
    t = sympy.Symbol('t')
    gate = cirq.PhasedXZGate(x_exponent=t, z_exponent=0.5, axis_phase_exponent=0.2)
    resolver = cirq.ParamResolver({t: complex(1, 2)})
    with pytest.raises(ValueError, match='Complex exponent'):
        gate._resolve_parameters_(resolver, False)

def test_qsc_noobs_r1_with_z_exponent_s4_17():
    """with_z_exponent should replace z_exponent, keeping x and a."""
    gate = cirq.PhasedXZGate(x_exponent=0.3, z_exponent=0.5, axis_phase_exponent=0.2)
    new_gate = gate.with_z_exponent(0.8)
    np.testing.assert_allclose(new_gate.x_exponent, 0.3, atol=1e-12)
    np.testing.assert_allclose(new_gate.z_exponent, 0.8, atol=1e-12)
    np.testing.assert_allclose(new_gate.axis_phase_exponent, 0.2, atol=1e-12)

def test_qsc_noobs_r1_equality_canonical_s4_18():
    """Gates that differ by canonicalization should be equal."""
    g1 = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    g2 = cirq.PhasedXZGate(x_exponent=-0.5, z_exponent=0.0, axis_phase_exponent=1.0)
    assert g1 == g2

def test_qsc_noobs_r1_inequality_s4_19():
    """Different gates should not be equal."""
    g1 = cirq.PhasedXZGate(x_exponent=0.3, z_exponent=0.5, axis_phase_exponent=0.2)
    g2 = cirq.PhasedXZGate(x_exponent=0.4, z_exponent=0.5, axis_phase_exponent=0.2)
    assert g1 != g2

def test_qsc_noobs_r1_num_qubits_s4_20():
    """PhasedXZGate is always 1 qubit."""
    gate = cirq.PhasedXZGate(x_exponent=0.3, z_exponent=0.5, axis_phase_exponent=0.2)
    assert gate._num_qubits_() == 1
    assert gate.num_qubits() == 1
    assert gate._qid_shape_() == (2,)

def test_qsc_noobs_r1_repr_roundtrip_s4_21():
    """repr should be eval-able and produce an equal gate."""
    gate = cirq.PhasedXZGate(x_exponent=0.37, z_exponent=0.41, axis_phase_exponent=0.29)
    r = repr(gate)
    assert 'PhasedXZGate' in r
    gate2 = eval(r)
    assert gate == gate2

def test_qsc_noobs_r1_str_contains_params_s4_22():
    """str should contain the parameter values."""
    gate = cirq.PhasedXZGate(x_exponent=0.37, z_exponent=0.41, axis_phase_exponent=0.29)
    s = str(gate)
    assert 'PhXZ' in s
    assert '0.37' in s
    assert '0.41' in s
    assert '0.29' in s

def test_qsc_noobs_r1_canonical_xza_mod2_x1_z_nonzero_s4_23():
    """x=1, z!=0 => a += z/2, z=0."""
    x, z, a = (1.0, 0.5, 0.0)
    x2, z2, a2 = _canonical_xza_mod_2(x, z, a)
    np.testing.assert_allclose(x2, 1.0, atol=1e-12)
    np.testing.assert_allclose(z2, 0.0, atol=1e-12)
    np.testing.assert_allclose(a2, 0.25, atol=1e-12)

def test_qsc_noobs_r1_canonical_xza_mod2_x0_s4_24():
    """x=0 => a=0."""
    x, z, a = (0.0, 0.5, 0.7)
    x2, z2, a2 = _canonical_xza_mod_2(x, z, a)
    np.testing.assert_allclose(x2, 0.0, atol=1e-12)
    np.testing.assert_allclose(a2, 0.0, atol=1e-12)

def test_qsc_noobs_r1_canonical_xza_mod2_negative_x_s4_25():
    """Negative x => x *= -1, a += 1."""
    x, z, a = (-0.3, 0.5, 0.2)
    x2, z2, a2 = _canonical_xza_mod_2(x, z, a)
    np.testing.assert_allclose(x2, 0.3, atol=1e-12)
    np.testing.assert_allclose(a2, 1.2, atol=1e-12)

def test_qsc_noobs_r1_pauli_expansion_parameterized_s4_26():
    """Parameterized gate should return NotImplemented for Pauli expansion."""
    t = sympy.Symbol('t')
    gate = cirq.PhasedXZGate(x_exponent=t, z_exponent=0.5, axis_phase_exponent=0.2)
    result = gate._pauli_expansion_()
    assert result is NotImplemented

def test_qsc_noobs_r1_circuit_diagram_info_s4_27():
    """Circuit diagram info should contain formatted parameters."""
    gate = cirq.PhasedXZGate(x_exponent=0.37, z_exponent=0.41, axis_phase_exponent=0.29)
    info = cirq.circuit_diagram_info(gate)
    assert 'PhXZ' in info.wire_symbols[0]
    assert '0.37' in info.wire_symbols[0]

def test_qsc_noobs_r1_stabilizer_parameterized_s4_28():
    """Parameterized gate should not have stabilizer effect."""
    t = sympy.Symbol('t')
    gate = cirq.PhasedXZGate(x_exponent=t, z_exponent=0.5, axis_phase_exponent=0.2)
    assert gate._has_stabilizer_effect_() is False

# === Segment 5 ===
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate, _canonical_xza_mod_2, _clifford_as_phasedzx_params

def test_qsc_noobs_r1_unitary_general_params_s5_1():
    """Verify _unitary_ against explicit textbook formula for non-trivial params."""
    a, x, z = (0.37, 0.73, 0.41)
    gate = cirq.PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    U = cirq.unitary(gate)
    cpxh = 1j ** x
    ucx = cpxh * cpxh.real
    usx = -1j * cpxh * cpxh.imag
    U_ref = np.array([[ucx, usx * 1j ** (-2 * a)], [usx * 1j ** (2 * (z + a)), ucx * 1j ** (2 * z)]])
    np.testing.assert_allclose(U, U_ref, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(U @ U.conj().T, np.eye(2), rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_unitary_half_x_exponent_s5_2():
    """Verify _unitary_ for x_exponent = 0.5 (special branch in code)."""
    a, z = (0.25, 0.5)
    gate = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=z, axis_phase_exponent=a)
    U = cirq.unitary(gate)
    ucx = 0.5 + 0.5j * 1
    usx = ucx.conjugate()
    U_ref = np.array([[ucx, usx * 1j ** (-2 * a)], [usx * 1j ** (2 * (z + a)), ucx * 1j ** (2 * z)]])
    np.testing.assert_allclose(U, U_ref, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_unitary_x_exponent_1_5_s5_3():
    """Verify _unitary_ for x_exponent = 1.5 (special branch, floor(1.5)=1)."""
    a, z = (0.3, 0.7)
    gate = cirq.PhasedXZGate(x_exponent=1.5, z_exponent=z, axis_phase_exponent=a)
    U = cirq.unitary(gate)
    ucx = 0.5 + 0.5j * -1
    usx = ucx.conjugate()
    U_ref = np.array([[ucx, usx * 1j ** (-2 * a)], [usx * 1j ** (2 * (z + a)), ucx * 1j ** (2 * z)]])
    np.testing.assert_allclose(U, U_ref, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r1_from_matrix_roundtrip_s5_4():
    """from_matrix(unitary(gate)) should reproduce the same unitary."""
    gate = cirq.PhasedXZGate(x_exponent=0.37, z_exponent=0.41, axis_phase_exponent=0.29)
    U = cirq.unitary(gate)
    gate2 = cirq.PhasedXZGate.from_matrix(U)
    U2 = cirq.unitary(gate2)
    overlap = np.trace(U.conj().T @ U2) / 2
    np.testing.assert_allclose(abs(overlap), 1.0, rtol=1e-06, atol=1e-07)
    phase = overlap / abs(overlap)
    np.testing.assert_allclose(U2, U * phase, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_from_matrix_identity_s5_5():
    """from_matrix(I) should give identity-equivalent gate."""
    gate = cirq.PhasedXZGate.from_matrix(np.eye(2, dtype=complex))
    U = cirq.unitary(gate)
    np.testing.assert_allclose(U, np.eye(2, dtype=complex), atol=1e-10)

# === Segment 6 ===
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate, _canonical_xza_mod_2, _clifford_as_phasedzx_params

def test_qsc_noobs_r2_resolve_complex_z_raises_s6_1():
    """Line 254: complex z_exponent raises ValueError."""
    t = sympy.Symbol('t')
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=t, axis_phase_exponent=0.25)
    resolver = cirq.ParamResolver({t: complex(1.0, 2.0)})
    with pytest.raises(ValueError, match='Complex exponent'):
        gate._resolve_parameters_(resolver, recursive=False)

def test_qsc_noobs_r2_resolve_complex_x_raises_s6_2():
    """Line 259: complex x_exponent raises ValueError."""
    t = sympy.Symbol('t')
    gate = PhasedXZGate(x_exponent=t, z_exponent=0.3, axis_phase_exponent=0.1)
    resolver = cirq.ParamResolver({t: complex(0.5, 1.5)})
    with pytest.raises(ValueError, match='Complex exponent'):
        gate._resolve_parameters_(resolver, recursive=False)

def test_qsc_noobs_r2_resolve_complex_axis_raises_s6_3():
    """Line 267: complex axis_phase_exponent raises ValueError."""
    t = sympy.Symbol('t')
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.3, axis_phase_exponent=t)
    resolver = cirq.ParamResolver({t: complex(3.0, -1.0)})
    with pytest.raises(ValueError, match='Complex exponent'):
        gate._resolve_parameters_(resolver, recursive=False)

def test_qsc_noobs_r2_resolve_unitary_consistency_s6_4():
    """Resolved gate's unitary matches the gate constructed with the same float values."""
    t = sympy.Symbol('t')
    gate = PhasedXZGate(x_exponent=t, z_exponent=t, axis_phase_exponent=t)
    resolver = cirq.ParamResolver({t: np.float64(0.37)})
    resolved = gate._resolve_parameters_(resolver, recursive=False)
    ref_gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.37, axis_phase_exponent=0.37)
    np.testing.assert_allclose(cirq.unitary(resolved), cirq.unitary(ref_gate), rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r2_resolve_complex_z_zero_imag_s6_5():
    """complex(x, 0.0) is not numbers.Real in Python → should raise ValueError."""
    t = sympy.Symbol('t')
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=t, axis_phase_exponent=0.25)
    resolver = cirq.ParamResolver({t: complex(0.5, 0.0)})
    with pytest.raises(ValueError, match='Complex exponent'):
        gate._resolve_parameters_(resolver, recursive=False)

def test_qsc_noobs_r2_resolve_numpy_int_s6_6():
    """numpy.int64 is numbers.Real but not float → triggers float() conversion."""
    t = sympy.Symbol('t')
    gate = PhasedXZGate(x_exponent=t, z_exponent=0.0, axis_phase_exponent=0.0)
    resolver = cirq.ParamResolver({t: np.int64(1)})
    resolved = gate._resolve_parameters_(resolver, recursive=False)
    assert type(resolved.x_exponent) is float
    np.testing.assert_allclose(resolved.x_exponent, 1.0, rtol=1e-12)

def test_qsc_noobs_r2_resolve_complex_near_real_raises_s6_7():
    """complex with very small imaginary part still raises ValueError."""
    t = sympy.Symbol('t')
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=t, axis_phase_exponent=0.25)
    resolver = cirq.ParamResolver({t: complex(1.0, 1e-15)})
    with pytest.raises(ValueError, match='Complex exponent'):
        gate._resolve_parameters_(resolver, recursive=False)

def test_qsc_noobs_r2_resolve_preserves_gate_semantics_s6_8():
    """After resolving numpy.real params, the gate acts identically on |+i> state."""
    t = sympy.Symbol('t')
    gate = PhasedXZGate(x_exponent=t, z_exponent=0.0, axis_phase_exponent=0.0)
    resolver = cirq.ParamResolver({t: np.float64(0.5)})
    resolved = gate._resolve_parameters_(resolver, recursive=False)
    ref = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    psi = np.array([1.0, 1j], dtype=complex) / np.sqrt(2)
    out_resolved = cirq.unitary(resolved) @ psi
    out_ref = cirq.unitary(ref) @ psi
    np.testing.assert_allclose(out_resolved, out_ref, rtol=1e-12, atol=1e-14)

def test_qsc_noobs_r2_resolve_complex_x_zero_imag_s6_9():
    """complex(x, 0.0) for x_exponent raises ValueError (not numbers.Real)."""
    t = sympy.Symbol('t')
    gate = PhasedXZGate(x_exponent=t, z_exponent=0.3, axis_phase_exponent=0.1)
    resolver = cirq.ParamResolver({t: complex(0.5, 0.0)})
    with pytest.raises(ValueError, match='Complex exponent'):
        gate._resolve_parameters_(resolver, recursive=False)

def test_qsc_noobs_r2_resolve_complex_axis_zero_imag_s6_10():
    """complex(x, 0.0) for axis_phase_exponent raises ValueError (not numbers.Real)."""
    t = sympy.Symbol('t')
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.3, axis_phase_exponent=t)
    resolver = cirq.ParamResolver({t: complex(0.25, 0.0)})
    with pytest.raises(ValueError, match='Complex exponent'):
        gate._resolve_parameters_(resolver, recursive=False)

# === Segment 7 ===
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate, _canonical_xza_mod_2, _clifford_as_phasedzx_params

def test_qsc_noobs_r2_resolve_numpy_real_z_s7_1():
    """z_exponent resolved from numpy.float64 yields correct numeric value."""
    t = sympy.Symbol('t')
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=t, axis_phase_exponent=0.25)
    resolver = cirq.ParamResolver({t: np.float64(0.75)})
    resolved = gate._resolve_parameters_(resolver, recursive=False)
    assert isinstance(resolved.z_exponent, (float, np.floating))
    np.testing.assert_allclose(resolved.z_exponent, 0.75, rtol=1e-12)
    np.testing.assert_allclose(resolved.x_exponent, 0.5, rtol=1e-12)
    np.testing.assert_allclose(resolved.axis_phase_exponent, 0.25, rtol=1e-12)

def test_qsc_noobs_r2_resolve_numpy_real_x_s7_2():
    """x_exponent resolved from numpy.float64 yields correct numeric value."""
    t = sympy.Symbol('t')
    gate = PhasedXZGate(x_exponent=t, z_exponent=0.3, axis_phase_exponent=0.1)
    resolver = cirq.ParamResolver({t: np.float64(1.25)})
    resolved = gate._resolve_parameters_(resolver, recursive=False)
    assert isinstance(resolved.x_exponent, (float, np.floating))
    np.testing.assert_allclose(resolved.x_exponent, 1.25, rtol=1e-12)
    np.testing.assert_allclose(resolved.z_exponent, 0.3, rtol=1e-12)

def test_qsc_noobs_r2_resolve_numpy_real_axis_s7_3():
    """axis_phase_exponent resolved from numpy.float64 yields correct numeric value."""
    t = sympy.Symbol('t')
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.3, axis_phase_exponent=t)
    resolver = cirq.ParamResolver({t: np.float64(0.75)})
    resolved = gate._resolve_parameters_(resolver, recursive=False)
    assert isinstance(resolved.axis_phase_exponent, (float, np.floating))
    np.testing.assert_allclose(resolved.axis_phase_exponent, 0.75, rtol=1e-12)
    np.testing.assert_allclose(resolved.x_exponent, 0.5, rtol=1e-12)

def test_qsc_noobs_r2_resolve_all_numpy_real_s7_4():
    """All three exponents resolved from numpy.float64 simultaneously."""
    tx, tz, ta = (sympy.Symbol('tx'), sympy.Symbol('tz'), sympy.Symbol('ta'))
    gate = PhasedXZGate(x_exponent=tx, z_exponent=tz, axis_phase_exponent=ta)
    resolver = cirq.ParamResolver({tx: np.float64(0.5), tz: np.float64(1.0), ta: np.float64(0.25)})
    resolved = gate._resolve_parameters_(resolver, recursive=False)
    for attr in ('x_exponent', 'z_exponent', 'axis_phase_exponent'):
        val = getattr(resolved, attr)
        assert isinstance(val, (float, np.floating)), f'{attr} should be float or numpy floating, got {type(val)}'
    np.testing.assert_allclose(resolved.x_exponent, 0.5, rtol=1e-12)
    np.testing.assert_allclose(resolved.z_exponent, 1.0, rtol=1e-12)
    np.testing.assert_allclose(resolved.axis_phase_exponent, 0.25, rtol=1e-12)

def test_qsc_noobs_r2_resolve_mixed_numpy_and_float_s7_5():
    """Mix of numpy.float64 and Python float parameters resolves correctly."""
    t = sympy.Symbol('t')
    gate = PhasedXZGate(x_exponent=t, z_exponent=0.5, axis_phase_exponent=t)
    resolver = cirq.ParamResolver({t: np.float64(0.73)})
    resolved = gate._resolve_parameters_(resolver, recursive=False)
    assert isinstance(resolved.x_exponent, (float, np.floating))
    assert isinstance(resolved.axis_phase_exponent, (float, np.floating))
    assert isinstance(resolved.z_exponent, (float, np.floating))
    np.testing.assert_allclose(resolved.x_exponent, 0.73, rtol=1e-12)
    np.testing.assert_allclose(resolved.z_exponent, 0.5, rtol=1e-12)
    np.testing.assert_allclose(resolved.axis_phase_exponent, 0.73, rtol=1e-12)

def test_qsc_noobs_r2_resolve_via_cirq_api_s7_6():
    """Resolve parameters through the public cirq API (not just _resolve_parameters_)."""
    t = sympy.Symbol('t')
    gate = cirq.PhasedXZGate(x_exponent=t, z_exponent=0.0, axis_phase_exponent=0.0)
    resolver = cirq.ParamResolver({t: np.float64(1.0)})
    resolved = cirq.resolve_parameters(gate, resolver)
    assert isinstance(resolved.x_exponent, (float, np.floating))
    np.testing.assert_allclose(resolved.x_exponent, 1.0, rtol=1e-12)
    np.testing.assert_allclose(cirq.unitary(resolved), cirq.unitary(cirq.X), rtol=1e-12, atol=1e-14)
