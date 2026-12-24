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

def test_qsc_r1_pauli_expansion_x_nonzero_imaginary_s4_1():
    """[PCV-COLLAPSED] L295: 'X' coefficient must have nonzero imaginary part.
    Use x=0.37, z=0.73, a=0.19 so phase is complex and cos(z_angle+axis_angle) != 0."""
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    pe = gate._pauli_expansion_()
    x_angle = np.pi * 0.37 / 2
    z_angle = np.pi * 0.73 / 2
    axis_angle = np.pi * 0.19
    phase = np.exp(1j * (x_angle + z_angle))
    cx = np.cos(x_angle)
    sx = np.sin(x_angle)
    expected_X = -1j * phase * sx * np.cos(z_angle + axis_angle)
    assert abs(expected_X.imag) > 1e-06, 'Expected nonzero imaginary part for X coefficient'
    assert abs(pe['X'].imag) > 1e-06, "Gate's X coefficient has zero imaginary part"
    np.testing.assert_allclose(pe['X'], expected_X, rtol=1e-10, atol=1e-12)

def test_qsc_r1_pauli_expansion_y_nonzero_imaginary_s4_2():
    """[PCV-COLLAPSED] L296: 'Y' coefficient must have nonzero imaginary part.
    Use parameters ensuring sin(z_angle+axis_angle) != 0 and phase is complex."""
    gate = PhasedXZGate(x_exponent=0.43, z_exponent=0.61, axis_phase_exponent=0.29)
    pe = gate._pauli_expansion_()
    x_angle = np.pi * 0.43 / 2
    z_angle = np.pi * 0.61 / 2
    axis_angle = np.pi * 0.29
    phase = np.exp(1j * (x_angle + z_angle))
    sx = np.sin(x_angle)
    expected_Y = -1j * phase * sx * np.sin(z_angle + axis_angle)
    assert abs(expected_Y.imag) > 1e-06, 'Expected nonzero imaginary part for Y coefficient'
    assert abs(pe['Y'].imag) > 1e-06, "Gate's Y coefficient has zero imaginary part"
    np.testing.assert_allclose(pe['Y'], expected_Y, rtol=1e-10, atol=1e-12)

def test_qsc_r1_pauli_expansion_z_nonzero_imaginary_s4_3():
    """[PCV-COLLAPSED] L297: 'Z' coefficient must have nonzero imaginary part.
    Use z_exponent != 0 so sin(z_angle) != 0, and complex phase."""
    gate = PhasedXZGate(x_exponent=0.31, z_exponent=0.57, axis_phase_exponent=0.13)
    pe = gate._pauli_expansion_()
    x_angle = np.pi * 0.31 / 2
    z_angle = np.pi * 0.57 / 2
    phase = np.exp(1j * (x_angle + z_angle))
    cx = np.cos(x_angle)
    expected_Z = -1j * phase * cx * np.sin(z_angle)
    assert abs(expected_Z.imag) > 1e-06, 'Expected nonzero imaginary part for Z coefficient'
    assert abs(pe['Z'].imag) > 1e-06, "Gate's Z coefficient has zero imaginary part"
    np.testing.assert_allclose(pe['Z'], expected_Z, rtol=1e-10, atol=1e-12)

def test_qsc_r1_pauli_expansion_all_keys_exact_values_s4_4():
    """[TDS-UNEXERCISED-KEYS] Invoke all keys I, X, Y, Z and assert exact values."""
    x_exp, z_exp, a_exp = (0.37, 0.73, 0.19)
    gate = PhasedXZGate(x_exponent=x_exp, z_exponent=z_exp, axis_phase_exponent=a_exp)
    pe = gate._pauli_expansion_()
    x_angle = np.pi * x_exp / 2
    z_angle = np.pi * z_exp / 2
    axis_angle = np.pi * a_exp
    phase = np.exp(1j * (x_angle + z_angle))
    cx = np.cos(x_angle)
    sx = np.sin(x_angle)
    assert 'I' in pe
    expected_I = phase * cx * np.cos(z_angle)
    np.testing.assert_allclose(pe['I'], expected_I, rtol=1e-10, atol=1e-12)
    assert 'X' in pe
    expected_X = -1j * phase * sx * np.cos(z_angle + axis_angle)
    np.testing.assert_allclose(pe['X'], expected_X, rtol=1e-10, atol=1e-12)
    assert 'Y' in pe
    expected_Y = -1j * phase * sx * np.sin(z_angle + axis_angle)
    np.testing.assert_allclose(pe['Y'], expected_Y, rtol=1e-10, atol=1e-12)
    assert 'Z' in pe
    expected_Z = -1j * phase * cx * np.sin(z_angle)
    np.testing.assert_allclose(pe['Z'], expected_Z, rtol=1e-10, atol=1e-12)
    assert set(pe.keys()) == {'I', 'X', 'Y', 'Z'}

def test_qsc_r1_inverse_gate_exact_params_s4_5():
    """Verify exact parameters of the inverse gate."""
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    inv_gate = gate ** (-1)
    np.testing.assert_allclose(inv_gate.x_exponent, -0.37, rtol=1e-12)
    np.testing.assert_allclose(inv_gate.z_exponent, -0.73, rtol=1e-12)
    np.testing.assert_allclose(inv_gate.axis_phase_exponent, 0.73 + 0.19, rtol=1e-12)

def test_qsc_r1_from_zyz_angles_s4_6():
    """Test from_zyz_angles constructor with specific angles."""
    z0, y, z1 = (0.3, 0.7, 0.5)
    gate = PhasedXZGate.from_zyz_angles(z0, y, z1)
    expected_a = -z0 / np.pi + 0.5
    expected_x = y / np.pi
    expected_z = (z0 + z1) / np.pi
    np.testing.assert_allclose(gate.axis_phase_exponent, expected_a, rtol=1e-10)
    np.testing.assert_allclose(gate.x_exponent, expected_x, rtol=1e-10)
    np.testing.assert_allclose(gate.z_exponent, expected_z, rtol=1e-10)

def test_qsc_r1_from_zyz_exponents_s4_7():
    """Test from_zyz_exponents constructor."""
    z0, y, z1 = (0.3, 0.7, 0.5)
    gate = PhasedXZGate.from_zyz_exponents(z0, y, z1)
    expected_a = -z0 + 0.5
    expected_x = y
    expected_z = z0 + z1
    np.testing.assert_allclose(gate.axis_phase_exponent, expected_a, rtol=1e-10)
    np.testing.assert_allclose(gate.x_exponent, expected_x, rtol=1e-10)
    np.testing.assert_allclose(gate.z_exponent, expected_z, rtol=1e-10)

def test_qsc_r1_with_z_exponent_s4_8():
    """Test with_z_exponent returns correct gate."""
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    new_gate = gate.with_z_exponent(0.5)
    np.testing.assert_allclose(new_gate.x_exponent, 0.37, rtol=1e-12)
    np.testing.assert_allclose(new_gate.z_exponent, 0.5, rtol=1e-12)
    np.testing.assert_allclose(new_gate.axis_phase_exponent, 0.19, rtol=1e-12)

def test_qsc_r1_phase_by_s4_9():
    """Test _phase_by_ shifts axis_phase_exponent correctly."""
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    shifted = gate._phase_by_(0.25, 0)
    np.testing.assert_allclose(shifted.x_exponent, 0.37, rtol=1e-12)
    np.testing.assert_allclose(shifted.z_exponent, 0.73, rtol=1e-12)
    np.testing.assert_allclose(shifted.axis_phase_exponent, 0.19 + 0.25 * 2, rtol=1e-12)

def test_qsc_r1_has_stabilizer_effect_clifford_s4_10():
    """Test _has_stabilizer_effect_ for known Clifford gates."""
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    assert gate._has_stabilizer_effect_() is True
    gate2 = PhasedXZGate(x_exponent=0.37, z_exponent=0.0, axis_phase_exponent=0.0)
    assert gate2._has_stabilizer_effect_() is False

def test_qsc_r1_canonical_clifford_s4_11():
    """Test canonical_clifford returns correct Clifford gate."""
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    cc = gate.canonical_clifford()
    assert cc is not None
    np.testing.assert_allclose(cc.x_exponent, 0.5, rtol=1e-12)
    np.testing.assert_allclose(cc.z_exponent, 0.0, rtol=1e-12)
    np.testing.assert_allclose(cc.axis_phase_exponent, 0.0, rtol=1e-12)
    gate2 = PhasedXZGate(x_exponent=0.37, z_exponent=0.0, axis_phase_exponent=0.0)
    assert gate2.canonical_clifford() is None

def test_qsc_r1_parameterized_gate_s4_12():
    """Test parameterized gate behavior."""
    t = sympy.Symbol('t')
    gate = PhasedXZGate(x_exponent=t, z_exponent=0.5, axis_phase_exponent=0.0)
    assert gate._is_parameterized_() is True
    assert gate._has_unitary_() is False
    assert gate._unitary_() is None
    assert 't' in gate._parameter_names_()
    resolved = gate._resolve_parameters_(cirq.ParamResolver({'t': 0.37}), recursive=True)
    assert resolved._is_parameterized_() is False
    np.testing.assert_allclose(resolved.x_exponent, 0.37, rtol=1e-12)

def test_qsc_r1_resolve_parameters_complex_raises_s4_13():
    """Test that resolving to a complex exponent raises ValueError."""
    t = sympy.Symbol('t')
    gate = PhasedXZGate(x_exponent=t, z_exponent=0.5, axis_phase_exponent=0.0)
    with pytest.raises(ValueError, match='Complex exponent'):
        gate._resolve_parameters_(cirq.ParamResolver({'t': 1 + 2j}), recursive=True)

def test_qsc_r1_pauli_expansion_parameterized_returns_not_implemented_s4_14():
    """Test that _pauli_expansion_ returns NotImplemented for parameterized gates."""
    t = sympy.Symbol('t')
    gate = PhasedXZGate(x_exponent=t, z_exponent=0.5, axis_phase_exponent=0.0)
    result = gate._pauli_expansion_()
    assert result is NotImplemented

def test_qsc_r1_canonical_xza_mod_2_s4_15():
    """Test the helper function _canonical_xza_mod_2."""
    x, z, a = _canonical_xza_mod_2(-0.5, 0.3, 0.1)
    assert x >= 0
    assert 0 <= z < 2
    assert 0 <= a < 2
    x2, z2, a2 = _canonical_xza_mod_2(1.5, 0.3, 0.1)
    assert x2 <= 1.0
    assert 0 <= z2 < 2
    assert 0 <= a2 < 2
    x3, z3, a3 = _canonical_xza_mod_2(0.0, 0.5, 0.7)
    assert x3 == 0.0
    assert a3 == 0.0

def test_qsc_r1_clifford_params_set_s4_16():
    """Test _clifford_as_phasedzx_params returns expected frozenset."""
    params = _clifford_as_phasedzx_params()
    assert isinstance(params, frozenset)
    assert (0.0, 0.0, 0.0) in params
    assert (0.5, 0.0, 0.0) in params
    assert (1.0, 0.0, 0.0) in params
    assert (0.37, 0.0, 0.0) not in params

def test_qsc_r1_pauli_expansion_identity_gate_s4_17():
    """Test Pauli expansion for identity gate (x=0, z=0, a=0)."""
    gate = PhasedXZGate(x_exponent=0.0, z_exponent=0.0, axis_phase_exponent=0.0)
    pe = gate._pauli_expansion_()
    np.testing.assert_allclose(pe['I'], 1.0 + 0j, rtol=1e-10)
    np.testing.assert_allclose(pe['X'], 0.0 + 0j, rtol=1e-10)
    np.testing.assert_allclose(pe['Y'], 0.0 + 0j, rtol=1e-10)
    np.testing.assert_allclose(pe['Z'], 0.0 + 0j, rtol=1e-10)

def test_qsc_r1_pauli_expansion_x_gate_s4_18():
    """Test Pauli expansion for X gate (x=1, z=0, a=0)."""
    gate = PhasedXZGate(x_exponent=1.0, z_exponent=0.0, axis_phase_exponent=0.0)
    pe = gate._pauli_expansion_()
    np.testing.assert_allclose(pe['I'], 0.0 + 0j, atol=1e-10)
    np.testing.assert_allclose(pe['X'], 1.0 + 0j, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(pe['Y'], 0.0 + 0j, atol=1e-10)
    np.testing.assert_allclose(pe['Z'], 0.0 + 0j, atol=1e-10)

def test_qsc_r1_pauli_expansion_z_gate_s4_19():
    """Test Pauli expansion for Z gate (x=0, z=1, a=0)."""
    gate = PhasedXZGate(x_exponent=0.0, z_exponent=1.0, axis_phase_exponent=0.0)
    pe = gate._pauli_expansion_()
    np.testing.assert_allclose(pe['I'], 0.0 + 0j, atol=1e-10)
    np.testing.assert_allclose(pe['X'], 0.0 + 0j, atol=1e-10)
    np.testing.assert_allclose(pe['Y'], 0.0 + 0j, atol=1e-10)
    np.testing.assert_allclose(pe['Z'], 1.0 + 0j, rtol=1e-10, atol=1e-12)

def test_qsc_r1_pauli_expansion_s_gate_s4_20():
    """Test Pauli expansion for S gate (x=0, z=0.5, a=0) = Z^0.5."""
    gate = PhasedXZGate(x_exponent=0.0, z_exponent=0.5, axis_phase_exponent=0.0)
    pe = gate._pauli_expansion_()
    phase = np.exp(1j * np.pi / 4)
    expected_I = phase * np.cos(np.pi / 4)
    expected_Z = -1j * phase * np.sin(np.pi / 4)
    np.testing.assert_allclose(pe['I'], expected_I, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(pe['X'], 0.0 + 0j, atol=1e-10)
    np.testing.assert_allclose(pe['Y'], 0.0 + 0j, atol=1e-10)
    np.testing.assert_allclose(pe['Z'], expected_Z, rtol=1e-10, atol=1e-12)

def test_qsc_r1_pauli_expansion_nonzero_imag_all_keys_s4_21():
    """Comprehensive test: all four Pauli keys have nonzero imaginary parts
    for incommensurate parameters."""
    gate = PhasedXZGate(x_exponent=0.41, z_exponent=0.67, axis_phase_exponent=0.23)
    pe = gate._pauli_expansion_()
    for key in ['I', 'X', 'Y', 'Z']:
        assert abs(pe[key].imag) > 1e-06, f"Key '{key}' has zero imaginary part"

def test_qsc_r1_repr_roundtrip_s4_22():
    """Test __repr__ produces valid Python that reconstructs the gate."""
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    r = repr(gate)
    reconstructed = eval(r)
    assert isinstance(reconstructed, PhasedXZGate)
    np.testing.assert_allclose(reconstructed.x_exponent, 0.37, rtol=1e-12)
    np.testing.assert_allclose(reconstructed.z_exponent, 0.73, rtol=1e-12)
    np.testing.assert_allclose(reconstructed.axis_phase_exponent, 0.19, rtol=1e-12)

def test_qsc_r1_str_diagram_s4_23():
    """Test __str__ produces expected diagram info."""
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.75)
    s = str(gate)
    assert 'PhXZ' in s
    assert '0.5' in s or '0.50' in s

def test_qsc_r1_num_qubits_s4_24():
    """Test _num_qubits_ returns 1."""
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    assert gate._num_qubits_() == 1
    assert cirq.num_qubits(gate) == 1

def test_qsc_r1_qid_shape_s4_25():
    """Test qid shape is (2,)."""
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    assert cirq.qid_shape(gate) == (2,)

def test_qsc_r1_equality_s4_26():
    """Test value equality for equivalent gates."""
    g1 = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    g2 = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    assert g1 == g2
    g3 = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    assert g1 != g3

def test_qsc_r1_pauli_expansion_exact_complex_values_s4_27():
    """Assert exact real and imaginary components of all Pauli coefficients
    for a specific parameter set, verifying both Re and Im independently."""
    x_exp, z_exp, a_exp = (0.37, 0.73, 0.19)
    gate = PhasedXZGate(x_exponent=x_exp, z_exponent=z_exp, axis_phase_exponent=a_exp)
    pe = gate._pauli_expansion_()
    x_angle = np.pi * x_exp / 2
    z_angle = np.pi * z_exp / 2
    axis_angle = np.pi * a_exp
    phase = np.exp(1j * (x_angle + z_angle))
    cx = np.cos(x_angle)
    sx = np.sin(x_angle)
    exp_I = phase * cx * np.cos(z_angle)
    exp_X = -1j * phase * sx * np.cos(z_angle + axis_angle)
    exp_Y = -1j * phase * sx * np.sin(z_angle + axis_angle)
    exp_Z = -1j * phase * cx * np.sin(z_angle)
    np.testing.assert_allclose(pe['I'].real, exp_I.real, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(pe['I'].imag, exp_I.imag, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(pe['X'].real, exp_X.real, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(pe['X'].imag, exp_X.imag, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(pe['Y'].real, exp_Y.real, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(pe['Y'].imag, exp_Y.imag, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(pe['Z'].real, exp_Z.real, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(pe['Z'].imag, exp_Z.imag, rtol=1e-10, atol=1e-12)
    sum_sq = abs(pe['I']) ** 2 + abs(pe['X']) ** 2 + abs(pe['Y']) ** 2 + abs(pe['Z']) ** 2
    np.testing.assert_allclose(sum_sq, 1.0, rtol=1e-10, atol=1e-12)

# === Segment 5 ===
import numpy as np
import pytest
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate, _canonical_xza_mod_2, _clifford_as_phasedzx_params

def test_qsc_r1_pauli_expansion_reconstructs_unitary_s5_1():
    """Verify that the Pauli expansion reconstructs the unitary matrix exactly,
    and that every key (I, X, Y, Z) is exercised with correct semantics."""
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    pe = gate._pauli_expansion_()
    U = cirq.unitary(gate)
    I2 = np.eye(2, dtype=complex)
    X2 = np.array([[0, 1], [1, 0]], dtype=complex)
    Y2 = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z2 = np.array([[1, 0], [0, -1]], dtype=complex)
    for key in ['I', 'X', 'Y', 'Z']:
        assert key in pe, f"Key '{key}' missing from Pauli expansion"
        assert abs(pe[key]) > 1e-12, f"Coefficient for '{key}' is trivially zero"
    U_reconstructed = pe['I'] * I2 + pe['X'] * X2 + pe['Y'] * Y2 + pe['Z'] * Z2
    np.testing.assert_allclose(U_reconstructed, U, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(pe['I'], np.trace(I2 @ U) / 2, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(pe['X'], np.trace(X2 @ U) / 2, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(pe['Y'], np.trace(Y2 @ U) / 2, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(pe['Z'], np.trace(Z2 @ U) / 2, rtol=1e-10, atol=1e-12)

def test_qsc_r1_unitary_is_unitary_s5_2():
    """Verify U @ U† = I for non-trivial parameters."""
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    U = cirq.unitary(gate)
    product = U @ U.conj().T
    np.testing.assert_allclose(product, np.eye(2), rtol=1e-10, atol=1e-12)

def test_qsc_r1_inverse_gate_s5_3():
    """Test __pow__(-1) produces the inverse gate."""
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    inv_gate = gate ** (-1)
    U = cirq.unitary(gate)
    U_inv = cirq.unitary(inv_gate)
    product = U @ U_inv
    np.testing.assert_allclose(product, np.eye(2), rtol=1e-10, atol=1e-12)

def test_qsc_r1_dag_gate_s5_4():
    """Test .dag() produces the conjugate transpose (inverse for unitary)."""
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    dag_gate = cirq.inverse(gate)
    U = cirq.unitary(gate)
    U_dag = cirq.unitary(dag_gate)
    np.testing.assert_allclose(U_dag, U.conj().T, rtol=1e-10, atol=1e-12)

def test_qsc_r1_from_matrix_roundtrip_s5_5():
    """Test from_matrix recovers a gate whose unitary matches the input (up to global phase)."""
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    U = cirq.unitary(gate)
    recovered = PhasedXZGate.from_matrix(U)
    U_recovered = cirq.unitary(recovered)
    overlap = np.trace(U.conj().T @ U_recovered) / 2
    np.testing.assert_allclose(abs(overlap), 1.0, rtol=1e-06, atol=1e-07)

# === Segment 6 ===
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate, _canonical_xza_mod_2, _clifford_as_phasedzx_params

def test_qsc_r2_pauli_expansion_all_four_keys_exact_s6_1():
    """Exercise all four keys ('I','X','Y','Z') in _pauli_expansion_ with exact values."""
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
    for key in ['I', 'X', 'Y', 'Z']:
        assert abs(pe[key]) > 1e-10, f"Key '{key}' coefficient is trivially zero"
        assert abs(pe[key].imag) > 1e-10 or abs(pe[key].real) > 1e-10

def test_qsc_r2_pauli_expansion_identity_gate_s6_2():
    """Pauli expansion of identity gate (x=0, z=0, a=0) should be just 'I' with coeff 1."""
    gate = PhasedXZGate(x_exponent=0.0, z_exponent=0.0, axis_phase_exponent=0.0)
    pe = gate._pauli_expansion_()
    np.testing.assert_allclose(pe['I'], 1.0 + 0j, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(pe['X'], 0j, atol=1e-14)
    np.testing.assert_allclose(pe['Y'], 0j, atol=1e-14)
    np.testing.assert_allclose(pe['Z'], 0j, atol=1e-14)

def test_qsc_r2_pauli_expansion_x_gate_s6_3():
    """Pauli expansion of X gate (x=1, z=0, a=0) should give X coefficient."""
    gate = PhasedXZGate(x_exponent=1.0, z_exponent=0.0, axis_phase_exponent=0.0)
    pe = gate._pauli_expansion_()
    np.testing.assert_allclose(pe['I'], 0j, atol=1e-14)
    np.testing.assert_allclose(pe['X'], 1.0 + 0j, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(pe['Y'], 0j, atol=1e-14)
    np.testing.assert_allclose(pe['Z'], 0j, atol=1e-14)

def test_qsc_r2_pauli_expansion_reconstructs_unitary_s6_4():
    """Pauli expansion must exactly reconstruct the unitary for arbitrary params."""
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    pe = gate._pauli_expansion_()
    u = cirq.unitary(gate)
    pauli_mats = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    reconstructed = sum((pe[k] * pauli_mats[k] for k in ['I', 'X', 'Y', 'Z']))
    np.testing.assert_allclose(reconstructed, u, rtol=1e-10, atol=1e-12)

def test_qsc_r2_pauli_expansion_parameterized_returns_not_implemented_s6_5():
    """Parameterized gate should return NotImplemented from _pauli_expansion_."""
    t = sympy.Symbol('t')
    gate = PhasedXZGate(x_exponent=t, z_exponent=0.5, axis_phase_exponent=0.0)
    result = gate._pauli_expansion_()
    assert result is NotImplemented

def test_qsc_r2_resolve_parameters_real_complex_to_float_s6_6():
    """Exercise lines 252, 257, 264: complex numbers that are Real get converted to float."""
    z_val = np.float64(0.73)
    x_val = np.float64(0.37)
    a_val = np.float64(0.19)
    gate = PhasedXZGate(x_exponent=x_val, z_exponent=z_val, axis_phase_exponent=a_val)

    class NumpyFloatResolver:

        def value_of(self, symbol, recursive):
            return symbol
    t_x = sympy.Symbol('t_x')
    t_z = sympy.Symbol('t_z')
    t_a = sympy.Symbol('t_a')
    gate = PhasedXZGate(x_exponent=t_x, z_exponent=t_z, axis_phase_exponent=t_a)
    resolver = cirq.ParamResolver({t_x: np.float64(0.37), t_z: np.float64(0.73), t_a: np.float64(0.19)})
    resolved = gate._resolve_parameters_(resolver, False)
    assert isinstance(resolved.x_exponent, float)
    assert isinstance(resolved.z_exponent, float)
    assert isinstance(resolved.axis_phase_exponent, float)
    np.testing.assert_allclose(resolved.x_exponent, 0.37, rtol=1e-12)
    np.testing.assert_allclose(resolved.z_exponent, 0.73, rtol=1e-12)
    np.testing.assert_allclose(resolved.axis_phase_exponent, 0.19, rtol=1e-12)

def test_qsc_r2_resolve_parameters_complex_raises_s6_7():
    """Exercise lines 254, 259, 267: complex (non-real) exponents should raise ValueError."""
    t_x = sympy.Symbol('t_x')
    t_z = sympy.Symbol('t_z')
    t_a = sympy.Symbol('t_a')
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=t_z, axis_phase_exponent=0.0)
    resolver = cirq.ParamResolver({t_z: complex(1.0, 2.0)})
    with pytest.raises(ValueError, match='Complex exponent'):
        gate._resolve_parameters_(resolver, False)
    gate = PhasedXZGate(x_exponent=t_x, z_exponent=0.5, axis_phase_exponent=0.0)
    resolver = cirq.ParamResolver({t_x: complex(0.5, 1.5)})
    with pytest.raises(ValueError, match='Complex exponent'):
        gate._resolve_parameters_(resolver, False)
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.5, axis_phase_exponent=t_a)
    resolver = cirq.ParamResolver({t_a: complex(0.0, 3.0)})
    with pytest.raises(ValueError, match='Complex exponent'):
        gate._resolve_parameters_(resolver, False)

def test_qsc_r2_resolve_parameters_all_float_passthrough_s6_8():
    """When all params are already float, _resolve_parameters_ should pass through."""
    t_x = sympy.Symbol('t_x')
    t_z = sympy.Symbol('t_z')
    t_a = sympy.Symbol('t_a')
    gate = PhasedXZGate(x_exponent=t_x, z_exponent=t_z, axis_phase_exponent=t_a)
    resolver = cirq.ParamResolver({t_x: 0.37, t_z: 0.73, t_a: 0.19})
    resolved = gate._resolve_parameters_(resolver, False)
    assert isinstance(resolved.x_exponent, float)
    assert isinstance(resolved.z_exponent, float)
    assert isinstance(resolved.axis_phase_exponent, float)
    np.testing.assert_allclose(resolved.x_exponent, 0.37, rtol=1e-12)
    np.testing.assert_allclose(resolved.z_exponent, 0.73, rtol=1e-12)
    np.testing.assert_allclose(resolved.axis_phase_exponent, 0.19, rtol=1e-12)

def test_qsc_r2_pauli_expansion_nontrivial_params_all_keys_nonzero_s6_9():
    """With non-trivial params, all four Pauli keys should have nonzero complex coefficients."""
    gate = PhasedXZGate(x_exponent=0.3, z_exponent=0.4, axis_phase_exponent=0.25)
    pe = gate._pauli_expansion_()
    assert set(pe.keys()) == {'I', 'X', 'Y', 'Z'}
    for key in ['I', 'X', 'Y', 'Z']:
        assert abs(pe[key]) > 1e-10, f"Key '{key}' unexpectedly zero"
    sum_sq = sum((abs(pe[k]) ** 2 for k in ['I', 'X', 'Y', 'Z']))
    np.testing.assert_allclose(sum_sq, 1.0, rtol=1e-10, atol=1e-12)

def test_qsc_r2_pauli_expansion_matches_cirq_protocol_s6_10():
    """Verify _pauli_expansion_ matches cirq's pauli_expansion protocol."""
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    pe_direct = gate._pauli_expansion_()
    pe_protocol = cirq.pauli_expansion(gate)
    for key in ['I', 'X', 'Y', 'Z']:
        np.testing.assert_allclose(pe_direct[key], pe_protocol[key], rtol=1e-12, atol=1e-14)

def test_qsc_r2_pauli_expansion_half_sqrt_x_s6_11():
    """Test sqrt(X) gate: x=0.5, z=0, a=0. Verify Y and Z keys are exercised."""
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    pe = gate._pauli_expansion_()
    phase = np.exp(1j * np.pi / 4)
    cx = np.cos(np.pi / 4)
    sx = np.sin(np.pi / 4)
    np.testing.assert_allclose(pe['I'], phase * cx, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(pe['X'], -1j * phase * sx, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(pe['Y'], 0j, atol=1e-14)
    np.testing.assert_allclose(pe['Z'], 0j, atol=1e-14)
    u = cirq.unitary(gate)
    pauli_mats = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    reconstructed = sum((pe[k] * pauli_mats[k] for k in ['I', 'X', 'Y', 'Z']))
    np.testing.assert_allclose(reconstructed, u, rtol=1e-10, atol=1e-12)

def test_qsc_r2_pauli_expansion_with_axis_phase_s6_12():
    """Test gate with nonzero axis_phase to exercise Y key with sin(z_angle + axis_angle)."""
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.3, axis_phase_exponent=0.7)
    pe = gate._pauli_expansion_()
    assert abs(pe['Y']) > 1e-10
    u = cirq.unitary(gate)
    pauli_mats = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    reconstructed = sum((pe[k] * pauli_mats[k] for k in ['I', 'X', 'Y', 'Z']))
    np.testing.assert_allclose(reconstructed, u, rtol=1e-10, atol=1e-12)

def test_qsc_r2_pauli_expansion_z_key_nonzero_s6_13():
    """Ensure Z key is nonzero when z_exponent != 0."""
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.5, axis_phase_exponent=0.0)
    pe = gate._pauli_expansion_()
    assert abs(pe['Z']) > 1e-10
    x_angle = np.pi * 0.5 / 2
    z_angle = np.pi * 0.5 / 2
    phase = np.exp(1j * (x_angle + z_angle))
    cx = np.cos(x_angle)
    exp_Z = -1j * phase * cx * np.sin(z_angle)
    np.testing.assert_allclose(pe['Z'], exp_Z, rtol=1e-12, atol=1e-14)

def test_qsc_r2_resolve_parameters_mixed_numpy_types_s6_14():
    """Exercise the Real-to-float conversion for each parameter independently."""
    t = sympy.Symbol('t')
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=t, axis_phase_exponent=0.0)
    resolver = cirq.ParamResolver({t: np.float64(0.7)})
    resolved = gate._resolve_parameters_(resolver, False)
    assert isinstance(resolved.z_exponent, float)
    np.testing.assert_allclose(resolved.z_exponent, 0.7, rtol=1e-12)
    gate = PhasedXZGate(x_exponent=t, z_exponent=0.5, axis_phase_exponent=0.0)
    resolver = cirq.ParamResolver({t: np.float64(0.3)})
    resolved = gate._resolve_parameters_(resolver, False)
    assert isinstance(resolved.x_exponent, float)
    np.testing.assert_allclose(resolved.x_exponent, 0.3, rtol=1e-12)
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.5, axis_phase_exponent=t)
    resolver = cirq.ParamResolver({t: np.float64(0.2)})
    resolved = gate._resolve_parameters_(resolver, False)
    assert isinstance(resolved.axis_phase_exponent, float)
    np.testing.assert_allclose(resolved.axis_phase_exponent, 0.2, rtol=1e-12)

def test_qsc_r2_pauli_expansion_multiple_random_gates_s6_15():
    """Test Pauli expansion for multiple random gates to ensure all keys are exercised."""
    rng = np.random.default_rng(42)
    pauli_mats = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    for _ in range(5):
        x = rng.uniform(0.01, 0.99)
        z = rng.uniform(0.01, 0.99)
        a = rng.uniform(0.01, 0.99)
        gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
        pe = gate._pauli_expansion_()
        assert set(pe.keys()) == {'I', 'X', 'Y', 'Z'}
        for key in ['I', 'X', 'Y', 'Z']:
            assert abs(pe[key]) > 1e-10, f"Key '{key}' zero for x={x}, z={z}, a={a}"
        u = cirq.unitary(gate)
        reconstructed = sum((pe[k] * pauli_mats[k] for k in ['I', 'X', 'Y', 'Z']))
        np.testing.assert_allclose(reconstructed, u, rtol=1e-10, atol=1e-12)

# === Segment 7 ===
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate, _canonical_xza_mod_2, _clifford_as_phasedzx_params

def test_qsc_r2_pauli_expansion_z_gate_s7_1():
    """Pauli expansion of Z gate (x=0, z=1, a=0) should give Z coefficient."""
    gate = PhasedXZGate(x_exponent=0.0, z_exponent=1.0, axis_phase_exponent=0.0)
    pe = gate._pauli_expansion_()
    u = cirq.unitary(gate)
    u_expected = np.array([[1, 0], [0, -1]], dtype=complex)
    np.testing.assert_allclose(u, u_expected, rtol=1e-12, atol=1e-14)
    pauli_mats = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    reconstructed = sum((pe[k] * pauli_mats[k] for k in ['I', 'X', 'Y', 'Z']))
    np.testing.assert_allclose(reconstructed, u, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(pe['I'], 0j, atol=1e-14)
    np.testing.assert_allclose(pe['X'], 0j, atol=1e-14)
    np.testing.assert_allclose(pe['Y'], 0j, atol=1e-14)
    np.testing.assert_allclose(pe['Z'], 1.0, rtol=1e-12, atol=1e-14)
