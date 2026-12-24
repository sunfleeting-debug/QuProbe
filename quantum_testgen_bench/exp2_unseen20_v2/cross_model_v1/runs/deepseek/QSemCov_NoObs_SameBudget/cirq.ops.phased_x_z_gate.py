# === Segment 0 ===
import math
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate, _canonical_xza_mod_2, _clifford_as_phasedzx_params

def _random_unitary(rng):
    """Deterministic random 2x2 unitary via QR decomposition."""
    z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    q, r = np.linalg.qr(z)
    d = np.diagonal(r)
    ph = d / np.abs(d)
    return q * ph

def _assert_unitary_close(u, v, atol=1e-08):
    assert u.shape == v.shape == (2, 2)
    np.testing.assert_allclose(u @ u.conj().T, np.eye(2), atol=atol)
    np.testing.assert_allclose(u, v, atol=atol)

def test_constructor_and_properties_s0_1():
    g = PhasedXZGate(x_exponent=0.25, z_exponent=0.5, axis_phase_exponent=0.75)
    assert g.x_exponent == 0.25
    assert g.z_exponent == 0.5
    assert g.axis_phase_exponent == 0.75
    assert g.num_qubits() == 1
    assert g._num_qubits_() == 1
    assert g._has_unitary_() is True
    assert not cirq.is_parameterized(g)

def test_constructor_requires_keyword_args_s0_2():
    with pytest.raises(TypeError):
        PhasedXZGate(0.1, 0.2, 0.3)

def test_with_z_exponent_preserves_other_fields_s0_3():
    g = PhasedXZGate(x_exponent=0.3, z_exponent=0.4, axis_phase_exponent=0.5)
    g2 = g.with_z_exponent(1.25)
    assert g2.x_exponent == 0.3
    assert g2.axis_phase_exponent == 0.5
    assert g2.z_exponent == 1.25
    assert g.z_exponent == 0.4

def test_unitary_identity_and_paulis_s0_4():
    g = PhasedXZGate(x_exponent=0.0, z_exponent=0.0, axis_phase_exponent=0.0)
    np.testing.assert_allclose(cirq.unitary(g), np.eye(2), atol=1e-08)
    g = PhasedXZGate(x_exponent=1.0, z_exponent=0.0, axis_phase_exponent=0.0)
    np.testing.assert_allclose(cirq.unitary(g), cirq.unitary(cirq.X), atol=1e-08)
    g = PhasedXZGate(x_exponent=0.0, z_exponent=1.0, axis_phase_exponent=0.0)
    np.testing.assert_allclose(cirq.unitary(g), cirq.unitary(cirq.Z), atol=1e-08)
    g = PhasedXZGate(x_exponent=1.0, z_exponent=0.0, axis_phase_exponent=0.5)
    u = cirq.unitary(g)
    y = cirq.unitary(cirq.Y)
    phase = np.trace(u @ y.conj().T) / 2
    np.testing.assert_allclose(u, phase * y, atol=1e-08)

def test_decompose_matches_unitary_s0_5():
    rng = np.random.default_rng(7)
    q = cirq.LineQubit(0)
    for _ in range(8):
        x, z, a = rng.uniform(-1.5, 1.5, size=3)
        g = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
        circuit = cirq.Circuit(g._decompose_([q]))
        u_circuit = circuit.unitary(qubit_order=[q])
        np.testing.assert_allclose(u_circuit, cirq.unitary(g), atol=1e-08)

def test_from_zyz_exponents_relation_s0_6():
    g = PhasedXZGate.from_zyz_exponents(z0=0.3, y=0.4, z1=0.5)
    assert g.x_exponent == pytest.approx(0.4)
    assert g.z_exponent == pytest.approx(0.3 + 0.5)
    assert g.axis_phase_exponent == pytest.approx(-0.3 + 0.5)

def test_from_matrix_roundtrip_random_unitaries_s0_7():
    rng = np.random.default_rng(123)
    for _ in range(10):
        u = _random_unitary(rng)
        g = PhasedXZGate.from_matrix(u)
        u2 = cirq.unitary(g)
        phase = np.trace(u2 @ u.conj().T) / 2
        assert abs(abs(phase) - 1) < 1e-06
        np.testing.assert_allclose(u2, phase * u, atol=1e-06)

def test_from_matrix_known_gates_s0_8():
    for gate in (cirq.X, cirq.Y, cirq.Z, cirq.H, cirq.S, cirq.T):
        u = cirq.unitary(gate)
        g = PhasedXZGate.from_matrix(u)
        u2 = cirq.unitary(g)
        phase = np.trace(u2 @ u.conj().T) / 2
        np.testing.assert_allclose(u2, phase * u, atol=1e-06)

def test_canonical_ranges_s0_9():
    rng = np.random.default_rng(5)
    for _ in range(12):
        x, z, a = rng.uniform(-4, 4, size=3)
        c = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)._canonical()
        assert 0 <= c.x_exponent <= 1.0 + 1e-09
        assert -1.0 - 1e-09 <= c.z_exponent <= 1.0 + 1e-09
        assert -1.0 - 1e-09 <= c.axis_phase_exponent <= 1.0 + 1e-09

def test_canonical_x_zero_clears_axis_phase_s0_10():
    g = PhasedXZGate(x_exponent=0.0, z_exponent=0.3, axis_phase_exponent=0.7)
    c = g._canonical()
    assert c.x_exponent == 0.0
    assert c.axis_phase_exponent == 0.0

def test_canonical_x_one_absorbs_z_s0_11():
    g = PhasedXZGate(x_exponent=1.0, z_exponent=0.4, axis_phase_exponent=0.2)
    c = g._canonical()
    assert c.x_exponent == 1.0
    assert c.z_exponent == 0.0
    assert c.axis_phase_exponent == pytest.approx(0.2 + 0.2)

def test_canonical_negative_x_s0_12():
    g = PhasedXZGate(x_exponent=-0.3, z_exponent=0.0, axis_phase_exponent=0.0)
    c = g._canonical()
    assert c.x_exponent == pytest.approx(0.3)
    assert c.axis_phase_exponent == pytest.approx(1.0)

def test_canonical_x_greater_than_one_s0_13():
    g = PhasedXZGate(x_exponent=1.4, z_exponent=0.0, axis_phase_exponent=0.0)
    c = g._canonical()
    assert c.x_exponent == pytest.approx(0.6)
    assert c.axis_phase_exponent == pytest.approx(1.0)

def test_canonical_xza_mod_2_helper_s0_14():
    assert _canonical_xza_mod_2(0.0, 0.3, 0.7) == (0.0, 0.3, 0.0)
    x, z, a = _canonical_xza_mod_2(1.0, 0.4, 0.2)
    assert x == 1.0
    assert z == 0.0
    assert a == pytest.approx(0.4)
    x, z, a = _canonical_xza_mod_2(-0.3, 0.0, 0.0)
    assert x == pytest.approx(0.3)
    assert a == pytest.approx(1.0)
    x, z, a = _canonical_xza_mod_2(1.4, 0.0, 0.0)
    assert x == pytest.approx(0.6)
    assert a == pytest.approx(1.0)

def test_equality_canonical_equivalence_s0_15():
    g1 = PhasedXZGate(x_exponent=0.25, z_exponent=0.5, axis_phase_exponent=0.75)
    g2 = PhasedXZGate(x_exponent=0.25 + 2, z_exponent=0.5, axis_phase_exponent=0.75)
    assert g1 == g2
    assert hash(g1) == hash(g2)

def test_equality_different_gates_s0_16():
    g1 = PhasedXZGate(x_exponent=0.25, z_exponent=0.5, axis_phase_exponent=0.75)
    g2 = PhasedXZGate(x_exponent=0.25, z_exponent=0.5, axis_phase_exponent=0.8)
    assert g1 != g2

def test_equality_parameterized_s0_17():
    a = sympy.Symbol('a')
    g1 = PhasedXZGate(x_exponent=a, z_exponent=0.5, axis_phase_exponent=0.75)
    g2 = PhasedXZGate(x_exponent=a, z_exponent=0.5, axis_phase_exponent=0.75)
    g3 = PhasedXZGate(x_exponent=a, z_exponent=0.5, axis_phase_exponent=0.8)
    assert g1 == g2
    assert g1 != g3

def test_power_one_returns_self_s0_18():
    g = PhasedXZGate(x_exponent=0.3, z_exponent=0.4, axis_phase_exponent=0.5)
    assert g ** 1 is g

def test_power_neg_one_is_inverse_s0_19():
    rng = np.random.default_rng(21)
    for _ in range(8):
        x, z, a = rng.uniform(-1.5, 1.5, size=3)
        g = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
        inv = g ** (-1)
        u = cirq.unitary(g)
        u_inv = cirq.unitary(inv)
        np.testing.assert_allclose(u @ u_inv, np.eye(2), atol=1e-08)
        np.testing.assert_allclose(u_inv @ u, np.eye(2), atol=1e-08)

def test_power_other_returns_not_implemented_s0_20():
    g = PhasedXZGate(x_exponent=0.3, z_exponent=0.4, axis_phase_exponent=0.5)
    assert g.__pow__(2) is NotImplemented
    assert g.__pow__(0.5) is NotImplemented

def test_parameterized_gate_has_no_unitary_s0_21():
    a = sympy.Symbol('a')
    g = PhasedXZGate(x_exponent=a, z_exponent=0.5, axis_phase_exponent=0.75)
    assert cirq.is_parameterized(g)
    assert g._has_unitary_() is False
    assert cirq.unitary(g, default=None) is None

def test_parameter_names_s0_22():
    a, b, c = sympy.symbols('a b c')
    g = PhasedXZGate(x_exponent=a, z_exponent=b, axis_phase_exponent=c)
    assert cirq.parameter_names(g) == {'a', 'b', 'c'}

def test_resolve_parameters_s0_23():
    a, b, c = sympy.symbols('a b c')
    g = PhasedXZGate(x_exponent=a, z_exponent=b, axis_phase_exponent=c)
    resolved = cirq.resolve_parameters(g, {'a': 0.25, 'b': 0.5, 'c': 0.75})
    assert isinstance(resolved, PhasedXZGate)
    assert resolved.x_exponent == 0.25
    assert resolved.z_exponent == 0.5
    assert resolved.axis_phase_exponent == 0.75
    assert not cirq.is_parameterized(resolved)

def test_resolve_parameters_integer_becomes_float_s0_24():
    a = sympy.Symbol('a')
    g = PhasedXZGate(x_exponent=a, z_exponent=0.5, axis_phase_exponent=0.75)
    resolved = cirq.resolve_parameters(g, {'a': 1})
    assert isinstance(resolved.x_exponent, float)
    assert resolved.x_exponent == 1.0

def test_resolve_parameters_complex_raises_s0_25():
    a = sympy.Symbol('a')
    g = PhasedXZGate(x_exponent=a, z_exponent=0.5, axis_phase_exponent=0.75)
    with pytest.raises(ValueError, match='Complex exponent'):
        cirq.resolve_parameters(g, {'a': 1 + 2j})

def test_resolve_parameters_complex_z_raises_s0_26():
    a = sympy.Symbol('a')
    g = PhasedXZGate(x_exponent=0.5, z_exponent=a, axis_phase_exponent=0.75)
    with pytest.raises(ValueError, match='Complex exponent'):
        cirq.resolve_parameters(g, {'a': 1j})

def test_resolve_parameters_complex_axis_raises_s0_27():
    a = sympy.Symbol('a')
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.5, axis_phase_exponent=a)
    with pytest.raises(ValueError, match='Complex exponent'):
        cirq.resolve_parameters(g, {'a': 1j})

def test_phase_by_shifts_axis_phase_s0_28():
    g = PhasedXZGate(x_exponent=0.3, z_exponent=0.4, axis_phase_exponent=0.5)
    p = g._phase_by_(0.25, 0)
    assert p.x_exponent == 0.3
    assert p.z_exponent == 0.4
    assert p.axis_phase_exponent == pytest.approx(0.5 + 0.5)

def test_phase_by_qubit_index_assert_s0_29():
    g = PhasedXZGate(x_exponent=0.3, z_exponent=0.4, axis_phase_exponent=0.5)
    with pytest.raises(AssertionError):
        g._phase_by_(0.25, 1)

def test_pauli_expansion_matches_unitary_s0_30():
    rng = np.random.default_rng(33)
    paulis = {'I': np.eye(2), 'X': cirq.unitary(cirq.X), 'Y': cirq.unitary(cirq.Y), 'Z': cirq.unitary(cirq.Z)}
    for _ in range(8):
        x, z, a = rng.uniform(-1.5, 1.5, size=3)
        g = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
        expansion = g._pauli_expansion_()
        reconstructed = sum((coeff * paulis[name] for name, coeff in expansion.items()))
        np.testing.assert_allclose(reconstructed, cirq.unitary(g), atol=1e-08)

def test_pauli_expansion_parameterized_returns_not_implemented_s0_31():
    a = sympy.Symbol('a')
    g = PhasedXZGate(x_exponent=a, z_exponent=0.5, axis_phase_exponent=0.75)
    assert g._pauli_expansion_() is NotImplemented

def test_str_and_diagram_info_s0_32():
    g = PhasedXZGate(x_exponent=0.25, z_exponent=0.5, axis_phase_exponent=0.75)
    s = str(g)
    assert s.startswith('PhXZ(')
    assert 'a=0.75' in s
    assert 'x=0.25' in s
    assert 'z=0.5' in s

def test_repr_roundtrip_s0_33():
    g = PhasedXZGate(x_exponent=0.25, z_exponent=0.5, axis_phase_exponent=0.75)
    r = repr(g)
    assert r.startswith('cirq.PhasedXZGate(')
    g2 = eval(r, {'cirq': cirq})
    assert g2 == g

def test_json_dict_roundtrip_s0_34():
    g = PhasedXZGate(x_exponent=0.25, z_exponent=0.5, axis_phase_exponent=0.75)
    d = g._json_dict_()
    assert d['x_exponent'] == 0.25
    assert d['z_exponent'] == 0.5
    assert d['axis_phase_exponent'] == 0.75
    g2 = PhasedXZGate(**d)
    assert g2 == g

def test_has_stabilizer_effect_cliffords_s0_35():
    cliffords = [PhasedXZGate(x_exponent=0.0, z_exponent=0.0, axis_phase_exponent=0.0), PhasedXZGate(x_exponent=1.0, z_exponent=0.0, axis_phase_exponent=0.0), PhasedXZGate(x_exponent=0.0, z_exponent=1.0, axis_phase_exponent=0.0), PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0), PhasedXZGate(x_exponent=0.5, z_exponent=0.5, axis_phase_exponent=0.5), PhasedXZGate(x_exponent=1.0, z_exponent=0.0, axis_phase_exponent=0.25)]
    for g in cliffords:
        assert g._has_stabilizer_effect_() is True

def test_has_stabilizer_effect_non_cliffords_s0_36():
    non_cliffords = [PhasedXZGate(x_exponent=0.3, z_exponent=0.0, axis_phase_exponent=0.0), PhasedXZGate(x_exponent=0.0, z_exponent=0.3, axis_phase_exponent=0.0), PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.3)]
    for g in non_cliffords:
        assert g._has_stabilizer_effect_() is False

def test_has_stabilizer_effect_parameterized_false_s0_37():
    a = sympy.Symbol('a')
    g = PhasedXZGate(x_exponent=a, z_exponent=0.0, axis_phase_exponent=0.0)
    assert g._has_stabilizer_effect_() is False

def test_canonical_clifford_returns_none_for_non_clifford_s0_38():
    g = PhasedXZGate(x_exponent=0.3, z_exponent=0.0, axis_phase_exponent=0.0)
    assert g.canonical_clifford() is None

def test_canonical_clifford_returns_self_when_already_canonical_s0_39():
    g = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    c = g.canonical_clifford()
    assert c is g

def test_canonical_clifford_rounds_small_errors_s0_40():
    g = PhasedXZGate(x_exponent=0.5 + 1e-10, z_exponent=0.0, axis_phase_exponent=0.0)
    c = g.canonical_clifford()
    assert c is not None
    assert c.x_exponent == 0.5
    assert c.z_exponent == 0.0
    assert c.axis_phase_exponent == 0.0

def test_clifford_params_set_size_s0_41():
    params = _clifford_as_phasedzx_params()
    assert isinstance(params, frozenset)
    assert len(params) == 28
    assert (0.0, 0.0, 0.0) in params
    assert (1.0, 0.0, 1.75) in params

def test_qasm_output_s0_42():
    g = PhasedXZGate(x_exponent=0.25, z_exponent=0.5, axis_phase_exponent=0.75)
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit(g.on(q))
    qasm = circuit.to_qasm()
    assert 'u3(' in qasm or 'u(' in qasm or 'U(' in qasm
    assert 'q[0]' in qasm

def test_circuit_unitary_matches_gate_unitary_s0_43():
    q = cirq.LineQubit(0)
    g = PhasedXZGate(x_exponent=0.3, z_exponent=0.4, axis_phase_exponent=0.5)
    circuit = cirq.Circuit(g.on(q))
    np.testing.assert_allclose(circuit.unitary(qubit_order=[q]), cirq.unitary(g), atol=1e-08)

def test_gate_on_qubit_operation_s0_44():
    q = cirq.LineQubit(0)
    g = PhasedXZGate(x_exponent=0.3, z_exponent=0.4, axis_phase_exponent=0.5)
    op = g.on(q)
    assert op.qubits == (q,)
    np.testing.assert_allclose(cirq.unitary(op), cirq.unitary(g), atol=1e-08)

# === Segment 1 ===
import math
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate, _canonical_xza_mod_2, _clifford_as_phasedzx_params

def _ref_unitary(x, z, a):
    """First-principles reference: Z^{-a} X^x Z^{a} Z^z (time order)."""
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)

    def zpow(t):
        return np.diag([1.0, np.exp(1j * np.pi * t)]).astype(complex)

    def xpow(t):
        c = np.cos(np.pi * t / 2)
        s = np.sin(np.pi * t / 2)
        return np.exp(1j * np.pi * t / 2) * (c * np.eye(2) - 1j * s * X)
    return zpow(-a) @ xpow(x) @ zpow(a) @ zpow(z)

def _random_su2(seed):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def test_qsc_noobs_r1_decompose_matches_unitary_s1_1():
    x, z, a = (0.37, 0.73, 0.19)
    g = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    q = cirq.LineQubit(0)
    ops_list = list(cirq.decompose_once(g.on(q)))
    u_dec = np.eye(2, dtype=complex)
    for op in ops_list:
        u_dec = cirq.unitary(op) @ u_dec
    np.testing.assert_allclose(u_dec, cirq.unitary(g), rtol=1e-06, atol=1e-07)
    assert len(ops_list) == 3

def test_qsc_noobs_r1_pow_inverse_roundtrip_non_self_inverse_s1_2():
    x, z, a = (0.37, 0.73, 0.19)
    g = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    g_inv = g ** (-1)
    u = cirq.unitary(g)
    u_inv = cirq.unitary(g_inv)
    np.testing.assert_allclose(u @ u_inv, np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(u_inv, u.conj().T, rtol=1e-06, atol=1e-07)
    assert not np.allclose(u, u_inv, atol=0.001)
    assert g ** 1 is g
    assert g.__pow__(0.5) is NotImplemented

def test_qsc_noobs_r1_from_matrix_roundtrip_complex_unitary_s1_3():
    U = _random_su2(seed=42)
    g = PhasedXZGate.from_matrix(U)
    u = cirq.unitary(g)
    overlap = abs(np.trace(U.conj().T @ u)) / 2.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)
    g2 = PhasedXZGate.from_matrix(u)
    np.testing.assert_allclose(cirq.unitary(g2), u, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_from_zyz_angles_and_exponents_s1_4():
    z0, y, z1 = (0.37, 0.73, 0.19)
    g_ang = PhasedXZGate.from_zyz_angles(z0 * np.pi, y * np.pi, z1 * np.pi)
    g_exp = PhasedXZGate.from_zyz_exponents(z0, y, z1)
    np.testing.assert_allclose(cirq.unitary(g_ang), cirq.unitary(g_exp), rtol=1e-06, atol=1e-07)
    Z = np.diag([1.0, -1.0]).astype(complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)

    def zpow(t):
        return np.diag([1.0, np.exp(1j * np.pi * t)]).astype(complex)

    def ypow(t):
        c = np.cos(np.pi * t / 2)
        s = np.sin(np.pi * t / 2)
        return np.exp(1j * np.pi * t / 2) * (c * np.eye(2) - 1j * s * Y)
    ref = zpow(z1) @ ypow(y) @ zpow(z0)
    overlap = abs(np.trace(ref.conj().T @ cirq.unitary(g_exp))) / 2.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_pauli_expansion_matches_unitary_s1_5():
    x, z, a = (0.37, 0.73, 0.19)
    g = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    expansion = cirq.pauli_expansion(g)
    I = np.eye(2, dtype=complex)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    paulis = {'I': I, 'X': X, 'Y': Y, 'Z': Z}
    reconstructed = sum((expansion[k] * paulis[k] for k in expansion))
    np.testing.assert_allclose(reconstructed, cirq.unitary(g), rtol=1e-06, atol=1e-07)
    assert any((abs(np.imag(expansion[k])) > 0.001 for k in expansion))

def test_qsc_noobs_r1_canonical_xza_mod_2_exact_values_s1_6():
    assert _canonical_xza_mod_2(0, 0.3, 0.7) == (0, 0.3, 0.0)
    assert _canonical_xza_mod_2(0.5, 0.3, 0.7) == (0.5, 0.3, 0.7)
    x, z, a = _canonical_xza_mod_2(1.0, 0.5, 0.0)
    assert x == 1.0 and z == 0.0 and (a == pytest.approx(0.25))
    x, z, a = _canonical_xza_mod_2(-0.5, 0.0, 0.0)
    assert x == pytest.approx(0.5) and a == pytest.approx(1.0)
    x, z, a = _canonical_xza_mod_2(1.5, 0.0, 0.0)
    assert x == pytest.approx(0.5) and a == pytest.approx(1.0)

def test_qsc_noobs_r1_clifford_table_semantics_s1_7():
    table = _clifford_as_phasedzx_params()
    assert len(table) == 28
    for x, z, a in table:
        g = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
        assert cirq.has_stabilizer_effect(g)
        u = cirq.unitary(g)
        np.testing.assert_allclose(u @ u.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)
        for P in [np.array([[0, 1], [1, 0]], dtype=complex), np.array([[1, 0], [0, -1]], dtype=complex)]:
            conj = u @ P @ u.conj().T
            paulis = [np.eye(2), np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.array([[1, 0], [0, -1]])]
            best = max((abs(np.trace(conj.conj().T @ Q)) / 2.0 for Q in paulis))
            np.testing.assert_allclose(best, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_has_stabilizer_effect_and_canonical_clifford_s1_8():
    g_nc = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    assert not cirq.has_stabilizer_effect(g_nc)
    assert g_nc.canonical_clifford() is None
    g_c = PhasedXZGate(x_exponent=0.5 + 1e-10, z_exponent=0.0, axis_phase_exponent=0.5 - 1e-10)
    assert cirq.has_stabilizer_effect(g_c)
    cc = g_c.canonical_clifford()
    assert cc is not None
    assert cc.x_exponent == 0.5 and cc.z_exponent == 0.0 and (cc.axis_phase_exponent == 0.5)
    g_exact = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.5)
    assert g_exact.canonical_clifford() is g_exact

def test_qsc_noobs_r1_repr_str_json_roundtrip_s1_9():
    g = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    r = repr(g)
    assert 'cirq.PhasedXZGate(' in r
    g_rt = eval(r, {'cirq': cirq})
    assert g_rt == g
    s = str(g)
    assert s.startswith('PhXZ(')
    assert 'a=0.19' in s and 'x=0.37' in s and ('z=0.73' in s)
    d = cirq.to_json(g)
    g_json = cirq.read_json(json_text=d)
    assert g_json == g

def test_qsc_noobs_r1_num_qubits_and_has_unitary_s1_10():
    g = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    assert g.num_qubits() == 1
    assert g._num_qubits_() == 1
    assert cirq.has_unitary(g)
    assert g._has_unitary_()
    assert not g._is_parameterized_()
    t = sympy.Symbol('t')
    gp = PhasedXZGate(x_exponent=t, z_exponent=0.0, axis_phase_exponent=0.0)
    assert not gp._has_unitary_()
    assert gp._is_parameterized_()

def test_qsc_noobs_r1_phase_by_qubit_index_assertion_s1_11():
    g = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    with pytest.raises(AssertionError):
        g._phase_by_(0.1, 1)

def test_qsc_noobs_r1_circuit_diagram_info_s1_12():
    g = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    info = cirq.circuit_diagram_info(g)
    assert info.wire_symbols[0] == 'PhXZ(a=0.19,x=0.37,z=0.73)'

def test_qsc_noobs_r1_value_equality_values_cls_s1_13():
    g = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    cls = g._value_equality_values_cls_()
    assert cls is PhasedXZGate
    vals = g._value_equality_values_()
    assert len(vals) == 3
    for v in vals:
        assert v.period == 2

# === Segment 2 ===
import math
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate, _canonical_xza_mod_2, _clifford_as_phasedzx_params

def _ref_unitary_s2(x, z, a):
    """First-principles reference: Z^{-a} X^x Z^{a} Z^z (time order)."""
    X = np.array([[0, 1], [1, 0]], dtype=complex)

    def zpow(t):
        return np.diag([1.0, np.exp(1j * np.pi * t)]).astype(complex)

    def xpow(t):
        c = np.cos(np.pi * t / 2)
        s = np.sin(np.pi * t / 2)
        return np.exp(1j * np.pi * t / 2) * (c * np.eye(2) - 1j * s * X)
    return zpow(-a) @ xpow(x) @ zpow(a) @ zpow(z)

def _assert_unitary_equiv(u, ref, rtol=1e-06, atol=1e-07):
    """Gauge-invariant comparison of 2x2 unitaries up to global phase."""
    overlap = abs(np.trace(ref.conj().T @ u)) / u.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=rtol, atol=atol)
    paulis = [np.eye(2, dtype=complex), np.array([[0, 1], [1, 0]], dtype=complex), np.array([[0, -1j], [1j, 0]], dtype=complex), np.array([[1, 0], [0, -1]], dtype=complex)]
    for P in paulis:
        for Q in paulis:
            lhs = np.real(np.trace(u.conj().T @ P @ u @ Q)) / 2
            rhs = np.real(np.trace(ref.conj().T @ P @ ref @ Q)) / 2
            np.testing.assert_allclose(lhs, rhs, rtol=rtol, atol=atol)

def test_qsc_noobs_r1_canonical_preserves_unitary_s2_1():
    for x, z, a in [(0.37, 0.73, 0.19), (-0.37, 0.73, 0.19), (1.37, 0.73, 0.19), (0.37, 2.73, 0.19), (0.37, 0.73, 2.19), (1.0, 0.73, 0.19)]:
        g = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
        c = g._canonical()
        _assert_unitary_equiv(cirq.unitary(c), cirq.unitary(g))
        assert 0.0 <= c.x_exponent <= 1.0
        assert -1.0 <= c.z_exponent <= 1.0
        assert -1.0 <= c.axis_phase_exponent <= 1.0

# === Segment 3 ===
import math
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate, _canonical_xza_mod_2, _clifford_as_phasedzx_params

def _ref_unitary_s3(x, z, a):
    """Independent first-principles reference for PhasedXZGate unitary.

    Gate is Z^{-a} X^x Z^{a} Z^z in time order, i.e. matrix product
    Z^z @ Z^a @ X^x @ Z^{-a} (rightmost applied first).
    """

    def zpow(t):
        return np.diag([1.0, np.exp(1j * np.pi * t)])

    def xpow(t):
        c = math.cos(np.pi * t / 2)
        s = -1j * math.sin(np.pi * t / 2)
        return np.array([[c, s], [s, c]], dtype=complex)
    return zpow(z) @ zpow(a) @ xpow(x) @ zpow(-a)

def test_qsc_noobs_r2_resolve_parameters_complex_raises_for_each_exponent_s3_1():
    """Complex (non-real) resolved exponents must raise ValueError for each slot."""
    a, x, z = sympy.symbols('a x z')
    g = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    with pytest.raises(ValueError, match='Complex exponent'):
        cirq.resolve_parameters(g, cirq.ParamResolver({z: 1 + 2j, x: 0.5, a: 0.25}))
    with pytest.raises(ValueError, match='Complex exponent'):
        cirq.resolve_parameters(g, cirq.ParamResolver({z: 0.5, x: 1 - 1j, a: 0.25}))
    with pytest.raises(ValueError, match='Complex exponent'):
        cirq.resolve_parameters(g, cirq.ParamResolver({z: 0.5, x: 0.5, a: 0.25j}))

def test_qsc_noobs_r2_decompose_matches_unitary_and_inverse_roundtrip_s3_2():
    """Decomposition Z^-a X^x Z^(a+z) must reproduce the gate unitary; inverse round-trips."""
    q = cirq.LineQubit(0)
    g = PhasedXZGate(x_exponent=0.73, z_exponent=1.19, axis_phase_exponent=0.37)
    circuit = cirq.Circuit(g._decompose_([q]))
    u_circuit = cirq.unitary(circuit)
    np.testing.assert_allclose(u_circuit, cirq.unitary(g), rtol=1e-06, atol=1e-07)
    g_inv = g ** (-1)
    u_fwd = cirq.unitary(g)
    u_inv = cirq.unitary(g_inv)
    np.testing.assert_allclose(u_inv @ u_fwd, np.eye(2), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(u_fwd @ u_inv, np.eye(2), rtol=1e-06, atol=1e-07)
    assert g ** 1 is g
    assert g.__pow__(0.5) is NotImplemented

def test_qsc_noobs_r2_from_matrix_roundtrip_and_zyz_consistency_s3_3():
    """from_matrix / from_zyz_angles must reproduce the same unitary up to global phase."""
    rng = np.random.default_rng(7)
    for _ in range(5):
        z0, y, z1 = rng.uniform(-np.pi, np.pi, size=3)
        g = PhasedXZGate.from_zyz_angles(float(z0), float(y), float(z1))
        u = cirq.unitary(g)
        rz0 = np.diag([1.0, np.exp(1j * z0)])
        rz1 = np.diag([1.0, np.exp(1j * z1)])
        ry = np.array([[math.cos(y / 2), -math.sin(y / 2)], [math.sin(y / 2), math.cos(y / 2)]], dtype=complex)
        u_ref = rz1 @ ry @ rz0
        overlap = abs(np.trace(u_ref.conj().T @ u)) / 2.0
        np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)
        g2 = PhasedXZGate.from_matrix(u)
        u2 = cirq.unitary(g2)
        overlap2 = abs(np.trace(u.conj().T @ u2)) / 2.0
        np.testing.assert_allclose(overlap2, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_canonical_xza_mod_2_boundaries_s3_4():
    """Boundary behavior of _canonical_xza_mod_2 for negative, zero, and >1 x."""
    assert _canonical_xza_mod_2(0, 0.3, 0.7) == (0, 0.3, 0)
    x, z, a = _canonical_xza_mod_2(-0.5, 0.3, 0.0)
    np.testing.assert_allclose(x, 0.5)
    np.testing.assert_allclose(z, 0.3)
    np.testing.assert_allclose(a, 1.0)
    x, z, a = _canonical_xza_mod_2(1.5, 0.0, 0.0)
    np.testing.assert_allclose(x, 0.5)
    np.testing.assert_allclose(z, 0.0)
    np.testing.assert_allclose(a, 1.0)
    x, z, a = _canonical_xza_mod_2(1.0, 0.5, 0.0)
    np.testing.assert_allclose(x, 1.0)
    np.testing.assert_allclose(z, 0.0)
    np.testing.assert_allclose(a, 0.25)

def test_qsc_noobs_r2_stabilizer_and_canonical_clifford_s3_5():
    """Clifford detection and canonical_clifford must agree with the table and unitary."""
    gx = PhasedXZGate(x_exponent=1.0, z_exponent=0.0, axis_phase_exponent=0.0)
    assert cirq.has_stabilizer_effect(gx)
    assert gx.canonical_clifford() == gx
    np.testing.assert_allclose(cirq.unitary(gx), cirq.unitary(cirq.X), rtol=1e-06, atol=1e-07)
    gx_pert = PhasedXZGate(x_exponent=1.0 + 1e-09, z_exponent=0.0, axis_phase_exponent=0.0)
    assert cirq.has_stabilizer_effect(gx_pert)
    snapped = gx_pert.canonical_clifford()
    assert snapped is not None
    assert snapped == gx
    g_nc = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.11)
    assert not cirq.has_stabilizer_effect(g_nc)
    assert g_nc.canonical_clifford() is None
    g_param = PhasedXZGate(x_exponent=sympy.Symbol('t'), z_exponent=0.0, axis_phase_exponent=0.0)
    assert not cirq.has_stabilizer_effect(g_param)
    assert g_param.canonical_clifford() is None
    for x, z, a in _clifford_as_phasedzx_params():
        g = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
        assert cirq.has_stabilizer_effect(g), (x, z, a)

def test_qsc_noobs_r2_pauli_expansion_matches_unitary_s3_6():
    """Pauli expansion coefficients must reconstruct the exact unitary matrix."""
    paulis = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    g = PhasedXZGate(x_exponent=0.73, z_exponent=1.19, axis_phase_exponent=0.37)
    expansion = g._pauli_expansion_()
    u_recon = sum((coeff * paulis[name] for name, coeff in expansion.items()))
    np.testing.assert_allclose(u_recon, cirq.unitary(g), rtol=1e-06, atol=1e-07)
    g_param = PhasedXZGate(x_exponent=sympy.Symbol('t'), z_exponent=0.0, axis_phase_exponent=0.0)
    assert g_param._pauli_expansion_() is NotImplemented

def test_qsc_noobs_r2_repr_str_json_roundtrip_s3_7():
    """repr/str/json must round-trip to an equal gate with identical unitary."""
    g = PhasedXZGate(x_exponent=0.73, z_exponent=1.19, axis_phase_exponent=0.37)
    assert eval(repr(g), {'cirq': cirq}) == g
    assert 'PhXZ(' in str(g)
    d = cirq.to_json(g)
    g_back = cirq.read_json(json_text=d)
    assert g_back == g
    np.testing.assert_allclose(cirq.unitary(g_back), cirq.unitary(g), rtol=1e-06, atol=1e-07)

# === Segment 4 ===
import math
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate, _canonical_xza_mod_2, _clifford_as_phasedzx_params

def _ref_unitary_s4(x, z, a):
    """Independent first-principles reference for PhasedXZGate unitary.

    Gate is Z^{-a} X^x Z^{a} Z^z in time order, i.e. matrix product
    Z^z @ Z^a @ X^x @ Z^{-a} (rightmost applied first).
    """

    def zpow(t):
        return np.diag([1.0, np.exp(1j * np.pi * t)])

    def xpow(t):
        c = math.cos(np.pi * t / 2)
        s = -1j * math.sin(np.pi * t / 2)
        return np.array([[c, s], [s, c]], dtype=complex)
    return zpow(z) @ zpow(a) @ xpow(x) @ zpow(-a)

def _assert_unitary_equivalent(u, u_ref, rtol=1e-06, atol=1e-07):
    """Assert two 2x2 unitaries agree up to a global phase."""
    d = u.shape[0]
    overlap = abs(np.trace(u_ref.conj().T @ u)) / d
    np.testing.assert_allclose(overlap, 1.0, rtol=rtol, atol=atol)
    phase = np.trace(u_ref.conj().T @ u)
    phase = phase / abs(phase)
    np.testing.assert_allclose(u, phase * u_ref, rtol=rtol, atol=atol)

def test_qsc_noobs_r2_resolve_parameters_symbolic_to_real_and_unitary_consistency_s4_1():
    """Symbolic resolution to real numbers must produce a unitary matching the reference."""
    a, x, z = sympy.symbols('a x z')
    g = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    assert cirq.parameter_names(g) == {'a', 'x', 'z'}
    assert g._unitary_() is None
    vals = {a: 0.37, x: 0.73, z: 1.19}
    resolved = cirq.resolve_parameters(g, cirq.ParamResolver(vals))
    assert not cirq.is_parameterized(resolved)
    assert isinstance(resolved.x_exponent, float)
    assert isinstance(resolved.z_exponent, float)
    assert isinstance(resolved.axis_phase_exponent, float)
    u = cirq.unitary(resolved)
    u_ref = _ref_unitary_s4(0.73, 1.19, 0.37)
    _assert_unitary_equivalent(u, u_ref)
    np.testing.assert_allclose(u @ u.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)
    nested = cirq.ParamResolver({'x': sympy.Integer(1), 'z': sympy.Rational(1, 2), 'a': 0})
    resolved_nested = cirq.resolve_parameters(g, nested, recursive=True)
    assert isinstance(resolved_nested.x_exponent, float)
    assert isinstance(resolved_nested.z_exponent, float)
    assert isinstance(resolved_nested.axis_phase_exponent, float)
    np.testing.assert_allclose(resolved_nested.x_exponent, 1.0)
    np.testing.assert_allclose(resolved_nested.z_exponent, 0.5)
    np.testing.assert_allclose(resolved_nested.axis_phase_exponent, 0.0)

def test_qsc_noobs_r2_unitary_matches_reference_on_generic_complex_angles_s4_2():
    """Differential cross-check of _unitary_ against independent Z-X-Z reference."""
    rng = np.random.default_rng(42)
    for _ in range(8):
        x, z, a = rng.uniform(-2.0, 2.0, size=3)
        g = PhasedXZGate(x_exponent=float(x), z_exponent=float(z), axis_phase_exponent=float(a))
        u = cirq.unitary(g)
        u_ref = _ref_unitary_s4(float(x), float(z), float(a))
        _assert_unitary_equivalent(u, u_ref)
        np.testing.assert_allclose(u @ u.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(abs(np.linalg.det(u)), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_half_integer_x_exponent_branch_s4_3():
    """Exercise the x % 1 == 0.5 special-case branch of _unitary_."""
    for x in (0.5, 1.5, -0.5, 2.5):
        g = PhasedXZGate(x_exponent=x, z_exponent=0.3, axis_phase_exponent=0.7)
        u = cirq.unitary(g)
        u_ref = _ref_unitary_s4(x, 0.3, 0.7)
        _assert_unitary_equivalent(u, u_ref)
        np.testing.assert_allclose(u @ u.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_phase_by_and_with_z_exponent_covariance_s4_4():
    """_phase_by_ shifts axis phase; with_z_exponent replaces z while preserving x and a."""
    g = PhasedXZGate(x_exponent=0.73, z_exponent=1.19, axis_phase_exponent=0.37)
    phased = g._phase_by_(0.25, 0)
    assert phased.x_exponent == g.x_exponent
    assert phased.z_exponent == g.z_exponent
    np.testing.assert_allclose(phased.axis_phase_exponent, 0.37 + 0.5)
    gz = g.with_z_exponent(0.5)
    assert gz.x_exponent == g.x_exponent
    assert gz.axis_phase_exponent == g.axis_phase_exponent
    assert gz.z_exponent == 0.5
    _assert_unitary_equivalent(cirq.unitary(gz), _ref_unitary_s4(0.73, 0.5, 0.37))
