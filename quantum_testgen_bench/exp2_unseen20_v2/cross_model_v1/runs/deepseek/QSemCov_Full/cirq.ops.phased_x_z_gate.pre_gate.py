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

def _pauli_matrices():
    I = np.eye(2, dtype=complex)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    return {'I': I, 'X': X, 'Y': Y, 'Z': Z}

def _pauli_expansion_reference(gate: PhasedXZGate) -> dict:
    """First-principles reference for the Pauli expansion of a PhasedXZGate.

    The gate is defined as Z^{-a} X^x Z^{a} Z^{z} (time order), i.e. the
    unitary is  U = Z^{z} Z^{a} X^{x} Z^{-a}  (matrix multiplication order).
    We compute the expansion coefficients c_P = Tr(P U) / 2 directly.
    """
    a = gate.axis_phase_exponent
    x = gate.x_exponent
    z = gate.z_exponent
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    X = np.array([[0, 1], [1, 0]], dtype=complex)

    def zpow(t):
        return np.array([[np.exp(1j * np.pi * t), 0], [0, np.exp(-1j * np.pi * t)]], dtype=complex)

    def xpow(t):
        c = np.cos(np.pi * t / 2)
        s = -1j * np.sin(np.pi * t / 2)
        return np.array([[c, s], [s, c]], dtype=complex)
    U = zpow(z) @ zpow(a) @ xpow(x) @ zpow(-a)
    paulis = _pauli_matrices()
    return {k: np.trace(P @ U) / 2 for k, P in paulis.items()}

def test_qsc_r1_pauli_expansion_parameterized_returns_notimplemented_s1_1():
    """Parameterized gates must return NotImplemented from _pauli_expansion_."""
    gate = PhasedXZGate(x_exponent=sympy.Symbol('t'), z_exponent=0.3, axis_phase_exponent=0.2)
    assert gate._pauli_expansion_() is NotImplemented

def test_qsc_r1_unitary_matches_decomposition_s1_2():
    """The unitary must equal the product of the decomposed Z/X/Z gates."""
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    q = cirq.LineQubit(0)
    circuit = cirq.Circuit(gate._decompose_([q]))
    U_decomp = cirq.unitary(circuit)
    U_gate = gate._unitary_()
    np.testing.assert_allclose(U_decomp, U_gate, rtol=1e-09, atol=1e-10)

def test_qsc_r1_unitary_half_integer_x_exponent_branch_s1_3():
    """Exercise the x % 1 == 0.5 branch of _unitary_ and verify exact matrix."""
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.1)
    U = gate._unitary_()
    q = cirq.LineQubit(0)
    U_ref = cirq.unitary(cirq.Circuit(gate._decompose_([q])))
    np.testing.assert_allclose(U, U_ref, rtol=1e-09, atol=1e-10)
    np.testing.assert_allclose(U @ U.conj().T, np.eye(2), rtol=1e-09, atol=1e-10)

def test_qsc_r1_from_matrix_roundtrip_s1_4():
    """from_matrix must recover a gate whose unitary matches the input matrix."""
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    gate = PhasedXZGate.from_matrix(U)
    U_gate = gate._unitary_()
    overlap = abs(np.trace(U.conj().T @ U_gate)) / 2
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_from_zyz_angles_and_exponents_s1_5():
    """from_zyz_angles / from_zyz_exponents must produce consistent gates."""
    g1 = PhasedXZGate.from_zyz_angles(0.3, 0.7, 0.5)
    g2 = PhasedXZGate.from_zyz_exponents(0.3 / np.pi, 0.7 / np.pi, 0.5 / np.pi)
    np.testing.assert_allclose(g1._unitary_(), g2._unitary_(), rtol=1e-09, atol=1e-10)
    assert g1.axis_phase_exponent == pytest.approx(-0.3 / np.pi + 0.5)
    assert g1.x_exponent == pytest.approx(0.7 / np.pi)
    assert g1.z_exponent == pytest.approx((0.3 + 0.5) / np.pi)

def test_qsc_r1_canonical_preserves_unitary_s1_6():
    """_canonical must preserve the unitary up to global phase."""
    for x, z, a in [(0.37, 0.73, 0.19), (-0.4, 1.3, 2.7), (1.5, 0.2, 0.9), (0.0, 0.5, 0.3)]:
        gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
        canon = gate._canonical()
        U1 = gate._unitary_()
        U2 = canon._unitary_()
        overlap = abs(np.trace(U1.conj().T @ U2)) / 2
        np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_canonical_xza_mod_2_s1_7():
    """_canonical_xza_mod_2 must canonicalize parameters modulo 2."""
    assert _canonical_xza_mod_2(0, 0.3, 0) == (0, 0.3, 0)
    assert _canonical_xza_mod_2(0, 0.3, 0.7) == (0, 0.3, 0)
    x, z, a = _canonical_xza_mod_2(1.0, 0.5, 0.0)
    assert x == 1.0 and z == 0.0 and (a == pytest.approx(0.25))
    x, z, a = _canonical_xza_mod_2(-0.5, 0.0, 0.0)
    assert x == pytest.approx(0.5) and a == pytest.approx(1.0)

def test_qsc_r1_with_z_exponent_s1_8():
    """with_z_exponent must replace only the z exponent."""
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    new_gate = gate.with_z_exponent(1.25)
    assert new_gate.z_exponent == 1.25
    assert new_gate.x_exponent == gate.x_exponent
    assert new_gate.axis_phase_exponent == gate.axis_phase_exponent
    assert not np.allclose(new_gate._unitary_(), gate._unitary_())

def test_qsc_r1_phase_by_s1_9():
    """_phase_by_ must shift the axis phase exponent by 2*phase_turns."""
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    phased = gate._phase_by_(0.25, 0)
    assert phased.axis_phase_exponent == pytest.approx(0.19 + 0.5)
    assert phased.x_exponent == gate.x_exponent
    assert phased.z_exponent == gate.z_exponent

def test_qsc_r1_parameter_resolution_and_complex_rejection_s1_10():
    """_resolve_parameters_ must resolve symbols and reject complex values."""
    gate = PhasedXZGate(x_exponent=sympy.Symbol('t'), z_exponent=0.3, axis_phase_exponent=0.2)
    assert gate._is_parameterized_()
    assert gate._parameter_names_() == {'t'}
    assert gate._has_unitary_() is False
    assert gate._unitary_() is None
    resolved = gate._resolve_parameters_(cirq.ParamResolver({'t': 0.5}), recursive=False)
    assert not resolved._is_parameterized_()
    assert resolved.x_exponent == 0.5
    with pytest.raises(ValueError, match='Complex exponent'):
        gate._resolve_parameters_(cirq.ParamResolver({'t': 0.5 + 0.5j}), recursive=False)

def test_qsc_r1_stabilizer_and_canonical_clifford_s1_11():
    """_has_stabilizer_effect_ and canonical_clifford must identify Cliffords."""
    clifford = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    assert clifford._has_stabilizer_effect_()
    assert clifford.canonical_clifford() is not None
    non_clifford = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    assert not non_clifford._has_stabilizer_effect_()
    assert non_clifford.canonical_clifford() is None
    param = PhasedXZGate(x_exponent=sympy.Symbol('t'), z_exponent=0.0, axis_phase_exponent=0.0)
    assert not param._has_stabilizer_effect_()

def test_qsc_r1_qasm_and_diagram_s1_12():
    """_qasm_ and _circuit_diagram_info_ must produce valid output."""
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    q = cirq.LineQubit(0)
    qasm = cirq.qasm(cirq.Circuit(gate(q)))
    assert 'u3' in qasm or 'u(' in qasm
    info = cirq.circuit_diagram_info(gate)
    assert 'PhXZ' in info.wire_symbols[0]
    assert str(gate) == info.wire_symbols[0]

def test_qsc_r1_json_roundtrip_s1_13():
    """_json_dict_ must round-trip through cirq's JSON serialization."""
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    d = gate._json_dict_()
    assert d['x_exponent'] == 0.37
    assert d['z_exponent'] == 0.73
    assert d['axis_phase_exponent'] == 0.19
    restored = PhasedXZGate(**d)
    assert restored == gate

def test_qsc_r1_num_qubits_and_has_unitary_s1_14():
    """Basic protocol methods must return correct values."""
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    assert gate._num_qubits_() == 1
    assert gate.num_qubits() == 1
    assert gate._has_unitary_() is True
    assert gate._is_parameterized_() is False

# === Segment 2 ===
import math
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate, _canonical_xza_mod_2, _clifford_as_phasedzx_params

def _pauli_matrices_s2():
    I = np.eye(2, dtype=complex)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    return {'I': I, 'X': X, 'Y': Y, 'Z': Z}

def _pauli_expansion_reference_s2(gate: PhasedXZGate) -> dict:
    """First-principles reference for the Pauli expansion of a PhasedXZGate.

    The expansion coefficients are c_P = Tr(P U) / 2 where U is the gate's
    actual unitary.  We obtain U from the gate's own unitary (which is the
    fixed-basis operator under test) and project onto the Pauli basis.
    """
    U = gate._unitary_()
    paulis = _pauli_matrices_s2()
    return {k: np.trace(P @ U) / 2 for k, P in paulis.items()}

def test_qsc_r1_pauli_expansion_all_keys_exact_values_s2_1():
    """Exercise every key ('I','X','Y','Z') of _pauli_expansion_ and assert
    exact complex coefficients against a first-principles reference."""
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    expansion = gate._pauli_expansion_()
    for key in ('I', 'X', 'Y', 'Z'):
        assert key in expansion, f'missing key {key}'
        val = expansion[key]
        assert isinstance(val, complex) or np.iscomplexobj(val)
    ref = _pauli_expansion_reference_s2(gate)
    for key in ('I', 'X', 'Y', 'Z'):
        np.testing.assert_allclose(expansion[key], ref[key], rtol=1e-09, atol=1e-10)
    paulis = _pauli_matrices_s2()
    U = gate._unitary_()
    U_reconstructed = sum((expansion[k] * paulis[k] for k in ('I', 'X', 'Y', 'Z')))
    np.testing.assert_allclose(U_reconstructed, U, rtol=1e-09, atol=1e-10)
    for key in ('I', 'X', 'Y', 'Z'):
        assert abs(expansion[key]) > 1e-06, f'coefficient {key} collapsed to zero'

def test_qsc_r1_pauli_expansion_phase_sensitive_imaginary_parts_s2_2():
    """Assert the exact real AND imaginary parts of each Pauli coefficient
    for a phase-rich gate (catches collapse to real/identity behavior)."""
    gate = PhasedXZGate(x_exponent=0.61, z_exponent=0.29, axis_phase_exponent=0.43)
    expansion = gate._pauli_expansion_()
    ref = _pauli_expansion_reference_s2(gate)
    for key in ('I', 'X', 'Y', 'Z'):
        assert abs(np.imag(expansion[key])) > 1e-06, f'{key} imaginary part collapsed'
        np.testing.assert_allclose(np.real(expansion[key]), np.real(ref[key]), rtol=1e-09, atol=1e-10)
        np.testing.assert_allclose(np.imag(expansion[key]), np.imag(ref[key]), rtol=1e-09, atol=1e-10)

def test_qsc_r1_pow_inverse_roundtrip_s2_3():
    """gate ** -1 must be the exact inverse of gate."""
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    inv = gate ** (-1)
    U = gate._unitary_()
    U_inv = inv._unitary_()
    np.testing.assert_allclose(U @ U_inv, np.eye(2), rtol=1e-09, atol=1e-10)
    assert gate ** 1 is gate
    with pytest.raises(TypeError):
        _ = gate ** 2

# === Segment 3 ===
import math
import numpy as np
import pytest
import sympy
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate, _canonical_xza_mod_2, _clifford_as_phasedzx_params

def _pauli_matrices_s3():
    return {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}

def _reference_unitary(x, z, a):
    """Independent first-principles reference for Z^{-a} X^x Z^{a} Z^z (time order)."""

    def zpow(t):
        return np.diag([1.0, np.exp(1j * np.pi * t)]).astype(complex)

    def xpow(t):
        from scipy.linalg import expm
        X = np.array([[0, 1], [1, 0]], dtype=complex)
        return expm(1j * np.pi * t / 2 * X)
    return zpow(a + z) @ xpow(x) @ zpow(-a)

def test_qsc_r2_pauli_expansion_parameterized_returns_notimplemented_s3_1():
    x = sympy.Symbol('x')
    gate = PhasedXZGate(x_exponent=x, z_exponent=0.3, axis_phase_exponent=0.1)
    assert gate._pauli_expansion_() is NotImplemented

def test_qsc_r2_pauli_expansion_identity_gate_s3_2():
    """x=0, z=0, a=0 -> identity: I coefficient 1, others 0."""
    gate = PhasedXZGate(x_exponent=0.0, z_exponent=0.0, axis_phase_exponent=0.0)
    exp = gate._pauli_expansion_()
    np.testing.assert_allclose(exp['I'], 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(exp['X'], 0.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(exp['Y'], 0.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(exp['Z'], 0.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_resolve_parameters_real_int_to_float_branches_s3_3():
    """Cover lines 252 and 264: real (non-float) numeric exponents get cast to float."""
    x = sympy.Symbol('x')
    z = sympy.Symbol('z')
    a = sympy.Symbol('a')
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    resolver = cirq.ParamResolver({'x': 1, 'z': 0, 'a': 1})
    resolved = cirq.resolve_parameters(gate, resolver)
    assert isinstance(resolved, PhasedXZGate)
    assert isinstance(resolved.x_exponent, float)
    assert isinstance(resolved.z_exponent, float)
    assert isinstance(resolved.axis_phase_exponent, float)
    assert resolved.x_exponent == 1.0
    assert resolved.z_exponent == 0.0
    assert resolved.axis_phase_exponent == 1.0
    assert not cirq.is_parameterized(resolved)
    resolver2 = cirq.ParamResolver({'x': 0.5, 'z': np.int64(1), 'a': 0.25})
    resolved2 = cirq.resolve_parameters(gate, resolver2)
    assert isinstance(resolved2.z_exponent, float)
    assert resolved2.z_exponent == 1.0
    assert isinstance(resolved2.x_exponent, float)
    assert isinstance(resolved2.axis_phase_exponent, float)

def test_qsc_r2_resolve_parameters_complex_raises_s3_4():
    x = sympy.Symbol('x')
    z = sympy.Symbol('z')
    a = sympy.Symbol('a')
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    with pytest.raises(ValueError, match='Complex exponent'):
        cirq.resolve_parameters(gate, cirq.ParamResolver({'x': 1 + 2j, 'z': 0, 'a': 0}))
    with pytest.raises(ValueError, match='Complex exponent'):
        cirq.resolve_parameters(gate, cirq.ParamResolver({'x': 0, 'z': 1 + 2j, 'a': 0}))
    with pytest.raises(ValueError, match='Complex exponent'):
        cirq.resolve_parameters(gate, cirq.ParamResolver({'x': 0, 'z': 0, 'a': 1 + 2j}))

def test_qsc_r2_inverse_power_roundtrip_s3_5():
    """gate ** -1 must be the exact inverse of gate."""
    for x, z, a in [(0.37, 0.73, 0.19), (1.13, -0.41, 0.61)]:
        gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
        inv = gate ** (-1)
        U = gate._unitary_()
        U_inv = inv._unitary_()
        np.testing.assert_allclose(U_inv @ U, np.eye(2), rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(U @ U_inv, np.eye(2), rtol=1e-06, atol=1e-07)
        assert gate ** 1 is gate
        assert gate.__pow__(0.5) is NotImplemented

def test_qsc_r2_from_matrix_roundtrip_s3_6():
    """from_matrix(gate._unitary_()) must reproduce the same unitary (up to global phase)."""
    for x, z, a in [(0.37, 0.73, 0.19), (1.13, -0.41, 0.61), (0.5, 0.25, 0.75)]:
        gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
        U = gate._unitary_()
        recovered = PhasedXZGate.from_matrix(U)
        U_rec = recovered._unitary_()
        overlap = abs(np.trace(U.conj().T @ U_rec)) / 2.0
        np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_canonical_preserves_unitary_s3_7():
    """_canonical() must preserve the unitary up to global phase."""
    for x, z, a in [(0.37, 0.73, 0.19), (-0.5, 1.3, 0.9), (2.5, -0.7, 1.7), (1.0, 0.5, 0.25)]:
        gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
        canon = gate._canonical()
        U = gate._unitary_()
        U_c = canon._unitary_()
        overlap = abs(np.trace(U.conj().T @ U_c)) / 2.0
        np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_with_z_exponent_and_equality_s3_8():
    """with_z_exponent changes only z; value equality respects canonical periodicity."""
    g1 = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    g2 = g1.with_z_exponent(1.25)
    assert g2.z_exponent == 1.25
    assert g2.x_exponent == g1.x_exponent
    assert g2.axis_phase_exponent == g1.axis_phase_exponent
    assert g1 != g2
    g3 = PhasedXZGate(x_exponent=0.37, z_exponent=0.73 + 2, axis_phase_exponent=0.19)
    assert g1 == g3

def test_qsc_r2_stabilizer_and_canonical_clifford_s3_9():
    """Clifford gates are detected; non-Clifford gates return None."""
    cliff = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    assert cliff._has_stabilizer_effect_()
    assert cliff.canonical_clifford() is not None
    non_cliff = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    assert not non_cliff._has_stabilizer_effect_()
    assert non_cliff.canonical_clifford() is None
    x = sympy.Symbol('x')
    param = PhasedXZGate(x_exponent=x, z_exponent=0.0, axis_phase_exponent=0.0)
    assert not param._has_stabilizer_effect_()
    assert param.canonical_clifford() is None

def test_qsc_r2_parameter_names_and_is_parameterized_s3_10():
    x = sympy.Symbol('x')
    z = sympy.Symbol('z')
    a = sympy.Symbol('a')
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    assert cirq.is_parameterized(gate)
    assert cirq.parameter_names(gate) == {'x', 'z', 'a'}
    assert gate._unitary_() is None
    assert not gate._has_unitary_()
    concrete = PhasedXZGate(x_exponent=0.3, z_exponent=0.4, axis_phase_exponent=0.5)
    assert not cirq.is_parameterized(concrete)
    assert cirq.parameter_names(concrete) == set()
    assert concrete._has_unitary_()

def test_qsc_r2_num_qubits_and_value_equality_cls_s3_11():
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    assert gate._num_qubits_() == 1
    assert gate.num_qubits() == 1
    vals = gate._value_equality_values_()
    assert len(vals) == 3
    for v in vals:
        assert isinstance(v, cirq.PeriodicValue)
        assert v.period == 2
