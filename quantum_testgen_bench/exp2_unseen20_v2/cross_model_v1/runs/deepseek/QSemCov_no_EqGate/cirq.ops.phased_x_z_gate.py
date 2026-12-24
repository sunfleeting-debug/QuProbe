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
    Zp = lambda t: np.diag([1.0, np.exp(1j * np.pi * t)]).astype(complex)
    Xp = lambda t: np.array([[np.cos(np.pi * t / 2), -1j * np.sin(np.pi * t / 2)], [-1j * np.sin(np.pi * t / 2), np.cos(np.pi * t / 2)]], dtype=complex)
    U = Zp(z) @ Zp(a) @ Xp(x) @ Zp(-a)
    P = _pauli_matrices()
    return {k: np.trace(P[k] @ U) / 2 for k in ('I', 'X', 'Y', 'Z')}

def test_qsc_r1_pauli_expansion_parameterized_returns_notimplemented_s1_1():
    """Parameterized gate must return NotImplemented from _pauli_expansion_."""
    gate = PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=0.3, axis_phase_exponent=0.2)
    assert gate._pauli_expansion_() is NotImplemented

def test_qsc_r1_from_matrix_roundtrip_s1_2():
    """from_matrix must recover a gate whose unitary matches the input matrix
    up to global phase."""
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    gate = PhasedXZGate.from_matrix(U)
    U_gate = gate._unitary_()
    overlap = abs(np.trace(U.conj().T @ U_gate)) / 2
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_canonical_xza_mod_2_s1_3():
    """_canonical_xza_mod_2 must normalize exponents modulo 2 and handle the
    x==1 special case."""
    assert _canonical_xza_mod_2(0, 0.3, 0) == (0, 0.3, 0)
    x, z, a = _canonical_xza_mod_2(1.0, 0.5, 0.0)
    assert x == 1.0
    assert z == 0.0
    assert a == pytest.approx(0.25)
    x, z, a = _canonical_xza_mod_2(-0.5, 0.0, 0.0)
    assert x == pytest.approx(0.5)
    assert a == pytest.approx(1.0)

def test_qsc_r1_phase_by_s1_4():
    """_phase_by_ must shift the axis phase exponent by 2*phase_turns."""
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    phased = gate._phase_by_(0.25, 0)
    assert phased.axis_phase_exponent == pytest.approx(0.19 + 0.5)
    assert phased.x_exponent == gate.x_exponent
    assert phased.z_exponent == gate.z_exponent

def test_qsc_r1_with_z_exponent_s1_5():
    """with_z_exponent must replace only the z exponent."""
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    g2 = gate.with_z_exponent(1.25)
    assert g2.z_exponent == 1.25
    assert g2.x_exponent == gate.x_exponent
    assert g2.axis_phase_exponent == gate.axis_phase_exponent

def test_qsc_r1_parameter_resolution_and_complex_rejection_s1_6():
    """_resolve_parameters_ must substitute symbols and reject complex values."""
    gate = PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=sympy.Symbol('z'), axis_phase_exponent=sympy.Symbol('a'))
    assert gate._is_parameterized_()
    assert gate._parameter_names_() == {'x', 'z', 'a'}
    assert gate._unitary_() is None
    assert not gate._has_unitary_()
    resolved = gate._resolve_parameters_(cirq.ParamResolver({'x': 0.37, 'z': 0.73, 'a': 0.19}), recursive=False)
    assert not resolved._is_parameterized_()
    np.testing.assert_allclose(resolved._unitary_(), PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)._unitary_(), rtol=1e-09, atol=1e-10)
    with pytest.raises(ValueError, match='Complex exponent'):
        gate._resolve_parameters_(cirq.ParamResolver({'x': 0.3 + 0.1j, 'z': 0.2, 'a': 0.1}), recursive=False)

def test_qsc_r1_stabilizer_and_canonical_clifford_s1_7():
    """_has_stabilizer_effect_ and canonical_clifford must identify Cliffords."""
    cliff = PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    assert cliff._has_stabilizer_effect_()
    assert cliff.canonical_clifford() is not None
    non_cliff = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    assert not non_cliff._has_stabilizer_effect_()
    assert non_cliff.canonical_clifford() is None
    param = PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=0.0, axis_phase_exponent=0.0)
    assert not param._has_stabilizer_effect_()

def test_qsc_r1_repr_str_diagram_json_s1_8():
    """repr/str/diagram/json must be consistent and round-trip."""
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    r = repr(gate)
    assert 'PhasedXZGate' in r
    assert 'x_exponent=0.37' in r
    assert 'z_exponent=0.73' in r
    assert 'axis_phase_exponent=0.19' in r
    s = str(gate)
    assert s.startswith('PhXZ(')
    assert 'x=0.37' in s
    d = gate._json_dict_()
    assert d['x_exponent'] == 0.37
    assert d['z_exponent'] == 0.73
    assert d['axis_phase_exponent'] == 0.19
    assert gate._num_qubits_() == 1
    assert gate.num_qubits() == 1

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

    The gate is defined as Z^{-a} X^x Z^{a} Z^{z} (time order), i.e. the
    unitary is  U = Z^{z} Z^{a} X^{x} Z^{-a}  (matrix multiplication order).
    We compute the expansion coefficients c_P = Tr(P U) / 2 directly.
    """
    a = gate.axis_phase_exponent
    x = gate.x_exponent
    z = gate.z_exponent
    Zp = lambda t: np.diag([1.0, np.exp(1j * np.pi * t)]).astype(complex)
    Xp = lambda t: np.array([[np.cos(np.pi * t / 2), -1j * np.sin(np.pi * t / 2)], [-1j * np.sin(np.pi * t / 2), np.cos(np.pi * t / 2)]], dtype=complex)
    U = Zp(z) @ Zp(a) @ Xp(x) @ Zp(-a)
    P = _pauli_matrices_s2()
    return {k: np.trace(P[k] @ U) / 2 for k in ('I', 'X', 'Y', 'Z')}

def test_qsc_r1_qasm_s2_1():
    """_qasm_ must emit a valid u3 gate string."""
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    q = cirq.LineQubit(0)
    args = cirq.QasmArgs(qubit_id_map={q: 'q[0]'})
    out = gate._qasm_(args, (q,))
    assert out is not None
    assert 'u3(' in out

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

def test_qsc_r2_pauli_expansion_closed_form_coefficients_s3_1():
    """Verify the exact closed-form coefficient formulas for each key."""
    x, z, a = (0.37, 0.73, 0.19)
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    exp = gate._pauli_expansion_()
    x_angle = np.pi * x / 2
    z_angle = np.pi * z / 2
    axis_angle = np.pi * a
    phase = np.exp(1j * (x_angle + z_angle))
    cx, sx = (np.cos(x_angle), np.sin(x_angle))
    np.testing.assert_allclose(exp['I'], phase * cx * np.cos(z_angle), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(exp['X'], -1j * phase * sx * np.cos(z_angle + axis_angle), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(exp['Y'], -1j * phase * sx * np.sin(z_angle + axis_angle), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(exp['Z'], -1j * phase * cx * np.sin(z_angle), rtol=1e-06, atol=1e-07)
    for k in ('I', 'X', 'Y', 'Z'):
        assert abs(exp[k]) > 0.001, f'coefficient {k} collapsed to ~0'

def test_qsc_r2_pauli_expansion_parameterized_returns_notimplemented_s3_2():
    t = sympy.Symbol('t')
    gate = PhasedXZGate(x_exponent=t, z_exponent=0.3, axis_phase_exponent=0.1)
    assert gate._pauli_expansion_() is NotImplemented

def test_qsc_r2_resolve_parameters_int_coercion_all_three_s3_3():
    """Exercise the int->float coercion branches for z, x, and axis_phase exponents."""
    t = sympy.Symbol('t')
    gate = PhasedXZGate(x_exponent=t, z_exponent=t, axis_phase_exponent=t)
    resolved = cirq.resolve_parameters(gate, cirq.ParamResolver({'t': 1}))
    assert isinstance(resolved, PhasedXZGate)
    assert isinstance(resolved.x_exponent, float)
    assert isinstance(resolved.z_exponent, float)
    assert isinstance(resolved.axis_phase_exponent, float)
    assert resolved.x_exponent == 1.0
    assert resolved.z_exponent == 1.0
    assert resolved.axis_phase_exponent == 1.0
    np.testing.assert_allclose(cirq.unitary(resolved), cirq.unitary(PhasedXZGate(x_exponent=1.0, z_exponent=1.0, axis_phase_exponent=1.0)), rtol=1e-06, atol=1e-07)

def test_qsc_r2_resolve_parameters_complex_raises_for_each_exponent_s3_4():
    t = sympy.Symbol('t')
    for kwargs in (dict(x_exponent=t, z_exponent=0.3, axis_phase_exponent=0.1), dict(x_exponent=0.3, z_exponent=t, axis_phase_exponent=0.1), dict(x_exponent=0.3, z_exponent=0.1, axis_phase_exponent=t)):
        gate = PhasedXZGate(**kwargs)
        with pytest.raises(ValueError, match='Complex exponent'):
            cirq.resolve_parameters(gate, cirq.ParamResolver({'t': 1 + 2j}))

def test_qsc_r2_resolve_parameters_recursive_and_float_preserved_s3_5():
    t = sympy.Symbol('t')
    gate = PhasedXZGate(x_exponent=t, z_exponent=0.3, axis_phase_exponent=0.1)
    resolved = cirq.resolve_parameters(gate, cirq.ParamResolver({'t': 0.5}))
    assert isinstance(resolved.x_exponent, float)
    assert resolved.x_exponent == 0.5
    assert resolved.z_exponent == 0.3
    assert resolved.axis_phase_exponent == 0.1

def test_qsc_r2_inverse_power_roundtrip_s3_6():
    """[O3] gate ** -1 must be the exact inverse of gate."""
    for x, z, a in [(0.37, 0.73, 0.19), (1.13, -0.41, 0.62)]:
        gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
        inv = gate ** (-1)
        U = cirq.unitary(gate)
        U_inv = cirq.unitary(inv)
        np.testing.assert_allclose(U_inv @ U, np.eye(2), rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(U @ U_inv, np.eye(2), rtol=1e-06, atol=1e-07)
        assert gate ** 1 is gate

def test_qsc_r2_from_matrix_roundtrip_s3_7():
    """[O3] from_matrix(gate._unitary_()) recovers the same unitary."""
    for x, z, a in [(0.37, 0.73, 0.19), (1.13, -0.41, 0.62), (0.5, 0.25, 0.75)]:
        gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
        U = cirq.unitary(gate)
        recovered = PhasedXZGate.from_matrix(U)
        U_rec = cirq.unitary(recovered)
        overlap = abs(np.trace(U.conj().T @ U_rec)) / 2.0
        np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_phase_by_covariance_s3_8():
    """[O2] _phase_by_ shifts axis_phase_exponent by 2*phase_turns."""
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    phased = gate._phase_by_(0.25, 0)
    assert isinstance(phased, PhasedXZGate)
    np.testing.assert_allclose(phased.axis_phase_exponent, 0.19 + 0.5, rtol=1e-12, atol=1e-12)
    assert phased.x_exponent == 0.37
    assert phased.z_exponent == 0.73

def test_qsc_r2_canonical_xza_mod_2_boundaries_s3_9():
    assert _canonical_xza_mod_2(0.0, 0.3, 0.7) == (0.0, 0.3, 0.0)
    x, z, a = _canonical_xza_mod_2(-0.5, 0.0, 0.0)
    np.testing.assert_allclose(x, 0.5, atol=1e-12)
    np.testing.assert_allclose(a, 1.0, atol=1e-12)
    x, z, a = _canonical_xza_mod_2(1.5, 0.0, 0.0)
    np.testing.assert_allclose(x, 0.5, atol=1e-12)
    np.testing.assert_allclose(a, 1.0, atol=1e-12)
    x, z, a = _canonical_xza_mod_2(1.0, 0.5, 0.0)
    np.testing.assert_allclose(x, 1.0, atol=1e-12)
    np.testing.assert_allclose(z, 0.0, atol=1e-12)
    np.testing.assert_allclose(a, 0.25, atol=1e-12)

def test_qsc_r2_clifford_detection_and_canonical_clifford_s3_10():
    g = PhasedXZGate(x_exponent=1.0, z_exponent=0.0, axis_phase_exponent=0.0)
    assert g._has_stabilizer_effect_()
    assert g.canonical_clifford() is g
    g2 = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    assert not g2._has_stabilizer_effect_()
    assert g2.canonical_clifford() is None
    t = sympy.Symbol('t')
    g3 = PhasedXZGate(x_exponent=t, z_exponent=0.0, axis_phase_exponent=0.0)
    assert not g3._has_stabilizer_effect_()
    assert g3.canonical_clifford() is None

def test_qsc_r2_parameter_names_union_s3_11():
    t = sympy.Symbol('t')
    s = sympy.Symbol('s')
    gate = PhasedXZGate(x_exponent=t, z_exponent=s, axis_phase_exponent=0.1)
    assert gate._parameter_names_() == {'t', 's'}
    assert gate._is_parameterized_()
    assert not gate._has_unitary_()
    assert cirq.unitary(gate, default=None) is None

def test_qsc_r2_json_roundtrip_s3_12():
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    data = cirq.to_json(gate)
    recovered = cirq.read_json(json_text=data)
    assert recovered == gate
    np.testing.assert_allclose(cirq.unitary(recovered), cirq.unitary(gate), rtol=1e-06, atol=1e-07)

def test_qsc_r2_repr_and_str_s3_13():
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    r = repr(gate)
    assert 'PhasedXZGate' in r
    assert 'axis_phase_exponent=0.19' in r
    assert 'x_exponent=0.37' in r
    assert 'z_exponent=0.73' in r
    s = str(gate)
    assert s.startswith('PhXZ(')
    assert 'a=0.19' in s
    assert 'x=0.37' in s
    assert 'z=0.73' in s

def test_qsc_r2_num_qubits_and_has_unitary_s3_14():
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    assert gate._num_qubits_() == 1
    assert gate.num_qubits() == 1
    assert gate._has_unitary_()
    assert not gate._is_parameterized_()
