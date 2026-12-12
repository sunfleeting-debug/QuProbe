# === Segment 0 ===
import cirq
import numpy as np

def _up_to_global_phase(u: np.ndarray, v: np.ndarray) -> bool:
    idx = np.unravel_index(np.argmax(np.abs(u)), u.shape)
    if abs(u[idx]) < 1e-12 or abs(v[idx]) < 1e-12:
        return np.allclose(u, v, atol=1e-08)
    phase = v[idx] / u[idx]
    return np.allclose(u * phase, v, atol=1e-08)

def test_canonical_clifford_returns_none_for_non_clifford_s0_1():
    gate = cirq.PhasedXZGate(x_exponent=0.3, z_exponent=0.0, axis_phase_exponent=0.0)
    assert not gate._has_stabilizer_effect_()
    assert gate.canonical_clifford() is None

def test_canonical_clifford_returns_self_when_already_canonical_s0_2():
    gate = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    assert gate._has_stabilizer_effect_()
    result = gate.canonical_clifford()
    assert result is gate

def test_canonical_clifford_returns_canonicalized_gate_s0_3():
    gate = cirq.PhasedXZGate(x_exponent=1.0, z_exponent=0.5, axis_phase_exponent=0.0)
    assert gate._has_stabilizer_effect_()
    result = gate.canonical_clifford()
    assert result is not gate
    assert result == cirq.PhasedXZGate(x_exponent=1.0, z_exponent=0.0, axis_phase_exponent=0.25)
    assert result._has_stabilizer_effect_()
    assert _up_to_global_phase(cirq.unitary(result), cirq.unitary(gate))

def test_canonical_clifford_rounds_slightly_off_exponents_s0_4():
    gate = cirq.PhasedXZGate(x_exponent=0.5 + 1e-09, z_exponent=0.0, axis_phase_exponent=0.0)
    assert gate._has_stabilizer_effect_()
    result = gate.canonical_clifford()
    assert result is not gate
    assert result == cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    assert result._has_stabilizer_effect_()

# === Segment 1 ===
import numpy as np
import pytest
import cirq

def test_phased_xz_gate_pow_one_returns_self_s1_1():
    gate = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.125)
    result = gate ** 1
    assert result is gate
    assert result == gate

def test_phased_xz_gate_pow_minus_one_s1_2():
    gate = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.125)
    result = gate ** (-1)
    assert isinstance(result, cirq.PhasedXZGate)
    assert result.x_exponent == -0.5
    assert result.z_exponent == -0.25
    assert result.axis_phase_exponent == 0.25 + 0.125
    assert cirq.approx_eq(cirq.unitary(gate) @ cirq.unitary(result), np.eye(2), atol=1e-08)

def test_phased_xz_gate_pow_unsupported_returns_notimplemented_s1_3():
    gate = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.125)
    result = gate.__pow__(2)
    assert result is NotImplemented
    with pytest.raises(TypeError):
        gate ** 2

# === Segment 2 ===
import numpy as np
import cirq

def test_from_matrix_roundtrip_identity_s2_1():
    mat = np.eye(2, dtype=np.complex128)
    gate = cirq.PhasedXZGate.from_matrix(mat)
    assert isinstance(gate, cirq.PhasedXZGate)
    cirq.testing.assert_allclose_up_to_global_phase(cirq.unitary(gate), mat, atol=1e-08)

def test_from_matrix_roundtrip_random_unitaries_s2_2():
    for seed in range(20):
        mat = cirq.testing.random_unitary(2, random_state=seed)
        gate = cirq.PhasedXZGate.from_matrix(mat)
        assert isinstance(gate, cirq.PhasedXZGate)
        cirq.testing.assert_allclose_up_to_global_phase(cirq.unitary(gate), mat, atol=1e-08)

def test_from_matrix_roundtrip_known_gates_s2_3():
    for gate in [cirq.X, cirq.Y, cirq.Z, cirq.H, cirq.S, cirq.T, cirq.X ** 0.25, cirq.Y ** 0.5, cirq.Z ** 0.3, cirq.PhasedXPowGate(phase_exponent=0.25, exponent=0.5)]:
        mat = cirq.unitary(gate)
        result = cirq.PhasedXZGate.from_matrix(mat)
        cirq.testing.assert_allclose_up_to_global_phase(cirq.unitary(result), mat, atol=1e-08)

def test_from_matrix_returns_canonical_gate_s2_4():
    for seed in range(10):
        mat = cirq.testing.random_unitary(2, random_state=seed)
        gate = cirq.PhasedXZGate.from_matrix(mat)
        assert gate == gate._canonical()

def test_from_matrix_angles_are_normalized_s2_5():
    for seed in range(10):
        mat = cirq.testing.random_unitary(2, random_state=seed)
        gate = cirq.PhasedXZGate.from_matrix(mat)
        assert np.isfinite(gate.x_exponent)
        assert np.isfinite(gate.z_exponent)
        assert np.isfinite(gate.axis_phase_exponent)

# === Segment 3 ===
import numpy as np
import pytest
import sympy
import cirq

def test_with_z_exponent_returns_new_gate_s3_1():
    gate = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.125)
    new_gate = gate.with_z_exponent(0.75)
    assert isinstance(new_gate, cirq.PhasedXZGate)
    assert new_gate is not gate
    assert new_gate.z_exponent == 0.75
    assert new_gate.x_exponent == 0.5
    assert new_gate.axis_phase_exponent == 0.125
    assert gate.z_exponent == 0.25

def test_with_z_exponent_symbolic_s3_2():
    z = sympy.Symbol('z')
    gate = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.125)
    new_gate = gate.with_z_exponent(z)
    assert new_gate.z_exponent == z
    assert new_gate.x_exponent == 0.5
    assert new_gate.axis_phase_exponent == 0.125
    assert cirq.is_parameterized(new_gate)
    assert cirq.parameter_names(new_gate) == {'z'}

def test_with_z_exponent_preserves_unitary_consistency_s3_3():
    gate = cirq.PhasedXZGate(x_exponent=0.3, z_exponent=0.1, axis_phase_exponent=0.2)
    new_gate = gate.with_z_exponent(0.4)
    expected = cirq.unitary(cirq.PhasedXZGate(x_exponent=0.3, z_exponent=0.4, axis_phase_exponent=0.2))
    np.testing.assert_allclose(cirq.unitary(new_gate), expected, atol=1e-08)

# === Segment 4 ===
import cirq

def test_phased_xz_gate_str_s4_1():
    gate = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.125)
    result = str(gate)
    assert result == 'PhXZ(a=0.125,x=0.5,z=0.25)'
    info = cirq.circuit_diagram_info(gate)
    assert result == info.wire_symbols[0]

def test_phased_xz_gate_str_default_args_s4_2():
    gate = cirq.PhasedXZGate(x_exponent=1, z_exponent=0, axis_phase_exponent=0)
    result = str(gate)
    assert result == 'PhXZ(a=0,x=1,z=0)'
    assert result == cirq.circuit_diagram_info(gate).wire_symbols[0]

# === Segment 5 ===
import cirq

def test_phased_xz_gate_repr_s5_1():
    gate = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.125)
    assert repr(gate) == 'cirq.PhasedXZGate(axis_phase_exponent=0.125, x_exponent=0.5, z_exponent=0.25)'

def test_phased_xz_gate_repr_roundtrip_s5_2():
    gate = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.125)
    assert eval(repr(gate), {'cirq': cirq}) == gate

def test_phased_xz_gate_repr_symbolic_s5_3():
    import sympy
    a = sympy.Symbol('a')
    gate = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=a)
    assert repr(gate) == "cirq.PhasedXZGate(axis_phase_exponent=sympy.Symbol('a'), x_exponent=0.5, z_exponent=0.25)"

# === Segment 6 ===
import sympy
import cirq

def test_canonical_negative_x_exponent_s6_1():
    gate = cirq.PhasedXZGate(x_exponent=-0.5, z_exponent=0.0, axis_phase_exponent=0.0)
    canonical = gate._canonical()
    assert canonical.x_exponent == 0.5
    assert canonical.z_exponent == 0.0
    assert canonical.axis_phase_exponent == 1.0

def test_canonical_x_exponent_greater_than_one_s6_2():
    gate = cirq.PhasedXZGate(x_exponent=1.5, z_exponent=0.0, axis_phase_exponent=0.0)
    canonical = gate._canonical()
    assert canonical.x_exponent == 0.5
    assert canonical.z_exponent == 0.0
    assert canonical.axis_phase_exponent == 1.0

def test_canonical_symbolic_x_skips_block_s6_3():
    x = sympy.Symbol('x')
    gate = cirq.PhasedXZGate(x_exponent=x, z_exponent=0.0, axis_phase_exponent=0.0)
    canonical = gate._canonical()
    assert canonical.x_exponent == x
    assert canonical.z_exponent == 0.0
    assert canonical.axis_phase_exponent == 0.0

def test_canonical_symbolic_z_skips_block_s6_4():
    z = sympy.Symbol('z')
    gate = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=z, axis_phase_exponent=0.0)
    canonical = gate._canonical()
    assert canonical.x_exponent == 0.5
    assert canonical.z_exponent == z
    assert canonical.axis_phase_exponent == 0.0

def test_canonical_symbolic_a_skips_block_s6_5():
    a = sympy.Symbol('a')
    gate = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=a)
    canonical = gate._canonical()
    assert canonical.x_exponent == 0.5
    assert canonical.z_exponent == 0.0
    assert canonical.axis_phase_exponent == a

def test_canonical_all_symbolic_s6_6():
    x = sympy.Symbol('x')
    z = sympy.Symbol('z')
    a = sympy.Symbol('a')
    gate = cirq.PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    canonical = gate._canonical()
    assert canonical.x_exponent == x
    assert canonical.z_exponent == z
    assert canonical.axis_phase_exponent == a

# === Segment 7 ===
import numbers
import numpy as np
import pytest
import sympy
import cirq

def test_resolve_parameters_real_and_float_s7_1():
    gate = cirq.PhasedXZGate(z_exponent=0.1, x_exponent=0.2, axis_phase_exponent=0.3)
    resolver = cirq.ParamResolver({})
    resolved = gate._resolve_parameters_(resolver, recursive=False)
    assert resolved == gate
    assert isinstance(resolved, cirq.PhasedXZGate)

def test_resolve_parameters_with_symbols_s7_2():
    z = sympy.Symbol('z')
    x = sympy.Symbol('x')
    a = sympy.Symbol('a')
    gate = cirq.PhasedXZGate(z_exponent=z, x_exponent=x, axis_phase_exponent=a)
    resolver = cirq.ParamResolver({'z': 0.5, 'x': 0.25, 'a': 0.125})
    resolved = gate._resolve_parameters_(resolver, recursive=False)
    assert resolved == cirq.PhasedXZGate(z_exponent=0.5, x_exponent=0.25, axis_phase_exponent=0.125)

def test_resolve_parameters_real_numbers_converted_to_float_s7_3():
    z = np.float32(0.1)
    x = np.float64(0.2)
    a = np.int32(1)
    gate = cirq.PhasedXZGate(z_exponent=z, x_exponent=x, axis_phase_exponent=a)
    resolver = cirq.ParamResolver({})
    resolved = gate._resolve_parameters_(resolver, recursive=False)
    assert isinstance(resolved.z_exponent, float)
    assert isinstance(resolved.x_exponent, float)
    assert isinstance(resolved.axis_phase_exponent, float)
    assert resolved.z_exponent == float(z)
    assert resolved.x_exponent == float(x)
    assert resolved.axis_phase_exponent == float(a)

def test_resolve_parameters_complex_z_raises_s7_4():
    gate = cirq.PhasedXZGate(z_exponent=0.1, x_exponent=0.2, axis_phase_exponent=0.3)
    resolver = cirq.ParamResolver({})
    original = resolver.value_of

    def fake_value_of(value, recursive):
        if value == 0.1:
            return 1 + 2j
        return original(value, recursive)
    resolver.value_of = fake_value_of
    with pytest.raises(ValueError, match='Complex exponent'):
        gate._resolve_parameters_(resolver, recursive=False)

def test_resolve_parameters_complex_x_raises_s7_5():
    gate = cirq.PhasedXZGate(z_exponent=0.1, x_exponent=0.2, axis_phase_exponent=0.3)
    resolver = cirq.ParamResolver({})
    original = resolver.value_of

    def fake_value_of(value, recursive):
        if value == 0.2:
            return 1 + 2j
        return original(value, recursive)
    resolver.value_of = fake_value_of
    with pytest.raises(ValueError, match='Complex exponent'):
        gate._resolve_parameters_(resolver, recursive=False)

def test_resolve_parameters_complex_axis_phase_raises_s7_6():
    gate = cirq.PhasedXZGate(z_exponent=0.1, x_exponent=0.2, axis_phase_exponent=0.3)
    resolver = cirq.ParamResolver({})
    original = resolver.value_of

    def fake_value_of(value, recursive):
        if value == 0.3:
            return 1 + 2j
        return original(value, recursive)
    resolver.value_of = fake_value_of
    with pytest.raises(ValueError, match='Complex exponent'):
        gate._resolve_parameters_(resolver, recursive=False)

# === Segment 8 ===
import cirq

def test_has_stabilizer_effect_negative_x_exponent_s8_1():
    gate = cirq.PhasedXZGate(x_exponent=-1.0, z_exponent=0.0, axis_phase_exponent=0.0)
    assert gate._has_stabilizer_effect_() is True

def test_has_stabilizer_effect_zero_x_exponent_s8_2():
    gate = cirq.PhasedXZGate(x_exponent=0.0, z_exponent=0.0, axis_phase_exponent=0.0)
    assert gate._has_stabilizer_effect_() is True

def test_has_stabilizer_effect_x_exponent_greater_than_one_s8_3():
    gate = cirq.PhasedXZGate(x_exponent=1.5, z_exponent=0.0, axis_phase_exponent=0.0)
    assert gate._has_stabilizer_effect_() is True

def test_has_stabilizer_effect_negative_x_with_z_s8_4():
    gate = cirq.PhasedXZGate(x_exponent=-1.0, z_exponent=0.5, axis_phase_exponent=0.0)
    assert gate._has_stabilizer_effect_() is True

def test_has_stabilizer_effect_x_greater_than_one_with_z_s8_5():
    gate = cirq.PhasedXZGate(x_exponent=1.5, z_exponent=0.5, axis_phase_exponent=0.0)
    assert gate._has_stabilizer_effect_() is True

def test_has_stabilizer_effect_non_clifford_returns_false_s8_6():
    gate = cirq.PhasedXZGate(x_exponent=0.3, z_exponent=0.0, axis_phase_exponent=0.0)
    assert gate._has_stabilizer_effect_() is False

def test_has_stabilizer_effect_parameterized_returns_false_s8_7():
    gate = cirq.PhasedXZGate(x_exponent=cirq.symbol('x'), z_exponent=0.0, axis_phase_exponent=0.0)
    assert gate._has_stabilizer_effect_() is False

# === Segment 9 ===
import numpy as np
import pytest
import sympy
import cirq

def test_unitary_returns_none_when_parameterized_s9_1():
    """Line 190: _unitary_ returns None for a parameterized gate."""
    gate = cirq.PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=0.5, axis_phase_exponent=0.25)
    assert gate._is_parameterized_()
    assert gate._unitary_() is None
    assert cirq.unitary(gate, None) is None

def test_unitary_returns_none_when_z_parameterized_s9_2():
    gate = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=sympy.Symbol('z'), axis_phase_exponent=0.25)
    assert gate._is_parameterized_()
    assert gate._unitary_() is None

def test_unitary_returns_none_when_axis_phase_parameterized_s9_3():
    gate = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.5, axis_phase_exponent=sympy.Symbol('a'))
    assert gate._is_parameterized_()
    assert gate._unitary_() is None

def test_unitary_non_parameterized_still_works_s9_4():
    """Sanity check that the non-parameterized branch still returns a matrix."""
    gate = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.125)
    assert not gate._is_parameterized_()
    u = gate._unitary_()
    assert u is not None
    assert u.shape == (2, 2)
    np.testing.assert_allclose(u @ u.conj().T, np.eye(2), atol=1e-08)

# === Segment 10 ===
import numpy as np
import pytest
import sympy
import cirq

def test_pauli_expansion_parameterized_returns_not_implemented_s10_1():
    """Covers lines 283-284: parameterized gate returns NotImplemented."""
    gate = cirq.PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=0.5, axis_phase_exponent=0.25)
    assert cirq.is_parameterized(gate)
    assert gate._pauli_expansion_() is NotImplemented
    with pytest.raises(TypeError):
        cirq.pauli_expansion(gate)

def test_pauli_expansion_non_parameterized_values_s10_2():
    """Covers lines 285-292: non-parameterized gate computes expansion."""
    x_exponent = 0.3
    z_exponent = 0.7
    axis_phase_exponent = 0.2
    gate = cirq.PhasedXZGate(x_exponent=x_exponent, z_exponent=z_exponent, axis_phase_exponent=axis_phase_exponent)
    assert not cirq.is_parameterized(gate)
    expansion = gate._pauli_expansion_()
    assert isinstance(expansion, cirq.LinearDict)
    x_angle = np.pi * x_exponent / 2
    z_angle = np.pi * z_exponent / 2
    axis_angle = np.pi * axis_phase_exponent
    phase = np.exp(1j * (x_angle + z_angle))
    cx = np.cos(x_angle)
    sx = np.sin(x_angle)
    expected = {'I': phase * cx * np.cos(z_angle), 'X': -1j * phase * sx * np.cos(z_angle + axis_angle), 'Y': -1j * phase * sx * np.sin(z_angle + axis_angle), 'Z': -1j * phase * cx * np.sin(z_angle)}
    for key, value in expected.items():
        assert np.isclose(expansion[key], value)
    protocol_expansion = cirq.pauli_expansion(gate)
    for key, value in expected.items():
        assert np.isclose(protocol_expansion[key], value)

def test_pauli_expansion_matches_unitary_expansion_s10_3():
    """Cross-check the analytic expansion against the unitary-based one."""
    gate = cirq.PhasedXZGate(x_exponent=0.4, z_exponent=0.6, axis_phase_exponent=0.15)
    analytic = gate._pauli_expansion_()
    unitary = cirq.unitary(gate)
    from cirq.linalg import operator_spaces
    basis = operator_spaces.PAULI_BASIS
    unitary_expansion = operator_spaces.expand_matrix_in_orthogonal_basis(unitary, basis)
    for key in ('I', 'X', 'Y', 'Z'):
        assert np.isclose(analytic[key], unitary_expansion[key], atol=1e-08)

def test_pauli_expansion_identity_gate_s10_4():
    """Edge case: identity-like gate (x=0, z=0) yields only I coefficient."""
    gate = cirq.PhasedXZGate(x_exponent=0.0, z_exponent=0.0, axis_phase_exponent=0.0)
    expansion = gate._pauli_expansion_()
    assert np.isclose(expansion['I'], 1.0)
    assert np.isclose(expansion['X'], 0.0)
    assert np.isclose(expansion['Y'], 0.0)
    assert np.isclose(expansion['Z'], 0.0)

# === Segment 11 ===
import numpy as np
import pytest
import sympy
import cirq

def test_value_equality_parameterized_s11_1():
    q = cirq.LineQubit(0)
    x = sympy.Symbol('x')
    gate = cirq.PhasedXZGate(x_exponent=x, z_exponent=0.5, axis_phase_exponent=0.25)
    assert gate._is_parameterized_()
    values = gate._value_equality_values_()
    assert values == (x, 0.5, 0.25)

def test_value_equality_parameterized_equality_s11_2():
    x = sympy.Symbol('x')
    g1 = cirq.PhasedXZGate(x_exponent=x, z_exponent=0.5, axis_phase_exponent=0.25)
    g2 = cirq.PhasedXZGate(x_exponent=x, z_exponent=0.5, axis_phase_exponent=0.25)
    g3 = cirq.PhasedXZGate(x_exponent=x, z_exponent=0.5, axis_phase_exponent=0.75)
    assert g1 == g2
    assert g1 != g3
    assert hash(g1) == hash(g2)

def test_value_equality_unparameterized_s11_3():
    g1 = cirq.PhasedXZGate(x_exponent=0.1, z_exponent=0.2, axis_phase_exponent=0.3)
    g2 = cirq.PhasedXZGate(x_exponent=0.1, z_exponent=0.2, axis_phase_exponent=0.3)
    assert not g1._is_parameterized_()
    assert g1 == g2
    assert hash(g1) == hash(g2)

# === Segment 12 ===
import numpy as np
import pytest
import cirq

def test_phased_xz_gate_decompose_executes_all_lines_s12_1():
    gate = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.125)
    q = cirq.LineQubit(0)
    decomposed = list(cirq.decompose(gate.on(q)))
    assert len(decomposed) == 3
    z_neg, x_op, z_pos = decomposed
    assert z_neg == cirq.Z(q) ** (-0.125)
    assert x_op == cirq.X(q) ** 0.5
    assert z_pos == cirq.Z(q) ** (0.125 + 0.25)
    circuit = cirq.Circuit(decomposed)
    np.testing.assert_allclose(circuit.unitary(qubit_order=[q]), cirq.unitary(gate), atol=1e-08)

def test_phased_xz_gate_decompose_direct_call_s12_2():
    gate = cirq.PhasedXZGate(x_exponent=0.3, z_exponent=-0.7, axis_phase_exponent=0.9)
    q = cirq.LineQubit(1)
    ops = list(gate._decompose_([q]))
    assert ops[0] == cirq.Z(q) ** (-0.9)
    assert ops[1] == cirq.X(q) ** 0.3
    assert ops[2] == cirq.Z(q) ** (0.9 + -0.7)
    np.testing.assert_allclose(cirq.Circuit(ops).unitary(qubit_order=[q]), cirq.unitary(gate), atol=1e-08)

# === Segment 13 ===
import cirq
import pytest

def test_qasm_returns_string_s13_1():
    gate = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.125)
    q = cirq.LineQubit(0)
    args = cirq.QasmArgs(qubit_id_map={q: 'q[0]'})
    result = cirq.qasm(gate, args=args, qubits=[q])
    assert result is not None
    assert isinstance(result, str)
    assert len(result) > 0

def test_qasm_uses_correct_parameters_s13_2():
    gate = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.125)
    q = cirq.LineQubit(0)
    args = cirq.QasmArgs(qubit_id_map={q: 'q[0]'})
    result = cirq.qasm(gate, args=args, qubits=[q])
    expected_gate = cirq.circuits.qasm_output.QasmUGate(lmda=0.5 - 0.125, theta=0.5, phi=0.25 + 0.125 - 0.5)
    expected = cirq.qasm(expected_gate, args=args, qubits=[q])
    assert result == expected

def test_qasm_via_circuit_s13_3():
    q = cirq.LineQubit(0)
    gate = cirq.PhasedXZGate(x_exponent=0.3, z_exponent=0.7, axis_phase_exponent=0.2)
    circuit = cirq.Circuit(gate(q))
    result = circuit.to_qasm()
    assert result is not None
    assert isinstance(result, str)
    assert len(result) > 0

def test_qasm_direct_call_s13_4():
    gate = cirq.PhasedXZGate(x_exponent=0.1, z_exponent=0.2, axis_phase_exponent=0.3)
    q = cirq.LineQubit(0)
    args = cirq.QasmArgs(qubit_id_map={q: 'q[0]'})
    result = gate._qasm_(args, (q,))
    assert result is not None
    assert isinstance(result, str)

# === Segment 14 ===
import cirq
import numpy as np
import pytest

def test_phase_by_qubit_index_zero_s14_1():
    gate = cirq.PhasedXZGate(x_exponent=0.25, z_exponent=0.5, axis_phase_exponent=0.125)
    phased = gate._phase_by_(0.3, 0)
    assert isinstance(phased, cirq.PhasedXZGate)
    assert phased._x_exponent == gate._x_exponent
    assert phased._z_exponent == gate._z_exponent
    assert phased._axis_phase_exponent == pytest.approx(gate._axis_phase_exponent + 0.3 * 2)

def test_phase_by_qubit_index_nonzero_raises_s14_2():
    gate = cirq.PhasedXZGate(x_exponent=0.25, z_exponent=0.5, axis_phase_exponent=0.125)
    with pytest.raises(AssertionError):
        gate._phase_by_(0.3, 1)

# === Segment 15 ===
import cirq

def test_phased_xz_gate_json_dict_s15_1():
    gate = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.125)
    result = gate._json_dict_()
    assert result == {'axis_phase_exponent': 0.125, 'x_exponent': 0.5, 'z_exponent': 0.25}
    assert set(result.keys()) == {'axis_phase_exponent', 'x_exponent', 'z_exponent'}

def test_phased_xz_gate_json_dict_symbolic_s15_2():
    import sympy
    a, x, z = sympy.symbols('a x z')
    gate = cirq.PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    result = gate._json_dict_()
    assert result == {'axis_phase_exponent': a, 'x_exponent': x, 'z_exponent': z}

# === Segment 16 ===
import numpy as np
import pytest
import cirq

def test_from_zyz_angles_matches_exponents_s16_1():
    z0_rad = 0.3
    y_rad = 0.7
    z1_rad = 1.1
    gate = cirq.PhasedXZGate.from_zyz_angles(z0_rad, y_rad, z1_rad)
    expected = cirq.PhasedXZGate.from_zyz_exponents(z0=z0_rad / np.pi, y=y_rad / np.pi, z1=z1_rad / np.pi)
    assert gate == expected
    assert isinstance(gate, cirq.PhasedXZGate)

def test_from_zyz_angles_identity_s16_2():
    gate = cirq.PhasedXZGate.from_zyz_angles(0.0, 0.0, 0.0)
    assert gate == cirq.PhasedXZGate.from_zyz_exponents(z0=0.0, y=0.0, z1=0.0)
    assert cirq.approx_eq(gate, cirq.PhasedXZGate.from_zyz_exponents(0, 0, 0))

def test_from_zyz_angles_unitary_equivalence_s16_3():
    z0_rad = np.pi / 3
    y_rad = np.pi / 4
    z1_rad = np.pi / 5
    gate = cirq.PhasedXZGate.from_zyz_angles(z0_rad, y_rad, z1_rad)
    expected_unitary = cirq.unitary(cirq.rz(z1_rad)) @ cirq.unitary(cirq.ry(y_rad)) @ cirq.unitary(cirq.rz(z0_rad))
    assert cirq.allclose_up_to_global_phase(cirq.unitary(gate), expected_unitary)

# === Segment 17 ===
import cirq
import numpy as np
import pytest
import sympy

def test_resolve_parameters_real_x_exponent_s17_1():
    gate = cirq.PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.125)
    resolver = cirq.ParamResolver({})
    resolved = gate._resolve_parameters_(resolver, recursive=False)
    assert isinstance(resolved, cirq.PhasedXZGate)
    assert resolved == gate

def test_resolve_parameters_int_x_exponent_s17_2():
    gate = cirq.PhasedXZGate(x_exponent=1, z_exponent=0.25, axis_phase_exponent=0.125)
    resolver = cirq.ParamResolver({})
    resolved = gate._resolve_parameters_(resolver, recursive=False)
    assert isinstance(resolved, cirq.PhasedXZGate)
    assert isinstance(resolved.x_exponent, float)
    assert resolved.x_exponent == 1.0
    assert resolved == cirq.PhasedXZGate(x_exponent=1.0, z_exponent=0.25, axis_phase_exponent=0.125)

def test_resolve_parameters_numpy_real_x_exponent_s17_3():
    gate = cirq.PhasedXZGate(x_exponent=np.float64(0.5), z_exponent=0.25, axis_phase_exponent=0.125)
    resolver = cirq.ParamResolver({})
    resolved = gate._resolve_parameters_(resolver, recursive=False)
    assert isinstance(resolved, cirq.PhasedXZGate)
    assert isinstance(resolved.x_exponent, float)
    assert resolved.x_exponent == 0.5

def test_resolve_parameters_complex_x_exponent_raises_s17_4():
    sym_gate = cirq.PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=0.25, axis_phase_exponent=0.125)
    with pytest.raises(ValueError, match='Complex exponent'):
        sym_gate._resolve_parameters_(cirq.ParamResolver({'x': 1j}), recursive=False)
