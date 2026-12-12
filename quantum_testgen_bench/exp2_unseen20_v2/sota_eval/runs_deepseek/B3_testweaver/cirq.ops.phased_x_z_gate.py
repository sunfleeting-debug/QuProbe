# === Segment 0 ===
import numpy as np
import pytest
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate

def test_pow_one_returns_self_s0_1():
    gate = PhasedXZGate(x_exponent=0.3, z_exponent=0.4, axis_phase_exponent=0.5)
    result = gate ** 1
    assert result is gate

def test_pow_one_returns_self_various_s0_2():
    for x, z, a in [(0.0, 0.0, 0.0), (1.0, 0.5, -0.25), (-0.7, 0.2, 0.9)]:
        gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
        assert gate ** 1 is gate

def test_pow_neg_one_returns_inverse_s0_3():
    gate = PhasedXZGate(x_exponent=0.3, z_exponent=0.4, axis_phase_exponent=0.5)
    inv = gate ** (-1)
    assert isinstance(inv, PhasedXZGate)
    assert inv.x_exponent == -0.3
    assert inv.z_exponent == -0.4
    assert inv.axis_phase_exponent == 0.4 + 0.5

def test_pow_neg_one_is_inverse_unitary_s0_4():
    gate = PhasedXZGate(x_exponent=0.3, z_exponent=0.4, axis_phase_exponent=0.5)
    inv = gate ** (-1)
    q = cirq.LineQubit.range(1)
    np.testing.assert_allclose(cirq.unitary(gate).dot(cirq.unitary(inv)), np.eye(2), atol=1e-08)

def test_pow_neg_one_double_inverse_s0_5():
    gate = PhasedXZGate(x_exponent=0.3, z_exponent=0.4, axis_phase_exponent=0.5)
    double_inv = (gate ** (-1)) ** (-1)
    np.testing.assert_allclose(cirq.unitary(double_inv), cirq.unitary(gate), atol=1e-08)

def test_pow_neg_one_identity_s0_6():
    gate = PhasedXZGate(x_exponent=0.0, z_exponent=0.0, axis_phase_exponent=0.0)
    inv = gate ** (-1)
    assert inv.x_exponent == 0.0
    assert inv.z_exponent == 0.0
    assert inv.axis_phase_exponent == 0.0

def test_pow_unsupported_exponent_returns_notimplemented_s0_7():
    gate = PhasedXZGate(x_exponent=0.3, z_exponent=0.4, axis_phase_exponent=0.5)
    assert gate.__pow__(0) is NotImplemented
    assert gate.__pow__(2) is NotImplemented
    assert gate.__pow__(0.5) is NotImplemented
    assert gate.__pow__(-2) is NotImplemented

def test_pow_unsupported_exponent_raises_typeerror_s0_8():
    gate = PhasedXZGate(x_exponent=0.3, z_exponent=0.4, axis_phase_exponent=0.5)
    with pytest.raises(TypeError):
        gate ** 2
    with pytest.raises(TypeError):
        gate ** 0

# === Segment 1 ===
import numpy as np
import pytest
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate

def test_from_zyz_exponents_basic_s1_1():
    gate = PhasedXZGate.from_zyz_exponents(0.1, 0.2, 0.3)
    assert isinstance(gate, PhasedXZGate)
    assert gate.axis_phase_exponent == pytest.approx(-0.1 + 0.5)
    assert gate.x_exponent == pytest.approx(0.2)
    assert gate.z_exponent == pytest.approx(0.1 + 0.3)

def test_from_zyz_exponents_zero_s1_2():
    gate = PhasedXZGate.from_zyz_exponents(0.0, 0.0, 0.0)
    assert gate.axis_phase_exponent == pytest.approx(0.5)
    assert gate.x_exponent == pytest.approx(0.0)
    assert gate.z_exponent == pytest.approx(0.0)

def test_from_zyz_exponents_negative_s1_3():
    gate = PhasedXZGate.from_zyz_exponents(-0.25, -0.5, -0.75)
    assert gate.axis_phase_exponent == pytest.approx(0.25 + 0.5)
    assert gate.x_exponent == pytest.approx(-0.5)
    assert gate.z_exponent == pytest.approx(-0.25 - 0.75)

def test_from_zyz_exponents_equivalence_to_zyz_s1_4():
    z0, y, z1 = (0.3, 0.7, -0.2)
    gate = PhasedXZGate.from_zyz_exponents(z0, y, z1)
    q = cirq.LineQubit(0)
    expected = cirq.Circuit(cirq.Z(q) ** z0, cirq.Y(q) ** y, cirq.Z(q) ** z1)
    actual = cirq.Circuit(gate(q))
    cirq.testing.assert_allclose_up_to_global_phase(actual.unitary(), expected.unitary(), atol=1e-06)

def test_from_zyz_exponents_equality_s1_5():
    g1 = PhasedXZGate.from_zyz_exponents(0.1, 0.2, 0.3)
    g2 = PhasedXZGate.from_zyz_exponents(0.1, 0.2, 0.3)
    assert g1 == g2
    g3 = PhasedXZGate.from_zyz_exponents(0.1, 0.2, 0.4)
    assert g1 != g3

def test_from_zyz_exponents_returns_phased_xz_gate_s1_6():
    gate = PhasedXZGate.from_zyz_exponents(0.5, 0.5, 0.5)
    assert isinstance(gate, PhasedXZGate)
    assert isinstance(gate, cirq.Gate)

# === Segment 2 ===
import pytest
import sympy
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate

def test_with_z_exponent_normal_s2_1():
    gate = PhasedXZGate(axis_phase_exponent=0.25, x_exponent=0.5, z_exponent=0.75)
    new_gate = gate.with_z_exponent(1.25)
    assert isinstance(new_gate, PhasedXZGate)
    assert new_gate.z_exponent == 1.25
    assert new_gate.x_exponent == 0.5
    assert new_gate.axis_phase_exponent == 0.25

def test_with_z_exponent_zero_s2_2():
    gate = PhasedXZGate(axis_phase_exponent=0.1, x_exponent=0.2, z_exponent=0.3)
    new_gate = gate.with_z_exponent(0.0)
    assert new_gate.z_exponent == 0.0
    assert new_gate.x_exponent == 0.2
    assert new_gate.axis_phase_exponent == 0.1

def test_with_z_exponent_negative_s2_3():
    gate = PhasedXZGate(axis_phase_exponent=0.0, x_exponent=0.0, z_exponent=0.0)
    new_gate = gate.with_z_exponent(-0.5)
    assert new_gate.z_exponent == -0.5

def test_with_z_exponent_sympy_s2_4():
    z = sympy.Symbol('z')
    gate = PhasedXZGate(axis_phase_exponent=0.1, x_exponent=0.2, z_exponent=0.3)
    new_gate = gate.with_z_exponent(z)
    assert new_gate.z_exponent == z
    assert new_gate.x_exponent == 0.2
    assert new_gate.axis_phase_exponent == 0.1

def test_with_z_exponent_does_not_mutate_original_s2_5():
    gate = PhasedXZGate(axis_phase_exponent=0.1, x_exponent=0.2, z_exponent=0.3)
    _ = gate.with_z_exponent(0.9)
    assert gate.z_exponent == 0.3
    assert gate.x_exponent == 0.2
    assert gate.axis_phase_exponent == 0.1

def test_with_z_exponent_returns_new_instance_s2_6():
    gate = PhasedXZGate(axis_phase_exponent=0.1, x_exponent=0.2, z_exponent=0.3)
    new_gate = gate.with_z_exponent(0.3)
    assert new_gate is not gate
    assert new_gate == gate

def test_with_z_exponent_equality_approximate_s2_7():
    gate = PhasedXZGate(axis_phase_exponent=0.1, x_exponent=0.2, z_exponent=0.3)
    new_gate = gate.with_z_exponent(0.3 + 1e-12)
    assert new_gate != gate
    assert new_gate.z_exponent == 0.3 + 1e-12

# === Segment 3 ===
import pytest
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate

def _make_gate(x_exponent, z_exponent, x_axis_phase):
    """Construct a PhasedXZGate, handling differing constructor signatures."""
    try:
        return PhasedXZGate(x_exponent=x_exponent, z_exponent=z_exponent, x_axis_phase=x_axis_phase)
    except TypeError:
        pass
    try:
        return PhasedXZGate(x_exponent=x_exponent, z_exponent=z_exponent, axis_phase_exponent=x_axis_phase)
    except TypeError:
        pass
    try:
        return PhasedXZGate.from_phased_xz(x_exponent=x_exponent, z_exponent=z_exponent, x_axis_phase=x_axis_phase)
    except (TypeError, AttributeError):
        pass
    return PhasedXZGate(x_exponent, z_exponent, x_axis_phase)

def test_phased_x_z_gate_str_basic_s3_1():
    gate = _make_gate(0.5, 0.25, 0.0)
    result = str(gate)
    assert isinstance(result, str)
    assert len(result) > 0

def test_phased_x_z_gate_str_matches_circuit_diagram_info_s3_2():
    gate = _make_gate(0.5, 0.25, 0.0)
    expected = cirq.circuit_diagram_info(gate).wire_symbols[0]
    assert str(gate) == expected

def test_phased_x_z_gate_str_identity_s3_3():
    gate = _make_gate(0.0, 0.0, 0.0)
    result = str(gate)
    assert isinstance(result, str)
    assert result == cirq.circuit_diagram_info(gate).wire_symbols[0]

def test_phased_x_z_gate_str_various_params_s3_4():
    params = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.5, 0.5, 0.5), (0.25, 0.75, 0.125), (1.0, 1.0, 1.0)]
    for x_exp, z_exp, x_phase in params:
        gate = _make_gate(x_exp, z_exp, x_phase)
        result = str(gate)
        assert isinstance(result, str)
        assert result == cirq.circuit_diagram_info(gate).wire_symbols[0]

def test_phased_x_z_gate_str_consistency_s3_5():
    gate = _make_gate(0.3, 0.7, 0.2)
    assert str(gate) == str(gate)
    assert str(gate) == cirq.circuit_diagram_info(gate).wire_symbols[0]

# === Segment 4 ===
import pytest
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate

def test_repr_basic_s4_1():
    gate = PhasedXZGate(axis_phase_exponent=0.1, x_exponent=0.2, z_exponent=0.3)
    r = repr(gate)
    assert r.startswith('cirq.PhasedXZGate(')
    assert 'axis_phase_exponent=0.1' in r
    assert 'x_exponent=0.2' in r
    assert 'z_exponent=0.3' in r

def test_repr_roundtrip_s4_2():
    gate = PhasedXZGate(axis_phase_exponent=0.25, x_exponent=0.5, z_exponent=0.75)
    r = repr(gate)
    gate2 = eval(r)
    assert gate2 == gate

def test_repr_zero_values_s4_3():
    gate = PhasedXZGate(axis_phase_exponent=0, x_exponent=0, z_exponent=0)
    r = repr(gate)
    assert 'axis_phase_exponent=0' in r
    assert 'x_exponent=0' in r
    assert 'z_exponent=0' in r
    assert eval(r) == gate

def test_repr_negative_values_s4_4():
    gate = PhasedXZGate(axis_phase_exponent=-0.5, x_exponent=-1.0, z_exponent=-0.25)
    r = repr(gate)
    assert eval(r) == gate

def test_repr_integer_like_values_s4_5():
    gate = PhasedXZGate(axis_phase_exponent=1, x_exponent=1, z_exponent=1)
    r = repr(gate)
    assert eval(r) == gate

def test_repr_roundtrip_various_s4_6():
    for a, x, z in [(0.0, 0.0, 0.0), (1.0, 1.0, 1.0), (0.5, 0.25, 0.125), (-0.3, 0.7, -0.9), (2.0, -1.5, 3.25)]:
        gate = PhasedXZGate(axis_phase_exponent=a, x_exponent=x, z_exponent=z)
        assert eval(repr(gate)) == gate

# === Segment 5 ===
import numpy as np
import pytest
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate

def test_pauli_expansion_identity_s5_1():
    gate = PhasedXZGate(x_exponent=0, z_exponent=0, axis_phase_exponent=0)
    expansion = gate._pauli_expansion_()
    assert isinstance(expansion, cirq.LinearDict)
    assert set(expansion.keys()).issubset({'I', 'X', 'Y', 'Z'})
    assert np.isclose(expansion['I'], 1.0)
    assert np.isclose(expansion.get('X', 0.0), 0.0)
    assert np.isclose(expansion.get('Y', 0.0), 0.0)
    assert np.isclose(expansion.get('Z', 0.0), 0.0)

def test_pauli_expansion_x_rotation_s5_2():
    gate = PhasedXZGate(x_exponent=1, z_exponent=0, axis_phase_exponent=0)
    expansion = gate._pauli_expansion_()
    phase = np.exp(1j * (np.pi / 2 + 0))
    assert np.isclose(expansion.get('I', 0.0), 0.0)
    assert np.isclose(expansion['X'], -1j * phase * 1.0 * np.cos(0))
    assert np.isclose(expansion.get('Y', 0.0), -1j * phase * 1.0 * np.sin(0))
    assert np.isclose(expansion.get('Z', 0.0), 0.0)

def test_pauli_expansion_z_rotation_s5_3():
    gate = PhasedXZGate(x_exponent=0, z_exponent=1, axis_phase_exponent=0)
    expansion = gate._pauli_expansion_()
    phase = np.exp(1j * (0 + np.pi / 2))
    assert np.isclose(expansion.get('I', 0.0), 0.0)
    assert np.isclose(expansion.get('X', 0.0), 0.0)
    assert np.isclose(expansion.get('Y', 0.0), 0.0)
    assert np.isclose(expansion['Z'], -1j * phase * 1.0 * np.sin(np.pi / 2))

def test_pauli_expansion_axis_phase_s5_4():
    gate = PhasedXZGate(x_exponent=1, z_exponent=0, axis_phase_exponent=1)
    expansion = gate._pauli_expansion_()
    phase = np.exp(1j * (np.pi / 2 + 0))
    assert np.isclose(expansion['X'], -1j * phase * 1.0 * np.cos(np.pi))
    assert np.isclose(expansion.get('Y', 0.0), -1j * phase * 1.0 * np.sin(np.pi))

def test_pauli_expansion_parameterized_returns_notimplemented_s5_5():
    gate = PhasedXZGate(x_exponent=cirq.symbol('x'), z_exponent=0, axis_phase_exponent=0)
    assert gate._pauli_expansion_() is NotImplemented

def test_pauli_expansion_matches_unitary_s5_6():
    for x_exp in [0, 0.5, 1, 1.5, 2]:
        for z_exp in [0, 0.5, 1, 1.5, 2]:
            for axis_exp in [0, 0.25, 0.5, 0.75, 1]:
                gate = PhasedXZGate(x_exponent=x_exp, z_exponent=z_exp, axis_phase_exponent=axis_exp)
                expansion = gate._pauli_expansion_()
                reconstructed = sum((coeff * cirq.unitary(getattr(cirq, name)) for name, coeff in expansion.items()))
                np.testing.assert_allclose(reconstructed, cirq.unitary(gate), atol=1e-08)

# === Segment 6 ===
import pytest
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate

def test_has_stabilizer_effect_identity_s6_1():
    gate = PhasedXZGate(x_exponent=0, z_exponent=0, axis_phase_exponent=0)
    assert gate._has_stabilizer_effect_() is True

def test_has_stabilizer_effect_clifford_x_s6_2():
    gate = PhasedXZGate(x_exponent=1, z_exponent=0, axis_phase_exponent=0)
    assert gate._has_stabilizer_effect_() is True

def test_has_stabilizer_effect_clifford_z_s6_3():
    gate = PhasedXZGate(x_exponent=0, z_exponent=1, axis_phase_exponent=0)
    assert gate._has_stabilizer_effect_() is True

def test_has_stabilizer_effect_clifford_h_s6_4():
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=0, axis_phase_exponent=0)
    assert gate._has_stabilizer_effect_() is True

def test_has_stabilizer_effect_clifford_s_s6_5():
    gate = PhasedXZGate(x_exponent=0, z_exponent=0.5, axis_phase_exponent=0)
    assert gate._has_stabilizer_effect_() is True

def test_has_stabilizer_effect_non_clifford_x_s6_6():
    gate = PhasedXZGate(x_exponent=0.3, z_exponent=0, axis_phase_exponent=0)
    assert gate._has_stabilizer_effect_() is False

def test_has_stabilizer_effect_non_clifford_z_s6_7():
    gate = PhasedXZGate(x_exponent=0, z_exponent=0.3, axis_phase_exponent=0)
    assert gate._has_stabilizer_effect_() is False

def test_has_stabilizer_effect_non_clifford_axis_phase_s6_8():
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=0, axis_phase_exponent=0.3)
    assert gate._has_stabilizer_effect_() is False

def test_has_stabilizer_effect_tolerance_boundary_s6_9():
    gate = PhasedXZGate(x_exponent=0.5 + 1e-09, z_exponent=0, axis_phase_exponent=0)
    assert gate._has_stabilizer_effect_() is True

def test_has_stabilizer_effect_outside_tolerance_s6_10():
    gate = PhasedXZGate(x_exponent=0.5 + 1e-06, z_exponent=0, axis_phase_exponent=0)
    assert gate._has_stabilizer_effect_() is False

def test_has_stabilizer_effect_combined_clifford_s6_11():
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.5, axis_phase_exponent=0)
    assert gate._has_stabilizer_effect_() is True

def test_has_stabilizer_effect_negative_exponents_s6_12():
    gate = PhasedXZGate(x_exponent=-0.5, z_exponent=0, axis_phase_exponent=0)
    assert gate._has_stabilizer_effect_() is True

def test_has_stabilizer_effect_large_exponents_s6_13():
    gate = PhasedXZGate(x_exponent=2.5, z_exponent=0, axis_phase_exponent=0)
    assert gate._has_stabilizer_effect_() is True

def test_has_stabilizer_effect_non_clifford_combined_s6_14():
    gate = PhasedXZGate(x_exponent=0.25, z_exponent=0.25, axis_phase_exponent=0.25)
    assert gate._has_stabilizer_effect_() is False

# === Segment 7 ===
import numpy as np
import pytest
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate

def _unitary_of_decomposition(gate, qubit):
    """Compute the unitary of the decomposition of the gate on a single qubit."""
    circuit = cirq.Circuit(gate._decompose_([qubit]))
    return circuit.unitary(qubit_order=[qubit])

def test_decompose_matches_gate_unitary_s7_1():
    q = cirq.LineQubit(0)
    gate = PhasedXZGate(x_exponent=0.3, z_exponent=0.7, axis_phase_exponent=0.2)
    expected = cirq.unitary(gate)
    actual = _unitary_of_decomposition(gate, q)
    np.testing.assert_allclose(actual, expected, atol=1e-08)

def test_decompose_identity_s7_2():
    q = cirq.LineQubit(0)
    gate = PhasedXZGate(x_exponent=0.0, z_exponent=0.0, axis_phase_exponent=0.0)
    actual = _unitary_of_decomposition(gate, q)
    np.testing.assert_allclose(actual, np.eye(2), atol=1e-08)

def test_decompose_pure_x_s7_3():
    q = cirq.LineQubit(0)
    gate = PhasedXZGate(x_exponent=1.0, z_exponent=0.0, axis_phase_exponent=0.0)
    actual = _unitary_of_decomposition(gate, q)
    expected = cirq.unitary(cirq.X)
    np.testing.assert_allclose(actual, expected, atol=1e-08)

def test_decompose_pure_z_s7_4():
    q = cirq.LineQubit(0)
    gate = PhasedXZGate(x_exponent=0.0, z_exponent=1.0, axis_phase_exponent=0.0)
    actual = _unitary_of_decomposition(gate, q)
    expected = cirq.unitary(cirq.Z)
    np.testing.assert_allclose(actual, expected, atol=1e-08)

def test_decompose_yields_three_operations_s7_5():
    q = cirq.LineQubit(0)
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.25, axis_phase_exponent=0.1)
    ops_list = list(gate._decompose_([q]))
    assert len(ops_list) == 3
    assert ops_list[0] == cirq.Z(q) ** (-0.1)
    assert ops_list[1] == cirq.X(q) ** 0.5
    assert ops_list[2] == cirq.Z(q) ** (0.1 + 0.25)

def test_decompose_uses_first_qubit_only_s7_6():
    q0 = cirq.LineQubit(0)
    q1 = cirq.LineQubit(1)
    gate = PhasedXZGate(x_exponent=0.4, z_exponent=0.6, axis_phase_exponent=0.3)
    ops_list = list(gate._decompose_([q0, q1]))
    for op in ops_list:
        assert op.qubits == (q0,)

def test_decompose_negative_exponents_s7_7():
    q = cirq.LineQubit(0)
    gate = PhasedXZGate(x_exponent=-0.3, z_exponent=-0.7, axis_phase_exponent=-0.2)
    expected = cirq.unitary(gate)
    actual = _unitary_of_decomposition(gate, q)
    np.testing.assert_allclose(actual, expected, atol=1e-08)

def test_decompose_full_rotation_s7_8():
    q = cirq.LineQubit(0)
    gate = PhasedXZGate(x_exponent=1.0, z_exponent=1.0, axis_phase_exponent=0.5)
    expected = cirq.unitary(gate)
    actual = _unitary_of_decomposition(gate, q)
    np.testing.assert_allclose(actual, expected, atol=1e-08)

# === Segment 8 ===
import numbers
import pytest
import sympy
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate

def test_resolve_parameters_reaches_line_250_s8_1():
    """Exercise the `if not isinstance(z_exponent, float) and isinstance(z_exponent, numbers.Complex)`
    branch in PhasedXZGate._resolve_parameters_ (line 250)."""
    resolver = cirq.ParamResolver({})
    gate_complex = PhasedXZGate(x_exponent=0.5, z_exponent=1 + 2j, axis_phase_exponent=0.25)
    with pytest.raises(ValueError, match='Complex exponent'):
        gate_complex._resolve_parameters_(resolver, recursive=False)
    gate_float = PhasedXZGate(x_exponent=0.5, z_exponent=0.75, axis_phase_exponent=0.25)
    resolved_float = gate_float._resolve_parameters_(resolver, recursive=False)
    assert resolved_float.z_exponent == 0.75
    assert isinstance(resolved_float.z_exponent, float)
    s = sympy.Symbol('s')
    gate_sym = PhasedXZGate(x_exponent=0.5, z_exponent=s, axis_phase_exponent=0.25)
    resolver_sym = cirq.ParamResolver({'s': 3 + 4j})
    with pytest.raises(ValueError, match='Complex exponent'):
        gate_sym._resolve_parameters_(resolver_sym, recursive=False)
    assert not isinstance(1 + 2j, float) and isinstance(1 + 2j, numbers.Complex)
    assert not (not isinstance(0.75, float) and isinstance(0.75, numbers.Complex))

# === Segment 9 ===
import cirq

def test_resolve_parameters_reaches_line_256_s9_1():
    gate = cirq.PhasedXZGate(x_exponent=1, z_exponent=0.5, axis_phase_exponent=0.25)
    resolver = cirq.ParamResolver({})
    resolved = gate._resolve_parameters_(resolver, recursive=True)
    assert isinstance(resolved, cirq.PhasedXZGate)
    assert resolved.x_exponent == 1.0
    assert isinstance(resolved.x_exponent, float)

# === Segment 10 ===
import pytest
from cirq.ops.phased_x_z_gate import PhasedXZGate

def test_canonical_clifford_reaches_target_line_s10_1():
    """Test that canonical_clifford reaches line 341 and behaves correctly.

    Line 341 is `if not self._has_stabilizer_effect_():` inside the
    `canonical_clifford` method. To reach it, we simply need to call
    `canonical_clifford()` on a `PhasedXZGate` instance. We test both
    branches: a Clifford gate (stabilizer effect) and a non-Clifford gate.
    """
    clifford_gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.5, axis_phase_exponent=0.5)
    result = clifford_gate.canonical_clifford()
    assert result is not None
    assert isinstance(result, PhasedXZGate)
    assert result._has_stabilizer_effect_()
    non_clifford_gate = PhasedXZGate(x_exponent=0.3, z_exponent=0.3, axis_phase_exponent=0.3)
    result = non_clifford_gate.canonical_clifford()
    assert result is None
    identity_gate = PhasedXZGate(x_exponent=0.0, z_exponent=0.0, axis_phase_exponent=0.0)
    result = identity_gate.canonical_clifford()
    assert result is not None
    assert isinstance(result, PhasedXZGate)
    assert result._has_stabilizer_effect_()

# === Segment 11 ===
import numpy as np
import pytest
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate

def test_from_matrix_reaches_line_158_s11_1():
    """Test that PhasedXZGate.from_matrix executes line 158 (pre_phase -= 0.5)."""
    gate_identity = PhasedXZGate.from_matrix(np.eye(2))
    assert isinstance(gate_identity, PhasedXZGate)
    assert gate_identity.x_exponent == 0.0
    assert gate_identity.z_exponent == 0.0
    assert gate_identity.axis_phase_exponent in (0.0, -0.5)
    gate_x = PhasedXZGate.from_matrix(cirq.unitary(cirq.X))
    assert gate_x.x_exponent == 1.0
    assert gate_x.z_exponent == 0.0
    assert gate_x.axis_phase_exponent in (0.0, -0.5)
    gate_z = PhasedXZGate.from_matrix(cirq.unitary(cirq.Z))
    assert gate_z.x_exponent == 0.0
    assert gate_z.z_exponent == 1.0
    assert gate_z.axis_phase_exponent in (0.0, -0.5)
    mat_rx = cirq.unitary(cirq.rx(np.pi / 2))
    gate_rx = PhasedXZGate.from_matrix(mat_rx)
    assert np.isclose(gate_rx.x_exponent, 0.5)
    assert np.isclose(gate_rx.z_exponent, 0.0)
    assert gate_rx.axis_phase_exponent in (0.0, -0.5)
    for mat, gate in [(np.eye(2), gate_identity), (cirq.unitary(cirq.X), gate_x), (cirq.unitary(cirq.Z), gate_z), (mat_rx, gate_rx)]:
        reconstructed = cirq.unitary(gate)
        assert cirq.allclose_up_to_global_phase(reconstructed, mat)

# === Segment 12 ===
import sympy
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate

def test_unitary_parameterized_returns_none_s12_1():
    """Test that _unitary_ returns None for parameterized PhasedXZGate instances.

    This test specifically targets line 190 (`return None`) in the
    `_unitary_` method, which is only reached when the gate is parameterized.
    """
    gate_x = PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=0.5, axis_phase_exponent=0.25)
    assert cirq.is_parameterized(gate_x)
    assert gate_x._unitary_() is None
    gate_z = PhasedXZGate(x_exponent=0.5, z_exponent=sympy.Symbol('z'), axis_phase_exponent=0.25)
    assert cirq.is_parameterized(gate_z)
    assert gate_z._unitary_() is None
    gate_a = PhasedXZGate(x_exponent=0.5, z_exponent=0.5, axis_phase_exponent=sympy.Symbol('a'))
    assert cirq.is_parameterized(gate_a)
    assert gate_a._unitary_() is None
    gate_all = PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=sympy.Symbol('z'), axis_phase_exponent=sympy.Symbol('a'))
    assert cirq.is_parameterized(gate_all)
    assert gate_all._unitary_() is None
    gate_concrete = PhasedXZGate(x_exponent=0.5, z_exponent=0.5, axis_phase_exponent=0.25)
    assert not cirq.is_parameterized(gate_concrete)
    assert gate_concrete._unitary_() is not None

# === Segment 13 ===
def test_resolve_parameters_axis_phase_exponent_int_s13_1():
    import sympy
    import cirq
    from cirq.ops.phased_x_z_gate import PhasedXZGate
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.5, axis_phase_exponent=sympy.Symbol('a'))
    resolver = cirq.ParamResolver({'a': 1})
    resolved = gate._resolve_parameters_(resolver, recursive=False)
    assert isinstance(resolved.axis_phase_exponent, float)
    assert resolved.axis_phase_exponent == 1.0

# === Segment 14 ===
import pytest
import sympy
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate

@pytest.mark.parametrize('x_exponent,z_exponent,axis_phase_exponent', [(sympy.Symbol('s'), 0.5, 0.25), (0.5, sympy.Symbol('s'), 0.25), (0.5, 0.25, sympy.Symbol('s'))])
def test_has_stabilizer_effect_returns_false_for_parameterized_gate_s14_1(x_exponent, z_exponent, axis_phase_exponent):
    """A parameterized PhasedXZGate has no unitary, hence no stabilizer effect.

    This exercises the early-return branch in
    ``PhasedXZGate._has_stabilizer_effect_`` that returns ``False`` when
    ``_has_unitary_()`` is ``False`` (i.e. when the gate is parameterized).
    """
    gate = PhasedXZGate(x_exponent=x_exponent, z_exponent=z_exponent, axis_phase_exponent=axis_phase_exponent)
    assert gate._is_parameterized_()
    assert not gate._has_unitary_()
    assert gate._has_stabilizer_effect_() is False

# === Segment 15 ===
import importlib
import cirq
import cirq.ops.phased_x_z_gate as pxz_module

def test_type_checking_import_cirq_s15_1():
    """Force the TYPE_CHECKING guard to True so the guarded `import cirq` executes."""
    assert pxz_module.TYPE_CHECKING is False
    pxz_module.TYPE_CHECKING = True
    try:
        importlib.reload(pxz_module)
        gate = pxz_module.PhasedXZGate(x_exponent=0.3, z_exponent=0.4, axis_phase_exponent=0.5)
        assert gate.x_exponent == 0.3
        assert gate.z_exponent == 0.4
        assert gate.axis_phase_exponent == 0.5
    finally:
        pxz_module.TYPE_CHECKING = False
        importlib.reload(pxz_module)

# === Segment 16 ===
import importlib
import typing
import cirq
import cirq.ops.phased_x_z_gate as pxz_module

def test_type_checking_import_cirq_s16_1():
    """Force the TYPE_CHECKING guard to True so the guarded `import cirq` executes."""
    assert typing.TYPE_CHECKING is False
    typing.TYPE_CHECKING = True
    try:
        importlib.reload(pxz_module)
        gate = pxz_module.PhasedXZGate(x_exponent=0.3, z_exponent=0.4, axis_phase_exponent=0.5)
        assert gate.x_exponent == 0.3
        assert gate.z_exponent == 0.4
        assert gate.axis_phase_exponent == 0.5
    finally:
        typing.TYPE_CHECKING = False
        importlib.reload(pxz_module)

# === Segment 17 ===
import sympy
from cirq.ops.phased_x_z_gate import PhasedXZGate

def test_value_equality_values_parameterized_s17_1():
    x = sympy.Symbol('x')
    gate = PhasedXZGate(x_exponent=x, z_exponent=0.25, axis_phase_exponent=0.5)
    assert gate._is_parameterized_()
    values = gate._value_equality_values_()
    assert values == (x, 0.25, 0.5)
    other = PhasedXZGate(x_exponent=x, z_exponent=0.25, axis_phase_exponent=0.5)
    assert gate == other

# === Segment 18 ===
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate

def test_qasm_executes_line_174_s18_1():
    gate = PhasedXZGate(x_exponent=0.3, z_exponent=0.4, axis_phase_exponent=0.5)
    q = cirq.LineQubit.range(1)
    args = cirq.QasmArgs(qubit_id_map={q[0]: 'q[0]'})
    result = gate._qasm_(args, tuple(q))
    assert result is not None
    assert 'u3' in result
    assert 'q[0]' in result

# === Segment 19 ===
import sympy
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate

def test_parameter_names_returns_union_of_exponent_parameters_s19_1():
    a, b, c = sympy.symbols('a b c')
    gate = PhasedXZGate(x_exponent=a, z_exponent=b, axis_phase_exponent=c)
    assert cirq.parameter_names(gate) == {'a', 'b', 'c'}

# === Segment 20 ===
import numbers
import pytest
import sympy
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate

def test_resolve_parameters_reaches_line_252_s20_1():
    """Exercise the `z_exponent = float(z_exponent)` line in PhasedXZGate._resolve_parameters_.

    Line 252 is only reached when:
      * line 250 is True: `z_exponent` is NOT a `float` but IS a `numbers.Complex`
      * line 251 is True: `z_exponent` IS a `numbers.Real`

    An `int` satisfies both: it is a `numbers.Real` (hence `numbers.Complex`)
    but is not a Python `float`.  Passing an `int` therefore forces the
    conversion at line 252 to run.
    """
    resolver = cirq.ParamResolver({})
    gate_int = PhasedXZGate(x_exponent=0.5, z_exponent=1, axis_phase_exponent=0.25)
    resolved = gate_int._resolve_parameters_(resolver, recursive=False)
    assert resolved.z_exponent == 1.0
    assert isinstance(resolved.z_exponent, float)
    assert resolved.x_exponent == 0.5
    assert resolved.axis_phase_exponent == 0.25
    assert not isinstance(1, float)
    assert isinstance(1, numbers.Complex)
    assert isinstance(1, numbers.Real)

# === Segment 21 ===
import pytest
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate

def test_resolve_parameters_complex_x_exponent_raises_s21_1():
    gate = PhasedXZGate(x_exponent=1 + 2j, z_exponent=0.5, axis_phase_exponent=0.25)
    resolver = cirq.ParamResolver({})
    with pytest.raises(ValueError, match='Complex exponent'):
        gate._resolve_parameters_(resolver, recursive=True)

# === Segment 22 ===
import pytest
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate

def test_resolve_parameters_axis_phase_exponent_complex_s22_1():
    """Test that a complex (non-real) axis_phase_exponent raises ValueError.

    This executes line 266 in PhasedXZGate._resolve_parameters_:
        raise ValueError(
            f'Complex exponent {axis_phase_exponent} not allowed in cirq.PhasedXZGate'
        )
    """
    gate = PhasedXZGate(x_exponent=0.5, z_exponent=0.5, axis_phase_exponent=1 + 2j)
    resolver = cirq.ParamResolver({})
    with pytest.raises(ValueError, match='Complex exponent'):
        gate._resolve_parameters_(resolver, recursive=False)

# === Segment 23 ===
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate

def test_json_dict_executes_obj_to_dict_helper_s23_1():
    gate = PhasedXZGate(x_exponent=0.3, z_exponent=0.4, axis_phase_exponent=0.5)
    d = gate._json_dict_()
    assert d['axis_phase_exponent'] == 0.5
    assert d['x_exponent'] == 0.3
    assert d['z_exponent'] == 0.4
    json_str = cirq.to_json(gate)
    assert 'PhasedXZGate' in json_str
    restored = cirq.read_json(json_text=json_str)
    assert restored == gate

# === Segment 24 ===
import cirq
from cirq.ops.phased_x_z_gate import PhasedXZGate

def test_canonical_clifford_x_greater_than_one_s24_1():
    """Executes line 370 (`x = 2 - x`) in `_canonical_xza_mod_2`.

    The provided test cases use x_exponent values in {0, 0.5, 0.3, ...} which
    after `x %= 2` yield x <= 1, so the `elif x > 1:` branch is never taken.
    Using x_exponent=1.5 (a Clifford, since 1.5 = 3 * 0.5) gives x = 1.5 after
    the modulo, which satisfies x > 1 and triggers `x = 2 - x`.
    """
    gate = PhasedXZGate(x_exponent=1.5, z_exponent=0, axis_phase_exponent=0)
    assert gate._has_stabilizer_effect_() is True
    result = gate.canonical_clifford()
    assert result is not None
    assert result.x_exponent == 0.5
