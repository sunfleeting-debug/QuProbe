# === Segment 0 ===
import math
import cirq
import numpy as np
import pytest
import sympy
from cirq.ops.phased_x_z_gate import PhasedXZGate

def assert_unitary_equal(actual, expected, atol=1e-08):
    """Compare single-qubit matrices either exactly or up to global phase."""
    actual = np.asarray(actual, dtype=np.complex128)
    expected = np.asarray(expected, dtype=np.complex128)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=atol)
    overlap = np.vdot(expected.ravel(), actual.ravel())
    assert abs(overlap) > 1e-12
    phase = overlap / abs(overlap)
    np.testing.assert_allclose(actual, phase * expected, rtol=0, atol=atol)

def test_constructor_exposes_exact_exponents_and_single_qubit_properties_s0_1():
    gate = PhasedXZGate(x_exponent=0.25, z_exponent=-0.75, axis_phase_exponent=1.5)
    assert gate.x_exponent == 0.25
    assert gate.z_exponent == -0.75
    assert gate.axis_phase_exponent == 1.5
    assert cirq.num_qubits(gate) == 1
    assert gate._qid_shape_() == (2,)
    assert cirq.has_unitary(gate)

def test_from_zyz_angles_and_exponents_have_exact_parameter_conversion_s0_2():
    z0, y, z1 = (0.3, 1.1, -0.7)
    from_angles = PhasedXZGate.from_zyz_angles(z0, y, z1)
    from_exponents = PhasedXZGate.from_zyz_exponents(z0 / np.pi, y / np.pi, z1 / np.pi)
    assert from_angles.x_exponent == pytest.approx(y / np.pi)
    assert from_angles.z_exponent == pytest.approx((z0 + z1) / np.pi)
    assert from_angles.axis_phase_exponent == pytest.approx(0.5 - z0 / np.pi)
    assert from_angles == from_exponents
    assert_unitary_equal(cirq.unitary(from_angles), cirq.unitary(from_exponents))

def test_from_matrix_reconstructs_gate_up_to_global_phase_s0_3():
    cases = [PhasedXZGate(x_exponent=0.0, z_exponent=0.0, axis_phase_exponent=0.0), PhasedXZGate(x_exponent=0.25, z_exponent=0.35, axis_phase_exponent=0.45), PhasedXZGate(x_exponent=0.5, z_exponent=0.0, axis_phase_exponent=0.75), PhasedXZGate(x_exponent=1.0, z_exponent=0.0, axis_phase_exponent=0.25)]
    for original in cases:
        reconstructed = PhasedXZGate.from_matrix(cirq.unitary(original))
        assert cirq.has_unitary(reconstructed)
        assert_unitary_equal(cirq.unitary(reconstructed), cirq.unitary(original))

def test_canonicalization_covers_negative_x_and_x_above_one_s0_4():
    negative_x = PhasedXZGate(x_exponent=-0.25, z_exponent=0.2, axis_phase_exponent=0.3)
    assert negative_x == PhasedXZGate(x_exponent=0.25, z_exponent=0.2, axis_phase_exponent=1.3)
    large_x = PhasedXZGate(x_exponent=1.25, z_exponent=0.2, axis_phase_exponent=0.3)
    assert large_x == PhasedXZGate(x_exponent=0.75, z_exponent=0.2, axis_phase_exponent=1.3)

def test_canonicalization_makes_axis_irrelevant_when_x_is_zero_s0_5():
    gate = PhasedXZGate(x_exponent=0.0, z_exponent=0.375, axis_phase_exponent=1.25)
    equivalent = PhasedXZGate(x_exponent=0.0, z_exponent=0.375, axis_phase_exponent=0.0)
    assert gate == equivalent
    assert_unitary_equal(cirq.unitary(gate), cirq.unitary(equivalent))

def test_equality_uses_period_two_for_z_and_axis_phase_s0_6():
    base = PhasedXZGate(x_exponent=0.375, z_exponent=0.25, axis_phase_exponent=0.5)
    equivalent = PhasedXZGate(x_exponent=0.375, z_exponent=2.25, axis_phase_exponent=2.5)
    assert base == equivalent
    assert base != PhasedXZGate(x_exponent=0.375, z_exponent=0.75, axis_phase_exponent=0.5)
    assert base != PhasedXZGate(x_exponent=0.375, z_exponent=0.25, axis_phase_exponent=1.5)

def test_power_one_is_identity_and_inverse_has_correct_unitary_s0_7():
    gate = PhasedXZGate(x_exponent=0.375, z_exponent=0.625, axis_phase_exponent=-0.25)
    assert gate ** 1 is gate
    inverse = gate ** (-1)
    assert inverse.x_exponent == -0.375
    assert inverse.z_exponent == -0.625
    assert inverse.axis_phase_exponent == pytest.approx(0.375)
    assert_unitary_equal(cirq.unitary(gate) @ cirq.unitary(inverse), np.eye(2))
    with pytest.raises(TypeError):
        gate ** 0.5

def test_parameterization_reports_names_and_resolves_real_values_s0_8():
    x = sympy.Symbol('x')
    z = sympy.Symbol('z')
    a = sympy.Symbol('a')
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    assert cirq.is_parameterized(gate)
    assert not cirq.has_unitary(gate)
    assert cirq.parameter_names(gate) == {'x', 'z', 'a'}
    resolved = cirq.resolve_parameters(gate, {'x': 0.25, 'z': 0.5, 'a': -0.75})
    assert resolved.x_exponent == 0.25
    assert resolved.z_exponent == 0.5
    assert resolved.axis_phase_exponent == -0.75
    assert cirq.has_unitary(resolved)

def test_parameter_resolution_converts_real_integers_to_float_s0_9():
    x = sympy.Symbol('x')
    gate = PhasedXZGate(x_exponent=x, z_exponent=0.0, axis_phase_exponent=0.0)

    class IntegerResolver:

        def value_of(self, value, recursive):
            return 1 if value == x else value
    resolved = gate._resolve_parameters_(IntegerResolver(), False)
    assert isinstance(resolved.x_exponent, float)
    assert resolved.x_exponent == 1.0
    assert isinstance(resolved.z_exponent, float)
    assert isinstance(resolved.axis_phase_exponent, float)

@pytest.mark.parametrize('field', ['x_exponent', 'z_exponent', 'axis_phase_exponent'])
def test_parameter_resolution_rejects_nonreal_complex_exponents_s0_10(field):
    symbol = sympy.Symbol('p')
    kwargs = {'x_exponent': 0.0, 'z_exponent': 0.0, 'axis_phase_exponent': 0.0}
    kwargs[field] = symbol
    gate = PhasedXZGate(**kwargs)

    class ComplexResolver:

        def value_of(self, value, recursive):
            return 1j if value == symbol else value
    with pytest.raises(ValueError, match='Complex exponent .* not allowed'):
        gate._resolve_parameters_(ComplexResolver(), False)

def test_phase_by_shifts_axis_by_two_turns_per_quarter_turn_s0_11():
    gate = PhasedXZGate(x_exponent=0.375, z_exponent=0.625, axis_phase_exponent=0.25)
    phased = gate._phase_by_(0.25, 0)
    assert phased.x_exponent == gate.x_exponent
    assert phased.z_exponent == gate.z_exponent
    assert phased.axis_phase_exponent == pytest.approx(0.75)
    with pytest.raises(AssertionError):
        gate._phase_by_(0.25, 1)

def test_parameterized_gate_has_no_pauli_expansion_s0_12():
    gate = PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=0.0, axis_phase_exponent=0.0)
    assert gate._pauli_expansion_() is NotImplemented

def test_with_z_exponent_changes_only_z_parameter_s0_13():
    gate = PhasedXZGate(x_exponent=0.25, z_exponent=0.5, axis_phase_exponent=0.75)
    changed = gate.with_z_exponent(-0.25)
    assert changed.x_exponent == gate.x_exponent
    assert changed.axis_phase_exponent == gate.axis_phase_exponent
    assert changed.z_exponent == -0.25
    assert changed is not gate

def test_circuit_diagram_and_repr_include_all_numeric_parameters_s0_14():
    gate = PhasedXZGate(x_exponent=0.25, z_exponent=0.5, axis_phase_exponent=0.75)
    assert str(gate) == 'PhXZ(a=0.75,x=0.25,z=0.5)'
    assert repr(gate) == 'cirq.PhasedXZGate(axis_phase_exponent=0.75, x_exponent=0.25, z_exponent=0.5)'

def test_stabilizer_detection_and_canonical_clifford_are_quantitatively_correct_s0_15():
    clifford = PhasedXZGate(x_exponent=1.0, z_exponent=0.0, axis_phase_exponent=0.25)
    assert clifford._has_stabilizer_effect_()
    canonical = clifford.canonical_clifford()
    assert canonical is not None
    assert canonical.x_exponent == 1.0
    assert canonical.z_exponent == 0.0
    assert canonical.axis_phase_exponent == 0.25
    near_clifford = PhasedXZGate(x_exponent=1.000000001, z_exponent=0.0, axis_phase_exponent=0.250000001)
    assert near_clifford._has_stabilizer_effect_()
    corrected = near_clifford.canonical_clifford()
    assert corrected is not None
    assert corrected.x_exponent == 1.0
    assert corrected.z_exponent == 0.0
    assert corrected.axis_phase_exponent == 0.25

def test_non_clifford_is_not_reported_as_having_stabilizer_effect_s0_16():
    gate = PhasedXZGate(x_exponent=0.123456, z_exponent=0.234567, axis_phase_exponent=0.345678)
    assert not gate._has_stabilizer_effect_()
    assert gate.canonical_clifford() is None

def test_parameterized_gate_is_not_treated_as_clifford_s0_17():
    gate = PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=0.0, axis_phase_exponent=0.0)
    assert not gate._has_stabilizer_effect_()
    assert gate.canonical_clifford() is None

# === Segment 1 ===
import math
import cirq
import numpy as np
import pytest
import sympy
from cirq.ops.phased_x_z_gate import PhasedXZGate

def assert_unitary_equal_s1(actual, expected, atol=1e-08):
    """Compare single-qubit matrices either exactly or up to global phase."""
    actual = np.asarray(actual, dtype=np.complex128)
    expected = np.asarray(expected, dtype=np.complex128)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=atol)
    overlap = np.vdot(expected.ravel(), actual.ravel())
    assert abs(overlap) > 1e-12
    phase = overlap / abs(overlap)
    np.testing.assert_allclose(actual, phase * expected, rtol=0, atol=atol)

def test_canonicalization_folds_z_into_axis_when_x_is_one_s1_1():
    gate = PhasedXZGate(x_exponent=1.0, z_exponent=0.2, axis_phase_exponent=0.0)
    equivalent = PhasedXZGate(x_exponent=1.0, z_exponent=0.0, axis_phase_exponent=0.1)
    assert gate == equivalent
    expected = np.array([[0.0 + 0j, 1.0 + 0j], [np.exp(1j * math.pi * 0.2), 0.0 + 0j]], dtype=np.complex128)
    np.testing.assert_allclose(cirq.unitary(gate), expected, rtol=0, atol=1e-08)

def test_unitary_is_unitary_and_matches_z_x_z_decomposition_s1_2():
    q = cirq.LineQubit(0)
    cases = [(0.0, 0.0, 0.0), (0.125, -0.375, 0.625), (0.5, 0.25, -0.75), (1.0, 0.4, 0.15), (1.375, -0.2, 0.8)]
    for x, z, a in cases:
        gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
        unitary = cirq.unitary(gate)
        expected = cirq.unitary(cirq.Circuit(cirq.Z(q) ** (-a), cirq.X(q) ** x, cirq.Z(q) ** (a + z)))
        np.testing.assert_allclose(unitary @ unitary.conj().T, np.eye(2), rtol=0, atol=1e-08)
        assert_unitary_equal_s1(unitary, expected)
        assert abs(np.linalg.det(unitary)) == pytest.approx(1.0, abs=1e-08)

def test_unitary_preserves_norm_on_a_fixed_complex_state_s1_3():
    q0, q1 = cirq.LineQubit.range(2)
    gate = PhasedXZGate(x_exponent=0.375, z_exponent=0.125, axis_phase_exponent=0.625)
    state = np.array([1.0, 1j, -0.5, 0.25], dtype=np.complex128)
    state /= np.linalg.norm(state)
    result = cirq.Simulator(dtype=np.complex128).simulate(cirq.Circuit(gate(q0)), qubit_order=[q0, q1], initial_state=state)
    evolved = result.final_state_vector.reshape(-1)
    np.testing.assert_allclose(np.linalg.norm(evolved), 1.0, rtol=0, atol=1e-08)
    expected = np.kron(cirq.unitary(gate), np.eye(2)) @ state
    np.testing.assert_allclose(evolved, expected, rtol=0, atol=1e-08)

def test_decomposition_has_exact_three_gate_structure_and_correct_unitary_s1_4():
    q = cirq.LineQubit(0)
    gate = PhasedXZGate(x_exponent=0.375, z_exponent=0.625, axis_phase_exponent=-0.25)
    decomposition = list(gate._decompose_([q]))
    assert len(decomposition) == 3
    assert [op.gate for op in decomposition] == [cirq.Z ** 0.25, cirq.X ** 0.375, cirq.Z ** 0.375]
    assert_unitary_equal_s1(cirq.unitary(cirq.Circuit(decomposition)), cirq.unitary(gate))

def test_pauli_expansion_reconstructs_the_full_unitary_matrix_s1_5():
    gate = PhasedXZGate(x_exponent=0.375, z_exponent=0.625, axis_phase_exponent=-0.25)
    expansion = gate._pauli_expansion_()
    paulis = {'I': np.eye(2, dtype=np.complex128), 'X': np.array([[0, 1], [1, 0]], dtype=np.complex128), 'Y': np.array([[0, -1j], [1j, 0]], dtype=np.complex128), 'Z': np.array([[1, 0], [0, -1]], dtype=np.complex128)}
    reconstructed = sum((expansion[name] * paulis[name] for name in paulis))
    assert set(expansion.keys()) == {'I', 'X', 'Y', 'Z'}
    assert np.linalg.norm(reconstructed) > 0
    assert_unitary_equal_s1(reconstructed, cirq.unitary(gate))

# === Segment 2 ===
import math
import cirq
import numpy as np
import pytest
import sympy
from cirq.circuits import qasm_output
from cirq.ops.phased_x_z_gate import PhasedXZGate, _canonical_xza_mod_2

@pytest.mark.parametrize(('x_exponent', 'z_exponent', 'axis_phase_exponent', 'expected'), [(-0.5, 0.25, 0.75, (0.5, 0.25, 1.75)), (0.0, 0.25, 0.75, (0.0, 0.25, 0.0)), (1.5, 0.25, 0.75, (0.5, 0.25, 1.75)), (1.0, 0.25, 0.75, (1.0, 0.0, 0.875)), (1.0, 0.0, 0.75, (1.0, 0.0, 0.75))])
def test_canonical_xza_mod_2_covers_all_canonicalization_branches_s2_1(x_exponent, z_exponent, axis_phase_exponent, expected):
    actual = _canonical_xza_mod_2(x_exponent, z_exponent, axis_phase_exponent)
    assert actual == pytest.approx(expected, abs=1e-12)
    assert all((math.isfinite(component) for component in actual))
    assert actual[1] == pytest.approx(actual[1] % 2.0, abs=1e-12)
    assert actual[2] == pytest.approx(actual[2] % 2.0, abs=1e-12)

@pytest.mark.parametrize(('parameter', 'complex_value'), [('x', 1j), ('z', 1j), ('a', 1j)])
def test_resolve_parameters_rejects_complex_numeric_exponents_s2_2(parameter, complex_value):
    x, z, a = sympy.symbols('x z a')
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    with pytest.raises(ValueError, match='Complex exponent .* not allowed'):
        gate._resolve_parameters_(cirq.ParamResolver({parameter: complex_value}), recursive=True)

# === Segment 3 ===
import sympy
import cirq
from cirq.circuits import qasm_output
from cirq.ops.phased_x_z_gate import PhasedXZGate

def test_value_equality_values_preserves_parameterized_exponents_s3_1() -> None:
    x, z, axis = sympy.symbols('x z axis')
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=axis)
    assert gate._is_parameterized_()
    assert gate._value_equality_values_() == (x, z, axis)

def test_resolve_parameters_converts_real_z_and_axis_exponents_to_float_s3_2() -> None:
    gate = PhasedXZGate(x_exponent=sympy.Symbol('x'), z_exponent=sympy.Symbol('z'), axis_phase_exponent=sympy.Symbol('axis'))
    resolved = gate._resolve_parameters_(cirq.ParamResolver({'x': sympy.Rational(1, 2), 'z': sympy.Integer(2), 'axis': sympy.Rational(3, 2)}), recursive=True)
    assert isinstance(resolved.z_exponent, float)
    assert isinstance(resolved.axis_phase_exponent, float)
    assert resolved.x_exponent == 0.5
    assert resolved.z_exponent == 2.0
    assert resolved.axis_phase_exponent == 1.5

# === Segment 4 ===
from fractions import Fraction
import cirq
import numpy as np
import pytest
import sympy

def test_unitary_is_none_for_parameterized_gate_s4_1():
    x = sympy.Symbol('x')
    z = sympy.Symbol('z')
    axis_phase = sympy.Symbol('axis_phase')
    gate = cirq.PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=axis_phase)
    assert gate._is_parameterized_() is True
    assert gate._unitary_() is None
    assert cirq.has_unitary(gate) is False

# === Segment 5 ===
import math
import cirq
import numpy as np
import pytest
import sympy
from cirq.ops.phased_x_z_gate import PhasedXZGate

def test_qsc_r1_pauli_expansion_exercises_every_key_with_nonzero_complex_terms_s5_1():
    gate = PhasedXZGate(x_exponent=0.23, z_exponent=0.37, axis_phase_exponent=0.11)
    coefficients = cirq.pauli_expansion(gate)
    assert set(coefficients) == {'I', 'X', 'Y', 'Z'}
    x_angle = math.pi * gate.x_exponent / 2
    z_angle = math.pi * gate.z_exponent / 2
    axis_angle = math.pi * gate.axis_phase_exponent
    phase = np.exp(1j * (x_angle + z_angle))
    expected = {'I': phase * math.cos(x_angle) * math.cos(z_angle), 'X': -1j * phase * math.sin(x_angle) * math.cos(z_angle + axis_angle), 'Y': -1j * phase * math.sin(x_angle) * math.sin(z_angle + axis_angle), 'Z': -1j * phase * math.cos(x_angle) * math.sin(z_angle)}
    for key in ('I', 'X', 'Y', 'Z'):
        np.testing.assert_allclose(coefficients[key], expected[key], rtol=1e-12, atol=1e-12)
    assert abs(coefficients['X'].imag) > 0.1
    assert abs(coefficients['Y'].imag) > 0.1
    assert abs(coefficients['Z'].imag) > 0.1
    assert coefficients['X'].imag != 0
    assert coefficients['Y'].imag != 0
    assert coefficients['Z'].imag != 0
    paulis = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    expanded_matrix = sum((coefficients[key] * paulis[key] for key in ('I', 'X', 'Y', 'Z')))
    np.testing.assert_allclose(expanded_matrix, cirq.unitary(gate), rtol=1e-12, atol=1e-12)

def test_qsc_r1_inverse_power_and_parameter_resolution_s5_2():
    gate = PhasedXZGate(x_exponent=0.23, z_exponent=0.37, axis_phase_exponent=0.11)
    unitary = cirq.unitary(gate)
    assert gate ** 1 is gate
    inverse = gate ** (-1)
    np.testing.assert_allclose(cirq.unitary(inverse), unitary.conj().T, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(unitary @ cirq.unitary(inverse), np.eye(2), rtol=1e-12, atol=1e-12)
    assert inverse.x_exponent == pytest.approx(-gate.x_exponent)
    assert inverse.z_exponent == pytest.approx(-gate.z_exponent)
    assert inverse.axis_phase_exponent == pytest.approx(gate.z_exponent + gate.axis_phase_exponent)
    with pytest.raises(TypeError):
        gate ** 0.5
    x, z, a = sympy.symbols('x z a')
    parameterized = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    assert parameterized._is_parameterized_()
    assert parameterized._parameter_names_() == {'x', 'z', 'a'}
    assert cirq.is_parameterized(parameterized)
    resolved = cirq.resolve_parameters(parameterized, {'x': 0.23, 'z': 0.37, 'a': 0.11})
    assert resolved.x_exponent == pytest.approx(0.23)
    assert resolved.z_exponent == pytest.approx(0.37)
    assert resolved.axis_phase_exponent == pytest.approx(0.11)
    np.testing.assert_allclose(cirq.unitary(resolved), unitary, rtol=1e-12, atol=1e-12)
    with pytest.raises(ValueError, match='Complex exponent'):
        cirq.resolve_parameters(PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a), {'x': 0.25j, 'z': 0.5, 'a': 0.75})

def test_qsc_r1_clifford_detection_and_canonical_clifford_s5_3():
    s_gate = PhasedXZGate(x_exponent=0.0, z_exponent=0.5, axis_phase_exponent=0.0)
    assert cirq.has_stabilizer_effect(s_gate)
    assert s_gate.canonical_clifford() is s_gate
    np.testing.assert_allclose(cirq.unitary(s_gate), np.array([[1, 0], [0, 1j]], dtype=complex), rtol=1e-12, atol=1e-12)
    non_clifford = PhasedXZGate(x_exponent=0.23, z_exponent=0.37, axis_phase_exponent=0.11)
    assert not cirq.has_stabilizer_effect(non_clifford)
    assert non_clifford.canonical_clifford() is None
    near_clifford = PhasedXZGate(x_exponent=0.0, z_exponent=0.5 + 1e-10, axis_phase_exponent=0.0)
    canonical = near_clifford.canonical_clifford()
    assert canonical is not None
    assert canonical.x_exponent == pytest.approx(0.0)
    assert canonical.z_exponent == pytest.approx(0.5)
    assert canonical.axis_phase_exponent == pytest.approx(0.0)

# === Segment 6 ===
import json
import re
import cirq
import numpy as np
import pytest
import sympy
from cirq.ops.phased_x_z_gate import PhasedXZGate

def test_qsc_r2_pauli_expansion_reads_and_matches_every_key_exactly_s6_1():
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    expansion = cirq.pauli_expansion(gate)
    assert set(expansion.keys()) == {'I', 'X', 'Y', 'Z'}
    x_angle = np.pi * gate.x_exponent / 2
    z_angle = np.pi * gate.z_exponent / 2
    axis_angle = np.pi * gate.axis_phase_exponent
    phase = np.exp(1j * (x_angle + z_angle))
    cx = np.cos(x_angle)
    sx = np.sin(x_angle)
    expected = {'I': phase * cx * np.cos(z_angle), 'X': -1j * phase * sx * np.cos(z_angle + axis_angle), 'Y': -1j * phase * sx * np.sin(z_angle + axis_angle), 'Z': -1j * phase * cx * np.sin(z_angle)}
    for key in ('I', 'X', 'Y', 'Z'):
        np.testing.assert_allclose(expansion[key], expected[key], rtol=1e-12, atol=1e-12)
    pauli_matrices = {'I': np.eye(2, dtype=np.complex128), 'X': np.array([[0, 1], [1, 0]], dtype=np.complex128), 'Y': np.array([[0, -1j], [1j, 0]], dtype=np.complex128), 'Z': np.array([[1, 0], [0, -1]], dtype=np.complex128)}
    reconstructed = sum((expansion[key] * pauli_matrices[key] for key in ('I', 'X', 'Y', 'Z')), np.zeros((2, 2), dtype=np.complex128))
    np.testing.assert_allclose(reconstructed, cirq.unitary(gate), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(reconstructed @ reconstructed.conj().T, np.eye(2), rtol=1e-12, atol=1e-12)

def test_qsc_r2_resolve_parameters_converts_integer_real_values_to_float_s6_2():
    x, z, axis = sympy.symbols('x z axis')
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=axis)
    resolved = cirq.resolve_parameters(gate, {'x': 1, 'z': 1, 'axis': 0})
    assert type(resolved.x_exponent) is float
    assert type(resolved.z_exponent) is float
    assert type(resolved.axis_phase_exponent) is float
    assert resolved.x_exponent == 1.0
    assert resolved.z_exponent == 1.0
    assert resolved.axis_phase_exponent == 0.0

@pytest.mark.parametrize('parameter, message', [('z', 'Complex exponent 0.25j not allowed in cirq.PhasedXZGate'), ('x', 'Complex exponent 0.25j not allowed in cirq.PhasedXZGate'), ('axis', 'Complex exponent 0.25j not allowed in cirq.PhasedXZGate')])
def test_qsc_r2_resolve_parameters_rejects_complex_exponents_s6_3(parameter, message):
    x, z, axis = sympy.symbols('x z axis')
    exponents = {'x': x, 'z': z, 'axis': axis}
    gate = PhasedXZGate(x_exponent=exponents['x'], z_exponent=exponents['z'], axis_phase_exponent=exponents['axis'])
    with pytest.raises(ValueError, match=re.escape(message)):
        cirq.resolve_parameters(gate, {parameter: 0.25j})

def test_qsc_r2_json_dict_public_round_trip_preserves_all_exponents_s6_4():
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=-0.73, axis_phase_exponent=0.19)
    payload = json.loads(cirq.to_json(gate))
    assert payload == {'cirq_type': 'PhasedXZGate', 'axis_phase_exponent': 0.19, 'x_exponent': 0.37, 'z_exponent': -0.73}
    restored = cirq.read_json(json_text=cirq.to_json(gate))
    assert restored == gate
    np.testing.assert_allclose(cirq.unitary(restored), cirq.unitary(gate), rtol=1e-12, atol=1e-12)

def test_qsc_r2_unitary_matches_pauli_expansion_state_and_density_actions_s6_5():
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    unitary = cirq.unitary(gate)
    expansion = cirq.pauli_expansion(gate)
    paulis = {'I': np.eye(2, dtype=np.complex128), 'X': np.array([[0, 1], [1, 0]], dtype=np.complex128), 'Y': np.array([[0, -1j], [1j, 0]], dtype=np.complex128), 'Z': np.array([[1, 0], [0, -1]], dtype=np.complex128)}
    reference = sum((expansion[key] * paulis[key] for key in ('I', 'X', 'Y', 'Z')), np.zeros((2, 2), dtype=np.complex128))
    np.testing.assert_allclose(unitary, reference, rtol=1e-12, atol=1e-12)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=np.complex128)
    np.testing.assert_allclose(np.vdot(psi, psi), 1.0, rtol=0, atol=1e-12)
    expected_state = reference @ psi
    np.testing.assert_allclose(unitary @ psi, expected_state, rtol=1e-12, atol=1e-12)
    rng = np.random.default_rng(42)
    a = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    gram = a @ a.conj().T
    rho = gram / np.trace(gram)
    expected_density = reference @ rho @ reference.conj().T
    np.testing.assert_allclose(unitary @ rho @ unitary.conj().T, expected_density, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.trace(unitary @ rho @ unitary.conj().T), 1.0, rtol=0, atol=1e-12)

# === Segment 7 ===
import re
import cirq
import numpy as np
import sympy
from cirq.ops.phased_x_z_gate import PhasedXZGate

def test_qsc_r2_two_qubit_qubit_asymmetry_changes_the_physical_action_s7_1():
    q0, q1 = cirq.LineQubit.range(2)
    gate0 = PhasedXZGate(x_exponent=0.37, z_exponent=-0.21, axis_phase_exponent=0.13)
    gate1 = PhasedXZGate(x_exponent=0.73, z_exponent=0.41, axis_phase_exponent=0.79)
    circuit = cirq.Circuit([gate0.on(q0), gate1.on(q1)])
    actual = cirq.unitary(circuit)
    expected = np.kron(cirq.unitary(gate0), cirq.unitary(gate1))
    swapped_expected = np.kron(cirq.unitary(gate1), cirq.unitary(gate0))
    expected_probabilities = np.abs(expected) ** 2
    actual_probabilities = np.abs(actual) ** 2
    np.testing.assert_allclose(actual_probabilities, expected_probabilities, rtol=1e-12, atol=1e-12)
    swapped_probabilities = np.abs(swapped_expected) ** 2
    assert np.max(np.abs(actual_probabilities - swapped_probabilities)) > 0.001
    pauli_x = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    pauli_y = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    identity = np.eye(2, dtype=np.complex128)
    probe_p = np.kron(pauli_x, identity)
    probe_q = np.kron(identity, pauli_y)
    original_transfer = np.real(np.trace(actual.conj().T @ probe_p @ actual @ probe_q)) / 4
    swapped_transfer = np.real(np.trace(swapped_expected.conj().T @ probe_p @ actual @ probe_q)) / 4
    assert abs(original_transfer - swapped_transfer) > 0.001

def test_qsc_tds_pauli_expansion_exercises_every_basis_key_s7_2():
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.19)
    qubit = cirq.LineQubit(0)
    unitary = cirq.unitary(gate)
    expansion = gate._pauli_expansion_()
    assert set(expansion) == {'I', 'X', 'Y', 'Z'}
    paulis = {'I': np.eye(2, dtype=np.complex128), 'X': np.array([[0, 1], [1, 0]], dtype=np.complex128), 'Y': np.array([[0, -1j], [1j, 0]], dtype=np.complex128), 'Z': np.array([[1, 0], [0, -1]], dtype=np.complex128)}
    expected_coefficients = {key: np.trace(pauli @ unitary) / 2 for key, pauli in paulis.items()}
    reconstructed = np.zeros((2, 2), dtype=np.complex128)
    for key in ('I', 'X', 'Y', 'Z'):
        coefficient = expansion[key]
        np.testing.assert_allclose(coefficient, expected_coefficients[key], rtol=1e-12, atol=1e-12)
        reconstructed += coefficient * paulis[key]
    np.testing.assert_allclose(reconstructed, unitary, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(cirq.unitary(cirq.Circuit(gate.on(qubit))), reconstructed, rtol=1e-12, atol=1e-12)
