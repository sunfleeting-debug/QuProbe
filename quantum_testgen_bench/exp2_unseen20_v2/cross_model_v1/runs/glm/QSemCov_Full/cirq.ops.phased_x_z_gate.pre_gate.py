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

def test_qsc_r1_pauli_expansion_exercises_all_keys_with_nontrivial_complex_coefficients_s5_1():
    """The public Pauli-expansion API must expose exact I, X, Y, and Z terms."""
    x, z, a = (0.37, 0.73, 0.29)
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    expansion = cirq.pauli_expansion(gate)
    assert set(expansion) == {'I', 'X', 'Y', 'Z'}
    x_angle = np.pi * x / 2
    z_angle = np.pi * z / 2
    axis_angle = np.pi * a
    phase = np.exp(1j * (x_angle + z_angle))
    cx = np.cos(x_angle)
    sx = np.sin(x_angle)
    expected = {'I': phase * cx * np.cos(z_angle), 'X': -1j * phase * sx * np.cos(z_angle + axis_angle), 'Y': -1j * phase * sx * np.sin(z_angle + axis_angle), 'Z': -1j * phase * cx * np.sin(z_angle)}
    for key in ('I', 'X', 'Y', 'Z'):
        np.testing.assert_allclose(expansion[key], expected[key], rtol=1e-12, atol=1e-12)
        assert abs(expansion[key].imag) > 0.001, f'{key} collapsed to a real coefficient: {expansion[key]}'
        assert abs(expansion[key].real) > 0.001
    paulis = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    reconstructed = sum((expansion[key] * paulis[key] for key in ('I', 'X', 'Y', 'Z')))
    np.testing.assert_allclose(reconstructed, cirq.unitary(gate), rtol=1e-12, atol=1e-12)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    np.testing.assert_allclose(reconstructed @ psi, cirq.unitary(gate) @ psi, rtol=1e-12, atol=1e-12)

def test_qsc_r1_pauli_expansion_matches_first_principles_unitaries_s5_2():
    """Independent Pauli-basis formulas agree with the public expansion API."""
    cases = [(0.37, 0.73, 0.29), (0.41, -0.63, 0.83), (0.17, 0.91, -0.37)]
    pauli_x = np.array([[0, 1], [1, 0]], dtype=complex)
    pauli_y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    pauli_z = np.array([[1, 0], [0, -1]], dtype=complex)
    for x, z, a in cases:
        gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
        expansion = cirq.pauli_expansion(gate)
        x_angle = np.pi * x / 2
        z_angle = np.pi * z / 2
        axis_angle = np.pi * a
        phase = np.exp(1j * (x_angle + z_angle))
        coefficient_i = phase * np.cos(x_angle) * np.cos(z_angle)
        coefficient_x = -1j * phase * np.sin(x_angle) * np.cos(z_angle + axis_angle)
        coefficient_y = -1j * phase * np.sin(x_angle) * np.sin(z_angle + axis_angle)
        coefficient_z = -1j * phase * np.cos(x_angle) * np.sin(z_angle)
        expected_matrix = coefficient_i * np.eye(2, dtype=complex) + coefficient_x * pauli_x + coefficient_y * pauli_y + coefficient_z * pauli_z
        actual_matrix = sum((expansion[key] * matrix for key, matrix in (('I', np.eye(2, dtype=complex)), ('X', pauli_x), ('Y', pauli_y), ('Z', pauli_z))))
        np.testing.assert_allclose(actual_matrix, expected_matrix, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(actual_matrix, cirq.unitary(gate), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(actual_matrix.conj().T @ actual_matrix, np.eye(2, dtype=complex), rtol=1e-12, atol=1e-12)

def test_qsc_r1_decomposition_and_inverse_are_exact_s5_3():
    """The documented decomposition and inverse reproduce the original action."""
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.29)
    q = cirq.LineQubit(0)
    decomposed = cirq.Circuit(cirq.decompose_once(gate.on(q)))
    np.testing.assert_allclose(cirq.unitary(decomposed), cirq.unitary(gate), rtol=1e-12, atol=1e-12)
    inverse = gate ** (-1)
    assert inverse.x_exponent == -0.37
    assert inverse.z_exponent == -0.73
    assert inverse.axis_phase_exponent == 0.73 + 0.29
    np.testing.assert_allclose(cirq.unitary(gate) @ cirq.unitary(inverse), np.eye(2, dtype=complex), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(cirq.unitary(cirq.inverse(gate)), cirq.unitary(gate).conj().T, rtol=1e-12, atol=1e-12)

def test_qsc_r1_symbolic_parameter_resolution_is_complete_and_exact_s5_4():
    """All symbolic exponents are resolved with the requested values."""
    x, z, a = sympy.symbols('x z a')
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    assert gate._is_parameterized_()
    assert gate._parameter_names_() == {'x', 'z', 'a'}
    assert gate._has_unitary_() is False
    resolved = cirq.resolve_parameters(gate, {'x': 0.37, 'z': 0.73, 'a': 0.29})
    assert resolved.x_exponent == pytest.approx(0.37)
    assert resolved.z_exponent == pytest.approx(0.73)
    assert resolved.axis_phase_exponent == pytest.approx(0.29)
    np.testing.assert_allclose(cirq.unitary(resolved), cirq.unitary(PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.29)), rtol=1e-12, atol=1e-12)

@pytest.mark.parametrize('exponent_name', ['x', 'z', 'a'])
def test_qsc_r1_complex_exponents_are_rejected_s5_5(exponent_name):
    """Parameter resolution rejects genuinely complex, non-real exponents."""
    symbols = {name: sympy.Symbol(name) for name in ('x', 'z', 'a')}
    gate = PhasedXZGate(x_exponent=symbols['x'], z_exponent=symbols['z'], axis_phase_exponent=symbols['a'])
    values = {'x': 0.25, 'z': 0.5, 'a': 0.75}
    values[exponent_name] = 0.25 + 0.5j
    with pytest.raises(ValueError, match='Complex exponent'):
        cirq.resolve_parameters(gate, values)

def test_qsc_r1_phase_by_changes_matrix_quantitatively_s5_6():
    """The phase protocol changes the axis phase by the documented amount."""
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.29)
    phased = gate._phase_by_(0.25, 0)
    assert phased.axis_phase_exponent == pytest.approx(0.29 + 0.5)
    assert phased.x_exponent == pytest.approx(0.37)
    assert phased.z_exponent == pytest.approx(0.73)
    expected = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.79)
    np.testing.assert_allclose(cirq.unitary(phased), cirq.unitary(expected), rtol=1e-12, atol=1e-12)
    assert not np.allclose(cirq.unitary(phased), cirq.unitary(gate))

# === Segment 6 ===
import json
import re
import cirq
import numpy as np
import pytest
import sympy
from cirq.ops.phased_x_z_gate import PhasedXZGate

def test_qsc_r2_pauli_expansion_exercises_every_key_with_exact_semantics_s6_1():
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.11)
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
    pauli_matrices = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    expanded_matrix = sum((expansion[key] * pauli_matrices[key] for key in ('I', 'X', 'Y', 'Z')))
    expected_matrix = sum((expected[key] * pauli_matrices[key] for key in ('I', 'X', 'Y', 'Z')))
    np.testing.assert_allclose(expanded_matrix, expected_matrix, rtol=1e-12, atol=1e-12)

def test_qsc_r2_resolve_parameters_converts_real_values_and_rejects_complex_values_s6_2():
    fields = ('x_exponent', 'z_exponent', 'axis_phase_exponent')
    for field in fields:
        symbol = sympy.Symbol('t')
        kwargs = {'x_exponent': 0.25, 'z_exponent': 0.5, 'axis_phase_exponent': -0.75}
        kwargs[field] = symbol
        gate = PhasedXZGate(**kwargs)
        resolved = cirq.resolve_parameters(gate, {'t': 1})
        resolved_value = getattr(resolved, field)
        assert isinstance(resolved_value, float)
        assert resolved_value == 1.0
        other_fields = [name for name in fields if name != field]
        for other in other_fields:
            assert isinstance(getattr(resolved, other), float)
    for field in fields:
        symbol = sympy.Symbol('t')
        kwargs = {'x_exponent': 0.25, 'z_exponent': 0.5, 'axis_phase_exponent': -0.75}
        kwargs[field] = symbol
        gate = PhasedXZGate(**kwargs)
        with pytest.raises(ValueError, match='Complex exponent .* not allowed'):
            cirq.resolve_parameters(gate, {'t': 1.25 + 2.5j})

# === Segment 7 ===
import json
import re
import cirq
import numpy as np
import pytest
import sympy
from cirq.ops.phased_x_z_gate import PhasedXZGate

def _qasm_u3_parameters(qasm: str) -> tuple[float, float, float]:
    """Extract U3 parameters in units of pi from Cirq's QASM output."""
    match = re.search('u3\\(\\s*([^,]+)\\s*,\\s*([^,]+)\\s*,\\s*([^)]+)\\)\\s+q\\[0\\];', qasm)
    assert match is not None, qasm
    expressions = [sympy.sympify(match.group(i)) for i in range(1, 4)]
    parameters = tuple((float(expression / sympy.pi) for expression in expressions))
    return parameters

def test_qsc_r2_qasm_matches_unitary_with_exact_global_phase_s7_1():
    x, z, axis = (0.37, 0.73, 0.11)
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=axis)
    q = cirq.LineQubit(0)
    qasm = cirq.qasm(cirq.Circuit(gate.on(q)))
    theta, phi, lmda = _qasm_u3_parameters(qasm)
    np.testing.assert_allclose(theta, x, rtol=0, atol=1e-15)
    np.testing.assert_allclose(phi, z + axis - 0.5, rtol=0, atol=1e-15)
    np.testing.assert_allclose(lmda, 0.5 - axis, rtol=0, atol=1e-15)
    c = np.cos(np.pi * theta / 2)
    s = np.sin(np.pi * theta / 2)
    qasm_unitary = np.array([[c, -np.exp(1j * np.pi * lmda) * s], [np.exp(1j * np.pi * phi) * s, np.exp(1j * np.pi * (phi + lmda)) * c]], dtype=complex)
    expected_global_phase = np.exp(1j * np.pi * x / 2)
    expected_unitary = expected_global_phase * qasm_unitary
    np.testing.assert_allclose(cirq.unitary(gate), expected_unitary, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(cirq.unitary(gate) @ np.array([1, 0], dtype=complex), expected_unitary @ np.array([1, 0], dtype=complex), rtol=1e-12, atol=1e-12)

def test_qsc_r2_json_dict_contains_all_exact_gate_parameters_s7_2():
    gate = PhasedXZGate(x_exponent=0.37, z_exponent=0.73, axis_phase_exponent=0.11)
    encoded = cirq.to_json(gate)
    payload = json.loads(encoded)
    assert payload['cirq_type'] == 'PhasedXZGate'
    assert payload['axis_phase_exponent'] == 0.11
    assert payload['x_exponent'] == 0.37
    assert payload['z_exponent'] == 0.73
    assert set(payload) == {'cirq_type', 'axis_phase_exponent', 'x_exponent', 'z_exponent'}
    decoded = cirq.read_json(json_text=encoded)
    assert decoded == gate
    np.testing.assert_allclose(cirq.unitary(decoded), cirq.unitary(gate), rtol=1e-12, atol=1e-12)
