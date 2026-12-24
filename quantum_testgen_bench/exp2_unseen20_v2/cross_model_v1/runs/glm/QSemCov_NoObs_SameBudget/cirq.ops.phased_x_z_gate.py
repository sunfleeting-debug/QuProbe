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
import json
import math
import cirq
import numpy as np
import pytest
import scipy.linalg
import sympy
from cirq.ops.phased_x_z_gate import PhasedXZGate, _canonical_xza_mod_2, _clifford_as_phasedzx_params

def _reference_phxz_matrix(axis_phase_exponent: float, x_exponent: float, z_exponent: float) -> np.ndarray:
    """Independent closed-form matrix for the documented PhXZ convention."""
    x_angle = np.pi * x_exponent / 2
    z_angle = np.pi * z_exponent / 2
    axis_angle = np.pi * axis_phase_exponent
    phase = np.exp(1j * (x_angle + z_angle))
    cx = np.cos(x_angle)
    sx = np.sin(x_angle)
    return np.array([[phase * cx * np.cos(z_angle), -1j * phase * sx * np.cos(z_angle + axis_angle)], [-1j * phase * sx * np.sin(z_angle + axis_angle), phase * cx * np.sin(z_angle) + phase * cx * np.cos(z_angle)]], dtype=np.complex128)

def _generic_su2_matrix(seed: int=42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    raw = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    hermitian = (raw + raw.conj().T) / 2
    hermitian -= np.trace(hermitian) * np.eye(2) / 2
    return scipy.linalg.expm(1j * hermitian)

def test_qsc_noobs_r1_from_zyz_constructors_have_exact_exponents_and_action_s5_1():
    gate = PhasedXZGate.from_zyz_exponents(z0=0.1, y=0.2, z1=0.3)
    assert gate.x_exponent == pytest.approx(0.2)
    assert gate.z_exponent == pytest.approx(0.4)
    assert gate.axis_phase_exponent == pytest.approx(0.4)
    angle_gate = PhasedXZGate.from_zyz_angles(z0_rad=0.1 * np.pi, y_rad=0.2 * np.pi, z1_rad=0.3 * np.pi)
    np.testing.assert_allclose(cirq.unitary(angle_gate), cirq.unitary(gate), rtol=1e-12, atol=1e-12)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=np.complex128)
    expected = cirq.unitary(gate) @ psi
    actual = cirq.final_state_vector(cirq.Circuit(gate.on(cirq.LineQubit(0))), initial_state=psi)
    np.testing.assert_allclose(actual, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_decomposition_has_exact_powers_and_same_channel_action_s5_2():
    a, x, z = (-0.23, 0.41, 0.67)
    gate = PhasedXZGate(axis_phase_exponent=a, x_exponent=x, z_exponent=z)
    qubit = cirq.LineQubit(3)
    operations = list(gate._decompose_([qubit]))
    assert [operation.gate for operation in operations] == [cirq.ZPowGate(exponent=-a), cirq.XPowGate(exponent=x), cirq.ZPowGate(exponent=a + z)]
    assert all((operation.qubits == (qubit,) for operation in operations))
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=np.complex128)
    expected = cirq.unitary(gate) @ psi
    actual = cirq.final_state_vector(cirq.Circuit(cirq.Circuit(operations)), initial_state=psi)
    np.testing.assert_allclose(actual, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_inverse_is_exact_adjoint_and_unsupported_powers_raise_s5_3():
    gate = PhasedXZGate(axis_phase_exponent=0.31, x_exponent=0.43, z_exponent=-0.17)
    inverse = gate ** (-1)
    assert inverse.x_exponent == pytest.approx(-0.43)
    assert inverse.z_exponent == pytest.approx(0.17)
    assert inverse.axis_phase_exponent == pytest.approx(0.14)
    np.testing.assert_allclose(cirq.unitary(inverse), cirq.unitary(gate).conj().T, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(cirq.unitary(gate) @ cirq.unitary(inverse), np.eye(2), rtol=1e-06, atol=1e-07)
    assert gate ** 1 is gate
    with pytest.raises(TypeError):
        gate ** 0.5

def test_qsc_noobs_r1_exhaustive_clifford_lookup_has_pauli_exact_semantics_s5_4():
    triples = _clifford_as_phasedzx_params()
    assert len(triples) == 28
    paulis = {'I': np.eye(2, dtype=np.complex128), 'X': np.array([[0, 1], [1, 0]], dtype=np.complex128), 'Y': np.array([[0, -1j], [1j, 0]], dtype=np.complex128), 'Z': np.array([[1, 0], [0, -1]], dtype=np.complex128)}
    for x, z, a in sorted(triples):
        gate = PhasedXZGate(axis_phase_exponent=a, x_exponent=x, z_exponent=z)
        clifford = gate.canonical_clifford()
        assert clifford is not None
        assert (clifford.x_exponent, clifford.z_exponent, clifford.axis_phase_exponent) == (x, z, a)
        unitary = cirq.unitary(clifford)
        np.testing.assert_allclose(unitary, cirq.unitary(gate), rtol=1e-06, atol=1e-07)
        for pauli in paulis.values():
            conjugated = unitary @ pauli @ unitary.conj().T
            matched = False
            for candidate in paulis.values():
                for sign in (1.0, -1.0):
                    if np.allclose(conjugated, sign * candidate, rtol=1e-06, atol=1e-07):
                        matched = True
                        break
                if matched:
                    break
            assert matched, (x, z, a)

def test_qsc_noobs_r1_canonical_helper_reduces_parameters_modulo_two_s5_5():
    assert _canonical_xza_mod_2(-0.25, 0.3, 0.2) == pytest.approx((0.25, 0.3, 1.2))
    assert _canonical_xza_mod_2(1.25, 0.3, 0.2) == pytest.approx((0.75, 0.3, 1.2))
    assert _canonical_xza_mod_2(0.0, 0.3, 0.9) == pytest.approx((0.0, 0.3, 0.0))
    assert _canonical_xza_mod_2(1.0, 0.4, 0.2) == pytest.approx((1.0, 0.0, 0.4))

# === Segment 6 ===
import math
import cirq
import numpy as np
import pytest
import scipy.linalg
import sympy
from cirq.ops.phased_x_z_gate import PhasedXZGate

def _generic_su2_matrix_s6(seed: int=42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    raw = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    hermitian = (raw + raw.conj().T) / 2
    hermitian -= np.trace(hermitian) * np.eye(2) / 2
    return scipy.linalg.expm(1j * hermitian)

def _decomposed_unitary(gate: PhasedXZGate) -> np.ndarray:
    qubit = cirq.LineQubit(0)
    return cirq.unitary(cirq.Circuit(gate._decompose_(qubit)))

def _normalized_hilbert_smidt_overlap(reference: np.ndarray, actual: np.ndarray) -> float:
    dimension = actual.shape[0]
    return abs(np.trace(reference.conj().T @ actual)) / dimension

def _pauli_transfer_matrix(unitary: np.ndarray) -> np.ndarray:
    paulis = (np.eye(2, dtype=np.complex128), np.array([[0, 1], [1, 0]], dtype=np.complex128), np.array([[0, -1j], [1j, 0]], dtype=np.complex128), np.array([[1, 0], [0, -1]], dtype=np.complex128))
    dimension = unitary.shape[0]
    return np.array([[np.real(np.trace(unitary.conj().T @ p @ unitary @ q)) / dimension for q in paulis] for p in paulis], dtype=np.float64)

def _single_qubit_pauli_expectations(state: np.ndarray) -> np.ndarray:
    paulis = (np.eye(2, dtype=np.complex128), np.array([[0, 1], [1, 0]], dtype=np.complex128), np.array([[0, -1j], [1j, 0]], dtype=np.complex128), np.array([[1, 0], [0, -1]], dtype=np.complex128))
    return np.array([np.vdot(state, pauli @ state).real for pauli in paulis], dtype=np.float64)

def test_qsc_noobs_r1_canonicalization_preserves_matrix_and_applies_exact_edge_rules_s6_1():
    cases = [(-0.25, 0.3, 0.2), (1.25, 0.3, 0.2), (0.0, 0.3, 0.9), (1.0, 0.4, 0.2), (-0.75, -0.4, -0.6)]
    for x_exponent, z_exponent, axis_phase in cases:
        gate = PhasedXZGate(axis_phase_exponent=axis_phase, x_exponent=x_exponent, z_exponent=z_exponent)
        canonical = gate._canonical()
        gate_unitary = cirq.unitary(gate)
        canonical_unitary = cirq.unitary(canonical)
        np.testing.assert_allclose(_normalized_hilbert_smidt_overlap(gate_unitary, canonical_unitary), 1.0, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(_pauli_transfer_matrix(gate_unitary), _pauli_transfer_matrix(canonical_unitary), rtol=1e-06, atol=1e-07)
        assert canonical._canonical() == canonical
    negative_x = PhasedXZGate(axis_phase_exponent=0.2, x_exponent=-0.25, z_exponent=0.3)._canonical()
    assert negative_x.x_exponent == pytest.approx(0.25)
    assert negative_x.axis_phase_exponent % 2 == pytest.approx(1.2)
    no_x = PhasedXZGate(axis_phase_exponent=0.9, x_exponent=0.0, z_exponent=0.3)._canonical()
    assert no_x.axis_phase_exponent == 0.0
    x_one = PhasedXZGate(axis_phase_exponent=0.2, x_exponent=1.0, z_exponent=0.4)._canonical()
    assert x_one.z_exponent == 0.0
    assert x_one.axis_phase_exponent == pytest.approx(0.4)

# === Segment 7 ===
import math
import cirq
import numpy as np
import pytest
import sympy
from cirq.circuits.qasm_output import QasmUGate
from cirq.ops.phased_x_z_gate import PhasedXZGate

def _reference_phased_xz_unitary(axis_phase_exponent: float, x_exponent: float, z_exponent: float) -> np.ndarray:
    """Independent Z^{-a} X^x Z^a Z^z matrix in matrix-composition order."""
    z_minus_a = np.diag([1.0, np.exp(-1j * math.pi * axis_phase_exponent)])
    z_plus_a_plus_z = np.diag([1.0, np.exp(1j * math.pi * (axis_phase_exponent + z_exponent))])
    angle = math.pi * x_exponent / 2
    x_power = np.cos(angle) * np.eye(2) - 1j * np.sin(angle) * np.array([[0.0, 1.0], [1.0, 0.0]])
    return z_plus_a_plus_z @ x_power @ z_minus_a

def test_qsc_noobs_r2_resolve_parameters_converts_exact_real_values_to_float_s7_1():
    x = sympy.Symbol('x')
    z = sympy.Symbol('z')
    a = sympy.Symbol('a')
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    resolver = cirq.ParamResolver({'x': 0.25, 'z': sympy.Rational(1, 2), 'a': sympy.Rational(3, 4)})
    resolved = gate._resolve_parameters_(resolver, recursive=True)
    assert isinstance(resolved.z_exponent, float)
    assert isinstance(resolved.axis_phase_exponent, float)
    assert resolved.z_exponent == 0.5
    assert resolved.axis_phase_exponent == 0.75
    assert resolved.x_exponent == 0.25
    assert resolved == PhasedXZGate(x_exponent=0.25, z_exponent=0.5, axis_phase_exponent=0.75)

# === Segment 8 ===
import json
import math
import cirq
import numpy as np
import pytest
import sympy
from cirq.circuits.qasm_output import QasmUGate
from cirq.ops.phased_x_z_gate import PhasedXZGate

def _reference_phased_xz_unitary_s8(axis_phase_exponent: float, x_exponent: float, z_exponent: float) -> np.ndarray:
    """Independent Z^{-a} X^x Z^a Z^z matrix in matrix-composition order."""
    z_minus_a = np.diag([1.0, np.exp(-1j * math.pi * axis_phase_exponent)])
    z_plus_a_plus_z = np.diag([1.0, np.exp(1j * math.pi * (axis_phase_exponent + z_exponent))])
    angle = math.pi * x_exponent / 2
    x_power = np.cos(angle) * np.eye(2) - 1j * np.sin(angle) * np.array([[0.0, 1.0], [1.0, 0.0]])
    return z_plus_a_plus_z @ x_power @ z_minus_a

def _assert_same_pauli_transfer(actual: np.ndarray, reference: np.ndarray) -> None:
    """Compare unitaries modulo global phase using physical Pauli invariants."""
    dimension = actual.shape[0]
    np.testing.assert_allclose(abs(np.trace(reference.conj().T @ actual)) / dimension, 1.0, rtol=1e-06, atol=1e-07)
    paulis = (np.eye(2), np.array([[0.0, 1.0], [1.0, 0.0]]), np.array([[0.0, -1j], [1j, 0.0]]), np.array([[1.0, 0.0], [0.0, -1.0]]))
    for p in paulis:
        for q in paulis:
            actual_transfer = np.real(np.trace(actual.conj().T @ p @ actual @ q)) / dimension
            reference_transfer = np.real(np.trace(reference.conj().T @ p @ reference @ q)) / dimension
            np.testing.assert_allclose(actual_transfer, reference_transfer, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_qasm_uses_exact_qubit_gate_mapping_s8_1():
    axis_phase_exponent = 0.23
    x_exponent = 0.37
    z_exponent = -0.19
    qubit = cirq.LineQubit(0)
    gate = PhasedXZGate(axis_phase_exponent=axis_phase_exponent, x_exponent=x_exponent, z_exponent=z_exponent)
    actual_qasm = cirq.Circuit(gate.on(qubit)).to_qasm()
    expected_qasm = cirq.Circuit(QasmUGate(lmda=0.5 - axis_phase_exponent, theta=x_exponent, phi=z_exponent + axis_phase_exponent - 0.5).on(qubit)).to_qasm()
    assert actual_qasm == expected_qasm
    assert actual_qasm.count('q[0]') == 1
    assert 'u3' in actual_qasm

def test_qsc_noobs_r2_qasm_matches_independent_unitary_and_decomposition_s8_2():
    gate = PhasedXZGate(axis_phase_exponent=-0.31, x_exponent=0.73, z_exponent=0.37)
    reference = _reference_phased_xz_unitary_s8(gate.axis_phase_exponent, gate.x_exponent, gate.z_exponent)
    _assert_same_pauli_transfer(gate._unitary_(), reference)
    qubit = cirq.LineQubit(0)
    decomposed = cirq.Circuit(gate._decompose_([qubit]))
    _assert_same_pauli_transfer(cirq.unitary(decomposed), reference)
    expected_qasm = cirq.Circuit(QasmUGate(lmda=0.5 - gate.axis_phase_exponent, theta=gate.x_exponent, phi=gate.z_exponent + gate.axis_phase_exponent - 0.5).on(qubit)).to_qasm()
    assert cirq.Circuit(gate.on(qubit)).to_qasm() == expected_qasm

@pytest.mark.parametrize('parameter_name,message_parameter', [('z', 'z'), ('x', 'x'), ('a', 'a')])
def test_qsc_noobs_r2_resolve_parameters_rejects_complex_exponents_s8_3(parameter_name, message_parameter):
    x = sympy.Symbol('x')
    z = sympy.Symbol('z')
    a = sympy.Symbol('a')
    gate = PhasedXZGate(x_exponent=x, z_exponent=z, axis_phase_exponent=a)
    values = {'x': 0.25, 'z': 0.5, 'a': 0.75}
    values[parameter_name] = sympy.I
    resolver = cirq.ParamResolver(values)
    with pytest.raises(ValueError, match='Complex exponent 1j not allowed in cirq\\.PhasedXZGate'):
        gate._resolve_parameters_(resolver, recursive=True)
