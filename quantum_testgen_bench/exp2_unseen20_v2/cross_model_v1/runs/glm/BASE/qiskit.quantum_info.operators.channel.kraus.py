from __future__ import annotations

# === Segment 0 ===
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import Choi, DensityMatrix, Operator, SuperOp
from qiskit.quantum_info.operators.channel.kraus import Kraus

def _amplitude_damping_kraus(gamma=0.25):
    """Return the two Kraus operators of amplitude damping."""
    k0 = np.array([[1.0, 0.0], [0.0, np.sqrt(1.0 - gamma)]], dtype=complex)
    k1 = np.array([[0.0, np.sqrt(gamma)], [0.0, 0.0]], dtype=complex)
    return (k0, k1)

def test_kraus_from_operator_list_and_left_right_tuple_s0_1():
    k0, k1 = _amplitude_damping_kraus()
    unitary = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    from_list = Kraus([k0, k1])
    assert len(from_list.data) == 2
    np.testing.assert_array_equal(from_list.data[0], k0)
    np.testing.assert_array_equal(from_list.data[1], k1)
    right = np.array([[0.0, np.sqrt(0.25)], [0.0, 0.0]], dtype=complex)
    from_tuple = Kraus(([k0], [right]))
    assert isinstance(from_tuple.data, tuple)
    assert len(from_tuple.data) == 2
    np.testing.assert_array_equal(from_tuple.data[0][0], k0)
    np.testing.assert_array_equal(from_tuple.data[1][0], right)
    equal_sides = Kraus(([unitary], [unitary.copy()]))
    assert isinstance(equal_sides.data, list)
    np.testing.assert_array_equal(equal_sides.data[0], unitary)

def test_kraus_is_cptp_for_amplitude_damping_and_rejects_trace_decreasing_maps_s0_2():
    k0, k1 = _amplitude_damping_kraus(gamma=0.3)
    channel = Kraus([k0, k1])
    completeness = k0.conj().T @ k0 + k1.conj().T @ k1
    np.testing.assert_allclose(completeness, np.eye(2), atol=1e-14)
    assert channel.is_cptp()
    assert channel.is_cptp(atol=1e-12, rtol=1e-12)
    scaled = Kraus([2.0 * k0, 2.0 * k1])
    assert not scaled.is_cptp()
    np.testing.assert_allclose(scaled.data[0].conj().T @ scaled.data[0] + scaled.data[1].conj().T @ scaled.data[1], 4.0 * np.eye(2), atol=1e-14)
    nearly_tp = Kraus([np.sqrt(1.01) * np.eye(2, dtype=complex)])
    assert not nearly_tp.is_cptp(atol=0.005, rtol=0.0)
    assert nearly_tp.is_cptp(atol=0.02, rtol=0.0)

def test_kraus_right_sided_representation_is_never_cptp_s0_3():
    k0, _ = _amplitude_damping_kraus()
    right = np.array([[0.0, 0.1], [0.0, 0.0]], dtype=complex)
    channel = Kraus(([k0], [right]))
    assert not channel.is_cptp()
    assert not channel.is_cptp(atol=1e-08, rtol=1e-08)

def test_kraus_conjugate_transpose_and_adjoint_are_quantitatively_correct_s0_4():
    rng = np.random.default_rng(42)
    matrix = rng.normal(size=(2, 3)) + 1j * rng.normal(size=(2, 3))
    channel = Kraus(matrix, input_dims=(3,), output_dims=(2,))
    conjugate = channel.conjugate()
    np.testing.assert_array_equal(conjugate.data[0], np.conj(matrix))
    np.testing.assert_array_equal(channel.data[0], matrix)
    assert conjugate.input_dims() == channel.input_dims()
    assert conjugate.output_dims() == channel.output_dims()
    transpose = channel.transpose()
    np.testing.assert_array_equal(transpose.data[0], matrix.T)
    assert transpose.input_dims() == (2,)
    assert transpose.output_dims() == (3,)
    adjoint = channel.adjoint()
    np.testing.assert_array_equal(adjoint.data[0], matrix.conj().T)
    assert adjoint.input_dims() == (2,)
    assert adjoint.output_dims() == (3,)
    right = matrix + 0.25
    right_channel = Kraus(([matrix], [right]))
    np.testing.assert_array_equal(right_channel.conjugate().data[1][0], np.conj(right))
    np.testing.assert_array_equal(right_channel.transpose().data[1][0], right.T)
    np.testing.assert_array_equal(right_channel.adjoint().data[1][0], right.conj().T)

def test_kraus_evolution_matches_analytical_amplitude_damping_map_s0_5():
    gamma = 0.37
    k0, k1 = _amplitude_damping_kraus(gamma)
    channel = Kraus([k0, k1])
    rho = np.array([[0.65, 0.12 + 0.18j], [0.12 - 0.18j, 0.35]], dtype=complex)
    evolved = np.asarray(channel._evolve(DensityMatrix(rho)).data)
    expected = np.array([[rho[0, 0] + gamma * rho[1, 1], np.sqrt(1.0 - gamma) * rho[0, 1]], [np.sqrt(1.0 - gamma) * rho[1, 0], (1.0 - gamma) * rho[1, 1]]], dtype=complex)
    np.testing.assert_allclose(evolved, expected, atol=1e-12)
    np.testing.assert_allclose(np.trace(evolved), 1.0, atol=1e-12)
    np.testing.assert_allclose(evolved, evolved.conj().T, atol=1e-12)

def test_kraus_compose_matches_superoperator_composition_for_both_orders_s0_6():
    k0, k1 = _amplitude_damping_kraus(0.2)
    amplitude = Kraus([k0, k1])
    phase = Kraus([np.array([[np.exp(0.37j), 0.0], [0.0, np.exp(-0.23j)]], dtype=complex)])
    normal = amplitude.compose(phase)
    expected_normal = SuperOp(amplitude).compose(SuperOp(phase))
    np.testing.assert_allclose(SuperOp(normal).data, expected_normal.data, atol=1e-12)
    front = amplitude.compose(phase, front=True)
    expected_front = SuperOp(amplitude).compose(SuperOp(phase), front=True)
    np.testing.assert_allclose(SuperOp(front).data, expected_front.data, atol=1e-12)
    left = phase.data[0] @ amplitude.data[0]
    np.testing.assert_allclose(normal.data[0], left, atol=1e-12)
    left_front = amplitude.data[0] @ phase.data[0]
    np.testing.assert_allclose(front.data[0], left_front, atol=1e-12)

def test_kraus_tensor_accepts_non_kraus_operator_and_matches_product_channel_s0_7():
    k0, k1 = _amplitude_damping_kraus(0.15)
    channel = Kraus([k0, k1])
    identity = np.eye(2, dtype=complex)
    tensor = channel.tensor(identity)
    np.testing.assert_allclose(tensor.data[0], np.kron(k0, identity), atol=1e-12)
    np.testing.assert_allclose(tensor.data[1], np.kron(k1, identity), atol=1e-12)
    rho = np.array([[0.7, 0.1 + 0.2j], [0.1 - 0.2j, 0.3]], dtype=complex)
    sigma = np.array([[0.4, -0.3j], [0.3j, 0.6]], dtype=complex)
    expected = np.kron(k0 @ rho @ k0.conj().T + k1 @ rho @ k1.conj().T, identity @ sigma @ identity.conj().T)
    actual = np.asarray(tensor._evolve(DensityMatrix(np.kron(rho, sigma))).data)
    np.testing.assert_allclose(actual, expected, atol=1e-12)

def test_kraus_addition_and_subtraction_match_choi_arithmetic_s0_8():
    rng = np.random.default_rng(42)
    a = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    b = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    first = Kraus([a])
    second = Kraus([b])
    total = first + second
    difference = first - second
    np.testing.assert_allclose(Choi(total).data, Choi(first).data + Choi(second).data, atol=1e-12)
    np.testing.assert_allclose(Choi(difference).data, Choi(first).data - Choi(second).data, atol=1e-12)
    np.testing.assert_allclose(SuperOp(total).data, SuperOp(first).data + SuperOp(second).data, atol=1e-12)

def test_kraus_multiplication_by_negative_and_complex_numbers_matches_superoperator_s0_9():
    rng = np.random.default_rng(42)
    matrix = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    channel = Kraus([matrix])
    negative = channel * -2.0
    np.testing.assert_allclose(SuperOp(negative).data, -2.0 * SuperOp(channel).data, atol=1e-12)
    factor = 1.5 - 0.75j
    complex_scaled = channel * factor
    np.testing.assert_allclose(SuperOp(complex_scaled).data, factor * SuperOp(channel).data, atol=1e-12)

# === Segment 1 ===
import numpy as np
from qiskit.circuit import QuantumCircuit
from qiskit.quantum_info import DensityMatrix, Operator, SuperOp
from qiskit.quantum_info.operators.channel.kraus import Kraus

def _amplitude_damping_kraus_s1(gamma=0.25):
    """Return the two Kraus operators of amplitude damping."""
    k0 = np.array([[1.0, 0.0], [0.0, np.sqrt(1.0 - gamma)]], dtype=complex)
    k1 = np.array([[0.0, np.sqrt(gamma)], [0.0, 0.0]], dtype=complex)
    return (k0, k1)

def test_kraus_from_single_matrix_preserves_complex_values_and_dimensions_s1_1():
    matrix = np.array([[1.0 + 2j, 3.0], [4.0, 5.0 - 1j]], dtype=complex)
    channel = Kraus(matrix, input_dims=(2,), output_dims=(2,))
    assert channel.input_dims() == (2,)
    assert channel.output_dims() == (2,)
    assert len(channel.data) == 1
    np.testing.assert_array_equal(channel.data[0], matrix)
    channel.data[0][0, 0] = 99.0
    np.testing.assert_array_equal(channel.data[0][0, 0], 99.0)

def test_kraus_from_circuit_instruction_operator_and_superoperator_s1_2():
    qc = QuantumCircuit(1)
    qc.h(0)
    from_circuit = Kraus(qc)
    from_instruction = Kraus(qc.to_instruction())
    from_operator = Kraus(Operator(qc))
    expected = Operator(qc).data
    np.testing.assert_allclose(SuperOp(from_circuit).data, SuperOp(from_operator).data)
    np.testing.assert_allclose(SuperOp(from_instruction).data, SuperOp(from_operator).data)
    for actual in (from_circuit.data[0], from_instruction.data[0]):
        phase = actual[0, 0] / expected[0, 0]
        np.testing.assert_allclose(abs(phase), 1.0, atol=1e-12)
        np.testing.assert_allclose(actual, phase * expected, atol=1e-12)
    assert from_circuit.input_dims() == (2,)
    assert from_circuit.output_dims() == (2,)
    k0, k1 = _amplitude_damping_kraus_s1()
    amplitude = Kraus([k0, k1])
    from_superop = Kraus(SuperOp(amplitude))
    np.testing.assert_allclose(SuperOp(from_superop).data, SuperOp(amplitude).data)

def test_kraus_compose_handles_right_sided_representations_s1_3():
    left = np.array([[1.0, 2j], [3.0, 4.0]], dtype=complex)
    right = np.array([[0.5, 1j], [-2.0, 1.0]], dtype=complex)
    regular = Kraus([left])
    right_sided = Kraus(([left], [right]))
    normal = regular.compose(right_sided)
    assert isinstance(normal.data, tuple)
    np.testing.assert_allclose(normal.data[0][0], left @ left, atol=1e-12)
    np.testing.assert_allclose(normal.data[1][0], right @ left, atol=1e-12)
    reverse = right_sided.compose(regular)
    assert isinstance(reverse.data, tuple)
    np.testing.assert_allclose(reverse.data[0][0], left @ left, atol=1e-12)
    np.testing.assert_allclose(reverse.data[1][0], left @ right, atol=1e-12)
    front = right_sided.compose(regular, front=True)
    assert isinstance(front.data, tuple)
    np.testing.assert_allclose(front.data[0][0], left @ left, atol=1e-12)
    np.testing.assert_allclose(front.data[1][0], right @ left, atol=1e-12)

def test_kraus_multiplication_scales_positive_numbers_by_square_root_s1_4():
    k0, k1 = _amplitude_damping_kraus_s1(0.3)
    channel = Kraus([k0, k1])
    scaled = channel * 4.0
    np.testing.assert_allclose(scaled.data[0], 2.0 * k0, atol=1e-12)
    np.testing.assert_allclose(scaled.data[1], 2.0 * k1, atol=1e-12)
    np.testing.assert_allclose(SuperOp(scaled).data, 4.0 * SuperOp(channel).data, atol=1e-12)
    assert not scaled.is_cptp()
    right = k1 + 0.1
    right_scaled = Kraus(([k0], [right])) * 2.0
    assert isinstance(right_scaled.data, tuple)
    np.testing.assert_allclose(right_scaled.data[0][0], np.sqrt(2.0) * k0, atol=1e-12)
    np.testing.assert_allclose(right_scaled.data[1][0], np.sqrt(2.0) * right, atol=1e-12)

# === Segment 2 ===
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import DensityMatrix, Operator, SuperOp
from qiskit.quantum_info.operators.channel.kraus import Kraus

def _amplitude_damping_kraus_s2(gamma: float=0.25):
    """Return the two Kraus operators of amplitude damping."""
    k0 = np.array([[1.0, 0.0], [0.0, np.sqrt(1.0 - gamma)]], dtype=complex)
    k1 = np.array([[0.0, np.sqrt(gamma)], [0.0, 0.0]], dtype=complex)
    return (k0, k1)

def test_kraus_init_rejects_empty_and_unsupported_inputs_s2_1():
    """Empty or unsupported constructor data raises the documented exception."""
    with pytest.raises(QiskitError):
        Kraus([])
    with pytest.raises(QiskitError):
        Kraus('not a channel')

def test_kraus_compose_matches_manual_kraus_composition_s2_2():
    """Composition multiplies each right-channel Kraus operator by each left one."""
    k0, k1 = _amplitude_damping_kraus_s2()
    phase = np.diag([1.0, np.exp(0.37j)])
    left = Kraus([k0, k1])
    right = Kraus([phase])
    result = left.compose(right)
    expected_kraus = [phase @ k0, phase @ k1]
    expected = Kraus(expected_kraus)
    np.testing.assert_allclose(np.asarray(SuperOp(result).data), np.asarray(SuperOp(expected).data), atol=1e-13)

def test_kraus_compose_front_reverses_composition_order_s2_3():
    """front=True gives the reverse matrix-product order."""
    k0, k1 = _amplitude_damping_kraus_s2()
    phase = np.diag([1.0, np.exp(-0.41j)])
    left = Kraus([k0, k1])
    right = Kraus([phase])
    result = left.compose(right, front=True)
    expected = Kraus([k0 @ phase, k1 @ phase])
    np.testing.assert_allclose(np.asarray(SuperOp(result).data), np.asarray(SuperOp(expected).data), atol=1e-13)

def test_kraus_expand_with_matching_dimensions_gives_tensor_product_channel_s2_4():
    """Matching channels expand to the expected four-dimensional channel."""
    first = Kraus([np.eye(2, dtype=complex)])
    second = Kraus([np.eye(2, dtype=complex)])
    result = first.expand(second)
    expected = Kraus([np.eye(4, dtype=complex)])
    np.testing.assert_allclose(np.asarray(SuperOp(result).data), np.asarray(SuperOp(expected).data), atol=1e-13)

# === Segment 3 ===
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import Choi, DensityMatrix, Operator, SuperOp
from qiskit.quantum_info.operators.channel.kraus import Kraus

def _amplitude_damping_kraus_s3(gamma=0.25):
    """Return the two Kraus operators of amplitude damping."""
    k0 = np.array([[1.0, 0.0], [0.0, np.sqrt(1.0 - gamma)]], dtype=complex)
    k1 = np.array([[0.0, np.sqrt(gamma)], [0.0, 0.0]], dtype=complex)
    return (k0, k1)

def test_init_rejects_kraus_operators_with_different_shapes_s3_1():
    """All Kraus operators must have the same matrix shape."""
    with pytest.raises(QiskitError):
        Kraus([np.eye(2, dtype=complex), np.eye(3, dtype=complex)])

def test_init_rejects_empty_and_invalid_data_s3_2():
    """Empty collections and unsupported objects are invalid Kraus inputs."""
    with pytest.raises(QiskitError):
        Kraus([])
    with pytest.raises(QiskitError):
        Kraus('not a channel')

def test_compose_rejects_mismatched_qargs_s3_3():
    """Composition rejects a qargs list whose length differs from the channel."""
    one_qubit = Kraus(np.eye(2, dtype=complex))
    two_qubit = Kraus(np.eye(4, dtype=complex))
    with pytest.raises(QiskitError):
        one_qubit.compose(two_qubit, qargs=[0])
    with pytest.raises(QiskitError):
        one_qubit.compose(two_qubit)
