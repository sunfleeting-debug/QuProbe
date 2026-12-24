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

# === Segment 4 ===
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import Choi, DensityMatrix, Operator, SuperOp
from qiskit.quantum_info.operators.channel.kraus import Kraus

def _random_complex_matrix(rng, dim):
    return rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))

def _random_density_matrix(rng, dim):
    a = _random_complex_matrix(rng, dim)
    gram = a @ a.conj().T
    return gram / np.trace(gram)

def _apply_kraus(channel, rho):
    return sum((kraus @ rho @ kraus.conj().T for kraus in channel.data))

def test_qsc_noobs_r1_kraus_matrix_and_list_constructor_actions_s4_1():
    rng = np.random.default_rng(42)
    k0 = _random_complex_matrix(rng, 2)
    k1 = _random_complex_matrix(rng, 2)
    rho = _random_density_matrix(rng, 2)
    single = Kraus(k0)
    multiple = Kraus([k0, k1])
    expected_single = k0 @ rho @ k0.conj().T
    expected_multiple = expected_single + k1 @ rho @ k1.conj().T
    np.testing.assert_allclose(single._evolve(DensityMatrix(rho)).data, expected_single, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(multiple._evolve(DensityMatrix(rho)).data, expected_multiple, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(Choi(single).data, Choi(multiple).data - Choi(Kraus(k1)).data, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_kraus_cptp_detection_with_complex_channel_s4_2():
    phase = np.exp(0.73j)
    k0 = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex)
    k1 = np.array([[0.0, np.sqrt(0.6) * phase], [0.0, np.sqrt(0.4)]], dtype=complex)
    channel = Kraus([k0, k1])
    assert channel.is_cptp()
    completeness = k0.conj().T @ k0 + k1.conj().T @ k1
    np.testing.assert_allclose(completeness, np.eye(2), rtol=1e-06, atol=1e-07)
    non_tp = Kraus([np.diag([1.0, 0.5])])
    assert not non_tp.is_cptp()

def test_qsc_noobs_r1_kraus_transpose_and_adjoint_are_distinct_exact_maps_s4_3():
    rng = np.random.default_rng(42)
    operator = _random_complex_matrix(rng, 2)
    channel = Kraus([operator])
    rho = _random_density_matrix(rng, 2)
    transposed = channel.transpose()
    expected_transpose = operator.T @ rho @ operator.conj()
    np.testing.assert_allclose(transposed._evolve(DensityMatrix(rho)).data, expected_transpose, rtol=1e-06, atol=1e-07)
    adjoint = channel.adjoint()
    expected_adjoint = operator.conj().T @ rho @ operator
    np.testing.assert_allclose(adjoint._evolve(DensityMatrix(rho)).data, expected_adjoint, rtol=1e-06, atol=1e-07)
    assert not np.allclose(transposed._evolve(DensityMatrix(rho)).data, adjoint._evolve(DensityMatrix(rho)).data, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_kraus_compose_front_and_default_order_s4_4():
    rng = np.random.default_rng(42)
    left = [_random_complex_matrix(rng, 2)]
    right = [_random_complex_matrix(rng, 2)]
    a = Kraus(left)
    b = Kraus(right)
    rho = _random_density_matrix(rng, 2)
    default = a.compose(b)
    front = a.compose(b, front=True)
    a_then_b = _apply_kraus(b, _apply_kraus(a, rho))
    b_then_a = _apply_kraus(a, _apply_kraus(b, rho))
    np.testing.assert_allclose(default._evolve(DensityMatrix(rho)).data, a_then_b, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(front._evolve(DensityMatrix(rho)).data, b_then_a, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_kraus_tensor_and_expand_have_distinct_product_orders_s4_5():
    rng = np.random.default_rng(42)
    a0 = _random_complex_matrix(rng, 2)
    b0 = _random_complex_matrix(rng, 2)
    a = Kraus([a0])
    b = Kraus([b0])
    rho = _random_density_matrix(rng, 4)
    tensor = a.tensor(b)
    expand = a.expand(b)
    expected_tensor = np.kron(a0, b0) @ rho @ np.kron(a0, b0).conj().T
    expected_expand = np.kron(b0, a0) @ rho @ np.kron(b0, a0).conj().T
    np.testing.assert_allclose(tensor._evolve(DensityMatrix(rho)).data, expected_tensor, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(expand._evolve(DensityMatrix(rho)).data, expected_expand, rtol=1e-06, atol=1e-07)
    assert not np.allclose(tensor._evolve(DensityMatrix(rho)).data, expand._evolve(DensityMatrix(rho)).data, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_kraus_multiply_scales_exact_superoperator_s4_6():
    rng = np.random.default_rng(42)
    channel = Kraus([_random_complex_matrix(rng, 2)])
    for scalar in (0.25, -0.5 + 0.75j):
        multiplied = channel._multiply(scalar)
        np.testing.assert_allclose(SuperOp(multiplied).data, scalar * SuperOp(channel).data, rtol=1e-06, atol=1e-07)
    with pytest.raises(QiskitError, match='other is not a number'):
        channel._multiply('not-a-number')

def test_qsc_noobs_r1_kraus_circuit_constructor_matches_unitary_action_s4_7():
    rng = np.random.default_rng(42)
    circuit = QuantumCircuit(2)
    circuit.rz(0.37, 0)
    circuit.rx(0.73, 1)
    circuit.cp(0.19, 0, 1)
    circuit.u(0.21, -0.37, 0.53, 0)
    channel = Kraus(circuit)
    unitary = Operator(circuit).data
    rho = _random_density_matrix(rng, 4)
    expected = unitary @ rho @ unitary.conj().T
    np.testing.assert_allclose(channel._evolve(DensityMatrix(rho)).data, expected, rtol=1e-06, atol=1e-07)
    assert channel.is_cptp()

# === Segment 5 ===
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import Choi, DensityMatrix, Operator, SuperOp
from qiskit.quantum_info.operators.channel.kraus import Kraus

def _random_complex_matrix_s5(rng, dim):
    return rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))

def _random_density_matrix_s5(rng, dim):
    a = _random_complex_matrix_s5(rng, dim)
    gram = a @ a.conj().T
    return gram / np.trace(gram)

def _apply_kraus_s5(channel, rho):
    return sum((kraus @ rho @ kraus.conj().T for kraus in channel.data))

def test_qsc_noobs_r1_kraus_add_and_subtract_compare_choi_linear_algebra_s5_1():
    rng = np.random.default_rng(42)
    a = Kraus([_random_complex_matrix_s5(rng, 2)])
    b = Kraus([_random_complex_matrix_s5(rng, 2)])
    added = a._add(b)
    np.testing.assert_allclose(Choi(added).data, Choi(a).data + Choi(b).data, rtol=1e-06, atol=1e-07)

# === Segment 6 ===
import numpy as np
import pytest
from qiskit.quantum_info import DensityMatrix
from qiskit.quantum_info.operators.channel.kraus import Kraus
from qiskit.exceptions import QiskitError

def _generic_unitary(dimension, seed):
    """Construct a deterministic, entry-wise complex unitary."""
    rng = np.random.default_rng(seed)
    matrix = rng.normal(size=(dimension, dimension)) + 1j * rng.normal(size=(dimension, dimension))
    q, r = np.linalg.qr(matrix)
    phases = np.diag(r) / np.abs(np.diag(r))
    return q * phases

def _mixed_state(dimension, seed):
    """Construct a normalized, non-diagonal complex density matrix."""
    rng = np.random.default_rng(seed)
    matrix = rng.normal(size=(dimension, dimension)) + 1j * rng.normal(size=(dimension, dimension))
    gram = matrix @ matrix.conj().T
    return gram / np.trace(gram)

def _apply_kraus_channel(channel, state):
    """Evaluate a Kraus channel directly from its left/right operator pairs."""
    left, right = channel.data
    if right is None:
        return sum((operator @ state @ operator.conj().T for operator in left))
    return sum((left_operator @ state @ right_operator.conj().T for left_operator, right_operator in zip(left, right)))

def test_qsc_noobs_r2_init_tuple_left_dimension_mismatch_s6_1():
    """Tuple-form left operators must all have identical dimensions."""
    left = [np.eye(2, dtype=complex), np.eye(3, dtype=complex)]
    with pytest.raises(QiskitError, match='Kraus operators are different dimensions\\.'):
        Kraus((left, None))

def test_qsc_noobs_r2_compose_non_kraus_and_general_two_sided_channel_s6_2():
    """Composition handles converted inputs and both-sided non-CPTP Kraus data."""
    rng = np.random.default_rng(42)
    rho = _mixed_state(2, 11)
    left_a = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    right_a = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    left_b = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    right_b = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    channel_a = Kraus(([left_a], [right_a]))
    channel_b = Kraus(([left_b], [right_b]))
    composed = channel_a.compose(channel_b)
    after_a = _apply_kraus_channel(channel_a, rho)
    expected = _apply_kraus_channel(channel_b, after_a)
    actual = composed._evolve(DensityMatrix(rho)).data
    np.testing.assert_allclose(actual, expected, rtol=1e-06, atol=1e-07)
    front_composed = channel_a.compose(channel_b, front=True)
    after_b = _apply_kraus_channel(channel_b, rho)
    expected_front = _apply_kraus_channel(channel_a, after_b)
    actual_front = front_composed._evolve(DensityMatrix(rho)).data
    np.testing.assert_allclose(actual_front, expected_front, rtol=1e-06, atol=1e-07)
    unitary = _generic_unitary(2, 123)
    channel_unitary = Kraus(unitary)
    converted_composed = channel_a.compose(unitary)
    expected_converted = unitary @ after_a @ unitary.conj().T
    actual_converted = converted_composed._evolve(DensityMatrix(rho)).data
    np.testing.assert_allclose(actual_converted, expected_converted, rtol=1e-06, atol=1e-07)

# === Segment 7 ===
import numpy as np
import pytest
from qiskit.quantum_info import DensityMatrix
from qiskit.quantum_info.operators.channel.kraus import Kraus

def _generic_unitary_s7(dimension, seed):
    """Construct a deterministic, entry-wise complex unitary."""
    rng = np.random.default_rng(seed)
    matrix = rng.normal(size=(dimension, dimension)) + 1j * rng.normal(size=(dimension, dimension))
    q, r = np.linalg.qr(matrix)
    phases = np.diag(r) / np.abs(np.diag(r))
    return q * phases

def _mixed_state_s7(dimension, seed):
    """Construct a normalized, non-diagonal complex density matrix."""
    rng = np.random.default_rng(seed)
    matrix = rng.normal(size=(dimension, dimension)) + 1j * rng.normal(size=(dimension, dimension))
    gram = matrix @ matrix.conj().T
    return gram / np.trace(gram)

def _apply_kraus_channel_s7(channel, state):
    """Evaluate a Kraus channel directly from its stored operator data."""
    data = channel.data
    if isinstance(data, tuple) and len(data) == 2:
        left, right = data
    else:
        left, right = (data, None)
    if right is None:
        return sum((operator @ state @ operator.conj().T for operator in left))
    return sum((left_operator @ state @ right_operator.conj().T for left_operator, right_operator in zip(left, right)))

def test_qsc_noobs_r2_init_tuple_right_dimension_mismatch_s7_1():
    """Every right operator must have the same dimensions as the left operators."""
    left = [np.eye(2, dtype=complex)]
    right = [np.eye(3, dtype=complex)]
    with pytest.raises(ValueError):
        Kraus((left, right))
