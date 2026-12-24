# === Segment 0 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import Choi, DensityMatrix, Operator, SuperOp
from qiskit.quantum_info.operators.channel.kraus import Kraus, _is_matrix

def test_cptp_amplitude_damping_and_density_matrix_evolution_s0_1():
    gamma = 0.36
    k0 = np.diag([1, np.sqrt(1 - gamma)]).astype(complex)
    k1 = np.array([[0, np.sqrt(gamma)], [0, 0]], dtype=complex)
    channel = Kraus([k0, k1])
    assert channel.is_cptp()
    np.testing.assert_allclose(sum((k.conj().T @ k for k in channel.data)), np.eye(2), atol=1e-12)
    psi = np.array([np.sqrt(0.3), 1j * np.sqrt(0.7)])
    rho = np.outer(psi, psi.conj())
    expected = sum((k @ rho @ k.conj().T for k in (k0, k1)))
    evolved = channel._evolve(DensityMatrix(rho))
    np.testing.assert_allclose(evolved.data, expected, atol=1e-12)
    np.testing.assert_allclose(np.trace(evolved.data), 1, atol=1e-12)
    np.testing.assert_allclose(evolved.data, evolved.data.conj().T, atol=1e-12)
    assert np.linalg.eigvalsh(evolved.data).min() >= -1e-12
    assert not Kraus([0.8 * np.eye(2)]).is_cptp()

def test_generalized_kraus_pairs_and_superoperator_action_s0_2():
    left = np.array([[1, 1j], [0.2, -0.4j]], dtype=complex)
    right = np.array([[0.5, -0.3j], [1j, 0.7]], dtype=complex)
    channel = Kraus(([left], [right]))
    assert isinstance(channel.data, tuple)
    assert not channel.is_cptp()
    np.testing.assert_allclose(channel.data[0][0], left, atol=1e-12)
    np.testing.assert_allclose(channel.data[1][0], right, atol=1e-12)
    np.testing.assert_allclose(SuperOp(channel).data, np.kron(right.conj(), left), atol=1e-12)
    rho = np.array([[0.6, 0.2j], [-0.2j, 0.4]], dtype=complex)
    np.testing.assert_allclose(channel._evolve(DensityMatrix(rho)).data, left @ rho @ right.conj().T, atol=1e-12)
    collapsed = Kraus(([left], [left.copy()]))
    assert isinstance(collapsed.data, list)
    np.testing.assert_allclose(SuperOp(collapsed).data, np.kron(left.conj(), left), atol=1e-12)

def test_rectangular_complex_kraus_conjugate_transpose_and_adjoint_s0_3():
    left = np.array([[1, 1j], [0, 2], [0.5j, -1]], dtype=complex)
    right = np.array([[0.5, -1], [1j, 0], [2, 0.25j]], dtype=complex)
    channel = Kraus(([left], [right]), input_dims=(2,), output_dims=(3,))
    for transformed, expected_left, expected_right in ((channel.conjugate(), left.conj(), right.conj()), (channel.transpose(), left.T, right.T), (channel.adjoint(), left.conj().T, right.conj().T)):
        np.testing.assert_allclose(transformed.data[0][0], expected_left, atol=1e-12)
        np.testing.assert_allclose(transformed.data[1][0], expected_right, atol=1e-12)
        assert transformed.is_cptp() is False
    assert channel.input_dims() == (2,)
    assert channel.output_dims() == (3,)
    for transformed in (channel.transpose(), channel.adjoint()):
        assert transformed.input_dims() == (3,)
        assert transformed.output_dims() == (2,)
    assert channel.conjugate().input_dims() == (2,)
    assert channel.adjoint().adjoint().input_dims() == (2,)
    np.testing.assert_allclose(SuperOp(channel.adjoint().adjoint()).data, SuperOp(channel).data, atol=1e-12)
    np.testing.assert_allclose(SuperOp(channel.transpose().conjugate()).data, SuperOp(channel.adjoint()).data, atol=1e-12)
    np.testing.assert_allclose(channel.data[0][0], left, atol=1e-12)

def test_rectangular_isometry_is_trace_preserving_s0_4():
    isometry = np.array([[1, 0], [0, 1j], [0, 0]], dtype=complex)
    channel = Kraus(isometry, input_dims=(2,), output_dims=(3,))
    assert channel.is_cptp()
    np.testing.assert_allclose(isometry.conj().T @ isometry, np.eye(2), atol=1e-12)
    rho = np.array([[0.4, 0.1j], [-0.1j, 0.6]])
    output = channel._evolve(DensityMatrix(rho)).data
    np.testing.assert_allclose(output, isometry @ rho @ isometry.conj().T, atol=1e-12)
    np.testing.assert_allclose(np.trace(output), 1, atol=1e-12)

def test_conversion_from_operator_circuit_and_choi_s0_5():
    unitary = np.array([[0, 1j], [1, 0]], dtype=complex)
    reference = Kraus(unitary)
    for converted in (Kraus(Operator(unitary)), Kraus(Choi(reference))):
        np.testing.assert_allclose(SuperOp(converted).data, SuperOp(reference).data, atol=1e-12)
        assert converted.is_cptp()
    circuit = QuantumCircuit(1)
    circuit.h(0)
    circuit.s(0)
    from_circuit = Kraus(circuit)
    from_instruction = Kraus(circuit.to_instruction())
    expected = SuperOp(circuit).data
    for converted in (from_circuit, from_instruction):
        np.testing.assert_allclose(SuperOp(converted).data, expected, atol=1e-12)
        assert converted.is_cptp()

def test_compose_front_order_generalized_pairs_and_dimension_errors_s0_6():
    x = np.array([[0, 1], [1, 0]], dtype=complex)
    diagonal = np.diag([1, 1j])
    a = Kraus(([x], [diagonal]))
    b = Kraus(([diagonal], [x]))
    default = a.compose(b)
    front = a.compose(b, front=True)
    np.testing.assert_allclose(default.data[0][0], diagonal @ x, atol=1e-12)
    np.testing.assert_allclose(default.data[1][0], x @ diagonal, atol=1e-12)
    np.testing.assert_allclose(front.data[0][0], x @ diagonal, atol=1e-12)
    np.testing.assert_allclose(front.data[1][0], diagonal @ x, atol=1e-12)
    np.testing.assert_allclose(SuperOp(default).data, SuperOp(b).data @ SuperOp(a).data, atol=1e-12)
    np.testing.assert_allclose(SuperOp(front).data, SuperOp(a).data @ SuperOp(b).data, atol=1e-12)
    left_only = Kraus(x)
    mixed = left_only.compose(b)
    np.testing.assert_allclose(mixed.data[0][0], diagonal @ x, atol=1e-12)
    np.testing.assert_allclose(mixed.data[1][0], x @ x, atol=1e-12)
    assert Kraus(x).compose(Operator(diagonal)).is_cptp()
    with pytest.raises(QiskitError):
        Kraus(np.eye(2)).compose(Kraus(np.eye(3)))

def test_tensor_expand_and_local_composition_s0_7():
    x = np.array([[0, 1], [1, 0]], dtype=complex)
    z = np.diag([1, -1])
    a = Kraus(([x], [z]))
    b = Kraus(np.diag([1, 1j]))
    tensor = a.tensor(b)
    expand = a.expand(b)
    np.testing.assert_allclose(tensor.data[0][0], np.kron(x, b.data[0]), atol=1e-12)
    np.testing.assert_allclose(tensor.data[1][0], np.kron(z, b.data[0]), atol=1e-12)
    np.testing.assert_allclose(SuperOp(tensor).data, SuperOp(a.tensor(Kraus(b))).data, atol=1e-12)
    np.testing.assert_allclose(expand.data[0][0], np.kron(b.data[0], x), atol=1e-12)
    np.testing.assert_allclose(expand.data[1][0], np.kron(b.data[0], z), atol=1e-12)
    assert tensor.input_dims() == (2, 2)
    assert tensor.output_dims() == (2, 2)
    two_qubit_identity = Kraus(np.eye(4))
    for qargs, expected_matrix in (([0], np.kron(np.eye(2), x)), ([1], np.kron(x, np.eye(2)))):
        local = two_qubit_identity.compose(Kraus(x), qargs=qargs)
        np.testing.assert_allclose(SuperOp(local).data, SuperOp(Kraus(expected_matrix)).data, atol=1e-12)

def test_add_subtract_and_scalar_multiplication_match_choi_algebra_s0_8():
    rng = np.random.default_rng(42)
    raw = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    a = Kraus(raw / np.linalg.norm(raw))
    b = Kraus(np.array([[0, 1], [1j, 0]], dtype=complex))
    for actual, expected in ((a + b, Choi(a).data + Choi(b).data), (a - b, Choi(a).data - Choi(b).data), (a + Operator(np.eye(2)), Choi(a).data + Choi(Operator(np.eye(2))).data), (a * 2.25, 2.25 * Choi(a).data), (a * 0, np.zeros((4, 4), dtype=complex)), (a * -0.5, -0.5 * Choi(a).data), (a * (1 + 2j), (1 + 2j) * Choi(a).data)):
        np.testing.assert_allclose(Choi(actual).data, expected, atol=1e-11)
    np.testing.assert_allclose((a * 2.25).data[0], 1.5 * a.data[0], atol=1e-12)
    with pytest.raises(QiskitError, match='not a number'):
        a._multiply('two')

# === Segment 1 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import Choi, Operator, SuperOp
from qiskit.quantum_info.operators.channel.kraus import Kraus

def test_kraus_generalized_pair_has_expected_complex_linear_action_s1_1():
    a = np.array([[1, 1j], [0, 2]], dtype=complex)
    b = np.array([[0, 1], [1j, 1]], dtype=complex)
    channel = Kraus(([a], [b]))
    expected_superop = np.kron(b.conj(), a)
    np.testing.assert_allclose(SuperOp(channel).data, expected_superop, atol=1e-12)
    assert not channel.is_cptp()
    np.testing.assert_allclose(SuperOp(channel.adjoint()).data, expected_superop.conj().T, atol=1e-12)

def test_kraus_constructor_converts_circuit_instruction_and_channel_s1_2():
    circuit = QuantumCircuit(1)
    circuit.h(0)
    circuit.s(0)
    expected = SuperOp(Operator(circuit)).data
    for source in (circuit, circuit.to_instruction(), Choi(Operator(circuit))):
        channel = Kraus(source)
        np.testing.assert_allclose(SuperOp(channel).data, expected, atol=1e-12)
        assert channel.is_cptp()

def test_kraus_constructor_rejects_invalid_data_and_dimensions_s1_3():
    for data in ([], (), 'not a channel', np.zeros((2, 2, 2))):
        with pytest.raises(QiskitError):
            Kraus(data)
    with pytest.raises(QiskitError):
        Kraus(np.eye(2), input_dims=(3,))

def test_kraus_compose_converts_other_channel_and_respects_order_s1_4():
    p = 0.3
    damping = Kraus([np.diag([1, np.sqrt(1 - p)]), np.array([[0, np.sqrt(p)], [0, 0]])])
    phase = Operator(np.diag([1, 1j]))
    damping_superop = SuperOp(damping).data
    phase_superop = SuperOp(phase).data
    np.testing.assert_allclose(SuperOp(damping.compose(phase)).data, phase_superop @ damping_superop, atol=1e-12)
    np.testing.assert_allclose(SuperOp(damping.compose(phase, front=True)).data, damping_superop @ phase_superop, atol=1e-12)
    rho = np.array([[0.6, 0.2 - 0.1j], [0.2 + 0.1j, 0.4]])
    for result, expected in ((damping.compose(phase), phase_superop @ damping_superop), (damping.compose(phase, front=True), damping_superop @ phase_superop)):
        actual = SuperOp(result).data @ rho.reshape(4, order='F')
        np.testing.assert_allclose(actual, expected @ rho.reshape(4, order='F'), atol=1e-12)

# === Segment 2 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import Choi, Operator, SuperOp
from qiskit.quantum_info.operators.channel.kraus import Kraus

def test_kraus_generalized_pair_has_expected_complex_linear_action_s2_1():
    a = np.array([[1, 1j], [0, 2]], dtype=complex)
    b = np.array([[0, 1], [1j, 1]], dtype=complex)
    channel = Kraus(([a], [b]))
    expected_superop = np.kron(b.conj(), a)
    np.testing.assert_allclose(SuperOp(channel).data, expected_superop, atol=1e-12)
    assert not channel.is_cptp()
    np.testing.assert_allclose(SuperOp(channel.adjoint()).data, expected_superop.conj().T, atol=1e-12)

def test_kraus_constructor_converts_circuit_instruction_and_channel_s2_2():
    circuit = QuantumCircuit(1)
    circuit.h(0)
    circuit.s(0)
    expected = SuperOp(Operator(circuit)).data
    for source in (circuit, circuit.to_instruction(), Choi(Operator(circuit))):
        channel = Kraus(source)
        np.testing.assert_allclose(SuperOp(channel).data, expected, atol=1e-12)
        assert channel.is_cptp()

def test_kraus_constructor_rejects_invalid_data_and_dimensions_s2_3():
    for data in ([], (), 'not a channel', np.zeros((2, 2, 2))):
        with pytest.raises(QiskitError):
            Kraus(data)
    with pytest.raises(QiskitError):
        Kraus(np.eye(2), input_dims=(3,))

def test_kraus_compose_converts_other_channel_and_respects_order_s2_4():
    p = 0.3
    damping = Kraus([np.diag([1, np.sqrt(1 - p)]), np.array([[0, np.sqrt(p)], [0, 0]])])
    phase = Operator(np.diag([1, 1j]))
    damping_superop = SuperOp(damping).data
    phase_superop = SuperOp(phase).data
    np.testing.assert_allclose(SuperOp(damping.compose(phase)).data, phase_superop @ damping_superop, atol=1e-12)
    np.testing.assert_allclose(SuperOp(damping.compose(phase, front=True)).data, damping_superop @ phase_superop, atol=1e-12)
    rho = np.array([[0.6, 0.2 - 0.1j], [0.2 + 0.1j, 0.4]])
    vectorized_rho = rho.reshape(4, order='F')
    for result, expected in ((damping.compose(phase), phase_superop @ damping_superop), (damping.compose(phase, front=True), damping_superop @ phase_superop)):
        np.testing.assert_allclose(SuperOp(result).data @ vectorized_rho, expected @ vectorized_rho, atol=1e-12)

def test_kraus_tensor_and_expand_convert_other_operator_with_correct_order_s2_5():
    p = 0.25
    damping_matrices = [np.diag([1, np.sqrt(1 - p)]), np.array([[0, np.sqrt(p)], [0, 0]])]
    damping = Kraus(damping_matrices)
    phase = Operator(np.diag([1, 1j]))
    expected_tensor = sum((np.kron(matrix.conj(), matrix) for matrix in (np.kron(a, phase.data) for a in damping_matrices)))
    expected_expand = sum((np.kron(matrix.conj(), matrix) for matrix in (np.kron(phase.data, a) for a in damping_matrices)))
    np.testing.assert_allclose(SuperOp(damping.tensor(phase)).data, expected_tensor, atol=1e-12)
    np.testing.assert_allclose(SuperOp(damping.expand(phase)).data, expected_expand, atol=1e-12)
    assert damping.tensor(phase).is_cptp()
    assert damping.expand(phase).is_cptp()

# === Segment 3 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import Operator, SuperOp
from qiskit.quantum_info.operators.channel.kraus import Kraus

def test_kraus_constructor_accepts_rectangular_generalized_pair_s3_1():
    left = [np.array([[1, 1j, 0], [0, 0, 2]], dtype=complex), np.array([[0, 0, 1], [1j, 0, 0]], dtype=complex)]
    right = [np.array([[1j, 0, 0], [0, 1, 0]], dtype=complex), np.array([[0, 1, 0], [0, 0, -1j]], dtype=complex)]
    channel = Kraus((left, right), input_dims=(3,), output_dims=(2,))
    expected = sum((np.kron(b.conj(), a) for a, b in zip(left, right)))
    assert channel.input_dims() == (3,)
    assert channel.output_dims() == (2,)
    np.testing.assert_allclose(SuperOp(channel).data, expected, atol=1e-12)
    rho = np.array([[0.5, 0.1j, 0], [-0.1j, 0.3, 0.1], [0, 0.1, 0.2]], dtype=complex)
    actual = SuperOp(channel).data @ rho.reshape(-1, order='F')
    expected_output = sum((a @ rho @ b.conj().T for a, b in zip(left, right)))
    np.testing.assert_allclose(actual.reshape((2, 2), order='F'), expected_output, atol=1e-12)

def test_kraus_constructor_converts_circuit_and_operator_consistently_s3_2():
    circuit = QuantumCircuit(1)
    circuit.h(0)
    circuit.s(0)
    from_circuit = Kraus(circuit)
    from_operator = Kraus(Operator(circuit))
    unitary = Operator(circuit).data
    expected = np.kron(unitary.conj(), unitary)
    np.testing.assert_allclose(SuperOp(from_circuit).data, expected, atol=1e-12)
    np.testing.assert_allclose(SuperOp(from_operator).data, expected, atol=1e-12)
    assert from_circuit.is_cptp()
    assert from_operator.is_cptp()

def test_kraus_constructor_rejects_empty_list_s3_3():
    with pytest.raises(QiskitError):
        Kraus([])

def test_kraus_constructor_rejects_ragged_kraus_matrices_s3_4():
    with pytest.raises((QiskitError, ValueError, TypeError)):
        Kraus([np.eye(2), np.eye(3)])

@pytest.mark.parametrize('front', [False, True])
def test_kraus_compose_on_subsystem_respects_order_and_qargs_s3_5(front):
    phases = np.diag([1, 1j, -1, np.exp(0.37j)])
    local = np.array([[0, 1], [1, 0]], dtype=complex)
    embedded_local = np.kron(np.eye(2), local)
    result = Kraus(phases).compose(Kraus(local), qargs=[0], front=front)
    expected_matrix = phases @ embedded_local if front else embedded_local @ phases
    assert result.input_dims() == (2, 2)
    assert result.output_dims() == (2, 2)
    np.testing.assert_allclose(SuperOp(result).data, np.kron(expected_matrix.conj(), expected_matrix), atol=1e-12)
    assert result.is_cptp()

# === Segment 4 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import Choi, DensityMatrix, Operator
from qiskit.quantum_info.operators.channel.kraus import Kraus, _is_matrix

def _unitary(seed, dim=2):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    q, r = np.linalg.qr(z)
    phase = np.diag(r) / np.abs(np.diag(r))
    return q * phase

def _complex_density(seed=42, dim=2):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    rho = a @ a.conj().T
    return rho / np.trace(rho)

def _cptp_kraus():
    u = _unitary(42)
    v = _unitary(43)
    return [np.sqrt(0.63) * u, np.sqrt(0.37) * v]

def test_qsc_r1_is_matrix_accepts_only_two_dimensional_data_s4_1():
    np.testing.assert_equal(_is_matrix([[1, 0], [0, 1]]), True)
    np.testing.assert_equal(_is_matrix(np.eye(3, dtype=complex)), True)
    np.testing.assert_equal(_is_matrix(np.ones((2, 2, 1))), False)
    np.testing.assert_equal(_is_matrix(np.array(1.0)), False)
    np.testing.assert_equal(_is_matrix([1, 2, 3]), False)

def test_qsc_r1_evolve_matches_explicit_kraus_action_on_complex_density_matrix_s4_2():
    kraus = _cptp_kraus()
    channel = Kraus(kraus)
    rho = _complex_density(44)
    expected = sum((k @ rho @ k.conj().T for k in kraus))
    result = channel._evolve(DensityMatrix(rho))
    np.testing.assert_allclose(result.data, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.trace(result.data), 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(result.data, result.data.conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_r1_conjugate_and_adjoint_round_trips_recover_original_channel_s4_3():
    channel = Kraus([np.array([[0.2 + 0.7j, 0.4 - 0.1j], [-0.3 + 0.5j, 0.6 + 0.2j]]), np.array([[0.1 - 0.4j, -0.6 + 0.3j], [0.2 + 0.8j, -0.5 + 0.1j]])])
    np.testing.assert_allclose(Choi(channel.conjugate().conjugate()).data, Choi(channel).data, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(Choi(channel.adjoint().adjoint()).data, Choi(channel).data, rtol=1e-06, atol=1e-07)

def test_qsc_r1_add_subtract_and_scalar_multiplication_match_choi_linear_algebra_s4_4():
    a = Kraus([np.array([[0.2 + 0.4j, 0.1 - 0.3j], [0.5 + 0.2j, -0.4 + 0.6j]]), np.array([[0.3 - 0.1j, -0.2 + 0.5j], [0.7 + 0.2j, 0.1 + 0.3j]])])
    b = Kraus([np.array([[0.4 - 0.2j, 0.6 + 0.1j], [-0.1 + 0.5j, 0.2 - 0.7j]]), np.array([[-0.3 + 0.2j, 0.5 - 0.4j], [0.8 + 0.1j, -0.2 + 0.6j]])])
    choi_a = Choi(a).data
    choi_b = Choi(b).data
    np.testing.assert_allclose(Choi(a + b).data, choi_a + choi_b, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(Choi(a - b).data, choi_a - choi_b, rtol=1e-06, atol=1e-07)
    for scalar in (0.37, -0.41, 0.23 + 0.19j):
        np.testing.assert_allclose(Choi(a._multiply(scalar)).data, scalar * choi_a, rtol=1e-06, atol=1e-07)
    with pytest.raises(QiskitError, match='other is not a number'):
        a._multiply('two')

def test_qsc_r1_custom_dimensions_are_preserved_for_rectangular_kraus_maps_s4_5():
    matrix = np.array([[0.2 + 0.4j, -0.3 + 0.1j, 0.5 - 0.2j], [0.7 - 0.6j, 0.1 + 0.3j, -0.4 + 0.8j]])
    channel = Kraus(matrix, input_dims=(3,), output_dims=(2,))
    assert channel.input_dims() == (3,)
    assert channel.output_dims() == (2,)
    np.testing.assert_allclose(channel.data[0], matrix, rtol=1e-06, atol=1e-07)

# === Segment 5 ===
import numpy as np
import pytest
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import Choi
from qiskit.quantum_info.operators.channel.kraus import Kraus, _is_matrix

def _unitary_s5(seed, dim=2):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    q, r = np.linalg.qr(z)
    phase = np.diag(r) / np.abs(np.diag(r))
    return q * phase

def _cptp_kraus_s5():
    u = _unitary_s5(42)
    v = _unitary_s5(43)
    return [np.sqrt(0.63) * u, np.sqrt(0.37) * v]

def _choi_from_kraus(matrices):
    return Choi(Kraus(matrices)).data

def test_qsc_r1_constructor_matrix_and_data_preserve_complex_entries_s5_1():
    matrix = np.array([[0.31 + 0.27j, -0.42 + 0.11j], [0.73 - 0.19j, 0.08 + 0.55j]], dtype=complex)
    channel = Kraus(matrix)
    assert len(channel.data) == 1
    np.testing.assert_allclose(Choi(channel).data, _choi_from_kraus([matrix]), rtol=1e-06, atol=1e-07)

def test_qsc_r1_is_cptp_and_non_cptp_are_distinguished_s5_2():
    kraus = _cptp_kraus_s5()
    channel = Kraus(kraus)
    assert channel.is_cptp()
    assert channel.is_cptp(atol=1e-10, rtol=1e-10)
    non_tp = Kraus([0.5 * np.eye(2, dtype=complex)])
    assert not non_tp.is_cptp()
    assert not Kraus([0.5 * np.eye(2), 0.5 * np.eye(2)]).is_cptp()

def test_qsc_r1_conjugate_transpose_and_adjoint_have_phase_sensitive_choi_oracles_s5_3():
    matrices = [np.array([[0.31 + 0.27j, -0.42 + 0.11j], [0.73 - 0.19j, 0.08 + 0.55j]]), np.array([[-0.17 + 0.44j, 0.29 - 0.63j], [0.51 + 0.08j, -0.36 + 0.22j]])]
    channel = Kraus(matrices)
    conjugated = channel.conjugate()
    transposed = channel.transpose()
    adjointed = channel.adjoint()
    np.testing.assert_allclose(Choi(conjugated).data, _choi_from_kraus([np.conj(k) for k in matrices]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(Choi(transposed).data, _choi_from_kraus([k.T for k in matrices]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(Choi(adjointed).data, _choi_from_kraus([k.conj().T for k in matrices]), rtol=1e-06, atol=1e-07)
    assert not np.allclose(Choi(channel).data, Choi(conjugated).data)
    assert not np.allclose(Choi(channel).data, Choi(transposed).data)
    assert not np.allclose(Choi(channel).data, Choi(adjointed).data)

def test_qsc_r1_compose_front_and_default_match_explicit_matrix_products_s5_4():
    a_matrices = [np.array([[0.2 + 0.1j, 0.7 - 0.3j], [-0.4 + 0.6j, 0.1 + 0.5j]]), np.array([[0.3 - 0.2j, -0.1 + 0.8j], [0.5 + 0.4j, -0.6 + 0.2j]])]
    b_matrices = [np.array([[0.4 - 0.5j, 0.2 + 0.1j], [0.6 + 0.3j, -0.2 + 0.7j]]), np.array([[-0.1 + 0.4j, 0.5 - 0.2j], [0.3 + 0.6j, 0.8 - 0.1j]])]
    a = Kraus(a_matrices)
    b = Kraus(b_matrices)
    default_result = a.compose(b)
    default_expected = [kb @ ka for kb in b_matrices for ka in a_matrices]
    front_result = a.compose(b, front=True)
    front_expected = [ka @ kb for ka in a_matrices for kb in b_matrices]
    np.testing.assert_allclose(Choi(default_result).data, _choi_from_kraus(default_expected), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(Choi(front_result).data, _choi_from_kraus(front_expected), rtol=1e-06, atol=1e-07)
    with pytest.raises(QiskitError, match="dimensions don't match"):
        Kraus(np.eye(2)).compose(Kraus(np.eye(3)))

def test_qsc_r1_tensor_and_expand_match_explicit_kron_products_s5_5():
    a0 = np.array([[0.7 + 0.1j, 0.2 - 0.4j], [-0.3 + 0.6j, 0.5 + 0.2j]])
    a1 = np.array([[0.1 - 0.5j, -0.6 + 0.2j], [0.4 + 0.3j, -0.2 + 0.7j]])
    b0 = np.array([[0.3 + 0.2j, -0.1 + 0.4j], [0.5 - 0.6j, 0.8 + 0.1j]])
    left = Kraus([a0, a1])
    right = Kraus(b0)
    tensor_result = left.tensor(right)
    tensor_expected = [np.kron(a, b0) for a in (a0, a1)]
    expand_result = left.expand(right)
    expand_expected = [np.kron(b0, a) for a in (a0, a1)]
    np.testing.assert_allclose(Choi(tensor_result).data, _choi_from_kraus(tensor_expected), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(Choi(expand_result).data, _choi_from_kraus(expand_expected), rtol=1e-06, atol=1e-07)
    assert tensor_result.input_dims() == (2, 2)
    assert expand_result.input_dims() == (2, 2)

# === Segment 6 ===
import numpy as np
import pytest
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import Choi, Operator
from qiskit.quantum_info.operators.channel.kraus import Kraus

def test_qsc_r2_constructor_rejects_mismatched_left_and_right_kraus_shapes_s6_1():
    a = np.array([[1, 0.2j], [0.3, 0.7]], dtype=complex)
    wrong_shape = np.array([[1, 0], [0, 1], [0.2j, 0]], dtype=complex)
    with pytest.raises(QiskitError, match='Kraus operators are different dimensions'):
        Kraus(([a, wrong_shape], None))
    with pytest.raises(QiskitError, match='Kraus operators are different dimensions'):
        Kraus(([a, a], [wrong_shape]))

def test_qsc_r2_compose_cp_with_non_cp_right_kraus_pairing_s6_2():
    left = [np.array([[0.7 + 0.2j, 0.3 - 0.1j], [-0.2j, 0.4]], dtype=complex), np.array([[0.1, -0.3j], [0.2 + 0.1j, -0.2]], dtype=complex)]
    right = [np.array([[0.4 - 0.1j, -0.2], [0.3j, 0.6]], dtype=complex), np.array([[-0.1j, 0.2 + 0.2j], [0.1, 0.3j]], dtype=complex)]
    gamma = 0.37
    cp_ops = [np.diag([1.0, np.sqrt(1 - gamma)]).astype(complex), np.array([[0, np.sqrt(gamma)], [0, 0]], dtype=complex)]
    non_cp = Kraus((left, right))
    cp = Kraus(cp_ops)
    assert not non_cp.is_cptp()
    assert cp.is_cptp()
    for result in (non_cp.compose(cp), cp.compose(non_cp, front=True)):
        expected_choi = sum((np.outer((b @ l).reshape(-1, order='F'), (b @ r).reshape(-1, order='F').conj()) for b in cp_ops for l, r in zip(left, right)))
        np.testing.assert_allclose(Choi(result).data, expected_choi, rtol=1e-06, atol=1e-07)
        assert not result.is_cptp()
        psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)])
        rho = np.outer(psi, psi.conj())
        expected_action = sum((b @ l @ rho @ (b @ r).conj().T for b in cp_ops for l, r in zip(left, right)))
        actual_action = sum((l @ rho @ r.conj().T for l, r in zip(*result._data)))
        np.testing.assert_allclose(actual_action, expected_action, rtol=1e-06, atol=1e-07)

# === Segment 7 ===
import numpy as np
from qiskit.quantum_info import Choi, Operator
from qiskit.quantum_info.operators.channel.kraus import Kraus

def test_qsc_r2_subtract_operator_converts_non_channel_operand_s7_1():
    gamma = 0.29
    channel = Kraus([np.diag([1.0, np.sqrt(1 - gamma)]), np.array([[0, np.sqrt(gamma)], [0, 0]])])
    z = np.array([[0.4 + 0.3j, -0.7 + 0.2j], [0.1 - 0.6j, 0.5 + 0.8j]])
    q, r = np.linalg.qr(z)
    unitary = q * (np.diag(r) / np.abs(np.diag(r)))
    operator = Operator(unitary)
    difference = channel - operator
    vec_u = unitary.reshape(-1, order='F')
    expected = Choi(channel).data - np.outer(vec_u, vec_u.conj())
    np.testing.assert_allclose(Choi(difference).data, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(Choi(difference).data, Choi(channel - Kraus(operator)).data, rtol=1e-06, atol=1e-07)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)])
    rho = np.outer(psi, psi.conj())
    expected_action = sum((k @ rho @ k.conj().T for k in channel.data)) - unitary @ rho @ unitary.conj().T
    choi_tensor = Choi(difference).data.reshape(2, 2, 2, 2)
    actual_action = np.einsum('aibj,ab->ij', choi_tensor, rho)
    np.testing.assert_allclose(actual_action, expected_action, rtol=1e-06, atol=1e-07)
