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
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import DensityMatrix
from qiskit.quantum_info.operators.channel.kraus import Kraus, _is_matrix

def test_qsc_r1_matrix_detection_and_constructor_forms_s4_1():
    matrix = np.array([[1.0 + 0.2j, 2.0 - 0.3j], [-0.4j, 0.7 + 1.1j]], dtype=complex)
    assert _is_matrix(matrix)
    assert _is_matrix([[1, 0], [0, 1]])
    assert not _is_matrix([1, 0])
    assert not _is_matrix(np.zeros((2, 2, 2)))
    from_matrix = Kraus(matrix)
    np.testing.assert_allclose(from_matrix.data[0], matrix, rtol=1e-07, atol=1e-08)
    second = np.array([[0.3 - 0.5j, -0.2 + 0.1j], [0.8j, 1.2 - 0.4j]], dtype=complex)
    from_list = Kraus([matrix, second])
    assert len(from_list.data) == 2
    np.testing.assert_allclose(from_list.data[0], matrix, rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(from_list.data[1], second, rtol=1e-07, atol=1e-08)
    from_pair = Kraus(([matrix], [second]))
    assert isinstance(from_pair.data, tuple)
    np.testing.assert_allclose(from_pair.data[0][0], matrix, rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(from_pair.data[1][0], second, rtol=1e-07, atol=1e-08)

def test_qsc_r1_cptp_and_complex_state_evolution_oracle_s4_2():
    gamma = 0.27
    k0 = np.array([[1, 0], [0, np.sqrt(1 - gamma)]], dtype=complex)
    k1 = np.array([[0, np.sqrt(gamma)], [0, 0]], dtype=complex)
    channel = Kraus([k0, k1])
    assert channel.is_cptp()
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    rho = np.outer(psi, psi.conj())
    evolved = channel._evolve(DensityMatrix(rho)).data
    expected = sum((k @ rho @ k.conj().T for k in (k0, k1)))
    np.testing.assert_allclose(evolved, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.trace(evolved), 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(evolved, evolved.conj().T, rtol=1e-06, atol=1e-07)
    non_tp = Kraus(0.5 * np.eye(2))
    assert not non_tp.is_cptp()
    assert not Kraus(([np.eye(2)], [0.5 * np.eye(2)])).is_cptp()

def test_qsc_r1_conjugate_transpose_adjoint_and_double_adjoint_s4_3():
    k = np.array([[0.3 + 0.7j, -0.2 + 0.5j], [1.1 - 0.4j, 0.6 + 0.2j]], dtype=complex)
    channel = Kraus(k)
    np.testing.assert_allclose(channel.conjugate().data[0], k.conj())
    np.testing.assert_allclose(channel.transpose().data[0], k.T)
    np.testing.assert_allclose(channel.adjoint().data[0], k.conj().T)
    assert not np.allclose(channel.conjugate().data[0], k)
    assert not np.allclose(channel.transpose().data[0], k)
    assert not np.allclose(channel.adjoint().data[0], k)
    twice = channel.adjoint().adjoint()
    np.testing.assert_allclose(twice.data[0], k)
    np.testing.assert_allclose(channel.conjugate().transpose().data[0], k.conj().T)

def test_qsc_r1_tensor_expand_and_channel_action_s4_4():
    a = np.array([[1, 0], [0, np.exp(0.37j)]], dtype=complex)
    b = np.array([[np.cos(0.29), -1j * np.sin(0.29)], [-1j * np.sin(0.29), np.cos(0.29)]], dtype=complex)
    ca, cb = (Kraus(a), Kraus(b))
    tensor = ca.tensor(cb)
    expanded = ca.expand(cb)
    np.testing.assert_allclose(tensor.data[0], np.kron(a, b), rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(expanded.data[0], np.kron(b, a), rtol=1e-07, atol=1e-08)
    psi = np.array([1, 0, 0, 1j], dtype=complex) / np.sqrt(2)
    rho = np.outer(psi, psi.conj())
    expected = np.kron(a, b) @ rho @ np.kron(a, b).conj().T
    np.testing.assert_allclose(tensor._evolve(DensityMatrix(rho)).data, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_add_subtract_and_scalar_multiply_channel_actions_s4_5():
    a = np.array([[0.7 + 0.2j, 0.1j], [0.3 - 0.4j, 0.9]], dtype=complex)
    b = np.array([[0.2 - 0.1j, 0.5], [-0.6j, 0.4 + 0.3j]], dtype=complex)
    ca, cb = (Kraus(a), Kraus(b))
    rho = np.array([[0.61, 0.13 + 0.17j], [0.13 - 0.17j, 0.39]], dtype=complex)
    plus = ca + cb
    minus = ca - cb
    plus_expected = a @ rho @ a.conj().T + b @ rho @ b.conj().T
    minus_expected = a @ rho @ a.conj().T - b @ rho @ b.conj().T
    np.testing.assert_allclose(plus._evolve(DensityMatrix(rho)).data, plus_expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(minus._evolve(DensityMatrix(rho)).data, minus_expected, rtol=1e-06, atol=1e-07)
    positive = ca._multiply(2.25)
    np.testing.assert_allclose(positive._evolve(DensityMatrix(rho)).data, 2.25 * (a @ rho @ a.conj().T), rtol=1e-06, atol=1e-07)
    negative = ca._multiply(-1)
    np.testing.assert_allclose(negative._evolve(DensityMatrix(rho)).data, -(a @ rho @ a.conj().T), rtol=1e-06, atol=1e-07)
    complex_scaled = ca._multiply(0.4 + 0.7j)
    np.testing.assert_allclose(complex_scaled._evolve(DensityMatrix(rho)).data, (0.4 + 0.7j) * (a @ rho @ a.conj().T), rtol=1e-06, atol=1e-07)
    with pytest.raises(QiskitError, match='other is not a number'):
        ca._multiply('two')

# === Segment 5 ===
import numpy as np
import pytest
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import Choi, DensityMatrix
from qiskit.quantum_info.operators.channel.kraus import Kraus, _is_matrix

def test_qsc_r1_conjugate_transpose_adjoint_and_double_adjoint_s5_1():
    k = np.array([[0.3 + 0.7j, -0.2 + 0.5j], [1.1 - 0.4j, 0.6 + 0.2j]], dtype=complex)
    channel = Kraus(k)
    np.testing.assert_allclose(Choi(channel.conjugate()).data, Choi(Kraus(k.conj())).data)
    np.testing.assert_allclose(Choi(channel.transpose()).data, Choi(Kraus(k.T)).data)
    np.testing.assert_allclose(Choi(channel.adjoint()).data, Choi(Kraus(k.conj().T)).data)
    assert not np.allclose(Choi(channel.conjugate()).data, Choi(channel).data)
    assert not np.allclose(Choi(channel.transpose()).data, Choi(channel).data)
    assert not np.allclose(Choi(channel.adjoint()).data, Choi(channel).data)
    twice = channel.adjoint().adjoint()
    np.testing.assert_allclose(Choi(twice).data, Choi(channel).data)
    np.testing.assert_allclose(Choi(channel.conjugate().transpose()).data, Choi(Kraus(k.conj().T)).data)

def test_qsc_r1_tensor_expand_and_channel_action_s5_2():
    a = np.array([[1, 0], [0, np.exp(0.37j)]], dtype=complex)
    b = np.array([[np.cos(0.29), -1j * np.sin(0.29)], [-1j * np.sin(0.29), np.cos(0.29)]], dtype=complex)
    ca, cb = (Kraus(a), Kraus(b))
    tensor = ca.tensor(cb)
    expanded = ca.expand(cb)
    np.testing.assert_allclose(Choi(tensor).data, Choi(Kraus(np.kron(a, b))).data, rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(Choi(expanded).data, Choi(Kraus(np.kron(b, a))).data, rtol=1e-07, atol=1e-08)
    psi = np.array([1, 0, 0, 1j], dtype=complex) / np.sqrt(2)
    rho = np.outer(psi, psi.conj())
    expected = np.kron(a, b) @ rho @ np.kron(a, b).conj().T
    np.testing.assert_allclose(tensor._evolve(DensityMatrix(rho)).data, expected, rtol=1e-06, atol=1e-07)

# === Segment 6 ===
import numpy as np
import pytest
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import Choi, Operator, SuperOp
from qiskit.quantum_info.operators.channel.kraus import Kraus

def test_qsc_r2_rejects_mismatched_left_and_right_kraus_dimensions_s6_1(monkeypatch):
    monkeypatch.setattr('qiskit.quantum_info.operators.channel.kraus._is_matrix', lambda data: False)
    identity = np.eye(2, dtype=complex)
    wrong_shape = np.ones((2, 3), dtype=complex)
    with pytest.raises(QiskitError, match='Kraus operators are different dimensions'):
        Kraus(([identity, wrong_shape], None))
    with pytest.raises(QiskitError, match='Kraus operators are different dimensions'):
        Kraus(([identity], [wrong_shape]))

def test_qsc_r2_compose_cp_with_non_cp_uses_right_kraus_products_s6_2():
    rng = np.random.default_rng(42)
    matrices = [(rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))) / 3 for _ in range(4)]
    left, right = (matrices[:2], matrices[2:])
    non_cp = Kraus((left, right))
    phase = np.exp(0.37j)
    unitary = np.array([[0, phase], [1, 0]], dtype=complex)
    cp_ops = [np.sqrt(0.37) * np.eye(2), np.sqrt(0.63) * unitary]
    cp = Kraus(cp_ops)
    for front in (False, True):
        composed = non_cp.compose(cp, front=front)
        if front:
            products = [(a @ k, b @ k) for a, b in zip(left, right) for k in cp_ops]
        else:
            products = [(k @ a, k @ b) for k in cp_ops for a, b in zip(left, right)]
        expected_choi = sum((np.outer(l.reshape(-1, order='F'), r.reshape(-1, order='F').conj()) for l, r in products))
        np.testing.assert_allclose(Choi(composed).data, expected_choi, rtol=1e-06, atol=1e-07)
        rho = np.array([[0.61, 0.18 + 0.21j], [0.18 - 0.21j, 0.39]], dtype=complex)
        expected_action = sum((l @ rho @ r.conj().T for l, r in products))
        actual_action = (SuperOp(composed).data @ rho.reshape(-1, order='F')).reshape((2, 2), order='F')
        np.testing.assert_allclose(actual_action, expected_action, rtol=1e-06, atol=1e-07)

def test_qsc_r2_subtract_non_channel_operator_has_exact_choi_difference_s6_3():
    rng = np.random.default_rng(42)
    z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    q, r = np.linalg.qr(z)
    unitary = q * (np.diag(r) / np.abs(np.diag(r)))
    phase = np.exp(0.73j)
    flip = np.array([[0, phase], [1, 0]], dtype=complex)
    kraus_ops = [np.sqrt(0.4) * np.eye(2), np.sqrt(0.6) * flip]
    channel = Kraus(kraus_ops)
    result = channel - Operator(unitary)
    expected_choi = sum((np.outer(k.reshape(-1, order='F'), k.reshape(-1, order='F').conj()) for k in kraus_ops)) - np.outer(unitary.reshape(-1, order='F'), unitary.reshape(-1, order='F').conj())
    np.testing.assert_allclose(Choi(result).data, expected_choi, rtol=1e-06, atol=1e-07)
    rho = np.array([[0.57, 0.16 - 0.19j], [0.16 + 0.19j, 0.43]], dtype=complex)
    expected_action = sum((k @ rho @ k.conj().T for k in kraus_ops)) - unitary @ rho @ unitary.conj().T
    actual_action = (SuperOp(result).data @ rho.reshape(-1, order='F')).reshape((2, 2), order='F')
    np.testing.assert_allclose(actual_action, expected_action, rtol=1e-06, atol=1e-07)
