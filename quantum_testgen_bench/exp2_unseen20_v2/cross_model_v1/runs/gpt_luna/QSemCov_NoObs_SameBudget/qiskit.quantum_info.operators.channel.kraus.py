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
from qiskit.quantum_info import Choi, DensityMatrix, Operator, SuperOp
from qiskit.quantum_info.operators.channel.kraus import Kraus, _is_matrix

def _qsc_noobs_r1_choi(left, right=None):
    """First-principles Choi matrix, with column-vectorized Kraus operators."""
    if right is None:
        right = left
    return sum((np.outer(a.reshape(-1, order='F'), b.reshape(-1, order='F').conj()) for a, b in zip(left, right)))

def _qsc_noobs_r1_unitary(seed, dimension=2):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(dimension, dimension)) + 1j * rng.normal(size=(dimension, dimension))
    q, r = np.linalg.qr(z)
    return q * (np.diag(r) / np.abs(np.diag(r)))

def test_qsc_noobs_r1_matrix_dispatch_and_constructor_representations_s4_1():
    a = np.array([[0.27 + 0.41j, -0.73 + 0.19j], [0.38 - 0.62j, 0.51 + 0.24j]])
    b = np.array([[-0.16 + 0.33j, 0.49 - 0.28j], [0.71 + 0.15j, -0.37 - 0.54j]])
    assert _is_matrix(a)
    assert _is_matrix(a.tolist())
    assert not _is_matrix([a, b])
    assert not _is_matrix(np.stack([a, b]))
    expected_single = _qsc_noobs_r1_choi([a])
    for source in (a, a.tolist(), [a], ([a], None), Operator(a)):
        np.testing.assert_allclose(Choi(Kraus(source)).data, expected_single, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(Choi(Kraus([a, b])).data, _qsc_noobs_r1_choi([a, b]), rtol=1e-06, atol=1e-07)
    equal_sides = Kraus(([a, b], [a.copy(), b.copy()]))
    np.testing.assert_allclose(Choi(equal_sides).data, _qsc_noobs_r1_choi([a, b]), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_general_rectangular_conjugate_transpose_and_adjoint_s4_2():
    left = [np.array([[0.12 + 0.31j, -0.44 + 0.27j], [0.53 - 0.19j, 0.22 + 0.63j], [-0.36 + 0.48j, 0.71 - 0.14j]]), np.array([[-0.23 + 0.16j, 0.47 + 0.51j], [0.35 + 0.42j, -0.62 + 0.28j], [0.18 - 0.57j, 0.29 + 0.34j]])]
    right = [np.array([[0.61 - 0.13j, 0.24 + 0.39j], [-0.32 + 0.56j, 0.15 - 0.41j], [0.43 + 0.26j, -0.54 + 0.17j]]), np.array([[0.38 + 0.22j, -0.49 - 0.35j], [0.27 - 0.46j, 0.66 + 0.11j], [-0.17 + 0.52j, 0.31 - 0.29j]])]
    channel = Kraus((left, right), input_dims=(2,), output_dims=(3,))
    assert not channel.is_cptp()
    cases = ((channel, left, right), (channel.conjugate(), [a.conj() for a in left], [b.conj() for b in right]), (channel.transpose(), [a.T for a in left], [b.T for b in right]), (channel.adjoint(), [a.conj().T for a in left], [b.conj().T for b in right]))
    for result, expected_left, expected_right in cases:
        np.testing.assert_allclose(Choi(result).data, _qsc_noobs_r1_choi(expected_left, expected_right), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(Choi(channel.adjoint()).data, Choi(channel.conjugate().transpose()).data, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(Choi(channel.adjoint().adjoint()).data, Choi(channel).data, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(Choi(channel.conjugate().conjugate()).data, Choi(channel).data, rtol=1e-06, atol=1e-07)
    assert channel.input_dims() == (2,)
    assert channel.output_dims() == (3,)
    assert channel.transpose().input_dims() == (3,)
    assert channel.transpose().output_dims() == (2,)

def test_qsc_noobs_r1_cptp_and_complex_density_matrix_evolution_s4_3():
    u = _qsc_noobs_r1_unitary(42)
    gamma = 0.37
    damping = [np.diag([1, np.sqrt(1 - gamma)]).astype(complex), np.array([[0, np.sqrt(gamma)], [0, 0]], dtype=complex)]
    left = [k @ u for k in damping]
    channel = Kraus(left)
    assert channel.is_cptp()
    np.testing.assert_allclose(sum((k.conj().T @ k for k in left)), np.eye(2), rtol=1e-06, atol=1e-07)
    rng = np.random.default_rng(43)
    a = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = a @ a.conj().T
    rho /= np.trace(rho)
    expected = sum((k @ rho @ k.conj().T for k in left))
    actual = channel._evolve(DensityMatrix(rho))
    np.testing.assert_allclose(actual.data, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.trace(actual.data), 1, atol=1e-07)
    np.testing.assert_allclose(Choi(channel).data, _qsc_noobs_r1_choi(left), rtol=1e-06, atol=1e-07)
    assert not Kraus([0.8 * u]).is_cptp()
    general = Kraus(([left[0]], [left[1]]))
    assert not general.is_cptp()
    np.testing.assert_allclose(Choi(general).data, _qsc_noobs_r1_choi([left[0]], [left[1]]), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_noncommuting_composition_and_general_right_sides_s4_4():
    a = np.array([[0.4 + 0.2j, 0.7 - 0.3j], [-0.2 + 0.6j, 0.5 + 0.1j]])
    b = np.array([[0.3 - 0.5j, -0.4 + 0.2j], [0.8 + 0.1j, -0.1 + 0.6j]])
    c = np.array([[-0.2 + 0.4j, 0.6 + 0.1j], [0.3 - 0.7j, 0.5 + 0.2j]])
    d = np.array([[0.7 + 0.3j, -0.2 - 0.5j], [0.4 + 0.6j, 0.1 - 0.2j]])
    assert np.linalg.norm(a @ c - c @ a) > 0.1
    first = Kraus(([a], [b]))
    second = Kraus(([c], [d]))
    np.testing.assert_allclose(Choi(first.compose(second)).data, _qsc_noobs_r1_choi([c @ a], [d @ b]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(Choi(first.compose(second, front=True)).data, _qsc_noobs_r1_choi([a @ c], [b @ d]), rtol=1e-06, atol=1e-07)
    cp = Kraus([c, d])
    np.testing.assert_allclose(Choi(first.compose(cp)).data, _qsc_noobs_r1_choi([c @ a, d @ a], [c @ b, d @ b]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(Choi(cp.compose(first)).data, _qsc_noobs_r1_choi([a @ c, a @ d], [b @ c, b @ d]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(Choi(cp.compose(Operator(a))).data, _qsc_noobs_r1_choi([a @ c, a @ d]), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_tensor_expand_and_subsystem_composition_s4_5():
    a = _qsc_noobs_r1_unitary(51)
    b = _qsc_noobs_r1_unitary(52)
    c = np.array([[0.2 + 0.3j, 0.6 - 0.1j], [-0.4 + 0.5j, 0.7 + 0.2j]])
    d = np.array([[0.5 - 0.4j, -0.3 + 0.2j], [0.1 + 0.6j, 0.2 - 0.5j]])
    general = Kraus(([c], [d]))
    cp = Kraus([a, 0.3 * b])
    np.testing.assert_allclose(Choi(general.tensor(cp)).data, _qsc_noobs_r1_choi([np.kron(c, a), np.kron(c, 0.3 * b)], [np.kron(d, a), np.kron(d, 0.3 * b)]), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(Choi(general.expand(cp)).data, _qsc_noobs_r1_choi([np.kron(a, c), np.kron(0.3 * b, c)], [np.kron(a, d), np.kron(0.3 * b, d)]), rtol=1e-06, atol=1e-07)
    two_qubits = Kraus(np.kron(a, b))
    local = Kraus(c)
    for front in (False, True):
        result = two_qubits.compose(local, qargs=[0], front=front)
        reference = SuperOp(two_qubits).compose(SuperOp(local), qargs=[0], front=front)
        np.testing.assert_allclose(Choi(result).data, Choi(reference).data, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_arithmetic_preserves_complex_choi_coefficients_s4_6():
    a = _qsc_noobs_r1_unitary(61)
    b = _qsc_noobs_r1_unitary(62)
    first, second = (Kraus(a), Kraus(b))
    ca, cb = (Choi(first).data, Choi(second).data)
    for result, expected in ((first + second, ca + cb), (first - second, ca - cb), (first + Operator(b), ca + cb), (first - Operator(b), ca - cb), (first._multiply(0.37), 0.37 * ca), (first._multiply(-0.37), -0.37 * ca), (first._multiply(0.23 + 0.41j), (0.23 + 0.41j) * ca)):
        np.testing.assert_allclose(Choi(result).data, expected, rtol=1e-06, atol=1e-07)
    general = Kraus(([a], [b]))
    np.testing.assert_allclose(Choi(general._multiply(0.37)).data, 0.37 * Choi(general).data, rtol=1e-06, atol=1e-07)

# === Segment 5 ===
import numpy as np
import pytest
from qiskit.exceptions import QiskitError
from qiskit.quantum_info.operators.channel.kraus import Kraus

def test_qsc_noobs_r2_mismatched_left_kraus_dimensions_raise_s5_1():
    left = np.eye(2, dtype=complex)
    mismatched = np.eye(3, dtype=complex)
    with pytest.raises(QiskitError, match='Kraus operators are different dimensions'):
        Kraus(([left, mismatched], None))

# === Segment 6 ===
import numpy as np
import pytest
from qiskit.quantum_info.operators.channel.kraus import Kraus

def test_qsc_noobs_r2_mismatched_right_kraus_dimensions_raise_s6_1():
    left = np.array([[1.0, 0.2j], [0.3 + 0.1j, 0.8]], dtype=complex)
    right = np.eye(3, dtype=complex)
    with pytest.raises(ValueError, match='inhomogeneous shape'):
        Kraus(([left], [right]))
