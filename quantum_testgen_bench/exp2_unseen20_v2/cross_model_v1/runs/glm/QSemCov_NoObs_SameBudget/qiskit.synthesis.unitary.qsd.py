from __future__ import annotations

# === Segment 0 ===
import warnings
import numpy as np
import pytest
import scipy.linalg
from qiskit.circuit import QuantumCircuit
from qiskit.circuit.library import CXGate, UnitaryGate
from qiskit.quantum_info import Operator
from qiskit.synthesis.one_qubit import OneQubitEulerDecomposer
from qiskit.synthesis.two_qubit import TwoQubitBasisDecomposer
from qiskit.synthesis.unitary.qsd import _apply_a2, _block_zxz_decomp, _closest_unitary, _demultiplex, _extract_multiplex_blocks, _get_ucrz, _off_diagonals_are_zero, qs_decomposition

def _random_unitary(rng, dim):
    """Return a deterministic Haar-random-ish unitary."""
    matrix = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    q, r = np.linalg.qr(matrix)
    return q * (np.diag(r) / np.abs(np.diag(r)))

def _assert_same_unitary(actual, expected, atol=2e-07):
    """Assert equality up to the physically irrelevant global phase."""
    actual = np.asarray(actual, dtype=complex)
    expected = np.asarray(expected, dtype=complex)
    assert actual.shape == expected.shape
    overlap = np.vdot(expected.ravel(), actual.ravel())
    assert abs(overlap) > 1e-12
    phase = overlap / abs(overlap)
    np.testing.assert_allclose(actual * phase, expected, atol=atol, rtol=atol)

def test_qs_decomposition_identity_on_three_qubits_s0_1():
    identity = np.eye(8, dtype=complex)
    circuit = qs_decomposition(identity)
    assert circuit.num_qubits == 3
    _assert_same_unitary(Operator(circuit).data, identity, atol=1e-12)

def test_qs_decomposition_one_qubit_complex_unitary_s0_2():
    rng = np.random.default_rng(42)
    unitary = _random_unitary(rng, 2)
    circuit = qs_decomposition(unitary)
    assert circuit.num_qubits == 1
    _assert_same_unitary(Operator(circuit).data, unitary)

def test_qs_decomposition_two_qubit_complex_unitary_s0_3():
    rng = np.random.default_rng(42)
    unitary = _random_unitary(rng, 4)
    circuit = qs_decomposition(unitary)
    assert circuit.num_qubits == 2
    _assert_same_unitary(Operator(circuit).data, unitary)

@pytest.mark.parametrize(('opt_a1', 'opt_a2'), [(None, None), (True, True), (False, True), (True, False)])
def test_qs_decomposition_three_qubit_options_preserve_unitary_s0_4(opt_a1, opt_a2):
    rng = np.random.default_rng(42)
    unitary = _random_unitary(rng, 8)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circuit = qs_decomposition(unitary, opt_a1=opt_a1, opt_a2=opt_a2)
    assert circuit.num_qubits == 3
    _assert_same_unitary(Operator(circuit).data, unitary, atol=5e-07)

def test_qs_decomposition_with_supported_decomposers_s0_5():
    rng = np.random.default_rng(42)
    one_qubit_unitary = _random_unitary(rng, 2)
    two_qubit_unitary = _random_unitary(rng, 4)
    one_qubit_circuit = qs_decomposition(one_qubit_unitary, decomposer_1q=OneQubitEulerDecomposer())
    two_qubit_circuit = qs_decomposition(two_qubit_unitary, decomposer_2q=TwoQubitBasisDecomposer(CXGate()))
    _assert_same_unitary(Operator(one_qubit_circuit).data, one_qubit_unitary)
    _assert_same_unitary(Operator(two_qubit_circuit).data, two_qubit_unitary)

def test_qs_decomposition_arbitrary_one_qubit_callable_warns_and_is_used_s0_6():
    rng = np.random.default_rng(42)
    unitary = _random_unitary(rng, 2)
    received = []

    def arbitrary_decomposer(matrix):
        received.append(np.array(matrix, copy=True))
        circuit = QuantumCircuit(1)
        circuit.append(UnitaryGate(matrix), [0])
        return circuit
    with pytest.warns(DeprecationWarning, match='decomposer_1q'):
        circuit = qs_decomposition(unitary, decomposer_1q=arbitrary_decomposer)
    assert len(received) == 1
    np.testing.assert_allclose(received[0], unitary, atol=1e-15)
    _assert_same_unitary(Operator(circuit).data, unitary, atol=1e-12)

def test_qs_decomposition_arbitrary_two_qubit_callable_receives_closest_unitary_s0_7():
    rng = np.random.default_rng(42)
    matrix = _random_unitary(rng, 4)
    matrix = matrix + 0.025 * (rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)))
    expected = _closest_unitary(matrix)
    received = []

    def arbitrary_decomposer(received_matrix):
        received.append(np.array(received_matrix, copy=True))
        circuit = QuantumCircuit(2)
        circuit.append(UnitaryGate(received_matrix), [0, 1])
        return circuit
    with pytest.warns(DeprecationWarning, match='decomposer_2q'):
        circuit = qs_decomposition(matrix, decomposer_2q=arbitrary_decomposer)
    assert len(received) == 1
    np.testing.assert_allclose(received[0], expected, atol=1e-15)
    _assert_same_unitary(received[0], expected, atol=1e-12)
    _assert_same_unitary(Operator(circuit).data, expected, atol=1e-12)

def test_qs_decomposition_deprecated_optimization_arguments_warn_s0_8():
    unitary = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
    with pytest.warns(DeprecationWarning, match='opt_a1'):
        circuit = qs_decomposition(unitary, opt_a1=False)
    _assert_same_unitary(Operator(circuit).data, unitary, atol=1e-12)

def test_closest_unitary_is_svd_polar_projection_s0_9():
    rng = np.random.default_rng(42)
    matrix = _random_unitary(rng, 4)
    matrix += 0.1 * (rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)))
    result = _closest_unitary(matrix)
    left, _, right_h = scipy.linalg.svd(matrix)
    expected = left @ right_h
    np.testing.assert_allclose(result, expected, atol=1e-13)
    np.testing.assert_allclose(result.conj().T @ result, np.eye(4), atol=1e-12)
    assert np.linalg.norm(matrix - result) <= np.linalg.norm(matrix - expected) + 1e-12

def test_block_zxz_decomposition_has_unitary_blocks_and_expected_b_s0_10():
    rng = np.random.default_rng(42)
    unitary = _random_unitary(rng, 8)
    a1, a2, b, c = _block_zxz_decomp(unitary)
    half = 4
    np.testing.assert_allclose(a1.conj().T @ a1, np.eye(half), atol=2e-12)
    np.testing.assert_allclose(a2.conj().T @ a2, np.eye(half), atol=2e-12)
    np.testing.assert_allclose(c.conj().T @ c, np.eye(half), atol=2e-12)
    np.testing.assert_allclose(b, 2 * (a1.conj().T @ unitary[:half, :half]) - np.eye(half), atol=1e-12)

def test_off_diagonals_are_zero_respects_absolute_tolerance_s0_11():
    zeros = np.zeros((2, 2), dtype=complex)
    tiny = np.full((2, 2), 5e-13, dtype=complex)
    large = np.full((2, 2), 2e-12, dtype=complex)
    assert _off_diagonals_are_zero(zeros, zeros)
    assert _off_diagonals_are_zero(tiny, -tiny)
    assert not _off_diagonals_are_zero(large, zeros)
    assert not _off_diagonals_are_zero(zeros, large)

def test_apply_a2_without_qsd2q_preserves_circuit_s0_12():
    circuit = QuantumCircuit(2)
    circuit.h(0)
    circuit.cx(0, 1)
    expected = Operator(circuit).data
    result = _apply_a2(circuit)
    _assert_same_unitary(Operator(result).data, expected, atol=1e-10)

def test_apply_a2_with_single_qsd2q_removes_custom_gate_s0_13():
    rng = np.random.default_rng(42)
    unitary = _random_unitary(rng, 4)
    gate = UnitaryGate(unitary)
    gate.name = 'qsd2q'
    circuit = QuantumCircuit(2)
    circuit.append(gate, [0, 1])
    result = _apply_a2(circuit)
    assert all((instruction.operation.name != 'qsd2q' for instruction in result.data))
    _assert_same_unitary(Operator(result).data, unitary, atol=1e-09)

# === Segment 1 ===
import warnings
import numpy as np
import pytest
import scipy.linalg
from qiskit.circuit import QuantumCircuit
from qiskit.circuit.library import CXGate, UnitaryGate
from qiskit.quantum_info import Operator
from qiskit.synthesis.one_qubit import OneQubitEulerDecomposer
from qiskit.synthesis.two_qubit import TwoQubitBasisDecomposer
from qiskit.synthesis.unitary.qsd import _apply_a2, _block_zxz_decomp, _closest_unitary, _demultiplex, _extract_multiplex_blocks, _get_ucrz, _off_diagonals_are_zero, qs_decomposition

def _random_unitary_s1(rng, dim):
    """Return a deterministic Haar-random-ish unitary."""
    matrix = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    q, r = np.linalg.qr(matrix)
    return q * (np.diag(r) / np.abs(np.diag(r)))

def _assert_same_unitary_s1(actual, expected, atol=2e-07):
    """Assert equality up to the physically irrelevant global phase."""
    actual = np.asarray(actual, dtype=complex)
    expected = np.asarray(expected, dtype=complex)
    assert actual.shape == expected.shape
    overlap = np.vdot(expected.ravel(), actual.ravel())
    assert abs(overlap) > 1e-12
    phase = overlap / abs(overlap)
    np.testing.assert_allclose(actual * phase, expected, atol=atol, rtol=atol)

def _controlled_multiplex_matrix(block, control):
    """Return a matrix multiplexed by a little-endian control qubit."""
    num_qubits = 3
    dim = 2 ** num_qubits
    remaining = [qubit for qubit in range(num_qubits) if qubit != control]
    full = np.zeros((dim, dim), dtype=complex)
    for branch in (0, 1):
        basis = []
        for compact_index in range(block.shape[0]):
            index = branch << control
            for compact_bit, qubit in enumerate(remaining):
                index |= (compact_index >> compact_bit & 1) << qubit
            basis.append(index)
        full[np.ix_(basis, basis)] = block
    return full

def _reconstruct_multiplex_blocks(um00, um11, um01, um10, control):
    """Reconstruct a matrix from blocks extracted for a control qubit."""
    num_qubits = 3
    block_dim = 2 ** (num_qubits - 1)
    blocks = np.stack([um00, um01, um10, um11], axis=0)
    blocks = blocks.reshape(2, 2, block_dim, block_dim)
    blocks = np.transpose(blocks, (0, 2, 1, 3))
    before = 2 ** control
    after = 2 ** (num_qubits - control - 1)
    blocks = blocks.reshape(2, before, after, 2, before, after)
    blocks = np.moveaxis(blocks, 0, control)
    blocks = np.moveaxis(blocks, 3, control + 3)
    return blocks.reshape(2 ** num_qubits, 2 ** num_qubits)

@pytest.mark.parametrize('control', [0, 1, 2])
def test_extract_multiplex_blocks_reconstructs_arbitrary_matrix_s1_1(control):
    rng = np.random.default_rng(42)
    full = _random_unitary_s1(rng, 8)
    um00, um11, um01, um10 = _extract_multiplex_blocks(full, control)
    reconstructed = _reconstruct_multiplex_blocks(um00, um11, um01, um10, control)
    np.testing.assert_allclose(reconstructed, full, atol=1e-13)

# === Segment 2 ===
import numpy as np
import pytest
from qiskit.quantum_info import Operator
from qiskit.synthesis.unitary.qsd import _demultiplex, _extract_multiplex_blocks, _get_ucrz

def _random_unitary_s2(rng, dim):
    """Return a deterministic Haar-random-ish unitary."""
    matrix = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    q, r = np.linalg.qr(matrix)
    return q * (np.diag(r) / np.abs(np.diag(r)))

def _controlled_multiplex_matrix_for_control_axis(block, control):
    """Construct a multiplexed matrix using the control-axis convention of qsd."""
    num_qubits = 3
    remaining = [axis for axis in range(num_qubits) if axis != control]

    def basis_indices(branch, compact_index):
        indices = []
        for compact_axis, matrix_axis in enumerate(remaining):
            bit = compact_index >> len(remaining) - compact_axis - 1 & 1
            indices.append((matrix_axis, bit))
        indices.append((control, branch))
        matrix_index = 0
        for matrix_axis, bit in indices:
            matrix_index |= bit << num_qubits - matrix_axis - 1
        return matrix_index
    full = np.zeros((2 ** num_qubits, 2 ** num_qubits), dtype=complex)
    rows = [basis_indices(0, index) for index in range(block.shape[0])]
    cols = [basis_indices(1, index) for index in range(block.shape[0])]
    full[np.ix_(rows, cols)] = 0
    full[np.ix_(rows, rows)] = block
    full[np.ix_(cols, cols)] = block
    return full

@pytest.mark.parametrize('control', [0, 1, 2])
def test_extract_multiplex_blocks_for_controlled_unitary_s2_1(control):
    rng = np.random.default_rng(42)
    controlled_block = _random_unitary_s2(rng, 4)
    full = _controlled_multiplex_matrix_for_control_axis(controlled_block, control)
    um00, um11, um01, um10 = _extract_multiplex_blocks(full, control)
    np.testing.assert_allclose(um00, controlled_block, atol=1e-14)
    np.testing.assert_allclose(um11, controlled_block, atol=1e-14)
    np.testing.assert_allclose(um01, 0, atol=1e-14)
    np.testing.assert_allclose(um10, 0, atol=1e-14)
    reconstructed = _controlled_multiplex_matrix_for_control_axis(um00, control)
    reconstructed_branch = _controlled_multiplex_matrix_for_control_axis(um11, control)
    np.testing.assert_allclose(reconstructed, full, atol=1e-13)
    np.testing.assert_allclose(reconstructed_branch, full, atol=1e-13)

def test_get_ucrz_is_unitary_and_controls_are_selected_correctly_s2_2():
    angles = np.array([0.13, -0.27, 0.41, -0.59])
    circuit = _get_ucrz(3, angles)
    matrix = Operator(circuit).data
    np.testing.assert_allclose(matrix.conj().T @ matrix, np.eye(8), atol=1e-12)
    assert circuit.count_ops()['rz'] == len(angles)
    assert circuit.count_ops()['cx'] == 3
    all_controls_circuit = _get_ucrz(3, angles, _vw_type='all')
    all_controls_matrix = Operator(all_controls_circuit).data
    assert all_controls_circuit.count_ops()['cx'] == 4
    np.testing.assert_allclose(all_controls_matrix.conj().T @ all_controls_matrix, np.eye(8), atol=1e-12)

@pytest.mark.parametrize('vw_type', ['only_w', 'only_v', 'all'])
def test_demultiplex_produces_unitary_circuit_and_matrices_s2_3(vw_type):
    rng = np.random.default_rng(42)
    um0 = _random_unitary_s2(rng, 2)
    um1 = _random_unitary_s2(rng, 2)
    circuit, vmat, wmat = _demultiplex(um0, um1, opt_a1=True, opt_a2=True, _vw_type=vw_type)
    matrix = Operator(circuit).data
    assert circuit.num_qubits == 2
    assert vmat.shape == (2, 2)
    assert wmat.shape == (2, 2)
    np.testing.assert_allclose(matrix.conj().T @ matrix, np.eye(4), atol=2e-12)
    np.testing.assert_allclose(vmat.conj().T @ vmat, np.eye(2), atol=2e-12)
    np.testing.assert_allclose(wmat.conj().T @ wmat, np.eye(2), atol=2e-12)

# === Segment 3 ===
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit
from qiskit.circuit.library import UnitaryGate
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import Operator
from qiskit.synthesis.unitary.qsd import _apply_a2, _demultiplex, qs_decomposition

def _random_unitary_s3(rng: np.random.Generator, dim: int) -> np.ndarray:
    """Return a deterministic Haar-random unitary."""
    matrix = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    q, r = np.linalg.qr(matrix)
    return q * (np.diag(r) / np.abs(np.diag(r)))

def _assert_same_unitary_s3(actual, expected, atol: float=2e-07) -> None:
    """Assert equality of two unitaries up to global phase."""
    actual = np.asarray(actual, dtype=complex)
    expected = np.asarray(expected, dtype=complex)
    assert actual.shape == expected.shape
    overlap = np.vdot(expected.ravel(), actual.ravel())
    assert abs(overlap) > 1e-12
    phase = overlap / abs(overlap)
    np.testing.assert_allclose(actual, phase * expected, atol=atol, rtol=atol)

@pytest.mark.parametrize(('opt_a1', 'opt_a2'), [(True, True), (True, False), (False, True), (False, False)])
def test_qs_decomposition_three_qubit_optimization_options_s3_1(opt_a1: bool, opt_a2: bool) -> None:
    """Every optimization combination produces the requested three-qubit unitary."""
    rng = np.random.default_rng(42)
    target = _random_unitary_s3(rng, 8)
    circuit = qs_decomposition(target, opt_a1=opt_a1, opt_a2=opt_a2)
    assert circuit.num_qubits == 3
    assert circuit.num_clbits == 0
    _assert_same_unitary_s3(Operator(circuit).data, target)

def test_qs_decomposition_controlled_unitary_s3_2() -> None:
    """A block-diagonal controlled unitary remains controlled after decomposition."""
    rng = np.random.default_rng(42)
    block = _random_unitary_s3(rng, 4)
    target = np.zeros((8, 8), dtype=complex)
    target[:4, :4] = block
    target[4:, 4:] = block
    circuit = qs_decomposition(target)
    assert circuit.num_qubits == 3
    _assert_same_unitary_s3(Operator(circuit).data, target)

def test_qs_decomposition_deprecated_arbitrary_one_qubit_decomposer_s3_3() -> None:
    """A legacy callable one-qubit decomposer is accepted with a warning."""
    rng = np.random.default_rng(42)
    target = _random_unitary_s3(rng, 2)

    def legacy_decomposer(matrix: np.ndarray) -> QuantumCircuit:
        result = QuantumCircuit(1)
        result.append(UnitaryGate(matrix), [0])
        return result
    with pytest.warns(DeprecationWarning):
        circuit = qs_decomposition(target, decomposer_1q=legacy_decomposer)
    assert circuit.num_qubits == 1
    _assert_same_unitary_s3(Operator(circuit).data, target)

def test_demultiplex_hermitian_branch_s3_4() -> None:
    """Equal real orthogonal blocks take the Hermitian eigendecomposition branch."""
    block = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
    result = _demultiplex(block, block.copy())
    circuit = result[0]
    assert circuit.num_qubits == 2
    _assert_same_unitary_s3(Operator(circuit).data, np.diag([1.0, -1.0, 1.0, -1.0]))

# === Segment 4 ===
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit
from qiskit.circuit.library import UnitaryGate
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import Operator
from qiskit.synthesis.unitary.qsd import _apply_a2, _demultiplex, qs_decomposition

def _random_unitary_s4(rng: np.random.Generator, dim: int) -> np.ndarray:
    """Return a deterministic Haar-random unitary."""
    matrix = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    q, r = np.linalg.qr(matrix)
    return q * (np.diag(r) / np.abs(np.diag(r)))

def _assert_same_unitary_s4(actual, expected, atol: float=2e-07) -> None:
    """Assert equality of two unitaries up to global phase."""
    actual = np.asarray(actual, dtype=complex)
    expected = np.asarray(expected, dtype=complex)
    assert actual.shape == expected.shape
    overlap = np.vdot(expected.ravel(), actual.ravel())
    assert abs(overlap) > 1e-12
    phase = overlap / abs(overlap)
    np.testing.assert_allclose(actual, phase * expected, atol=atol, rtol=atol)

def test_qs_decomposition_two_qubit_unitary_s4_1() -> None:
    """QSD preserves a general two-qubit unitary, including global phase."""
    rng = np.random.default_rng(42)
    target = _random_unitary_s4(rng, 4)
    circuit = qs_decomposition(target)
    assert circuit.num_qubits == 2
    assert circuit.num_clbits == 0
    _assert_same_unitary_s4(Operator(circuit).data, target)

@pytest.mark.parametrize(('opt_a1', 'opt_a2'), [(True, True), (True, False), (False, True), (False, False)])
def test_qs_decomposition_three_qubit_optimization_options_s4_2(opt_a1: bool, opt_a2: bool) -> None:
    """Every optimization combination produces the requested three-qubit unitary."""
    rng = np.random.default_rng(42)
    target = _random_unitary_s4(rng, 8)
    circuit = qs_decomposition(target, opt_a1=opt_a1, opt_a2=opt_a2)
    assert circuit.num_qubits == 3
    assert circuit.num_clbits == 0
    _assert_same_unitary_s4(Operator(circuit).data, target)

def test_qs_decomposition_controlled_unitary_s4_3() -> None:
    """A block-diagonal controlled unitary remains controlled after decomposition."""
    rng = np.random.default_rng(42)
    block = _random_unitary_s4(rng, 4)
    target = np.zeros((8, 8), dtype=complex)
    target[:4, :4] = block
    target[4:, 4:] = block
    circuit = qs_decomposition(target)
    assert circuit.num_qubits == 3
    _assert_same_unitary_s4(Operator(circuit).data, target)

def test_qs_decomposition_deprecated_arbitrary_decomposer_s4_4() -> None:
    """A legacy callable one-qubit decomposer is accepted with a warning."""
    rng = np.random.default_rng(42)
    target = _random_unitary_s4(rng, 4)

    def legacy_decomposer(matrix: np.ndarray) -> QuantumCircuit:
        result = QuantumCircuit(1)
        result.append(UnitaryGate(matrix), [0])
        return result
    with pytest.warns(DeprecationWarning):
        circuit = qs_decomposition(target, decomposer_1q=legacy_decomposer)
    assert circuit.num_qubits == 2
    _assert_same_unitary_s4(Operator(circuit).data, target)

def test_demultiplex_hermitian_branch_s4_5() -> None:
    """Equal Hermitian blocks take the Hermitian eigendecomposition branch."""
    block = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
    result = _demultiplex(block, block.copy())
    circuit = result[0]
    expected = np.zeros((4, 4), dtype=complex)
    expected[:2, :2] = block
    expected[2:, 2:] = block
    assert circuit.num_qubits == 2
    _assert_same_unitary_s4(Operator(circuit).data, expected)

# === Segment 5 ===
import warnings
import numpy as np
import pytest
import scipy.linalg
from qiskit.circuit import QuantumCircuit
from qiskit.circuit.library import CXGate, UnitaryGate
from qiskit.quantum_info import Operator
from qiskit.synthesis.one_qubit import OneQubitEulerDecomposer
from qiskit.synthesis.two_qubit import TwoQubitBasisDecomposer
from qiskit.synthesis.unitary.qsd import _apply_a2, _block_zxz_decomp, _closest_unitary, _demultiplex, _extract_multiplex_blocks, _get_ucrz, _off_diagonals_are_zero, qs_decomposition
PAULI_X = np.array([[0, 1], [1, 0]], dtype=complex)
PAULI_Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
PAULI_Z = np.array([[1, 0], [0, -1]], dtype=complex)

def _random_unitary_s5(rng, dim):
    """Construct a generic complex unitary with nontrivial entry-wise phases."""
    matrix = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    q, r = np.linalg.qr(matrix)
    phases = np.diag(r) / np.abs(np.diag(r))
    return q * phases

def _pauli_transfer_value(unitary, pauli_in, pauli_out):
    """Compute a global-phase-invariant Pauli transfer coefficient."""
    dimension = unitary.shape[0]
    value = np.trace(unitary.conj().T @ pauli_in @ unitary @ pauli_out) / dimension
    return np.real(value)

def _assert_circuits_equivalent(circuit, reference, atol=1e-07):
    """Compare circuits modulo an overall phase."""
    actual = Operator(circuit).data
    dimension = reference.shape[0]
    overlap = np.trace(reference.conj().T @ actual) / dimension
    np.testing.assert_allclose(np.abs(overlap), 1.0, rtol=1e-06, atol=atol)
    for pauli_in in (PAULI_X, PAULI_Y, PAULI_Z):
        for pauli_out in (PAULI_X, PAULI_Y, PAULI_Z):
            np.testing.assert_allclose(_pauli_transfer_value(actual, pauli_in, pauli_out), _pauli_transfer_value(reference, pauli_in, pauli_out), rtol=1e-06, atol=atol)

def _ucrz_expected_diagonal(nqubits, angles):
    """Compute the exact diagonal of the no-final-CX UCRZ construction."""
    dimension = 2 ** nqubits
    diagonal = np.empty(dimension, dtype=complex)
    for basis_state in range(dimension):
        bits = [basis_state >> qubit & 1 for qubit in range(nqubits)]
        phase = 1.0 + 0j
        for index, angle in enumerate(angles):
            phase *= np.exp(1j * angle * (bits[0] - 0.5))
            if index != len(angles) - 1:
                binary_representation = np.binary_repr(index + 1)
                control_index = len(binary_representation) - len(binary_representation.rstrip('0'))
                bits[0] ^= bits[control_index + 1]
        diagonal[basis_state] = phase
    return diagonal

def test_qsc_noobs_r1_closest_unitary_matches_svd_polar_factor_s5_1():
    rng = np.random.default_rng(42)
    matrix = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    result = _closest_unitary(matrix)
    left, _, right_h = scipy.linalg.svd(matrix)
    expected = left @ right_h
    np.testing.assert_allclose(result, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(result.conj().T @ result, np.eye(4), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(result @ result.conj().T, np.eye(4), rtol=1e-06, atol=1e-07)
    assert not np.allclose(result, matrix)
    assert np.iscomplexobj(result)

def test_qsc_noobs_r1_block_zxz_decomposition_matches_first_principles_formulas_s5_2():
    rng = np.random.default_rng(43)
    unitary = _random_unitary_s5(rng, 8)
    a1, a2, b, c = _block_zxz_decomp(unitary)
    half = 4
    x = unitary[:half, :half]
    y = unitary[:half, half:]
    u21 = unitary[half:, :half]
    u22 = unitary[half:, half:]
    vx, singular_x, wx_dg = scipy.linalg.svd(x)
    sigma_x = np.diag(singular_x)
    vx_dg = vx.conj().T
    sx = vx @ sigma_x @ vx_dg
    ux = vx @ wx_dg
    vy, singular_y, wy_dg = scipy.linalg.svd(y)
    sigma_y = np.diag(singular_y)
    vy_dg = vy.conj().T
    sy = vy @ sigma_y @ vy_dg
    uy = vy @ wy_dg
    uy_dg = uy.conj().T
    c_dg = 1j * uy_dg @ ux
    expected_c = c_dg.conj().T
    expected_a1 = (sx + 1j * sy) @ ux
    expected_a2 = u21 + u22 @ (1j * (uy_dg @ ux))
    expected_b = 2 * (expected_a1.conj().T @ x) - np.eye(half)
    np.testing.assert_allclose(a1, expected_a1, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(a2, expected_a2, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(b, expected_b, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(c, expected_c, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(a1.conj().T @ a1, np.eye(half), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(c.conj().T @ c, np.eye(half), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_extract_multiplex_blocks_matches_tensor_permutation_s5_3():
    rng = np.random.default_rng(44)
    unitary = _random_unitary_s5(rng, 8)
    nqubits = 3
    for control_index in range(nqubits):
        blocks = _extract_multiplex_blocks(unitary, control_index)
        tensor = unitary.reshape((2,) * (2 * nqubits))
        tensor = np.moveaxis(tensor, control_index, 0)
        tensor = np.moveaxis(tensor, control_index + nqubits, nqubits)
        reshaped = tensor.reshape(2, 4, 2, 4)
        expected = (reshaped[0, :, 0, :], reshaped[1, :, 1, :], reshaped[0, :, 1, :], reshaped[1, :, 0, :])
        for actual_block, expected_block in zip(blocks, expected):
            np.testing.assert_allclose(actual_block, expected_block, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_demultiplex_schur_branch_returns_exact_vw_factors_s5_4():
    rng = np.random.default_rng(45)
    um0 = _random_unitary_s5(rng, 2)
    um1 = _random_unitary_s5(rng, 2)
    product = um0 @ um1.conj().T
    assert not np.allclose(product, product.conj().T)
    _, vmat, wmat = _demultiplex(um0, um1, _vw_type='all')
    eigenvalues, expected_vmat = scipy.linalg.schur(product, output='complex')
    dvals = np.emath.sqrt(eigenvalues.diagonal())
    expected_wmat = np.diag(dvals) @ expected_vmat.conj().T @ um1
    np.testing.assert_allclose(vmat, expected_vmat, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(wmat, expected_wmat, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(vmat.conj().T @ vmat, np.eye(2), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_demultiplex_hermitian_branch_matches_eigh_s5_5():
    rng = np.random.default_rng(46)
    um1 = _random_unitary_s5(rng, 2)
    um0 = um1.copy()
    product = um0 @ um1.conj().T
    np.testing.assert_allclose(product, product.conj().T, rtol=1e-06, atol=1e-07)
    _, vmat, wmat = _demultiplex(um0, um1, _vw_type='all')
    eigenvalues, expected_vmat = scipy.linalg.eigh(product)
    dvals = np.emath.sqrt(eigenvalues)
    expected_wmat = np.diag(dvals) @ expected_vmat.conj().T @ um1
    np.testing.assert_allclose(vmat, expected_vmat, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(wmat, expected_wmat, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_qs_decomposition_one_qubit_preserves_complex_phase_s5_6():
    rng = np.random.default_rng(47)
    unitary = _random_unitary_s5(rng, 2)
    circuit = qs_decomposition(unitary)
    _assert_circuits_equivalent(circuit, unitary)
    actual = Operator(circuit).data
    assert np.iscomplexobj(actual)
    assert not np.allclose(actual, np.diag(np.diag(actual)))

# === Segment 6 ===
import itertools
import warnings
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit
from qiskit.circuit.library import CXGate, UnitaryGate
from qiskit.quantum_info import Operator
from qiskit.synthesis.unitary.qsd import _apply_a2, qs_decomposition
_I = np.eye(2, dtype=complex)
_X = np.array([[0, 1], [1, 0]], dtype=complex)
_Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
_Z = np.array([[1, 0], [0, -1]], dtype=complex)

def _random_unitary_s6(rng, dim):
    matrix = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    q, r = np.linalg.qr(matrix)
    phases = np.diag(r) / np.abs(np.diag(r))
    return q * phases

def _pauli_string(paulis):
    """Return the tensor-product matrix for a tuple of one-qubit Paulis."""
    result = np.array([[1.0 + 0j]])
    for pauli in paulis:
        result = np.kron(result, pauli)
    return result

def _pauli_transfer_matrix(unitary):
    """Return the phase-invariant Heisenberg transfer matrix.

    The basis consists of all tensor products of the one-qubit Pauli matrices,
    so this works for arbitrary numbers of qubits.
    """
    num_qubits = int(np.log2(unitary.shape[0]))
    paulis = (_I, _X, _Y, _Z)
    basis = tuple((_pauli_string(factors) for factors in itertools.product(paulis, repeat=num_qubits)))
    dimension = unitary.shape[0]
    transfer = np.empty((len(basis), len(basis)), dtype=complex)
    for row, source in enumerate(basis):
        for column, target in enumerate(basis):
            transfer[row, column] = np.trace(unitary.conj().T @ source @ unitary @ target) / dimension
    return transfer

def _assert_circuits_equivalent_s6(circuit, reference_unitary):
    """Compare circuits up to global phase, using gauge-invariant observables."""
    actual = Operator(circuit).data
    dimension = reference_unitary.shape[0]
    assert actual.shape == reference_unitary.shape
    normalized_overlap = np.trace(reference_unitary.conj().T @ actual) / dimension
    np.testing.assert_allclose(np.abs(normalized_overlap), 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(_pauli_transfer_matrix(actual), _pauli_transfer_matrix(reference_unitary), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_one_qubit_default_decomposer_fast_path_s6_1():
    """The Python fallback must instantiate its one-qubit decomposer."""
    rng = np.random.default_rng(42)
    unitary = _random_unitary_s6(rng, 2)

    def unused_two_qubit_decomposer(matrix):
        raise AssertionError('The two-qubit decomposer must not be called for a qubit.')
    with pytest.warns(DeprecationWarning, match='decomposer_2q'):
        circuit = qs_decomposition(unitary, decomposer_2q=unused_two_qubit_decomposer)
    assert circuit.num_qubits == 1
    _assert_circuits_equivalent_s6(circuit, unitary)

def test_qsc_noobs_r2_recursive_a2_uses_named_two_qubit_unitary_s6_2():
    """At recursive depth, A.2 may represent the residual as a unitary gate."""
    rng = np.random.default_rng(42)
    unitary = _random_unitary_s6(rng, 4)
    with pytest.warns(DeprecationWarning):
        circuit = qs_decomposition(unitary, opt_a2=True, decomposer_1q=lambda matrix: QuantumCircuit(1), _depth=1)
    assert circuit.num_qubits == 2
    assert 'unitary' in circuit.count_ops()
    _assert_circuits_equivalent_s6(circuit, unitary)

def test_qsc_noobs_r2_block_diagonal_automatic_a2_detection_s6_3():
    """Automatic A.2 detection must identify a block-diagonal multiplexer."""
    rng = np.random.default_rng(42)
    first = _random_unitary_s6(rng, 4)
    second = _random_unitary_s6(rng, 4)
    reference = np.block([[first, np.zeros((4, 4))], [np.zeros((4, 4)), second]])
    with pytest.warns(DeprecationWarning, match='decomposer_1q'):
        circuit = qs_decomposition(reference, decomposer_1q=lambda matrix: QuantumCircuit(1))
    assert circuit.num_qubits == 3
    _assert_circuits_equivalent_s6(circuit, reference)

def test_qsc_noobs_r2_explicit_a2_disabled_demultiplexes_block_diagonal_input_s6_4():
    """Disabling A.2 must take the explicit block-demultiplexing path."""
    rng = np.random.default_rng(42)
    first = _random_unitary_s6(rng, 4)
    second = _random_unitary_s6(rng, 4)
    reference = np.block([[first, np.zeros((4, 4))], [np.zeros((4, 4)), second]])
    with pytest.warns(DeprecationWarning):
        circuit = qs_decomposition(reference, opt_a2=False, decomposer_1q=lambda matrix: QuantumCircuit(1))
    assert circuit.num_qubits == 3
    _assert_circuits_equivalent_s6(circuit, reference)

def test_qsc_noobs_r2_automatic_and_explicit_a2_paths_are_consistent_s6_5():
    """Automatic detection and an explicit A.2=False request agree physically."""
    rng = np.random.default_rng(7)
    first = _random_unitary_s6(rng, 4)
    second = _random_unitary_s6(rng, 4)
    reference = np.block([[first, np.zeros((4, 4))], [np.zeros((4, 4)), second]])
    with pytest.warns(DeprecationWarning):
        automatic = qs_decomposition(reference, decomposer_1q=lambda matrix: QuantumCircuit(1))
    with pytest.warns(DeprecationWarning):
        explicit = qs_decomposition(reference, opt_a2=False, decomposer_1q=lambda matrix: QuantumCircuit(1))
    automatic_unitary = Operator(automatic).data
    explicit_unitary = Operator(explicit).data
    np.testing.assert_allclose(_pauli_transfer_matrix(automatic_unitary), _pauli_transfer_matrix(explicit_unitary), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.abs(np.trace(explicit_unitary.conj().T @ automatic_unitary) / 8), 1.0, rtol=1e-06, atol=1e-07)
