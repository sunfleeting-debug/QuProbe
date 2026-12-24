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

def _random_unitary_s5(dimension, seed=42):
    """Construct a generic complex unitary using the prescribed Ginibre/QR recipe."""
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(dimension, dimension)) + 1j * rng.normal(size=(dimension, dimension))
    q, r = np.linalg.qr(z)
    phases = np.diag(r) / np.abs(np.diag(r))
    return q * phases

def _pauli_transfer(operator, reference):
    """Return normalized Heisenberg transfer coefficients for selected Pauli products."""
    dimension = operator.shape[0]
    one_qubit_paulis = (np.eye(2, dtype=complex), np.array([[0, 1], [1, 0]], dtype=complex), np.array([[0, -1j], [1j, 0]], dtype=complex), np.array([[1, 0], [0, -1]], dtype=complex))
    if dimension == 2:
        return [[np.trace(reference.conj().T @ p @ operator @ q) / dimension for q in one_qubit_paulis] for p in one_qubit_paulis]
    paulis = []
    for index, pauli in enumerate(one_qubit_paulis):
        matrix = np.array([[1.0 + 0j]])
        for qubit in range(int(np.log2(dimension))):
            matrix = np.kron(matrix, pauli if qubit == index else np.eye(2))
        paulis.append(matrix)
    return [[np.trace(reference.conj().T @ p @ operator @ q) / dimension for q in paulis] for p in paulis]

def _assert_circuit_semantics(circuit, reference, rtol=1e-06, atol=1e-07):
    """Compare standalone circuits without relying on a possibly different global phase."""
    actual = Operator(circuit).data
    reference = np.asarray(reference, dtype=complex)
    dimension = reference.shape[0]
    np.testing.assert_allclose(actual.conj().T @ actual, np.eye(dimension), rtol=rtol, atol=atol)
    normalized_overlap = abs(np.trace(reference.conj().T @ actual)) / dimension
    np.testing.assert_allclose(normalized_overlap, 1.0, rtol=rtol, atol=atol)
    np.testing.assert_allclose(_pauli_transfer(actual, reference), _pauli_transfer(reference, reference), rtol=rtol, atol=atol)

def _ucrz_reference(nqubits, angles, include_final_cx=False):
    """First-principles matrix for the exact CX/RZ ordering in _get_ucrz."""
    dimension = 2 ** nqubits
    result = np.zeros((dimension, dimension), dtype=complex)
    for column in range(dimension):
        q2 = column >> nqubits - 1 & 1
        q1 = column >> 1 & 1 if nqubits > 1 else 0
        target = column & 1
        parity_before = 0
        phase_exponent = 0j
        for index, angle in enumerate(angles):
            current_target = target ^ parity_before
            phase_exponent += -0.5j * angle * (-1) ** current_target
            if index != len(angles) - 1:
                binary = np.binary_repr(index + 1)
                control_index = len(binary) - len(binary.rstrip('0'))
                control_bit = q1 if control_index == 0 else q2
                parity_before ^= control_bit
        output_target = target ^ parity_before
        if include_final_cx:
            output_target ^= q2
        row = q2 << nqubits - 1 | q1 << 1 | output_target
        result[row, column] = np.exp(phase_exponent)
    return result

def test_qsc_r1_closest_unitary_uses_exact_procrustes_solution_s5_1():
    rng = np.random.default_rng(42)
    matrix = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    left, _, right_dagger = scipy.linalg.svd(matrix)
    reference = left @ right_dagger
    actual = _closest_unitary(matrix)
    np.testing.assert_allclose(actual, reference, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(actual.conj().T @ actual, np.eye(4), rtol=1e-06, atol=1e-07)
    assert not np.allclose(actual, matrix)
    assert not np.allclose(actual, matrix.conj().T)

def test_qsc_r1_block_zxz_decomposition_matches_explicit_linear_algebra_s5_2():
    unitary = _random_unitary_s5(4, seed=7)
    x = unitary[:2, :2]
    y = unitary[:2, 2:]
    u21 = unitary[2:, :2]
    u22 = unitary[2:, 2:]
    vx, singular_x, wxdg = scipy.linalg.svd(x)
    sigma_x = np.diag(singular_x)
    vxdg = vx.conj().T
    sx = vx @ sigma_x @ vxdg
    ux = vx @ wxdg
    vy, singular_y, wydg = scipy.linalg.svd(y)
    sigma_y = np.diag(singular_y)
    vydg = vy.conj().T
    sy = vy @ sigma_y @ vydg
    uy = vy @ wydg
    uydg = uy.conj().T
    cdg = 1j * uydg @ ux
    c = cdg.conj().T
    a1 = (sx + 1j * sy) @ ux
    a2 = u21 + u22 @ (1j * (uydg @ ux))
    b = 2 * (a1.conj().T @ x) - np.eye(2)
    actual_a1, actual_a2, actual_b, actual_c = _block_zxz_decomp(unitary)
    np.testing.assert_allclose(actual_a1, a1, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(actual_a2, a2, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(actual_b, b, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(actual_c, c, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(actual_a1 - actual_a1.conj().T)) > 0.001
    assert np.max(np.abs(actual_a2 - actual_a2.T)) > 0.001

def test_qsc_r1_off_diagonal_zero_detection_respects_both_blocks_and_tolerance_s5_3():
    zero = np.zeros((2, 2), dtype=complex)
    nonzero = np.array([[0, 0.25j], [0.37, 0]], dtype=complex)
    tiny = np.full((2, 2), 5e-13 + 1e-12j, dtype=complex)
    assert _off_diagonals_are_zero(zero, zero)
    assert not _off_diagonals_are_zero(nonzero, zero)
    assert not _off_diagonals_are_zero(zero, nonzero)
    assert not _off_diagonals_are_zero(nonzero, nonzero)
    assert _off_diagonals_are_zero(tiny, zero, atol=1e-10)
    assert not _off_diagonals_are_zero(tiny, zero, atol=1e-14)

def test_qsc_r1_demultiplex_nonhermitian_complex_pair_matches_multiplexer_s5_4():
    um0 = _random_unitary_s5(2, seed=19)
    um1 = _random_unitary_s5(2, seed=23)
    product = um0 @ um1.conj().T
    assert np.max(np.abs(product - product.conj().T)) > 0.001
    circuit, vmat, wmat = _demultiplex(um0, um1, opt_a1=True, opt_a2=True)
    eigenvalues, schur_vectors = scipy.linalg.schur(product, output='complex')
    dvals = np.emath.sqrt(eigenvalues.diagonal())
    reference_w = np.diag(dvals) @ schur_vectors.conj().T @ um1
    np.testing.assert_allclose(vmat, schur_vectors, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(wmat, reference_w, rtol=1e-06, atol=1e-07)
    reference_multiplexer = np.block([[um0, np.zeros((2, 2), dtype=complex)], [np.zeros((2, 2), dtype=complex), um1]])
    _assert_circuit_semantics(circuit, reference_multiplexer)

def test_qsc_r1_demultiplex_hermitian_branch_matches_exact_multiplexer_s5_5():
    rng = np.random.default_rng(29)
    matrix = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    hermitian = (matrix + matrix.conj().T) / 2
    eigenvalues, eigenvectors = np.linalg.eigh(hermitian)
    signs = np.where(eigenvalues >= 0, 1.0, -1.0)
    um0 = eigenvectors @ np.diag(signs) @ eigenvectors.conj().T
    um1 = np.eye(2, dtype=complex)
    circuit, vmat, wmat = _demultiplex(um0, um1, opt_a1=True, opt_a2=True, _vw_type='all')
    reference_eigenvalues, reference_vectors = scipy.linalg.eigh(um0)
    reference_dvals = np.emath.sqrt(reference_eigenvalues)
    reference_w = np.diag(reference_dvals) @ reference_vectors.conj().T @ um1
    np.testing.assert_allclose(vmat, reference_vectors, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(wmat, reference_w, rtol=1e-06, atol=1e-07)
    reference_multiplexer = np.block([[um0, np.zeros((2, 2), dtype=complex)], [np.zeros((2, 2), dtype=complex), um1]])
    _assert_circuit_semantics(circuit, reference_multiplexer)

def test_qsc_r1_public_qsd_one_and_two_qubit_unitaries_preserve_semantics_s5_6():
    one_qubit = _random_unitary_s5(2, seed=31)
    two_qubit = _random_unitary_s5(4, seed=37)
    one_circuit = qs_decomposition(one_qubit)
    two_circuit = qs_decomposition(two_qubit)
    _assert_circuit_semantics(one_circuit, one_qubit)
    _assert_circuit_semantics(two_circuit, two_qubit)
    assert one_circuit.num_qubits == 1
    assert two_circuit.num_qubits == 2

def test_qsc_r1_public_qsd_three_qubit_complex_unitary_preserves_semantics_s5_7():
    unitary = _random_unitary_s5(8, seed=41)
    circuit = qs_decomposition(unitary)
    assert circuit.num_qubits == 3
    _assert_circuit_semantics(circuit, unitary)

def test_qsc_r1_public_qsd_identity_has_exact_identity_semantics_s5_8():
    identity = np.eye(8, dtype=complex)
    circuit = qs_decomposition(identity)
    assert circuit.num_qubits == 3
    assert circuit.num_clbits == 0
    assert len(circuit.data) == 0
    _assert_circuit_semantics(circuit, identity)

def test_qsc_r1_public_qsd_honors_deprecated_optimization_arguments_s5_9():
    unitary = _random_unitary_s5(2, seed=43)
    with pytest.warns(DeprecationWarning) as records:
        circuit = qs_decomposition(unitary, opt_a1=True, opt_a2=True)
    messages = [str(record.message) for record in records]
    assert any(('opt_a1' in message for message in messages))
    assert any(('opt_a2' in message for message in messages))
    _assert_circuit_semantics(circuit, unitary)

def test_qsc_r1_public_qsd_custom_decomposer_warns_and_preserves_matrix_s5_10():
    unitary = _random_unitary_s5(2, seed=47)

    def custom_one_qubit_decomposer(matrix):
        circuit = QuantumCircuit(1)
        circuit.unitary(matrix, [0])
        return circuit
    with pytest.warns(DeprecationWarning, match='decomposer_1q'):
        circuit = qs_decomposition(unitary, decomposer_1q=custom_one_qubit_decomposer)
    _assert_circuit_semantics(circuit, unitary)

def test_qsc_r1_public_qsd_accepts_documented_decomposer_instances_s5_11():
    unitary = _random_unitary_s5(2, seed=53)
    decomposer = OneQubitEulerDecomposer()
    with warnings.catch_warnings(record=True) as records:
        warnings.simplefilter('always')
        circuit = qs_decomposition(unitary, decomposer_1q=decomposer)
    assert not any(('decomposer_1q' in str(record.message) for record in records))
    _assert_circuit_semantics(circuit, unitary)
    two_qubit_unitary = _random_unitary_s5(4, seed=59)
    two_qubit_decomposer = TwoQubitBasisDecomposer(CXGate())
    with warnings.catch_warnings(record=True) as records:
        warnings.simplefilter('always')
        two_qubit_circuit = qs_decomposition(two_qubit_unitary, decomposer_2q=two_qubit_decomposer)
    assert not any(('decomposer_2q' in str(record.message) for record in records))
    _assert_circuit_semantics(two_qubit_circuit, two_qubit_unitary)

def test_qsc_r1_apply_a2_preserves_asymmetric_phase_rich_circuit_semantics_s5_12():
    circuit = QuantumCircuit(2)
    circuit.rz(0.37, 0)
    circuit.ry(0.73, 1)
    circuit.cx(0, 1)
    circuit.rz(-1.13, 1)
    circuit.cx(1, 0)
    circuit.p(0.41, 0)
    reference = Operator(circuit).data
    optimized = _apply_a2(circuit)
    assert optimized.num_qubits == 2
    assert all((instruction.operation.name != 'qsd2q' for instruction in optimized.data))
    _assert_circuit_semantics(optimized, reference)

def test_qsc_r1_apply_a2_handles_explicit_two_qubit_unitary_semantics_s5_13():
    unitary = _random_unitary_s5(4, seed=61)
    circuit = QuantumCircuit(2)
    circuit.append(UnitaryGate(unitary), [0, 1])
    reference = Operator(circuit).data
    optimized = _apply_a2(circuit)
    assert optimized.num_qubits == 2
    assert all((instruction.operation.name != 'qsd2q' for instruction in optimized.data))
    _assert_circuit_semantics(optimized, reference)

# === Segment 6 ===
import numpy as np
import scipy.linalg
from qiskit.quantum_info import Operator
from qiskit.synthesis.unitary.qsd import _demultiplex, _extract_multiplex_blocks, _get_ucrz, qs_decomposition

def _random_unitary_s6(dimension, seed=42):
    """Construct a generic complex unitary using a deterministic Ginibre/QR recipe."""
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(dimension, dimension)) + 1j * rng.normal(size=(dimension, dimension))
    q, r = np.linalg.qr(z)
    phases = np.diag(r) / np.abs(np.diag(r))
    return q * phases

def _pauli_transfer_s6(operator, reference):
    """Return normalized, real Heisenberg transfer coefficients."""
    dimension = operator.shape[0]
    one_qubit_paulis = (np.eye(2, dtype=complex), np.array([[0, 1], [1, 0]], dtype=complex), np.array([[0, -1j], [1j, 0]], dtype=complex), np.array([[1, 0], [0, -1]], dtype=complex))
    if dimension == 2:
        paulis = one_qubit_paulis
    else:
        paulis = []
        qubit_count = int(np.log2(dimension))
        for index, pauli in enumerate(one_qubit_paulis):
            matrix = np.array([[1.0 + 0j]])
            for qubit in range(qubit_count):
                matrix = np.kron(matrix, pauli if qubit == index else np.eye(2))
            paulis.append(matrix)
    return [[np.real(np.trace(reference.conj().T @ p @ operator @ q)) / dimension for q in paulis] for p in paulis]

def _assert_circuit_semantics_s6(circuit, reference, rtol=1e-06, atol=1e-07):
    """Compare standalone circuits up to global phase."""
    actual = Operator(circuit).data
    reference = np.asarray(reference, dtype=complex)
    dimension = reference.shape[0]
    np.testing.assert_allclose(actual.conj().T @ actual, np.eye(dimension), rtol=rtol, atol=atol)
    normalized_overlap = abs(np.trace(reference.conj().T @ actual)) / dimension
    np.testing.assert_allclose(normalized_overlap, 1.0, rtol=rtol, atol=atol)
    np.testing.assert_allclose(_pauli_transfer_s6(actual, reference), _pauli_transfer_s6(reference, reference), rtol=rtol, atol=atol)

def test_qsc_r1_public_qsd_one_and_two_qubit_unitaries_preserve_semantics_s6_1():
    one_qubit = _random_unitary_s6(2, seed=31)
    two_qubit = _random_unitary_s6(4, seed=37)
    one_circuit = qs_decomposition(one_qubit)
    two_circuit = qs_decomposition(two_qubit)
    _assert_circuit_semantics_s6(one_circuit, one_qubit)
    _assert_circuit_semantics_s6(two_circuit, two_qubit)
    assert one_circuit.num_qubits == 1
    assert two_circuit.num_qubits == 2

def test_qsc_r1_public_qsd_three_qubit_complex_unitary_preserves_semantics_s6_2():
    unitary = _random_unitary_s6(8, seed=41)
    circuit = qs_decomposition(unitary)
    assert circuit.num_qubits == 3
    _assert_circuit_semantics_s6(circuit, unitary)

# === Segment 7 ===
import warnings
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit
from qiskit.circuit.library import UnitaryGate
from qiskit.quantum_info import Operator
from qiskit.synthesis.unitary.qsd import _apply_a2, qs_decomposition

def _random_unitary_s7(rng, dim):
    """Construct a deterministic generic complex unitary."""
    matrix = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    q, r = np.linalg.qr(matrix)
    phase = np.diag(r) / np.abs(np.diag(r))
    return q * phase

def _pauli_string(label):
    """Return a two-qubit Pauli matrix for a label such as 'IY' or 'XY'."""
    matrices = {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}
    return np.kron(matrices[label[0]], matrices[label[1]])

def _assert_circuit_equivalent(circuit, reference, atol=2e-07):
    """Assert equivalence up to global phase using gauge-invariant observables."""
    actual = Operator(circuit).data
    reference = np.asarray(reference, dtype=complex)
    dim = reference.shape[0]
    overlap = np.trace(actual.conj().T @ reference) / dim
    np.testing.assert_allclose(np.abs(overlap), 1.0, rtol=1e-06, atol=atol)
    labels = ['II', 'IX', 'IY', 'IZ', 'XI', 'XX', 'XY', 'XZ', 'YI', 'YX', 'YY', 'YZ', 'ZI', 'ZX', 'ZY', 'ZZ']
    for left in labels:
        p = _pauli_string(left)
        for right in labels:
            q = _pauli_string(right)
            expected = np.real(np.trace(reference.conj().T @ p @ reference @ q)) / dim
            observed = np.real(np.trace(actual.conj().T @ p @ actual @ q)) / dim
            np.testing.assert_allclose(observed, expected, rtol=2e-06, atol=atol)
    plus_i = np.array([1, 1j], dtype=complex) / np.sqrt(2)
    plus = np.array([1, 1], dtype=complex) / np.sqrt(2)
    state = np.kron(plus_i, plus)
    actual_state = actual @ state
    reference_state = reference @ state
    np.testing.assert_allclose(np.outer(actual_state, actual_state.conj()), np.outer(reference_state, reference_state.conj()), rtol=2e-06, atol=atol)

def test_qsc_r2_identity_uses_python_identity_fast_path_s7_1():
    """An identity bypasses synthesis when the Python implementation is selected."""
    custom_two_qubit_decomposer = lambda matrix: QuantumCircuit(2)
    with pytest.warns(DeprecationWarning):
        circuit = qs_decomposition(np.eye(2, dtype=complex), decomposer_2q=custom_two_qubit_decomposer)
    assert circuit.num_qubits == 1
    assert len(circuit.data) == 0
    np.testing.assert_allclose(Operator(circuit).data, np.eye(2, dtype=complex), rtol=0, atol=1e-12)

def test_qsc_r2_apply_a2_replaces_multiple_qsd2q_gates_preserving_action_s7_2():
    """A2 replaces multiple qsd2q gates while preserving the circuit's action."""
    rng = np.random.default_rng(42)
    first = _random_unitary_s7(rng, 4)
    second = _random_unitary_s7(rng, 4)

    def qsd2q_gate(matrix):
        inner = QuantumCircuit(2, name='qsd2q')
        inner.append(UnitaryGate(matrix), [0, 1])
        return inner.to_gate()
    circuit = QuantumCircuit(2)
    circuit.append(qsd2q_gate(first), [0, 1])
    circuit.append(qsd2q_gate(second), [0, 1])
    reference = second @ first
    result = _apply_a2(circuit)
    assert result.num_qubits == 2
    assert len(result.data) > 0
    assert all((instruction.operation.name != 'qsd2q' for instruction in result.data))
    _assert_circuit_equivalent(result, reference, atol=3e-07)

# === Segment 8 ===
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit
from qiskit.quantum_info import Operator
from qiskit.synthesis.unitary.qsd import qs_decomposition

def _random_unitary_s8(rng, dim):
    """Construct a deterministic generic complex unitary."""
    matrix = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    q, r = np.linalg.qr(matrix)
    phase = np.diag(r) / np.abs(np.diag(r))
    return q * phase

def _single_qubit_paulis():
    return {'I': np.eye(2, dtype=complex), 'X': np.array([[0, 1], [1, 0]], dtype=complex), 'Y': np.array([[0, -1j], [1j, 0]], dtype=complex), 'Z': np.array([[1, 0], [0, -1]], dtype=complex)}

def _pauli_string_s8(label):
    """Return the Pauli matrix for a label such as 'IY' (any number of letters)."""
    mats = _single_qubit_paulis()
    out = np.array([[1]], dtype=complex)
    for char in label:
        out = np.kron(out, mats[char])
    return out

def _all_pauli_labels(num_qubits):
    """All Pauli labels acting on ``num_qubits`` qubits."""
    labels = ['']
    for _ in range(num_qubits):
        labels = [prefix + char for prefix in labels for char in 'IXYZ']
    return labels

def _plus_i_state(num_qubits):
    """Tensor product of |+i> states on ``num_qubits`` qubits."""
    plus_i = np.array([1, 1j], dtype=complex) / np.sqrt(2)
    state = np.array([1], dtype=complex)
    for _ in range(num_qubits):
        state = np.kron(state, plus_i)
    return state

def _assert_circuit_equivalent_s8(circuit, reference, atol=2e-07):
    """Assert equivalence up to global phase using gauge-invariant observables."""
    actual = Operator(circuit).data
    reference = np.asarray(reference, dtype=complex)
    dim = reference.shape[0]
    num_qubits = int(round(np.log2(dim)))
    assert actual.shape == reference.shape
    overlap = np.trace(actual.conj().T @ reference) / dim
    np.testing.assert_allclose(np.abs(overlap), 1.0, rtol=1e-06, atol=atol)
    labels = _all_pauli_labels(num_qubits)
    for left in labels:
        p = _pauli_string_s8(left)
        for right in labels:
            q = _pauli_string_s8(right)
            expected = np.real(np.trace(reference.conj().T @ p @ reference @ q)) / dim
            observed = np.real(np.trace(actual.conj().T @ p @ actual @ q)) / dim
            np.testing.assert_allclose(observed, expected, rtol=2e-06, atol=atol)
    state = _plus_i_state(num_qubits)
    actual_state = actual @ state
    reference_state = reference @ state
    np.testing.assert_allclose(np.outer(actual_state, actual_state.conj()), np.outer(reference_state, reference_state.conj()), rtol=2e-06, atol=atol)

def test_qsc_r2_one_qubit_python_path_uses_default_euler_decomposer_s8_1():
    """The Python 2x2 path instantiates the default one-qubit decomposer."""
    rng = np.random.default_rng(42)
    unitary = _random_unitary_s8(rng, 2)
    custom_two_qubit_decomposer = lambda matrix: QuantumCircuit(2)
    with pytest.warns(DeprecationWarning):
        circuit = qs_decomposition(unitary, decomposer_2q=custom_two_qubit_decomposer)
    assert circuit.num_qubits == 1
    assert len(circuit.data) > 0
    assert all((instruction.operation.num_qubits == 1 for instruction in circuit.data))
    _assert_circuit_equivalent_s8(circuit, unitary)

def test_qsc_r2_nested_four_qubit_a2_uses_opaque_two_qubit_gate_s8_2():
    """At positive recursion depth, A2 wraps a 4x4 unitary as a single opaque gate."""
    rng = np.random.default_rng(42)
    unitary = _random_unitary_s8(rng, 4)
    custom_one_qubit_decomposer = lambda matrix: QuantumCircuit(1)
    with pytest.warns(DeprecationWarning):
        circuit = qs_decomposition(unitary, opt_a2=True, decomposer_1q=custom_one_qubit_decomposer, _depth=1)
    assert circuit.num_qubits == 2
    assert len(circuit.data) == 1
    operation = circuit.data[0].operation
    assert operation.num_qubits == 2
    assert operation.name in {'qsd2q', 'unitary'}
    _assert_circuit_equivalent_s8(circuit, unitary)

def test_qsc_r2_eight_qubit_automatic_a2_detection_finds_block_diagonal_input_s8_3():
    """Automatic A2 detection recognizes a block-diagonal three-qubit unitary."""
    rng = np.random.default_rng(42)
    block = _random_unitary_s8(rng, 4)
    unitary = np.kron(block, np.eye(2, dtype=complex))
    custom_one_qubit_decomposer = lambda matrix: QuantumCircuit(1)
    with pytest.warns(DeprecationWarning):
        circuit = qs_decomposition(unitary, decomposer_1q=custom_one_qubit_decomposer)
    assert circuit.num_qubits == 3
    assert len(circuit.data) > 0
    _assert_circuit_equivalent_s8(circuit, unitary)

def test_qsc_r2_explicitly_disabled_a2_uses_demultiplexer_s8_4():
    """Disabling A2 takes the direct demultiplexing path for block-diagonal input."""
    rng = np.random.default_rng(42)
    block = _random_unitary_s8(rng, 4)
    unitary = np.kron(block, np.eye(2, dtype=complex))
    custom_one_qubit_decomposer = lambda matrix: QuantumCircuit(1)
    with pytest.warns(DeprecationWarning):
        circuit = qs_decomposition(unitary, opt_a2=False, decomposer_1q=custom_one_qubit_decomposer)
    assert circuit.num_qubits == 3
    assert len(circuit.data) > 0
    _assert_circuit_equivalent_s8(circuit, unitary)

def test_qsc_r2_identity_uses_python_identity_fast_path_s8_5():
    """An identity bypasses synthesis when the Python implementation is selected."""
    custom_two_qubit_decomposer = lambda matrix: QuantumCircuit(2)
    with pytest.warns(DeprecationWarning):
        circuit = qs_decomposition(np.eye(2, dtype=complex), decomposer_2q=custom_two_qubit_decomposer)
    assert circuit.num_qubits == 1
    assert len(circuit.data) == 0
    actual = Operator(circuit).data
    dim = 2
    np.testing.assert_allclose(np.abs(np.trace(actual.conj().T)) / dim, 1.0, rtol=1e-06, atol=1e-12)
    np.testing.assert_allclose(actual.conj().T @ actual, np.eye(dim, dtype=complex), rtol=0, atol=1e-12)
    np.testing.assert_allclose(actual, actual[0, 0] * np.eye(dim, dtype=complex), rtol=0, atol=1e-12)
