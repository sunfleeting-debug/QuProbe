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
