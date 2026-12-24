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
from qiskit.circuit.library import CXGate, UCRZGate, UnitaryGate
from qiskit.quantum_info import Operator
from qiskit.synthesis.one_qubit import OneQubitEulerDecomposer
from qiskit.synthesis.two_qubit import TwoQubitBasisDecomposer
from qiskit.synthesis.unitary.qsd import _apply_a2, _block_zxz_decomp, _closest_unitary, _demultiplex, _extract_multiplex_blocks, _get_ucrz, _off_diagonals_are_zero, qs_decomposition

def _generic_unitary(dim, seed):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    q, r = np.linalg.qr(z)
    phases = np.diag(r) / np.abs(np.diag(r))
    return q @ np.diag(phases)

def _pauli_transfer_fidelity(reference, actual):
    paulis = []
    for label in ('XI', 'YI', 'ZI', 'IX', 'IY', 'IZ', 'XY', 'YX'):
        matrices = []
        for char in label:
            if char == 'I':
                matrices.append(np.eye(2, dtype=complex))
            elif char == 'X':
                matrices.append(np.array([[0, 1], [1, 0]], dtype=complex))
            elif char == 'Y':
                matrices.append(np.array([[0, -1j], [1j, 0]], dtype=complex))
            else:
                matrices.append(np.array([[1, 0], [0, -1]], dtype=complex))
        paulis.append(np.kron(matrices[0], matrices[1]))
    for pauli in paulis:
        for q_pauli in paulis:
            expected = np.real(np.trace(reference.conj().T @ pauli @ reference @ q_pauli))
            observed = np.real(np.trace(actual.conj().T @ pauli @ actual @ q_pauli))
            np.testing.assert_allclose(observed, expected, rtol=1e-06, atol=1e-07)

def _assert_equivalent_circuit(reference, circuit):
    actual = Operator(circuit).data
    np.testing.assert_allclose(actual.conj().T @ actual, np.eye(actual.shape[0]), atol=1e-07)
    overlap = abs(np.trace(reference.conj().T @ actual)) / reference.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)
    _pauli_transfer_fidelity(reference, actual)

def test_qsc_r1_closest_unitary_matches_polar_svd_for_general_complex_matrix_s5_1():
    rng = np.random.default_rng(42)
    matrix = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    left, _, right_h = scipy.linalg.svd(matrix)
    expected = left @ right_h
    observed = _closest_unitary(matrix)
    np.testing.assert_allclose(observed, expected, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(observed.conj().T @ observed, np.eye(4), rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(observed @ observed.conj().T, np.eye(4), atol=1e-10)
    assert not np.allclose(observed, matrix)
    assert not np.allclose(observed, matrix.T)

def test_qsc_r1_block_zxz_decomposition_matches_first_principles_svd_formulas_s5_2():
    unitary = _generic_unitary(8, 42)
    a1, a2, b, c = _block_zxz_decomp(unitary)
    half = 4
    x = unitary[:half, :half]
    y = unitary[:half, half:]
    u21 = unitary[half:, :half]
    u22 = unitary[half:, half:]
    vx, singular_x, wx_dg = scipy.linalg.svd(x)
    vy, singular_y, wy_dg = scipy.linalg.svd(y)
    sx = vx @ np.diag(singular_x) @ vx.conj().T
    sy = vy @ np.diag(singular_y) @ vy.conj().T
    ux = vx @ wx_dg
    uy = vy @ wy_dg
    c_dg = 1j * uy.conj().T @ ux
    expected_a1 = (sx + 1j * sy) @ ux
    expected_a2 = u21 + u22 @ (1j * (uy.conj().T @ ux))
    expected_b = 2 * (expected_a1.conj().T @ x) - np.eye(half)
    expected_c = c_dg.conj().T
    np.testing.assert_allclose(a1, expected_a1, rtol=1e-09, atol=1e-09)
    np.testing.assert_allclose(a2, expected_a2, rtol=1e-09, atol=1e-09)
    np.testing.assert_allclose(b, expected_b, rtol=1e-09, atol=1e-09)
    np.testing.assert_allclose(c, expected_c, rtol=1e-09, atol=1e-09)
    assert not np.allclose(a1, a1.T)
    assert not np.allclose(a2, a2.conj().T)
    np.testing.assert_allclose(c.conj().T, c_dg, rtol=1e-09, atol=1e-09)

def test_qsc_r1_off_diagonals_are_zero_honors_absolute_tolerance_contract_s5_3():
    zero = np.zeros((2, 2), dtype=complex)
    almost_zero = np.array([[0, 1e-13], [0, 0]], dtype=complex)
    nonzero = np.array([[0, 1e-08], [0, 0]], dtype=complex)
    assert _off_diagonals_are_zero(zero, zero)
    assert _off_diagonals_are_zero(almost_zero, almost_zero)
    assert not _off_diagonals_are_zero(nonzero, zero)
    assert not _off_diagonals_are_zero(zero, nonzero)
    assert not _off_diagonals_are_zero(nonzero, nonzero)

def test_qsc_r1_demultiplex_nonhermitian_branch_matches_complex_schur_reference_s5_4():
    um0 = _generic_unitary(2, 11)
    um1 = _generic_unitary(2, 12)
    circuit, vmat, wmat = _demultiplex(um0, um1, opt_a1=True, opt_a2=False, _vw_type='only_w')
    eigenvalues, expected_v = scipy.linalg.schur(um0 @ um1.T.conjugate(), output='complex')
    expected_eigenvalues = eigenvalues.diagonal()
    expected_dvals = np.emath.sqrt(expected_eigenvalues)
    expected_w = np.diag(expected_dvals) @ expected_v.conj().T @ um1
    np.testing.assert_allclose(vmat, expected_v, rtol=1e-09, atol=1e-09)
    np.testing.assert_allclose(wmat, expected_w, rtol=1e-09, atol=1e-09)
    assert not np.allclose(vmat, vmat.T)
    assert not np.allclose(wmat, wmat.conj().T)
    actual_operator = Operator(circuit).data
    np.testing.assert_allclose(actual_operator.conj().T @ actual_operator, np.eye(4), atol=1e-08)

def test_qsc_r1_qs_decomposition_identity_has_exact_three_qubit_identity_semantics_s5_5():
    circuit = qs_decomposition(np.eye(8, dtype=complex))
    assert circuit.num_qubits == 3
    assert circuit.num_clbits == 0
    assert len(circuit.data) == 0
    np.testing.assert_allclose(Operator(circuit).data, np.eye(8), atol=1e-12)

def test_qsc_r1_qs_decomposition_custom_decomposer_warns_and_preserves_two_qubit_action_s5_6():
    unitary = _generic_unitary(4, 21)

    def custom_two_qubit_decomposer(matrix):
        decomposition = QuantumCircuit(2)
        decomposition.append(UnitaryGate(matrix), [0, 1])
        return decomposition
    with pytest.warns(DeprecationWarning, match='decomposer_2q'):
        circuit = qs_decomposition(unitary, decomposer_2q=custom_two_qubit_decomposer)
    _assert_equivalent_circuit(unitary, circuit)
    np.testing.assert_allclose(Operator(circuit).data, unitary, rtol=1e-07, atol=1e-08)

def test_qsc_r1_apply_a2_with_no_qsd2q_operations_preserves_circuit_action_s5_7():
    circuit = QuantumCircuit(2)
    circuit.h(0)
    circuit.cx(0, 1)
    circuit.rz(0.37, 1)
    reference = Operator(circuit).data.copy()
    optimized = _apply_a2(circuit)
    actual = Operator(optimized).data
    overlap = abs(np.trace(reference.conj().T @ actual)) / 4
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(actual.conj().T @ actual, np.eye(4), atol=1e-08)

def test_qsc_r1_apply_a2_with_single_qsd2q_operation_preserves_exact_two_qubit_gate_s5_8():
    unitary = _generic_unitary(4, 31)
    gate = UnitaryGate(unitary)
    gate.name = 'qsd2q'
    circuit = QuantumCircuit(2)
    circuit.append(gate, [0, 1])
    optimized = _apply_a2(circuit)
    actual = Operator(optimized).data
    np.testing.assert_allclose(actual, unitary, rtol=1e-07, atol=1e-08)
    assert np.max(np.abs(actual.imag)) > 0.1

def test_qsc_r1_apply_a2_with_multiple_qsd2q_operations_preserves_total_action_s5_9():
    first = _generic_unitary(4, 41)
    second = _generic_unitary(4, 42)
    first_gate = UnitaryGate(first)
    second_gate = UnitaryGate(second)
    first_gate.name = 'qsd2q'
    second_gate.name = 'qsd2q'
    circuit = QuantumCircuit(2)
    circuit.append(first_gate, [0, 1])
    circuit.append(second_gate, [0, 1])
    reference = second @ first
    optimized = _apply_a2(circuit)
    actual = Operator(optimized).data
    overlap = abs(np.trace(reference.conj().T @ actual)) / 4
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(actual.conj().T @ actual, np.eye(4), atol=1e-08)
    _pauli_transfer_fidelity(reference, actual)

# === Segment 6 ===
import numpy as np
import pytest
from qiskit.quantum_info import Operator
from qiskit.synthesis.unitary.qsd import qs_decomposition

def _random_complex_unitary(rng, dim):
    """Construct a generic complex unitary with entry-dependent phases."""
    ginibre = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    q, r = np.linalg.qr(ginibre)
    diagonal = np.diag(r)
    phases = diagonal / np.abs(diagonal)
    unitary = q @ np.diag(phases)
    np.testing.assert_allclose(unitary.conj().T @ unitary, np.eye(dim), atol=1e-12)
    return unitary

def _assert_circuit_matches(circuit, reference):
    """Compare standalone circuits modulo global phase and via their Pauli transfer maps."""
    actual = Operator(circuit).data
    dim = reference.shape[0]
    np.testing.assert_allclose(actual.shape, reference.shape)
    normalized_overlap = np.trace(reference.conj().T @ actual) / dim
    np.testing.assert_allclose(abs(normalized_overlap), 1.0, rtol=1e-06, atol=1e-07)
    paulis = (np.array([[0, 1], [1, 0]], dtype=complex), np.array([[0, -1j], [1j, 0]], dtype=complex), np.array([[1, 0], [0, -1]], dtype=complex))
    expected_ptm = []
    actual_ptm = []
    for p in paulis:
        for q in paulis:
            expected_ptm.append(np.real(np.trace(reference.conj().T @ p @ reference @ q)))
            actual_ptm.append(np.real(np.trace(actual.conj().T @ p @ actual @ q)))
    np.testing.assert_allclose(actual_ptm, expected_ptm, rtol=1e-06, atol=1e-07)

def _block_diagonal_eight_qubit_unitary(rng):
    """Build a generic unitary diagonal in the most-significant control qubit."""
    upper = _random_complex_unitary(rng, 2)
    lower = _random_complex_unitary(rng, 2)
    unitary = np.zeros((8, 8), dtype=complex)
    unitary[:4, :4] = np.kron(upper, np.eye(2))
    unitary[4:, 4:] = np.kron(lower, np.eye(2))
    np.testing.assert_allclose(unitary.conj().T @ unitary, np.eye(8), rtol=1e-06, atol=1e-07)
    return unitary

def test_qsc_r2_identity_uses_python_fallback_identity_branch_s6_1():
    """The arbitrary-callable compatibility path must return an exact empty identity circuit."""
    identity = np.eye(8, dtype=complex)

    def unexpected_decomposer(_):
        raise AssertionError('The one-qubit decomposer must not be called for the identity')
    with pytest.warns(DeprecationWarning, match='not an instance'):
        circuit = qs_decomposition(identity, decomposer_1q=unexpected_decomposer)
    assert circuit.num_qubits == 3
    assert len(circuit.data) == 0
    np.testing.assert_allclose(Operator(circuit).data, identity, rtol=0, atol=1e-12)

# === Segment 7 ===
import itertools
import numpy as np
import pytest
from qiskit.quantum_info import Operator
from qiskit.synthesis.unitary.qsd import qs_decomposition

def _random_complex_unitary_s7(rng, dim):
    """Construct a generic complex unitary with entry-dependent phases."""
    ginibre = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    q, r = np.linalg.qr(ginibre)
    diagonal = np.diag(r)
    phases = diagonal / np.abs(diagonal)
    unitary = q @ np.diag(phases)
    np.testing.assert_allclose(unitary.conj().T @ unitary, np.eye(dim), atol=1e-12)
    return unitary

def _pauli_string_basis(dim):
    """Return a basis of non-identity generalized Pauli operators for ``dim``."""
    num_qubits = int(round(np.log2(dim)))
    assert 2 ** num_qubits == dim
    one_qubit_paulis = (np.array([[0, 1], [1, 0]], dtype=complex), np.array([[0, -1j], [1j, 0]], dtype=complex), np.array([[1, 0], [0, -1]], dtype=complex))
    basis = []
    for factors in itertools.product(one_qubit_paulis, repeat=num_qubits):
        operator = np.array([[1]], dtype=complex)
        for factor in factors:
            operator = np.kron(operator, factor)
        basis.append(operator)
    return basis

def _assert_circuit_matches_s7(circuit, reference):
    """Compare standalone circuits modulo global phase and via Pauli transfer maps."""
    actual = Operator(circuit).data
    dim = reference.shape[0]
    np.testing.assert_allclose(actual.shape, reference.shape)
    normalized_overlap = np.trace(reference.conj().T @ actual) / dim
    np.testing.assert_allclose(abs(normalized_overlap), 1.0, rtol=1e-06, atol=1e-07)
    paulis = _pauli_string_basis(dim)
    expected_ptm = []
    actual_ptm = []
    for p in paulis:
        for q in paulis:
            expected_ptm.append(np.real(np.trace(reference.conj().T @ p @ reference @ q)))
            actual_ptm.append(np.real(np.trace(actual.conj().T @ p @ actual @ q)))
    np.testing.assert_allclose(actual_ptm, expected_ptm, rtol=1e-06, atol=1e-07)

def _block_diagonal_eight_qubit_unitary_s7(rng):
    """Build a generic unitary diagonal in the most-significant control qubit."""
    upper = _random_complex_unitary_s7(rng, 2)
    lower = _random_complex_unitary_s7(rng, 2)
    unitary = np.zeros((8, 8), dtype=complex)
    unitary[:4, :4] = np.kron(upper, np.eye(2))
    unitary[4:, 4:] = np.kron(lower, np.eye(2))
    np.testing.assert_allclose(unitary.conj().T @ unitary, np.eye(8), rtol=1e-06, atol=1e-07)
    return unitary

def test_qsc_r2_two_qubit_default_one_qubit_decomposer_s7_1():
    """A generic one-qubit unitary must be decomposed by the default Euler decomposer."""
    rng = np.random.default_rng(42)
    unitary = _random_complex_unitary_s7(rng, 2)
    circuit = qs_decomposition(unitary, decomposer_1q=None)
    assert circuit.num_qubits == 1
    assert len(circuit.data) > 0
    _assert_circuit_matches_s7(circuit, unitary)

def test_qsc_r2_nested_four_qubit_uses_opt_a2_unitary_wrapper_s7_2():
    """At positive recursion depth, the A.2 path may retain a four-qubit unitary wrapper."""
    rng = np.random.default_rng(42)
    unitary = _random_complex_unitary_s7(rng, 4)

    def unexpected_decomposer(_):
        raise AssertionError('The one-qubit compatibility callback is irrelevant for this branch')
    with pytest.warns(DeprecationWarning, match='not an instance'):
        circuit = qs_decomposition(unitary, opt_a2=True, decomposer_1q=unexpected_decomposer, _depth=1)
    assert circuit.num_qubits == 2
    assert len(circuit.data) == 1
    assert circuit.data[0].operation.num_qubits == 2
    _assert_circuit_matches_s7(circuit, unitary)

def test_qsc_r2_auto_detects_block_diagonal_multiplexor_s7_3():
    """Automatic A.2 detection must recognize zero multiplexor off-diagonal blocks."""
    rng = np.random.default_rng(42)
    unitary = _block_diagonal_eight_qubit_unitary_s7(rng)

    def unexpected_decomposer(_):
        raise AssertionError('The compatibility callback must not affect multiplexor detection')
    with pytest.warns(DeprecationWarning, match='not an instance'):
        circuit = qs_decomposition(unitary, decomposer_1q=unexpected_decomposer)
    assert circuit.num_qubits == 3
    assert len(circuit.data) > 0
    _assert_circuit_matches_s7(circuit, unitary)

def test_qsc_r2_explicit_opt_a2_false_uses_demultiplexor_s7_4():
    """Explicitly disabling A.2 must select the multiplexor demultiplexing implementation."""
    rng = np.random.default_rng(42)
    unitary = _block_diagonal_eight_qubit_unitary_s7(rng)

    def unexpected_decomposer(_):
        raise AssertionError('The compatibility callback must not affect explicit A.2 handling')
    with pytest.warns(DeprecationWarning, match='not an instance'):
        circuit = qs_decomposition(unitary, opt_a2=False, decomposer_1q=unexpected_decomposer)
    assert circuit.num_qubits == 3
    assert len(circuit.data) > 0
    _assert_circuit_matches_s7(circuit, unitary)
