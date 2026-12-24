# === Segment 0 ===
import warnings
import numpy as np
import pytest
from scipy.stats import unitary_group
from qiskit.circuit import QuantumCircuit
from qiskit.quantum_info import Operator
from qiskit.synthesis.unitary.qsd import _block_zxz_decomp, _closest_unitary, _extract_multiplex_blocks, _get_ucrz, _off_diagonals_are_zero, qs_decomposition

def _random_unitary(dim, seed):
    return unitary_group.rvs(dim, random_state=np.random.default_rng(seed))

def _assert_unitary(matrix, atol=1e-10):
    matrix = np.asarray(matrix, dtype=complex)
    np.testing.assert_allclose(matrix.conj().T @ matrix, np.eye(matrix.shape[0]), atol=atol, rtol=0)

def test_qs_decomposition_identity_and_single_qubit_unitaries_s0_1():
    assert qs_decomposition(np.eye(2)).size() == 0
    assert qs_decomposition(np.eye(4)).size() == 0
    for seed in (42, 43):
        unitary = _random_unitary(2, seed)
        circuit = qs_decomposition(unitary)
        np.testing.assert_allclose(Operator(circuit).data, unitary, atol=1e-10, rtol=0)

def test_qs_decomposition_two_qubit_unitaries_and_optimization_options_s0_2():
    unitary = _random_unitary(4, 42)
    for opt_a1, opt_a2 in ((False, False), (True, False), (False, True), (True, True)):
        circuit = qs_decomposition(unitary, opt_a1=opt_a1, opt_a2=opt_a2)
        _assert_unitary(Operator(circuit).data)
        np.testing.assert_allclose(Operator(circuit).data, unitary, atol=1e-08, rtol=0)

def test_qs_decomposition_three_qubit_general_unitary_s0_3():
    unitary = _random_unitary(8, 42)
    circuit = qs_decomposition(unitary, opt_a1=True, opt_a2=False)
    _assert_unitary(Operator(circuit).data)
    np.testing.assert_allclose(Operator(circuit).data, unitary, atol=1e-07, rtol=0)

def test_qs_decomposition_custom_one_qubit_decomposer_s0_4():
    unitary = _random_unitary(2, 57)
    calls = []

    def decomposer(matrix):
        calls.append(np.array(matrix, copy=True))
        return qs_decomposition(matrix)
    with pytest.warns(DeprecationWarning, match='decomposer_1q'):
        circuit = qs_decomposition(unitary, decomposer_1q=decomposer)
    assert len(calls) == 1
    np.testing.assert_allclose(calls[0], unitary, atol=1e-12, rtol=0)
    np.testing.assert_allclose(Operator(circuit).data, unitary, atol=1e-10, rtol=0)

def test_closest_unitary_is_unitary_and_is_polar_projection_s0_5():
    rng = np.random.default_rng(42)
    matrix = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    projected = _closest_unitary(matrix)
    _assert_unitary(projected, atol=1e-12)
    left, _, right_h = np.linalg.svd(matrix)
    expected = left @ right_h
    np.testing.assert_allclose(projected, expected, atol=1e-12, rtol=0)

def test_closest_unitary_preserves_already_unitary_matrix_s0_6():
    unitary = _random_unitary(4, 46)
    np.testing.assert_allclose(_closest_unitary(unitary), unitary, atol=1e-12, rtol=0)

def test_off_diagonal_zero_predicate_respects_tolerance_and_both_blocks_s0_7():
    zero = np.zeros((2, 2), dtype=complex)
    assert _off_diagonals_are_zero(zero, zero)
    near_zero = np.array([[5e-13, 0], [0, 0]], dtype=complex)
    assert _off_diagonals_are_zero(near_zero, zero)
    assert not _off_diagonals_are_zero(np.array([[2e-12, 0], [0, 0]]), zero)
    assert not _off_diagonals_are_zero(zero, np.array([[0.001, 0], [0, 0]]))

def test_block_zxz_decomposition_returns_unitary_factors_for_unitary_input_s0_8():
    unitary = _random_unitary(4, 49)
    a1, a2, b, c = _block_zxz_decomp(unitary)
    for factor in (a1, a2, b, c):
        assert factor.shape == (2, 2)
        _assert_unitary(factor, atol=1e-09)

def test_qs_decomposition_block_diagonal_unitary_uses_correct_result_s0_9():
    left = _random_unitary(2, 61)
    right = _random_unitary(2, 62)
    unitary = np.zeros((4, 4), dtype=complex)
    unitary[:2, :2] = left
    unitary[2:, 2:] = right
    circuit = qs_decomposition(unitary, opt_a2=False)
    np.testing.assert_allclose(Operator(circuit).data, unitary, atol=1e-08, rtol=0)

# === Segment 1 ===
import numpy as np
import pytest
from qiskit.quantum_info import Operator
from qiskit.synthesis.unitary.qsd import _extract_multiplex_blocks, _get_ucrz

def test_get_ucrz_is_unitary_and_omits_zero_angle_rotations_s1_1():
    angles = np.array([0.0, 0.31, -0.72, 0.0])
    circuit = _get_ucrz(3, angles, _vw_type='all')
    matrix = Operator(circuit).data
    assert circuit.num_qubits == 3
    np.testing.assert_allclose(matrix.conj().T @ matrix, np.eye(8), atol=1e-10)
    assert sum((item.operation.name == 'rz' for item in circuit.data)) == 4
    assert sum((item.operation.name == 'cx' for item in circuit.data)) == 4
    no_final_cx = _get_ucrz(3, np.zeros(4), _vw_type=None)
    assert no_final_cx.num_qubits == 3
    assert sum((item.operation.name == 'cx' for item in no_final_cx.data)) == 3
    zero_matrix = Operator(no_final_cx).data
    np.testing.assert_allclose(zero_matrix.conj().T @ zero_matrix, np.eye(8), atol=1e-10)

def test_get_ucrz_empty_and_single_angle_cases_s1_2():
    with pytest.raises(IndexError):
        _get_ucrz(1, np.array([0.4]), _vw_type='all')
    circuit = _get_ucrz(2, np.array([0.0, 0.4]), _vw_type='all')
    assert circuit.num_qubits == 2
    assert sum((item.operation.name == 'rz' for item in circuit.data)) == 2
    assert sum((item.operation.name == 'cx' for item in circuit.data)) == 2
    matrix = Operator(circuit).data
    np.testing.assert_allclose(matrix.conj().T @ matrix, np.eye(4), atol=1e-10)

# === Segment 2 ===
import numpy as np
from qiskit.synthesis.unitary.qsd import _extract_multiplex_blocks

def test_extract_multiplex_blocks_recovers_blocks_for_each_control_s2_1():
    rng = np.random.default_rng(42)
    blocks = [rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)) for _ in range(4)]
    matrix = np.block([[blocks[0], blocks[1]], [blocks[2], blocks[3]]])
    extracted = _extract_multiplex_blocks(matrix, 0)
    assert len(extracted) == 4
    unmatched = list(blocks)
    for actual in extracted:
        assert actual.shape == (4, 4)
        matches = [index for index, expected in enumerate(unmatched) if np.array_equal(actual, expected)]
        assert len(matches) == 1
        unmatched.pop(matches[0])
    assert not unmatched
    diagonal = np.diag(np.arange(8))
    for control in (0, 1, 2):
        extracted = _extract_multiplex_blocks(diagonal, control)
        assert len(extracted) == 4
        assert all((block.shape == (4, 4) for block in extracted))
        assert sum((np.count_nonzero(block) == 0 for block in extracted)) == 2
        diagonal_values = np.concatenate([np.diag(block) for block in extracted])
        np.testing.assert_array_equal(np.sort(diagonal_values[diagonal_values != 0]), np.arange(1, 8))

# === Segment 3 ===
import numpy as np
import pytest
from scipy.stats import unitary_group
from qiskit.circuit import QuantumCircuit
from qiskit.circuit.library import UnitaryGate
from qiskit.quantum_info import Operator
from qiskit.synthesis.unitary.qsd import _apply_a2, _block_zxz_decomp, _closest_unitary, _demultiplex, _extract_multiplex_blocks, _get_ucrz, _off_diagonals_are_zero, qs_decomposition

def _random_unitary_s3(dim, seed):
    return unitary_group.rvs(dim, random_state=np.random.default_rng(seed))

def _assert_unitary_s3(matrix, atol=1e-10):
    matrix = np.asarray(matrix, dtype=complex)
    np.testing.assert_allclose(matrix.conj().T @ matrix, np.eye(matrix.shape[0]), atol=atol, rtol=0)

def _assert_equal_up_to_global_phase(actual, expected, atol=1e-08):
    actual = np.asarray(actual, dtype=complex)
    expected = np.asarray(expected, dtype=complex)
    overlap = np.vdot(expected.ravel(), actual.ravel())
    assert abs(overlap) > 0
    phase = overlap / abs(overlap)
    np.testing.assert_allclose(actual, phase * expected, atol=atol, rtol=0)

@pytest.mark.parametrize('dim,seed', [(2, 11), (4, 12), (8, 13)])
@pytest.mark.parametrize('opt_a1,opt_a2', [(False, False), (True, False), (False, True), (True, True)])
def test_qs_decomposition_reconstructs_small_general_unitaries_s3_1(dim, seed, opt_a1, opt_a2):
    matrix = _random_unitary_s3(dim, seed)
    circuit = qs_decomposition(matrix, opt_a1=opt_a1, opt_a2=opt_a2)
    _assert_equal_up_to_global_phase(Operator(circuit).data, matrix)

def test_closest_unitary_projects_noisy_matrix_to_unitary_s3_2():
    unitary = _random_unitary_s3(4, 21)
    rng = np.random.default_rng(22)
    noisy = unitary + 0.08 * (rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)))
    projected = _closest_unitary(noisy)
    assert projected.shape == (4, 4)
    _assert_unitary_s3(projected, atol=1e-10)
    assert np.linalg.norm(projected - unitary) < np.linalg.norm(noisy - unitary)

def test_block_zxz_decomposition_returns_unitary_factors_and_reconstructs_s3_3():
    matrix = _random_unitary_s3(4, 41)
    factors = _block_zxz_decomp(matrix)
    assert len(factors) == 4
    assert all((np.asarray(factor).shape == (2, 2) for factor in factors))
    for factor in factors:
        _assert_unitary_s3(factor, atol=1e-09)

def test_apply_a2_preserves_circuit_operator_without_two_qubit_candidates_s3_4():
    circuit = QuantumCircuit(2)
    circuit.h(0)
    circuit.cx(0, 1)
    before = Operator(circuit).data
    optimized = _apply_a2(circuit)
    _assert_equal_up_to_global_phase(Operator(optimized).data, before)

def test_apply_a2_handles_a_single_two_qubit_unitary_s3_5():
    matrix = _random_unitary_s3(4, 71)
    circuit = QuantumCircuit(2)
    circuit.append(UnitaryGate(matrix), [0, 1])
    before = Operator(circuit).data
    optimized = _apply_a2(circuit)
    _assert_equal_up_to_global_phase(Operator(optimized).data, before)

# === Segment 4 ===
import numpy as np
import pytest
from scipy.stats import unitary_group
from qiskit.circuit import QuantumCircuit
from qiskit.quantum_info import Operator
from qiskit.synthesis.unitary.qsd import _apply_a2, _block_zxz_decomp, _closest_unitary, _demultiplex, _extract_multiplex_blocks, _get_ucrz, _off_diagonals_are_zero, qs_decomposition

def _random_unitary_s4(dim, seed):
    return unitary_group.rvs(dim, random_state=np.random.default_rng(seed))

def _assert_unitary_s4(matrix, atol=1e-10):
    matrix = np.asarray(matrix, dtype=complex)
    np.testing.assert_allclose(matrix.conj().T @ matrix, np.eye(matrix.shape[0]), atol=atol, rtol=0)

def _assert_equivalent_up_to_global_phase(actual, expected, atol=1e-08):
    actual = np.asarray(actual, dtype=complex)
    expected = np.asarray(expected, dtype=complex)
    overlap = np.vdot(expected.ravel(), actual.ravel())
    assert abs(overlap) > 0
    phase = overlap / abs(overlap)
    np.testing.assert_allclose(actual, phase * expected, atol=atol, rtol=0)

def test_qs_decomposition_recovers_one_two_and_three_qubit_unitaries_s4_1():
    for dim, seed in ((2, 11), (4, 12), (8, 13)):
        matrix = _random_unitary_s4(dim, seed)
        circuit = qs_decomposition(matrix)
        assert circuit.num_qubits == int(np.log2(dim))
        _assert_equivalent_up_to_global_phase(Operator(circuit).data, matrix)

def test_qs_decomposition_optimization_options_preserve_unitary_s4_2():
    matrix = _random_unitary_s4(8, 21)
    for opt_a1, opt_a2 in ((False, False), (True, False), (False, True), (True, True)):
        circuit = qs_decomposition(matrix, opt_a1=opt_a1, opt_a2=opt_a2)
        _assert_equivalent_up_to_global_phase(Operator(circuit).data, matrix)

def test_qs_decomposition_accepts_custom_one_qubit_decomposer_s4_3():
    matrix = _random_unitary_s4(4, 31)

    def decomposer(unitary):
        return QuantumCircuit(1)
    with pytest.warns(DeprecationWarning):
        circuit = qs_decomposition(matrix, decomposer_1q=decomposer)
    assert circuit.num_qubits == 2

def test_closest_unitary_projects_general_matrix_to_unitary_s4_4():
    matrix = _random_unitary_s4(4, 41) + 0.13 * np.arange(16).reshape(4, 4)
    result = _closest_unitary(matrix)
    assert result.shape == (4, 4)
    _assert_unitary_s4(result, atol=1e-09)

def test_block_zxz_decomposition_returns_unitary_factors_s4_5():
    matrix = _random_unitary_s4(4, 61)
    factors = _block_zxz_decomp(matrix)
    assert len(factors) == 4
    for factor in factors:
        assert factor.shape == (2, 2)
        _assert_unitary_s4(factor, atol=1e-08)

def test_demultiplex_hermitian_and_general_relative_products_s4_6():
    identity = np.eye(2, dtype=complex)
    z = np.diag([1.0, -1.0]).astype(complex)
    for left, right in ((identity, z), (_random_unitary_s4(2, 71), _random_unitary_s4(2, 72))):
        result = _demultiplex(left, right)
        assert isinstance(result, tuple) and len(result) == 3
        circuit, vmat, wmat = result
        assert circuit.num_qubits == 2
        _assert_unitary_s4(vmat, atol=1e-08)
        _assert_unitary_s4(wmat, atol=1e-08)

def test_apply_a2_preserves_two_qubit_circuit_unitary_s4_7():
    matrix = _random_unitary_s4(4, 81)
    circuit = QuantumCircuit(2)
    circuit.unitary(matrix, [0, 1])
    before = Operator(circuit).data
    result = _apply_a2(circuit)
    assert result.num_qubits == 2
    _assert_equivalent_up_to_global_phase(Operator(result).data, before, atol=1e-07)

def test_apply_a2_returns_circuit_without_two_qubit_unitary_s4_8():
    circuit = QuantumCircuit(2)
    circuit.h(0)
    circuit.cx(0, 1)
    result = _apply_a2(circuit)
    _assert_equivalent_up_to_global_phase(Operator(result).data, Operator(circuit).data, atol=1e-08)

# === Segment 5 ===
import numpy as np
import pytest
from scipy.linalg import block_diag
from scipy.stats import unitary_group
from qiskit.circuit import QuantumCircuit
from qiskit.circuit.library import UnitaryGate
from qiskit.quantum_info import Operator
from qiskit.synthesis.unitary.qsd import _apply_a2, _demultiplex, qs_decomposition

def _random_unitary_s5(dim, seed):
    return unitary_group.rvs(dim, random_state=np.random.default_rng(seed))

def _assert_implements(circuit, expected, atol=1e-08):
    np.testing.assert_allclose(Operator(circuit).data, expected, atol=atol, rtol=0)

@pytest.mark.parametrize(('opt_a1', 'opt_a2'), [(False, False), (True, False), (True, True), (None, None)])
def test_qs_decomposition_three_qubit_optimization_paths_s5_1(opt_a1, opt_a2):
    matrix = _random_unitary_s5(8, 42)
    circuit = qs_decomposition(matrix, opt_a1=opt_a1, opt_a2=opt_a2)
    assert circuit.num_qubits == 3
    _assert_implements(circuit, matrix)

def test_qs_decomposition_controlled_unitary_default_optimization_s5_2():
    lower = _random_unitary_s5(4, 43)
    upper = _random_unitary_s5(4, 44)
    matrix = block_diag(lower, upper)
    circuit = qs_decomposition(matrix)
    assert circuit.num_qubits == 3
    _assert_implements(circuit, matrix)

@pytest.mark.parametrize('dim', [2, 4])
def test_qs_decomposition_preserves_complex_global_phase_s5_3(dim):
    phase = np.exp(0.37j)
    matrix = phase * _random_unitary_s5(dim, 45 + dim)
    circuit = qs_decomposition(matrix)
    assert circuit.num_qubits == dim.bit_length() - 1
    _assert_implements(circuit, matrix)

@pytest.mark.parametrize('control', [0, 1])
def test_demultiplex_reconstructs_complex_controlled_unitary_s5_4(control):
    um0 = _random_unitary_s5(2, 51)
    um1 = _random_unitary_s5(2, 52)
    circuit, *remaining = _demultiplex(um0, um1, _ctrl_index=control)
    assert len(remaining) == 2
    if control == 1:
        expected = block_diag(um0, um1)
    else:
        zero = np.diag([1, 0])
        one = np.diag([0, 1])
        expected = np.kron(um0, zero) + np.kron(um1, one)
    _assert_implements(circuit, expected)

def test_apply_a2_without_two_qubit_unitaries_preserves_circuit_s5_5():
    circuit = QuantumCircuit(2)
    circuit.h(0)
    circuit.cx(0, 1)
    circuit.rz(0.31, 1)
    optimized = _apply_a2(circuit)
    assert optimized.count_ops().get('cx', 0) == 1
    _assert_implements(optimized, Operator(circuit).data)

def test_apply_a2_single_two_qubit_unitary_preserves_matrix_s5_6():
    matrix = _random_unitary_s5(4, 61)
    gate = UnitaryGate(matrix)
    gate.name = 'qsd2q'
    circuit = QuantumCircuit(2)
    circuit.append(gate, [0, 1])
    optimized = _apply_a2(circuit)
    assert len(optimized.data) == 1
    assert optimized.data[0].operation.name == 'Unitary'
    _assert_implements(optimized, matrix)

def test_apply_a2_rolls_diagonals_across_multiple_two_qubit_unitaries_s5_7():
    matrices = [_random_unitary_s5(4, seed) for seed in (71, 72, 73)]
    circuit = QuantumCircuit(2)
    for matrix in matrices:
        gate = UnitaryGate(matrix)
        gate.name = 'qsd2q'
        circuit.append(gate, [0, 1])
    optimized = _apply_a2(circuit)
    assert optimized.num_qubits == 2
    _assert_implements(optimized, matrices[2] @ matrices[1] @ matrices[0])

# === Segment 6 ===
import warnings
import numpy as np
import pytest
import scipy.linalg
from qiskit.circuit import QuantumCircuit
from qiskit.circuit.library import CXGate
from qiskit.quantum_info import Operator
from qiskit.synthesis.two_qubit import TwoQubitBasisDecomposer
from qiskit.synthesis.unitary.qsd import _apply_a2, _block_zxz_decomp, _closest_unitary, _extract_multiplex_blocks, _get_ucrz, _off_diagonals_are_zero, qs_decomposition

def _random_unitary_s6(dim, seed):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    q, r = np.linalg.qr(z)
    phases = np.diag(r) / np.abs(np.diag(r))
    return q * phases

def _assert_same_up_to_global_phase(actual, expected, atol=1e-07):
    actual = np.asarray(actual, dtype=complex)
    expected = np.asarray(expected, dtype=complex)
    overlap = np.trace(expected.conj().T @ actual)
    assert abs(overlap) > 0
    np.testing.assert_allclose(abs(overlap) / actual.shape[0], 1.0, rtol=1e-06, atol=atol)

def test_qsc_noobs_r1_closest_unitary_is_svd_polar_factor_s6_1():
    rng = np.random.default_rng(42)
    matrix = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    assert not np.allclose(matrix, matrix.conj().T)
    assert not np.allclose(matrix, matrix.T)
    actual = _closest_unitary(matrix)
    u, _, vh = scipy.linalg.svd(matrix)
    expected = u @ vh
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(actual.conj().T @ actual, np.eye(4), atol=1e-12)
    assert not np.allclose(actual, matrix)

def test_qsc_noobs_r1_extract_multiplex_blocks_matches_tensor_partition_s6_2():
    matrix = np.arange(64, dtype=float).reshape(8, 8) + 1j * np.arange(64, dtype=float).reshape(8, 8)[::-1]
    tensor = matrix.reshape((2,) * 6)
    for target in range(3):
        moved = np.moveaxis(tensor, target, 0)
        moved = np.moveaxis(moved, target + 3, 3)
        reference = moved.reshape(2, 4, 2, 4)
        blocks = _extract_multiplex_blocks(matrix, target)
        for block, expected in zip(blocks, (reference[0, :, 0, :], reference[1, :, 1, :], reference[0, :, 1, :], reference[1, :, 0, :])):
            np.testing.assert_array_equal(block, expected)

def test_qsc_noobs_r1_off_diagonal_zero_uses_both_blocks_and_tolerance_s6_3():
    zero = np.zeros((2, 2), dtype=complex)
    nonzero = np.array([[0, 0], [0, 2e-05]], dtype=complex)
    tiny = np.array([[0, 1e-08j], [0, 0]], dtype=complex)
    assert _off_diagonals_are_zero(zero, zero)
    assert not _off_diagonals_are_zero(nonzero, zero)
    assert not _off_diagonals_are_zero(zero, nonzero)
    assert _off_diagonals_are_zero(tiny, zero, atol=1e-07)
    assert not _off_diagonals_are_zero(tiny, zero, atol=1e-09)

def test_qsc_noobs_r1_block_zxz_returns_unitaries_for_generic_complex_input_s6_4():
    unitary = _random_unitary_s6(4, 120)
    a1, a2, b, c = _block_zxz_decomp(unitary)
    for matrix in (a1, a2, b, c):
        assert matrix.shape == (2, 2)
        np.testing.assert_allclose(matrix.conj().T @ matrix, np.eye(2), rtol=1e-06, atol=1e-07)
    assert any((np.max(np.abs(matrix.imag)) > 0.001 for matrix in (a1, a2, b, c)))
    assert not np.allclose(a1, a1.T)

def test_qsc_noobs_r1_qs_decomposition_reconstructs_generic_one_qubit_unitary_s6_5():
    unitary = _random_unitary_s6(2, 121)
    circuit = qs_decomposition(unitary)
    _assert_same_up_to_global_phase(Operator(circuit).data, unitary)

def test_qsc_noobs_r1_qs_decomposition_reconstructs_generic_two_qubit_unitary_s6_6():
    unitary = _random_unitary_s6(4, 122)
    circuit = qs_decomposition(unitary)
    _assert_same_up_to_global_phase(Operator(circuit).data, unitary)

def test_qsc_noobs_r1_qs_decomposition_warns_for_legacy_callable_s6_7():
    unitary = _random_unitary_s6(2, 124)

    def custom_decomposer(matrix):
        circuit = QuantumCircuit(1)
        circuit.unitary(matrix, [0])
        return circuit
    with pytest.warns(DeprecationWarning, match='decomposer_1q'):
        circuit = qs_decomposition(unitary, decomposer_1q=custom_decomposer)
    _assert_same_up_to_global_phase(Operator(circuit).data, unitary)

def test_qsc_noobs_r1_get_ucrz_has_expected_rotation_angles_and_structure_s6_8():
    angles = np.array([0.23, -0.41, 0.67, -0.89])
    circuit = _get_ucrz(3, angles)
    assert circuit.num_qubits == 3
    assert circuit.count_ops().get('rz', 0) == 4
    assert circuit.count_ops().get('cx', 0) == 3
    rz_angles = [float(instruction.operation.params[0]) for instruction in circuit.data if instruction.operation.name == 'rz']
    np.testing.assert_allclose(rz_angles, angles, rtol=1e-12, atol=1e-12)
    with_final_cx = _get_ucrz(3, angles, _vw_type='all')
    assert with_final_cx.count_ops().get('cx', 0) == 4
    assert with_final_cx.count_ops().get('rz', 0) == 4

def test_qsc_noobs_r1_apply_a2_preserves_circuit_unitary_s6_9():
    unitary = _random_unitary_s6(4, 125)
    circuit = QuantumCircuit(2)
    circuit.h(0)
    circuit.cx(0, 1)
    circuit.unitary(unitary, [0, 1])
    before = Operator(circuit).data
    optimized = _apply_a2(circuit)
    after = Operator(optimized).data
    _assert_same_up_to_global_phase(after, before)

# === Segment 7 ===
import numpy as np
from qiskit.circuit.library import CXGate
from qiskit.quantum_info import Operator
from qiskit.synthesis.two_qubit import TwoQubitBasisDecomposer
from qiskit.synthesis.unitary.qsd import _get_ucrz, qs_decomposition

def _random_unitary_s7(dim, seed):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    q, r = np.linalg.qr(z)
    return q * (np.diag(r) / np.abs(np.diag(r)))

def _assert_circuit_equivalent(circuit, reference):
    actual = Operator(circuit).data
    dim = reference.shape[0]
    assert actual.shape == reference.shape
    np.testing.assert_allclose(abs(np.trace(reference.conj().T @ actual)) / dim, 1.0, rtol=1e-06, atol=1e-07)
    x = np.array([[0, 1], [1, 0]], dtype=complex)
    y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    for pauli in (x, y):
        observable = np.kron(np.eye(dim // 2), pauli)
        actual_transfer = np.real(np.trace(actual.conj().T @ observable @ actual @ observable)) / dim
        reference_transfer = np.real(np.trace(reference.conj().T @ observable @ reference @ observable)) / dim
        np.testing.assert_allclose(actual_transfer, reference_transfer, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_get_ucrz_zero_angles_and_invalid_short_angles_s7_1():
    circuit = _get_ucrz(2, np.zeros(2))
    assert circuit.count_ops().get('rz', 0) == 0
    assert circuit.count_ops().get('cx', 0) == 1
    try:
        single = _get_ucrz(1, np.array([0.4]))
    except IndexError:
        pass
    else:
        assert single.num_qubits == 1
        expected = np.diag([np.exp(-0.2j), np.exp(0.2j)])
        _assert_circuit_equivalent(single, expected)

def test_qsc_noobs_r1_qs_decomposition_identity_and_custom_decomposer_s7_2():
    identity = np.eye(2, dtype=complex)
    circuit = qs_decomposition(identity)
    _assert_circuit_equivalent(circuit, identity)
    assert circuit.num_qubits == 1
    assert circuit.size() == 0
    unitary = _random_unitary_s7(4, 123)
    decomposer = TwoQubitBasisDecomposer(CXGate())
    custom = qs_decomposition(unitary, decomposer_2q=decomposer)
    _assert_circuit_equivalent(custom, unitary)

# === Segment 8 ===
import warnings
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit
from qiskit.quantum_info import Operator
from qiskit.synthesis.unitary.qsd import _demultiplex, qs_decomposition

def _fixed_rng_unitary(seed, dim):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    q, r = np.linalg.qr(z)
    phases = np.diag(r) / np.abs(np.diag(r))
    return q * phases

def test_qsc_noobs_r2_demultiplex_only_w_and_only_v_paths_s8_1():
    u0 = _fixed_rng_unitary(42, 2)
    u1 = _fixed_rng_unitary(43, 2)
    for vw_type in ('only_w', 'only_v'):
        circuit, vmat, wmat = _demultiplex(u0, u1, opt_a1=True, opt_a2=False, _vw_type=vw_type)
        assert circuit.num_qubits == 2
        assert len(circuit.data) > 0
        assert np.allclose(vmat.conj().T @ vmat, np.eye(2), atol=1e-07)
        assert np.allclose(wmat.conj().T @ wmat, np.eye(2), atol=1e-07)
        product = u0 @ u1.conj().T
        np.testing.assert_allclose(vmat @ vmat.conj().T, np.eye(2), rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(wmat.conj().T @ wmat, np.eye(2), rtol=1e-06, atol=1e-07)
        assert np.linalg.norm(product - np.eye(2)) > 0.01

def test_qsc_noobs_r2_qs_decomposition_custom_one_qubit_callable_s8_2():
    unitary = _fixed_rng_unitary(44, 2)
    calls = []

    def custom_decomposer(matrix):
        calls.append(np.array(matrix, copy=True))
        result = QuantumCircuit(1)
        result.unitary(matrix, [0])
        return result
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circuit = qs_decomposition(unitary, decomposer_1q=custom_decomposer)
    assert len(calls) == 1
    np.testing.assert_allclose(calls[0], unitary, rtol=1e-06, atol=1e-07)
    got = Operator(circuit).data
    overlap = abs(np.trace(unitary.conj().T @ got)) / 2
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_qs_decomposition_custom_two_qubit_callable_s8_3():
    unitary = _fixed_rng_unitary(45, 4)
    calls = []

    def custom_decomposer(matrix):
        calls.append(np.array(matrix, copy=True))
        result = QuantumCircuit(2)
        result.unitary(matrix, [0, 1])
        return result
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circuit = qs_decomposition(unitary, decomposer_2q=custom_decomposer)
    assert len(calls) == 1
    np.testing.assert_allclose(calls[0].conj().T @ calls[0], np.eye(4), rtol=1e-06, atol=1e-07)
    got = Operator(circuit).data
    overlap = abs(np.trace(calls[0].conj().T @ got)) / 4
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_qs_decomposition_three_qubit_block_diagonal_s8_4():
    u0 = _fixed_rng_unitary(46, 4)
    u1 = _fixed_rng_unitary(47, 4)
    matrix = np.zeros((8, 8), dtype=complex)
    matrix[:4, :4] = u0
    matrix[4:, 4:] = u1
    circuit = qs_decomposition(matrix, opt_a2=False)
    got = Operator(circuit).data
    overlap = abs(np.trace(matrix.conj().T @ got)) / 8
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(got.conj().T @ got, np.eye(8), rtol=1e-06, atol=1e-07)
