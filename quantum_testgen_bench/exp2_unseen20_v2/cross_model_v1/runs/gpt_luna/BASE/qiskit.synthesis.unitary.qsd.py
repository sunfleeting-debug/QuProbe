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
