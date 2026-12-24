# === Segment 0 ===
import sys
import warnings
import numpy as np
import pytest
import scipy.linalg
from qiskit.circuit import QuantumCircuit
from qiskit.circuit.library import CXGate, UCPauliRotGate, UnitaryGate
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import Operator
from qiskit.synthesis.one_qubit.one_qubit_decompose import OneQubitEulerDecomposer
from qiskit.synthesis.two_qubit import TwoQubitBasisDecomposer
from qiskit.synthesis.unitary.qsd import _apply_a2, _block_zxz_decomp, _closest_unitary, _demultiplex, _extract_multiplex_blocks, _get_ucrz, _off_diagonals_are_zero, qs_decomposition

def _random_unitary(dim, seed):
    rng = np.random.default_rng(seed)
    matrix = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    q_matrix, r_matrix = np.linalg.qr(matrix)
    phases = np.diag(r_matrix)
    phases = np.where(np.abs(phases) > 0, phases / np.abs(phases), 1.0)
    return q_matrix @ np.diag(phases)

def _assert_unitary(matrix, atol=1e-09):
    identity = np.eye(matrix.shape[0], dtype=complex)
    np.testing.assert_allclose(matrix.conj().T @ matrix, identity, atol=atol, rtol=0)
    np.testing.assert_allclose(matrix @ matrix.conj().T, identity, atol=atol, rtol=0)

def _assert_close_up_to_global_phase(actual, expected, atol=1e-08):
    actual = np.asarray(actual, dtype=complex)
    expected = np.asarray(expected, dtype=complex)
    assert actual.shape == expected.shape
    overlap = np.vdot(expected, actual)
    assert abs(overlap) > 1e-12
    phase = overlap / abs(overlap)
    error = np.linalg.norm(actual - phase * expected, ord='fro')
    assert error <= atol * np.sqrt(expected.shape[0]), error

def _multiplex_matrix(um0, um1, control, nqubits):
    remaining = [qubit for qubit in range(nqubits) if qubit != control]
    dim = 1 << nqubits
    result = np.zeros((dim, dim), dtype=complex)
    for row in range(dim):
        row_control = row >> control & 1
        row_subspace = sum(((row >> qubit & 1) << local_index for local_index, qubit in enumerate(remaining)))
        for column in range(dim):
            if column >> control & 1 != row_control:
                continue
            column_subspace = sum(((column >> qubit & 1) << local_index for local_index, qubit in enumerate(remaining)))
            block = um1 if row_control else um0
            result[row, column] = block[row_subspace, column_subspace]
    return result

def _qsd2q_instruction(matrix):
    circuit = QuantumCircuit(2, name='qsd2q')
    circuit.append(UnitaryGate(matrix), [0, 1])
    return circuit.to_instruction()

@pytest.mark.parametrize(('dim', 'seed', 'atol'), [(2, 11, 2e-09), (4, 12, 2e-08), (8, 13, 2e-07)])
def test_qs_decomposition_reproduces_general_complex_unitaries_s0_1(dim, seed, atol):
    unitary = _random_unitary(dim, seed)
    circuit = qs_decomposition(unitary)
    synthesized = Operator(circuit).data
    assert circuit.num_qubits == dim.bit_length() - 1
    assert all((len(instruction.qubits) <= 2 for instruction in circuit.data))
    _assert_unitary(synthesized, atol=atol)
    _assert_close_up_to_global_phase(synthesized, unitary, atol=atol)

def test_qs_decomposition_identity_has_no_operations_and_exact_operator_s0_2():
    identity = np.eye(8, dtype=complex)
    circuit = qs_decomposition(identity)
    assert circuit.num_qubits == 3
    assert len(circuit.data) == 0
    assert circuit.global_phase == pytest.approx(0.0)
    np.testing.assert_array_equal(Operator(circuit).data, identity)

def test_qs_decomposition_accepts_supported_decomposer_instances_without_callable_warning_s0_3():
    unitary = _random_unitary(4, 21)
    decomposer_1q = OneQubitEulerDecomposer('ZYZ')
    decomposer_2q = TwoQubitBasisDecomposer(CXGate())
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        circuit = qs_decomposition(unitary, decomposer_1q=decomposer_1q, decomposer_2q=decomposer_2q)
    callable_warnings = [item for item in caught if 'Support for arbitrary callables' in str(item.message)]
    assert callable_warnings == []
    _assert_close_up_to_global_phase(Operator(circuit).data, unitary, atol=2e-08)

def test_qs_decomposition_custom_one_qubit_callable_receives_exact_matrix_s0_4():
    unitary = _random_unitary(2, 31)
    received = []

    def custom_decomposer(matrix):
        received.append(np.array(matrix, copy=True))
        circuit = QuantumCircuit(1)
        circuit.append(UnitaryGate(matrix), [0])
        return circuit
    with pytest.warns(DeprecationWarning, match='decomposer_1q'):
        circuit = qs_decomposition(unitary, decomposer_1q=custom_decomposer)
    assert len(received) == 1
    np.testing.assert_allclose(received[0], unitary, atol=0, rtol=0)
    _assert_close_up_to_global_phase(Operator(circuit).data, unitary, atol=1e-10)

def test_qs_decomposition_custom_two_qubit_callable_receives_closest_unitary_s0_5():
    unitary = _random_unitary(4, 32)
    distorted = unitary @ np.diag([1.002, 0.997, 1.004, 0.996])
    expected = _closest_unitary(distorted)
    received = []

    def custom_decomposer(matrix):
        received.append(np.array(matrix, copy=True))
        circuit = QuantumCircuit(2)
        circuit.append(UnitaryGate(matrix), [0, 1])
        return circuit
    with pytest.warns(DeprecationWarning, match='decomposer_2q'):
        circuit = qs_decomposition(distorted, decomposer_2q=custom_decomposer)
    assert len(received) == 1
    _assert_unitary(received[0], atol=1e-10)
    np.testing.assert_allclose(received[0], expected, atol=1e-10, rtol=0)
    _assert_close_up_to_global_phase(Operator(circuit).data, expected, atol=1e-10)

def test_qs_decomposition_python_zxz_path_with_disabled_optimizations_s0_6():
    unitary = _random_unitary(8, 41)

    def custom_one_qubit_decomposer(matrix):
        circuit = QuantumCircuit(1)
        circuit.append(UnitaryGate(matrix), [0])
        return circuit
    with pytest.warns(DeprecationWarning):
        circuit = qs_decomposition(unitary, opt_a1=False, opt_a2=False, decomposer_1q=custom_one_qubit_decomposer)
    synthesized = Operator(circuit).data
    _assert_unitary(synthesized, atol=2e-08)
    _assert_close_up_to_global_phase(synthesized, unitary, atol=2e-07)

def test_qs_decomposition_detects_block_multiplexer_without_using_zxz_s0_7(monkeypatch):
    upper = _random_unitary(4, 51)
    lower = _random_unitary(4, 52)
    unitary = scipy.linalg.block_diag(upper, lower)

    def custom_one_qubit_decomposer(matrix):
        circuit = QuantumCircuit(1)
        circuit.append(UnitaryGate(matrix), [0])
        return circuit

    def forbidden_zxz(_matrix):
        raise AssertionError('Block-diagonal input should use the demultiplexing branch')
    module = sys.modules['qiskit.synthesis.unitary.qsd']
    monkeypatch.setattr(module, '_block_zxz_decomp', forbidden_zxz)
    with pytest.warns(DeprecationWarning, match='decomposer_1q'):
        circuit = qs_decomposition(unitary, decomposer_1q=custom_one_qubit_decomposer)
    _assert_close_up_to_global_phase(Operator(circuit).data, unitary, atol=2e-07)

@pytest.mark.parametrize('dim', [4, 8])
def test_block_zxz_decomposition_reconstructs_input_and_returns_unitaries_s0_8(dim):
    unitary = _random_unitary(dim, 60 + dim)
    a1, a2, b_matrix, c_matrix = _block_zxz_decomp(unitary)
    half_dim = dim // 2
    identity = np.eye(half_dim, dtype=complex)
    hadamard_block = np.kron(np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2), identity)
    reconstructed = scipy.linalg.block_diag(a1, a2) @ hadamard_block @ scipy.linalg.block_diag(identity, b_matrix) @ hadamard_block @ scipy.linalg.block_diag(identity, c_matrix)
    for factor in (a1, a2, b_matrix, c_matrix):
        assert factor.shape == (half_dim, half_dim)
        _assert_unitary(factor, atol=2e-09)
    np.testing.assert_allclose(reconstructed, unitary, atol=2e-09, rtol=0)

def test_closest_unitary_matches_polar_factor_and_optimal_frobenius_distance_s0_9():
    rng = np.random.default_rng(42)
    matrix = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    closest = _closest_unitary(matrix)
    left, singular_values, right_dagger = scipy.linalg.svd(matrix)
    expected = left @ right_dagger
    _assert_unitary(closest, atol=1e-11)
    np.testing.assert_allclose(closest, expected, atol=1e-11, rtol=0)
    actual_distance = np.linalg.norm(matrix - closest, ord='fro')
    theoretical_distance = np.linalg.norm(singular_values - 1)
    assert actual_distance == pytest.approx(theoretical_distance, abs=1e-11)
    for candidate in (np.eye(4), np.diag([1, -1, 1j, -1j]), _random_unitary(4, 77)):
        assert actual_distance <= np.linalg.norm(matrix - candidate, ord='fro') + 1e-11

@pytest.mark.parametrize(('um0', 'um1'), [(np.array([[1, 0], [0, -1]], dtype=complex), np.eye(2, dtype=complex)), (_random_unitary(2, 81), _random_unitary(2, 82))])
def test_demultiplex_reconstructs_hermitian_and_nonhermitian_multiplexers_s0_10(um0, um1):
    circuit, v_matrix, w_matrix = _demultiplex(um0, um1, opt_a1=False, opt_a2=False)
    expected = scipy.linalg.block_diag(um0, um1)
    synthesized = Operator(circuit).data
    _assert_unitary(v_matrix, atol=2e-09)
    _assert_unitary(w_matrix, atol=2e-09)
    _assert_unitary(synthesized, atol=2e-08)
    _assert_close_up_to_global_phase(synthesized, expected, atol=2e-08)
    d0 = v_matrix.conj().T @ um0 @ w_matrix.conj().T
    d1 = v_matrix.conj().T @ um1 @ w_matrix.conj().T
    np.testing.assert_allclose(d0, np.diag(np.diag(d0)), atol=2e-09, rtol=0)
    np.testing.assert_allclose(d1, np.diag(np.diag(d1)), atol=2e-09, rtol=0)
    np.testing.assert_allclose(d0, d1.conj(), atol=2e-09, rtol=0)
    np.testing.assert_allclose(np.abs(np.diag(d0)), 1.0, atol=2e-09, rtol=0)

def test_demultiplex_respects_nondefault_control_qubit_layout_s0_11():
    um0 = _random_unitary(4, 91)
    um1 = _random_unitary(4, 92)
    circuit, v_matrix, w_matrix = _demultiplex(um0, um1, opt_a1=False, opt_a2=False, _ctrl_index=0)
    expected = _multiplex_matrix(um0, um1, control=0, nqubits=3)
    _assert_unitary(v_matrix, atol=2e-09)
    _assert_unitary(w_matrix, atol=2e-09)
    _assert_close_up_to_global_phase(Operator(circuit).data, expected, atol=2e-07)

@pytest.mark.parametrize('vw_type', ['only_w', 'only_v'])
def test_demultiplex_partial_modes_return_unitary_circuits_and_valid_factors_s0_12(vw_type):
    um0 = _random_unitary(2, 101)
    um1 = _random_unitary(2, 102)
    circuit, v_matrix, w_matrix = _demultiplex(um0, um1, opt_a1=True, opt_a2=False, _vw_type=vw_type)
    synthesized = Operator(circuit).data
    _assert_unitary(synthesized, atol=2e-08)
    _assert_unitary(v_matrix, atol=2e-09)
    _assert_unitary(w_matrix, atol=2e-09)
    d0 = v_matrix.conj().T @ um0 @ w_matrix.conj().T
    d1 = v_matrix.conj().T @ um1 @ w_matrix.conj().T
    np.testing.assert_allclose(d0, np.diag(np.diag(d0)), atol=2e-09, rtol=0)
    np.testing.assert_allclose(d1, np.diag(np.diag(d1)), atol=2e-09, rtol=0)
    np.testing.assert_allclose(d0, d1.conj(), atol=2e-09, rtol=0)

def test_get_ucrz_all_matches_uniformly_controlled_z_rotation_s0_13():
    original_angles = np.array([0.37, -0.61, 1.13, -0.29], dtype=float)
    working_angles = original_angles.copy()
    circuit = _get_ucrz(3, working_angles, _vw_type='all')
    expected = Operator(UCPauliRotGate(original_angles.tolist(), 'Z')).data
    assert circuit.num_qubits == 3
    _assert_unitary(Operator(circuit).data, atol=1e-12)
    _assert_close_up_to_global_phase(Operator(circuit).data, expected, atol=1e-12)

def test_get_ucrz_without_all_omits_exactly_the_final_cx_s0_14():
    angles_for_full = np.array([0.2, -0.4, 0.8, -1.0], dtype=float)
    angles_for_partial = angles_for_full.copy()
    full = _get_ucrz(3, angles_for_full, _vw_type='all')
    partial = _get_ucrz(3, angles_for_partial)
    recompleted = partial.copy()
    recompleted.cx(2, 0)
    assert full.count_ops().get('cx', 0) == partial.count_ops().get('cx', 0) + 1
    np.testing.assert_allclose(Operator(recompleted).data, Operator(full).data, atol=1e-12, rtol=0)

def test_get_ucrz_skips_zero_rotations_and_cx_sequence_cancels_s0_15():
    partial = _get_ucrz(2, np.zeros(2, dtype=float))
    full = _get_ucrz(2, np.zeros(2, dtype=float), _vw_type='all')
    assert partial.count_ops() == {'cx': 1}
    assert full.count_ops() == {'cx': 2}
    np.testing.assert_allclose(Operator(full).data, np.eye(4), atol=0, rtol=0)

@pytest.mark.parametrize('axis', [0, 1, 2])
def test_extract_multiplex_blocks_matches_explicit_tensor_indexing_s0_16(axis):
    rng = np.random.default_rng(42 + axis)
    matrix = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    um00, um11, um01, um10 = _extract_multiplex_blocks(matrix, axis)
    bit_position = 2 - axis
    indices_0 = [index for index in range(8) if index >> bit_position & 1 == 0]
    indices_1 = [index for index in range(8) if index >> bit_position & 1 == 1]
    np.testing.assert_array_equal(um00, matrix[np.ix_(indices_0, indices_0)])
    np.testing.assert_array_equal(um11, matrix[np.ix_(indices_1, indices_1)])
    np.testing.assert_array_equal(um01, matrix[np.ix_(indices_0, indices_1)])
    np.testing.assert_array_equal(um10, matrix[np.ix_(indices_1, indices_0)])

def test_off_diagonals_are_zero_honors_absolute_tolerance_for_both_blocks_s0_17():
    zeros = np.zeros((2, 2), dtype=complex)
    below = zeros.copy()
    below[0, 1] = 9e-13
    above = zeros.copy()
    above[1, 0] = 1.1e-12
    assert _off_diagonals_are_zero(zeros, zeros)
    assert _off_diagonals_are_zero(below, zeros, atol=1e-12)
    assert _off_diagonals_are_zero(zeros, below, atol=1e-12)
    assert not _off_diagonals_are_zero(above, zeros, atol=1e-12)
    assert not _off_diagonals_are_zero(zeros, above, atol=1e-12)

def test_apply_a2_without_qsd2q_operations_preserves_operator_s0_18():
    circuit = QuantumCircuit(2)
    circuit.h(0)
    circuit.cx(0, 1)
    circuit.rz(0.37, 1)
    expected = Operator(circuit).data
    optimized = _apply_a2(circuit)
    assert optimized.count_ops().get('qsd2q', 0) == 0
    _assert_close_up_to_global_phase(Operator(optimized).data, expected, atol=1e-10)

def test_apply_a2_multiple_qsd2q_operations_absorbs_diagonal_and_limits_cx_count_s0_19():
    first = _random_unitary(4, 121)
    second = _random_unitary(4, 122)
    circuit = QuantumCircuit(2)
    circuit.append(_qsd2q_instruction(first), [0, 1])
    circuit.append(_qsd2q_instruction(second), [0, 1])
    expected = second @ first
    optimized = _apply_a2(circuit)
    expanded = optimized.decompose(reps=5)
    cx_count = expanded.count_ops().get('cx', 0)
    assert optimized.count_ops().get('qsd2q', 0) == 0
    assert 1 <= cx_count <= 5
    _assert_unitary(Operator(optimized).data, atol=2e-09)
    _assert_close_up_to_global_phase(Operator(optimized).data, expected, atol=2e-08)

# === Segment 1 ===
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit
from qiskit.circuit.library import UnitaryGate
from qiskit.quantum_info import Operator
from qiskit.synthesis.unitary.qsd import _apply_a2, qs_decomposition

def test_qs_decomposition_rejects_invalid_matrix_dimensions_s1_1():
    invalid = np.ones(3, dtype=complex)
    with pytest.raises(TypeError) as exc_info:
        qs_decomposition(invalid)
    assert str(exc_info.value) == "'ndarray' object is not an instance of 'ndarray'"

def test_apply_a2_single_qsd2q_operation_renames_and_preserves_it_s1_2():
    rng = np.random.default_rng(111)
    matrix = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    unitary, _ = np.linalg.qr(matrix)
    definition = QuantumCircuit(2, name='qsd2q')
    definition.append(UnitaryGate(unitary), [0, 1])
    circuit = QuantumCircuit(2)
    circuit.append(definition.to_instruction(), [0, 1])
    optimized = _apply_a2(circuit)
    assert len(optimized.data) == 1
    assert optimized.data[0].operation.name == 'Unitary'
    assert optimized.count_ops() == {'qsd2q': 1}
    np.testing.assert_allclose(Operator(optimized).data, unitary, atol=1e-10, rtol=0)
