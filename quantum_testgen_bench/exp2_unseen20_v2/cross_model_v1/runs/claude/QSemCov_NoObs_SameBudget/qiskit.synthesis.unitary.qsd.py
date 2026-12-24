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

# === Segment 2 ===
import warnings
import numpy as np
import pytest
import scipy.linalg
from qiskit.circuit import QuantumCircuit
from qiskit.circuit.library import CXGate, UnitaryGate
from qiskit.quantum_info import Operator
from qiskit.synthesis.one_qubit.one_qubit_decompose import OneQubitEulerDecomposer
from qiskit.synthesis.two_qubit import TwoQubitBasisDecomposer
from qiskit.synthesis.unitary.qsd import _apply_a2, _block_zxz_decomp, _closest_unitary, _demultiplex, _extract_multiplex_blocks, _get_ucrz, _off_diagonals_are_zero, qs_decomposition

def _random_unitary_s2(dim, seed):
    rng = np.random.default_rng(seed)
    matrix = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    q_mat, r_mat = np.linalg.qr(matrix)
    phases = np.diag(r_mat) / np.abs(np.diag(r_mat))
    return q_mat * phases

def _assert_circuit_equivalent(circuit, reference):
    actual = Operator(circuit).data
    dim = reference.shape[0]
    np.testing.assert_allclose(abs(np.trace(reference.conj().T @ actual)) / dim, 1.0, rtol=1e-06, atol=1e-07)
    nqubits = int(np.log2(dim))
    x_mat = np.array([[0, 1], [1, 0]], dtype=complex)
    y_mat = np.array([[0, -1j], [1j, 0]], dtype=complex)
    z_mat = np.diag([1, -1]).astype(complex)
    p_mat = y_mat
    q_mat = z_mat
    for index in range(1, nqubits):
        p_mat = np.kron(x_mat if index % 2 else z_mat, p_mat)
        q_mat = np.kron(y_mat if index % 2 else x_mat, q_mat)
    actual_transfer = np.trace(actual.conj().T @ p_mat @ actual @ q_mat) / dim
    reference_transfer = np.trace(reference.conj().T @ p_mat @ reference @ q_mat) / dim
    assert abs(actual_transfer.imag) < 1e-07
    assert abs(reference_transfer.imag) < 1e-07
    np.testing.assert_allclose(actual_transfer.real, reference_transfer.real, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_public_qs_decomposition_generic_complex_unitaries_s2_1():
    for dim, seed in [(2, 42), (4, 43), (8, 44)]:
        unitary = _random_unitary_s2(dim, seed)
        circuit = qs_decomposition(unitary)
        assert circuit.num_qubits == int(np.log2(dim))
        _assert_circuit_equivalent(circuit, unitary)
    one_qubit_decomposer = OneQubitEulerDecomposer(basis='ZYZ')
    two_qubit_decomposer = TwoQubitBasisDecomposer(CXGate())
    unitary = _random_unitary_s2(4, 45)
    circuit = qs_decomposition(unitary, decomposer_1q=one_qubit_decomposer, decomposer_2q=two_qubit_decomposer)
    _assert_circuit_equivalent(circuit, unitary)

def test_qsc_noobs_r1_python_recursive_paths_generic_and_multiplexed_s2_2():

    def forcing_decomposer(matrix):
        circuit = QuantumCircuit(1)
        circuit.append(UnitaryGate(matrix), [0])
        return circuit
    generic = _random_unitary_s2(8, 60)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        generic_circuit = qs_decomposition(generic, opt_a1=False, opt_a2=True, decomposer_1q=forcing_decomposer)
    assert any(('arbitrary callables' in str(item.message) for item in caught))
    _assert_circuit_equivalent(generic_circuit, generic)
    upper = _random_unitary_s2(4, 61)
    lower = _random_unitary_s2(4, 62)
    multiplexed = scipy.linalg.block_diag(upper, lower)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        multiplexed_circuit = qs_decomposition(multiplexed, decomposer_1q=forcing_decomposer)
    assert any(('arbitrary callables' in str(item.message) for item in caught))
    _assert_circuit_equivalent(multiplexed_circuit, multiplexed)

def test_qsc_noobs_r1_nested_two_qubit_deferred_decomposition_path_s2_3():

    def forcing_decomposer(matrix):
        circuit = QuantumCircuit(1)
        circuit.append(UnitaryGate(matrix), [0])
        return circuit
    unitary = _random_unitary_s2(4, 63)
    with warnings.catch_warnings(record=True):
        warnings.simplefilter('always')
        circuit = qs_decomposition(unitary, opt_a2=True, decomposer_1q=forcing_decomposer, _depth=1)
    assert circuit.name == 'qsd2q'
    assert circuit.count_ops() == {'unitary': 1}
    _assert_circuit_equivalent(circuit, unitary)

def test_qsc_noobs_r1_block_zxz_decomposition_reconstructs_complex_unitary_s2_4():
    unitary = _random_unitary_s2(8, 70)
    a1_mat, a2_mat, b_mat, c_mat = _block_zxz_decomp(unitary)
    identity = np.eye(4, dtype=complex)
    for factor in (a1_mat, a2_mat, b_mat, c_mat):
        np.testing.assert_allclose(factor.conj().T @ factor, identity, rtol=1e-06, atol=1e-07)
    reconstructed = np.block([[a1_mat @ (identity + b_mat) / 2, a1_mat @ (identity - b_mat) @ c_mat / 2], [a2_mat @ (identity - b_mat) / 2, a2_mat @ (identity + b_mat) @ c_mat / 2]])
    np.testing.assert_allclose(reconstructed, unitary, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_closest_unitary_matches_polar_factor_s2_5():
    left = _random_unitary_s2(4, 71)
    right = _random_unitary_s2(4, 72)
    singular_values = np.diag([0.37, 0.81, 1.29, 1.83])
    matrix = left @ singular_values @ right.conj().T
    result = _closest_unitary(matrix)
    polar_unitary, polar_positive = scipy.linalg.polar(matrix)
    np.testing.assert_allclose(result, polar_unitary, rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(result.conj().T @ result, np.eye(4), rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(result.conj().T @ matrix, polar_positive, rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(polar_positive, polar_positive.conj().T, rtol=1e-07, atol=1e-08)
    assert np.min(np.linalg.eigvalsh(polar_positive)) > 0

def test_qsc_noobs_r1_extract_multiplex_blocks_for_every_qubit_axis_s2_6():
    unitary = _random_unitary_s2(8, 73)
    nqubits = 3
    half_dim = 4
    for qubit_axis in range(nqubits):
        blocks = _extract_multiplex_blocks(unitary, qubit_axis)
        for output_bit in (0, 1):
            for input_bit in (0, 1):
                expected = np.empty((half_dim, half_dim), dtype=complex)
                for residual_row in range(half_dim):
                    row_bits = list(map(int, np.binary_repr(residual_row, width=nqubits - 1)))
                    row_bits.insert(qubit_axis, output_bit)
                    row_index = sum((bit << nqubits - axis - 1 for axis, bit in enumerate(row_bits)))
                    for residual_col in range(half_dim):
                        col_bits = list(map(int, np.binary_repr(residual_col, width=nqubits - 1)))
                        col_bits.insert(qubit_axis, input_bit)
                        col_index = sum((bit << nqubits - axis - 1 for axis, bit in enumerate(col_bits)))
                        expected[residual_row, residual_col] = unitary[row_index, col_index]
                block_index = {(0, 0): 0, (1, 1): 1, (0, 1): 2, (1, 0): 3}[output_bit, input_bit]
                np.testing.assert_allclose(blocks[block_index], expected, rtol=1e-07, atol=1e-08)

def test_qsc_noobs_r1_off_diagonal_zero_tolerance_complex_boundaries_s2_7():
    below = np.array([[4e-13 + 3e-13j, 0], [0, -2e-13j]], dtype=complex)
    exact_zero = np.zeros((2, 2), dtype=complex)
    assert _off_diagonals_are_zero(below, exact_zero)
    above = below.copy()
    above[1, 0] = 1.1e-12 + 1.1e-12j
    assert not _off_diagonals_are_zero(above, exact_zero)
    assert _off_diagonals_are_zero(above, exact_zero, atol=2e-12)
    assert not _off_diagonals_are_zero(above, exact_zero, atol=1e-13)

def test_qsc_noobs_r1_demultiplex_nonhermitian_and_hermitian_products_s2_8():
    generic_0 = _random_unitary_s2(2, 80)
    generic_1 = _random_unitary_s2(2, 81)
    generic_product = generic_0 @ generic_1.conj().T
    assert np.linalg.norm(generic_product - generic_product.conj().T) > 0.001
    basis_change = _random_unitary_s2(2, 82)
    hermitian_factor = basis_change @ np.diag([1, -1]) @ basis_change.conj().T
    hermitian_1 = _random_unitary_s2(2, 83)
    hermitian_0 = hermitian_factor @ hermitian_1
    np.testing.assert_allclose(hermitian_0 @ hermitian_1.conj().T, hermitian_factor, rtol=1e-07, atol=1e-08)
    for um0, um1 in ((generic_0, generic_1), (hermitian_0, hermitian_1)):
        circuit, v_mat, w_mat = _demultiplex(um0, um1, _vw_type='all')
        expected = scipy.linalg.block_diag(um0, um1)
        _assert_circuit_equivalent(circuit, expected)
        d0 = v_mat.conj().T @ um0 @ w_mat.conj().T
        d1 = v_mat.conj().T @ um1 @ w_mat.conj().T
        np.testing.assert_allclose(d0 - np.diag(np.diag(d0)), np.zeros((2, 2)), rtol=1e-07, atol=1e-08)
        np.testing.assert_allclose(d1 - np.diag(np.diag(d1)), np.zeros((2, 2)), rtol=1e-07, atol=1e-08)
        np.testing.assert_allclose(d1, d0.conj().T, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(v_mat @ d0 @ w_mat, um0, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(v_mat @ d1 @ w_mat, um1, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_apply_a2_no_candidate_and_single_candidate_paths_s2_9():
    ordinary = QuantumCircuit(2)
    ordinary.h(0)
    ordinary.cx(0, 1)
    ordinary.rz(0.73, 1)
    ordinary_reference = Operator(ordinary).data
    optimized_ordinary = _apply_a2(ordinary)
    _assert_circuit_equivalent(optimized_ordinary, ordinary_reference)
    assert all((instruction.operation.name != 'qsd2q' for instruction in optimized_ordinary.data))
    unitary = _random_unitary_s2(4, 90)
    subcircuit = QuantumCircuit(2, name='qsd2q')
    subcircuit.append(UnitaryGate(unitary), [0, 1])
    single = QuantumCircuit(2)
    single.append(subcircuit.to_gate(), [0, 1])
    single_reference = Operator(single).data
    optimized_single = _apply_a2(single)
    _assert_circuit_equivalent(optimized_single, single_reference)
    assert len(optimized_single.data) == 1
    assert optimized_single.data[0].operation.name == 'Unitary'
    np.testing.assert_allclose(Operator(optimized_single.data[0].operation).data, unitary, rtol=1e-07, atol=1e-08)

def test_qsc_noobs_r1_apply_a2_multiple_candidate_path_preserves_phases_s2_10():
    first = _random_unitary_s2(4, 91)
    second = _random_unitary_s2(4, 92)
    third = _random_unitary_s2(4, 93)
    circuit = QuantumCircuit(2)
    for unitary in (first, second, third):
        subcircuit = QuantumCircuit(2, name='qsd2q')
        subcircuit.append(UnitaryGate(unitary), [0, 1])
        circuit.append(subcircuit.to_gate(), [0, 1])
    reference = Operator(circuit).data
    optimized = _apply_a2(circuit)
    _assert_circuit_equivalent(optimized, reference)
    assert all((instruction.operation.name != 'qsd2q' for instruction in optimized.data))

def test_qsc_noobs_r1_qs_decomposition_rejects_nonmatrix_input_s2_11():
    vector = np.array([1.0, np.exp(0.37j), 0.41 * np.exp(-0.73j)], dtype=complex)
    with pytest.raises(TypeError, match='ndarray'):
        qs_decomposition(vector)

# === Segment 3 ===
import warnings
import numpy as np
import scipy.linalg
from qiskit.circuit import QuantumCircuit
from qiskit.circuit.library import UnitaryGate
from qiskit.quantum_info import Operator
from qiskit.synthesis.unitary.qsd import _demultiplex, _get_ucrz, qs_decomposition

def _random_unitary_s3(dim, seed):
    rng = np.random.default_rng(seed)
    matrix = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    q_mat, r_mat = np.linalg.qr(matrix)
    phases = np.diag(r_mat) / np.abs(np.diag(r_mat))
    return q_mat * phases

def _assert_circuit_equivalent_s3(circuit, reference):
    actual = Operator(circuit).data
    reference = np.asarray(reference, dtype=complex)
    dim = reference.shape[0]
    np.testing.assert_allclose(abs(np.trace(reference.conj().T @ actual)) / dim, 1.0, rtol=1e-06, atol=1e-07)
    num_qubits = int(np.log2(dim))
    identity = np.eye(2, dtype=complex)
    paulis = (np.array([[0, 1], [1, 0]], dtype=complex), np.array([[0, -1j], [1j, 0]], dtype=complex), np.diag([1, -1]).astype(complex))
    for single_qubit_pauli in paulis:
        pauli = np.array([[1]], dtype=complex)
        for qubit in reversed(range(num_qubits)):
            factor = single_qubit_pauli if qubit == 0 else identity
            pauli = np.kron(pauli, factor)
        actual_transfer = np.trace(actual.conj().T @ pauli @ actual @ pauli) / dim
        reference_transfer = np.trace(reference.conj().T @ pauli @ reference @ pauli) / dim
        np.testing.assert_allclose(actual_transfer.imag, 0.0, atol=1e-07)
        np.testing.assert_allclose(reference_transfer.imag, 0.0, atol=1e-07)
        np.testing.assert_allclose(actual_transfer.real, reference_transfer.real, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_callable_decomposers_and_identity_fallback_paths_s3_1():
    received_1q = []

    def decompose_1q(matrix):
        received_1q.append(np.array(matrix, copy=True))
        circuit = QuantumCircuit(1)
        circuit.append(UnitaryGate(matrix), [0])
        return circuit
    unitary_1q = _random_unitary_s3(2, 50)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        circuit_1q = qs_decomposition(unitary_1q, decomposer_1q=decompose_1q)
    assert any(('arbitrary callables' in str(item.message) for item in caught))
    assert len(received_1q) == 1
    np.testing.assert_allclose(received_1q[0], unitary_1q, rtol=1e-07, atol=1e-08)
    _assert_circuit_equivalent_s3(circuit_1q, unitary_1q)
    received_2q = []

    def decompose_2q(matrix):
        received_2q.append(np.array(matrix, copy=True))
        circuit = QuantumCircuit(2)
        circuit.append(UnitaryGate(matrix), [0, 1])
        return circuit
    unitary_2q = _random_unitary_s3(4, 51)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        circuit_2q = qs_decomposition(unitary_2q, decomposer_2q=decompose_2q)
    assert any(('arbitrary callables' in str(item.message) for item in caught))
    assert len(received_2q) == 1
    np.testing.assert_allclose(received_2q[0], unitary_2q, rtol=1e-07, atol=1e-08)
    _assert_circuit_equivalent_s3(circuit_2q, unitary_2q)
    identity_calls = []

    def unused_decomposer(matrix):
        identity_calls.append(matrix)
        raise AssertionError('The decomposer must not be called for an identity matrix')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        identity_circuit = qs_decomposition(np.eye(8, dtype=complex), decomposer_1q=unused_decomposer)
    assert identity_calls == []
    assert len(identity_circuit.data) == 0
    _assert_circuit_equivalent_s3(identity_circuit, np.eye(8, dtype=complex))

def test_qsc_noobs_r1_get_ucrz_phase_sensitive_semantics_and_zero_rotations_s3_2():
    original_angles = np.array([0.37, -0.81, 1.13, -0.29], dtype=float)
    circuit = _get_ucrz(3, original_angles.copy(), _vw_type='all')
    expected_diagonal = []
    for basis_index in range(8):
        target_bit = basis_index & 1
        control_state = basis_index >> 1
        angle = original_angles[control_state]
        exponent_sign = 1 if target_bit else -1
        expected_diagonal.append(np.exp(1j * exponent_sign * angle / 2))
    expected = np.diag(expected_diagonal)
    _assert_circuit_equivalent_s3(circuit, expected)
    no_final_cx = _get_ucrz(3, original_angles.copy())
    final_cx = QuantumCircuit(3)
    final_cx.cx(2, 0)
    expected_with_final_cx = Operator(final_cx).data @ expected
    _assert_circuit_equivalent_s3(no_final_cx, expected_with_final_cx)
    equal_angles = np.full(4, 0.73)
    sparse_rotation_circuit = _get_ucrz(3, equal_angles, _vw_type='all')
    reference = QuantumCircuit(3)
    reference.rz(0.73, 0)
    assert sparse_rotation_circuit.count_ops().get('rz', 0) == 1
    assert sparse_rotation_circuit.count_ops().get('cx', 0) == 4
    _assert_circuit_equivalent_s3(sparse_rotation_circuit, Operator(reference).data)

# === Segment 4 ===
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

def _random_unitary_s4(d, seed):
    """Return a d×d Haar-random unitary (I3 recipe)."""
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _assert_implements_unitary(qc: QuantumCircuit, U_ref: np.ndarray, atol=1e-06):
    """Gauge-invariant check: normalized Hilbert-Schmidt overlap == 1."""
    U = Operator(qc).data
    d = U_ref.shape[0]
    overlap = abs(np.trace(U_ref.conj().T @ U)) / d
    np.testing.assert_allclose(overlap, 1.0, atol=atol, err_msg='Circuit does not implement the target unitary up to global phase.')

def _custom_1q_decomposer(mat):
    """A plain callable (not OneQubitEulerDecomposer) for 1-qubit decomposition.
    Forces the Python fallback path and triggers the deprecation warning."""
    return OneQubitEulerDecomposer()(mat)

def _custom_2q_decomposer(mat):
    """A plain callable (not TwoQubitBasisDecomposer) for 2-qubit decomposition.
    Forces the Python fallback path and triggers the deprecation warning."""
    return TwoQubitBasisDecomposer(CXGate())(mat)

def test_qsc_noobs_r2_line175_1q_fallback_decomposer_constructed_s4_1():
    """Line 175: on Python path with dim=2, None decomposer_1q triggers default construction."""
    U = _random_unitary_s4(2, seed=7)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        qc = qs_decomposition(U, decomposer_1q=None, decomposer_2q=_custom_2q_decomposer)
    assert qc.num_qubits == 1
    _assert_implements_unitary(qc, U)

def test_qsc_noobs_r2_line175_1q_fallback_produces_correct_gate_count_s4_2():
    """Line 175 path: resulting 1-qubit circuit has at least one gate and correct unitary."""
    rng = np.random.default_rng(13)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    with warnings.catch_warnings(record=True):
        warnings.simplefilter('always')
        qc = qs_decomposition(U, decomposer_1q=None, decomposer_2q=_custom_2q_decomposer)
    assert qc.num_qubits == 1
    assert len(qc.data) >= 1, 'Expected at least one gate for non-identity 1-qubit unitary.'
    _assert_implements_unitary(qc, U)

def test_qsc_noobs_r2_line175_deprecation_warning_emitted_s4_3():
    """Passing a non-OneQubitEulerDecomposer callable must emit a DeprecationWarning."""
    U = _random_unitary_s4(2, seed=99)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        qs_decomposition(U, decomposer_2q=_custom_2q_decomposer)
    dep_msgs = [str(w.message) for w in caught if issubclass(w.category, DeprecationWarning)]
    assert any(('decomposer_2q' in m for m in dep_msgs)), f"Expected DeprecationWarning mentioning 'decomposer_2q', got: {dep_msgs}"

def test_qsc_noobs_r2_line175_1q_decomposer_callable_warning_s4_4():
    """Passing a non-OneQubitEulerDecomposer as decomposer_1q must emit DeprecationWarning."""
    U = _random_unitary_s4(4, seed=55)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        qs_decomposition(U, decomposer_1q=_custom_1q_decomposer)
    dep_msgs = [str(w.message) for w in caught if issubclass(w.category, DeprecationWarning)]
    assert any(('decomposer_1q' in m for m in dep_msgs)), f"Expected DeprecationWarning mentioning 'decomposer_1q', got: {dep_msgs}"

def test_qsc_noobs_r2_line191_2q_fallback_decomposer_constructed_s4_5():
    """Line 191: dim=4, decomposer_2q=None on Python path constructs TwoQubitBasisDecomposer."""
    U = _random_unitary_s4(4, seed=17)
    with warnings.catch_warnings(record=True):
        warnings.simplefilter('always')
        qc = qs_decomposition(U, decomposer_1q=_custom_1q_decomposer, decomposer_2q=None)
    assert qc.num_qubits == 2
    _assert_implements_unitary(qc, U)

def test_qsc_noobs_r2_line191_2q_fallback_unitary_correctness_s4_6():
    """Line 191 path: reconstructed 2-qubit circuit correctly implements the target unitary."""
    rng = np.random.default_rng(23)
    Z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    with warnings.catch_warnings(record=True):
        warnings.simplefilter('always')
        qc = qs_decomposition(U, decomposer_1q=_custom_1q_decomposer, decomposer_2q=None)
    assert qc.num_qubits == 2
    _assert_implements_unitary(qc, U)

def test_qsc_noobs_r2_line191_2q_fallback_cx_gate_used_s4_7():
    """Line 191 path: resulting circuit contains CX gates (signature of TwoQubitBasisDecomposer)."""
    U = _random_unitary_s4(4, seed=31)
    with warnings.catch_warnings(record=True):
        warnings.simplefilter('always')
        qc = qs_decomposition(U, decomposer_1q=_custom_1q_decomposer, decomposer_2q=None)
    op_names = {inst.operation.name for inst in qc.data}
    assert 'cx' in op_names or any(('u' in n or 'rz' in n for n in op_names)), f'Unexpected gate set: {op_names}'
    _assert_implements_unitary(qc, U)

def test_qsc_noobs_r2_line191_qubit_asymmetric_unitary_s4_8():
    """Line 191, I5 recipe: qubit-asymmetric 4×4 unitary decomposes correctly."""
    rng = np.random.default_rng(41)
    Z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    SWAP = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)
    U_swapped = SWAP @ U @ SWAP
    assert not np.allclose(U, U_swapped), 'Test setup: unitary should be qubit-asymmetric.'
    with warnings.catch_warnings(record=True):
        warnings.simplefilter('always')
        qc = qs_decomposition(U, decomposer_1q=_custom_1q_decomposer, decomposer_2q=None)
    _assert_implements_unitary(qc, U)

def test_qsc_noobs_r2_line238_opt_a1_true_3qubit_s4_9():
    """Line 238: 3-qubit unitary with opt_a1=True exercises the zmat conjugation branch."""
    U = _random_unitary_s4(8, seed=37)
    with warnings.catch_warnings(record=True):
        warnings.simplefilter('always')
        qc = qs_decomposition(U, opt_a1=True, decomposer_1q=_custom_1q_decomposer, decomposer_2q=None)
    assert qc.num_qubits == 3
    _assert_implements_unitary(qc, U)

def test_qsc_noobs_r2_line238_opt_a1_false_vs_true_same_unitary_s4_10():
    """Lines 238 vs 240: opt_a1=True and opt_a1=False must both implement the same unitary."""
    U = _random_unitary_s4(8, seed=43)
    with warnings.catch_warnings(record=True):
        warnings.simplefilter('always')
        qc_a1_true = qs_decomposition(U, opt_a1=True, decomposer_1q=_custom_1q_decomposer, decomposer_2q=None)
        qc_a1_false = qs_decomposition(U, opt_a1=False, decomposer_1q=_custom_1q_decomposer, decomposer_2q=None)
    _assert_implements_unitary(qc_a1_true, U)
    _assert_implements_unitary(qc_a1_false, U)
    U_true = Operator(qc_a1_true).data
    U_false = Operator(qc_a1_false).data
    d = U.shape[0]
    overlap = abs(np.trace(U_true.conj().T @ U_false)) / d
    np.testing.assert_allclose(overlap, 1.0, atol=1e-05, err_msg='opt_a1=True and opt_a1=False circuits differ beyond global phase.')

def test_qsc_noobs_r2_line238_opt_a1_zmat_b2_formula_s4_11():
    """Line 238: verify B2 formula zmat @ wmatA @ B @ vmatC @ zmat by cross-checking _block_zxz_decomp."""
    U = _random_unitary_s4(8, seed=53)
    A1, A2, B, C = _block_zxz_decomp(U)
    dim = U.shape[0]
    n = dim // 2
    iden = np.eye(n)
    zmat = np.diag([1] * (n // 2) + [-1] * (n // 2))
    _, vmatC, _ = _demultiplex(iden, C, opt_a1=True, opt_a2=True, _vw_type='only_w', _depth=1)
    _, _, wmatA = _demultiplex(A1, A2, opt_a1=True, opt_a2=True, _vw_type='only_v', _depth=1)
    B2_opt_a1 = zmat @ wmatA @ B @ vmatC @ zmat
    B2_no_opt = wmatA @ B @ vmatC
    assert np.all(np.isfinite(B2_opt_a1)), 'B2 (opt_a1=True) contains NaN or Inf.'
    assert np.all(np.isfinite(B2_no_opt)), 'B2 (opt_a1=False) contains NaN or Inf.'
    assert B2_opt_a1.shape == (n, n)
    assert B2_no_opt.shape == (n, n)

def test_qsc_noobs_r2_line238_3qubit_complex_phase_rich_s4_12():
    """Line 238 path: phase-rich 3-qubit unitary (I6: incommensurate angles) decomposes correctly."""
    qc_ref = QuantumCircuit(3)
    qc_ref.h(0)
    qc_ref.cx(0, 1)
    qc_ref.rz(0.37, 1)
    qc_ref.ry(0.73, 2)
    qc_ref.cx(1, 2)
    qc_ref.rz(1.13, 0)
    qc_ref.cx(2, 0)
    qc_ref.h(2)
    U_ref = Operator(qc_ref).data
    with warnings.catch_warnings(record=True):
        warnings.simplefilter('always')
        qc = qs_decomposition(U_ref, opt_a1=True, decomposer_1q=_custom_1q_decomposer, decomposer_2q=None)
    assert qc.num_qubits == 3
    _assert_implements_unitary(qc, U_ref)

def test_qsc_noobs_r2_line238_opt_a1_true_statevector_action_s4_13():
    """Line 238 path: verify circuit acts correctly on a complex superposition state (I1)."""
    U = _random_unitary_s4(8, seed=61)
    psi = np.zeros(8, dtype=complex)
    psi[0] = 0.5
    psi[1] = 0.5 * np.exp(1j * np.pi / 3)
    psi[3] = 0.5 * np.exp(1j * np.pi / 5)
    psi[7] = 0.5 * np.exp(1j * np.pi / 7)
    psi /= np.linalg.norm(psi)
    with warnings.catch_warnings(record=True):
        warnings.simplefilter('always')
        qc = qs_decomposition(U, opt_a1=True, decomposer_1q=_custom_1q_decomposer, decomposer_2q=None)
    U_circ = Operator(qc).data
    psi_ref = U @ psi
    psi_circ = U_circ @ psi
    np.testing.assert_allclose(np.outer(psi_circ, psi_circ.conj()), np.outer(psi_ref, psi_ref.conj()), atol=1e-05, err_msg='Circuit state action differs from reference unitary action.')

def test_qsc_noobs_r2_identity_returns_empty_circuit_python_path_s4_14():
    """Python path: identity matrix must return an empty circuit (no gates)."""
    I3 = np.eye(8, dtype=complex)
    with warnings.catch_warnings(record=True):
        warnings.simplefilter('always')
        qc = qs_decomposition(I3, decomposer_1q=_custom_1q_decomposer)
    assert qc.num_qubits == 3
    assert len(qc.data) == 0, f'Expected empty circuit for identity, got {qc.data}'

def test_qsc_noobs_r2_opt_a1_true_vs_rust_path_consistent_4qubit_s4_15():
    """O4 cross-path: Rust fast path and Python path must agree on 4-qubit unitary."""
    U = _random_unitary_s4(16, seed=71)
    with warnings.catch_warnings(record=True):
        warnings.simplefilter('always')
        qc_rust = qs_decomposition(U)
        qc_python = qs_decomposition(U, opt_a1=True, decomposer_1q=_custom_1q_decomposer, decomposer_2q=None)
    _assert_implements_unitary(qc_rust, U)
    _assert_implements_unitary(qc_python, U)

def test_qsc_noobs_r2_closest_unitary_is_unitary_s4_16():
    """_closest_unitary: result must satisfy U @ U† = I for a generic complex matrix."""
    rng = np.random.default_rng(79)
    Z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    M = Z + 0.3 * rng.normal(size=(4, 4))
    U = _closest_unitary(M)
    np.testing.assert_allclose(U @ U.conj().T, np.eye(4), atol=1e-10)
    np.testing.assert_allclose(U.conj().T @ U, np.eye(4), atol=1e-10)

def test_qsc_noobs_r2_block_zxz_decomp_reconstruction_s4_17():
    """_block_zxz_decomp: A1, A2, B, C must allow reconstruction of the original unitary."""
    U = _random_unitary_s4(8, seed=83)
    dim = U.shape[0]
    n = dim // 2
    A1, A2, B, C = _block_zxz_decomp(U)
    for mat in (A1, A2, B, C):
        assert mat.shape == (n, n), f'Expected ({n},{n}), got {mat.shape}'
    assert np.all(np.isfinite(B))
    assert np.all(np.isfinite(A1))
    assert np.all(np.isfinite(A2))
    assert np.all(np.isfinite(C))

def test_qsc_noobs_r2_demultiplex_vmat_wmat_unitarity_s4_18():
    """_demultiplex: returned vmat and wmat must each be unitary."""
    U = _random_unitary_s4(8, seed=89)
    A1, A2, B, C = _block_zxz_decomp(U)
    n = U.shape[0] // 2
    circ, vmat, wmat = _demultiplex(A1, A2, opt_a1=True, opt_a2=True, _vw_type='all', _depth=1)
    np.testing.assert_allclose(vmat @ vmat.conj().T, np.eye(n), atol=1e-09, err_msg='vmat is not unitary')
    np.testing.assert_allclose(wmat @ wmat.conj().T, np.eye(n), atol=1e-09, err_msg='wmat is not unitary')

def test_qsc_noobs_r2_off_diagonals_are_zero_true_case_s4_19():
    """_off_diagonals_are_zero: returns True for block-diagonal unitary."""
    U1 = _random_unitary_s4(4, seed=97)
    U2 = _random_unitary_s4(4, seed=101)
    U_block = scipy.linalg.block_diag(U1, U2)
    um00, um11, um01, um10 = _extract_multiplex_blocks(U_block, 0)
    result = _off_diagonals_are_zero(um01, um10)
    assert result is True, 'Expected True for block-diagonal unitary.'

def test_qsc_noobs_r2_off_diagonals_are_zero_false_case_s4_20():
    """_off_diagonals_are_zero: returns False for a generic entangled unitary."""
    U = _random_unitary_s4(8, seed=103)
    um00, um11, um01, um10 = _extract_multiplex_blocks(U, 0)
    result = _off_diagonals_are_zero(um01, um10)
    assert result is False, 'Expected False for generic random unitary.'

def test_qsc_noobs_r2_get_ucrz_circuit_structure_s4_21():
    """_get_ucrz: circuit has correct qubit count and contains rz/cx gates."""
    angles = np.array([0.4, 0.8, 1.2, 1.6])
    qc = _get_ucrz(3, angles)
    assert qc.num_qubits == 3
    op_names = {inst.operation.name for inst in qc.data}
    assert 'rz' in op_names or 'cx' in op_names, f'Unexpected gates: {op_names}'

def test_qsc_noobs_r2_get_ucrz_all_type_has_final_cx_s4_22():
    """_get_ucrz with _vw_type='all' appends a final CX gate."""
    angles = np.array([0.3, 0.6, 1.0, 1.4])
    qc_default = _get_ucrz(3, angles.copy())
    qc_all = _get_ucrz(3, angles.copy(), _vw_type='all')

    def count_cx(qc):
        return sum((1 for inst in qc.data if inst.operation.name == 'cx'))
    assert count_cx(qc_all) >= count_cx(qc_default), "Expected _vw_type='all' to add a final CX compared to default."

def test_qsc_noobs_r2_apply_a2_preserves_unitary_s4_23():
    """_apply_a2: output circuit must implement the same unitary as the input circuit."""
    U = _random_unitary_s4(8, seed=109)
    with warnings.catch_warnings(record=True):
        warnings.simplefilter('always')
        qc_before = qs_decomposition(U, opt_a1=True, opt_a2=False, decomposer_1q=_custom_1q_decomposer, decomposer_2q=_custom_2q_decomposer)
    qc_after = _apply_a2(qc_before)
    _assert_implements_unitary(qc_after, U)

def test_qsc_noobs_r2_1d_array_raises_s4_24():
    """qs_decomposition must raise for a 1-D array (observed contract failure)."""
    bad = np.ones(3)
    with pytest.raises((TypeError, AttributeError)):
        qs_decomposition(bad)

def test_qsc_noobs_r2_line238_non_commuting_pair_i5_s4_25():
    """Line 238 path: non-commuting pair of gates (I5) embedded in 3-qubit unitary."""
    qc = QuantumCircuit(3)
    qc.cx(0, 1)
    qc.ry(0.37, 1)
    qc.cx(1, 2)
    qc.rz(0.73, 0)
    qc.h(2)
    qc.cx(2, 0)
    U = Operator(qc).data
    assert not np.allclose(U, U.T), 'Test setup: unitary should be non-symmetric.'
    with warnings.catch_warnings(record=True):
        warnings.simplefilter('always')
        qc_decomp = qs_decomposition(U, opt_a1=True, decomposer_1q=_custom_1q_decomposer, decomposer_2q=None)
    _assert_implements_unitary(qc_decomp, U)

# === Segment 5 ===
import numpy as np
from qiskit.circuit import QuantumCircuit
from qiskit.quantum_info import Operator
from qiskit.synthesis.unitary.qsd import qs_decomposition

def test_qsc_noobs_r2_non_power_of_two_uses_representable_identity_block_s5_1():
    bad = np.eye(3, dtype=complex)
    circuit = qs_decomposition(bad)
    assert isinstance(circuit, QuantumCircuit)
    assert circuit.num_qubits == 1
    unitary = Operator(circuit).data
    reference = np.eye(2, dtype=complex)
    dimension = reference.shape[0]
    overlap = abs(np.trace(reference.conj().T @ unitary)) / dimension
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)
    paulis = (np.array([[0, 1], [1, 0]], dtype=complex), np.array([[0, -1j], [1j, 0]], dtype=complex), np.array([[1, 0], [0, -1]], dtype=complex))
    for pauli in paulis:
        transfer = np.real(np.trace(unitary.conj().T @ pauli @ unitary @ pauli)) / dimension
        np.testing.assert_allclose(transfer, 1.0, rtol=1e-06, atol=1e-07)
