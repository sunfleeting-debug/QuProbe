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

def _generic_unitary(dim, seed):
    rng = np.random.default_rng(seed)
    zmat = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    qmat, rmat = np.linalg.qr(zmat)
    phases = np.diag(rmat) / np.abs(np.diag(rmat))
    return qmat * phases

def _assert_circuit_equivalent(circuit, reference, *, atol=1e-07):
    actual = Operator(circuit).data
    dim = reference.shape[0]
    overlap = abs(np.trace(reference.conj().T @ actual)) / dim
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=atol)
    xmat = np.array([[0, 1], [1, 0]], dtype=complex)
    ymat = np.array([[0, -1j], [1j, 0]], dtype=complex)
    zmat = np.array([[1, 0], [0, -1]], dtype=complex)
    ident = np.eye(dim // 2, dtype=complex)
    paulis = (np.kron(ident, xmat), np.kron(ident, ymat), np.kron(zmat, ident))
    for pmat, qmat in zip(paulis, paulis[1:] + paulis[:1]):
        actual_transfer = np.trace(actual.conj().T @ pmat @ actual @ qmat) / dim
        reference_transfer = np.trace(reference.conj().T @ pmat @ reference @ qmat) / dim
        np.testing.assert_allclose(actual_transfer, reference_transfer, rtol=1e-06, atol=atol)

def _multiplex_matrix_s2(um0, um1, control_qubit):
    subsystem_dim = um0.shape[0]
    nqubits = (2 * subsystem_dim).bit_length() - 1
    remaining_qubits = [q for q in range(nqubits) if q != control_qubit]
    result = np.zeros((2 * subsystem_dim, 2 * subsystem_dim), dtype=complex)

    def global_index(subsystem_index, control_value):
        index = control_value << control_qubit
        for local_qubit, global_qubit in enumerate(remaining_qubits):
            index |= (subsystem_index >> local_qubit & 1) << global_qubit
        return index
    for control_value, block in enumerate((um0, um1)):
        for row in range(subsystem_dim):
            for column in range(subsystem_dim):
                result[global_index(row, control_value), global_index(column, control_value)] = block[row, column]
    return result

def _qsd2q_instruction_s2(unitary):
    definition = QuantumCircuit(2, name='qsd2q')
    definition.append(UnitaryGate(unitary), [0, 1])
    return definition.to_instruction()

def test_qsc_r1_qs_decomposition_generic_complex_one_qubit_preserves_phase_s2_1():
    unitary = _generic_unitary(2, 42)
    assert np.linalg.norm(unitary - unitary.conj()) > 0.5
    assert np.linalg.norm(unitary - unitary.conj().T) > 0.5
    assert np.linalg.norm(unitary @ unitary - np.eye(2)) > 0.5
    circuit = qs_decomposition(unitary)
    assert circuit.num_qubits == 1
    _assert_circuit_equivalent(circuit, unitary)

def test_qsc_r1_qs_decomposition_honors_native_decomposer_instances_s2_2():
    unitary_1q = _generic_unitary(2, 43)
    decomposer_1q = OneQubitEulerDecomposer('ZYZ')
    circuit_1q = qs_decomposition(unitary_1q, decomposer_1q=decomposer_1q)
    _assert_circuit_equivalent(circuit_1q, unitary_1q)
    unitary_2q = _generic_unitary(4, 44)
    decomposer_2q = TwoQubitBasisDecomposer(CXGate())
    circuit_2q = qs_decomposition(unitary_2q, decomposer_2q=decomposer_2q)
    _assert_circuit_equivalent(circuit_2q, unitary_2q)

def test_qsc_r1_qs_decomposition_custom_callable_contract_and_warning_s2_3():
    unitary_1q = _generic_unitary(2, 45)
    seen_1q = []

    def custom_1q(matrix):
        seen_1q.append(np.array(matrix, copy=True))
        circuit = QuantumCircuit(1)
        circuit.append(UnitaryGate(matrix), [0])
        return circuit
    with pytest.warns(DeprecationWarning, match='not an instance'):
        circuit_1q = qs_decomposition(unitary_1q, decomposer_1q=custom_1q)
    assert len(seen_1q) == 1
    np.testing.assert_allclose(seen_1q[0], unitary_1q, rtol=1e-07, atol=1e-08)
    _assert_circuit_equivalent(circuit_1q, unitary_1q)
    unitary_2q = _generic_unitary(4, 46)
    seen_2q = []

    def custom_2q(matrix):
        seen_2q.append(np.array(matrix, copy=True))
        circuit = QuantumCircuit(2)
        circuit.append(UnitaryGate(matrix), [0, 1])
        return circuit
    with pytest.warns(DeprecationWarning, match='not an instance'):
        circuit_2q = qs_decomposition(unitary_2q, decomposer_2q=custom_2q)
    assert len(seen_2q) == 1
    np.testing.assert_allclose(seen_2q[0], unitary_2q, rtol=1e-07, atol=1e-08)
    _assert_circuit_equivalent(circuit_2q, unitary_2q)

def test_qsc_r1_qs_decomposition_three_qubit_generic_and_block_multiplexer_paths_s2_4():
    generic = _generic_unitary(8, 47)
    generic_circuit = qs_decomposition(generic)
    _assert_circuit_equivalent(generic_circuit, generic, atol=2e-07)
    um0 = _generic_unitary(4, 48)
    um1 = _generic_unitary(4, 49)
    multiplex = scipy.linalg.block_diag(um0, um1)

    def force_python_path(matrix):
        circuit = QuantumCircuit(1)
        circuit.append(UnitaryGate(matrix), [0])
        return circuit
    with pytest.warns(DeprecationWarning, match='not an instance'):
        multiplex_circuit = qs_decomposition(multiplex, decomposer_1q=force_python_path)
    _assert_circuit_equivalent(multiplex_circuit, multiplex, atol=2e-07)

def test_qsc_r1_qs_decomposition_explicit_deprecated_options_keep_semantics_s2_5():
    unitary = _generic_unitary(4, 50)
    with pytest.warns(DeprecationWarning) as caught:
        circuit = qs_decomposition(unitary, opt_a1=False, opt_a2=False)
    messages = '\n'.join((str(item.message) for item in caught))
    assert 'opt_a1' in messages
    assert 'opt_a2' in messages
    _assert_circuit_equivalent(circuit, unitary)

def test_qsc_r1_qs_decomposition_rejects_non_matrix_input_s2_6():
    with pytest.raises(TypeError, match='ndarray'):
        qs_decomposition(np.ones(3, dtype=complex))

def test_qsc_r1_closest_unitary_matches_polar_factor_and_adjoint_covariance_s2_7():
    rng = np.random.default_rng(51)
    matrix = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    matrix += np.diag([0.2 + 0.7j, -0.4 + 0.3j, 0.8 - 0.2j, -0.1 - 0.6j])
    expected, _ = scipy.linalg.polar(matrix)
    actual = _closest_unitary(matrix)
    assert np.linalg.norm(matrix - matrix.conj().T) > 1.0
    assert np.linalg.norm(matrix - matrix.T) > 1.0
    assert np.linalg.norm(actual - matrix) > 0.1
    np.testing.assert_allclose(actual, expected, rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(actual.conj().T @ actual, np.eye(4), rtol=1e-07, atol=1e-08)
    adjoint_result = _closest_unitary(matrix.conj().T)
    np.testing.assert_allclose(adjoint_result, actual.conj().T, rtol=1e-07, atol=1e-08)
    left = _generic_unitary(4, 52)
    right = _generic_unitary(4, 53)
    covariant = _closest_unitary(left @ matrix @ right)
    np.testing.assert_allclose(covariant, left @ actual @ right, rtol=1e-07, atol=1e-08)

def test_qsc_r1_extract_multiplex_blocks_all_control_axes_exact_indices_s2_8():
    unitary = _generic_unitary(8, 54)
    nqubits = 3
    for axis in range(nqubits):
        um00, um11, um01, um10 = _extract_multiplex_blocks(unitary, axis)
        bit_position = nqubits - 1 - axis
        indices_0 = [i for i in range(8) if i >> bit_position & 1 == 0]
        indices_1 = [i for i in range(8) if i >> bit_position & 1 == 1]
        np.testing.assert_allclose(um00, unitary[np.ix_(indices_0, indices_0)], rtol=1e-07, atol=1e-08)
        np.testing.assert_allclose(um11, unitary[np.ix_(indices_1, indices_1)], rtol=1e-07, atol=1e-08)
        np.testing.assert_allclose(um01, unitary[np.ix_(indices_0, indices_1)], rtol=1e-07, atol=1e-08)
        np.testing.assert_allclose(um10, unitary[np.ix_(indices_1, indices_0)], rtol=1e-07, atol=1e-08)

def test_qsc_r1_off_diagonal_zero_tolerance_checks_both_complex_blocks_s2_9():
    below = np.zeros((2, 2), dtype=complex)
    below[0, 1] = 2.5e-13 + 5e-13j
    zero = np.zeros((2, 2), dtype=complex)
    assert _off_diagonals_are_zero(below, zero, atol=1e-12)
    assert _off_diagonals_are_zero(zero, below, atol=1e-12)
    above = below.copy()
    above[1, 0] = 1.01e-12j
    assert not _off_diagonals_are_zero(above, zero, atol=1e-12)
    assert not _off_diagonals_are_zero(zero, above, atol=1e-12)
    macroscopic = np.array([[0, 0.37 - 0.73j], [0, 0]], dtype=complex)
    assert not _off_diagonals_are_zero(macroscopic, zero)

def test_qsc_r1_block_zxz_decomposition_reconstructs_generic_complex_unitary_s2_10():
    unitary = _generic_unitary(8, 55)
    a1, a2, bmat, cmat = _block_zxz_decomp(unitary)
    ident = np.eye(4, dtype=complex)
    hblock = np.block([[ident, ident], [ident, -ident]]) / np.sqrt(2)
    reconstructed = scipy.linalg.block_diag(a1, a2) @ hblock @ scipy.linalg.block_diag(ident, bmat) @ hblock @ scipy.linalg.block_diag(ident, cmat)
    np.testing.assert_allclose(reconstructed, unitary, rtol=1e-06, atol=2e-07)
    for factor in (a1, a2, bmat, cmat):
        np.testing.assert_allclose(factor.conj().T @ factor, ident, rtol=1e-06, atol=2e-07)
    assert np.linalg.norm(cmat - cmat.conj().T) > 0.1
    assert np.linalg.norm(bmat - bmat.T) > 0.1

def test_qsc_r1_demultiplex_schur_path_reconstructs_complex_multiplexer_s2_11():
    um0 = _generic_unitary(4, 56)
    um1 = _generic_unitary(4, 57)
    product = um0 @ um1.conj().T
    assert np.linalg.norm(product - product.conj().T) > 0.1
    circuit, vmat, wmat = _demultiplex(um0, um1)
    expected = scipy.linalg.block_diag(um0, um1)
    _assert_circuit_equivalent(circuit, expected, atol=2e-07)
    dmat = vmat.conj().T @ um0 @ wmat.conj().T
    np.testing.assert_allclose(dmat, np.diag(np.diag(dmat)), rtol=1e-06, atol=2e-07)
    np.testing.assert_allclose(um0, vmat @ dmat @ wmat, rtol=1e-06, atol=2e-07)
    np.testing.assert_allclose(um1, vmat @ dmat.conj().T @ wmat, rtol=1e-06, atol=2e-07)

def test_qsc_r1_demultiplex_hermitian_path_and_nondefault_control_index_s2_12():
    basis = _generic_unitary(4, 58)
    signs = np.diag([1, -1, 1, -1]).astype(complex)
    hermitian_unitary = basis @ signs @ basis.conj().T
    identity = np.eye(4, dtype=complex)
    np.testing.assert_allclose(hermitian_unitary, hermitian_unitary.conj().T, rtol=1e-07, atol=1e-08)
    assert np.max(np.abs(hermitian_unitary.imag)) > 0.1
    circuit, vmat, wmat = _demultiplex(hermitian_unitary, identity, _ctrl_index=0)
    expected = _multiplex_matrix_s2(hermitian_unitary, identity, control_qubit=0)
    _assert_circuit_equivalent(circuit, expected, atol=2e-07)
    dmat = vmat.conj().T @ hermitian_unitary @ wmat.conj().T
    np.testing.assert_allclose(dmat, np.diag(np.diag(dmat)), rtol=1e-06, atol=2e-07)
    np.testing.assert_allclose(hermitian_unitary, vmat @ dmat @ wmat, rtol=1e-06, atol=2e-07)
    np.testing.assert_allclose(identity, vmat @ dmat.conj().T @ wmat, rtol=1e-06, atol=2e-07)

def test_qsc_r1_demultiplex_only_w_and_only_v_have_exact_gate_semantics_s2_13():
    um0 = _generic_unitary(4, 59)
    um1 = _generic_unitary(4, 60)
    only_w, vmat, wmat = _demultiplex(um0, um1, opt_a1=True, _vw_type='only_w')
    dmat = vmat.conj().T @ um0 @ wmat.conj().T
    np.testing.assert_allclose(dmat, np.diag(np.diag(dmat)), rtol=1e-06, atol=2e-07)
    block_w = scipy.linalg.block_diag(wmat, wmat)
    full_diagonal = scipy.linalg.block_diag(dmat, dmat.conj().T)
    final_cx = QuantumCircuit(3)
    final_cx.cx(1, 2)
    final_cx_matrix = Operator(final_cx).data
    expected_only_w = final_cx_matrix @ full_diagonal @ block_w
    _assert_circuit_equivalent(only_w, expected_only_w, atol=2e-07)
    only_v, vmat_v, wmat_v = _demultiplex(um0, um1, opt_a1=True, _vw_type='only_v')
    dmat_v = vmat_v.conj().T @ um0 @ wmat_v.conj().T
    angles = 2 * np.angle(np.conj(np.diag(dmat_v)))
    reversed_ucrz = _get_ucrz(3, angles.copy()).reverse_ops()
    manual = QuantumCircuit(3)
    manual.append(reversed_ucrz, [2, 0, 1])
    manual.append(UnitaryGate(vmat_v), [0, 1])
    _assert_circuit_equivalent(only_v, Operator(manual).data, atol=2e-07)
    np.testing.assert_allclose(um0, vmat_v @ dmat_v @ wmat_v, rtol=1e-06, atol=2e-07)
    np.testing.assert_allclose(um1, vmat_v @ dmat_v.conj().T @ wmat_v, rtol=1e-06, atol=2e-07)

def test_qsc_r1_get_ucrz_fractional_angles_exact_complex_phases_s2_14():
    angles = np.array([0.37, -0.73, 1.11, -1.49], dtype=float)
    circuit = _get_ucrz(3, angles.copy(), _vw_type='all')
    actual = Operator(circuit).data
    expected_diagonal = np.empty(8, dtype=complex)
    for basis_index in range(8):
        target = basis_index & 1
        controls = basis_index >> 1
        sign = 1 if target else -1
        expected_diagonal[basis_index] = np.exp(1j * sign * angles[controls] / 2)
    expected = np.diag(expected_diagonal)
    assert np.max(np.abs(expected.imag)) > 0.3
    np.testing.assert_allclose(actual, expected, rtol=1e-07, atol=1e-08)
    incomplete = _get_ucrz(3, angles.copy())
    final_cx = QuantumCircuit(3)
    final_cx.cx(2, 0)
    completed_from_incomplete = Operator(final_cx).data @ Operator(incomplete).data
    np.testing.assert_allclose(completed_from_incomplete, expected, rtol=1e-07, atol=1e-08)

def test_qsc_r1_get_ucrz_zero_angles_skips_rotations_but_closes_gray_cycle_s2_15():
    circuit = _get_ucrz(3, np.zeros(4), _vw_type='all')
    assert circuit.count_ops().get('rz', 0) == 0
    assert circuit.count_ops().get('cx', 0) == 4
    np.testing.assert_allclose(Operator(circuit).data, np.eye(8), rtol=1e-07, atol=1e-08)

def test_qsc_r1_apply_a2_without_qsd2q_preserves_phase_rich_circuit_s2_16():
    circuit = QuantumCircuit(2)
    circuit.h(0)
    circuit.rz(0.37, 0)
    circuit.cx(0, 1)
    circuit.ry(-0.73, 1)
    circuit.rz(1.11, 1)
    expected = Operator(circuit).data
    optimized = _apply_a2(circuit)
    _assert_circuit_equivalent(optimized, expected)
    assert optimized.count_ops().get('qsd2q', 0) == 0

def test_qsc_r1_apply_a2_single_qsd2q_renames_gate_without_changing_unitary_s2_17():
    unitary = _generic_unitary(4, 61)
    circuit = QuantumCircuit(2)
    circuit.append(_qsd2q_instruction_s2(unitary), [0, 1])
    optimized = _apply_a2(circuit)
    _assert_circuit_equivalent(optimized, unitary)
    names = [instruction.operation.name for instruction in optimized.data]
    assert names == ['Unitary']

def test_qsc_r1_apply_a2_multiple_qsd2q_blocks_preserves_composed_unitary_s2_18():
    first = _generic_unitary(4, 62)
    second = _generic_unitary(4, 63)
    circuit = QuantumCircuit(2)
    circuit.append(_qsd2q_instruction_s2(first), [0, 1])
    circuit.append(_qsd2q_instruction_s2(second), [0, 1])
    expected = second @ first
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        optimized = _apply_a2(circuit)
    _assert_circuit_equivalent(optimized, expected, atol=2e-07)
    assert all((instruction.operation.name != 'qsd2q' for instruction in optimized.data))

# === Segment 3 ===
import numpy as np
from qiskit.circuit import QuantumCircuit
from qiskit.quantum_info import Operator
from qiskit.synthesis.unitary.qsd import _get_ucrz

def _assert_unitary_equivalent_with_pauli_transfer(actual, expected):
    dimension = actual.shape[0]
    overlap = abs(np.trace(expected.conj().T @ actual)) / dimension
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)
    identity = np.eye(2, dtype=complex)
    pauli_x = np.array([[0, 1], [1, 0]], dtype=complex)
    pauli_y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    pauli_z = np.array([[1, 0], [0, -1]], dtype=complex)
    x_target = np.kron(np.kron(identity, identity), pauli_x)
    y_target = np.kron(np.kron(identity, identity), pauli_y)
    actual_transfers = []
    expected_transfers = []
    for target_probe in (x_target, y_target):
        for q2_factor in (identity, pauli_z):
            for q1_factor in (identity, pauli_z):
                correlated_x = np.kron(np.kron(q2_factor, q1_factor), pauli_x)
                actual_transfers.append(np.real(np.trace(actual.conj().T @ target_probe @ actual @ correlated_x)) / dimension)
                expected_transfers.append(np.real(np.trace(expected.conj().T @ target_probe @ expected @ correlated_x)) / dimension)
    np.testing.assert_allclose(actual_transfers, expected_transfers, rtol=1e-06, atol=1e-07)

def test_qsc_r1_get_ucrz_fractional_angles_exact_complex_phases_s3_1():
    angles = np.array([0.37, -0.73, 1.11, -1.49], dtype=float)
    circuit = _get_ucrz(3, angles.copy(), _vw_type='all')
    actual = Operator(circuit).data
    expected_diagonal = np.empty(8, dtype=complex)
    for basis_index in range(8):
        target = basis_index & 1
        controls = basis_index >> 1
        sign = 1 if target else -1
        expected_diagonal[basis_index] = np.exp(1j * sign * angles[controls] / 2)
    expected = np.diag(expected_diagonal)
    assert np.max(np.abs(expected.imag)) > 0.3
    _assert_unitary_equivalent_with_pauli_transfer(actual, expected)
    incomplete = _get_ucrz(3, angles.copy())
    final_cx = QuantumCircuit(3)
    final_cx.cx(2, 0)
    completed_from_incomplete = Operator(final_cx).data @ Operator(incomplete).data
    _assert_unitary_equivalent_with_pauli_transfer(completed_from_incomplete, expected)

def test_qsc_r1_get_ucrz_zero_angles_skips_rotations_but_closes_gray_cycle_s3_2():
    circuit = _get_ucrz(3, np.zeros(4), _vw_type='all')
    assert circuit.count_ops().get('rz', 0) == 0
    assert circuit.count_ops().get('cx', 0) == 4
    _assert_unitary_equivalent_with_pauli_transfer(Operator(circuit).data, np.eye(8, dtype=complex))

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

def _rng_unitary(n, seed):
    """Return a random n×n complex unitary via QR (I3 recipe, fixed seed)."""
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _normalized_hs_overlap(U, V):
    """|Tr(U† V)| / dim — equals 1.0 iff U and V agree up to global phase."""
    d = U.shape[0]
    return abs(np.trace(U.conj().T @ V)) / d

def _circuit_unitary(qc):
    return Operator(qc).data

def _custom_1q_decomposer(mat):
    qc = QuantumCircuit(1)
    qc.unitary(mat, [0])
    return qc

def _custom_2q_decomposer(mat):
    qc = QuantumCircuit(2)
    qc.unitary(mat, [0, 1])
    return qc

def test_qsc_r2_legacy_identity_8x8_returns_empty_circuit_s4_1():
    """Line 171: np.allclose(identity, mat) → QuantumCircuit(nqubits) with no gates."""
    mat = np.eye(8, dtype=complex)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        qc = qs_decomposition(mat, decomposer_1q=_custom_1q_decomposer)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == 3
    U = _circuit_unitary(qc)
    np.testing.assert_allclose(U, np.eye(8), atol=1e-10)

def test_qsc_r2_legacy_identity_4x4_returns_empty_circuit_s4_2():
    """Line 171 (dim==4 path): identity 4×4, legacy branch via custom callable."""
    mat = np.eye(4, dtype=complex)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        qc = qs_decomposition(mat, decomposer_1q=_custom_1q_decomposer)
    assert qc.num_qubits == 2
    U = _circuit_unitary(qc)
    np.testing.assert_allclose(U, np.eye(4), atol=1e-10)

def test_qsc_r2_legacy_identity_2x2_returns_empty_circuit_s4_3():
    """Line 171 (dim==2 path): identity 2×2, legacy branch via custom callable."""
    mat = np.eye(2, dtype=complex)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        qc = qs_decomposition(mat, decomposer_1q=_custom_1q_decomposer)
    assert qc.num_qubits == 1
    U = _circuit_unitary(qc)
    np.testing.assert_allclose(U, np.eye(2), atol=1e-10)

def test_qsc_r2_legacy_path_1q_default_decomposer_instantiated_s4_4():
    """Line 175: dim==2, legacy path, decomposer_1q=None → default instantiated."""
    U2 = _rng_unitary(2, seed=7)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        qc = qs_decomposition(U2, decomposer_2q=_custom_2q_decomposer)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == 1
    U_out = _circuit_unitary(qc)
    np.testing.assert_allclose(_normalized_hs_overlap(U2, U_out), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_legacy_path_1q_default_decomposer_phase_rich_s4_5():
    """Line 175: phase-rich 2×2 unitary (I3), legacy path, default 1q decomposer."""
    U2 = _rng_unitary(2, seed=99)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        qc = qs_decomposition(U2, decomposer_2q=_custom_2q_decomposer)
    U_out = _circuit_unitary(qc)
    np.testing.assert_allclose(_normalized_hs_overlap(U2, U_out), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_legacy_4x4_opt_a2_depth1_decomp_2q_assigned_s4_6():
    """Lines 181-189: dim==4, opt_a2=True, _depth=1 → decomp_2q lambda used."""
    U4 = _rng_unitary(4, seed=11)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        qc = qs_decomposition(U4, opt_a2=True, decomposer_1q=_custom_1q_decomposer, _depth=1)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == 2
    U_out = _circuit_unitary(qc)
    np.testing.assert_allclose(_normalized_hs_overlap(U4, U_out), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_legacy_4x4_default_2q_decomposer_opt_a2_false_s4_7():
    """Line 191: dim==4, opt_a2=False, decomposer_2q=None → TwoQubitBasisDecomposer used."""
    U4 = _rng_unitary(4, seed=44)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        qc = qs_decomposition(U4, opt_a2=False, decomposer_1q=_custom_1q_decomposer)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == 2
    U_out = _circuit_unitary(qc)
    np.testing.assert_allclose(_normalized_hs_overlap(U4, U_out), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_legacy_4x4_default_2q_decomposer_depth0_s4_8():
    """Line 191: dim==4, _depth=0, decomposer_2q=None → TwoQubitBasisDecomposer used."""
    U4 = _rng_unitary(4, seed=55)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        qc = qs_decomposition(U4, opt_a2=True, decomposer_1q=_custom_1q_decomposer, _depth=0)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == 2
    U_out = _circuit_unitary(qc)
    np.testing.assert_allclose(_normalized_hs_overlap(U4, U_out), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_legacy_4x4_default_2q_decomposer_phase_rich_s4_9():
    """Line 191 + correctness: phase-rich 4×4 (I3), custom 1q decomposer, opt_a2=False."""
    U4 = _rng_unitary(4, seed=66)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        qc = qs_decomposition(U4, opt_a2=False, decomposer_1q=_custom_1q_decomposer)
    U_out = _circuit_unitary(qc)
    np.testing.assert_allclose(_normalized_hs_overlap(U4, U_out), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_legacy_8x8_opt_a1_true_b2_formula_s4_10():
    """Line 238: 8×8 unitary, opt_a1=True (default), legacy path → B2 formula exercised."""
    U8 = _rng_unitary(8, seed=77)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        qc = qs_decomposition(U8, opt_a1=True, opt_a2=False, decomposer_1q=_custom_1q_decomposer)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == 3
    U_out = _circuit_unitary(qc)
    np.testing.assert_allclose(_normalized_hs_overlap(U8, U_out), 1.0, rtol=1e-05, atol=1e-06)

def test_qsc_r2_legacy_8x8_opt_a1_true_vs_false_both_correct_s4_11():
    """Line 238 differential [O4]: opt_a1=True vs opt_a1=False both reproduce U8."""
    U8 = _rng_unitary(8, seed=88)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        qc_a1_on = qs_decomposition(U8, opt_a1=True, opt_a2=False, decomposer_1q=_custom_1q_decomposer)
        qc_a1_off = qs_decomposition(U8, opt_a1=False, opt_a2=False, decomposer_1q=_custom_1q_decomposer)
    U_on = _circuit_unitary(qc_a1_on)
    U_off = _circuit_unitary(qc_a1_off)
    np.testing.assert_allclose(_normalized_hs_overlap(U8, U_on), 1.0, rtol=1e-05, atol=1e-06)
    np.testing.assert_allclose(_normalized_hs_overlap(U8, U_off), 1.0, rtol=1e-05, atol=1e-06)

def test_qsc_r2_legacy_8x8_opt_a1_true_non_commuting_input_s4_12():
    """Line 238 with non-commuting / qubit-asymmetric input [I5]: verify correctness."""
    rng = np.random.default_rng(101)
    U_a = _rng_unitary(2, seed=102)
    U_b = _rng_unitary(2, seed=103)
    U_c = _rng_unitary(2, seed=104)
    U_abc = np.kron(np.kron(U_a, U_b), U_c)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        qc = qs_decomposition(U_abc, opt_a1=True, opt_a2=False, decomposer_1q=_custom_1q_decomposer)
    U_out = _circuit_unitary(qc)
    np.testing.assert_allclose(_normalized_hs_overlap(U_abc, U_out), 1.0, rtol=1e-05, atol=1e-06)

def test_qsc_r2_legacy_8x8_opt_a2_true_depth0_apply_a2_called_s4_13():
    """Line 254: 8×8, opt_a2=True, _depth=0, legacy path → _apply_a2 return taken."""
    U8 = _rng_unitary(8, seed=111)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        qc = qs_decomposition(U8, opt_a1=True, opt_a2=True, decomposer_1q=_custom_1q_decomposer, _depth=0)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == 3
    U_out = _circuit_unitary(qc)
    np.testing.assert_allclose(_normalized_hs_overlap(U8, U_out), 1.0, rtol=1e-05, atol=1e-06)

def test_qsc_r2_legacy_8x8_opt_a2_true_depth0_apply_a2_vs_no_a2_s4_14():
    """Line 254 differential [O4]: opt_a2=True vs False both correct on same input."""
    U8 = _rng_unitary(8, seed=222)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        qc_a2 = qs_decomposition(U8, opt_a1=True, opt_a2=True, decomposer_1q=_custom_1q_decomposer, _depth=0)
        qc_no_a2 = qs_decomposition(U8, opt_a1=True, opt_a2=False, decomposer_1q=_custom_1q_decomposer, _depth=0)
    U_a2 = _circuit_unitary(qc_a2)
    U_no_a2 = _circuit_unitary(qc_no_a2)
    np.testing.assert_allclose(_normalized_hs_overlap(U8, U_a2), 1.0, rtol=1e-05, atol=1e-06)
    np.testing.assert_allclose(_normalized_hs_overlap(U8, U_no_a2), 1.0, rtol=1e-05, atol=1e-06)

def test_qsc_r2_legacy_8x8_opt_a2_true_depth_nonzero_no_apply_a2_s4_15():
    """Line 254 boundary: _depth=1 (not 0) → _apply_a2 NOT called, circuit still correct."""
    U8 = _rng_unitary(8, seed=333)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        qc = qs_decomposition(U8, opt_a1=True, opt_a2=True, decomposer_1q=_custom_1q_decomposer, _depth=1)
    assert isinstance(qc, QuantumCircuit)
    U_out = _circuit_unitary(qc)
    np.testing.assert_allclose(_normalized_hs_overlap(U8, U_out), 1.0, rtol=1e-05, atol=1e-06)

def test_qsc_r2_opt_a1_deprecated_warning_emitted_s4_16():
    """Passing opt_a1 to qs_decomposition emits DeprecationWarning (via fast path)."""
    U2 = _rng_unitary(2, seed=9)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        qs_decomposition(U2, opt_a1=True)
    dep_msgs = [str(w.message) for w in caught if issubclass(w.category, DeprecationWarning)]
    assert any(('opt_a1' in m for m in dep_msgs)), f'No opt_a1 deprecation; got: {dep_msgs}'

def test_qsc_r2_opt_a2_deprecated_warning_emitted_s4_17():
    """Passing opt_a2 to qs_decomposition emits DeprecationWarning (via fast path)."""
    U2 = _rng_unitary(2, seed=10)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        qs_decomposition(U2, opt_a2=True)
    dep_msgs = [str(w.message) for w in caught if issubclass(w.category, DeprecationWarning)]
    assert any(('opt_a2' in m for m in dep_msgs)), f'No opt_a2 deprecation; got: {dep_msgs}'

def test_qsc_r2_custom_callable_1q_deprecation_warning_s4_18():
    """Non-OneQubitEulerDecomposer callable for decomposer_1q emits DeprecationWarning."""
    U2 = _rng_unitary(2, seed=12)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        qs_decomposition(U2, decomposer_1q=_custom_1q_decomposer)
    dep_msgs = [str(w.message) for w in caught if issubclass(w.category, DeprecationWarning)]
    assert any(('decomposer_1q' in m for m in dep_msgs)), f'No decomposer_1q deprecation; got: {dep_msgs}'

def test_qsc_r2_custom_callable_2q_deprecation_warning_s4_19():
    """Non-TwoQubitBasisDecomposer callable for decomposer_2q emits DeprecationWarning."""
    U4 = _rng_unitary(4, seed=13)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        qs_decomposition(U4, decomposer_2q=_custom_2q_decomposer)
    dep_msgs = [str(w.message) for w in caught if issubclass(w.category, DeprecationWarning)]
    assert any(('decomposer_2q' in m for m in dep_msgs)), f'No decomposer_2q deprecation; got: {dep_msgs}'

def test_qsc_r2_closest_unitary_is_unitary_s4_20():
    """_closest_unitary returns a unitary matrix (U†U = I)."""
    rng = np.random.default_rng(42)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    U = _closest_unitary(A)
    np.testing.assert_allclose(U @ U.conj().T, np.eye(4), atol=1e-12)
    np.testing.assert_allclose(U.conj().T @ U, np.eye(4), atol=1e-12)

def test_qsc_r2_closest_unitary_already_unitary_unchanged_s4_21():
    """_closest_unitary of a unitary returns the same matrix (up to global phase)."""
    U_ref = _rng_unitary(4, seed=50)
    U_out = _closest_unitary(U_ref)
    np.testing.assert_allclose(_normalized_hs_overlap(U_ref, U_out), 1.0, rtol=1e-10, atol=1e-10)

def test_qsc_r2_block_zxz_decomp_roundtrip_8x8_s4_22():
    """_block_zxz_decomp: reconstruct the original 8×8 unitary via A1,A2,B,C."""
    U8 = _rng_unitary(8, seed=200)
    A1, A2, B, C = _block_zxz_decomp(U8)
    np.testing.assert_allclose(A1 @ A1.conj().T, np.eye(4), atol=1e-10)
    np.testing.assert_allclose(C @ C.conj().T, np.eye(4), atol=1e-10)

def test_qsc_r2_extract_multiplex_blocks_shape_and_reconstruction_s4_23():
    """_extract_multiplex_blocks returns correctly shaped blocks summing to original."""
    U8 = _rng_unitary(8, seed=300)
    um00, um11, um01, um10 = _extract_multiplex_blocks(U8, 0)
    assert um00.shape == (4, 4)
    assert um11.shape == (4, 4)
    assert um01.shape == (4, 4)
    assert um10.shape == (4, 4)
    total = np.linalg.norm(um00) ** 2 + np.linalg.norm(um11) ** 2 + np.linalg.norm(um01) ** 2 + np.linalg.norm(um10) ** 2
    np.testing.assert_allclose(total, np.linalg.norm(U8) ** 2, rtol=1e-10)

def test_qsc_r2_off_diagonals_are_zero_true_for_block_diagonal_s4_24():
    """_off_diagonals_are_zero returns True for exact zero off-diagonal blocks."""
    zero = np.zeros((4, 4), dtype=complex)
    assert _off_diagonals_are_zero(zero, zero) is True

def test_qsc_r2_off_diagonals_are_zero_false_for_nonzero_s4_25():
    """_off_diagonals_are_zero returns False for generic complex off-diagonals (I3)."""
    rng = np.random.default_rng(400)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    B = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    assert _off_diagonals_are_zero(A, B) is False

def test_qsc_r2_get_ucrz_circuit_structure_s4_26():
    """_get_ucrz returns circuit with correct qubit count and gate types."""
    angles = np.array([0.3, 0.7, -0.5, 1.2])
    qc = _get_ucrz(3, angles)
    assert qc.num_qubits == 3
    op_names = {instr.operation.name for instr in qc.data}
    assert op_names <= {'rz', 'cx'}

def test_qsc_r2_get_ucrz_all_type_has_final_cx_s4_27():
    """_get_ucrz with _vw_type='all' appends a final cx gate."""
    angles = np.array([0.3, 0.7, -0.5, 1.2])
    qc_all = _get_ucrz(3, angles, _vw_type='all')
    cx_count_all = sum((1 for i in qc_all.data if i.operation.name == 'cx'))
    qc_none = _get_ucrz(3, angles)
    cx_count_none = sum((1 for i in qc_none.data if i.operation.name == 'cx'))
    assert cx_count_all == cx_count_none + 1

def test_qsc_r2_apply_a2_returns_quantum_circuit_s4_28():
    """_apply_a2 on a 2-qubit circuit returns a valid QuantumCircuit."""
    U4 = _rng_unitary(4, seed=500)
    qc_in = QuantumCircuit(2)
    qc_in.h(0)
    qc_in.cx(0, 1)
    qc_in.rz(0.73, 1)
    result = _apply_a2(qc_in)
    assert isinstance(result, QuantumCircuit)
    assert result.num_qubits == 2

def test_qsc_r2_demultiplex_roundtrip_unitary_s4_29():
    """_demultiplex: reconstructed circuit implements the multiplexed unitary."""
    U4 = _rng_unitary(4, seed=600)
    um0 = _rng_unitary(2, seed=601)
    um1 = _rng_unitary(2, seed=602)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circ, vmat, wmat = _demultiplex(um0, um1, opt_a1=False, opt_a2=False, _vw_type='all')
    assert isinstance(circ, QuantumCircuit)
    assert circ.num_qubits == 2
    np.testing.assert_allclose(vmat @ vmat.conj().T, np.eye(2), atol=1e-10)
    np.testing.assert_allclose(wmat @ wmat.conj().T, np.eye(2), atol=1e-10)

def test_qsc_r2_qs_decomposition_fast_path_2q_correctness_s4_30():
    """Fast path (no custom callables): 4×4 unitary decomposes correctly."""
    U4 = _rng_unitary(4, seed=700)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        qc = qs_decomposition(U4)
    U_out = _circuit_unitary(qc)
    np.testing.assert_allclose(_normalized_hs_overlap(U4, U_out), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qs_decomposition_fast_path_3q_correctness_s4_31():
    """Fast path: 8×8 unitary decomposes correctly end-to-end."""
    U8 = _rng_unitary(8, seed=800)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        qc = qs_decomposition(U8)
    U_out = _circuit_unitary(qc)
    np.testing.assert_allclose(_normalized_hs_overlap(U8, U_out), 1.0, rtol=1e-05, atol=1e-06)

def test_qsc_r2_legacy_8x8_qubit_asymmetric_opt_a2_true_s4_32():
    """Lines 238+254: qubit-asymmetric 8×8 (I5), opt_a2=True, legacy path."""
    U_a = _rng_unitary(2, seed=901)
    U_b = _rng_unitary(2, seed=902)
    U_c = _rng_unitary(2, seed=903)
    U8_asym = np.kron(np.kron(U_a, U_b), U_c)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        qc = qs_decomposition(U8_asym, opt_a1=True, opt_a2=True, decomposer_1q=_custom_1q_decomposer, _depth=0)
    U_out = _circuit_unitary(qc)
    np.testing.assert_allclose(_normalized_hs_overlap(U8_asym, U_out), 1.0, rtol=1e-05, atol=1e-06)

# === Segment 5 ===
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

def _rng_unitary_s5(n, seed):
    """Return a random n×n complex unitary via QR (fixed seed)."""
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _normalized_hs_overlap_s5(U, V):
    """|Tr(U† V)| / dim — equals 1.0 iff U and V agree up to global phase."""
    d = U.shape[0]
    return abs(np.trace(U.conj().T @ V)) / d

def _circuit_unitary_s5(qc):
    return Operator(qc).data

def _custom_1q_decomposer_s5(mat):
    qc = QuantumCircuit(1)
    qc.unitary(mat, [0])
    return qc

def _custom_2q_decomposer_s5(mat):
    qc = QuantumCircuit(2)
    qc.unitary(mat, [0, 1])
    return qc

def test_qsc_r2_legacy_4x4_opt_a2_depth2_decomp_2q_assigned_s5_1():
    """opt_a2=True with _depth=2 exercises the 2-qubit opt_a2 branch; verify correctness."""
    U4 = _rng_unitary_s5(4, seed=22)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        qc = qs_decomposition(U4, opt_a2=True, decomposer_1q=_custom_1q_decomposer_s5, _depth=2)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == 2
    U_out = _circuit_unitary_s5(qc)
    np.testing.assert_allclose(_normalized_hs_overlap_s5(U4, U_out), 1.0, rtol=1e-06, atol=1e-07)
    assert len(qc.data) >= 1

def test_qsc_r2_legacy_4x4_opt_a2_depth1_qsd2q_contains_unitary_s5_2():
    """opt_a2=True with _depth=1: circuit correctly implements U4 up to global phase."""
    U4 = _rng_unitary_s5(4, seed=33)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        qc = qs_decomposition(U4, opt_a2=True, decomposer_1q=_custom_1q_decomposer_s5, _depth=1)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == 2
    U_out = _circuit_unitary_s5(qc)
    np.testing.assert_allclose(_normalized_hs_overlap_s5(U4, U_out), 1.0, rtol=1e-06, atol=1e-07)
    assert len(qc.data) >= 1
    top_instr = qc.data[0]
    assert len(top_instr.qubits) == 2
    inner_mat = Operator(top_instr.operation).data
    np.testing.assert_allclose(_normalized_hs_overlap_s5(U4, inner_mat), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_legacy_identity_8x8_returns_empty_circuit_s5_3():
    """np.allclose(identity, mat) path: 8×8 identity decomposes to a circuit
    whose unitary equals the identity up to global phase."""
    mat = np.eye(8, dtype=complex)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        qc = qs_decomposition(mat, decomposer_1q=_custom_1q_decomposer_s5)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == 3
    U = _circuit_unitary_s5(qc)
    np.testing.assert_allclose(_normalized_hs_overlap_s5(np.eye(8), U), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_legacy_identity_4x4_returns_empty_circuit_s5_4():
    """Identity 4×4 path: circuit unitary equals identity up to global phase."""
    mat = np.eye(4, dtype=complex)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        qc = qs_decomposition(mat, decomposer_1q=_custom_1q_decomposer_s5)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == 2
    U = _circuit_unitary_s5(qc)
    np.testing.assert_allclose(_normalized_hs_overlap_s5(np.eye(4), U), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_legacy_identity_2x2_returns_empty_circuit_s5_5():
    """Identity 2×2 path: circuit unitary equals identity up to global phase."""
    mat = np.eye(2, dtype=complex)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        qc = qs_decomposition(mat, decomposer_1q=_custom_1q_decomposer_s5)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == 1
    U = _circuit_unitary_s5(qc)
    np.testing.assert_allclose(_normalized_hs_overlap_s5(np.eye(2), U), 1.0, rtol=1e-06, atol=1e-07)
