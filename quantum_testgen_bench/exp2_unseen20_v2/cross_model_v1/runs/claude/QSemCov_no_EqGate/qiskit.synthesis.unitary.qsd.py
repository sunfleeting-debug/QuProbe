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

def _rng():
    return np.random.default_rng(42)

def _random_unitary_s2(d, seed=42):
    """Generic complex unitary via QR of Ginibre matrix (I3)."""
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _assert_unitary_equiv(qc: QuantumCircuit, U_ref: np.ndarray, atol=1e-06):
    """Gauge-invariant: normalized Hilbert-Schmidt overlap == 1."""
    U = Operator(qc).data
    d = U_ref.shape[0]
    overlap = abs(np.trace(U_ref.conj().T @ U)) / d
    np.testing.assert_allclose(overlap, 1.0, atol=atol, err_msg='Circuit does not implement the target unitary up to global phase')

def _custom_1q_decomposer(mat: np.ndarray) -> QuantumCircuit:
    """A plain callable (not OneQubitEulerDecomposer) that wraps a 1-qubit unitary."""
    qc = QuantumCircuit(1)
    qc.unitary(mat, [0])
    return qc

def _custom_2q_decomposer(mat: np.ndarray) -> QuantumCircuit:
    """A plain callable (not TwoQubitBasisDecomposer) that wraps a 2-qubit unitary."""
    qc = QuantumCircuit(2)
    qc.unitary(mat, [0, 1])
    return qc

def _force_legacy_path(mat, **kwargs):
    """
    Force execution into the legacy-callable branch (line 165+) by providing
    a custom decomposer_1q callable that is NOT a OneQubitEulerDecomposer
    instance. This bypasses the fast Rust path at line 150-162.
    """
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        return qs_decomposition(mat, decomposer_1q=_custom_1q_decomposer, **kwargs)

def _force_legacy_path_2q(mat, **kwargs):
    """
    Force execution into the legacy-callable branch using a custom
    decomposer_2q callable that is NOT a TwoQubitBasisDecomposer instance.
    """
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        return qs_decomposition(mat, decomposer_2q=_custom_2q_decomposer, **kwargs)

def test_qsc_r2_identity_2x2_returns_empty_circuit_s2_1():
    """Line 171: np.allclose(identity, mat) path for 1-qubit identity."""
    mat = np.eye(2, dtype=complex)
    qc = _force_legacy_path(mat)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == 1
    assert len(qc.data) == 0

def test_qsc_r2_identity_4x4_returns_empty_circuit_s2_2():
    """Line 171: np.allclose(identity, mat) path for 2-qubit identity."""
    mat = np.eye(4, dtype=complex)
    qc = _force_legacy_path(mat)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == 2
    assert len(qc.data) == 0

def test_qsc_r2_identity_8x8_returns_empty_circuit_s2_3():
    """Line 171: np.allclose(identity, mat) path for 3-qubit identity."""
    mat = np.eye(8, dtype=complex)
    qc = _force_legacy_path(mat)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == 3
    assert len(qc.data) == 0

def test_qsc_r2_identity_circuit_implements_identity_s2_4():
    """Line 171: the returned empty circuit has unitary == identity."""
    mat = np.eye(4, dtype=complex)
    qc = _force_legacy_path(mat)
    U = Operator(qc).data
    np.testing.assert_allclose(U, np.eye(4), atol=1e-10)

def test_qsc_r2_1qubit_custom_decomposer_1q_line175_s2_5():
    """Lines 175-176: 1-qubit mat with custom (non-instance) decomposer_1q callable."""
    U = _random_unitary_s2(2, seed=7)
    qc = _force_legacy_path(U)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == 1
    _assert_unitary_equiv(qc, U)

def test_qsc_r2_1qubit_decomposer1q_none_uses_euler_s2_6():
    """Lines 175-176: when decomposer_1q=None in legacy branch, default Euler is used."""
    U = _random_unitary_s2(2, seed=11)
    qc = _force_legacy_path_2q(U)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == 1
    _assert_unitary_equiv(qc, U)

def test_qsc_r2_1qubit_phase_rich_input_s2_7():
    """Lines 175-176: phase-rich 1-qubit unitary (I3) with legacy path."""
    rng = np.random.default_rng(13)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    qc = _force_legacy_path(U)
    _assert_unitary_equiv(qc, U)

def test_qsc_r2_2qubit_opt_a2_depth_gt0_line181_s2_8():
    """Lines 181-189: 2-qubit mat with opt_a2=True, _depth=1 triggers decomp_2q closure."""
    U = _random_unitary_s2(4, seed=17)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        qc = qs_decomposition(U, decomposer_1q=_custom_1q_decomposer, opt_a2=True, _depth=1)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == 2
    _assert_unitary_equiv(qc, U)

def test_qsc_r2_2qubit_opt_a2_true_depth1_versus_depth0_s2_9():
    """Lines 181-191 differential: same 2-qubit unitary, _depth=0 vs _depth=1 produce equivalent circuits."""
    U = _random_unitary_s2(4, seed=23)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        qc_depth0 = qs_decomposition(U, decomposer_1q=_custom_1q_decomposer, opt_a2=True, _depth=0)
        qc_depth1 = qs_decomposition(U, decomposer_1q=_custom_1q_decomposer, opt_a2=True, _depth=1)
    _assert_unitary_equiv(qc_depth0, U)
    _assert_unitary_equiv(qc_depth1, U)

def test_qsc_r2_2qubit_opt_a2_false_depth1_line191_s2_10():
    """Line 191: 2-qubit with opt_a2=False and _depth=1 hits TwoQubitBasisDecomposer path."""
    U = _random_unitary_s2(4, seed=29)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        qc = qs_decomposition(U, decomposer_1q=_custom_1q_decomposer, opt_a2=False, _depth=1)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == 2
    _assert_unitary_equiv(qc, U)

def test_qsc_r2_2qubit_opt_a2_none_depth1_line191_s2_11():
    """Line 191: 2-qubit with opt_a2=None and _depth=1 also falls through to TwoQubitBasisDecomposer."""
    U = _random_unitary_s2(4, seed=31)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        qc = qs_decomposition(U, decomposer_1q=_custom_1q_decomposer, opt_a2=None, _depth=1)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == 2
    _assert_unitary_equiv(qc, U)

def test_qsc_r2_2qubit_opt_a2_false_depth0_line191_s2_12():
    """Line 191: 2-qubit with opt_a2=False and _depth=0 (no A2 optimization)."""
    U = _random_unitary_s2(4, seed=37)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        qc = qs_decomposition(U, decomposer_1q=_custom_1q_decomposer, opt_a2=False, _depth=0)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == 2
    _assert_unitary_equiv(qc, U)

def test_qsc_r2_3qubit_opt_a1_true_line238_s2_13():
    """Line 238: 3-qubit unitary with opt_a1=True in legacy branch uses zmat sandwich for B2."""
    U = _random_unitary_s2(8, seed=41)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        qc = qs_decomposition(U, decomposer_1q=_custom_1q_decomposer, opt_a1=True, opt_a2=False)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == 3
    _assert_unitary_equiv(qc, U)

def test_qsc_r2_3qubit_opt_a1_true_vs_false_line238_differential_s2_14():
    """Line 238: opt_a1=True vs opt_a1=False produce equivalent unitaries for 3-qubit input."""
    U = _random_unitary_s2(8, seed=43)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        qc_a1 = qs_decomposition(U, decomposer_1q=_custom_1q_decomposer, opt_a1=True, opt_a2=False)
        qc_no = qs_decomposition(U, decomposer_1q=_custom_1q_decomposer, opt_a1=False, opt_a2=False)
    _assert_unitary_equiv(qc_a1, U)
    _assert_unitary_equiv(qc_no, U)

def test_qsc_r2_3qubit_opt_a1_true_phase_rich_input_s2_15():
    """Line 238: phase-rich 3-qubit unitary (I3) with opt_a1=True."""
    U = _random_unitary_s2(8, seed=47)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        qc = qs_decomposition(U, decomposer_1q=_custom_1q_decomposer, opt_a1=True, opt_a2=False)
    _assert_unitary_equiv(qc, U)

def test_qsc_r2_3qubit_opt_a2_true_depth0_calls_apply_a2_line254_s2_16():
    """Line 254: 3-qubit, opt_a2=True, _depth=0 triggers _apply_a2(circ) in legacy branch."""
    U = _random_unitary_s2(8, seed=53)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        qc = qs_decomposition(U, decomposer_1q=_custom_1q_decomposer, opt_a2=True, _depth=0)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == 3
    _assert_unitary_equiv(qc, U)

def test_qsc_r2_3qubit_apply_a2_vs_no_a2_equivalent_unitary_s2_17():
    """Line 254 differential: opt_a2=True vs opt_a2=False yield same unitary for 3-qubit."""
    U = _random_unitary_s2(8, seed=59)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        qc_a2 = qs_decomposition(U, decomposer_1q=_custom_1q_decomposer, opt_a2=True, _depth=0)
        qc_no = qs_decomposition(U, decomposer_1q=_custom_1q_decomposer, opt_a2=False, _depth=0)
    _assert_unitary_equiv(qc_a2, U)
    _assert_unitary_equiv(qc_no, U)

def test_qsc_r2_3qubit_apply_a2_opt_a1_true_line238_and_254_s2_18():
    """Lines 238 and 254 together: opt_a1=True, opt_a2=True, _depth=0, 3-qubit."""
    U = _random_unitary_s2(8, seed=61)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        qc = qs_decomposition(U, decomposer_1q=_custom_1q_decomposer, opt_a1=True, opt_a2=True, _depth=0)
    assert isinstance(qc, QuantumCircuit)
    assert qc.num_qubits == 3
    _assert_unitary_equiv(qc, U)

def test_qsc_r2_apply_a2_direct_on_known_circuit_s2_19():
    """_apply_a2 on a circuit with no qsd2q gates returns the circuit unchanged structurally."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    qc.rz(0.37, 1)
    result = _apply_a2(qc)
    assert isinstance(result, QuantumCircuit)
    assert result.num_qubits == 2
    U_in = Operator(qc).data
    _assert_unitary_equiv(result, U_in)

def test_qsc_r2_2qubit_closest_unitary_then_decomp_s2_20():
    """_closest_unitary + legacy 2-qubit decomp: round-trip unitary property."""
    rng = np.random.default_rng(67)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    U = _closest_unitary(A)
    np.testing.assert_allclose(U @ U.conj().T, np.eye(4), atol=1e-10)
    np.testing.assert_allclose(U.conj().T @ U, np.eye(4), atol=1e-10)
    qc = _force_legacy_path(U)
    assert qc.num_qubits == 2
    _assert_unitary_equiv(qc, U)

def test_qsc_r2_identity_then_nonidentity_1qubit_s2_21():
    """Line 171 boundary: identity returns empty, non-identity returns gate — same path."""
    I = np.eye(2, dtype=complex)
    qc_id = _force_legacy_path(I)
    assert len(qc_id.data) == 0
    U = _random_unitary_s2(2, seed=71)
    qc_u = _force_legacy_path(U)
    assert len(qc_u.data) > 0
    _assert_unitary_equiv(qc_u, U)

def test_qsc_r2_3qubit_qubit_asymmetric_input_line238_254_s2_22():
    """Lines 238, 254 with qubit-asymmetric 3-qubit unitary (I5): swap qubit 0,1 gives different unitary."""
    U = _random_unitary_s2(8, seed=79)
    perm = np.array([0, 2, 1, 3, 4, 6, 5, 7])
    P = np.eye(8)[perm]
    U_swapped = P @ U @ P.T
    assert not np.allclose(U, U_swapped), 'Test input should be qubit-asymmetric'
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        qc = qs_decomposition(U, decomposer_1q=_custom_1q_decomposer, opt_a1=True, opt_a2=True)
        qc_sw = qs_decomposition(U_swapped, decomposer_1q=_custom_1q_decomposer, opt_a1=True, opt_a2=True)
    _assert_unitary_equiv(qc, U)
    _assert_unitary_equiv(qc_sw, U_swapped)

def test_qsc_r2_deprecation_warning_custom_callable_s2_23():
    """Custom non-instance callable triggers DeprecationWarning at stacklevel 2."""
    U = _random_unitary_s2(2, seed=83)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        qs_decomposition(U, decomposer_1q=_custom_1q_decomposer)
    dep_warnings = [w for w in caught if issubclass(w.category, DeprecationWarning)]
    assert len(dep_warnings) >= 1
    assert any(('decomposer_1q' in str(w.message) for w in dep_warnings))

def test_qsc_r2_2qubit_all_legacy_branches_with_phase_rich_input_s2_24():
    """Lines 181-191 combined: phase-rich 2-qubit (I3) through all _depth/opt_a2 combinations."""
    rng = np.random.default_rng(89)
    Z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    for opt_a2, depth in [(True, 0), (True, 1), (False, 0), (False, 1), (None, 1)]:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', DeprecationWarning)
            qc = qs_decomposition(U, decomposer_1q=_custom_1q_decomposer, opt_a2=opt_a2, _depth=depth)
        assert isinstance(qc, QuantumCircuit), f'opt_a2={opt_a2}, depth={depth}'
        assert qc.num_qubits == 2, f'opt_a2={opt_a2}, depth={depth}'
        _assert_unitary_equiv(qc, U)

def test_qsc_r2_3qubit_opt_a1_false_line240_vs_opt_a1_true_line238_s2_25():
    """Lines 238/240 differential: B2 formula differs but unitaries match."""
    U = _random_unitary_s2(8, seed=97)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        qc_true = qs_decomposition(U, decomposer_1q=_custom_1q_decomposer, opt_a1=True, opt_a2=False)
        qc_false = qs_decomposition(U, decomposer_1q=_custom_1q_decomposer, opt_a1=False, opt_a2=False)
    U_true = Operator(qc_true).data
    U_false = Operator(qc_false).data
    d = 8
    np.testing.assert_allclose(abs(np.trace(U.conj().T @ U_true)) / d, 1.0, atol=1e-06)
    np.testing.assert_allclose(abs(np.trace(U.conj().T @ U_false)) / d, 1.0, atol=1e-06)

def test_qsc_r2_apply_a2_on_3qubit_circuit_line254_quantitative_s2_26():
    """Line 254: _apply_a2 on a 3-qubit circuit preserves unitary to 1e-6 tolerance."""
    U = _random_unitary_s2(8, seed=101)
    qc_base = QuantumCircuit(3)
    qc_base.unitary(U, [0, 1, 2])
    result = _apply_a2(qc_base)
    assert isinstance(result, QuantumCircuit)
    assert result.num_qubits == 3
    U_result = Operator(result).data
    d = 8
    np.testing.assert_allclose(abs(np.trace(U.conj().T @ U_result)) / d, 1.0, atol=1e-06)

def test_qsc_r2_block_zxz_decomp_then_3qubit_legacy_line238_s2_27():
    """Line 238: verify _block_zxz_decomp output feeds correctly into opt_a1=True path."""
    U = _random_unitary_s2(8, seed=103)
    A1, A2, B, C = _block_zxz_decomp(np.asarray(U, dtype=complex))
    for M, name in [(A1, 'A1'), (A2, 'A2'), (B, 'B'), (C, 'C')]:
        assert M.shape == (4, 4), f'{name} shape wrong: {M.shape}'
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        qc = qs_decomposition(U, decomposer_1q=_custom_1q_decomposer, opt_a1=True, opt_a2=False)
    _assert_unitary_equiv(qc, U)

def test_qsc_r2_opt_a2_true_depth1_multiple_seeds_lines181_189_s2_28():
    """Lines 181-189: multiple seeds confirm opt_a2=True, _depth=1 is deterministically correct."""
    for seed in [107, 109, 113]:
        U = _random_unitary_s2(4, seed=seed)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', DeprecationWarning)
            qc = qs_decomposition(U, decomposer_1q=_custom_1q_decomposer, opt_a2=True, _depth=1)
        _assert_unitary_equiv(qc, U)

# === Segment 3 ===
import warnings
import numpy as np
from qiskit.circuit import QuantumCircuit
from qiskit.circuit.library import UnitaryGate
from qiskit.quantum_info import Operator
from qiskit.synthesis.unitary.qsd import qs_decomposition

def _random_unitary_s3(d, seed=42):
    rng = np.random.default_rng(seed)
    matrix = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    q_mat, r_mat = np.linalg.qr(matrix)
    phases = np.diag(r_mat) / np.abs(np.diag(r_mat))
    return q_mat * phases

def _custom_1q_decomposer_s3(mat):
    qc = QuantumCircuit(1)
    qc.unitary(mat, [0])
    return qc

def _pauli_basis_2q():
    identity = np.eye(2, dtype=complex)
    x_pauli = np.array([[0, 1], [1, 0]], dtype=complex)
    y_pauli = np.array([[0, -1j], [1j, 0]], dtype=complex)
    z_pauli = np.array([[1, 0], [0, -1]], dtype=complex)
    single_qubit_paulis = (identity, x_pauli, y_pauli, z_pauli)
    return tuple((np.kron(left, right) for left in single_qubit_paulis for right in single_qubit_paulis))

def _assert_unitary_equiv_s3(actual, expected):
    dimension = expected.shape[0]
    overlap = abs(np.trace(expected.conj().T @ actual)) / dimension
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)
    paulis = _pauli_basis_2q()
    actual_transfer = np.array([np.real(np.trace(actual.conj().T @ p_mat @ actual @ q_mat)) / dimension for p_mat in paulis for q_mat in paulis])
    expected_transfer = np.array([np.real(np.trace(expected.conj().T @ p_mat @ expected @ q_mat)) / dimension for p_mat in paulis for q_mat in paulis])
    np.testing.assert_allclose(actual_transfer, expected_transfer, rtol=1e-06, atol=1e-07)

def test_qsc_r2_2qubit_opt_a2_true_depth1_wraps_unitary_gate_s3_1():
    """At positive depth, opt_a2 wraps the two-qubit matrix in a UnitaryGate."""
    target = _random_unitary_s3(4, seed=19)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circuit = qs_decomposition(target, decomposer_1q=_custom_1q_decomposer_s3, opt_a2=True, _depth=1)
    assert circuit.num_qubits == 2
    assert len(circuit.data) == 1
    operation = circuit.data[0].operation
    assert isinstance(operation, UnitaryGate)
    assert operation.num_qubits == 2
    _assert_unitary_equiv_s3(Operator(circuit).data, target)

def test_qsc_r2_opt_a2_true_depth1_2qubit_decomp2q_closure_correctness_s3_2():
    """The depth-one opt_a2 wrapper retains the original two-qubit unitary."""
    target = _random_unitary_s3(4, seed=73)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        circuit = qs_decomposition(target, decomposer_1q=_custom_1q_decomposer_s3, opt_a2=True, _depth=1)
    assert len(circuit.data) == 1
    operation = circuit.data[0].operation
    assert isinstance(operation, UnitaryGate)
    wrapped_matrix = Operator(operation).data
    np.testing.assert_allclose(wrapped_matrix.conj().T @ wrapped_matrix, np.eye(4), rtol=1e-06, atol=1e-07)
    _assert_unitary_equiv_s3(wrapped_matrix, target)
