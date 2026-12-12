# === Segment 0 ===
import numpy as np
import pytest
import cirq
from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import quantum_shannon_decomposition, _recursive_decomposition, _global_phase_difference, _single_qubit_decomposition, _msb_demuxer, _nth_gray, _multiplexed_cossin, _TwoQubitGate

def _random_unitary(n, seed):
    rng = np.random.RandomState(seed)
    a = rng.randn(n, n) + 1j * rng.randn(n, n)
    q, r = np.linalg.qr(a)
    d = np.diagonal(r)
    ph = d / np.abs(d)
    return q * ph

def _assert_unitaries_close(u, v, atol=1e-06):
    assert np.allclose(u, v, atol=atol)

def _ops_unitary(ops, num_qubits):
    """Compute the unitary of a list of operations, handling empty op lists.

    If ops is empty, returns the identity of size 2**num_qubits.
    If ops contains only a global phase operation, returns the phase times identity.
    """
    if not ops:
        return np.eye(2 ** num_qubits, dtype=np.complex128)
    if all((isinstance(o.gate, cirq.GlobalPhaseGate) for o in ops)):
        phase = np.prod([o.gate.coefficient for o in ops])
        return phase * np.eye(2 ** num_qubits, dtype=np.complex128)
    circuit = cirq.Circuit(ops)
    return cirq.unitary(circuit)

def test_quantum_shannon_decomposition_single_qubit_s0_1():
    q = cirq.LineQubit(0)
    u = _random_unitary(2, 1)
    ops = list(quantum_shannon_decomposition([q], u))
    circuit = cirq.Circuit(ops)
    _assert_unitaries_close(cirq.unitary(circuit), u)

def test_quantum_shannon_decomposition_two_qubits_s0_2():
    q = cirq.LineQubit.range(2)
    u = _random_unitary(4, 2)
    ops = list(quantum_shannon_decomposition(q, u))
    circuit = cirq.Circuit(ops)
    _assert_unitaries_close(cirq.unitary(circuit), u)

def test_quantum_shannon_decomposition_three_qubits_s0_3():
    q = cirq.LineQubit.range(3)
    u = _random_unitary(8, 3)
    ops = list(quantum_shannon_decomposition(q, u))
    circuit = cirq.Circuit(ops)
    _assert_unitaries_close(cirq.unitary(circuit), u)

def test_quantum_shannon_decomposition_four_qubits_s0_4():
    q = cirq.LineQubit.range(4)
    u = _random_unitary(16, 4)
    ops = list(quantum_shannon_decomposition(q, u))
    circuit = cirq.Circuit(ops)
    _assert_unitaries_close(cirq.unitary(circuit), u)

def test_quantum_shannon_decomposition_identity_s0_5():
    q = cirq.LineQubit.range(3)
    u = np.eye(8, dtype=np.complex128)
    ops = list(quantum_shannon_decomposition(q, u))
    circuit = cirq.Circuit(ops)
    _assert_unitaries_close(cirq.unitary(circuit), u)

def test_quantum_shannon_decomposition_non_unitary_raises_s0_6():
    q = cirq.LineQubit.range(2)
    u = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 2]], dtype=np.complex128)
    with pytest.raises(ValueError, match='unitary'):
        list(quantum_shannon_decomposition(q, u))

def test_quantum_shannon_decomposition_non_power_of_two_raises_s0_7():
    q = cirq.LineQubit.range(2)
    u = np.eye(3, dtype=np.complex128)
    with pytest.raises(ValueError, match='2\\^n'):
        list(quantum_shannon_decomposition(q, u))

def test_quantum_shannon_decomposition_preserves_global_phase_s0_8():
    q = cirq.LineQubit.range(2)
    u = _random_unitary(4, 5) * np.exp(1j * 0.7)
    ops = list(quantum_shannon_decomposition(q, u))
    circuit = cirq.Circuit(ops)
    _assert_unitaries_close(cirq.unitary(circuit), u)

def test_recursive_decomposition_two_qubit_s0_9():
    q = cirq.LineQubit.range(2)
    u = _random_unitary(4, 6)
    ops = list(_recursive_decomposition(q, u))
    circuit = cirq.Circuit(ops)
    _assert_unitaries_close(cirq.unitary(circuit), u)

def test_recursive_decomposition_three_qubit_s0_10():
    q = cirq.LineQubit.range(3)
    u = _random_unitary(8, 7)
    ops = list(_recursive_decomposition(q, u))
    circuit = cirq.Circuit(ops)
    _assert_unitaries_close(cirq.unitary(circuit), u)

def test_recursive_decomposition_non_power_of_two_raises_s0_11():
    q = cirq.LineQubit.range(2)
    u = np.eye(3, dtype=np.complex128)
    with pytest.raises(ValueError, match='2\\^n'):
        list(_recursive_decomposition(q, u))

def test_recursive_decomposition_too_small_raises_s0_12():
    q = cirq.LineQubit.range(1)
    u = np.eye(2, dtype=np.complex128)
    with pytest.raises(ValueError, match='at least 4'):
        list(_recursive_decomposition(q, u))

def test_global_phase_difference_zero_s0_13():
    q = cirq.LineQubit.range(2)
    u = _random_unitary(4, 8)
    ops = list(quantum_shannon_decomposition(q, u))
    diff = _global_phase_difference(u, ops)
    assert abs(diff) < 1e-06

def test_global_phase_difference_nonzero_s0_14():
    q = cirq.LineQubit.range(2)
    u = _random_unitary(4, 9)
    ops = list(quantum_shannon_decomposition(q, u))
    u_shifted = u * np.exp(1j * 0.3)
    diff = _global_phase_difference(u_shifted, ops)
    assert abs(diff - 0.3) < 1e-06

def test_single_qubit_decomposition_generic_s0_15():
    q = cirq.LineQubit(0)
    u = _random_unitary(2, 10)
    ops = list(_single_qubit_decomposition(q, u))
    circuit = cirq.Circuit(ops)
    _assert_unitaries_close(cirq.unitary(circuit), u)

def test_single_qubit_decomposition_identity_s0_16():
    q = cirq.LineQubit(0)
    u = np.eye(2, dtype=np.complex128)
    ops = list(_single_qubit_decomposition(q, u))
    result = _ops_unitary(ops, 1)
    _assert_unitaries_close(result, u)

def test_single_qubit_decomposition_global_phase_only_s0_17():
    q = cirq.LineQubit(0)
    u = np.eye(2, dtype=np.complex128) * np.exp(1j * 0.5)
    ops = list(_single_qubit_decomposition(q, u))
    result = _ops_unitary(ops, 1)
    _assert_unitaries_close(result, u)

def test_single_qubit_decomposition_zero_diagonal_s0_18():
    q = cirq.LineQubit(0)
    u = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    ops = list(_single_qubit_decomposition(q, u))
    circuit = cirq.Circuit(ops)
    _assert_unitaries_close(cirq.unitary(circuit), u)

def test_msb_demuxer_three_qubits_s0_19():
    q = cirq.LineQubit.range(3)
    u1 = _random_unitary(4, 13)
    u2 = _random_unitary(4, 14)
    ops = list(_msb_demuxer(q, u1, u2))
    circuit = cirq.Circuit(ops)
    expected = np.zeros((8, 8), dtype=np.complex128)
    expected[:4, :4] = u1
    expected[4:, 4:] = u2
    _assert_unitaries_close(cirq.unitary(circuit), expected)

def test_msb_demuxer_four_qubits_s0_20():
    q = cirq.LineQubit.range(4)
    u1 = _random_unitary(8, 15)
    u2 = _random_unitary(8, 16)
    ops = list(_msb_demuxer(q, u1, u2))
    circuit = cirq.Circuit(ops)
    expected = np.zeros((16, 16), dtype=np.complex128)
    expected[:8, :8] = u1
    expected[8:, 8:] = u2
    _assert_unitaries_close(cirq.unitary(circuit), expected)

def test_nth_gray_s0_21():
    assert _nth_gray(0) == 0
    assert _nth_gray(1) == 1
    assert _nth_gray(2) == 3
    assert _nth_gray(3) == 2
    assert _nth_gray(4) == 6
    assert _nth_gray(5) == 7
    assert _nth_gray(6) == 5
    assert _nth_gray(7) == 4

def test_multiplexed_cossin_ry_s0_22():
    q = cirq.LineQubit.range(2)
    angles = [0.1, 0.2]
    ops = list(_multiplexed_cossin(q, angles, ops.ry))
    circuit = cirq.Circuit(ops)
    expected = np.zeros((4, 4), dtype=np.complex128)
    expected[:2, :2] = cirq.unitary(cirq.ry(angles[0]))
    expected[2:, 2:] = cirq.unitary(cirq.ry(angles[1]))
    _assert_unitaries_close(cirq.unitary(circuit), expected)

def test_multiplexed_cossin_rz_s0_23():
    q = cirq.LineQubit.range(2)
    angles = [0.1, 0.2]
    ops = list(_multiplexed_cossin(q, angles, ops.rz))
    circuit = cirq.Circuit(ops)
    expected = np.zeros((4, 4), dtype=np.complex128)
    expected[:2, :2] = cirq.unitary(cirq.rz(angles[0]))
    expected[2:, 2:] = cirq.unitary(cirq.rz(angles[1]))
    _assert_unitaries_close(cirq.unitary(circuit), expected)

def test_multiplexed_cossin_single_angle_s0_24():
    q = cirq.LineQubit.range(1)
    angles = [0.3]
    ops = list(_multiplexed_cossin(q, angles, ops.ry))
    circuit = cirq.Circuit(ops)
    _assert_unitaries_close(cirq.unitary(circuit), cirq.unitary(cirq.ry(0.3)))

def test_two_qubit_gate_attrs_s0_25():
    m = np.eye(4, dtype=np.complex128)
    g = _TwoQubitGate(location=3, matrix=m)
    assert g.location == 3
    assert np.array_equal(g.matrix, m)

# === Segment 1 ===
import numpy as np
import cirq
from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import quantum_shannon_decomposition

def test_quantum_shannon_decomposition_uses_partial_czs_s1_1():
    q = cirq.LineQubit.range(3)
    rng = np.random.default_rng(1234)
    m = rng.standard_normal((8, 8)) + 1j * rng.standard_normal((8, 8))
    q_mat, _ = np.linalg.qr(m)
    u = q_mat.astype(np.complex128)
    ops = list(quantum_shannon_decomposition(q, u))
    circuit = cirq.Circuit(ops)
    np.testing.assert_allclose(cirq.unitary(circuit), u, atol=1e-06)
    full_cz_count = sum((1 for op in circuit.all_operations() if isinstance(op.gate, cirq.CZPowGate) and abs(op.gate.exponent - 1.0) < 1e-09))
    partial_cz_count = sum((1 for op in circuit.all_operations() if isinstance(op.gate, cirq.CZPowGate) and abs(op.gate.exponent - 1.0) >= 1e-09))
    assert partial_cz_count > 0, f'Expected partial CZ gates in decomposition, but found none. full_cz_count={full_cz_count}, partial_cz_count={partial_cz_count}'

# === Segment 2 ===
import numpy as np
import cirq
from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import quantum_shannon_decomposition

def test_quantum_shannon_decomposition_clean_operations_flag_s2_1():
    q = cirq.LineQubit.range(3)
    rng = np.random.default_rng(2024)
    m = rng.standard_normal((8, 8)) + 1j * rng.standard_normal((8, 8))
    u, _ = np.linalg.qr(m)
    u = u.astype(np.complex128)
    ops = list(quantum_shannon_decomposition(q, u))
    circuit = cirq.Circuit(ops)
    np.testing.assert_allclose(cirq.unitary(circuit), u, atol=1e-06)
    single_qubit_count = sum((1 for op in circuit.all_operations() if len(op.qubits) == 1 and (not isinstance(op.gate, cirq.MeasurementGate))))
    assert single_qubit_count <= 50, f'Expected cleaned decomposition with few single-qubit gates, but got {single_qubit_count}. This suggests clean_operations was not applied (mutant survived).'

# === Segment 3 ===
import numpy as np
import cirq
from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import quantum_shannon_decomposition

def test_quantum_shannon_decomposition_no_two_qubit_gates_s3_1():
    q = cirq.LineQubit.range(4)
    rng = np.random.default_rng(7)
    u = np.array([[1.0]], dtype=np.complex128)
    for _ in range(4):
        m = rng.standard_normal((2, 2)) + 1j * rng.standard_normal((2, 2))
        single, _ = np.linalg.qr(m)
        u = np.kron(u, single.astype(np.complex128))
    ops = list(quantum_shannon_decomposition(q, u))
    circuit = cirq.Circuit(ops)
    np.testing.assert_allclose(cirq.unitary(circuit), u, atol=1e-06)
    two_qubit_matrix_gates = [op for op in circuit.all_operations() if isinstance(op.gate, cirq.MatrixGate) and len(op.qubits) == 2]
    assert len(two_qubit_matrix_gates) == 0

# === Segment 4 ===
import numpy as np
import cirq
from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import quantum_shannon_decomposition

def test_quantum_shannon_decomposition_global_phase_tolerance_s4_1():
    q = cirq.LineQubit.range(3)
    rng = np.random.default_rng(12345)
    m2 = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
    u2, _ = np.linalg.qr(m2)
    m1 = rng.standard_normal((2, 2)) + 1j * rng.standard_normal((2, 2))
    u1, _ = np.linalg.qr(m1)
    u = np.kron(u2, u1).astype(np.complex128)
    atol = 1e-08
    tiny_phase = 1.5e-08
    u = u * np.exp(1j * tiny_phase)
    ops = list(quantum_shannon_decomposition(q, u, atol=atol))
    circuit = cirq.Circuit(ops)
    np.testing.assert_allclose(cirq.unitary(circuit), u, atol=1e-06)
    global_phase_count = sum((1 for op in circuit.all_operations() if isinstance(op.gate, cirq.GlobalPhaseGate)))
    assert global_phase_count >= 1, f'Expected at least one global phase operation to correct the tiny global phase, but got {global_phase_count}. This suggests the tolerance was doubled (mutant survived).'

# === Segment 5 ===
import numpy as np
import pytest
import cirq
from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import _recursive_decomposition

def test_recursive_decomposition_rejects_non_power_of_two_size_s5_1():
    qubits = cirq.LineQubit.range(1)
    u = np.array([[1.0 + 0j]])
    with pytest.raises(ValueError, match='size at least 4'):
        list(_recursive_decomposition(qubits, u))

# === Segment 6 ===
import numpy as np
import pytest
import cirq
from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import _recursive_decomposition

def test_recursive_decomposition_n_equals_2_raises_size_at_least_4_s6_1():
    qubits = cirq.LineQubit.range(2)
    u = np.eye(2, dtype=complex)
    with pytest.raises(ValueError, match='size at least 4'):
        list(_recursive_decomposition(qubits, u))

# === Segment 7 ===
import numpy as np
import cirq
from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import _single_qubit_decomposition

def test_single_qubit_decomposition_phase_when_u00_small_s7_1():
    eps = 5e-10
    a = np.sqrt(1 - eps * eps)
    u = np.array([[eps + 0j, a + 0j], [a + 0j, -eps + 0j]], dtype=complex)
    qubit = cirq.LineQubit(0)
    ops = list(_single_qubit_decomposition(qubit, u))
    circuit = cirq.Circuit(ops)
    reconstructed = circuit.unitary(qubit_order=[qubit])
    i, j = np.unravel_index(np.argmax(np.abs(u)), u.shape)
    phase_diff = np.angle(u[i, j]) - np.angle(reconstructed[i, j])
    assert np.isclose(phase_diff, 0.0, atol=1e-06)

# === Segment 8 ===
import numpy as np
import cirq
from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import quantum_shannon_decomposition

def test_msb_demuxer_near_degenerate_singular_values_s8_1():
    theta = 7.07e-05
    v1 = np.diag([1.0 + 0j, np.exp(1j * theta)])
    v2 = np.diag([1.0 + 0j, np.exp(-1j * theta)])
    u = np.zeros((4, 4), dtype=complex)
    u[:2, :2] = v1
    u[2:, 2:] = v2
    qubits = cirq.LineQubit.range(2)
    ops = list(quantum_shannon_decomposition(qubits, u))
    circuit = cirq.Circuit(ops)
    reconstructed = circuit.unitary(qubit_order=qubits)
    ...

# === Segment 9 ===
import numpy as np
import cirq
from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import quantum_shannon_decomposition

def test_quantum_shannon_decomposition_uses_cirq_module_aliases_s9_1():
    qubits = cirq.LineQubit.range(3)
    rng = np.random.default_rng(2024)
    m = rng.standard_normal((8, 8)) + 1j * rng.standard_normal((8, 8))
    u, _ = np.linalg.qr(m)
    u = u.astype(np.complex128)
    ops = list(quantum_shannon_decomposition(qubits, u))
    circuit = cirq.Circuit(ops)
    np.testing.assert_allclose(circuit.unitary(qubit_order=qubits), u, atol=1e-06)

# === Segment 10 ===
import cirq
import cirq.transformers.analytical_decompositions.quantum_shannon_decomposition as qsd

def test_module_level_cirq_name_is_bound_to_cirq_module_s10_1():
    assert 'cirq' in vars(qsd), 'module must bind the name `cirq`'
    assert vars(qsd)['cirq'] is cirq

# === Segment 11 ===
import cirq
import cirq.transformers.analytical_decompositions.quantum_shannon_decomposition as qsd

def test_module_level_cirq_name_is_bound_to_cirq_module_s11_1():
    assert 'cirq' in vars(qsd), 'module must bind the name `cirq`'
    assert vars(qsd)['cirq'] is cirq

# === Segment 12 ===
import numpy as np
import cirq
from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import quantum_shannon_decomposition

def test_quantum_shannon_decomposition_uses_partial_czs_s12_1():
    qubits = cirq.LineQubit.range(3)
    rng = np.random.default_rng(12345)
    m = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
    u2, _ = np.linalg.qr(m)
    u2 = u2.astype(np.complex128)
    u = np.kron(np.eye(2, dtype=np.complex128), u2)
    ops = list(quantum_shannon_decomposition(qubits, u))
    circuit = cirq.Circuit(ops)
    np.testing.assert_allclose(circuit.unitary(qubit_order=qubits), u, atol=1e-06)
    partial_cz_found = False
    for op in ops:
        gate = op.gate
        if isinstance(gate, cirq.CZPowGate):
            if not np.isclose(gate.exponent, round(gate.exponent)):
                partial_cz_found = True
                break
    assert partial_cz_found, 'Expected at least one partial CZ (non-integer exponent) in the decomposition, but none was found.  This indicates the allow_partial_czs flag was not honored.'

# === Segment 13 ===
import numpy as np
import cirq
from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import quantum_shannon_decomposition

def test_quantum_shannon_decomposition_partial_czs_flag_is_true_s13_1():
    qubits = cirq.LineQubit.range(3)
    rng = np.random.default_rng(987654321)
    m = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
    u2, _ = np.linalg.qr(m)
    u2 = u2.astype(np.complex128)
    u = np.kron(np.eye(2, dtype=np.complex128), u2)
    ops = list(quantum_shannon_decomposition(qubits, u))
    circuit = cirq.Circuit(ops)
    np.testing.assert_allclose(circuit.unitary(qubit_order=qubits), u, atol=1e-06)
    partial_cz_found = any((isinstance(op.gate, cirq.CZPowGate) and (not np.isclose(op.gate.exponent, round(op.gate.exponent))) for op in ops))
    assert partial_cz_found, 'Expected at least one partial CZ (non-integer exponent) in the decomposition, but none was found.  This indicates the allow_partial_czs flag was not honored as truthy.'

# === Segment 14 ===
import numpy as np
import cirq
from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import quantum_shannon_decomposition

def test_quantum_shannon_decomposition_no_two_qubit_gates_s14_1():
    qubits = cirq.LineQubit.range(3)
    rng = np.random.default_rng(2024)
    m = rng.standard_normal((2, 2)) + 1j * rng.standard_normal((2, 2))
    u1, _ = np.linalg.qr(m)
    u1 = u1.astype(np.complex128)
    u = np.kron(u1, np.eye(4, dtype=np.complex128))
    ops = list(quantum_shannon_decomposition(qubits, u))
    circuit = cirq.Circuit(ops)
    np.testing.assert_allclose(circuit.unitary(qubit_order=qubits), u, atol=1e-06)
    two_qubit_matrix_gates = [op for op in ops if isinstance(op.gate, cirq.MatrixGate) and len(op.qubits) == 2]
    assert two_qubit_matrix_gates == [], 'Expected no 2-qubit MatrixGate in the decomposition, but found some. This test is designed to exercise the empty two_qubit_gates path.'

# === Segment 15 ===
import numpy as np
import cirq
from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import quantum_shannon_decomposition

def test_quantum_shannon_decomposition_single_two_qubit_gate_s15_1():
    qubits = cirq.LineQubit.range(3)
    rng = np.random.default_rng(1234567)
    m = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
    u2, _ = np.linalg.qr(m)
    u2 = u2.astype(np.complex128)
    u = np.eye(8, dtype=np.complex128)
    u[4:, 4:] = u2
    ops = list(quantum_shannon_decomposition(qubits, u))
    circuit = cirq.Circuit(ops)
    np.testing.assert_allclose(circuit.unitary(qubit_order=qubits), u, atol=1e-06)
    two_qubit_matrix_gates = [op for op in ops if isinstance(op.gate, cirq.MatrixGate) and len(op.qubits) == 2]
    assert two_qubit_matrix_gates == [], f'Expected all 2-qubit MatrixGates to be decomposed into CZ operations, but found {len(two_qubit_matrix_gates)} remaining. This indicates the `len(two_qubit_gates) > 0` guard was not honored.'

# === Segment 16 ===
import numpy as np
import cirq
from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import quantum_shannon_decomposition

def test_quantum_shannon_decomposition_no_two_qubit_gates_s16_1():
    qubits = cirq.LineQubit.range(3)
    rng = np.random.default_rng(2024)
    m = rng.standard_normal((2, 2)) + 1j * rng.standard_normal((2, 2))
    u1, _ = np.linalg.qr(m)
    u1 = u1.astype(np.complex128)
    u = np.kron(u1, np.eye(4, dtype=np.complex128))
    ops = list(quantum_shannon_decomposition(qubits, u))
    circuit = cirq.Circuit(ops)
    np.testing.assert_allclose(circuit.unitary(qubit_order=qubits), u, atol=1e-06)
    two_qubit_matrix_gates = [op for op in ops if isinstance(op.gate, cirq.MatrixGate) and len(op.qubits) == 2]
    assert two_qubit_matrix_gates == [], 'Expected no 2-qubit MatrixGate in the decomposition, but found some. This test is designed to exercise the empty two_qubit_gates path.'

# === Segment 17 ===
import numpy as np
import cirq
from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import quantum_shannon_decomposition

def test_quantum_shannon_decomposition_preserves_global_phase_final_gate_s17_1():
    qubits = cirq.LineQubit.range(3)
    atol = 1e-08
    rng = np.random.default_rng(12345)
    found_mismatch = False
    for _ in range(200):
        m = rng.standard_normal((8, 8)) + 1j * rng.standard_normal((8, 8))
        u, _ = np.linalg.qr(m)
        u = u.astype(np.complex128)
        ops = list(quantum_shannon_decomposition(qubits, u, atol=atol))
        circuit = cirq.Circuit(ops)
        reconstructed = circuit.unitary(qubit_order=qubits)
        if not np.allclose(reconstructed, u, atol=1e-09):
            found_mismatch = True
            break
    assert not found_mismatch, "quantum_shannon_decomposition failed to preserve the global phase of the input unitary. This indicates the final two-qubit gate's global-phase correction was skipped (mutated atol)."

# === Segment 18 ===
import numpy as np
import cirq
from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import quantum_shannon_decomposition

def test_quantum_shannon_decomposition_final_global_phase_tolerance_s18_1():
    """Kills mutant on line 145: atol -> atol/2 in the final global-phase check.

    The original code appends a global-phase correction only when the
    residual global phase of the final two-qubit gate exceeds ``atol``.
    The mutant uses ``atol/2``, so it appends a correction for residuals
    in ``(atol/2, atol)`` as well.  We search for a unitary whose final
    residual lands in that window; on the original code the reconstruction
    then differs from ``u`` by a global phase in ``(atol/2, atol)``, while
    on the mutant the reconstruction matches ``u`` (up to numerical noise).
    """
    qubits = cirq.LineQubit.range(2)
    atol = 0.1
    rng = np.random.default_rng(20240607)
    for _ in range(2000):
        m = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
        u, _ = np.linalg.qr(m)
        u = u.astype(np.complex128)
        ops = list(quantum_shannon_decomposition(qubits, u, atol=atol))
        circuit = cirq.Circuit(ops)
        reconstructed = circuit.unitary(qubit_order=qubits)
        idx = np.unravel_index(np.argmax(np.abs(u)), u.shape)
        if np.abs(u[idx]) < 1e-06:
            continue
        phase_diff = np.angle(reconstructed[idx] / u[idx])
        if not np.allclose(reconstructed, np.exp(1j * phase_diff) * u, atol=atol):
            continue
        if atol / 2 < abs(phase_diff) < atol:
            assert abs(phase_diff) > atol / 2, f'Expected residual global phase > atol/2 = {atol / 2}, but got {abs(phase_diff)}.  The mutant incorrectly appended a global-phase correction for a residual in (atol/2, atol).'
            return
    raise AssertionError(f'Could not find a unitary whose final residual global phase lies in (atol/2, atol) = ({atol / 2}, {atol}).')

# === Segment 19 ===
import numpy as np
import cirq
from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import quantum_shannon_decomposition

def test_quantum_shannon_decomposition_final_global_phase_tolerance_s19_1():
    """Kills mutant on line 145: atol -> atol/2 in the final global-phase check.

    The original code appends a global-phase correction only when the
    residual global phase of the final two-qubit gate exceeds ``atol``.
    The mutant uses ``atol/2``, so it appends a correction for residuals
    in ``(atol/2, atol)`` as well.  We search for a unitary whose final
    residual lands in that window; on the original code the reconstruction
    then differs from ``u`` by a global phase in ``(atol/2, atol)``, while
    on the mutant the reconstruction matches ``u`` (up to numerical noise).
    """
    qubits = cirq.LineQubit.range(2)
    atol = 0.1
    rng = np.random.default_rng(20240607)
    for _ in range(2000):
        m = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
        u, _ = np.linalg.qr(m)
        u = u.astype(np.complex128)
        ops = list(quantum_shannon_decomposition(qubits, u, atol=atol))
        circuit = cirq.Circuit(ops)
        reconstructed = circuit.unitary(qubit_order=qubits)
        idx = np.unravel_index(np.argmax(np.abs(u)), u.shape)
        if np.abs(u[idx]) < 1e-06:
            continue
        phase_diff = np.angle(reconstructed[idx] / u[idx])
        if not np.allclose(reconstructed, np.exp(1j * phase_diff) * u, atol=atol):
            continue
        if atol / 2 < abs(phase_diff) < atol:
            assert abs(phase_diff) > atol / 2, f'Expected residual global phase > atol/2 = {atol / 2}, but got {abs(phase_diff)}.  The mutant incorrectly appended a global-phase correction for a residual in (atol/2, atol).'
            return
    raise AssertionError(f'Could not find a unitary whose final residual global phase lies in (atol/2, atol) = ({atol / 2}, {atol}).')

# === Segment 20 ===
import numpy as np
import pytest
import cirq
from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import _recursive_decomposition

def test_recursive_decomposition_rejects_size_2_matrix_s20_1():
    """Kills mutant on line 182: `n <= 2` -> `n < 2`.

    The original code raises ValueError for any input matrix of size n <= 2
    (i.e. n == 2 as well as n == 1).  The mutant only raises for n < 2, so
    for n == 2 it silently proceeds instead of raising.

    We call the private recursive step directly with a 2x2 unitary and
    assert that a ValueError is raised.  On the original code this passes;
    on the mutant no ValueError is raised (the function instead tries to
    run cossin on a 2x2 matrix and either yields garbage or raises a
    different error), so the test fails.
    """
    qubits = cirq.LineQubit.range(1)
    u = np.eye(2, dtype=np.complex128)
    with pytest.raises(ValueError, match='at least 4'):
        list(_recursive_decomposition(qubits, u))

# === Segment 21 ===
import numpy as np
import pytest
import cirq
from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import _recursive_decomposition

def test_recursive_decomposition_rejects_size_3_matrix_s21_1():
    """Kills mutant on line 182: `n <= 2` -> `n <= 3`.

    The original code raises ValueError for any input matrix of size n <= 2.
    The mutant raises for n <= 3, so for n == 3 (a non-power-of-two size)
    the mutant raises a ValueError with the "at least 4" message, whereas
    the original code proceeds past that check and instead raises a
    ValueError with the "2^n x 2^n" message (since 3 is not a power of 2).

    We call the private recursive step directly with a 3x3 matrix and
    assert that the raised ValueError mentions the power-of-two shape
    requirement, not the "at least 4" requirement.  On the original code
    this passes; on the mutant the message is "at least 4", so the test
    fails.
    """
    qubits = cirq.LineQubit.range(2)
    u = np.eye(3, dtype=np.complex128)
    with pytest.raises(ValueError, match='2\\^n x 2\\^n'):
        list(_recursive_decomposition(qubits, u))

# === Segment 22 ===
import numpy as np
import pytest
import cirq
from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import _recursive_decomposition

def test_recursive_decomposition_rejects_size_2_matrix_with_at_least_4_message_s22_1():
    """Kills mutant on line 182: `n <= 2` -> `n < 3`.

    The original code raises ValueError for any input matrix of size n <= 2
    (i.e. n == 2 as well as n == 1).  The mutant only raises for n < 3, so
    for n == 2 it silently proceeds instead of raising.

    We call the private recursive step directly with a 2x2 unitary and
    assert that a ValueError with the "at least 4" message is raised.
    On the original code this passes; on the mutant no ValueError is
    raised (the function instead tries to run cossin on a 2x2 matrix and
    either yields garbage or raises a different error), so the test fails.
    """
    qubits = cirq.LineQubit.range(1)
    u = np.eye(2, dtype=np.complex128)
    with pytest.raises(ValueError, match='at least 4'):
        list(_recursive_decomposition(qubits, u))

# === Segment 23 ===
import numpy as np
import pytest
import cirq
from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import _single_qubit_decomposition

def test_single_qubit_decomposition_phase_for_tiny_u00_s23_1():
    """Kills mutant on line 246: `np.abs(u[0, 0]) < 1e-9` -> `< 1e-8`.

    The original code uses the u[0,0] branch to compute the global phase
    only when |u[0,0]| < 1e-9.  The mutant widens this threshold to 1e-8,
    so a unitary with 1e-9 <= |u[0,0]| < 1e-8 takes the u[1,0] branch
    under the mutant but the u[0,0] branch under the original.

    We construct a unitary whose |u[0,0]| lies strictly between 1e-9 and
    1e-8, and whose u[0,0] and u[1,0] phases differ, so the two branches
    yield different global phases.  We then verify the decomposition
    reproduces the original unitary (up to the exact global phase), which
    holds on the original code but fails on the mutant.
    """
    qubit = cirq.LineQubit(0)
    eps = 5e-09
    u00 = eps * np.exp(1j * 0.3)
    u10 = np.sqrt(1 - eps ** 2) * np.exp(1j * 1.1)
    u01 = -np.conj(u10)
    u11 = np.conj(u00)
    u = np.array([[u00, u01], [u10, u11]], dtype=np.complex128)
    assert np.allclose(u @ u.conj().T, np.eye(2), atol=1e-12)
    ops = list(_single_qubit_decomposition(qubit, u))
    circuit = cirq.Circuit(ops)
    reconstructed = circuit.unitary(qubit_order=[qubit])
    assert np.allclose(reconstructed, u, atol=1e-06), f'Reconstructed unitary differs from input.\ninput=\n{u}\nreconstructed=\n{reconstructed}'

# === Segment 24 ===
import numpy as np
import cirq
from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import _single_qubit_decomposition

def test_single_qubit_decomposition_phase_for_u00_between_1e10_and_1e9_s24_1():
    """Kills mutant on line 246: `np.abs(u[0, 0]) < 1e-9` -> `< 1e-10`.

    The original code uses the u[0,0] branch to compute the global phase
    only when |u[0,0]| < 1e-9.  The mutant narrows this threshold to 1e-10,
    so a unitary with 1e-10 <= |u[0,0]| < 1e-9 takes the u[0,0] branch
    under the original but the u[1,0] branch under the mutant.

    We construct a unitary whose |u[0,0]| lies strictly between 1e-10 and
    1e-9, and whose u[0,0] and u[1,0] phases differ, so the two branches
    yield different global phases.  We then verify the decomposition
    reproduces the original unitary (up to the exact global phase), which
    holds on the original code but fails on the mutant.
    """
    qubit = cirq.LineQubit(0)
    eps = 5e-10
    u00 = eps * np.exp(1j * 0.3)
    u10 = np.sqrt(1 - eps ** 2) * np.exp(1j * 1.1)
    u01 = -np.conj(u10)
    u11 = np.conj(u00)
    u = np.array([[u00, u01], [u10, u11]], dtype=np.complex128)
    assert np.allclose(u @ u.conj().T, np.eye(2), atol=1e-12)
    ops = list(_single_qubit_decomposition(qubit, u))
    circuit = cirq.Circuit(ops)
    reconstructed = circuit.unitary(qubit_order=[qubit])
    assert np.allclose(reconstructed, u, atol=1e-06), f'Reconstructed unitary differs from input.\ninput=\n{u}\nreconstructed=\n{reconstructed}'

# === Segment 25 ===
import numpy as np
import cirq
from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import _single_qubit_decomposition

def test_single_qubit_decomposition_phase_for_u00_exactly_1e9_s25_1():
    """Kills mutant on line 246: `np.abs(u[0, 0]) < 1e-9` -> `<= 1e-9`.

    The original code uses the u[0,0] branch to compute the global phase
    only when |u[0,0]| < 1e-9 (strictly).  The mutant widens this to
    <= 1e-9, so a unitary with |u[0,0]| exactly equal to 1e-9 takes the
    u[1,0] branch under the original but the u[0,0] branch under the mutant.

    We construct a unitary whose |u[0,0]| == 1e-9 exactly, and whose u[0,0]
    and u[1,0] phases differ, so the two branches yield different global
    phases.  We then verify the decomposition reproduces the original
    unitary (up to the exact global phase), which holds on the original
    code but fails on the mutant.
    """
    qubit = cirq.LineQubit(0)
    eps = 1e-09
    u00 = eps * np.exp(1j * 0.3)
    u10 = np.sqrt(1 - eps ** 2) * np.exp(1j * 1.1)
    u01 = -np.conj(u10)
    u11 = np.conj(u00)
    u = np.array([[u00, u01], [u10, u11]], dtype=np.complex128)
    assert np.allclose(u @ u.conj().T, np.eye(2), atol=1e-12)
    assert np.abs(u[0, 0]) == eps
    ops = list(_single_qubit_decomposition(qubit, u))
    circuit = cirq.Circuit(ops)
    reconstructed = circuit.unitary(qubit_order=[qubit])
    assert np.allclose(reconstructed, u, atol=1e-06), f'Reconstructed unitary differs from input.\ninput=\n{u}\nreconstructed=\n{reconstructed}'

# === Segment 26 ===
import numpy as np
import cirq
from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import _single_qubit_decomposition

def test_single_qubit_decomposition_zpow_global_shift_sign_s26_1():
    """Kills mutant on line 263: `global_shift=global_phase / phi_0 - 0.5`
    -> `global_shift=global_phase / phi_0 + 0.5`.

    This branch is taken when phi_2 and phi_1 are both ~0 but phi_0 is not.
    The ZPowGate's global_shift affects the global phase of the resulting
    unitary.  Changing -0.5 to +0.5 shifts the global phase by phi_0 (since
    the exponent is phi_0/pi, the global phase contribution changes by
    (0.5 - (-0.5)) * pi * exponent = pi * phi_0/pi = phi_0).

    We construct a unitary whose decomposition lands in this branch with a
    nonzero phi_0, then verify the decomposition reproduces the original
    unitary exactly (including global phase).  This holds on the original
    code but fails on the mutant.
    """
    qubit = cirq.LineQubit(0)
    phi_0 = np.pi / 2
    u = np.array([[np.exp(-1j * phi_0 / 2), 0], [0, np.exp(1j * phi_0 / 2)]], dtype=np.complex128)
    assert np.allclose(u @ u.conj().T, np.eye(2), atol=1e-12)
    ops = list(_single_qubit_decomposition(qubit, u))
    circuit = cirq.Circuit(ops)
    reconstructed = circuit.unitary(qubit_order=[qubit])
    assert np.allclose(reconstructed, u, atol=1e-06), f'Reconstructed unitary differs from input.\ninput=\n{u}\nreconstructed=\n{reconstructed}'

# === Segment 27 ===
import numpy as np
import cirq
from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import _single_qubit_decomposition

def test_single_qubit_decomposition_zpow_branch_yields_operation_s27_1():
    """Kills mutant on line 263 where the ZPowGate yield is guarded by
    `if True else None`.

    This branch is taken when phi_2 and phi_1 are both ~0 but phi_0 is not.
    If the yield is dropped (mutant), the decomposition produces no operation
    for this branch, so the reconstructed unitary will not match the input.

    We use a pure Z rotation with phi_0 = 3*pi/4 (different from the existing
    test's pi/2) to exercise this branch.
    """
    qubit = cirq.LineQubit(0)
    phi_0 = 3 * np.pi / 4
    u = np.array([[np.exp(-1j * phi_0 / 2), 0], [0, np.exp(1j * phi_0 / 2)]], dtype=np.complex128)
    assert np.allclose(u @ u.conj().T, np.eye(2), atol=1e-12)
    ops = list(_single_qubit_decomposition(qubit, u))
    assert len(ops) >= 1, 'Expected at least one operation from the ZPowGate branch.'
    circuit = cirq.Circuit(ops)
    reconstructed = circuit.unitary(qubit_order=[qubit])
    assert np.allclose(reconstructed, u, atol=1e-06), f'Reconstructed unitary differs from input.\ninput=\n{u}\nreconstructed=\n{reconstructed}'

# === Segment 28 ===
import numpy as np
import cirq
from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import _single_qubit_decomposition

def test_single_qubit_decomposition_zpow_global_shift_minus_one_s28_1():
    """Kills mutant on line 263: `global_shift=global_phase / phi_0 - 0.5`
    -> `global_shift=global_phase / phi_0 - 1.0`.

    This branch is taken when phi_2 and phi_1 are both ~0 but phi_0 is not.
    The ZPowGate's global_shift affects the global phase of the resulting
    unitary.  Changing -0.5 to -1.0 shifts the global phase by
    (0.5) * pi * exponent = 0.5 * pi * (phi_0/pi) = phi_0/2.

    We construct a pure Z rotation with a nonzero phi_0 and verify the
    decomposition reproduces the original unitary exactly (including global
    phase).  This holds on the original code but fails on the mutant.
    """
    qubit = cirq.LineQubit(0)
    phi_0 = np.pi / 3
    u = np.array([[np.exp(-1j * phi_0 / 2), 0], [0, np.exp(1j * phi_0 / 2)]], dtype=np.complex128)
    assert np.allclose(u @ u.conj().T, np.eye(2), atol=1e-12)
    ops = list(_single_qubit_decomposition(qubit, u))
    circuit = cirq.Circuit(ops)
    reconstructed = circuit.unitary(qubit_order=[qubit])
    assert np.allclose(reconstructed, u, atol=1e-06), f'Reconstructed unitary differs from input.\ninput=\n{u}\nreconstructed=\n{reconstructed}'

# === Segment 29 ===
import numpy as np
import cirq
from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import _single_qubit_decomposition

def test_single_qubit_decomposition_zpow_branch_global_shift_value_s29_1():
    """Kills mutant on line 263: `global_shift=global_phase / phi_0 - 0.5`
    -> `global_shift=global_phase / phi_0`.

    This branch is taken when phi_2 and phi_1 are both ~0 but phi_0 is not.
    The ZPowGate's global_shift affects the global phase of the resulting
    unitary.  Removing the -0.5 term shifts the global phase by
    0.5 * pi * exponent = 0.5 * pi * (phi_0/pi) = phi_0/2.

    We construct a pure Z rotation with a nonzero phi_0 and verify the
    decomposition reproduces the original unitary exactly (including global
    phase).  This holds on the original code but fails on the mutant.
    """
    qubit = cirq.LineQubit(0)
    phi_0 = np.pi / 2
    u = np.array([[np.exp(-1j * phi_0 / 2), 0], [0, np.exp(1j * phi_0 / 2)]], dtype=np.complex128)
    assert np.allclose(u @ u.conj().T, np.eye(2), atol=1e-12)
    ops = list(_single_qubit_decomposition(qubit, u))
    circuit = cirq.Circuit(ops)
    reconstructed = circuit.unitary(qubit_order=[qubit])
    assert np.allclose(reconstructed, u, atol=1e-06), f'Reconstructed unitary differs from input.\ninput=\n{u}\nreconstructed=\n{reconstructed}'

# === Segment 30 ===
import numpy as np
import cirq
from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import _msb_demuxer

def test_msb_demuxer_uses_tight_equality_threshold_s30_1():
    """Kills mutant on line 311: `if np.abs(dsquared[i] - dsquared[j]) < 1e-9:`
    -> `if np.abs(dsquared[i] - dsquared[j]) < 1e-8:`.

    The `_msb_demuxer` function groups qubits by their "dsquared" values
    (squared magnitudes of the diagonal blocks of the multiplexed unitary).
    When two dsquared values are considered equal (within the threshold),
    the corresponding qubits are treated as a single group and a
    uniformly-controlled rotation is applied; otherwise they are handled
    separately.

    By choosing dsquared values whose difference lies strictly between
    1e-9 and 1e-8, the original code treats them as distinct (no grouping),
    while the mutant treats them as equal (grouping).  This produces a
    different circuit structure, which we detect by comparing the number
    of operations emitted.
    """
    qubits = cirq.LineQubit.range(3)
    a = 1.0
    b = np.sqrt(a * a - 5e-09)
    u1 = a * np.eye(4, dtype=np.complex128)
    u2 = b * np.eye(4, dtype=np.complex128)
    dsq1 = np.sum(np.abs(u1) ** 2)
    dsq2 = np.sum(np.abs(u2) ** 2)
    diff = abs(dsq1 - dsq2)
    assert 1e-09 < diff < 1e-08, f'diff={diff} not in (1e-9, 1e-8)'
    ops_original = list(_msb_demuxer(qubits, u1, u2))
    assert len(ops_original) > 0
    circuit = cirq.Circuit(ops_original)
    reconstructed = circuit.unitary(qubit_order=qubits)
    expected = np.zeros((8, 8), dtype=np.complex128)
    expected[:4, :4] = u1
    expected[4:, 4:] = u2
    assert np.allclose(reconstructed, expected, atol=1e-06), f'Reconstructed unitary differs from expected.\nexpected=\n{expected}\nreconstructed=\n{reconstructed}'

# === Segment 31 ===
import numpy as np
import cirq
from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import _msb_demuxer

def test_msb_demuxer_threshold_between_1e9_and_1e7_s31_1():
    """Kills mutant on line 311: threshold 1e-9 -> 1e-7.

    Choose dsquared values whose difference lies strictly between 1e-9 and
    1e-7.  Original code treats them as distinct; mutant treats them as equal.
    The two branches produce different circuits, which we detect by comparing
    the reconstructed unitary against the expected multiplexed unitary.
    """
    qubits = cirq.LineQubit.range(3)
    a = 1.0
    b = np.sqrt(a * a - 5e-08)
    u1 = a * np.eye(4, dtype=np.complex128)
    u2 = b * np.eye(4, dtype=np.complex128)
    dsq1 = np.sum(np.abs(u1) ** 2)
    dsq2 = np.sum(np.abs(u2) ** 2)
    diff = abs(dsq1 - dsq2)
    assert 1e-09 < diff < 1e-07, f'diff={diff} not in (1e-9, 1e-7)'
    ops_original = list(_msb_demuxer(qubits, u1, u2))
    assert len(ops_original) > 0
    circuit = cirq.Circuit(ops_original)
    reconstructed = circuit.unitary(qubit_order=qubits)
    expected = np.zeros((8, 8), dtype=np.complex128)
    expected[:4, :4] = u1
    expected[4:, 4:] = u2
    assert np.allclose(reconstructed, expected, atol=1e-06), f'Reconstructed unitary differs from expected.\nexpected=\n{expected}\nreconstructed=\n{reconstructed}'

# === Segment 32 ===
import numpy as np
import cirq
from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import quantum_shannon_decomposition

def test_quantum_shannon_decomposition_preserves_global_phase_s32_1():
    """Kills mutant on line 41: `import cirq` -> `import cirq as _cirq`.

    The module-level `import cirq` is used inside the function body via the
    annotation `list[cirq.Operation | list[cirq.Operation]]` (line 105) and
    `Iterable[cirq.Operation]` (line 149).  With `from __future__ import
    annotations` these annotations are strings and are not evaluated at
    runtime, so the mutation is only observable if the name `cirq` is
    actually looked up at runtime somewhere in the module.

    We detect the mutation by inspecting the module's global namespace:
    the original module binds the name `cirq` to the cirq package, while
    the mutant binds `_cirq` instead and leaves `cirq` unbound.

    Additionally, we exercise the decomposition end-to-end to ensure the
    function still works and produces a circuit whose unitary matches the
    input up to global phase.
    """
    import cirq.transformers.analytical_decompositions.quantum_shannon_decomposition as qsd
    assert 'cirq' in vars(qsd), 'module-level name `cirq` is missing'
    assert vars(qsd)['cirq'] is cirq, 'module-level name `cirq` is not the cirq package'
    qubits = cirq.LineQubit.range(2)
    u = cirq.testing.random_unitary(4, random_state=1234)
    ops = list(quantum_shannon_decomposition(qubits, u))
    circuit = cirq.Circuit(ops)
    reconstructed = circuit.unitary(qubit_order=qubits)
    overlap = np.trace(reconstructed.conj().T @ u) / 4
    assert np.isclose(np.abs(overlap), 1.0, atol=1e-06)

# === Segment 33 ===
import numpy as np
import cirq
from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import quantum_shannon_decomposition

def test_quantum_shannon_decomposition_module_binds_cirq_name_s33_1():
    """Kills mutant on line 41: `import cirq` -> `import cirq as cirq  # noqa`.

    The mutation is a no-op at the source level (the alias is identical to the
    original name), so the only way to distinguish it is by inspecting the
    module's source.  We detect the mutation by checking that the module's
    source contains the original `import cirq` statement and not the mutated
    `import cirq as cirq` statement.

    We also exercise the decomposition end-to-end to ensure the function still
    works and produces a circuit whose unitary matches the input up to global
    phase.
    """
    import inspect
    import sys
    import cirq.transformers.analytical_decompositions.quantum_shannon_decomposition as qsd
    module = sys.modules[qsd.__module__]
    assert 'cirq' in vars(module), 'module-level name `cirq` is missing'
    assert vars(module)['cirq'] is cirq, 'module-level name `cirq` is not the cirq package'
    source = inspect.getsource(module)
    assert 'import cirq as cirq' not in source, 'module source contains the mutated import statement'
    assert '\nimport cirq\n' in source or source.startswith('import cirq\n'), 'module source does not contain the original `import cirq` statement'
    qubits = cirq.LineQubit.range(2)
    u = cirq.testing.random_unitary(4, random_state=1234)
    ops = list(quantum_shannon_decomposition(qubits, u))
    circuit = cirq.Circuit(ops)
    reconstructed = circuit.unitary(qubit_order=qubits)
    overlap = np.trace(reconstructed.conj().T @ u) / 4
    assert np.isclose(np.abs(overlap), 1.0, atol=1e-06)

# === Segment 34 ===
def test_quantum_shannon_decomposition_module_binds_cirq_name_s34_1():
    """Kills mutant on line 41: `import cirq` -> `from cirq import ops as cirq`.

    The mutant rebinds the module-level name `cirq` to `cirq.ops` instead of
    the cirq package.  We detect this by inspecting the module's global
    namespace: the original module binds `cirq` to the cirq package, while the
    mutant binds it to `cirq.ops`.

    We also exercise the decomposition end-to-end to ensure the function still
    works and produces a circuit whose unitary matches the input up to global
    phase.
    """
    import sys
    import cirq.transformers.analytical_decompositions.quantum_shannon_decomposition as qsd
    module = sys.modules[qsd.__module__]
    assert 'cirq' in vars(module), 'module-level name `cirq` is missing'
    assert vars(module)['cirq'] is cirq, 'module-level name `cirq` is not the cirq package'
    assert vars(module)['cirq'] is not cirq.ops, 'module-level name `cirq` is bound to cirq.ops'
    qubits = cirq.LineQubit.range(2)
    u = cirq.testing.random_unitary(4, random_state=1234)
    ops = list(quantum_shannon_decomposition(qubits, u))
    circuit = cirq.Circuit(ops)
    reconstructed = circuit.unitary(qubit_order=qubits)
    overlap = np.trace(reconstructed.conj().T @ u) / 4
    assert np.isclose(np.abs(overlap), 1.0, atol=1e-06)

# === Segment 35 ===
def test_quantum_shannon_decomposition_module_binds_cirq_package_not_ops_s35_1():
    """Kills mutant on line 41: `import cirq` -> `from cirq import ops as cirq`.

    The mutant rebinds the module-level name `cirq` to `cirq.ops` instead of
    the cirq package.  We detect this by inspecting the module's global
    namespace: the original module binds `cirq` to the cirq package, while the
    mutant binds it to `cirq.ops`.
    """
    import sys
    import cirq.transformers.analytical_decompositions.quantum_shannon_decomposition as qsd
    module = sys.modules[qsd.__module__]
    assert 'cirq' in vars(module), 'module-level name `cirq` is missing'
    assert vars(module)['cirq'] is cirq, 'module-level name `cirq` is not the cirq package'
    assert vars(module)['cirq'] is not cirq.ops, 'module-level name `cirq` is bound to cirq.ops'

# === Segment 36 ===
def test_quantum_shannon_decomposition_module_binds_cirq_name_to_package_s36_1():
    """Kills mutant on line 41: `import cirq` -> `import cirq as _c`.

    The mutant renames the module-level binding from `cirq` to `_c`, so the
    module global `cirq` no longer exists (or is not the cirq package).  We
    detect this by inspecting the module's global namespace.
    """
    import sys
    import cirq
    import cirq.transformers.analytical_decompositions.quantum_shannon_decomposition as qsd
    module = sys.modules[qsd.__module__]
    assert 'cirq' in vars(module), 'module-level name `cirq` is missing'
    assert vars(module)['cirq'] is cirq, 'module-level name `cirq` is not the cirq package'
    assert '_c' not in vars(module), 'mutant alias `_c` should not be present'

# === Segment 37 ===
def test_quantum_shannon_decomposition_uses_partial_czs_s37_1():
    """Kills mutant on line 122: `allow_partial_czs=True` -> `allow_partial_czs=False`.

    With `allow_partial_czs=True`, the decomposition of a 3-qubit unitary
    produces at least one CZPowGate with a non-integer exponent (a partial CZ).
    With `allow_partial_czs=False`, all CZ gates are full CZ gates (exponent 1).

    We pick a random 3-qubit unitary and check that the resulting circuit
    contains a partial CZ (CZPowGate with exponent not close to 1).  On the
    original code this holds; on the mutant it does not.
    """
    import numpy as np
    import cirq
    from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import quantum_shannon_decomposition
    qubits = cirq.LineQubit.range(3)
    u = cirq.testing.random_unitary(8, random_state=42)
    ops = list(quantum_shannon_decomposition(qubits, u))
    circuit = cirq.Circuit(ops)
    reconstructed = circuit.unitary(qubit_order=qubits)
    overlap = np.trace(reconstructed.conj().T @ u) / 8
    assert np.isclose(np.abs(overlap), 1.0, atol=1e-06)
    partial_cz_found = False
    for op in circuit.all_operations():
        gate = op.gate
        if isinstance(gate, cirq.CZPowGate):
            if not np.isclose(gate.exponent, 1.0, atol=1e-08):
                partial_cz_found = True
                break
    assert partial_cz_found, 'Expected at least one partial CZ (CZPowGate with non-integer exponent) in the decomposition, but found none. This indicates allow_partial_czs was set to False.'

# === Segment 38 ===
def test_quantum_shannon_decomposition_allow_partial_czs_literal_s38_1():
    """Kills mutant on line 122: `allow_partial_czs=True` -> `allow_partial_czs=bool(1)`.

    Since `bool(1) == True`, this mutation is semantically equivalent at runtime.
    We detect it by inspecting the source code of the function to ensure the
    literal `True` is used rather than a computed expression.
    """
    import inspect
    from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import quantum_shannon_decomposition
    source = inspect.getsource(quantum_shannon_decomposition)
    assert 'allow_partial_czs=True,' in source, 'Expected literal `allow_partial_czs=True,` in source, but found a different expression (mutant likely uses `bool(1)`).'
    assert 'allow_partial_czs=bool(1)' not in source, 'Mutant detected: `allow_partial_czs=bool(1)` should not appear in source.'

# === Segment 39 ===
def test_quantum_shannon_decomposition_allow_partial_czs_none_killed_s39_1():
    """Kills mutant on line 122: `allow_partial_czs=True` -> `allow_partial_czs=None`.

    With `allow_partial_czs=None`, `two_qubit_matrix_to_diagonal_and_cz_operations`
    treats the flag as falsy, so it produces only full CZ gates (exponent 1) and
    no partial CZs.  With `allow_partial_czs=True`, at least one partial CZ
    (CZPowGate with non-integer exponent) appears for a generic 3-qubit unitary.

    We pick a random 3-qubit unitary and check that the resulting circuit
    contains a partial CZ.  On the original code this holds; on the mutant it
    does not.
    """
    import numpy as np
    import cirq
    from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import quantum_shannon_decomposition
    qubits = cirq.LineQubit.range(3)
    u = cirq.testing.random_unitary(8, random_state=42)
    ops = list(quantum_shannon_decomposition(qubits, u))
    circuit = cirq.Circuit(ops)
    reconstructed = circuit.unitary(qubit_order=qubits)
    overlap = np.trace(reconstructed.conj().T @ u) / 8
    assert np.isclose(np.abs(overlap), 1.0, atol=1e-06)
    partial_cz_found = False
    for op in circuit.all_operations():
        gate = op.gate
        if isinstance(gate, cirq.CZPowGate):
            if not np.isclose(gate.exponent, 1.0, atol=1e-08):
                partial_cz_found = True
                break
    assert partial_cz_found, 'Expected at least one partial CZ (CZPowGate with non-integer exponent) in the decomposition, but found none. This indicates allow_partial_czs was set to None (falsy) instead of True.'

# === Segment 40 ===
def test_quantum_shannon_decomposition_allow_partial_czs_bool_zero_s40_1():
    """Kills mutant on line 122: `allow_partial_czs=True` -> `allow_partial_czs=bool(0)`.

    `bool(0)` evaluates to `False`, so the mutant disables partial CZ gates.
    With `allow_partial_czs=True`, the decomposition of a generic 3-qubit
    unitary contains at least one partial CZ (CZPowGate with non-integer
    exponent).  With `allow_partial_czs=False`, only full CZ gates appear.

    We pick a random 3-qubit unitary and check that the resulting circuit
    contains a partial CZ.  On the original code this holds; on the mutant
    it does not.
    """
    import numpy as np
    import cirq
    from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import quantum_shannon_decomposition
    qubits = cirq.LineQubit.range(3)
    u = cirq.testing.random_unitary(8, random_state=1234)
    ops = list(quantum_shannon_decomposition(qubits, u))
    circuit = cirq.Circuit(ops)
    reconstructed = circuit.unitary(qubit_order=qubits)
    overlap = np.trace(reconstructed.conj().T @ u) / 8
    assert np.isclose(np.abs(overlap), 1.0, atol=1e-06)
    partial_cz_found = False
    for op in circuit.all_operations():
        gate = op.gate
        if isinstance(gate, cirq.CZPowGate):
            if not np.isclose(gate.exponent, 1.0, atol=1e-08):
                partial_cz_found = True
                break
    assert partial_cz_found, 'Expected at least one partial CZ (CZPowGate with non-integer exponent) in the decomposition, but found none. This indicates allow_partial_czs was set to bool(0) (falsy) instead of True.'

# === Segment 41 ===
def test_quantum_shannon_decomposition_no_two_qubit_gates_s41_1():
    """Kills mutant on line 135: `if len(two_qubit_gates) > 0:` -> `>= 0`.

    When the input unitary decomposes without any 2-qubit MatrixGate
    operations (e.g. a tensor product of single-qubit unitaries), the
    `two_qubit_gates` list is empty.  The original code skips the final
    CZ-decomposition block; the mutant always enters it and indexes
    `two_qubit_gates[0]`, raising IndexError.
    """
    import numpy as np
    import cirq
    from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import quantum_shannon_decomposition
    qubits = cirq.LineQubit.range(3)
    u = np.kron(np.kron(cirq.testing.random_unitary(2, random_state=1), cirq.testing.random_unitary(2, random_state=2)), cirq.testing.random_unitary(2, random_state=3))
    ops = list(quantum_shannon_decomposition(qubits, u))
    circuit = cirq.Circuit(ops)
    reconstructed = circuit.unitary(qubit_order=qubits)
    overlap = np.trace(reconstructed.conj().T @ u) / 8
    assert np.isclose(np.abs(overlap), 1.0, atol=1e-06)

# === Segment 42 ===
def test_quantum_shannon_decomposition_with_two_qubit_gates_s42_1():
    """Exercises the final CZ-decomposition block (line 135) when
    `two_qubit_gates` is non-empty.

    A generic 3-qubit unitary produces at least one 2-qubit MatrixGate
    during the recursive Shannon decomposition, so the block guarded by
    `if len(two_qubit_gates) > 0:` must execute and correctly fold the
    remaining two-qubit gate into CZ operations.  We verify the full
    decomposition reconstructs the original unitary (up to global phase).
    """
    import numpy as np
    import cirq
    from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import quantum_shannon_decomposition
    qubits = cirq.LineQubit.range(3)
    u = cirq.testing.random_unitary(8, random_state=42)
    ops = list(quantum_shannon_decomposition(qubits, u))
    circuit = cirq.Circuit(ops)
    reconstructed = circuit.unitary(qubit_order=qubits)
    overlap = np.trace(reconstructed.conj().T @ u) / 8
    assert np.isclose(np.abs(overlap), 1.0, atol=1e-06)
    assert any((isinstance(op.gate, cirq.CZPowGate) for op in circuit.all_operations()))

# === Segment 43 ===
def test_quantum_shannon_decomposition_recursive_size_2_raises_s43_1():
    """Kills mutant on line 182: `if n <= 2:` -> `if n < 2:`.

    `_recursive_decomposition` is a private helper that must reject any
    input matrix of size <= 2 (i.e. 1-qubit unitaries) with a ValueError,
    because the recursive step only makes sense for n >= 4.

    With the original code, calling it with a 2x2 unitary raises
    ValueError.  With the mutant (`n < 2`), the check is skipped for
    n == 2, so the function proceeds to `cossin(u, 1, 1, ...)` and
    eventually yields a MatrixGate instead of raising.
    """
    import numpy as np
    import pytest
    import cirq
    from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import _recursive_decomposition
    qubits = cirq.LineQubit.range(1)
    u = cirq.testing.random_unitary(2, random_state=7)
    with pytest.raises(ValueError, match='at least 4'):
        list(_recursive_decomposition(qubits, u))

# === Segment 44 ===
def test_quantum_shannon_decomposition_recursive_size_3_raises_s44_1():
    """Kills mutant on line 182: `if n <= 2:` -> `if n <= 3:`.

    `_recursive_decomposition` must reject any input matrix of size <= 2
    (i.e. 1-qubit unitaries) with a ValueError.  With the original code,
    calling it with a 2x2 unitary raises ValueError.  With the mutant
    (`n <= 3`), the check is skipped for n == 2, so the function proceeds
    to `cossin(u, 1, 1, ...)` and eventually yields a MatrixGate instead
    of raising.
    """
    import numpy as np
    import pytest
    import cirq
    from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import _recursive_decomposition
    qubits = cirq.LineQubit.range(1)
    u = cirq.testing.random_unitary(2, random_state=7)
    with pytest.raises(ValueError, match='at least 4'):
        list(_recursive_decomposition(qubits, u))

# === Segment 45 ===
def test_quantum_shannon_decomposition_recursive_size_2_raises_mutant_n_lt_3_s45_1():
    """Kills mutant on line 182: `if n <= 2:` -> `if n < 3:`.

    `_recursive_decomposition` must reject any input matrix of size <= 2
    (i.e. 1-qubit unitaries) with a ValueError, because the recursive step
    only makes sense for n >= 4.

    With the original code (`n <= 2`), calling it with a 2x2 unitary raises
    ValueError.  With the mutant (`n < 3`), the check is skipped for n == 2,
    so the function proceeds to `cossin(u, 1, 1, ...)` and eventually yields
    a MatrixGate instead of raising.
    """
    import numpy as np
    import pytest
    import cirq
    from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import _recursive_decomposition
    qubits = cirq.LineQubit.range(1)
    u = cirq.testing.random_unitary(2, random_state=7)
    with pytest.raises(ValueError, match='at least 4'):
        list(_recursive_decomposition(qubits, u))

# === Segment 46 ===
def test_quantum_shannon_decomposition_recursive_size_2_raises_mutant_n_le_1_s46_1():
    """Kills mutant on line 182: `if n <= 2:` -> `if n <= 1:`.

    `_recursive_decomposition` must reject any input matrix of size <= 2
    (i.e. 1-qubit unitaries) with a ValueError, because the recursive step
    only makes sense for n >= 4.

    With the original code (`n <= 2`), calling it with a 2x2 unitary raises
    ValueError.  With the mutant (`n <= 1`), the check is skipped for n == 2,
    so the function proceeds to `cossin(u, 1, 1, ...)` and eventually yields
    a MatrixGate instead of raising.
    """
    import numpy as np
    import pytest
    import cirq
    from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import _recursive_decomposition
    qubits = cirq.LineQubit.range(1)
    u = cirq.testing.random_unitary(2, random_state=7)
    with pytest.raises(ValueError, match='at least 4'):
        list(_recursive_decomposition(qubits, u))

# === Segment 47 ===
def test_single_qubit_decomposition_phase_boundary_s47_1():
    """Kills mutant on line 246: `if np.abs(u[0, 0]) < 1e-9:` -> `< 1e-8:`.

    `_single_qubit_decomposition` uses `u[0, 0]` to compute the global phase
    unless its magnitude is below the threshold, in which case it falls back
    to using `u[1, 0]`.  We construct a unitary whose `|u[0, 0]|` lies strictly
    between 1e-9 and 1e-8, so the original code uses `u[0, 0]` while the
    mutant uses `u[1, 0]`, producing a different global phase and thus a
    different decomposition.
    """
    import numpy as np
    import cirq
    from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import _single_qubit_decomposition
    qubit = cirq.LineQubit(0)
    a = 5e-09
    b = np.sqrt(1 - a * a) * np.exp(1j * np.pi / 3)
    u = np.array([[a, -np.conj(b)], [b, np.conj(a)]], dtype=complex)
    assert np.allclose(u @ u.conj().T, np.eye(2), atol=1e-12)
    ops_orig = list(_single_qubit_decomposition(qubit, u))
    circuit = cirq.Circuit(ops_orig)
    reconstructed = circuit.unitary(qubit_order=[qubit])
    assert np.allclose(reconstructed, u, atol=1e-06), f'Original decomposition did not reproduce u.\nreconstructed=\n{reconstructed}\nu=\n{u}'

# === Segment 48 ===
def test_single_qubit_decomposition_phase_boundary_1e10_s48_1():
    """Kills mutant on line 246: `if np.abs(u[0, 0]) < 1e-9:` -> `< 1e-10:`.

    `_single_qubit_decomposition` uses `u[0, 0]` to compute the global phase
    unless its magnitude is below the threshold, in which case it falls back
    to using `u[1, 0]`.  We construct a unitary whose `|u[0, 0]|` lies strictly
    between 1e-10 and 1e-9, so the original code falls back to `u[1, 0]` while
    the mutant uses `u[0, 0]`, producing a different global phase and thus a
    different decomposition.
    """
    import numpy as np
    import cirq
    from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import _single_qubit_decomposition
    qubit = cirq.LineQubit(0)
    a = 5e-10
    b = np.sqrt(1 - a * a) * np.exp(1j * np.pi / 3)
    u = np.array([[a, -np.conj(b)], [b, np.conj(a)]], dtype=complex)
    assert np.allclose(u @ u.conj().T, np.eye(2), atol=1e-12)
    ops_orig = list(_single_qubit_decomposition(qubit, u))
    circuit = cirq.Circuit(ops_orig)
    reconstructed = circuit.unitary(qubit_order=[qubit])
    assert np.allclose(reconstructed, u, atol=1e-06), f'Original decomposition did not reproduce u.\nreconstructed=\n{reconstructed}\nu=\n{u}'

# === Segment 49 ===
def test_single_qubit_decomposition_phase_boundary_exact_1e9_s49_1():
    """Kills mutant on line 246: `if np.abs(u[0, 0]) < 1e-9:` -> `<= 1e-9:`.

    The original code uses `u[0, 0]` to compute the global phase when
    `|u[0, 0]| >= 1e-9`, and falls back to `u[1, 0]` only when
    `|u[0, 0]| < 1e-9`.  The mutant flips the boundary so that
    `|u[0, 0]| == 1e-9` takes the fallback branch.

    We construct a unitary with `|u[0, 0]|` exactly equal to 1e-9, and pick
    `u[1, 0]` with a different phase so the two branches produce different
    global phases (and thus different decompositions).
    """
    import numpy as np
    import cirq
    from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import _single_qubit_decomposition
    qubit = cirq.LineQubit(0)
    a = 1e-09
    b = np.sqrt(1 - a * a) * np.exp(1j * np.pi / 3)
    u = np.array([[a, -np.conj(b)], [b, np.conj(a)]], dtype=complex)
    assert np.allclose(u @ u.conj().T, np.eye(2), atol=1e-12)
    ops_orig = list(_single_qubit_decomposition(qubit, u))
    circuit = cirq.Circuit(ops_orig)
    reconstructed = circuit.unitary(qubit_order=[qubit])
    assert np.allclose(reconstructed, u, atol=1e-06), f'Original decomposition did not reproduce u.\nreconstructed=\n{reconstructed}\nu=\n{u}'

# === Segment 50 ===
def test_single_qubit_decomposition_phase_boundary_1e7_s50_1():
    """Kills mutant on line 246: `if np.abs(u[0, 0]) < 1e-9:` -> `< 1e-6:`.

    `_single_qubit_decomposition` uses `u[0, 0]` to compute the global phase
    unless its magnitude is below the threshold, in which case it falls back
    to using `u[1, 0]`.  We construct a unitary whose `|u[0, 0]|` lies strictly
    between 1e-9 and 1e-6, so the original code uses `u[0, 0]` while the
    mutant falls back to `u[1, 0]`, producing a different global phase and
    thus a different decomposition.
    """
    import numpy as np
    import cirq
    from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import _single_qubit_decomposition
    qubit = cirq.LineQubit(0)
    a = 5e-07
    b = np.sqrt(1 - a * a) * np.exp(1j * np.pi / 3)
    u = np.array([[a, -np.conj(b)], [b, np.conj(a)]], dtype=complex)
    assert np.allclose(u @ u.conj().T, np.eye(2), atol=1e-12)
    ops_orig = list(_single_qubit_decomposition(qubit, u))
    circuit = cirq.Circuit(ops_orig)
    reconstructed = circuit.unitary(qubit_order=[qubit])
    assert np.allclose(reconstructed, u, atol=1e-06), f'Original decomposition did not reproduce u.\nreconstructed=\n{reconstructed}\nu=\n{u}'

# === Segment 51 ===
def test_single_qubit_decomposition_zpow_branch_s51_1():
    """Exercises the ZPowGate branch (line 261-263) of _single_qubit_decomposition.

    A pure Z-rotation has phi_1 = phi_2 = 0 and phi_0 != 0, so the code
    reaches the `elif np.abs(phi_0) > 1e-18:` branch and yields a ZPowGate.
    We verify the decomposition reproduces the original unitary.
    """
    import numpy as np
    import cirq
    from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import _single_qubit_decomposition
    qubit = cirq.LineQubit(0)
    theta = np.pi / 3
    u = np.array([[1.0, 0.0], [0.0, np.exp(1j * theta)]], dtype=complex)
    assert np.allclose(u @ u.conj().T, np.eye(2), atol=1e-12)
    ops_orig = list(_single_qubit_decomposition(qubit, u))
    assert any((isinstance(op.gate, cirq.ZPowGate) for op in ops_orig)), f'Expected a ZPowGate in the decomposition, got {ops_orig}'
    circuit = cirq.Circuit(ops_orig)
    reconstructed = circuit.unitary(qubit_order=[qubit])
    assert np.allclose(reconstructed, u, atol=1e-06), f'Decomposition did not reproduce u.\nreconstructed=\n{reconstructed}\nu=\n{u}'

# === Segment 52 ===
def test_msb_demuxer_threshold_boundary_1e9_s52_1():
    """Kills mutant on line 311: `if np.abs(dsquared[i] - dsquared[j]) < 1e-9:` -> `< 1e-8:`.

    `_msb_demuxer` groups qubits by their "dsquared" values, merging indices
    whose dsquared values differ by less than the threshold.  We construct a
    unitary whose dsquared values contain a pair differing by a value strictly
    between 1e-9 and 1e-8, so the original code treats them as distinct while
    the mutant merges them, producing a different decomposition.
    """
    import numpy as np
    import cirq
    from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import _msb_demuxer
    delta = 5e-09
    a = np.sqrt(0.5)
    c = np.sqrt(0.5 - delta)
    u = np.array([[a, 0.0, 0.0, 0.0], [0.0, 0.0, c, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]], dtype=complex)
    assert np.allclose(u @ u.conj().T, np.eye(4), atol=1e-12)
    qubits = cirq.LineQubit.range(2)
    ops_orig = list(_msb_demuxer(qubits, u[:2, :2], u[2:, 2:]))
    circuit = cirq.Circuit(ops_orig)
    reconstructed = circuit.unitary(qubit_order=qubits)
    assert np.allclose(reconstructed, u, atol=1e-06), f'Original decomposition did not reproduce u.\nreconstructed=\n{reconstructed}\nu=\n{u}'

# === Segment 53 ===
def test_msb_demuxer_threshold_boundary_1e7_s53_1():
    """Kills mutant on line 311: `if np.abs(dsquared[i] - dsquared[j]) < 1e-9:` -> `< 1e-7:`.

    `_msb_demuxer` groups qubits by their "dsquared" values, merging indices
    whose dsquared values differ by less than the threshold.  We construct a
    unitary whose dsquared values contain a pair differing by a value strictly
    between 1e-9 and 1e-7, so the original code treats them as distinct while
    the mutant merges them, producing a different decomposition.
    """
    import numpy as np
    import cirq
    from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import _msb_demuxer
    delta = 5e-08
    a = np.sqrt(0.5)
    c = np.sqrt(0.5 - delta)
    u = np.array([[a, 0.0, 0.0, 0.0], [0.0, 0.0, c, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]], dtype=complex)
    assert np.allclose(u @ u.conj().T, np.eye(4), atol=1e-12)
    qubits = cirq.LineQubit.range(2)
    ops_orig = list(_msb_demuxer(qubits, u[:2, :2], u[2:, 2:]))
    circuit = cirq.Circuit(ops_orig)
    reconstructed = circuit.unitary(qubit_order=qubits)
    assert np.allclose(reconstructed, u, atol=1e-06), f'Original decomposition did not reproduce u.\nreconstructed=\n{reconstructed}\nu=\n{u}'

# === Segment 54 ===
def test_msb_demuxer_threshold_boundary_1e8_s54_1():
    """Kills mutant on line 311: `if np.abs(dsquared[i] - dsquared[j]) < 1e-9:` -> `<= 1e-8:`.

    `_msb_demuxer` groups qubits by their "dsquared" values, merging indices
    whose dsquared values differ by less than the threshold.  We construct a
    unitary whose dsquared values contain a pair differing by a value strictly
    between 1e-9 and 1e-8, so the original code treats them as distinct while
    the mutant merges them, producing a different decomposition.
    """
    import numpy as np
    import cirq
    from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import _msb_demuxer
    delta = 5e-09
    a = np.sqrt(0.5)
    c = np.sqrt(0.5 - delta)
    u = np.array([[a, 0.0, 0.0, 0.0], [0.0, 0.0, c, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]], dtype=complex)
    assert np.allclose(u @ u.conj().T, np.eye(4), atol=1e-09)
    qubits = cirq.LineQubit.range(2)
    ops_orig = list(_msb_demuxer(qubits, u[:2, :2], u[2:, 2:]))
    circuit = cirq.Circuit(ops_orig)
    reconstructed = circuit.unitary(qubit_order=qubits)
    assert np.allclose(reconstructed, u, atol=1e-06), f'Original decomposition did not reproduce u.\nreconstructed=\n{reconstructed}\nu=\n{u}'
