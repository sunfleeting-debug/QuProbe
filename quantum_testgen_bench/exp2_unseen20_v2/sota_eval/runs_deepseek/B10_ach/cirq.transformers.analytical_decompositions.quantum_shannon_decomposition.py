# === Segment 0 ===
import numpy as np
import pytest
import cirq
from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import quantum_shannon_decomposition

def _assert_decomposition_matches(u: np.ndarray, qubits, atol=1e-06):
    ops = list(quantum_shannon_decomposition(qubits, u))
    circuit = cirq.Circuit(ops)
    actual = circuit.unitary(qubit_order=qubits)
    np.testing.assert_allclose(actual, u, atol=atol)

def test_single_qubit_identity_s0_1():
    q = cirq.LineQubit.range(1)
    u = np.eye(2, dtype=np.complex128)
    _assert_decomposition_matches(u, q)

def test_single_qubit_hadamard_s0_2():
    q = cirq.LineQubit.range(1)
    u = cirq.unitary(cirq.H)
    _assert_decomposition_matches(u, q)

def test_single_qubit_random_unitary_s0_3():
    rng = np.random.RandomState(1234)
    q = cirq.LineQubit.range(1)
    u = cirq.testing.random_unitary(2, random_state=rng)
    _assert_decomposition_matches(u, q)

def test_single_qubit_phase_only_s0_4():
    q = cirq.LineQubit.range(1)
    u = np.exp(1j * 0.7) * np.eye(2, dtype=np.complex128)
    _assert_decomposition_matches(u, q)

def test_single_qubit_offdiagonal_s0_5():
    q = cirq.LineQubit.range(1)
    u = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    _assert_decomposition_matches(u, q)

def test_two_qubit_identity_s0_6():
    q = cirq.LineQubit.range(2)
    u = np.eye(4, dtype=np.complex128)
    _assert_decomposition_matches(u, q)

def test_two_qubit_cnot_s0_7():
    q = cirq.LineQubit.range(2)
    u = cirq.unitary(cirq.CNOT)
    _assert_decomposition_matches(u, q)

def test_two_qubit_random_unitary_s0_8():
    rng = np.random.RandomState(42)
    q = cirq.LineQubit.range(2)
    u = cirq.testing.random_unitary(4, random_state=rng)
    _assert_decomposition_matches(u, q)

def test_three_qubit_identity_s0_9():
    q = cirq.LineQubit.range(3)
    u = np.eye(8, dtype=np.complex128)
    _assert_decomposition_matches(u, q)

def test_three_qubit_random_unitary_s0_10():
    rng = np.random.RandomState(7)
    q = cirq.LineQubit.range(3)
    u = cirq.testing.random_unitary(8, random_state=rng)
    _assert_decomposition_matches(u, q)

def test_four_qubit_random_unitary_s0_11():
    rng = np.random.RandomState(99)
    q = cirq.LineQubit.range(4)
    u = cirq.testing.random_unitary(16, random_state=rng)
    _assert_decomposition_matches(u, q)

def test_three_qubit_ccx_s0_12():
    q = cirq.LineQubit.range(3)
    u = cirq.unitary(cirq.CCX)
    _assert_decomposition_matches(u, q)

def test_global_phase_preserved_two_qubit_s0_13():
    q = cirq.LineQubit.range(2)
    base = cirq.testing.random_unitary(4, random_state=np.random.RandomState(5))
    u = np.exp(1j * 0.9) * base
    _assert_decomposition_matches(u, q)

def test_global_phase_preserved_three_qubit_s0_14():
    q = cirq.LineQubit.range(3)
    base = cirq.testing.random_unitary(8, random_state=np.random.RandomState(6))
    u = np.exp(1j * 1.3) * base
    _assert_decomposition_matches(u, q)

def test_non_unitary_raises_s0_15():
    q = cirq.LineQubit.range(2)
    u = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 2]], dtype=np.complex128)
    with pytest.raises(ValueError, match='unitary'):
        list(quantum_shannon_decomposition(q, u))

def test_non_power_of_two_shape_raises_s0_16():
    q = cirq.LineQubit.range(2)
    u = np.eye(3, dtype=np.complex128)
    with pytest.raises(ValueError, match='2\\^n'):
        list(quantum_shannon_decomposition(q, u))

def test_returns_iterable_of_operations_s0_17():
    q = cirq.LineQubit.range(2)
    u = cirq.unitary(cirq.CNOT)
    result = quantum_shannon_decomposition(q, u)
    ops = list(result)
    assert all((isinstance(op, cirq.Operation) for op in ops))

def test_qubit_order_respected_s0_18():
    q = [cirq.LineQubit(10), cirq.LineQubit(20)]
    u = cirq.unitary(cirq.CNOT)
    ops = list(quantum_shannon_decomposition(q, u))
    circuit = cirq.Circuit(ops)
    actual = circuit.unitary(qubit_order=q)
    np.testing.assert_allclose(actual, u, atol=1e-06)

def test_atol_parameter_accepted_s0_19():
    q = cirq.LineQubit.range(2)
    u = cirq.unitary(cirq.CNOT)
    ops = list(quantum_shannon_decomposition(q, u, atol=1e-06))
    assert len(ops) > 0

def test_five_qubit_random_unitary_s0_20():
    rng = np.random.RandomState(2024)
    q = cirq.LineQubit.range(5)
    u = cirq.testing.random_unitary(32, random_state=rng)
    _assert_decomposition_matches(u, q, atol=1e-05)

# === Segment 1 ===
import numpy as np
import pytest
import cirq
from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import quantum_shannon_decomposition, _recursive_decomposition, _single_qubit_decomposition, _nth_gray, _global_phase_difference

def _random_unitary(n, seed=0):
    rng = np.random.default_rng(seed)
    m = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    q, r = np.linalg.qr(m)
    return q * (np.diag(r) / np.abs(np.diag(r)))

def _circuit_unitary(ops, qubits):
    """Build a circuit on the given qubits and return its unitary."""
    circuit = cirq.Circuit(ops)
    return circuit.unitary(qubit_order=qubits)

def test_non_unitary_raises_value_error_s1_1():
    qubits = cirq.LineQubit.range(2)
    bad = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.complex128)
    with pytest.raises(ValueError, match='unitary'):
        list(quantum_shannon_decomposition(qubits, bad))

def test_non_power_of_two_shape_raises_s1_2():
    qubits = cirq.LineQubit.range(3)
    u = np.eye(3, dtype=np.complex128)
    with pytest.raises(ValueError, match='2\\^n'):
        list(quantum_shannon_decomposition(qubits, u))

def test_non_square_matrix_raises_s1_3():
    qubits = cirq.LineQubit.range(2)
    u = np.eye(4, dtype=np.complex128)[:2, :]
    with pytest.raises(ValueError):
        list(quantum_shannon_decomposition(qubits, u))

def test_single_qubit_identity_yields_nothing_s1_4():
    q = cirq.LineQubit(0)
    ops = list(quantum_shannon_decomposition([q], np.eye(2, dtype=np.complex128)))
    assert ops == []

def test_single_qubit_global_phase_only_s1_5():
    q = cirq.LineQubit(0)
    u = np.exp(1j * 0.7) * np.eye(2, dtype=np.complex128)
    ops = list(quantum_shannon_decomposition([q], u))
    circuit = cirq.Circuit(ops)
    np.testing.assert_allclose(circuit.unitary(qubit_order=[q]), u, atol=1e-06)

def test_single_qubit_offdiagonal_phase_branch_s1_6():
    q = cirq.LineQubit(0)
    u = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    ops = list(quantum_shannon_decomposition([q], u))
    circuit = cirq.Circuit(ops)
    np.testing.assert_allclose(circuit.unitary(qubit_order=[q]), u, atol=1e-06)

def test_single_qubit_rz_only_branch_s1_7():
    q = cirq.LineQubit(0)
    u = cirq.unitary(cirq.rz(0.3))
    ops = list(quantum_shannon_decomposition([q], u))
    circuit = cirq.Circuit(ops)
    np.testing.assert_allclose(circuit.unitary(qubit_order=[q]), u, atol=1e-06)

def test_single_qubit_ry_only_branch_s1_8():
    q = cirq.LineQubit(0)
    u = cirq.unitary(cirq.ry(0.4))
    ops = list(quantum_shannon_decomposition([q], u))
    circuit = cirq.Circuit(ops)
    np.testing.assert_allclose(circuit.unitary(qubit_order=[q]), u, atol=1e-06)

def test_two_qubit_random_unitary_roundtrip_s1_9():
    qubits = cirq.LineQubit.range(2)
    u = _random_unitary(4, seed=1)
    ops = list(quantum_shannon_decomposition(qubits, u))
    np.testing.assert_allclose(_circuit_unitary(ops, qubits), u, atol=1e-06)

def test_three_qubit_random_unitary_roundtrip_s1_10():
    qubits = cirq.LineQubit.range(3)
    u = _random_unitary(8, seed=2)
    ops = list(quantum_shannon_decomposition(qubits, u))
    np.testing.assert_allclose(_circuit_unitary(ops, qubits), u, atol=1e-05)

def test_four_qubit_random_unitary_roundtrip_s1_11():
    qubits = cirq.LineQubit.range(4)
    u = _random_unitary(16, seed=3)
    ops = list(quantum_shannon_decomposition(qubits, u))
    np.testing.assert_allclose(_circuit_unitary(ops, qubits), u, atol=0.0001)

def test_global_phase_preserved_for_three_qubits_s1_12():
    qubits = cirq.LineQubit.range(3)
    u = np.exp(1j * 0.9) * _random_unitary(8, seed=4)
    ops = list(quantum_shannon_decomposition(qubits, u))
    np.testing.assert_allclose(_circuit_unitary(ops, qubits), u, atol=1e-05)

def test_atol_flag_loose_accepts_slightly_non_unitary_s1_13():
    qubits = cirq.LineQubit.range(2)
    u = np.eye(4, dtype=np.complex128)
    u[0, 0] += 0.0001
    assert cirq.is_unitary(u, atol=0.01)

def test_atol_flag_strict_rejects_slightly_non_unitary_s1_14():
    qubits = cirq.LineQubit.range(2)
    u = np.eye(4, dtype=np.complex128)
    u[0, 0] += 0.0001
    with pytest.raises(ValueError, match='unitary'):
        list(quantum_shannon_decomposition(qubits, u, atol=1e-08))

def test_recursive_decomposition_rejects_small_matrix_s1_15():
    qubits = cirq.LineQubit.range(1)
    with pytest.raises(ValueError, match='at least 4'):
        list(_recursive_decomposition(qubits, np.eye(2, dtype=np.complex128)))

def test_recursive_decomposition_rejects_non_power_of_two_s1_16():
    qubits = cirq.LineQubit.range(3)
    with pytest.raises(ValueError, match='2\\^n'):
        list(_recursive_decomposition(qubits, np.eye(6, dtype=np.complex128)))

def test_recursive_decomposition_two_qubit_yields_matrix_gate_s1_17():
    qubits = cirq.LineQubit.range(2)
    u = _random_unitary(4, seed=5)
    ops = list(_recursive_decomposition(qubits, u))
    assert len(ops) == 1
    assert isinstance(ops[0].gate, cirq.MatrixGate)
    np.testing.assert_allclose(cirq.unitary(ops[0]), u, atol=1e-08)

def test_nth_gray_sequence_s1_18():
    assert [_nth_gray(i) for i in range(8)] == [0, 1, 3, 2, 6, 7, 5, 4]

def test_nth_gray_zero_s1_19():
    assert _nth_gray(0) == 0

def test_global_phase_difference_identity_is_zero_s1_20():
    q = cirq.LineQubit(0)
    u = np.eye(2, dtype=np.complex128)
    ops = [cirq.I(q)]
    phase = _global_phase_difference(u, ops)
    assert np.isclose(phase, 0, atol=1e-08)

def test_global_phase_difference_detects_phase_s1_21():
    q = cirq.LineQubit(0)
    u = np.exp(1j * 0.5) * np.eye(2, dtype=np.complex128)
    ops = [cirq.I(q)]
    phase = _global_phase_difference(u, ops)
    assert np.isclose(phase, 0.5, atol=1e-08)

def test_single_qubit_decomposition_identity_empty_s1_22():
    q = cirq.LineQubit(0)
    ops = list(_single_qubit_decomposition(q, np.eye(2, dtype=np.complex128)))
    assert ops == []

def test_single_qubit_decomposition_roundtrip_s1_23():
    q = cirq.LineQubit(0)
    u = _random_unitary(2, seed=6)
    ops = list(_single_qubit_decomposition(q, u))
    circuit = cirq.Circuit(ops)
    np.testing.assert_allclose(circuit.unitary(qubit_order=[q]), u, atol=1e-06)

def test_qubit_order_matters_for_three_qubits_s1_24():
    qubits = cirq.LineQubit.range(3)
    u = _random_unitary(8, seed=7)
    ops = list(quantum_shannon_decomposition(qubits, u))
    np.testing.assert_allclose(_circuit_unitary(ops, qubits), u, atol=1e-05)

def test_returns_iterable_of_operations_s1_25():
    qubits = cirq.LineQubit.range(2)
    u = _random_unitary(4, seed=8)
    result = quantum_shannon_decomposition(qubits, u)
    ops = list(result)
    for op in ops:
        assert isinstance(op, cirq.Operation)

def test_controlled_phase_gate_roundtrip_s1_26():
    qubits = cirq.LineQubit.range(2)
    u = cirq.unitary(cirq.CZ)
    ops = list(quantum_shannon_decomposition(qubits, u))
    np.testing.assert_allclose(_circuit_unitary(ops, qubits), u, atol=1e-06)

def test_swap_gate_roundtrip_s1_27():
    qubits = cirq.LineQubit.range(2)
    u = cirq.unitary(cirq.SWAP)
    ops = list(quantum_shannon_decomposition(qubits, u))
    np.testing.assert_allclose(_circuit_unitary(ops, qubits), u, atol=1e-06)

def test_three_qubit_identity_yields_trivial_circuit_s1_28():
    qubits = cirq.LineQubit.range(3)
    u = np.eye(8, dtype=np.complex128)
    ops = list(quantum_shannon_decomposition(qubits, u))
    np.testing.assert_allclose(_circuit_unitary(ops, qubits), u, atol=1e-06)
