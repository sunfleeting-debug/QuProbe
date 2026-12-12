# === Segment 0 ===
import numpy as np
import pytest
import cirq
from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import quantum_shannon_decomposition

def _assert_decomposition_matches(qubits, u, atol=1e-06):
    ops = list(quantum_shannon_decomposition(qubits, u, atol=atol))
    for op in ops:
        assert isinstance(op, cirq.Operation)
    circuit = cirq.Circuit(ops)
    assert set(circuit.all_qubits()).issubset(set(qubits))
    actual = circuit.unitary(qubit_order=qubits)
    np.testing.assert_allclose(actual, u, atol=atol)

def test_single_qubit_decomposition_s0_1():
    q = cirq.LineQubit.range(1)
    u = cirq.unitary(cirq.H)
    _assert_decomposition_matches(q, u)

def test_single_qubit_random_unitary_s0_2():
    rng = np.random.RandomState(1234)
    q = cirq.LineQubit.range(1)
    u = cirq.testing.random_unitary(2, random_state=rng)
    _assert_decomposition_matches(q, u)

def test_two_qubit_decomposition_s0_3():
    rng = np.random.RandomState(42)
    q = cirq.LineQubit.range(2)
    u = cirq.testing.random_unitary(4, random_state=rng)
    _assert_decomposition_matches(q, u)

def test_two_qubit_known_gate_s0_4():
    q = cirq.LineQubit.range(2)
    u = cirq.unitary(cirq.CNOT)
    _assert_decomposition_matches(q, u)

def test_three_qubit_decomposition_s0_5():
    rng = np.random.RandomState(7)
    q = cirq.LineQubit.range(3)
    u = cirq.testing.random_unitary(8, random_state=rng)
    _assert_decomposition_matches(q, u, atol=1e-05)

def test_four_qubit_decomposition_s0_6():
    rng = np.random.RandomState(99)
    q = cirq.LineQubit.range(4)
    u = cirq.testing.random_unitary(16, random_state=rng)
    _assert_decomposition_matches(q, u, atol=0.0001)

def test_identity_decomposition_s0_7():
    q = cirq.LineQubit.range(2)
    u = np.eye(4, dtype=complex)
    _assert_decomposition_matches(q, u)

def test_global_phase_preserved_s0_8():
    q = cirq.LineQubit.range(2)
    base = cirq.unitary(cirq.CNOT)
    phase = np.exp(1j * 0.7)
    u = phase * base
    _assert_decomposition_matches(q, u)

def test_non_unitary_raises_s0_9():
    q = cirq.LineQubit.range(2)
    u = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 2]], dtype=complex)
    with pytest.raises(ValueError):
        list(quantum_shannon_decomposition(q, u))

def test_non_power_of_two_shape_raises_s0_10():
    q = cirq.LineQubit.range(2)
    u = np.eye(3, dtype=complex)
    with pytest.raises(ValueError):
        list(quantum_shannon_decomposition(q, u))

def test_returns_iterable_of_operations_s0_11():
    q = cirq.LineQubit.range(2)
    u = cirq.unitary(cirq.SWAP)
    result = quantum_shannon_decomposition(q, u)
    ops = list(result)
    assert len(ops) > 0
    for op in ops:
        assert isinstance(op, cirq.Operation)

# === Segment 1 ===
import numpy as np
import pytest
import cirq
from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import _recursive_decomposition

def _random_unitary(n: int, seed: int=0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    m = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    q, r = np.linalg.qr(m)
    d = np.diagonal(r)
    ph = d / np.abs(d)
    return q * ph

def test_recursive_decomposition_4x4_yields_matrix_gate_s1_1():
    qubits = cirq.LineQubit.range(2)
    u = _random_unitary(4, seed=1)
    ops = list(_recursive_decomposition(qubits, u))
    assert len(ops) == 1
    assert isinstance(ops[0].gate, cirq.MatrixGate)
    np.testing.assert_allclose(cirq.unitary(ops[0].gate), u, atol=1e-08)
    assert ops[0].qubits == tuple(qubits)

def test_recursive_decomposition_8x8_reconstructs_unitary_s1_2():
    qubits = cirq.LineQubit.range(3)
    u = _random_unitary(8, seed=2)
    ops = list(_recursive_decomposition(qubits, u))
    assert len(ops) > 0
    circuit = cirq.Circuit(ops)
    np.testing.assert_allclose(cirq.unitary(circuit), u, atol=1e-06)

def test_recursive_decomposition_16x16_reconstructs_unitary_s1_3():
    qubits = cirq.LineQubit.range(4)
    u = _random_unitary(16, seed=3)
    ops = list(_recursive_decomposition(qubits, u))
    assert len(ops) > 0
    circuit = cirq.Circuit(ops)
    np.testing.assert_allclose(cirq.unitary(circuit), u, atol=1e-05)

def test_recursive_decomposition_identity_8x8_s1_4():
    qubits = cirq.LineQubit.range(3)
    u = np.eye(8, dtype=complex)
    ops = list(_recursive_decomposition(qubits, u))
    circuit = cirq.Circuit(ops)
    np.testing.assert_allclose(cirq.unitary(circuit), u, atol=1e-06)

def test_recursive_decomposition_invalid_shape_raises_s1_5():
    qubits = cirq.LineQubit.range(2)
    u = np.eye(3, dtype=complex)
    with pytest.raises(ValueError, match='2\\^n'):
        list(_recursive_decomposition(qubits, u))

def test_recursive_decomposition_too_small_raises_s1_6():
    qubits = cirq.LineQubit.range(1)
    u = np.eye(2, dtype=complex)
    with pytest.raises(ValueError, match='at least 4'):
        list(_recursive_decomposition(qubits, u))

def test_recursive_decomposition_1x1_raises_s1_7():
    qubits = []
    u = np.eye(1, dtype=complex)
    with pytest.raises(ValueError, match='at least 4'):
        list(_recursive_decomposition(qubits, u))

def test_recursive_decomposition_ops_use_given_qubits_s1_8():
    qubits = cirq.LineQubit.range(3)
    u = _random_unitary(8, seed=4)
    ops = list(_recursive_decomposition(qubits, u))
    for op in ops:
        for q in op.qubits:
            assert q in qubits

# === Segment 2 ===
import numpy as np
import cirq
from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import _single_qubit_decomposition

def test_single_qubit_decomposition_pure_rz_s2_1():
    qubit = cirq.LineQubit(0)
    theta = 0.7
    u = np.diag([np.exp(-1j * theta / 2), np.exp(1j * theta / 2)])
    ops = list(_single_qubit_decomposition(qubit, u))
    circuit = cirq.Circuit(ops)
    actual = circuit.unitary(qubit_order=[qubit])
    cirq.testing.assert_allclose_up_to_global_phase(actual, u, atol=1e-08)
    has_y_rotation = any((isinstance(op.gate, cirq.YPowGate) for op in ops if op.gate is not None))
    assert not has_y_rotation, 'Should not have Y rotation for pure Rz'

# === Segment 3 ===
import numpy as np
import pytest
import cirq
from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import _single_qubit_decomposition

def test_single_qubit_decomposition_global_phase_s3_1():
    """Test that a pure global phase matrix reaches the global phase branch.

    For u = e^{i*theta} * I, the ZYZ decomposition angles phi_0, phi_1, phi_2
    are all zero (mod 2*pi), so the first three elif branches are skipped.
    The global_phase is then theta, which is non-zero, so the final elif
    branch (line 264) is executed and a global phase operation is yielded.
    """
    qubit = cirq.LineQubit(0)
    theta = np.pi / 4
    u = np.exp(1j * theta) * np.eye(2)
    ops_list = list(_single_qubit_decomposition(qubit, u))
    assert len(ops_list) == 1
    assert isinstance(ops_list[0].gate, cirq.GlobalPhaseGate)
    np.testing.assert_allclose(ops_list[0].gate.coefficient, np.exp(1j * theta), atol=1e-08)

def test_single_qubit_decomposition_global_phase_negative_s3_2():
    """Test the global phase branch with a negative phase angle."""
    qubit = cirq.LineQubit(0)
    theta = -np.pi / 3
    u = np.exp(1j * theta) * np.eye(2)
    ops_list = list(_single_qubit_decomposition(qubit, u))
    assert len(ops_list) == 1
    assert isinstance(ops_list[0].gate, cirq.GlobalPhaseGate)
    np.testing.assert_allclose(ops_list[0].gate.coefficient, np.exp(1j * theta), atol=1e-08)

# === Segment 4 ===
import numpy as np
import cirq
from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import _single_qubit_decomposition

def test_single_qubit_decomposition_zero_top_left_pauli_x_s4_1():
    """Reach line 247: u[0,0] == 0 triggers the alternate global_phase branch.

    The Pauli-X matrix has u[0,0] = 0, so np.abs(u[0,0]) < 1e-9 is True and
    the code path at line 247 is executed.
    """
    q = cirq.LineQubit(0)
    u = np.array([[0, 1], [1, 0]], dtype=complex)
    assert np.abs(u[0, 0]) < 1e-09
    ops = list(_single_qubit_decomposition(q, u))
    assert len(ops) > 0
    circuit = cirq.Circuit(ops)
    actual = circuit.unitary(qubit_order=[q])
    overlap = np.trace(actual.conj().T @ u) / 2
    assert np.isclose(np.abs(overlap), 1.0, atol=1e-06)

def test_single_qubit_decomposition_zero_top_left_general_s4_2():
    """Reach line 247 with a non-Pauli unitary whose u[0,0] is zero."""
    q = cirq.LineQubit(0)
    u = np.array([[0, 1j], [1, 0]], dtype=complex)
    assert np.abs(u[0, 0]) < 1e-09
    ops = list(_single_qubit_decomposition(q, u))
    assert len(ops) > 0
    circuit = cirq.Circuit(ops)
    actual = circuit.unitary(qubit_order=[q])
    overlap = np.trace(actual.conj().T @ u) / 2
    assert np.isclose(np.abs(overlap), 1.0, atol=1e-06)

# === Segment 5 ===
import numpy as np
import cirq
from cirq.transformers.analytical_decompositions.quantum_shannon_decomposition import _single_qubit_decomposition

def test_single_qubit_decomposition_identity_returns_empty_s5_1():
    """Test that the identity matrix causes _single_qubit_decomposition to return early.

    The identity matrix has all zero decomposition angles (phi_0 = phi_1 = phi_2 = 0)
    and zero global phase, so the function should hit the final `else: return` branch
    (line 269) and yield no operations.
    """
    qubit = cirq.LineQubit(0)
    u = np.eye(2, dtype=np.complex128)
    result = list(_single_qubit_decomposition(qubit, u))
    assert result == []

def test_single_qubit_decomposition_identity_is_generator_s5_2():
    """Verify that _single_qubit_decomposition is a generator and returns nothing for identity."""
    qubit = cirq.LineQubit(0)
    u = np.eye(2, dtype=np.complex128)
    gen = _single_qubit_decomposition(qubit, u)
    assert hasattr(gen, '__iter__')
    assert hasattr(gen, '__next__')
    assert list(gen) == []

# === Segment 6 ===
import importlib
import typing
from unittest import mock
import numpy as np
import cirq
from cirq.transformers.analytical_decompositions import quantum_shannon_decomposition as qsd_module

def test_type_checking_branch_executes_import_cirq_s6_1():
    """Force the `if TYPE_CHECKING:` branch to execute, running `import cirq` on line 41.

    At runtime `typing.TYPE_CHECKING` is `False`, so the `import cirq` statement
    inside the `if TYPE_CHECKING:` block is never executed.  By patching
    `typing.TYPE_CHECKING` to `True` and reloading the target module, the
    module-level code re-runs with the branch taken, thereby executing line 41.
    """
    module = qsd_module
    if not hasattr(module, 'quantum_shannon_decomposition'):
        module = importlib.import_module('cirq.transformers.analytical_decompositions.quantum_shannon_decomposition')
    q = cirq.LineQubit.range(1)
    u = cirq.unitary(cirq.H)
    ops_before = list(module.quantum_shannon_decomposition(q, u))
    assert len(ops_before) > 0
    with mock.patch.object(typing, 'TYPE_CHECKING', True):
        importlib.reload(module)
    ops_after = list(module.quantum_shannon_decomposition(q, u))
    assert len(ops_after) > 0
    circuit = cirq.Circuit(ops_after)
    actual = circuit.unitary(qubit_order=q)
    np.testing.assert_allclose(actual, u, atol=1e-06)
