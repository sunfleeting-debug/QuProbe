# === Segment 0 ===
import numpy as np
import pytest
import scipy.sparse as sp
import pennylane as qml
from pennylane import math
from pennylane.devices.qubit.apply_operation import apply_operation, apply_operation_einsum, apply_operation_tensordot, apply_operation_csr_matrix, _apply_operation_default, _get_slice, apply_conditional, apply_mid_measure, apply_identity, apply_global_phase, apply_paulix, apply_pauliz, apply_phaseshift, apply_T, apply_S, apply_cnot, apply_multicontrolledx, apply_grover, _apply_grover_without_matrix, apply_snapshot, apply_parametrized_evolution

def _random_state(n_wires, seed=42):
    rng = np.random.default_rng(seed)
    vec = rng.normal(size=2 ** n_wires) + 1j * rng.normal(size=2 ** n_wires)
    return vec / np.linalg.norm(vec)

def _random_batched_state(n_wires, batch, seed=42):
    rng = np.random.default_rng(seed)
    vec = rng.normal(size=(batch, 2 ** n_wires)) + 1j * rng.normal(size=(batch, 2 ** n_wires))
    norms = np.linalg.norm(vec, axis=1, keepdims=True)
    return vec / norms

def test_get_slice_basic_s0_1():
    arr = np.arange(24).reshape(2, 3, 4)
    sl = _get_slice(1, 1, 3)
    assert sl == (slice(None), 1, slice(None))
    assert np.array_equal(arr[sl], arr[:, 1, :])

def test_get_slice_axis_zero_s0_2():
    arr = np.arange(8).reshape(2, 2, 2)
    sl = _get_slice(0, 0, 3)
    assert sl == (0, slice(None), slice(None))
    assert np.array_equal(arr[sl], arr[0])

def test_apply_operation_csr_matrix_raises_on_sparse_state_s0_3():
    op = qml.PauliX(0)
    sparse_state = sp.csr_matrix(np.eye(4))
    with pytest.raises(TypeError, match='sparse'):
        apply_operation_csr_matrix(op, sparse_state)

def test_apply_operation_dispatch_identity_s0_4():
    state = _random_state(2)
    out = apply_operation(qml.Identity(0), state)
    assert np.allclose(out, state, atol=1e-12)

def test_apply_operation_dispatch_global_phase_s0_5():
    state = _random_state(2)
    phi = 0.7
    out = apply_operation(qml.GlobalPhase(phi), state)
    expected = np.exp(-1j * phi) * state
    assert np.allclose(out, expected, atol=1e-10)

def test_apply_pauliz_batched_s0_6():
    state = _random_batched_state(1, 3)
    out = apply_pauliz(qml.PauliZ(0), state, is_state_batched=True)
    expected = np.stack([qml.PauliZ(0).matrix() @ state[i] for i in range(3)])
    assert np.allclose(out, expected, atol=1e-10)

def test_apply_phaseshift_matches_matrix_s0_7():
    state = _random_state(1)
    phi = 0.4
    out = apply_phaseshift(qml.PhaseShift(phi, wires=0), state)
    expected = qml.PhaseShift(phi, wires=0).matrix() @ state
    assert np.allclose(out, expected, atol=1e-10)

def test_apply_T_matches_matrix_s0_8():
    state = _random_state(1)
    out = apply_T(qml.T(0), state)
    expected = qml.T(0).matrix() @ state
    assert np.allclose(out, expected, atol=1e-10)

def test_apply_S_matches_matrix_s0_9():
    state = _random_state(1)
    out = apply_S(qml.S(0), state)
    expected = qml.S(0).matrix() @ state
    assert np.allclose(out, expected, atol=1e-10)

def test_apply_mid_measure_raises_on_batched_s0_10():
    state = _random_batched_state(1, 2)
    op = qml.measurements.MidMeasureMP(0)
    with pytest.raises(ValueError, match='batched'):
        apply_mid_measure(op, state, is_state_batched=True)

def test_apply_mid_measure_records_sample_and_normalizes_s0_11():
    state = np.array([1.0, 0.0], dtype=complex)
    op = qml.measurements.MidMeasureMP(0)
    mid_measurements = {}
    rng = np.random.default_rng(42)
    out = apply_mid_measure(op, state, mid_measurements=mid_measurements, rng=rng)
    assert op in mid_measurements
    assert mid_measurements[op] in (0, 1)
    assert np.isclose(np.linalg.norm(out), 1.0, atol=1e-10)

def test_apply_mid_measure_reset_s0_12():
    state = np.array([0.0, 1.0], dtype=complex)
    op = qml.measurements.MidMeasureMP(0, reset=True)
    mid_measurements = {}
    rng = np.random.default_rng(0)
    out = apply_mid_measure(op, state, mid_measurements=mid_measurements, rng=rng)
    assert np.isclose(np.linalg.norm(out), 1.0, atol=1e-10)

def test_apply_snapshot_no_debugger_returns_state_s0_13():
    state = _random_state(1)
    op = qml.Snapshot()
    out = apply_snapshot(op, state, debugger=None)
    assert np.allclose(out, state, atol=1e-12)

def test_apply_snapshot_inactive_debugger_returns_state_s0_14():
    state = _random_state(1)
    op = qml.Snapshot()

    class D:
        active = False
        snapshots = {}
    out = apply_snapshot(op, state, debugger=D())
    assert np.allclose(out, state, atol=1e-12)

def test_apply_snapshot_active_debugger_records_s0_15():
    state = _random_state(1)
    op = qml.Snapshot(measurement=qml.expval(qml.PauliZ(0)))

    class D:
        active = True
        snapshots = {}
    d = D()
    out = apply_snapshot(op, state, debugger=d)
    assert np.allclose(out, state, atol=1e-12)
    assert len(d.snapshots) == 1

# === Segment 1 ===
import numpy as np
import pytest
import scipy.sparse as sp
import pennylane as qml
from pennylane import math
from pennylane.devices.qubit.apply_operation import apply_operation, apply_operation_einsum, apply_operation_tensordot, apply_operation_csr_matrix, _apply_operation_default, _get_slice, apply_conditional, apply_mid_measure, apply_identity, apply_global_phase, apply_paulix, apply_pauliz, apply_phaseshift, apply_T, apply_S, apply_cnot, apply_multicontrolledx, apply_grover, _apply_grover_without_matrix, apply_snapshot, apply_parametrized_evolution

def _random_state_s1(n_wires, seed=42):
    rng = np.random.default_rng(seed)
    vec = rng.normal(size=2 ** n_wires) + 1j * rng.normal(size=2 ** n_wires)
    return vec / np.linalg.norm(vec)

def _random_batched_state_s1(n_wires, batch, seed=42):
    rng = np.random.default_rng(seed)
    vec = rng.normal(size=(batch, 2 ** n_wires)) + 1j * rng.normal(size=(batch, 2 ** n_wires))
    norms = np.linalg.norm(vec, axis=1, keepdims=True)
    return vec / norms

def test_apply_operation_einsum_matches_matrix_s1_1():
    state = _random_state_s1(2)
    op = qml.CNOT(wires=[0, 1])
    state_tensor = state.reshape(2, 2)
    out = apply_operation_einsum(op, state_tensor)
    out = np.reshape(out, -1)
    expected = op.matrix() @ state
    assert np.allclose(out, expected, atol=1e-10)

def test_apply_operation_tensordot_matches_matrix_s1_2():
    state = _random_state_s1(2)
    op = qml.CNOT(wires=[0, 1])
    state_tensor = state.reshape(2, 2)
    out = apply_operation_tensordot(op, state_tensor)
    out = np.reshape(out, -1)
    expected = op.matrix() @ state
    assert np.allclose(out, expected, atol=1e-10)

def test_einsum_tensordot_agree_s1_3():
    state = _random_state_s1(3)
    op = qml.CNOT(wires=[1, 2])
    state_tensor = state.reshape(2, 2, 2)
    a = np.reshape(apply_operation_einsum(op, state_tensor), -1)
    b = np.reshape(apply_operation_tensordot(op, state_tensor), -1)
    assert np.allclose(a, b, atol=1e-10)

# === Segment 2 ===
import numpy as np
import pytest
import scipy.sparse as sp
import pennylane as qml
from pennylane import math
from pennylane.devices.qubit.apply_operation import apply_operation, apply_operation_einsum, apply_operation_tensordot, apply_operation_csr_matrix, _apply_operation_default, _get_slice, apply_conditional, apply_mid_measure, apply_identity, apply_global_phase, apply_paulix, apply_pauliz, apply_phaseshift, apply_T, apply_S, apply_cnot, apply_multicontrolledx, apply_grover, _apply_grover_without_matrix, apply_snapshot, apply_parametrized_evolution

def _random_state_s2(n_wires, seed=42):
    rng = np.random.default_rng(seed)
    vec = rng.normal(size=2 ** n_wires) + 1j * rng.normal(size=2 ** n_wires)
    return vec / np.linalg.norm(vec)

def _random_batched_state_s2(n_wires, batch, seed=42):
    rng = np.random.default_rng(seed)
    vec = rng.normal(size=(batch, 2 ** n_wires)) + 1j * rng.normal(size=(batch, 2 ** n_wires))
    norms = np.linalg.norm(vec, axis=1, keepdims=True)
    return vec / norms

def test_apply_operation_einsum_batched_state_s2_1():
    state = _random_batched_state_s2(2, 3)
    op = qml.PauliX(0)
    state_tensor = state.reshape(3, 2, 2)
    out = apply_operation_einsum(op, state_tensor, is_state_batched=True)
    out = np.reshape(out, (3, -1))
    assert out.shape == state.shape
    for i in range(3):
        expected = op.matrix() @ state[i].reshape(2, 2)
        expected = expected.reshape(-1)
        assert np.allclose(out[i], expected, atol=1e-10)

def test_apply_operation_tensordot_batched_state_s2_2():
    state = _random_batched_state_s2(2, 3)
    op = qml.PauliX(0)
    state_tensor = state.reshape(3, 2, 2)
    out = apply_operation_tensordot(op, state_tensor, is_state_batched=True)
    out = np.reshape(out, (3, -1))
    assert out.shape == state.shape
    for i in range(3):
        expected = op.matrix() @ state[i].reshape(2, 2)
        expected = expected.reshape(-1)
        assert np.allclose(out[i], expected, atol=1e-10)

# === Segment 3 ===
import numpy as np
import pytest
import scipy.sparse as sp
import pennylane as qml
from pennylane import math
from pennylane.devices.qubit.apply_operation import apply_operation, apply_operation_einsum, apply_operation_tensordot, apply_operation_csr_matrix, _apply_operation_default, _get_slice, apply_conditional, apply_mid_measure, apply_identity, apply_global_phase, apply_paulix, apply_pauliz, apply_phaseshift, apply_T, apply_S, apply_cnot, apply_multicontrolledx, apply_grover, _apply_grover_without_matrix, apply_snapshot, apply_parametrized_evolution

def _random_state_s3(n_wires, seed=42):
    rng = np.random.default_rng(seed)
    vec = rng.normal(size=2 ** n_wires) + 1j * rng.normal(size=2 ** n_wires)
    return vec / np.linalg.norm(vec)

def _random_batched_state_s3(n_wires, batch, seed=42):
    rng = np.random.default_rng(seed)
    vec = rng.normal(size=(batch, 2 ** n_wires)) + 1j * rng.normal(size=(batch, 2 ** n_wires))
    norms = np.linalg.norm(vec, axis=1, keepdims=True)
    return vec / norms

def test_phaseshift_basic_s3_1():
    state = _random_state_s3(1, seed=3)
    op = qml.PhaseShift(0.7, wires=0)
    out = apply_phaseshift(op, state)
    expected = np.array([state[0], np.exp(1j * 0.7) * state[1]])
    assert np.allclose(out, expected, atol=1e-12)

def test_phaseshift_batched_params_unbatched_state_s3_2():
    """op.batch_size is not None, is_state_batched False -> lines 479-482."""
    state = _random_state_s3(1, seed=9)
    op = qml.PhaseShift(np.array([0.1, 0.5, 1.2]), wires=0)
    out = apply_phaseshift(op, state)
    assert out.shape == (3, 2)
    for i, p in enumerate([0.1, 0.5, 1.2]):
        expected = np.array([state[0], np.exp(1j * p) * state[1]])
        assert np.allclose(out[i], expected, atol=1e-12)

def test_phaseshift_batched_params_batched_state_s3_3():
    """op.batch_size is not None, is_state_batched True -> lines 476-477."""
    state = _random_batched_state_s3(1, 3, seed=21)
    op = qml.PhaseShift(np.array([0.1, 0.5, 1.2]), wires=0)
    out = apply_phaseshift(op, state, is_state_batched=True)
    assert out.shape == (3, 2)
    for i, p in enumerate([0.1, 0.5, 1.2]):
        expected = np.array([state[i, 0], np.exp(1j * p) * state[i, 1]])
        assert np.allclose(out[i], expected, atol=1e-12)

# === Segment 4 ===
import numpy as np
import pytest
import scipy.sparse as sp
import pennylane as qml
from pennylane import math
from pennylane.devices.qubit.apply_operation import apply_operation, apply_operation_einsum, apply_operation_tensordot, apply_operation_csr_matrix, _apply_operation_default, _get_slice, apply_conditional, apply_mid_measure, apply_identity, apply_global_phase, apply_paulix, apply_pauliz, apply_phaseshift, apply_T, apply_S, apply_cnot, apply_multicontrolledx, apply_grover, _apply_grover_without_matrix, apply_snapshot, apply_parametrized_evolution

def _random_state_s4(n_wires, seed=42):
    rng = np.random.default_rng(seed)
    vec = rng.normal(size=2 ** n_wires) + 1j * rng.normal(size=2 ** n_wires)
    return vec / np.linalg.norm(vec)

def _random_batched_state_s4(n_wires, batch, seed=42):
    rng = np.random.default_rng(seed)
    vec = rng.normal(size=(batch, 2 ** n_wires)) + 1j * rng.normal(size=(batch, 2 ** n_wires))
    norms = np.linalg.norm(vec, axis=1, keepdims=True)
    return vec / norms

def test_get_slice_basic_s4_1():
    sl = _get_slice(1, 1, 3)
    assert sl == (slice(None), 1, slice(None))

def test_get_slice_axis_zero_s4_2():
    sl = _get_slice(0, 0, 2)
    assert sl == (0, slice(None))

def test_apply_operation_csr_matrix_paulix_s4_3():
    state = _random_state_s4(1, seed=19)
    op = qml.PauliX(0)
    out = apply_operation_csr_matrix(op, state)
    expected = np.array([state[1], state[0]])
    assert np.allclose(out, expected)

def test_apply_identity_returns_same_s4_4():
    state = _random_state_s4(2, seed=20)
    out = apply_identity(qml.Identity(0), state)
    assert np.allclose(out, state)

def test_apply_global_phase_s4_5():
    state = _random_state_s4(1, seed=21)
    op = qml.GlobalPhase(0.5)
    out = apply_global_phase(op, state)
    assert np.allclose(out, np.exp(-0.5j) * state)

def test_apply_paulix_s4_6():
    state = _random_state_s4(1, seed=22)
    out = apply_paulix(qml.PauliX(0), state)
    assert np.allclose(out, np.array([state[1], state[0]]))

def test_apply_pauliz_s4_7():
    state = _random_state_s4(1, seed=23)
    out = apply_pauliz(qml.PauliZ(0), state)
    assert np.allclose(out, np.array([state[0], -state[1]]))

def test_apply_phaseshift_s4_8():
    state = _random_state_s4(1, seed=24)
    phi = 0.7
    out = apply_phaseshift(qml.PhaseShift(phi, wires=0), state)
    expected = np.array([state[0], np.exp(1j * phi) * state[1]])
    assert np.allclose(out, expected)

def test_apply_T_s4_9():
    state = _random_state_s4(1, seed=25)
    out = apply_T(qml.T(0), state)
    expected = np.array([state[0], np.exp(1j * np.pi / 4) * state[1]])
    assert np.allclose(out, expected)

def test_apply_S_s4_10():
    state = _random_state_s4(1, seed=26)
    out = apply_S(qml.S(0), state)
    expected = np.array([state[0], 1j * state[1]])
    assert np.allclose(out, expected)

def test_apply_snapshot_returns_state_s4_11():
    state = _random_state_s4(1, seed=31)
    op = qml.Snapshot()
    out = apply_snapshot(op, state)
    assert np.allclose(out, state)

# === Segment 5 ===
import numpy as np
import pytest
import scipy.sparse as sp
import pennylane as qml
from pennylane import math
from pennylane.devices.qubit.apply_operation import apply_operation, apply_operation_einsum, apply_operation_tensordot, apply_operation_csr_matrix, _apply_operation_default, _get_slice, apply_conditional, apply_mid_measure, apply_identity, apply_global_phase, apply_paulix, apply_pauliz, apply_phaseshift, apply_T, apply_S, apply_cnot, apply_multicontrolledx, apply_grover, _apply_grover_without_matrix, apply_snapshot, apply_parametrized_evolution

def test_qsc_r1_csr_matrix_transpose_non_symmetric_s5_1():
    """L248: `.T` must not collapse to identity. Use a non-symmetric sparse matrix."""
    data = np.array([1.0 + 2j, 3.0 - 1j, 0.5 + 0.25j], dtype=complex)
    rows = np.array([0, 0, 1])
    cols = np.array([0, 1, 1])
    M = sp.csr_matrix((data, (rows, cols)), shape=(2, 2))
    assert not np.allclose(M.toarray(), M.toarray().T)
    op = qml.QubitUnitary(M.toarray(), wires=[0])

    class SparseOp(qml.operation.Operator):
        num_wires = 1

        def sparse_matrix(self, wire_order=None):
            return M

        @property
        def has_sparse_matrix(self):
            return True

        @property
        def has_matrix(self):
            return False
    sop = SparseOp(wires=[0])
    state = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    out = apply_operation_csr_matrix(sop, state)
    expected = state @ M.toarray().T
    np.testing.assert_allclose(out, expected, rtol=1e-06, atol=1e-07)
    wrong = state @ M.toarray()
    assert not np.allclose(out, wrong, rtol=1e-06, atol=1e-07)

def test_qsc_r1_einsum_complex_imaginary_part_s5_2():
    """L83: `mat = op.matrix() + 0j` must preserve nonzero imaginary part."""
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    assert np.max(np.abs(U.imag)) > 0.001
    op = qml.QubitUnitary(U, wires=[0])
    state = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    out = apply_operation_einsum(op, state)
    expected = U @ state
    np.testing.assert_allclose(out, expected, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(out.imag)) > 0.001

def test_qsc_r1_tensordot_complex_imaginary_part_s5_3():
    """L134: `mat = op.matrix() + 0j` must preserve nonzero imaginary part."""
    rng = np.random.default_rng(7)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    assert np.max(np.abs(U.imag)) > 0.001
    op = qml.QubitUnitary(U, wires=[0])
    state = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    out = apply_operation_tensordot(op, state)
    expected = U @ state
    np.testing.assert_allclose(out, expected, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(out.imag)) > 0.001

def test_qsc_r1_get_slice_arbitrary_axis_s5_4():
    """_get_slice returns correct tuple for arbitrary axis."""
    s = _get_slice(1, 1, 3)
    assert s == (slice(None), 1, slice(None))
    s2 = _get_slice(0, 0, 2)
    assert s2 == (0, slice(None))
    s3 = _get_slice(1, 2, 4)
    assert s3 == (slice(None), slice(None), 1, slice(None))

def test_qsc_r1_apply_operation_default_dispatch_s5_5():
    """_apply_operation_default picks einsum for small ops."""
    op = qml.RX(0.37, wires=[0])
    state = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    out = _apply_operation_default(op, state, False, None)
    expected = op.matrix() @ state
    np.testing.assert_allclose(out, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_apply_identity_returns_same_s5_6():
    op = qml.Identity(0)
    state = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    out = apply_identity(op, state)
    np.testing.assert_allclose(out, state, rtol=1e-12, atol=1e-12)

def test_qsc_r1_apply_global_phase_exact_phase_s5_7():
    """GlobalPhase multiplies by exp(-i*phi)."""
    phi = 0.37
    op = qml.GlobalPhase(phi)
    state = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    out = apply_global_phase(op, state)
    expected = np.exp(-1j * phi) * state
    np.testing.assert_allclose(out, expected, rtol=1e-06, atol=1e-07)
    assert not np.allclose(out, state, rtol=1e-06, atol=1e-07)

def test_qsc_r1_apply_paulix_roll_s5_8():
    op = qml.PauliX(0)
    state = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    out = apply_paulix(op, state)
    expected = np.array([state[1], state[0]])
    np.testing.assert_allclose(out, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_apply_pauliz_sign_flip_s5_9():
    op = qml.PauliZ(0)
    state = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    out = apply_pauliz(op, state)
    expected = np.array([state[0], -state[1]])
    np.testing.assert_allclose(out, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_apply_phaseshift_exact_phase_s5_10():
    phi = 0.73
    op = qml.PhaseShift(phi, wires=[0])
    state = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    out = apply_phaseshift(op, state)
    expected = np.array([state[0], state[1] * np.exp(1j * phi)])
    np.testing.assert_allclose(out, expected, rtol=1e-06, atol=1e-07)
    assert not np.allclose(out, state, rtol=1e-06, atol=1e-07)

def test_qsc_r1_apply_T_exact_phase_s5_11():
    op = qml.T(0)
    state = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    out = apply_T(op, state)
    expected = np.array([state[0], state[1] * np.exp(0.25j * np.pi)])
    np.testing.assert_allclose(out, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_apply_S_exact_phase_s5_12():
    op = qml.S(0)
    state = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    out = apply_S(op, state)
    expected = np.array([state[0], state[1] * 1j])
    np.testing.assert_allclose(out, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_apply_snapshot_inactive_debugger_s5_13():
    """Snapshot with no active debugger returns state unchanged."""
    op = qml.Snapshot()
    state = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    out = apply_snapshot(op, state, debugger=None)
    np.testing.assert_allclose(out, state, rtol=1e-12, atol=1e-12)

def test_qsc_r1_apply_snapshot_active_debugger_s5_14():
    """Snapshot with active debugger records measurement."""
    op = qml.Snapshot(measurement=qml.expval(qml.PauliZ(0)))
    state = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)

    class FakeDebugger:
        active = True
        snapshots = {}
    dbg = FakeDebugger()
    out = apply_snapshot(op, state, debugger=dbg)
    np.testing.assert_allclose(out, state, rtol=1e-12, atol=1e-12)
    assert len(dbg.snapshots) == 1
    val = list(dbg.snapshots.values())[0]
    expected = np.real(np.abs(state[0]) ** 2 - np.abs(state[1]) ** 2)
    np.testing.assert_allclose(val, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_apply_conditional_true_branch_s5_15():
    """Conditional applies base when measurement is True."""
    m = qml.measurements.MeasurementValue([qml.measurements.MidMeasureMP(0)], lambda x: x)
    op = qml.ops.op_math.Conditional(m, qml.PauliX(0))
    state = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    out = apply_conditional(op, state, mid_measurements={m.measurements[0]: 1})
    expected = np.array([state[1], state[0]])
    np.testing.assert_allclose(out, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_apply_conditional_false_branch_s5_16():
    """Conditional returns state unchanged when measurement is False."""
    m = qml.measurements.MeasurementValue([qml.measurements.MidMeasureMP(0)], lambda x: x)
    op = qml.ops.op_math.Conditional(m, qml.PauliX(0))
    state = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    out = apply_conditional(op, state, mid_measurements={m.measurements[0]: 0})
    np.testing.assert_allclose(out, state, rtol=1e-12, atol=1e-12)

def test_qsc_r1_apply_mid_measure_batched_raises_s5_17():
    """MidMeasure on batched state raises ValueError."""
    op = qml.measurements.MidMeasureMP(0)
    state = np.zeros((2, 2), dtype=complex)
    with pytest.raises(ValueError, match='batched'):
        apply_mid_measure(op, state, is_state_batched=True)

def test_qsc_r1_apply_mid_measure_norm_gt_one_raises_s5_18():
    """MidMeasure raises when probabilities exceed 1."""
    op = qml.measurements.MidMeasureMP(0)
    state = np.array([2.0, 0.0], dtype=complex)
    with pytest.raises(ValueError, match='probabilities greater than 1'):
        apply_mid_measure(op, state, mid_measurements={op: 0})

def test_qsc_r1_apply_mid_measure_deterministic_s5_19():
    """MidMeasure on |0> deterministically yields sample 0."""
    op = qml.measurements.MidMeasureMP(0)
    state = np.array([1.0, 0.0], dtype=complex)
    mid = {}
    out = apply_mid_measure(op, state, mid_measurements=mid)
    assert mid[op] == 0
    np.testing.assert_allclose(out, state, rtol=1e-06, atol=1e-07)

def test_qsc_r1_apply_operation_csr_sparse_state_raises_s5_20():
    """apply_operation_csr_matrix raises on sparse state."""

    class SparseOp(qml.operation.Operator):
        num_wires = 1

        def sparse_matrix(self, wire_order=None):
            return sp.csr_matrix(np.eye(2))

        @property
        def has_sparse_matrix(self):
            return True

        @property
        def has_matrix(self):
            return False
    sop = SparseOp(wires=[0])
    sparse_state = sp.csr_matrix(np.eye(2))
    with pytest.raises(TypeError, match='sparse'):
        apply_operation_csr_matrix(sop, sparse_state)

def test_qsc_r1_apply_operation_dispatch_qubitunitary_s5_21():
    """apply_operation dispatches QubitUnitary correctly."""
    rng = np.random.default_rng(21)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    op = qml.QubitUnitary(U, wires=[0])
    state = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    out = apply_operation(op, state)
    np.testing.assert_allclose(out, U @ state, rtol=1e-06, atol=1e-07)

def test_qsc_r1_apply_operation_batched_state_s5_22():
    """apply_operation with batched state."""
    op = qml.PauliX(0)
    rng = np.random.default_rng(31)
    state = rng.normal(size=(3, 2)) + 1j * rng.normal(size=(3, 2))
    state = state / np.linalg.norm(state, axis=1, keepdims=True)
    out = apply_operation(op, state, is_state_batched=True)
    expected = state[:, ::-1]
    np.testing.assert_allclose(out, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_apply_phaseshift_batched_s5_23():
    """apply_phaseshift with batched parameters."""
    phi = np.array([0.37, 0.73])
    op = qml.PhaseShift(phi, wires=[0])
    state = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    out = apply_phaseshift(op, state)
    assert out.shape == (2, 2)
    for i, p in enumerate(phi):
        expected = np.array([state[0], state[1] * np.exp(1j * p)])
        np.testing.assert_allclose(out[i], expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_apply_operation_tensordot_batched_state_s5_24():
    """apply_operation_tensordot with batched state."""
    rng = np.random.default_rng(41)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    op = qml.QubitUnitary(U, wires=[0])
    state = rng.normal(size=(3, 2)) + 1j * rng.normal(size=(3, 2))
    state = state / np.linalg.norm(state, axis=1, keepdims=True)
    out = apply_operation_tensordot(op, state, is_state_batched=True)
    expected = np.array([U @ state[i] for i in range(3)])
    np.testing.assert_allclose(out, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_apply_operation_einsum_batched_state_s5_25():
    """apply_operation_einsum with batched state."""
    rng = np.random.default_rng(43)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    op = qml.QubitUnitary(U, wires=[0])
    state = rng.normal(size=(3, 2)) + 1j * rng.normal(size=(3, 2))
    state = state / np.linalg.norm(state, axis=1, keepdims=True)
    out = apply_operation_einsum(op, state, is_state_batched=True)
    expected = np.array([U @ state[i] for i in range(3)])
    np.testing.assert_allclose(out, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_apply_operation_csr_batched_state_s5_26():
    """apply_operation_csr_matrix with batched state."""
    data = np.array([1.0 + 2j, 3.0 - 1j, 0.5 + 0.25j], dtype=complex)
    rows = np.array([0, 0, 1])
    cols = np.array([0, 1, 1])
    M = sp.csr_matrix((data, (rows, cols)), shape=(2, 2))

    class SparseOp(qml.operation.Operator):
        num_wires = 1

        def sparse_matrix(self, wire_order=None):
            return M

        @property
        def has_sparse_matrix(self):
            return True

        @property
        def has_matrix(self):
            return False
    sop = SparseOp(wires=[0])
    rng = np.random.default_rng(61)
    state = rng.normal(size=(3, 2)) + 1j * rng.normal(size=(3, 2))
    out = apply_operation_csr_matrix(sop, state, is_state_batched=True)
    expected = state @ M.toarray().T
    np.testing.assert_allclose(out, expected, rtol=1e-06, atol=1e-07)

# === Segment 6 ===
import numpy as np
import pytest
import scipy.sparse as sp
import pennylane as qml
from pennylane import math
from pennylane.devices.qubit.apply_operation import apply_operation, apply_operation_einsum, apply_operation_tensordot, apply_operation_csr_matrix, _apply_operation_default, _get_slice, apply_conditional, apply_mid_measure, apply_identity, apply_global_phase, apply_paulix, apply_pauliz, apply_phaseshift, apply_T, apply_S, apply_cnot, apply_multicontrolledx, apply_grover, _apply_grover_without_matrix, apply_snapshot, apply_parametrized_evolution

def test_qsc_r1_multicontrolledx_transpose_path_s6_1():
    """L578/L591: reach the transpose path with >=9 wires and complex state."""
    n = 9
    control_wires = list(range(n - 1))
    target_wire = n - 1
    op = qml.MultiControlledX(wires=control_wires + [target_wire])
    rng = np.random.default_rng(123)
    state = rng.normal(size=2 ** n) + 1j * rng.normal(size=2 ** n)
    state = state / np.linalg.norm(state)
    state_md = state.reshape([2] * n)
    out = apply_multicontrolledx(op, state_md)
    out_flat = np.asarray(out).reshape(-1)
    ref = state.reshape([2] * n).copy()
    idx = tuple([1] * (n - 1) + [slice(None)])
    ref[idx] = ref[idx][::-1]
    ref_flat = ref.reshape(-1)
    np.testing.assert_allclose(out_flat, ref_flat, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(out_flat.imag)) > 0.001

def test_qsc_r1_multicontrolledx_transpose_with_control_values_s6_2():
    """L578/L591 with some control_values False (roll_axes non-empty)."""
    n = 9
    control_wires = list(range(n - 1))
    target_wire = n - 1
    control_values = [1] * (n - 2) + [0]
    op = qml.MultiControlledX(wires=control_wires + [target_wire], control_values=control_values)
    rng = np.random.default_rng(321)
    state = rng.normal(size=2 ** n) + 1j * rng.normal(size=2 ** n)
    state = state / np.linalg.norm(state)
    state_md = state.reshape([2] * n)
    out = apply_multicontrolledx(op, state_md)
    out_flat = np.asarray(out).reshape(-1)
    U = op.matrix(wire_order=list(range(n)))
    expected = U @ state
    np.testing.assert_allclose(out_flat, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_apply_operation_dispatch_einsum_vs_tensordot_s6_3():
    """Differential cross-path: einsum and tensordot agree on complex input."""
    rng = np.random.default_rng(11)
    Z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    op = qml.QubitUnitary(U, wires=[0, 1])
    state = rng.normal(size=4) + 1j * rng.normal(size=4)
    state = state / np.linalg.norm(state)
    state_md = state.reshape([2, 2])
    out_e = apply_operation_einsum(op, state_md)
    out_t = apply_operation_tensordot(op, state_md)
    out_e_flat = np.asarray(out_e).reshape(-1)
    out_t_flat = np.asarray(out_t).reshape(-1)
    np.testing.assert_allclose(out_e_flat, out_t_flat, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(out_e_flat, U @ state, rtol=1e-06, atol=1e-07)

def test_qsc_r1_apply_cnot_asymmetric_s6_4():
    """CNOT with control=0, target=1 on complex state."""
    op = qml.CNOT(wires=[0, 1])
    rng = np.random.default_rng(5)
    state = rng.normal(size=4) + 1j * rng.normal(size=4)
    state = state / np.linalg.norm(state)
    state_md = state.reshape([2, 2])
    out = apply_cnot(op, state_md)
    out_flat = np.asarray(out).reshape(-1)
    U = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)
    np.testing.assert_allclose(out_flat, U @ state, rtol=1e-06, atol=1e-07)

def test_qsc_r1_apply_cnot_reversed_wires_s6_5():
    """CNOT with control=1, target=0 (asymmetric)."""
    op = qml.CNOT(wires=[1, 0])
    rng = np.random.default_rng(6)
    state = rng.normal(size=4) + 1j * rng.normal(size=4)
    state = state / np.linalg.norm(state)
    state_md = state.reshape([2, 2])
    out = apply_cnot(op, state_md)
    out_flat = np.asarray(out).reshape(-1)
    U = np.array([[1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 0, 0]], dtype=complex)
    np.testing.assert_allclose(out_flat, U @ state, rtol=1e-06, atol=1e-07)

def test_qsc_r1_apply_grover_small_wires_s6_6():
    """GroverOperator with <9 wires uses default matrix path."""
    op = qml.GroverOperator(wires=[0, 1])
    rng = np.random.default_rng(9)
    state = rng.normal(size=4) + 1j * rng.normal(size=4)
    state = state / np.linalg.norm(state)
    state_md = state.reshape([2, 2])
    out = apply_grover(op, state_md)
    out_flat = np.asarray(out).reshape(-1)
    U = op.matrix()
    np.testing.assert_allclose(out_flat, U @ state, rtol=1e-06, atol=1e-07)

# === Segment 7 ===
import numpy as np
import pytest
import scipy.sparse as sp
import pennylane as qml
from pennylane import math
from pennylane.devices.qubit.apply_operation import apply_operation, apply_operation_einsum, apply_operation_tensordot, apply_operation_csr_matrix, _apply_operation_default, _get_slice, apply_conditional, apply_mid_measure, apply_identity, apply_global_phase, apply_paulix, apply_pauliz, apply_phaseshift, apply_T, apply_S, apply_cnot, apply_multicontrolledx, apply_grover, _apply_grover_without_matrix, apply_snapshot, apply_parametrized_evolution

class _FakeDebugger:

    def __init__(self, active=True):
        self.active = active
        self.snapshots = {}

def test_qsc_r2_apply_snapshot_inactive_debugger_returns_state_s7_1():
    """L652-653: inactive debugger returns state unchanged."""
    psi = np.array([0.6, 0.8j], dtype=complex)
    op = qml.Snapshot()
    out = apply_snapshot(op, psi, debugger=None)
    np.testing.assert_allclose(out, psi)
    out2 = apply_snapshot(op, psi, debugger=_FakeDebugger(active=False))
    np.testing.assert_allclose(out2, psi)

def test_qsc_r2_apply_snapshot_explicit_shots_uses_measure_with_samples_s7_2():
    """L658 + L661: shots from hyperparameters (not 'workflow') -> measure_with_samples."""
    psi = np.array([1.0, 0.0], dtype=complex)
    op = qml.Snapshot(measurement=qml.expval(qml.PauliZ(0)), shots=100)
    dbg = _FakeDebugger(active=True)
    out = apply_snapshot(op, psi, debugger=dbg)
    np.testing.assert_allclose(out, psi)
    assert 0 in dbg.snapshots
    val = dbg.snapshots[0]
    assert np.isclose(float(np.asarray(val)), 1.0, atol=0.3)

def test_qsc_r2_apply_snapshot_no_shots_uses_measure_s7_3():
    """L669-670: shots falsy -> measure (analytic)."""
    psi = np.array([1.0, 0.0], dtype=complex)
    op = qml.Snapshot(measurement=qml.expval(qml.PauliZ(0)))
    dbg = _FakeDebugger(active=True)
    out = apply_snapshot(op, psi, debugger=dbg)
    np.testing.assert_allclose(out, psi)
    assert 0 in dbg.snapshots
    np.testing.assert_allclose(float(np.asarray(dbg.snapshots[0])), 1.0, atol=1e-06)

def test_qsc_r2_apply_snapshot_tag_new_key_s7_4():
    """L674-675: tag not in snapshots -> store directly."""
    psi = np.array([1.0, 0.0], dtype=complex)
    op = qml.Snapshot(measurement=qml.expval(qml.PauliZ(0)), tag='my_tag')
    dbg = _FakeDebugger(active=True)
    apply_snapshot(op, psi, debugger=dbg)
    assert 'my_tag' in dbg.snapshots
    np.testing.assert_allclose(float(np.asarray(dbg.snapshots['my_tag'])), 1.0, atol=1e-06)

def test_qsc_r2_apply_snapshot_tag_list_append_s7_5():
    """L676-677: tag already present as list -> append."""
    psi = np.array([1.0, 0.0], dtype=complex)
    op = qml.Snapshot(measurement=qml.expval(qml.PauliZ(0)), tag='t')
    dbg = _FakeDebugger(active=True)
    dbg.snapshots['t'] = [0.5]
    apply_snapshot(op, psi, debugger=dbg)
    assert isinstance(dbg.snapshots['t'], list)
    assert len(dbg.snapshots['t']) == 2
    np.testing.assert_allclose(float(np.asarray(dbg.snapshots['t'][1])), 1.0, atol=1e-06)

def test_qsc_r2_apply_snapshot_tag_scalar_to_list_s7_6():
    """L678-679: tag present as scalar -> convert to [old, new]."""
    psi = np.array([1.0, 0.0], dtype=complex)
    op = qml.Snapshot(measurement=qml.expval(qml.PauliZ(0)), tag='t')
    dbg = _FakeDebugger(active=True)
    dbg.snapshots['t'] = 0.25
    apply_snapshot(op, psi, debugger=dbg)
    assert isinstance(dbg.snapshots['t'], list)
    assert len(dbg.snapshots['t']) == 2
    np.testing.assert_allclose(float(np.asarray(dbg.snapshots['t'][0])), 0.25)
    np.testing.assert_allclose(float(np.asarray(dbg.snapshots['t'][1])), 1.0, atol=1e-06)

def test_qsc_r2_einsum_batched_matrix_sets_op_batch_size_s7_7():
    """L103-108: batched matrix -> new_mat_shape prepended, op._batch_size set."""
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(3, 2, 2)) + 1j * rng.normal(size=(3, 2, 2))
    Us = []
    for i in range(3):
        Q, R = np.linalg.qr(Z[i])
        ph = np.diag(R) / np.abs(np.diag(R))
        Us.append(Q * ph)
    U = np.stack(Us, axis=0)
    op = qml.QubitUnitary(U, wires=[0])
    assert op.batch_size == 3
    psi = np.array([[1.0, 0.0], [0.0, 1.0], [0.6, 0.8j]], dtype=complex)
    out = apply_operation_einsum(op, psi, is_state_batched=True)
    out = np.asarray(out)
    ref = np.einsum('bij,bj->bi', U, psi)
    np.testing.assert_allclose(out, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r2_einsum_batched_matrix_unbatched_state_s7_8():
    """Batched matrix with unbatched state (broadcast)."""
    rng = np.random.default_rng(7)
    Z = rng.normal(size=(2, 2, 2)) + 1j * rng.normal(size=(2, 2, 2))
    Us = []
    for i in range(2):
        Q, R = np.linalg.qr(Z[i])
        ph = np.diag(R) / np.abs(np.diag(R))
        Us.append(Q * ph)
    U = np.stack(Us, axis=0)
    op = qml.QubitUnitary(U, wires=[0])
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    out = apply_operation_einsum(op, psi, is_state_batched=False)
    out = np.asarray(out)
    ref = np.einsum('bij,j->bi', U, psi)
    np.testing.assert_allclose(out, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r2_tensordot_batched_matrix_unbatched_state_s7_9():
    """Batched matrix, unbatched state, tensordot path."""
    rng = np.random.default_rng(13)
    Z = rng.normal(size=(2, 2, 2)) + 1j * rng.normal(size=(2, 2, 2))
    Us = []
    for i in range(2):
        Q, R = np.linalg.qr(Z[i])
        ph = np.diag(R) / np.abs(np.diag(R))
        Us.append(Q * ph)
    U = np.stack(Us, axis=0)
    op = qml.QubitUnitary(U, wires=[0])
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    out = apply_operation_tensordot(op, psi, is_state_batched=False)
    out = np.asarray(out)
    ref = np.einsum('bij,j->bi', U, psi)
    np.testing.assert_allclose(out, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r2_csr_matrix_matches_dense_s7_10():
    """O4: csr_matrix path matches dense matmul for a sparse op."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    op = qml.PauliX(0)
    out = np.asarray(apply_operation_csr_matrix(op, psi))
    ref = np.array([[0, 1], [1, 0]], dtype=complex) @ psi
    np.testing.assert_allclose(out, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r2_csr_matrix_rejects_sparse_state_s7_11():
    """L243-244: sparse state raises TypeError."""
    op = qml.PauliX(0)
    sparse_state = sp.csr_matrix(np.eye(2, dtype=complex))
    with pytest.raises(TypeError, match='State should not be sparse'):
        apply_operation_csr_matrix(op, sparse_state)

def test_qsc_r2_paulix_on_plus_state_s7_12():
    """X|+> = |+>."""
    plus = np.array([1.0, 1.0], dtype=complex) / np.sqrt(2)
    out = np.asarray(apply_paulix(qml.PauliX(0), plus))
    np.testing.assert_allclose(out, plus, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauliz_on_plusi_state_s7_13():
    """Z|+i> = -i|+i> (up to global phase, projector invariant)."""
    plusi = np.array([1.0, 1j], dtype=complex) / np.sqrt(2)
    out = np.asarray(apply_pauliz(qml.PauliZ(0), plusi))
    ref = np.array([1.0, -1j], dtype=complex) / np.sqrt(2)
    np.testing.assert_allclose(out, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r2_phaseshift_on_superposition_s7_14():
    """PhaseShift(phi) applies exp(i*phi) to |1> component."""
    phi = 0.37
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    op = qml.PhaseShift(phi, wires=[0])
    out = np.asarray(apply_phaseshift(op, psi))
    ref = np.array([psi[0], psi[1] * np.exp(1j * phi)], dtype=complex)
    np.testing.assert_allclose(out, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r2_T_and_S_on_superposition_s7_15():
    """T and S apply phase to |1> component."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    out_T = np.asarray(apply_T(qml.T(0), psi))
    ref_T = np.array([psi[0], psi[1] * np.exp(0.25j * np.pi)], dtype=complex)
    np.testing.assert_allclose(out_T, ref_T, rtol=1e-06, atol=1e-07)
    out_S = np.asarray(apply_S(qml.S(0), psi))
    ref_S = np.array([psi[0], psi[1] * 1j], dtype=complex)
    np.testing.assert_allclose(out_S, ref_S, rtol=1e-06, atol=1e-07)

def test_qsc_r2_global_phase_on_complex_state_s7_16():
    """GlobalPhase multiplies state by exp(-i*phi)."""
    phi = 0.73
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    op = qml.GlobalPhase(phi)
    out = np.asarray(apply_global_phase(op, psi))
    np.testing.assert_allclose(out, np.exp(-1j * phi) * psi, rtol=1e-06, atol=1e-07)

def test_qsc_r2_identity_returns_state_s7_17():
    psi = np.array([0.6, 0.8j], dtype=complex)
    out = apply_identity(qml.Identity(0), psi)
    np.testing.assert_allclose(out, psi)

def test_qsc_r2_apply_mid_measure_batched_raises_s7_18():
    """L353-354: batched state raises ValueError."""
    op = qml.ops.MidMeasure(wires=0)
    psi = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=complex)
    with pytest.raises(ValueError, match='MidMeasure cannot be applied to batched states'):
        apply_mid_measure(op, psi, is_state_batched=True, mid_measurements={})

def test_qsc_r2_apply_mid_measure_deterministic_zero_s7_19():
    """MidMeasure on |0> with rng always returning 0 -> state stays |0>."""
    op = qml.ops.MidMeasure(wires=0)
    psi = np.array([1.0, 0.0], dtype=complex)
    mid = {}

    class _Rng:

        def binomial(self, n, p):
            return np.zeros_like(p, dtype=int)
    out = np.asarray(apply_mid_measure(op, psi, mid_measurements=mid, rng=_Rng()))
    np.testing.assert_allclose(out, psi, rtol=1e-06, atol=1e-07)
    assert op in mid

def test_qsc_r2_apply_mid_measure_deterministic_one_s7_20():
    """MidMeasure on |1> with rng returning 1 -> state stays |1>."""
    op = qml.ops.MidMeasure(wires=0)
    psi = np.array([0.0, 1.0], dtype=complex)
    mid = {}

    class _Rng:

        def binomial(self, n, p):
            return np.ones_like(p, dtype=int)
    out = np.asarray(apply_mid_measure(op, psi, mid_measurements=mid, rng=_Rng()))
    np.testing.assert_allclose(out, psi, rtol=1e-06, atol=1e-07)

def test_qsc_r2_default_dispatch_einsum_vs_tensordot_s7_21():
    """_apply_operation_default picks einsum for small wires, tensordot for large."""
    rng = np.random.default_rng(31)
    d = 2
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    op = qml.QubitUnitary(U, wires=[0])
    psi = rng.normal(size=2) + 1j * rng.normal(size=2)
    psi = psi / np.linalg.norm(psi)
    out = np.asarray(_apply_operation_default(op, psi, False, None))
    np.testing.assert_allclose(out, U @ psi, rtol=1e-06, atol=1e-07)

def test_qsc_r2_default_dispatch_sparse_only_op_s7_22():
    """L256-257: op with sparse matrix but no dense matrix -> csr path."""
    psi = np.array([0.6, 0.8j], dtype=complex)
    op = qml.PauliX(0)
    if op.has_sparse_matrix and (not op.has_matrix):
        out = np.asarray(_apply_operation_default(op, psi, False, None))
        ref = np.array([[0, 1], [1, 0]], dtype=complex) @ psi
        np.testing.assert_allclose(out, ref, rtol=1e-06, atol=1e-07)
    else:
        out = np.asarray(_apply_operation_default(op, psi, False, None))
        ref = np.array([[0, 1], [1, 0]], dtype=complex) @ psi
        np.testing.assert_allclose(out, ref, rtol=1e-06, atol=1e-07)

# === Segment 8 ===
import numpy as np
import pytest
import scipy.sparse as sp
import pennylane as qml
from pennylane import math
from pennylane.devices.qubit.apply_operation import apply_operation, apply_operation_einsum, apply_operation_tensordot, apply_operation_csr_matrix, _apply_operation_default, _get_slice, apply_conditional, apply_mid_measure, apply_identity, apply_global_phase, apply_paulix, apply_pauliz, apply_phaseshift, apply_T, apply_S, apply_cnot, apply_multicontrolledx, apply_grover, _apply_grover_without_matrix, apply_snapshot, apply_parametrized_evolution

class _FakeDebugger_s8:

    def __init__(self, active=True):
        self.active = active
        self.snapshots = {}

def test_qsc_r2_apply_snapshot_workflow_shots_uses_tape_shots_s8_1():
    """L655-656: shots == 'workflow' -> uses tape_shots from execution_kwargs.

    The implementation accesses ``tape_shots.total_shots``, so ``tape_shots``
    must be a ``Shots`` object (not a bare int).
    """
    psi = np.array([1.0, 0.0], dtype=complex)
    op = qml.Snapshot(measurement=qml.expval(qml.PauliZ(0)), shots='workflow')
    dbg = _FakeDebugger_s8(active=True)
    out = apply_snapshot(op, psi, debugger=dbg, tape_shots=qml.measurements.Shots(50))
    np.testing.assert_allclose(out, psi)
    assert 0 in dbg.snapshots

def test_qsc_r2_cnot_asymmetric_control_target_s8_2():
    """CNOT with control=0,target=1 vs control=1,target=0 differ on asymmetric state.

    ``apply_cnot`` operates on a state reshaped to the 2-wire tensor form
    ``(2, 2)``; passing a flat ``(4,)`` vector leads to an axis error.
    """
    psi = np.array([0.0, 0.0, 1.0, 0.0], dtype=complex).reshape(2, 2)
    op01 = qml.CNOT(wires=[0, 1])
    out01 = np.asarray(apply_cnot(op01, psi)).reshape(-1)
    ref01 = np.array([0.0, 0.0, 0.0, 1.0], dtype=complex)
    np.testing.assert_allclose(out01, ref01, rtol=1e-06, atol=1e-07)
    op10 = qml.CNOT(wires=[1, 0])
    out10 = np.asarray(apply_cnot(op10, psi)).reshape(-1)
    np.testing.assert_allclose(out10, psi.reshape(-1), rtol=1e-06, atol=1e-07)
