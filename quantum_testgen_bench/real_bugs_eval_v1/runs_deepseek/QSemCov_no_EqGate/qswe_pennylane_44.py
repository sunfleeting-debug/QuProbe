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
    """L248: `.T` must not collapse to identity. Use a non-symmetric sparse op."""
    from pennylane.operation import Operation

    class SparseOp(Operation):
        num_wires = 1
        num_params = 0
        has_matrix = False
        has_sparse_matrix = True

        def sparse_matrix(self, wire_order=None):
            data = np.array([[0.0, 1.0 + 2j], [0.0, 0.0]], dtype=complex)
            return sp.csr_matrix(data)
    op = SparseOp(wires=[0])
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3), 0.1 - 0.2j, 0.3j], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    result = apply_operation_csr_matrix(op, psi)
    M = np.array([[0.0, 1.0 + 2j], [0.0, 0.0]], dtype=complex)
    full = psi.reshape(2, 2)
    expected = full @ M.T
    expected = expected.reshape(-1)
    np.testing.assert_allclose(result, expected, rtol=1e-06, atol=1e-07)
    assert not np.allclose(result, psi)

def test_qsc_r1_csr_matrix_transpose_distinguishes_from_no_transpose_s5_2():
    """L248: verify `.T` is actually applied (not identity)."""
    from pennylane.operation import Operation

    class SparseOp(Operation):
        num_wires = 1
        num_params = 0
        has_matrix = False
        has_sparse_matrix = True

        def sparse_matrix(self, wire_order=None):
            data = np.array([[1.0, 2.0 + 1j], [3.0 - 1j, 4.0]], dtype=complex)
            return sp.csr_matrix(data)
    op = SparseOp(wires=[0])
    psi = np.array([1.0, 0.0, 0.0, 0.0], dtype=complex)
    result = apply_operation_csr_matrix(op, psi)
    M = np.array([[1.0, 2.0 + 1j], [3.0 - 1j, 4.0]], dtype=complex)
    full = psi.reshape(2, 2)
    expected_T = (full @ M.T).reshape(-1)
    expected_noT = (full @ M).reshape(-1)
    np.testing.assert_allclose(result, expected_T, rtol=1e-06, atol=1e-07)
    assert not np.allclose(result, expected_noT)

def test_qsc_r1_einsum_complex_imaginary_part_s5_3():
    """L83: `+ 0j` must preserve nonzero imaginary parts of op.matrix()."""
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    assert np.allclose(U @ U.conj().T, np.eye(2), atol=1e-10)
    op = qml.QubitUnitary(U, wires=[0])
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    result = apply_operation_einsum(op, psi)
    expected = U @ psi
    np.testing.assert_allclose(result, expected, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(np.imag(result))) > 0.001
    np.testing.assert_allclose(np.imag(result), np.imag(expected), rtol=1e-06, atol=1e-07)

def test_qsc_r1_tensordot_complex_imaginary_part_s5_4():
    """L134: `+ 0j` must preserve nonzero imaginary parts."""
    rng = np.random.default_rng(11)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    op = qml.QubitUnitary(U, wires=[0])
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    result = apply_operation_tensordot(op, psi)
    expected = U @ psi
    np.testing.assert_allclose(result, expected, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(np.imag(result))) > 0.001
    np.testing.assert_allclose(np.imag(result), np.imag(expected), rtol=1e-06, atol=1e-07)

def test_qsc_r1_get_slice_various_s5_5():
    """_get_slice returns correct tuple."""
    s = _get_slice(1, 1, 3)
    assert len(s) == 3
    assert s[0] == slice(None)
    assert s[1] == 1
    assert s[2] == slice(None)
    s2 = _get_slice(0, 0, 2)
    assert s2 == (0, slice(None))

def test_qsc_r1_apply_identity_returns_state_s5_6():
    op = qml.Identity(0)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    result = apply_identity(op, psi)
    np.testing.assert_allclose(result, psi, rtol=1e-12, atol=1e-12)

def test_qsc_r1_apply_global_phase_complex_s5_7():
    """GlobalPhase multiplies by exp(-1j * phi)."""
    phi = 0.37
    op = qml.GlobalPhase(phi)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    result = apply_global_phase(op, psi)
    expected = np.exp(-1j * phi) * psi
    np.testing.assert_allclose(result, expected, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(np.imag(result))) > 0.001

def test_qsc_r1_apply_paulix_roll_s5_8():
    op = qml.PauliX(0)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    result = apply_paulix(op, psi)
    expected = np.array([psi[1], psi[0]])
    np.testing.assert_allclose(result, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_apply_pauliz_sign_s5_9():
    op = qml.PauliZ(0)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    result = apply_pauliz(op, psi)
    expected = np.array([psi[0], -psi[1]])
    np.testing.assert_allclose(result, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_apply_phaseshift_complex_s5_10():
    phi = 0.73
    op = qml.PhaseShift(phi, wires=[0])
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    result = apply_phaseshift(op, psi)
    expected = np.array([psi[0], psi[1] * np.exp(1j * phi)])
    np.testing.assert_allclose(result, expected, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(np.imag(result))) > 0.001

def test_qsc_r1_apply_T_phase_s5_11():
    op = qml.T(0)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    result = apply_T(op, psi)
    expected = np.array([psi[0], psi[1] * np.exp(0.25j * np.pi)])
    np.testing.assert_allclose(result, expected, rtol=1e-06, atol=1e-07)
    assert np.isclose(np.real(result[1] / psi[1]), np.sqrt(2) / 2, atol=1e-06)
    assert np.isclose(np.imag(result[1] / psi[1]), np.sqrt(2) / 2, atol=1e-06)

def test_qsc_r1_apply_S_phase_s5_12():
    op = qml.S(0)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    result = apply_S(op, psi)
    expected = np.array([psi[0], psi[1] * 1j])
    np.testing.assert_allclose(result, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_apply_operation_dispatch_qubitunitary_s5_13():
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    op = qml.QubitUnitary(U, wires=[0])
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    result = apply_operation(op, psi)
    expected = U @ psi
    np.testing.assert_allclose(result, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_apply_operation_default_einsum_path_s5_14():
    """_apply_operation_default chooses einsum for small ops."""
    op = qml.PauliX(0)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    result = _apply_operation_default(op, psi, False, None)
    expected = np.array([psi[1], psi[0]])
    np.testing.assert_allclose(result, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_apply_mid_measure_batched_raises_s5_15():
    """MidMeasure on batched state raises ValueError."""
    op = qml.measurements.MidMeasureMP(0)
    psi = np.zeros((2, 2), dtype=complex)
    psi[0] = [1.0, 0.0]
    psi[1] = [0.0, 1.0]
    with pytest.raises(ValueError, match='batched'):
        apply_mid_measure(op, psi, is_state_batched=True)

def test_qsc_r1_apply_mid_measure_deterministic_s5_16():
    """MidMeasure on |0> deterministically gives sample 0."""
    op = qml.measurements.MidMeasureMP(0)
    psi = np.array([1.0, 0.0], dtype=complex)
    mid_measurements = {}
    rng = np.random.default_rng(42)
    result = apply_mid_measure(op, psi, mid_measurements=mid_measurements, rng=rng)
    assert mid_measurements[op] == 0
    np.testing.assert_allclose(result, psi, rtol=1e-06, atol=1e-07)

def test_qsc_r1_apply_mid_measure_reset_s5_17():
    """MidMeasure with reset on |1> resets to |0>."""
    op = qml.measurements.MidMeasureMP(0, reset=True)
    psi = np.array([0.0, 1.0], dtype=complex)
    mid_measurements = {}
    rng = np.random.default_rng(42)
    result = apply_mid_measure(op, psi, mid_measurements=mid_measurements, rng=rng)
    assert mid_measurements[op] == 1
    np.testing.assert_allclose(result, np.array([1.0, 0.0]), rtol=1e-06, atol=1e-07)

def test_qsc_r1_apply_snapshot_no_debugger_s5_18():
    """Snapshot without debugger returns state unchanged."""
    op = qml.Snapshot()
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    result = apply_snapshot(op, psi)
    np.testing.assert_allclose(result, psi, rtol=1e-12, atol=1e-12)

def test_qsc_r1_apply_snapshot_with_debugger_s5_19():
    """Snapshot with active debugger records measurement."""
    op = qml.Snapshot(measurement=qml.expval(qml.PauliZ(0)))
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)

    class FakeDebugger:
        active = True
        snapshots = {}
    dbg = FakeDebugger()
    result = apply_snapshot(op, psi, debugger=dbg)
    np.testing.assert_allclose(result, psi, rtol=1e-12, atol=1e-12)
    assert len(dbg.snapshots) == 1
    val = list(dbg.snapshots.values())[0]
    assert np.isclose(val, -0.28, atol=1e-06)

def test_qsc_r1_apply_snapshot_tagged_s5_20():
    """Snapshot with tag records under tag key."""
    op = qml.Snapshot(tag='mysnap', measurement=qml.expval(qml.PauliZ(0)))
    psi = np.array([1.0, 0.0], dtype=complex)

    class FakeDebugger:
        active = True
        snapshots = {}
    dbg = FakeDebugger()
    apply_snapshot(op, psi, debugger=dbg)
    assert 'mysnap' in dbg.snapshots
    assert np.isclose(dbg.snapshots['mysnap'], 1.0, atol=1e-06)

def test_qsc_r1_apply_operation_csr_matrix_sparse_state_raises_s5_21():
    """apply_operation_csr_matrix raises on sparse state."""
    from pennylane.operation import Operation

    class SparseOp(Operation):
        num_wires = 1
        num_params = 0
        has_matrix = False
        has_sparse_matrix = True

        def sparse_matrix(self, wire_order=None):
            return sp.csr_matrix(np.eye(2, dtype=complex))
    op = SparseOp(wires=[0])
    sparse_state = sp.csr_matrix(np.eye(2, dtype=complex))
    with pytest.raises(TypeError, match='sparse'):
        apply_operation_csr_matrix(op, sparse_state)

def test_qsc_r1_apply_operation_einsum_batched_s5_22():
    """apply_operation_einsum with batched state."""
    op = qml.PauliX(0)
    psi = np.array([[0.6, 0.8 * np.exp(1j * np.pi / 3)], [0.5, 0.5j]], dtype=complex)
    result = apply_operation_einsum(op, psi, is_state_batched=True)
    expected = np.array([[psi[0, 1], psi[0, 0]], [psi[1, 1], psi[1, 0]]])
    np.testing.assert_allclose(result, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_apply_operation_tensordot_batched_s5_23():
    """apply_operation_tensordot with batched state."""
    op = qml.PauliX(0)
    psi = np.array([[0.6, 0.8 * np.exp(1j * np.pi / 3)], [0.5, 0.5j]], dtype=complex)
    result = apply_operation_tensordot(op, psi, is_state_batched=True)
    expected = np.array([[psi[0, 1], psi[0, 0]], [psi[1, 1], psi[1, 0]]])
    np.testing.assert_allclose(result, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_apply_phaseshift_batched_s5_24():
    """apply_phaseshift with batched parameters."""
    phi = np.array([0.37, 0.73])
    op = qml.PhaseShift(phi, wires=[0])
    psi = np.array([[0.6, 0.8 * np.exp(1j * np.pi / 3)], [0.5, 0.5j]], dtype=complex)
    result = apply_phaseshift(op, psi, is_state_batched=True)
    expected = np.array([[psi[0, 0], psi[0, 1] * np.exp(1j * phi[0])], [psi[1, 0], psi[1, 1] * np.exp(1j * phi[1])]])
    np.testing.assert_allclose(result, expected, rtol=1e-06, atol=1e-07)

# === Segment 6 ===
import numpy as np
import pytest
import scipy.sparse as sp
import pennylane as qml
from pennylane import math
from pennylane.devices.qubit.apply_operation import apply_operation, apply_operation_einsum, apply_operation_tensordot, apply_operation_csr_matrix, _apply_operation_default, _get_slice, apply_conditional, apply_mid_measure, apply_identity, apply_global_phase, apply_paulix, apply_pauliz, apply_phaseshift, apply_T, apply_S, apply_cnot, apply_multicontrolledx, apply_grover, _apply_grover_without_matrix, apply_snapshot, apply_parametrized_evolution

def test_qsc_r2_apply_mid_measure_numpy_rng_s6_1():
    """MidMeasure with numpy interface and rng: verify post-measurement state is normalized."""
    state = np.array([0.6, 0.8], dtype=complex)
    op = qml.ops.MidMeasure(wires=0)
    mid_measurements = {}
    rng = np.random.default_rng(42)
    out = apply_mid_measure(op, state, mid_measurements=mid_measurements, rng=rng)
    np.testing.assert_allclose(np.linalg.norm(out), 1.0, rtol=1e-06, atol=1e-07)
    assert op in mid_measurements
    assert mid_measurements[op] in (0, 1)

def test_qsc_r2_apply_mid_measure_batched_raises_s6_2():
    """MidMeasure on batched state raises ValueError (L353-354)."""
    state = np.zeros((2, 2), dtype=complex)
    state[:, 0] = 1.0
    op = qml.ops.MidMeasure(wires=0)
    with pytest.raises(ValueError, match='MidMeasure cannot be applied to batched states'):
        apply_mid_measure(op, state, is_state_batched=True, mid_measurements={})

def test_qsc_r2_apply_global_phase_exact_s6_3():
    """GlobalPhase multiplies state by exp(-i*phi)."""
    phi = 0.37
    state = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    op = qml.GlobalPhase(phi)
    out = apply_global_phase(op, state)
    expected = np.exp(-1j * phi) * state
    np.testing.assert_allclose(out, expected, rtol=1e-07, atol=1e-08)

def test_qsc_r2_apply_phaseshift_exact_s6_4():
    """PhaseShift applies exp(i*phi) to |1> component only."""
    phi = 0.73
    state = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    op = qml.PhaseShift(phi, wires=0)
    out = apply_phaseshift(op, state)
    expected = np.array([state[0], state[1] * np.exp(1j * phi)])
    np.testing.assert_allclose(out, expected, rtol=1e-07, atol=1e-08)

def test_qsc_r2_apply_T_exact_s6_5():
    """T gate multiplies |1> by exp(i*pi/4)."""
    state = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    op = qml.T(wires=0)
    out = apply_T(op, state)
    expected = np.array([state[0], state[1] * np.exp(1j * np.pi / 4)])
    np.testing.assert_allclose(out, expected, rtol=1e-07, atol=1e-08)

def test_qsc_r2_apply_S_exact_s6_6():
    """S gate multiplies |1> by i."""
    state = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    op = qml.S(wires=0)
    out = apply_S(op, state)
    expected = np.array([state[0], state[1] * 1j])
    np.testing.assert_allclose(out, expected, rtol=1e-07, atol=1e-08)

def test_qsc_r2_apply_paulix_exact_s6_7():
    """PauliX swaps amplitudes."""
    state = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    op = qml.PauliX(0)
    out = apply_paulix(op, state)
    np.testing.assert_allclose(out, np.array([state[1], state[0]]), rtol=1e-07, atol=1e-08)

def test_qsc_r2_apply_pauliz_exact_s6_8():
    """PauliZ negates |1> amplitude."""
    state = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    op = qml.PauliZ(0)
    out = apply_pauliz(op, state)
    np.testing.assert_allclose(out, np.array([state[0], -state[1]]), rtol=1e-07, atol=1e-08)

def test_qsc_r2_apply_identity_returns_same_s6_9():
    state = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    op = qml.Identity(0)
    out = apply_identity(op, state)
    np.testing.assert_allclose(out, state, rtol=1e-07, atol=1e-08)

def test_qsc_r2_csr_matrix_paulix_exact_s6_10():
    """CSR path for PauliX swaps amplitudes."""
    state = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    op = qml.PauliX(0)
    out = apply_operation_csr_matrix(op, state)
    np.testing.assert_allclose(out, np.array([state[1], state[0]]), rtol=1e-07, atol=1e-08)

def test_qsc_r2_csr_matrix_sparse_state_raises_s6_11():
    """CSR path raises TypeError if state is sparse (L243-244)."""
    state = sp.csr_matrix(np.eye(2, dtype=complex))
    op = qml.PauliX(0)
    with pytest.raises(TypeError, match='State should not be sparse'):
        apply_operation_csr_matrix(op, state)

def test_qsc_r2_get_slice_structure_s6_12():
    """_get_slice returns tuple with index at given axis."""
    res = _get_slice(1, 1, 3)
    assert res == (slice(None), 1, slice(None))
    res2 = _get_slice(0, 0, 2)
    assert res2 == (0, slice(None))

def test_qsc_r2_snapshot_no_debugger_returns_state_s6_13():
    state = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    op = qml.Snapshot()
    out = apply_snapshot(op, state)
    np.testing.assert_allclose(out, state, rtol=1e-07, atol=1e-08)

def test_qsc_r2_default_dispatch_einsum_small_s6_14():
    """Small op/wire count uses einsum path."""
    state = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    op = qml.PauliX(0)
    out = _apply_operation_default(op, state, False, None)
    np.testing.assert_allclose(out, np.array([state[1], state[0]]), rtol=1e-07, atol=1e-08)

def test_qsc_r2_apply_operation_dispatch_paulix_s6_15():
    state = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    op = qml.PauliX(0)
    out = apply_operation(op, state)
    np.testing.assert_allclose(out, np.array([state[1], state[0]]), rtol=1e-07, atol=1e-08)

def test_qsc_r2_apply_operation_dispatch_identity_s6_16():
    state = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    op = qml.Identity(0)
    out = apply_operation(op, state)
    np.testing.assert_allclose(out, state, rtol=1e-07, atol=1e-08)

# === Segment 7 ===
import numpy as np
import pytest
import scipy.sparse as sp
import pennylane as qml
from pennylane import math
from pennylane.devices.qubit.apply_operation import apply_operation, apply_operation_einsum, apply_operation_tensordot, apply_operation_csr_matrix, _apply_operation_default, _get_slice, apply_conditional, apply_mid_measure, apply_identity, apply_global_phase, apply_paulix, apply_pauliz, apply_phaseshift, apply_T, apply_S, apply_cnot, apply_multicontrolledx, apply_grover, _apply_grover_without_matrix, apply_snapshot, apply_parametrized_evolution

def test_qsc_r2_cnot_control_before_target_exact_s7_1():
    """CNOT with control wire 0 < target wire 1: exact action on |10> -> |11>."""
    state = np.zeros(4, dtype=complex)
    state[2] = 1.0
    op = qml.CNOT(wires=[0, 1])
    state_t = state.reshape((2, 2))
    out_t = apply_cnot(op, state_t)
    out = np.asarray(out_t).reshape(4)
    expected = np.zeros(4, dtype=complex)
    expected[3] = 1.0
    np.testing.assert_allclose(out, expected, rtol=1e-07, atol=1e-08)

def test_qsc_r2_cnot_control_after_target_exact_s7_2():
    """CNOT with control wire 1 > target wire 0: exercises target_axes adjustment."""
    state = np.zeros(4, dtype=complex)
    state[2] = 1.0
    op = qml.CNOT(wires=[1, 0])
    state_t = state.reshape((2, 2))
    out_t = apply_cnot(op, state_t)
    out = np.asarray(out_t).reshape(4)
    np.testing.assert_allclose(out, state, rtol=1e-07, atol=1e-08)
    state2 = np.zeros(4, dtype=complex)
    state2[1] = 1.0
    state2_t = state2.reshape((2, 2))
    out2_t = apply_cnot(op, state2_t)
    out2 = np.asarray(out2_t).reshape(4)
    expected2 = np.zeros(4, dtype=complex)
    expected2[3] = 1.0
    np.testing.assert_allclose(out2, expected2, rtol=1e-07, atol=1e-08)

def test_qsc_r2_cnot_superposition_complex_phase_s7_3():
    """CNOT on complex superposition: verify against explicit matrix."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3), 0.0, 0.0], dtype=complex)
    op = qml.CNOT(wires=[0, 1])
    psi_t = psi.reshape((2, 2))
    out_t = apply_cnot(op, psi_t)
    out = np.asarray(out_t).reshape(4)
    CNOT = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)
    expected = CNOT @ psi
    np.testing.assert_allclose(out, expected, rtol=1e-07, atol=1e-08)

def test_qsc_r2_cnot_batched_state_s7_4():
    """CNOT with is_state_batched=True exercises axis offset."""
    batch = np.zeros((2, 4), dtype=complex)
    batch[0, 2] = 1.0
    batch[1, 1] = 1.0
    op = qml.CNOT(wires=[0, 1])
    batch_t = batch.reshape((2, 2, 2))
    out_t = apply_cnot(op, batch_t, is_state_batched=True)
    out = np.asarray(out_t).reshape((2, 4))
    expected = np.zeros((2, 4), dtype=complex)
    expected[0, 3] = 1.0
    expected[1, 1] = 1.0
    np.testing.assert_allclose(out, expected, rtol=1e-07, atol=1e-08)
