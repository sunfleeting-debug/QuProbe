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

def _random_unitary(d, seed):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _random_state_s5(d, seed):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    return v / np.linalg.norm(v)

def test_fceg_r1_phase_gates_complex_state_s5_1():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    phi = 0.37
    res_ps = apply_phaseshift(qml.PhaseShift(phi, wires=0), psi)
    expected_ps = np.array([psi[0], np.exp(1j * phi) * psi[1]])
    np.testing.assert_allclose(res_ps, expected_ps, rtol=1e-06, atol=1e-07)
    res_t = apply_T(qml.T(0), psi)
    expected_t = np.array([psi[0], np.exp(1j * np.pi / 4) * psi[1]])
    np.testing.assert_allclose(res_t, expected_t, rtol=1e-06, atol=1e-07)
    res_s = apply_S(qml.S(0), psi)
    expected_s = np.array([psi[0], 1j * psi[1]])
    np.testing.assert_allclose(res_s, expected_s, rtol=1e-06, atol=1e-07)

def test_fceg_r1_roundtrip_unitary_inverse_s5_2():
    U = _random_unitary(2, seed=31)
    psi = _random_state_s5(2, seed=37)
    op = qml.QubitUnitary(U, wires=0)
    op_inv = qml.QubitUnitary(U.conj().T, wires=0)
    res = apply_operation(op, psi)
    res_back = apply_operation(op_inv, res)
    np.testing.assert_allclose(res_back, psi, rtol=1e-06, atol=1e-07)

def test_fceg_r1_global_phase_and_identity_s5_3():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    phi = 0.73
    res = apply_global_phase(qml.GlobalPhase(phi), psi)
    np.testing.assert_allclose(res, np.exp(-1j * phi) * psi, rtol=1e-06, atol=1e-07)
    res_id = apply_identity(qml.Identity(0), psi)
    np.testing.assert_allclose(res_id, psi, rtol=1e-06, atol=1e-07)

def test_fceg_r1_get_slice_contract_s5_4():
    sl = _get_slice(1, 1, 3)
    assert isinstance(sl, tuple)
    assert len(sl) == 3
    assert sl[0] == slice(None)
    assert sl[1] == 1
    assert sl[2] == slice(None)
    sl2 = _get_slice(0, 0, 2)
    assert sl2 == (0, slice(None))

# === Segment 6 ===
import numpy as np
import pytest
import scipy.sparse as sp
import pennylane as qml
from pennylane import math
from pennylane.devices.qubit.apply_operation import apply_operation, apply_operation_einsum, apply_operation_tensordot, apply_operation_csr_matrix, _apply_operation_default, _get_slice, apply_conditional, apply_mid_measure, apply_identity, apply_global_phase, apply_paulix, apply_pauliz, apply_phaseshift, apply_T, apply_S, apply_cnot, apply_multicontrolledx, apply_grover, _apply_grover_without_matrix, apply_snapshot, apply_parametrized_evolution

def _random_unitary_s6(d, seed):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _random_state_s6(d, seed):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    return v / np.linalg.norm(v)

def test_fceg_r1_einsum_complex_phase_statevector_s6_1():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    op = qml.PauliX(0)
    res = apply_operation_einsum(op, psi.reshape(2))
    expected = np.array([psi[1], psi[0]])
    np.testing.assert_allclose(res.reshape(-1), expected, rtol=1e-06, atol=1e-07)
    U = _random_unitary_s6(4, seed=7)
    psi2 = _random_state_s6(4, seed=11)
    op2 = qml.QubitUnitary(U, wires=[0, 1])
    res2 = apply_operation_einsum(op2, psi2.reshape(2, 2))
    np.testing.assert_allclose(res2.reshape(-1), U @ psi2, rtol=1e-06, atol=1e-07)

def test_fceg_r1_tensordot_generic_unitary_s6_2():
    U = _random_unitary_s6(2, seed=3)
    psi = _random_state_s6(2, seed=5)
    op = qml.QubitUnitary(U, wires=[0])
    res = apply_operation_tensordot(op, psi.reshape(2))
    np.testing.assert_allclose(res.reshape(-1), U @ psi, rtol=1e-06, atol=1e-07)
    U2 = _random_unitary_s6(4, seed=13)
    psi2 = _random_state_s6(4, seed=17)
    op2 = qml.QubitUnitary(U2, wires=[1, 0])
    res2 = apply_operation_tensordot(op2, psi2.reshape(2, 2))
    idx = np.arange(4).reshape(2, 2)
    perm_idx = idx.T.flatten()
    U2_reordered = U2[np.ix_(perm_idx, perm_idx)]
    np.testing.assert_allclose(res2.reshape(-1), U2_reordered @ psi2, rtol=1e-06, atol=1e-07)

def test_fceg_r1_pauli_x_z_complex_state_s6_3():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    res_x = apply_paulix(qml.PauliX(0), psi.reshape(2))
    np.testing.assert_allclose(res_x.reshape(-1), np.array([psi[1], psi[0]]), rtol=1e-06, atol=1e-07)
    res_z = apply_pauliz(qml.PauliZ(0), psi.reshape(2))
    np.testing.assert_allclose(res_z.reshape(-1), np.array([psi[0], -psi[1]]), rtol=1e-06, atol=1e-07)
    psi2 = _random_state_s6(4, seed=23)
    res_x2 = apply_paulix(qml.PauliX(1), psi2.reshape(2, 2))
    expected = psi2.reshape(2, 2)[:, ::-1].flatten()
    np.testing.assert_allclose(res_x2.reshape(-1), expected, rtol=1e-06, atol=1e-07)

def test_fceg_r1_csr_matrix_matches_dense_s6_4():
    psi = _random_state_s6(2, seed=43)
    op = qml.PauliX(0)
    res_csr = apply_operation_csr_matrix(op, psi.reshape(2))
    expected = np.array([psi[1], psi[0]])
    np.testing.assert_allclose(res_csr.reshape(-1), expected, rtol=1e-06, atol=1e-07)
    psi2 = _random_state_s6(4, seed=53)
    op2 = qml.CNOT(wires=[0, 1])
    res_csr2 = apply_operation_csr_matrix(op2, psi2.reshape(2, 2))
    psi_mat = psi2.reshape(2, 2)
    expected2 = np.array([psi_mat[0, 0], psi_mat[0, 1], psi_mat[1, 1], psi_mat[1, 0]])
    np.testing.assert_allclose(res_csr2.reshape(-1), expected2, rtol=1e-06, atol=1e-07)

# === Segment 7 ===
import numpy as np
import pytest
import scipy.sparse as sp
import pennylane as qml
from pennylane import math
from pennylane.devices.qubit.apply_operation import apply_operation, apply_operation_einsum, apply_operation_tensordot, apply_operation_csr_matrix, _apply_operation_default, _get_slice, apply_conditional, apply_mid_measure, apply_identity, apply_global_phase, apply_paulix, apply_pauliz, apply_phaseshift, apply_T, apply_S, apply_cnot, apply_multicontrolledx, apply_grover, _apply_grover_without_matrix, apply_snapshot, apply_parametrized_evolution

def _rand_state(n_wires, seed=42):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=2 ** n_wires) + 1j * rng.normal(size=2 ** n_wires)
    return v / np.linalg.norm(v)

def _rand_unitary(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def test_fceg_r2_get_slice_axis_boundaries_s7_1():
    s0 = _get_slice(1, 0, 3)
    assert s0 == (1, slice(None), slice(None))
    s1 = _get_slice(0, 1, 3)
    assert s1 == (slice(None), 0, slice(None))
    s2 = _get_slice(1, 2, 3)
    assert s2 == (slice(None), slice(None), 1)
    assert _get_slice(0, 0, 1) == (0,)

def test_fceg_r2_csr_matrix_sparse_state_raises_s7_2():
    op = qml.PauliX(0)
    sparse_state = sp.csr_matrix(np.eye(4))
    with pytest.raises(TypeError, match='State should not be sparse'):
        apply_operation_csr_matrix(op, sparse_state)

def test_fceg_r2_phaseshift_T_S_phases_s7_3():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    phi = 0.37
    r_ps = apply_phaseshift(qml.PhaseShift(phi, wires=0), psi)
    np.testing.assert_allclose(r_ps, np.array([psi[0], np.exp(1j * phi) * psi[1]]), rtol=1e-06, atol=1e-07)
    r_t = apply_T(qml.T(0), psi)
    np.testing.assert_allclose(r_t, np.array([psi[0], np.exp(1j * np.pi / 4) * psi[1]]), rtol=1e-06, atol=1e-07)
    r_s = apply_S(qml.S(0), psi)
    np.testing.assert_allclose(r_s, np.array([psi[0], 1j * psi[1]]), rtol=1e-06, atol=1e-07)

def test_fceg_r2_global_phase_and_identity_s7_4():
    psi = _rand_state(2, seed=17)
    phi = 0.73
    r_gp = apply_global_phase(qml.GlobalPhase(phi), psi)
    np.testing.assert_allclose(r_gp, np.exp(-1j * phi) * psi, rtol=1e-06, atol=1e-07)
    r_id = apply_identity(qml.Identity(0), psi)
    np.testing.assert_allclose(r_id, psi, rtol=1e-06, atol=1e-07)

def test_fceg_r2_mid_measure_batched_raises_s7_5():
    op = qml.measurements.MidMeasureMP(wires=0)
    state = np.zeros((2, 2), dtype=complex)
    state[0, 0] = 1.0
    with pytest.raises(ValueError, match='MidMeasure cannot be applied to batched states'):
        apply_mid_measure(op, state, is_state_batched=True)
