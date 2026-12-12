# === Segment 0 ===
import numpy as np
import pytest
import pennylane as qml
from pennylane import math
from pennylane.devices.qubit_mixed.apply_operation import apply_operation, apply_operation_einsum, apply_operation_tensordot, apply_diagonal_unitary, apply_symmetric_real_op, apply_grover, apply_density_matrix, apply_identity, apply_global_phase, apply_paulix, apply_pauliz, apply_T, apply_S, apply_phaseshift, apply_snapshot, reorder_after_kron, _get_slice, _phase_shift, _get_num_wires, _conjugate_state_with, _get_dagger_symmetric_real_op

def _random_dm(num_wires, seed=42):
    rng = np.random.default_rng(seed)
    dim = 2 ** num_wires
    a = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    rho = a @ a.conj().T
    rho = rho / np.trace(rho)
    return rho.reshape([2] * (2 * num_wires))

def _random_dm_batched(num_wires, batch, seed=42):
    return np.stack([_random_dm(num_wires, seed + i) for i in range(batch)])

def _apply_matrix_dm(mat, state, wires, num_wires):
    """Reference: apply unitary matrix to density matrix via full kron."""
    dim = 2 ** num_wires
    full = np.eye(dim, dtype=complex)
    op_dim = mat.shape[0]
    n_op = int(np.log2(op_dim))
    mats = []
    op_wire_set = list(wires)
    for w in range(num_wires):
        if w in op_wire_set:
            mats.append(None)
        else:
            mats.append(np.eye(2, dtype=complex))
    full = np.zeros((dim, dim), dtype=complex)
    for i in range(dim):
        for j in range(dim):
            bits_i = [i >> num_wires - 1 - w & 1 for w in range(num_wires)]
            bits_j = [j >> num_wires - 1 - w & 1 for w in range(num_wires)]
            if any((bits_i[w] != bits_j[w] for w in range(num_wires) if w not in op_wire_set)):
                continue
            op_i = 0
            op_j = 0
            for k, w in enumerate(op_wire_set):
                op_i = op_i << 1 | bits_i[w]
                op_j = op_j << 1 | bits_j[w]
            full[i, j] = mat[op_i, op_j]
    rho = state.reshape(dim, dim)
    out = full @ rho @ full.conj().T
    return out.reshape([2] * (2 * num_wires))

def test_get_slice_basic_s0_1():
    arr = np.arange(24).reshape(2, 3, 4)
    sl = _get_slice(1, 1, 3)
    assert sl == (slice(None), 1, slice(None))
    assert np.array_equal(arr[sl], arr[:, 1, :])

def test_get_slice_axis0_s0_2():
    arr = np.arange(6).reshape(2, 3)
    sl = _get_slice(0, 0, 2)
    assert sl == (0, slice(None))
    assert np.array_equal(arr[sl], arr[0])

def test_phase_shift_axis0_s0_3():
    state = np.arange(4).reshape(2, 2).astype(complex)
    out = _phase_shift(state, axis=0, phase_factor=-1)
    expected = np.stack([state[0], -state[1]], axis=0)
    assert np.allclose(out, expected)

def test_phase_shift_axis1_s0_4():
    state = np.arange(4).reshape(2, 2).astype(complex)
    out = _phase_shift(state, axis=1, phase_factor=1j)
    expected = np.stack([state[:, 0], 1j * state[:, 1]], axis=1)
    assert np.allclose(out, expected)

def test_get_num_wires_unbatched_s0_5():
    state = np.zeros((2, 2, 2, 2))
    assert _get_num_wires(state, False) == 2

def test_get_num_wires_batched_s0_6():
    state = np.zeros((3, 2, 2, 2, 2))
    assert _get_num_wires(state, True) == 2

def test_get_num_wires_1qubit_s0_7():
    state = np.zeros((2, 2))
    assert _get_num_wires(state, False) == 1

def test_apply_operation_einsum_paulix_s0_8():
    state = _random_dm(1)
    op = qml.X(0)
    out = apply_operation_einsum(op, state)
    expected = _apply_matrix_dm(np.array([[0, 1], [1, 0]], dtype=complex), state, [0], 1)
    assert np.allclose(out, expected)

def test_apply_operation_einsum_pauliz_s0_9():
    state = _random_dm(1)
    op = qml.Z(0)
    out = apply_operation_einsum(op, state)
    expected = _apply_matrix_dm(np.diag([1, -1]).astype(complex), state, [0], 1)
    assert np.allclose(out, expected)

def test_apply_operation_einsum_cnot_s0_10():
    state = _random_dm(2)
    op = qml.CNOT([0, 1])
    out = apply_operation_einsum(op, state)
    expected = _apply_matrix_dm(op.matrix(), state, [0, 1], 2)
    assert np.allclose(out, expected)

def test_apply_operation_einsum_channel_s0_11():
    state = _random_dm(1)
    op = qml.AmplitudeDamping(0.3, wires=0)
    out = apply_operation_einsum(op, state)
    assert np.isclose(np.trace(out.reshape(2, 2)), 1.0)
    m = out.reshape(2, 2)
    assert np.allclose(m, m.conj().T)

def test_apply_operation_tensordot_paulix_s0_12():
    state = _random_dm(1)
    op = qml.X(0)
    out = apply_operation_tensordot(op, state)
    expected = _apply_matrix_dm(np.array([[0, 1], [1, 0]], dtype=complex), state, [0], 1)
    assert np.allclose(out, expected)

def test_apply_operation_tensordot_cnot_s0_13():
    state = _random_dm(2)
    op = qml.CNOT([0, 1])
    out = apply_operation_tensordot(op, state)
    expected = _apply_matrix_dm(op.matrix(), state, [0, 1], 2)
    assert np.allclose(out, expected)

def test_apply_operation_tensordot_channel_s0_14():
    state = _random_dm(1)
    op = qml.DepolarizingChannel(0.2, wires=0)
    out = apply_operation_tensordot(op, state)
    assert np.isclose(np.trace(out.reshape(2, 2)), 1.0)

def test_apply_operation_tensordot_matches_einsum_s0_15():
    state = _random_dm(2)
    op = qml.CZ([0, 1])
    a = apply_operation_einsum(op, state)
    b = apply_operation_tensordot(op, state)
    assert np.allclose(a, b)

def test_apply_operation_identity_s0_16():
    state = _random_dm(1)
    out = apply_operation(qml.Identity(0), state)
    assert np.allclose(out, state)

def test_apply_operation_global_phase_s0_17():
    state = _random_dm(1)
    op = qml.GlobalPhase(0.5, wires=0)
    out = apply_operation(op, state)
    assert np.allclose(out, state)

def test_apply_operation_paulix_dispatch_s0_18():
    state = _random_dm(1)
    out = apply_operation(qml.X(0), state)
    expected = _apply_matrix_dm(np.array([[0, 1], [1, 0]], dtype=complex), state, [0], 1)
    assert np.allclose(out, expected)

def test_apply_operation_pauliz_dispatch_s0_19():
    state = _random_dm(1)
    out = apply_operation(qml.Z(0), state)
    expected = _apply_matrix_dm(np.diag([1, -1]).astype(complex), state, [0], 1)
    assert np.allclose(out, expected)

def test_apply_operation_T_s0_20():
    state = _random_dm(1)
    out = apply_operation(qml.T(0), state)
    expected = _apply_matrix_dm(np.diag([1, np.exp(1j * np.pi / 4)]).astype(complex), state, [0], 1)
    assert np.allclose(out, expected)

def test_apply_operation_S_s0_21():
    state = _random_dm(1)
    out = apply_operation(qml.S(0), state)
    expected = _apply_matrix_dm(np.diag([1, 1j]).astype(complex), state, [0], 1)
    assert np.allclose(out, expected)

def test_apply_operation_phaseshift_s0_22():
    state = _random_dm(1)
    phi = 0.7
    out = apply_operation(qml.PhaseShift(phi, wires=0), state)
    expected = _apply_matrix_dm(np.diag([1, np.exp(1j * phi)]).astype(complex), state, [0], 1)
    assert np.allclose(out, expected)

def test_apply_operation_phaseshift_batched_params_s0_23():
    state = _random_dm(1)
    params = np.array([0.1, 0.5, 1.2])
    op = qml.PhaseShift(params, wires=0)
    out = apply_operation(op, state)
    assert out.shape[0] == 3
    for i, p in enumerate(params):
        expected = _apply_matrix_dm(np.diag([1, np.exp(1j * p)]).astype(complex), state, [0], 1)
        assert np.allclose(out[i], expected)

def test_apply_operation_cnot_dispatch_s0_24():
    state = _random_dm(2)
    out = apply_operation(qml.CNOT([0, 1]), state)
    expected = _apply_matrix_dm(qml.CNOT([0, 1]).matrix(), state, [0, 1], 2)
    assert np.allclose(out, expected)

def test_apply_operation_swap_s0_25():
    state = _random_dm(2)
    out = apply_operation(qml.SWAP([0, 1]), state)
    expected = _apply_matrix_dm(qml.SWAP([0, 1]).matrix(), state, [0, 1], 2)
    assert np.allclose(out, expected)

def test_apply_operation_toffoli_s0_26():
    state = _random_dm(3)
    out = apply_operation(qml.Toffoli([0, 1, 2]), state)
    expected = _apply_matrix_dm(qml.Toffoli([0, 1, 2]).matrix(), state, [0, 1, 2], 3)
    assert np.allclose(out, expected)

def test_apply_operation_cz_s0_27():
    state = _random_dm(2)
    out = apply_operation(qml.CZ([0, 1]), state)
    expected = _apply_matrix_dm(qml.CZ([0, 1]).matrix(), state, [0, 1], 2)
    assert np.allclose(out, expected)

def test_apply_operation_grover_small_s0_28():
    state = _random_dm(2)
    op = qml.GroverOperator(wires=[0, 1])
    out = apply_operation(op, state)
    expected = _apply_matrix_dm(op.matrix(), state, [0, 1], 2)
    assert np.allclose(out, expected)

def test_apply_operation_batched_state_s0_29():
    state = _random_dm_batched(1, 3)
    out = apply_operation(qml.X(0), state, is_state_batched=True)
    assert out.shape == state.shape
    for i in range(3):
        expected = _apply_matrix_dm(np.array([[0, 1], [1, 0]], dtype=complex), state[i], [0], 1)
        assert np.allclose(out[i], expected)

def test_apply_diagonal_unitary_pauliz_s0_30():
    state = _random_dm(1)
    out = apply_diagonal_unitary(qml.Z(0), state)
    expected = _apply_matrix_dm(np.diag([1, -1]).astype(complex), state, [0], 1)
    assert np.allclose(out, expected)

def test_apply_diagonal_unitary_rz_s0_31():
    state = _random_dm(1)
    phi = 0.3
    op = qml.RZ(phi, wires=0)
    out = apply_diagonal_unitary(op, state)
    expected = _apply_matrix_dm(op.matrix(), state, [0], 1)
    assert np.allclose(out, expected)

def test_apply_diagonal_unitary_batched_s0_32():
    state = _random_dm(1)
    params = np.array([0.1, 0.4])
    op = qml.RZ(params, wires=0)
    out = apply_diagonal_unitary(op, state)
    assert out.shape[0] == 2
    for i, p in enumerate(params):
        expected = _apply_matrix_dm(qml.RZ(p, wires=0).matrix(), state, [0], 1)
        assert np.allclose(out[i], expected)

def test_apply_symmetric_real_op_cnot_s0_33():
    state = _random_dm(2)
    out = apply_symmetric_real_op(qml.CNOT([0, 1]), state)
    expected = _apply_matrix_dm(qml.CNOT([0, 1]).matrix(), state, [0, 1], 2)
    assert np.allclose(out, expected)

def test_apply_symmetric_real_op_swap_s0_34():
    state = _random_dm(2)
    out = apply_symmetric_real_op(qml.SWAP([0, 1]), state)
    expected = _apply_matrix_dm(qml.SWAP([0, 1]).matrix(), state, [0, 1], 2)
    assert np.allclose(out, expected)

def test_apply_grover_small_matches_matrix_s0_35():
    state = _random_dm(2)
    op = qml.GroverOperator(wires=[0, 1])
    out = apply_grover(op, state)
    expected = _apply_matrix_dm(op.matrix(), state, [0, 1], 2)
    assert np.allclose(out, expected)

def test_apply_density_matrix_full_replacement_s0_36():
    state = _random_dm(1)
    new_dm = np.array([[0.7, 0.1], [0.1, 0.3]], dtype=complex)
    op = qml.QubitDensityMatrix(new_dm, wires=0)
    out = apply_operation(op, state)
    assert np.allclose(out.reshape(2, 2), new_dm)

def test_apply_density_matrix_batched_s0_37():
    state = _random_dm_batched(1, 2)
    new_dm = np.array([[0.5, 0.1], [0.1, 0.5]], dtype=complex)
    op = qml.QubitDensityMatrix(new_dm, wires=0)
    out = apply_operation(op, state, is_state_batched=True)
    assert out.shape[0] == 2
    for i in range(2):
        assert np.allclose(out[i].reshape(2, 2), new_dm)

def test_reorder_after_kron_identity_s0_38():
    rho = _random_dm(2)
    out = reorder_after_kron(rho, [0, 1], [], False)
    assert np.allclose(out, rho)

def test_reorder_after_kron_swap_s0_39():
    rho = _random_dm(2)
    out = reorder_after_kron(rho, [1, 0], [], False)
    m = rho.reshape(4, 4)
    expected = m.reshape(2, 2, 2, 2).transpose(1, 0, 3, 2).reshape(4, 4)
    assert np.allclose(out.reshape(4, 4), expected)

def test_apply_snapshot_no_debugger_s0_40():
    state = _random_dm(1)
    op = qml.Snapshot()
    out = apply_snapshot(op, state)
    assert np.allclose(out, state)

def test_get_dagger_symmetric_real_op_s0_41():
    op = qml.CNOT([0, 1])
    dagger = _get_dagger_symmetric_real_op(op, 2)
    assert list(dagger.wires) == [2, 3]

@pytest.mark.parametrize('op', [qml.X(0), qml.Y(0), qml.Z(0), qml.Hadamard(0), qml.S(0), qml.T(0), qml.PhaseShift(0.3, wires=0)])
def test_trace_preservation_single_qubit_s0_42(op):
    state = _random_dm(1)
    out = apply_operation(op, state)
    assert np.isclose(np.trace(out.reshape(2, 2)), 1.0)

@pytest.mark.parametrize('op', [qml.CNOT([0, 1]), qml.CZ([0, 1]), qml.SWAP([0, 1])])
def test_trace_preservation_two_qubit_s0_43(op):
    state = _random_dm(2)
    out = apply_operation(op, state)
    assert np.isclose(np.trace(out.reshape(4, 4)), 1.0)

def test_hermiticity_preservation_s0_44():
    state = _random_dm(2)
    out = apply_operation(qml.CNOT([0, 1]), state)
    m = out.reshape(4, 4)
    assert np.allclose(m, m.conj().T)

def test_positivity_preservation_s0_45():
    state = _random_dm(2)
    out = apply_operation(qml.Hadamard(0), state)
    m = out.reshape(4, 4)
    eigvals = np.linalg.eigvalsh(m)
    assert np.all(eigvals > -1e-10)

# === Segment 1 ===
import numpy as np
import pennylane as qml
from pennylane.devices.qubit_mixed.apply_operation import _conjugate_state_with, apply_operation, apply_snapshot

def _random_dm_s1(n):
    """Create a random density matrix on n wires."""
    dim = 2 ** n
    A = np.random.randn(dim, dim) + 1j * np.random.randn(dim, dim)
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return rho.reshape([2] * (2 * n))

def test_apply_density_matrix_partial_s1_1():
    state = _random_dm_s1(2)
    new_dm = np.array([[0.6, 0.2], [0.2, 0.4]], dtype=complex)
    op = qml.QubitDensityMatrix(new_dm, wires=1)
    out = apply_operation(op, state)
    assert np.isclose(np.trace(out.reshape(4, 4)), 1.0)
    m = out.reshape(4, 4)
    assert np.allclose(m, m.conj().T)
    pt = qml.math.partial_trace(out.reshape(4, 4), indices=[0])
    assert np.allclose(pt, new_dm)

def test_apply_snapshot_with_debugger_s1_2():
    state = _random_dm_s1(1)
    op = qml.Snapshot(tag='mysnap')
    out = apply_snapshot(op, state)
    assert np.allclose(out, state)

# === Segment 2 ===
import numpy as np
import pytest
import pennylane as qml
from pennylane import math
from pennylane.devices.qubit_mixed.apply_operation import apply_operation, apply_operation_einsum, apply_operation_tensordot, apply_diagonal_unitary, apply_symmetric_real_op, apply_grover, apply_density_matrix, apply_identity, apply_global_phase, apply_paulix, apply_pauliz, apply_T, apply_S, apply_phaseshift, apply_snapshot, reorder_after_kron

def _random_dm_s2(num_wires, seed=42):
    rng = np.random.default_rng(seed)
    dim = 2 ** num_wires
    a = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    rho = a @ a.conj().T
    rho = rho / np.trace(rho)
    return rho.reshape([2] * (2 * num_wires))

def _random_dm_batched_s2(num_wires, batch, seed=42):
    return np.stack([_random_dm_s2(num_wires, seed + i) for i in range(batch)])

class _FakeDebugger:

    def __init__(self, active=True):
        self.active = active
        self.snapshots = {}

def test_apply_snapshot_inactive_debugger_returns_state_unchanged_s2_1():
    state = _random_dm_s2(1, seed=1)
    op = qml.Snapshot()
    dbg = _FakeDebugger(active=False)
    out = apply_snapshot(op, state, debugger=dbg)
    assert np.allclose(out, state)
    assert dbg.snapshots == {}

def test_apply_snapshot_no_debugger_returns_state_unchanged_s2_2():
    state = _random_dm_s2(1, seed=2)
    op = qml.Snapshot()
    out = apply_snapshot(op, state, debugger=None)
    assert np.allclose(out, state)

def test_apply_snapshot_state_measurement_no_shots_s2_3():
    """StateMP measurement with shots=None -> uses measure()."""
    state = _random_dm_s2(1, seed=3)
    op = qml.Snapshot(measurement=qml.state())
    dbg = _FakeDebugger(active=True)
    out = apply_snapshot(op, state, debugger=dbg)
    assert np.allclose(out, state)
    assert len(dbg.snapshots) == 1
    snap = dbg.snapshots[0]
    assert np.allclose(snap, state)

def test_apply_snapshot_state_measurement_with_tag_s2_4():
    state = _random_dm_s2(1, seed=4)
    op = qml.Snapshot(measurement=qml.state(), tag='my_tag')
    dbg = _FakeDebugger(active=True)
    out = apply_snapshot(op, state, debugger=dbg)
    assert np.allclose(out, state)
    assert 'my_tag' in dbg.snapshots
    assert np.allclose(dbg.snapshots['my_tag'], state)

def test_apply_snapshot_explicit_shots_uses_measure_with_samples_s2_5():
    """Non-state measurement with explicit shots -> measure_with_samples."""
    state = _random_dm_s2(1, seed=6)
    op = qml.Snapshot(measurement=qml.expval(qml.PauliZ(0)), shots=200)
    dbg = _FakeDebugger(active=True)
    out = apply_snapshot(op, state, debugger=dbg, rng=np.random.default_rng(11))
    assert np.allclose(out, state)
    assert len(dbg.snapshots) == 1
    val = float(np.real(dbg.snapshots[0]))
    assert -1.0 - 1e-06 <= val <= 1.0 + 1e-06

def test_apply_snapshot_explicit_shots_with_tag_s2_6():
    state = _random_dm_s2(1, seed=7)
    op = qml.Snapshot(measurement=qml.expval(qml.PauliZ(0)), shots=100, tag='tagged')
    dbg = _FakeDebugger(active=True)
    out = apply_snapshot(op, state, debugger=dbg, rng=np.random.default_rng(13))
    assert np.allclose(out, state)
    assert 'tagged' in dbg.snapshots

def test_apply_snapshot_no_measurement_with_shots_s2_7():
    """measurement=None with shots -> measure_with_samples path."""
    state = _random_dm_s2(1, seed=8)
    op = qml.Snapshot(shots=50)
    dbg = _FakeDebugger(active=True)
    out = apply_snapshot(op, state, debugger=dbg, rng=np.random.default_rng(17))
    assert np.allclose(out, state)
    assert len(dbg.snapshots) == 1

def test_apply_density_matrix_full_system_replaces_state_s2_8():
    """QubitDensityMatrix covering all wires returns the provided matrix."""
    rho = _random_dm_s2(1, seed=20)
    op = qml.QubitDensityMatrix(rho, wires=[0])
    state = _random_dm_s2(1, seed=21)
    out = apply_density_matrix(op, state)
    assert np.allclose(out, rho)

def test_apply_density_matrix_full_system_batched_s2_9():
    """Batched state with full-system QubitDensityMatrix broadcasts."""
    rho = _random_dm_s2(1, seed=22)
    op = qml.QubitDensityMatrix(rho, wires=[0])
    state = _random_dm_batched_s2(1, 3, seed=23)
    out = apply_density_matrix(op, state, is_state_batched=True)
    assert out.shape == state.shape
    for i in range(3):
        assert np.allclose(out[i], rho)

def test_apply_density_matrix_partial_system_s2_10():
    """QubitDensityMatrix on subset of wires -> partial trace + kron."""
    rho_new = _random_dm_s2(1, seed=30)
    op = qml.QubitDensityMatrix(rho_new, wires=[1])
    state = _random_dm_s2(2, seed=31)
    out = apply_density_matrix(op, state)
    assert out.shape == state.shape
    out_mat = out.reshape(4, 4)
    assert np.isclose(np.trace(out_mat), 1.0, atol=1e-08)
    assert np.allclose(out_mat, out_mat.conj().T, atol=1e-08)
    eigvals = np.linalg.eigvalsh(out_mat)
    assert np.all(eigvals > -1e-08)

def test_apply_density_matrix_partial_system_batched_s2_11():
    """Batched state with partial QubitDensityMatrix."""
    rho_new = _random_dm_s2(1, seed=40)
    op = qml.QubitDensityMatrix(rho_new, wires=[1])
    state = _random_dm_batched_s2(2, 2, seed=41)
    out = apply_density_matrix(op, state, is_state_batched=True)
    assert out.shape == state.shape
    for i in range(2):
        out_mat = out[i].reshape(4, 4)
        assert np.isclose(np.trace(out_mat), 1.0, atol=1e-08)
        assert np.allclose(out_mat, out_mat.conj().T, atol=1e-08)

def test_apply_density_matrix_partial_system_wire0_s2_12():
    """Partial update on wire 0 (complement wire 1)."""
    rho_new = _random_dm_s2(1, seed=50)
    op = qml.QubitDensityMatrix(rho_new, wires=[0])
    state = _random_dm_s2(2, seed=51)
    out = apply_density_matrix(op, state)
    assert out.shape == state.shape
    out_mat = out.reshape(4, 4)
    assert np.isclose(np.trace(out_mat), 1.0, atol=1e-08)
    assert np.allclose(out_mat, out_mat.conj().T, atol=1e-08)

def test_apply_phaseshift_single_wire_s2_13():
    """PhaseShift on a single-qubit density matrix."""
    state = _random_dm_s2(1, seed=60)
    op = qml.PhaseShift(0.7, wires=[0])
    out = apply_phaseshift(op, state)
    assert out.shape == state.shape
    out_mat = out.reshape(2, 2)
    assert np.isclose(np.trace(out_mat), 1.0, atol=1e-08)
    assert np.allclose(out_mat, out_mat.conj().T, atol=1e-08)
    U = np.diag([1.0, np.exp(1j * 0.7)])
    ref = U @ state.reshape(2, 2) @ U.conj().T
    assert np.allclose(out_mat, ref, atol=1e-08)

def test_apply_phaseshift_two_wires_s2_14():
    state = _random_dm_s2(2, seed=61)
    op = qml.PhaseShift(0.3, wires=[1])
    out = apply_phaseshift(op, state)
    assert out.shape == state.shape
    out_mat = out.reshape(4, 4)
    assert np.isclose(np.trace(out_mat), 1.0, atol=1e-08)
    assert np.allclose(out_mat, out_mat.conj().T, atol=1e-08)

def test_apply_phaseshift_batched_state_s2_15():
    state = _random_dm_batched_s2(1, 3, seed=62)
    op = qml.PhaseShift(0.5, wires=[0])
    out = apply_phaseshift(op, state, is_state_batched=True)
    assert out.shape == state.shape
    for i in range(3):
        out_mat = out[i].reshape(2, 2)
        assert np.isclose(np.trace(out_mat), 1.0, atol=1e-08)

def test_apply_phaseshift_batched_op_batched_state_s2_16():
    """Batched op parameters with batched state (line 518)."""
    state = _random_dm_batched_s2(1, 3, seed=63)
    op = qml.PhaseShift(np.array([0.1, 0.2, 0.3]), wires=[0])
    out = apply_phaseshift(op, state, is_state_batched=True)
    assert out.shape == state.shape
    for i in range(3):
        out_mat = out[i].reshape(2, 2)
        assert np.isclose(np.trace(out_mat), 1.0, atol=1e-08)
        U = np.diag([1.0, np.exp(1j * [0.1, 0.2, 0.3][i])])
        ref = U @ state[i].reshape(2, 2) @ U.conj().T
        assert np.allclose(out_mat, ref, atol=1e-08)

def test_apply_phaseshift_batched_op_unbatched_state_s2_17():
    """Batched op parameters with unbatched state (lines 520-527)."""
    state = _random_dm_s2(1, seed=64)
    op = qml.PhaseShift(np.array([0.1, 0.2, 0.3]), wires=[0])
    out = apply_phaseshift(op, state, is_state_batched=False)
    assert out.shape[0] == 3
    for i in range(3):
        out_mat = out[i].reshape(2, 2)
        assert np.isclose(np.trace(out_mat), 1.0, atol=1e-08)
        U = np.diag([1.0, np.exp(1j * [0.1, 0.2, 0.3][i])])
        ref = U @ state.reshape(2, 2) @ U.conj().T
        assert np.allclose(out_mat, ref, atol=1e-08)

def test_apply_phaseshift_zero_phase_is_identity_s2_18():
    state = _random_dm_s2(1, seed=65)
    op = qml.PhaseShift(0.0, wires=[0])
    out = apply_phaseshift(op, state)
    assert np.allclose(out, state, atol=1e-08)

def test_apply_phaseshift_pi_phase_s2_19():
    state = _random_dm_s2(1, seed=66)
    op = qml.PhaseShift(np.pi, wires=[0])
    out = apply_phaseshift(op, state)
    out_mat = out.reshape(2, 2)
    U = np.diag([1.0, -1.0])
    ref = U @ state.reshape(2, 2) @ U.conj().T
    assert np.allclose(out_mat, ref, atol=1e-08)

# === Segment 3 ===
import numpy as np
import pytest
import pennylane as qml
from pennylane import math
from pennylane.devices.qubit_mixed.apply_operation import apply_symmetric_real_op, apply_grover, apply_phaseshift, apply_operation_tensordot, TENSORDOT_STATE_NDIM_PERF_THRESHOLD

def _random_dm_s3(num_wires, seed=42):
    rng = np.random.default_rng(seed)
    dim = 2 ** num_wires
    a = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    rho = a @ a.conj().T
    rho = rho / np.trace(rho)
    return rho.reshape([2] * (2 * num_wires))

def _random_dm_batched_s3(num_wires, batch, seed=42):
    return np.stack([_random_dm_s3(num_wires, seed + i) for i in range(batch)])

def _apply_matrix_dm_s3(mat, state, wires, num_wires):
    dim = 2 ** num_wires
    op_full = qml.matrix(qml.QubitUnitary(mat, wires=wires), wire_order=range(num_wires))
    rho = state.reshape(dim, dim)
    out = op_full @ rho @ op_full.conj().T
    return out.reshape([2] * (2 * num_wires))

def test_apply_symmetric_real_op_multicontrolledx_9_wires_s3_1():
    num_wires = 9
    state = _random_dm_s3(num_wires, seed=2)
    op = qml.MultiControlledX(wires=list(range(num_wires)))
    assert len(op.wires) >= TENSORDOT_STATE_NDIM_PERF_THRESHOLD
    out = apply_symmetric_real_op(op, state, is_state_batched=False)
    ref = _apply_matrix_dm_s3(qml.matrix(op), state, op.wires, num_wires)
    assert np.allclose(out, ref, atol=1e-10)

def test_apply_symmetric_real_op_multicontrolledx_8_wires_batched_s3_2():
    num_wires = 8
    batch = 2
    state = _random_dm_batched_s3(num_wires, batch, seed=3)
    op = qml.MultiControlledX(wires=list(range(num_wires)))
    out = apply_symmetric_real_op(op, state, is_state_batched=True)
    assert out.shape == state.shape
    for b in range(batch):
        ref = _apply_matrix_dm_s3(qml.matrix(op), state[b], op.wires, num_wires)
        assert np.allclose(out[b], ref, atol=1e-10)

def test_apply_symmetric_real_op_multicontrolledx_8_wires_preserves_purity_s3_3():
    num_wires = 8
    state = _random_dm_s3(num_wires, seed=4)
    op = qml.MultiControlledX(wires=list(range(num_wires)))
    out = apply_symmetric_real_op(op, state, is_state_batched=False)
    dim = 2 ** num_wires
    rho_in = state.reshape(dim, dim)
    rho_out = out.reshape(dim, dim)
    assert np.isclose(np.trace(rho_in @ rho_in), np.trace(rho_out @ rho_out), atol=1e-10)

def test_apply_grover_9_wires_s3_4():
    num_wires = 9
    state = _random_dm_s3(num_wires, seed=11)
    op = qml.GroverOperator(wires=list(range(num_wires)))
    out = apply_grover(op, state, is_state_batched=False)
    ref = _apply_matrix_dm_s3(qml.matrix(op), state, op.wires, num_wires)
    assert np.allclose(out, ref, atol=1e-10)

def test_apply_grover_8_wires_batched_s3_5():
    num_wires = 8
    batch = 2
    state = _random_dm_batched_s3(num_wires, batch, seed=12)
    op = qml.GroverOperator(wires=list(range(num_wires)))
    out = apply_grover(op, state, is_state_batched=True)
    assert out.shape == state.shape
    for b in range(batch):
        ref = _apply_matrix_dm_s3(qml.matrix(op), state[b], op.wires, num_wires)
        assert np.allclose(out[b], ref, atol=1e-10)

def test_apply_grover_8_wires_preserves_purity_s3_6():
    num_wires = 8
    state = _random_dm_s3(num_wires, seed=13)
    op = qml.GroverOperator(wires=list(range(num_wires)))
    out = apply_grover(op, state, is_state_batched=False)
    dim = 2 ** num_wires
    rho_in = state.reshape(dim, dim)
    rho_out = out.reshape(dim, dim)
    assert np.isclose(np.trace(rho_in @ rho_in), np.trace(rho_out @ rho_out), atol=1e-10)
