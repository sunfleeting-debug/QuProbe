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

# === Segment 4 ===
import numpy as np
import pytest
import pennylane as qml
from pennylane import math
from pennylane.devices.qubit_mixed.apply_operation import apply_operation, apply_operation_einsum, apply_operation_tensordot, apply_diagonal_unitary, apply_symmetric_real_op, apply_grover, apply_density_matrix, apply_identity, apply_global_phase, apply_paulix, apply_pauliz, apply_T, apply_S, apply_phaseshift, apply_snapshot, reorder_after_kron, _get_slice, _phase_shift, _get_num_wires, _conjugate_state_with, _get_dagger_symmetric_real_op

def _rand_dm(d, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    return rho / np.trace(rho)

def _rand_unitary(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def test_qsc_r1_get_slice_basic_s4_1():
    res = _get_slice(1, 1, 3)
    assert isinstance(res, tuple)
    assert len(res) == 3
    assert res[0] == slice(None)
    assert res[1] == 1
    assert res[2] == slice(None)

def test_qsc_r1_get_slice_axis0_s4_2():
    res = _get_slice(0, 0, 2)
    assert res == (0, slice(None))

def test_qsc_r1_get_slice_axis_last_s4_3():
    res = _get_slice(2, 3, 4)
    assert res == (slice(None), slice(None), slice(None), 2)

def test_qsc_r1_phase_shift_default_factor_s4_4():
    state = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=complex)
    res = _phase_shift(state, axis=0)
    expected = np.array([[1.0, 2.0], [-3.0, -4.0]], dtype=complex)
    np.testing.assert_allclose(res, expected, rtol=1e-12, atol=1e-12)

def test_qsc_r1_phase_shift_complex_factor_s4_5():
    state = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=complex)
    factor = np.exp(0.25j * np.pi)
    res = _phase_shift(state, axis=0, phase_factor=factor)
    expected = np.array([[1.0, 2.0], [3.0 * factor, 4.0 * factor]], dtype=complex)
    np.testing.assert_allclose(res, expected, rtol=1e-12, atol=1e-12)

def test_qsc_r1_phase_shift_axis1_s4_6():
    state = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=complex)
    res = _phase_shift(state, axis=1, phase_factor=1j)
    expected = np.array([[1.0, 2j], [3.0, 4j]], dtype=complex)
    np.testing.assert_allclose(res, expected, rtol=1e-12, atol=1e-12)

def test_qsc_r1_get_num_wires_2qubit_s4_7():
    state = np.zeros((2, 2, 2, 2), dtype=complex)
    assert _get_num_wires(state, False) == 2

def test_qsc_r1_get_num_wires_1qubit_s4_8():
    state = np.zeros((2, 2), dtype=complex)
    assert _get_num_wires(state, False) == 1

def test_qsc_r1_get_num_wires_batched_s4_9():
    state = np.zeros((3, 2, 2), dtype=complex)
    assert _get_num_wires(state, True) == 1

def test_qsc_r1_get_dagger_symmetric_real_op_cnot_s4_10():
    op = qml.CNOT(wires=[0, 1])
    op_dag = _get_dagger_symmetric_real_op(op, 2)
    assert list(op_dag.wires) == [2, 3]
    np.testing.assert_allclose(op_dag.matrix(), op.matrix(), rtol=1e-12, atol=1e-12)

def test_qsc_r1_get_dagger_symmetric_real_op_swap_s4_11():
    op = qml.SWAP(wires=[0, 1])
    op_dag = _get_dagger_symmetric_real_op(op, 3)
    assert list(op_dag.wires) == [3, 4]

def test_qsc_r1_apply_identity_returns_same_s4_12():
    rho = _rand_dm(2, seed=3).reshape(2, 2)
    op = qml.Identity(0)
    res = apply_identity(op, rho)
    np.testing.assert_allclose(res, rho, rtol=1e-12, atol=1e-12)

def test_qsc_r1_apply_global_phase_complex_s4_13():
    rho = _rand_dm(2, seed=4).reshape(2, 2)
    phi = 0.37
    op = qml.GlobalPhase(phi)
    res = apply_global_phase(op, rho)
    np.testing.assert_allclose(res, rho, rtol=1e-10, atol=1e-10)

def test_qsc_r1_apply_paulix_1qubit_s4_14():
    rho = _rand_dm(2, seed=5).reshape(2, 2)
    op = qml.X(0)
    res = apply_paulix(op, rho)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    expected = X @ rho @ X
    np.testing.assert_allclose(res, expected, rtol=1e-10, atol=1e-10)

def test_qsc_r1_apply_paulix_2qubit_wire0_s4_15():
    rho = _rand_dm(4, seed=6).reshape(2, 2, 2, 2)
    op = qml.X(0)
    res = apply_paulix(op, rho)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    X0 = np.kron(X, np.eye(2))
    expected = X0 @ rho.reshape(4, 4) @ X0
    np.testing.assert_allclose(res.reshape(4, 4), expected, rtol=1e-10, atol=1e-10)

def test_qsc_r1_apply_paulix_2qubit_wire1_s4_16():
    rho = _rand_dm(4, seed=7).reshape(2, 2, 2, 2)
    op = qml.X(1)
    res = apply_paulix(op, rho)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    X1 = np.kron(np.eye(2), X)
    expected = X1 @ rho.reshape(4, 4) @ X1
    np.testing.assert_allclose(res.reshape(4, 4), expected, rtol=1e-10, atol=1e-10)

def test_qsc_r1_apply_pauliz_1qubit_s4_17():
    rho = _rand_dm(2, seed=8).reshape(2, 2)
    op = qml.Z(0)
    res = apply_pauliz(op, rho)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    expected = Z @ rho @ Z
    np.testing.assert_allclose(res, expected, rtol=1e-10, atol=1e-10)

def test_qsc_r1_apply_pauliz_2qubit_wire1_s4_18():
    rho = _rand_dm(4, seed=9).reshape(2, 2, 2, 2)
    op = qml.Z(1)
    res = apply_pauliz(op, rho)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    Z1 = np.kron(np.eye(2), Z)
    expected = Z1 @ rho.reshape(4, 4) @ Z1
    np.testing.assert_allclose(res.reshape(4, 4), expected, rtol=1e-10, atol=1e-10)

def test_qsc_r1_apply_T_1qubit_s4_19():
    rho = _rand_dm(2, seed=10).reshape(2, 2)
    op = qml.T(0)
    res = apply_T(op, rho)
    T = np.array([[1, 0], [0, np.exp(1j * np.pi / 4)]], dtype=complex)
    expected = T @ rho @ T.conj().T
    np.testing.assert_allclose(res, expected, rtol=1e-10, atol=1e-10)

def test_qsc_r1_apply_T_2qubit_wire0_s4_20():
    rho = _rand_dm(4, seed=11).reshape(2, 2, 2, 2)
    op = qml.T(0)
    res = apply_T(op, rho)
    T = np.array([[1, 0], [0, np.exp(1j * np.pi / 4)]], dtype=complex)
    T0 = np.kron(T, np.eye(2))
    expected = T0 @ rho.reshape(4, 4) @ T0.conj().T
    np.testing.assert_allclose(res.reshape(4, 4), expected, rtol=1e-10, atol=1e-10)

def test_qsc_r1_apply_S_1qubit_s4_21():
    rho = _rand_dm(2, seed=12).reshape(2, 2)
    op = qml.S(0)
    res = apply_S(op, rho)
    S = np.array([[1, 0], [0, 1j]], dtype=complex)
    expected = S @ rho @ S.conj().T
    np.testing.assert_allclose(res, expected, rtol=1e-10, atol=1e-10)

def test_qsc_r1_apply_S_2qubit_wire1_s4_22():
    rho = _rand_dm(4, seed=13).reshape(2, 2, 2, 2)
    op = qml.S(1)
    res = apply_S(op, rho)
    S = np.array([[1, 0], [0, 1j]], dtype=complex)
    S1 = np.kron(np.eye(2), S)
    expected = S1 @ rho.reshape(4, 4) @ S1.conj().T
    np.testing.assert_allclose(res.reshape(4, 4), expected, rtol=1e-10, atol=1e-10)

def test_qsc_r1_apply_phaseshift_complex_angle_s4_23():
    rho = _rand_dm(2, seed=14).reshape(2, 2)
    phi = 0.73
    op = qml.PhaseShift(phi, wires=0)
    res = apply_phaseshift(op, rho)
    P = np.array([[1, 0], [0, np.exp(1j * phi)]], dtype=complex)
    expected = P @ rho @ P.conj().T
    np.testing.assert_allclose(res, expected, rtol=1e-10, atol=1e-10)

def test_qsc_r1_apply_phaseshift_2qubit_wire0_s4_24():
    rho = _rand_dm(4, seed=15).reshape(2, 2, 2, 2)
    phi = 0.37
    op = qml.PhaseShift(phi, wires=0)
    res = apply_phaseshift(op, rho)
    P = np.array([[1, 0], [0, np.exp(1j * phi)]], dtype=complex)
    P0 = np.kron(P, np.eye(2))
    expected = P0 @ rho.reshape(4, 4) @ P0.conj().T
    np.testing.assert_allclose(res.reshape(4, 4), expected, rtol=1e-10, atol=1e-10)

def test_qsc_r1_apply_diagonal_unitary_cz_s4_25():
    rho = _rand_dm(4, seed=16).reshape(2, 2, 2, 2)
    op = qml.CZ(wires=[0, 1])
    res = apply_diagonal_unitary(op, rho)
    CZ = np.diag([1, 1, 1, -1]).astype(complex)
    expected = CZ @ rho.reshape(4, 4) @ CZ.conj().T
    np.testing.assert_allclose(res.reshape(4, 4), expected, rtol=1e-10, atol=1e-10)

def test_qsc_r1_apply_diagonal_unitary_phase_shift_s4_26():
    rho = _rand_dm(2, seed=17).reshape(2, 2)
    phi = 0.5
    op = qml.PhaseShift(phi, wires=0)
    res = apply_diagonal_unitary(op, rho)
    P = np.diag([1, np.exp(1j * phi)]).astype(complex)
    expected = P @ rho @ P.conj().T
    np.testing.assert_allclose(res, expected, rtol=1e-10, atol=1e-10)

def test_qsc_r1_apply_operation_einsum_paulix_s4_27():
    rho = _rand_dm(2, seed=18).reshape(2, 2)
    op = qml.X(0)
    res = apply_operation_einsum(op, rho)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    expected = X @ rho @ X
    np.testing.assert_allclose(res, expected, rtol=1e-10, atol=1e-10)

def test_qsc_r1_apply_operation_einsum_cnot_s4_28():
    rho = _rand_dm(4, seed=19).reshape(2, 2, 2, 2)
    op = qml.CNOT(wires=[0, 1])
    res = apply_operation_einsum(op, rho)
    CNOT = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)
    expected = CNOT @ rho.reshape(4, 4) @ CNOT.conj().T
    np.testing.assert_allclose(res.reshape(4, 4), expected, rtol=1e-10, atol=1e-10)

def test_qsc_r1_apply_operation_einsum_channel_s4_29():
    rho = _rand_dm(2, seed=20).reshape(2, 2)
    K0 = np.array([[1, 0], [0, np.sqrt(0.7)]], dtype=complex)
    K1 = np.array([[0, np.sqrt(0.3)], [0, 0]], dtype=complex)
    op = qml.AmplitudeDamping(0.3, wires=0)
    res = apply_operation_einsum(op, rho)
    expected = K0 @ rho @ K0.conj().T + K1 @ rho @ K1.conj().T
    np.testing.assert_allclose(res, expected, rtol=1e-10, atol=1e-10)

def test_qsc_r1_apply_operation_tensordot_paulix_s4_30():
    rho = _rand_dm(2, seed=21).reshape(2, 2)
    op = qml.X(0)
    res = apply_operation_tensordot(op, rho)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    expected = X @ rho @ X
    np.testing.assert_allclose(res, expected, rtol=1e-10, atol=1e-10)

def test_qsc_r1_apply_operation_tensordot_cnot_s4_31():
    rho = _rand_dm(4, seed=22).reshape(2, 2, 2, 2)
    op = qml.CNOT(wires=[0, 1])
    res = apply_operation_tensordot(op, rho)
    CNOT = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)
    expected = CNOT @ rho.reshape(4, 4) @ CNOT.conj().T
    np.testing.assert_allclose(res.reshape(4, 4), expected, rtol=1e-10, atol=1e-10)

def test_qsc_r1_apply_operation_tensordot_channel_s4_32():
    rho = _rand_dm(2, seed=23).reshape(2, 2)
    op = qml.AmplitudeDamping(0.3, wires=0)
    res = apply_operation_tensordot(op, rho)
    K0 = np.array([[1, 0], [0, np.sqrt(0.7)]], dtype=complex)
    K1 = np.array([[0, np.sqrt(0.3)], [0, 0]], dtype=complex)
    expected = K0 @ rho @ K0.conj().T + K1 @ rho @ K1.conj().T
    np.testing.assert_allclose(res, expected, rtol=1e-10, atol=1e-10)

def test_qsc_r1_apply_operation_identity_s4_33():
    rho = _rand_dm(2, seed=24).reshape(2, 2)
    op = qml.Identity(0)
    res = apply_operation(op, rho)
    np.testing.assert_allclose(res, rho, rtol=1e-12, atol=1e-12)

def test_qsc_r1_apply_operation_paulix_s4_34():
    rho = _rand_dm(2, seed=25).reshape(2, 2)
    op = qml.X(0)
    res = apply_operation(op, rho)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    expected = X @ rho @ X
    np.testing.assert_allclose(res, expected, rtol=1e-10, atol=1e-10)

def test_qsc_r1_apply_operation_pauliz_s4_35():
    rho = _rand_dm(2, seed=26).reshape(2, 2)
    op = qml.Z(0)
    res = apply_operation(op, rho)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    expected = Z @ rho @ Z
    np.testing.assert_allclose(res, expected, rtol=1e-10, atol=1e-10)

def test_qsc_r1_apply_operation_T_s4_36():
    rho = _rand_dm(2, seed=27).reshape(2, 2)
    op = qml.T(0)
    res = apply_operation(op, rho)
    T = np.array([[1, 0], [0, np.exp(1j * np.pi / 4)]], dtype=complex)
    expected = T @ rho @ T.conj().T
    np.testing.assert_allclose(res, expected, rtol=1e-10, atol=1e-10)

def test_qsc_r1_apply_operation_S_s4_37():
    rho = _rand_dm(2, seed=28).reshape(2, 2)
    op = qml.S(0)
    res = apply_operation(op, rho)
    S = np.array([[1, 0], [0, 1j]], dtype=complex)
    expected = S @ rho @ S.conj().T
    np.testing.assert_allclose(res, expected, rtol=1e-10, atol=1e-10)

def test_qsc_r1_apply_operation_phaseshift_s4_38():
    rho = _rand_dm(2, seed=29).reshape(2, 2)
    phi = 0.73
    op = qml.PhaseShift(phi, wires=0)
    res = apply_operation(op, rho)
    P = np.array([[1, 0], [0, np.exp(1j * phi)]], dtype=complex)
    expected = P @ rho @ P.conj().T
    np.testing.assert_allclose(res, expected, rtol=1e-10, atol=1e-10)

def test_qsc_r1_apply_operation_global_phase_s4_39():
    rho = _rand_dm(2, seed=30).reshape(2, 2)
    op = qml.GlobalPhase(0.37)
    res = apply_operation(op, rho)
    np.testing.assert_allclose(res, rho, rtol=1e-10, atol=1e-10)

def test_qsc_r1_apply_operation_cnot_s4_40():
    rho = _rand_dm(4, seed=31).reshape(2, 2, 2, 2)
    op = qml.CNOT(wires=[0, 1])
    res = apply_operation(op, rho)
    CNOT = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)
    expected = CNOT @ rho.reshape(4, 4) @ CNOT.conj().T
    np.testing.assert_allclose(res.reshape(4, 4), expected, rtol=1e-10, atol=1e-10)

def test_qsc_r1_apply_operation_cz_s4_41():
    rho = _rand_dm(4, seed=32).reshape(2, 2, 2, 2)
    op = qml.CZ(wires=[0, 1])
    res = apply_operation(op, rho)
    CZ = np.diag([1, 1, 1, -1]).astype(complex)
    expected = CZ @ rho.reshape(4, 4) @ CZ.conj().T
    np.testing.assert_allclose(res.reshape(4, 4), expected, rtol=1e-10, atol=1e-10)

def test_qsc_r1_apply_operation_swap_s4_42():
    rho = _rand_dm(4, seed=33).reshape(2, 2, 2, 2)
    op = qml.SWAP(wires=[0, 1])
    res = apply_operation(op, rho)
    SWAP = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)
    expected = SWAP @ rho.reshape(4, 4) @ SWAP.conj().T
    np.testing.assert_allclose(res.reshape(4, 4), expected, rtol=1e-10, atol=1e-10)

def test_qsc_r1_apply_operation_toffoli_s4_43():
    rho = _rand_dm(8, seed=34).reshape(2, 2, 2, 2, 2, 2)
    op = qml.Toffoli(wires=[0, 1, 2])
    res = apply_operation(op, rho)
    T = np.eye(8, dtype=complex)
    T[6, 6] = 0
    T[7, 7] = 0
    T[6, 7] = 1
    T[7, 6] = 1
    expected = T @ rho.reshape(8, 8) @ T.conj().T
    np.testing.assert_allclose(res.reshape(8, 8), expected, rtol=1e-10, atol=1e-10)

def test_qsc_r1_apply_operation_amplitude_damping_s4_44():
    rho = _rand_dm(2, seed=35).reshape(2, 2)
    op = qml.AmplitudeDamping(0.3, wires=0)
    res = apply_operation(op, rho)
    K0 = np.array([[1, 0], [0, np.sqrt(0.7)]], dtype=complex)
    K1 = np.array([[0, np.sqrt(0.3)], [0, 0]], dtype=complex)
    expected = K0 @ rho @ K0.conj().T + K1 @ rho @ K1.conj().T
    np.testing.assert_allclose(res, expected, rtol=1e-10, atol=1e-10)

def test_qsc_r1_apply_symmetric_real_op_cnot_s4_45():
    rho = _rand_dm(4, seed=37).reshape(2, 2, 2, 2)
    op = qml.CNOT(wires=[0, 1])
    res = apply_symmetric_real_op(op, rho)
    CNOT = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)
    expected = CNOT @ rho.reshape(4, 4) @ CNOT.conj().T
    np.testing.assert_allclose(res.reshape(4, 4), expected, rtol=1e-10, atol=1e-10)

def test_qsc_r1_apply_symmetric_real_op_cz_s4_46():
    rho = _rand_dm(4, seed=38).reshape(2, 2, 2, 2)
    op = qml.CZ(wires=[0, 1])
    res = apply_symmetric_real_op(op, rho)
    CZ = np.diag([1, 1, 1, -1]).astype(complex)
    expected = CZ @ rho.reshape(4, 4) @ CZ.conj().T
    np.testing.assert_allclose(res.reshape(4, 4), expected, rtol=1e-10, atol=1e-10)

def test_qsc_r1_apply_symmetric_real_op_swap_s4_47():
    rho = _rand_dm(4, seed=39).reshape(2, 2, 2, 2)
    op = qml.SWAP(wires=[0, 1])
    res = apply_symmetric_real_op(op, rho)
    SWAP = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)
    expected = SWAP @ rho.reshape(4, 4) @ SWAP.conj().T
    np.testing.assert_allclose(res.reshape(4, 4), expected, rtol=1e-10, atol=1e-10)

def test_qsc_r1_apply_grover_2qubit_s4_48():
    rho = _rand_dm(4, seed=40).reshape(2, 2, 2, 2)
    op = qml.GroverOperator(wires=[0, 1])
    res = apply_grover(op, rho)
    G = op.matrix()
    expected = G @ rho.reshape(4, 4) @ G.conj().T
    np.testing.assert_allclose(res.reshape(4, 4), expected, rtol=1e-10, atol=1e-10)

def test_qsc_r1_apply_grover_3qubit_s4_49():
    rho = _rand_dm(8, seed=41).reshape(2, 2, 2, 2, 2, 2)
    op = qml.GroverOperator(wires=[0, 1, 2])
    res = apply_grover(op, rho)
    G = op.matrix()
    expected = G @ rho.reshape(8, 8) @ G.conj().T
    np.testing.assert_allclose(res.reshape(8, 8), expected, rtol=1e-10, atol=1e-10)

def test_qsc_r1_apply_density_matrix_full_replace_s4_50():
    rho = _rand_dm(2, seed=42).reshape(2, 2)
    new_dm = _rand_dm(2, seed=43)
    op = qml.QubitDensityMatrix(new_dm, wires=[0])
    res = apply_density_matrix(op, rho)
    np.testing.assert_allclose(res, new_dm, rtol=1e-10, atol=1e-10)

def test_qsc_r1_apply_density_matrix_partial_replace_s4_51():
    rho = _rand_dm(4, seed=44).reshape(2, 2, 2, 2)
    new_dm = _rand_dm(2, seed=45)
    op = qml.QubitDensityMatrix(new_dm, wires=[1])
    res = apply_density_matrix(op, rho)
    rho_2d = rho.reshape(4, 4)
    sigma = qml.math.partial_trace(rho_2d, indices=[1])
    expected = np.kron(sigma, new_dm)
    np.testing.assert_allclose(res.reshape(4, 4), expected, rtol=1e-10, atol=1e-10)

def test_qsc_r1_apply_snapshot_no_debugger_s4_52():
    rho = _rand_dm(2, seed=48).reshape(2, 2)
    op = qml.Snapshot()
    res = apply_snapshot(op, rho)
    np.testing.assert_allclose(res, rho, rtol=1e-12, atol=1e-12)

def test_qsc_r1_einsum_tensordot_consistency_s4_53():
    rho = _rand_dm(4, seed=49).reshape(2, 2, 2, 2)
    op = qml.CNOT(wires=[0, 1])
    res_e = apply_operation_einsum(op, rho)
    res_t = apply_operation_tensordot(op, rho)
    np.testing.assert_allclose(res_e, res_t, rtol=1e-10, atol=1e-10)

def test_qsc_r1_einsum_tensordot_consistency_channel_s4_54():
    rho = _rand_dm(2, seed=50).reshape(2, 2)
    op = qml.AmplitudeDamping(0.3, wires=0)
    res_e = apply_operation_einsum(op, rho)
    res_t = apply_operation_tensordot(op, rho)
    np.testing.assert_allclose(res_e, res_t, rtol=1e-10, atol=1e-10)

def test_qsc_r1_apply_T_then_T_dagger_s4_55():
    rho = _rand_dm(2, seed=51).reshape(2, 2)
    op_T = qml.T(0)
    op_Tdag = qml.adjoint(qml.T(0))
    res = apply_operation(op_T, rho)
    res = apply_operation(op_Tdag, res)
    np.testing.assert_allclose(res, rho, rtol=1e-10, atol=1e-10)

def test_qsc_r1_apply_S_then_S_dagger_s4_56():
    rho = _rand_dm(2, seed=52).reshape(2, 2)
    op_S = qml.S(0)
    op_Sdag = qml.adjoint(qml.S(0))
    res = apply_operation(op_S, rho)
    res = apply_operation(op_Sdag, res)
    np.testing.assert_allclose(res, rho, rtol=1e-10, atol=1e-10)

def test_qsc_r1_apply_phaseshift_roundtrip_s4_57():
    rho = _rand_dm(2, seed=53).reshape(2, 2)
    phi = 0.73
    op = qml.PhaseShift(phi, wires=0)
    op_inv = qml.PhaseShift(-phi, wires=0)
    res = apply_operation(op, rho)
    res = apply_operation(op_inv, res)
    np.testing.assert_allclose(res, rho, rtol=1e-10, atol=1e-10)

def test_qsc_r1_apply_cnot_involution_s4_58():
    rho = _rand_dm(4, seed=54).reshape(2, 2, 2, 2)
    op = qml.CNOT(wires=[0, 1])
    res = apply_operation(op, rho)
    res = apply_operation(op, res)
    np.testing.assert_allclose(res, rho, rtol=1e-10, atol=1e-10)

def test_qsc_r1_trace_preserved_unitary_s4_59():
    rho = _rand_dm(4, seed=55).reshape(2, 2, 2, 2)
    op = qml.CNOT(wires=[0, 1])
    res = apply_operation(op, rho)
    assert np.isclose(np.trace(res.reshape(4, 4)), 1.0, rtol=1e-10, atol=1e-10)

def test_qsc_r1_trace_preserved_channel_s4_60():
    rho = _rand_dm(2, seed=56).reshape(2, 2)
    op = qml.AmplitudeDamping(0.3, wires=0)
    res = apply_operation(op, rho)
    assert np.isclose(np.trace(res), 1.0, rtol=1e-10, atol=1e-10)

def test_qsc_r1_hermiticity_preserved_s4_61():
    rho = _rand_dm(2, seed=57).reshape(2, 2)
    op = qml.T(0)
    res = apply_operation(op, rho)
    np.testing.assert_allclose(res, res.conj().T, rtol=1e-10, atol=1e-10)

def test_qsc_r1_apply_operation_batched_paulix_s4_62():
    rho1 = _rand_dm(2, seed=58).reshape(2, 2)
    rho2 = _rand_dm(2, seed=59).reshape(2, 2)
    rho = np.stack([rho1, rho2])
    op = qml.X(0)
    res = apply_operation(op, rho, is_state_batched=True)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    expected = np.stack([X @ rho1 @ X, X @ rho2 @ X])
    np.testing.assert_allclose(res, expected, rtol=1e-10, atol=1e-10)

def test_qsc_r1_apply_operation_batched_cnot_s4_63():
    rho1 = _rand_dm(4, seed=60).reshape(2, 2, 2, 2)
    rho2 = _rand_dm(4, seed=61).reshape(2, 2, 2, 2)
    rho = np.stack([rho1, rho2])
    op = qml.CNOT(wires=[0, 1])
    res = apply_operation(op, rho, is_state_batched=True)
    CNOT = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)
    expected = np.stack([CNOT @ rho1.reshape(4, 4) @ CNOT.conj().T, CNOT @ rho2.reshape(4, 4) @ CNOT.conj().T])
    np.testing.assert_allclose(res.reshape(2, 4, 4), expected, rtol=1e-10, atol=1e-10)

def test_qsc_r1_phase_rich_state_evolution_s4_64():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    rho = np.outer(psi, psi.conj())
    op = qml.PhaseShift(0.37, wires=0)
    res = apply_operation(op, rho)
    P = np.array([[1, 0], [0, np.exp(1j * 0.37)]], dtype=complex)
    expected = P @ rho @ P.conj().T
    np.testing.assert_allclose(res, expected, rtol=1e-10, atol=1e-10)

def test_qsc_r1_entangled_state_cnot_s4_65():
    psi = np.array([1, 0, 0, np.exp(1j * np.pi / 3)], dtype=complex) / np.sqrt(2)
    rho = np.outer(psi, psi.conj()).reshape(2, 2, 2, 2)
    op = qml.CNOT(wires=[0, 1])
    res = apply_operation(op, rho)
    CNOT = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)
    expected = CNOT @ rho.reshape(4, 4) @ CNOT.conj().T
    np.testing.assert_allclose(res.reshape(4, 4), expected, rtol=1e-10, atol=1e-10)

def test_qsc_r1_generic_unitary_evolution_s4_66():
    U = _rand_unitary(2, seed=63)
    rho = _rand_dm(2, seed=64).reshape(2, 2)
    op = qml.QubitUnitary(U, wires=0)
    res = apply_operation(op, rho)
    expected = U @ rho @ U.conj().T
    np.testing.assert_allclose(res, expected, rtol=1e-10, atol=1e-10)

def test_qsc_r1_generic_unitary_2qubit_s4_67():
    U = _rand_unitary(4, seed=65)
    rho = _rand_dm(4, seed=66).reshape(2, 2, 2, 2)
    op = qml.QubitUnitary(U, wires=[0, 1])
    res = apply_operation(op, rho)
    expected = U @ rho.reshape(4, 4) @ U.conj().T
    np.testing.assert_allclose(res.reshape(4, 4), expected, rtol=1e-10, atol=1e-10)

def test_qsc_r1_local_unitary_invariance_trace_s4_68():
    rho = _rand_dm(4, seed=67).reshape(2, 2, 2, 2)
    op = qml.CNOT(wires=[0, 1])
    res = apply_operation(op, rho)
    assert np.isclose(np.trace(res.reshape(4, 4)), np.trace(rho.reshape(4, 4)), rtol=1e-10, atol=1e-10)

def test_qsc_r1_purity_preserved_unitary_s4_69():
    rho = _rand_dm(2, seed=68).reshape(2, 2)
    op = qml.T(0)
    res = apply_operation(op, rho)
    purity_in = np.trace(rho @ rho).real
    purity_out = np.trace(res @ res).real
    assert np.isclose(purity_in, purity_out, rtol=1e-10, atol=1e-10)

def test_qsc_r1_multicontrolledx_2controls_s4_70():
    rho = _rand_dm(8, seed=69).reshape(2, 2, 2, 2, 2, 2)
    op = qml.MultiControlledX(wires=[0, 1, 2])
    res = apply_operation(op, rho)
    M = op.matrix()
    expected = M @ rho.reshape(8, 8) @ M.conj().T
    np.testing.assert_allclose(res.reshape(8, 8), expected, rtol=1e-10, atol=1e-10)

def test_qsc_r1_cswap_s4_71():
    rho = _rand_dm(8, seed=70).reshape(2, 2, 2, 2, 2, 2)
    op = qml.CSWAP(wires=[0, 1, 2])
    res = apply_operation(op, rho)
    M = op.matrix()
    expected = M @ rho.reshape(8, 8) @ M.conj().T
    np.testing.assert_allclose(res.reshape(8, 8), expected, rtol=1e-10, atol=1e-10)

def test_qsc_r1_ch_s4_72():
    rho = _rand_dm(4, seed=71).reshape(2, 2, 2, 2)
    op = qml.CH(wires=[0, 1])
    res = apply_operation(op, rho)
    M = op.matrix()
    expected = M @ rho.reshape(4, 4) @ M.conj().T
    np.testing.assert_allclose(res.reshape(4, 4), expected, rtol=1e-10, atol=1e-10)

def test_qsc_r1_bit_flip_channel_s4_73():
    rho = _rand_dm(2, seed=72).reshape(2, 2)
    p = 0.3
    op = qml.BitFlip(p, wires=0)
    res = apply_operation(op, rho)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    expected = (1 - p) * rho + p * X @ rho @ X
    np.testing.assert_allclose(res, expected, rtol=1e-10, atol=1e-10)

def test_qsc_r1_phase_flip_channel_s4_74():
    rho = _rand_dm(2, seed=73).reshape(2, 2)
    p = 0.3
    op = qml.PhaseFlip(p, wires=0)
    res = apply_operation(op, rho)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    expected = (1 - p) * rho + p * Z @ rho @ Z
    np.testing.assert_allclose(res, expected, rtol=1e-10, atol=1e-10)

def test_qsc_r1_pauli_error_channel_s4_75():
    rho = _rand_dm(2, seed=75).reshape(2, 2)
    op = qml.PauliError('X', 0.3, wires=0)
    res = apply_operation(op, rho)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    expected = 0.7 * rho + 0.3 * X @ rho @ X
    np.testing.assert_allclose(res, expected, rtol=1e-10, atol=1e-10)

def test_qsc_r1_hadamard_s4_76():
    rho = _rand_dm(2, seed=76).reshape(2, 2)
    op = qml.Hadamard(0)
    res = apply_operation(op, rho)
    H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
    expected = H @ rho @ H.conj().T
    np.testing.assert_allclose(res, expected, rtol=1e-10, atol=1e-10)

def test_qsc_r1_rot_gate_s4_77():
    rho = _rand_dm(2, seed=77).reshape(2, 2)
    op = qml.Rot(0.37, 0.73, 0.11, wires=0)
    res = apply_operation(op, rho)
    U = op.matrix()
    expected = U @ rho @ U.conj().T
    np.testing.assert_allclose(res, expected, rtol=1e-10, atol=1e-10)

def test_qsc_r1_rx_gate_s4_78():
    rho = _rand_dm(2, seed=78).reshape(2, 2)
    op = qml.RX(0.37, wires=0)
    res = apply_operation(op, rho)
    U = op.matrix()
    expected = U @ rho @ U.conj().T
    np.testing.assert_allclose(res, expected, rtol=1e-10, atol=1e-10)

def test_qsc_r1_ry_gate_s4_79():
    rho = _rand_dm(2, seed=79).reshape(2, 2)
    op = qml.RY(0.73, wires=0)
    res = apply_operation(op, rho)
    U = op.matrix()
    expected = U @ rho @ U.conj().T
    np.testing.assert_allclose(res, expected, rtol=1e-10, atol=1e-10)

def test_qsc_r1_rz_gate_s4_80():
    rho = _rand_dm(2, seed=80).reshape(2, 2)
    op = qml.RZ(0.37, wires=0)
    res = apply_operation(op, rho)
    U = op.matrix()
    expected = U @ rho @ U.conj().T
    np.testing.assert_allclose(res, expected, rtol=1e-10, atol=1e-10)

def test_qsc_r1_isingxx_s4_81():
    rho = _rand_dm(4, seed=81).reshape(2, 2, 2, 2)
    op = qml.IsingXX(0.37, wires=[0, 1])
    res = apply_operation(op, rho)
    U = op.matrix()
    expected = U @ rho.reshape(4, 4) @ U.conj().T
    np.testing.assert_allclose(res.reshape(4, 4), expected, rtol=1e-10, atol=1e-10)

def test_qsc_r1_isingyy_s4_82():
    rho = _rand_dm(4, seed=82).reshape(2, 2, 2, 2)
    op = qml.IsingYY(0.73, wires=[0, 1])
    res = apply_operation(op, rho)
    U = op.matrix()
    expected = U @ rho.reshape(4, 4) @ U.conj().T
    np.testing.assert_allclose(res.reshape(4, 4), expected, rtol=1e-10, atol=1e-10)

def test_qsc_r1_isingzz_s4_83():
    rho = _rand_dm(4, seed=83).reshape(2, 2, 2, 2)
    op = qml.IsingZZ(0.37, wires=[0, 1])
    res = apply_operation(op, rho)
    U = op.matrix()
    expected = U @ rho.reshape(4, 4) @ U.conj().T
    np.testing.assert_allclose(res.reshape(4, 4), expected, rtol=1e-10, atol=1e-10)

def test_qsc_r1_crx_s4_84():
    rho = _rand_dm(4, seed=84).reshape(2, 2, 2, 2)
    op = qml.CRX(0.37, wires=[0, 1])
    res = apply_operation(op, rho)
    U = op.matrix()
    expected = U @ rho.reshape(4, 4) @ U.conj().T
    np.testing.assert_allclose(res.reshape(4, 4), expected, rtol=1e-10, atol=1e-10)

def test_qsc_r1_cry_s4_85():
    rho = _rand_dm(4, seed=85).reshape(2, 2, 2, 2)
    op = qml.CRY(0.73, wires=[0, 1])
    res = apply_operation(op, rho)
    U = op.matrix()
    expected = U @ rho.reshape(4, 4) @ U.conj().T
    np.testing.assert_allclose(res.reshape(4, 4), expected, rtol=1e-10, atol=1e-10)

def test_qsc_r1_crz_s4_86():
    rho = _rand_dm(4, seed=86).reshape(2, 2, 2, 2)
    op = qml.CRZ(0.37, wires=[0, 1])
    res = apply_operation(op, rho)
    U = op.matrix()
    expected = U @ rho.reshape(4, 4) @ U.conj().T
    np.testing.assert_allclose(res.reshape(4, 4), expected, rtol=1e-10, atol=1e-10)

def test_qsc_r1_sqrt_iswap_s4_87():
    rho = _rand_dm(4, seed=88).reshape(2, 2, 2, 2)
    op = qml.SQISW(wires=[0, 1])
    res = apply_operation(op, rho)
    U = op.matrix()
    expected = U @ rho.reshape(4, 4) @ U.conj().T
    np.testing.assert_allclose(res.reshape(4, 4), expected, rtol=1e-10, atol=1e-10)

def test_qsc_r1_ecr_s4_88():
    rho = _rand_dm(4, seed=89).reshape(2, 2, 2, 2)
    op = qml.ECR(wires=[0, 1])
    res = apply_operation(op, rho)
    U = op.matrix()
    expected = U @ rho.reshape(4, 4) @ U.conj().T
    np.testing.assert_allclose(res.reshape(4, 4), expected, rtol=1e-10, atol=1e-10)

def test_qsc_r1_batched_operation_s4_89():
    rho = _rand_dm(2, seed=90).reshape(2, 2)
    phis = np.array([0.1, 0.5, 0.9])
    op = qml.PhaseShift(phis, wires=0)
    res = apply_operation(op, rho)
    assert res.shape == (3, 2, 2)
    for i, phi in enumerate(phis):
        P = np.array([[1, 0], [0, np.exp(1j * phi)]], dtype=complex)
        expected = P @ rho @ P.conj().T
        np.testing.assert_allclose(res[i], expected, rtol=1e-10, atol=1e-10)

def test_qsc_r1_apply_operation_3wire_tensordot_path_s4_90():
    rho = _rand_dm(8, seed=91).reshape(2, 2, 2, 2, 2, 2)
    op = qml.Toffoli(wires=[0, 1, 2])
    res = apply_operation(op, rho)
    M = op.matrix()
    expected = M @ rho.reshape(8, 8) @ M.conj().T
    np.testing.assert_allclose(res.reshape(8, 8), expected, rtol=1e-10, atol=1e-10)

def test_qsc_r1_apply_operation_4wire_s4_91():
    rho = _rand_dm(16, seed=92).reshape(2, 2, 2, 2, 2, 2, 2, 2)
    op = qml.MultiControlledX(wires=[0, 1, 2, 3])
    res = apply_operation(op, rho)
    M = op.matrix()
    expected = M @ rho.reshape(16, 16) @ M.conj().T
    np.testing.assert_allclose(res.reshape(16, 16), expected, rtol=1e-10, atol=1e-10)

def test_qsc_r1_grover_3wire_matrix_free_s4_92():
    rho = _rand_dm(8, seed=93).reshape(2, 2, 2, 2, 2, 2)
    op = qml.GroverOperator(wires=[0, 1, 2])
    res = apply_grover(op, rho)
    G = op.matrix()
    expected = G @ rho.reshape(8, 8) @ G.conj().T
    np.testing.assert_allclose(res.reshape(8, 8), expected, rtol=1e-10, atol=1e-10)

def test_qsc_r1_symmetric_real_op_toffoli_s4_93():
    rho = _rand_dm(8, seed=94).reshape(2, 2, 2, 2, 2, 2)
    op = qml.Toffoli(wires=[0, 1, 2])
    res = apply_symmetric_real_op(op, rho)
    M = op.matrix()
    expected = M @ rho.reshape(8, 8) @ M.conj().T
    np.testing.assert_allclose(res.reshape(8, 8), expected, rtol=1e-10, atol=1e-10)

def test_qsc_r1_density_matrix_full_2wire_s4_94():
    rho = _rand_dm(4, seed=97).reshape(2, 2, 2, 2)
    new_dm = _rand_dm(4, seed=98)
    op = qml.QubitDensityMatrix(new_dm, wires=[0, 1])
    res = apply_density_matrix(op, rho)
    np.testing.assert_allclose(res.reshape(4, 4), new_dm, rtol=1e-10, atol=1e-10)

def test_qsc_r1_density_matrix_batched_s4_95():
    rho1 = _rand_dm(2, seed=99).reshape(2, 2)
    rho2 = _rand_dm(2, seed=100).reshape(2, 2)
    rho = np.stack([rho1, rho2])
    new_dm = _rand_dm(2, seed=101)
    op = qml.QubitDensityMatrix(new_dm, wires=[0])
    res = apply_density_matrix(op, rho, is_state_batched=True)
    assert res.shape == (2, 2, 2)
    for i in range(2):
        np.testing.assert_allclose(res[i], new_dm, rtol=1e-10, atol=1e-10)

def test_qsc_r1_apply_operation_batched_2wire_s4_96():
    rho1 = _rand_dm(4, seed=102).reshape(2, 2, 2, 2)
    rho2 = _rand_dm(4, seed=103).reshape(2, 2, 2, 2)
    rho = np.stack([rho1, rho2])
    op = qml.CZ(wires=[0, 1])
    res = apply_operation(op, rho, is_state_batched=True)
    CZ = np.diag([1, 1, 1, -1]).astype(complex)
    expected = np.stack([CZ @ rho1.reshape(4, 4) @ CZ.conj().T, CZ @ rho2.reshape(4, 4) @ CZ.conj().T])
    np.testing.assert_allclose(res.reshape(2, 4, 4), expected, rtol=1e-10, atol=1e-10)

def test_qsc_r1_apply_operation_batched_T_s4_97():
    rho1 = _rand_dm(2, seed=104).reshape(2, 2)
    rho2 = _rand_dm(2, seed=105).reshape(2, 2)
    rho = np.stack([rho1, rho2])
    op = qml.T(0)
    res = apply_operation(op, rho, is_state_batched=True)
    T = np.array([[1, 0], [0, np.exp(1j * np.pi / 4)]], dtype=complex)
    expected = np.stack([T @ rho1 @ T.conj().T, T @ rho2 @ T.conj().T])
    np.testing.assert_allclose(res, expected, rtol=1e-10, atol=1e-10)

def test_qsc_r1_apply_operation_batched_S_s4_98():
    rho1 = _rand_dm(2, seed=106).reshape(2, 2)
    rho2 = _rand_dm(2, seed=107).reshape(2, 2)
    rho = np.stack([rho1, rho2])
    op = qml.S(0)
    res = apply_operation(op, rho, is_state_batched=True)
    S = np.array([[1, 0], [0, 1j]], dtype=complex)
    expected = np.stack([S @ rho1 @ S.conj().T, S @ rho2 @ S.conj().T])
    np.testing.assert_allclose(res, expected, rtol=1e-10, atol=1e-10)

def test_qsc_r1_apply_operation_batched_Z_s4_99():
    rho1 = _rand_dm(2, seed=108).reshape(2, 2)
    rho2 = _rand_dm(2, seed=109).reshape(2, 2)
    rho = np.stack([rho1, rho2])
    op = qml.Z(0)
    res = apply_operation(op, rho, is_state_batched=True)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    expected = np.stack([Z @ rho1 @ Z, Z @ rho2 @ Z])
    np.testing.assert_allclose(res, expected, rtol=1e-10, atol=1e-10)

def test_qsc_r1_apply_operation_batched_phaseshift_s4_100():
    rho1 = _rand_dm(2, seed=110).reshape(2, 2)
    rho2 = _rand_dm(2, seed=111).reshape(2, 2)
    rho = np.stack([rho1, rho2])
    phi = 0.37
    op = qml.PhaseShift(phi, wires=0)
    res = apply_operation(op, rho, is_state_batched=True)
    P = np.array([[1, 0], [0, np.exp(1j * phi)]], dtype=complex)
    expected = np.stack([P @ rho1 @ P.conj().T, P @ rho2 @ P.conj().T])
    np.testing.assert_allclose(res, expected, rtol=1e-10, atol=1e-10)

def test_qsc_r1_apply_operation_batched_global_phase_s4_101():
    rho1 = _rand_dm(2, seed=112).reshape(2, 2)
    rho2 = _rand_dm(2, seed=113).reshape(2, 2)
    rho = np.stack([rho1, rho2])
    op = qml.GlobalPhase(0.37)
    res = apply_operation(op, rho, is_state_batched=True)
    np.testing.assert_allclose(res, rho, rtol=1e-10, atol=1e-10)

# === Segment 5 ===
import numpy as np
import pytest
import pennylane as qml
from pennylane import math
from pennylane.devices.qubit_mixed.apply_operation import apply_operation, apply_phaseshift, apply_pauliz, apply_T, apply_S, _phase_shift, _get_slice

def _random_dm_s5(d, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    return rho / np.trace(rho)

def _apply_unitary_to_dm(U, rho):
    return U @ rho @ U.conj().T

def test_qsc_r2_phaseshift_exact_matrix_action_s5_1():
    """PhaseShift(phi) on a complex non-diagonal DM matches U rho U^dagger."""
    rho = _random_dm_s5(2, seed=7)
    phi = 0.37
    U = np.diag([1.0, np.exp(1j * phi)])
    expected = _apply_unitary_to_dm(U, rho)
    op = qml.PhaseShift(phi, wires=0)
    res = apply_phaseshift(op, rho, is_state_batched=False)
    np.testing.assert_allclose(res, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_phaseshift_offdiagonal_entries_s5_2():
    """PhaseShift must produce exact complex off-diagonal entries."""
    rho = np.array([[0.5, 0.3 + 0.2j], [0.3 - 0.2j, 0.5]], dtype=complex)
    phi = 0.73
    op = qml.PhaseShift(phi, wires=0)
    res = apply_phaseshift(op, rho, is_state_batched=False)
    np.testing.assert_allclose(res[0, 1], rho[0, 1] * np.exp(-1j * phi), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(res[1, 0], rho[1, 0] * np.exp(1j * phi), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(res[0, 0], rho[0, 0], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(res[1, 1], rho[1, 1], rtol=1e-06, atol=1e-07)

def test_qsc_r2_phaseshift_batched_params_numpy_s5_3():
    """Batched PhaseShift params with numpy interface (non-torch path)."""
    rho = _random_dm_s5(2, seed=5)
    phis = np.array([0.2, 0.6])
    op = qml.PhaseShift(phis, wires=0)
    res = apply_phaseshift(op, rho, is_state_batched=False)
    assert res.shape == (2, 2, 2)
    for i, phi in enumerate(phis):
        U = np.diag([1.0, np.exp(1j * phi)])
        expected = _apply_unitary_to_dm(U, rho)
        np.testing.assert_allclose(res[i], expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_phaseshift_batched_state_and_params_s5_4():
    """Batched state + batched params path (is_state_batched=True)."""
    rho0 = _random_dm_s5(2, seed=13)
    rho1 = _random_dm_s5(2, seed=17)
    state = np.stack([rho0, rho1])
    phis = np.array([0.3, 0.8])
    op = qml.PhaseShift(phis, wires=0)
    res = apply_phaseshift(op, state, is_state_batched=True)
    assert res.shape == (2, 2, 2)
    for i, (r, phi) in enumerate(zip([rho0, rho1], phis)):
        U = np.diag([1.0, np.exp(1j * phi)])
        expected = _apply_unitary_to_dm(U, r)
        np.testing.assert_allclose(res[i], expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_phaseshift_identity_at_zero_s5_5():
    """PhaseShift(0) is identity on a complex DM."""
    rho = _random_dm_s5(2, seed=19)
    op = qml.PhaseShift(0.0, wires=0)
    res = apply_phaseshift(op, rho, is_state_batched=False)
    np.testing.assert_allclose(res, rho, rtol=1e-06, atol=1e-07)

def test_qsc_r2_phaseshift_adjoint_roundtrip_s5_6():
    """PhaseShift(phi) then PhaseShift(-phi) recovers rho (O3)."""
    rho = _random_dm_s5(2, seed=23)
    phi = 0.53
    op_f = qml.PhaseShift(phi, wires=0)
    op_b = qml.PhaseShift(-phi, wires=0)
    res = apply_phaseshift(op_b, apply_phaseshift(op_f, rho, False), False)
    np.testing.assert_allclose(res, rho, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauliz_exact_matrix_action_s5_7():
    """PauliZ on complex DM matches Z rho Z."""
    rho = _random_dm_s5(2, seed=29)
    Z = np.diag([1.0, -1.0])
    expected = _apply_unitary_to_dm(Z, rho)
    op = qml.Z(wires=0)
    res = apply_pauliz(op, rho, is_state_batched=False)
    np.testing.assert_allclose(res, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauliz_offdiagonal_sign_flip_s5_8():
    """PauliZ flips sign of off-diagonal entries exactly."""
    rho = np.array([[0.4, 0.2 + 0.3j], [0.2 - 0.3j, 0.6]], dtype=complex)
    op = qml.Z(wires=0)
    res = apply_pauliz(op, rho, is_state_batched=False)
    np.testing.assert_allclose(res[0, 1], -rho[0, 1], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(res[1, 0], -rho[1, 0], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(res[0, 0], rho[0, 0], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(res[1, 1], rho[1, 1], rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauliz_involution_s5_9():
    """Z^2 = I on complex DM (O3)."""
    rho = _random_dm_s5(2, seed=37)
    op = qml.Z(wires=0)
    res = apply_pauliz(op, apply_pauliz(op, rho, False), False)
    np.testing.assert_allclose(res, rho, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauliz_batched_state_s5_10():
    """PauliZ on batched complex DM."""
    rho0 = _random_dm_s5(2, seed=41)
    rho1 = _random_dm_s5(2, seed=43)
    state = np.stack([rho0, rho1])
    Z = np.diag([1.0, -1.0])
    op = qml.Z(wires=0)
    res = apply_pauliz(op, state, is_state_batched=True)
    np.testing.assert_allclose(res[0], _apply_unitary_to_dm(Z, rho0), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(res[1], _apply_unitary_to_dm(Z, rho1), rtol=1e-06, atol=1e-07)

def test_qsc_r2_T_exact_matrix_action_s5_11():
    """T on complex DM matches T rho T^dagger."""
    rho = _random_dm_s5(2, seed=47)
    T = np.diag([1.0, np.exp(1j * np.pi / 4)])
    expected = _apply_unitary_to_dm(T, rho)
    op = qml.T(wires=0)
    res = apply_T(op, rho, is_state_batched=False)
    np.testing.assert_allclose(res, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_T_offdiagonal_phase_s5_12():
    """T applies exp(-i pi/4) to rho[0,1] and exp(i pi/4) to rho[1,0]."""
    rho = np.array([[0.5, 0.3 + 0.2j], [0.3 - 0.2j, 0.5]], dtype=complex)
    op = qml.T(wires=0)
    res = apply_T(op, rho, is_state_batched=False)
    np.testing.assert_allclose(res[0, 1], rho[0, 1] * np.exp(-1j * np.pi / 4), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(res[1, 0], rho[1, 0] * np.exp(1j * np.pi / 4), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(res[0, 0], rho[0, 0], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(res[1, 1], rho[1, 1], rtol=1e-06, atol=1e-07)

def test_qsc_r2_T_batched_state_s5_13():
    """T on batched complex DM."""
    rho0 = _random_dm_s5(2, seed=67)
    rho1 = _random_dm_s5(2, seed=71)
    state = np.stack([rho0, rho1])
    T = np.diag([1.0, np.exp(1j * np.pi / 4)])
    op = qml.T(wires=0)
    res = apply_T(op, state, is_state_batched=True)
    np.testing.assert_allclose(res[0], _apply_unitary_to_dm(T, rho0), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(res[1], _apply_unitary_to_dm(T, rho1), rtol=1e-06, atol=1e-07)

def test_qsc_r2_S_equals_T_squared_s5_14():
    """S = T^2 on complex DM (O4 differential)."""
    rho = _random_dm_s5(2, seed=79)
    op_T = qml.T(wires=0)
    op_S = qml.S(wires=0)
    res_S = apply_S(op_S, rho, False)
    res_TT = apply_T(op_T, apply_T(op_T, rho, False), False)
    np.testing.assert_allclose(res_S, res_TT, rtol=1e-06, atol=1e-07)

def test_qsc_r2_dispatch_matches_direct_for_Z_T_PhaseShift_s5_15():
    """apply_operation dispatch matches direct apply_* for Z, T, PhaseShift."""
    rho = _random_dm_s5(2, seed=83)
    for op, direct in [(qml.Z(wires=0), apply_pauliz), (qml.T(wires=0), apply_T), (qml.PhaseShift(0.37, wires=0), apply_phaseshift)]:
        res_dispatch = apply_operation(op, rho, is_state_batched=False)
        res_direct = direct(op, rho, is_state_batched=False)
        np.testing.assert_allclose(res_dispatch, res_direct, rtol=1e-06, atol=1e-07)

def test_qsc_r2_phase_shift_helper_exact_s5_16():
    """_phase_shift multiplies index-1 slice by phase_factor along axis."""
    state = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=complex)
    res = _phase_shift(state, axis=0, phase_factor=1j)
    expected = np.array([[1.0, 2.0], [3j, 4j]], dtype=complex)
    np.testing.assert_allclose(res, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_phase_shift_helper_axis1_s5_17():
    """_phase_shift along axis=1."""
    state = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=complex)
    res = _phase_shift(state, axis=1, phase_factor=-1.0)
    expected = np.array([[1.0, -2.0], [3.0, -4.0]], dtype=complex)
    np.testing.assert_allclose(res, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_get_slice_exact_s5_18():
    """_get_slice returns correct index tuple."""
    res = _get_slice(1, 1, 3)
    assert res == (slice(None), 1, slice(None))
    res2 = _get_slice(0, 0, 2)
    assert res2 == (0, slice(None))

def test_qsc_r2_phase_rich_circuit_on_plus_state_s5_19():
    """T, S, PhaseShift on |+> DM matches explicit unitary product."""
    plus = np.array([1.0, 1.0], dtype=complex) / np.sqrt(2)
    rho = np.outer(plus, plus.conj())
    phi = 0.37
    U = np.diag([1.0, np.exp(1j * np.pi / 4)]) @ np.diag([1.0, 1j]) @ np.diag([1.0, np.exp(1j * phi)])
    expected = _apply_unitary_to_dm(U, rho)
    res = rho
    res = apply_T(qml.T(wires=0), res, False)
    res = apply_S(qml.S(wires=0), res, False)
    res = apply_phaseshift(qml.PhaseShift(phi, wires=0), res, False)
    np.testing.assert_allclose(res, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_phase_rich_circuit_on_plus_i_state_s5_20():
    """T, S, PhaseShift on |+i> DM matches explicit unitary product."""
    plus_i = np.array([1.0, 1j], dtype=complex) / np.sqrt(2)
    rho = np.outer(plus_i, plus_i.conj())
    phi = 0.73
    U = np.diag([1.0, np.exp(1j * np.pi / 4)]) @ np.diag([1.0, 1j]) @ np.diag([1.0, np.exp(1j * phi)])
    expected = _apply_unitary_to_dm(U, rho)
    res = rho
    res = apply_T(qml.T(wires=0), res, False)
    res = apply_S(qml.S(wires=0), res, False)
    res = apply_phaseshift(qml.PhaseShift(phi, wires=0), res, False)
    np.testing.assert_allclose(res, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_trace_and_hermiticity_preserved_s5_21():
    """Z, T, S, PhaseShift preserve trace and Hermiticity on complex DM."""
    rho = _random_dm_s5(2, seed=101)
    for op, fn in [(qml.Z(wires=0), apply_pauliz), (qml.T(wires=0), apply_T), (qml.S(wires=0), apply_S), (qml.PhaseShift(0.37, wires=0), apply_phaseshift)]:
        res = fn(op, rho, False)
        np.testing.assert_allclose(np.trace(res), 1.0, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(res, res.conj().T, rtol=1e-06, atol=1e-07)

# === Segment 6 ===
import numpy as np
import pytest
import pennylane as qml
from pennylane import math
from pennylane.devices.qubit_mixed.apply_operation import apply_operation, apply_phaseshift, apply_pauliz, apply_T, apply_S, _phase_shift, _get_slice

def _random_dm_s6(d, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    return rho / np.trace(rho)

def _apply_unitary_to_dm_s6(U, rho):
    return U @ rho @ U.conj().T

def test_qsc_r2_T_fourth_power_is_identity_s6_1():
    rho = _random_dm_s6(2, seed=59)
    op = qml.T(wires=0)
    res = rho
    for _ in range(4):
        res = apply_operation(op, res, False)
    Z = np.diag([1.0, -1.0])
    expected = Z @ rho @ Z.conj().T
    np.testing.assert_allclose(res, expected, rtol=1e-06, atol=1e-07)
