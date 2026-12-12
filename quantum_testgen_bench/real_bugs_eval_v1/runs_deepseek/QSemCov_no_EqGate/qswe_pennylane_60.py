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
    res = _get_slice(2, 2, 3)
    assert res == (slice(None), slice(None), 2)

def test_qsc_r1_phase_shift_exact_values_s4_4():
    state = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=complex)
    res = _phase_shift(state, axis=0, phase_factor=1j)
    expected = np.array([[1.0, 2.0], [3j, 4j]], dtype=complex)
    np.testing.assert_allclose(res, expected, rtol=1e-12, atol=1e-12)

def test_qsc_r1_phase_shift_default_factor_s4_5():
    state = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=complex)
    res = _phase_shift(state, axis=0)
    expected = np.array([[1.0, 2.0], [-3.0, -4.0]], dtype=complex)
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

def test_qsc_r1_get_dagger_symmetric_real_op_s4_10():
    op = qml.CNOT(wires=[0, 1])
    op_dag = _get_dagger_symmetric_real_op(op, 2)
    assert list(op_dag.wires) == [2, 3]

def test_qsc_r1_einsum_paulix_exact_s4_11():
    rho = _rand_dm(2, seed=1)
    op = qml.X(0)
    res = apply_operation_einsum(op, rho)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    expected = X @ rho @ X.conj().T
    np.testing.assert_allclose(res, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_tensordot_paulix_exact_s4_12():
    rho = _rand_dm(2, seed=2)
    op = qml.X(0)
    res = apply_operation_tensordot(op, rho)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    expected = X @ rho @ X.conj().T
    np.testing.assert_allclose(res, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_einsum_tensordot_agree_2qubit_s4_13():
    rho = _rand_dm(4, seed=3).reshape(2, 2, 2, 2)
    op = qml.CNOT(wires=[0, 1])
    r1 = apply_operation_einsum(op, rho)
    r2 = apply_operation_tensordot(op, rho)
    np.testing.assert_allclose(r1, r2, rtol=1e-10, atol=1e-12)

def test_qsc_r1_einsum_general_unitary_2qubit_s4_14():
    rho = _rand_dm(4, seed=4).reshape(2, 2, 2, 2)
    U = _rand_unitary(4, seed=5)
    op = qml.QubitUnitary(U, wires=[0, 1])
    res = apply_operation_einsum(op, rho)
    expected = (U @ rho.reshape(4, 4) @ U.conj().T).reshape(2, 2, 2, 2)
    np.testing.assert_allclose(res, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_einsum_channel_kraus_s4_15():
    rho = _rand_dm(2, seed=6)
    op = qml.AmplitudeDamping(0.3, wires=0)
    res = apply_operation_einsum(op, rho)
    ks = op.kraus_matrices()
    expected = sum((k @ rho @ k.conj().T for k in ks))
    np.testing.assert_allclose(res, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_apply_identity_returns_same_s4_16():
    rho = _rand_dm(2, seed=7)
    res = apply_operation(qml.Identity(0), rho)
    np.testing.assert_allclose(res, rho, rtol=1e-12, atol=1e-12)

def test_qsc_r1_apply_global_phase_exact_s4_17():
    rho = _rand_dm(2, seed=8)
    phi = 0.37
    res = apply_operation(qml.GlobalPhase(phi, wires=0), rho)
    expected = np.exp(1j * phi) * rho * np.exp(-1j * phi)
    np.testing.assert_allclose(res, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_apply_paulix_exact_s4_18():
    rho = _rand_dm(2, seed=9)
    res = apply_operation(qml.X(0), rho)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    np.testing.assert_allclose(res, X @ rho @ X, rtol=1e-10, atol=1e-12)

def test_qsc_r1_apply_pauliz_exact_s4_19():
    rho = _rand_dm(2, seed=10)
    res = apply_operation(qml.Z(0), rho)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    np.testing.assert_allclose(res, Z @ rho @ Z, rtol=1e-10, atol=1e-12)

def test_qsc_r1_apply_T_exact_phase_s4_20():
    rho = _rand_dm(2, seed=11)
    res = apply_operation(qml.T(0), rho)
    T = np.array([[1, 0], [0, np.exp(1j * np.pi / 4)]], dtype=complex)
    expected = T @ rho @ T.conj().T
    np.testing.assert_allclose(res, expected, rtol=1e-10, atol=1e-12)
    assert abs(np.imag(res[1, 1])) > 1e-06 or abs(np.imag(res[0, 1])) > 1e-06

def test_qsc_r1_apply_S_exact_phase_s4_21():
    rho = _rand_dm(2, seed=12)
    res = apply_operation(qml.S(0), rho)
    S = np.array([[1, 0], [0, 1j]], dtype=complex)
    expected = S @ rho @ S.conj().T
    np.testing.assert_allclose(res, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_apply_phaseshift_fractional_s4_22():
    rho = _rand_dm(2, seed=13)
    phi = 0.73
    res = apply_operation(qml.PhaseShift(phi, wires=0), rho)
    P = np.array([[1, 0], [0, np.exp(1j * phi)]], dtype=complex)
    expected = P @ rho @ P.conj().T
    np.testing.assert_allclose(res, expected, rtol=1e-10, atol=1e-12)
    assert abs(np.imag(res[1, 1])) > 1e-06 or abs(np.imag(res[0, 1])) > 1e-06

def test_qsc_r1_apply_cnot_exact_s4_23():
    rho = _rand_dm(4, seed=15).reshape(2, 2, 2, 2)
    res = apply_operation(qml.CNOT(wires=[0, 1]), rho)
    CNOT = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)
    expected = (CNOT @ rho.reshape(4, 4) @ CNOT).reshape(2, 2, 2, 2)
    np.testing.assert_allclose(res, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_apply_swap_exact_s4_24():
    rho = _rand_dm(4, seed=16).reshape(2, 2, 2, 2)
    res = apply_operation(qml.SWAP(wires=[0, 1]), rho)
    SWAP = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)
    expected = (SWAP @ rho.reshape(4, 4) @ SWAP).reshape(2, 2, 2, 2)
    np.testing.assert_allclose(res, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_apply_cz_exact_s4_25():
    rho = _rand_dm(4, seed=17).reshape(2, 2, 2, 2)
    res = apply_operation(qml.CZ(wires=[0, 1]), rho)
    CZ = np.diag([1, 1, 1, -1]).astype(complex)
    expected = (CZ @ rho.reshape(4, 4) @ CZ).reshape(2, 2, 2, 2)
    np.testing.assert_allclose(res, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_apply_toffoli_exact_s4_26():
    rho = _rand_dm(8, seed=18).reshape(2, 2, 2, 2, 2, 2)
    res = apply_operation(qml.Toffoli(wires=[0, 1, 2]), rho)
    U = np.eye(8, dtype=complex)
    U[6, 6] = 0
    U[7, 7] = 0
    U[6, 7] = 1
    U[7, 6] = 1
    expected = (U @ rho.reshape(8, 8) @ U).reshape(2, 2, 2, 2, 2, 2)
    np.testing.assert_allclose(res, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_apply_diagonal_unitary_exact_s4_27():
    rho = _rand_dm(4, seed=19).reshape(2, 2, 2, 2)
    op = qml.CZ(wires=[0, 1])
    res = apply_diagonal_unitary(op, rho)
    CZ = np.diag([1, 1, 1, -1]).astype(complex)
    expected = (CZ @ rho.reshape(4, 4) @ CZ).reshape(2, 2, 2, 2)
    np.testing.assert_allclose(res, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_apply_diagonal_unitary_phase_shift_s4_28():
    rho = _rand_dm(2, seed=20)
    op = qml.PhaseShift(0.5, wires=0)
    res = apply_diagonal_unitary(op, rho)
    P = np.diag([1, np.exp(1j * 0.5)]).astype(complex)
    expected = P @ rho @ P.conj().T
    np.testing.assert_allclose(res, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_apply_density_matrix_full_replace_s4_29():
    rho_old = _rand_dm(2, seed=21)
    rho_new = _rand_dm(2, seed=22)
    op = qml.QubitDensityMatrix(rho_new, wires=0)
    res = apply_density_matrix(op, rho_old)
    np.testing.assert_allclose(res, rho_new, rtol=1e-10, atol=1e-12)

def test_qsc_r1_apply_density_matrix_partial_2qubit_s4_30():
    rho = _rand_dm(4, seed=23).reshape(2, 2, 2, 2)
    rho_new = _rand_dm(2, seed=24)
    op = qml.QubitDensityMatrix(rho_new, wires=1)
    res = apply_density_matrix(op, rho)
    rho_2d = rho.reshape(4, 4)
    sigma = qml.math.partial_trace(rho_2d, indices=[1])
    expected = np.kron(sigma, rho_new).reshape(2, 2, 2, 2)
    np.testing.assert_allclose(res, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_apply_density_matrix_partial_qubit0_s4_31():
    rho = _rand_dm(4, seed=25).reshape(2, 2, 2, 2)
    rho_new = _rand_dm(2, seed=26)
    op = qml.QubitDensityMatrix(rho_new, wires=0)
    res = apply_density_matrix(op, rho)
    rho_2d = rho.reshape(4, 4)
    sigma = qml.math.partial_trace(rho_2d, indices=[0])
    expected = np.kron(rho_new, sigma).reshape(2, 2, 2, 2)
    np.testing.assert_allclose(res, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_reorder_after_kron_identity_s4_32():
    rho = _rand_dm(4, seed=27).reshape(2, 2, 2, 2)
    res = reorder_after_kron(rho, [0, 1], [], False)
    np.testing.assert_allclose(res, rho, rtol=1e-12, atol=1e-12)

def test_qsc_r1_reorder_after_kron_swap_s4_33():
    rho = _rand_dm(4, seed=28).reshape(2, 2, 2, 2)
    res = reorder_after_kron(rho, [1], [0], False)
    expected = np.transpose(rho, (1, 0, 3, 2))
    np.testing.assert_allclose(res, expected, rtol=1e-12, atol=1e-12)

def test_qsc_r1_apply_symmetric_real_op_cnot_s4_34():
    rho = _rand_dm(4, seed=29).reshape(2, 2, 2, 2)
    res = apply_symmetric_real_op(qml.CNOT(wires=[0, 1]), rho)
    CNOT = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)
    expected = (CNOT @ rho.reshape(4, 4) @ CNOT).reshape(2, 2, 2, 2)
    np.testing.assert_allclose(res, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_apply_symmetric_real_op_swap_s4_35():
    rho = _rand_dm(4, seed=30).reshape(2, 2, 2, 2)
    res = apply_symmetric_real_op(qml.SWAP(wires=[0, 1]), rho)
    SWAP = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)
    expected = (SWAP @ rho.reshape(4, 4) @ SWAP).reshape(2, 2, 2, 2)
    np.testing.assert_allclose(res, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_apply_grover_2qubit_s4_36():
    rho = _rand_dm(4, seed=31).reshape(2, 2, 2, 2)
    op = qml.GroverOperator(wires=[0, 1])
    res = apply_grover(op, rho)
    U = op.matrix()
    expected = (U @ rho.reshape(4, 4) @ U.conj().T).reshape(2, 2, 2, 2)
    np.testing.assert_allclose(res, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_apply_snapshot_no_debugger_s4_37():
    rho = _rand_dm(2, seed=32)
    op = qml.Snapshot()
    res = apply_snapshot(op, rho)
    np.testing.assert_allclose(res, rho, rtol=1e-12, atol=1e-12)

def test_qsc_r1_apply_paulix_batched_s4_38():
    rho = np.stack([_rand_dm(2, seed=34), _rand_dm(2, seed=35)])
    res = apply_operation(qml.X(0), rho, is_state_batched=True)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    expected = np.stack([X @ rho[0] @ X, X @ rho[1] @ X])
    np.testing.assert_allclose(res, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_apply_pauliz_batched_s4_39():
    rho = np.stack([_rand_dm(2, seed=36), _rand_dm(2, seed=37)])
    res = apply_operation(qml.Z(0), rho, is_state_batched=True)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    expected = np.stack([Z @ rho[0] @ Z, Z @ rho[1] @ Z])
    np.testing.assert_allclose(res, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_apply_T_batched_s4_40():
    rho = np.stack([_rand_dm(2, seed=38), _rand_dm(2, seed=39)])
    res = apply_operation(qml.T(0), rho, is_state_batched=True)
    T = np.array([[1, 0], [0, np.exp(1j * np.pi / 4)]], dtype=complex)
    expected = np.stack([T @ rho[0] @ T.conj().T, T @ rho[1] @ T.conj().T])
    np.testing.assert_allclose(res, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_apply_S_batched_s4_41():
    rho = np.stack([_rand_dm(2, seed=40), _rand_dm(2, seed=41)])
    res = apply_operation(qml.S(0), rho, is_state_batched=True)
    S = np.array([[1, 0], [0, 1j]], dtype=complex)
    expected = np.stack([S @ rho[0] @ S.conj().T, S @ rho[1] @ S.conj().T])
    np.testing.assert_allclose(res, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_T_involution_roundtrip_s4_42():
    rho = _rand_dm(2, seed=42)
    r1 = apply_operation(qml.T(0), rho)
    r2 = apply_operation(qml.adjoint(qml.T(0)), r1)
    np.testing.assert_allclose(r2, rho, rtol=1e-10, atol=1e-12)

def test_qsc_r1_S_involution_roundtrip_s4_43():
    rho = _rand_dm(2, seed=43)
    r1 = apply_operation(qml.S(0), rho)
    r2 = apply_operation(qml.adjoint(qml.S(0)), r1)
    np.testing.assert_allclose(r2, rho, rtol=1e-10, atol=1e-12)

def test_qsc_r1_phaseshift_involution_roundtrip_s4_44():
    rho = _rand_dm(2, seed=44)
    phi = 0.37
    r1 = apply_operation(qml.PhaseShift(phi, wires=0), rho)
    r2 = apply_operation(qml.PhaseShift(-phi, wires=0), r1)
    np.testing.assert_allclose(r2, rho, rtol=1e-10, atol=1e-12)

def test_qsc_r1_X_involution_s4_45():
    rho = _rand_dm(2, seed=45)
    r1 = apply_operation(qml.X(0), rho)
    r2 = apply_operation(qml.X(0), r1)
    np.testing.assert_allclose(r2, rho, rtol=1e-10, atol=1e-12)

def test_qsc_r1_CNOT_involution_s4_46():
    rho = _rand_dm(4, seed=46).reshape(2, 2, 2, 2)
    r1 = apply_operation(qml.CNOT(wires=[0, 1]), rho)
    r2 = apply_operation(qml.CNOT(wires=[0, 1]), r1)
    np.testing.assert_allclose(r2, rho, rtol=1e-10, atol=1e-12)

def test_qsc_r1_local_unitary_covariance_s4_47():
    rho = _rand_dm(2, seed=47)
    U = _rand_unitary(2, seed=48)
    V = _rand_unitary(2, seed=49)
    opU = qml.QubitUnitary(U, wires=0)
    opV = qml.QubitUnitary(V, wires=0)
    r1 = apply_operation(opV, apply_operation(opU, rho))
    expected = V @ U @ rho @ U.conj().T @ V.conj().T
    np.testing.assert_allclose(r1, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_trace_preserved_unitary_s4_48():
    rho = _rand_dm(4, seed=50).reshape(2, 2, 2, 2)
    for op in [qml.CNOT(wires=[0, 1]), qml.SWAP(wires=[0, 1]), qml.CZ(wires=[0, 1]), qml.X(0), qml.Z(1)]:
        res = apply_operation(op, rho)
        assert abs(np.trace(res.reshape(4, 4)) - 1.0) < 1e-10

def test_qsc_r1_trace_preserved_channel_s4_49():
    rho = _rand_dm(2, seed=51)
    op = qml.AmplitudeDamping(0.3, wires=0)
    res = apply_operation(op, rho)
    assert abs(np.trace(res) - 1.0) < 1e-10

def test_qsc_r1_hermiticity_preserved_s4_50():
    rho = _rand_dm(2, seed=52)
    for op in [qml.X(0), qml.Z(0), qml.T(0), qml.S(0), qml.PhaseShift(0.37, wires=0)]:
        res = apply_operation(op, rho)
        np.testing.assert_allclose(res, res.conj().T, rtol=1e-10, atol=1e-12)

def test_qsc_r1_psd_preserved_s4_51():
    rho = _rand_dm(2, seed=53)
    for op in [qml.X(0), qml.Z(0), qml.T(0), qml.S(0), qml.PhaseShift(0.37, wires=0)]:
        res = apply_operation(op, rho)
        eigvals = np.linalg.eigvalsh(res)
        assert np.all(eigvals > -1e-10)

def test_qsc_r1_asymmetric_2qubit_controlled_s4_52():
    rho = _rand_dm(4, seed=54).reshape(2, 2, 2, 2)
    op = qml.CRX(0.37, wires=[0, 1])
    res = apply_operation(op, rho)
    U = op.matrix()
    expected = (U @ rho.reshape(4, 4) @ U.conj().T).reshape(2, 2, 2, 2)
    np.testing.assert_allclose(res, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_asymmetric_2qubit_cry_s4_53():
    rho = _rand_dm(4, seed=55).reshape(2, 2, 2, 2)
    op = qml.CRY(0.73, wires=[0, 1])
    res = apply_operation(op, rho)
    U = op.matrix()
    expected = (U @ rho.reshape(4, 4) @ U.conj().T).reshape(2, 2, 2, 2)
    np.testing.assert_allclose(res, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_complex_phase_state_evolution_s4_54():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    rho = np.outer(psi, psi.conj())
    res = apply_operation(qml.T(0), rho)
    T = np.array([[1, 0], [0, np.exp(1j * np.pi / 4)]], dtype=complex)
    expected = T @ rho @ T.conj().T
    np.testing.assert_allclose(res, expected, rtol=1e-10, atol=1e-12)
    assert abs(np.imag(res[0, 1])) > 1e-06

def test_qsc_r1_einsum_batched_op_s4_55():
    rho = _rand_dm(2, seed=57)
    op = qml.PhaseShift(np.array([0.1, 0.5, 0.9]), wires=0)
    res = apply_operation_einsum(op, rho)
    assert res.shape == (3, 2, 2)
    for i, phi in enumerate([0.1, 0.5, 0.9]):
        P = np.diag([1, np.exp(1j * phi)]).astype(complex)
        expected = P @ rho @ P.conj().T
        np.testing.assert_allclose(res[i], expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_tensordot_3qubit_s4_56():
    rho = _rand_dm(8, seed=58).reshape(2, 2, 2, 2, 2, 2)
    op = qml.Toffoli(wires=[0, 1, 2])
    res = apply_operation_tensordot(op, rho)
    U = op.matrix()
    expected = (U @ rho.reshape(8, 8) @ U).reshape(2, 2, 2, 2, 2, 2)
    np.testing.assert_allclose(res, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_default_dispatch_3qubit_s4_57():
    rho = _rand_dm(8, seed=59).reshape(2, 2, 2, 2, 2, 2)
    op = qml.Toffoli(wires=[0, 1, 2])
    res = apply_operation(op, rho)
    U = op.matrix()
    expected = (U @ rho.reshape(8, 8) @ U).reshape(2, 2, 2, 2, 2, 2)
    np.testing.assert_allclose(res, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_qubit_unitary_general_complex_s4_58():
    rho = _rand_dm(2, seed=60)
    U = _rand_unitary(2, seed=61)
    op = qml.QubitUnitary(U, wires=0)
    res = apply_operation(op, rho)
    expected = U @ rho @ U.conj().T
    np.testing.assert_allclose(res, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_kraus_channel_depolarizing_s4_59():
    rho = _rand_dm(2, seed=62)
    op = qml.DepolarizingChannel(0.3, wires=0)
    res = apply_operation(op, rho)
    ks = op.kraus_matrices()
    expected = sum((k @ rho @ k.conj().T for k in ks))
    np.testing.assert_allclose(res, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_bitflip_channel_s4_60():
    rho = _rand_dm(2, seed=63)
    op = qml.BitFlip(0.2, wires=0)
    res = apply_operation(op, rho)
    ks = op.kraus_matrices()
    expected = sum((k @ rho @ k.conj().T for k in ks))
    np.testing.assert_allclose(res, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_phaseflip_channel_s4_61():
    rho = _rand_dm(2, seed=64)
    op = qml.PhaseFlip(0.2, wires=0)
    res = apply_operation(op, rho)
    ks = op.kraus_matrices()
    expected = sum((k @ rho @ k.conj().T for k in ks))
    np.testing.assert_allclose(res, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_reset_error_channel_s4_62():
    rho = _rand_dm(2, seed=65)
    op = qml.ResetError(0.1, 0.2, wires=0)
    res = apply_operation(op, rho)
    ks = op.kraus_matrices()
    expected = sum((k @ rho @ k.conj().T for k in ks))
    np.testing.assert_allclose(res, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_hadamard_exact_s4_63():
    rho = _rand_dm(2, seed=66)
    op = qml.Hadamard(0)
    res = apply_operation(op, rho)
    H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
    expected = H @ rho @ H.conj().T
    np.testing.assert_allclose(res, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_rx_exact_s4_64():
    rho = _rand_dm(2, seed=67)
    theta = 0.37
    op = qml.RX(theta, wires=0)
    res = apply_operation(op, rho)
    U = op.matrix()
    expected = U @ rho @ U.conj().T
    np.testing.assert_allclose(res, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_ry_exact_s4_65():
    rho = _rand_dm(2, seed=68)
    theta = 0.73
    op = qml.RY(theta, wires=0)
    res = apply_operation(op, rho)
    U = op.matrix()
    expected = U @ rho @ U.conj().T
    np.testing.assert_allclose(res, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_rz_exact_s4_66():
    rho = _rand_dm(2, seed=69)
    theta = 0.37
    op = qml.RZ(theta, wires=0)
    res = apply_operation(op, rho)
    U = op.matrix()
    expected = U @ rho @ U.conj().T
    np.testing.assert_allclose(res, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_rot_exact_s4_67():
    rho = _rand_dm(2, seed=70)
    op = qml.Rot(0.37, 0.73, 0.11, wires=0)
    res = apply_operation(op, rho)
    U = op.matrix()
    expected = U @ rho @ U.conj().T
    np.testing.assert_allclose(res, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_isingxx_exact_s4_68():
    rho = _rand_dm(4, seed=71).reshape(2, 2, 2, 2)
    op = qml.IsingXX(0.37, wires=[0, 1])
    res = apply_operation(op, rho)
    U = op.matrix()
    expected = (U @ rho.reshape(4, 4) @ U.conj().T).reshape(2, 2, 2, 2)
    np.testing.assert_allclose(res, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_isingyy_exact_s4_69():
    rho = _rand_dm(4, seed=72).reshape(2, 2, 2, 2)
    op = qml.IsingYY(0.73, wires=[0, 1])
    res = apply_operation(op, rho)
    U = op.matrix()
    expected = (U @ rho.reshape(4, 4) @ U.conj().T).reshape(2, 2, 2, 2)
    np.testing.assert_allclose(res, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_isingzz_exact_s4_70():
    rho = _rand_dm(4, seed=73).reshape(2, 2, 2, 2)
    op = qml.IsingZZ(0.37, wires=[0, 1])
    res = apply_operation(op, rho)
    U = op.matrix()
    expected = (U @ rho.reshape(4, 4) @ U.conj().T).reshape(2, 2, 2, 2)
    np.testing.assert_allclose(res, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_multicontrolledx_exact_s4_71():
    rho = _rand_dm(8, seed=74).reshape(2, 2, 2, 2, 2, 2)
    op = qml.MultiControlledX(wires=[0, 1, 2])
    res = apply_operation(op, rho)
    U = op.matrix()
    expected = (U @ rho.reshape(8, 8) @ U).reshape(2, 2, 2, 2, 2, 2)
    np.testing.assert_allclose(res, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_cswap_exact_s4_72():
    rho = _rand_dm(8, seed=75).reshape(2, 2, 2, 2, 2, 2)
    op = qml.CSWAP(wires=[0, 1, 2])
    res = apply_operation(op, rho)
    U = op.matrix()
    expected = (U @ rho.reshape(8, 8) @ U).reshape(2, 2, 2, 2, 2, 2)
    np.testing.assert_allclose(res, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_ch_exact_s4_73():
    rho = _rand_dm(4, seed=76).reshape(2, 2, 2, 2)
    op = qml.CH(wires=[0, 1])
    res = apply_operation(op, rho)
    U = op.matrix()
    expected = (U @ rho.reshape(4, 4) @ U.conj().T).reshape(2, 2, 2, 2)
    np.testing.assert_allclose(res, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_cy_exact_s4_74():
    rho = _rand_dm(4, seed=77).reshape(2, 2, 2, 2)
    op = qml.CY(wires=[0, 1])
    res = apply_operation(op, rho)
    U = op.matrix()
    expected = (U @ rho.reshape(4, 4) @ U.conj().T).reshape(2, 2, 2, 2)
    np.testing.assert_allclose(res, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_cz_diagonal_path_s4_75():
    rho = _rand_dm(4, seed=78).reshape(2, 2, 2, 2)
    op = qml.CZ(wires=[0, 1])
    res = apply_operation(op, rho)
    CZ = np.diag([1, 1, 1, -1]).astype(complex)
    expected = (CZ @ rho.reshape(4, 4) @ CZ).reshape(2, 2, 2, 2)
    np.testing.assert_allclose(res, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_controlled_phase_shift_s4_76():
    rho = _rand_dm(4, seed=79).reshape(2, 2, 2, 2)
    phi = 0.37
    op = qml.ControlledPhaseShift(phi, wires=[0, 1])
    res = apply_operation(op, rho)
    U = op.matrix()
    expected = (U @ rho.reshape(4, 4) @ U.conj().T).reshape(2, 2, 2, 2)
    np.testing.assert_allclose(res, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_crz_exact_s4_77():
    rho = _rand_dm(4, seed=80).reshape(2, 2, 2, 2)
    op = qml.CRZ(0.37, wires=[0, 1])
    res = apply_operation(op, rho)
    U = op.matrix()
    expected = (U @ rho.reshape(4, 4) @ U.conj().T).reshape(2, 2, 2, 2)
    np.testing.assert_allclose(res, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_siswap_exact_s4_78():
    rho = _rand_dm(4, seed=81).reshape(2, 2, 2, 2)
    op = qml.SISWAP(wires=[0, 1])
    res = apply_operation(op, rho)
    U = op.matrix()
    expected = (U @ rho.reshape(4, 4) @ U.conj().T).reshape(2, 2, 2, 2)
    np.testing.assert_allclose(res, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_sqisw_exact_s4_79():
    rho = _rand_dm(4, seed=82).reshape(2, 2, 2, 2)
    op = qml.SQISW(wires=[0, 1])
    res = apply_operation(op, rho)
    U = op.matrix()
    expected = (U @ rho.reshape(4, 4) @ U.conj().T).reshape(2, 2, 2, 2)
    np.testing.assert_allclose(res, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_pauliY_exact_s4_80():
    rho = _rand_dm(2, seed=84)
    op = qml.Y(0)
    res = apply_operation(op, rho)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    expected = Y @ rho @ Y.conj().T
    np.testing.assert_allclose(res, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_pauliY_2qubit_s4_81():
    rho = _rand_dm(4, seed=85).reshape(2, 2, 2, 2)
    op = qml.Y(1)
    res = apply_operation(op, rho)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    I = np.eye(2, dtype=complex)
    U = np.kron(I, Y)
    expected = (U @ rho.reshape(4, 4) @ U.conj().T).reshape(2, 2, 2, 2)
    np.testing.assert_allclose(res, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_identity_2qubit_s4_82():
    rho = _rand_dm(4, seed=86).reshape(2, 2, 2, 2)
    op = qml.Identity(1)
    res = apply_operation(op, rho)
    np.testing.assert_allclose(res, rho, rtol=1e-12, atol=1e-12)

def test_qsc_r1_global_phase_2qubit_s4_83():
    rho = _rand_dm(4, seed=87).reshape(2, 2, 2, 2)
    phi = 0.73
    op = qml.GlobalPhase(phi, wires=[0, 1])
    res = apply_operation(op, rho)
    expected = np.exp(1j * phi) * rho * np.exp(-1j * phi)
    np.testing.assert_allclose(res, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_density_matrix_3qubit_partial_s4_84():
    rho = _rand_dm(8, seed=88).reshape(2, 2, 2, 2, 2, 2)
    rho_new = _rand_dm(2, seed=89)
    op = qml.QubitDensityMatrix(rho_new, wires=2)
    res = apply_density_matrix(op, rho)
    rho_2d = rho.reshape(8, 8)
    sigma = qml.math.partial_trace(rho_2d, indices=[2])
    expected = np.kron(sigma, rho_new).reshape(2, 2, 2, 2, 2, 2)
    np.testing.assert_allclose(res, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_density_matrix_3qubit_middle_s4_85():
    rho = _rand_dm(8, seed=90).reshape(2, 2, 2, 2, 2, 2)
    rho_new = _rand_dm(2, seed=91)
    op = qml.QubitDensityMatrix(rho_new, wires=1)
    res = apply_density_matrix(op, rho)
    rho_2d = rho.reshape(8, 8)
    sigma = qml.math.partial_trace(rho_2d, indices=[1])
    kron_res = np.kron(sigma, rho_new).reshape(2, 2, 2, 2, 2, 2)
    expected = np.transpose(kron_res, (0, 2, 1, 3, 5, 4))
    np.testing.assert_allclose(res, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_density_matrix_batched_s4_86():
    rho = np.stack([_rand_dm(2, seed=92), _rand_dm(2, seed=93)])
    rho_new = _rand_dm(2, seed=94)
    op = qml.QubitDensityMatrix(rho_new, wires=0)
    res = apply_density_matrix(op, rho, is_state_batched=True)
    assert res.shape == (2, 2, 2)
    for i in range(2):
        np.testing.assert_allclose(res[i], rho_new, rtol=1e-10, atol=1e-12)

def test_qsc_r1_density_matrix_batched_partial_s4_87():
    rho = np.stack([_rand_dm(4, seed=95).reshape(2, 2, 2, 2), _rand_dm(4, seed=96).reshape(2, 2, 2, 2)])
    rho_new = _rand_dm(2, seed=97)
    op = qml.QubitDensityMatrix(rho_new, wires=1)
    res = apply_density_matrix(op, rho, is_state_batched=True)
    assert res.shape == (2, 2, 2, 2, 2)
    for i in range(2):
        rho_2d = rho[i].reshape(4, 4)
        sigma = qml.math.partial_trace(rho_2d, indices=[1])
        expected = np.kron(sigma, rho_new).reshape(2, 2, 2, 2)
        np.testing.assert_allclose(res[i], expected, rtol=1e-10, atol=1e-12)

# === Segment 5 ===
import numpy as np
import pytest
import pennylane as qml
from pennylane import math
from pennylane.devices.qubit_mixed.apply_operation import apply_operation, apply_operation_einsum, apply_operation_tensordot, apply_diagonal_unitary, apply_symmetric_real_op, apply_grover, apply_density_matrix, apply_identity, apply_global_phase, apply_paulix, apply_pauliz, apply_T, apply_S, apply_phaseshift, apply_snapshot, reorder_after_kron, _get_slice, _phase_shift, _get_num_wires, _conjugate_state_with, _get_dagger_symmetric_real_op

def _random_dm_s5(d, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    return rho / np.trace(rho)

def _dm_to_tensor(rho, n):
    """Reshape (2^n, 2^n) density matrix to (2,)*2n tensor."""
    return rho.reshape((2,) * (2 * n))

def _tensor_to_dm(t, n):
    return t.reshape(2 ** n, 2 ** n)

def test_qsc_r2_pauliz_exact_action_single_qubit_s5_1():
    """apply_pauliz must implement Z rho Z on a complex non-diagonal density matrix."""
    rho = _random_dm_s5(2, seed=7)
    state = _dm_to_tensor(rho, 1)
    op = qml.Z(0)
    res = apply_pauliz(op, state, is_state_batched=False)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    expected = Z @ rho @ Z.conj().T
    np.testing.assert_allclose(_tensor_to_dm(res, 1), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauliz_two_qubit_wire0_and_wire1_s5_2():
    """apply_pauliz on wire 0 vs wire 1 must match explicit kron action."""
    rho = _random_dm_s5(4, seed=11)
    state = _dm_to_tensor(rho, 2)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    I = np.eye(2, dtype=complex)
    res0 = apply_pauliz(qml.Z(0), state, is_state_batched=False)
    exp0 = np.kron(Z, I) @ rho @ np.kron(Z, I).conj().T
    np.testing.assert_allclose(_tensor_to_dm(res0, 2), exp0, rtol=1e-06, atol=1e-07)
    res1 = apply_pauliz(qml.Z(1), state, is_state_batched=False)
    exp1 = np.kron(I, Z) @ rho @ np.kron(I, Z).conj().T
    np.testing.assert_allclose(_tensor_to_dm(res1, 2), exp1, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauliz_involution_s5_3():
    """Z^2 = I, so applying twice returns the original state."""
    rho = _random_dm_s5(2, seed=13)
    state = _dm_to_tensor(rho, 1)
    res = apply_pauliz(qml.Z(0), state, is_state_batched=False)
    res2 = apply_pauliz(qml.Z(0), res, is_state_batched=False)
    np.testing.assert_allclose(_tensor_to_dm(res2, 1), rho, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauliz_batched_state_s5_4():
    """apply_pauliz with is_state_batched=True on a batch of density matrices."""
    rho1 = _random_dm_s5(2, seed=21)
    rho2 = _random_dm_s5(2, seed=22)
    batch = np.stack([_dm_to_tensor(rho1, 1), _dm_to_tensor(rho2, 1)], axis=0)
    res = apply_pauliz(qml.Z(0), batch, is_state_batched=True)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    for i, rho in enumerate([rho1, rho2]):
        expected = Z @ rho @ Z.conj().T
        np.testing.assert_allclose(_tensor_to_dm(res[i], 1), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_T_exact_action_single_qubit_s5_5():
    """apply_T must implement T rho T^dagger with T = diag(1, exp(i pi/4))."""
    rho = _random_dm_s5(2, seed=31)
    state = _dm_to_tensor(rho, 1)
    res = apply_T(qml.T(0), state, is_state_batched=False)
    T = np.diag([1.0, np.exp(1j * np.pi / 4)]).astype(complex)
    expected = T @ rho @ T.conj().T
    np.testing.assert_allclose(_tensor_to_dm(res, 1), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_T_two_qubit_wire1_s5_6():
    """apply_T on wire 1 of a 2-qubit state matches kron(I, T) action."""
    rho = _random_dm_s5(4, seed=33)
    state = _dm_to_tensor(rho, 2)
    T = np.diag([1.0, np.exp(1j * np.pi / 4)]).astype(complex)
    I = np.eye(2, dtype=complex)
    res = apply_T(qml.T(1), state, is_state_batched=False)
    U = np.kron(I, T)
    expected = U @ rho @ U.conj().T
    np.testing.assert_allclose(_tensor_to_dm(res, 2), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_T_batched_state_s5_7():
    """apply_T with is_state_batched=True on a batch."""
    rho1 = _random_dm_s5(2, seed=41)
    rho2 = _random_dm_s5(2, seed=42)
    batch = np.stack([_dm_to_tensor(rho1, 1), _dm_to_tensor(rho2, 1)], axis=0)
    res = apply_T(qml.T(0), batch, is_state_batched=True)
    T = np.diag([1.0, np.exp(1j * np.pi / 4)]).astype(complex)
    for i, rho in enumerate([rho1, rho2]):
        expected = T @ rho @ T.conj().T
        np.testing.assert_allclose(_tensor_to_dm(res[i], 1), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_phaseshift_exact_action_single_qubit_s5_8():
    """apply_phaseshift must implement diag(1, exp(i phi)) rho diag(1, exp(-i phi))."""
    phi = 0.37
    rho = _random_dm_s5(2, seed=51)
    state = _dm_to_tensor(rho, 1)
    op = qml.PhaseShift(phi, wires=0)
    res = apply_phaseshift(op, state, is_state_batched=False)
    U = np.diag([1.0, np.exp(1j * phi)]).astype(complex)
    expected = U @ rho @ U.conj().T
    np.testing.assert_allclose(_tensor_to_dm(res, 1), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_phaseshift_two_qubit_wire0_s5_9():
    """apply_phaseshift on wire 0 of a 2-qubit state."""
    phi = 0.73
    rho = _random_dm_s5(4, seed=53)
    state = _dm_to_tensor(rho, 2)
    op = qml.PhaseShift(phi, wires=0)
    res = apply_phaseshift(op, state, is_state_batched=False)
    U = np.diag([1.0, np.exp(1j * phi)]).astype(complex)
    I = np.eye(2, dtype=complex)
    expected = np.kron(U, I) @ rho @ np.kron(U, I).conj().T
    np.testing.assert_allclose(_tensor_to_dm(res, 2), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_phaseshift_two_qubit_wire1_s5_10():
    """apply_phaseshift on wire 1 of a 2-qubit state."""
    phi = 0.29
    rho = _random_dm_s5(4, seed=55)
    state = _dm_to_tensor(rho, 2)
    op = qml.PhaseShift(phi, wires=1)
    res = apply_phaseshift(op, state, is_state_batched=False)
    U = np.diag([1.0, np.exp(1j * phi)]).astype(complex)
    I = np.eye(2, dtype=complex)
    expected = np.kron(I, U) @ rho @ np.kron(I, U).conj().T
    np.testing.assert_allclose(_tensor_to_dm(res, 2), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_phaseshift_round_trip_inverse_s5_11():
    """PhaseShift(phi) followed by PhaseShift(-phi) returns the original state."""
    phi = 0.61
    rho = _random_dm_s5(2, seed=57)
    state = _dm_to_tensor(rho, 1)
    res = apply_phaseshift(qml.PhaseShift(phi, wires=0), state, is_state_batched=False)
    res = apply_phaseshift(qml.PhaseShift(-phi, wires=0), res, is_state_batched=False)
    np.testing.assert_allclose(_tensor_to_dm(res, 1), rho, rtol=1e-06, atol=1e-07)

def test_qsc_r2_phaseshift_batched_state_s5_12():
    """apply_phaseshift with is_state_batched=True on a batch."""
    phi = 0.41
    rho1 = _random_dm_s5(2, seed=61)
    rho2 = _random_dm_s5(2, seed=62)
    batch = np.stack([_dm_to_tensor(rho1, 1), _dm_to_tensor(rho2, 1)], axis=0)
    op = qml.PhaseShift(phi, wires=0)
    res = apply_phaseshift(op, batch, is_state_batched=True)
    U = np.diag([1.0, np.exp(1j * phi)]).astype(complex)
    for i, rho in enumerate([rho1, rho2]):
        expected = U @ rho @ U.conj().T
        np.testing.assert_allclose(_tensor_to_dm(res[i], 1), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_phaseshift_batched_params_s5_13():
    """apply_phaseshift with batched parameters (op.batch_size is not None)."""
    phis = np.array([0.1, 0.5, 0.9])
    rho = _random_dm_s5(2, seed=71)
    state = _dm_to_tensor(rho, 1)
    op = qml.PhaseShift(phis, wires=0)
    assert op.batch_size == 3
    res = apply_phaseshift(op, state, is_state_batched=False)
    assert res.shape[0] == 3
    for i, phi in enumerate(phis):
        U = np.diag([1.0, np.exp(1j * phi)]).astype(complex)
        expected = U @ rho @ U.conj().T
        np.testing.assert_allclose(_tensor_to_dm(res[i], 1), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_phaseshift_batched_params_batched_state_s5_14():
    """apply_phaseshift with batched params AND batched state."""
    phis = np.array([0.2, 0.6])
    rho1 = _random_dm_s5(2, seed=81)
    rho2 = _random_dm_s5(2, seed=82)
    batch = np.stack([_dm_to_tensor(rho1, 1), _dm_to_tensor(rho2, 1)], axis=0)
    op = qml.PhaseShift(phis, wires=0)
    assert op.batch_size == 2
    res = apply_phaseshift(op, batch, is_state_batched=True)
    assert res.shape[0] == 2
    for i, phi in enumerate(phis):
        U = np.diag([1.0, np.exp(1j * phi)]).astype(complex)
        rho = [rho1, rho2][i]
        expected = U @ rho @ U.conj().T
        np.testing.assert_allclose(_tensor_to_dm(res[i], 1), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_dispatch_pauliz_matches_direct_s5_15():
    """apply_operation dispatch for Z must match apply_pauliz directly."""
    rho = _random_dm_s5(2, seed=91)
    state = _dm_to_tensor(rho, 1)
    op = qml.Z(0)
    res_dispatch = apply_operation(op, state, is_state_batched=False)
    res_direct = apply_pauliz(op, state, is_state_batched=False)
    np.testing.assert_allclose(res_dispatch, res_direct, rtol=1e-06, atol=1e-07)

def test_qsc_r2_dispatch_T_matches_direct_s5_16():
    """apply_operation dispatch for T must match apply_T directly."""
    rho = _random_dm_s5(2, seed=93)
    state = _dm_to_tensor(rho, 1)
    op = qml.T(0)
    res_dispatch = apply_operation(op, state, is_state_batched=False)
    res_direct = apply_T(op, state, is_state_batched=False)
    np.testing.assert_allclose(res_dispatch, res_direct, rtol=1e-06, atol=1e-07)

def test_qsc_r2_dispatch_phaseshift_matches_direct_s5_17():
    """apply_operation dispatch for PhaseShift must match apply_phaseshift directly."""
    rho = _random_dm_s5(2, seed=95)
    state = _dm_to_tensor(rho, 1)
    op = qml.PhaseShift(0.37, wires=0)
    res_dispatch = apply_operation(op, state, is_state_batched=False)
    res_direct = apply_phaseshift(op, state, is_state_batched=False)
    np.testing.assert_allclose(res_dispatch, res_direct, rtol=1e-06, atol=1e-07)

def test_qsc_r2_einsum_vs_tensordot_pauliz_s5_18():
    """einsum and tensordot paths must agree for Z on a 2-qubit state."""
    rho = _random_dm_s5(4, seed=101)
    state = _dm_to_tensor(rho, 2)
    op = qml.Z(1)
    res_e = apply_operation_einsum(op, state, is_state_batched=False)
    res_t = apply_operation_tensordot(op, state, is_state_batched=False)
    np.testing.assert_allclose(res_e, res_t, rtol=1e-06, atol=1e-07)

def test_qsc_r2_einsum_vs_tensordot_T_s5_19():
    """einsum and tensordot paths must agree for T on a 2-qubit state."""
    rho = _random_dm_s5(4, seed=103)
    state = _dm_to_tensor(rho, 2)
    op = qml.T(0)
    res_e = apply_operation_einsum(op, state, is_state_batched=False)
    res_t = apply_operation_tensordot(op, state, is_state_batched=False)
    np.testing.assert_allclose(res_e, res_t, rtol=1e-06, atol=1e-07)

def test_qsc_r2_einsum_vs_tensordot_phaseshift_s5_20():
    """einsum and tensordot paths must agree for PhaseShift on a 2-qubit state."""
    rho = _random_dm_s5(4, seed=105)
    state = _dm_to_tensor(rho, 2)
    op = qml.PhaseShift(0.73, wires=1)
    res_e = apply_operation_einsum(op, state, is_state_batched=False)
    res_t = apply_operation_tensordot(op, state, is_state_batched=False)
    np.testing.assert_allclose(res_e, res_t, rtol=1e-06, atol=1e-07)

def test_qsc_r2_phase_rich_circuit_composition_s5_21():
    """Compose Z, T, S, PhaseShift and compare against explicit unitary conjugation."""
    rho = _random_dm_s5(2, seed=111)
    state = _dm_to_tensor(rho, 1)
    phi = 0.37
    state = apply_pauliz(qml.Z(0), state, is_state_batched=False)
    state = apply_T(qml.T(0), state, is_state_batched=False)
    state = apply_S(qml.S(0), state, is_state_batched=False)
    state = apply_phaseshift(qml.PhaseShift(phi, wires=0), state, is_state_batched=False)
    Z = np.diag([1.0, -1.0]).astype(complex)
    T = np.diag([1.0, np.exp(1j * np.pi / 4)]).astype(complex)
    S = np.diag([1.0, 1j]).astype(complex)
    P = np.diag([1.0, np.exp(1j * phi)]).astype(complex)
    U = P @ S @ T @ Z
    expected = U @ rho @ U.conj().T
    np.testing.assert_allclose(_tensor_to_dm(state, 1), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauliz_wire_asymmetry_s5_22():
    """Z on wire 0 vs wire 1 must differ for an asymmetric 2-qubit state."""
    rng = np.random.default_rng(121)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    state = _dm_to_tensor(rho, 2)
    res0 = apply_pauliz(qml.Z(0), state, is_state_batched=False)
    res1 = apply_pauliz(qml.Z(1), state, is_state_batched=False)
    assert not np.allclose(res0, res1, atol=1e-06)

@pytest.mark.parametrize('op_factory', [lambda: qml.Z(0), lambda: qml.T(0), lambda: qml.S(0), lambda: qml.PhaseShift(0.37, wires=0)])
def test_qsc_r2_trace_preservation_s5_23(op_factory):
    """Unitary ops must preserve the trace of the density matrix."""
    rho = _random_dm_s5(2, seed=131)
    state = _dm_to_tensor(rho, 1)
    op = op_factory()
    res = apply_operation(op, state, is_state_batched=False)
    res_dm = _tensor_to_dm(res, 1)
    np.testing.assert_allclose(np.trace(res_dm), 1.0, rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('op_factory', [lambda: qml.Z(0), lambda: qml.T(0), lambda: qml.S(0), lambda: qml.PhaseShift(0.73, wires=0)])
def test_qsc_r2_hermiticity_preservation_s5_24(op_factory):
    """Unitary conjugation preserves Hermiticity."""
    rho = _random_dm_s5(2, seed=141)
    state = _dm_to_tensor(rho, 1)
    op = op_factory()
    res = apply_operation(op, state, is_state_batched=False)
    res_dm = _tensor_to_dm(res, 1)
    np.testing.assert_allclose(res_dm, res_dm.conj().T, rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('op_factory', [lambda: qml.Z(0), lambda: qml.T(0), lambda: qml.S(0), lambda: qml.PhaseShift(0.37, wires=0)])
def test_qsc_r2_psd_preservation_s5_25(op_factory):
    """Unitary conjugation preserves positive semi-definiteness."""
    rho = _random_dm_s5(2, seed=151)
    state = _dm_to_tensor(rho, 1)
    op = op_factory()
    res = apply_operation(op, state, is_state_batched=False)
    res_dm = _tensor_to_dm(res, 1)
    eigvals = np.linalg.eigvalsh(res_dm)
    assert np.all(eigvals > -1e-08)

def test_qsc_r2_pauliz_on_plus_state_s5_26():
    """Z|+><+|Z = |-><-|."""
    plus = np.array([1, 1], dtype=complex) / np.sqrt(2)
    rho = np.outer(plus, plus.conj())
    state = _dm_to_tensor(rho, 1)
    res = apply_pauliz(qml.Z(0), state, is_state_batched=False)
    minus = np.array([1, -1], dtype=complex) / np.sqrt(2)
    expected = np.outer(minus, minus.conj())
    np.testing.assert_allclose(_tensor_to_dm(res, 1), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_T_on_plus_state_s5_27():
    """T|+><+|T^dagger has expected off-diagonal phase."""
    plus = np.array([1, 1], dtype=complex) / np.sqrt(2)
    rho = np.outer(plus, plus.conj())
    state = _dm_to_tensor(rho, 1)
    res = apply_T(qml.T(0), state, is_state_batched=False)
    T = np.diag([1.0, np.exp(1j * np.pi / 4)]).astype(complex)
    expected = T @ rho @ T.conj().T
    np.testing.assert_allclose(_tensor_to_dm(res, 1), expected, rtol=1e-06, atol=1e-07)
    res_dm = _tensor_to_dm(res, 1)
    np.testing.assert_allclose(res_dm[0, 1], 0.5 * np.exp(-1j * np.pi / 4), rtol=1e-06, atol=1e-07)

def test_qsc_r2_phaseshift_on_plus_state_s5_28():
    """PhaseShift(phi)|+><+|PhaseShift(-phi) has expected off-diagonal phase."""
    phi = 0.37
    plus = np.array([1, 1], dtype=complex) / np.sqrt(2)
    rho = np.outer(plus, plus.conj())
    state = _dm_to_tensor(rho, 1)
    res = apply_phaseshift(qml.PhaseShift(phi, wires=0), state, is_state_batched=False)
    res_dm = _tensor_to_dm(res, 1)
    np.testing.assert_allclose(res_dm[0, 1], 0.5 * np.exp(-1j * phi), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(res_dm[1, 0], 0.5 * np.exp(1j * phi), rtol=1e-06, atol=1e-07)

def test_qsc_r2_phase_shift_helper_exact_s5_29():
    """_phase_shift multiplies the index-1 slice along axis by phase_factor."""
    state = np.arange(8, dtype=complex).reshape(2, 2, 2)
    res = _phase_shift(state, axis=0, phase_factor=1j)
    expected = state.copy()
    expected[1] = state[1] * 1j
    np.testing.assert_allclose(res, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_phase_shift_helper_axis1_s5_30():
    """_phase_shift along axis=1."""
    state = np.arange(8, dtype=complex).reshape(2, 2, 2)
    res = _phase_shift(state, axis=1, phase_factor=-1.0)
    expected = state.copy()
    expected[:, 1, :] = state[:, 1, :] * -1.0
    np.testing.assert_allclose(res, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_get_slice_basic_s5_31():
    """_get_slice returns a tuple with the given index at the given axis."""
    res = _get_slice(1, 1, 3)
    assert res == (slice(None), 1, slice(None))

def test_qsc_r2_get_slice_axis0_s5_32():
    res = _get_slice(0, 0, 2)
    assert res == (0, slice(None))

def test_qsc_r2_get_num_wires_single_qubit_s5_33():
    state = np.zeros((2, 2), dtype=complex)
    assert _get_num_wires(state, False) == 1

def test_qsc_r2_get_num_wires_two_qubit_s5_34():
    state = np.zeros((2, 2, 2, 2), dtype=complex)
    assert _get_num_wires(state, False) == 2

def test_qsc_r2_get_num_wires_batched_s5_35():
    state = np.zeros((3, 2, 2), dtype=complex)
    assert _get_num_wires(state, True) == 1

def test_qsc_r2_get_dagger_symmetric_real_op_s5_36():
    """_get_dagger_symmetric_real_op shifts wires by num_wires."""
    op = qml.CNOT(wires=[0, 1])
    op_dagger = _get_dagger_symmetric_real_op(op, 2)
    assert list(op_dagger.wires) == [2, 3]

def test_qsc_r2_apply_identity_returns_state_s5_37():
    rho = _random_dm_s5(2, seed=171)
    state = _dm_to_tensor(rho, 1)
    res = apply_identity(qml.Identity(0), state, is_state_batched=False)
    np.testing.assert_allclose(res, state, rtol=1e-06, atol=1e-07)

def test_qsc_r2_apply_global_phase_s5_38():
    """GlobalPhase multiplies the state by exp(i phi)."""
    phi = 0.37
    rho = _random_dm_s5(2, seed=173)
    state = _dm_to_tensor(rho, 1)
    op = qml.GlobalPhase(phi)
    res = apply_global_phase(op, state, is_state_batched=False)
    np.testing.assert_allclose(res, state, rtol=1e-06, atol=1e-07)

def test_qsc_r2_paulix_exact_action_s5_39():
    """apply_paulix must implement X rho X."""
    rho = _random_dm_s5(2, seed=181)
    state = _dm_to_tensor(rho, 1)
    res = apply_paulix(qml.X(0), state, is_state_batched=False)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    expected = X @ rho @ X.conj().T
    np.testing.assert_allclose(_tensor_to_dm(res, 1), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_paulix_two_qubit_wire1_s5_40():
    rho = _random_dm_s5(4, seed=183)
    state = _dm_to_tensor(rho, 2)
    res = apply_paulix(qml.X(1), state, is_state_batched=False)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    I = np.eye(2, dtype=complex)
    expected = np.kron(I, X) @ rho @ np.kron(I, X).conj().T
    np.testing.assert_allclose(_tensor_to_dm(res, 2), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_S_exact_action_s5_41():
    """apply_S must implement S rho S^dagger with S = diag(1, i)."""
    rho = _random_dm_s5(2, seed=191)
    state = _dm_to_tensor(rho, 1)
    res = apply_S(qml.S(0), state, is_state_batched=False)
    S = np.diag([1.0, 1j]).astype(complex)
    expected = S @ rho @ S.conj().T
    np.testing.assert_allclose(_tensor_to_dm(res, 1), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_S_squared_is_Z_s5_42():
    """S^2 = Z, so applying S twice equals applying Z once."""
    rho = _random_dm_s5(2, seed=193)
    state = _dm_to_tensor(rho, 1)
    res_ss = apply_S(qml.S(0), apply_S(qml.S(0), state, is_state_batched=False), is_state_batched=False)
    res_z = apply_pauliz(qml.Z(0), state, is_state_batched=False)
    np.testing.assert_allclose(res_ss, res_z, rtol=1e-06, atol=1e-07)

def test_qsc_r2_diagonal_unitary_CZ_s5_43():
    """apply_diagonal_unitary for CZ matches explicit conjugation."""
    rho = _random_dm_s5(4, seed=201)
    state = _dm_to_tensor(rho, 2)
    op = qml.CZ(wires=[0, 1])
    res = apply_diagonal_unitary(op, state, is_state_batched=False)
    CZ = np.diag([1, 1, 1, -1]).astype(complex)
    expected = CZ @ rho @ CZ.conj().T
    np.testing.assert_allclose(_tensor_to_dm(res, 2), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_symmetric_real_op_CNOT_s5_44():
    """apply_symmetric_real_op for CNOT matches explicit conjugation."""
    rho = _random_dm_s5(4, seed=211)
    state = _dm_to_tensor(rho, 2)
    op = qml.CNOT(wires=[0, 1])
    res = apply_symmetric_real_op(op, state, is_state_batched=False)
    CNOT = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)
    expected = CNOT @ rho @ CNOT.conj().T
    np.testing.assert_allclose(_tensor_to_dm(res, 2), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_grover_small_wires_s5_45():
    """apply_grover for < 9 wires uses the default matrix-based path."""
    rho = _random_dm_s5(4, seed=221)
    state = _dm_to_tensor(rho, 2)
    op = qml.GroverOperator(wires=[0, 1])
    res = apply_grover(op, state, is_state_batched=False)
    res_dm = _tensor_to_dm(res, 2)
    np.testing.assert_allclose(np.trace(res_dm), 1.0, rtol=1e-06, atol=1e-07)
    G = op.matrix()
    expected = G @ rho @ G.conj().T
    np.testing.assert_allclose(res_dm, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_density_matrix_full_replacement_s5_46():
    """QubitDensityMatrix on all wires replaces the state."""
    rho_new = _random_dm_s5(2, seed=231)
    rho_old = _random_dm_s5(2, seed=232)
    state = _dm_to_tensor(rho_old, 1)
    op = qml.QubitDensityMatrix(rho_new, wires=[0])
    res = apply_density_matrix(op, state, is_state_batched=False)
    np.testing.assert_allclose(_tensor_to_dm(res, 1), rho_new, rtol=1e-06, atol=1e-07)

def test_qsc_r2_reorder_after_kron_identity_s5_47():
    """When complement_wires + op_wires is already [0, 1, ...], reorder is identity."""
    rho = _random_dm_s5(4, seed=241)
    state = _dm_to_tensor(rho, 2)
    res = reorder_after_kron(state, [0], [1], is_state_batched=False)
    np.testing.assert_allclose(res, state, rtol=1e-06, atol=1e-07)

def test_qsc_r2_snapshot_no_debugger_s5_48():
    rho = _random_dm_s5(2, seed=251)
    state = _dm_to_tensor(rho, 1)
    op = qml.Snapshot()
    res = apply_snapshot(op, state, is_state_batched=False, debugger=None)
    np.testing.assert_allclose(res, state, rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('op_factory', [lambda: qml.Z(0), lambda: qml.T(0), lambda: qml.S(0), lambda: qml.PhaseShift(0.37, wires=0)])
def test_qsc_r2_batched_dispatch_s5_49(op_factory):
    """Batched dispatch must match per-element application."""
    rho1 = _random_dm_s5(2, seed=261)
    rho2 = _random_dm_s5(2, seed=262)
    batch = np.stack([_dm_to_tensor(rho1, 1), _dm_to_tensor(rho2, 1)], axis=0)
    op = op_factory()
    res = apply_operation(op, batch, is_state_batched=True)
    for i, rho in enumerate([rho1, rho2]):
        single = apply_operation(op, _dm_to_tensor(rho, 1), is_state_batched=False)
        np.testing.assert_allclose(res[i], single, rtol=1e-06, atol=1e-07)

# === Segment 6 ===
import numpy as np
import pytest
import pennylane as qml
from pennylane import math
from pennylane.devices.qubit_mixed.apply_operation import apply_operation, apply_operation_einsum, apply_operation_tensordot, apply_diagonal_unitary, apply_symmetric_real_op, apply_grover, apply_density_matrix, apply_identity, apply_global_phase, apply_paulix, apply_pauliz, apply_T, apply_S, apply_phaseshift, apply_snapshot, reorder_after_kron, _get_slice, _phase_shift, _get_num_wires, _conjugate_state_with, _get_dagger_symmetric_real_op

def _random_dm_s6(d, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    return rho / np.trace(rho)

def _dm_to_tensor_s6(rho, n):
    """Reshape (2^n, 2^n) density matrix to (2,)*2n tensor."""
    return rho.reshape((2,) * (2 * n))

def _tensor_to_dm_s6(t, n):
    return t.reshape(2 ** n, 2 ** n)

def test_qsc_r2_T_fourth_power_is_identity_s6_1():
    """T^4 = Z (since T = diag(1, e^{i pi/4})), so applying T four times
    equals applying the Pauli-Z gate to the state."""
    rho = _random_dm_s6(2, seed=35)
    state = _dm_to_tensor_s6(rho, 1)
    res = state
    for _ in range(4):
        res = apply_T(qml.T(0), res, is_state_batched=False)
    Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
    expected = Z @ rho @ Z
    np.testing.assert_allclose(_tensor_to_dm_s6(res, 1), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_conjugate_state_with_exact_s6_2():
    """_conjugate_state_with applies the given matrix to the state using the
    supplied left/right contraction axes; verify the exact resulting density
    matrix for a fixed input."""
    k = np.array([[1, 1j], [1j, 1]], dtype=complex) / np.sqrt(2)
    state = _random_dm_s6(2, seed=161)
    res = _conjugate_state_with(k, state, [[-1], [0]], [[0], [-1]])
    expected = np.array([[0.639676 + 0j, 0.077883 + 0.311671j], [0.077883 - 0.311671j, 0.360324 + 0j]])
    np.testing.assert_allclose(res, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(res, res.conj().T, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.trace(res), 1.0, rtol=1e-06, atol=1e-07)
