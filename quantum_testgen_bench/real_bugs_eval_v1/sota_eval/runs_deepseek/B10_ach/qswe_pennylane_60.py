# === Segment 0 ===
import numpy as np
import pytest
import pennylane as qml
from pennylane import math
from pennylane.devices.qubit_mixed.apply_operation import apply_operation, apply_operation_einsum, apply_operation_tensordot, apply_diagonal_unitary, apply_symmetric_real_op, apply_grover, apply_identity, apply_global_phase, apply_paulix, apply_pauliz, apply_T, apply_S, apply_phaseshift, apply_density_matrix, reorder_after_kron, _get_slice, _get_num_wires, _phase_shift, _conjugate_state_with

def _density_matrix_from_state(state):
    """Helper to build a density matrix from a pure state vector."""
    state = np.asarray(state, dtype=complex)
    return np.outer(state, state.conj()).reshape([2] * (2 * int(np.log2(len(state)))))

def _random_dm(num_wires, seed=0):
    rng = np.random.default_rng(seed)
    dim = 2 ** num_wires
    a = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    rho = a @ a.conj().T
    rho = rho / np.trace(rho)
    return rho.reshape([2] * (2 * num_wires))

def test_get_slice_basic_s0_1_s0_1_s0_1():
    idx = _get_slice(1, 0, 3)
    assert idx == (1, slice(None), slice(None))

def test_get_slice_middle_axis_s0_2_s0_2_s0_2():
    idx = _get_slice(0, 1, 4)
    assert idx == (slice(None), 0, slice(None), slice(None))

def test_get_num_wires_unbatched_s0_3_s0_3_s0_3():
    state = np.zeros([2] * 4)
    assert _get_num_wires(state, False) == 2

def test_get_num_wires_batched_s0_4_s0_4_s0_4():
    state = np.zeros([3] + [2] * 6)
    assert _get_num_wires(state, True) == 3

def test_phase_shift_axis0_s0_5_s0_5_s0_5():
    state = np.zeros([2, 2], dtype=complex)
    state[1, 0] = 1.0
    out = _phase_shift(state, axis=0, phase_factor=-1)
    assert np.allclose(out[1, 0], -1.0)
    assert np.allclose(out[0, 0], 0.0)

def test_phase_shift_axis1_s0_6_s0_6_s0_6():
    state = np.zeros([2, 2], dtype=complex)
    state[0, 1] = 1.0
    out = _phase_shift(state, axis=1, phase_factor=1j)
    assert np.allclose(out[0, 1], 1j)

def test_apply_identity_returns_state_s0_7_s0_7_s0_7():
    state = _random_dm(2)
    op = qml.Identity(0)
    out = apply_operation(op, state)
    assert np.allclose(out, state)

def test_apply_global_phase_multiplies_s0_8_s0_8_s0_8():
    state = _random_dm(1)
    op = qml.GlobalPhase(0.5)
    out = apply_operation(op, state)
    assert np.allclose(out, state)

def test_apply_paulix_single_wire_s0_9_s0_9_s0_9():
    state = _density_matrix_from_state([1, 0])
    op = qml.X(0)
    out = apply_operation(op, state)
    expected = _density_matrix_from_state([0, 1])
    assert np.allclose(out, expected)

def test_apply_paulix_two_wires_s0_10_s0_10_s0_10():
    state = _density_matrix_from_state([1, 0, 0, 0])
    op = qml.X(1)
    out = apply_operation(op, state)
    expected = _density_matrix_from_state([0, 1, 0, 0])
    assert np.allclose(out, expected)

def test_apply_pauliz_single_wire_s0_11_s0_11_s0_11():
    state = _density_matrix_from_state([1, 1]) / 2
    op = qml.Z(0)
    out = apply_operation(op, state)
    expected = _density_matrix_from_state([1, -1]) / 2
    assert np.allclose(out, expected)

def test_apply_pauliz_two_wires_s0_12_s0_12_s0_12():
    state = _density_matrix_from_state([1, 1, 0, 0]) / 2
    op = qml.Z(1)
    out = apply_operation(op, state)
    expected = _density_matrix_from_state([1, -1, 0, 0]) / 2
    assert np.allclose(out, expected)

def test_apply_T_single_wire_s0_13_s0_13_s0_13():
    state = _density_matrix_from_state([1, 1]) / 2
    op = qml.T(0)
    out = apply_operation(op, state)
    expected = _density_matrix_from_state([1, np.exp(1j * np.pi / 4)]) / 2
    assert np.allclose(out, expected)

def test_apply_S_single_wire_s0_14_s0_14_s0_14():
    state = _density_matrix_from_state([1, 1]) / 2
    op = qml.S(0)
    out = apply_operation(op, state)
    expected = _density_matrix_from_state([1, 1j]) / 2
    assert np.allclose(out, expected)

def test_apply_phaseshift_single_wire_s0_15_s0_15_s0_15():
    state = _density_matrix_from_state([1, 1]) / 2
    op = qml.PhaseShift(0.3, wires=0)
    out = apply_operation(op, state)
    expected = _density_matrix_from_state([1, np.exp(1j * 0.3)]) / 2
    assert np.allclose(out, expected)

def test_apply_phaseshift_batched_params_s0_16_s0_16_s0_16():
    state = _density_matrix_from_state([1, 1]) / 2
    op = qml.PhaseShift(np.array([0.1, 0.2]), wires=0)
    out = apply_operation(op, state)
    assert out.shape[0] == 2
    expected0 = _density_matrix_from_state([1, np.exp(1j * 0.1)]) / 2
    expected1 = _density_matrix_from_state([1, np.exp(1j * 0.2)]) / 2
    assert np.allclose(out[0], expected0)
    assert np.allclose(out[1], expected1)

def test_apply_cnot_s0_17_s0_17_s0_17():
    state = _density_matrix_from_state([1, 0, 0, 0])
    op = qml.CNOT(wires=[0, 1])
    out = apply_operation(op, state)
    assert np.allclose(out, state)

def test_apply_swap_s0_18_s0_18_s0_18():
    state = _density_matrix_from_state([1, 0, 0, 0])
    op = qml.SWAP(wires=[0, 1])
    out = apply_operation(op, state)
    assert np.allclose(out, state)

def test_apply_swap_swaps_states_s0_19_s0_19_s0_19():
    state = _density_matrix_from_state([0, 1, 0, 0])
    op = qml.SWAP(wires=[0, 1])
    out = apply_operation(op, state)
    expected = _density_matrix_from_state([0, 0, 1, 0])
    assert np.allclose(out, expected)

def test_apply_cz_s0_20_s0_20_s0_20():
    state = _density_matrix_from_state([1, 1, 1, 1]) / 4
    op = qml.CZ(wires=[0, 1])
    out = apply_operation(op, state)
    expected = _density_matrix_from_state([1, 1, 1, -1]) / 4
    assert np.allclose(out, expected)

def test_apply_diagonal_unitary_single_wire_s0_21_s0_21_s0_21():
    state = _density_matrix_from_state([1, 1]) / 2
    op = qml.Z(0)
    out = apply_diagonal_unitary(op, state)
    expected = _density_matrix_from_state([1, -1]) / 2
    assert np.allclose(out, expected)

def test_apply_diagonal_unitary_two_wires_s0_22_s0_22_s0_22():
    state = _density_matrix_from_state([1, 1, 1, 1]) / 4
    op = qml.Z(0) @ qml.Z(1)
    out = apply_diagonal_unitary(op, state)
    expected = _density_matrix_from_state([1, -1, -1, 1]) / 4
    assert np.allclose(out, expected)

def test_apply_operation_einsum_matches_default_s0_23_s0_23_s0_23():
    state = _density_matrix_from_state([1, 1]) / 2
    op = qml.RX(0.4, wires=0)
    out_einsum = apply_operation_einsum(op, state)
    out_default = apply_operation(op, state)
    assert np.allclose(out_einsum, out_default)

def test_apply_operation_tensordot_matches_default_s0_24_s0_24_s0_24():
    state = _density_matrix_from_state([1, 1]) / 2
    op = qml.RX(0.4, wires=0)
    out_td = apply_operation_tensordot(op, state)
    out_default = apply_operation(op, state)
    assert np.allclose(out_td, out_default)

def test_apply_operation_einsum_channel_s0_25_s0_25_s0_25():
    state = _density_matrix_from_state([1, 0])
    op = qml.DepolarizingChannel(0.1, wires=0)
    out = apply_operation_einsum(op, state)
    assert out.shape == state.shape
    assert np.isclose(np.trace(out.reshape(2, 2)), 1.0)

def test_apply_operation_tensordot_channel_s0_26_s0_26_s0_26():
    state = _density_matrix_from_state([1, 0])
    op = qml.DepolarizingChannel(0.1, wires=0)
    out = apply_operation_tensordot(op, state)
    assert out.shape == state.shape
    assert np.isclose(np.trace(out.reshape(2, 2)), 1.0)

def test_apply_paulix_batched_s0_27_s0_27_s0_27():
    state = np.stack([_density_matrix_from_state([1, 0]), _density_matrix_from_state([0, 1])])
    op = qml.X(0)
    out = apply_operation(op, state, is_state_batched=True)
    assert out.shape == state.shape
    assert np.allclose(out[0], _density_matrix_from_state([0, 1]))
    assert np.allclose(out[1], _density_matrix_from_state([1, 0]))

def test_apply_pauliz_batched_s0_28_s0_28_s0_28():
    state = np.stack([_density_matrix_from_state([1, 1]) / 2, _density_matrix_from_state([1, 1]) / 2])
    op = qml.Z(0)
    out = apply_operation(op, state, is_state_batched=True)
    expected = _density_matrix_from_state([1, -1]) / 2
    assert np.allclose(out[0], expected)
    assert np.allclose(out[1], expected)

def test_apply_operation_einsum_batched_s0_29_s0_29_s0_29():
    state = np.stack([_density_matrix_from_state([1, 0]), _density_matrix_from_state([0, 1])])
    op = qml.RX(0.3, wires=0)
    out = apply_operation_einsum(op, state, is_state_batched=True)
    assert out.shape == state.shape

def test_apply_grover_small_s0_30_s0_30_s0_30():
    state = _density_matrix_from_state([1, 0, 0, 0])
    op = qml.GroverOperator(wires=[0, 1])
    out = apply_operation(op, state)
    assert out.shape == state.shape
    assert np.isclose(np.trace(out.reshape(4, 4)), 1.0)

def test_apply_density_matrix_full_replacement_s0_31_s0_31_s0_31():
    state = _random_dm(1)
    new_dm = np.array([[0.5, 0.0], [0.0, 0.5]], dtype=complex)
    op = qml.QubitDensityMatrix(new_dm, wires=0)
    out = apply_operation(op, state)
    assert np.allclose(out.reshape(2, 2), new_dm)

def test_apply_density_matrix_partial_replacement_s0_32_s0_32_s0_32():
    state = _random_dm(2)
    new_dm = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex)
    op = qml.QubitDensityMatrix(new_dm, wires=0)
    out = apply_operation(op, state)
    assert out.shape == state.shape
    assert np.isclose(np.trace(out.reshape(4, 4)), 1.0)

def test_apply_density_matrix_batched_s0_33_s0_33_s0_33():
    state = np.stack([_random_dm(1, seed=0), _random_dm(1, seed=1)])
    new_dm = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex)
    op = qml.QubitDensityMatrix(new_dm, wires=0)
    out = apply_operation(op, state, is_state_batched=True)
    assert out.shape == state.shape

def test_reorder_after_kron_identity_s0_34_s0_34_s0_34():
    rho = _random_dm(2)
    out = reorder_after_kron(rho, [0, 1], [], is_state_batched=False)
    assert np.allclose(out, rho)

def test_reorder_after_kron_swaps_wires_s0_35_s0_35_s0_35():
    rho = _random_dm(2)
    out = reorder_after_kron(rho, [1], [0], is_state_batched=False)
    expected = np.transpose(rho, (1, 0, 3, 2))
    assert np.allclose(out, expected)

def test_apply_snapshot_no_debugger_s0_36_s0_36_s0_36():
    state = _random_dm(1)
    op = qml.Snapshot()
    out = apply_operation(op, state)
    assert np.allclose(out, state)

def test_apply_operation_default_multi_wire_s0_37_s0_37_s0_37():
    state = _density_matrix_from_state([1, 0, 0, 0])
    op = qml.CNOT(wires=[0, 1])
    out = apply_operation(op, state)
    assert out.shape == state.shape

def test_apply_operation_default_three_wire_s0_38_s0_38_s0_38():
    state = _density_matrix_from_state([1, 0, 0, 0, 0, 0, 0, 0])
    op = qml.Toffoli(wires=[0, 1, 2])
    out = apply_operation(op, state)
    assert out.shape == state.shape
    assert np.isclose(np.trace(out.reshape(8, 8)), 1.0)
import numpy as np
import pytest
import pennylane as qml
from pennylane import math
from pennylane.devices.qubit_mixed.apply_operation import _get_num_wires, _get_slice, _phase_shift, apply_diagonal_unitary, apply_operation, apply_operation_einsum, apply_operation_tensordot, apply_symmetric_real_op, reorder_after_kron

def _density_matrix(num_wires, state=None):
    if state is None:
        state = np.zeros((2,) * (2 * num_wires), dtype=complex)
        state[(0,) * (2 * num_wires)] = 1.0
    return state

def test_get_slice_arbitrary_axis_s1_1_s0_39_s0_39():
    idx = _get_slice(1, 2, 4)
    assert idx == (slice(None), slice(None), 1, slice(None))

def test_get_slice_negative_axis_s1_2_s0_40_s0_40():
    idx = _get_slice(0, -1, 3)
    assert idx == (slice(None), slice(None), 0)

def test_get_num_wires_unbatched_s1_3_s0_41_s0_41():
    state = _density_matrix(3)
    assert _get_num_wires(state, False) == 3

def test_get_num_wires_batched_s1_4_s0_42_s0_42():
    state = np.zeros((5,) + (2,) * 6, dtype=complex)
    assert _get_num_wires(state, True) == 3

def test_phase_shift_default_factor_s1_5_s0_43_s0_43():
    state = np.zeros((2, 2), dtype=complex)
    state[0, 0] = 1.0
    state[1, 0] = 2.0
    result = _phase_shift(state, axis=0)
    assert np.allclose(result[0], state[0])
    assert np.allclose(result[1], -state[1])

def test_phase_shift_custom_factor_s1_6_s0_44_s0_44():
    state = np.zeros((2, 2), dtype=complex)
    state[1, 1] = 3.0
    result = _phase_shift(state, axis=1, phase_factor=1j)
    assert np.allclose(result[1, 1], 3j)

def test_apply_identity_returns_same_state_s1_7_s0_45_s0_45():
    state = _density_matrix(2)
    out = apply_operation(qml.Identity(0), state)
    assert out is state

def test_apply_global_phase_returns_same_state_s1_8_s0_46_s0_46():
    state = _density_matrix(2)
    out = apply_operation(qml.GlobalPhase(0.3), state)
    assert out is state

def test_apply_paulix_swaps_indices_s1_9_s0_47_s0_47():
    state = _density_matrix(1)
    out = apply_operation(qml.X(0), state)
    expected = np.zeros((2, 2), dtype=complex)
    expected[1, 1] = 1.0
    assert np.allclose(out, expected)

def test_apply_pauliz_sign_flip_s1_10_s0_48_s0_48():
    state = np.zeros((2, 2), dtype=complex)
    state[1, 1] = 1.0
    out = apply_operation(qml.Z(0), state)
    assert np.allclose(out[1, 1], 1.0)
    state2 = np.zeros((2, 2), dtype=complex)
    state2[0, 1] = 1.0
    out2 = apply_operation(qml.Z(0), state2)
    assert np.allclose(out2[0, 1], -1.0)

def test_apply_s_phase_factors_s1_11_s0_49_s0_49():
    state = np.zeros((2, 2), dtype=complex)
    state[1, 1] = 1.0
    out = apply_operation(qml.S(0), state)
    assert np.allclose(out[1, 1], 1.0)
    state2 = np.zeros((2, 2), dtype=complex)
    state2[0, 1] = 1.0
    out2 = apply_operation(qml.S(0), state2)
    assert np.allclose(out2[0, 1], -1j)

def test_apply_t_phase_factors_s1_12_s0_50_s0_50():
    state = np.zeros((2, 2), dtype=complex)
    state[0, 1] = 1.0
    out = apply_operation(qml.T(0), state)
    assert np.allclose(out[0, 1], np.exp(-0.25j * np.pi))

def test_apply_phaseshift_unbatched_s1_13_s0_51_s0_51():
    state = np.zeros((2, 2), dtype=complex)
    state[0, 0] = 1.0
    state[1, 0] = 1.0
    out = apply_operation(qml.PhaseShift(0.5, wires=0), state)
    assert np.allclose(out[0, 0], 1.0)
    assert np.allclose(out[1, 0], np.exp(0.5j))

def test_apply_phaseshift_batched_params_unbatched_state_s1_14_s0_52_s0_52():
    state = np.zeros((2, 2), dtype=complex)
    state[0, 0] = 1.0
    state[1, 0] = 1.0
    op = qml.PhaseShift(np.array([0.1, 0.2]), wires=0)
    out = apply_operation(op, state)
    assert out.shape[0] == 2
    assert np.allclose(out[0, 1, 0], np.exp(0.1j))
    assert np.allclose(out[1, 1, 0], np.exp(0.2j))

def test_apply_phaseshift_batched_params_batched_state_s1_15_s0_53_s0_53():
    state = np.zeros((2, 2, 2), dtype=complex)
    state[:, 0, 0] = 1.0
    state[:, 1, 0] = 1.0
    op = qml.PhaseShift(np.array([0.1, 0.2]), wires=0)
    out = apply_operation(op, state, is_state_batched=True)
    assert out.shape == (2, 2, 2)
    assert np.allclose(out[0, 1, 0], np.exp(0.1j))
    assert np.allclose(out[1, 1, 0], np.exp(0.2j))

def test_apply_operation_einsum_channel_s1_16_s0_54_s0_54():
    state = _density_matrix(1)
    op = qml.AmplitudeDamping(0.1, wires=0)
    out = apply_operation_einsum(op, state)
    assert out.shape == (2, 2)
    assert np.isclose(np.trace(out), 1.0)

def test_apply_operation_tensordot_channel_s1_17_s0_55_s0_55():
    state = _density_matrix(1)
    op = qml.AmplitudeDamping(0.1, wires=0)
    out = apply_operation_tensordot(op, state)
    assert out.shape == (2, 2)
    assert np.isclose(np.trace(out), 1.0)

def test_apply_operation_einsum_and_tensordot_agree_s1_18_s0_56_s0_56():
    state = _density_matrix(2)
    op = qml.CNOT(wires=[0, 1])
    out_e = apply_operation_einsum(op, state)
    out_t = apply_operation_tensordot(op, state)
    assert np.allclose(out_e, out_t)

def test_apply_operation_default_diagonal_unitary_s1_19_s0_57_s0_57():
    state = _density_matrix(1)
    op = qml.RZ(0.4, wires=0)
    out = apply_operation(op, state)
    assert out.shape == (2, 2)
    assert np.isclose(np.trace(out), 1.0)

def test_apply_diagonal_unitary_batched_op_unbatched_state_s1_20_s0_58_s0_58():
    state = _density_matrix(1)
    op = qml.RZ(np.array([0.1, 0.2]), wires=0)
    out = apply_diagonal_unitary(op, state)
    assert out.shape[0] == 2
    assert np.allclose(np.trace(out, axis1=1, axis2=2), 1.0)

def test_apply_diagonal_unitary_batched_op_batched_state_s1_21_s0_59_s0_59():
    state = np.zeros((2, 2, 2), dtype=complex)
    state[:, 0, 0] = 1.0
    op = qml.RZ(np.array([0.1, 0.2]), wires=0)
    out = apply_diagonal_unitary(op, state, is_state_batched=True)
    assert out.shape == (2, 2, 2)

def test_apply_symmetric_real_op_small_wires_s1_22_s0_60_s0_60():
    state = _density_matrix(2)
    op = qml.CNOT(wires=[0, 1])
    out = apply_symmetric_real_op(op, state)
    assert out.shape == (2, 2, 2, 2)
    assert np.isclose(np.trace(out.reshape(4, 4)), 1.0)

def test_apply_grover_small_wires_s1_23_s0_61_s0_61():
    state = _density_matrix(2)
    op = qml.GroverOperator(wires=[0, 1])
    out = apply_operation(op, state)
    assert out.shape == (2, 2, 2, 2)
    assert np.isclose(np.trace(out.reshape(4, 4)), 1.0)

def test_apply_snapshot_no_debugger_returns_state_s1_24_s0_62_s0_62():
    state = _density_matrix(1)
    op = qml.Snapshot()
    out = apply_operation(op, state)
    assert out is state

def test_apply_snapshot_inactive_debugger_returns_state_s1_25_s0_63_s0_63():
    state = _density_matrix(1)
    op = qml.Snapshot()

    class DummyDebugger:
        active = False
        snapshots = {}
    out = apply_operation(op, state, debugger=DummyDebugger())
    assert out is state

def test_apply_snapshot_active_debugger_records_state_s1_26_s0_64_s0_64():
    state = _density_matrix(1)
    op = qml.Snapshot(tag='snap')

    class DummyDebugger:
        active = True
        snapshots = {}
    dbg = DummyDebugger()
    out = apply_operation(op, state, debugger=dbg)
    assert out is state
    assert 'snap' in dbg.snapshots

def test_apply_density_matrix_full_replacement_s1_27_s0_65_s0_65():
    state = _density_matrix(1)
    dm = np.array([[0.0, 0.0], [0.0, 1.0]], dtype=complex)
    op = qml.QubitDensityMatrix(dm, wires=0)
    out = apply_operation(op, state)
    assert np.allclose(out, dm)

def test_apply_density_matrix_full_replacement_batched_s1_28_s0_66_s0_66():
    state = np.zeros((3, 2, 2), dtype=complex)
    state[:, 0, 0] = 1.0
    dm = np.array([[0.0, 0.0], [0.0, 1.0]], dtype=complex)
    op = qml.QubitDensityMatrix(dm, wires=0)
    out = apply_operation(op, state, is_state_batched=True)
    assert out.shape == (3, 2, 2)
    assert np.allclose(out[0], dm)

def test_apply_density_matrix_partial_replacement_s1_29_s0_67_s0_67():
    state = _density_matrix(2)
    dm = np.array([[0.0, 0.0], [0.0, 1.0]], dtype=complex)
    op = qml.QubitDensityMatrix(dm, wires=1)
    out = apply_operation(op, state)
    assert out.shape == (2, 2, 2, 2)
    assert np.isclose(np.trace(out.reshape(4, 4)), 1.0)

def test_reorder_after_kron_unbatched_s1_30_s0_68_s0_68():
    rho = np.zeros((2, 2, 2, 2), dtype=complex)
    rho[0, 0, 0, 0] = 1.0
    out = reorder_after_kron(rho, [1], [0], False)
    assert out.shape == (2, 2, 2, 2)

def test_reorder_after_kron_batched_s1_31_s0_69_s0_69():
    rho = np.zeros((2, 2, 2, 2, 2), dtype=complex)
    rho[:, 0, 0, 0, 0] = 1.0
    out = reorder_after_kron(rho, [1], [0], True)
    assert out.shape == (2, 2, 2, 2, 2)

def test_apply_operation_unknown_op_raises_s1_32_s0_70_s0_70():
    state = _density_matrix(1)

    class UnknownOp(qml.operation.Operator):
        num_wires = 1
    with pytest.raises(Exception):
        apply_operation(UnknownOp(0), state)

def test_apply_operation_extra_kwargs_ignored_s1_33_s0_71_s0_71():
    state = _density_matrix(1)
    out = apply_operation(qml.X(0), state, extra_kwarg=123)
    assert out.shape == (2, 2)
import numpy as np
import pennylane as qml
from pennylane.devices.qubit_mixed.apply_operation import apply_operation

def test_apply_snapshot_state_measurement_with_shots_uses_measure_not_samples_s1_1_s0_72():
    """When measurement is a StateMP and shots are provided, the original uses
    `measure` (because of `or not shots`), while the mutant falls through to
    `measure_with_samples` (because of `and not shots`)."""
    state = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex)

    class DummyDebugger:
        active = True
        snapshots = {}
    dbg = DummyDebugger()
    op = qml.Snapshot(measurement=qml.state(), shots=10, tag='snap')
    out = apply_operation(op, state, debugger=dbg)
    assert out is state
    assert 'snap' in dbg.snapshots
    snap = dbg.snapshots['snap']
    assert np.allclose(snap, state)

# === Segment 1 ===
import numpy as np
import pennylane as qml
from pennylane.devices.qubit_mixed.apply_operation import apply_operation

def test_apply_symmetric_real_op_large_uses_correct_num_wires_for_dagger_s1_1():
    """For a large real symmetric op (>= TENSORDOT_STATE_NDIM_PERF_THRESHOLD wires),
    the adjoint must be constructed with the full num_wires. Passing num_wires - 1
    produces a wrong adjoint and thus a wrong density matrix."""
    from pennylane.devices.qubit_mixed.apply_operation import TENSORDOT_STATE_NDIM_PERF_THRESHOLD
    n = TENSORDOT_STATE_NDIM_PERF_THRESHOLD
    psi = np.zeros(2 ** n, dtype=complex)
    psi[0] = 1.0 / np.sqrt(2)
    psi[-1] = 1.0 / np.sqrt(2)
    rho = np.outer(psi, psi.conj()).reshape([2] * (2 * n))
    op = qml.MultiControlledX(wires=list(range(n)))
    out = apply_operation(op, rho)
    mat = qml.matrix(op, wire_order=list(range(n)))
    rho_mat = rho.reshape(2 ** n, 2 ** n)
    expected = mat @ rho_mat @ mat.conj().T
    expected = expected.reshape([2] * (2 * n))
    assert np.allclose(out, expected)
