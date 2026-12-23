# === Segment 0 ===
import numpy as np
import pytest
import scipy as sp
import pennylane as qml
from pennylane import math, ops
from pennylane.devices.qubit.apply_operation import apply_operation, apply_operation_einsum, apply_operation_tensordot, apply_operation_csr_matrix, apply_conditional, apply_identity, apply_global_phase, apply_paulix, apply_pauliz, apply_phaseshift, apply_T, apply_S, apply_cnot, apply_multicontrolledx, apply_grover, apply_snapshot, _get_slice, _apply_operation_default

def _random_state(num_wires, seed=42, batched=False, batch_size=3):
    rng = np.random.default_rng(seed)
    shape = (batch_size,) + (2,) * num_wires if batched else (2,) * num_wires
    state = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    axes = tuple(range(-num_wires, 0))
    norm = np.sqrt(np.sum(np.abs(state) ** 2, axis=axes, keepdims=True))
    return state / norm

def _apply_matrix_reference(mat, state, wires, is_state_batched=False):
    """Reference implementation applying a matrix to a state via tensordot."""
    num_wires = len(state.shape) - int(is_state_batched)
    mat = np.asarray(mat, dtype=complex)
    mat = mat.reshape([2] * (2 * len(wires)))
    state_axes = [w + int(is_state_batched) for w in wires]
    mat_axes = list(range(-len(wires), 0))
    tdot = np.tensordot(mat, state, axes=(mat_axes, state_axes))
    unused = [i for i in range(num_wires) if i not in wires]
    perm = list(wires) + unused
    if is_state_batched:
        perm.insert(len(wires), -1)
    inv_perm = np.argsort(perm)
    return np.transpose(tdot, inv_perm)

def test_get_slice_basic_s0_1_s0_1_s0_1():
    sl = _get_slice(0, 1, 3)
    assert sl == (slice(None), 0, slice(None))

def test_get_slice_first_axis_s0_2_s0_2_s0_2():
    sl = _get_slice(1, 0, 2)
    assert sl == (1, slice(None))

def test_apply_operation_einsum_single_wire_s0_3_s0_3_s0_3():
    state = _random_state(2)
    op = ops.PauliX(0)
    result = apply_operation_einsum(op, state)
    expected = _apply_matrix_reference(op.matrix(), state, [0])
    assert np.allclose(result, expected)

def test_apply_operation_einsum_two_wires_s0_4_s0_4_s0_4():
    state = _random_state(3)
    op = ops.CNOT(wires=[0, 2])
    result = apply_operation_einsum(op, state)
    expected = _apply_matrix_reference(op.matrix(), state, [0, 2])
    assert np.allclose(result, expected)

def test_apply_operation_einsum_batched_state_s0_5_s0_5_s0_5():
    state = _random_state(2, batched=True)
    op = ops.PauliZ(1)
    result = apply_operation_einsum(op, state, is_state_batched=True)
    expected = _apply_matrix_reference(op.matrix(), state, [1], is_state_batched=True)
    assert np.allclose(result, expected)

def test_apply_operation_einsum_batched_matrix_s0_6_s0_6_s0_6():
    state = _random_state(2)
    params = np.array([0.1, 0.2, 0.3])
    op = ops.RX(params, wires=0)
    result = apply_operation_einsum(op, state)
    assert result.shape == (3,) + state.shape
    for i, p in enumerate(params):
        expected = _apply_matrix_reference(ops.RX(p, wires=0).matrix(), state, [0])
        assert np.allclose(result[i], expected)

def test_apply_operation_tensordot_single_wire_s0_7_s0_7_s0_7():
    state = _random_state(2)
    op = ops.PauliY(1)
    result = apply_operation_tensordot(op, state)
    expected = _apply_matrix_reference(op.matrix(), state, [1])
    assert np.allclose(result, expected)

def test_apply_operation_tensordot_multi_wire_s0_8_s0_8_s0_8():
    state = _random_state(4)
    op = ops.CNOT(wires=[1, 3])
    result = apply_operation_tensordot(op, state)
    expected = _apply_matrix_reference(op.matrix(), state, [1, 3])
    assert np.allclose(result, expected)

def test_apply_operation_tensordot_batched_state_s0_9_s0_9_s0_9():
    state = _random_state(3, batched=True)
    op = ops.PauliX(2)
    result = apply_operation_tensordot(op, state, is_state_batched=True)
    expected = _apply_matrix_reference(op.matrix(), state, [2], is_state_batched=True)
    assert np.allclose(result, expected)

def test_apply_operation_tensordot_batched_matrix_s0_10_s0_10_s0_10():
    state = _random_state(2)
    params = np.array([0.1, 0.2, 0.3])
    op = ops.RY(params, wires=1)
    result = apply_operation_tensordot(op, state)
    assert result.shape == (3,) + state.shape
    for i, p in enumerate(params):
        expected = _apply_matrix_reference(ops.RY(p, wires=1).matrix(), state, [1])
        assert np.allclose(result[i], expected)

def test_apply_operation_csr_matrix_rejects_sparse_state_s0_11_s0_11_s0_11():
    op = ops.PauliX(0)
    sparse_state = sp.sparse.csr_matrix(np.eye(4))
    with pytest.raises(TypeError, match='State should not be sparse'):
        apply_operation_csr_matrix(op, sparse_state)

def test_apply_operation_default_dispatch_small_s0_12_s0_12_s0_12():
    state = _random_state(2)
    op = ops.Hadamard(0)
    result = apply_operation(op, state)
    expected = _apply_matrix_reference(op.matrix(), state, [0])
    assert np.allclose(result, expected)

def test_apply_operation_default_dispatch_large_s0_13_s0_13_s0_13():
    state = _random_state(5)
    op = ops.CNOT(wires=[0, 1])
    result = apply_operation(op, state)
    expected = _apply_matrix_reference(op.matrix(), state, [0, 1])
    assert np.allclose(result, expected)

def test_apply_operation_default_dispatch_batched_state_s0_14_s0_14_s0_14():
    state = _random_state(2, batched=True)
    op = ops.PauliX(0)
    result = apply_operation(op, state, is_state_batched=True)
    expected = _apply_matrix_reference(op.matrix(), state, [0], is_state_batched=True)
    assert np.allclose(result, expected)

def test_apply_identity_returns_state_s0_15_s0_15_s0_15():
    state = _random_state(2)
    op = ops.Identity(0)
    result = apply_operation(op, state)
    assert np.array_equal(result, state)

def test_apply_identity_batched_s0_16_s0_16_s0_16():
    state = _random_state(2, batched=True)
    op = ops.Identity(1)
    result = apply_operation(op, state, is_state_batched=True)
    assert np.array_equal(result, state)

def test_apply_global_phase_s0_17_s0_17_s0_17():
    state = _random_state(2)
    phi = 0.7
    op = ops.GlobalPhase(phi)
    result = apply_operation(op, state)
    expected = np.exp(-1j * phi) * state
    assert np.allclose(result, expected)

def test_apply_global_phase_zero_s0_18_s0_18_s0_18():
    state = _random_state(2)
    op = ops.GlobalPhase(0.0)
    result = apply_operation(op, state)
    assert np.allclose(result, state)

def test_apply_paulix_single_wire_s0_19_s0_19_s0_19():
    state = _random_state(2)
    op = ops.PauliX(0)
    result = apply_operation(op, state)
    expected = _apply_matrix_reference(op.matrix(), state, [0])
    assert np.allclose(result, expected)

def test_apply_paulix_second_wire_s0_20_s0_20_s0_20():
    state = _random_state(3)
    op = ops.PauliX(2)
    result = apply_operation(op, state)
    expected = _apply_matrix_reference(op.matrix(), state, [2])
    assert np.allclose(result, expected)

def test_apply_paulix_batched_s0_21_s0_21_s0_21():
    state = _random_state(2, batched=True)
    op = ops.PauliX(1)
    result = apply_operation(op, state, is_state_batched=True)
    expected = _apply_matrix_reference(op.matrix(), state, [1], is_state_batched=True)
    assert np.allclose(result, expected)

def test_apply_pauliz_single_wire_s0_22_s0_22_s0_22():
    state = _random_state(2)
    op = ops.PauliZ(0)
    result = apply_operation(op, state)
    expected = _apply_matrix_reference(op.matrix(), state, [0])
    assert np.allclose(result, expected)

def test_apply_pauliz_second_wire_s0_23_s0_23_s0_23():
    state = _random_state(3)
    op = ops.PauliZ(1)
    result = apply_operation(op, state)
    expected = _apply_matrix_reference(op.matrix(), state, [1])
    assert np.allclose(result, expected)

def test_apply_pauliz_batched_s0_24_s0_24_s0_24():
    state = _random_state(2, batched=True)
    op = ops.PauliZ(0)
    result = apply_operation(op, state, is_state_batched=True)
    expected = _apply_matrix_reference(op.matrix(), state, [0], is_state_batched=True)
    assert np.allclose(result, expected)

def test_apply_phaseshift_basic_s0_25_s0_25_s0_25():
    state = _random_state(2)
    phi = 0.5
    op = ops.PhaseShift(phi, wires=0)
    result = apply_operation(op, state)
    expected = _apply_matrix_reference(op.matrix(), state, [0])
    assert np.allclose(result, expected)

def test_apply_phaseshift_second_wire_s0_26_s0_26_s0_26():
    state = _random_state(3)
    phi = 1.2
    op = ops.PhaseShift(phi, wires=2)
    result = apply_operation(op, state)
    expected = _apply_matrix_reference(op.matrix(), state, [2])
    assert np.allclose(result, expected)

def test_apply_phaseshift_batched_state_s0_27_s0_27_s0_27():
    state = _random_state(2, batched=True)
    op = ops.PhaseShift(0.3, wires=1)
    result = apply_operation(op, state, is_state_batched=True)
    expected = _apply_matrix_reference(op.matrix(), state, [1], is_state_batched=True)
    assert np.allclose(result, expected)

def test_apply_phaseshift_batched_params_s0_28_s0_28_s0_28():
    state = _random_state(2)
    params = np.array([0.1, 0.2, 0.3])
    op = ops.PhaseShift(params, wires=0)
    result = apply_operation(op, state)
    assert result.shape == (3,) + state.shape
    for i, p in enumerate(params):
        expected = _apply_matrix_reference(ops.PhaseShift(p, wires=0).matrix(), state, [0])
        assert np.allclose(result[i], expected)

def test_apply_T_basic_s0_29_s0_29_s0_29():
    state = _random_state(2)
    op = ops.T(0)
    result = apply_operation(op, state)
    expected = _apply_matrix_reference(op.matrix(), state, [0])
    assert np.allclose(result, expected)

def test_apply_T_second_wire_s0_30_s0_30_s0_30():
    state = _random_state(3)
    op = ops.T(1)
    result = apply_operation(op, state)
    expected = _apply_matrix_reference(op.matrix(), state, [1])
    assert np.allclose(result, expected)

def test_apply_T_batched_s0_31_s0_31_s0_31():
    state = _random_state(2, batched=True)
    op = ops.T(0)
    result = apply_operation(op, state, is_state_batched=True)
    expected = _apply_matrix_reference(op.matrix(), state, [0], is_state_batched=True)
    assert np.allclose(result, expected)

def test_apply_S_basic_s0_32_s0_32_s0_32():
    state = _random_state(2)
    op = ops.S(0)
    result = apply_operation(op, state)
    expected = _apply_matrix_reference(op.matrix(), state, [0])
    assert np.allclose(result, expected)

def test_apply_S_second_wire_s0_33_s0_33_s0_33():
    state = _random_state(3)
    op = ops.S(2)
    result = apply_operation(op, state)
    expected = _apply_matrix_reference(op.matrix(), state, [2])
    assert np.allclose(result, expected)

def test_apply_S_batched_s0_34_s0_34_s0_34():
    state = _random_state(2, batched=True)
    op = ops.S(1)
    result = apply_operation(op, state, is_state_batched=True)
    expected = _apply_matrix_reference(op.matrix(), state, [1], is_state_batched=True)
    assert np.allclose(result, expected)

def test_apply_cnot_adjacent_s0_35_s0_35_s0_35():
    state = _random_state(2)
    op = ops.CNOT(wires=[0, 1])
    result = apply_operation(op, state)
    expected = _apply_matrix_reference(op.matrix(), state, [0, 1])
    assert np.allclose(result, expected)

def test_apply_cnot_non_adjacent_s0_36_s0_36_s0_36():
    state = _random_state(3)
    op = ops.CNOT(wires=[0, 2])
    result = apply_operation(op, state)
    expected = _apply_matrix_reference(op.matrix(), state, [0, 2])
    assert np.allclose(result, expected)

def test_apply_cnot_reversed_wires_s0_37_s0_37_s0_37():
    state = _random_state(3)
    op = ops.CNOT(wires=[2, 0])
    result = apply_operation(op, state)
    expected = _apply_matrix_reference(op.matrix(), state, [2, 0])
    assert np.allclose(result, expected)

def test_apply_cnot_batched_s0_38_s0_38_s0_38():
    state = _random_state(2, batched=True)
    op = ops.CNOT(wires=[0, 1])
    result = apply_operation(op, state, is_state_batched=True)
    expected = _apply_matrix_reference(op.matrix(), state, [0, 1], is_state_batched=True)
    assert np.allclose(result, expected)

def test_apply_multicontrolledx_small_s0_39_s0_39_s0_39():
    state = _random_state(3)
    op = ops.MultiControlledX(wires=[0, 1, 2])
    result = apply_operation(op, state)
    expected = _apply_matrix_reference(op.matrix(), state, [0, 1, 2])
    assert np.allclose(result, expected)

def test_apply_multicontrolledx_large_s0_40_s0_40_s0_40():
    num_wires = 10
    state = _random_state(num_wires)
    op = ops.MultiControlledX(wires=list(range(num_wires)))
    result = apply_operation(op, state)
    expected = _apply_matrix_reference(op.matrix(), state, list(range(num_wires)))
    assert np.allclose(result, expected)

def test_apply_multicontrolledx_large_control_values_s0_41_s0_41_s0_41():
    num_wires = 10
    state = _random_state(num_wires)
    control_values = [1, 0, 1, 0, 1, 0, 1, 0, 1]
    op = ops.MultiControlledX(wires=list(range(num_wires)), control_values=control_values)
    result = apply_operation(op, state)
    expected = _apply_matrix_reference(op.matrix(), state, list(range(num_wires)))
    assert np.allclose(result, expected)

def test_apply_grover_small_s0_42_s0_42_s0_42():
    state = _random_state(3)
    op = qml.GroverOperator(wires=[0, 1, 2])
    result = apply_operation(op, state)
    expected = _apply_matrix_reference(op.matrix(), state, [0, 1, 2])
    assert np.allclose(result, expected)

def test_apply_grover_large_s0_43_s0_43_s0_43():
    num_wires = 10
    state = _random_state(num_wires)
    op = qml.GroverOperator(wires=list(range(num_wires)))
    result = apply_operation(op, state)
    expected = _apply_matrix_reference(op.matrix(), state, list(range(num_wires)))
    assert np.allclose(result, expected)

def test_apply_grover_large_subset_wires_s0_44_s0_44_s0_44():
    num_wires = 10
    state = _random_state(num_wires)
    op = qml.GroverOperator(wires=[0, 1, 2, 3, 4, 5, 6, 7, 8])
    result = apply_operation(op, state)
    expected = _apply_matrix_reference(op.matrix(), state, [0, 1, 2, 3, 4, 5, 6, 7, 8])
    assert np.allclose(result, expected)

def test_apply_snapshot_no_debugger_s0_45_s0_45_s0_45():
    state = _random_state(2)
    op = ops.Snapshot()
    result = apply_operation(op, state)
    assert np.array_equal(result, state)

def test_apply_snapshot_inactive_debugger_s0_46_s0_46_s0_46():
    state = _random_state(2)
    op = ops.Snapshot()

    class FakeDebugger:
        active = False
        snapshots = {}
    result = apply_operation(op, state, debugger=FakeDebugger())
    assert np.array_equal(result, state)

def test_apply_snapshot_active_debugger_s0_47_s0_47_s0_47():
    state = _random_state(2)
    measurement = qml.expval(qml.PauliZ(0))
    op = ops.Snapshot(measurement=measurement)

    class FakeDebugger:
        active = True
        snapshots = {}
    debugger = FakeDebugger()
    result = apply_operation(op, state, debugger=debugger)
    assert np.array_equal(result, state)
    assert len(debugger.snapshots) == 1
    assert np.isclose(debugger.snapshots[0], qml.devices.qubit.measure(measurement, state))

def test_apply_snapshot_with_tag_s0_48_s0_48_s0_48():
    state = _random_state(2)
    measurement = qml.expval(qml.PauliZ(0))
    op = ops.Snapshot(measurement=measurement, tag='my_tag')

    class FakeDebugger:
        active = True
        snapshots = {}
    debugger = FakeDebugger()
    result = apply_operation(op, state, debugger=debugger)
    assert np.array_equal(result, state)
    assert 'my_tag' in debugger.snapshots
    assert np.isclose(debugger.snapshots['my_tag'], qml.devices.qubit.measure(measurement, state))

def test_apply_operation_default_einsum_path_s0_49_s0_49_s0_49():
    state = _random_state(2)
    op = ops.PauliX(0)
    result = _apply_operation_default(op, state, False, None)
    expected = _apply_matrix_reference(op.matrix(), state, [0])
    assert np.allclose(result, expected)

def test_apply_operation_default_tensordot_path_s0_50_s0_50_s0_50():
    state = _random_state(5)
    op = ops.CNOT(wires=[0, 1])
    result = _apply_operation_default(op, state, False, None)
    expected = _apply_matrix_reference(op.matrix(), state, [0, 1])
    assert np.allclose(result, expected)

@pytest.mark.parametrize('op', [ops.PauliX(0), ops.PauliY(1), ops.PauliZ(0), ops.Hadamard(1), ops.S(0), ops.T(1), ops.PhaseShift(0.4, wires=0), ops.CNOT(wires=[0, 1]), ops.CZ(wires=[0, 1]), ops.SWAP(wires=[0, 1])])
def test_einsum_tensordot_consistency_s0_51_s0_51_s0_51(op):
    state = _random_state(2)
    r_einsum = apply_operation_einsum(op, state)
    r_tensordot = apply_operation_tensordot(op, state)
    assert np.allclose(r_einsum, r_tensordot)

@pytest.mark.parametrize('op', [ops.PauliX(0), ops.PauliZ(1), ops.CNOT(wires=[0, 1])])
def test_einsum_tensordot_consistency_batched_s0_52_s0_52_s0_52(op):
    state = _random_state(2, batched=True)
    r_einsum = apply_operation_einsum(op, state, is_state_batched=True)
    r_tensordot = apply_operation_tensordot(op, state, is_state_batched=True)
    assert np.allclose(r_einsum, r_tensordot)

@pytest.mark.parametrize('op', [ops.PauliX(0), ops.PauliY(1), ops.PauliZ(0), ops.Hadamard(1), ops.S(0), ops.T(1), ops.CNOT(wires=[0, 1]), ops.CZ(wires=[0, 1]), ops.SWAP(wires=[0, 1]), ops.RX(0.3, wires=0), ops.RY(0.5, wires=1), ops.RZ(0.7, wires=0)])
def test_apply_operation_preserves_norm_s0_53_s0_53_s0_53(op):
    state = _random_state(2)
    result = apply_operation(op, state)
    assert np.isclose(np.linalg.norm(result), 1.0)
import numpy as np
import pennylane as qml
from pennylane import ops
from pennylane.devices.qubit.apply_operation import apply_operation

def test_mid_measure_reset_after_measuring_one_s1_1_s0_54():
    """When reset=True and the qubit is measured in |1>, it should be reset to |0>."""
    state = np.array([0.0, 1.0], dtype=complex)
    op = ops.MidMeasure(0, reset=True)

    class FakeRNG:

        def binomial(self, n, p):
            return np.random.binomial(n, p)
    mid_measurements = {}
    result = apply_operation(op, state, mid_measurements=mid_measurements, rng=FakeRNG())
    assert mid_measurements[op] == 1
    expected = np.array([1.0, 0.0], dtype=complex)
    assert np.allclose(result, expected)

def test_mid_measure_reset_after_measuring_zero_s1_2_s0_55():
    """When reset=True and the qubit is measured in |0>, it should remain |0>."""
    state = np.array([1.0, 0.0], dtype=complex)
    op = ops.MidMeasure(0, reset=True)

    class FakeRNG:

        def binomial(self, n, p):
            return np.random.binomial(n, p)
    mid_measurements = {}
    result = apply_operation(op, state, mid_measurements=mid_measurements, rng=FakeRNG())
    assert mid_measurements[op] == 0
    expected = np.array([1.0, 0.0], dtype=complex)
    assert np.allclose(result, expected)

# === Segment 1 ===
import numpy as np
import pennylane as qml
from pennylane import ops
from pennylane.devices.qubit.apply_operation import apply_operation

def test_snapshot_tagged_second_snapshot_order_s1_1():
    """When a tag already has one snapshot, a second snapshot should be appended after it."""
    state = np.array([1.0, 0.0], dtype=complex)

    class FakeDebugger:

        def __init__(self):
            self.active = True
            self.snapshots = {}
    debugger = FakeDebugger()
    op1 = ops.Snapshot(measurement=qml.expval(ops.PauliZ(0)), tag='my_tag')
    op2 = ops.Snapshot(measurement=qml.expval(ops.PauliX(0)), tag='my_tag')
    apply_operation(op1, state, debugger=debugger)
    apply_operation(op2, state, debugger=debugger)
    snapshots = debugger.snapshots['my_tag']
    assert isinstance(snapshots, list)
    assert len(snapshots) == 2
    assert np.isclose(snapshots[0], 1.0)
    assert np.isclose(snapshots[1], 0.0)
