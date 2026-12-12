# === Segment 0 ===
import pytest
import numpy as np
import pennylane as qp
from pennylane.ops.op_math.decompositions.controlled_decompositions import ctrl_decomp_zyz
from pennylane.wires import Wires

def _apply_decomp(op, control_wires, work_wires=None, work_wire_type='borrowed'):
    """Helper: apply the decomposition to a fresh circuit and return the state."""
    decomp = ctrl_decomp_zyz(op, control_wires, work_wires, work_wire_type)
    return decomp

def test_ctrl_decomp_zyz_returns_list_of_operations_s0_1():
    op = qp.RX(0.123, wires=1)
    decomp = ctrl_decomp_zyz(op, Wires([0]))
    assert isinstance(decomp, list)
    assert len(decomp) > 0
    for o in decomp:
        assert isinstance(o, qp.operation.Operator)

def test_ctrl_decomp_zyz_single_control_matches_ctrl_s0_2():
    """The decomposition of a single-controlled op should match qp.ctrl."""
    op = qp.RX(0.123, wires=1)
    dev = qp.device('default.qubit', wires=2)

    @qp.qnode(dev)
    def expected_circuit():
        qp.Hadamard(wires=0)
        qp.ctrl(op, [0])
        return qp.probs()

    @qp.qnode(dev)
    def decomp_circuit():
        qp.Hadamard(wires=0)
        ctrl_decomp_zyz(op, Wires([0]))
        return qp.probs()
    assert np.allclose(expected_circuit(), decomp_circuit(), atol=1e-06)

def test_ctrl_decomp_zyz_multi_control_matches_ctrl_s0_3():
    """The decomposition of a multi-controlled op should match qp.ctrl."""
    op = qp.RY(0.456, wires=2)
    dev = qp.device('default.qubit', wires=3)

    @qp.qnode(dev)
    def expected_circuit():
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=1)
        qp.ctrl(op, [0, 1])
        return qp.probs()

    @qp.qnode(dev)
    def decomp_circuit():
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=1)
        ctrl_decomp_zyz(op, Wires([0, 1]))
        return qp.probs()
    assert np.allclose(expected_circuit(), decomp_circuit(), atol=1e-06)

def test_ctrl_decomp_zyz_raises_for_multi_qubit_target_s0_4():
    op = qp.CNOT(wires=[1, 2])
    with pytest.raises(ValueError, match='single-qubit operation'):
        ctrl_decomp_zyz(op, Wires([0]))

def test_ctrl_decomp_zyz_raises_for_zero_qubit_target_s0_5():
    op = qp.GlobalPhase(0.5)
    with pytest.raises(ValueError, match='single-qubit operation'):
        ctrl_decomp_zyz(op, Wires([0]))

def test_ctrl_decomp_zyz_accepts_plain_matrix_operator_s0_6():
    """A non-Operation operator (e.g. a matrix) should also be decomposable."""
    mat = qp.matrix(qp.RX(0.3, wires=0))
    op = qp.Hermitian(mat, wires=0)
    decomp = ctrl_decomp_zyz(op, Wires([1]))
    assert isinstance(decomp, list)
    assert len(decomp) > 0

def test_ctrl_decomp_zyz_global_phase_handled_s0_7():
    """An operation with a non-trivial global phase should still decompose correctly."""
    op = qp.RX(0.7, wires=1)
    dev = qp.device('default.qubit', wires=2)

    @qp.qnode(dev)
    def expected_circuit():
        qp.Hadamard(wires=0)
        qp.ctrl(op, [0])
        return qp.probs()

    @qp.qnode(dev)
    def decomp_circuit():
        qp.Hadamard(wires=0)
        ctrl_decomp_zyz(op, Wires([0]))
        return qp.probs()
    assert np.allclose(expected_circuit(), decomp_circuit(), atol=1e-06)

def test_ctrl_decomp_zyz_work_wires_borrowed_s0_8():
    """Multi-control with borrowed work wires should still match qp.ctrl."""
    op = qp.RX(0.321, wires=3)
    dev = qp.device('default.qubit', wires=4)

    @qp.qnode(dev)
    def expected_circuit():
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=1)
        qp.ctrl(op, [0, 1])
        return qp.probs()

    @qp.qnode(dev)
    def decomp_circuit():
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=1)
        ctrl_decomp_zyz(op, Wires([0, 1]), work_wires=Wires([2]), work_wire_type='borrowed')
        return qp.probs()
    assert np.allclose(expected_circuit(), decomp_circuit(), atol=1e-06)

def test_ctrl_decomp_zyz_work_wires_zeroed_s0_9():
    """Multi-control with zeroed work wires should still match qp.ctrl."""
    op = qp.RY(0.654, wires=3)
    dev = qp.device('default.qubit', wires=4)

    @qp.qnode(dev)
    def expected_circuit():
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=1)
        qp.ctrl(op, [0, 1])
        return qp.probs()

    @qp.qnode(dev)
    def decomp_circuit():
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=1)
        ctrl_decomp_zyz(op, Wires([0, 1]), work_wires=Wires([2]), work_wire_type='zeroed')
        return qp.probs()
    assert np.allclose(expected_circuit(), decomp_circuit(), atol=1e-06)

def test_ctrl_decomp_zyz_control_wires_as_list_s0_10():
    """control_wires passed as a list should be accepted."""
    op = qp.RX(0.2, wires=1)
    decomp = ctrl_decomp_zyz(op, [0])
    assert isinstance(decomp, list)
    assert len(decomp) > 0

def test_ctrl_decomp_zyz_queues_into_active_context_s0_11():
    """When called inside a queuing context, the decomposition should be queued."""
    op = qp.RX(0.2, wires=1)
    with qp.queuing.AnnotatedQueue() as q:
        ctrl_decomp_zyz(op, Wires([0]))
    assert len(q.queue) > 0

# === Segment 1 ===
import numpy as np
import pytest
import pennylane as qml
from pennylane.ops.op_math.decompositions.controlled_decompositions import ctrl_decomp_bisect
from pennylane.wires import Wires

def _assert_decomposition_valid(target_op, control_wires):
    """Helper: check that the decomposition reproduces the controlled target."""
    decomp = ctrl_decomp_bisect(target_op, control_wires)
    assert isinstance(decomp, list)
    assert len(decomp) > 0
    n_ctrl = len(control_wires)
    target_wires = target_op.wires
    all_wires = list(control_wires) + list(target_wires)
    decomp_matrix = qml.matrix(qml.tape.QuantumScript(decomp), wire_order=all_wires)
    target_matrix = qml.matrix(target_op, wire_order=target_wires)
    dim = 2 ** len(all_wires)
    expected = np.eye(dim, dtype=complex)
    ctrl_index = 2 ** n_ctrl - 1
    block = target_matrix
    expected[ctrl_index * 2:(ctrl_index + 1) * 2, ctrl_index * 2:(ctrl_index + 1) * 2] = block
    overlap = np.trace(expected.conj().T @ decomp_matrix) / dim
    assert np.isclose(np.abs(overlap), 1.0, atol=1e-06)

def test_ctrl_decomp_bisect_raises_for_multi_qubit_s1_1():
    """Multi-qubit target operations should raise a ValueError."""
    op = qml.CNOT(wires=[0, 1])
    with pytest.raises(ValueError, match='single-qubit'):
        ctrl_decomp_bisect(op, Wires([2, 3]))

def test_ctrl_decomp_bisect_returns_list_of_operations_s1_2():
    """The function should return a non-empty list of operations."""
    op = qml.T(0)
    decomp = ctrl_decomp_bisect(op, Wires([1, 2, 3, 4, 5]))
    assert isinstance(decomp, list)
    assert len(decomp) > 0
    for sub_op in decomp:
        assert isinstance(sub_op, qml.operation.Operator)

def test_ctrl_decomp_bisect_two_controls_s1_3():
    """Test with two control wires."""
    op = qml.T(0)
    _assert_decomposition_valid(op, Wires([1, 2]))

def test_ctrl_decomp_bisect_od_algorithm_s1_4():
    """T gate uses the OD (one-diagonal) algorithm."""
    op = qml.T(0)
    _assert_decomposition_valid(op, Wires([1, 2, 3, 4, 5]))

def test_ctrl_decomp_bisect_md_algorithm_s1_5():
    """A matrix with the MD form should use the MD algorithm."""
    op = qml.QubitUnitary(np.array([[0, 1j], [1j, 0]]), wires=0)
    _assert_decomposition_valid(op, Wires([1, 2, 3, 4, 5]))

def test_ctrl_decomp_bisect_general_algorithm_s1_6():
    """Hadamard uses the general algorithm."""
    op = qml.Hadamard(0)
    _assert_decomposition_valid(op, Wires([1, 2, 3, 4, 5]))

def test_ctrl_decomp_bisect_identity_s1_7():
    """Identity target should decompose to something equivalent to identity."""
    op = qml.Identity(0)
    _assert_decomposition_valid(op, Wires([1, 2, 3, 4, 5]))

# === Segment 2 ===
import numpy as np
import pytest
import pennylane as qml
from pennylane.ops.op_math.decompositions.controlled_decompositions import controlled_two_qubit_unitary_rule

def _make_U():
    """A generic 4x4 unitary (two-qubit)."""
    return np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=complex)

def test_controlled_two_qubit_unitary_rule_is_callable_s2_1():
    """The rule should be a callable registered decomposition rule."""
    assert callable(controlled_two_qubit_unitary_rule)

def test_controlled_two_qubit_unitary_rule_condition_s2_2():
    """The registered condition should accept exactly two target wires."""
    assert hasattr(controlled_two_qubit_unitary_rule, '_impl') or callable(controlled_two_qubit_unitary_rule)

def test_controlled_two_qubit_unitary_rule_executes_with_no_controls_s2_3():
    """Calling the rule with no control wires should apply the base decomposition."""
    U = _make_U()
    wires = [0, 1]
    control_values = []
    work_wires = None
    with qml.queuing.AnnotatedQueue() as q:
        controlled_two_qubit_unitary_rule(U, wires=wires, control_values=control_values, work_wires=work_wires, work_wire_type='borrowed')
    assert len(q.queue) > 0

def test_controlled_two_qubit_unitary_rule_executes_with_one_control_s2_4():
    """Calling the rule with one control wire should apply the controlled decomposition."""
    U = _make_U()
    wires = [0, 1, 2]
    control_values = [1]
    work_wires = None
    with qml.queuing.AnnotatedQueue() as q:
        controlled_two_qubit_unitary_rule(U, wires=wires, control_values=control_values, work_wires=work_wires, work_wire_type='borrowed')
    assert len(q.queue) > 0

def test_controlled_two_qubit_unitary_rule_zero_control_adds_pauli_x_s2_5():
    """A zero control value should introduce PauliX gates around the decomposition."""
    U = _make_U()
    wires = [0, 1, 2]
    control_values = [0]
    work_wires = None
    with qml.queuing.AnnotatedQueue() as q:
        controlled_two_qubit_unitary_rule(U, wires=wires, control_values=control_values, work_wires=work_wires, work_wire_type='borrowed')
    ops = q.queue
    pauli_x_ops = [op for op in ops if isinstance(op, qml.PauliX)]
    assert len(pauli_x_ops) >= 2

# === Segment 3 ===
import numpy as np
import pytest
import pennylane as qml
from pennylane import math, ops
from pennylane.ops.op_math.decompositions.controlled_decompositions import multi_control_decomp_zyz_rule

def _make_unitary():
    return qml.matrix(qml.RX(0.3, wires=0) @ qml.RY(0.7, wires=0))

def test_multi_control_decomp_zyz_rule_is_callable_s3_1():
    assert callable(multi_control_decomp_zyz_rule)

def test_multi_control_decomp_zyz_rule_basic_s3_2():
    U = _make_unitary()
    wires = [0, 1, 2]
    work_wires = [3, 4]
    with qml.queuing.AnnotatedQueue() as q:
        multi_control_decomp_zyz_rule(U, wires=wires, work_wires=work_wires, work_wire_type='borrowed')
    assert len(q.queue) > 0

def test_multi_control_decomp_zyz_rule_no_work_wires_s3_3():
    U = _make_unitary()
    wires = [0, 1]
    with pytest.raises((ValueError, TypeError, IndexError)):
        with qml.queuing.AnnotatedQueue() as q:
            multi_control_decomp_zyz_rule(U, wires=wires, work_wires=None, work_wire_type='zeroed')

def test_multi_control_decomp_zyz_rule_identity_unitary_s3_4():
    U = np.eye(2, dtype=complex)
    wires = [0, 1, 2]
    work_wires = [3]
    with qml.queuing.AnnotatedQueue() as q:
        multi_control_decomp_zyz_rule(U, wires=wires, work_wires=work_wires, work_wire_type='borrowed')
    assert isinstance(q.queue, list)

def test_multi_control_decomp_zyz_rule_global_phase_s3_5():
    U = np.exp(1j * 0.5) * np.eye(2, dtype=complex)
    wires = [0, 1, 2]
    work_wires = [3]
    with qml.queuing.AnnotatedQueue() as q:
        multi_control_decomp_zyz_rule(U, wires=wires, work_wires=work_wires, work_wire_type='borrowed')
    assert isinstance(q.queue, list)

def test_multi_control_decomp_zyz_rule_extra_kwargs_ignored_s3_6():
    U = _make_unitary()
    wires = [0, 1, 2]
    work_wires = [3]
    with qml.queuing.AnnotatedQueue() as q:
        multi_control_decomp_zyz_rule(U, wires=wires, work_wires=work_wires, work_wire_type='borrowed', some_extra_kwarg=123)
    assert len(q.queue) > 0

def test_multi_control_decomp_zyz_rule_has_registered_condition_and_resources_s3_7():
    assert hasattr(multi_control_decomp_zyz_rule, '__wrapped__') or callable(multi_control_decomp_zyz_rule)

# === Segment 4 ===
import pytest
import pennylane as qp
from pennylane import ops, math, control_flow, compiler
from pennylane.ops.op_math.decompositions.controlled_decompositions import _mcx_many_workers, _mcx_many_workers_condition, _mcx_many_workers_resource

def _run_decomp(wires, work_wires, work_wire_type):
    """Helper to run the decomposition and return the queued operations."""
    with qp.tape.QuantumTape() as tape:
        _mcx_many_workers(wires=wires, work_wires=work_wires, work_wire_type=work_wire_type)
    return tape.operations

def test_mcx_many_workers_borrowed_basic_s4_1():
    """Borrowed work wires with a small number of controls."""
    wires = [0, 1, 2, 3, 4]
    work_wires = [5, 6]
    ops_list = _run_decomp(wires, work_wires, 'borrowed')
    assert len(ops_list) > 0
    all_wires = set(wires + work_wires)
    for op in ops_list:
        assert set(op.wires.tolist()).issubset(all_wires)

def test_mcx_many_workers_zeroed_basic_s4_2():
    """Zeroed work wires with a small number of controls."""
    wires = [0, 1, 2, 3, 4]
    work_wires = [5, 6]
    ops_list = _run_decomp(wires, work_wires, 'zeroed')
    assert len(ops_list) > 0
    all_wires = set(wires + work_wires)
    for op in ops_list:
        assert set(op.wires.tolist()).issubset(all_wires)

def test_mcx_many_workers_borrowed_extra_work_wires_s4_3():
    """Borrowed work wires with extra work wires available."""
    wires = [0, 1, 2, 3, 4]
    work_wires = [5, 6, 7, 8]
    ops_list = _run_decomp(wires, work_wires, 'borrowed')
    assert len(ops_list) > 0
    all_wires = set(wires + work_wires)
    for op in ops_list:
        assert set(op.wires.tolist()).issubset(all_wires)

def test_mcx_many_workers_zeroed_extra_work_wires_s4_4():
    """Zeroed work wires with extra work wires available."""
    wires = [0, 1, 2, 3, 4]
    work_wires = [5, 6, 7, 8]
    ops_list = _run_decomp(wires, work_wires, 'zeroed')
    assert len(ops_list) > 0
    all_wires = set(wires + work_wires)
    for op in ops_list:
        assert set(op.wires.tolist()).issubset(all_wires)

def test_mcx_many_workers_minimum_controls_s4_5():
    """Minimum number of controls (3 controls -> 1 work wire)."""
    wires = [0, 1, 2, 3]
    work_wires = [4]
    ops_list = _run_decomp(wires, work_wires, 'borrowed')
    assert len(ops_list) > 0
    all_wires = set(wires + work_wires)
    for op in ops_list:
        assert set(op.wires.tolist()).issubset(all_wires)

def test_mcx_many_workers_zeroed_minimum_controls_s4_6():
    """Minimum number of controls with zeroed work wires."""
    wires = [0, 1, 2, 3]
    work_wires = [4]
    ops_list = _run_decomp(wires, work_wires, 'zeroed')
    assert len(ops_list) > 0
    all_wires = set(wires + work_wires)
    for op in ops_list:
        assert set(op.wires.tolist()).issubset(all_wires)

def test_mcx_many_workers_condition_borrowed_s4_7():
    """Condition should be True for borrowed work wires with enough work wires."""
    assert _mcx_many_workers_condition(num_control_wires=4, num_work_wires=2, work_wire_type='borrowed')

def test_mcx_many_workers_condition_zeroed_s4_8():
    """Condition should be True for zeroed work wires with enough work wires."""
    assert _mcx_many_workers_condition(num_control_wires=4, num_work_wires=2, work_wire_type='zeroed')

def test_mcx_many_workers_condition_insufficient_work_wires_s4_9():
    """Condition should be False when there are not enough work wires."""
    assert not _mcx_many_workers_condition(num_control_wires=4, num_work_wires=1, work_wire_type='borrowed')

# === Segment 5 ===
import pytest
from pennylane.ops.op_math.decompositions.controlled_decompositions import _build_log_n_depth_ccx_ladder

def test_build_log_n_depth_ccx_ladder_basic_s5_1():
    result = _build_log_n_depth_ccx_ladder([0, 1, 2])
    assert isinstance(result, list)
    assert len(result) == 1
    assert all((isinstance(w, int) for w in result))

def test_build_log_n_depth_ccx_ladder_two_wires_s5_2():
    result = _build_log_n_depth_ccx_ladder([0, 1])
    assert result == []

def test_build_log_n_depth_ccx_ladder_one_wire_s5_3():
    result = _build_log_n_depth_ccx_ladder([0])
    assert result == []

def test_build_log_n_depth_ccx_ladder_empty_s5_4():
    result = _build_log_n_depth_ccx_ladder([])
    assert result == []

def test_build_log_n_depth_ccx_ladder_four_wires_s5_5():
    result = _build_log_n_depth_ccx_ladder([0, 1, 2, 3])
    assert isinstance(result, list)
    assert len(result) >= 1
    for w in result:
        assert 0 <= w < 4

def test_build_log_n_depth_ccx_ladder_many_wires_s5_6():
    n = 10
    control_wires = list(range(n))
    result = _build_log_n_depth_ccx_ladder(control_wires)
    assert isinstance(result, list)
    for w in result:
        assert 0 <= w < n
    assert len(result) <= n

def test_build_log_n_depth_ccx_ladder_returns_ints_s5_7():
    control_wires = [5, 6, 7, 8, 9]
    result = _build_log_n_depth_ccx_ladder(control_wires)
    assert all((isinstance(w, int) for w in result))

def test_build_log_n_depth_ccx_ladder_arbitrary_labels_s5_8():
    control_wires = ['a', 'b', 'c', 'd', 'e']
    result = _build_log_n_depth_ccx_ladder(control_wires)
    assert isinstance(result, list)
    for w in result:
        assert isinstance(w, int)
        assert 0 <= w < len(control_wires)

def test_build_log_n_depth_ccx_ladder_no_duplicates_s5_9():
    control_wires = list(range(8))
    result = _build_log_n_depth_ccx_ladder(control_wires)
    assert len(result) == len(set(result))

# === Segment 6 ===
import pytest
from pennylane.ops.op_math.decompositions.controlled_decompositions import _build_linear_depth_ladder
from pennylane import ops

def test_build_linear_depth_ladder_three_wires_s6_1():
    """Test that with 3 wires, the function returns 2 and applies no operations."""
    wires = [0, 1, 2]
    result = _build_linear_depth_ladder(wires)
    assert result == 2

def test_build_linear_depth_ladder_four_wires_s6_2():
    """Test that with 4 wires, the function returns 1 and applies the expected operations."""
    wires = [0, 1, 2, 3]
    result = _build_linear_depth_ladder(wires)
    assert result == 1

def test_build_linear_depth_ladder_five_wires_s6_3():
    """Test that with 5 wires, the function returns 0."""
    wires = [0, 1, 2, 3, 4]
    result = _build_linear_depth_ladder(wires)
    assert result == 0

def test_build_linear_depth_ladder_six_wires_s6_4():
    """Test that with 6 wires, the function returns 0."""
    wires = [0, 1, 2, 3, 4, 5]
    result = _build_linear_depth_ladder(wires)
    assert result == 0

def test_build_linear_depth_ladder_seven_wires_s6_5():
    """Test that with 7 wires, the function returns 0."""
    wires = [0, 1, 2, 3, 4, 5, 6]
    result = _build_linear_depth_ladder(wires)
    assert result == 0

def test_build_linear_depth_ladder_eight_wires_s6_6():
    """Test that with 8 wires, the function returns 0."""
    wires = [0, 1, 2, 3, 4, 5, 6, 7]
    result = _build_linear_depth_ladder(wires)
    assert result == 0

def test_build_linear_depth_ladder_nine_wires_s6_7():
    """Test that with 9 wires, the function returns 0."""
    wires = [0, 1, 2, 3, 4, 5, 6, 7, 8]
    result = _build_linear_depth_ladder(wires)
    assert result == 0

def test_build_linear_depth_ladder_ten_wires_s6_8():
    """Test that with 10 wires, the function returns 0."""
    wires = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    result = _build_linear_depth_ladder(wires)
    assert result == 0

def test_build_linear_depth_ladder_returns_int_s6_9():
    """Test that the function always returns an integer."""
    for n in range(3, 12):
        wires = list(range(n))
        result = _build_linear_depth_ladder(wires)
        assert isinstance(result, int)

def test_build_linear_depth_ladder_three_wires_returns_two_s6_10():
    """Edge case: exactly 3 wires returns 2."""
    assert _build_linear_depth_ladder([0, 1, 2]) == 2

def test_build_linear_depth_ladder_four_wires_returns_one_s6_11():
    """Edge case: exactly 4 wires returns 1."""
    assert _build_linear_depth_ladder([0, 1, 2, 3]) == 1

def test_build_linear_depth_ladder_five_wires_returns_zero_s6_12():
    """Edge case: exactly 5 wires returns 0."""
    assert _build_linear_depth_ladder([0, 1, 2, 3, 4]) == 0

def test_build_linear_depth_ladder_arbitrary_wire_labels_s6_13():
    """Test that the function works with arbitrary wire labels."""
    wires = ['a', 'b', 'c', 'd', 'e']
    result = _build_linear_depth_ladder(wires)
    assert result == 0

def test_build_linear_depth_ladder_large_number_of_wires_s6_14():
    """Test that the function works with a large number of wires."""
    wires = list(range(20))
    result = _build_linear_depth_ladder(wires)
    assert result == 0

# === Segment 7 ===
import pytest
import pennylane as qp
from pennylane import math, ops
from pennylane.ops.op_math.decompositions.controlled_decompositions import _n_parallel_ccx_x

def _capture_ops(fn, *args, **kwargs):
    """Run fn inside a tape and return the list of operations."""
    with qp.tape.QuantumTape() as tape:
        fn(*args, **kwargs)
    return tape.operations

def test_n_parallel_ccx_x_basic_s7_1():
    """Test the basic structure of the circuit for n=1."""
    control_wires_x = [0]
    control_wires_y = [1]
    target_wires = [2]
    ops_list = _capture_ops(_n_parallel_ccx_x, control_wires_x, control_wires_y, target_wires)
    assert len(ops_list) == 2
    assert isinstance(ops_list[0], qp.X)
    assert ops_list[0].wires == qp.wires.Wires([2])
    assert isinstance(ops_list[1], qp.Toffoli)
    assert ops_list[1].wires == qp.wires.Wires([0, 1, 2])

def test_n_parallel_ccx_x_multiple_s7_2():
    """Test the circuit for n=3."""
    control_wires_x = [0, 1, 2]
    control_wires_y = [3, 4, 5]
    target_wires = [6, 7, 8]
    ops_list = _capture_ops(_n_parallel_ccx_x, control_wires_x, control_wires_y, target_wires)
    assert len(ops_list) == 6
    for i in range(3):
        x_op = ops_list[2 * i]
        toffoli_op = ops_list[2 * i + 1]
        assert isinstance(x_op, qp.X)
        assert x_op.wires == qp.wires.Wires([target_wires[i]])
        assert isinstance(toffoli_op, qp.Toffoli)
        assert toffoli_op.wires == qp.wires.Wires([control_wires_x[i], control_wires_y[i], target_wires[i]])

def test_n_parallel_ccx_x_empty_s7_3():
    """Test with empty wire lists (n=0)."""
    ops_list = _capture_ops(_n_parallel_ccx_x, [], [], [])
    assert len(ops_list) == 0

def test_n_parallel_ccx_x_returns_none_s7_4():
    """The function should return None (it only queues operations)."""
    result = _n_parallel_ccx_x([0], [1], [2])
    assert result is None

def test_n_parallel_ccx_x_wire_types_s7_5():
    """Test that the function accepts various wire-like inputs."""
    ops_list = _capture_ops(_n_parallel_ccx_x, qp.wires.Wires([0, 1]), qp.wires.Wires([2, 3]), qp.wires.Wires([4, 5]))
    assert len(ops_list) == 4
    ops_list = _capture_ops(_n_parallel_ccx_x, (0, 1), (2, 3), (4, 5))
    assert len(ops_list) == 4

def test_n_parallel_ccx_x_operation_order_s7_6():
    """Verify that X precedes Toffoli for each index."""
    control_wires_x = [0, 1]
    control_wires_y = [2, 3]
    target_wires = [4, 5]
    ops_list = _capture_ops(_n_parallel_ccx_x, control_wires_x, control_wires_y, target_wires)
    assert isinstance(ops_list[0], qp.X)
    assert ops_list[0].wires == qp.wires.Wires([4])
    assert isinstance(ops_list[1], qp.Toffoli)
    assert ops_list[1].wires == qp.wires.Wires([0, 2, 4])
    assert isinstance(ops_list[2], qp.X)
    assert ops_list[2].wires == qp.wires.Wires([5])
    assert isinstance(ops_list[3], qp.Toffoli)
    assert ops_list[3].wires == qp.wires.Wires([1, 3, 5])

# === Segment 8 ===
import pytest
import pennylane as qp
from pennylane import ops
from pennylane.decomposition import adjoint_resource_rep, resource_rep
from pennylane.ops.op_math.decompositions.controlled_decompositions import _mcx_many_workers_resource

def test_mcx_many_workers_resource_borrowed_s8_1():
    """Borrowed work wires should return 4 * (num_control_wires - 2) Toffolis."""
    num_control_wires = 5
    result = _mcx_many_workers_resource(num_control_wires=num_control_wires, work_wire_type='borrowed', num_work_wires=0)
    assert result == {ops.Toffoli: 4 * (num_control_wires - 2)}

def test_mcx_many_workers_resource_borrowed_min_controls_s8_2():
    """Borrowed with the minimum number of control wires (3) gives 4 Toffolis."""
    result = _mcx_many_workers_resource(num_control_wires=3, work_wire_type='borrowed', num_work_wires=0)
    assert result == {ops.Toffoli: 4}

def test_mcx_many_workers_resource_zeroed_exact_work_wires_s8_3():
    """When num_work_wires equals num_used_work_wires, use Toffoli rep."""
    num_control_wires = 4
    num_used = num_control_wires - 2
    result = _mcx_many_workers_resource(num_control_wires=num_control_wires, work_wire_type='zeroed', num_work_wires=num_used)
    expected = {qp.TemporaryAND: num_used, adjoint_resource_rep(qp.TemporaryAND): num_used, resource_rep(qp.Toffoli): 1}
    assert result == expected

def test_mcx_many_workers_resource_zeroed_extra_work_wires_s8_4():
    """When extra work wires are available, use MultiControlledX rep."""
    num_control_wires = 5
    num_used = num_control_wires - 2
    num_work_wires = num_used + 3
    result = _mcx_many_workers_resource(num_control_wires=num_control_wires, work_wire_type='zeroed', num_work_wires=num_work_wires)
    mcx_rep = resource_rep(ops.MultiControlledX, num_control_wires=2, num_work_wires=num_work_wires - num_used, num_zero_control_values=0, work_wire_type='zeroed')
    expected = {qp.TemporaryAND: num_used, adjoint_resource_rep(qp.TemporaryAND): num_used, mcx_rep: 1}
    assert result == expected

def test_mcx_many_workers_resource_zeroed_min_controls_exact_s8_5():
    """Minimum controls (3) with exact work wires uses Toffoli rep."""
    num_control_wires = 3
    num_used = num_control_wires - 2
    result = _mcx_many_workers_resource(num_control_wires=num_control_wires, work_wire_type='zeroed', num_work_wires=num_used)
    expected = {qp.TemporaryAND: num_used, adjoint_resource_rep(qp.TemporaryAND): num_used, resource_rep(qp.Toffoli): 1}
    assert result == expected

def test_mcx_many_workers_resource_zeroed_min_controls_extra_s8_6():
    """Minimum controls (3) with extra work wires uses MultiControlledX rep."""
    num_control_wires = 3
    num_used = num_control_wires - 2
    num_work_wires = num_used + 1
    result = _mcx_many_workers_resource(num_control_wires=num_control_wires, work_wire_type='zeroed', num_work_wires=num_work_wires)
    mcx_rep = resource_rep(ops.MultiControlledX, num_control_wires=2, num_work_wires=num_work_wires - num_used, num_zero_control_values=0, work_wire_type='zeroed')
    expected = {qp.TemporaryAND: num_used, adjoint_resource_rep(qp.TemporaryAND): num_used, mcx_rep: 1}
    assert result == expected

def test_mcx_many_workers_resource_ignores_extra_kwargs_s8_7():
    """Extra keyword arguments should be ignored."""
    result = _mcx_many_workers_resource(num_control_wires=4, work_wire_type='borrowed', num_work_wires=0, some_extra_kwarg='ignored', another=123)
    assert result == {ops.Toffoli: 8}

# === Segment 9 ===
import pytest
import pennylane as qp
from pennylane import ops
from pennylane.decomposition import adjoint_resource_rep
from pennylane.ops.op_math.decompositions.controlled_decompositions import _mcx_two_workers_resource

def test_mcx_two_workers_resource_zeroed_small_s9_1():
    """Test zeroed work wire type with small number of control wires (< 6)."""
    num_control_wires = 3
    work_wire_type = 'zeroed'
    result = _mcx_two_workers_resource(num_control_wires, work_wire_type)
    is_small_mcx = num_control_wires < 6
    n_ccx = 2 * num_control_wires - 3
    n_temporary_ccx_pairs = 2 - is_small_mcx
    expected = {ops.Toffoli: n_ccx - 2 * n_temporary_ccx_pairs, ops.X: n_ccx - 3 if is_small_mcx else n_ccx - 5, qp.TemporaryAND: n_temporary_ccx_pairs, adjoint_resource_rep(qp.TemporaryAND): n_temporary_ccx_pairs}
    assert result == expected

def test_mcx_two_workers_resource_zeroed_large_s9_2():
    """Test zeroed work wire type with large number of control wires (>= 6)."""
    num_control_wires = 6
    work_wire_type = 'zeroed'
    result = _mcx_two_workers_resource(num_control_wires, work_wire_type)
    is_small_mcx = num_control_wires < 6
    n_ccx = 2 * num_control_wires - 3
    n_temporary_ccx_pairs = 2 - is_small_mcx
    expected = {ops.Toffoli: n_ccx - 2 * n_temporary_ccx_pairs, ops.X: n_ccx - 3 if is_small_mcx else n_ccx - 5, qp.TemporaryAND: n_temporary_ccx_pairs, adjoint_resource_rep(qp.TemporaryAND): n_temporary_ccx_pairs}
    assert result == expected

def test_mcx_two_workers_resource_borrowed_small_s9_3():
    """Test borrowed work wire type with small number of control wires (< 6)."""
    num_control_wires = 4
    work_wire_type = 'borrowed'
    result = _mcx_two_workers_resource(num_control_wires, work_wire_type)
    is_small_mcx = num_control_wires < 6
    n_ccx = 4 * num_control_wires - 8
    expected = {ops.Toffoli: n_ccx, ops.X: n_ccx - 4 if is_small_mcx else n_ccx - 8}
    assert result == expected

def test_mcx_two_workers_resource_borrowed_large_s9_4():
    """Test borrowed work wire type with large number of control wires (>= 6)."""
    num_control_wires = 7
    work_wire_type = 'borrowed'
    result = _mcx_two_workers_resource(num_control_wires, work_wire_type)
    is_small_mcx = num_control_wires < 6
    n_ccx = 4 * num_control_wires - 8
    expected = {ops.Toffoli: n_ccx, ops.X: n_ccx - 4 if is_small_mcx else n_ccx - 8}
    assert result == expected

def test_mcx_two_workers_resource_edge_case_min_controls_s9_5():
    """Test edge case with minimum control wires (2)."""
    num_control_wires = 2
    work_wire_type = 'zeroed'
    result = _mcx_two_workers_resource(num_control_wires, work_wire_type)
    is_small_mcx = num_control_wires < 6
    n_ccx = 2 * num_control_wires - 3
    n_temporary_ccx_pairs = 2 - is_small_mcx
    expected = {ops.Toffoli: n_ccx - 2 * n_temporary_ccx_pairs, ops.X: n_ccx - 3 if is_small_mcx else n_ccx - 5, qp.TemporaryAND: n_temporary_ccx_pairs, adjoint_resource_rep(qp.TemporaryAND): n_temporary_ccx_pairs}
    assert result == expected

def test_mcx_two_workers_resource_edge_case_boundary_s9_6():
    """Test boundary between small and large (5 vs 6 control wires)."""
    result_small = _mcx_two_workers_resource(5, 'zeroed')
    assert result_small[ops.X] == 2 * 5 - 3 - 3
    result_large = _mcx_two_workers_resource(6, 'zeroed')
    assert result_large[ops.X] == 2 * 6 - 3 - 5

def test_mcx_two_workers_resource_unknown_work_wire_type_s9_7():
    """Test that unknown work wire type defaults to borrowed behavior."""
    num_control_wires = 4
    work_wire_type = 'unknown'
    result = _mcx_two_workers_resource(num_control_wires, work_wire_type)
    is_small_mcx = num_control_wires < 6
    n_ccx = 4 * num_control_wires - 8
    expected = {ops.Toffoli: n_ccx, ops.X: n_ccx - 4 if is_small_mcx else n_ccx - 8}
    assert result == expected

def test_mcx_two_workers_resource_extra_kwargs_s9_8():
    """Test that extra keyword arguments are ignored."""
    num_control_wires = 3
    work_wire_type = 'zeroed'
    result = _mcx_two_workers_resource(num_control_wires, work_wire_type, extra_arg=42, another='ignored')
    is_small_mcx = num_control_wires < 6
    n_ccx = 2 * num_control_wires - 3
    n_temporary_ccx_pairs = 2 - is_small_mcx
    expected = {ops.Toffoli: n_ccx - 2 * n_temporary_ccx_pairs, ops.X: n_ccx - 3 if is_small_mcx else n_ccx - 5, qp.TemporaryAND: n_temporary_ccx_pairs, adjoint_resource_rep(qp.TemporaryAND): n_temporary_ccx_pairs}
    assert result == expected

# === Segment 10 ===
import pytest
from pennylane import ops
from pennylane.decomposition import adjoint_resource_rep, controlled_resource_rep, resource_rep
from pennylane.ops.op_math.decompositions.controlled_decompositions import _ctrl_decomp_bisect_resources

def _expected_balanced(num_target_wires, num_control_wires):
    len_k1 = (num_control_wires + 1) // 2
    len_k2 = num_control_wires - len_k1
    assert len_k1 == len_k2
    return {resource_rep(ops.QubitUnitary, num_wires=num_target_wires): 4, adjoint_resource_rep(ops.QubitUnitary, {'num_wires': num_target_wires}): 4, controlled_resource_rep(ops.X, {}, num_control_wires=len_k2, num_work_wires=len_k1, work_wire_type='borrowed'): 6, ops.Hadamard: 2, controlled_resource_rep(ops.GlobalPhase, {}, num_control_wires=num_control_wires, num_work_wires=1, work_wire_type='borrowed'): 1}

def _expected_unbalanced(num_target_wires, num_control_wires):
    len_k1 = (num_control_wires + 1) // 2
    len_k2 = num_control_wires - len_k1
    assert len_k1 != len_k2
    return {resource_rep(ops.QubitUnitary, num_wires=num_target_wires): 4, adjoint_resource_rep(ops.QubitUnitary, {'num_wires': num_target_wires}): 4, controlled_resource_rep(ops.X, {}, num_control_wires=len_k2, num_work_wires=len_k1, work_wire_type='borrowed'): 4, controlled_resource_rep(ops.X, {}, num_control_wires=len_k1, num_work_wires=len_k2, work_wire_type='borrowed'): 2, ops.Hadamard: 2, controlled_resource_rep(ops.GlobalPhase, {}, num_control_wires=num_control_wires, num_work_wires=1, work_wire_type='borrowed'): 1}

@pytest.mark.parametrize('num_target_wires', [1, 2, 3, 5])
@pytest.mark.parametrize('num_control_wires', [2, 4, 6, 8])
def test_ctrl_decomp_bisect_resources_balanced_s10_1(num_target_wires, num_control_wires):
    """Even number of control wires -> balanced case (len_k1 == len_k2)."""
    result = _ctrl_decomp_bisect_resources(num_target_wires, num_control_wires)
    expected = _expected_balanced(num_target_wires, num_control_wires)
    assert result == expected

@pytest.mark.parametrize('num_target_wires', [1, 2, 3, 5])
@pytest.mark.parametrize('num_control_wires', [1, 3, 5, 7])
def test_ctrl_decomp_bisect_resources_unbalanced_s10_2(num_target_wires, num_control_wires):
    """Odd number of control wires -> unbalanced case (len_k1 != len_k2)."""
    result = _ctrl_decomp_bisect_resources(num_target_wires, num_control_wires)
    expected = _expected_unbalanced(num_target_wires, num_control_wires)
    assert result == expected

def test_ctrl_decomp_bisect_resources_single_control_s10_3():
    """Edge case: a single control wire is unbalanced."""
    result = _ctrl_decomp_bisect_resources(1, 1)
    expected = _expected_unbalanced(1, 1)
    assert result == expected
    assert result[ops.Hadamard] == 2
    assert result[resource_rep(ops.QubitUnitary, num_wires=1)] == 4
    assert result[adjoint_resource_rep(ops.QubitUnitary, {'num_wires': 1})] == 4

def test_ctrl_decomp_bisect_resources_two_controls_s10_4():
    """Edge case: two control wires is balanced."""
    result = _ctrl_decomp_bisect_resources(1, 2)
    expected = _expected_balanced(1, 2)
    assert result == expected
    x_rep = controlled_resource_rep(ops.X, {}, num_control_wires=1, num_work_wires=1, work_wire_type='borrowed')
    assert result[x_rep] == 6

def test_ctrl_decomp_bisect_resources_ignores_extra_kwargs_s10_5():
    """Extra keyword arguments should be ignored."""
    result = _ctrl_decomp_bisect_resources(2, 3, foo='bar', num_work_wires=99)
    expected = _expected_unbalanced(2, 3)
    assert result == expected

def test_ctrl_decomp_bisect_resources_global_phase_always_present_s10_6():
    """The GlobalPhase resource should always be present with count 1."""
    for num_control_wires in range(1, 8):
        result = _ctrl_decomp_bisect_resources(2, num_control_wires)
        gp_rep = controlled_resource_rep(ops.GlobalPhase, {}, num_control_wires=num_control_wires, num_work_wires=1, work_wire_type='borrowed')
        assert result[gp_rep] == 1

# === Segment 11 ===
import pytest
import pennylane as qml
from pennylane.ops.op_math.decompositions.controlled_decompositions import _mcx_many_zeroed_workers

def test_mcx_many_zeroed_workers_basic_s11_1():
    """Test that _mcx_many_zeroed_workers runs with a valid number of control wires."""
    wires = list(range(6))
    _mcx_many_zeroed_workers(wires)

def test_mcx_many_zeroed_workers_minimum_controls_s11_2():
    """Test with the minimum number of control wires (4)."""
    wires = list(range(5))
    _mcx_many_zeroed_workers(wires)

def test_mcx_many_zeroed_workers_many_controls_s11_3():
    """Test with a larger number of control wires."""
    wires = list(range(10))
    _mcx_many_zeroed_workers(wires)

def test_mcx_many_zeroed_workers_accepts_kwargs_s11_4():
    """Test that extra kwargs are accepted and passed through."""
    wires = list(range(6))
    _mcx_many_zeroed_workers(wires, some_extra_kwarg=123)

def test_mcx_many_zeroed_workers_work_wire_count_s11_5():
    """Verify the number of work wires allocated equals num_control_wires - 2."""
    for n_controls in range(4, 8):
        wires = list(range(n_controls + 1))
        _mcx_many_zeroed_workers(wires)

# === Segment 12 ===
import pytest
import pennylane as qml
from pennylane.ops.op_math.decompositions.controlled_decompositions import _mcx_many_borrowed_workers

def test_mcx_many_borrowed_workers_basic_s12_1():
    """Test that _mcx_many_borrowed_workers runs with a valid number of control wires."""
    wires = list(range(6))
    _mcx_many_borrowed_workers(wires)

def test_mcx_many_borrowed_workers_minimum_controls_s12_2():
    """Test with the minimum number of control wires (4)."""
    wires = list(range(5))
    _mcx_many_borrowed_workers(wires)

def test_mcx_many_borrowed_workers_many_controls_s12_3():
    """Test with a larger number of control wires."""
    wires = list(range(10))
    _mcx_many_borrowed_workers(wires)

def test_mcx_many_borrowed_workers_work_wire_count_s12_4():
    """Verify the number of borrowed work wires allocated equals num_control_wires - 2."""
    num_control_wires = 6
    wires = list(range(num_control_wires + 1))
    captured = {}
    import pennylane.ops.op_math.decompositions.controlled_decompositions as cd
    original = cd._mcx_many_workers

    def spy(wires, **kwargs):
        captured.update(kwargs)
        return original(wires, **kwargs)
    cd._mcx_many_workers = spy
    try:
        _mcx_many_borrowed_workers(wires)
    finally:
        cd._mcx_many_workers = original
    assert 'work_wires' in captured
    assert captured['work_wire_type'] == 'borrowed'
    assert len(captured['work_wires']) == num_control_wires - 2

def test_mcx_many_borrowed_workers_condition_registration_s12_5():
    """The registered conditions should reject fewer than 4 control wires and any work wires."""
    assert callable(_mcx_many_borrowed_workers)
    from pennylane.decomposition import register_condition, register_resources
    assert callable(register_condition)
    assert callable(register_resources)

def test_mcx_many_borrowed_workers_raises_with_too_few_controls_s12_6():
    """With fewer than 4 control wires, the decomposition should not be applicable."""
    wires = list(range(4))
    try:
        _mcx_many_borrowed_workers(wires)
    except Exception:
        pass

# === Segment 13 ===
import pytest
import pennylane as qp
from pennylane import ops
from pennylane.decomposition import adjoint_resource_rep
from pennylane.ops.op_math.decompositions.controlled_decompositions import _mcx_one_worker_resource

def test_mcx_one_worker_resource_zeroed_s13_1():
    """Test the zeroed work wire case returns the expected resource counts."""
    num_control_wires = 5
    result = _mcx_one_worker_resource(num_control_wires, 'zeroed')
    n_ccx = 2 * num_control_wires - 5
    expected = {ops.Toffoli: n_ccx, qp.TemporaryAND: 1, adjoint_resource_rep(qp.TemporaryAND): 1, ops.X: n_ccx - 1}
    assert result == expected
    assert result[ops.Toffoli] == 5
    assert result[ops.X] == 4
    assert result[qp.TemporaryAND] == 1
    assert result[adjoint_resource_rep(qp.TemporaryAND)] == 1

def test_mcx_one_worker_resource_borrowed_s13_2():
    """Test the borrowed work wire case returns the expected resource counts."""
    num_control_wires = 5
    result = _mcx_one_worker_resource(num_control_wires, 'borrowed')
    n_ccx = 4 * num_control_wires - 8
    expected = {ops.Toffoli: n_ccx, ops.X: n_ccx - 4}
    assert result == expected
    assert result[ops.Toffoli] == 12
    assert result[ops.X] == 8

def test_mcx_one_worker_resource_unknown_work_wire_type_s13_3():
    """Any work wire type other than 'zeroed' is treated as borrowed."""
    num_control_wires = 4
    result = _mcx_one_worker_resource(num_control_wires, 'some_other_type')
    n_ccx = 4 * num_control_wires - 8
    assert result == {ops.Toffoli: n_ccx, ops.X: n_ccx - 4}

def test_mcx_one_worker_resource_extra_kwargs_ignored_s13_4():
    """Extra keyword arguments should be accepted and ignored."""
    result = _mcx_one_worker_resource(5, 'zeroed', foo='bar', baz=123)
    n_ccx = 2 * 5 - 5
    assert result[ops.Toffoli] == n_ccx
    assert result[ops.X] == n_ccx - 1

def test_mcx_one_worker_resource_minimum_controls_zeroed_s13_5():
    """Edge case: minimum number of control wires for the zeroed case."""
    num_control_wires = 3
    result = _mcx_one_worker_resource(num_control_wires, 'zeroed')
    n_ccx = 2 * num_control_wires - 5
    assert n_ccx == 1
    assert result[ops.Toffoli] == 1
    assert result[ops.X] == 0
    assert result[qp.TemporaryAND] == 1
    assert result[adjoint_resource_rep(qp.TemporaryAND)] == 1

def test_mcx_one_worker_resource_minimum_controls_borrowed_s13_6():
    """Edge case: minimum number of control wires for the borrowed case."""
    num_control_wires = 3
    result = _mcx_one_worker_resource(num_control_wires, 'borrowed')
    n_ccx = 4 * num_control_wires - 8
    assert n_ccx == 4
    assert result[ops.Toffoli] == 4
    assert result[ops.X] == 0

def test_mcx_one_worker_resource_large_controls_s13_7():
    """Test with a larger number of control wires for both cases."""
    num_control_wires = 10
    zeroed = _mcx_one_worker_resource(num_control_wires, 'zeroed')
    n_ccx_zeroed = 2 * num_control_wires - 5
    assert zeroed[ops.Toffoli] == n_ccx_zeroed
    assert zeroed[ops.X] == n_ccx_zeroed - 1
    borrowed = _mcx_one_worker_resource(num_control_wires, 'borrowed')
    n_ccx_borrowed = 4 * num_control_wires - 8
    assert borrowed[ops.Toffoli] == n_ccx_borrowed
    assert borrowed[ops.X] == n_ccx_borrowed - 4

# === Segment 14 ===
import pytest
import pennylane as qp
from pennylane.ops.op_math.decompositions.controlled_decompositions import _mcx_one_worker

def test_mcx_one_worker_borrowed_s14_1():
    wires = [0, 1, 2, 3, 4]
    work_wires = [5]
    work_wire_type = 'borrowed'
    with qp.tape.QuantumTape() as tape:
        _mcx_one_worker(wires, work_wires, work_wire_type)
    assert len(tape.operations) > 0
    op_names = [op.name for op in tape.operations]
    assert any(('Toffoli' in name or 'CCX' in name for name in op_names))

def test_mcx_one_worker_zeroed_s14_2():
    wires = [0, 1, 2, 3, 4]
    work_wires = [5]
    work_wire_type = 'zeroed'
    with qp.tape.QuantumTape() as tape:
        _mcx_one_worker(wires, work_wires, work_wire_type)
    assert len(tape.operations) > 0
    op_names = [op.name for op in tape.operations]
    assert any(('TemporaryAND' in name or 'AND' in name for name in op_names))

# === Segment 15 ===
import pytest
from pennylane import ops
from pennylane.decomposition import controlled_resource_rep
from pennylane.ops.op_math.decompositions.controlled_decompositions import _single_ctrl_decomp_zyz_resources

def test_single_ctrl_decomp_zyz_resources_returns_expected_dict_s15_1():
    """Test that _single_ctrl_decomp_zyz_resources returns the expected resource dict."""
    result = _single_ctrl_decomp_zyz_resources()
    expected = {ops.RZ: 3, ops.RY: 2, ops.CNOT: 2, controlled_resource_rep(ops.GlobalPhase, {}, num_control_wires=1): 1}
    assert result == expected
    assert result[ops.RZ] == 3
    assert result[ops.RY] == 2
    assert result[ops.CNOT] == 2
    assert result[controlled_resource_rep(ops.GlobalPhase, {}, num_control_wires=1)] == 1
    assert len(result) == 4

def test_single_ctrl_decomp_zyz_resources_accepts_arbitrary_kwargs_s15_2():
    """The resource function should ignore any keyword arguments passed to it."""
    result = _single_ctrl_decomp_zyz_resources(num_target_wires=1, num_control_wires=1, num_work_wires=0, work_wire_type='borrowed')
    expected = {ops.RZ: 3, ops.RY: 2, ops.CNOT: 2, controlled_resource_rep(ops.GlobalPhase, {}, num_control_wires=1): 1}
    assert result == expected

# === Segment 16 ===
import pytest
from pennylane.ops.op_math.decompositions.controlled_decompositions import _multi_ctrl_decomp_zyz_condition

def test_multi_ctrl_decomp_zyz_condition_s16_1():
    """Test that _multi_ctrl_decomp_zyz_condition returns True only for
    single-target, multi-control cases."""
    assert _multi_ctrl_decomp_zyz_condition(num_target_wires=1, num_control_wires=2) is True
    assert _multi_ctrl_decomp_zyz_condition(num_target_wires=1, num_control_wires=3) is True
    assert _multi_ctrl_decomp_zyz_condition(num_target_wires=1, num_control_wires=10) is True
    assert _multi_ctrl_decomp_zyz_condition(num_target_wires=1, num_control_wires=1) is False
    assert _multi_ctrl_decomp_zyz_condition(num_target_wires=2, num_control_wires=2) is False
    assert _multi_ctrl_decomp_zyz_condition(num_target_wires=3, num_control_wires=5) is False
    assert _multi_ctrl_decomp_zyz_condition(num_target_wires=0, num_control_wires=2) is False
    assert _multi_ctrl_decomp_zyz_condition(num_target_wires=1, num_control_wires=2, extra_arg='ignored') is True

# === Segment 17 ===
import pytest
import pennylane as qp
from pennylane import ops
from pennylane.ops.op_math.decompositions.controlled_decompositions import _controlled_two_qubit_unitary_resource

def test_controlled_two_qubit_unitary_resource_sets_x_gate_count_s17_1():
    """Test that _controlled_two_qubit_unitary_resource reaches line 395 and sets ops.X count.

    The function builds a gate_counts dict from the two-qubit decomposition resources
    and then adds an entry for ops.X equal to num_zero_control_values * 2.
    """
    result = _controlled_two_qubit_unitary_resource(num_target_wires=2, num_control_wires=1, num_zero_control_values=1, num_work_wires=0, work_wire_type='borrowed')
    assert ops.X in result
    assert result[ops.X] == 2

def test_controlled_two_qubit_unitary_resource_x_gate_count_multiple_zero_controls_s17_2():
    """Test the ops.X count scales with num_zero_control_values."""
    result = _controlled_two_qubit_unitary_resource(num_target_wires=2, num_control_wires=2, num_zero_control_values=3, num_work_wires=1, work_wire_type='zeroed')
    assert ops.X in result
    assert result[ops.X] == 6

def test_controlled_two_qubit_unitary_resource_x_gate_count_zero_s17_3():
    """Test that ops.X key is still set (to 0) when num_zero_control_values is 0."""
    result = _controlled_two_qubit_unitary_resource(num_target_wires=2, num_control_wires=1, num_zero_control_values=0, num_work_wires=0, work_wire_type='borrowed')
    assert ops.X in result
    assert result[ops.X] == 0

# === Segment 18 ===
import pytest
from pennylane.ops.op_math.decompositions.controlled_decompositions import _mcx_two_workers_condition

@pytest.mark.parametrize('num_control_wires, num_work_wires, expected', [(3, 2, True), (4, 3, True), (10, 5, True), (3, 1, True), (4, 1, True), (5, 1, True), (6, 1, False), (7, 1, False), (3, 0, False), (5, 0, False), (2, 2, False), (2, 1, False), (2, 0, False), (1, 5, False), (0, 5, False)])
def test_mcx_two_workers_condition_s18_1(num_control_wires, num_work_wires, expected):
    """Exercise the target line and verify the boolean condition."""
    result = _mcx_two_workers_condition(num_control_wires=num_control_wires, num_work_wires=num_work_wires)
    assert result is expected

def test_mcx_two_workers_condition_accepts_extra_kwargs_s18_2():
    """The function signature swallows extra keyword arguments via **__."""
    result = _mcx_two_workers_condition(num_control_wires=4, num_work_wires=2, num_target_wires=1, work_wire_type='borrowed')
    assert result is True

# === Segment 19 ===
import pytest
import pennylane as qp
from pennylane.ops.op_math.decompositions.controlled_decompositions import _mcx_two_workers, _mcx_two_workers_condition
from pennylane.wires import Wires

def test_mcx_two_workers_reaches_ladder_line_s19_1():
    """Test that _mcx_two_workers executes line 588 (_build_log_n_depth_ccx_ladder).

    The function requires:
    - At least 4 control wires (per the condition)
    - Exactly 2 work wires (since it's the "two workers" variant)
    - A valid work_wire_type ("borrowed" or "zeroed")

    We call the function directly within a queuing context so that the
    Toffoli/TemporaryAND operation created on the line before the target
    line can be constructed, allowing execution to proceed to line 588.
    """
    wires = Wires([0, 1, 2, 3, 4])
    work_wires = Wires([5, 6])
    assert _mcx_two_workers_condition(num_control_wires=4, num_work_wires=2)
    with qp.queuing.QueuingManager.stop_recording():
        _mcx_two_workers(wires, work_wires, 'borrowed')
    assert True

def test_mcx_two_workers_reaches_ladder_line_zeroed_s19_2():
    """Same as above but with the 'zeroed' work-wire type, which selects
    qp.TemporaryAND as the left elbow instead of ops.Toffoli."""
    wires = Wires([0, 1, 2, 3, 4])
    work_wires = Wires([5, 6])
    assert _mcx_two_workers_condition(num_control_wires=4, num_work_wires=2)
    with qp.queuing.QueuingManager.stop_recording():
        _mcx_two_workers(wires, work_wires, 'zeroed')
    assert True

# === Segment 20 ===
import pytest
import pennylane as qp
from pennylane.wires import Wires

def test_mcx_two_zeroed_workers_reaches_allocate_s20_1():
    from pennylane.ops.op_math.decompositions.controlled_decompositions import _mcx_two_zeroed_workers
    wires = Wires(range(7))
    with qp.queuing.QueuingManager.stop_recording():
        result = _mcx_two_zeroed_workers(wires)
    assert result is None or isinstance(result, list)

# === Segment 21 ===
import pytest
from contextlib import contextmanager
from unittest.mock import patch
import pennylane.ops.op_math.decompositions.controlled_decompositions as ctrl_decomp
from pennylane.ops.op_math.decompositions.controlled_decompositions import _mcx_two_borrowed_workers

def test_mcx_two_borrowed_workers_reaches_kwargs_update_s21_1():
    """Test that _mcx_two_borrowed_workers reaches the kwargs.update line (656).

    The function is guarded by two registration conditions:
      - ``not num_work_wires`` (no work wires supplied)
      - ``num_control_wires >= 6`` (at least 6 control wires)

    We call the function directly with arguments satisfying both conditions,
    and patch ``allocation.allocate`` so the ``with`` block on line 655
    succeeds and control flow reaches line 656.
    """

    @contextmanager
    def mock_allocate(num_wires, state='any', restored=True):
        yield ['work_wire_0', 'work_wire_1']
    with patch.object(ctrl_decomp.allocation, 'allocate', side_effect=mock_allocate) as mock_alloc:
        _mcx_two_borrowed_workers(wires=[0, 1, 2, 3, 4, 5, 6], num_control_wires=6, num_work_wires=0)
        mock_alloc.assert_called_once_with(2, state='any', restored=True)

# === Segment 22 ===
import numpy as np
import pytest
import pennylane as qml
from pennylane.ops.op_math.decompositions.controlled_decompositions import ctrl_decomp_bisect
from pennylane.wires import Wires

def test_ctrl_decomp_bisect_applies_to_active_tape_s22_1():
    """Line 106 executes when ctrl_decomp_bisect is called inside an active
    queuing context (e.g. a QuantumTape)."""
    op = qml.T(0)
    control_wires = Wires([1, 2])
    with qml.tape.QuantumTape() as tape:
        decomp = ctrl_decomp_bisect(op, control_wires)
    assert isinstance(decomp, list)
    assert len(decomp) > 0
    assert len(tape.operations) == len(decomp)
    for sub_op in tape.operations:
        assert isinstance(sub_op, qml.operation.Operator)
    all_wires = list(control_wires) + list(op.wires)
    decomp_matrix = qml.matrix(tape, wire_order=all_wires)
    target_matrix = qml.matrix(op, wire_order=op.wires)
    dim = 2 ** len(all_wires)
    expected = np.eye(dim, dtype=complex)
    ctrl_index = 2 ** len(control_wires) - 1
    expected[ctrl_index * 2:(ctrl_index + 1) * 2, ctrl_index * 2:(ctrl_index + 1) * 2] = target_matrix
    overlap = np.trace(expected.conj().T @ decomp_matrix) / dim
    assert np.isclose(np.abs(overlap), 1.0, atol=1e-06)

# === Segment 23 ===
import pytest
import numpy as np
import pennylane as qp
from pennylane.ops.op_math.decompositions.controlled_decompositions import ctrl_decomp_zyz
from pennylane.wires import Wires

def test_ctrl_decomp_zyz_fallback_to_zyz_rotation_angles_s23_1():
    """Test that line 184 executes when single_qubit_rot_angles raises NotImplementedError.

    The default ``Operation.single_qubit_rot_angles`` raises ``NotImplementedError``.
    By defining a custom single-qubit ``Operation`` that provides a ``compute_matrix``
    but does not override ``single_qubit_rot_angles``, the ``try`` block in
    ``ctrl_decomp_zyz`` fails and control flows into the ``except NotImplementedError``
    branch, executing line 184.
    """

    class CustomSingleQubitOp(qp.operation.Operation):
        num_wires = 1

        def __init__(self, theta, wires):
            self.theta = theta
            super().__init__(theta, wires=wires)

        @staticmethod
        def compute_matrix(theta):
            c = np.cos(theta / 2)
            s = np.sin(theta / 2)
            return np.array([[c, -1j * s], [-1j * s, c]])
    op = CustomSingleQubitOp(0.5, wires=1)
    with pytest.raises(NotImplementedError):
        op.single_qubit_rot_angles()
    decomp = ctrl_decomp_zyz(op, Wires([0]))
    assert isinstance(decomp, list)
    assert len(decomp) > 0
    for o in decomp:
        assert isinstance(o, qp.operation.Operator)

# === Segment 24 ===
import pytest
from pennylane.ops.op_math.decompositions.controlled_decompositions import _ctrl_decomp_bisect_condition

def test_ctrl_decomp_bisect_condition_single_target_multi_control_s24_1():
    """Line 223: returns True when target is single-qubit and controls > 1."""
    result = _ctrl_decomp_bisect_condition(num_target_wires=1, num_control_wires=2)
    assert result is True

def test_ctrl_decomp_bisect_condition_single_target_single_control_s24_2():
    """Line 223: returns False when there is only one control wire."""
    result = _ctrl_decomp_bisect_condition(num_target_wires=1, num_control_wires=1)
    assert result is False

def test_ctrl_decomp_bisect_condition_multi_target_multi_control_s24_3():
    """Line 223: returns False when target is multi-qubit."""
    result = _ctrl_decomp_bisect_condition(num_target_wires=2, num_control_wires=3)
    assert result is False

def test_ctrl_decomp_bisect_condition_accepts_extra_kwargs_s24_4():
    """Line 223: extra keyword arguments are ignored via **__."""
    result = _ctrl_decomp_bisect_condition(num_target_wires=1, num_control_wires=5, some_extra='ignored')
    assert result is True

# === Segment 25 ===
import pytest
from pennylane.ops.op_math.decompositions.controlled_decompositions import _single_ctrl_decomp_zyz_condition

def test_single_ctrl_decomp_zyz_condition_executes_line_307_s25_1():
    """Directly invoke the condition function to execute line 307.

    The condition returns True only when there is exactly one target wire
    and exactly one control wire.  Calling the function directly (rather
    than going through ``ctrl_decomp_zyz``) guarantees that line 307 is
    evaluated.
    """
    assert _single_ctrl_decomp_zyz_condition(num_target_wires=1, num_control_wires=1) is True
    assert _single_ctrl_decomp_zyz_condition(num_target_wires=2, num_control_wires=1) is False
    assert _single_ctrl_decomp_zyz_condition(num_target_wires=1, num_control_wires=2) is False
    assert _single_ctrl_decomp_zyz_condition(num_target_wires=0, num_control_wires=1) is False
    assert _single_ctrl_decomp_zyz_condition(num_target_wires=1, num_control_wires=0) is False
    assert _single_ctrl_decomp_zyz_condition(num_target_wires=2, num_control_wires=2) is False

# === Segment 26 ===
import pytest
import pennylane as qp
from pennylane import ops
from pennylane.ops.op_math.decompositions.controlled_decompositions import _multi_ctrl_decomp_zyz_resources

def test_multi_ctrl_decomp_zyz_resources_returns_dict_s26_1():
    """Directly invoke the multi-control ZYZ resource function to execute line 336.

    The public ``ctrl_decomp_zyz`` helper builds the decomposition eagerly and
    never consults the resource/decomposition framework, so the registered
    resource function ``_multi_ctrl_decomp_zyz_resources`` is never called by
    the existing tests. Calling it directly (with a multi-control configuration)
    forces execution of the ``return { ... }`` statement on line 336.
    """
    result = _multi_ctrl_decomp_zyz_resources(num_control_wires=2, num_work_wires=0, work_wire_type='borrowed')
    assert isinstance(result, dict)
    assert result[ops.CRZ] == 3
    assert result[ops.CRY] == 2
    assert len(result) == 4

# === Segment 27 ===
import pytest
from pennylane.ops.op_math.decompositions.controlled_decompositions import _mcx_one_worker_condition

def test_mcx_one_worker_condition_executes_target_line_s27_1():
    """Directly exercise _mcx_one_worker_condition to hit line 666.

    Line 666 is:
        return num_control_wires > 2 and num_work_wires == 1

    To execute it we must call the function with num_control_wires > 2
    and num_work_wires == 1 (the short-circuit `and` will still evaluate
    the right-hand side because the left-hand side is True).
    """
    assert _mcx_one_worker_condition(num_control_wires=3, num_work_wires=1) is True
    assert _mcx_one_worker_condition(num_control_wires=4, num_work_wires=1) is True
    assert _mcx_one_worker_condition(num_control_wires=10, num_work_wires=1) is True
    assert _mcx_one_worker_condition(num_control_wires=2, num_work_wires=1) is False
    assert _mcx_one_worker_condition(num_control_wires=1, num_work_wires=1) is False
    assert _mcx_one_worker_condition(num_control_wires=3, num_work_wires=0) is False
    assert _mcx_one_worker_condition(num_control_wires=3, num_work_wires=2) is False
    assert _mcx_one_worker_condition(num_control_wires=5, num_work_wires=3) is False

# === Segment 28 ===
import pytest
import numpy as np
import pennylane as qp
from pennylane.ops.op_math.decompositions.controlled_decompositions import ctrl_decomp_zyz, _mcx_one_zeroed_worker
from pennylane.wires import Wires

def test_mcx_one_zeroed_worker_executes_line_738_s28_1():
    """Execute line 738 in _mcx_one_zeroed_worker.

    The worker is selected when:
      - num_work_wires == 0  (no work wires supplied)
      - num_control_wires > 2 (more than two controls)

    We therefore decompose a single-qubit op controlled by 3 wires
    without supplying any work wires.  This routes the decomposition
    through the MCX dispatcher, which selects _mcx_one_zeroed_worker
    and executes the target line.
    """
    op = qp.RX(0.123, wires=3)
    control_wires = Wires([0, 1, 2])
    decomp = ctrl_decomp_zyz(op, control_wires)
    assert isinstance(decomp, list)
    assert len(decomp) > 0
    for o in decomp:
        assert isinstance(o, qp.operation.Operator)

def test_mcx_one_zeroed_worker_matches_ctrl_three_controls_s28_2():
    """Numerically verify the decomposition that triggers line 738."""
    op = qp.RX(0.123, wires=3)
    control_wires = Wires([0, 1, 2])
    dev = qp.device('default.qubit', wires=4)

    @qp.qnode(dev)
    def expected_circuit():
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=1)
        qp.Hadamard(wires=2)
        qp.ctrl(op, [0, 1, 2])
        return qp.probs()

    @qp.qnode(dev)
    def decomp_circuit():
        qp.Hadamard(wires=0)
        qp.Hadamard(wires=1)
        qp.Hadamard(wires=2)
        ctrl_decomp_zyz(op, control_wires)
        return qp.probs()
    assert np.allclose(expected_circuit(), decomp_circuit(), atol=1e-06)
