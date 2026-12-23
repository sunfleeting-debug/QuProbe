# === Segment 0 ===
import pytest
import numpy as np
import pennylane as qml
from pennylane.ops.op_math.change_op_basis import ChangeOpBasis, change_op_basis
from pennylane.operation import DiagGatesUndefinedError, EigvalsUndefinedError, MatrixUndefinedError, SparseMatrixUndefinedError

def _make_ops():
    compute = qml.Hadamard(0)
    target = qml.PauliZ(0)
    uncompute = qml.Hadamard(0)
    return (compute, target, uncompute)

def test_change_op_basis_factory_returns_change_op_basis_s0_1_s0_1_s0_1_s0_1_s0_1():
    compute, target, uncompute = _make_ops()
    op = change_op_basis(compute, target, uncompute)
    assert isinstance(op, ChangeOpBasis)

def test_change_op_basis_factory_default_uncompute_is_adjoint_s0_2_s0_2_s0_2_s0_2_s0_2():
    compute = qml.Hadamard(0)
    target = qml.PauliZ(0)
    op = change_op_basis(compute, target)
    assert isinstance(op, ChangeOpBasis)
    assert op.operands[0] == qml.adjoint(compute)
    assert op.operands[1] == target
    assert op.operands[2] == compute

def test_change_op_basis_init_operand_order_s0_3_s0_3_s0_3_s0_3_s0_3():
    compute, target, uncompute = _make_ops()
    op = ChangeOpBasis(compute, target, uncompute)
    assert op.operands == (uncompute, target, compute)

def test_change_op_basis_init_default_uncompute_s0_4_s0_4_s0_4_s0_4_s0_4():
    compute = qml.Hadamard(0)
    target = qml.PauliZ(0)
    op = ChangeOpBasis(compute, target)
    assert op.operands[0] == qml.adjoint(compute)
    assert op.operands[1] == target
    assert op.operands[2] == compute

def test_change_op_basis_wires_s0_5_s0_5_s0_5_s0_5_s0_5():
    compute, target, uncompute = _make_ops()
    op = ChangeOpBasis(compute, target, uncompute)
    assert op.wires == qml.wires.Wires([0])

def test_change_op_basis_flatten_s0_6_s0_6_s0_6_s0_6_s0_6():
    compute, target, uncompute = _make_ops()
    op = ChangeOpBasis(compute, target, uncompute)
    operands, params = op._flatten()
    assert operands == (compute, target, uncompute)
    assert params == ()

def test_change_op_basis_has_matrix_false_s0_7_s0_7_s0_7_s0_7_s0_7():
    compute, target, uncompute = _make_ops()
    op = ChangeOpBasis(compute, target, uncompute)
    assert op.has_matrix is False

def test_change_op_basis_has_sparse_matrix_false_s0_8_s0_8_s0_8_s0_8_s0_8():
    compute, target, uncompute = _make_ops()
    op = ChangeOpBasis(compute, target, uncompute)
    assert op.has_sparse_matrix is False

def test_change_op_basis_matrix_raises_s0_9_s0_9_s0_9_s0_9_s0_9():
    compute, target, uncompute = _make_ops()
    op = ChangeOpBasis(compute, target, uncompute)
    with pytest.raises(MatrixUndefinedError):
        op.matrix()

def test_change_op_basis_sparse_matrix_raises_s0_10_s0_10_s0_10_s0_10_s0_10():
    compute, target, uncompute = _make_ops()
    op = ChangeOpBasis(compute, target, uncompute)
    with pytest.raises(SparseMatrixUndefinedError):
        op.sparse_matrix()

def test_change_op_basis_diagonalizing_gates_raises_s0_11_s0_11_s0_11_s0_11_s0_11():
    compute, target, uncompute = _make_ops()
    op = ChangeOpBasis(compute, target, uncompute)
    with pytest.raises(DiagGatesUndefinedError):
        op.diagonalizing_gates()

def test_change_op_basis_eigvals_raises_s0_12_s0_12_s0_12_s0_12_s0_12():
    compute, target, uncompute = _make_ops()
    op = ChangeOpBasis(compute, target, uncompute)
    with pytest.raises(EigvalsUndefinedError):
        op.eigvals()

def test_change_op_basis_grad_method_none_s0_13_s0_13_s0_13_s0_13_s0_13():
    compute, target, uncompute = _make_ops()
    op = ChangeOpBasis(compute, target, uncompute)
    assert op.grad_method is None

def test_change_op_basis_op_symbol_s0_14_s0_14_s0_14_s0_14_s0_14():
    assert ChangeOpBasis._op_symbol == '@'

def test_change_op_basis_has_decomposition_true_s0_15_s0_15_s0_15_s0_15_s0_15():
    compute, target, uncompute = _make_ops()
    op = ChangeOpBasis(compute, target, uncompute)
    assert op.has_decomposition is True

def test_change_op_basis_decomposition_order_s0_16_s0_16_s0_16_s0_16_s0_16():
    compute, target, uncompute = _make_ops()
    op = ChangeOpBasis(compute, target, uncompute)
    decomp = op.decomposition()
    assert decomp == [compute, target, uncompute]

def test_change_op_basis_decomposition_queues_ops_s0_17_s0_17_s0_17_s0_17_s0_17():
    compute, target, uncompute = _make_ops()
    op = ChangeOpBasis(compute, target, uncompute)
    with qml.queuing.AnnotatedQueue() as q:
        op.decomposition()
    assert len(q.queue) == 3

def test_change_op_basis_has_adjoint_true_s0_18_s0_18_s0_18_s0_18_s0_18():
    compute, target, uncompute = _make_ops()
    op = ChangeOpBasis(compute, target, uncompute)
    assert op.has_adjoint is True

def test_change_op_basis_adjoint_returns_change_op_basis_s0_19_s0_19_s0_19_s0_19_s0_19():
    compute, target, uncompute = _make_ops()
    op = ChangeOpBasis(compute, target, uncompute)
    adj = op.adjoint()
    assert isinstance(adj, ChangeOpBasis)

def test_change_op_basis_is_verified_hermitian_true_s0_20_s0_20_s0_20_s0_20_s0_20():
    compute = qml.Hadamard(0)
    target = qml.PauliZ(0)
    op = ChangeOpBasis(compute, target)
    assert op.is_verified_hermitian is True

def test_change_op_basis_is_verified_hermitian_false_s0_21_s0_21_s0_21_s0_21_s0_21():
    compute = qml.Hadamard(0)
    target = qml.QubitUnitary(np.array([[0, 1], [0, 0]]), wires=0)
    op = ChangeOpBasis(compute, target)
    assert op.is_verified_hermitian is False

def test_change_op_basis_sort_preserves_order_s0_22_s0_22_s0_22_s0_22_s0_22():
    compute, target, uncompute = _make_ops()
    op = ChangeOpBasis(compute, target, uncompute)
    ops = [compute, target, uncompute]
    sorted_ops = ChangeOpBasis._sort(ops)
    assert sorted_ops == ops

def test_change_op_basis_resource_params_keys_s0_23_s0_23_s0_23_s0_23_s0_23():
    compute, target, uncompute = _make_ops()
    op = ChangeOpBasis(compute, target, uncompute)
    params = op.resource_params
    assert set(params.keys()) == {'compute_op', 'target_op', 'uncompute_op'}

def test_change_op_basis_resource_params_types_s0_24_s0_24_s0_24_s0_24_s0_24():
    compute, target, uncompute = _make_ops()
    op = ChangeOpBasis(compute, target, uncompute)
    params = op.resource_params
    assert params['compute_op'].op_type is type(compute)
    assert params['target_op'].op_type is type(target)
    assert params['uncompute_op'].op_type is type(uncompute)

def test_change_op_basis_resource_keys_s0_25_s0_25_s0_25_s0_25_s0_25():
    assert ChangeOpBasis.resource_keys == frozenset({'compute_op', 'target_op', 'uncompute_op'})

def test_change_op_basis_pauli_rep_s0_26_s0_26_s0_26_s0_26_s0_26():
    compute = qml.PauliX(0)
    target = qml.PauliZ(0)
    op = ChangeOpBasis(compute, target)
    rep = op.pauli_rep
    assert rep is not None

def test_change_op_basis_pauli_rep_none_when_operand_has_no_rep_s0_27_s0_27_s0_27_s0_27_s0_27():
    compute = qml.Hadamard(0)
    target = qml.QubitUnitary(np.eye(2), wires=0)
    op = ChangeOpBasis(compute, target)
    assert op.pauli_rep is None

def test_change_op_basis_multi_wire_s0_28_s0_28_s0_28_s0_28_s0_28():
    compute = qml.CNOT([0, 1])
    target = qml.PauliZ(1)
    op = ChangeOpBasis(compute, target)
    assert op.wires == qml.wires.Wires([0, 1])

def test_change_op_basis_queuing_s0_29_s0_29_s0_29_s0_29_s0_29():
    with qml.queuing.AnnotatedQueue() as q:
        compute = qml.Hadamard(0)
        target = qml.PauliZ(0)
        op = ChangeOpBasis(compute, target)
    assert op in q.queue

def test_change_op_basis_factory_queuing_s0_30_s0_30_s0_30_s0_30_s0_30():
    with qml.queuing.AnnotatedQueue() as q:
        compute = qml.Hadamard(0)
        target = qml.PauliZ(0)
        op = change_op_basis(compute, target)
    assert op in q.queue

def test_change_op_basis_decomposition_returns_list_s0_31_s0_31_s0_31_s0_31_s0_31():
    compute, target, uncompute = _make_ops()
    op = ChangeOpBasis(compute, target, uncompute)
    decomp = op.decomposition()
    assert isinstance(decomp, list)
    assert len(decomp) == 3
import pytest
import numpy as np
import pennylane as qml
from pennylane import math, queuing
from pennylane.operation import DiagGatesUndefinedError, EigvalsUndefinedError, MatrixUndefinedError, SparseMatrixUndefinedError
from pennylane.ops.op_math.change_op_basis import ChangeOpBasis, change_op_basis

def test_factory_defaults_uncompute_to_adjoint_s1_1_s0_32_s0_32_s0_32_s0_32():
    """When uncompute_op is omitted, it should default to adjoint(compute_op)."""
    compute = qml.Hadamard(0)
    target = qml.PauliX(1)
    op = change_op_basis(compute, target)
    assert isinstance(op, ChangeOpBasis)
    assert op.operands[2] is compute
    assert op.operands[1] is target
    assert isinstance(op.operands[0], qml.ops.Adjoint)
    assert op.operands[0].base is compute

def test_factory_explicit_uncompute_is_preserved_s1_2_s0_33_s0_33_s0_33_s0_33():
    compute = qml.Hadamard(0)
    target = qml.PauliX(1)
    uncompute = qml.PauliZ(0)
    op = change_op_basis(compute, target, uncompute)
    assert op.operands[0] is uncompute
    assert op.operands[1] is target
    assert op.operands[2] is compute

def test_constructor_none_uncompute_creates_adjoint_s1_3_s0_34_s0_34_s0_34_s0_34():
    compute = qml.RX(0.3, wires=0)
    target = qml.PauliY(1)
    op = ChangeOpBasis(compute, target, None)
    assert isinstance(op.operands[0], qml.ops.Adjoint)
    assert op.operands[0].base is compute

def test_operand_ordering_is_reversed_s1_4_s0_35_s0_35_s0_35_s0_35():
    """ChangeOpBasis stores operands as (uncompute, target, compute)."""
    compute = qml.Hadamard(0)
    target = qml.PauliX(1)
    uncompute = qml.PauliZ(0)
    op = ChangeOpBasis(compute, target, uncompute)
    assert op.operands == (uncompute, target, compute)

def test_flatten_returns_reversed_operands_s1_5_s0_36_s0_36_s0_36_s0_36():
    compute = qml.Hadamard(0)
    target = qml.PauliX(1)
    uncompute = qml.PauliZ(0)
    op = ChangeOpBasis(compute, target, uncompute)
    data, metadata = op._flatten()
    assert data == (compute, target, uncompute)
    assert metadata == ()

def test_primitive_bind_call_with_none_uncompute_s1_6_s0_37_s0_37_s0_37_s0_37():
    """_primitive_bind_call should handle None uncompute by creating an adjoint."""
    compute = qml.Hadamard(0)
    target = qml.PauliX(1)
    if ChangeOpBasis._primitive is None:
        op = ChangeOpBasis(compute, target, None)
        assert isinstance(op.operands[0], qml.ops.Adjoint)
        assert op.operands[0].base is compute
    else:
        bound = ChangeOpBasis._primitive_bind_call(compute, target, None)
        assert bound is not None

def test_primitive_bind_call_with_explicit_uncompute_s1_7_s0_38_s0_38_s0_38_s0_38():
    compute = qml.Hadamard(0)
    target = qml.PauliX(1)
    uncompute = qml.PauliZ(0)
    if ChangeOpBasis._primitive is None:
        op = ChangeOpBasis(compute, target, uncompute)
        assert op.operands[0] is uncompute
    else:
        bound = ChangeOpBasis._primitive_bind_call(compute, target, uncompute)
        assert bound is not None

def test_matrix_raises_matrix_undefined_s1_8_s0_39_s0_39_s0_39_s0_39():
    op = change_op_basis(qml.Hadamard(0), qml.PauliX(1))
    with pytest.raises(MatrixUndefinedError):
        op.matrix()

def test_matrix_with_wire_order_raises_s1_9_s0_40_s0_40_s0_40_s0_40():
    op = change_op_basis(qml.Hadamard(0), qml.PauliX(1))
    with pytest.raises(MatrixUndefinedError):
        op.matrix(wire_order=[0, 1])

def test_sparse_matrix_raises_s1_10_s0_41_s0_41_s0_41_s0_41():
    op = change_op_basis(qml.Hadamard(0), qml.PauliX(1))
    with pytest.raises(SparseMatrixUndefinedError):
        op.sparse_matrix()

def test_sparse_matrix_with_format_raises_s1_11_s0_42_s0_42_s0_42_s0_42():
    op = change_op_basis(qml.Hadamard(0), qml.PauliX(1))
    with pytest.raises(SparseMatrixUndefinedError):
        op.sparse_matrix(format='csc')

def test_diagonalizing_gates_raises_s1_12_s0_43_s0_43_s0_43_s0_43():
    op = change_op_basis(qml.Hadamard(0), qml.PauliX(1))
    with pytest.raises(DiagGatesUndefinedError):
        op.diagonalizing_gates()

def test_eigvals_raises_s1_13_s0_44_s0_44_s0_44_s0_44():
    op = change_op_basis(qml.Hadamard(0), qml.PauliX(1))
    with pytest.raises(EigvalsUndefinedError):
        op.eigvals()

def test_class_flags_s1_14_s0_45_s0_45_s0_45_s0_45():
    assert ChangeOpBasis.has_matrix is False
    assert ChangeOpBasis.has_sparse_matrix is False
    assert ChangeOpBasis.grad_method is None
    assert ChangeOpBasis._op_symbol == '@'
    assert ChangeOpBasis._math_op is math.prod

def test_has_decomposition_and_has_adjoint_s1_15_s0_46_s0_46_s0_46_s0_46():
    op = change_op_basis(qml.Hadamard(0), qml.PauliX(1))
    assert op.has_decomposition is True
    assert op.has_adjoint is True

def test_resource_keys_frozenset_s1_16_s0_47_s0_47_s0_47_s0_47():
    assert ChangeOpBasis.resource_keys == frozenset({'compute_op', 'target_op', 'uncompute_op'})

def test_is_verified_hermitian_true_when_target_hermitian_s1_17_s0_48_s0_48_s0_48_s0_48():
    op = change_op_basis(qml.Hadamard(0), qml.PauliX(1))
    assert op.is_verified_hermitian is True

def test_is_verified_hermitian_false_when_target_not_hermitian_s1_18_s0_49_s0_49_s0_49_s0_49():
    op = change_op_basis(qml.Hadamard(0), qml.RX(0.5, wires=1))
    assert op.is_verified_hermitian is False

def test_sort_returns_list_unchanged_s1_19_s0_50_s0_50_s0_50_s0_50():
    ops = [qml.PauliX(0), qml.PauliY(1), qml.PauliZ(2)]
    result = ChangeOpBasis._sort(ops)
    assert result is ops
    assert result == ops

def test_sort_with_wire_map_returns_unchanged_s1_20_s0_51_s0_51_s0_51_s0_51():
    ops = [qml.PauliX(0), qml.PauliY(1)]
    wire_map = {0: 0, 1: 1}
    result = ChangeOpBasis._sort(ops, wire_map=wire_map)
    assert result is ops

def test_decomposition_returns_reversed_operands_s1_21_s0_52_s0_52_s0_52_s0_52():
    compute = qml.Hadamard(0)
    target = qml.PauliX(1)
    uncompute = qml.PauliZ(0)
    op = ChangeOpBasis(compute, target, uncompute)
    decomp = op.decomposition()
    assert decomp == [compute, target, uncompute]

def test_decomposition_queues_ops_when_recording_s1_22_s0_53_s0_53_s0_53_s0_53():
    compute = qml.Hadamard(0)
    target = qml.PauliX(1)
    uncompute = qml.PauliZ(0)
    op = ChangeOpBasis(compute, target, uncompute)
    with queuing.AnnotatedQueue() as q:
        decomp = op.decomposition()
    assert decomp == [compute, target, uncompute]
    assert len(q.queue) == 3

def test_decomposition_does_not_queue_when_not_recording_s1_23_s0_54_s0_54_s0_54_s0_54():
    compute = qml.Hadamard(0)
    target = qml.PauliX(1)
    uncompute = qml.PauliZ(0)
    op = ChangeOpBasis(compute, target, uncompute)
    decomp = op.decomposition()
    assert decomp == [compute, target, uncompute]

def test_adjoint_returns_change_op_basis_s1_24_s0_55_s0_55_s0_55_s0_55():
    op = change_op_basis(qml.Hadamard(0), qml.PauliX(1))
    adj = op.adjoint()
    assert isinstance(adj, ChangeOpBasis)

def test_adjoint_of_hermitian_target_s1_25_s0_56_s0_56_s0_56_s0_56():
    op = change_op_basis(qml.Hadamard(0), qml.PauliX(1))
    adj = op.adjoint()
    assert isinstance(adj, ChangeOpBasis)

def test_pauli_rep_all_operands_have_rep_s1_26_s0_57_s0_57_s0_57_s0_57():
    op = change_op_basis(qml.Hadamard(0), qml.PauliX(1))
    rep = op.pauli_rep
    if rep is not None:
        expected = qml.pauli.PauliSentence({qml.pauli.PauliWord({0: 'Z', 1: 'X'}): 1.0})
        assert rep == expected

def test_pauli_rep_returns_none_when_operand_lacks_rep_s1_27_s0_58_s0_58_s0_58_s0_58():
    op = change_op_basis(qml.RX(0.5, wires=0), qml.PauliX(1))
    assert op.pauli_rep is None

def test_pauli_rep_returns_none_when_target_lacks_rep_s1_28_s0_59_s0_59_s0_59_s0_59():
    op = change_op_basis(qml.Hadamard(0), qml.RX(0.5, wires=1))
    assert op.pauli_rep is None

def test_resource_params_contains_three_keys_s1_29_s0_60_s0_60_s0_60_s0_60():
    op = change_op_basis(qml.Hadamard(0), qml.PauliX(1))
    params = op.resource_params
    assert set(params.keys()) == {'compute_op', 'target_op', 'uncompute_op'}

def test_resource_params_maps_correct_operands_s1_30_s0_61_s0_61_s0_61_s0_61():
    compute = qml.Hadamard(0)
    target = qml.PauliX(1)
    uncompute = qml.PauliZ(0)
    op = ChangeOpBasis(compute, target, uncompute)
    params = op.resource_params
    assert params['compute_op'].op_type is qml.Hadamard
    assert params['target_op'].op_type is qml.PauliX
    assert params['uncompute_op'].op_type is qml.PauliZ

def test_wires_are_union_of_operands_s1_31_s0_62_s0_62_s0_62_s0_62():
    op = change_op_basis(qml.Hadamard(0), qml.PauliX(1))
    assert set(op.wires) == {0, 1}

def test_wires_with_overlapping_operands_s1_32_s0_63_s0_63_s0_63_s0_63():
    op = change_op_basis(qml.Hadamard(0), qml.PauliX(0))
    assert set(op.wires) == {0}

def test_queuing_records_change_op_basis_s1_33_s0_64_s0_64_s0_64_s0_64():
    with queuing.AnnotatedQueue() as q:
        op = change_op_basis(qml.Hadamard(0), qml.PauliX(1))
    assert op in q.queue

def test_adjoint_decomposition_registered_s1_34_s0_65_s0_65_s0_65_s0_65():
    """Adjoint(ChangeOpBasis) should have a registered decomposition."""
    op = change_op_basis(qml.Hadamard(0), qml.PauliX(1))
    adj = op.adjoint()
    assert adj.has_decomposition is True

def test_controlled_change_op_basis_has_decomposition_s1_35_s0_66_s0_66_s0_66_s0_66():
    op = change_op_basis(qml.Hadamard(0), qml.PauliX(1))
    ctrl_op = qml.ctrl(op, control=2)
    assert ctrl_op.has_decomposition is True

def test_decomposition_queues_operators_in_reverse_order_s1_1_s0_67_s0_67_s0_67():
    import pennylane as qml
    from pennylane.ops.op_math.change_op_basis import ChangeOpBasis
    from pennylane import queuing
    compute = qml.Hadamard(0)
    target = qml.PauliX(1)
    uncompute = qml.PauliZ(0)
    op = ChangeOpBasis(compute, target, uncompute)
    with queuing.AnnotatedQueue() as q:
        decomp = op.decomposition()
    assert decomp == [compute, target, uncompute]
    assert len(q.queue) == 3
    assert q.queue == [compute, target, uncompute]

def test_controlled_change_op_basis_resources_counts_uncompute_op_s1_1_s0_68_s0_68():
    import pennylane as qml
    from pennylane.ops.op_math.change_op_basis import _controlled_change_op_basis_resources
    compute = qml.Hadamard(0)
    target = qml.PauliX(1)
    uncompute = qml.PauliZ(0)
    op = qml.ops.op_math.ChangeOpBasis(compute, target, uncompute)
    resources = _controlled_change_op_basis_resources(num_control_wires=1, num_zero_control_values=0, num_work_wires=0, work_wire_type='borrowed', base_class=qml.ops.op_math.ChangeOpBasis, base_params=op.resource_params)
    compute_rep = qml.resource_rep(qml.Hadamard)
    uncompute_rep = qml.resource_rep(qml.PauliZ)
    assert resources[compute_rep] == 1
    assert resources[uncompute_rep] == 1

def test_change_op_basis_resources_counts_uncompute_op_distinct_from_compute_s1_1_s0_69():
    import pennylane as qml
    from pennylane.ops.op_math.change_op_basis import _change_op_basis_resources
    compute = qml.Hadamard(0)
    target = qml.PauliX(1)
    uncompute = qml.PauliZ(0)
    resources = _change_op_basis_resources(compute, target, uncompute)
    assert resources[compute] == 1
    assert resources[target] == 1
    assert resources[uncompute] == 1
    assert len(resources) == 3

# === Segment 1 ===
def test_adjoint_change_op_basis_resources_counts_target_adjoint_once_s1_1():
    import pennylane as qml
    from pennylane.ops.op_math.change_op_basis import _adjoint_change_op_basis_resources
    compute = qml.Hadamard(0)
    target = qml.PauliX(1)
    uncompute = qml.PauliZ(0)
    op = qml.ops.op_math.ChangeOpBasis(compute, target, uncompute)
    resources = _adjoint_change_op_basis_resources(op.resource_params)
    target_adjoint_rep = qml.resource_rep(qml.adjoint, base_class=qml.ops.op_math.ChangeOpBasis) if False else None
    from pennylane.ops.op_math.change_op_basis import adjoint_resource_rep
    target_op = op.resource_params['target_op']
    expected_key = adjoint_resource_rep(target_op.op_type, target_op.params)
    assert resources[expected_key] == 1
