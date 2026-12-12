# === Segment 0 ===
import numpy as np
import pytest
import pennylane as qml
from pennylane.ops.op_math.change_op_basis import ChangeOpBasis, change_op_basis, _change_op_basis_resources, _adjoint_change_op_basis_resources, _controlled_change_op_basis_resources
from pennylane.operation import MatrixUndefinedError, SparseMatrixUndefinedError, DiagGatesUndefinedError, EigvalsUndefinedError

def test_change_op_basis_returns_changeopbasis_instance_s0_1():
    compute = qml.Hadamard(0)
    target = qml.PauliZ(0)
    op = change_op_basis(compute, target)
    assert isinstance(op, ChangeOpBasis)

def test_change_op_basis_default_uncompute_is_adjoint_s0_2():
    compute = qml.Hadamard(0)
    target = qml.PauliZ(0)
    op = change_op_basis(compute, target)
    assert op.operands[2] is compute
    assert op.operands[1] is target
    assert op.operands[0] == qml.adjoint(compute)

def test_change_op_basis_explicit_uncompute_s0_3():
    compute = qml.Hadamard(0)
    target = qml.PauliZ(0)
    uncompute = qml.RX(0.3, wires=0)
    op = change_op_basis(compute, target, uncompute)
    assert op.operands[0] is uncompute
    assert op.operands[1] is target
    assert op.operands[2] is compute

def test_change_op_basis_operand_order_s0_4():
    compute = qml.Hadamard(0)
    target = qml.PauliZ(0)
    uncompute = qml.RX(0.3, wires=0)
    op = change_op_basis(compute, target, uncompute)
    assert list(op.operands) == [uncompute, target, compute]

def test_change_op_basis_flatten_roundtrip_s0_5():
    compute = qml.Hadamard(0)
    target = qml.PauliZ(0)
    uncompute = qml.RX(0.3, wires=0)
    op = change_op_basis(compute, target, uncompute)
    data, metadata = op._flatten()
    assert metadata == tuple()
    assert data[0] is compute
    assert data[1] is target
    assert data[2] is uncompute

def test_change_op_basis_matrix_raises_s0_6():
    op = change_op_basis(qml.Hadamard(0), qml.PauliZ(0))
    with pytest.raises(MatrixUndefinedError):
        op.matrix()

def test_change_op_basis_sparse_matrix_raises_s0_7():
    op = change_op_basis(qml.Hadamard(0), qml.PauliZ(0))
    with pytest.raises(SparseMatrixUndefinedError):
        op.sparse_matrix()

def test_change_op_basis_diagonalizing_gates_raises_s0_8():
    op = change_op_basis(qml.Hadamard(0), qml.PauliZ(0))
    with pytest.raises(DiagGatesUndefinedError):
        op.diagonalizing_gates()

def test_change_op_basis_eigvals_raises_s0_9():
    op = change_op_basis(qml.Hadamard(0), qml.PauliZ(0))
    with pytest.raises(EigvalsUndefinedError):
        op.eigvals()

def test_change_op_basis_has_matrix_false_s0_10():
    op = change_op_basis(qml.Hadamard(0), qml.PauliZ(0))
    assert op.has_matrix is False
    assert op.has_sparse_matrix is False

def test_change_op_basis_grad_method_none_s0_11():
    op = change_op_basis(qml.Hadamard(0), qml.PauliZ(0))
    assert op.grad_method is None

def test_change_op_basis_op_symbol_and_math_op_s0_12():
    op = change_op_basis(qml.Hadamard(0), qml.PauliZ(0))
    assert op._op_symbol == '@'
    assert op._math_op is np.prod or op._math_op is qml.math.prod

def test_change_op_basis_is_verified_hermitian_true_s0_13():
    op = change_op_basis(qml.Hadamard(0), qml.PauliZ(0))
    assert op.is_verified_hermitian is True

def test_change_op_basis_is_verified_hermitian_false_s0_14():
    op = change_op_basis(qml.Hadamard(0), qml.RX(0.3, wires=0))
    assert op.is_verified_hermitian is False

def test_change_op_basis_has_decomposition_true_s0_15():
    op = change_op_basis(qml.Hadamard(0), qml.PauliZ(0))
    assert op.has_decomposition is True

def test_change_op_basis_decomposition_order_s0_16():
    compute = qml.Hadamard(0)
    target = qml.PauliZ(0)
    uncompute = qml.RX(0.3, wires=0)
    op = change_op_basis(compute, target, uncompute)
    decomp = op.decomposition()
    assert decomp[0] is compute
    assert decomp[1] is target
    assert decomp[2] is uncompute

def test_change_op_basis_has_adjoint_true_s0_17():
    op = change_op_basis(qml.Hadamard(0), qml.PauliZ(0))
    assert op.has_adjoint is True

def test_change_op_basis_adjoint_of_adjoint_equals_original_s0_18():
    compute = qml.Hadamard(0)
    target = qml.PauliZ(0)
    uncompute = qml.RX(0.3, wires=0)
    op = change_op_basis(compute, target, uncompute)
    adj_adj = op.adjoint().adjoint()
    assert adj_adj.operands[0] == uncompute
    assert adj_adj.operands[1] == target
    assert adj_adj.operands[2] == compute

def test_change_op_basis_pauli_rep_none_when_operand_has_none_s0_19():
    op = change_op_basis(qml.Hadamard(0), qml.RX(0.3, wires=0))
    assert op.pauli_rep is None

def test_change_op_basis_resource_params_keys_s0_20():
    compute = qml.Hadamard(0)
    target = qml.PauliZ(0)
    uncompute = qml.RX(0.3, wires=0)
    op = change_op_basis(compute, target, uncompute)
    params = op.resource_params
    assert set(params.keys()) == {'compute_op', 'target_op', 'uncompute_op'}

def test_change_op_basis_resource_params_types_s0_21():
    compute = qml.Hadamard(0)
    target = qml.PauliZ(0)
    uncompute = qml.RX(0.3, wires=0)
    op = change_op_basis(compute, target, uncompute)
    params = op.resource_params
    assert params['compute_op'].op_type is qml.Hadamard
    assert params['target_op'].op_type is qml.PauliZ
    assert params['uncompute_op'].op_type is qml.RX

def test_change_op_basis_sort_returns_unchanged_s0_22():
    compute = qml.Hadamard(0)
    target = qml.PauliZ(0)
    uncompute = qml.RX(0.3, wires=0)
    op = change_op_basis(compute, target, uncompute)
    ops = list(op.operands)
    sorted_ops = ChangeOpBasis._sort(ops)
    assert sorted_ops == ops

def test_change_op_basis_resource_keys_s0_23():
    assert ChangeOpBasis.resource_keys == frozenset({'compute_op', 'target_op', 'uncompute_op'})

def test_change_op_basis_resources_function_s0_24():
    compute = qml.Hadamard(0)
    target = qml.PauliZ(0)
    uncompute = qml.RX(0.3, wires=0)
    op = change_op_basis(compute, target, uncompute)
    params = op.resource_params
    resources = _change_op_basis_resources(params['compute_op'], params['target_op'], params['uncompute_op'])
    assert resources[params['compute_op']] == 1
    assert resources[params['target_op']] == 1
    assert resources[params['uncompute_op']] == 1
    assert sum(resources.values()) == 3

def test_adjoint_change_op_basis_resources_function_s0_25():
    compute = qml.Hadamard(0)
    target = qml.PauliZ(0)
    uncompute = qml.RX(0.3, wires=0)
    op = change_op_basis(compute, target, uncompute)
    params = op.resource_params
    resources = _adjoint_change_op_basis_resources(params)
    assert resources[params['compute_op']] == 1
    assert resources[params['uncompute_op']] == 1
    assert sum(resources.values()) == 3

def test_controlled_change_op_basis_resources_function_s0_26():
    compute = qml.Hadamard(0)
    target = qml.PauliZ(0)
    uncompute = qml.RX(0.3, wires=0)
    op = change_op_basis(compute, target, uncompute)
    params = op.resource_params
    resources = _controlled_change_op_basis_resources(num_control_wires=1, num_zero_control_values=0, num_work_wires=0, work_wire_type='borrowed', base_class=ChangeOpBasis, base_params=params)
    assert resources[params['compute_op']] == 1
    assert resources[params['uncompute_op']] == 1
    assert sum(resources.values()) == 3

def test_change_op_basis_decomposition_queuing_s0_27():
    compute = qml.Hadamard(0)
    target = qml.PauliZ(0)
    uncompute = qml.RX(0.3, wires=0)
    op = change_op_basis(compute, target, uncompute)
    with qml.queuing.AnnotatedQueue() as q:
        decomp = op.decomposition()
    assert len(q.queue) == 3
    assert decomp[0] is compute
    assert decomp[1] is target
    assert decomp[2] is uncompute

def test_change_op_basis_adjoint_decomposition_registered_s0_28():
    compute = qml.Hadamard(0)
    target = qml.PauliZ(0)
    uncompute = qml.RX(0.3, wires=0)
    op = change_op_basis(compute, target, uncompute)
    adj = op.adjoint()
    decomp = adj.decomposition()
    assert len(decomp) == 3

def test_change_op_basis_controlled_decomposition_registered_s0_29():
    compute = qml.Hadamard(0)
    target = qml.PauliZ(0)
    uncompute = qml.RX(0.3, wires=0)
    op = change_op_basis(compute, target, uncompute)
    ctrl_op = qml.ops.op_math.ctrl(op, control=1)
    decomp = ctrl_op.decomposition()
    assert len(decomp) == 3

def test_change_op_basis_multi_qubit_s0_30():
    compute = qml.Hadamard(0) @ qml.Hadamard(1)
    target = qml.CNOT(wires=[0, 1])
    uncompute = qml.Hadamard(0) @ qml.Hadamard(1)
    op = change_op_basis(compute, target, uncompute)
    assert op.operands[2] is compute
    assert op.operands[1] is target
    assert op.operands[0] is uncompute
    assert op.is_verified_hermitian is True

def test_change_op_basis_pauli_rep_multi_qubit_s0_31():
    compute = qml.Hadamard(0)
    target = qml.CNOT(wires=[0, 1])
    uncompute = qml.Hadamard(0)
    op = change_op_basis(compute, target, uncompute)
    rep = op.pauli_rep
    expected = qml.CZ(wires=[0, 1]).pauli_rep
    assert rep == expected

def test_change_op_basis_equality_s0_32():
    compute = qml.Hadamard(0)
    target = qml.PauliZ(0)
    uncompute = qml.RX(0.3, wires=0)
    op1 = change_op_basis(compute, target, uncompute)
    op2 = change_op_basis(compute, target, uncompute)
    assert op1 == op2

def test_change_op_basis_inequality_different_target_s0_33():
    compute = qml.Hadamard(0)
    uncompute = qml.RX(0.3, wires=0)
    op1 = change_op_basis(compute, qml.PauliZ(0), uncompute)
    op2 = change_op_basis(compute, qml.PauliX(0), uncompute)
    assert op1 != op2

def test_change_op_basis_wires_s0_34():
    compute = qml.Hadamard(0)
    target = qml.CNOT(wires=[0, 1])
    uncompute = qml.Hadamard(0)
    op = change_op_basis(compute, target, uncompute)
    assert set(op.wires) == {0, 1}

def test_change_op_basis_adjoint_wires_s0_35():
    compute = qml.Hadamard(0)
    target = qml.CNOT(wires=[0, 1])
    uncompute = qml.Hadamard(0)
    op = change_op_basis(compute, target, uncompute)
    adj = op.adjoint()
    assert set(adj.wires) == {0, 1}

def test_change_op_basis_non_hermitian_target_s0_36():
    op = change_op_basis(qml.Hadamard(0), qml.RX(0.3, wires=0))
    assert op.is_verified_hermitian is False

def test_change_op_basis_adjoint_hermitian_preserved_s0_37():
    op = change_op_basis(qml.Hadamard(0), qml.PauliZ(0))
    adj = op.adjoint()
    assert adj.is_verified_hermitian is True

def test_change_op_basis_decomposition_returns_list_s0_38():
    op = change_op_basis(qml.Hadamard(0), qml.PauliZ(0))
    decomp = op.decomposition()
    assert isinstance(decomp, list)
    assert len(decomp) == 3

def test_change_op_basis_operands_length_s0_39():
    op = change_op_basis(qml.Hadamard(0), qml.PauliZ(0))
    assert len(op.operands) == 3

def test_change_op_basis_flatten_metadata_empty_s0_40():
    op = change_op_basis(qml.Hadamard(0), qml.PauliZ(0))
    _, metadata = op._flatten()
    assert metadata == tuple()

def test_change_op_basis_resource_params_consistency_s0_41():
    compute = qml.Hadamard(0)
    target = qml.PauliZ(0)
    uncompute = qml.RX(0.3, wires=0)
    op = change_op_basis(compute, target, uncompute)
    params = op.resource_params
    assert params['compute_op'].op_type is type(op.operands[2])
    assert params['target_op'].op_type is type(op.operands[1])
    assert params['uncompute_op'].op_type is type(op.operands[0])

def test_change_op_basis_adjoint_resource_params_s0_42():
    compute = qml.Hadamard(0)
    target = qml.PauliZ(0)
    uncompute = qml.RX(0.3, wires=0)
    op = change_op_basis(compute, target, uncompute)
    adj = op.adjoint()
    params = adj.resource_params
    assert set(params.keys()) == {'compute_op', 'target_op', 'uncompute_op'}

def test_change_op_basis_controlled_resource_params_s0_43():
    compute = qml.Hadamard(0)
    target = qml.PauliZ(0)
    uncompute = qml.RX(0.3, wires=0)
    op = change_op_basis(compute, target, uncompute)
    ctrl_op = qml.ops.op_math.ctrl(op, control=1)
    params = ctrl_op.resource_params
    assert 'base_params' in params or 'base_class' in params

def test_change_op_basis_math_op_is_prod_s0_44():
    op = change_op_basis(qml.Hadamard(0), qml.PauliZ(0))
    assert op._math_op is qml.math.prod

def test_change_op_basis_adjoint_operands_are_adjoints_lazy_false_s0_45():
    compute = qml.Hadamard(0)
    target = qml.PauliZ(0)
    uncompute = qml.RX(0.3, wires=0)
    op = change_op_basis(compute, target, uncompute)
    adj = op.adjoint()
    assert not isinstance(adj.operands[0], qml.ops.op_math.Adjoint)
    assert not isinstance(adj.operands[1], qml.ops.op_math.Adjoint)
    assert not isinstance(adj.operands[2], qml.ops.op_math.Adjoint)

def test_change_op_basis_adjoint_of_hermitian_ops_s0_46():
    compute = qml.Hadamard(0)
    target = qml.PauliZ(0)
    uncompute = qml.Hadamard(0)
    op = change_op_basis(compute, target, uncompute)
    adj = op.adjoint()
    assert adj.operands[0] == compute
    assert adj.operands[1] == target
    assert adj.operands[2] == uncompute

def test_change_op_basis_pauli_rep_identity_s0_47():
    op = change_op_basis(qml.Identity(0), qml.PauliZ(0))
    rep = op.pauli_rep
    assert rep == qml.PauliZ(0).pauli_rep

def test_change_op_basis_adjoint_pauli_rep_non_hermitian_s0_48():
    op = change_op_basis(qml.Hadamard(0), qml.RX(0.3, wires=0))
    adj = op.adjoint()
    expected = change_op_basis(qml.Hadamard(0), qml.RX(-0.3, wires=0))
    assert adj.pauli_rep == expected.pauli_rep

def test_change_op_basis_adjoint_decomposition_queuing_s0_49():
    compute = qml.Hadamard(0)
    target = qml.PauliZ(0)
    uncompute = qml.RX(0.3, wires=0)
    op = change_op_basis(compute, target, uncompute)
    adj = op.adjoint()
    with qml.queuing.AnnotatedQueue() as q:
        adj.decomposition()
    assert len(q.queue) == 3

def test_change_op_basis_controlled_decomposition_queuing_s0_50():
    compute = qml.Hadamard(0)
    target = qml.PauliZ(0)
    uncompute = qml.RX(0.3, wires=0)
    op = change_op_basis(compute, target, uncompute)
    ctrl_op = qml.ops.op_math.ctrl(op, control=1)
    with qml.queuing.AnnotatedQueue() as q:
        ctrl_op.decomposition()
    assert len(q.queue) == 3

def test_change_op_basis_adjoint_resource_params_consistency_s0_51():
    compute = qml.Hadamard(0)
    target = qml.PauliZ(0)
    uncompute = qml.RX(0.3, wires=0)
    op = change_op_basis(compute, target, uncompute)
    adj = op.adjoint()
    params = adj.resource_params
    assert params['compute_op'].op_type is type(op.operands[0])
    assert params['uncompute_op'].op_type is type(op.operands[2])

def test_change_op_basis_controlled_resource_params_consistency_s0_52():
    compute = qml.Hadamard(0)
    target = qml.PauliZ(0)
    uncompute = qml.RX(0.3, wires=0)
    op = change_op_basis(compute, target, uncompute)
    ctrl_op = qml.ops.op_math.ctrl(op, control=1)
    params = ctrl_op.resource_params
    assert 'base_params' in params
    base_params = params['base_params']
    assert set(base_params.keys()) == {'compute_op', 'target_op', 'uncompute_op'}

def test_change_op_basis_adjoint_adjoint_identity_s0_53():
    compute = qml.Hadamard(0)
    target = qml.PauliZ(0)
    uncompute = qml.RX(0.3, wires=0)
    op = change_op_basis(compute, target, uncompute)
    adj_adj = op.adjoint().adjoint()
    assert adj_adj == op

def test_change_op_basis_adjoint_adjoint_pauli_rep_s0_54():
    op = change_op_basis(qml.Hadamard(0), qml.PauliZ(0))
    adj_adj = op.adjoint().adjoint()
    assert adj_adj.pauli_rep == op.pauli_rep

def test_change_op_basis_adjoint_adjoint_hermitian_s0_55():
    op = change_op_basis(qml.Hadamard(0), qml.PauliZ(0))
    adj_adj = op.adjoint().adjoint()
    assert adj_adj.is_verified_hermitian is True

def test_change_op_basis_adjoint_adjoint_wires_s0_56():
    compute = qml.Hadamard(0)
    target = qml.CNOT(wires=[0, 1])
    uncompute = qml.Hadamard(0)
    op = change_op_basis(compute, target, uncompute)
    adj_adj = op.adjoint().adjoint()
    assert set(adj_adj.wires) == {0, 1}

def test_change_op_basis_adjoint_adjoint_resource_params_s0_57():
    compute = qml.Hadamard(0)
    target = qml.PauliZ(0)
    uncompute = qml.RX(0.3, wires=0)
    op = change_op_basis(compute, target, uncompute)
    adj_adj = op.adjoint().adjoint()
    params = adj_adj.resource_params
    assert set(params.keys()) == {'compute_op', 'target_op', 'uncompute_op'}

def test_change_op_basis_adjoint_adjoint_operands_s0_58():
    compute = qml.Hadamard(0)
    target = qml.PauliZ(0)
    uncompute = qml.RX(0.3, wires=0)
    op = change_op_basis(compute, target, uncompute)
    adj_adj = op.adjoint().adjoint()
    assert adj_adj.operands[0] == uncompute
    assert adj_adj.operands[1] == target
    assert adj_adj.operands[2] == compute

def test_change_op_basis_adjoint_adjoint_flatten_s0_59():
    compute = qml.Hadamard(0)
    target = qml.PauliZ(0)
    uncompute = qml.RX(0.3, wires=0)
    op = change_op_basis(compute, target, uncompute)
    adj_adj = op.adjoint().adjoint()
    data, metadata = adj_adj._flatten()
    assert metadata == tuple()
    assert data[0] == compute
    assert data[1] == target
    assert data[2] == uncompute

def test_change_op_basis_adjoint_adjoint_equality_s0_60():
    compute = qml.Hadamard(0)
    target = qml.PauliZ(0)
    uncompute = qml.RX(0.3, wires=0)
    op = change_op_basis(compute, target, uncompute)
    adj_adj = op.adjoint().adjoint()
    assert adj_adj == op

def test_change_op_basis_adjoint_adjoint_inequality_s0_61():
    compute = qml.Hadamard(0)
    target = qml.PauliZ(0)
    uncompute = qml.RX(0.3, wires=0)
    op = change_op_basis(compute, target, uncompute)
    adj_adj = op.adjoint().adjoint()
    op2 = change_op_basis(compute, qml.PauliX(0), uncompute)
    assert adj_adj != op2

def test_change_op_basis_adjoint_adjoint_has_decomposition_s0_62():
    op = change_op_basis(qml.Hadamard(0), qml.PauliZ(0))
    adj_adj = op.adjoint().adjoint()
    assert adj_adj.has_decomposition is True

def test_change_op_basis_adjoint_adjoint_has_adjoint_s0_63():
    op = change_op_basis(qml.Hadamard(0), qml.PauliZ(0))
    adj_adj = op.adjoint().adjoint()
    assert adj_adj.has_adjoint is True

def test_change_op_basis_adjoint_adjoint_grad_method_s0_64():
    op = change_op_basis(qml.Hadamard(0), qml.PauliZ(0))
    adj_adj = op.adjoint().adjoint()
    assert adj_adj.grad_method is None

def test_change_op_basis_adjoint_adjoint_has_matrix_s0_65():
    op = change_op_basis(qml.Hadamard(0), qml.PauliZ(0))
    adj_adj = op.adjoint().adjoint()
    assert adj_adj.has_matrix is False
    assert adj_adj.has_sparse_matrix is False

def test_change_op_basis_adjoint_adjoint_matrix_raises_s0_66():
    op = change_op_basis(qml.Hadamard(0), qml.PauliZ(0))
    adj_adj = op.adjoint().adjoint()
    with pytest.raises(MatrixUndefinedError):
        adj_adj.matrix()

def test_change_op_basis_adjoint_adjoint_sparse_matrix_raises_s0_67():
    op = change_op_basis(qml.Hadamard(0), qml.PauliZ(0))
    adj_adj = op.adjoint().adjoint()
    with pytest.raises(SparseMatrixUndefinedError):
        adj_adj.sparse_matrix()

def test_change_op_basis_adjoint_adjoint_diagonalizing_gates_raises_s0_68():
    op = change_op_basis(qml.Hadamard(0), qml.PauliZ(0))
    adj_adj = op.adjoint().adjoint()
    with pytest.raises(DiagGatesUndefinedError):
        adj_adj.diagonalizing_gates()

def test_change_op_basis_adjoint_adjoint_eigvals_raises_s0_69():
    op = change_op_basis(qml.Hadamard(0), qml.PauliZ(0))
    adj_adj = op.adjoint().adjoint()
    with pytest.raises(EigvalsUndefinedError):
        adj_adj.eigvals()

def test_change_op_basis_adjoint_adjoint_op_symbol_s0_70():
    op = change_op_basis(qml.Hadamard(0), qml.PauliZ(0))
    adj_adj = op.adjoint().adjoint()
    assert adj_adj._op_symbol == '@'

def test_change_op_basis_adjoint_adjoint_math_op_s0_71():
    op = change_op_basis(qml.Hadamard(0), qml.PauliZ(0))
    adj_adj = op.adjoint().adjoint()
    assert adj_adj._math_op is qml.math.prod

def test_change_op_basis_adjoint_adjoint_resource_keys_s0_72():
    op = change_op_basis(qml.Hadamard(0), qml.PauliZ(0))
    adj_adj = op.adjoint().adjoint()
    assert adj_adj.resource_keys == frozenset({'compute_op', 'target_op', 'uncompute_op'})

def test_change_op_basis_adjoint_adjoint_sort_s0_73():
    compute = qml.Hadamard(0)
    target = qml.PauliZ(0)
    uncompute = qml.RX(0.3, wires=0)
    op = change_op_basis(compute, target, uncompute)
    adj_adj = op.adjoint().adjoint()
    ops = list(adj_adj.operands)
    sorted_ops = ChangeOpBasis._sort(ops)
    assert sorted_ops == ops

def test_change_op_basis_adjoint_adjoint_is_verified_hermitian_s0_74():
    op = change_op_basis(qml.Hadamard(0), qml.PauliZ(0))
    adj_adj = op.adjoint().adjoint()
    assert adj_adj.is_verified_hermitian is True

def test_change_op_basis_adjoint_adjoint_is_verified_hermitian_false_s0_75():
    op = change_op_basis(qml.Hadamard(0), qml.RX(0.3, wires=0))
    adj_adj = op.adjoint().adjoint()
    assert adj_adj.is_verified_hermitian is False

def test_change_op_basis_adjoint_adjoint_pauli_rep_none_s0_76():
    op = change_op_basis(qml.Hadamard(0), qml.RX(0.3, wires=0))
    adj_adj = op.adjoint().adjoint()
    assert adj_adj.pauli_rep is None

def test_change_op_basis_adjoint_adjoint_pauli_rep_identity_s0_77():
    op = change_op_basis(qml.Identity(0), qml.PauliZ(0))
    adj_adj = op.adjoint().adjoint()
    assert adj_adj.pauli_rep == qml.PauliZ(0).pauli_rep

def test_change_op_basis_adjoint_adjoint_pauli_rep_multi_qubit_s0_78():
    compute = qml.Hadamard(0)
    target = qml.CNOT(wires=[0, 1])
    uncompute = qml.Hadamard(0)
    op = change_op_basis(compute, target, uncompute)
    adj_adj = op.adjoint().adjoint()
    expected = qml.CZ(wires=[0, 1]).pauli_rep
    assert adj_adj.pauli_rep == expected

def test_change_op_basis_adjoint_adjoint_equality_multi_qubit_s0_79():
    compute = qml.Hadamard(0)
    target = qml.CNOT(wires=[0, 1])
    uncompute = qml.Hadamard(0)
    op = change_op_basis(compute, target, uncompute)
    adj_adj = op.adjoint().adjoint()
    assert adj_adj == op

def test_change_op_basis_adjoint_adjoint_inequality_multi_qubit_s0_80():
    compute = qml.Hadamard(0)
    target = qml.CNOT(wires=[0, 1])
    uncompute = qml.Hadamard(0)
    op = change_op_basis(compute, target, uncompute)
    adj_adj = op.adjoint().adjoint()
    op2 = change_op_basis(compute, qml.CZ(wires=[0, 1]), uncompute)
    assert adj_adj != op2

def test_change_op_basis_adjoint_adjoint_has_decomposition_multi_qubit_s0_81():
    compute = qml.Hadamard(0)
    target = qml.CNOT(wires=[0, 1])
    uncompute = qml.Hadamard(0)
    op = change_op_basis(compute, target, uncompute)
    adj_adj = op.adjoint().adjoint()
    assert adj_adj.has_decomposition is True

def test_change_op_basis_adjoint_adjoint_has_adjoint_multi_qubit_s0_82():
    compute = qml.Hadamard(0)
    target = qml.CNOT(wires=[0, 1])
    uncompute = qml.Hadamard(0)
    op = change_op_basis(compute, target, uncompute)
    adj_adj = op.adjoint().adjoint()
    assert adj_adj.has_adjoint is True

def test_change_op_basis_adjoint_adjoint_grad_method_multi_qubit_s0_83():
    compute = qml.Hadamard(0)
    target = qml.CNOT(wires=[0, 1])
    uncompute = qml.Hadamard(0)
    op = change_op_basis(compute, target, uncompute)
    adj_adj = op.adjoint().adjoint()
    assert adj_adj.grad_method is None

def test_change_op_basis_adjoint_adjoint_has_matrix_multi_qubit_s0_84():
    compute = qml.Hadamard(0)
    target = qml.CNOT(wires=[0, 1])
    uncompute = qml.Hadamard(0)
    op = change_op_basis(compute, target, uncompute)
    adj_adj = op.adjoint().adjoint()
    assert adj_adj.has_matrix is False
    assert adj_adj.has_sparse_matrix is False

def test_change_op_basis_adjoint_adjoint_matrix_raises_multi_qubit_s0_85():
    compute = qml.Hadamard(0)
    target = qml.CNOT(wires=[0, 1])
    uncompute = qml.Hadamard(0)
    op = change_op_basis(compute, target, uncompute)
    adj_adj = op.adjoint().adjoint()
    with pytest.raises(MatrixUndefinedError):
        adj_adj.matrix()

def test_change_op_basis_adjoint_adjoint_sparse_matrix_raises_multi_qubit_s0_86():
    compute = qml.Hadamard(0)
    target = qml.CNOT(wires=[0, 1])
    uncompute = qml.Hadamard(0)
    op = change_op_basis(compute, target, uncompute)
    adj_adj = op.adjoint().adjoint()
    with pytest.raises(SparseMatrixUndefinedError):
        adj_adj.sparse_matrix()

def test_change_op_basis_adjoint_adjoint_diagonalizing_gates_raises_multi_qubit_s0_87():
    compute = qml.Hadamard(0)
    target = qml.CNOT(wires=[0, 1])
    uncompute = qml.Hadamard(0)
    op = change_op_basis(compute, target, uncompute)
    adj_adj = op.adjoint().adjoint()
    with pytest.raises(DiagGatesUndefinedError):
        adj_adj.diagonalizing_gates()

def test_change_op_basis_adjoint_adjoint_eigvals_raises_multi_qubit_s0_88():
    compute = qml.Hadamard(0)
    target = qml.CNOT(wires=[0, 1])
    uncompute = qml.Hadamard(0)
    op = change_op_basis(compute, target, uncompute)
    adj_adj = op.adjoint().adjoint()
    with pytest.raises(EigvalsUndefinedError):
        adj_adj.eigvals()

def test_change_op_basis_adjoint_adjoint_op_symbol_multi_qubit_s0_89():
    compute = qml.Hadamard(0)
    target = qml.CNOT(wires=[0, 1])
    uncompute = qml.Hadamard(0)
    op = change_op_basis(compute, target, uncompute)
    adj_adj = op.adjoint().adjoint()
    assert adj_adj._op_symbol == '@'

def test_change_op_basis_adjoint_adjoint_math_op_multi_qubit_s0_90():
    compute = qml.Hadamard(0)
    target = qml.CNOT(wires=[0, 1])
    uncompute = qml.Hadamard(0)
    op = change_op_basis(compute, target, uncompute)
    adj_adj = op.adjoint().adjoint()
    assert adj_adj._math_op is qml.math.prod

def test_change_op_basis_adjoint_adjoint_resource_keys_multi_qubit_s0_91():
    compute = qml.Hadamard(0)
    target = qml.CNOT(wires=[0, 1])
    uncompute = qml.Hadamard(0)
    op = change_op_basis(compute, target, uncompute)
    adj_adj = op.adjoint().adjoint()
    assert adj_adj.resource_keys == frozenset({'compute_op', 'target_op', 'uncompute_op'})

def test_change_op_basis_adjoint_adjoint_sort_multi_qubit_s0_92():
    compute = qml.Hadamard(0)
    target = qml.CNOT(wires=[0, 1])
    uncompute = qml.Hadamard(0)
    op = change_op_basis(compute, target, uncompute)
    adj_adj = op.adjoint().adjoint()
    ops = list(adj_adj.operands)
    sorted_ops = ChangeOpBasis._sort(ops)
    assert sorted_ops == ops

def test_change_op_basis_adjoint_adjoint_is_verified_hermitian_multi_qubit_s0_93():
    compute = qml.Hadamard(0)
    target = qml.CNOT(wires=[0, 1])
    uncompute = qml.Hadamard(0)
    op = change_op_basis(compute, target, uncompute)
    adj_adj = op.adjoint().adjoint()
    assert adj_adj.is_verified_hermitian is True

def test_change_op_basis_adjoint_adjoint_is_verified_hermitian_false_multi_qubit_s0_94():
    compute = qml.Hadamard(0)
    target = qml.CRX(0.3, wires=[0, 1])
    uncompute = qml.Hadamard(0)
    op = change_op_basis(compute, target, uncompute)
    adj_adj = op.adjoint().adjoint()
    assert adj_adj.is_verified_hermitian is False

def test_change_op_basis_adjoint_adjoint_pauli_rep_none_multi_qubit_s0_95():
    compute = qml.Hadamard(0)
    target = qml.CRX(0.3, wires=[0, 1])
    uncompute = qml.Hadamard(0)
    op = change_op_basis(compute, target, uncompute)
    adj_adj = op.adjoint().adjoint()
    assert adj_adj.pauli_rep is None

def test_change_op_basis_adjoint_adjoint_pauli_rep_identity_multi_qubit_s0_96():
    compute = qml.Identity(0)
    target = qml.CNOT(wires=[0, 1])
    uncompute = qml.Identity(0)
    op = change_op_basis(compute, target, uncompute)
    adj_adj = op.adjoint().adjoint()
    assert adj_adj.pauli_rep == qml.CNOT(wires=[0, 1]).pauli_rep

def test_change_op_basis_adjoint_adjoint_pauli_rep_x_basis_multi_qubit_s0_97():
    compute = qml.Hadamard(0)
    target = qml.CNOT(wires=[0, 1])
    uncompute = qml.Hadamard(0)
    op = change_op_basis(compute, target, uncompute)
    adj_adj = op.adjoint().adjoint()
    assert adj_adj.pauli_rep == qml.CZ(wires=[0, 1]).pauli_rep

def test_change_op_basis_adjoint_adjoint_pauli_rep_y_basis_multi_qubit_s0_98():
    compute = qml.Hadamard(0)
    target = qml.CY(wires=[0, 1])
    uncompute = qml.Hadamard(0)
    op = change_op_basis(compute, target, uncompute)
    adj_adj = op.adjoint().adjoint()
    expected = qml.CY(wires=[0, 1]).pauli_rep
    assert adj_adj.pauli_rep == expected

def test_change_op_basis_adjoint_adjoint_pauli_rep_composition_multi_qubit_s0_99():
    compute = qml.Hadamard(0)
    target = qml.CZ(wires=[0, 1])
    uncompute = qml.Hadamard(0)
    op = change_op_basis(compute, target, uncompute)
    adj_adj = op.adjoint().adjoint()
    assert adj_adj.pauli_rep == qml.CNOT(wires=[0, 1]).pauli_rep

# === Segment 1 ===
import numpy as np
import pytest
import pennylane as qml
from pennylane.ops.op_math.change_op_basis import ChangeOpBasis, change_op_basis, _change_op_basis_resources, _adjoint_change_op_basis_resources, _controlled_change_op_basis_resources
from pennylane.operation import MatrixUndefinedError, SparseMatrixUndefinedError, DiagGatesUndefinedError, EigvalsUndefinedError

def test_change_op_basis_primitive_bind_call_default_uncompute_s1_1():
    compute = qml.Hadamard(0)
    target = qml.PauliZ(0)
    op = change_op_basis(compute, target)
    assert isinstance(op, ChangeOpBasis)
    assert op.operands[2] is compute
    assert op.operands[1] is target
    assert op.operands[0] == qml.adjoint(compute)

def test_change_op_basis_primitive_bind_call_explicit_uncompute_s1_2():
    compute = qml.Hadamard(0)
    target = qml.PauliZ(0)
    uncompute = qml.RX(0.3, wires=0)
    op = change_op_basis(compute, target, uncompute)
    assert op.operands[0] is uncompute
    assert op.operands[1] is target
    assert op.operands[2] is compute

def test_change_op_basis_adjoint_structure_s1_3():
    compute = qml.Hadamard(0)
    target = qml.PauliZ(0)
    uncompute = qml.RX(0.3, wires=0)
    op = change_op_basis(compute, target, uncompute)
    adj = op.adjoint()
    assert isinstance(adj, ChangeOpBasis)
    assert adj.operands[0] == qml.Hadamard(0)
    assert adj.operands[1] == qml.PauliZ(0)
    assert adj.operands[2] == qml.RX(-0.3, wires=0)

def test_change_op_basis_pauli_rep_s1_4():
    op = change_op_basis(qml.Hadamard(0), qml.PauliZ(0))
    rep = op.pauli_rep
    assert rep is None

def test_change_op_basis_hermitian_identity_s1_5():
    op = change_op_basis(qml.Hadamard(0), qml.PauliZ(0))
    assert op.pauli_rep is None

# === Segment 2 ===
import numpy as np
import pytest
import pennylane as qml
from pennylane.ops.op_math.change_op_basis import ChangeOpBasis, change_op_basis, _change_op_basis_resources, _adjoint_change_op_basis_resources, _controlled_change_op_basis_resources, _adjoint_change_op_basis_decomp, _controlled_change_op_basis_decomposition
from pennylane.operation import MatrixUndefinedError, SparseMatrixUndefinedError, DiagGatesUndefinedError, EigvalsUndefinedError

def test_primitive_bind_call_with_uncompute_none_s2_1():
    """_primitive_bind_call with uncompute_op=None should build adjoint of compute_op.

    Since cls._primitive may be None in this environment, we patch it with a
    recording stub to exercise the branch logic.
    """
    recorded = {}

    class _StubPrimitive:

        def bind(self, *args):
            recorded['args'] = args
            return args
    original = ChangeOpBasis._primitive
    ChangeOpBasis._primitive = _StubPrimitive()
    try:
        result = ChangeOpBasis._primitive_bind_call(qml.Hadamard(0), qml.PauliZ(0))
    finally:
        ChangeOpBasis._primitive = original
    assert 'args' in recorded
    compute_op, target_op, uncompute_op = recorded['args']
    assert isinstance(compute_op, qml.Hadamard)
    assert isinstance(target_op, qml.PauliZ)
    assert isinstance(uncompute_op, qml.ops.op_math.Adjoint)
    assert isinstance(uncompute_op.base, qml.Hadamard)
    assert result == recorded['args']

def test_primitive_bind_call_with_explicit_uncompute_s2_2():
    """_primitive_bind_call with explicit uncompute_op should use it directly."""
    recorded = {}

    class _StubPrimitive:

        def bind(self, *args):
            recorded['args'] = args
            return args
    original = ChangeOpBasis._primitive
    ChangeOpBasis._primitive = _StubPrimitive()
    try:
        ChangeOpBasis._primitive_bind_call(qml.Hadamard(0), qml.PauliZ(0), qml.Hadamard(0))
    finally:
        ChangeOpBasis._primitive = original
    compute_op, target_op, uncompute_op = recorded['args']
    assert isinstance(compute_op, qml.Hadamard)
    assert isinstance(target_op, qml.PauliZ)
    assert isinstance(uncompute_op, qml.Hadamard)

def test_primitive_bind_call_uncompute_none_uses_adjoint_s2_3():
    """When uncompute_op is None, the bound uncompute must be adjoint(compute)."""
    recorded = {}

    class _StubPrimitive:

        def bind(self, *args):
            recorded['args'] = args
            return args
    original = ChangeOpBasis._primitive
    ChangeOpBasis._primitive = _StubPrimitive()
    try:
        compute = qml.RX(0.3, 0)
        ChangeOpBasis._primitive_bind_call(compute, qml.PauliZ(0))
    finally:
        ChangeOpBasis._primitive = original
    _, _, uncompute_op = recorded['args']
    assert isinstance(uncompute_op, qml.ops.op_math.Adjoint)
    assert isinstance(uncompute_op.base, qml.RX)
    assert np.isclose(uncompute_op.base.parameters[0], 0.3)

# === Segment 3 ===
import numpy as np
import pytest
import pennylane as qml
from pennylane.ops.op_math.change_op_basis import ChangeOpBasis, change_op_basis, _change_op_basis_resources, _adjoint_change_op_basis_resources, _controlled_change_op_basis_resources
from pennylane.operation import MatrixUndefinedError, SparseMatrixUndefinedError, DiagGatesUndefinedError, EigvalsUndefinedError

def test_fceg_r1_constructor_ordering_and_operands_s3_1():
    """[I3] Generic complex unitary: ChangeOpBasis stores (uncompute, target, compute)."""
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    compute = qml.QubitUnitary(U, wires=0)
    target = qml.PauliZ(0)
    op = change_op_basis(compute, target)
    assert op.operands[1] is target
    assert op.operands[2] is compute
    assert op.operands[0].base is compute

def test_fceg_r1_decomposition_roundtrip_matrix_s3_2():
    """[O1] Decomposition product equals compute† @ target @ compute via explicit matrices."""
    rng = np.random.default_rng(7)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    compute = qml.QubitUnitary(U, wires=0)
    target = qml.PauliZ(0)
    op = change_op_basis(compute, target)
    decomp = op.decomposition()
    assert len(decomp) == 3
    M = np.eye(2, dtype=complex)
    for g in decomp:
        M = qml.matrix(g) @ M
    expected = U.conj().T @ np.diag([1.0, -1.0]) @ U
    np.testing.assert_allclose(M, expected, rtol=1e-06, atol=1e-07)

def test_fceg_r1_adjoint_equivariance_s3_3():
    """[O3] adjoint(ChangeOpBasis) matches adjoint of the underlying product."""
    rng = np.random.default_rng(11)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    compute = qml.QubitUnitary(U, wires=0)
    target = qml.PauliZ(0)
    op = change_op_basis(compute, target)
    adj = op.adjoint()
    assert isinstance(adj, ChangeOpBasis)
    M = np.eye(2, dtype=complex)
    for g in adj.decomposition():
        M = qml.matrix(g) @ M
    expected = (U.conj().T @ np.diag([1.0, -1.0]) @ U).conj().T
    np.testing.assert_allclose(M, expected, rtol=1e-06, atol=1e-07)

def test_fceg_r1_matrix_undefined_contract_s3_4():
    """[O4] matrix/sparse_matrix/diagonalizing_gates/eigvals raise documented errors."""
    op = change_op_basis(qml.Hadamard(0), qml.PauliZ(0))
    with pytest.raises(MatrixUndefinedError):
        op.matrix()
    with pytest.raises(SparseMatrixUndefinedError):
        op.sparse_matrix()
    with pytest.raises(DiagGatesUndefinedError):
        op.diagonalizing_gates()
    with pytest.raises(EigvalsUndefinedError):
        op.eigvals()

def test_fceg_r1_flatten_roundtrip_s3_5():
    """[O3] _flatten returns (compute, target, uncompute) and reconstructs the op."""
    compute = qml.RX(0.37, wires=0)
    target = qml.PauliZ(0)
    op = change_op_basis(compute, target)
    operands, _ = op._flatten()
    assert len(operands) == 3
    assert operands[0] is compute
    assert operands[1] is target
    assert operands[2].base is compute
    rebuilt = ChangeOpBasis(*operands)
    assert rebuilt.operands[1] is target

def test_fceg_r1_pauli_rep_none_for_non_pauli_compute_s3_6():
    """[O4] _build_pauli_rep returns None when compute is not a Pauli op."""
    op = change_op_basis(qml.RX(0.3, wires=0), qml.PauliZ(0))
    assert op._build_pauli_rep() is None

# === Segment 4 ===
import numpy as np
import pytest
import pennylane as qml
from pennylane.ops.op_math.change_op_basis import ChangeOpBasis, change_op_basis, _change_op_basis_resources, _adjoint_change_op_basis_resources, _controlled_change_op_basis_resources
from pennylane.operation import MatrixUndefinedError, SparseMatrixUndefinedError, DiagGatesUndefinedError, EigvalsUndefinedError

def test_fceg_r1_resources_counts_s4_1():
    """[O4] Resource functions count compute/target/uncompute correctly."""
    compute = qml.resource_rep(qml.Hadamard)
    target = qml.resource_rep(qml.PauliZ)
    uncompute = qml.resource_rep(qml.Hadamard)
    res = _change_op_basis_resources(compute, target, uncompute)
    assert res[compute] == 2
    assert res[target] == 1
    assert sum(res.values()) == 3

def test_fceg_r1_controlled_resources_s4_2():
    """[O4] Controlled resource function includes controlled target."""
    compute = qml.resource_rep(qml.Hadamard)
    target = qml.resource_rep(qml.PauliZ)
    uncompute = qml.resource_rep(qml.Hadamard)
    base_params = {'compute_op': compute, 'target_op': target, 'uncompute_op': uncompute}
    res = _controlled_change_op_basis_resources(num_control_wires=1, num_zero_control_values=0, num_work_wires=0, work_wire_type='borrowed', base_class=ChangeOpBasis, base_params=base_params)
    assert res[compute] == 2
    assert sum(res.values()) == 3

# === Segment 5 ===
import numpy as np
import pytest
import pennylane as qml
from pennylane.ops.op_math.change_op_basis import ChangeOpBasis, change_op_basis, _change_op_basis_resources, _adjoint_change_op_basis_resources, _controlled_change_op_basis_resources
from pennylane.operation import MatrixUndefinedError, SparseMatrixUndefinedError, DiagGatesUndefinedError, EigvalsUndefinedError
from pennylane.decomposition import resource_rep

def test_fceg_r2_operand_order_and_decomposition_roundtrip_s5_1():
    """[O4] Operand order: self[0]=uncompute, self[1]=target, self[2]=compute."""
    H = qml.Hadamard(0)
    Z = qml.PauliZ(0)
    RX = qml.RX(0.37, 0)
    op = change_op_basis(RX, Z, H)
    assert op[0] is H
    assert op[1] is Z
    assert op[2] is RX
    dec = op.decomposition()
    assert dec == [RX, Z, H]
    flat_ops, flat_params = op._flatten()
    assert flat_ops == (RX, Z, H)
    assert flat_params == ()

def test_fceg_r2_default_uncompute_is_adjoint_of_compute_s5_2():
    """[O3] When uncompute_op is None, it defaults to adjoint(compute_op)."""
    RX = qml.RX(0.73, 0)
    Z = qml.PauliZ(0)
    op = change_op_basis(RX, Z)
    assert op[2] is RX
    assert op[0].base is RX
    dec = op.decomposition()
    assert dec[0] is RX
    assert dec[1] is Z
    assert dec[2].base is RX

def test_fceg_r2_matrix_sparse_diag_eigvals_raise_s5_3():
    """[O4] Documented exception contracts for matrix/sparse/diag/eigvals."""
    op = change_op_basis(qml.Hadamard(0), qml.PauliZ(0))
    with pytest.raises(MatrixUndefinedError):
        op.matrix()
    with pytest.raises(SparseMatrixUndefinedError):
        op.sparse_matrix()
    with pytest.raises(DiagGatesUndefinedError):
        op.diagonalizing_gates()
    with pytest.raises(EigvalsUndefinedError):
        op.eigvals()

def test_fceg_r2_pauli_rep_none_for_non_pauli_compute_s5_4():
    """[O4] _build_pauli_rep returns None when compute op has no pauli_rep."""
    op = change_op_basis(qml.RX(0.37, 0), qml.PauliZ(0))
    assert op._build_pauli_rep() is None

def test_fceg_r2_is_verified_hermitian_tracks_target_s5_5():
    """[O4] is_verified_hermitian mirrors target operand's flag."""
    H = qml.Hadamard(0)
    Z = qml.PauliZ(0)
    op_herm = change_op_basis(H, Z)
    assert op_herm.is_verified_hermitian == Z.is_verified_hermitian
    RX = qml.RX(0.37, 0)
    op_nonherm = change_op_basis(H, RX)
    assert op_nonherm.is_verified_hermitian == RX.is_verified_hermitian

def test_fceg_r2_resource_params_and_resources_consistency_s5_6():
    """[O4] resource_params keys and _change_op_basis_resources counts."""
    H = qml.Hadamard(0)
    Z = qml.PauliZ(0)
    RX = qml.RX(0.37, 0)
    op = change_op_basis(RX, Z, H)
    rp = op.resource_params
    assert set(rp.keys()) == {'compute_op', 'target_op', 'uncompute_op'}
    assert rp['compute_op'] == resource_rep(qml.RX, **RX.resource_params)
    assert rp['target_op'] == resource_rep(qml.PauliZ, **Z.resource_params)
    assert rp['uncompute_op'] == resource_rep(qml.Hadamard, **H.resource_params)
    res = _change_op_basis_resources(rp['compute_op'], rp['target_op'], rp['uncompute_op'])
    assert res[rp['compute_op']] == 1
    assert res[rp['target_op']] == 1
    assert res[rp['uncompute_op']] == 1

def test_fceg_r2_adjoint_and_controlled_resource_maps_s5_7():
    """[O4] Adjoint/controlled resource maps reference correct op types."""
    H = qml.Hadamard(0)
    Z = qml.PauliZ(0)
    RX = qml.RX(0.37, 0)
    op = change_op_basis(RX, Z, H)
    rp = op.resource_params
    adj_res = _adjoint_change_op_basis_resources(rp)
    assert adj_res[rp['compute_op']] == 1
    assert adj_res[rp['uncompute_op']] == 1
    from pennylane.decomposition.resources import adjoint_resource_rep
    expected_adj_target = adjoint_resource_rep(rp['target_op'].op_type, rp['target_op'].params)
    assert adj_res[expected_adj_target] == 1
    ctrl_res = _controlled_change_op_basis_resources(num_control_wires=1, num_zero_control_values=0, num_work_wires=0, work_wire_type='borrowed', base_class=ChangeOpBasis, base_params=rp)
    assert ctrl_res[rp['compute_op']] == 1
    assert ctrl_res[rp['uncompute_op']] == 1
    from pennylane.decomposition import controlled_resource_rep
    expected_ctrl_target = controlled_resource_rep(rp['target_op'].op_type, rp['target_op'].params, num_control_wires=1, num_zero_control_values=0, num_work_wires=0, work_wire_type='borrowed')
    assert ctrl_res[expected_ctrl_target] == 1
