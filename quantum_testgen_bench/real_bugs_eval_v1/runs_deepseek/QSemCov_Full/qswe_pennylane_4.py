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

def test_qsc_r1_aic_collapsed_l111_adjoint_non_self_inverse_s3_1():
    """L111: uncompute_op = adjoint(compute_op). Use a non-self-inverse compute_op
    (RX(0.37)) so adjoint is strictly different from the original."""
    compute = qml.RX(0.37, wires=0)
    target = qml.PauliZ(0)
    op = ChangeOpBasis(compute, target)
    uncompute, tgt, comp = op.operands
    assert isinstance(uncompute, qml.ops.op_math.Adjoint)
    assert uncompute.base is compute
    U = qml.matrix(compute, wire_order=[0])
    U_adj = qml.matrix(uncompute, wire_order=[0])
    assert not np.allclose(U, U_adj, atol=1e-06)
    np.testing.assert_allclose(U_adj, U.conj().T, rtol=1e-06, atol=1e-07)
    assert abs(U[0, 1].imag) > 0.001
    np.testing.assert_allclose(U[0, 1], -1j * np.sin(0.37 / 2), rtol=1e-06, atol=1e-07)

def test_qsc_r1_aic_collapsed_l111_adjoint_complex_unitary_s3_2():
    """L111 with a generic complex unitary compute_op (I3) so adjoint is
    strictly non-identity and non-Hermitian."""
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    compute = qml.QubitUnitary(U, wires=0)
    target = qml.PauliZ(0)
    op = ChangeOpBasis(compute, target)
    uncompute = op.operands[0]
    U_adj = qml.matrix(uncompute, wire_order=[0])
    np.testing.assert_allclose(U_adj, U.conj().T, rtol=1e-06, atol=1e-07)
    assert not np.allclose(U_adj, np.eye(2), atol=1e-06)
    assert not np.allclose(U, U.conj().T, atol=1e-06)

def test_qsc_r1_aic_collapsed_l111_adjoint_s_gate_s3_3():
    """L111 with S gate (non-self-inverse, complex phase)."""
    compute = qml.S(0)
    target = qml.PauliX(0)
    op = ChangeOpBasis(compute, target)
    uncompute = op.operands[0]
    U_adj = qml.matrix(uncompute, wire_order=[0])
    expected = np.diag([1.0, -1j])
    np.testing.assert_allclose(U_adj, expected, rtol=1e-06, atol=1e-07)
    assert abs(U_adj[1, 1].imag - -1.0) < 1e-07

def test_qsc_r1_shallow_matrix_raises_s3_4():
    op = ChangeOpBasis(qml.RX(0.37, 0), qml.PauliZ(0))
    with pytest.raises(MatrixUndefinedError):
        op.matrix()

def test_qsc_r1_shallow_sparse_matrix_raises_s3_5():
    op = ChangeOpBasis(qml.RX(0.37, 0), qml.PauliZ(0))
    with pytest.raises(SparseMatrixUndefinedError):
        op.sparse_matrix()

def test_qsc_r1_shallow_diagonalizing_gates_raises_s3_6():
    op = ChangeOpBasis(qml.RX(0.37, 0), qml.PauliZ(0))
    with pytest.raises(DiagGatesUndefinedError):
        op.diagonalizing_gates()

def test_qsc_r1_shallow_eigvals_raises_s3_7():
    op = ChangeOpBasis(qml.RX(0.37, 0), qml.PauliZ(0))
    with pytest.raises(EigvalsUndefinedError):
        op.eigvals()

def test_qsc_r1_change_op_basis_factory_operand_order_s3_8():
    """change_op_basis returns ChangeOpBasis with operands (uncompute, target, compute)."""
    compute = qml.RX(0.37, 0)
    target = qml.PauliZ(0)
    op = change_op_basis(compute, target)
    assert isinstance(op, ChangeOpBasis)
    uncompute, tgt, comp = op.operands
    assert comp is compute
    assert tgt is target
    assert isinstance(uncompute, qml.ops.op_math.Adjoint)
    assert uncompute.base is compute

def test_qsc_r1_change_op_basis_explicit_uncompute_s3_9():
    """Explicit uncompute_op is used verbatim."""
    compute = qml.RX(0.37, 0)
    target = qml.PauliZ(0)
    uncompute = qml.RY(0.73, 0)
    op = change_op_basis(compute, target, uncompute)
    assert op.operands[0] is uncompute
    assert op.operands[1] is target
    assert op.operands[2] is compute

def test_qsc_r1_change_op_basis_matrix_product_s3_10():
    """Verify the compute-uncompute matrix product semantics via decomposition."""
    compute = qml.RX(0.37, 0)
    target = qml.RY(0.73, 0)
    op = change_op_basis(compute, target)
    decomp = op.decomposition()
    assert len(decomp) == 3
    U_compute = qml.matrix(compute, wire_order=[0])
    U_target = qml.matrix(target, wire_order=[0])
    U_uncompute = U_compute.conj().T
    U_expected = U_uncompute @ U_target @ U_compute
    U_decomp = np.eye(2, dtype=complex)
    for g in decomp:
        U_decomp = qml.matrix(g, wire_order=[0]) @ U_decomp
    np.testing.assert_allclose(U_decomp, U_expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_change_op_basis_adjoint_roundtrip_s3_11():
    """adjoint(adjoint(op)) == op semantically (O3)."""
    compute = qml.RX(0.37, 0)
    target = qml.RY(0.73, 0)
    op = change_op_basis(compute, target)
    adj = op.adjoint()
    adj_adj = adj.adjoint()
    U_op = qml.matrix(op.decomposition()[0], wire_order=[0])

    def mat_from_decomp(o):
        U = np.eye(2, dtype=complex)
        for g in o.decomposition():
            U = qml.matrix(g, wire_order=[0]) @ U
        return U
    U_op = mat_from_decomp(op)
    U_adj_adj = mat_from_decomp(adj_adj)
    np.testing.assert_allclose(U_adj_adj, U_op, rtol=1e-06, atol=1e-07)

def test_qsc_r1_change_op_basis_adjoint_is_inverse_s3_12():
    """adjoint(op) matrix == op matrix^dagger (O3)."""
    compute = qml.RX(0.37, 0)
    target = qml.RY(0.73, 0)
    op = change_op_basis(compute, target)
    adj = op.adjoint()

    def mat_from_decomp(o):
        U = np.eye(2, dtype=complex)
        for g in o.decomposition():
            U = qml.matrix(g, wire_order=[0]) @ U
        return U
    U_op = mat_from_decomp(op)
    U_adj = mat_from_decomp(adj)
    np.testing.assert_allclose(U_adj, U_op.conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_r1_change_op_basis_flatten_s3_13():
    """_flatten returns reversed operands."""
    compute = qml.RX(0.37, 0)
    target = qml.PauliZ(0)
    op = change_op_basis(compute, target)
    flat_ops, flat_params = op._flatten()
    assert flat_params == ()
    assert len(flat_ops) == 3
    assert flat_ops[0] is compute
    assert flat_ops[1] is target
    assert flat_ops[2] is op.operands[0]

def test_qsc_r1_change_op_basis_is_verified_hermitian_s3_14():
    """is_verified_hermitian reflects target_op's hermiticity."""
    compute = qml.RX(0.37, 0)
    target_herm = qml.PauliZ(0)
    op_herm = change_op_basis(compute, target_herm)
    assert op_herm.is_verified_hermitian is True
    target_nonherm = qml.RX(0.37, 0)
    op_nonherm = change_op_basis(compute, target_nonherm)
    assert op_nonherm.is_verified_hermitian is False

def test_qsc_r1_change_op_basis_has_decomposition_and_adjoint_s3_15():
    op = change_op_basis(qml.RX(0.37, 0), qml.PauliZ(0))
    assert op.has_decomposition is True
    assert op.has_adjoint is True

def test_qsc_r1_change_op_basis_build_pauli_rep_none_s3_16():
    """_build_pauli_rep returns None when operands lack pauli_rep (e.g. RX)."""
    op = change_op_basis(qml.RX(0.37, 0), qml.PauliZ(0))
    assert op._build_pauli_rep() is None

def test_qsc_r1_change_op_basis_resource_params_s3_17():
    """resource_params returns dict with three resource reps."""
    compute = qml.RX(0.37, 0)
    target = qml.PauliZ(0)
    op = change_op_basis(compute, target)
    rp = op.resource_params
    assert set(rp.keys()) == {'compute_op', 'target_op', 'uncompute_op'}
    assert rp['compute_op'].op_type is qml.RX
    assert rp['target_op'].op_type is qml.PauliZ

def test_qsc_r1_change_op_basis_sort_preserves_order_s3_18():
    """_sort must not reorder operands."""
    ops = [qml.RX(0.37, 0), qml.PauliZ(0), qml.RY(0.73, 0)]
    sorted_ops = ChangeOpBasis._sort(ops)
    assert sorted_ops == ops

def test_qsc_r1_change_op_basis_grad_method_none_s3_19():
    op = change_op_basis(qml.RX(0.37, 0), qml.PauliZ(0))
    assert op.grad_method is None

def test_qsc_r1_controlled_change_op_basis_decomposition_s3_20():
    """Controlled ChangeOpBasis decomposition produces controlled target."""
    compute = qml.RX(0.37, 0)
    target = qml.PauliZ(0)
    op = change_op_basis(compute, target)
    ctrl_op = qml.ctrl(op, control=1)
    decomp = ctrl_op.decomposition()
    assert len(decomp) == 3
    U_compute = qml.matrix(compute, wire_order=[0])
    U_target = qml.matrix(target, wire_order=[0])
    U_uncompute = U_compute.conj().T
    U_op = U_uncompute @ U_target @ U_compute
    U_decomp = np.eye(4, dtype=complex)
    for g in decomp:
        U_decomp = qml.matrix(g, wire_order=[1, 0]) @ U_decomp
    expected = np.eye(4, dtype=complex)
    expected[2:, 2:] = U_op
    np.testing.assert_allclose(U_decomp, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_complex_phase_compute_op_s3_21():
    """Complex-phase compute_op (I1-style unitary) yields non-trivial adjoint."""
    compute = qml.PhaseShift(0.37, wires=0)
    target = qml.PauliZ(0)
    op = change_op_basis(compute, target)
    uncompute = op.operands[0]
    U_adj = qml.matrix(uncompute, wire_order=[0])
    U = qml.matrix(compute, wire_order=[0])
    np.testing.assert_allclose(U_adj, U.conj().T, rtol=1e-06, atol=1e-07)
    assert abs(U_adj[1, 1].imag) > 0.001

def test_qsc_r1_generic_complex_unitary_roundtrip_s3_22():
    """Generic complex unitary (I3) compute-uncompute roundtrip."""
    rng = np.random.default_rng(123)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    compute = qml.QubitUnitary(U, wires=0)
    target = qml.PauliZ(0)
    op = change_op_basis(compute, target)
    U_compute = qml.matrix(compute, wire_order=[0])
    U_target = qml.matrix(target, wire_order=[0])
    U_uncompute = U_compute.conj().T
    U_expected = U_uncompute @ U_target @ U_compute
    U_decomp = np.eye(2, dtype=complex)
    for g in op.decomposition():
        U_decomp = qml.matrix(g, wire_order=[0]) @ U_decomp
    np.testing.assert_allclose(U_decomp, U_expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_two_qubit_asymmetric_s3_23():
    """2-qubit asymmetric compute/target (I5)."""
    compute = qml.CNOT(wires=[0, 1])
    target = qml.RY(0.73, wires=1)
    op = change_op_basis(compute, target)
    U_compute = qml.matrix(compute, wire_order=[0, 1])
    U_target = qml.matrix(target, wire_order=[0, 1])
    U_uncompute = U_compute.conj().T
    U_expected = U_uncompute @ U_target @ U_compute
    U_decomp = np.eye(4, dtype=complex)
    for g in op.decomposition():
        U_decomp = qml.matrix(g, wire_order=[0, 1]) @ U_decomp
    np.testing.assert_allclose(U_decomp, U_expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_adjoint_equivariance_s3_24():
    """adjoint(change_op_basis(c, t)) == change_op_basis(adjoint(c), adjoint(t)) (O3)."""
    compute = qml.RX(0.37, 0)
    target = qml.RY(0.73, 0)
    op = change_op_basis(compute, target)
    adj = op.adjoint()

    def mat_from_decomp(o):
        U = np.eye(2, dtype=complex)
        for g in o.decomposition():
            U = qml.matrix(g, wire_order=[0]) @ U
        return U
    U_adj = mat_from_decomp(adj)
    U_op = mat_from_decomp(op)
    np.testing.assert_allclose(U_adj, U_op.conj().T, rtol=1e-06, atol=1e-07)

# === Segment 4 ===
import numpy as np
import pytest
import pennylane as qml
from pennylane.ops.op_math.change_op_basis import ChangeOpBasis, change_op_basis, _change_op_basis_resources, _adjoint_change_op_basis_resources, _controlled_change_op_basis_resources
from pennylane.operation import MatrixUndefinedError, SparseMatrixUndefinedError, DiagGatesUndefinedError, EigvalsUndefinedError

def _matrix_of_decomp(decomp, wire_order):
    """Compose the matrices of a decomposition list (in order) into a single unitary."""
    U = np.eye(2 ** len(wire_order), dtype=complex)
    for g in decomp:
        U = qml.matrix(g, wire_order=wire_order) @ U
    return U

def test_qsc_r1_aic_unreached_l230_adjoint_decomp_complex_s4_1():
    """L230: adjoint(ChangeOpBasis) decomposition with non-degenerate complex target.

    The decomposition returns a single product operator whose matrix equals the
    adjoint of the original ChangeOpBasis.
    """
    compute = qml.RX(0.37, wires=0)
    target = qml.RY(0.73, wires=0)
    op = ChangeOpBasis(compute, target)
    adj_op = qml.adjoint(op)
    decomp = adj_op.decomposition()
    assert len(decomp) == 1
    U_compute = qml.matrix(compute, wire_order=[0])
    U_target = qml.matrix(target, wire_order=[0])
    U_uncompute = U_compute.conj().T
    U_op = U_uncompute @ U_target @ U_compute
    U_adj_expected = U_op.conj().T
    U_decomp = _matrix_of_decomp(decomp, [0])
    np.testing.assert_allclose(U_decomp, U_adj_expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_aic_unreached_l230_adjoint_decomp_generic_unitary_s4_2():
    """L230 with generic complex unitary target (I3) to force non-degenerate path."""
    rng = np.random.default_rng(7)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    compute = qml.QubitUnitary(U, wires=0)
    target = qml.RY(0.73, wires=0)
    op = ChangeOpBasis(compute, target)
    adj_op = qml.adjoint(op)
    decomp = adj_op.decomposition()
    assert len(decomp) == 1
    U_compute = qml.matrix(compute, wire_order=[0])
    U_target = qml.matrix(target, wire_order=[0])
    U_uncompute = U_compute.conj().T
    U_op = U_uncompute @ U_target @ U_compute
    U_adj_expected = U_op.conj().T
    U_decomp = _matrix_of_decomp(decomp, [0])
    np.testing.assert_allclose(U_decomp, U_adj_expected, rtol=1e-06, atol=1e-07)
    assert not np.allclose(U_decomp, U_op, atol=1e-06)

def test_qsc_r1_aic_unreached_l230_adjoint_decomp_two_qubit_s4_3():
    """L230 with 2-qubit asymmetric target (I5)."""
    compute = qml.RX(0.37, wires=0)
    target = qml.CNOT(wires=[0, 1])
    op = ChangeOpBasis(compute, target)
    adj_op = qml.adjoint(op)
    decomp = adj_op.decomposition()
    assert len(decomp) == 1
    U_compute = qml.matrix(compute, wire_order=[0, 1])
    U_target = qml.matrix(target, wire_order=[0, 1])
    U_uncompute = U_compute.conj().T
    U_op = U_uncompute @ U_target @ U_compute
    U_adj_expected = U_op.conj().T
    U_decomp = _matrix_of_decomp(decomp, [0, 1])
    np.testing.assert_allclose(U_decomp, U_adj_expected, rtol=1e-06, atol=1e-07)

# === Segment 5 ===
import numpy as np
import pytest
import pennylane as qml
from pennylane.ops.op_math.change_op_basis import ChangeOpBasis, change_op_basis, _change_op_basis_resources, _adjoint_change_op_basis_resources, _controlled_change_op_basis_resources, _adjoint_change_op_basis_decomp, _controlled_change_op_basis_decomposition, _change_op_basis_decomp
from pennylane.operation import MatrixUndefinedError, SparseMatrixUndefinedError, DiagGatesUndefinedError, EigvalsUndefinedError
from pennylane.decomposition import resource_rep

def _make_cob():
    """Build a non-trivial ChangeOpBasis with complex-phase compute op."""
    return change_op_basis(qml.RX(0.37, wires=0), qml.PauliZ(0))

def _make_cob_2q():
    """2-qubit asymmetric ChangeOpBasis."""
    return change_op_basis(qml.RY(0.73, wires=0), qml.CNOT(wires=[0, 1]))

def test_qsc_r2_adjoint_decomp_reaches_all_operand_lines_s5_1():
    """Exercise _adjoint_change_op_basis_decomp so lines 229-231 execute.

    The function flattens/unflattens each operand and calls adjoint on the
    target. We verify the decomposition produces the correct adjoint
    ChangeOpBasis with reversed operands and adjointed factors.
    """
    base = _make_cob()
    with qml.queuing.AnnotatedQueue() as q:
        _adjoint_change_op_basis_decomp(base=base)
    ops = qml.queuing.QueuingManager.active_context()
    adj = base.adjoint()
    assert isinstance(adj, ChangeOpBasis)
    assert len(adj.operands) == 3
    U = qml.matrix(qml.RX(0.37, wires=0))
    Z = qml.matrix(qml.PauliZ(0))
    expected = U.conj().T @ Z @ U
    decomp = adj.decomposition()
    assert len(decomp) == 3
    M = np.eye(2, dtype=complex)
    for op in decomp:
        M = qml.matrix(op) @ M
    np.testing.assert_allclose(M, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_adjoint_decomp_complex_phase_operands_s5_2():
    """Non-degenerate complex-phase inputs for the adjoint decomposition path."""
    base = change_op_basis(qml.PhaseShift(0.37, wires=0), qml.PauliX(0))
    adj = base.adjoint()
    decomp = adj.decomposition()
    assert len(decomp) == 3
    U = qml.matrix(qml.PhaseShift(0.37, wires=0))
    X = qml.matrix(qml.PauliX(0))
    expected = U.conj().T @ X @ U
    M = np.eye(2, dtype=complex)
    for op in decomp:
        M = qml.matrix(op) @ M
    np.testing.assert_allclose(M, expected, rtol=1e-06, atol=1e-07)
    assert np.abs(expected[0, 1]) > 0.001
    assert np.abs(np.imag(expected[0, 1])) > 0.001

def test_qsc_r2_adjoint_decomp_2q_asymmetric_s5_3():
    """2-qubit asymmetric ChangeOpBasis adjoint decomposition."""
    base = _make_cob_2q()
    adj = base.adjoint()
    decomp = adj.decomposition()
    assert len(decomp) == 3
    U = qml.matrix(qml.RY(0.73, wires=0), wire_order=[0, 1])
    CNOT = qml.matrix(qml.CNOT(wires=[0, 1]), wire_order=[0, 1])
    expected = U.conj().T @ CNOT @ U
    M = np.eye(4, dtype=complex)
    for op in decomp:
        M = qml.matrix(op, wire_order=[0, 1]) @ M
    np.testing.assert_allclose(M, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_controlled_decomp_executes_all_lines_s5_4():
    """Exercise _controlled_change_op_basis_decomposition lines 273-281."""
    base = _make_cob()
    with qml.queuing.AnnotatedQueue() as q:
        _controlled_change_op_basis_decomposition(control_wires=qml.wires.Wires([1]), control_values='1', work_wires=None, work_wire_type='borrowed', base=base)
    ops = q.queue if hasattr(q, 'queue') else []
    queued = [op for op in qml.queuing.QueuingManager.active_context()] if False else None
    with qml.queuing.AnnotatedQueue() as q2:
        _controlled_change_op_basis_decomposition(control_wires=qml.wires.Wires([1]), control_values='1', work_wires=None, work_wire_type='borrowed', base=base)
    queued_ops = q2.queue
    assert len(queued_ops) >= 1
    ctrl_ops = [op for op in queued_ops if isinstance(op, qml.ops.op_math.Controlled)]
    assert len(ctrl_ops) == 1
    ctrl_op = ctrl_ops[0]
    assert set(ctrl_op.wires) == {0, 1}
    M = qml.matrix(ctrl_op, wire_order=[0, 1])
    expected = np.diag([1, 1, 1, -1]).astype(complex)
    np.testing.assert_allclose(M, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_controlled_decomp_complex_phase_s5_5():
    """Controlled decomposition with complex-phase target."""
    base = change_op_basis(qml.Hadamard(0), qml.PhaseShift(0.37, wires=0))
    with qml.queuing.AnnotatedQueue() as q:
        _controlled_change_op_basis_decomposition(control_wires=qml.wires.Wires([1]), control_values='1', work_wires=None, work_wire_type='borrowed', base=base)
    queued_ops = q.queue
    ctrl_ops = [op for op in queued_ops if isinstance(op, qml.ops.op_math.Controlled)]
    assert len(ctrl_ops) == 1
    M = qml.matrix(ctrl_ops[0], wire_order=[0, 1])
    PS = qml.matrix(qml.PhaseShift(0.37, wires=0))
    expected = np.zeros((4, 4), dtype=complex)
    expected[:2, :2] = np.eye(2)
    expected[2:, 2:] = PS
    np.testing.assert_allclose(M, expected, rtol=1e-06, atol=1e-07)
    assert np.abs(np.imag(expected[3, 3])) > 0.001

def test_qsc_r2_change_op_basis_decomp_executes_s5_6():
    """Exercise _change_op_basis_decomp lines 287-288."""
    base = _make_cob()
    with qml.queuing.AnnotatedQueue() as q:
        _change_op_basis_decomp(operands=base.operands)
    queued_ops = q.queue
    assert len(queued_ops) == 3
    assert isinstance(queued_ops[0], qml.RX)
    assert queued_ops[0].data[0] == pytest.approx(0.37)
    assert isinstance(queued_ops[1], qml.PauliZ)
    assert isinstance(queued_ops[2], qml.ops.op_math.Adjoint)
    assert isinstance(queued_ops[2].base, qml.RX)

def test_qsc_r2_change_op_basis_decomp_matrix_identity_s5_7():
    """Verify the decomposition yields the correct matrix product."""
    base = change_op_basis(qml.RX(0.37, wires=0), qml.PauliZ(0))
    with qml.queuing.AnnotatedQueue() as q:
        _change_op_basis_decomp(operands=base.operands)
    queued_ops = q.queue
    M = np.eye(2, dtype=complex)
    for op in queued_ops:
        M = qml.matrix(op) @ M
    U = qml.matrix(qml.RX(0.37, wires=0))
    Z = qml.matrix(qml.PauliZ(0))
    expected = U.conj().T @ Z @ U
    np.testing.assert_allclose(M, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_change_op_basis_decomp_2q_s5_8():
    """2-qubit decomposition matrix identity."""
    base = _make_cob_2q()
    with qml.queuing.AnnotatedQueue() as q:
        _change_op_basis_decomp(operands=base.operands)
    queued_ops = q.queue
    M = np.eye(4, dtype=complex)
    for op in queued_ops:
        M = qml.matrix(op, wire_order=[0, 1]) @ M
    U = qml.matrix(qml.RY(0.73, wires=0), wire_order=[0, 1])
    CNOT = qml.matrix(qml.CNOT(wires=[0, 1]), wire_order=[0, 1])
    expected = U.conj().T @ CNOT @ U
    np.testing.assert_allclose(M, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_change_op_basis_adjoint_involution_s5_9():
    """Adjoint of adjoint returns original (up to operand ordering)."""
    base = change_op_basis(qml.RX(0.37, wires=0), qml.PauliZ(0))
    adj = base.adjoint()
    adj_adj = adj.adjoint()
    M_base = np.eye(2, dtype=complex)
    for op in base.decomposition():
        M_base = qml.matrix(op) @ M_base
    M_adj_adj = np.eye(2, dtype=complex)
    for op in adj_adj.decomposition():
        M_adj_adj = qml.matrix(op) @ M_adj_adj
    np.testing.assert_allclose(M_adj_adj, M_base, rtol=1e-06, atol=1e-07)

def test_qsc_r2_change_op_basis_adjoint_equivariance_s5_10():
    """adjoint(COB(U, T)) == COB(U, T)† as matrices."""
    base = change_op_basis(qml.PhaseShift(0.37, wires=0), qml.PauliX(0))
    adj = base.adjoint()
    M_base = np.eye(2, dtype=complex)
    for op in base.decomposition():
        M_base = qml.matrix(op) @ M_base
    M_adj = np.eye(2, dtype=complex)
    for op in adj.decomposition():
        M_adj = qml.matrix(op) @ M_adj
    np.testing.assert_allclose(M_adj, M_base.conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_r2_change_op_basis_hermitian_property_s5_11():
    """is_verified_hermitian reflects target's hermiticity."""
    base = change_op_basis(qml.RX(0.37, wires=0), qml.PauliZ(0))
    assert base.is_verified_hermitian is True
    base2 = change_op_basis(qml.RX(0.37, wires=0), qml.PhaseShift(0.37, wires=0))
    assert base2.is_verified_hermitian is False

def test_qsc_r2_change_op_basis_matrix_raises_s5_12():
    """matrix/sparse_matrix/diagonalizing_gates/eigvals raise documented errors."""
    base = _make_cob()
    with pytest.raises(MatrixUndefinedError):
        base.matrix()
    with pytest.raises(SparseMatrixUndefinedError):
        base.sparse_matrix()
    with pytest.raises(DiagGatesUndefinedError):
        base.diagonalizing_gates()
    with pytest.raises(EigvalsUndefinedError):
        base.eigvals()

def test_qsc_r2_change_op_basis_pauli_rep_none_s5_13():
    """_build_pauli_rep returns None for non-Pauli compute op."""
    base = _make_cob()
    assert base._build_pauli_rep() is None

def test_qsc_r2_change_op_basis_flatten_s5_14():
    """_flatten returns reversed operands."""
    base = _make_cob()
    flat_ops, _ = base._flatten()
    assert len(flat_ops) == 3
    assert isinstance(flat_ops[0], qml.RX)
    assert isinstance(flat_ops[1], qml.PauliZ)
    assert isinstance(flat_ops[2], qml.ops.op_math.Adjoint)

def test_qsc_r2_change_op_basis_sort_no_reorder_s5_15():
    """_sort does not reorder operands."""
    ops = [qml.RX(0.37, wires=0), qml.PauliZ(0), qml.Hadamard(0)]
    sorted_ops = ChangeOpBasis._sort(ops)
    assert sorted_ops == ops

def test_qsc_r2_change_op_basis_default_uncompute_s5_16():
    """When uncompute_op is None, it defaults to adjoint(compute_op)."""
    base = change_op_basis(qml.RX(0.37, wires=0), qml.PauliZ(0))
    assert isinstance(base.operands[0], qml.ops.op_math.Adjoint)
    assert isinstance(base.operands[0].base, qml.RX)
    assert base.operands[0].base.data[0] == pytest.approx(0.37)

def test_qsc_r2_change_op_basis_explicit_uncompute_s5_17():
    """Explicit uncompute_op is used as-is."""
    base = change_op_basis(qml.RX(0.37, wires=0), qml.PauliZ(0), qml.RX(-0.37, wires=0))
    assert isinstance(base.operands[0], qml.RX)
    assert base.operands[0].data[0] == pytest.approx(-0.37)

def test_qsc_r2_change_op_basis_decomposition_queues_s5_18():
    """decomposition() queues ops in reversed order when recording."""
    base = _make_cob()
    with qml.queuing.AnnotatedQueue() as q:
        decomp = base.decomposition()
    queued_ops = q.queue
    assert len(queued_ops) == 3
    assert isinstance(queued_ops[0], qml.RX)
    assert isinstance(queued_ops[1], qml.PauliZ)
    assert isinstance(queued_ops[2], qml.ops.op_math.Adjoint)
    assert len(decomp) == 3
    assert isinstance(decomp[0], qml.RX)

def test_qsc_r2_change_op_basis_has_decomposition_s5_19():
    """has_decomposition is True."""
    base = _make_cob()
    assert base.has_decomposition is True

def test_qsc_r2_change_op_basis_has_adjoint_s5_20():
    """has_adjoint is True."""
    base = _make_cob()
    assert base.has_adjoint is True

def test_qsc_r2_change_op_basis_grad_method_none_s5_21():
    """grad_method is None."""
    base = _make_cob()
    assert base.grad_method is None

def test_qsc_r2_change_op_basis_has_matrix_false_s5_22():
    """has_matrix and has_sparse_matrix are False."""
    base = _make_cob()
    assert base.has_matrix is False
    assert base.has_sparse_matrix is False

def test_qsc_r2_change_op_basis_op_symbol_s5_23():
    """_op_symbol is '@'."""
    assert ChangeOpBasis._op_symbol == '@'

def test_qsc_r2_change_op_basis_resource_params_s5_24():
    """resource_params returns correct resource reps."""
    base = _make_cob()
    params = base.resource_params
    assert set(params.keys()) == {'compute_op', 'target_op', 'uncompute_op'}
    assert params['compute_op'].op_type is qml.RX
    assert params['target_op'].op_type is qml.PauliZ
    assert params['uncompute_op'].op_type is qml.ops.op_math.Adjoint

def test_qsc_r2_change_op_basis_math_op_s5_25():
    """_math_op is math.prod."""
    assert ChangeOpBasis._math_op is qml.math.prod

def test_qsc_r2_change_op_basis_2q_matrix_identity_s5_26():
    """2-qubit ChangeOpBasis matrix identity via decomposition."""
    base = _make_cob_2q()
    M = np.eye(4, dtype=complex)
    for op in base.decomposition():
        M = qml.matrix(op, wire_order=[0, 1]) @ M
    U = qml.matrix(qml.RY(0.73, wires=0), wire_order=[0, 1])
    CNOT = qml.matrix(qml.CNOT(wires=[0, 1]), wire_order=[0, 1])
    expected = U.conj().T @ CNOT @ U
    np.testing.assert_allclose(M, expected, rtol=1e-06, atol=1e-07)
    swap = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)
    assert not np.allclose(CNOT, swap @ CNOT @ swap, atol=1e-06)

def test_qsc_r2_change_op_basis_complex_phase_matrix_s5_27():
    """Complex-phase compute op yields complex matrix entries."""
    base = change_op_basis(qml.PhaseShift(0.37, wires=0), qml.PauliX(0))
    M = np.eye(2, dtype=complex)
    for op in base.decomposition():
        M = qml.matrix(op) @ M
    U = qml.matrix(qml.PhaseShift(0.37, wires=0))
    X = qml.matrix(qml.PauliX(0))
    expected = U.conj().T @ X @ U
    np.testing.assert_allclose(M, expected, rtol=1e-06, atol=1e-07)
    assert np.abs(np.imag(expected[0, 1])) > 0.001

def test_qsc_r2_change_op_basis_decomp_queues_all_operands_s5_28():
    """_change_op_basis_decomp queues all operands in reversed order."""
    base = _make_cob()
    with qml.queuing.AnnotatedQueue() as q:
        _change_op_basis_decomp(operands=base.operands)
    queued_ops = q.queue
    assert len(queued_ops) == 3
    assert isinstance(queued_ops[0], qml.RX)
    assert isinstance(queued_ops[1], qml.PauliZ)
    assert isinstance(queued_ops[2], qml.ops.op_math.Adjoint)

def test_qsc_r2_change_op_basis_adjoint_2q_matrix_s5_29():
    """2-qubit adjoint matrix identity."""
    base = _make_cob_2q()
    adj = base.adjoint()
    M_base = np.eye(4, dtype=complex)
    for op in base.decomposition():
        M_base = qml.matrix(op, wire_order=[0, 1]) @ M_base
    M_adj = np.eye(4, dtype=complex)
    for op in adj.decomposition():
        M_adj = qml.matrix(op, wire_order=[0, 1]) @ M_adj
    np.testing.assert_allclose(M_adj, M_base.conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_r2_change_op_basis_adjoint_hermitian_target_s5_30():
    """Adjoint of COB with Hermitian target is itself (up to compute op)."""
    base = change_op_basis(qml.Hadamard(0), qml.PauliZ(0))
    adj = base.adjoint()
    M_base = np.eye(2, dtype=complex)
    for op in base.decomposition():
        M_base = qml.matrix(op) @ M_base
    M_adj = np.eye(2, dtype=complex)
    for op in adj.decomposition():
        M_adj = qml.matrix(op) @ M_adj
    np.testing.assert_allclose(M_adj, M_base.conj().T, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(M_adj, M_base, rtol=1e-06, atol=1e-07)

def test_qsc_r2_change_op_basis_decomp_empty_operands_s5_31():
    """_change_op_basis_decomp with empty operands queues nothing."""
    with qml.queuing.AnnotatedQueue() as q:
        _change_op_basis_decomp(operands=[])
    assert len(q.queue) == 0

def test_qsc_r2_change_op_basis_adjoint_decomp_complex_2q_s5_32():
    """Adjoint decomposition with complex 2-qubit compute op."""
    base = change_op_basis(qml.CRX(0.37, wires=[0, 1]), qml.PauliZ(0))
    adj = base.adjoint()
    decomp = adj.decomposition()
    assert len(decomp) == 3
    U = qml.matrix(qml.CRX(0.37, wires=[0, 1]), wire_order=[0, 1])
    Z = qml.matrix(qml.PauliZ(0), wire_order=[0, 1])
    expected = U.conj().T @ Z @ U
    M = np.eye(4, dtype=complex)
    for op in decomp:
        M = qml.matrix(op, wire_order=[0, 1]) @ M
    np.testing.assert_allclose(M, expected, rtol=1e-06, atol=1e-07)

# === Segment 6 ===
import numpy as np
import pytest
import pennylane as qml
from pennylane.ops.op_math.change_op_basis import ChangeOpBasis, change_op_basis, _change_op_basis_resources, _adjoint_change_op_basis_resources, _controlled_change_op_basis_resources, _adjoint_change_op_basis_decomp, _controlled_change_op_basis_decomposition, _change_op_basis_decomp
from pennylane.operation import MatrixUndefinedError, SparseMatrixUndefinedError, DiagGatesUndefinedError, EigvalsUndefinedError
from pennylane.decomposition import resource_rep

def _make_cob_s6():
    """Build a non-trivial ChangeOpBasis with complex-phase compute op."""
    return change_op_basis(qml.RX(0.37, wires=0), qml.PauliZ(0))

def _make_cob_2q_s6():
    """2-qubit asymmetric ChangeOpBasis."""
    return change_op_basis(qml.RY(0.73, wires=0), qml.CNOT(wires=[0, 1]))

def test_qsc_r2_change_op_basis_pauli_rep_valid_s6_1():
    """_build_pauli_rep returns correct PauliSentence for Pauli ops.

    For H Z H the pauli_rep is None (H is not a Pauli), so we instead
    verify the algebraic identity H Z H = X via the decomposition matrix,
    and separately verify a Pauli-only ChangeOpBasis yields a valid rep.
    """
    base = change_op_basis(qml.Hadamard(0), qml.PauliZ(0))
    rep = base._build_pauli_rep()
    assert rep is None
    M = np.eye(2, dtype=complex)
    for op in base.decomposition():
        M = qml.matrix(op) @ M
    X = qml.matrix(qml.PauliX(0))
    np.testing.assert_allclose(M, X, rtol=1e-06, atol=1e-07)
    pauli_base = change_op_basis(qml.PauliX(0), qml.PauliZ(0))
    pauli_rep = pauli_base._build_pauli_rep()
    assert pauli_rep is not None
    expected = qml.pauli.PauliSentence({qml.pauli.PauliWord({0: 'Z'}): -1.0})
    assert pauli_rep == expected
