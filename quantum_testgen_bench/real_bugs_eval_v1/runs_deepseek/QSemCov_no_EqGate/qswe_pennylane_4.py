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

def _generic_complex_unitary(d, seed):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def test_qsc_r1_aic_collapsed_l111_adjoint_complex_phase_s3_1():
    """L111 with a phase-rich non-self-inverse compute_op: PhaseShift(0.73)."""
    compute = qml.PhaseShift(0.73, wires=0)
    target = qml.PauliX(0)
    op = ChangeOpBasis(compute, target)
    uncompute = op.operands[0]
    M = qml.matrix(uncompute, wire_order=[0])
    expected = qml.matrix(qml.PhaseShift(-0.73, wires=0), wire_order=[0])
    np.testing.assert_allclose(M, expected, rtol=1e-07, atol=1e-08)
    assert abs(np.imag(M[1, 1])) > 0.001

def test_qsc_r1_aic_collapsed_l111_adjoint_roundtrip_s3_2():
    """Adjoint of adjoint returns original compute_op matrix."""
    compute = qml.Rot(0.37, 0.73, 1.11, wires=0)
    op = ChangeOpBasis(compute, qml.PauliZ(0))
    uncompute = op.operands[0]
    M_adj = qml.matrix(uncompute, wire_order=[0])
    M_orig = qml.matrix(compute, wire_order=[0])
    np.testing.assert_allclose(M_adj, M_orig.conj().T, rtol=1e-07, atol=1e-08)

def test_qsc_r1_aic_unreached_l230_adjoint_decomp_roundtrip_s3_3():
    """Adjoint(ChangeOpBasis) decomposition matrices multiply to identity."""
    compute = qml.Rot(0.37, 0.73, 1.11, wires=0)
    target = qml.RY(0.5, wires=0)
    op = ChangeOpBasis(compute, target)
    adj_op = qml.adjoint(op)
    decomp = adj_op.decomposition()
    M_prod = np.eye(2, dtype=complex)
    for g in decomp:
        M_prod = qml.matrix(g, wire_order=[0]) @ M_prod
    M_compute = qml.matrix(compute, wire_order=[0])
    M_target = qml.matrix(target, wire_order=[0])
    M_op = M_compute.conj().T @ M_target @ M_compute
    np.testing.assert_allclose(M_prod, M_op.conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_r1_shallow_matrix_raises_s3_4():
    op = ChangeOpBasis(qml.Hadamard(0), qml.PauliZ(0))
    with pytest.raises(MatrixUndefinedError):
        op.matrix()

def test_qsc_r1_shallow_sparse_matrix_raises_s3_5():
    op = ChangeOpBasis(qml.Hadamard(0), qml.PauliZ(0))
    with pytest.raises(SparseMatrixUndefinedError):
        op.sparse_matrix()

def test_qsc_r1_shallow_diagonalizing_gates_raises_s3_6():
    op = ChangeOpBasis(qml.Hadamard(0), qml.PauliZ(0))
    with pytest.raises(DiagGatesUndefinedError):
        op.diagonalizing_gates()

def test_qsc_r1_shallow_eigvals_raises_s3_7():
    op = ChangeOpBasis(qml.Hadamard(0), qml.PauliZ(0))
    with pytest.raises(EigvalsUndefinedError):
        op.eigvals()

def test_qsc_r1_change_op_basis_factory_default_uncompute_s3_8():
    """change_op_basis with uncompute=None sets uncompute = adjoint(compute)."""
    compute = qml.RX(0.37, wires=0)
    target = qml.PauliZ(0)
    op = change_op_basis(compute, target)
    assert isinstance(op, ChangeOpBasis)
    assert op.operands[1] is target
    assert op.operands[2] is compute
    uncompute = op.operands[0]
    M_u = qml.matrix(uncompute, wire_order=[0])
    M_c = qml.matrix(compute, wire_order=[0])
    np.testing.assert_allclose(M_u, M_c.conj().T, rtol=1e-07, atol=1e-08)

def test_qsc_r1_change_op_basis_factory_explicit_uncompute_s3_9():
    """Explicit uncompute is stored as-is."""
    compute = qml.RX(0.37, wires=0)
    target = qml.PauliZ(0)
    uncompute = qml.RY(0.73, wires=0)
    op = change_op_basis(compute, target, uncompute)
    assert op.operands[0] is uncompute
    assert op.operands[1] is target
    assert op.operands[2] is compute

def test_qsc_r1_change_op_basis_decomposition_order_s3_10():
    """decomposition returns [compute, target, uncompute] (reversed operands)."""
    compute = qml.RX(0.37, wires=0)
    target = qml.PauliZ(0)
    uncompute = qml.RY(0.73, wires=0)
    op = change_op_basis(compute, target, uncompute)
    decomp = op.decomposition()
    assert len(decomp) == 3
    assert decomp[0] is compute
    assert decomp[1] is target
    assert decomp[2] is uncompute

def test_qsc_r1_change_op_basis_decomposition_matrix_product_s3_11():
    """Product of decomposition matrices equals compute^dag @ target @ compute."""
    compute = qml.Rot(0.37, 0.73, 1.11, wires=0)
    target = qml.RY(0.5, wires=0)
    op = change_op_basis(compute, target)
    decomp = op.decomposition()
    M_prod = np.eye(2, dtype=complex)
    for g in decomp:
        M_prod = qml.matrix(g, wire_order=[0]) @ M_prod
    M_c = qml.matrix(compute, wire_order=[0])
    M_t = qml.matrix(target, wire_order=[0])
    expected = M_c.conj().T @ M_t @ M_c
    np.testing.assert_allclose(M_prod, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_change_op_basis_adjoint_matrix_s3_12():
    """adjoint(op) matrix equals op matrix dagger."""
    compute = qml.RX(0.37, wires=0)
    target = qml.RY(0.73, wires=0)
    op = change_op_basis(compute, target)
    adj = op.adjoint()
    M_op = qml.matrix(compute, wire_order=[0]).conj().T @ qml.matrix(target, wire_order=[0]) @ qml.matrix(compute, wire_order=[0])
    M_adj = qml.matrix(adj.decomposition()[0], wire_order=[0])
    M_adj_prod = np.eye(2, dtype=complex)
    for g in adj.decomposition():
        M_adj_prod = qml.matrix(g, wire_order=[0]) @ M_adj_prod
    np.testing.assert_allclose(M_adj_prod, M_op.conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_r1_change_op_basis_is_verified_hermitian_s3_13():
    """is_verified_hermitian mirrors target's flag."""
    op = change_op_basis(qml.Hadamard(0), qml.PauliZ(0))
    assert op.is_verified_hermitian == qml.PauliZ(0).is_verified_hermitian

def test_qsc_r1_change_op_basis_has_decomposition_and_adjoint_s3_14():
    op = change_op_basis(qml.Hadamard(0), qml.PauliZ(0))
    assert op.has_decomposition is True
    assert op.has_adjoint is True

def test_qsc_r1_change_op_basis_pauli_rep_none_s3_15():
    """_build_pauli_rep returns None when any operand lacks pauli_rep."""
    op = change_op_basis(qml.RX(0.37, wires=0), qml.PauliZ(0))
    assert op._build_pauli_rep() is None

def test_qsc_r1_change_op_basis_resource_params_s3_16():
    """resource_params returns dict with compute/target/uncompute reps."""
    compute = qml.RX(0.37, wires=0)
    target = qml.PauliZ(0)
    op = change_op_basis(compute, target)
    rp = op.resource_params
    assert set(rp.keys()) == {'compute_op', 'target_op', 'uncompute_op'}
    assert rp['compute_op'].op_type is qml.RX
    assert rp['target_op'].op_type is qml.PauliZ

def test_qsc_r1_change_op_basis_sort_preserves_order_s3_17():
    """_sort must not reorder operands."""
    ops = [qml.RX(0.37, wires=0), qml.PauliZ(0), qml.RY(0.73, wires=0)]
    sorted_ops = ChangeOpBasis._sort(ops)
    assert sorted_ops == ops

def test_qsc_r1_complex_phase_compute_op_s3_18():
    """Use a complex-phase compute op (PhaseShift) and verify adjoint semantics."""
    compute = qml.PhaseShift(0.73, wires=0)
    target = qml.PauliX(0)
    op = change_op_basis(compute, target)
    decomp = op.decomposition()
    M_prod = np.eye(2, dtype=complex)
    for g in decomp:
        M_prod = qml.matrix(g, wire_order=[0]) @ M_prod
    M_c = qml.matrix(compute, wire_order=[0])
    M_t = qml.matrix(target, wire_order=[0])
    expected = M_c.conj().T @ M_t @ M_c
    np.testing.assert_allclose(M_prod, expected, rtol=1e-06, atol=1e-07)
    assert abs(np.imag(M_prod[0, 1])) > 0.001

def test_qsc_r1_non_commuting_pair_s3_19():
    """Non-commuting compute/target pair: X vs Y+0.5Z."""
    compute = qml.PauliX(0)
    target = qml.RY(0.73, wires=0)
    op = change_op_basis(compute, target)
    decomp = op.decomposition()
    M_prod = np.eye(2, dtype=complex)
    for g in decomp:
        M_prod = qml.matrix(g, wire_order=[0]) @ M_prod
    M_c = qml.matrix(compute, wire_order=[0])
    M_t = qml.matrix(target, wire_order=[0])
    expected = M_c.conj().T @ M_t @ M_c
    np.testing.assert_allclose(M_prod, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_two_qubit_asymmetric_s3_20():
    """Two-qubit asymmetric compute op: CNOT(0,1) with target on wire 1."""
    compute = qml.CNOT(wires=[0, 1])
    target = qml.PauliZ(1)
    op = change_op_basis(compute, target)
    decomp = op.decomposition()
    M_prod = np.eye(4, dtype=complex)
    for g in decomp:
        M_prod = qml.matrix(g, wire_order=[0, 1]) @ M_prod
    M_c = qml.matrix(compute, wire_order=[0, 1])
    M_t = qml.matrix(target, wire_order=[0, 1])
    expected = M_c.conj().T @ M_t @ M_c
    np.testing.assert_allclose(M_prod, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_adjoint_equivariance_s3_21():
    """adjoint(change_op_basis(c, t)) == change_op_basis(adjoint(c), adjoint(t))."""
    compute = qml.RX(0.37, wires=0)
    target = qml.RY(0.73, wires=0)
    op = change_op_basis(compute, target)
    adj = op.adjoint()
    M_adj = np.eye(2, dtype=complex)
    for g in adj.decomposition():
        M_adj = qml.matrix(g, wire_order=[0]) @ M_adj
    M_c = qml.matrix(compute, wire_order=[0])
    M_t = qml.matrix(target, wire_order=[0])
    M_op = M_c.conj().T @ M_t @ M_c
    np.testing.assert_allclose(M_adj, M_op.conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_r1_roundtrip_adjoint_adjoint_s3_22():
    """adjoint(adjoint(op)) matrix equals op matrix."""
    compute = qml.Rot(0.37, 0.73, 1.11, wires=0)
    target = qml.RY(0.5, wires=0)
    op = change_op_basis(compute, target)
    adj_adj = op.adjoint().adjoint()
    M_adj_adj = np.eye(2, dtype=complex)
    for g in adj_adj.decomposition():
        M_adj_adj = qml.matrix(g, wire_order=[0]) @ M_adj_adj
    M_c = qml.matrix(compute, wire_order=[0])
    M_t = qml.matrix(target, wire_order=[0])
    expected = M_c.conj().T @ M_t @ M_c
    np.testing.assert_allclose(M_adj_adj, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_grad_method_none_s3_23():
    """grad_method is None for ChangeOpBasis."""
    op = change_op_basis(qml.RX(0.37, wires=0), qml.PauliZ(0))
    assert op.grad_method is None

def test_qsc_r1_op_symbol_and_math_op_s3_24():
    """_op_symbol is '@' and _math_op is math.prod."""
    assert ChangeOpBasis._op_symbol == '@'
    assert ChangeOpBasis._math_op is qml.math.prod

def test_qsc_r1_has_matrix_false_s3_25():
    """has_matrix and has_sparse_matrix are False."""
    assert ChangeOpBasis.has_matrix is False
    assert ChangeOpBasis.has_sparse_matrix is False

def test_qsc_r1_resource_keys_s3_26():
    """resource_keys contains the three expected keys."""
    assert ChangeOpBasis.resource_keys == frozenset({'compute_op', 'target_op', 'uncompute_op'})

# === Segment 4 ===
import numpy as np
import pytest
import pennylane as qml
from pennylane.ops.op_math.change_op_basis import ChangeOpBasis, change_op_basis, _change_op_basis_resources, _adjoint_change_op_basis_resources, _controlled_change_op_basis_resources
from pennylane.operation import MatrixUndefinedError, SparseMatrixUndefinedError, DiagGatesUndefinedError, EigvalsUndefinedError

def test_qsc_r1_aic_unreached_l230_adjoint_decomp_complex_s4_1():
    """L230: adjoint(ChangeOpBasis) decomposition. The adjoint of a ChangeOpBasis
    is itself a ChangeOpBasis (H @ Z @ RX(-0.3) style), so decomposition may be a
    single ChangeOpBasis op. Verify the overall matrix equals the adjoint matrix."""
    compute = qml.RX(0.37, wires=0)
    target = qml.RY(0.73, wires=0)
    op = ChangeOpBasis(compute, target)
    adj_op = qml.adjoint(op)
    M_orig = qml.matrix(op, wire_order=[0])
    M_adj = qml.matrix(adj_op, wire_order=[0])
    np.testing.assert_allclose(M_adj, M_orig.conj().T, rtol=1e-07, atol=1e-08)
    decomp = adj_op.decomposition()
    assert len(decomp) >= 1
    M_decomp = qml.matrix(qml.prod(*decomp), wire_order=[0]) if len(decomp) > 1 else qml.matrix(decomp[0], wire_order=[0])
    np.testing.assert_allclose(M_decomp, M_adj, rtol=1e-07, atol=1e-08)
    assert not np.allclose(M_adj, np.eye(2), atol=1e-06)

def test_qsc_r1_aic_unreached_l230_adjoint_decomp_phase_s4_2():
    """L230 with complex-phase target: PhaseShift(0.73). Verify adjoint matrix
    equals conjugate transpose of original, and decomposition reproduces it."""
    compute = qml.Hadamard(0)
    target = qml.PhaseShift(0.73, wires=0)
    op = ChangeOpBasis(compute, target)
    adj_op = qml.adjoint(op)
    M_orig = qml.matrix(op, wire_order=[0])
    M_adj = qml.matrix(adj_op, wire_order=[0])
    np.testing.assert_allclose(M_adj, M_orig.conj().T, rtol=1e-07, atol=1e-08)
    decomp = adj_op.decomposition()
    assert len(decomp) >= 1
    M_decomp = qml.matrix(qml.prod(*decomp), wire_order=[0]) if len(decomp) > 1 else qml.matrix(decomp[0], wire_order=[0])
    np.testing.assert_allclose(M_decomp, M_adj, rtol=1e-07, atol=1e-08)
    assert np.max(np.abs(np.imag(M_adj))) > 0.001

def test_qsc_r1_tds_change_op_basis_resources_keys_s4_3():
    """_change_op_basis_resources must count each of the three ops exactly once."""
    from pennylane.decomposition import resource_rep
    c = resource_rep(qml.Hadamard)
    t = resource_rep(qml.PauliZ)
    u = resource_rep(qml.RX)
    res = _change_op_basis_resources(c, t, u)
    assert res[c] == 1
    assert res[t] == 1
    assert res[u] == 1
    assert sum(res.values()) == 3

def test_qsc_r1_tds_adjoint_change_op_basis_resources_keys_s4_4():
    """_adjoint_change_op_basis_resources must include compute, uncompute, and adjoint(target)."""
    from pennylane.decomposition import resource_rep
    from pennylane.decomposition.resources import adjoint_resource_rep
    c = resource_rep(qml.Hadamard)
    t = resource_rep(qml.PauliZ)
    u = resource_rep(qml.RX)
    base_params = {'compute_op': c, 'target_op': t, 'uncompute_op': u}
    res = _adjoint_change_op_basis_resources(base_params)
    assert res[c] == 1
    assert res[u] == 1
    adj_t = adjoint_resource_rep(t.op_type, t.params)
    assert res[adj_t] == 1
    assert sum(res.values()) == 3

def test_qsc_r1_tds_controlled_change_op_basis_resources_keys_s4_5():
    """_controlled_change_op_basis_resources must include compute, controlled(target), uncompute."""
    from pennylane.decomposition import resource_rep, controlled_resource_rep
    c = resource_rep(qml.Hadamard)
    t = resource_rep(qml.PauliZ)
    u = resource_rep(qml.RX)
    base_params = {'compute_op': c, 'target_op': t, 'uncompute_op': u}
    res = _controlled_change_op_basis_resources(num_control_wires=1, num_zero_control_values=0, num_work_wires=0, work_wire_type='borrowed', base_class=ChangeOpBasis, base_params=base_params)
    assert res[c] == 1
    assert res[u] == 1
    ctrl_t = controlled_resource_rep(t.op_type, t.params, num_control_wires=1, num_zero_control_values=0, num_work_wires=0, work_wire_type='borrowed')
    assert res[ctrl_t] == 1
    assert sum(res.values()) == 3

# === Segment 5 ===
import numpy as np
import pytest
import pennylane as qml
from pennylane.ops.op_math.change_op_basis import ChangeOpBasis, change_op_basis, _change_op_basis_resources, _adjoint_change_op_basis_resources, _controlled_change_op_basis_resources, _adjoint_change_op_basis_decomp, _controlled_change_op_basis_decomposition, _change_op_basis_decomp
from pennylane.operation import MatrixUndefinedError, SparseMatrixUndefinedError, DiagGatesUndefinedError, EigvalsUndefinedError
from pennylane.decomposition import resource_rep

def _generic_unitary(d, seed):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _dense_matrix(op, wire_order=None):
    """Compute the dense matrix of an operator via its decomposition."""
    return qml.matrix(op, wire_order=wire_order)

def test_qsc_r2_adjoint_decomp_complex_phase_operands_s5_1():
    """Exercise L230 with non-degenerate complex-phase operands (I3)."""
    U = _generic_unitary(2, seed=42)
    compute = qml.QubitUnitary(U, wires=0)
    target = qml.QubitUnitary(U.conj().T, wires=0)
    base = ChangeOpBasis(compute, target)
    _adjoint_change_op_basis_decomp(base=base)
    adj = base.adjoint()
    expected = U
    got = qml.matrix(adj, wire_order=[0])
    np.testing.assert_allclose(got, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_adjoint_decomp_three_distinct_operands_s5_2():
    """Exercise L229-231 with three distinct non-commuting operands (I5)."""
    A = qml.RX(0.37, wires=0)
    B = qml.RY(0.73, wires=0)
    C = qml.RZ(0.11, wires=0)
    base = ChangeOpBasis(A, B, C)
    _adjoint_change_op_basis_decomp(base=base)
    adj = base.adjoint()
    expected = qml.matrix(qml.RX(-0.37, 0)) @ qml.matrix(qml.RY(-0.73, 0)) @ qml.matrix(qml.RZ(-0.11, 0))
    got = qml.matrix(adj, wire_order=[0])
    np.testing.assert_allclose(got, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_controlled_decomp_reaches_all_lines_s5_3():
    """Directly invoke _controlled_change_op_basis_decomposition to exercise
    L273, L274 (ctrl of operands[1]), and L281."""
    compute = qml.RX(0.37, wires=0)
    target = qml.RY(0.73, wires=0)
    base = ChangeOpBasis(compute, target)
    _controlled_change_op_basis_decomposition(control_wires=[1], control_values=[1], work_wires=None, work_wire_type='borrowed', base=base)
    cbase = qml.ctrl(base, control=1)
    got = qml.matrix(cbase, wire_order=[1, 0])
    base_mat = qml.matrix(base, wire_order=[0])
    expected = np.eye(4, dtype=complex)
    expected[2:, 2:] = base_mat
    np.testing.assert_allclose(got, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_controlled_decomp_complex_phase_s5_4():
    """Exercise controlled decomposition with complex-phase operands (I3)."""
    U = _generic_unitary(2, seed=7)
    compute = qml.QubitUnitary(U, wires=0)
    target = qml.QubitUnitary(U.conj().T, wires=0)
    base = ChangeOpBasis(compute, target)
    _controlled_change_op_basis_decomposition(control_wires=[1], control_values=[1], work_wires=None, work_wire_type='borrowed', base=base)
    cbase = qml.ctrl(base, control=1)
    got = qml.matrix(cbase, wire_order=[1, 0])
    base_mat = qml.matrix(base, wire_order=[0])
    expected = np.eye(4, dtype=complex)
    expected[2:, 2:] = base_mat
    np.testing.assert_allclose(got, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_controlled_decomp_zero_control_value_s5_5():
    """Exercise controlled decomposition with control_values=[0]."""
    compute = qml.RX(0.37, wires=0)
    target = qml.RY(0.73, wires=0)
    base = ChangeOpBasis(compute, target)
    _controlled_change_op_basis_decomposition(control_wires=[1], control_values=[0], work_wires=None, work_wire_type='borrowed', base=base)
    cbase = qml.ctrl(base, control=1, control_values=[0])
    got = qml.matrix(cbase, wire_order=[1, 0])
    base_mat = qml.matrix(base, wire_order=[0])
    expected = np.eye(4, dtype=complex)
    expected[:2, :2] = base_mat
    np.testing.assert_allclose(got, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_change_op_basis_decomp_reaches_loop_s5_6():
    """Directly invoke _change_op_basis_decomp to exercise L287-288."""
    compute = qml.RX(0.37, wires=0)
    target = qml.RY(0.73, wires=0)
    base = ChangeOpBasis(compute, target)
    _change_op_basis_decomp(operands=base.operands)
    decomp = base.decomposition()
    assert len(decomp) == 3
    assert decomp[0] is base.operands[2]
    assert decomp[1] is base.operands[1]
    assert decomp[2] is base.operands[0]

def test_qsc_r2_change_op_basis_decomp_complex_phase_s5_7():
    """Exercise _change_op_basis_decomp with complex-phase operands (I3)."""
    U = _generic_unitary(2, seed=11)
    compute = qml.QubitUnitary(U, wires=0)
    target = qml.QubitUnitary(U.conj().T, wires=0)
    base = ChangeOpBasis(compute, target)
    _change_op_basis_decomp(operands=base.operands)
    decomp = base.decomposition()
    assert len(decomp) == 3
    prod = qml.matrix(decomp[0], wire_order=[0])
    for op in decomp[1:]:
        prod = prod @ qml.matrix(op, wire_order=[0])
    expected = qml.matrix(base, wire_order=[0])
    np.testing.assert_allclose(prod, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_change_op_basis_matrix_equals_product_s5_8():
    """O4: ChangeOpBasis matrix equals the product of its operands reversed."""
    A = qml.RX(0.37, wires=0)
    B = qml.RY(0.73, wires=0)
    C = qml.RZ(0.11, wires=0)
    base = ChangeOpBasis(A, B, C)
    got = qml.matrix(base, wire_order=[0])
    expected = qml.matrix(C, wire_order=[0]) @ qml.matrix(B, wire_order=[0]) @ qml.matrix(A, wire_order=[0])
    np.testing.assert_allclose(got, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_change_op_basis_adjoint_roundtrip_s5_9():
    """O3: adjoint(adjoint(base)) == base."""
    A = qml.RX(0.37, wires=0)
    B = qml.RY(0.73, wires=0)
    base = ChangeOpBasis(A, B)
    adj = base.adjoint()
    adj_adj = adj.adjoint()
    got = qml.matrix(adj_adj, wire_order=[0])
    expected = qml.matrix(base, wire_order=[0])
    np.testing.assert_allclose(got, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_change_op_basis_adjoint_equals_conjugate_transpose_s5_10():
    """O3: matrix(adjoint(base)) == matrix(base)†."""
    A = qml.RX(0.37, wires=0)
    B = qml.RY(0.73, wires=0)
    base = ChangeOpBasis(A, B)
    adj = base.adjoint()
    got = qml.matrix(adj, wire_order=[0])
    expected = qml.matrix(base, wire_order=[0]).conj().T
    np.testing.assert_allclose(got, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_change_op_basis_hermitian_flag_s5_11():
    """is_verified_hermitian reflects the target operand's hermiticity."""
    A = qml.RX(0.37, wires=0)
    H_target = qml.Hadamard(0)
    base_h = ChangeOpBasis(A, H_target)
    assert base_h.is_verified_hermitian is True
    non_herm = qml.RX(0.37, wires=0)
    base_nh = ChangeOpBasis(A, non_herm)
    assert base_nh.is_verified_hermitian is False

def test_qsc_r2_change_op_basis_matrix_undefined_s5_12():
    """Boundary contract: matrix() raises MatrixUndefinedError."""
    base = ChangeOpBasis(qml.RX(0.37, 0), qml.RY(0.73, 0))
    with pytest.raises(MatrixUndefinedError):
        base.matrix()

def test_qsc_r2_change_op_basis_sparse_matrix_undefined_s5_13():
    """Boundary contract: sparse_matrix() raises SparseMatrixUndefinedError."""
    base = ChangeOpBasis(qml.RX(0.37, 0), qml.RY(0.73, 0))
    with pytest.raises(SparseMatrixUndefinedError):
        base.sparse_matrix()

def test_qsc_r2_change_op_basis_diagonalizing_gates_undefined_s5_14():
    """Boundary contract: diagonalizing_gates() raises DiagGatesUndefinedError."""
    base = ChangeOpBasis(qml.RX(0.37, 0), qml.RY(0.73, 0))
    with pytest.raises(DiagGatesUndefinedError):
        base.diagonalizing_gates()

def test_qsc_r2_change_op_basis_eigvals_undefined_s5_15():
    """Boundary contract: eigvals() raises EigvalsUndefinedError."""
    base = ChangeOpBasis(qml.RX(0.37, 0), qml.RY(0.73, 0))
    with pytest.raises(EigvalsUndefinedError):
        base.eigvals()

def test_qsc_r2_change_op_basis_pauli_rep_none_s5_16():
    """_build_pauli_rep returns None when operands lack pauli_rep."""
    base = ChangeOpBasis(qml.RX(0.37, 0), qml.RY(0.73, 0))
    assert base._build_pauli_rep() is None

def test_qsc_r2_change_op_basis_flatten_roundtrip_s5_17():
    """_flatten returns reversed operands; verify structure."""
    A = qml.RX(0.37, wires=0)
    B = qml.RY(0.73, wires=0)
    base = ChangeOpBasis(A, B)
    flat_ops, flat_meta = base._flatten()
    assert flat_meta == tuple()
    assert len(flat_ops) == 3
    assert flat_ops[0] is base.operands[2]
    assert flat_ops[1] is base.operands[1]
    assert flat_ops[2] is base.operands[0]

def test_qsc_r2_change_op_basis_sort_preserves_order_s5_18():
    """_sort does not reorder operands."""
    A = qml.RX(0.37, wires=0)
    B = qml.RY(0.73, wires=0)
    ops = [A, B]
    sorted_ops = ChangeOpBasis._sort(ops)
    assert sorted_ops == ops

def test_qsc_r2_change_op_basis_resource_params_s5_19():
    """resource_params returns the expected compute/target/uncompute reps."""
    A = qml.RX(0.37, wires=0)
    B = qml.RY(0.73, wires=0)
    base = ChangeOpBasis(A, B)
    params = base.resource_params
    assert set(params.keys()) == {'compute_op', 'target_op', 'uncompute_op'}
    assert params['compute_op'].op_type is qml.RX
    assert params['target_op'].op_type is qml.RY
    assert params['uncompute_op'].op_type is qml.ops.op_math.Adjoint

def test_qsc_r2_change_op_basis_function_constructor_s5_20():
    """change_op_basis returns a ChangeOpBasis with correct operands."""
    A = qml.RX(0.37, wires=0)
    B = qml.RY(0.73, wires=0)
    op = change_op_basis(A, B)
    assert isinstance(op, ChangeOpBasis)
    assert op.operands[0] is not A
    assert op.operands[1] is B
    assert op.operands[2] is A

def test_qsc_r2_change_op_basis_function_explicit_uncompute_s5_21():
    """change_op_basis with explicit uncompute_op."""
    A = qml.RX(0.37, wires=0)
    B = qml.RY(0.73, wires=0)
    C = qml.RZ(0.11, wires=0)
    op = change_op_basis(A, B, C)
    assert op.operands[0] is C
    assert op.operands[1] is B
    assert op.operands[2] is A

def test_qsc_r2_change_op_basis_has_decomposition_s5_22():
    """has_decomposition is True."""
    base = ChangeOpBasis(qml.RX(0.37, 0), qml.RY(0.73, 0))
    assert base.has_decomposition is True

def test_qsc_r2_change_op_basis_has_adjoint_s5_23():
    """has_adjoint is True."""
    base = ChangeOpBasis(qml.RX(0.37, 0), qml.RY(0.73, 0))
    assert base.has_adjoint is True

def test_qsc_r2_change_op_basis_grad_method_none_s5_24():
    """grad_method is None."""
    base = ChangeOpBasis(qml.RX(0.37, 0), qml.RY(0.73, 0))
    assert base.grad_method is None

def test_qsc_r2_change_op_basis_has_matrix_false_s5_25():
    """has_matrix and has_sparse_matrix are False."""
    base = ChangeOpBasis(qml.RX(0.37, 0), qml.RY(0.73, 0))
    assert base.has_matrix is False
    assert base.has_sparse_matrix is False

def test_qsc_r2_change_op_basis_decomposition_queuing_s5_26():
    """decomposition applies ops to the queuing manager when recording."""
    A = qml.RX(0.37, wires=0)
    B = qml.RY(0.73, wires=0)
    base = ChangeOpBasis(A, B)
    with qml.queuing.AnnotatedQueue() as q:
        decomp = base.decomposition()
    assert len(decomp) == 3
    assert len(q.queue) == 3

def test_qsc_r2_change_op_basis_adjoint_decomp_queuing_s5_27():
    """_adjoint_change_op_basis_decomp with queuing active."""
    A = qml.RX(0.37, wires=0)
    B = qml.RY(0.73, wires=0)
    base = ChangeOpBasis(A, B)
    with qml.queuing.AnnotatedQueue() as q:
        _adjoint_change_op_basis_decomp(base=base)
    assert isinstance(q.queue, list)

def test_qsc_r2_change_op_basis_controlled_decomp_queuing_s5_28():
    """_controlled_change_op_basis_decomposition with queuing active."""
    A = qml.RX(0.37, wires=0)
    B = qml.RY(0.73, wires=0)
    base = ChangeOpBasis(A, B)
    with qml.queuing.AnnotatedQueue() as q:
        _controlled_change_op_basis_decomposition(control_wires=[1], control_values=[1], work_wires=None, work_wire_type='borrowed', base=base)
    assert isinstance(q.queue, list)

def test_qsc_r2_change_op_basis_change_decomp_queuing_s5_29():
    """_change_op_basis_decomp with queuing active."""
    A = qml.RX(0.37, wires=0)
    B = qml.RY(0.73, wires=0)
    base = ChangeOpBasis(A, B)
    with qml.queuing.AnnotatedQueue() as q:
        _change_op_basis_decomp(operands=base.operands)
    assert isinstance(q.queue, list)

def test_qsc_r2_change_op_basis_adjoint_decomp_three_operands_s5_30():
    """_adjoint_change_op_basis_decomp with three distinct operands."""
    A = qml.RX(0.37, wires=0)
    B = qml.RY(0.73, wires=0)
    C = qml.RZ(0.11, wires=0)
    base = ChangeOpBasis(A, B, C)
    _adjoint_change_op_basis_decomp(base=base)
    adj = base.adjoint()
    got = qml.matrix(adj, wire_order=[0])
    expected = qml.matrix(qml.RX(-0.37, 0)) @ qml.matrix(qml.RY(-0.73, 0)) @ qml.matrix(qml.RZ(-0.11, 0))
    np.testing.assert_allclose(got, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_change_op_basis_controlled_decomp_three_operands_s5_31():
    """_controlled_change_op_basis_decomposition with three distinct operands."""
    A = qml.RX(0.37, wires=0)
    B = qml.RY(0.73, wires=0)
    C = qml.RZ(0.11, wires=0)
    base = ChangeOpBasis(A, B, C)
    _controlled_change_op_basis_decomposition(control_wires=[1], control_values=[1], work_wires=None, work_wire_type='borrowed', base=base)
    cbase = qml.ctrl(base, control=1)
    got = qml.matrix(cbase, wire_order=[1, 0])
    base_mat = qml.matrix(base, wire_order=[0])
    expected = np.eye(4, dtype=complex)
    expected[2:, 2:] = base_mat
    np.testing.assert_allclose(got, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_change_op_basis_adjoint_decomp_complex_phase_three_s5_32():
    """_adjoint_change_op_basis_decomp with three complex-phase operands (I3)."""
    U1 = _generic_unitary(2, seed=21)
    U2 = _generic_unitary(2, seed=22)
    U3 = _generic_unitary(2, seed=23)
    A = qml.QubitUnitary(U1, wires=0)
    B = qml.QubitUnitary(U2, wires=0)
    C = qml.QubitUnitary(U3, wires=0)
    base = ChangeOpBasis(A, B, C)
    _adjoint_change_op_basis_decomp(base=base)
    adj = base.adjoint()
    got = qml.matrix(adj, wire_order=[0])
    expected = U1.conj().T @ U2.conj().T @ U3.conj().T
    np.testing.assert_allclose(got, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_change_op_basis_controlled_decomp_complex_phase_three_s5_33():
    """_controlled_change_op_basis_decomposition with three complex-phase operands (I3)."""
    U1 = _generic_unitary(2, seed=31)
    U2 = _generic_unitary(2, seed=32)
    U3 = _generic_unitary(2, seed=33)
    A = qml.QubitUnitary(U1, wires=0)
    B = qml.QubitUnitary(U2, wires=0)
    C = qml.QubitUnitary(U3, wires=0)
    base = ChangeOpBasis(A, B, C)
    _controlled_change_op_basis_decomposition(control_wires=[1], control_values=[1], work_wires=None, work_wire_type='borrowed', base=base)
    cbase = qml.ctrl(base, control=1)
    got = qml.matrix(cbase, wire_order=[1, 0])
    base_mat = qml.matrix(base, wire_order=[0])
    expected = np.eye(4, dtype=complex)
    expected[2:, 2:] = base_mat
    np.testing.assert_allclose(got, expected, rtol=1e-06, atol=1e-07)
