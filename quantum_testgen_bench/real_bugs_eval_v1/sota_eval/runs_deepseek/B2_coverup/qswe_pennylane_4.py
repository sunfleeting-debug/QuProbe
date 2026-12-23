# === Segment 0 ===
import pytest
import pennylane as qml
from pennylane.ops.op_math.change_op_basis import ChangeOpBasis, change_op_basis

def test_change_op_basis_default_uncompute_op_s0_1():
    """Test that uncompute_op defaults to adjoint(compute_op) when None is passed."""
    compute_op = qml.Hadamard(0)
    target_op = qml.PauliZ(0)
    op = ChangeOpBasis(compute_op, target_op)
    assert op.operands[0] == qml.adjoint(compute_op)
    assert op.operands[1] == target_op
    assert op.operands[2] == compute_op
    assert len(op.operands) == 3

def test_change_op_basis_explicit_uncompute_op_s0_2():
    """Test that an explicit uncompute_op is used as-is."""
    compute_op = qml.Hadamard(0)
    target_op = qml.PauliZ(0)
    uncompute_op = qml.Hadamard(0)
    op = ChangeOpBasis(compute_op, target_op, uncompute_op)
    assert op.operands[0] == uncompute_op
    assert op.operands[1] == target_op
    assert op.operands[2] == compute_op

def test_change_op_basis_function_default_uncompute_s0_3():
    """Test the change_op_basis function with default uncompute_op (None)."""
    compute_op = qml.RX(0.5, wires=0)
    target_op = qml.PauliZ(0)
    op = change_op_basis(compute_op, target_op)
    assert isinstance(op, ChangeOpBasis)
    assert op.operands[0] == qml.adjoint(compute_op)
    assert op.operands[1] == target_op
    assert op.operands[2] == compute_op

def test_change_op_basis_function_explicit_uncompute_s0_4():
    """Test the change_op_basis function with an explicit uncompute_op."""
    compute_op = qml.RX(0.5, wires=0)
    target_op = qml.PauliZ(0)
    uncompute_op = qml.RX(-0.5, wires=0)
    op = change_op_basis(compute_op, target_op, uncompute_op)
    assert isinstance(op, ChangeOpBasis)
    assert op.operands[0] == uncompute_op
    assert op.operands[1] == target_op
    assert op.operands[2] == compute_op

def test_change_op_basis_default_uncompute_is_adjoint_s0_5():
    """Verify the default uncompute_op is indeed the adjoint of compute_op."""
    compute_op = qml.RY(1.2, wires=0)
    target_op = qml.PauliX(0)
    op = ChangeOpBasis(compute_op, target_op)
    uncompute = op.operands[0]
    assert isinstance(uncompute, qml.ops.op_math.Adjoint)
    assert uncompute.base == compute_op

# === Segment 1 ===
import pytest
import pennylane as qml
from pennylane.ops.op_math.change_op_basis import ChangeOpBasis, change_op_basis
from pennylane.decomposition import resource_rep

def test_change_op_basis_resource_params_s1_1():
    """Test that resource_params returns the correct resource representations."""
    compute_op = qml.Hadamard(0)
    target_op = qml.RX(0.5, 1)
    uncompute_op = qml.adjoint(compute_op)
    op = ChangeOpBasis(compute_op, target_op, uncompute_op)
    params = op.resource_params
    assert isinstance(params, dict)
    assert set(params.keys()) == {'compute_op', 'target_op', 'uncompute_op'}
    assert params['compute_op'] == resource_rep(type(compute_op), **compute_op.resource_params)
    assert params['target_op'] == resource_rep(type(target_op), **target_op.resource_params)
    assert params['uncompute_op'] == resource_rep(type(uncompute_op), **uncompute_op.resource_params)

def test_change_op_basis_resource_params_default_uncompute_s1_2():
    """Test resource_params when uncompute_op is defaulted to adjoint(compute_op)."""
    compute_op = qml.Hadamard(0)
    target_op = qml.RX(0.5, 1)
    op = change_op_basis(compute_op, target_op)
    params = op.resource_params
    assert set(params.keys()) == {'compute_op', 'target_op', 'uncompute_op'}
    assert params['compute_op'] == resource_rep(type(compute_op), **compute_op.resource_params)
    assert params['target_op'] == resource_rep(type(target_op), **target_op.resource_params)
    assert params['uncompute_op'] == resource_rep(type(op[0]), **op[0].resource_params)

def test_change_op_basis_resource_params_with_parametric_ops_s1_3():
    """Test resource_params with parametric operators that have resource params."""
    compute_op = qml.RZ(0.3, 0)
    target_op = qml.CNOT([0, 1])
    uncompute_op = qml.adjoint(compute_op)
    op = ChangeOpBasis(compute_op, target_op, uncompute_op)
    params = op.resource_params
    assert params['compute_op'] == resource_rep(type(compute_op), **compute_op.resource_params)
    assert params['target_op'] == resource_rep(type(target_op), **target_op.resource_params)
    assert params['uncompute_op'] == resource_rep(type(uncompute_op), **uncompute_op.resource_params)

# === Segment 2 ===
import pytest
import pennylane as qml
from pennylane import queuing
from pennylane.ops.op_math.change_op_basis import ChangeOpBasis

def test_decomposition_recording_queues_reversed_ops_s2_1():
    """Test that decomposition() queues the reversed operands when recording."""
    compute_op = qml.RX(0.5, wires=0)
    target_op = qml.RY(0.3, wires=1)
    uncompute_op = qml.RZ(0.2, wires=2)
    op = ChangeOpBasis(compute_op, target_op, uncompute_op)
    with qml.tape.QuantumTape() as tape:
        decomp = op.decomposition()
    assert decomp == [compute_op, target_op, uncompute_op]
    assert len(tape.operations) == 3
    assert tape.operations[0].name == 'RX'
    assert tape.operations[1].name == 'RY'
    assert tape.operations[2].name == 'RZ'

def test_decomposition_not_recording_returns_reversed_ops_s2_2():
    """Test that decomposition() returns reversed operands without queuing when not recording."""
    compute_op = qml.RX(0.5, wires=0)
    target_op = qml.RY(0.3, wires=1)
    uncompute_op = qml.RZ(0.2, wires=2)
    op = ChangeOpBasis(compute_op, target_op, uncompute_op)
    assert not queuing.QueuingManager.recording()
    decomp = op.decomposition()
    assert decomp == [compute_op, target_op, uncompute_op]
    assert not queuing.QueuingManager.recording()

def test_decomposition_recording_with_default_uncompute_s2_3():
    """Test decomposition() with default uncompute_op (adjoint of compute_op) while recording."""
    compute_op = qml.RX(0.5, wires=0)
    target_op = qml.RY(0.3, wires=1)
    op = ChangeOpBasis(compute_op, target_op)
    with qml.tape.QuantumTape() as tape:
        decomp = op.decomposition()
    assert len(decomp) == 3
    assert decomp[0] == compute_op
    assert decomp[1] == target_op
    assert decomp[2] == qml.adjoint(compute_op)
    assert len(tape.operations) == 3
    assert tape.operations[0].name == 'RX'
    assert tape.operations[1].name == 'RY'
    assert tape.operations[2].name == 'Adjoint(RX)'

def test_decomposition_recording_cleans_up_queue_s2_4():
    """Test that decomposition() does not leave state pollution in the queuing manager."""
    compute_op = qml.RX(0.5, wires=0)
    target_op = qml.RY(0.3, wires=1)
    uncompute_op = qml.RZ(0.2, wires=2)
    op = ChangeOpBasis(compute_op, target_op, uncompute_op)
    with qml.tape.QuantumTape() as tape:
        op.decomposition()
    assert len(tape.operations) == 3
    assert not queuing.QueuingManager.recording()

# === Segment 3 ===
import pytest
import pennylane as qml
from pennylane.operation import MatrixUndefinedError
from pennylane.ops.op_math.change_op_basis import ChangeOpBasis, change_op_basis

def test_change_op_basis_matrix_raises_matrix_undefined_error_s3_1():
    """Test that ChangeOpBasis.matrix raises MatrixUndefinedError (line 133)."""
    compute_op = qml.Hadamard(0)
    target_op = qml.PauliZ(0)
    op = ChangeOpBasis(compute_op, target_op)
    assert op.has_matrix is False
    with pytest.raises(MatrixUndefinedError):
        op.matrix()
    with pytest.raises(MatrixUndefinedError):
        op.matrix(wire_order=[0])

def test_change_op_basis_matrix_raises_via_factory_s3_2():
    """Test that matrix() raises MatrixUndefinedError when constructed via change_op_basis."""
    op = change_op_basis(qml.Hadamard(0), qml.PauliZ(0))
    assert isinstance(op, ChangeOpBasis)
    assert op.has_matrix is False
    with pytest.raises(MatrixUndefinedError):
        op.matrix()

def test_change_op_basis_matrix_raises_with_explicit_uncompute_s3_3():
    """Test matrix() raises MatrixUndefinedError when uncompute_op is explicitly provided."""
    compute_op = qml.Hadamard(0)
    target_op = qml.PauliZ(0)
    uncompute_op = qml.Hadamard(0)
    op = ChangeOpBasis(compute_op, target_op, uncompute_op)
    with pytest.raises(MatrixUndefinedError):
        op.matrix(wire_order=[0])

# === Segment 4 ===
import pytest
import pennylane as qml
from pennylane.operation import SparseMatrixUndefinedError
from pennylane.ops.op_math.change_op_basis import ChangeOpBasis, change_op_basis

def test_change_op_basis_sparse_matrix_raises_s4_1():
    """Test that ChangeOpBasis.sparse_matrix raises SparseMatrixUndefinedError."""
    compute_op = qml.Hadamard(0)
    target_op = qml.PauliZ(0)
    op = ChangeOpBasis(compute_op, target_op)
    with pytest.raises(SparseMatrixUndefinedError):
        op.sparse_matrix()
    with pytest.raises(SparseMatrixUndefinedError):
        op.sparse_matrix(wire_order=[0])
    with pytest.raises(SparseMatrixUndefinedError):
        op.sparse_matrix(wire_order=[0], format='csr')

def test_change_op_basis_sparse_matrix_raises_via_factory_s4_2():
    """Test that the factory function returns an op whose sparse_matrix raises."""
    op = change_op_basis(qml.Hadamard(0), qml.PauliZ(0))
    assert isinstance(op, ChangeOpBasis)
    assert op.has_sparse_matrix is False
    with pytest.raises(SparseMatrixUndefinedError):
        op.sparse_matrix()

# === Segment 5 ===
import pytest
import pennylane as qml
from pennylane.operation import DiagGatesUndefinedError
from pennylane.ops.op_math.change_op_basis import ChangeOpBasis

def test_change_op_basis_diagonalizing_gates_raises_s5_1():
    op = ChangeOpBasis(qml.Hadamard(0), qml.PauliZ(0))
    with pytest.raises(DiagGatesUndefinedError):
        op.diagonalizing_gates()

# === Segment 6 ===
import pytest
import pennylane as qml
from pennylane.operation import EigvalsUndefinedError
from pennylane.ops.op_math.change_op_basis import ChangeOpBasis, change_op_basis

def test_change_op_basis_eigvals_raises_s6_1():
    """Line 142: eigvals() must raise EigvalsUndefinedError."""
    op = change_op_basis(qml.Hadamard(0), qml.PauliZ(0))
    assert isinstance(op, ChangeOpBasis)
    with pytest.raises(EigvalsUndefinedError):
        op.eigvals()

def test_change_op_basis_eigvals_raises_with_explicit_uncompute_s6_2():
    """eigvals() raises regardless of whether uncompute_op is provided."""
    op = ChangeOpBasis(qml.Hadamard(0), qml.PauliZ(0), qml.Hadamard(0))
    with pytest.raises(EigvalsUndefinedError):
        op.eigvals()

def test_change_op_basis_eigvals_raises_multi_wire_s6_3():
    """eigvals() raises for multi-wire compute/target operators."""
    op = change_op_basis(qml.CNOT([0, 1]), qml.PauliZ(0))
    with pytest.raises(EigvalsUndefinedError):
        op.eigvals()

def test_change_op_basis_eigvals_raises_after_adjoint_s6_4():
    """eigvals() raises on the adjoint of a ChangeOpBasis as well."""
    op = change_op_basis(qml.Hadamard(0), qml.PauliZ(0))
    adj = op.adjoint()
    assert isinstance(adj, ChangeOpBasis)
    with pytest.raises(EigvalsUndefinedError):
        adj.eigvals()

def test_change_op_basis_eigvals_raises_after_decomposition_s6_5():
    """eigvals() raises on a ChangeOpBasis obtained from decomposition."""
    op = change_op_basis(qml.Hadamard(0), qml.PauliZ(0))
    decomp = op.decomposition()
    assert len(decomp) == 3
    rebuilt = ChangeOpBasis(decomp[2], decomp[1], decomp[0])
    with pytest.raises(EigvalsUndefinedError):
        rebuilt.eigvals()

# === Segment 7 ===
import pytest
import pennylane as qml
from pennylane.ops.op_math.change_op_basis import ChangeOpBasis, change_op_basis

def test_is_verified_hermitian_returns_target_hermitian_s7_1():
    """Line 179: is_verified_hermitian returns self[1].is_verified_hermitian."""
    compute_op = qml.Hadamard(0)
    target_op = qml.PauliX(0)
    uncompute_op = qml.Hadamard(0)
    op = ChangeOpBasis(compute_op, target_op, uncompute_op)
    assert op[1] is target_op
    assert op.is_verified_hermitian is True
    assert op.is_verified_hermitian == target_op.is_verified_hermitian

def test_is_verified_hermitian_false_when_target_not_hermitian_s7_2():
    """Line 179: is_verified_hermitian returns False when target is not verified hermitian."""
    compute_op = qml.Hadamard(0)
    target_op = qml.RX(0.5, wires=0)
    uncompute_op = qml.Hadamard(0)
    op = ChangeOpBasis(compute_op, target_op, uncompute_op)
    assert op[1] is target_op
    assert op.is_verified_hermitian is False
    assert op.is_verified_hermitian == target_op.is_verified_hermitian

def test_is_verified_hermitian_via_change_op_basis_function_s7_3():
    """Line 179: is_verified_hermitian works when constructed via change_op_basis."""
    compute_op = qml.Hadamard(0)
    target_op = qml.PauliZ(0)
    op = change_op_basis(compute_op, target_op)
    assert isinstance(op, ChangeOpBasis)
    assert op[1] is target_op
    assert op.is_verified_hermitian is True
    assert op.is_verified_hermitian == target_op.is_verified_hermitian

def test_is_verified_hermitian_with_default_uncompute_s7_4():
    """Line 179: is_verified_hermitian with default uncompute_op (adjoint of compute)."""
    compute_op = qml.Hadamard(0)
    target_op = qml.PauliY(0)
    op = ChangeOpBasis(compute_op, target_op)
    assert op[1] is target_op
    assert op.is_verified_hermitian is True
    assert op.is_verified_hermitian == target_op.is_verified_hermitian

# === Segment 8 ===
import pytest
import pennylane as qml
from pennylane.ops.op_math.change_op_basis import ChangeOpBasis, change_op_basis

def test_has_decomposition_returns_true_s8_1():
    """Line 184: has_decomposition property returns True."""
    op = change_op_basis(qml.Hadamard(0), qml.PauliX(0))
    assert op.has_decomposition is True

def test_has_decomposition_returns_true_with_explicit_uncompute_s8_2():
    """Line 184: has_decomposition returns True when uncompute_op is provided explicitly."""
    op = ChangeOpBasis(qml.Hadamard(0), qml.PauliX(0), qml.Hadamard(0))
    assert op.has_decomposition is True

def test_has_decomposition_returns_true_for_multi_wire_s8_3():
    """Line 184: has_decomposition returns True for multi-wire operators."""
    op = change_op_basis(qml.CNOT([0, 1]), qml.PauliZ(0))
    assert op.has_decomposition is True

def test_decomposition_returns_reversed_operands_s8_4():
    """decomposition returns operands in reversed order."""
    compute = qml.Hadamard(0)
    target = qml.PauliX(0)
    uncompute = qml.Hadamard(0)
    op = ChangeOpBasis(compute, target, uncompute)
    decomp = op.decomposition()
    assert decomp == [compute, target, uncompute]

def test_decomposition_recording_applies_ops_s8_5():
    """decomposition applies ops to the queue when recording."""
    compute = qml.Hadamard(0)
    target = qml.PauliX(0)
    uncompute = qml.Hadamard(0)
    op = ChangeOpBasis(compute, target, uncompute)
    with qml.queuing.AnnotatedQueue() as q:
        decomp = op.decomposition()
    assert decomp == [compute, target, uncompute]
    assert len(q.queue) == 3

def test_has_adjoint_returns_true_s8_6():
    """has_adjoint property returns True."""
    op = change_op_basis(qml.Hadamard(0), qml.PauliX(0))
    assert op.has_adjoint is True

def test_adjoint_returns_change_op_basis_s8_7():
    """adjoint returns a ChangeOpBasis with adjointed factors."""
    op = change_op_basis(qml.Hadamard(0), qml.PauliX(0))
    adj = op.adjoint()
    assert isinstance(adj, ChangeOpBasis)
    assert len(adj.operands) == 3

def test_is_verified_hermitian_delegates_to_target_s8_8():
    """is_verified_hermitian delegates to the target operator."""
    op = change_op_basis(qml.Hadamard(0), qml.PauliX(0))
    assert op.is_verified_hermitian == qml.PauliX(0).is_verified_hermitian

def test_matrix_raises_s8_9():
    """matrix raises MatrixUndefinedError."""
    op = change_op_basis(qml.Hadamard(0), qml.PauliX(0))
    with pytest.raises(qml.operation.MatrixUndefinedError):
        op.matrix()

def test_sparse_matrix_raises_s8_10():
    """sparse_matrix raises SparseMatrixUndefinedError."""
    op = change_op_basis(qml.Hadamard(0), qml.PauliX(0))
    with pytest.raises(qml.operation.SparseMatrixUndefinedError):
        op.sparse_matrix()

def test_diagonalizing_gates_raises_s8_11():
    """diagonalizing_gates raises DiagGatesUndefinedError."""
    op = change_op_basis(qml.Hadamard(0), qml.PauliX(0))
    with pytest.raises(qml.operation.DiagGatesUndefinedError):
        op.diagonalizing_gates()

def test_eigvals_raises_s8_12():
    """eigvals raises EigvalsUndefinedError."""
    op = change_op_basis(qml.Hadamard(0), qml.PauliX(0))
    with pytest.raises(qml.operation.EigvalsUndefinedError):
        op.eigvals()

def test_flatten_returns_reversed_operands_s8_13():
    """_flatten returns reversed operands and empty metadata."""
    compute = qml.Hadamard(0)
    target = qml.PauliX(0)
    uncompute = qml.Hadamard(0)
    op = ChangeOpBasis(compute, target, uncompute)
    operands, metadata = op._flatten()
    assert operands == (compute, target, uncompute)
    assert metadata == ()

def test_sort_returns_op_list_unchanged_s8_14():
    """_sort returns the op_list unchanged."""
    ops = [qml.Hadamard(0), qml.PauliX(0)]
    result = ChangeOpBasis._sort(ops)
    assert result is ops

def test_build_pauli_rep_with_pauli_ops_s8_15():
    """_build_pauli_rep builds a PauliSentence when all operands have pauli_rep."""
    op = change_op_basis(qml.PauliX(0), qml.PauliZ(0))
    rep = op._build_pauli_rep()
    assert rep is not None

def test_build_pauli_rep_returns_none_when_missing_s8_16():
    """_build_pauli_rep returns None when an operand lacks a pauli_rep."""
    op = change_op_basis(qml.Hadamard(0), qml.PauliX(0))
    assert op._build_pauli_rep() is None

def test_resource_params_returns_dict_s8_17():
    """resource_params returns a dict with compute/target/uncompute entries."""
    op = change_op_basis(qml.Hadamard(0), qml.PauliX(0))
    params = op.resource_params
    assert set(params.keys()) == {'compute_op', 'target_op', 'uncompute_op'}

def test_primitive_bind_call_with_none_uncompute_s8_18(monkeypatch):
    """_primitive_bind_call handles uncompute_op=None by binding adjoint(compute)."""
    compute = qml.Hadamard(0)
    target = qml.PauliX(0)
    sentinel = object()
    captured = {}

    class DummyPrimitive:

        @staticmethod
        def bind(*args):
            captured['args'] = args
            return sentinel
    monkeypatch.setattr(ChangeOpBasis, '_primitive', DummyPrimitive, raising=False)
    result = ChangeOpBasis._primitive_bind_call(compute, target, None)
    assert result is sentinel
    assert captured['args'][0] is compute
    assert captured['args'][1] is target
    assert captured['args'][2] == qml.adjoint(compute)

def test_primitive_bind_call_with_explicit_uncompute_s8_19(monkeypatch):
    """_primitive_bind_call handles an explicit uncompute_op."""
    compute = qml.Hadamard(0)
    target = qml.PauliX(0)
    uncompute = qml.Hadamard(0)
    sentinel = object()
    captured = {}

    class DummyPrimitive:

        @staticmethod
        def bind(*args):
            captured['args'] = args
            return sentinel
    monkeypatch.setattr(ChangeOpBasis, '_primitive', DummyPrimitive, raising=False)
    result = ChangeOpBasis._primitive_bind_call(compute, target, uncompute)
    assert result is sentinel
    assert captured['args'] == (compute, target, uncompute)

# === Segment 9 ===
import pytest
import pennylane as qml
from pennylane.decomposition.resources import adjoint_resource_rep
from pennylane.ops.op_math.change_op_basis import ChangeOpBasis, _adjoint_change_op_basis_resources

def test_adjoint_change_op_basis_resources_executes_all_lines_s9_1():
    """Execute lines 218-223 of _adjoint_change_op_basis_resources."""
    compute_op = qml.Hadamard(0)
    target_op = qml.RX(0.5, wires=1)
    uncompute_op = qml.Hadamard(0)
    op = ChangeOpBasis(compute_op, target_op, uncompute_op)
    base_params = op.resource_params
    resources = _adjoint_change_op_basis_resources(base_params)
    assert resources[base_params['compute_op']] == 2
    assert resources[base_params['uncompute_op']] == 2
    expected_adjoint_rep = adjoint_resource_rep(base_params['target_op'].op_type, base_params['target_op'].params)
    assert resources[expected_adjoint_rep] == 1
    assert len(resources) == 2
    assert all((v > 0 for v in resources.values()))

def test_adjoint_change_op_basis_resources_with_default_uncompute_s9_2():
    """Also exercise the function when uncompute_op is derived from compute_op."""
    compute_op = qml.Hadamard(0)
    target_op = qml.RY(0.3, wires=1)
    op = ChangeOpBasis(compute_op, target_op)
    base_params = op.resource_params
    resources = _adjoint_change_op_basis_resources(base_params)
    assert resources[base_params['compute_op']] == 1
    assert resources[base_params['uncompute_op']] == 1
    expected_adjoint_rep = adjoint_resource_rep(base_params['target_op'].op_type, base_params['target_op'].params)
    assert resources[expected_adjoint_rep] == 1
    assert len(resources) == 3

def test_adjoint_change_op_basis_resources_extra_kwargs_ignored_s9_3():
    """The function accepts and ignores extra keyword arguments."""
    compute_op = qml.Hadamard(0)
    target_op = qml.RZ(0.7, wires=1)
    uncompute_op = qml.Hadamard(0)
    op = ChangeOpBasis(compute_op, target_op, uncompute_op)
    base_params = op.resource_params
    resources = _adjoint_change_op_basis_resources(base_params, some_extra_kwarg='ignored', another=123)
    assert resources[base_params['compute_op']] == 2
    assert resources[base_params['uncompute_op']] == 2
    expected_adjoint_rep = adjoint_resource_rep(base_params['target_op'].op_type, base_params['target_op'].params)
    assert resources[expected_adjoint_rep] == 1
    assert len(resources) == 2

# === Segment 10 ===
import pytest
from collections import Counter
import pennylane as qml
from pennylane.ops.op_math.change_op_basis import ChangeOpBasis, _change_op_basis_resources

def test_change_op_basis_resources_direct_s10_1():
    """Directly exercise _change_op_basis_resources to cover lines 208-214."""
    compute_op = qml.Hadamard(0)
    target_op = qml.PauliX(1)
    uncompute_op = qml.adjoint(compute_op)
    resources = _change_op_basis_resources(compute_op, target_op, uncompute_op)
    assert isinstance(resources, Counter)
    assert resources[compute_op] == 1
    assert resources[target_op] == 1
    assert resources[uncompute_op] == 1
    assert sum(resources.values()) == 3

def test_change_op_basis_resources_duplicate_ops_s10_2():
    """Verify Counter accumulation when ops are equal."""
    op = qml.PauliZ(0)
    resources = _change_op_basis_resources(op, op, op)
    assert isinstance(resources, Counter)
    assert resources[op] == 3
    assert sum(resources.values()) == 3

def test_change_op_basis_resources_via_resource_params_s10_3():
    """Exercise _change_op_basis_resources through ChangeOpBasis.resource_params."""
    compute_op = qml.Hadamard(0)
    target_op = qml.PauliX(1)
    uncompute_op = qml.adjoint(compute_op)
    op = ChangeOpBasis(compute_op, target_op, uncompute_op)
    params = op.resource_params
    assert 'compute_op' in params
    assert 'target_op' in params
    assert 'uncompute_op' in params
    assert params['compute_op'] == qml.decomposition.resource_rep(type(compute_op), **compute_op.resource_params)
    assert params['target_op'] == qml.decomposition.resource_rep(type(target_op), **target_op.resource_params)
    assert params['uncompute_op'] == qml.decomposition.resource_rep(type(uncompute_op), **uncompute_op.resource_params)

# === Segment 11 ===
import pytest
import pennylane as qml
from pennylane import pytrees
from pennylane.ops.op_math.change_op_basis import ChangeOpBasis, _change_op_basis_decomp

def test_change_op_basis_decomp_executes_all_operands_s11_1(monkeypatch):
    """Calling the registered decomposition rule directly executes the loop body
    (lines 287-288) for every operand, including the unflatten/flatten round-trip."""
    compute_op = qml.Hadamard(0)
    target_op = qml.PauliX(1)
    uncompute_op = qml.adjoint(compute_op)
    op = ChangeOpBasis(compute_op, target_op, uncompute_op)
    operands = list(op.operands)
    assert len(operands) == 3
    flatten_calls = []
    unflatten_calls = []
    orig_flatten = pytrees.flatten
    orig_unflatten = pytrees.unflatten

    def tracking_flatten(*args, **kwargs):
        flatten_calls.append(args)
        return orig_flatten(*args, **kwargs)

    def tracking_unflatten(*args, **kwargs):
        unflatten_calls.append(args)
        return orig_unflatten(*args, **kwargs)
    monkeypatch.setattr(pytrees, 'flatten', tracking_flatten)
    monkeypatch.setattr(pytrees, 'unflatten', tracking_unflatten)
    _change_op_basis_decomp(wires=op.wires, operands=operands)
    assert len(flatten_calls) == len(operands)
    assert len(unflatten_calls) == len(operands)
    for operand in operands:
        flat, structure = orig_flatten(operand)
        reconstructed = orig_unflatten(flat, structure)
        assert reconstructed == operand

def test_change_op_basis_decomp_with_nested_operands_s11_2(monkeypatch):
    """Ensure the decomposition rule handles nested/composite operands correctly,
    exercising the flatten/unflatten round-trip on non-trivial pytrees."""
    compute_op = qml.prod(qml.Hadamard(0), qml.CNOT([0, 1]))
    target_op = qml.PauliZ(1)
    uncompute_op = qml.adjoint(compute_op)
    op = ChangeOpBasis(compute_op, target_op, uncompute_op)
    operands = list(op.operands)
    flatten_calls = []
    unflatten_calls = []
    orig_flatten = pytrees.flatten
    orig_unflatten = pytrees.unflatten

    def tracking_flatten(*args, **kwargs):
        flatten_calls.append(args)
        return orig_flatten(*args, **kwargs)

    def tracking_unflatten(*args, **kwargs):
        unflatten_calls.append(args)
        return orig_unflatten(*args, **kwargs)
    monkeypatch.setattr(pytrees, 'flatten', tracking_flatten)
    monkeypatch.setattr(pytrees, 'unflatten', tracking_unflatten)
    _change_op_basis_decomp(wires=op.wires, operands=operands)
    assert len(flatten_calls) == len(operands)
    assert len(unflatten_calls) == len(operands)
    for operand in operands:
        flat, structure = orig_flatten(operand)
        reconstructed = orig_unflatten(flat, structure)
        assert reconstructed == operand
