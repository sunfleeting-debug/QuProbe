# === Segment 0 ===
import cirq

def test_repr_uses_op_repr_when_available_s0_1():

    class GateWithOpRepr(cirq.Gate):

        def _num_qubits_(self):
            return 1

        def _op_repr_(self, qubits):
            return f'custom_repr({qubits[0]!r})'
    q = cirq.LineQubit(0)
    op = cirq.GateOperation(GateWithOpRepr(), [q])
    assert repr(op) == f'custom_repr({q!r})'

def test_repr_falls_through_when_op_repr_returns_none_s0_2():

    class GateWithNoneOpRepr(cirq.Gate):

        def _num_qubits_(self):
            return 1

        def _op_repr_(self, qubits):
            return None
    q = cirq.LineQubit(0)
    gate = GateWithNoneOpRepr()
    op = cirq.GateOperation(gate, [q])
    assert repr(op) == f'{gate!r}.on({q!r})'

def test_repr_falls_through_when_op_repr_returns_not_implemented_s0_3():

    class GateWithNotImplementedOpRepr(cirq.Gate):

        def _num_qubits_(self):
            return 1

        def _op_repr_(self, qubits):
            return NotImplemented
    q = cirq.LineQubit(0)
    gate = GateWithNotImplementedOpRepr()
    op = cirq.GateOperation(gate, [q])
    assert repr(op) == f'{gate!r}.on({q!r})'

def test_repr_abbreviated_call_form_s0_4():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    assert repr(op) == f'cirq.X({q!r})'

def test_repr_on_form_when_gate_repr_not_simple_s0_5():

    class GateWithComplexRepr(cirq.Gate):

        def _num_qubits_(self):
            return 1

        def __repr__(self):
            return 'Gate With Spaces'
    q = cirq.LineQubit(0)
    op = cirq.GateOperation(GateWithComplexRepr(), [q])
    assert repr(op) == f'Gate With Spaces.on({q!r})'

def test_repr_fallback_gate_operation_form_s0_6():

    class GateWithComplexRepr(cirq.Gate):

        def _num_qubits_(self):
            return 1

        def __repr__(self):
            return 'Gate With Spaces'

        def on(self, *qubits):
            return cirq.GateOperation(cirq.X, qubits)
    q = cirq.LineQubit(0)
    gate = GateWithComplexRepr()
    op = cirq.GateOperation(gate, [q])
    assert repr(op) == f'cirq.GateOperation(gate={gate!r}, qubits=[{q!r}])'

def test_repr_fallback_when_call_returns_different_op_s0_7():

    class GateWithSimpleRepr(cirq.Gate):

        def _num_qubits_(self):
            return 1

        def __repr__(self):
            return 'MyGate'

        def __call__(self, *qubits, **kwargs):
            return cirq.GateOperation(cirq.X, qubits)

        def on(self, *qubits):
            return cirq.GateOperation(cirq.X, qubits)
    q = cirq.LineQubit(0)
    gate = GateWithSimpleRepr()
    op = cirq.GateOperation(gate, [q])
    assert repr(op) == f'cirq.GateOperation(gate={gate!r}, qubits=[{q!r}])'

# === Segment 1 ===
import pytest
import cirq

def test_gate_operation_pow_returns_not_implemented_s1_1():
    """Covers lines 309-311: gate.__pow__ returns NotImplemented."""
    q = cirq.LineQubit(0)

    class NonExtrapolatableGate(cirq.Gate):

        def _num_qubits_(self):
            return 1

        def __pow__(self, power):
            return NotImplemented
    op = NonExtrapolatableGate().on(q)
    result = op.__pow__(0.5)
    assert result is NotImplemented

def test_gate_operation_pow_returns_new_operation_s1_2():
    """Covers lines 309, 312: gate.__pow__ returns a new gate."""
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    result = op.__pow__(1)
    assert result is not NotImplemented
    assert isinstance(result, cirq.Operation)
    assert result.qubits == (q,)
    assert result.gate == cirq.X

def test_gate_operation_pow_with_custom_gate_s1_3():
    """Covers lines 309-312 with a custom gate whose __pow__ returns a new gate."""
    q = cirq.LineQubit(0)

    class CustomGate(cirq.Gate):

        def _num_qubits_(self):
            return 1

        def __pow__(self, power):
            if power == 2:
                return cirq.Z
            return NotImplemented
    gate = CustomGate()
    op = gate.on(q)
    result = op.__pow__(2)
    assert result is not NotImplemented
    assert result.gate == cirq.Z
    assert result.qubits == (q,)
    result2 = op.__pow__(3)
    assert result2 is NotImplemented

# === Segment 2 ===
import pytest
import cirq

def test_gate_operation_mul_not_implemented_falls_back_to_rmul_s2_1():
    q0, q1 = cirq.LineQubit.range(2)
    op = cirq.X(q0)
    other = cirq.Y(q1)
    result = op * other
    assert isinstance(result, cirq.PauliString)
    assert result == cirq.X(q0) * cirq.Y(q1)

def test_gate_operation_mul_not_implemented_with_gate_operation_uses_rmul_s2_2():
    q0, q1 = cirq.LineQubit.range(2)

    class NoMulGate(cirq.Gate):

        def _num_qubits_(self):
            return 1

        def _mul_with_qubits(self, qubits, other):
            return NotImplemented

        def _rmul_with_qubits(self, qubits, other):
            return ('rmul', qubits, other)

    class NoMulGate2(cirq.Gate):

        def _num_qubits_(self):
            return 1

        def _mul_with_qubits(self, qubits, other):
            return NotImplemented

        def _rmul_with_qubits(self, qubits, other):
            return ('rmul2', qubits, other)
    op1 = cirq.GateOperation(NoMulGate(), [q0])
    op2 = cirq.GateOperation(NoMulGate2(), [q1])
    result = op1 * op2
    assert result == ('rmul2', (q1,), op1)

def test_gate_operation_mul_not_implemented_with_non_gate_operation_returns_not_implemented_s2_3():
    q0 = cirq.LineQubit(0)

    class NoMulGate(cirq.Gate):

        def _num_qubits_(self):
            return 1

        def _mul_with_qubits(self, qubits, other):
            return NotImplemented
    op = cirq.GateOperation(NoMulGate(), [q0])
    result = op.__mul__(42)
    assert result is NotImplemented

def test_gate_operation_mul_not_implemented_with_gate_operation_rmul_returns_not_implemented_s2_4():
    q0, q1 = cirq.LineQubit.range(2)

    class NoMulGate(cirq.Gate):

        def _num_qubits_(self):
            return 1

        def _mul_with_qubits(self, qubits, other):
            return NotImplemented

        def _rmul_with_qubits(self, qubits, other):
            return NotImplemented
    op1 = cirq.GateOperation(NoMulGate(), [q0])
    op2 = cirq.GateOperation(NoMulGate(), [q1])
    result = op1.__mul__(op2)
    assert result is NotImplemented

# === Segment 3 ===
import cirq

def test_controlled_by_no_control_qubits_returns_self_s3_1():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    result = op.controlled_by()
    assert result is op

def test_controlled_by_with_control_qubits_s3_2():
    q0, q1 = cirq.LineQubit.range(2)
    op = cirq.X(q1)
    controlled = op.controlled_by(q0)
    assert controlled == cirq.CNOT(q0, q1)
    assert controlled.qubits == (q0, q1)

def test_controlled_by_with_control_values_s3_3():
    q0, q1 = cirq.LineQubit.range(2)
    op = cirq.X(q1)
    controlled = op.controlled_by(q0, control_values=[0])
    assert isinstance(controlled, cirq.ControlledOperation)
    assert controlled.controls == (q0,)
    assert controlled.qubits == (q0, q1)
    assert controlled.control_values == cirq.ProductOfSums(((0,),))

def test_controlled_by_multiple_controls_s3_4():
    q0, q1, q2 = cirq.LineQubit.range(3)
    op = cirq.X(q2)
    controlled = op.controlled_by(q0, q1)
    assert controlled == cirq.TOFFOLI(q0, q1, q2)
    assert controlled.qubits == (q0, q1, q2)

def test_controlled_by_qudits_s3_5():
    q0 = cirq.LineQid(0, dimension=3)
    q1 = cirq.LineQid(1, dimension=2)
    op = cirq.XPowGate(dimension=2).on(q1)
    controlled = op.controlled_by(q0)
    assert isinstance(controlled, cirq.ControlledOperation)
    assert controlled.controls == (q0,)
    assert controlled.qubits == (q0, q1)

# === Segment 4 ===
import cirq

def test_gate_operation_with_same_gate_returns_self_s4_1():
    q = cirq.LineQubit(0)
    gate = cirq.X
    operation = gate.on(q)
    result = operation.with_gate(gate)
    assert result is operation
    assert result.gate is gate
    assert result.qubits == (q,)

def test_gate_operation_with_different_gate_returns_new_operation_s4_2():
    q = cirq.LineQubit(0)
    operation = cirq.X.on(q)
    result = operation.with_gate(cirq.Y)
    assert result is not operation
    assert result.gate is cirq.Y
    assert result.qubits == (q,)

# === Segment 5 ===
import numbers
import pytest
import cirq

def test_gate_operation_add_returns_not_implemented_for_invalid_other_s5_1():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    result = op.__add__('not an operation')
    assert result is NotImplemented
    with pytest.raises(TypeError):
        _ = op + 'not an operation'
    for bad in (None, [1, 2], {'a': 1}, object()):
        assert op.__add__(bad) is NotImplemented

def test_gate_operation_add_with_number_and_operation_s5_2():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    result = op.__add__(2)
    assert result is not NotImplemented
    assert isinstance(result, cirq.PauliSum)
    assert result == cirq.PauliSum.from_pauli_strings([cirq.PauliString(cirq.X(q)), cirq.PauliString(coefficient=2)])
    other_op = cirq.Y(q)
    result2 = op.__add__(other_op)
    assert result2 is not NotImplemented
    assert isinstance(result2, cirq.PauliSum)
    assert result2 == cirq.PauliSum.from_pauli_strings([cirq.PauliString(cirq.X(q)), cirq.PauliString(cirq.Y(q))])
    assert isinstance(2, numbers.Number)
    assert isinstance(other_op, cirq.Operation)

# === Segment 6 ===
import numbers
import pytest
import cirq

def test_gate_operation_sub_with_non_operation_non_number_returns_notimplemented_s6_1():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    result = op.__sub__('not an operation or number')
    assert result is NotImplemented

def test_gate_operation_sub_with_non_operation_non_number_operator_behavior_s6_2():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    with pytest.raises(TypeError):
        _ = op - 'not an operation or number'

def test_gate_operation_sub_with_number_s6_3():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    result = op - 1
    assert result == 1 * op - 1

def test_gate_operation_sub_with_operation_s6_4():
    q = cirq.LineQubit(0)
    op1 = cirq.X(q)
    op2 = cirq.Y(q)
    result = op1 - op2
    assert result == 1 * op1 - op2

def test_gate_operation_sub_with_none_returns_notimplemented_s6_5():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    assert op.__sub__(None) is NotImplemented

def test_gate_operation_sub_with_list_returns_notimplemented_s6_6():
    q = cirq.LineQubit(0)
    op = cirq.X(q)
    assert op.__sub__([1, 2, 3]) is NotImplemented

# === Segment 7 ===
import pytest
import cirq

def test_gate_operation_str_with_qubits_s7_1():
    q0, q1 = cirq.LineQubit.range(2)
    op = cirq.CNOT(q0, q1)
    assert str(op) == f'CNOT({q0}, {q1})'

def test_gate_operation_str_without_qubits_s7_2():

    class ZeroQubitGate(cirq.Gate):

        def _num_qubits_(self):
            return 0

        def __str__(self):
            return 'ZeroQubitGate'
    gate = ZeroQubitGate()
    op = cirq.ops.gate_operation.GateOperation(gate, ())
    assert op.qubits == ()
    assert str(op) == 'ZeroQubitGate'

# === Segment 8 ===
import cirq
import pytest

def test_gate_operation_with_qubits_returns_new_operation_s8_1():
    q0, q1 = cirq.LineQubit.range(2)
    op = cirq.X(q0)
    new_op = op.with_qubits(q1)
    assert isinstance(new_op, cirq.GateOperation)
    assert new_op.gate == cirq.X
    assert new_op.qubits == (q1,)
    assert new_op != op

def test_gate_operation_with_qubits_same_qubits_s8_2():
    q0 = cirq.LineQubit(0)
    op = cirq.X(q0)
    new_op = op.with_qubits(q0)
    assert isinstance(new_op, cirq.GateOperation)
    assert new_op.gate == cirq.X
    assert new_op.qubits == (q0,)
    assert new_op == op

def test_gate_operation_with_qubits_two_qubit_gate_s8_3():
    q0, q1, q2, q3 = cirq.LineQubit.range(4)
    op = cirq.CNOT(q0, q1)
    new_op = op.with_qubits(q2, q3)
    assert isinstance(new_op, cirq.GateOperation)
    assert new_op.gate == cirq.CNOT
    assert new_op.qubits == (q2, q3)

def test_gate_operation_with_qubits_wrong_arity_raises_s8_4():
    q0, q1 = cirq.LineQubit.range(2)
    op = cirq.X(q0)
    with pytest.raises(ValueError):
        op.with_qubits(q0, q1)

def test_gate_operation_with_qubits_returns_self_type_s8_5():
    q0, q1 = cirq.LineQubit.range(2)
    op = cirq.X(q0)
    new_op = op.with_qubits(q1)
    assert type(new_op) is type(op)

# === Segment 9 ===
import cirq
import pytest

class _NoMappingGate(cirq.Gate):
    """Gate that does not implement measurement key mapping."""

    def _num_qubits_(self):
        return 1

    def _has_unitary_(self):
        return True

    def _unitary_(self):
        return cirq.unitary(cirq.X)

class _IdentityMappingGate(cirq.Gate):
    """Gate whose mapping returns itself (no change)."""

    def _num_qubits_(self):
        return 1

    def _has_unitary_(self):
        return True

    def _unitary_(self):
        return cirq.unitary(cirq.X)

    def _with_measurement_key_mapping_(self, key_map):
        return self

class _RenamingGate(cirq.Gate):
    """Gate that returns a new gate when mapping keys."""

    def __init__(self, key: str='k'):
        self._key = key

    def _num_qubits_(self):
        return 1

    def _has_unitary_(self):
        return True

    def _unitary_(self):
        return cirq.unitary(cirq.X)

    def _with_measurement_key_mapping_(self, key_map):
        new_key = key_map.get(self._key, self._key)
        return _RenamingGate(new_key)

    def _value_equality_values_(self):
        return (self._key,)

def test_with_measurement_key_mapping_not_implemented_s9_1():
    q = cirq.LineQubit(0)
    op = _NoMappingGate().on(q)
    result = cirq.with_measurement_key_mapping(op, {'a': 'b'})
    assert result is NotImplemented

def test_with_measurement_key_mapping_returns_self_s9_2():
    q = cirq.LineQubit(0)
    op = _IdentityMappingGate().on(q)
    result = cirq.with_measurement_key_mapping(op, {'a': 'b'})
    assert result is op

def test_with_measurement_key_mapping_returns_new_operation_s9_3():
    q = cirq.LineQubit(0)
    gate = _RenamingGate('old')
    op = gate.on(q)
    result = cirq.with_measurement_key_mapping(op, {'old': 'new'})
    assert result is not op
    assert isinstance(result, cirq.GateOperation)
    assert result.qubits == (q,)
    assert result.gate._key == 'new'

# === Segment 10 ===
import pytest
import cirq

class _NoKeyPathGate(cirq.Gate):
    """Gate that does not implement _with_key_path_ (returns NotImplemented)."""

    def _num_qubits_(self):
        return 1

    def _has_unitary_(self):
        return True

    def _unitary_(self):
        return cirq.unitary(cirq.X)

class _SameGate(cirq.Gate):
    """Gate whose _with_key_path_ returns self (identity)."""

    def _num_qubits_(self):
        return 1

    def _has_unitary_(self):
        return True

    def _unitary_(self):
        return cirq.unitary(cirq.X)

    def _with_key_path_(self, path):
        return self

class _NewGate(cirq.Gate):
    """Gate whose _with_key_path_ returns a different gate."""

    def __init__(self, path=()):
        self._path = path

    def _num_qubits_(self):
        return 1

    def _has_unitary_(self):
        return True

    def _unitary_(self):
        return cirq.unitary(cirq.X)

    def _with_key_path_(self, path):
        return _NewGate(path)

    def __eq__(self, other):
        return isinstance(other, _NewGate) and self._path == other._path

    def __hash__(self):
        return hash((_NewGate, self._path))

def test_with_key_path_not_implemented_s10_1():
    q = cirq.LineQubit(0)
    op = _NoKeyPathGate().on(q)
    result = cirq.with_key_path(op, ('a',))
    assert result is NotImplemented

def test_with_key_path_same_gate_returns_self_s10_2():
    q = cirq.LineQubit(0)
    op = _SameGate().on(q)
    result = cirq.with_key_path(op, ('a',))
    assert result is op

def test_with_key_path_new_gate_returns_new_operation_s10_3():
    q = cirq.LineQubit(0)
    op = _NewGate().on(q)
    result = cirq.with_key_path(op, ('a', 'b'))
    assert result is not op
    assert isinstance(result, cirq.GateOperation)
    assert result.qubits == (q,)
    assert result.gate == _NewGate(('a', 'b'))

# === Segment 11 ===
import cirq
import pytest

class _NoKeyPathGate_s11(cirq.Gate):
    """Gate that does not implement _with_key_path_prefix_."""

    def _num_qubits_(self):
        return 1

    def _unitary_(self):
        return cirq.unitary(cirq.X)

class _SameGate_s11(cirq.Gate):
    """Gate whose _with_key_path_prefix_ returns self."""

    def _num_qubits_(self):
        return 1

    def _unitary_(self):
        return cirq.unitary(cirq.X)

    def _with_key_path_prefix_(self, prefix):
        return self

class _NewGate_s11(cirq.Gate):
    """Gate whose _with_key_path_prefix_ returns a new gate."""

    def __init__(self, prefix=()):
        self.prefix = prefix

    def _num_qubits_(self):
        return 1

    def _unitary_(self):
        return cirq.unitary(cirq.X)

    def _with_key_path_prefix_(self, prefix):
        return _NewGate_s11(prefix=prefix)

    def __eq__(self, other):
        return isinstance(other, _NewGate_s11) and self.prefix == other.prefix

    def __hash__(self):
        return hash((_NewGate_s11, self.prefix))

def test_with_key_path_prefix_not_implemented_s11_1():
    q = cirq.LineQubit(0)
    op = _NoKeyPathGate_s11().on(q)
    result = cirq.with_key_path_prefix(op, ('a',))
    assert result is NotImplemented

def test_with_key_path_prefix_returns_same_gate_s11_2():
    q = cirq.LineQubit(0)
    gate = _SameGate_s11()
    op = gate.on(q)
    result = cirq.with_key_path_prefix(op, ('a',))
    assert result is op

def test_with_key_path_prefix_returns_new_gate_s11_3():
    q = cirq.LineQubit(0)
    gate = _NewGate_s11()
    op = gate.on(q)
    result = cirq.with_key_path_prefix(op, ('a', 'b'))
    assert isinstance(result, cirq.GateOperation)
    assert result.qubits == (q,)
    assert result.gate == _NewGate_s11(prefix=('a', 'b'))
    assert result is not op
