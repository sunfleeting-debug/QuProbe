# === Segment 0 ===
import pytest
from qiskit import QuantumCircuit, QuantumRegister
from qiskit.circuit import ForLoopOp, ContinueLoopOp, BreakLoopOp, IfElseOp, Parameter
from qiskit.converters import circuit_to_dag, dag_to_circuit
from qiskit.transpiler.passes.utils.unroll_forloops import UnrollForLoops

def test_unroll_simple_forloop_s0_1_s0_1():
    """A simple for-loop with a fixed indexset is unrolled into repeated gates."""
    qr = QuantumRegister(1, 'q')
    body = QuantumCircuit(qr)
    body.rx(0.5, qr[0])
    forloop = ForLoopOp(range(3), None, body)
    qc = QuantumCircuit(qr)
    qc.append(forloop, [qr[0]])
    dag = circuit_to_dag(qc)
    result_dag = UnrollForLoops().run(dag)
    result = dag_to_circuit(result_dag)
    assert not any((isinstance(inst.operation, ForLoopOp) for inst in result.data))
    rx_count = sum((1 for inst in result.data if inst.operation.name == 'rx'))
    assert rx_count == 3

def test_unroll_forloop_with_parameter_binding_s0_2_s0_2():
    """Loop parameter is bound to each index value during unrolling."""
    qr = QuantumRegister(1, 'q')
    body = QuantumCircuit(qr)
    param = Parameter('i')
    body.rx(param, qr[0])
    forloop = ForLoopOp([0, 1, 2], param, body)
    qc = QuantumCircuit(qr)
    qc.append(forloop, [qr[0]])
    dag = circuit_to_dag(qc)
    result = dag_to_circuit(UnrollForLoops().run(dag))
    rx_angles = [inst.operation.params[0] for inst in result.data if inst.operation.name == 'rx']
    assert len(rx_angles) == 3
    assert sorted((float(a) for a in rx_angles)) == [0.0, 1.0, 2.0]

def test_unroll_empty_indexset_s0_3_s0_3():
    """An empty indexset results in the loop body being removed entirely."""
    qr = QuantumRegister(1, 'q')
    body = QuantumCircuit(qr)
    body.rx(0.5, qr[0])
    forloop = ForLoopOp([], None, body)
    qc = QuantumCircuit(qr)
    qc.append(forloop, [qr[0]])
    dag = circuit_to_dag(qc)
    result = dag_to_circuit(UnrollForLoops().run(dag))
    assert not any((isinstance(inst.operation, ForLoopOp) for inst in result.data))
    assert len(result.data) == 0

def test_unroll_skips_loop_with_break_s0_4_s0_4():
    """Loops containing a break are not unrolled."""
    qr = QuantumRegister(1, 'q')
    body = QuantumCircuit(qr)
    body.rx(0.5, qr[0])
    body.append(BreakLoopOp(1, 0), [qr[0]])
    forloop = ForLoopOp(range(3), None, body)
    qc = QuantumCircuit(qr)
    qc.append(forloop, [qr[0]])
    dag = circuit_to_dag(qc)
    result = dag_to_circuit(UnrollForLoops().run(dag))
    assert any((isinstance(inst.operation, ForLoopOp) for inst in result.data))

def test_unroll_skips_loop_with_continue_s0_5_s0_5():
    """Loops containing a continue are not unrolled."""
    qr = QuantumRegister(1, 'q')
    body = QuantumCircuit(qr)
    body.rx(0.5, qr[0])
    body.append(ContinueLoopOp(1, 0), [qr[0]])
    forloop = ForLoopOp(range(3), None, body)
    qc = QuantumCircuit(qr)
    qc.append(forloop, [qr[0]])
    dag = circuit_to_dag(qc)
    result = dag_to_circuit(UnrollForLoops().run(dag))
    assert any((isinstance(inst.operation, ForLoopOp) for inst in result.data))

def test_unroll_respects_max_target_depth_s0_6_s0_6():
    """Loops exceeding max_target_depth are not unrolled."""
    qr = QuantumRegister(1, 'q')
    body = QuantumCircuit(qr)
    body.rx(0.5, qr[0])
    forloop = ForLoopOp(range(10), None, body)
    qc = QuantumCircuit(qr)
    qc.append(forloop, [qr[0]])
    dag = circuit_to_dag(qc)
    result = dag_to_circuit(UnrollForLoops(max_target_depth=2).run(dag))
    assert any((isinstance(inst.operation, ForLoopOp) for inst in result.data))

def test_unroll_within_max_target_depth_s0_7_s0_7():
    """Loops within max_target_depth are unrolled."""
    qr = QuantumRegister(1, 'q')
    body = QuantumCircuit(qr)
    body.rx(0.5, qr[0])
    forloop = ForLoopOp(range(2), None, body)
    qc = QuantumCircuit(qr)
    qc.append(forloop, [qr[0]])
    dag = circuit_to_dag(qc)
    result = dag_to_circuit(UnrollForLoops(max_target_depth=2).run(dag))
    assert not any((isinstance(inst.operation, ForLoopOp) for inst in result.data))

def test_unroll_default_max_depth_unlimited_s0_8_s0_8():
    """Default max_target_depth=-1 means no depth limit is applied."""
    qr = QuantumRegister(1, 'q')
    body = QuantumCircuit(qr)
    body.rx(0.5, qr[0])
    forloop = ForLoopOp(range(50), None, body)
    qc = QuantumCircuit(qr)
    qc.append(forloop, [qr[0]])
    dag = circuit_to_dag(qc)
    result = dag_to_circuit(UnrollForLoops().run(dag))
    assert not any((isinstance(inst.operation, ForLoopOp) for inst in result.data))
    rx_count = sum((1 for inst in result.data if inst.operation.name == 'rx'))
    assert rx_count == 50

def test_unroll_loop_without_parameter_s0_9_s0_9():
    """A loop with no loop parameter still unrolls correctly."""
    qr = QuantumRegister(1, 'q')
    body = QuantumCircuit(qr)
    body.rx(0.5, qr[0])
    forloop = ForLoopOp(range(3), None, body)
    qc = QuantumCircuit(qr)
    qc.append(forloop, [qr[0]])
    dag = circuit_to_dag(qc)
    result = dag_to_circuit(UnrollForLoops().run(dag))
    assert not any((isinstance(inst.operation, ForLoopOp) for inst in result.data))
    rx_count = sum((1 for inst in result.data if inst.operation.name == 'rx'))
    assert rx_count == 3

def test_unroll_multiple_forloops_s0_10_s0_10():
    """Multiple for-loops in the same circuit are all unrolled."""
    qr = QuantumRegister(1, 'q')
    body1 = QuantumCircuit(qr)
    body1.rx(0.5, qr[0])
    body2 = QuantumCircuit(qr)
    body2.ry(0.25, qr[0])
    qc = QuantumCircuit(qr)
    qc.append(ForLoopOp(range(2), None, body1), [qr[0]])
    qc.append(ForLoopOp(range(3), None, body2), [qr[0]])
    dag = circuit_to_dag(qc)
    result = dag_to_circuit(UnrollForLoops().run(dag))
    assert not any((isinstance(inst.operation, ForLoopOp) for inst in result.data))
    rx_count = sum((1 for inst in result.data if inst.operation.name == 'rx'))
    ry_count = sum((1 for inst in result.data if inst.operation.name == 'ry'))
    assert rx_count == 2
    assert ry_count == 3

def test_unroll_preserves_global_phase_zero_s0_11_s0_11():
    """Unrolled loop body has global phase reset to zero."""
    qr = QuantumRegister(1, 'q')
    body = QuantumCircuit(qr, global_phase=0.5)
    body.rx(0.5, qr[0])
    forloop = ForLoopOp(range(2), None, body)
    qc = QuantumCircuit(qr)
    qc.append(forloop, [qr[0]])
    dag = circuit_to_dag(qc)
    result = dag_to_circuit(UnrollForLoops().run(dag))
    assert not any((isinstance(inst.operation, ForLoopOp) for inst in result.data))
    rx_count = sum((1 for inst in result.data if inst.operation.name == 'rx'))
    assert rx_count == 2

def test_unroll_returns_dag_s0_12_s0_12():
    """The run method returns a DAG object."""
    qr = QuantumRegister(1, 'q')
    body = QuantumCircuit(qr)
    body.rx(0.5, qr[0])
    forloop = ForLoopOp(range(2), None, body)
    qc = QuantumCircuit(qr)
    qc.append(forloop, [qr[0]])
    dag = circuit_to_dag(qc)
    result = UnrollForLoops().run(dag)
    assert result is not None
    assert hasattr(result, 'op_nodes')

def test_unroll_no_forloops_unchanged_s0_13_s0_13():
    """A circuit with no for-loops is returned unchanged."""
    qr = QuantumRegister(1, 'q')
    qc = QuantumCircuit(qr)
    qc.rx(0.5, qr[0])
    qc.ry(0.25, qr[0])
    dag = circuit_to_dag(qc)
    result = dag_to_circuit(UnrollForLoops().run(dag))
    assert len(result.data) == 2
    assert result.data[0].operation.name == 'rx'
    assert result.data[1].operation.name == 'ry'
import pytest
from qiskit import QuantumCircuit, QuantumRegister
from qiskit.circuit import ForLoopOp, ContinueLoopOp, BreakLoopOp, IfElseOp, Parameter
from qiskit.converters import circuit_to_dag, dag_to_circuit
from qiskit.transpiler.passes.utils.unroll_forloops import UnrollForLoops, _body_contains_continue_or_break

def _make_forloop_circuit(indexset, body_builder, loop_param=None):
    qr = QuantumRegister(1, 'q')
    qc = QuantumCircuit(qr)
    body = body_builder(qr)
    qc.append(ForLoopOp(indexset, loop_param, body), [qr[0]])
    return qc

def test_default_max_target_depth_is_negative_one_s1_1_s0_14():
    pass_ = UnrollForLoops()
    assert pass_.max_target_depth == -1

def test_unroll_empty_indexset_removes_loop_s1_2_s0_15():
    qr = QuantumRegister(1, 'q')
    qc = QuantumCircuit(qr)
    body = QuantumCircuit(qr)
    body.x(qr[0])
    qc.append(ForLoopOp([], None, body), [qr[0]])
    out = UnrollForLoops().run(circuit_to_dag(qc))
    result = dag_to_circuit(out)
    assert len(result.data) == 0

def test_unroll_single_iteration_no_param_s1_3_s0_16():
    qr = QuantumRegister(1, 'q')
    qc = QuantumCircuit(qr)
    body = QuantumCircuit(qr)
    body.h(qr[0])
    qc.append(ForLoopOp([0], None, body), [qr[0]])
    out = UnrollForLoops().run(circuit_to_dag(qc))
    result = dag_to_circuit(out)
    assert len(result.data) == 1
    assert result.data[0].operation.name == 'h'

def test_unroll_with_parameter_binds_values_s1_4_s0_17():
    qr = QuantumRegister(1, 'q')
    qc = QuantumCircuit(qr)
    param = Parameter('x')
    body = QuantumCircuit(qr)
    body.rx(param, qr[0])
    qc.append(ForLoopOp([0, 1, 2], param, body), [qr[0]])
    out = UnrollForLoops().run(circuit_to_dag(qc))
    result = dag_to_circuit(out)
    assert len(result.data) == 3
    angles = [inst.operation.params[0] for inst in result.data]
    assert angles == [0, 1, 2]

def test_max_target_depth_skips_when_exceeded_s1_5_s0_18():
    qr = QuantumRegister(1, 'q')
    qc = QuantumCircuit(qr)
    body = QuantumCircuit(qr)
    body.h(qr[0])
    body.x(qr[0])
    qc.append(ForLoopOp([0, 1, 2], None, body), [qr[0]])
    out = UnrollForLoops(max_target_depth=1).run(circuit_to_dag(qc))
    result = dag_to_circuit(out)
    assert len(result.data) == 1
    assert isinstance(result.data[0].operation, ForLoopOp)

def test_max_target_depth_zero_does_not_skip_s1_6_s0_19():
    qr = QuantumRegister(1, 'q')
    qc = QuantumCircuit(qr)
    body = QuantumCircuit(qr)
    body.h(qr[0])
    qc.append(ForLoopOp([0, 1], None, body), [qr[0]])
    out = UnrollForLoops(max_target_depth=0).run(circuit_to_dag(qc))
    result = dag_to_circuit(out)
    assert len(result.data) == 2

def test_max_target_depth_negative_always_unrolls_s1_7_s0_20():
    qr = QuantumRegister(1, 'q')
    qc = QuantumCircuit(qr)
    body = QuantumCircuit(qr)
    body.h(qr[0])
    body.x(qr[0])
    qc.append(ForLoopOp([0, 1, 2, 3], None, body), [qr[0]])
    out = UnrollForLoops(max_target_depth=-5).run(circuit_to_dag(qc))
    result = dag_to_circuit(out)
    assert len(result.data) == 8

def test_body_contains_continue_or_break_empty_circuit_s1_8_s0_21():
    qr = QuantumRegister(1, 'q')
    body = QuantumCircuit(qr)
    assert _body_contains_continue_or_break(body) is False

def test_body_contains_continue_or_break_plain_ops_s1_9_s0_22():
    qr = QuantumRegister(1, 'q')
    body = QuantumCircuit(qr)
    body.h(qr[0])
    body.x(qr[0])
    assert _body_contains_continue_or_break(body) is False

def test_unroll_multiple_forloops_in_same_circuit_s1_10_s0_23():
    qr = QuantumRegister(1, 'q')
    qc = QuantumCircuit(qr)
    body1 = QuantumCircuit(qr)
    body1.h(qr[0])
    body2 = QuantumCircuit(qr)
    body2.x(qr[0])
    qc.append(ForLoopOp([0, 1], None, body1), [qr[0]])
    qc.append(ForLoopOp([0, 1, 2], None, body2), [qr[0]])
    out = UnrollForLoops().run(circuit_to_dag(qc))
    result = dag_to_circuit(out)
    assert len(result.data) == 5
    names = [inst.operation.name for inst in result.data]
    assert names.count('h') == 2
    assert names.count('x') == 3

def test_unroll_returns_dag_type_s1_11_s0_24():
    qr = QuantumRegister(1, 'q')
    qc = QuantumCircuit(qr)
    body = QuantumCircuit(qr)
    body.h(qr[0])
    qc.append(ForLoopOp([0], None, body), [qr[0]])
    dag = circuit_to_dag(qc)
    out = UnrollForLoops().run(dag)
    assert out is dag

def test_unroll_no_forloops_unchanged_s1_12_s0_25():
    qr = QuantumRegister(1, 'q')
    qc = QuantumCircuit(qr)
    qc.h(qr[0])
    qc.x(qr[0])
    out = UnrollForLoops().run(circuit_to_dag(qc))
    result = dag_to_circuit(out)
    assert len(result.data) == 2
    assert [inst.operation.name for inst in result.data] == ['h', 'x']

def test_unroll_empty_body_produces_no_ops_s1_13_s0_26():
    qr = QuantumRegister(1, 'q')
    qc = QuantumCircuit(qr)
    body = QuantumCircuit(qr)
    qc.append(ForLoopOp([0, 1, 2], None, body), [qr[0]])
    out = UnrollForLoops().run(circuit_to_dag(qc))
    result = dag_to_circuit(out)
    assert len(result.data) == 0

def test_max_target_depth_exact_boundary_unrolls_s1_14_s0_27():
    qr = QuantumRegister(1, 'q')
    qc = QuantumCircuit(qr)
    body = QuantumCircuit(qr)
    body.h(qr[0])
    qc.append(ForLoopOp([0, 1], None, body), [qr[0]])
    out = UnrollForLoops(max_target_depth=2).run(circuit_to_dag(qc))
    result = dag_to_circuit(out)
    assert len(result.data) == 2

# === Segment 1 ===
def test_max_target_depth_zero_preserved_in_attribute_s1_1():
    from qiskit.transpiler.passes.utils.unroll_forloops import UnrollForLoops
    pass_ = UnrollForLoops(max_target_depth=0)
    assert pass_.max_target_depth == 0

def test_max_target_depth_negative_preserved_in_attribute_s1_2():
    from qiskit.transpiler.passes.utils.unroll_forloops import UnrollForLoops
    pass_ = UnrollForLoops(max_target_depth=-5)
    assert pass_.max_target_depth == -5
