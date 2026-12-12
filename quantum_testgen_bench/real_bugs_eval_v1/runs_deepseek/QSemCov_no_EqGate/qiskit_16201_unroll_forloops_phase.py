# === Segment 0 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit import ForLoopOp, ContinueLoopOp, BreakLoopOp, IfElseOp, Parameter
from qiskit.converters import circuit_to_dag, dag_to_circuit
from qiskit.transpiler.passes.utils.unroll_forloops import UnrollForLoops, _body_contains_continue_or_break

def _count_ops(circuit, name):
    return sum((1 for inst in circuit.data if inst.operation.name == name))

def test_body_contains_no_continue_or_break_s0_1():
    qr = QuantumRegister(1, 'q')
    body = QuantumCircuit(qr)
    body.x(0)
    body.h(0)
    assert _body_contains_continue_or_break(body) is False

def test_unroll_preserves_global_phase_zero_s0_2():
    """Unrolled dag should have global_phase 0."""
    qr = QuantumRegister(1, 'q')
    body = QuantumCircuit(qr)
    body.x(0)
    qc = QuantumCircuit(qr)
    qc.for_loop(range(2), None, body, [0], [])
    out = UnrollForLoops()(qc)
    assert out.global_phase == 0

def test_unroll_does_not_mutate_original_s0_3():
    """The original circuit should not be modified."""
    qr = QuantumRegister(1, 'q')
    body = QuantumCircuit(qr)
    body.x(0)
    qc = QuantumCircuit(qr)
    qc.for_loop(range(2), None, body, [0], [])
    original_data_len = len(qc.data)
    _ = UnrollForLoops()(qc)
    assert len(qc.data) == original_data_len
    assert any((isinstance(inst.operation, ForLoopOp) for inst in qc.data))

# === Segment 1 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit import ForLoopOp, ContinueLoopOp, BreakLoopOp, IfElseOp, Parameter
from qiskit.converters import circuit_to_dag, dag_to_circuit
from qiskit.transpiler.passes.utils.unroll_forloops import UnrollForLoops, _body_contains_continue_or_break

def _count_ops_s1(circuit, name):
    return sum((1 for inst in circuit.data if inst.operation.name == name))

def test_unroll_simple_forloop_with_parameter_s1_1():
    """A for-loop over {0,1,2} with rx(x) should unroll to 3 rx gates."""
    qr = QuantumRegister(1, 'q')
    body = QuantumCircuit(qr)
    x = Parameter('x')
    body.rx(x, 0)
    qc = QuantumCircuit(qr)
    qc.for_loop(range(3), None, body, [0], [])
    pass_ = UnrollForLoops()
    out = pass_(qc)
    out_circ = out
    assert _count_ops_s1(out_circ, 'rx') == 3
    assert not any((isinstance(inst.operation, ForLoopOp) for inst in out_circ.data))

def test_unroll_forloop_without_parameter_s1_2():
    """A for-loop with no loop parameter should still unroll len(indexset) times."""
    qr = QuantumRegister(1, 'q')
    body = QuantumCircuit(qr)
    body.x(0)
    qc = QuantumCircuit(qr)
    qc.for_loop(range(4), None, body, [0], [])
    out = UnrollForLoops()(qc)
    out_circ = out
    assert _count_ops_s1(out_circ, 'x') == 4

def test_unroll_nested_forloops_s1_3():
    """Nested for-loops should be fully unrolled."""
    qr = QuantumRegister(1, 'q')
    inner_body = QuantumCircuit(qr)
    inner_body.x(0)
    outer_body = QuantumCircuit(qr)
    outer_body.for_loop(range(2), None, inner_body, [0], [])
    qc = QuantumCircuit(qr)
    qc.for_loop(range(3), None, outer_body, [0], [])
    out = UnrollForLoops()(qc)
    out_circ = out
    assert _count_ops_s1(out_circ, 'x') == 6
    assert not any((isinstance(inst.operation, ForLoopOp) for inst in out_circ.data))

def test_max_target_depth_skips_large_loops_s1_4():
    """If max_target_depth is exceeded, the loop should not be unrolled."""
    qr = QuantumRegister(1, 'q')
    body = QuantumCircuit(qr)
    body.h(0)
    body.x(0)
    body.y(0)
    qc = QuantumCircuit(qr)
    qc.for_loop(range(5), None, body, [0], [])
    out = UnrollForLoops(max_target_depth=2)(qc)
    out_circ = out
    assert any((isinstance(inst.operation, ForLoopOp) for inst in out_circ.data))
    assert _count_ops_s1(out_circ, 'h') == 0

# === Segment 2 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit import ForLoopOp, ContinueLoopOp, BreakLoopOp, IfElseOp, Parameter
from qiskit.converters import circuit_to_dag, dag_to_circuit
from qiskit.transpiler.passes.utils.unroll_forloops import UnrollForLoops, _body_contains_continue_or_break

def _count_ops_s2(dag, name):
    return sum((1 for node in dag.op_nodes() if node.op.name == name))

def _op_names(dag):
    return [node.op.name for node in dag.op_nodes()]

def _make_simple_forloop_body(n_qubits=1, param_name='x', gate='rx'):
    """Body circuit with a single parameterized gate."""
    qr = QuantumRegister(n_qubits, 'q')
    body = QuantumCircuit(qr, name='body')
    p = Parameter(param_name)
    getattr(body, gate)(p, qr[0])
    return (body, p)

def test_qsc_r1_body_contains_continue_false_simple_s2_1():
    qr = QuantumRegister(1, 'q')
    body = QuantumCircuit(qr)
    body.rx(0.37, qr[0])
    assert _body_contains_continue_or_break(body) is False

def test_qsc_r1_unroll_simple_rx_loop_s2_2():
    qr = QuantumRegister(1, 'q')
    body, p = _make_simple_forloop_body(1, 'x', 'rx')
    qc = QuantumCircuit(qr)
    qc.for_loop(range(3), p, body, [qr[0]], [])
    dag = circuit_to_dag(qc)
    pass_ = UnrollForLoops()
    out = pass_.run(dag)
    assert _count_ops_s2(out, 'rx') == 3
    assert _count_ops_s2(out, 'for_loop') == 0

def test_qsc_r1_unroll_empty_indexset_s2_3():
    qr = QuantumRegister(1, 'q')
    body, p = _make_simple_forloop_body(1, 'x', 'rx')
    qc = QuantumCircuit(qr)
    qc.for_loop([], p, body, [qr[0]], [])
    dag = circuit_to_dag(qc)
    out = UnrollForLoops().run(dag)
    assert _count_ops_s2(out, 'rx') == 0
    assert _count_ops_s2(out, 'for_loop') == 0

def test_qsc_r1_unroll_no_loop_param_s2_4():
    qr = QuantumRegister(1, 'q')
    body = QuantumCircuit(qr)
    body.h(qr[0])
    qc = QuantumCircuit(qr)
    qc.for_loop(range(4), None, body, [qr[0]], [])
    dag = circuit_to_dag(qc)
    out = UnrollForLoops().run(dag)
    assert _count_ops_s2(out, 'h') == 4
    assert _count_ops_s2(out, 'for_loop') == 0

def test_qsc_r1_unroll_two_qubit_body_s2_5():
    qr = QuantumRegister(2, 'q')
    body = QuantumCircuit(qr)
    p = Parameter('x')
    body.rx(p, qr[0])
    body.cx(qr[0], qr[1])
    qc = QuantumCircuit(qr)
    qc.for_loop(range(3), p, body, [qr[0], qr[1]], [])
    dag = circuit_to_dag(qc)
    out = UnrollForLoops().run(dag)
    assert _count_ops_s2(out, 'rx') == 3
    assert _count_ops_s2(out, 'cx') == 3

def test_qsc_r1_unroll_max_target_depth_skips_s2_6():
    qr = QuantumRegister(1, 'q')
    body = QuantumCircuit(qr)
    p = Parameter('x')
    body.rx(p, qr[0])
    body.ry(p, qr[0])
    body.rz(p, qr[0])
    qc = QuantumCircuit(qr)
    qc.for_loop(range(5), p, body, [qr[0]], [])
    dag = circuit_to_dag(qc)
    out = UnrollForLoops(max_target_depth=4).run(dag)
    assert _count_ops_s2(out, 'for_loop') == 1

def test_qsc_r1_unroll_max_target_depth_allows_s2_7():
    qr = QuantumRegister(1, 'q')
    body = QuantumCircuit(qr)
    p = Parameter('x')
    body.rx(p, qr[0])
    qc = QuantumCircuit(qr)
    qc.for_loop(range(2), p, body, [qr[0]], [])
    dag = circuit_to_dag(qc)
    out = UnrollForLoops(max_target_depth=10).run(dag)
    assert _count_ops_s2(out, 'for_loop') == 0
    assert _count_ops_s2(out, 'rx') == 2

def test_qsc_r1_unroll_max_target_depth_negative_always_unrolls_s2_8():
    qr = QuantumRegister(1, 'q')
    body = QuantumCircuit(qr)
    p = Parameter('x')
    body.rx(p, qr[0])
    body.ry(p, qr[0])
    qc = QuantumCircuit(qr)
    qc.for_loop(range(10), p, body, [qr[0]], [])
    dag = circuit_to_dag(qc)
    out = UnrollForLoops(max_target_depth=-1).run(dag)
    assert _count_ops_s2(out, 'for_loop') == 0
    assert _count_ops_s2(out, 'rx') == 10

def test_qsc_r1_unroll_max_target_depth_zero_always_unrolls_s2_9():
    qr = QuantumRegister(1, 'q')
    body = QuantumCircuit(qr)
    p = Parameter('x')
    body.rx(p, qr[0])
    body.ry(p, qr[0])
    qc = QuantumCircuit(qr)
    qc.for_loop(range(10), p, body, [qr[0]], [])
    dag = circuit_to_dag(qc)
    out = UnrollForLoops(max_target_depth=0).run(dag)
    assert _count_ops_s2(out, 'for_loop') == 0
    assert _count_ops_s2(out, 'rx') == 10

def test_qsc_r1_unroll_multiple_forloops_s2_10():
    qr = QuantumRegister(1, 'q')
    body, p = _make_simple_forloop_body(1, 'x', 'rx')
    qc = QuantumCircuit(qr)
    qc.for_loop(range(2), p, body, [qr[0]], [])
    qc.for_loop(range(3), p, body, [qr[0]], [])
    dag = circuit_to_dag(qc)
    out = UnrollForLoops().run(dag)
    assert _count_ops_s2(out, 'for_loop') == 0
    assert _count_ops_s2(out, 'rx') == 5

def test_qsc_r1_unroll_nested_forloops_s2_11():
    qr = QuantumRegister(1, 'q')
    inner_body, p_inner = _make_simple_forloop_body(1, 'y', 'ry')
    outer_body = QuantumCircuit(qr)
    p_outer = Parameter('x')
    outer_body.rx(p_outer, qr[0])
    outer_body.for_loop(range(2), p_inner, inner_body, [qr[0]], [])
    qc = QuantumCircuit(qr)
    qc.for_loop(range(3), p_outer, outer_body, [qr[0]], [])
    dag = circuit_to_dag(qc)
    out = UnrollForLoops().run(dag)
    assert _count_ops_s2(out, 'for_loop') == 0
    assert _count_ops_s2(out, 'rx') == 3
    assert _count_ops_s2(out, 'ry') == 6

def test_qsc_r1_unroll_preserves_non_loop_ops_s2_12():
    qr = QuantumRegister(2, 'q')
    body, p = _make_simple_forloop_body(1, 'x', 'rx')
    qc = QuantumCircuit(qr)
    qc.h(qr[0])
    qc.cx(qr[0], qr[1])
    qc.for_loop(range(2), p, body, [qr[0]], [])
    qc.x(qr[1])
    dag = circuit_to_dag(qc)
    out = UnrollForLoops().run(dag)
    names = _op_names(out)
    assert names.count('h') == 1
    assert names.count('cx') == 1
    assert names.count('x') == 1
    assert names.count('rx') == 2

def test_qsc_r1_unroll_default_max_target_depth_s2_13():
    pass_ = UnrollForLoops()
    assert pass_.max_target_depth == -1

def test_qsc_r1_unroll_custom_max_target_depth_s2_14():
    pass_ = UnrollForLoops(max_target_depth=42)
    assert pass_.max_target_depth == 42

def test_qsc_r1_unroll_is_transformation_pass_s2_15():
    from qiskit.transpiler.basepasses import TransformationPass
    assert isinstance(UnrollForLoops(), TransformationPass)

def test_qsc_r1_unroll_idempotent_s2_16():
    qr = QuantumRegister(1, 'q')
    body, p = _make_simple_forloop_body(1, 'x', 'rx')
    qc = QuantumCircuit(qr)
    qc.for_loop(range(3), p, body, [qr[0]], [])
    dag = circuit_to_dag(qc)
    out1 = UnrollForLoops().run(dag)
    out2 = UnrollForLoops().run(out1)
    assert _count_ops_s2(out1, 'rx') == _count_ops_s2(out2, 'rx') == 3
    assert _count_ops_s2(out2, 'for_loop') == 0

def test_qsc_r1_unroll_dag_to_circuit_roundtrip_s2_17():
    qr = QuantumRegister(1, 'q')
    body, p = _make_simple_forloop_body(1, 'x', 'rx')
    qc = QuantumCircuit(qr)
    qc.for_loop(range(2), p, body, [qr[0]], [])
    dag = circuit_to_dag(qc)
    out = UnrollForLoops().run(dag)
    out_circ = dag_to_circuit(out)
    assert out_circ.count_ops().get('rx', 0) == 2
    assert out_circ.count_ops().get('for_loop', 0) == 0

def test_qsc_r1_unroll_preserves_barrier_s2_18():
    qr = QuantumRegister(2, 'q')
    body = QuantumCircuit(qr)
    p = Parameter('x')
    body.rx(p, qr[0])
    body.barrier(qr[0], qr[1])
    qc = QuantumCircuit(qr)
    qc.for_loop(range(2), p, body, [qr[0], qr[1]], [])
    dag = circuit_to_dag(qc)
    out = UnrollForLoops().run(dag)
    assert _count_ops_s2(out, 'barrier') == 2
    assert _count_ops_s2(out, 'rx') == 2

def test_qsc_r1_unroll_max_target_depth_exact_boundary_s2_19():
    qr = QuantumRegister(1, 'q')
    body = QuantumCircuit(qr)
    p = Parameter('x')
    body.rx(p, qr[0])
    body.ry(p, qr[0])
    qc = QuantumCircuit(qr)
    qc.for_loop(range(3), p, body, [qr[0]], [])
    dag = circuit_to_dag(qc)
    out = UnrollForLoops(max_target_depth=6).run(dag)
    assert _count_ops_s2(out, 'for_loop') == 0
    assert _count_ops_s2(out, 'rx') == 3

def test_qsc_r1_unroll_max_target_depth_just_below_s2_20():
    qr = QuantumRegister(1, 'q')
    body = QuantumCircuit(qr)
    p = Parameter('x')
    body.rx(p, qr[0])
    body.ry(p, qr[0])
    qc = QuantumCircuit(qr)
    qc.for_loop(range(3), p, body, [qr[0]], [])
    dag = circuit_to_dag(qc)
    out = UnrollForLoops(max_target_depth=5).run(dag)
    assert _count_ops_s2(out, 'for_loop') == 1

def test_qsc_r1_unroll_no_forloops_s2_21():
    qr = QuantumRegister(2, 'q')
    qc = QuantumCircuit(qr)
    qc.h(qr[0])
    qc.cx(qr[0], qr[1])
    qc.rz(0.37, qr[1])
    dag = circuit_to_dag(qc)
    out = UnrollForLoops().run(dag)
    assert _count_ops_s2(out, 'h') == 1
    assert _count_ops_s2(out, 'cx') == 1
    assert _count_ops_s2(out, 'rz') == 1
    assert _count_ops_s2(out, 'for_loop') == 0

def test_qsc_r1_unroll_large_indexset_s2_22():
    qr = QuantumRegister(1, 'q')
    body, p = _make_simple_forloop_body(1, 'x', 'rx')
    qc = QuantumCircuit(qr)
    qc.for_loop(range(10), p, body, [qr[0]], [])
    dag = circuit_to_dag(qc)
    out = UnrollForLoops().run(dag)
    assert _count_ops_s2(out, 'rx') == 10
    assert _count_ops_s2(out, 'for_loop') == 0

def test_qsc_r1_unroll_outer_global_phase_preserved_s2_23():
    qr = QuantumRegister(1, 'q')
    body, p = _make_simple_forloop_body(1, 'x', 'rx')
    qc = QuantumCircuit(qr)
    qc.global_phase = 0.25
    qc.for_loop(range(2), p, body, [qr[0]], [])
    dag = circuit_to_dag(qc)
    out = UnrollForLoops().run(dag)
    assert abs(float(out.global_phase) - 0.25) < 1e-12

def test_qsc_r1_unroll_returns_dag_s2_24():
    qr = QuantumRegister(1, 'q')
    body, p = _make_simple_forloop_body(1, 'x', 'rx')
    qc = QuantumCircuit(qr)
    qc.for_loop(range(2), p, body, [qr[0]], [])
    dag = circuit_to_dag(qc)
    out = UnrollForLoops().run(dag)
    assert out is dag

def test_qsc_r1_unroll_body_with_reset_s2_25():
    qr = QuantumRegister(1, 'q')
    body = QuantumCircuit(qr)
    p = Parameter('x')
    body.rx(p, qr[0])
    body.reset(qr[0])
    qc = QuantumCircuit(qr)
    qc.for_loop(range(2), p, body, [qr[0]], [])
    dag = circuit_to_dag(qc)
    out = UnrollForLoops().run(dag)
    assert _count_ops_s2(out, 'rx') == 2
    assert _count_ops_s2(out, 'reset') == 2
    assert _count_ops_s2(out, 'for_loop') == 0

# === Segment 3 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit import ForLoopOp, ContinueLoopOp, BreakLoopOp, IfElseOp, Parameter
from qiskit.converters import circuit_to_dag, dag_to_circuit
from qiskit.transpiler.passes.utils.unroll_forloops import UnrollForLoops, _body_contains_continue_or_break

def _count_ops_s3(dag, name):
    return sum((1 for node in dag.op_nodes() if node.op.name == name))

def _op_names_s3(dag):
    return [node.op.name for node in dag.op_nodes()]

def _make_simple_forloop_body_s3(n_qubits=1, param_name='x', gate='rx'):
    """Body circuit with a single parameterized gate."""
    qr = QuantumRegister(n_qubits, 'q')
    body = QuantumCircuit(qr, name='body')
    p = Parameter(param_name)
    getattr(body, gate)(p, qr[0])
    return (body, p)

def test_qsc_r1_body_contains_continue_true_direct_s3_1():
    qr = QuantumRegister(1, 'q')
    body = QuantumCircuit(qr)
    body.rx(0.37, qr[0])
    body.append(ContinueLoopOp(0, 0), [], [])
    assert _body_contains_continue_or_break(body) is True

def test_qsc_r1_body_contains_break_true_direct_s3_2():
    qr = QuantumRegister(1, 'q')
    body = QuantumCircuit(qr)
    body.append(BreakLoopOp(0, 0), [], [])
    assert _body_contains_continue_or_break(body) is True

# === Segment 4 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit import ForLoopOp, ContinueLoopOp, BreakLoopOp, IfElseOp, Parameter
from qiskit.converters import circuit_to_dag, dag_to_circuit
from qiskit.transpiler.passes.utils.unroll_forloops import UnrollForLoops, _body_contains_continue_or_break

def test_qsc_r2_body_contains_continue_or_break_plain_false_s4_1():
    """Plain circuit with no continue/break returns False."""
    qc = QuantumCircuit(1)
    qc.rx(0.37, 0)
    assert _body_contains_continue_or_break(qc) is False

def test_qsc_r2_run_no_forloop_identity_s4_2():
    """DAG with no for-loops is returned unchanged in structure."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    qc.rz(0.37, 1)
    dag = circuit_to_dag(qc)
    result = UnrollForLoops().run(dag)
    assert len(list(result.op_nodes(ForLoopOp))) == 0
    names = sorted((n.op.name for n in result.op_nodes()))
    assert names == ['cx', 'h', 'rz']

# === Segment 5 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit import ForLoopOp, ContinueLoopOp, BreakLoopOp, IfElseOp, Parameter
from qiskit.converters import circuit_to_dag, dag_to_circuit
from qiskit.transpiler.passes.utils.unroll_forloops import UnrollForLoops, _body_contains_continue_or_break

def test_qsc_r2_body_contains_continue_direct_s5_1():
    """Direct ContinueLoopOp returns True."""
    qc = QuantumCircuit(1)
    qc.append(ContinueLoopOp(0, 0), [])
    assert _body_contains_continue_or_break(qc) is True

def test_qsc_r2_body_contains_break_direct_s5_2():
    """Direct BreakLoopOp returns True."""
    qc = QuantumCircuit(1)
    qc.append(BreakLoopOp(0, 0), [])
    assert _body_contains_continue_or_break(qc) is True
