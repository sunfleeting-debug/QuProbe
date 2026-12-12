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

def _make_simple_forloop_body():
    """Body: rx(loop_param) on qubit 0."""
    qr = QuantumRegister(1, 'q')
    body = QuantumCircuit(qr)
    param = Parameter('x')
    body.rx(param, 0)
    return (body, param)

def test_qsc_r1_body_contains_continue_or_break_plain_false_s2_1():
    qr = QuantumRegister(1, 'q')
    body = QuantumCircuit(qr)
    body.rx(0.37, 0)
    body.h(0)
    assert _body_contains_continue_or_break(body) is False

def test_qsc_r1_unroll_simple_forloop_exact_count_s2_2():
    qr = QuantumRegister(1, 'q')
    qc = QuantumCircuit(qr)
    body, param = _make_simple_forloop_body()
    qc.append(ForLoopOp(range(3), param, body), [0], [])
    dag = circuit_to_dag(qc)
    out = UnrollForLoops().run(dag)
    assert _count_ops_s2(out, 'rx') == 3
    assert _count_ops_s2(out, 'for_loop') == 0

def test_qsc_r1_unroll_empty_indexset_s2_3():
    qr = QuantumRegister(1, 'q')
    qc = QuantumCircuit(qr)
    body, param = _make_simple_forloop_body()
    qc.append(ForLoopOp([], param, body), [0], [])
    dag = circuit_to_dag(qc)
    out = UnrollForLoops().run(dag)
    assert _count_ops_s2(out, 'rx') == 0
    assert _count_ops_s2(out, 'for_loop') == 0

def test_qsc_r1_unroll_no_loop_param_s2_4():
    """When loop_param is None, body is used as-is for each index."""
    qr = QuantumRegister(1, 'q')
    qc = QuantumCircuit(qr)
    body = QuantumCircuit(qr)
    body.h(0)
    qc.append(ForLoopOp(range(4), None, body), [0], [])
    dag = circuit_to_dag(qc)
    out = UnrollForLoops().run(dag)
    assert _count_ops_s2(out, 'h') == 4

def test_qsc_r1_unroll_max_target_depth_skips_s2_5():
    """max_target_depth positive and smaller than len(indexset)*body.depth() -> skip."""
    qr = QuantumRegister(1, 'q')
    qc = QuantumCircuit(qr)
    body, param = _make_simple_forloop_body()
    qc.append(ForLoopOp(range(5), param, body), [0], [])
    dag = circuit_to_dag(qc)
    out = UnrollForLoops(max_target_depth=2).run(dag)
    assert _count_ops_s2(out, 'for_loop') == 1
    assert _count_ops_s2(out, 'rx') == 0

def test_qsc_r1_unroll_max_target_depth_allows_s2_6():
    qr = QuantumRegister(1, 'q')
    qc = QuantumCircuit(qr)
    body, param = _make_simple_forloop_body()
    qc.append(ForLoopOp(range(2), param, body), [0], [])
    dag = circuit_to_dag(qc)
    out = UnrollForLoops(max_target_depth=10).run(dag)
    assert _count_ops_s2(out, 'for_loop') == 0
    assert _count_ops_s2(out, 'rx') == 2

def test_qsc_r1_unroll_max_target_depth_zero_means_unlimited_s2_7():
    qr = QuantumRegister(1, 'q')
    qc = QuantumCircuit(qr)
    body, param = _make_simple_forloop_body()
    qc.append(ForLoopOp(range(3), param, body), [0], [])
    dag = circuit_to_dag(qc)
    out = UnrollForLoops(max_target_depth=0).run(dag)
    assert _count_ops_s2(out, 'for_loop') == 0
    assert _count_ops_s2(out, 'rx') == 3

def test_qsc_r1_unroll_max_target_depth_negative_means_unlimited_s2_8():
    qr = QuantumRegister(1, 'q')
    qc = QuantumCircuit(qr)
    body, param = _make_simple_forloop_body()
    qc.append(ForLoopOp(range(3), param, body), [0], [])
    dag = circuit_to_dag(qc)
    out = UnrollForLoops(max_target_depth=-1).run(dag)
    assert _count_ops_s2(out, 'for_loop') == 0
    assert _count_ops_s2(out, 'rx') == 3

def test_qsc_r1_unroll_multiple_forloops_s2_9():
    qr = QuantumRegister(2, 'q')
    qc = QuantumCircuit(qr)
    body1 = QuantumCircuit(qr)
    p1 = Parameter('a')
    body1.rx(p1, 0)
    body2 = QuantumCircuit(qr)
    p2 = Parameter('b')
    body2.ry(p2, 1)
    qc.append(ForLoopOp(range(2), p1, body1), [0, 1], [])
    qc.append(ForLoopOp(range(3), p2, body2), [0, 1], [])
    dag = circuit_to_dag(qc)
    out = UnrollForLoops().run(dag)
    assert _count_ops_s2(out, 'rx') == 2
    assert _count_ops_s2(out, 'ry') == 3
    assert _count_ops_s2(out, 'for_loop') == 0

def test_qsc_r1_unroll_nested_forloops_s2_10():
    qr = QuantumRegister(1, 'q')
    qc = QuantumCircuit(qr)
    inner_body = QuantumCircuit(qr)
    p_inner = Parameter('y')
    inner_body.rx(p_inner, 0)
    outer_body = QuantumCircuit(qr)
    p_outer = Parameter('x')
    outer_body.append(ForLoopOp(range(2), p_inner, inner_body), [0], [])
    outer_body.rz(p_outer, 0)
    qc.append(ForLoopOp(range(3), p_outer, outer_body), [0], [])
    dag = circuit_to_dag(qc)
    out = UnrollForLoops().run(dag)
    assert _count_ops_s2(out, 'for_loop') == 0
    assert _count_ops_s2(out, 'rx') == 6
    assert _count_ops_s2(out, 'rz') == 3

def test_qsc_r1_unroll_preserves_qubit_mapping_s2_11():
    qr = QuantumRegister(3, 'q')
    qc = QuantumCircuit(qr)
    body = QuantumCircuit(qr)
    p = Parameter('x')
    body.cx(0, 2)
    body.rx(p, 1)
    qc.append(ForLoopOp(range(2), p, body), [0, 1, 2], [])
    dag = circuit_to_dag(qc)
    out = UnrollForLoops().run(dag)
    assert _count_ops_s2(out, 'cx') == 2
    assert _count_ops_s2(out, 'rx') == 2
    for node in out.op_nodes():
        if node.op.name == 'cx':
            qargs = [out.find_bit(q).index for q in node.qargs]
            assert qargs == [0, 2]

def test_qsc_r1_unroll_no_forloop_is_noop_s2_12():
    qr = QuantumRegister(2, 'q')
    qc = QuantumCircuit(qr)
    qc.h(0)
    qc.cx(0, 1)
    qc.rz(0.37, 1)
    dag = circuit_to_dag(qc)
    out = UnrollForLoops().run(dag)
    assert _count_ops_s2(out, 'h') == 1
    assert _count_ops_s2(out, 'cx') == 1
    assert _count_ops_s2(out, 'rz') == 1

def test_qsc_r1_unroll_idempotent_s2_13():
    qr = QuantumRegister(1, 'q')
    qc = QuantumCircuit(qr)
    body, param = _make_simple_forloop_body()
    qc.append(ForLoopOp(range(3), param, body), [0], [])
    dag = circuit_to_dag(qc)
    out1 = UnrollForLoops().run(dag)
    out2 = UnrollForLoops().run(out1)
    assert _count_ops_s2(out2, 'rx') == 3
    assert _count_ops_s2(out2, 'for_loop') == 0

def test_qsc_r1_unroll_max_target_depth_exact_boundary_s2_14():
    qr = QuantumRegister(1, 'q')
    qc = QuantumCircuit(qr)
    body, param = _make_simple_forloop_body()
    qc.append(ForLoopOp(range(3), param, body), [0], [])
    dag = circuit_to_dag(qc)
    out = UnrollForLoops(max_target_depth=3).run(dag)
    assert _count_ops_s2(out, 'for_loop') == 0
    assert _count_ops_s2(out, 'rx') == 3

def test_qsc_r1_unroll_max_target_depth_just_below_s2_15():
    qr = QuantumRegister(1, 'q')
    qc = QuantumCircuit(qr)
    body, param = _make_simple_forloop_body()
    qc.append(ForLoopOp(range(3), param, body), [0], [])
    dag = circuit_to_dag(qc)
    out = UnrollForLoops(max_target_depth=2).run(dag)
    assert _count_ops_s2(out, 'for_loop') == 1

def test_qsc_r1_constructor_default_max_target_depth_s2_16():
    p = UnrollForLoops()
    assert p.max_target_depth == -1

def test_qsc_r1_constructor_custom_max_target_depth_s2_17():
    p = UnrollForLoops(max_target_depth=7)
    assert p.max_target_depth == 7

def test_qsc_r1_run_returns_dag_s2_18():
    qr = QuantumRegister(1, 'q')
    qc = QuantumCircuit(qr)
    qc.h(0)
    dag = circuit_to_dag(qc)
    out = UnrollForLoops().run(dag)
    assert out is dag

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

def test_qsc_r2_body_plain_circuit_false_s3_1():
    """Plain circuit with no control flow -> False."""
    qr = QuantumRegister(1, 'q')
    body = QuantumCircuit(qr)
    body.rx(0.37, 0)
    assert _body_contains_continue_or_break(body) is False

def test_qsc_r2_run_no_forloop_identity_s3_2():
    """DAG with no for-loops is returned unchanged (op names preserved)."""
    qr = QuantumRegister(2, 'q')
    qc = QuantumCircuit(qr)
    qc.h(0)
    qc.cx(0, 1)
    qc.rz(0.37, 1)
    dag = circuit_to_dag(qc)
    before = _op_names_s3(dag)
    result = UnrollForLoops().run(dag)
    after = _op_names_s3(result)
    assert before == after
    assert _count_ops_s3(result, 'for_loop') == 0

# === Segment 4 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit import ForLoopOp, ContinueLoopOp, BreakLoopOp, IfElseOp, Parameter
from qiskit.converters import circuit_to_dag, dag_to_circuit
from qiskit.transpiler.passes.utils.unroll_forloops import UnrollForLoops, _body_contains_continue_or_break

def _count_ops_s4(dag, name):
    return sum((1 for node in dag.op_nodes() if node.op.name == name))

def _op_names_s4(dag):
    return [node.op.name for node in dag.op_nodes()]

def test_qsc_r2_body_contains_continue_direct_s4_1():
    """Line 77: direct ContinueLoopOp in body -> True."""
    qr = QuantumRegister(1, 'q')
    body = QuantumCircuit(qr)
    body.append(ContinueLoopOp(0, 0), [], [])
    assert _body_contains_continue_or_break(body) is True

def test_qsc_r2_body_contains_break_direct_s4_2():
    """Line 77: direct BreakLoopOp in body -> True."""
    qr = QuantumRegister(1, 'q')
    body = QuantumCircuit(qr)
    body.append(BreakLoopOp(0, 0), [], [])
    assert _body_contains_continue_or_break(body) is True
