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

def _run_pass(circuit, max_target_depth=-1):
    dag = circuit_to_dag(circuit)
    pass_ = UnrollForLoops(max_target_depth=max_target_depth)
    out_dag = pass_.run(dag)
    return dag_to_circuit(out_dag)

def _count_ops_s2(circuit, name):
    return sum((1 for inst in circuit.data if inst.operation.name == name))

def test_fceg_r1_no_forloop_identity_s2_1():
    """[O4] circuit without for-loops is unchanged structurally."""
    qr = QuantumRegister(2, 'q')
    qc = QuantumCircuit(qr)
    qc.h(qr[0])
    qc.cx(qr[0], qr[1])
    qc.rz(0.37, qr[1])
    out = _run_pass(qc)
    assert _count_ops_s2(out, 'h') == 1
    assert _count_ops_s2(out, 'cx') == 1
    assert _count_ops_s2(out, 'rz') == 1
    assert _count_ops_s2(out, 'for_loop') == 0

# === Segment 3 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit import ForLoopOp, ContinueLoopOp, BreakLoopOp, IfElseOp, Parameter
from qiskit.converters import circuit_to_dag, dag_to_circuit
from qiskit.transpiler.passes.utils.unroll_forloops import UnrollForLoops, _body_contains_continue_or_break

def _run_pass_s3(circuit, max_target_depth=-1):
    dag = circuit_to_dag(circuit)
    pass_ = UnrollForLoops(max_target_depth=max_target_depth)
    out_dag = pass_.run(dag)
    return dag_to_circuit(out_dag)

def _count_ops_s3(circuit, name):
    return sum((1 for inst in circuit.data if inst.operation.name == name))

def test_fceg_r1_simple_unroll_exact_count_s3_1():
    """[I6] phase-rich body, [O1] exact op count after unroll."""
    qr = QuantumRegister(1, 'q')
    body = QuantumCircuit(qr)
    body.rx(0.37, qr[0])
    body.ry(0.73, qr[0])
    loop = QuantumCircuit(qr)
    loop.for_loop(range(3), None, body, [qr[0]], [])
    out = _run_pass_s3(loop)
    assert _count_ops_s3(out, 'rx') == 3
    assert _count_ops_s3(out, 'ry') == 3
    assert _count_ops_s3(out, 'for_loop') == 0

def test_fceg_r1_continue_blocks_unroll_s3_2():
    """[O4] contract: continue prevents unrolling."""
    qr = QuantumRegister(1, 'q')
    body = QuantumCircuit(qr)
    body.rx(0.37, qr[0])
    body.append(ContinueLoopOp(0, 0), [], [])
    loop = QuantumCircuit(qr)
    loop.for_loop(range(3), None, body, [qr[0]], [])
    out = _run_pass_s3(loop)
    assert _count_ops_s3(out, 'for_loop') == 1
    assert _count_ops_s3(out, 'rx') == 0

def test_fceg_r1_break_blocks_unroll_s3_3():
    """[O4] contract: break prevents unrolling."""
    qr = QuantumRegister(1, 'q')
    body = QuantumCircuit(qr)
    body.ry(0.73, qr[0])
    body.append(BreakLoopOp(0, 0), [], [])
    loop = QuantumCircuit(qr)
    loop.for_loop(range(2), None, body, [qr[0]], [])
    out = _run_pass_s3(loop)
    assert _count_ops_s3(out, 'for_loop') == 1
    assert _count_ops_s3(out, 'ry') == 0

def test_fceg_r1_nested_ifelse_continue_detected_s3_4():
    """[O4] nested IfElse containing continue is detected."""
    qr = QuantumRegister(1, 'q')
    cr = ClassicalRegister(1, 'c')
    inner = QuantumCircuit(qr, cr)
    inner.append(ContinueLoopOp(0, 0), [], [])
    body = QuantumCircuit(qr, cr)
    body.rx(0.37, qr[0])
    body.if_else((cr[0], 1), inner, None, [qr[0]], [cr[0]])
    assert _body_contains_continue_or_break(body) is True
    loop = QuantumCircuit(qr, cr)
    loop.for_loop(range(2), None, body, [qr[0]], [cr[0]])
    out = _run_pass_s3(loop)
    assert _count_ops_s3(out, 'for_loop') == 1

def test_fceg_r1_max_target_depth_skips_s3_5():
    """[O4] max_target_depth contract: skip when too deep."""
    qr = QuantumRegister(1, 'q')
    body = QuantumCircuit(qr)
    body.rx(0.37, qr[0])
    body.ry(0.73, qr[0])
    body.rz(0.11, qr[0])
    loop = QuantumCircuit(qr)
    loop.for_loop(range(4), None, body, [qr[0]], [])
    out = _run_pass_s3(loop, max_target_depth=5)
    assert _count_ops_s3(out, 'for_loop') == 1
    assert _count_ops_s3(out, 'rx') == 0

# === Segment 4 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit import ForLoopOp, ContinueLoopOp, BreakLoopOp, IfElseOp, Parameter
from qiskit.converters import circuit_to_dag, dag_to_circuit
from qiskit.transpiler.passes.utils.unroll_forloops import UnrollForLoops, _body_contains_continue_or_break

def _count_ops_s4(dag, name):
    return sum((1 for node in dag.op_nodes() if node.op.name == name))

def _make_forloop_circuit(indexset, body_builder, loop_param=None):
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    body = body_builder(qr, loop_param)
    qc.append(ForLoopOp(indexset, loop_param, body), qr, cr)
    return qc

def test_fceg_r2_basic_unroll_count_s4_1():
    """Differential: unrolled op count equals len(indexset) * body op count."""
    qr = QuantumRegister(1, 'q')
    body = QuantumCircuit(qr)
    body.rx(0.37, qr[0])
    body.ry(0.73, qr[0])
    qc = QuantumCircuit(qr)
    qc.append(ForLoopOp(range(4), None, body), qr, [])
    dag = circuit_to_dag(qc)
    out = UnrollForLoops().run(dag)
    assert _count_ops_s4(out, 'rx') == 4
    assert _count_ops_s4(out, 'ry') == 4
    assert _count_ops_s4(out, 'for_loop') == 0

def test_fceg_r2_max_target_depth_boundary_s4_2():
    """Boundary: max_target_depth == len(indexset)*depth should still unroll (strict <)."""
    qr = QuantumRegister(1, 'q')
    body = QuantumCircuit(qr)
    body.rx(0.37, qr[0])
    body.ry(0.73, qr[0])
    indexset = [0, 1, 2]
    qc = QuantumCircuit(qr)
    qc.append(ForLoopOp(indexset, None, body), qr, [])
    dag = circuit_to_dag(qc)
    out = UnrollForLoops(max_target_depth=6).run(dag)
    assert _count_ops_s4(out, 'rx') == 3
    assert _count_ops_s4(out, 'ry') == 3
    dag2 = circuit_to_dag(qc)
    out2 = UnrollForLoops(max_target_depth=5).run(dag2)
    assert _count_ops_s4(out2, 'for_loop') == 1

def test_fceg_r2_no_forloop_identity_s4_3():
    """DAG without for-loops should be returned unchanged (op count preserved)."""
    qr = QuantumRegister(2, 'q')
    qc = QuantumCircuit(qr)
    qc.h(0)
    qc.cx(0, 1)
    qc.rz(0.37, 1)
    dag = circuit_to_dag(qc)
    out = UnrollForLoops().run(dag)
    assert _count_ops_s4(out, 'h') == 1
    assert _count_ops_s4(out, 'cx') == 1
    assert _count_ops_s4(out, 'rz') == 1

# === Segment 5 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit import ForLoopOp, ContinueLoopOp, BreakLoopOp, IfElseOp, Parameter
from qiskit.converters import circuit_to_dag, dag_to_circuit
from qiskit.transpiler.passes.utils.unroll_forloops import UnrollForLoops, _body_contains_continue_or_break

def _count_ops_s5(dag, name):
    return sum((1 for node in dag.op_nodes() if node.op.name == name))

def test_fceg_r2_continue_break_skipped_s5_1():
    """Continue/Break in body must prevent unrolling."""
    qr = QuantumRegister(1, 'q')
    body = QuantumCircuit(qr)
    body.rx(0.37, qr[0])
    body.append(ContinueLoopOp(0, 0), [], [])
    qc = QuantumCircuit(qr)
    qc.append(ForLoopOp(range(3), None, body), qr, [])
    dag = circuit_to_dag(qc)
    out = UnrollForLoops().run(dag)
    assert _count_ops_s5(out, 'for_loop') == 1
    assert _count_ops_s5(out, 'rx') == 0
    body2 = QuantumCircuit(qr)
    body2.ry(0.73, qr[0])
    body2.append(BreakLoopOp(0, 0), [], [])
    qc2 = QuantumCircuit(qr)
    qc2.append(ForLoopOp(range(3), None, body2), qr, [])
    out2 = UnrollForLoops().run(circuit_to_dag(qc2))
    assert _count_ops_s5(out2, 'for_loop') == 1

def test_fceg_r2_asymmetric_qubit_body_s5_2():
    """Qubit-asymmetric body: unrolled ops must target correct qubits."""
    qr = QuantumRegister(2, 'q')
    body = QuantumCircuit(qr)
    body.cx(0, 1)
    body.rz(0.37, 1)
    qc = QuantumCircuit(qr)
    qc.append(ForLoopOp(range(3), None, body), qr, [])
    dag = circuit_to_dag(qc)
    out = UnrollForLoops().run(dag)
    assert _count_ops_s5(out, 'cx') == 3
    assert _count_ops_s5(out, 'rz') == 3
    for node in out.op_nodes():
        if node.op.name == 'cx':
            assert node.qargs[0]._index == 0
            assert node.qargs[1]._index == 1
        if node.op.name == 'rz':
            assert node.qargs[0]._index == 1
