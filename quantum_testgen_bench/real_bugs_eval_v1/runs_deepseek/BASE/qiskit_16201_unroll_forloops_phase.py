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
