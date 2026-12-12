# === Segment 0 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit, QuantumRegister
from qiskit.circuit import AnnotatedOperation, Gate, Instruction, Parameter, EquivalenceLibrary
from qiskit.circuit.annotated_operation import InverseModifier, ControlModifier, PowerModifier, _canonicalize_modifiers
from qiskit.circuit.library import XGate, HGate, SGate, TGate, CXGate, CZGate, RZGate
from qiskit.converters import circuit_to_dag, dag_to_circuit
from qiskit.quantum_info import Operator
from qiskit.transpiler.passes.optimization.optimize_annotated import OptimizeAnnotated
from qiskit.transpiler.exceptions import TranspilerError

def _op_equiv(circ1, circ2, atol=1e-08):
    """Check that two circuits implement the same unitary up to global phase."""
    op1 = Operator(circ1)
    op2 = Operator(circ2)
    return op1.equiv(op2, atol=atol)

def test_init_defaults_top_level_only_s0_1():
    """With no target/basis_gates, pass is top-level only."""
    pass_ = OptimizeAnnotated()
    assert pass_._target is None
    assert pass_._equiv_lib is None
    assert pass_._basis_gates is None
    assert pass_._do_conjugate_reduction is True
    assert pass_._top_level_only is True

def test_init_with_basis_gates_not_top_level_only_s0_2():
    pass_ = OptimizeAnnotated(basis_gates=['x', 'cx'])
    assert pass_._top_level_only is False
    assert pass_._basis_gates == ['x', 'cx']
    assert 'measure' in pass_._device_insts
    assert 'x' in pass_._device_insts
    assert 'cx' in pass_._device_insts

def test_init_recurse_false_forces_top_level_only_s0_3():
    pass_ = OptimizeAnnotated(basis_gates=['x'], recurse=False)
    assert pass_._top_level_only is True

def test_init_do_conjugate_reduction_flag_s0_4():
    pass_ = OptimizeAnnotated(basis_gates=['x'], do_conjugate_reduction=False)
    assert pass_._do_conjugate_reduction is False

def test_canonicalize_removes_empty_modifiers_s0_5():
    """AnnotatedOperation with modifiers that cancel should be replaced by base op."""
    qc = QuantumCircuit(1)
    ann = AnnotatedOperation(XGate(), [InverseModifier(), InverseModifier()])
    qc.append(ann, [0])
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    new_dag, did = pass_._canonicalize(dag)
    assert did is True
    ops = list(new_dag.op_nodes())
    assert len(ops) == 1
    assert ops[0].op.name == 'x'

def test_canonicalize_flattens_nested_annotated_s0_6():
    """Nested AnnotatedOperations should be flattened into a single one."""
    qc = QuantumCircuit(1)
    inner = AnnotatedOperation(XGate(), [InverseModifier()])
    outer = AnnotatedOperation(inner, [InverseModifier()])
    qc.append(outer, [0])
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    new_dag, did = pass_._canonicalize(dag)
    assert did is True
    ops = list(new_dag.op_nodes())
    assert len(ops) == 1
    assert ops[0].op.name == 'x'

def test_canonicalize_keeps_nonempty_modifiers_s0_7():
    qc = QuantumCircuit(1)
    ann = AnnotatedOperation(XGate(), [InverseModifier()])
    qc.append(ann, [0])
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    new_dag, did = pass_._canonicalize(dag)
    assert did is True
    ops = list(new_dag.op_nodes())
    assert len(ops) == 1
    assert isinstance(ops[0].op, AnnotatedOperation)
    assert ops[0].op.base_op.name == 'x'
    assert len(ops[0].op.modifiers) == 1

def test_canonicalize_no_annotated_returns_false_s0_8():
    qc = QuantumCircuit(1)
    qc.x(0)
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    new_dag, did = pass_._canonicalize(dag)
    assert did is False

def test_run_no_annotated_returns_same_dag_s0_9():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    out = pass_.run(dag)
    assert out is dag

def test_run_canonicalizes_top_level_annotated_s0_10():
    qc = QuantumCircuit(1)
    ann = AnnotatedOperation(XGate(), [InverseModifier(), InverseModifier()])
    qc.append(ann, [0])
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    out = pass_.run(dag)
    ops = list(out.op_nodes())
    assert len(ops) == 1
    assert ops[0].op.name == 'x'

def test_run_preserves_unitary_after_canonicalization_s0_11():
    qc = QuantumCircuit(1)
    ann = AnnotatedOperation(SGate(), [InverseModifier()])
    qc.append(ann, [0])
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    out = pass_.run(dag)
    expected = QuantumCircuit(1)
    expected.sdg(0)
    assert _op_equiv(dag_to_circuit(out), expected)

def test_conjugate_decomposition_simple_s0_12():
    """Circuit X H X should decompose into front=X, back=X, middle=H."""
    qc = QuantumCircuit(1)
    qc.x(0)
    qc.h(0)
    qc.x(0)
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    result = pass_._conjugate_decomposition(dag)
    assert result is not None
    front, middle, back = result
    front_ops = [n.op.name for n in front.op_nodes()]
    back_ops = [n.op.name for n in back.op_nodes()]
    middle_ops = [n.op.name for n in middle.op_nodes()]
    assert front_ops == ['x']
    assert back_ops == ['x']
    assert middle_ops == ['h']

def test_conjugate_decomposition_no_match_returns_none_s0_13():
    qc = QuantumCircuit(1)
    qc.h(0)
    qc.s(0)
    qc.t(0)
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    result = pass_._conjugate_decomposition(dag)
    assert result is None

def test_conjugate_decomposition_empty_circuit_returns_none_s0_14():
    qc = QuantumCircuit(1)
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    result = pass_._conjugate_decomposition(dag)
    assert result is None

def test_conjugate_decomposition_two_qubit_s0_15():
    """CX (H⊗H) CX should decompose with front=CX, back=CX, middle=H⊗H."""
    qc = QuantumCircuit(2)
    qc.cx(0, 1)
    qc.h(0)
    qc.h(1)
    qc.cx(0, 1)
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    result = pass_._conjugate_decomposition(dag)
    assert result is not None
    front, middle, back = result
    assert len(list(front.op_nodes())) == 1
    assert len(list(back.op_nodes())) == 1
    assert len(list(middle.op_nodes())) == 2

def test_conjugate_reduce_op_structure_s0_16():
    """Build a base op with definition X H X, then reduce an annotated version."""
    base = QuantumCircuit(1, name='base')
    base.x(0)
    base.h(0)
    base.x(0)
    base_gate = base.to_gate()
    ann = AnnotatedOperation(base_gate, [InverseModifier()])
    base_dag = circuit_to_dag(base_gate.definition, copy_operations=False)
    pass_ = OptimizeAnnotated()
    decomp = pass_._conjugate_decomposition(base_dag)
    assert decomp is not None
    new_op = pass_._conjugate_reduce_op(ann, decomp)
    assert new_op.name == 'optimized'
    assert new_op.num_qubits == 1
    defn = new_op.definition
    assert defn is not None
    ann_ops = [inst for inst in defn.data if isinstance(inst.operation, AnnotatedOperation)]
    assert len(ann_ops) == 1

def test_skip_definition_with_basis_gates_s0_17():
    pass_ = OptimizeAnnotated(basis_gates=['x', 'cx'])
    assert pass_._skip_definition(XGate()) is True
    assert pass_._skip_definition(HGate()) is False

def test_skip_definition_with_equiv_lib_s0_18():
    eq_lib = EquivalenceLibrary()
    qc = QuantumCircuit(1)
    qc.h(0)
    eq_lib.add_equivalence(HGate(), qc)
    pass_ = OptimizeAnnotated(equivalence_library=eq_lib, basis_gates=['x'])
    assert pass_._skip_definition(HGate()) is True
    assert pass_._skip_definition(XGate()) is True

def test_skip_definition_open_controlled_gate_s0_19():
    """Open-controlled gates should not be skipped even if in basis gates."""
    from qiskit.circuit.library import CXGate
    open_cx = CXGate().control(1, ctrl_state=0)
    pass_ = OptimizeAnnotated(basis_gates=['cx'])
    assert pass_._skip_definition(open_cx) is False

def test_recursively_process_definitions_optimizes_inner_s0_20():
    """A gate whose definition contains a cancellable annotated op should be optimized."""
    inner_qc = QuantumCircuit(1, name='inner')
    ann = AnnotatedOperation(XGate(), [InverseModifier(), InverseModifier()])
    inner_qc.append(ann, [0])
    gate = inner_qc.to_gate()
    pass_ = OptimizeAnnotated(basis_gates=['x', 'h', 'cx'])
    opt = pass_._recursively_process_definitions(gate)
    assert opt is True
    defn_ops = [inst.operation.name for inst in gate.definition.data]
    assert defn_ops == ['x']

def test_recursively_process_definitions_annotated_op_s0_21():
    """AnnotatedOperation wrapping a gate with optimizable definition."""
    inner_qc = QuantumCircuit(1, name='inner')
    ann = AnnotatedOperation(XGate(), [InverseModifier(), InverseModifier()])
    inner_qc.append(ann, [0])
    gate = inner_qc.to_gate()
    ann_op = AnnotatedOperation(gate, [InverseModifier()])
    pass_ = OptimizeAnnotated(basis_gates=['x', 'h', 'cx'])
    opt = pass_._recursively_process_definitions(ann_op)
    assert opt is True

def test_recursively_process_definitions_no_definition_raises_s0_22():
    """An op with no definition should raise TranspilerError."""

    class NoDefOp(Instruction):

        def __init__(self):
            super().__init__('nodef', 1, 0, [])
    op = NoDefOp()
    pass_ = OptimizeAnnotated(basis_gates=['x'])
    with pytest.raises(TranspilerError):
        pass_._recursively_process_definitions(op)

def test_recurse_no_change_returns_false_s0_23():
    qc = QuantumCircuit(1)
    qc.x(0)
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated(basis_gates=['x'])
    new_dag, did = pass_._recurse(dag)
    assert did is False

def test_conjugate_reduction_optimizes_annotated_s0_24():
    """AnnotatedOperation whose base has X H X definition should be reduced."""
    base_qc = QuantumCircuit(1, name='base')
    base_qc.x(0)
    base_qc.h(0)
    base_qc.x(0)
    base_gate = base_qc.to_gate()
    ann = AnnotatedOperation(base_gate, [InverseModifier()])
    qc = QuantumCircuit(1)
    qc.append(ann, [0])
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated(basis_gates=['x', 'h', 'cx'])
    new_dag, did = pass_._conjugate_reduction(dag)
    assert did is True
    ops = list(new_dag.op_nodes())
    assert len(ops) == 1
    assert ops[0].op.name == 'optimized'

def test_conjugate_reduction_no_match_returns_false_s0_25():
    base_qc = QuantumCircuit(1, name='base')
    base_qc.h(0)
    base_qc.s(0)
    base_gate = base_qc.to_gate()
    ann = AnnotatedOperation(base_gate, [InverseModifier()])
    qc = QuantumCircuit(1)
    qc.append(ann, [0])
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated(basis_gates=['x', 'h', 'cx'])
    new_dag, did = pass_._conjugate_reduction(dag)
    assert did is False

def test_full_run_with_recursion_and_conjugate_reduction_s0_26():
    """End-to-end: annotated op with X H X base should be reduced."""
    base_qc = QuantumCircuit(1, name='base')
    base_qc.x(0)
    base_qc.h(0)
    base_qc.x(0)
    base_gate = base_qc.to_gate()
    ann = AnnotatedOperation(base_gate, [InverseModifier()])
    qc = QuantumCircuit(1)
    qc.append(ann, [0])
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated(basis_gates=['x', 'h', 'cx'])
    out = pass_.run(dag)
    ops = list(out.op_nodes())
    assert len(ops) == 1
    assert ops[0].op.name == 'optimized'

def test_full_run_preserves_unitary_s0_27():
    """The optimized circuit should be unitarily equivalent to the original."""
    base_qc = QuantumCircuit(1, name='base')
    base_qc.x(0)
    base_qc.h(0)
    base_qc.x(0)
    base_gate = base_qc.to_gate()
    ann = AnnotatedOperation(base_gate, [InverseModifier()])
    qc = QuantumCircuit(1)
    qc.append(ann, [0])
    original = qc.copy()
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated(basis_gates=['x', 'h', 'cx'])
    out = pass_.run(dag)
    out_circ = dag_to_circuit(out)
    assert _op_equiv(original, out_circ)

def test_full_run_control_flow_recurse_s0_28():
    """Control flow blocks should be recursed into."""
    inner = QuantumCircuit(1, name='inner')
    ann = AnnotatedOperation(XGate(), [InverseModifier(), InverseModifier()])
    inner.append(ann, [0])
    qc = QuantumCircuit(2, 1)
    qc.h(0)
    qc.if_test((qc.clbits[0], 1), inner, [1], [])
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    out = pass_.run(dag)
    for node in out.op_nodes():
        if hasattr(node.op, 'blocks'):
            for block in node.op.blocks:
                block_ops = [inst.operation.name for inst in block.data]
                assert 'annotated' not in block_ops

def test_full_run_top_level_only_skips_recursion_s0_29():
    """With no basis gates, recursion should not happen."""
    inner_qc = QuantumCircuit(1, name='inner')
    ann = AnnotatedOperation(XGate(), [InverseModifier(), InverseModifier()])
    inner_qc.append(ann, [0])
    gate = inner_qc.to_gate()
    qc = QuantumCircuit(1)
    qc.append(gate, [0])
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    out = pass_.run(dag)
    defn_ops = [inst.operation.name for inst in gate.definition.data]
    assert 'annotated' in defn_ops

def test_canonicalize_power_modifiers_s0_30():
    """Two power modifiers should combine multiplicatively."""
    qc = QuantumCircuit(1)
    ann = AnnotatedOperation(XGate(), [PowerModifier(2), PowerModifier(3)])
    qc.append(ann, [0])
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    new_dag, did = pass_._canonicalize(dag)
    assert did is True
    ops = list(new_dag.op_nodes())
    assert len(ops) == 1
    pow_mods = [m for m in ops[0].op.modifiers if isinstance(m, PowerModifier)]
    assert len(pow_mods) == 1
    assert pow_mods[0].power == 6

def test_canonicalize_inverse_power_cancellation_s0_31():
    """InverseModifier + PowerModifier(-1) should cancel."""
    qc = QuantumCircuit(1)
    ann = AnnotatedOperation(XGate(), [InverseModifier(), PowerModifier(-1)])
    qc.append(ann, [0])
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    new_dag, did = pass_._canonicalize(dag)
    assert did is True
    ops = list(new_dag.op_nodes())
    assert len(ops) == 1
    assert ops[0].op.name == 'x'

def test_run_empty_circuit_s0_32():
    qc = QuantumCircuit(2)
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    out = pass_.run(dag)
    assert len(list(out.op_nodes())) == 0

def test_run_multiple_annotated_ops_s0_33():
    qc = QuantumCircuit(2)
    ann1 = AnnotatedOperation(XGate(), [InverseModifier(), InverseModifier()])
    ann2 = AnnotatedOperation(HGate(), [InverseModifier(), InverseModifier()])
    qc.append(ann1, [0])
    qc.append(ann2, [1])
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    out = pass_.run(dag)
    ops = [n.op.name for n in out.op_nodes()]
    assert 'x' in ops
    assert 'h' in ops
    assert 'annotated' not in ops

def test_conjugate_decomposition_global_phase_zero_s0_34():
    """Front and back circuits should have zero global phase."""
    qc = QuantumCircuit(1)
    qc.x(0)
    qc.h(0)
    qc.x(0)
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    result = pass_._conjugate_decomposition(dag)
    assert result is not None
    front, middle, back = result
    assert front.global_phase == 0
    assert back.global_phase == 0

def test_conjugate_decomposition_preserves_middle_s0_35():
    """Middle circuit should contain the non-conjugate part."""
    qc = QuantumCircuit(1)
    qc.x(0)
    qc.h(0)
    qc.s(0)
    qc.x(0)
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    result = pass_._conjugate_decomposition(dag)
    assert result is not None
    front, middle, back = result
    middle_ops = [n.op.name for n in middle.op_nodes()]
    assert 'h' in middle_ops
    assert 's' in middle_ops

# === Segment 1 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit, QuantumRegister
from qiskit.circuit import AnnotatedOperation, Gate, Instruction, Parameter, EquivalenceLibrary
from qiskit.circuit.annotated_operation import InverseModifier, ControlModifier, PowerModifier, _canonicalize_modifiers
from qiskit.circuit.library import XGate, HGate, SGate, TGate, CXGate, CZGate, RZGate
from qiskit.converters import circuit_to_dag, dag_to_circuit
from qiskit.quantum_info import Operator
from qiskit.transpiler.passes.optimization.optimize_annotated import OptimizeAnnotated
from qiskit.transpiler.exceptions import TranspilerError

def _op_equiv_s1(circ1, circ2, atol=1e-08):
    """Check that two circuits implement the same unitary up to global phase."""
    op1 = Operator(circ1)
    op2 = Operator(circ2)
    return op1.equiv(op2, atol=atol)

def test_recurse_optimizes_gate_definitions_s1_1():
    inner_qc = QuantumCircuit(1, name='inner')
    ann = AnnotatedOperation(XGate(), [InverseModifier(), InverseModifier()])
    inner_qc.append(ann, [0])
    gate = inner_qc.to_gate()
    qc = QuantumCircuit(1)
    qc.append(gate, [0])
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated(basis_gates=['x', 'h', 'cx'])
    new_dag, did = pass_._recurse(dag)
    assert did is True
    new_circ = dag_to_circuit(new_dag)
    new_gate = new_circ.data[0].operation
    defn_ops = [inst.operation.name for inst in new_gate.definition.data]
    assert defn_ops == ['x']

def test_canonicalize_control_modifiers_s1_2():
    """Two control modifiers should combine into a single control with doubled count."""
    qc = QuantumCircuit(3)
    ann = AnnotatedOperation(XGate(), [ControlModifier(1), ControlModifier(1)])
    qc.append(ann, [0, 1, 2])
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    new_dag, did = pass_._canonicalize(dag)
    assert did is True
    ops = list(new_dag.op_nodes())
    assert len(ops) == 1
    assert isinstance(ops[0].op, AnnotatedOperation)
    ctrl_mods = [m for m in ops[0].op.modifiers if isinstance(m, ControlModifier)]
    assert len(ctrl_mods) == 1
    assert ctrl_mods[0].num_ctrl_qubits == 2

# === Segment 2 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit, QuantumRegister
from qiskit.circuit import AnnotatedOperation, Gate, Instruction, Parameter, EquivalenceLibrary
from qiskit.circuit.annotated_operation import InverseModifier, ControlModifier, PowerModifier, _canonicalize_modifiers
from qiskit.circuit.library import XGate, HGate, SGate, TGate, CXGate, CZGate, RZGate
from qiskit.converters import circuit_to_dag, dag_to_circuit
from qiskit.quantum_info import Operator
from qiskit.transpiler.passes.optimization.optimize_annotated import OptimizeAnnotated
from qiskit.transpiler.exceptions import TranspilerError

def _op_equiv_s2(circ1, circ2, atol=1e-08):
    op1 = Operator(circ1)
    op2 = Operator(circ2)
    return op1.equiv(op2, atol=atol)

def test_conjugate_decomposition_returns_none_for_no_inverse_pair_s2_1():
    """A circuit with no inverse pair at front/back should return None."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    qc.t(1)
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    result = pass_._conjugate_decomposition(dag)
    assert result is None

def test_conjugate_decomposition_simple_inverse_pair_s2_2():
    """Circuit S -- H -- Sdg should decompose into P=S, Q=H, R=Sdg."""
    qc = QuantumCircuit(1)
    qc.s(0)
    qc.h(0)
    qc.sdg(0)
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    result = pass_._conjugate_decomposition(dag)
    assert result is not None
    p_dag, q_dag, r_dag = result
    p_circ = dag_to_circuit(p_dag)
    r_circ = dag_to_circuit(r_dag)
    combined = p_circ.compose(r_circ)
    assert _op_equiv_s2(combined, QuantumCircuit(1))
    q_circ = dag_to_circuit(q_dag)
    assert _op_equiv_s2(q_circ, QuantumCircuit(1).compose(HGate()))

def test_conjugate_decomposition_multiple_inverse_pairs_s2_3():
    """Circuit with multiple inverse pairs at front and back."""
    qc = QuantumCircuit(1)
    qc.s(0)
    qc.t(0)
    qc.h(0)
    qc.tdg(0)
    qc.sdg(0)
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    result = pass_._conjugate_decomposition(dag)
    assert result is not None
    p_dag, q_dag, r_dag = result
    p_circ = dag_to_circuit(p_dag)
    r_circ = dag_to_circuit(r_dag)
    combined = p_circ.compose(r_circ)
    assert _op_equiv_s2(combined, QuantumCircuit(1))
    full = p_circ.compose(dag_to_circuit(q_dag)).compose(r_circ)
    assert _op_equiv_s2(full, qc)

def test_conjugate_decomposition_asymmetric_inverse_pairs_s2_4():
    """Front has more inverse pairs than back (or vice versa)."""
    qc = QuantumCircuit(1)
    qc.s(0)
    qc.s(0)
    qc.h(0)
    qc.sdg(0)
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    result = pass_._conjugate_decomposition(dag)
    assert result is not None
    p_dag, q_dag, r_dag = result
    p_circ = dag_to_circuit(p_dag)
    r_circ = dag_to_circuit(r_dag)
    combined = p_circ.compose(r_circ)
    assert _op_equiv_s2(combined, QuantumCircuit(1))
    full = p_circ.compose(dag_to_circuit(q_dag)).compose(r_circ)
    assert _op_equiv_s2(full, qc)

def test_conjugate_decomposition_two_qubit_inverse_pair_s2_5():
    """Two-qubit circuit with CX -- H -- CX inverse pair."""
    qc = QuantumCircuit(2)
    qc.cx(0, 1)
    qc.h(0)
    qc.cx(0, 1)
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    result = pass_._conjugate_decomposition(dag)
    assert result is not None
    p_dag, q_dag, r_dag = result
    p_circ = dag_to_circuit(p_dag)
    r_circ = dag_to_circuit(r_dag)
    combined = p_circ.compose(r_circ)
    assert _op_equiv_s2(combined, QuantumCircuit(2))
    full = p_circ.compose(dag_to_circuit(q_dag)).compose(r_circ)
    assert _op_equiv_s2(full, qc)

def test_conjugate_decomposition_self_inverse_gate_s2_6():
    """Circuit H -- X -- H: H is self-inverse, so P=H, Q=X, R=H."""
    qc = QuantumCircuit(1)
    qc.h(0)
    qc.x(0)
    qc.h(0)
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    result = pass_._conjugate_decomposition(dag)
    assert result is not None
    p_dag, q_dag, r_dag = result
    p_circ = dag_to_circuit(p_dag)
    r_circ = dag_to_circuit(r_dag)
    combined = p_circ.compose(r_circ)
    assert _op_equiv_s2(combined, QuantumCircuit(1))
    full = p_circ.compose(dag_to_circuit(q_dag)).compose(r_circ)
    assert _op_equiv_s2(full, qc)

def test_conjugate_decomposition_empty_circuit_s2_7():
    """Empty circuit should return None (no inverse pairs)."""
    qc = QuantumCircuit(1)
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    result = pass_._conjugate_decomposition(dag)
    assert result is None

def test_conjugate_decomposition_single_gate_s2_8():
    """Single gate circuit should return None."""
    qc = QuantumCircuit(1)
    qc.h(0)
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    result = pass_._conjugate_decomposition(dag)
    assert result is None

def test_run_conjugate_reduction_simple_s2_9():
    """Run pass on S-H-Sdg circuit with conjugate reduction enabled."""
    qc = QuantumCircuit(1)
    qc.s(0)
    qc.h(0)
    qc.sdg(0)
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated(do_conjugate_reduction=True)
    result_dag = pass_.run(dag)
    result_circ = dag_to_circuit(result_dag)
    assert _op_equiv_s2(result_circ, qc)

def test_run_conjugate_reduction_disabled_s2_10():
    """Run pass with conjugate reduction disabled."""
    qc = QuantumCircuit(1)
    qc.s(0)
    qc.h(0)
    qc.sdg(0)
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated(do_conjugate_reduction=False)
    result_dag = pass_.run(dag)
    result_circ = dag_to_circuit(result_dag)
    assert _op_equiv_s2(result_circ, qc)

def test_run_with_annotated_operation_s2_11():
    """Run pass on circuit containing AnnotatedOperation."""
    qc = QuantumCircuit(1)
    qc.append(AnnotatedOperation(SGate(), [InverseModifier()]), [0])
    qc.h(0)
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    result_dag = pass_.run(dag)
    result_circ = dag_to_circuit(result_dag)
    assert _op_equiv_s2(result_circ, qc)

def test_run_with_annotated_power_s2_12():
    """Run pass on circuit with PowerModifier."""
    qc = QuantumCircuit(1)
    qc.append(AnnotatedOperation(TGate(), [PowerModifier(2)]), [0])
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    result_dag = pass_.run(dag)
    result_circ = dag_to_circuit(result_dag)
    assert _op_equiv_s2(result_circ, qc)

def test_run_with_annotated_control_s2_13():
    """Run pass on circuit with ControlModifier."""
    qc = QuantumCircuit(2)
    qc.append(AnnotatedOperation(XGate(), [ControlModifier(1)]), [0, 1])
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    result_dag = pass_.run(dag)
    result_circ = dag_to_circuit(result_dag)
    assert _op_equiv_s2(result_circ, qc)

def test_run_with_basis_gates_s2_14():
    """Run pass with basis_gates specified (triggers recursion)."""
    qc = QuantumCircuit(1)
    qc.append(AnnotatedOperation(SGate(), [InverseModifier()]), [0])
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated(basis_gates=['u', 'cx'])
    result_dag = pass_.run(dag)
    result_circ = dag_to_circuit(result_dag)
    assert _op_equiv_s2(result_circ, qc)

def test_run_with_recurse_false_s2_15():
    """Run pass with recurse=False."""
    qc = QuantumCircuit(1)
    qc.append(AnnotatedOperation(SGate(), [InverseModifier()]), [0])
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated(basis_gates=['u', 'cx'], recurse=False)
    result_dag = pass_.run(dag)
    result_circ = dag_to_circuit(result_dag)
    assert _op_equiv_s2(result_circ, qc)

def test_run_conjugate_reduction_multiple_pairs_s2_16():
    """Run pass on circuit with multiple inverse pairs."""
    qc = QuantumCircuit(1)
    qc.s(0)
    qc.t(0)
    qc.h(0)
    qc.tdg(0)
    qc.sdg(0)
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated(do_conjugate_reduction=True)
    result_dag = pass_.run(dag)
    result_circ = dag_to_circuit(result_dag)
    assert _op_equiv_s2(result_circ, qc)

def test_run_conjugate_reduction_two_qubits_s2_17():
    """Run pass on two-qubit circuit with CX inverse pair."""
    qc = QuantumCircuit(2)
    qc.cx(0, 1)
    qc.h(0)
    qc.cx(0, 1)
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated(do_conjugate_reduction=True)
    result_dag = pass_.run(dag)
    result_circ = dag_to_circuit(result_dag)
    assert _op_equiv_s2(result_circ, qc)

def test_run_no_conjugate_reduction_no_inverse_s2_18():
    """Run pass on circuit with no inverse pairs."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    qc.t(1)
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated(do_conjugate_reduction=True)
    result_dag = pass_.run(dag)
    result_circ = dag_to_circuit(result_dag)
    assert _op_equiv_s2(result_circ, qc)

def test_run_annotated_with_definition_and_basis_s2_19():
    """AnnotatedOperation wrapping a gate with definition, with basis_gates."""
    qc_inner = QuantumCircuit(2, name='mygate')
    qc_inner.cx(0, 1)
    qc_inner.h(0)
    gate = qc_inner.to_gate()
    qc = QuantumCircuit(2)
    qc.append(AnnotatedOperation(gate, [InverseModifier()]), [0, 1])
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated(basis_gates=['u', 'cx'])
    result_dag = pass_.run(dag)
    result_circ = dag_to_circuit(result_dag)
    assert _op_equiv_s2(result_circ, qc)

def test_run_annotated_nested_modifiers_s2_20():
    """AnnotatedOperation with multiple modifiers."""
    qc = QuantumCircuit(2)
    qc.append(AnnotatedOperation(SGate(), [InverseModifier(), ControlModifier(1)]), [0, 1])
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    result_dag = pass_.run(dag)
    result_circ = dag_to_circuit(result_dag)
    assert _op_equiv_s2(result_circ, qc)

def test_run_annotated_power_inverse_s2_21():
    """AnnotatedOperation with PowerModifier and InverseModifier."""
    qc = QuantumCircuit(1)
    qc.append(AnnotatedOperation(TGate(), [PowerModifier(3), InverseModifier()]), [0])
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    result_dag = pass_.run(dag)
    result_circ = dag_to_circuit(result_dag)
    assert _op_equiv_s2(result_circ, qc)

def test_run_annotated_self_inverse_control_s2_22():
    """AnnotatedOperation with self-inverse gate and control."""
    qc = QuantumCircuit(2)
    qc.append(AnnotatedOperation(XGate(), [ControlModifier(1)]), [0, 1])
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    result_dag = pass_.run(dag)
    result_circ = dag_to_circuit(result_dag)
    assert _op_equiv_s2(result_circ, qc)

def test_run_annotated_self_inverse_inverse_s2_23():
    """AnnotatedOperation with self-inverse gate and inverse modifier."""
    qc = QuantumCircuit(1)
    qc.append(AnnotatedOperation(XGate(), [InverseModifier()]), [0])
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    result_dag = pass_.run(dag)
    result_circ = dag_to_circuit(result_dag)
    assert _op_equiv_s2(result_circ, qc)

def test_run_annotated_power_zero_s2_24():
    """AnnotatedOperation with PowerModifier(0) should be identity."""
    qc = QuantumCircuit(1)
    qc.append(AnnotatedOperation(TGate(), [PowerModifier(0)]), [0])
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    result_dag = pass_.run(dag)
    result_circ = dag_to_circuit(result_dag)
    assert _op_equiv_s2(result_circ, qc)

def test_run_annotated_power_one_s2_25():
    """AnnotatedOperation with PowerModifier(1) should be the gate itself."""
    qc = QuantumCircuit(1)
    qc.append(AnnotatedOperation(TGate(), [PowerModifier(1)]), [0])
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    result_dag = pass_.run(dag)
    result_circ = dag_to_circuit(result_dag)
    assert _op_equiv_s2(result_circ, qc)

def test_run_annotated_control_zero_s2_26():
    """AnnotatedOperation with ControlModifier(0) should be the gate itself."""
    qc = QuantumCircuit(1)
    qc.append(AnnotatedOperation(XGate(), [ControlModifier(0)]), [0])
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    result_dag = pass_.run(dag)
    result_circ = dag_to_circuit(result_dag)
    assert _op_equiv_s2(result_circ, qc)

def test_run_annotated_control_two_s2_27():
    """AnnotatedOperation with ControlModifier(2) should be Toffoli-like."""
    qc = QuantumCircuit(3)
    qc.append(AnnotatedOperation(XGate(), [ControlModifier(2)]), [0, 1, 2])
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    result_dag = pass_.run(dag)
    result_circ = dag_to_circuit(result_dag)
    assert _op_equiv_s2(result_circ, qc)

def test_run_annotated_inverse_power_s2_28():
    """AnnotatedOperation with InverseModifier and PowerModifier."""
    qc = QuantumCircuit(1)
    qc.append(AnnotatedOperation(SGate(), [InverseModifier(), PowerModifier(2)]), [0])
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    result_dag = pass_.run(dag)
    result_circ = dag_to_circuit(result_dag)
    assert _op_equiv_s2(result_circ, qc)

def test_run_annotated_control_inverse_s2_29():
    """AnnotatedOperation with ControlModifier and InverseModifier."""
    qc = QuantumCircuit(2)
    qc.append(AnnotatedOperation(SGate(), [ControlModifier(1), InverseModifier()]), [0, 1])
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    result_dag = pass_.run(dag)
    result_circ = dag_to_circuit(result_dag)
    assert _op_equiv_s2(result_circ, qc)

def test_run_annotated_control_power_s2_30():
    """AnnotatedOperation with ControlModifier and PowerModifier."""
    qc = QuantumCircuit(2)
    qc.append(AnnotatedOperation(TGate(), [ControlModifier(1), PowerModifier(2)]), [0, 1])
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    result_dag = pass_.run(dag)
    result_circ = dag_to_circuit(result_dag)
    assert _op_equiv_s2(result_circ, qc)

def test_run_annotated_all_modifiers_s2_31():
    """AnnotatedOperation with all three modifier types."""
    qc = QuantumCircuit(2)
    qc.append(AnnotatedOperation(TGate(), [ControlModifier(1), PowerModifier(2), InverseModifier()]), [0, 1])
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    result_dag = pass_.run(dag)
    result_circ = dag_to_circuit(result_dag)
    assert _op_equiv_s2(result_circ, qc)

def test_run_annotated_self_inverse_all_modifiers_s2_32():
    """AnnotatedOperation with self-inverse gate and all modifiers."""
    qc = QuantumCircuit(2)
    qc.append(AnnotatedOperation(XGate(), [ControlModifier(1), PowerModifier(2), InverseModifier()]), [0, 1])
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    result_dag = pass_.run(dag)
    result_circ = dag_to_circuit(result_dag)
    assert _op_equiv_s2(result_circ, qc)

def test_run_annotated_self_inverse_power_even_s2_33():
    """Self-inverse gate with even power should be identity."""
    qc = QuantumCircuit(1)
    qc.append(AnnotatedOperation(XGate(), [PowerModifier(2)]), [0])
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    result_dag = pass_.run(dag)
    result_circ = dag_to_circuit(result_dag)
    assert _op_equiv_s2(result_circ, qc)

def test_run_annotated_self_inverse_power_odd_s2_34():
    """Self-inverse gate with odd power should be the gate itself."""
    qc = QuantumCircuit(1)
    qc.append(AnnotatedOperation(XGate(), [PowerModifier(3)]), [0])
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    result_dag = pass_.run(dag)
    result_circ = dag_to_circuit(result_dag)
    assert _op_equiv_s2(result_circ, qc)

def test_run_annotated_self_inverse_control_power_s2_35():
    """Self-inverse gate with control and power."""
    qc = QuantumCircuit(2)
    qc.append(AnnotatedOperation(XGate(), [ControlModifier(1), PowerModifier(2)]), [0, 1])
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    result_dag = pass_.run(dag)
    result_circ = dag_to_circuit(result_dag)
    assert _op_equiv_s2(result_circ, qc)

def test_run_annotated_self_inverse_control_inverse_s2_36():
    """Self-inverse gate with control and inverse."""
    qc = QuantumCircuit(2)
    qc.append(AnnotatedOperation(XGate(), [ControlModifier(1), InverseModifier()]), [0, 1])
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    result_dag = pass_.run(dag)
    result_circ = dag_to_circuit(result_dag)
    assert _op_equiv_s2(result_circ, qc)

def test_run_annotated_self_inverse_control_power_inverse_s2_37():
    """Self-inverse gate with control, power, and inverse."""
    qc = QuantumCircuit(2)
    qc.append(AnnotatedOperation(XGate(), [ControlModifier(1), PowerModifier(2), InverseModifier()]), [0, 1])
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    result_dag = pass_.run(dag)
    result_circ = dag_to_circuit(result_dag)
    assert _op_equiv_s2(result_circ, qc)

def test_run_annotated_self_inverse_control_power_odd_s2_38():
    """Self-inverse gate with control and odd power."""
    qc = QuantumCircuit(2)
    qc.append(AnnotatedOperation(XGate(), [ControlModifier(1), PowerModifier(3)]), [0, 1])
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    result_dag = pass_.run(dag)
    result_circ = dag_to_circuit(result_dag)
    assert _op_equiv_s2(result_circ, qc)

def test_run_annotated_self_inverse_control_power_odd_inverse_s2_39():
    """Self-inverse gate with control, odd power, and inverse."""
    qc = QuantumCircuit(2)
    qc.append(AnnotatedOperation(XGate(), [ControlModifier(1), PowerModifier(3), InverseModifier()]), [0, 1])
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    result_dag = pass_.run(dag)
    result_circ = dag_to_circuit(result_dag)
    assert _op_equiv_s2(result_circ, qc)

def test_run_annotated_self_inverse_control_power_zero_s2_40():
    """Self-inverse gate with control and zero power."""
    qc = QuantumCircuit(2)
    qc.append(AnnotatedOperation(XGate(), [ControlModifier(1), PowerModifier(0)]), [0, 1])
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    result_dag = pass_.run(dag)
    result_circ = dag_to_circuit(result_dag)
    assert _op_equiv_s2(result_circ, qc)

def test_run_annotated_self_inverse_control_power_zero_inverse_s2_41():
    """Self-inverse gate with control, zero power, and inverse."""
    qc = QuantumCircuit(2)
    qc.append(AnnotatedOperation(XGate(), [ControlModifier(1), PowerModifier(0), InverseModifier()]), [0, 1])
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    result_dag = pass_.run(dag)
    result_circ = dag_to_circuit(result_dag)
    assert _op_equiv_s2(result_circ, qc)

def test_run_annotated_self_inverse_control_power_one_s2_42():
    """Self-inverse gate with control and power one."""
    qc = QuantumCircuit(2)
    qc.append(AnnotatedOperation(XGate(), [ControlModifier(1), PowerModifier(1)]), [0, 1])
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    result_dag = pass_.run(dag)
    result_circ = dag_to_circuit(result_dag)
    assert _op_equiv_s2(result_circ, qc)

def test_run_annotated_self_inverse_control_power_one_inverse_s2_43():
    """Self-inverse gate with control, power one, and inverse."""
    qc = QuantumCircuit(2)
    qc.append(AnnotatedOperation(XGate(), [ControlModifier(1), PowerModifier(1), InverseModifier()]), [0, 1])
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    result_dag = pass_.run(dag)
    result_circ = dag_to_circuit(result_dag)
    assert _op_equiv_s2(result_circ, qc)

def test_run_annotated_self_inverse_control_power_negative_s2_44():
    """Self-inverse gate with control and negative power."""
    qc = QuantumCircuit(2)
    qc.append(AnnotatedOperation(XGate(), [ControlModifier(1), PowerModifier(-1)]), [0, 1])
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    result_dag = pass_.run(dag)
    result_circ = dag_to_circuit(result_dag)
    assert _op_equiv_s2(result_circ, qc)

def test_run_annotated_self_inverse_control_power_negative_inverse_s2_45():
    """Self-inverse gate with control, negative power, and inverse."""
    qc = QuantumCircuit(2)
    qc.append(AnnotatedOperation(XGate(), [ControlModifier(1), PowerModifier(-1), InverseModifier()]), [0, 1])
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    result_dag = pass_.run(dag)
    result_circ = dag_to_circuit(result_dag)
    assert _op_equiv_s2(result_circ, qc)

def test_run_annotated_self_inverse_control_power_negative_odd_s2_46():
    """Self-inverse gate with control and negative odd power."""
    qc = QuantumCircuit(2)
    qc.append(AnnotatedOperation(XGate(), [ControlModifier(1), PowerModifier(-3)]), [0, 1])
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    result_dag = pass_.run(dag)
    result_circ = dag_to_circuit(result_dag)
    assert _op_equiv_s2(result_circ, qc)

def test_run_annotated_self_inverse_control_power_negative_odd_inverse_s2_47():
    """Self-inverse gate with control, negative odd power, and inverse."""
    qc = QuantumCircuit(2)
    qc.append(AnnotatedOperation(XGate(), [ControlModifier(1), PowerModifier(-3), InverseModifier()]), [0, 1])
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    result_dag = pass_.run(dag)
    result_circ = dag_to_circuit(result_dag)
    assert _op_equiv_s2(result_circ, qc)

def test_run_annotated_self_inverse_control_power_negative_even_s2_48():
    """Self-inverse gate with control and negative even power."""
    qc = QuantumCircuit(2)
    qc.append(AnnotatedOperation(XGate(), [ControlModifier(1), PowerModifier(-2)]), [0, 1])
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    result_dag = pass_.run(dag)
    result_circ = dag_to_circuit(result_dag)
    assert _op_equiv_s2(result_circ, qc)

def test_run_annotated_self_inverse_control_power_negative_even_inverse_s2_49():
    """Self-inverse gate with control, negative even power, and inverse."""
    qc = QuantumCircuit(2)
    qc.append(AnnotatedOperation(XGate(), [ControlModifier(1), PowerModifier(-2), InverseModifier()]), [0, 1])
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    result_dag = pass_.run(dag)
    result_circ = dag_to_circuit(result_dag)
    assert _op_equiv_s2(result_circ, qc)

# === Segment 3 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit, QuantumRegister
from qiskit.circuit import AnnotatedOperation, Gate, Instruction, Parameter, EquivalenceLibrary
from qiskit.circuit.annotated_operation import InverseModifier, ControlModifier, PowerModifier, _canonicalize_modifiers
from qiskit.circuit.library import XGate, HGate, SGate, TGate, CXGate, CZGate, RZGate
from qiskit.converters import circuit_to_dag, dag_to_circuit
from qiskit.quantum_info import Operator
from qiskit.transpiler.passes.optimization.optimize_annotated import OptimizeAnnotated
from qiskit.transpiler.exceptions import TranspilerError

def _unitary_overlap(U, V):
    d = U.shape[0]
    return abs(np.trace(U.conj().T @ V)) / d

def test_fceg_r1_canonicalize_involution_roundtrip_s3_1():
    """[I3][O3] Canonicalize nested annotated ops; verify unitary preserved."""
    qc = QuantumCircuit(1)
    base = XGate()
    inner = AnnotatedOperation(base_op=base, modifiers=[InverseModifier()])
    outer = AnnotatedOperation(base_op=inner, modifiers=[InverseModifier()])
    qc.append(outer, [0])
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    out_dag, did = pass_._canonicalize(dag)
    assert did is True
    out_qc = dag_to_circuit(out_dag)
    U = Operator(out_qc).data
    U_ref = Operator(XGate()).data
    np.testing.assert_allclose(_unitary_overlap(U, U_ref), 1.0, rtol=1e-06, atol=1e-07)

def test_fceg_r1_canonicalize_power_modifier_identity_s3_2():
    """[I3][O1] PowerModifier(2) on S should equal S^2 = Z."""
    qc = QuantumCircuit(1)
    qc.append(AnnotatedOperation(base_op=SGate(), modifiers=[PowerModifier(2)]), [0])
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    out_dag, did = pass_._canonicalize(dag)
    assert did is True
    U = Operator(dag_to_circuit(out_dag)).data
    U_ref = Operator(SGate()).data @ Operator(SGate()).data
    np.testing.assert_allclose(_unitary_overlap(U, U_ref), 1.0, rtol=1e-06, atol=1e-07)

def test_fceg_r1_canonicalize_control_inverse_identity_s3_3():
    """[I5][O3] ControlModifier + InverseModifier canonicalization preserves unitary."""
    qc = QuantumCircuit(2)
    op = AnnotatedOperation(base_op=XGate(), modifiers=[ControlModifier(1), InverseModifier()])
    qc.append(op, [0, 1])
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    out_dag, did = pass_._canonicalize(dag)
    assert did is True
    U = Operator(dag_to_circuit(out_dag)).data
    U_ref = Operator(CXGate()).data
    np.testing.assert_allclose(_unitary_overlap(U, U_ref), 1.0, rtol=1e-06, atol=1e-07)

def test_fceg_r1_conjugate_decomposition_roundtrip_s3_4():
    """[I3][O1] Decompose A = P Q R with P = R†; verify P·Q·R == A."""
    qc = QuantumCircuit(1)
    qc.append(HGate(), [0])
    qc.append(SGate(), [0])
    qc.append(SGate().inverse(), [0])
    qc.append(HGate(), [0])
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    result = pass_._conjugate_decomposition(dag)
    assert result is not None
    P, Q, R = result
    U_P = Operator(dag_to_circuit(P)).data
    U_Q = Operator(dag_to_circuit(Q)).data
    U_R = Operator(dag_to_circuit(R)).data
    U_A = Operator(qc).data
    np.testing.assert_allclose(U_P @ U_Q @ U_R, U_A, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(_unitary_overlap(U_P, U_R.conj().T), 1.0, rtol=1e-06, atol=1e-07)

def test_fceg_r1_conjugate_decomposition_none_when_no_pairs_s3_5():
    """[I3][O4] No inverse pairs -> decomposition returns None."""
    qc = QuantumCircuit(1)
    qc.append(HGate(), [0])
    qc.append(SGate(), [0])
    qc.append(TGate(), [0])
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    assert pass_._conjugate_decomposition(dag) is None

def test_fceg_r1_run_top_level_only_no_annotated_s3_6():
    """[I3][O4] Top-level-only pass returns dag unchanged when no annotated ops."""
    qc = QuantumCircuit(1)
    qc.append(HGate(), [0])
    qc.append(SGate(), [0])
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    out = pass_.run(dag)
    U = Operator(dag_to_circuit(out)).data
    U_ref = Operator(qc).data
    np.testing.assert_allclose(_unitary_overlap(U, U_ref), 1.0, rtol=1e-06, atol=1e-07)

def test_fceg_r1_run_canonicalizes_annotated_s3_7():
    """[I3][O1] run() canonicalizes nested annotated ops preserving unitary."""
    qc = QuantumCircuit(1)
    inner = AnnotatedOperation(base_op=XGate(), modifiers=[InverseModifier()])
    outer = AnnotatedOperation(base_op=inner, modifiers=[InverseModifier()])
    qc.append(outer, [0])
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    out = pass_.run(dag)
    U = Operator(dag_to_circuit(out)).data
    U_ref = Operator(XGate()).data
    np.testing.assert_allclose(_unitary_overlap(U, U_ref), 1.0, rtol=1e-06, atol=1e-07)

# === Segment 4 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit, QuantumRegister
from qiskit.circuit import AnnotatedOperation, Gate, Instruction, Parameter, EquivalenceLibrary
from qiskit.circuit.annotated_operation import InverseModifier, ControlModifier, PowerModifier, _canonicalize_modifiers
from qiskit.circuit.library import XGate, HGate, SGate, TGate, CXGate, CZGate, RZGate
from qiskit.converters import circuit_to_dag, dag_to_circuit
from qiskit.quantum_info import Operator
from qiskit.transpiler.passes.optimization.optimize_annotated import OptimizeAnnotated
from qiskit.transpiler.exceptions import TranspilerError

def _unitary_overlap_s4(U, V):
    d = U.shape[0]
    return abs(np.trace(U.conj().T @ V)) / d

def test_fceg_r1_conjugate_reduce_op_preserves_unitary_s4_1():
    """[I3][O1] _conjugate_reduce_op produces op with same unitary as original."""
    qc = QuantumCircuit(1)
    qc.append(HGate(), [0])
    qc.append(SGate(), [0])
    qc.append(SGate().inverse(), [0])
    qc.append(HGate(), [0])
    base_dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    decomp = pass_._conjugate_decomposition(base_dag)
    assert decomp is not None
    gate = Gate('mygate', 1, [])
    gate.definition = qc
    ann = AnnotatedOperation(base_op=gate, modifiers=[InverseModifier()])
    new_op = pass_._conjugate_reduce_op(ann, decomp)
    assert new_op.name == 'optimized'
    U_new = Operator(new_op.definition).data
    U_orig = Operator(ann.base_op.definition).data
    np.testing.assert_allclose(_unitary_overlap_s4(U_new, U_orig), 1.0, rtol=1e-06, atol=1e-07)

# === Segment 5 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit, QuantumRegister
from qiskit.circuit import AnnotatedOperation, Gate, Instruction, Parameter, EquivalenceLibrary
from qiskit.circuit.annotated_operation import InverseModifier, ControlModifier, PowerModifier, _canonicalize_modifiers
from qiskit.circuit.library import XGate, HGate, SGate, TGate, CXGate, CZGate, RZGate
from qiskit.converters import circuit_to_dag, dag_to_circuit
from qiskit.quantum_info import Operator
from qiskit.transpiler.passes.optimization.optimize_annotated import OptimizeAnnotated
from qiskit.transpiler.exceptions import TranspilerError

def _hs_overlap(U, V):
    d = U.shape[0]
    return abs(np.trace(U.conj().T @ V)) / d

def test_fceg_r2_canonicalize_combines_nested_modifiers_s5_1():
    """[O4] Nested AnnotatedOperations canonicalize to a single combined modifier list."""
    qc = QuantumCircuit(1)
    inner = AnnotatedOperation(XGate(), [PowerModifier(2)])
    outer = AnnotatedOperation(inner, [InverseModifier()])
    qc.append(outer, [0])
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    out_dag, did = pass_._canonicalize(dag)
    assert did is True
    ops = list(out_dag.op_nodes())
    assert len(ops) == 1
    op = ops[0].op
    assert isinstance(op, AnnotatedOperation)
    ref = Operator(AnnotatedOperation(AnnotatedOperation(XGate(), [PowerModifier(2)]), [InverseModifier()]))
    got = Operator(op)
    assert _hs_overlap(ref.data, got.data) == pytest.approx(1.0, abs=1e-07)

def test_fceg_r2_run_top_level_only_returns_same_dag_when_no_annotated_s5_2():
    """[O4] Top-level-only pass returns the same DAG unchanged when no annotated ops present."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    assert pass_._top_level_only is True
    out = pass_.run(dag)
    assert out is dag

def test_fceg_r2_conjugate_decomposition_returns_none_for_no_inverse_pairs_s5_3():
    """[O4] _conjugate_decomposition returns None when no front/back inverse pairs exist."""
    qc = QuantumCircuit(1)
    qc.h(0)
    qc.s(0)
    qc.t(0)
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    result = pass_._conjugate_decomposition(dag)
    assert result is None

def test_fceg_r2_conjugate_decomposition_finds_inverse_pair_s5_4():
    """[O4] _conjugate_decomposition splits H ... H into front/middle/back blocks."""
    qc = QuantumCircuit(1)
    qc.h(0)
    qc.s(0)
    qc.h(0)
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    result = pass_._conjugate_decomposition(dag)
    assert result is not None
    front, middle, back = result
    front_ops = [n.op.name for n in front.op_nodes()]
    back_ops = [n.op.name for n in back.op_nodes()]
    middle_ops = [n.op.name for n in middle.op_nodes()]
    assert front_ops == ['h']
    assert back_ops == ['h']
    assert middle_ops == ['s']

def test_fceg_r2_conjugate_reduce_op_preserves_unitary_s5_5():
    """[O4] _conjugate_reduce_op produces an Instruction whose definition matches original op."""
    qc = QuantumCircuit(1)
    qc.h(0)
    qc.s(0)
    qc.h(0)
    base_dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    decomp = pass_._conjugate_decomposition(base_dag)
    assert decomp is not None
    gate = Gate('mygate', 1, [])
    gate.definition = qc
    ann = AnnotatedOperation(gate, [InverseModifier()])
    new_op = pass_._conjugate_reduce_op(ann, decomp)
    assert isinstance(new_op, Instruction)
    assert new_op.name == 'optimized'
    assert new_op.num_qubits == 1
    ref = Operator(ann)
    got = Operator(new_op.definition)
    assert _hs_overlap(ref.data, got.data) == pytest.approx(1.0, abs=1e-07)

def test_fceg_r2_skip_definition_with_basis_gates_s5_6():
    """[O4] _skip_definition returns True for ops in basis_gates, False otherwise."""
    pass_ = OptimizeAnnotated(basis_gates=['x', 'cx'], recurse=True)
    assert pass_._skip_definition(XGate()) is True
    assert pass_._skip_definition(CXGate()) is True
    assert pass_._skip_definition(HGate()) is False

def test_fceg_r2_recursively_process_definitions_raises_for_no_definition_s5_7():
    """[O4] _recursively_process_definitions raises TranspilerError for op with no definition."""
    pass_ = OptimizeAnnotated(basis_gates=['x'], recurse=True)
    gate = Gate('mystery', 1, [])
    with pytest.raises(TranspilerError):
        pass_._recursively_process_definitions(gate)
