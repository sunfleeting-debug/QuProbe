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

def _make_annotated_circuit(base_gate, modifiers):
    """Build a circuit with a single AnnotatedOperation."""
    qc = QuantumCircuit(base_gate.num_qubits)
    qc.append(AnnotatedOperation(base_gate, modifiers), range(base_gate.num_qubits))
    return qc

def _op_up_to_global_phase(u, v):
    """Return True if u and v agree up to global phase."""
    d = u.shape[0]
    if d == 0:
        return True
    idx = np.unravel_index(np.argmax(np.abs(v)), v.shape)
    if np.abs(v[idx]) < 1e-12:
        return np.allclose(u, v, atol=1e-08)
    phase = u[idx] / v[idx]
    return np.allclose(u, phase * v, atol=1e-07)

def test_qsc_r1_canonicalize_nested_annotated_combines_modifiers_s3_1():
    """Nested AnnotatedOperations must be flattened and modifiers combined."""
    inner = AnnotatedOperation(XGate(), [InverseModifier()])
    outer = AnnotatedOperation(inner, [InverseModifier()])
    qc = QuantumCircuit(1)
    qc.append(outer, [0])
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    out_dag, did_something = pass_._canonicalize(dag)
    assert did_something is True
    ops = list(out_dag.op_nodes())
    assert len(ops) == 1
    op = ops[0].op
    assert not isinstance(op, AnnotatedOperation)
    assert op.name == 'x'

def test_qsc_r1_canonicalize_preserves_non_trivial_modifiers_s3_2():
    """Non-cancelling modifiers must be preserved after canonicalization."""
    inner = AnnotatedOperation(SGate(), [InverseModifier()])
    outer = AnnotatedOperation(inner, [PowerModifier(2)])
    qc = QuantumCircuit(1)
    qc.append(outer, [0])
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    out_dag, did_something = pass_._canonicalize(dag)
    assert did_something is True
    ops = list(out_dag.op_nodes())
    assert len(ops) == 1
    op = ops[0].op
    assert isinstance(op, AnnotatedOperation)
    assert op.base_op.name == 's'
    mat = Operator(op).data
    expected = np.diag([1.0, -1.0]).astype(complex)
    assert _op_up_to_global_phase(mat, expected)

def test_qsc_r1_canonicalize_returns_false_when_no_annotated_s3_3():
    """_canonicalize on a DAG with no AnnotatedOperation returns did_something=False."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    qc.t(1)
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    out_dag, did_something = pass_._canonicalize(dag)
    assert did_something is False
    assert out_dag is dag

def test_qsc_r1_power_modifier_fractional_phase_s3_4():
    """PowerModifier with fractional power must produce exact complex phase."""
    op = AnnotatedOperation(TGate(), [PowerModifier(0.5)])
    mat = Operator(op).data
    expected = np.diag([1.0, np.exp(1j * np.pi / 8)]).astype(complex)
    np.testing.assert_allclose(mat, expected, rtol=1e-06, atol=1e-07)
    assert abs(mat[1, 1].imag) > 0.1

def test_qsc_r1_power_modifier_negative_fractional_s3_5():
    """Negative fractional power must produce conjugate phase."""
    op = AnnotatedOperation(SGate(), [PowerModifier(-0.5)])
    mat = Operator(op).data
    expected = np.diag([1.0, np.exp(-1j * np.pi / 4)]).astype(complex)
    np.testing.assert_allclose(mat, expected, rtol=1e-06, atol=1e-07)
    assert mat[1, 1].imag < -0.1

def test_qsc_r1_power_modifier_irrational_s3_6():
    """Irrational power must produce exact complex phase."""
    p = 0.37
    op = AnnotatedOperation(TGate(), [PowerModifier(p)])
    mat = Operator(op).data
    expected = np.diag([1.0, np.exp(1j * np.pi * p / 4)]).astype(complex)
    np.testing.assert_allclose(mat, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_canonicalize_power_of_power_s3_7():
    """Power(Power(g, a), b) should canonicalize to Power(g, a*b)."""
    inner = AnnotatedOperation(TGate(), [PowerModifier(0.5)])
    outer = AnnotatedOperation(inner, [PowerModifier(0.5)])
    qc = QuantumCircuit(1)
    qc.append(outer, [0])
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    out_dag, did_something = pass_._canonicalize(dag)
    assert did_something is True
    ops = list(out_dag.op_nodes())
    assert len(ops) == 1
    op = ops[0].op
    assert isinstance(op, AnnotatedOperation)
    mat = Operator(op).data
    expected = np.diag([1.0, np.exp(1j * np.pi * 0.25 / 4)]).astype(complex)
    np.testing.assert_allclose(mat, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_skip_definition_singleton_x_s3_8():
    """_skip_definition on XGate with no target/equiv_lib returns False."""
    pass_ = OptimizeAnnotated()
    pass2 = OptimizeAnnotated(basis_gates=['x', 'cx'])
    assert pass2._skip_definition(XGate()) is True
    assert pass2._skip_definition(HGate()) is False

def test_qsc_r1_skip_definition_controlled_gate_open_ctrl_s3_9():
    """Open-controlled gates should not be skipped even if in basis."""
    from qiskit.circuit.library import CXGate
    cx = CXGate()
    cx_open = cx.control(1, ctrl_state=None)
    from qiskit.circuit.controlledgate import ControlledGate
    from qiskit.circuit.library import XGate
    open_x = XGate().control(1, ctrl_state=None)
    open_x._open_ctrl = True
    pass_ = OptimizeAnnotated(basis_gates=['cx'])
    assert pass_._skip_definition(open_x) is False

def test_qsc_r1_recursively_process_definitions_annotated_s3_10():
    """_recursively_process_definitions on AnnotatedOperation recurses to base_op."""
    pass_ = OptimizeAnnotated(basis_gates=['x', 'cx'])
    op = AnnotatedOperation(XGate(), [InverseModifier()])
    assert pass_._recursively_process_definitions(op) is False

def test_qsc_r1_recursively_process_definitions_no_definition_raises_s3_11():
    """Operation with no definition raises TranspilerError."""

    class NoDefGate(Gate):

        def __init__(self):
            super().__init__('nodef', 1, [])
    pass_ = OptimizeAnnotated(basis_gates=['x'])
    with pytest.raises(TranspilerError):
        pass_._recursively_process_definitions(NoDefGate())

def test_qsc_r1_conjugate_decomposition_simple_inverse_pair_s3_12():
    """Circuit S . X . S† should decompose with front=S, back=S†."""
    qc = QuantumCircuit(1)
    qc.s(0)
    qc.x(0)
    qc.sdg(0)
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated(basis_gates=['x', 's', 'sdg'])
    result = pass_._conjugate_decomposition(dag)
    assert result is not None
    front, middle, back = result
    front_ops = [n.op.name for n in front.op_nodes()]
    back_ops = [n.op.name for n in back.op_nodes()]
    middle_ops = [n.op.name for n in middle.op_nodes()]
    assert 's' in front_ops
    assert 'sdg' in back_ops
    assert 'x' in middle_ops

def test_qsc_r1_conjugate_decomposition_returns_none_when_no_pair_s3_13():
    """Circuit with no inverse pair returns None."""
    qc = QuantumCircuit(1)
    qc.h(0)
    qc.t(0)
    qc.s(0)
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated(basis_gates=['h', 't', 's'])
    result = pass_._conjugate_decomposition(dag)
    assert result is None

def test_qsc_r1_conjugate_decomposition_two_qubit_s3_14():
    """Two-qubit circuit with CX . (S⊗T) . CX should decompose."""
    qc = QuantumCircuit(2)
    qc.cx(0, 1)
    qc.s(0)
    qc.t(1)
    qc.cx(0, 1)
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated(basis_gates=['cx', 's', 't'])
    result = pass_._conjugate_decomposition(dag)
    assert result is not None
    front, middle, back = result
    front_ops = [n.op.name for n in front.op_nodes()]
    back_ops = [n.op.name for n in back.op_nodes()]
    assert 'cx' in front_ops
    assert 'cx' in back_ops

def test_qsc_r1_conjugate_decomposition_self_inverse_pair_s3_15():
    """Circuit H . X . H should decompose (H is self-inverse)."""
    qc = QuantumCircuit(1)
    qc.h(0)
    qc.x(0)
    qc.h(0)
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated(basis_gates=['h', 'x'])
    result = pass_._conjugate_decomposition(dag)
    assert result is not None
    front, middle, back = result
    front_ops = [n.op.name for n in front.op_nodes()]
    back_ops = [n.op.name for n in back.op_nodes()]
    assert 'h' in front_ops
    assert 'h' in back_ops

def test_qsc_r1_conjugate_reduce_op_builds_optimized_instruction_s3_16():
    """_conjugate_reduce_op should build an 'optimized' instruction."""
    qc = QuantumCircuit(1)
    qc.s(0)
    qc.x(0)
    qc.sdg(0)
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated(basis_gates=['x', 's', 'sdg'])
    decomp = pass_._conjugate_decomposition(dag)
    assert decomp is not None
    op = AnnotatedOperation(XGate(), [InverseModifier()])
    new_op = pass_._conjugate_reduce_op(op, decomp)
    assert new_op.name == 'optimized'
    assert new_op.num_qubits == 1
    assert new_op.definition is not None

def test_qsc_r1_conjugate_reduce_op_with_control_modifier_s3_17():
    """_conjugate_reduce_op with control modifier should have correct qubit count."""
    qc = QuantumCircuit(1)
    qc.s(0)
    qc.x(0)
    qc.sdg(0)
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated(basis_gates=['x', 's', 'sdg'])
    decomp = pass_._conjugate_decomposition(dag)
    assert decomp is not None
    op = AnnotatedOperation(XGate(), [ControlModifier(1)])
    new_op = pass_._conjugate_reduce_op(op, decomp)
    assert new_op.name == 'optimized'
    assert new_op.num_qubits == 2

def test_qsc_r1_conjugate_reduction_applies_to_annotated_s3_18():
    """_conjugate_reduction should replace annotated ops with optimized ones."""
    inner_qc = QuantumCircuit(1, name='mygate')
    inner_qc.s(0)
    inner_qc.x(0)
    inner_qc.sdg(0)
    my_gate = inner_qc.to_gate()
    qc = QuantumCircuit(1)
    qc.append(AnnotatedOperation(my_gate, [InverseModifier()]), [0])
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated(basis_gates=['x', 's', 'sdg'])
    out_dag, did_something = pass_._conjugate_reduction(dag)
    assert did_something is True
    ops = list(out_dag.op_nodes())
    assert len(ops) == 1
    assert ops[0].op.name == 'optimized'

def test_qsc_r1_conjugate_reduction_no_change_when_no_decomp_s3_19():
    """_conjugate_reduction returns False when no decomposition found."""
    inner_qc = QuantumCircuit(1, name='mygate')
    inner_qc.h(0)
    inner_qc.t(0)
    my_gate = inner_qc.to_gate()
    qc = QuantumCircuit(1)
    qc.append(AnnotatedOperation(my_gate, [InverseModifier()]), [0])
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated(basis_gates=['h', 't'])
    out_dag, did_something = pass_._conjugate_reduction(dag)
    assert did_something is False

def test_qsc_r1_run_inner_top_level_only_skips_non_annotated_s3_20():
    """_run_inner with top_level_only and no annotated ops returns (dag, False)."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    out_dag, did_something = pass_._run_inner(dag)
    assert did_something is False

def test_qsc_r1_run_inner_canonicalizes_annotated_s3_21():
    """_run_inner should canonicalize annotated ops."""
    qc = QuantumCircuit(1)
    qc.append(AnnotatedOperation(AnnotatedOperation(XGate(), [InverseModifier()]), [InverseModifier()]), [0])
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    out_dag, did_something = pass_._run_inner(dag)
    assert did_something is True
    ops = list(out_dag.op_nodes())
    assert len(ops) == 1
    assert ops[0].op.name == 'x'

def test_qsc_r1_run_with_control_flow_s3_22():
    """run() should handle control flow ops."""
    qc = QuantumCircuit(2, 1)
    qc.h(0)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.append(AnnotatedOperation(XGate(), [InverseModifier()]), [1])
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    out_dag = pass_.run(dag)
    assert isinstance(out_dag, type(dag))

def test_qsc_r1_recurse_processes_gate_definitions_s3_23():
    """_recurse should process gate definitions containing annotated ops."""
    inner_qc = QuantumCircuit(1, name='mygate')
    inner_qc.append(AnnotatedOperation(XGate(), [InverseModifier()]), [0])
    my_gate = inner_qc.to_gate()
    qc = QuantumCircuit(1)
    qc.append(my_gate, [0])
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated(basis_gates=['x', 'cx'])
    out_dag, did_something = pass_._recurse(dag)
    assert did_something is True

def test_qsc_r1_recurse_no_change_when_no_annotated_s3_24():
    """_recurse returns False when no annotated ops in definitions."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated(basis_gates=['h', 'cx'])
    out_dag, did_something = pass_._recurse(dag)
    assert did_something is False

def test_qsc_r1_full_pipeline_conjugate_reduction_s3_25():
    """Full pipeline: annotated op with conjugate-decomposable base."""
    inner_qc = QuantumCircuit(1, name='mygate')
    inner_qc.s(0)
    inner_qc.x(0)
    inner_qc.sdg(0)
    my_gate = inner_qc.to_gate()
    qc = QuantumCircuit(1)
    qc.append(AnnotatedOperation(my_gate, [InverseModifier()]), [0])
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated(basis_gates=['x', 's', 'sdg'])
    out_dag = pass_.run(dag)
    ops = list(out_dag.op_nodes())
    assert len(ops) == 1
    assert ops[0].op.name == 'optimized'

def test_qsc_r1_full_pipeline_preserves_unitary_s3_26():
    """Full pipeline must preserve the unitary of the circuit."""
    inner_qc = QuantumCircuit(1, name='mygate')
    inner_qc.s(0)
    inner_qc.x(0)
    inner_qc.sdg(0)
    my_gate = inner_qc.to_gate()
    qc = QuantumCircuit(1)
    qc.append(AnnotatedOperation(my_gate, [InverseModifier()]), [0])
    u_before = Operator(qc).data
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated(basis_gates=['x', 's', 'sdg'])
    out_dag = pass_.run(dag)
    out_qc = dag_to_circuit(out_dag)
    u_after = Operator(out_qc).data
    assert _op_up_to_global_phase(u_after, u_before)

def test_qsc_r1_full_pipeline_with_power_modifier_s3_27():
    """Full pipeline with PowerModifier preserves unitary."""
    qc = QuantumCircuit(1)
    qc.append(AnnotatedOperation(TGate(), [PowerModifier(0.37)]), [0])
    u_before = Operator(qc).data
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    out_dag = pass_.run(dag)
    out_qc = dag_to_circuit(out_dag)
    u_after = Operator(out_qc).data
    assert _op_up_to_global_phase(u_after, u_before)

def test_qsc_r1_full_pipeline_with_control_modifier_s3_28():
    """Full pipeline with ControlModifier preserves unitary."""
    qc = QuantumCircuit(2)
    qc.append(AnnotatedOperation(XGate(), [ControlModifier(1)]), [0, 1])
    u_before = Operator(qc).data
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    out_dag = pass_.run(dag)
    out_qc = dag_to_circuit(out_dag)
    u_after = Operator(out_qc).data
    assert _op_up_to_global_phase(u_after, u_before)

def test_qsc_r1_full_pipeline_nested_modifiers_s3_29():
    """Full pipeline with nested modifiers preserves unitary."""
    inner = AnnotatedOperation(TGate(), [PowerModifier(0.5)])
    outer = AnnotatedOperation(inner, [PowerModifier(0.5)])
    qc = QuantumCircuit(1)
    qc.append(outer, [0])
    u_before = Operator(qc).data
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    out_dag = pass_.run(dag)
    out_qc = dag_to_circuit(out_dag)
    u_after = Operator(out_qc).data
    assert _op_up_to_global_phase(u_after, u_before)

def test_qsc_r1_full_pipeline_do_conjugate_reduction_false_s3_30():
    """do_conjugate_reduction=False should skip conjugate reduction."""
    inner_qc = QuantumCircuit(1, name='mygate')
    inner_qc.s(0)
    inner_qc.x(0)
    inner_qc.sdg(0)
    my_gate = inner_qc.to_gate()
    qc = QuantumCircuit(1)
    qc.append(AnnotatedOperation(my_gate, [InverseModifier()]), [0])
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated(basis_gates=['x', 's', 'sdg'], do_conjugate_reduction=False)
    out_dag = pass_.run(dag)
    ops = list(out_dag.op_nodes())
    assert len(ops) == 1
    assert isinstance(ops[0].op, AnnotatedOperation)

def test_qsc_r1_full_pipeline_recurse_false_s3_31():
    """recurse=False should make top_level_only=True."""
    pass_ = OptimizeAnnotated(basis_gates=['x'], recurse=False)
    assert pass_._top_level_only is True

def test_qsc_r1_full_pipeline_with_target_s3_32():
    """Pass with a Target should not be top_level_only."""
    from qiskit.transpiler.target import Target
    target = Target(num_qubits=2)
    target.add_instruction(XGate())
    target.add_instruction(CXGate())
    pass_ = OptimizeAnnotated(target=target)
    assert pass_._top_level_only is False
    assert pass_._target is target

def test_qsc_r1_equivalence_library_skip_s3_33():
    """Equivalence library entries should cause _skip_definition to return True."""
    eq_lib = EquivalenceLibrary()
    qc = QuantumCircuit(1)
    qc.rz(np.pi / 2, 0)
    qc.sx(0)
    qc.rz(np.pi / 2, 0)
    eq_lib.add_equivalence(HGate(), qc)
    pass_ = OptimizeAnnotated(equivalence_library=eq_lib, basis_gates=['x'])
    assert pass_._skip_definition(HGate()) is True
    assert pass_._skip_definition(XGate()) is True
    assert pass_._skip_definition(TGate()) is False

def test_qsc_r1_conjugate_decomposition_asymmetric_two_qubit_s3_34():
    """Asymmetric 2-qubit circuit with inverse pair on different qubits."""
    qc = QuantumCircuit(2)
    qc.s(0)
    qc.t(1)
    qc.cx(0, 1)
    qc.sdg(0)
    qc.tdg(1)
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated(basis_gates=['cx', 's', 'sdg', 't', 'tdg'])
    result = pass_._conjugate_decomposition(dag)
    assert result is not None
    front, middle, back = result
    front_ops = sorted((n.op.name for n in front.op_nodes()))
    back_ops = sorted((n.op.name for n in back.op_nodes()))
    assert 's' in front_ops
    assert 't' in front_ops
    assert 'sdg' in back_ops
    assert 'tdg' in back_ops

def test_qsc_r1_conjugate_decomposition_phase_preserved_s3_35():
    """Conjugate decomposition must preserve the overall unitary."""
    qc = QuantumCircuit(1)
    qc.s(0)
    qc.x(0)
    qc.sdg(0)
    u_before = Operator(qc).data
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated(basis_gates=['x', 's', 'sdg'])
    result = pass_._conjugate_decomposition(dag)
    assert result is not None
    front, middle, back = result
    u_front = Operator(dag_to_circuit(front)).data
    u_middle = Operator(dag_to_circuit(middle)).data
    u_back = Operator(dag_to_circuit(back)).data
    u_reconstructed = u_front @ u_middle @ u_back
    assert _op_up_to_global_phase(u_reconstructed, u_before)

def test_qsc_r1_recursively_process_definitions_raises_on_no_definition_s3_36():
    """Operation with definition=None raises TranspilerError."""

    class NoDefGate(Gate):

        def __init__(self):
            super().__init__('nodef', 1, [])
    pass_ = OptimizeAnnotated(basis_gates=['x'])
    with pytest.raises(TranspilerError, match='unable to optimize'):
        pass_._recursively_process_definitions(NoDefGate())

def test_qsc_r1_annotated_power_adjoint_s3_37():
    """AnnotatedOperation with PowerModifier: (g^p)† = (g†)^p."""
    p = 0.37
    op1 = AnnotatedOperation(TGate(), [PowerModifier(p), InverseModifier()])
    op2 = AnnotatedOperation(TGate(), [InverseModifier(), PowerModifier(p)])
    m1 = Operator(op1).data
    m2 = Operator(op2).data
    expected = np.diag([1.0, np.exp(-1j * np.pi * p / 4)]).astype(complex)
    np.testing.assert_allclose(m1, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(m2, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_conjugate_decomposition_unitary_preserved_2q_s3_38():
    """2-qubit conjugate decomposition preserves unitary exactly."""
    qc = QuantumCircuit(2)
    qc.cx(0, 1)
    qc.s(0)
    qc.t(1)
    qc.cx(0, 1)
    u_before = Operator(qc).data
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated(basis_gates=['cx', 's', 't'])
    result = pass_._conjugate_decomposition(dag)
    assert result is not None
    front, middle, back = result
    u_front = Operator(dag_to_circuit(front)).data
    u_middle = Operator(dag_to_circuit(middle)).data
    u_back = Operator(dag_to_circuit(back)).data
    u_reconstructed = u_front @ u_middle @ u_back
    assert _op_up_to_global_phase(u_reconstructed, u_before)

def test_qsc_r1_deterministic_pipeline_s3_39():
    """Running the pass twice on the same input gives the same output."""
    qc = QuantumCircuit(1)
    qc.append(AnnotatedOperation(TGate(), [PowerModifier(0.37)]), [0])
    dag1 = circuit_to_dag(qc)
    dag2 = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    out1 = pass_.run(dag1)
    out2 = pass_.run(dag2)
    u1 = Operator(dag_to_circuit(out1)).data
    u2 = Operator(dag_to_circuit(out2)).data
    np.testing.assert_allclose(u1, u2, rtol=1e-09, atol=1e-09)

def test_qsc_r1_canonicalize_idempotent_s3_40():
    """_canonicalize is idempotent: second call returns did_something=False."""
    qc = QuantumCircuit(1)
    qc.append(AnnotatedOperation(AnnotatedOperation(XGate(), [InverseModifier()]), [InverseModifier()]), [0])
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    out_dag, did1 = pass_._canonicalize(dag)
    assert did1 is True
    out_dag2, did2 = pass_._canonicalize(out_dag)
    assert did2 is False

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

def _op_up_to_global_phase_s4(u, v):
    """Return True if u and v agree up to global phase."""
    d = u.shape[0]
    if d == 0:
        return True
    idx = np.unravel_index(np.argmax(np.abs(v)), v.shape)
    if np.abs(v[idx]) < 1e-12:
        return np.allclose(u, v, atol=1e-08)
    phase = u[idx] / v[idx]
    return np.allclose(u, phase * v, atol=1e-07)

def test_qsc_r1_canonicalize_control_modifier_combination_s4_1():
    """Nested control modifiers must combine additively."""
    inner = AnnotatedOperation(XGate(), [ControlModifier(1)])
    outer = AnnotatedOperation(inner, [ControlModifier(2)])
    qc = QuantumCircuit(4)
    qc.append(outer, [0, 1, 2, 3])
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    out_dag, did_something = pass_._canonicalize(dag)
    assert did_something is True
    ops = list(out_dag.op_nodes())
    assert len(ops) == 1
    op = ops[0].op
    assert isinstance(op, AnnotatedOperation)
    assert op.base_op.name == 'x'
    assert len(op.modifiers) == 1
    assert isinstance(op.modifiers[0], ControlModifier)
    assert op.modifiers[0].num_ctrl_qubits == 3

def test_qsc_r1_skip_definition_with_equivalence_library_s4_2():
    """_skip_definition returns True if equiv_lib has entry."""
    from qiskit.circuit.library import SXGate
    eq_lib = EquivalenceLibrary()
    qc = QuantumCircuit(1)
    qc.rz(np.pi / 2, 0)
    qc.sx(0)
    qc.rz(np.pi / 2, 0)
    eq_lib.add_equivalence(HGate(), qc)
    pass_ = OptimizeAnnotated(equivalence_library=eq_lib, basis_gates=['x'])
    assert pass_._skip_definition(HGate()) is True
    assert pass_._skip_definition(XGate()) is True
    assert pass_._skip_definition(TGate()) is False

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

def _make_pass(**kwargs):
    """Construct an OptimizeAnnotated with recurse enabled and a basis_gates list
    so that _top_level_only is False (needed to reach _recurse / _conjugate_reduction)."""
    kwargs.setdefault('basis_gates', ['x', 'h', 's', 't', 'cx', 'rz', 'cz'])
    kwargs.setdefault('recurse', True)
    return OptimizeAnnotated(**kwargs)

class _TypeErrorDefinitionGate(Gate):
    """Gate whose `definition` property raises TypeError."""

    def __init__(self):
        super().__init__('type_err_gate', 1, [])

    @property
    def definition(self):
        raise TypeError('simulated definition extraction failure')

class _AttributeErrorDefinitionGate(Gate):
    """Gate whose `definition` property raises AttributeError.

    The pass catches AttributeError and sets definition = None, which then
    triggers the "unable to optimize" TranspilerError.
    """

    def __init__(self):
        super().__init__('attr_err_gate', 1, [])

    @property
    def definition(self):
        raise AttributeError('simulated missing definition attribute')

def test_qsc_r2_conjugate_decomposition_processed_node_continue_s5_1():
    """Exercise line 246: front_node or back_node already in processed_nodes.

    Build a circuit where a qubit's front and back pointers can point at nodes
    that were already processed in an earlier iteration.  We construct a
    symmetric circuit A = G G^dagger G G^dagger on a single qubit so that the
    outer pair (G, G^dagger) is matched first, then the inner pair is examined
    while the outer nodes are already in processed_nodes.
    """
    qc = QuantumCircuit(1)
    qc.h(0)
    qc.h(0)
    qc.h(0)
    qc.h(0)
    dag = circuit_to_dag(qc)
    opt = _make_pass()
    result = opt._conjugate_decomposition(dag)
    assert result is not None
    front, middle, back = result
    assert front.count_ops().get('h', 0) == 2
    assert back.count_ops().get('h', 0) == 2
    assert middle.count_ops().get('h', 0) == 0
    assert front.global_phase == 0
    assert back.global_phase == 0

def test_qsc_r2_conjugate_decomposition_checked_pair_continue_s5_2():
    """Exercise line 255: (front_node, back_node) already in checked_node_pairs.

    Use a circuit where the same (front, back) pair is re-examined across
    iterations because the front/back pointers are not advanced (the pair is
    not an inverse pair).  A circuit of two non-inverse gates on one qubit
    will cause the pair to be checked and then re-checked.
    """
    qc = QuantumCircuit(1)
    qc.h(0)
    qc.s(0)
    dag = circuit_to_dag(qc)
    opt = _make_pass()
    result = opt._conjugate_decomposition(dag)
    assert result is None

def test_qsc_r2_conjugate_decomposition_multi_qubit_processed_branch_s5_3():
    """Multi-qubit circuit exercising the processed-node continue branch.

    Circuit: H on q0, CX(q0,q1), CX(q0,q1), H on q0.  The two CX gates are
    inverses of each other and share qargs, so they form a front/back pair.
    The H gates on q0 are then examined; the front H and back H are also
    inverses, so they form a second pair.  This exercises the loop where
    processed nodes are skipped.
    """
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(0, 1)
    qc.h(0)
    dag = circuit_to_dag(qc)
    opt = _make_pass()
    result = opt._conjugate_decomposition(dag)
    assert result is not None
    front, middle, back = result
    assert front.count_ops().get('h', 0) == 1
    assert front.count_ops().get('cx', 0) == 1
    assert back.count_ops().get('h', 0) == 1
    assert back.count_ops().get('cx', 0) == 1
    assert middle.count_ops().get('h', 0) == 0
    assert middle.count_ops().get('cx', 0) == 0

def test_qsc_r2_conjugate_reduction_preserves_unitary_action_s5_4():
    """Differential oracle: conjugate reduction must preserve the unitary.

    Build an annotated operation whose base gate has a conjugate decomposition
    (H, CX, CX, H on 2 qubits), wrap it in an AnnotatedOperation with an
    InverseModifier, and verify that the optimized circuit's unitary equals
    the original annotated operation's unitary.
    """
    base = QuantumCircuit(2, name='base')
    base.h(0)
    base.cx(0, 1)
    base.cx(0, 1)
    base.h(0)
    base_gate = base.to_gate()
    annotated = AnnotatedOperation(base_op=base_gate, modifiers=[InverseModifier()])
    qc = QuantumCircuit(2)
    qc.append(annotated, [0, 1])
    ref_op = Operator(annotated)
    ref_unitary = ref_op.data
    dag = circuit_to_dag(qc)
    opt = _make_pass(do_conjugate_reduction=True)
    out_dag = opt.run(dag)
    out_circ = dag_to_circuit(out_dag)
    out_unitary = Operator(out_circ).data
    d = out_unitary.shape[0]
    overlap = abs(np.trace(ref_unitary.conj().T @ out_unitary)) / d
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_conjugate_reduction_identity_on_self_inverse_s5_5():
    """Differential: annotated H^2 (InverseModifier on H) reduces to identity.

    H is self-inverse, so AnnotatedOperation(H, [InverseModifier()]) is H.
    After optimization the circuit's unitary must equal H exactly (up to
    global phase).
    """
    annotated = AnnotatedOperation(base_op=HGate(), modifiers=[InverseModifier()])
    qc = QuantumCircuit(1)
    qc.append(annotated, [0])
    ref = Operator(HGate()).data
    dag = circuit_to_dag(qc)
    opt = _make_pass()
    out_dag = opt.run(dag)
    out_circ = dag_to_circuit(out_dag)
    out = Operator(out_circ).data
    overlap = abs(np.trace(ref.conj().T @ out)) / 2
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_canonicalize_nested_annotated_operations_s5_6():
    """Canonicalization: nested AnnotatedOperations collapse to a single one.

    AnnotatedOperation(AnnotatedOperation(H, [InverseModifier()]), [InverseModifier()])
    should canonicalize to H (since InverseModifier^2 = identity).
    """
    inner = AnnotatedOperation(base_op=HGate(), modifiers=[InverseModifier()])
    outer = AnnotatedOperation(base_op=inner, modifiers=[InverseModifier()])
    qc = QuantumCircuit(1)
    qc.append(outer, [0])
    dag = circuit_to_dag(qc)
    opt = _make_pass()
    out_dag, did_something = opt._canonicalize(dag)
    assert did_something is True
    out_circ = dag_to_circuit(out_dag)
    out_unitary = Operator(out_circ).data
    ref = Operator(HGate()).data
    overlap = abs(np.trace(ref.conj().T @ out_unitary)) / 2
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_canonicalize_power_modifier_composition_s5_7():
    """Canonicalization: PowerModifier(2) on PowerModifier(3) -> PowerModifier(6).

    Verify via unitary: (S^3)^2 = S^6 = Z^3 = Z (since S^4 = Z^2 = I).
    """
    inner = AnnotatedOperation(base_op=SGate(), modifiers=[PowerModifier(3)])
    outer = AnnotatedOperation(base_op=inner, modifiers=[PowerModifier(2)])
    qc = QuantumCircuit(1)
    qc.append(outer, [0])
    dag = circuit_to_dag(qc)
    opt = _make_pass()
    out_dag, did_something = opt._canonicalize(dag)
    assert did_something is True
    out_circ = dag_to_circuit(out_dag)
    out_unitary = Operator(out_circ).data
    ref = Operator(SGate()).data
    ref = ref @ ref
    overlap = abs(np.trace(ref.conj().T @ out_unitary)) / 2
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_conjugate_decomposition_returns_none_for_no_inverse_pair_s5_8():
    """Boundary: circuit with no inverse pair returns None."""
    qc = QuantumCircuit(1)
    qc.h(0)
    qc.t(0)
    qc.s(0)
    dag = circuit_to_dag(qc)
    opt = _make_pass()
    assert opt._conjugate_decomposition(dag) is None

def test_qsc_r2_conjugate_decomposition_empty_circuit_returns_none_s5_9():
    """Boundary: empty circuit returns None (no front_block)."""
    qc = QuantumCircuit(1)
    dag = circuit_to_dag(qc)
    opt = _make_pass()
    assert opt._conjugate_decomposition(dag) is None

def test_qsc_r2_conjugate_decomposition_single_gate_returns_none_s5_10():
    """Boundary: single gate has front_node == back_node -> skipped -> None."""
    qc = QuantumCircuit(1)
    qc.h(0)
    dag = circuit_to_dag(qc)
    opt = _make_pass()
    assert opt._conjugate_decomposition(dag) is None

def test_qsc_r2_conjugate_decomposition_different_qargs_skipped_s5_11():
    """Boundary: front and back nodes on different qubits are not paired."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.h(1)
    dag = circuit_to_dag(qc)
    opt = _make_pass()
    assert opt._conjugate_decomposition(dag) is None

def test_qsc_r2_conjugate_decomposition_phase_rich_inverse_pair_s5_12():
    """Complex-phase input: RZ(theta) followed by RZ(-theta) forms an inverse pair.

    Use a non-trivial angle to ensure the inverse check is not trivially
    satisfied by real/self-inverse gates.
    """
    theta = 0.37
    qc = QuantumCircuit(1)
    qc.rz(theta, 0)
    qc.rz(-theta, 0)
    dag = circuit_to_dag(qc)
    opt = _make_pass()
    result = opt._conjugate_decomposition(dag)
    assert result is not None
    front, middle, back = result
    assert front.count_ops().get('rz', 0) == 1
    assert back.count_ops().get('rz', 0) == 1
    assert middle.count_ops().get('rz', 0) == 0
    orig = Operator(qc).data
    front_u = Operator(dag_to_circuit(front)).data
    back_u = Operator(dag_to_circuit(back)).data
    recon = front_u @ back_u
    overlap = abs(np.trace(orig.conj().T @ recon)) / 2
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_conjugate_reduction_rz_inverse_pair_s5_13():
    """End-to-end: RZ(theta) RZ(-theta) annotated with InverseModifier reduces.

    The base gate has a conjugate decomposition (RZ(theta), RZ(-theta)).
    Wrapping in AnnotatedOperation with InverseModifier and running the pass
    should produce a circuit whose unitary matches the annotated operation.
    """
    theta = 0.73
    base = QuantumCircuit(1, name='rz_pair')
    base.rz(theta, 0)
    base.rz(-theta, 0)
    base_gate = base.to_gate()
    annotated = AnnotatedOperation(base_op=base_gate, modifiers=[InverseModifier()])
    qc = QuantumCircuit(1)
    qc.append(annotated, [0])
    ref = Operator(annotated).data
    dag = circuit_to_dag(qc)
    opt = _make_pass(do_conjugate_reduction=True)
    out_dag = opt.run(dag)
    out_circ = dag_to_circuit(out_dag)
    out = Operator(out_circ).data
    overlap = abs(np.trace(ref.conj().T @ out)) / 2
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_skip_definition_returns_true_for_basis_gate_s5_14():
    """_skip_definition returns True for gates in basis_gates."""
    opt = _make_pass(basis_gates=['x', 'h'])
    assert opt._skip_definition(XGate()) is True
    assert opt._skip_definition(HGate()) is True

def test_qsc_r2_skip_definition_returns_false_for_unknown_gate_s5_15():
    """_skip_definition returns False for gates not in basis_gates."""
    opt = _make_pass(basis_gates=['x', 'h'])
    assert opt._skip_definition(TGate()) is False

def test_qsc_r2_recursively_process_definitions_returns_false_for_skipped_s5_16():
    """_recursively_process_definitions returns False when _skip_definition is True."""
    opt = _make_pass(basis_gates=['x'])
    assert opt._recursively_process_definitions(XGate()) is False

def test_qsc_r2_recursively_process_definitions_annotated_unwraps_s5_17():
    """AnnotatedOperation is unwrapped before processing."""
    opt = _make_pass(basis_gates=['x'])
    annotated = AnnotatedOperation(base_op=XGate(), modifiers=[InverseModifier()])
    assert opt._recursively_process_definitions(annotated) is False

def test_qsc_r2_run_top_level_only_short_circuits_s5_18():
    """When _top_level_only is True and no annotated ops, run returns dag unchanged."""
    qc = QuantumCircuit(1)
    qc.h(0)
    dag = circuit_to_dag(qc)
    opt = OptimizeAnnotated()
    out_dag = opt.run(dag)
    out_circ = dag_to_circuit(out_dag)
    assert out_circ.count_ops().get('h', 0) == 1

def test_qsc_r2_run_inner_returns_did_something_flag_s5_19():
    """_run_inner returns (dag, did_something) tuple."""
    qc = QuantumCircuit(1)
    qc.h(0)
    dag = circuit_to_dag(qc)
    opt = _make_pass()
    out_dag, did_something = opt._run_inner(dag)
    assert isinstance(did_something, bool)
    assert did_something is False

def test_qsc_r2_conjugate_reduce_op_structure_s5_20():
    """_conjugate_reduce_op produces an Instruction named 'optimized' with a definition."""
    base = QuantumCircuit(1, name='base')
    base.h(0)
    base.h(0)
    base_gate = base.to_gate()
    annotated = AnnotatedOperation(base_op=base_gate, modifiers=[InverseModifier()])
    base_dag = circuit_to_dag(base_gate.definition, copy_operations=False)
    opt = _make_pass()
    decomposition = opt._conjugate_decomposition(base_dag)
    assert decomposition is not None
    new_op = opt._conjugate_reduce_op(annotated, decomposition)
    assert new_op.name == 'optimized'
    assert new_op.num_qubits == annotated.num_qubits
    assert new_op.definition is not None
    ref = Operator(annotated).data
    new_u = Operator(new_op.definition).data
    overlap = abs(np.trace(ref.conj().T @ new_u)) / ref.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_conjugate_reduce_op_with_control_modifier_s5_21():
    """_conjugate_reduce_op with a ControlModifier preserves the controlled unitary."""
    base = QuantumCircuit(1, name='base')
    base.h(0)
    base.h(0)
    base_gate = base.to_gate()
    annotated = AnnotatedOperation(base_op=base_gate, modifiers=[ControlModifier(1)])
    base_dag = circuit_to_dag(base_gate.definition, copy_operations=False)
    opt = _make_pass()
    decomposition = opt._conjugate_decomposition(base_dag)
    assert decomposition is not None
    new_op = opt._conjugate_reduce_op(annotated, decomposition)
    assert new_op.num_qubits == 2
    ref = Operator(annotated).data
    new_u = Operator(new_op.definition).data
    overlap = abs(np.trace(ref.conj().T @ new_u)) / ref.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_conjugate_reduction_does_not_break_non_decomposable_s5_22():
    """A base gate with no conjugate decomposition is left untouched."""
    base = QuantumCircuit(1, name='base')
    base.h(0)
    base.t(0)
    base_gate = base.to_gate()
    annotated = AnnotatedOperation(base_op=base_gate, modifiers=[InverseModifier()])
    qc = QuantumCircuit(1)
    qc.append(annotated, [0])
    ref = Operator(annotated).data
    dag = circuit_to_dag(qc)
    opt = _make_pass(do_conjugate_reduction=True)
    out_dag = opt.run(dag)
    out_circ = dag_to_circuit(out_dag)
    out = Operator(out_circ).data
    overlap = abs(np.trace(ref.conj().T @ out)) / 2
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_conjugate_reduction_disabled_s5_23():
    """With do_conjugate_reduction=False, the pass still preserves the unitary."""
    base = QuantumCircuit(1, name='base')
    base.h(0)
    base.h(0)
    base_gate = base.to_gate()
    annotated = AnnotatedOperation(base_op=base_gate, modifiers=[InverseModifier()])
    qc = QuantumCircuit(1)
    qc.append(annotated, [0])
    ref = Operator(annotated).data
    dag = circuit_to_dag(qc)
    opt = _make_pass(do_conjugate_reduction=False)
    out_dag = opt.run(dag)
    out_circ = dag_to_circuit(out_dag)
    out = Operator(out_circ).data
    overlap = abs(np.trace(ref.conj().T @ out)) / 2
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_conjugate_decomposition_three_qubit_chain_s5_24():
    """Three-qubit circuit with a chain of inverse pairs exercises the loop."""
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    qc.cx(1, 2)
    qc.cx(0, 1)
    qc.h(0)
    dag = circuit_to_dag(qc)
    opt = _make_pass()
    result = opt._conjugate_decomposition(dag)
    assert result is not None
    front, middle, back = result
    assert middle.count_ops().get('h', 0) == 0
    assert middle.count_ops().get('cx', 0) == 0
    assert front.count_ops().get('h', 0) == 1
    assert back.count_ops().get('h', 0) == 1
    assert front.count_ops().get('cx', 0) == 2
    assert back.count_ops().get('cx', 0) == 2
    orig = Operator(qc).data
    front_u = Operator(dag_to_circuit(front)).data
    back_u = Operator(dag_to_circuit(back)).data
    recon = front_u @ back_u
    overlap = abs(np.trace(orig.conj().T @ recon)) / 8
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_conjugate_decomposition_phase_rich_rz_chain_s5_25():
    """Phase-rich RZ chain: RZ(a) RZ(b) RZ(-b) RZ(-a) forms two inverse pairs."""
    a, b = (0.37, 0.73)
    qc = QuantumCircuit(1)
    qc.rz(a, 0)
    qc.rz(b, 0)
    qc.rz(-b, 0)
    qc.rz(-a, 0)
    dag = circuit_to_dag(qc)
    opt = _make_pass()
    result = opt._conjugate_decomposition(dag)
    assert result is not None
    front, middle, back = result
    assert front.count_ops().get('rz', 0) == 2
    assert back.count_ops().get('rz', 0) == 2
    assert middle.count_ops().get('rz', 0) == 0
    orig = Operator(qc).data
    front_u = Operator(dag_to_circuit(front)).data
    back_u = Operator(dag_to_circuit(back)).data
    recon = front_u @ back_u
    overlap = abs(np.trace(orig.conj().T @ recon)) / 2
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_conjugate_decomposition_global_phase_zeroed_s5_26():
    """front_circuit and back_circuit have global_phase == 0."""
    qc = QuantumCircuit(1)
    qc.h(0)
    qc.h(0)
    dag = circuit_to_dag(qc)
    opt = _make_pass()
    result = opt._conjugate_decomposition(dag)
    assert result is not None
    front, middle, back = result
    assert front.global_phase == 0
    assert back.global_phase == 0

def test_qsc_r2_conjugate_decomposition_middle_contains_unpaired_s5_27():
    """Middle circuit contains nodes not in any inverse pair."""
    qc = QuantumCircuit(1)
    qc.h(0)
    qc.t(0)
    qc.h(0)
    dag = circuit_to_dag(qc)
    opt = _make_pass()
    result = opt._conjugate_decomposition(dag)
    assert result is not None
    front, middle, back = result
    assert front.count_ops().get('h', 0) == 1
    assert back.count_ops().get('h', 0) == 1
    assert middle.count_ops().get('t', 0) == 1

def test_qsc_r2_recursively_process_definitions_successful_optimization_s5_28():
    """A gate with an annotated op in its definition gets optimized."""
    inner = QuantumCircuit(1, name='inner')
    inner.append(AnnotatedOperation(base_op=HGate(), modifiers=[InverseModifier()]), [0])
    inner_gate = inner.to_gate()
    opt = _make_pass(basis_gates=['x', 'h'])
    result = opt._recursively_process_definitions(inner_gate)
    assert result is True
    assert inner_gate.definition is not None
    out_circ = inner_gate.definition
    out_u = Operator(out_circ).data
    ref = Operator(HGate()).data
    overlap = abs(np.trace(ref.conj().T @ out_u)) / 2
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_recurse_returns_did_something_s5_29():
    """_recurse returns (dag, did_something) and optimizes annotated ops in definitions."""
    inner = QuantumCircuit(1, name='inner')
    inner.append(AnnotatedOperation(base_op=HGate(), modifiers=[InverseModifier()]), [0])
    inner_gate = inner.to_gate()
    qc = QuantumCircuit(1)
    qc.append(inner_gate, [0])
    dag = circuit_to_dag(qc)
    opt = _make_pass(basis_gates=['x', 'h'])
    out_dag, did_something = opt._recurse(dag)
    assert did_something is True

def test_qsc_r2_run_full_pipeline_preserves_unitary_s5_30():
    """Full run() on a circuit with annotated ops preserves the unitary."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.append(AnnotatedOperation(base_op=XGate(), modifiers=[InverseModifier()]), [1])
    qc.cx(0, 1)
    qc.append(AnnotatedOperation(base_op=HGate(), modifiers=[PowerModifier(2)]), [0])
    ref = Operator(qc).data
    dag = circuit_to_dag(qc)
    opt = _make_pass()
    out_dag = opt.run(dag)
    out_circ = dag_to_circuit(out_dag)
    out = Operator(out_circ).data
    overlap = abs(np.trace(ref.conj().T @ out)) / 4
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_conjugate_decomposition_checked_pair_repeated_s5_31():
    """Exercise line 255 by forcing the same (front, back) pair to be re-checked.

    A circuit with a single non-inverse pair on one qubit: the pair is checked
    once, added to checked_node_pairs, and then re-examined in the next
    iteration of the while loop (since active_qubits is repopulated).
    """
    qc = QuantumCircuit(1)
    qc.h(0)
    qc.s(0)
    qc.h(0)
    qc2 = QuantumCircuit(1)
    qc2.h(0)
    qc2.s(0)
    qc2.t(0)
    dag2 = circuit_to_dag(qc2)
    opt = _make_pass()
    result = opt._conjugate_decomposition(dag2)
    assert result is None

# === Segment 6 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit import AnnotatedOperation, Gate, Instruction, Parameter, EquivalenceLibrary
from qiskit.circuit.annotated_operation import InverseModifier, ControlModifier, PowerModifier, _canonicalize_modifiers
from qiskit.circuit.library import XGate, HGate, SGate, TGate, CXGate, CZGate, RZGate
from qiskit.converters import circuit_to_dag, dag_to_circuit
from qiskit.quantum_info import Operator
from qiskit.transpiler.passes.optimization.optimize_annotated import OptimizeAnnotated
from qiskit.transpiler.exceptions import TranspilerError

def _make_pass_s6(**kwargs):
    """Construct an OptimizeAnnotated with recurse enabled and a basis_gates list
    so that _top_level_only is False (needed to reach _recurse / _conjugate_reduction)."""
    kwargs.setdefault('basis_gates', ['x', 'h', 's', 't', 'cx', 'rz', 'cz'])
    kwargs.setdefault('recurse', True)
    return OptimizeAnnotated(**kwargs)

class _TypeErrorDefinitionGate_s6(Instruction):
    """Instruction whose `definition` property raises TypeError.

    Subclass Instruction (not Gate) so that __init__ does not attempt to
    assign to the read-only `definition` property.
    """

    def __init__(self):
        super().__init__('type_err_gate', 1, 0, [])

    @property
    def definition(self):
        raise TypeError('simulated definition extraction failure')

class _AttributeErrorDefinitionGate_s6(Instruction):
    """Instruction whose `definition` property raises AttributeError.

    The pass catches AttributeError and sets definition = None, which then
    triggers the "unable to optimize" TranspilerError.
    """

    def __init__(self):
        super().__init__('attr_err_gate', 1, 0, [])

    @property
    def definition(self):
        raise AttributeError('simulated missing definition attribute')

def test_qsc_r2_recursively_process_definitions_type_error_raises_s6_1():
    """Line 417: TypeError from op.definition is wrapped in TranspilerError."""
    gate = _TypeErrorDefinitionGate_s6()
    opt = _make_pass_s6()
    with pytest.raises(TranspilerError) as excinfo:
        opt._recursively_process_definitions(gate)
    msg = str(excinfo.value)
    assert 'OptimizeAnnotated was unable to extract definition' in msg
    assert 'type_err_gate' in msg
    assert 'simulated definition extraction failure' in msg

def test_qsc_r2_recursively_process_definitions_type_error_via_recurse_s6_2():
    """Same TypeError path, but reached through _recurse on a DAG."""
    gate = _TypeErrorDefinitionGate_s6()
    qc = QuantumCircuit(1)
    qc.append(gate, [0])
    dag = circuit_to_dag(qc)
    opt = _make_pass_s6()
    with pytest.raises(TranspilerError) as excinfo:
        opt._recurse(dag)
    assert 'unable to extract definition' in str(excinfo.value)

def test_qsc_r2_recursively_process_definitions_attribute_error_raises_s6_3():
    """Line 422: AttributeError -> definition=None -> TranspilerError."""
    gate = _AttributeErrorDefinitionGate_s6()
    opt = _make_pass_s6()
    with pytest.raises(TranspilerError) as excinfo:
        opt._recursively_process_definitions(gate)
    msg = str(excinfo.value)
    assert 'OptimizeAnnotated was unable to optimize' in msg
    assert 'attr_err_gate' in msg

def test_qsc_r2_recursively_process_definitions_attribute_error_via_recurse_s6_4():
    """Same AttributeError path reached through _recurse."""
    gate = _AttributeErrorDefinitionGate_s6()
    qc = QuantumCircuit(1)
    qc.append(gate, [0])
    dag = circuit_to_dag(qc)
    opt = _make_pass_s6()
    with pytest.raises(TranspilerError) as excinfo:
        opt._recurse(dag)
    assert 'unable to optimize' in str(excinfo.value)

def test_qsc_r2_recursively_process_definitions_definition_none_raises_s6_5():
    """A gate whose definition is None raises TranspilerError."""

    class _NoneDefinitionGate(Instruction):

        def __init__(self):
            super().__init__('none_def_gate', 1, 0, [])

        @property
        def definition(self):
            return None
    gate = _NoneDefinitionGate()
    opt = _make_pass_s6()
    with pytest.raises(TranspilerError) as excinfo:
        opt._recursively_process_definitions(gate)
    assert 'unable to optimize' in str(excinfo.value)
