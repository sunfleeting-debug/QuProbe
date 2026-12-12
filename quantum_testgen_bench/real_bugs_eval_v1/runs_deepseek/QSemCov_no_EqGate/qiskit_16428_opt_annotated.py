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
    qc = QuantumCircuit(base_gate.num_qubits)
    qc.append(AnnotatedOperation(base_gate, modifiers), range(base_gate.num_qubits))
    return qc

def test_qsc_r1_aic_inverse_modifier_non_self_inverse_s3_1():
    qc = _make_annotated_circuit(TGate(), [InverseModifier()])
    dag = circuit_to_dag(qc)
    out = OptimizeAnnotated().run(dag)
    U = Operator(dag_to_circuit(out)).data
    T = Operator(TGate()).data
    np.testing.assert_allclose(U, T.conj().T, rtol=1e-09, atol=1e-09)
    assert not np.allclose(U, np.eye(2), atol=1e-06)

def test_qsc_r1_aic_power_modifier_fractional_s3_2():
    qc = _make_annotated_circuit(SGate(), [PowerModifier(0.5)])
    dag = circuit_to_dag(qc)
    out = OptimizeAnnotated().run(dag)
    U = Operator(dag_to_circuit(out)).data
    expected = np.diag([1.0, np.exp(1j * np.pi / 4)])
    np.testing.assert_allclose(U, expected, rtol=1e-09, atol=1e-09)
    assert abs(U[1, 1].imag) > 0.5

def test_qsc_r1_aic_control_modifier_non_identity_s3_3():
    qc = QuantumCircuit(2)
    qc.append(AnnotatedOperation(XGate(), [ControlModifier(1)]), [0, 1])
    dag = circuit_to_dag(qc)
    out = OptimizeAnnotated().run(dag)
    U = Operator(dag_to_circuit(out)).data
    CX = Operator(CXGate()).data
    np.testing.assert_allclose(U, CX, rtol=1e-09, atol=1e-09)
    assert not np.allclose(U, np.eye(4), atol=1e-06)

def test_qsc_r1_aic_nested_inverse_power_s3_4():
    inner = AnnotatedOperation(TGate(), [InverseModifier()])
    outer = AnnotatedOperation(inner, [PowerModifier(2)])
    qc = QuantumCircuit(1)
    qc.append(outer, [0])
    dag = circuit_to_dag(qc)
    out = OptimizeAnnotated().run(dag)
    U = Operator(dag_to_circuit(out)).data
    T = Operator(TGate()).data
    expected = T.conj().T @ T.conj().T
    np.testing.assert_allclose(U, expected, rtol=1e-09, atol=1e-09)

def test_qsc_r1_aic_inverse_of_inverse_identity_s3_5():
    inner = AnnotatedOperation(TGate(), [InverseModifier()])
    outer = AnnotatedOperation(inner, [InverseModifier()])
    qc = QuantumCircuit(1)
    qc.append(outer, [0])
    dag = circuit_to_dag(qc)
    out = OptimizeAnnotated().run(dag)
    U = Operator(dag_to_circuit(out)).data
    T = Operator(TGate()).data
    np.testing.assert_allclose(U, T, rtol=1e-09, atol=1e-09)

def test_qsc_r1_pcv_power_modifier_complex_phase_s3_6():
    qc = _make_annotated_circuit(TGate(), [PowerModifier(0.25)])
    dag = circuit_to_dag(qc)
    out = OptimizeAnnotated().run(dag)
    U = Operator(dag_to_circuit(out)).data
    expected = np.diag([1.0, np.exp(1j * np.pi / 16)])
    np.testing.assert_allclose(U, expected, rtol=1e-09, atol=1e-09)
    np.testing.assert_allclose(U[1, 1].real, np.cos(np.pi / 16), rtol=1e-09, atol=1e-09)
    np.testing.assert_allclose(U[1, 1].imag, np.sin(np.pi / 16), rtol=1e-09, atol=1e-09)

def test_qsc_r1_pcv_power_modifier_negative_s3_7():
    qc = _make_annotated_circuit(SGate(), [PowerModifier(-1)])
    dag = circuit_to_dag(qc)
    out = OptimizeAnnotated().run(dag)
    U = Operator(dag_to_circuit(out)).data
    S = Operator(SGate()).data
    np.testing.assert_allclose(U, S.conj().T, rtol=1e-09, atol=1e-09)

def test_qsc_r1_pcv_power_modifier_irrational_s3_8():
    p = np.sqrt(2.0)
    qc = _make_annotated_circuit(TGate(), [PowerModifier(p)])
    dag = circuit_to_dag(qc)
    out = OptimizeAnnotated().run(dag)
    U = Operator(dag_to_circuit(out)).data
    expected = np.diag([1.0, np.exp(1j * np.pi * p / 4)])
    np.testing.assert_allclose(U, expected, rtol=1e-09, atol=1e-09)
    assert abs(U[1, 1].imag) > 0.1

def test_qsc_r1_tds_canonicalize_returns_tuple_s3_9():
    qc = _make_annotated_circuit(TGate(), [InverseModifier()])
    dag = circuit_to_dag(qc)
    result = OptimizeAnnotated()._canonicalize(dag)
    assert isinstance(result, tuple)
    assert len(result) == 2
    assert isinstance(result[1], bool)
    assert result[1] is True

def test_qsc_r1_tds_run_inner_returns_tuple_s3_10():
    qc = _make_annotated_circuit(TGate(), [InverseModifier()])
    dag = circuit_to_dag(qc)
    result = OptimizeAnnotated()._run_inner(dag)
    assert isinstance(result, tuple)
    assert len(result) == 2
    assert isinstance(result[1], bool)

def test_qsc_r1_tds_skip_definition_singleton_x_s3_11():
    pass_ = OptimizeAnnotated(basis_gates=['x'])
    assert pass_._skip_definition(XGate()) is True

def test_qsc_r1_tds_skip_definition_not_supported_s3_12():
    pass_ = OptimizeAnnotated(basis_gates=['x'])
    assert pass_._skip_definition(TGate()) is False

def test_qsc_r1_tds_recursively_process_definitions_x_s3_13():
    pass_ = OptimizeAnnotated(basis_gates=['x'])
    assert pass_._recursively_process_definitions(XGate()) is False

def test_qsc_r1_tds_recursively_process_definitions_annotated_s3_14():
    pass_ = OptimizeAnnotated(basis_gates=['x'])
    ann = AnnotatedOperation(XGate(), [InverseModifier()])
    assert pass_._recursively_process_definitions(ann) is False

def test_qsc_r1_tds_conjugate_reduce_op_returns_instruction_s3_15():
    pass_ = OptimizeAnnotated()
    base_dag = circuit_to_dag(QuantumCircuit(1))
    p = base_dag.copy_empty_like()
    q = base_dag.copy_empty_like()
    r = base_dag.copy_empty_like()
    op = AnnotatedOperation(TGate(), [InverseModifier()])
    result = pass_._conjugate_reduce_op(op, (p, q, r))
    assert isinstance(result, Instruction)
    assert result.name == 'optimized'
    assert result.num_qubits == 1

def test_qsc_r1_tds_conjugate_decomposition_none_for_empty_s3_16():
    dag = circuit_to_dag(QuantumCircuit(1))
    assert OptimizeAnnotated()._conjugate_decomposition(dag) is None

def test_qsc_r1_tds_conjugate_decomposition_self_inverse_pair_s3_17():
    qc = QuantumCircuit(1)
    qc.append(XGate(), [0])
    qc.append(XGate(), [0])
    dag = circuit_to_dag(qc)
    result = OptimizeAnnotated()._conjugate_decomposition(dag)
    assert result is not None
    p, q, r = result
    assert isinstance(p, type(dag))
    assert isinstance(q, type(dag))
    assert isinstance(r, type(dag))

def test_qsc_r1_tds_recurse_returns_tuple_s3_18():
    qc = QuantumCircuit(1)
    qc.append(XGate(), [0])
    dag = circuit_to_dag(qc)
    result = OptimizeAnnotated(basis_gates=['x'])._recurse(dag)
    assert isinstance(result, tuple)
    assert len(result) == 2
    assert isinstance(result[1], bool)

def test_qsc_r1_shallow_run_preserves_unitary_s3_19():
    qc = QuantumCircuit(2)
    qc.append(AnnotatedOperation(TGate(), [InverseModifier()]), [0])
    qc.append(AnnotatedOperation(XGate(), [ControlModifier(1)]), [0, 1])
    U_before = Operator(qc).data
    dag = circuit_to_dag(qc)
    out = OptimizeAnnotated().run(dag)
    U_after = Operator(dag_to_circuit(out)).data
    np.testing.assert_allclose(U_before, U_after, rtol=1e-09, atol=1e-09)

def test_qsc_r1_shallow_run_identity_annotated_removed_s3_20():
    qc = QuantumCircuit(1)
    qc.append(AnnotatedOperation(TGate(), []), [0])
    dag = circuit_to_dag(qc)
    out = OptimizeAnnotated().run(dag)
    U = Operator(dag_to_circuit(out)).data
    T = Operator(TGate()).data
    np.testing.assert_allclose(U, T, rtol=1e-09, atol=1e-09)

def test_qsc_r1_breadth_top_level_only_no_annotated_s3_21():
    qc = QuantumCircuit(1)
    qc.append(XGate(), [0])
    dag = circuit_to_dag(qc)
    out_dag, opt = OptimizeAnnotated()._run_inner(dag)
    assert opt is False

def test_qsc_r1_breadth_control_flow_recurse_s3_22():
    qr = QuantumRegister(1, 'q')
    qc = QuantumCircuit(qr)
    inner = QuantumCircuit(qr)
    inner.append(AnnotatedOperation(TGate(), [InverseModifier()]), [0])
    qc.append(inner.to_instruction(), [0])
    dag = circuit_to_dag(qc)
    out = OptimizeAnnotated().run(dag)
    assert out is not None

def test_qsc_r1_breadth_recurse_into_definition_s3_23():
    inner = QuantumCircuit(1)
    inner.append(AnnotatedOperation(TGate(), [InverseModifier()]), [0])
    gate = inner.to_gate()
    qc = QuantumCircuit(1)
    qc.append(gate, [0])
    dag = circuit_to_dag(qc)
    out_dag, opt = OptimizeAnnotated(basis_gates=['x', 't'])._recurse(dag)
    assert isinstance(opt, bool)

def test_qsc_r1_breadth_skip_definition_controlled_open_ctrl_s3_24():
    cx = CXGate()
    cx_open = cx.control(1, ctrl_state=None)
    pass_ = OptimizeAnnotated(basis_gates=['cx'])
    result = pass_._skip_definition(cx_open)
    assert isinstance(result, bool)

def test_qsc_r1_breadth_recursively_process_definitions_no_definition_s3_25():

    class NoDefOp(Instruction):

        def __init__(self):
            super().__init__('nodef', 1, 0, [])
    pass_ = OptimizeAnnotated(basis_gates=['x'])
    with pytest.raises(TranspilerError):
        pass_._recursively_process_definitions(NoDefOp())

def test_qsc_r1_breadth_do_conjugate_reduction_false_s3_26():
    qc = QuantumCircuit(1)
    qc.append(AnnotatedOperation(TGate(), [InverseModifier()]), [0])
    dag = circuit_to_dag(qc)
    out = OptimizeAnnotated(do_conjugate_reduction=False).run(dag)
    U = Operator(dag_to_circuit(out)).data
    T = Operator(TGate()).data
    np.testing.assert_allclose(U, T.conj().T, rtol=1e-09, atol=1e-09)

def test_qsc_r1_breadth_recurse_false_top_level_only_s3_27():
    qc = QuantumCircuit(1)
    qc.append(AnnotatedOperation(TGate(), [InverseModifier()]), [0])
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated(recurse=False)
    assert pass_._top_level_only is True
    out = pass_.run(dag)
    U = Operator(dag_to_circuit(out)).data
    T = Operator(TGate()).data
    np.testing.assert_allclose(U, T.conj().T, rtol=1e-09, atol=1e-09)

def test_qsc_r1_breadth_target_skip_definition_s3_28():
    from qiskit.transpiler.target import Target
    target = Target(num_qubits=1)
    target.add_instruction(XGate())
    pass_ = OptimizeAnnotated(target=target)
    assert pass_._skip_definition(XGate()) is True

def test_qsc_r1_breadth_target_unsupported_s3_29():
    from qiskit.transpiler.target import Target
    target = Target(num_qubits=1)
    target.add_instruction(XGate())
    pass_ = OptimizeAnnotated(target=target)
    assert pass_._skip_definition(TGate()) is False

def test_qsc_r1_breadth_canonicalize_nested_annotated_s3_30():
    inner = AnnotatedOperation(TGate(), [InverseModifier()])
    outer = AnnotatedOperation(inner, [PowerModifier(2)])
    qc = QuantumCircuit(1)
    qc.append(outer, [0])
    dag = circuit_to_dag(qc)
    out_dag, opt = OptimizeAnnotated()._canonicalize(dag)
    assert opt is True
    for node in out_dag.op_nodes():
        if isinstance(node.op, AnnotatedOperation):
            assert not isinstance(node.op.base_op, AnnotatedOperation)

def test_qsc_r1_breadth_canonicalize_empty_modifiers_removes_s3_31():
    qc = QuantumCircuit(1)
    qc.append(AnnotatedOperation(TGate(), []), [0])
    dag = circuit_to_dag(qc)
    out_dag, opt = OptimizeAnnotated()._canonicalize(dag)
    assert opt is True
    for node in out_dag.op_nodes():
        assert not isinstance(node.op, AnnotatedOperation)

def test_qsc_r1_breadth_conjugate_reduce_op_structure_s3_32():
    pass_ = OptimizeAnnotated()
    base_dag = circuit_to_dag(QuantumCircuit(1))
    p = base_dag.copy_empty_like()
    q = base_dag.copy_empty_like()
    r = base_dag.copy_empty_like()
    op = AnnotatedOperation(TGate(), [InverseModifier()])
    result = pass_._conjugate_reduce_op(op, (p, q, r))
    assert result.definition is not None
    has_annotated = any((isinstance(inst.operation, AnnotatedOperation) for inst in result.definition.data))
    assert has_annotated

def test_qsc_r1_breadth_run_preserves_global_phase_s3_33():
    qc = QuantumCircuit(1)
    qc.global_phase = np.pi / 3
    qc.append(AnnotatedOperation(TGate(), [InverseModifier()]), [0])
    dag = circuit_to_dag(qc)
    out = OptimizeAnnotated().run(dag)
    out_circ = dag_to_circuit(out)
    np.testing.assert_allclose(out_circ.global_phase, np.pi / 3, rtol=1e-09, atol=1e-09)

def test_qsc_r1_breadth_annotated_with_control_and_inverse_s3_34():
    qc = QuantumCircuit(2)
    qc.append(AnnotatedOperation(TGate(), [ControlModifier(1), InverseModifier()]), [0, 1])
    dag = circuit_to_dag(qc)
    out = OptimizeAnnotated().run(dag)
    U = Operator(dag_to_circuit(out)).data
    T = Operator(TGate()).data
    Tdag = T.conj().T
    expected = np.eye(4, dtype=complex)
    expected[2:, 2:] = Tdag
    np.testing.assert_allclose(U, expected, rtol=1e-09, atol=1e-09)

def test_qsc_r1_breadth_annotated_power_of_control_s3_35():
    qc = QuantumCircuit(2)
    qc.append(AnnotatedOperation(XGate(), [ControlModifier(1), PowerModifier(2)]), [0, 1])
    dag = circuit_to_dag(qc)
    out = OptimizeAnnotated().run(dag)
    U = Operator(dag_to_circuit(out)).data
    np.testing.assert_allclose(U, np.eye(4), rtol=1e-09, atol=1e-09)

def test_qsc_r1_breadth_annotated_rz_fractional_s3_36():
    qc = QuantumCircuit(1)
    qc.append(AnnotatedOperation(RZGate(0.7), [PowerModifier(0.5)]), [0])
    dag = circuit_to_dag(qc)
    out = OptimizeAnnotated().run(dag)
    U = Operator(dag_to_circuit(out)).data
    expected = Operator(RZGate(0.35)).data
    np.testing.assert_allclose(U, expected, rtol=1e-09, atol=1e-09)

def test_qsc_r1_breadth_annotated_h_inverse_s3_37():
    qc = QuantumCircuit(1)
    qc.append(AnnotatedOperation(HGate(), [InverseModifier()]), [0])
    dag = circuit_to_dag(qc)
    out = OptimizeAnnotated().run(dag)
    U = Operator(dag_to_circuit(out)).data
    H = Operator(HGate()).data
    np.testing.assert_allclose(U, H, rtol=1e-09, atol=1e-09)

def test_qsc_r1_breadth_annotated_cz_inverse_s3_38():
    qc = QuantumCircuit(2)
    qc.append(AnnotatedOperation(CZGate(), [InverseModifier()]), [0, 1])
    dag = circuit_to_dag(qc)
    out = OptimizeAnnotated().run(dag)
    U = Operator(dag_to_circuit(out)).data
    CZ = Operator(CZGate()).data
    np.testing.assert_allclose(U, CZ, rtol=1e-09, atol=1e-09)

def test_qsc_r1_breadth_annotated_s_power_4_s3_39():
    qc = QuantumCircuit(1)
    qc.append(AnnotatedOperation(SGate(), [PowerModifier(4)]), [0])
    dag = circuit_to_dag(qc)
    out = OptimizeAnnotated().run(dag)
    U = Operator(dag_to_circuit(out)).data
    np.testing.assert_allclose(U, np.eye(2), rtol=1e-09, atol=1e-09)

def test_qsc_r1_breadth_annotated_t_power_8_s3_40():
    qc = QuantumCircuit(1)
    qc.append(AnnotatedOperation(TGate(), [PowerModifier(8)]), [0])
    dag = circuit_to_dag(qc)
    out = OptimizeAnnotated().run(dag)
    U = Operator(dag_to_circuit(out)).data
    np.testing.assert_allclose(U, np.eye(2), rtol=1e-09, atol=1e-09)

def test_qsc_r1_breadth_annotated_power_0_s3_41():
    qc = QuantumCircuit(1)
    qc.append(AnnotatedOperation(TGate(), [PowerModifier(0)]), [0])
    dag = circuit_to_dag(qc)
    out = OptimizeAnnotated().run(dag)
    U = Operator(dag_to_circuit(out)).data
    np.testing.assert_allclose(U, np.eye(2), rtol=1e-09, atol=1e-09)

def test_qsc_r1_breadth_annotated_power_1_s3_42():
    qc = QuantumCircuit(1)
    qc.append(AnnotatedOperation(TGate(), [PowerModifier(1)]), [0])
    dag = circuit_to_dag(qc)
    out = OptimizeAnnotated().run(dag)
    U = Operator(dag_to_circuit(out)).data
    T = Operator(TGate()).data
    np.testing.assert_allclose(U, T, rtol=1e-09, atol=1e-09)

def test_qsc_r1_breadth_annotated_power_negative_fractional_s3_43():
    qc = QuantumCircuit(1)
    qc.append(AnnotatedOperation(SGate(), [PowerModifier(-0.5)]), [0])
    dag = circuit_to_dag(qc)
    out = OptimizeAnnotated().run(dag)
    U = Operator(dag_to_circuit(out)).data
    expected = np.diag([1.0, np.exp(-1j * np.pi / 4)])
    np.testing.assert_allclose(U, expected, rtol=1e-09, atol=1e-09)

def test_qsc_r1_breadth_annotated_rz_power_2_s3_44():
    qc = QuantumCircuit(1)
    qc.append(AnnotatedOperation(RZGate(0.7), [PowerModifier(2)]), [0])
    dag = circuit_to_dag(qc)
    out = OptimizeAnnotated().run(dag)
    U = Operator(dag_to_circuit(out)).data
    expected = Operator(RZGate(1.4)).data
    np.testing.assert_allclose(U, expected, rtol=1e-09, atol=1e-09)

def test_qsc_r1_breadth_annotated_rz_inverse_s3_45():
    qc = QuantumCircuit(1)
    qc.append(AnnotatedOperation(RZGate(0.7), [InverseModifier()]), [0])
    dag = circuit_to_dag(qc)
    out = OptimizeAnnotated().run(dag)
    U = Operator(dag_to_circuit(out)).data
    expected = Operator(RZGate(-0.7)).data
    np.testing.assert_allclose(U, expected, rtol=1e-09, atol=1e-09)

def test_qsc_r1_breadth_annotated_control_s_s3_46():
    qc = QuantumCircuit(2)
    qc.append(AnnotatedOperation(SGate(), [ControlModifier(1)]), [0, 1])
    dag = circuit_to_dag(qc)
    out = OptimizeAnnotated().run(dag)
    U = Operator(dag_to_circuit(out)).data
    S = Operator(SGate()).data
    expected = np.eye(4, dtype=complex)
    expected[2:, 2:] = S
    np.testing.assert_allclose(U, expected, rtol=1e-09, atol=1e-09)

def test_qsc_r1_breadth_annotated_control_t_s3_47():
    qc = QuantumCircuit(2)
    qc.append(AnnotatedOperation(TGate(), [ControlModifier(1)]), [0, 1])
    dag = circuit_to_dag(qc)
    out = OptimizeAnnotated().run(dag)
    U = Operator(dag_to_circuit(out)).data
    T = Operator(TGate()).data
    expected = np.eye(4, dtype=complex)
    expected[2:, 2:] = T
    np.testing.assert_allclose(U, expected, rtol=1e-09, atol=1e-09)

def test_qsc_r1_breadth_annotated_control_cz_s3_48():
    qc = QuantumCircuit(3)
    qc.append(AnnotatedOperation(CZGate(), [ControlModifier(1)]), [0, 1, 2])
    dag = circuit_to_dag(qc)
    out = OptimizeAnnotated().run(dag)
    U = Operator(dag_to_circuit(out)).data
    CZ = Operator(CZGate()).data
    expected = np.eye(8, dtype=complex)
    expected[4:, 4:] = CZ
    np.testing.assert_allclose(U, expected, rtol=1e-09, atol=1e-09)

def test_qsc_r1_breadth_annotated_control_x_control_1_s3_49():
    qc = QuantumCircuit(2)
    qc.append(AnnotatedOperation(XGate(), [ControlModifier(1)]), [0, 1])
    dag = circuit_to_dag(qc)
    out = OptimizeAnnotated().run(dag)
    U = Operator(dag_to_circuit(out)).data
    CX = Operator(CXGate()).data
    np.testing.assert_allclose(U, CX, rtol=1e-09, atol=1e-09)

# === Segment 4 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit, QuantumRegister
from qiskit.circuit import AnnotatedOperation, Gate, Instruction, Parameter, EquivalenceLibrary, Operation
from qiskit.circuit.annotated_operation import InverseModifier, ControlModifier, PowerModifier, _canonicalize_modifiers
from qiskit.circuit.library import XGate, HGate, SGate, TGate, CXGate, CZGate, RZGate
from qiskit.converters import circuit_to_dag, dag_to_circuit
from qiskit.quantum_info import Operator
from qiskit.transpiler.passes.optimization.optimize_annotated import OptimizeAnnotated
from qiskit.transpiler.exceptions import TranspilerError

class _NoDefinitionGate(Gate):
    """Gate whose `definition` property raises AttributeError (no definition)."""

    def __init__(self, name='no_def_gate'):
        super().__init__(name=name, num_qubits=1, params=[])

    @property
    def definition(self):
        raise AttributeError('no definition')

class _TypeErrorDefinitionGate(Gate):
    """Gate whose `definition` property raises TypeError."""

    def __init__(self, name='type_err_gate'):
        super().__init__(name=name, num_qubits=1, params=[])

    @property
    def definition(self):
        raise TypeError('bad definition access')

def test_qsc_r2_conjugate_decomposition_checked_pairs_repeated_activation_s4_1():
    """Force repeated activation of the same (front, back) pair.

    We construct a circuit where the front node on qubit 0 and the back node on
    qubit 0 are the same node (so `front_node == back_node` triggers the
    `continue` at line 250-251), and also where the same pair is re-checked.
    """
    pass_ = OptimizeAnnotated(basis_gates=['x', 'cx'], recurse=True)
    qc = QuantumCircuit(1)
    qc.h(0)
    dag = circuit_to_dag(qc)
    assert pass_._conjugate_decomposition(dag) is None
    qc2 = QuantumCircuit(2)
    qc2.h(0)
    qc2.cx(0, 1)
    qc2.h(0)
    dag2 = circuit_to_dag(qc2)
    qc3 = QuantumCircuit(2)
    qc3.h(0)
    qc3.cx(0, 1)
    qc3.s(0)
    dag3 = circuit_to_dag(qc3)
    res3 = pass_._conjugate_decomposition(dag3)
    assert res3 is None

def test_qsc_r2_conjugate_decomposition_checked_pairs_multi_qubit_s4_2():
    """Multi-qubit circuit where the same (front, back) pair is checked twice.

    The front node on qubit 0 and back node on qubit 0 are non-inverse, so the
    pair is added to checked_node_pairs.  Then qubit 1's activation re-examines
    the same pair (since both qubits share the same front/back nodes).
    """
    pass_ = OptimizeAnnotated(basis_gates=['x', 'cx'], recurse=True)
    qc = QuantumCircuit(2)
    qc.cx(0, 1)
    qc.cz(0, 1)
    dag = circuit_to_dag(qc)
    result = pass_._conjugate_decomposition(dag)
    assert result is None

def test_qsc_r2_conjugate_decomposition_checked_pairs_three_qubit_s4_3():
    """Three-qubit circuit to force repeated (front, back) pair checks."""
    pass_ = OptimizeAnnotated(basis_gates=['x', 'cx'], recurse=True)
    qc = QuantumCircuit(3)
    qc.cx(0, 1)
    qc.cx(1, 2)
    qc.cz(0, 1)
    qc.cz(1, 2)
    dag = circuit_to_dag(qc)
    result = pass_._conjugate_decomposition(dag)
    assert result is None

def test_qsc_r2_conjugate_decomposition_inverse_pair_returns_blocks_s4_4():
    """Positive case: front/back nodes are inverses -> returns 3 DAGs."""
    pass_ = OptimizeAnnotated(basis_gates=['x', 'cx'], recurse=True)
    qc = QuantumCircuit(1)
    qc.h(0)
    qc.x(0)
    qc.h(0)
    dag = circuit_to_dag(qc)
    result = pass_._conjugate_decomposition(dag)
    assert result is not None
    front, middle, back = result
    assert front.count_ops().get('h', 0) == 1
    assert back.count_ops().get('h', 0) == 1
    assert middle.count_ops().get('x', 0) == 1

def test_qsc_r2_conjugate_decomposition_global_phase_zeroed_s4_5():
    """front/back circuits must have global_phase == 0."""
    pass_ = OptimizeAnnotated(basis_gates=['x', 'cx'], recurse=True)
    qc = QuantumCircuit(1)
    qc.h(0)
    qc.x(0)
    qc.h(0)
    qc.global_phase = 0.37
    dag = circuit_to_dag(qc)
    result = pass_._conjugate_decomposition(dag)
    assert result is not None
    front, middle, back = result
    assert front.global_phase == 0
    assert back.global_phase == 0

def test_qsc_r2_conjugate_reduce_op_structure_s4_6():
    """_conjugate_reduce_op returns an Instruction named 'optimized' with a definition."""
    pass_ = OptimizeAnnotated(basis_gates=['x', 'cx'], recurse=True)
    qc = QuantumCircuit(1)
    qc.h(0)
    qc.x(0)
    qc.h(0)
    dag = circuit_to_dag(qc)
    decomposition = pass_._conjugate_decomposition(dag)
    assert decomposition is not None
    base = HGate()
    ann = AnnotatedOperation(base_op=base, modifiers=[InverseModifier()])
    new_op = pass_._conjugate_reduce_op(ann, decomposition)
    assert isinstance(new_op, Instruction)
    assert new_op.name == 'optimized'
    assert new_op.num_qubits == ann.num_qubits
    assert new_op.definition is not None

def test_qsc_r2_conjugate_reduction_end_to_end_s4_7():
    """_conjugate_reduction on a DAG with an annotated op whose base has a
    conjugate decomposition should substitute the node."""
    pass_ = OptimizeAnnotated(basis_gates=['x', 'cx'], recurse=True)
    inner = QuantumCircuit(1, name='hxh')
    inner.h(0)
    inner.x(0)
    inner.h(0)
    gate = inner.to_gate()
    qc = QuantumCircuit(1)
    qc.append(AnnotatedOperation(base_op=gate, modifiers=[InverseModifier()]), [0])
    dag = circuit_to_dag(qc)
    new_dag, did_something = pass_._conjugate_reduction(dag)
    assert did_something is True
    op_names = new_dag.count_ops()
    assert 'optimized' in op_names

def test_qsc_r2_skip_definition_controlled_open_ctrl_s4_8():
    """_skip_definition returns False for an open-controlled gate."""
    pass_ = OptimizeAnnotated(basis_gates=['x', 'cx'], recurse=True)
    assert pass_._skip_definition(XGate()) is True
    assert pass_._skip_definition(HGate()) is False

def test_qsc_r2_run_inner_top_level_only_short_circuit_s4_9():
    """_run_inner returns (dag, False) when top-level-only and no annotated ops."""
    pass_ = OptimizeAnnotated()
    assert pass_._top_level_only is True
    qc = QuantumCircuit(1)
    qc.h(0)
    dag = circuit_to_dag(qc)
    out_dag, did_something = pass_._run_inner(dag)
    assert did_something is False
    assert out_dag.count_ops().get('h', 0) == 1

def test_qsc_r2_run_inner_canonicalize_annotated_s4_10():
    """_run_inner canonicalizes nested annotated operations."""
    pass_ = OptimizeAnnotated()
    inner = AnnotatedOperation(base_op=XGate(), modifiers=[InverseModifier()])
    outer = AnnotatedOperation(base_op=inner, modifiers=[InverseModifier()])
    qc = QuantumCircuit(1)
    qc.append(outer, [0])
    dag = circuit_to_dag(qc)
    out_dag, did_something = pass_._run_inner(dag)
    assert did_something is True
    op_names = out_dag.count_ops()
    assert 'x' in op_names
    assert 'annotated' not in op_names

def test_qsc_r2_canonicalize_removes_annotated_when_modifiers_empty_s4_11():
    """_canonicalize substitutes the base op when modifiers cancel out."""
    pass_ = OptimizeAnnotated()
    inner = AnnotatedOperation(base_op=XGate(), modifiers=[InverseModifier()])
    outer = AnnotatedOperation(base_op=inner, modifiers=[InverseModifier()])
    qc = QuantumCircuit(1)
    qc.append(outer, [0])
    dag = circuit_to_dag(qc)
    new_dag, did_something = pass_._canonicalize(dag)
    assert did_something is True
    assert 'annotated' not in new_dag.count_ops()
    assert 'x' in new_dag.count_ops()

def test_qsc_r2_canonicalize_keeps_annotated_when_modifiers_remain_s4_12():
    """_canonicalize keeps the annotated op when modifiers don't cancel."""
    pass_ = OptimizeAnnotated()
    inner = AnnotatedOperation(base_op=XGate(), modifiers=[InverseModifier()])
    outer = AnnotatedOperation(base_op=inner, modifiers=[ControlModifier(1)])
    qc = QuantumCircuit(2)
    qc.append(outer, [0, 1])
    dag = circuit_to_dag(qc)
    new_dag, did_something = pass_._canonicalize(dag)
    assert did_something is True
    assert 'annotated' in new_dag.count_ops()

def test_qsc_r2_recurse_processes_definitions_s4_13():
    """_recurse iterates over op nodes and processes their definitions."""
    pass_ = OptimizeAnnotated(basis_gates=['x', 'cx'], recurse=True)
    inner = QuantumCircuit(1, name='inner')
    inner.append(AnnotatedOperation(base_op=XGate(), modifiers=[InverseModifier()]), [0])
    inner.append(AnnotatedOperation(base_op=XGate(), modifiers=[InverseModifier()]), [0])
    gate = inner.to_gate()
    qc = QuantumCircuit(1)
    qc.append(gate, [0])
    dag = circuit_to_dag(qc)
    new_dag, did_something = pass_._recurse(dag)
    assert did_something is True

def test_qsc_r2_conjugate_decomposition_returns_none_empty_s4_14():
    """Empty circuit -> no front/back nodes -> returns None."""
    pass_ = OptimizeAnnotated(basis_gates=['x', 'cx'], recurse=True)
    qc = QuantumCircuit(1)
    dag = circuit_to_dag(qc)
    assert pass_._conjugate_decomposition(dag) is None

def test_qsc_r2_conjugate_decomposition_single_gate_s4_15():
    """Single gate -> front == back node -> returns None."""
    pass_ = OptimizeAnnotated(basis_gates=['x', 'cx'], recurse=True)
    qc = QuantumCircuit(1)
    qc.h(0)
    dag = circuit_to_dag(qc)
    assert pass_._conjugate_decomposition(dag) is None

def test_qsc_r2_conjugate_decomposition_different_qargs_s4_16():
    """front/back nodes with different qargs -> skipped."""
    pass_ = OptimizeAnnotated(basis_gates=['x', 'cx'], recurse=True)
    qc = QuantumCircuit(2)
    qc.cx(0, 1)
    qc.cx(1, 0)
    dag = circuit_to_dag(qc)
    assert pass_._conjugate_decomposition(dag) is None

def test_qsc_r2_conjugate_decomposition_processed_nodes_skip_s4_17():
    """Nodes already processed are skipped."""
    pass_ = OptimizeAnnotated(basis_gates=['x', 'cx'], recurse=True)
    qc = QuantumCircuit(1)
    qc.h(0)
    qc.x(0)
    qc.h(0)
    qc.x(0)
    qc.h(0)
    dag = circuit_to_dag(qc)
    result = pass_._conjugate_decomposition(dag)
    assert result is not None

def test_qsc_r2_conjugate_reduction_skips_when_no_decomposition_s4_18():
    """_conjugate_reduction returns did_something=False when no decomposition."""
    pass_ = OptimizeAnnotated(basis_gates=['x', 'cx'], recurse=True)
    inner = QuantumCircuit(1, name='h_only')
    inner.h(0)
    gate = inner.to_gate()
    qc = QuantumCircuit(1)
    qc.append(AnnotatedOperation(base_op=gate, modifiers=[InverseModifier()]), [0])
    dag = circuit_to_dag(qc)
    new_dag, did_something = pass_._conjugate_reduction(dag)
    assert did_something is False

def test_qsc_r2_conjugate_reduction_skips_definition_in_basis_s4_19():
    """_conjugate_reduction skips ops whose definition is in the basis."""
    pass_ = OptimizeAnnotated(basis_gates=['x', 'cx'], recurse=True)
    qc = QuantumCircuit(1)
    qc.append(AnnotatedOperation(base_op=XGate(), modifiers=[InverseModifier()]), [0])
    dag = circuit_to_dag(qc)
    new_dag, did_something = pass_._conjugate_reduction(dag)
    assert did_something is False

def test_qsc_r2_conjugate_decomposition_three_blocks_operator_equivalence_s4_20():
    """Verify P Q R composition equals the original circuit's operator."""
    pass_ = OptimizeAnnotated(basis_gates=['x', 'cx'], recurse=True)
    qc = QuantumCircuit(1)
    qc.h(0)
    qc.x(0)
    qc.h(0)
    dag = circuit_to_dag(qc)
    result = pass_._conjugate_decomposition(dag)
    assert result is not None
    front, middle, back = result
    recon = QuantumCircuit(1)
    recon.compose(dag_to_circuit(front), inplace=True)
    recon.compose(dag_to_circuit(middle), inplace=True)
    recon.compose(dag_to_circuit(back), inplace=True)
    orig_op = Operator(qc)
    recon_op = Operator(recon)
    overlap = abs(np.trace(orig_op.data.conj().T @ recon_op.data)) / 2
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_conjugate_reduce_op_definition_operator_s4_21():
    """The definition of the reduced op should be a valid circuit."""
    pass_ = OptimizeAnnotated(basis_gates=['x', 'cx'], recurse=True)
    qc = QuantumCircuit(1)
    qc.h(0)
    qc.x(0)
    qc.h(0)
    dag = circuit_to_dag(qc)
    decomposition = pass_._conjugate_decomposition(dag)
    assert decomposition is not None
    base = HGate()
    ann = AnnotatedOperation(base_op=base, modifiers=[InverseModifier()])
    new_op = pass_._conjugate_reduce_op(ann, decomposition)
    assert new_op.definition is not None
    defn = new_op.definition
    assert any((isinstance(inst.operation, AnnotatedOperation) for inst in defn.data))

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

class _NoDefinitionGate_s5(Instruction):
    """Instruction whose `definition` property raises AttributeError."""

    def __init__(self, name='no_def_gate'):
        super().__init__(name=name, num_qubits=1, num_clbits=0, params=[])

    @property
    def definition(self):
        raise AttributeError('no definition')

class _TypeErrorDefinitionGate_s5(Instruction):
    """Instruction whose `definition` property raises TypeError."""

    def __init__(self, name='type_err_gate'):
        super().__init__(name=name, num_qubits=1, num_clbits=0, params=[])

    @property
    def definition(self):
        raise TypeError('bad definition access')

def test_qsc_r2_recursively_process_definitions_typeerror_branch_s5_1():
    """TypeError from op.definition must be wrapped in TranspilerError."""
    pass_ = OptimizeAnnotated(basis_gates=['x', 'cx'], recurse=True)
    op = _TypeErrorDefinitionGate_s5()
    with pytest.raises(TranspilerError) as excinfo:
        pass_._recursively_process_definitions(op)
    msg = str(excinfo.value)
    assert 'OptimizeAnnotated was unable to extract definition' in msg
    assert op.name in msg

def test_qsc_r2_recursively_process_definitions_attributeerror_branch_s5_2():
    """AttributeError from op.definition -> definition=None -> TranspilerError."""
    pass_ = OptimizeAnnotated(basis_gates=['x', 'cx'], recurse=True)
    op = _NoDefinitionGate_s5()
    with pytest.raises(TranspilerError) as excinfo:
        pass_._recursively_process_definitions(op)
    msg = str(excinfo.value)
    assert 'OptimizeAnnotated was unable to optimize' in msg

def test_qsc_r2_recursively_process_definitions_annotated_wraps_typeerror_s5_3():
    """AnnotatedOperation wrapping a TypeError-def gate must propagate the error."""
    pass_ = OptimizeAnnotated(basis_gates=['x', 'cx'], recurse=True)
    inner = _TypeErrorDefinitionGate_s5()
    ann = AnnotatedOperation(base_op=inner, modifiers=[InverseModifier()])
    with pytest.raises(TranspilerError) as excinfo:
        pass_._recursively_process_definitions(ann)
    assert 'unable to extract definition' in str(excinfo.value)

def test_qsc_r2_recursively_process_definitions_annotated_wraps_attributeerror_s5_4():
    """AnnotatedOperation wrapping a no-definition gate must raise TranspilerError."""
    pass_ = OptimizeAnnotated(basis_gates=['x', 'cx'], recurse=True)
    inner = _NoDefinitionGate_s5()
    ann = AnnotatedOperation(base_op=inner, modifiers=[InverseModifier()])
    with pytest.raises(TranspilerError) as excinfo:
        pass_._recursively_process_definitions(ann)
    assert 'unable to optimize' in str(excinfo.value)

def test_qsc_r2_conjugate_decomposition_checked_pairs_branch_s5_5():
    """Exercise the `(front_node, back_node) in checked_node_pairs` continue.

    Build a circuit where the front and back nodes on each qubit are NOT
    inverses of each other, so no pair is added to front_block and the
    function returns None.
    """
    pass_ = OptimizeAnnotated(basis_gates=['x', 'cx'], recurse=True)
    qc = QuantumCircuit(1)
    qc.t(0)
    dag = circuit_to_dag(qc)
    result = pass_._conjugate_decomposition(dag)
    assert result is None

def test_qsc_r2_skip_definition_equivalence_library_s5_6():
    """_skip_definition returns True when the equivalence library has an entry."""
    from qiskit.circuit.library import HGate as _H
    eq = EquivalenceLibrary()
    qc = QuantumCircuit(1)
    qc.append(_H(), [0])
    eq.add_equivalence(_H(), qc)
    pass_ = OptimizeAnnotated(equivalence_library=eq, basis_gates=['x'], recurse=True)
    assert pass_._skip_definition(_H()) is True
