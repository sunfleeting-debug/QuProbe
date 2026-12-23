# === Segment 0 ===
import pytest
from unittest.mock import MagicMock, patch
from qiskit.circuit import QuantumCircuit, Instruction, EquivalenceLibrary, ControlledGate, Gate, Parameter
from qiskit.circuit.annotated_operation import AnnotatedOperation, InverseModifier, ControlModifier
from qiskit.circuit.library import XGate, ZGate, HGate, CXGate, RZGate
from qiskit.converters import circuit_to_dag, dag_to_circuit
from qiskit.dagcircuit import DAGCircuit
from qiskit.transpiler.exceptions import TranspilerError
from qiskit.transpiler.passes.optimization.optimize_annotated import OptimizeAnnotated
from qiskit.transpiler.target import Target

def _make_annotated_circuit():
    qc = QuantumCircuit(2)
    qc.append(AnnotatedOperation(XGate(), [InverseModifier()]), [0])
    qc.append(AnnotatedOperation(ZGate(), [InverseModifier()]), [1])
    return qc

def test_init_defaults_top_level_only_true_s0_1_s0_1():
    """With no target and no basis_gates, _top_level_only should be True."""
    pass_ = OptimizeAnnotated()
    assert pass_._top_level_only is True
    assert pass_._target is None
    assert pass_._basis_gates is None
    assert pass_._equiv_lib is None
    assert pass_._do_conjugate_reduction is True

def test_init_recurse_false_forces_top_level_only_s0_2_s0_2():
    """recurse=False should force _top_level_only True even with basis_gates."""
    pass_ = OptimizeAnnotated(basis_gates=['x', 'z'], recurse=False)
    assert pass_._top_level_only is True

def test_init_basis_gates_sets_device_insts_s0_3_s0_3():
    """basis_gates should populate _device_insts with basic instructions."""
    pass_ = OptimizeAnnotated(basis_gates=['x', 'cx'])
    assert pass_._top_level_only is False
    assert 'x' in pass_._device_insts
    assert 'cx' in pass_._device_insts
    assert 'measure' in pass_._device_insts
    assert 'barrier' in pass_._device_insts

def test_init_target_sets_top_level_only_false_s0_4_s0_4():
    """Providing a target should make _top_level_only False."""
    target = Target()
    pass_ = OptimizeAnnotated(target=target)
    assert pass_._top_level_only is False
    assert pass_._target is target

def test_init_do_conjugate_reduction_false_s0_5_s0_5():
    """do_conjugate_reduction flag should be stored."""
    pass_ = OptimizeAnnotated(basis_gates=['x'], do_conjugate_reduction=False)
    assert pass_._do_conjugate_reduction is False

def test_run_empty_circuit_s0_6_s0_6():
    """Running on an empty circuit should return an empty DAG."""
    qc = QuantumCircuit(2)
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    result = pass_.run(dag)
    assert isinstance(result, DAGCircuit)
    assert len(result.op_nodes()) == 0

def test_run_no_annotated_ops_top_level_only_s0_7_s0_7():
    """Circuit without annotated ops should be returned unchanged in top-level-only mode."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    result = pass_.run(dag)
    assert result.count_ops().get('h', 0) == 1
    assert result.count_ops().get('cx', 0) == 1

def test_canonicalize_removes_double_inverse_s0_8_s0_8():
    """Two inverse modifiers should cancel out, leaving the base op."""
    qc = QuantumCircuit(1)
    op = AnnotatedOperation(XGate(), [InverseModifier(), InverseModifier()])
    qc.append(op, [0])
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    result = pass_.run(dag)
    ops = result.count_ops()
    assert 'annotated' not in ops
    assert ops.get('x', 0) == 1

def test_canonicalize_nested_annotated_ops_s0_9_s0_9():
    """Nested AnnotatedOperations should be flattened and canonicalized."""
    qc = QuantumCircuit(1)
    inner = AnnotatedOperation(XGate(), [InverseModifier()])
    outer = AnnotatedOperation(inner, [InverseModifier()])
    qc.append(outer, [0])
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    result = pass_.run(dag)
    ops = result.count_ops()
    assert 'annotated' not in ops
    assert ops.get('x', 0) == 1

def test_canonicalize_keeps_single_inverse_s0_10_s0_10():
    """A single inverse modifier should remain as an annotated op."""
    qc = QuantumCircuit(1)
    qc.append(AnnotatedOperation(XGate(), [InverseModifier()]), [0])
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    result = pass_.run(dag)
    ops = result.count_ops()
    assert ops.get('annotated', 0) == 1

def test_canonicalize_control_modifier_preserved_s0_11_s0_11():
    """A control modifier should be preserved after canonicalization."""
    qc = QuantumCircuit(2)
    qc.append(AnnotatedOperation(XGate(), [ControlModifier(1)]), [0, 1])
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    result = pass_.run(dag)
    ops = result.count_ops()
    assert ops.get('annotated', 0) == 1

def test_skip_definition_with_target_supported_s0_12_s0_12():
    """_skip_definition should return True when target supports the op."""
    target = Target()
    target.add_instruction(XGate())
    pass_ = OptimizeAnnotated(target=target)
    assert pass_._skip_definition(XGate()) is True

def test_skip_definition_with_target_unsupported_s0_13_s0_13():
    """_skip_definition should return False when target does not support the op."""
    target = Target()
    target.add_instruction(ZGate())
    pass_ = OptimizeAnnotated(target=target)
    assert pass_._skip_definition(XGate()) is False

def test_skip_definition_with_basis_gates_s0_14_s0_14():
    """_skip_definition should return True when op name is in basis_gates."""
    pass_ = OptimizeAnnotated(basis_gates=['x'])
    assert pass_._skip_definition(XGate()) is True
    assert pass_._skip_definition(ZGate()) is False

def test_skip_definition_with_equiv_lib_s0_15_s0_15():
    """_skip_definition should return True when equivalence library has entry."""
    equiv = EquivalenceLibrary()
    equiv.add_equivalence(XGate(), QuantumCircuit(1))
    pass_ = OptimizeAnnotated(basis_gates=['z'], equivalence_library=equiv)
    assert pass_._skip_definition(XGate()) is True

def test_skip_definition_open_controlled_gate_s0_16_s0_16():
    """Open controlled gates should not be skipped even if supported."""
    target = Target()
    target.add_instruction(CXGate())
    pass_ = OptimizeAnnotated(target=target)
    open_ctrl = CXGate().to_mutable()
    open_ctrl._open_ctrl = True
    assert pass_._skip_definition(open_ctrl) is False

def test_recursively_process_definitions_annotated_op_s0_17_s0_17():
    """_recursively_process_definitions should recurse into base_op of AnnotatedOperation."""
    pass_ = OptimizeAnnotated(basis_gates=['x'])
    op = AnnotatedOperation(XGate(), [InverseModifier()])
    assert pass_._recursively_process_definitions(op) is False

def test_recursively_process_definitions_no_definition_raises_s0_18_s0_18():
    """An op with no definition should raise TranspilerError."""
    pass_ = OptimizeAnnotated(basis_gates=['x'])

    class NoDefGate(Gate):

        def __init__(self):
            super().__init__('nodef', 1, [])
    op = NoDefGate()
    with pytest.raises(TranspilerError, match='unable to optimize'):
        pass_._recursively_process_definitions(op)

def test_recursively_process_definitions_type_error_raises_s0_19_s0_19():
    """A TypeError when accessing definition should raise TranspilerError."""
    pass_ = OptimizeAnnotated(basis_gates=['x'])

    class BadDefGate(Gate):

        def __init__(self):
            super().__init__('baddef', 1, [])

        @property
        def definition(self):
            raise TypeError('bad definition')

        @definition.setter
        def definition(self, value):
            pass
    op = BadDefGate()
    with pytest.raises(TranspilerError, match='unable to extract definition'):
        pass_._recursively_process_definitions(op)

def test_recursively_process_definitions_attribute_error_returns_none_s0_20_s0_20():
    """AttributeError on definition should be treated as None and raise TranspilerError."""
    pass_ = OptimizeAnnotated(basis_gates=['x'])

    class AttrErrGate(Gate):

        def __init__(self):
            super().__init__('attrerr', 1, [])

        @property
        def definition(self):
            raise AttributeError('no attr')

        @definition.setter
        def definition(self, value):
            pass
    op = AttrErrGate()
    with pytest.raises(TranspilerError, match='unable to optimize'):
        pass_._recursively_process_definitions(op)

def test_conjugate_decomposition_no_matching_pairs_s0_21_s0_21():
    """_conjugate_decomposition should return None when no inverse pairs exist."""
    qc = QuantumCircuit(1)
    qc.h(0)
    qc.x(0)
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated(basis_gates=['h', 'x'])
    result = pass_._conjugate_decomposition(dag)
    assert result is None

def test_conjugate_decomposition_finds_inverse_pair_s0_22_s0_22():
    """_conjugate_decomposition should find matching inverse pairs at front/back."""
    qc = QuantumCircuit(1)
    qc.h(0)
    qc.x(0)
    qc.h(0)
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated(basis_gates=['h', 'x'])
    result = pass_._conjugate_decomposition(dag)
    assert result is not None
    front, middle, back = result
    assert front.count_ops().get('h', 0) == 1
    assert back.count_ops().get('h', 0) == 1
    assert middle.count_ops().get('x', 0) == 1

def test_conjugate_decomposition_empty_circuit_s0_23_s0_23():
    """_conjugate_decomposition on empty circuit should return None."""
    qc = QuantumCircuit(1)
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated(basis_gates=['x'])
    result = pass_._conjugate_decomposition(dag)
    assert result is None

def test_conjugate_reduction_no_annotated_ops_s0_24_s0_24():
    """_conjugate_reduction should do nothing when no annotated ops present."""
    qc = QuantumCircuit(1)
    qc.h(0)
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated(basis_gates=['h'])
    result_dag, did_something = pass_._conjugate_reduction(dag)
    assert did_something is False

def test_conjugate_reduction_with_annotated_op_s0_25_s0_25():
    """_conjugate_reduction should reduce an annotated op with conjugate decomposition."""
    qc = QuantumCircuit(1)
    qc.append(AnnotatedOperation(XGate(), [InverseModifier()]), [0])
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated(basis_gates=['h', 'x'])
    result_dag, did_something = pass_._conjugate_reduction(dag)
    assert did_something is False

def test_conjugate_reduction_with_defined_base_op_s0_26_s0_26():
    """_conjugate_reduction should reduce when base op has a definition with inverse pairs."""
    sub = QuantumCircuit(1)
    sub.h(0)
    sub.x(0)
    sub.h(0)

    class HXHGate(Gate):

        def __init__(self):
            super().__init__('hxh', 1, [])

        @property
        def definition(self):
            return sub

        @definition.setter
        def definition(self, value):
            pass
    qc = QuantumCircuit(1)
    qc.append(AnnotatedOperation(HXHGate(), [InverseModifier()]), [0])
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated(basis_gates=['h', 'x'])
    result_dag, did_something = pass_._conjugate_reduction(dag)
    assert did_something is True
    ops = result_dag.count_ops()
    assert 'optimized' in ops

def test_conjugate_reduce_op_structure_s0_27_s0_27():
    """_conjugate_reduce_op should produce an Instruction with a definition."""
    qc = QuantumCircuit(1)
    qc.h(0)
    qc.x(0)
    qc.h(0)
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated(basis_gates=['h', 'x'])
    decomposition = pass_._conjugate_decomposition(dag)
    assert decomposition is not None
    op = AnnotatedOperation(XGate(), [InverseModifier()])
    new_op = pass_._conjugate_reduce_op(op, decomposition)
    assert new_op.name == 'optimized'
    assert new_op.definition is not None

def test_conjugate_reduce_op_with_control_modifier_s0_28_s0_28():
    """_conjugate_reduce_op should handle control modifiers correctly."""
    qc = QuantumCircuit(1)
    qc.h(0)
    qc.x(0)
    qc.h(0)
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated(basis_gates=['h', 'x'])
    decomposition = pass_._conjugate_decomposition(dag)
    assert decomposition is not None
    op = AnnotatedOperation(XGate(), [ControlModifier(1)])
    new_op = pass_._conjugate_reduce_op(op, decomposition)
    assert new_op.name == 'optimized'
    assert new_op.num_qubits == 2

def test_recurse_no_ops_s0_29_s0_29():
    """_recurse on empty dag should return False."""
    qc = QuantumCircuit(1)
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated(basis_gates=['x'])
    result_dag, did_something = pass_._recurse(dag)
    assert did_something is False

def test_recurse_with_supported_op_s0_30_s0_30():
    """_recurse should skip ops that are in basis_gates."""
    qc = QuantumCircuit(1)
    qc.x(0)
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated(basis_gates=['x'])
    result_dag, did_something = pass_._recurse(dag)
    assert did_something is False

def test_recurse_with_unsupported_op_with_definition_s0_31_s0_31():
    """_recurse should process ops not in basis_gates that have definitions."""
    sub = QuantumCircuit(1)
    sub.append(AnnotatedOperation(XGate(), [InverseModifier(), InverseModifier()]), [0])

    class WrapperGate(Gate):

        def __init__(self):
            super().__init__('wrapper', 1, [])

        @property
        def definition(self):
            return sub

        @definition.setter
        def definition(self, value):
            pass
    qc = QuantumCircuit(1)
    qc.append(WrapperGate(), [0])
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated(basis_gates=['x'])
    result_dag, did_something = pass_._recurse(dag)
    assert did_something is True

def test_run_with_control_flow_op_s0_32_s0_32():
    """Control flow ops should be mapped through the pass."""
    qc = QuantumCircuit(2, 1)
    body = QuantumCircuit(2, 1)
    body.append(AnnotatedOperation(XGate(), [InverseModifier(), InverseModifier()]), [0])
    body.measure(0, 0)
    qc.if_test((qc.clbits[0], 1), body, [0, 1], [0])
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    result = pass_.run(dag)
    assert isinstance(result, DAGCircuit)

def test_run_top_level_only_skips_recurse_and_conjugate_s0_33_s0_33():
    """In top-level-only mode, _recurse and _conjugate_reduction should not run."""
    qc = QuantumCircuit(1)
    qc.append(AnnotatedOperation(XGate(), [InverseModifier()]), [0])
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    assert pass_._top_level_only is True
    with patch.object(pass_, '_recurse') as mock_recurse, patch.object(pass_, '_conjugate_reduction') as mock_conj:
        pass_.run(dag)
        mock_recurse.assert_not_called()
        mock_conj.assert_not_called()

def test_run_do_conjugate_reduction_false_skips_s0_34_s0_34():
    """When do_conjugate_reduction is False, _conjugate_reduction should not run."""
    qc = QuantumCircuit(1)
    qc.append(AnnotatedOperation(XGate(), [InverseModifier()]), [0])
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated(basis_gates=['x'], do_conjugate_reduction=False)
    with patch.object(pass_, '_conjugate_reduction') as mock_conj:
        pass_.run(dag)
        mock_conj.assert_not_called()

def test_run_inner_returns_tuple_s0_35_s0_35():
    """_run_inner should return a tuple of (DAGCircuit, bool)."""
    qc = QuantumCircuit(1)
    qc.append(AnnotatedOperation(XGate(), [InverseModifier(), InverseModifier()]), [0])
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    result = pass_._run_inner(dag)
    assert isinstance(result, tuple)
    assert len(result) == 2
    assert isinstance(result[0], DAGCircuit)
    assert isinstance(result[1], bool)

def test_canonicalize_returns_tuple_s0_36_s0_36():
    """_canonicalize should return (DAGCircuit, bool)."""
    qc = QuantumCircuit(1)
    qc.append(AnnotatedOperation(XGate(), [InverseModifier(), InverseModifier()]), [0])
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    result_dag, did_something = pass_._canonicalize(dag)
    assert isinstance(result_dag, DAGCircuit)
    assert did_something is True

def test_canonicalize_no_annotated_ops_s0_37_s0_37():
    """_canonicalize with no annotated ops should return False."""
    qc = QuantumCircuit(1)
    qc.h(0)
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    result_dag, did_something = pass_._canonicalize(dag)
    assert did_something is False

def test_canonicalize_control_and_inverse_modifiers_s0_38_s0_38():
    """Canonicalization should handle combined control and inverse modifiers."""
    qc = QuantumCircuit(2)
    op = AnnotatedOperation(XGate(), [ControlModifier(1), InverseModifier()])
    qc.append(op, [0, 1])
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    result_dag, did_something = pass_._canonicalize(dag)
    assert did_something is True
    ops = result_dag.count_ops()
    assert ops.get('annotated', 0) == 1

def test_conjugate_decomposition_multiple_qubits_s0_39_s0_39():
    """_conjugate_decomposition should handle multi-qubit inverse pairs."""
    qc = QuantumCircuit(2)
    qc.cx(0, 1)
    qc.h(0)
    qc.cx(0, 1)
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated(basis_gates=['cx', 'h'])
    result = pass_._conjugate_decomposition(dag)
    assert result is not None
    front, middle, back = result
    assert front.count_ops().get('cx', 0) == 1
    assert back.count_ops().get('cx', 0) == 1
    assert middle.count_ops().get('h', 0) == 1

def test_conjugate_decomposition_single_op_circuit_s0_40_s0_40():
    """Single op circuit should return None (front == back)."""
    qc = QuantumCircuit(1)
    qc.h(0)
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated(basis_gates=['h'])
    result = pass_._conjugate_decomposition(dag)
    assert result is None

def test_conjugate_decomposition_non_inverse_pair_s0_41_s0_41():
    """Non-inverse ops at front/back should return None."""
    qc = QuantumCircuit(1)
    qc.h(0)
    qc.x(0)
    qc.z(0)
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated(basis_gates=['h', 'x', 'z'])
    result = pass_._conjugate_decomposition(dag)
    assert result is None

def test_run_preserves_global_phase_s0_42_s0_42():
    """Global phase should be preserved through the pass."""
    qc = QuantumCircuit(1)
    qc.global_phase = 0.5
    qc.append(AnnotatedOperation(XGate(), [InverseModifier(), InverseModifier()]), [0])
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    result = pass_.run(dag)
    assert result.global_phase == pytest.approx(0.5)

def test_run_with_parameterized_annotated_op_s0_43_s0_43():
    """Annotated ops with parameterized base ops should be handled."""
    theta = Parameter('theta')
    qc = QuantumCircuit(1)
    qc.append(AnnotatedOperation(RZGate(theta), [InverseModifier()]), [0])
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    result = pass_.run(dag)
    assert isinstance(result, DAGCircuit)
    assert result.count_ops().get('annotated', 0) == 1

def test_skip_definition_controlled_gate_not_open_s0_44_s0_44():
    """Controlled gate with _open_ctrl False should be checked normally."""
    target = Target()
    target.add_instruction(CXGate())
    pass_ = OptimizeAnnotated(target=target)
    ctrl = CXGate().to_mutable()
    ctrl._open_ctrl = False
    assert pass_._skip_definition(ctrl) is True

def test_skip_definition_no_target_no_basis_gates_s0_45_s0_45():
    """With no target and no basis_gates, _device_insts may not exist."""
    pass_ = OptimizeAnnotated()
    assert not hasattr(pass_, '_device_insts')

def test_conjugate_reduction_skips_supported_base_op_s0_46_s0_46():
    """_conjugate_reduction should skip base ops that are in basis_gates."""
    qc = QuantumCircuit(1)
    qc.append(AnnotatedOperation(XGate(), [InverseModifier()]), [0])
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated(basis_gates=['x'])
    result_dag, did_something = pass_._conjugate_reduction(dag)
    assert did_something is False

def test_run_returns_dag_not_circuit_s0_47_s0_47():
    """run() should return a DAGCircuit, not a QuantumCircuit."""
    qc = QuantumCircuit(1)
    qc.h(0)
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    result = pass_.run(dag)
    assert isinstance(result, DAGCircuit)
    assert not isinstance(result, QuantumCircuit)

# === Segment 1 ===
def test_conjugate_reduce_op_uses_r_dag_not_p_dag_s1_1():
    """_conjugate_reduce_op must compose r_dag (P^{-1}) after the annotated op, not p_dag again."""
    from qiskit import QuantumCircuit
    from qiskit.circuit import Instruction
    from qiskit.circuit.annotated_operation import AnnotatedOperation, InverseModifier
    from qiskit.dagcircuit import DAGCircuit
    from qiskit.converters import circuit_to_dag
    from qiskit.transpiler.passes.optimization.optimize_annotated import OptimizeAnnotated
    p_circ = QuantumCircuit(1)
    p_circ.s(0)
    q_circ = QuantumCircuit(1)
    q_circ.x(0)
    r_circ = QuantumCircuit(1)
    r_circ.sdg(0)
    p_dag = circuit_to_dag(p_circ)
    q_dag = circuit_to_dag(q_circ)
    r_dag = circuit_to_dag(r_circ)
    base_op = Instruction('mygate', num_qubits=1, num_clbits=0, params=[])
    op = AnnotatedOperation(base_op=base_op, modifiers=[InverseModifier()])
    pass_ = OptimizeAnnotated()
    result = pass_._conjugate_reduce_op(op, (p_dag, q_dag, r_dag))
    defn = result.definition
    ops = defn.count_ops()
    assert ops.get('s', 0) == 1, f"Expected exactly one 's' gate, got {ops}"
    assert ops.get('sdg', 0) == 1, f"Expected exactly one 'sdg' gate, got {ops}"
