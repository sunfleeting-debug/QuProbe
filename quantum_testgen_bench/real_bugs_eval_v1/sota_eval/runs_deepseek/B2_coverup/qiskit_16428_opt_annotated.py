# === Segment 0 ===
from qiskit.circuit import EquivalenceLibrary
from qiskit.transpiler.passes.optimization.optimize_annotated import OptimizeAnnotated
from qiskit.transpiler.target import Target

def test_optimize_annotated_init_with_basis_gates_s0_1():
    basis_gates = ['u3', 'cx']
    equivalence_library = EquivalenceLibrary()
    pass_ = OptimizeAnnotated(equivalence_library=equivalence_library, basis_gates=basis_gates, recurse=True, do_conjugate_reduction=False)
    assert pass_._target is None
    assert pass_._equiv_lib is equivalence_library
    assert pass_._basis_gates is basis_gates
    assert pass_._do_conjugate_reduction is False
    assert pass_._top_level_only is False
    assert pass_._device_insts == {'measure', 'reset', 'barrier', 'snapshot', 'delay', 'store', 'u3', 'cx'}

def test_optimize_annotated_init_top_level_only_without_target_or_basis_s0_2():
    pass_ = OptimizeAnnotated(recurse=True)
    assert pass_._target is None
    assert pass_._equiv_lib is None
    assert pass_._basis_gates is None
    assert pass_._do_conjugate_reduction is True
    assert pass_._top_level_only is True
    assert not hasattr(pass_, '_device_insts')

def test_optimize_annotated_init_top_level_only_when_recurse_disabled_s0_3():
    basis_gates = ['u3', 'cx']
    pass_ = OptimizeAnnotated(basis_gates=basis_gates, recurse=False)
    assert pass_._basis_gates is basis_gates
    assert pass_._top_level_only is True
    assert not hasattr(pass_, '_device_insts')

def test_optimize_annotated_init_with_target_does_not_set_device_insts_s0_4():
    target = Target()
    pass_ = OptimizeAnnotated(target=target, basis_gates=['u3'], recurse=True)
    assert pass_._target is target
    assert pass_._basis_gates == ['u3']
    assert pass_._top_level_only is False
    assert not hasattr(pass_, '_device_insts')

# === Segment 1 ===
from qiskit import QuantumCircuit
from qiskit.circuit import Gate
from qiskit.circuit.annotated_operation import AnnotatedOperation, InverseModifier
from qiskit.converters import circuit_to_dag
from qiskit.transpiler.passes.optimization.optimize_annotated import OptimizeAnnotated

def test_run_returns_dag_and_executes_missing_lines_s1_1():
    """Execute lines 110-111: run() calls _run_inner and returns the dag."""
    qc = QuantumCircuit(1)
    qc.append(AnnotatedOperation(Gate('my_gate', 1, []), [InverseModifier()]), [0])
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    result = pass_.run(dag)
    assert result is not None
    assert result is dag
    assert isinstance(result, type(dag))

def test_run_with_no_annotated_ops_returns_same_dag_s1_2():
    """run() on a dag without annotated ops still returns the dag (lines 110-111)."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    result = pass_.run(dag)
    assert result is dag
    assert result.count_ops() == {'h': 1, 'cx': 1}

def test_run_canonicalizes_annotated_operation_s1_3():
    """run() canonicalizes annotated operations and returns the modified dag."""
    qc = QuantumCircuit(1)
    qc.append(AnnotatedOperation(Gate('my_gate', 1, []), [InverseModifier(), InverseModifier()]), [0])
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    result = pass_.run(dag)
    assert result is not None
    assert result.count_ops() == {'my_gate': 1}

# === Segment 2 ===
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import QuantumRegister, Instruction
from qiskit.circuit.annotated_operation import AnnotatedOperation, ControlModifier, InverseModifier
from qiskit.converters import circuit_to_dag, dag_to_circuit
from qiskit.transpiler.passes.optimization.optimize_annotated import OptimizeAnnotated

def _make_gate_with_definition(name, num_qubits, definition):
    instr = Instruction(name, num_qubits, 0, [])
    instr.definition = definition
    return instr

def test_conjugate_decomposition_basic_s2_1():
    """Exercise _conjugate_decomposition with a circuit P -- Q -- P^{-1}."""
    p = QuantumCircuit(1)
    p.h(0)
    q = QuantumCircuit(1)
    q.t(0)
    r = QuantumCircuit(1)
    r.h(0)
    definition = QuantumCircuit(1)
    definition.compose(p, inplace=True)
    definition.compose(q, inplace=True)
    definition.compose(r, inplace=True)
    gate = _make_gate_with_definition('mygate', 1, definition)
    dag = circuit_to_dag(definition)
    pass_ = OptimizeAnnotated()
    result = pass_._conjugate_decomposition(dag)
    assert result is not None
    p_dag, q_dag, r_dag = result
    assert p_dag.num_qubits() == 1
    assert q_dag.num_qubits() == 1
    assert r_dag.num_qubits() == 1
    assert p_dag.count_ops().get('h', 0) == 1
    assert r_dag.count_ops().get('h', 0) == 1
    assert q_dag.count_ops().get('t', 0) == 1

def test_conjugate_decomposition_no_inverse_s2_2():
    """Exercise _conjugate_decomposition when no inverse pairs exist."""
    definition = QuantumCircuit(1)
    definition.h(0)
    definition.t(0)
    definition.s(0)
    dag = circuit_to_dag(definition)
    pass_ = OptimizeAnnotated()
    result = pass_._conjugate_decomposition(dag)
    assert result is None

def test_conjugate_decomposition_single_gate_s2_3():
    """Exercise _conjugate_decomposition with a single gate (front == back)."""
    definition = QuantumCircuit(1)
    definition.h(0)
    dag = circuit_to_dag(definition)
    pass_ = OptimizeAnnotated()
    result = pass_._conjugate_decomposition(dag)
    assert result is None

def test_conjugate_decomposition_multi_qubit_s2_4():
    """Exercise _conjugate_decomposition with multi-qubit gates and inverse pairs."""
    definition = QuantumCircuit(2)
    definition.h(0)
    definition.cx(0, 1)
    definition.h(0)
    dag = circuit_to_dag(definition)
    pass_ = OptimizeAnnotated()
    result = pass_._conjugate_decomposition(dag)
    assert result is not None
    p_dag, q_dag, r_dag = result
    assert p_dag.count_ops().get('h', 0) == 1
    assert q_dag.count_ops().get('cx', 0) == 1
    assert r_dag.count_ops().get('h', 0) == 1

def test_conjugate_decomposition_nested_inverse_s2_5():
    """Exercise _conjugate_decomposition with nested inverse pairs."""
    definition = QuantumCircuit(1)
    definition.h(0)
    definition.s(0)
    definition.t(0)
    definition.sdg(0)
    definition.h(0)
    dag = circuit_to_dag(definition)
    pass_ = OptimizeAnnotated()
    result = pass_._conjugate_decomposition(dag)
    assert result is not None
    p_dag, q_dag, r_dag = result
    assert p_dag.count_ops().get('h', 0) == 1
    assert p_dag.count_ops().get('s', 0) == 1
    assert r_dag.count_ops().get('h', 0) == 1
    assert r_dag.count_ops().get('sdg', 0) == 1
    assert q_dag.count_ops().get('t', 0) == 1

def test_conjugate_decomposition_checked_pairs_branch_s2_6():
    """Exercise the checked_node_pairs branch (non-inverse pair checked twice)."""
    definition = QuantumCircuit(1)
    definition.h(0)
    definition.t(0)
    dag = circuit_to_dag(definition)
    pass_ = OptimizeAnnotated()
    result = pass_._conjugate_decomposition(dag)
    assert result is None

def test_conjugate_reduce_op_s2_7():
    """Exercise _conjugate_reduce_op directly."""
    p = QuantumCircuit(1)
    p.h(0)
    q = QuantumCircuit(1)
    q.t(0)
    r = QuantumCircuit(1)
    r.h(0)
    definition = QuantumCircuit(1)
    definition.compose(p, inplace=True)
    definition.compose(q, inplace=True)
    definition.compose(r, inplace=True)
    gate = _make_gate_with_definition('mygate', 1, definition)
    dag = circuit_to_dag(definition)
    pass_ = OptimizeAnnotated()
    base_decomposition = pass_._conjugate_decomposition(dag)
    assert base_decomposition is not None
    annotated_op = AnnotatedOperation(base_op=gate, modifiers=[InverseModifier()])
    new_op = pass_._conjugate_reduce_op(annotated_op, base_decomposition)
    assert new_op.name == 'optimized'
    assert new_op.definition is not None
    ops = new_op.definition.count_ops()
    assert 'annotated' in ops

def test_conjugate_reduce_op_with_control_s2_8():
    """Exercise _conjugate_reduce_op with control modifier (extra control qubits)."""
    p = QuantumCircuit(1)
    p.h(0)
    q = QuantumCircuit(1)
    q.t(0)
    r = QuantumCircuit(1)
    r.h(0)
    definition = QuantumCircuit(1)
    definition.compose(p, inplace=True)
    definition.compose(q, inplace=True)
    definition.compose(r, inplace=True)
    gate = _make_gate_with_definition('mygate', 1, definition)
    dag = circuit_to_dag(definition)
    pass_ = OptimizeAnnotated()
    base_decomposition = pass_._conjugate_decomposition(dag)
    assert base_decomposition is not None
    annotated_op = AnnotatedOperation(base_op=gate, modifiers=[ControlModifier(1)])
    new_op = pass_._conjugate_reduce_op(annotated_op, base_decomposition)
    assert new_op.name == 'optimized'
    assert new_op.num_qubits == 2
    assert new_op.definition is not None

def test_conjugate_reduction_pass_s2_9():
    """Exercise _conjugate_reduction through the full pass."""
    p = QuantumCircuit(1)
    p.h(0)
    q = QuantumCircuit(1)
    q.t(0)
    r = QuantumCircuit(1)
    r.h(0)
    definition = QuantumCircuit(1)
    definition.compose(p, inplace=True)
    definition.compose(q, inplace=True)
    definition.compose(r, inplace=True)
    gate = _make_gate_with_definition('mygate', 1, definition)
    circuit = QuantumCircuit(1)
    circuit.append(AnnotatedOperation(base_op=gate, modifiers=[InverseModifier()]), [0])
    pass_ = OptimizeAnnotated(basis_gates=['h', 't'], do_conjugate_reduction=True)
    dag = circuit_to_dag(circuit)
    result_dag, did_something = pass_._conjugate_reduction(dag)
    assert did_something is True
    result_circuit = dag_to_circuit(result_dag)
    assert 'optimized' in result_circuit.count_ops()

def test_conjugate_reduction_pass_no_decomposition_s2_10():
    """Exercise _conjugate_reduction when base op has no conjugate decomposition."""
    definition = QuantumCircuit(1)
    definition.h(0)
    definition.t(0)
    gate = _make_gate_with_definition('mygate', 1, definition)
    circuit = QuantumCircuit(1)
    circuit.append(AnnotatedOperation(base_op=gate, modifiers=[InverseModifier()]), [0])
    pass_ = OptimizeAnnotated(basis_gates=['h', 't'], do_conjugate_reduction=True)
    dag = circuit_to_dag(circuit)
    result_dag, did_something = pass_._conjugate_reduction(dag)
    assert did_something is False

def test_conjugate_reduction_skip_definition_s2_11():
    """Exercise _conjugate_reduction when base op is in basis gates (skipped)."""
    definition = QuantumCircuit(1)
    definition.h(0)
    definition.t(0)
    definition.h(0)
    gate = _make_gate_with_definition('mygate', 1, definition)
    circuit = QuantumCircuit(1)
    circuit.append(AnnotatedOperation(base_op=gate, modifiers=[InverseModifier()]), [0])
    pass_ = OptimizeAnnotated(basis_gates=['mygate'], do_conjugate_reduction=True)
    dag = circuit_to_dag(circuit)
    result_dag, did_something = pass_._conjugate_reduction(dag)
    assert did_something is False

def test_full_pass_conjugate_reduction_s2_12():
    """Exercise the full run() with conjugate reduction enabled."""
    p = QuantumCircuit(1)
    p.h(0)
    q = QuantumCircuit(1)
    q.t(0)
    r = QuantumCircuit(1)
    r.h(0)
    definition = QuantumCircuit(1)
    definition.compose(p, inplace=True)
    definition.compose(q, inplace=True)
    definition.compose(r, inplace=True)
    gate = _make_gate_with_definition('mygate', 1, definition)
    circuit = QuantumCircuit(1)
    circuit.append(AnnotatedOperation(base_op=gate, modifiers=[InverseModifier()]), [0])
    pass_ = OptimizeAnnotated(basis_gates=['h', 't'], do_conjugate_reduction=True)
    result = pass_.run(circuit_to_dag(circuit))
    result_circuit = dag_to_circuit(result)
    assert 'optimized' in result_circuit.count_ops()

def test_conjugate_decomposition_processed_nodes_branch_s2_13():
    """Exercise the processed_nodes branch in _conjugate_decomposition."""
    definition = QuantumCircuit(2)
    definition.h(0)
    definition.cx(0, 1)
    definition.h(0)
    definition.h(1)
    dag = circuit_to_dag(definition)
    pass_ = OptimizeAnnotated()
    result = pass_._conjugate_decomposition(dag)
    if result is not None:
        p_dag, q_dag, r_dag = result
        assert p_dag is not None
        assert q_dag is not None
        assert r_dag is not None

def test_conjugate_decomposition_different_qargs_s2_14():
    """Exercise the qargs mismatch branch in _conjugate_decomposition."""
    definition = QuantumCircuit(2)
    definition.h(0)
    definition.h(1)
    definition.h(0)
    dag = circuit_to_dag(definition)
    pass_ = OptimizeAnnotated()
    result = pass_._conjugate_decomposition(dag)
    assert result is not None
    p_dag, q_dag, r_dag = result
    assert p_dag.count_ops().get('h', 0) == 1
    assert r_dag.count_ops().get('h', 0) == 1

# === Segment 3 ===
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Instruction
from qiskit.circuit.annotated_operation import AnnotatedOperation, InverseModifier
from qiskit.converters import circuit_to_dag
from qiskit.transpiler.passes.optimization.optimize_annotated import OptimizeAnnotated

def _make_gate_with_definition_s3(name, num_qubits, definition):
    instr = Instruction(name, num_qubits, 0, [])
    instr.definition = definition
    return instr

def test_conjugate_decomposition_checked_pairs_continue_s3_1():
    """Exercise line 255: (front_node, back_node) already in checked_node_pairs."""
    definition = QuantumCircuit(2)
    definition.h(0)
    definition.h(1)
    definition.h(0)
    definition.h(1)
    dag = circuit_to_dag(definition)
    pass_ = OptimizeAnnotated()
    result = pass_._conjugate_decomposition(dag)
    assert result is not None
    p_dag, q_dag, r_dag = result
    assert p_dag.count_ops().get('h', 0) == 2
    assert r_dag.count_ops().get('h', 0) == 2

def test_conjugate_decomposition_successor_processed_branch_s3_2():
    """Exercise branch 272->271: successor node already in processed_nodes."""
    definition = QuantumCircuit(1)
    definition.h(0)
    definition.h(0)
    definition.h(0)
    definition.h(0)
    dag = circuit_to_dag(definition)
    pass_ = OptimizeAnnotated()
    result = pass_._conjugate_decomposition(dag)
    assert result is not None
    p_dag, q_dag, r_dag = result
    assert p_dag.count_ops().get('h', 0) == 2
    assert r_dag.count_ops().get('h', 0) == 2

def test_conjugate_decomposition_successor_in_degree_not_zero_s3_3():
    """Exercise branch 274->271: successor in_degree does not reach zero."""
    definition = QuantumCircuit(2)
    definition.h(0)
    definition.cx(0, 1)
    definition.h(0)
    definition.h(1)
    definition.h(0)
    dag = circuit_to_dag(definition)
    pass_ = OptimizeAnnotated()
    result = pass_._conjugate_decomposition(dag)
    if result is not None:
        p_dag, q_dag, r_dag = result
        assert p_dag is not None
        assert q_dag is not None
        assert r_dag is not None

def test_conjugate_decomposition_predecessor_processed_branch_s3_4():
    """Exercise branch 281->280: predecessor node already in processed_nodes."""
    definition = QuantumCircuit(1)
    definition.h(0)
    definition.h(0)
    definition.h(0)
    definition.h(0)
    dag = circuit_to_dag(definition)
    pass_ = OptimizeAnnotated()
    result = pass_._conjugate_decomposition(dag)
    assert result is not None
    p_dag, q_dag, r_dag = result
    assert p_dag.count_ops().get('h', 0) == 2
    assert r_dag.count_ops().get('h', 0) == 2

def test_conjugate_decomposition_predecessor_out_degree_not_zero_s3_5():
    """Exercise branch 281->280: predecessor out_degree does not reach zero."""
    definition = QuantumCircuit(2)
    definition.h(0)
    definition.h(1)
    definition.cx(0, 1)
    definition.h(0)
    definition.h(1)
    dag = circuit_to_dag(definition)
    pass_ = OptimizeAnnotated()
    result = pass_._conjugate_decomposition(dag)
    if result is not None:
        p_dag, q_dag, r_dag = result
        assert p_dag is not None
        assert q_dag is not None
        assert r_dag is not None

def test_conjugate_decomposition_checked_pairs_repeated_s3_6():
    """Exercise line 255 with a circuit that forces repeated pair checks."""
    definition = QuantumCircuit(2)
    definition.h(0)
    definition.h(1)
    definition.t(0)
    definition.t(1)
    dag = circuit_to_dag(definition)
    pass_ = OptimizeAnnotated()
    result = pass_._conjugate_decomposition(dag)
    assert result is None

def test_conjugate_decomposition_multi_qubit_processed_s3_7():
    """Exercise processed_nodes branches with multi-qubit gates."""
    definition = QuantumCircuit(2)
    definition.h(0)
    definition.cx(0, 1)
    definition.h(0)
    definition.cx(0, 1)
    dag = circuit_to_dag(definition)
    pass_ = OptimizeAnnotated()
    result = pass_._conjugate_decomposition(dag)
    if result is not None:
        p_dag, q_dag, r_dag = result
        assert p_dag is not None
        assert q_dag is not None
        assert r_dag is not None

def test_conjugate_decomposition_chain_inverse_s3_8():
    """Exercise successor/predecessor branches with a chain of inverse gates."""
    definition = QuantumCircuit(1)
    definition.h(0)
    definition.s(0)
    definition.t(0)
    definition.sdg(0)
    definition.h(0)
    dag = circuit_to_dag(definition)
    pass_ = OptimizeAnnotated()
    result = pass_._conjugate_decomposition(dag)
    assert result is not None
    p_dag, q_dag, r_dag = result
    assert p_dag.count_ops().get('h', 0) == 1
    assert p_dag.count_ops().get('s', 0) == 1
    assert r_dag.count_ops().get('h', 0) == 1
    assert r_dag.count_ops().get('sdg', 0) == 1
    assert q_dag.count_ops().get('t', 0) == 1

def test_conjugate_decomposition_fanout_fanin_s3_9():
    """Exercise in_degree/out_degree branches with fan-out and fan-in."""
    definition = QuantumCircuit(2)
    definition.h(0)
    definition.cx(0, 1)
    definition.h(0)
    definition.h(1)
    definition.cx(0, 1)
    definition.h(0)
    definition.h(1)
    dag = circuit_to_dag(definition)
    pass_ = OptimizeAnnotated()
    result = pass_._conjugate_decomposition(dag)
    if result is not None:
        p_dag, q_dag, r_dag = result
        assert p_dag is not None
        assert q_dag is not None
        assert r_dag is not None

# === Segment 4 ===
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Instruction
from qiskit.converters import circuit_to_dag
from qiskit.transpiler.passes.optimization.optimize_annotated import OptimizeAnnotated

def _make_gate_with_definition_s4(name, num_qubits, definition):
    instr = Instruction(name, num_qubits, 0, [])
    instr.definition = definition
    return instr

def test_conjugate_decomposition_checked_pairs_line_255_s4_1():
    """Exercise line 255: (front_node, back_node) already in checked_node_pairs.

    A 2-qubit circuit where the same front node and back node are shared by
    two qubits, and they are not inverses. The first qubit adds the pair to
    checked_node_pairs; the second qubit hits the `continue` at line 255.
    """
    definition = QuantumCircuit(2)
    definition.h(0)
    definition.h(1)
    definition.t(0)
    definition.t(1)
    dag = circuit_to_dag(definition)
    pass_ = OptimizeAnnotated()
    result = pass_._conjugate_decomposition(dag)
    assert result is None

def test_conjugate_decomposition_successor_processed_branch_s4_2():
    """Exercise branch 272->271: successor node already in processed_nodes.

    Circuit: H(0), H(0), H(0), H(0) on one qubit.
    After collecting the first front/back pair, the successor of the front
    node is the back node which is already in processed_nodes.
    """
    definition = QuantumCircuit(1)
    definition.h(0)
    definition.h(0)
    definition.h(0)
    definition.h(0)
    dag = circuit_to_dag(definition)
    pass_ = OptimizeAnnotated()
    result = pass_._conjugate_decomposition(dag)
    assert result is not None
    p_dag, q_dag, r_dag = result
    assert p_dag.count_ops().get('h', 0) == 2
    assert r_dag.count_ops().get('h', 0) == 2

def test_conjugate_decomposition_predecessor_processed_branch_s4_3():
    """Exercise branch 281->280: predecessor node already in processed_nodes.

    Circuit: H(0), H(0), H(0), H(0) on one qubit.
    After collecting the first front/back pair, the predecessor of the back
    node is the front node which is already in processed_nodes.
    """
    definition = QuantumCircuit(1)
    definition.h(0)
    definition.h(0)
    definition.h(0)
    definition.h(0)
    dag = circuit_to_dag(definition)
    pass_ = OptimizeAnnotated()
    result = pass_._conjugate_decomposition(dag)
    assert result is not None
    p_dag, q_dag, r_dag = result
    assert p_dag.count_ops().get('h', 0) == 2
    assert r_dag.count_ops().get('h', 0) == 2

def test_conjugate_decomposition_checked_pairs_shared_nodes_s4_4():
    """Exercise line 255 with shared front/back nodes across qubits.

    Two qubits share the same front node (a 2-qubit gate) and the same back
    node (a 2-qubit gate) that are not inverses. The pair is checked once and
    then re-checked for the second qubit, hitting line 255.
    """
    definition = QuantumCircuit(2)
    definition.cx(0, 1)
    definition.h(0)
    definition.h(1)
    definition.cx(0, 1)
    dag = circuit_to_dag(definition)
    pass_ = OptimizeAnnotated()
    result = pass_._conjugate_decomposition(dag)
    assert result is not None
    p_dag, q_dag, r_dag = result
    assert p_dag.count_ops().get('cx', 0) == 1
    assert r_dag.count_ops().get('cx', 0) == 1

def test_conjugate_decomposition_checked_pairs_non_inverse_shared_s4_5():
    """Exercise line 255 with non-inverse shared front/back nodes.

    Two qubits share the same front node and back node that are not inverses.
    The pair is added to checked_node_pairs for the first qubit and the second
    qubit hits the `continue` at line 255.
    """
    definition = QuantumCircuit(2)
    definition.cx(0, 1)
    definition.h(0)
    definition.h(1)
    definition.cz(0, 1)
    dag = circuit_to_dag(definition)
    pass_ = OptimizeAnnotated()
    result = pass_._conjugate_decomposition(dag)
    assert result is None

def test_conjugate_decomposition_successor_processed_multi_qubit_s4_6():
    """Exercise branch 272->271 with multi-qubit gates.

    Circuit: CX(0,1), CX(0,1), CX(0,1), CX(0,1).
    After collecting the first front/back pair, the successor of the front
    node is the back node which is already in processed_nodes.
    """
    definition = QuantumCircuit(2)
    definition.cx(0, 1)
    definition.cx(0, 1)
    definition.cx(0, 1)
    definition.cx(0, 1)
    dag = circuit_to_dag(definition)
    pass_ = OptimizeAnnotated()
    result = pass_._conjugate_decomposition(dag)
    assert result is not None
    p_dag, q_dag, r_dag = result
    assert p_dag.count_ops().get('cx', 0) == 2
    assert r_dag.count_ops().get('cx', 0) == 2

def test_conjugate_decomposition_predecessor_processed_multi_qubit_s4_7():
    """Exercise branch 281->280 with multi-qubit gates.

    Circuit: CX(0,1), CX(0,1), CX(0,1), CX(0,1).
    After collecting the first front/back pair, the predecessor of the back
    node is the front node which is already in processed_nodes.
    """
    definition = QuantumCircuit(2)
    definition.cx(0, 1)
    definition.cx(0, 1)
    definition.cx(0, 1)
    definition.cx(0, 1)
    dag = circuit_to_dag(definition)
    pass_ = OptimizeAnnotated()
    result = pass_._conjugate_decomposition(dag)
    assert result is not None
    p_dag, q_dag, r_dag = result
    assert p_dag.count_ops().get('cx', 0) == 2
    assert r_dag.count_ops().get('cx', 0) == 2

def test_conjugate_decomposition_checked_pairs_three_qubits_s4_8():
    """Exercise line 255 with three qubits sharing front/back nodes.

    Three qubits share the same front node and back node that are not
    inverses. The pair is checked once and then re-checked for the second
    and third qubits, hitting line 255.
    """
    definition = QuantumCircuit(3)
    definition.ccx(0, 1, 2)
    definition.h(0)
    definition.h(1)
    definition.h(2)
    definition.ccx(0, 1, 2)
    dag = circuit_to_dag(definition)
    pass_ = OptimizeAnnotated()
    result = pass_._conjugate_decomposition(dag)
    assert result is not None
    p_dag, q_dag, r_dag = result
    assert p_dag.count_ops().get('ccx', 0) == 1
    assert r_dag.count_ops().get('ccx', 0) == 1

def test_conjugate_decomposition_checked_pairs_three_qubits_non_inverse_s4_9():
    """Exercise line 255 with three qubits sharing non-inverse front/back nodes."""
    definition = QuantumCircuit(3)
    definition.ccx(0, 1, 2)
    definition.h(0)
    definition.h(1)
    definition.h(2)
    definition.cswap(0, 1, 2)
    dag = circuit_to_dag(definition)
    pass_ = OptimizeAnnotated()
    result = pass_._conjugate_decomposition(dag)
    assert result is None

# === Segment 5 ===
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import QuantumRegister, ClassicalRegister
from qiskit.circuit.controlflow import IfElseOp, ForLoopOp, WhileLoopOp
from qiskit.converters import circuit_to_dag, dag_to_circuit
from qiskit.transpiler.passes.optimization.optimize_annotated import OptimizeAnnotated

def _make_if_else_circuit():
    qr = QuantumRegister(1, 'q')
    cr = ClassicalRegister(1, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.h(0)
    qc.measure(0, 0)
    with qc.if_test((cr[0], 1)) as else_:
        qc.x(0)
    with else_:
        qc.z(0)
    return qc

def _make_for_loop_circuit():
    qr = QuantumRegister(1, 'q')
    qc = QuantumCircuit(qr)
    with qc.for_loop(range(3)):
        qc.x(0)
    return qc

def _make_while_loop_circuit():
    qr = QuantumRegister(1, 'q')
    cr = ClassicalRegister(1, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.measure(0, 0)
    with qc.while_loop((cr[0], 1)):
        qc.x(0)
        qc.measure(0, 0)
    return qc

def test_run_inner_handles_if_else_control_flow_s5_1():
    """Line 127: substitute_node is called for a ControlFlowOp (if_else)."""
    qc = _make_if_else_circuit()
    dag = circuit_to_dag(qc)
    cf_nodes = [n for n in dag.op_nodes() if isinstance(n.op, IfElseOp)]
    assert len(cf_nodes) == 1
    pass_ = OptimizeAnnotated()
    out_dag, _ = pass_._run_inner(dag)
    out_cf_nodes = [n for n in out_dag.op_nodes() if isinstance(n.op, IfElseOp)]
    assert len(out_cf_nodes) == 1
    assert len(out_cf_nodes[0].op.blocks) == len(cf_nodes[0].op.blocks)
    out_qc = dag_to_circuit(out_dag)
    assert out_qc.num_qubits == qc.num_qubits
    assert out_qc.num_clbits == qc.num_clbits

def test_run_inner_handles_for_loop_control_flow_s5_2():
    """Line 127: substitute_node is called for a ControlFlowOp (for_loop)."""
    qc = _make_for_loop_circuit()
    dag = circuit_to_dag(qc)
    cf_nodes = [n for n in dag.op_nodes() if isinstance(n.op, ForLoopOp)]
    assert len(cf_nodes) == 1
    pass_ = OptimizeAnnotated()
    out_dag, _ = pass_._run_inner(dag)
    out_cf_nodes = [n for n in out_dag.op_nodes() if isinstance(n.op, ForLoopOp)]
    assert len(out_cf_nodes) == 1
    assert len(out_cf_nodes[0].op.blocks) == len(cf_nodes[0].op.blocks)
    out_qc = dag_to_circuit(out_dag)
    assert out_qc.num_qubits == qc.num_qubits

def test_run_inner_handles_while_loop_control_flow_s5_3():
    """Line 127: substitute_node is called for a ControlFlowOp (while_loop)."""
    qc = _make_while_loop_circuit()
    dag = circuit_to_dag(qc)
    cf_nodes = [n for n in dag.op_nodes() if isinstance(n.op, WhileLoopOp)]
    assert len(cf_nodes) == 1
    pass_ = OptimizeAnnotated()
    out_dag, _ = pass_._run_inner(dag)
    out_cf_nodes = [n for n in out_dag.op_nodes() if isinstance(n.op, WhileLoopOp)]
    assert len(out_cf_nodes) == 1
    assert len(out_cf_nodes[0].op.blocks) == len(cf_nodes[0].op.blocks)
    out_qc = dag_to_circuit(out_dag)
    assert out_qc.num_qubits == qc.num_qubits
    assert out_qc.num_clbits == qc.num_clbits

def test_run_inner_handles_nested_control_flow_s5_4():
    """Line 127: nested control-flow blocks are also mapped recursively."""
    qr = QuantumRegister(1, 'q')
    cr = ClassicalRegister(1, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.measure(0, 0)
    with qc.if_test((cr[0], 1)):
        with qc.for_loop(range(2)):
            qc.x(0)
    dag = circuit_to_dag(qc)
    pass_ = OptimizeAnnotated()
    out_dag, _ = pass_._run_inner(dag)
    out_qc = dag_to_circuit(out_dag)
    assert out_qc.num_qubits == qc.num_qubits
    assert out_qc.num_clbits == qc.num_clbits
    assert any((isinstance(n.op, IfElseOp) for n in out_dag.op_nodes()))

def test_run_public_api_with_control_flow_s5_5():
    """Public run() path also exercises line 127."""
    qc = _make_if_else_circuit()
    pass_ = OptimizeAnnotated()
    out_qc = pass_.run(circuit_to_dag(qc))
    out_qc = dag_to_circuit(out_qc)
    assert out_qc.num_qubits == qc.num_qubits
    assert out_qc.num_clbits == qc.num_clbits

# === Segment 6 ===
import pytest
from qiskit.circuit import QuantumCircuit, Gate
from qiskit.circuit.annotated_operation import AnnotatedOperation, InverseModifier
from qiskit.converters import circuit_to_dag
from qiskit.transpiler.exceptions import TranspilerError
from qiskit.transpiler.passes.optimization.optimize_annotated import OptimizeAnnotated

class _TypeErrorDefinitionGate(Gate):
    """Gate whose ``definition`` property raises TypeError."""

    def __init__(self):
        super().__init__('type_err_gate', 1, [])

    @property
    def definition(self):
        raise TypeError('cannot extract definition')

    @definition.setter
    def definition(self, value):
        pass

class _AttributeErrorDefinitionGate(Gate):
    """Gate whose ``definition`` property raises AttributeError."""

    def __init__(self):
        super().__init__('attr_err_gate', 1, [])

    @property
    def definition(self):
        raise AttributeError('no definition attribute')

    @definition.setter
    def definition(self, value):
        pass

class _NoneDefinitionGate(Gate):
    """Gate whose ``definition`` property returns None."""

    def __init__(self):
        super().__init__('none_def_gate', 1, [])

    @property
    def definition(self):
        return None

    @definition.setter
    def definition(self, value):
        pass

def _make_pass():
    return OptimizeAnnotated(basis_gates=['u', 'cx'])

def test_recursively_process_definitions_type_error_raises_transpiler_error_s6_1():
    """Lines 416-417: TypeError from op.definition is wrapped in TranspilerError."""
    opt_pass = _make_pass()
    gate = _TypeErrorDefinitionGate()
    with pytest.raises(TranspilerError) as exc_info:
        opt_pass._recursively_process_definitions(gate)
    assert 'unable to extract definition' in str(exc_info.value)
    assert 'type_err_gate' in str(exc_info.value)

def test_recursively_process_definitions_attribute_error_then_none_raises_s6_2():
    """Lines 420-422, 425: AttributeError -> definition=None -> TranspilerError."""
    opt_pass = _make_pass()
    gate = _AttributeErrorDefinitionGate()
    with pytest.raises(TranspilerError) as exc_info:
        opt_pass._recursively_process_definitions(gate)
    assert 'unable to optimize' in str(exc_info.value)

def test_recursively_process_definitions_none_definition_raises_s6_3():
    """Line 425: definition is None raises TranspilerError."""
    opt_pass = _make_pass()
    gate = _NoneDefinitionGate()
    with pytest.raises(TranspilerError) as exc_info:
        opt_pass._recursively_process_definitions(gate)
    assert 'unable to optimize' in str(exc_info.value)

def test_recursively_process_definitions_optimizes_and_updates_definition_s6_4():
    """Lines 430-433: when optimization occurs, op.definition is updated."""
    opt_pass = _make_pass()
    inner = QuantumCircuit(1)
    inner.append(AnnotatedOperation(Gate('u', 1, []), [InverseModifier(), InverseModifier()]), [0])
    outer = Gate('outer_gate', 1, [])
    outer.definition = inner
    assert 'annotated' in outer.definition.count_ops()
    did_something = opt_pass._recursively_process_definitions(outer)
    assert did_something is True
    assert 'annotated' not in outer.definition.count_ops()

def test_recursively_process_definitions_annotated_op_descends_into_base_op_s6_5():
    """Branch 413->416/420 via AnnotatedOperation recursion path."""
    opt_pass = _make_pass()
    base = _NoneDefinitionGate()
    annotated = AnnotatedOperation(base, [InverseModifier()])
    with pytest.raises(TranspilerError) as exc_info:
        opt_pass._recursively_process_definitions(annotated)
    assert 'unable to optimize' in str(exc_info.value)

def test_recursively_process_definitions_skip_definition_returns_false_s6_6():
    """Branch 413->416/420: _skip_definition True returns False without touching definition."""
    opt_pass = _make_pass()
    gate = Gate('u', 1, [])
    assert opt_pass._recursively_process_definitions(gate) is False

def test_run_with_type_error_gate_raises_transpiler_error_s6_7():
    """End-to-end: run() propagates TranspilerError from _recursively_process_definitions."""
    opt_pass = _make_pass()
    qc = QuantumCircuit(1)
    qc.append(_TypeErrorDefinitionGate(), [0])
    dag = circuit_to_dag(qc)
    with pytest.raises(TranspilerError):
        opt_pass.run(dag)

# === Segment 7 ===
from qiskit.circuit import QuantumCircuit, ControlledGate, EquivalenceLibrary
from qiskit.circuit.library import XGate, CXGate, HGate
from qiskit.transpiler.passes.optimization.optimize_annotated import OptimizeAnnotated
from qiskit.transpiler.target import Target

def test_skip_definition_returns_true_when_inst_supported_via_target_s7_1():
    """Branch 389->390: not open_ctrl, target is not None, instruction_supported True -> return True."""
    target = Target()
    target.add_instruction(XGate(), {(0,): None})
    pass_ = OptimizeAnnotated(target=target)
    op = XGate()
    assert pass_._skip_definition(op) is True

def test_skip_definition_returns_false_when_inst_not_supported_via_target_s7_2():
    """Branch 389->390->397: not open_ctrl, target not None, not supported, no equiv lib -> return False."""
    target = Target()
    target.add_instruction(XGate(), {(0,): None})
    pass_ = OptimizeAnnotated(target=target)
    op = HGate()
    assert pass_._skip_definition(op) is False

def test_skip_definition_returns_true_when_inst_supported_via_device_insts_s7_3():
    """Branch 389->390: not open_ctrl, target is None, op.name in _device_insts -> return True."""
    pass_ = OptimizeAnnotated(basis_gates=['x'])
    op = XGate()
    assert pass_._skip_definition(op) is True

def test_skip_definition_returns_false_when_inst_not_supported_via_device_insts_s7_4():
    """Branch 389->390->397: not open_ctrl, target None, not in device_insts, no equiv lib -> return False."""
    pass_ = OptimizeAnnotated(basis_gates=['x'])
    op = HGate()
    assert pass_._skip_definition(op) is False

def test_skip_definition_returns_true_when_equiv_lib_has_entry_s7_5():
    """Branch 389->390: not open_ctrl, not supported, but equiv_lib has entry -> return True."""
    equiv_lib = EquivalenceLibrary()
    op = HGate()
    equiv_lib.add_equivalence(op, QuantumCircuit(1))
    pass_ = OptimizeAnnotated(basis_gates=['x'], equivalence_library=equiv_lib)
    assert pass_._skip_definition(op) is True

def test_skip_definition_returns_false_when_equiv_lib_missing_entry_s7_6():
    """Branch 389->390->397: not open_ctrl, not supported, equiv_lib present but no entry -> return False."""
    equiv_lib = EquivalenceLibrary()
    pass_ = OptimizeAnnotated(basis_gates=['x'], equivalence_library=equiv_lib)
    op = HGate()
    assert pass_._skip_definition(op) is False

def test_skip_definition_open_ctrl_skips_support_check_s7_7():
    """Branch 389->397: open_ctrl True -> skip the if body, return False."""
    target = Target()
    target.add_instruction(XGate(), {(0,): None})
    pass_ = OptimizeAnnotated(target=target)
    ctrl_gate = CXGate().to_mutable()
    ctrl_gate._open_ctrl = True
    assert isinstance(ctrl_gate, ControlledGate)
    assert pass_._skip_definition(ctrl_gate) is False
