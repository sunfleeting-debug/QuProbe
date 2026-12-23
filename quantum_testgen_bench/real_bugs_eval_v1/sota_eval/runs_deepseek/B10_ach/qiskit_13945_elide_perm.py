# === Segment 0 ===
import logging
from unittest.mock import MagicMock, patch
import pytest
from qiskit.circuit import QuantumCircuit, QuantumRegister
from qiskit.converters import circuit_to_dag, dag_to_circuit
from qiskit.transpiler import PassManager
from qiskit.transpiler.passes.optimization.elide_permutations import ElidePermutations
from qiskit.transpiler.layout import Layout

def _make_swap_circuit():
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.swap(0, 1)
    qc.cx(1, 2)
    return qc

def test_elide_permutations_is_transformation_pass_s0_1():
    from qiskit.transpiler.basepasses import TransformationPass
    assert isinstance(ElidePermutations(), TransformationPass)

def test_elide_permutations_run_returns_dag_s0_2():
    qc = _make_swap_circuit()
    dag = circuit_to_dag(qc)
    pass_ = ElidePermutations()
    result = pass_.run(dag)
    assert result is not None
    from qiskit.dagcircuit import DAGCircuit
    assert isinstance(result, DAGCircuit)

def test_elide_permutations_removes_swap_gate_s0_3():
    qc = _make_swap_circuit()
    dag = circuit_to_dag(qc)
    pass_ = ElidePermutations()
    result = pass_.run(dag)
    out_circuit = dag_to_circuit(result)
    swap_ops = [inst for inst in out_circuit.data if inst.operation.name == 'swap']
    assert len(swap_ops) == 0

def test_elide_permutations_preserves_non_swap_gates_s0_4():
    qc = _make_swap_circuit()
    dag = circuit_to_dag(qc)
    pass_ = ElidePermutations()
    result = pass_.run(dag)
    out_circuit = dag_to_circuit(result)
    names = [inst.operation.name for inst in out_circuit.data]
    assert 'h' in names
    assert 'cx' in names

def test_elide_permutations_sets_original_layout_s0_5():
    qc = _make_swap_circuit()
    dag = circuit_to_dag(qc)
    pass_ = ElidePermutations()
    pass_.run(dag)
    assert pass_.property_set['original_layout'] is not None
    assert isinstance(pass_.property_set['original_layout'], Layout)

def test_elide_permutations_sets_original_qubit_indices_s0_6():
    qc = _make_swap_circuit()
    dag = circuit_to_dag(qc)
    pass_ = ElidePermutations()
    pass_.run(dag)
    indices = pass_.property_set['original_qubit_indices']
    assert indices is not None
    assert set(indices.values()) == {0, 1, 2}

def test_elide_permutations_sets_virtual_permutation_layout_s0_7():
    qc = _make_swap_circuit()
    dag = circuit_to_dag(qc)
    pass_ = ElidePermutations()
    pass_.run(dag)
    vpl = pass_.property_set['virtual_permutation_layout']
    assert vpl is not None
    assert isinstance(vpl, Layout)

def test_elide_permutations_returns_dag_when_layout_already_set_s0_8(caplog):
    qc = _make_swap_circuit()
    dag = circuit_to_dag(qc)
    pass_ = ElidePermutations()
    pass_.property_set['layout'] = Layout({qc.qubits[0]: 0})
    with caplog.at_level(logging.WARNING):
        result = pass_.run(dag)
    assert result is dag
    assert any(('layout' in rec.message.lower() for rec in caplog.records))

def test_elide_permutations_no_swaps_returns_dag_s0_9():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    dag = circuit_to_dag(qc)
    pass_ = ElidePermutations()
    result = pass_.run(dag)
    assert result is not None
    out_circuit = dag_to_circuit(result)
    assert len(out_circuit.data) == 2

def test_elide_permutations_empty_circuit_s0_10():
    qc = QuantumCircuit(2)
    dag = circuit_to_dag(qc)
    pass_ = ElidePermutations()
    result = pass_.run(dag)
    assert result is not None

def test_elide_permutations_composes_existing_virtual_permutation_layout_s0_11():
    qc = _make_swap_circuit()
    dag = circuit_to_dag(qc)
    pass_ = ElidePermutations()
    initial_layout = Layout({qc.qubits[0]: 0, qc.qubits[1]: 1, qc.qubits[2]: 2})
    pass_.property_set['virtual_permutation_layout'] = initial_layout
    pass_.run(dag)
    vpl = pass_.property_set['virtual_permutation_layout']
    assert vpl is not None
    assert isinstance(vpl, Layout)

def test_elide_permutations_preserves_existing_original_qubit_indices_s0_12():
    qc = _make_swap_circuit()
    dag = circuit_to_dag(qc)
    pass_ = ElidePermutations()
    sentinel = {qc.qubits[0]: 99}
    pass_.property_set['original_qubit_indices'] = sentinel
    pass_.run(dag)
    assert pass_.property_set['original_qubit_indices'] is sentinel

def test_elide_permutations_in_pass_manager_s0_13():
    qc = _make_swap_circuit()
    pm = PassManager([ElidePermutations()])
    out = pm.run(qc)
    swap_ops = [inst for inst in out.data if inst.operation.name == 'swap']
    assert len(swap_ops) == 0

def test_elide_permutations_multiple_swaps_s0_14():
    qc = QuantumCircuit(4)
    qc.h(0)
    qc.swap(0, 1)
    qc.swap(2, 3)
    qc.cx(1, 2)
    dag = circuit_to_dag(qc)
    pass_ = ElidePermutations()
    result = pass_.run(dag)
    out_circuit = dag_to_circuit(result)
    swap_ops = [inst for inst in out_circuit.data if inst.operation.name == 'swap']
    assert len(swap_ops) == 0

def test_elide_permutations_returns_dag_when_rust_returns_none_s0_15():
    qc = _make_swap_circuit()
    dag = circuit_to_dag(qc)
    pass_ = ElidePermutations()
    with patch('qiskit.transpiler.passes.optimization.elide_permutations.elide_permutations_rs.run', return_value=None):
        result = pass_.run(dag)
    assert result is dag

def test_elide_permutations_uses_rust_result_s0_16():
    qc = _make_swap_circuit()
    dag = circuit_to_dag(qc)
    pass_ = ElidePermutations()
    new_dag = circuit_to_dag(QuantumCircuit(3))
    qubit_mapping = [0, 1, 2]
    with patch('qiskit.transpiler.passes.optimization.elide_permutations.elide_permutations_rs.run', return_value=(new_dag, qubit_mapping)):
        result = pass_.run(dag)
    assert result is new_dag
    assert pass_.property_set['original_layout'] is not None
    assert pass_.property_set['virtual_permutation_layout'] is not None

# === Segment 1 ===
import logging
from unittest.mock import patch
import pytest
from qiskit.circuit import QuantumCircuit, QuantumRegister
from qiskit.converters import circuit_to_dag
from qiskit.transpiler.passes.optimization.elide_permutations import ElidePermutations
from qiskit.transpiler.layout import Layout

def _make_dag(n_qubits=3):
    qc = QuantumCircuit(QuantumRegister(n_qubits, 'q'))
    if n_qubits >= 1:
        qc.h(0)
    if n_qubits >= 2:
        qc.cx(0, 1)
    return circuit_to_dag(qc)

def test_run_returns_dag_when_layout_already_set_s1_1(caplog):
    """If a layout is already present, pass should warn and return the input dag unchanged."""
    pass_ = ElidePermutations()
    dag = _make_dag()
    pass_.property_set['layout'] = Layout({dag.qubits[0]: 0})
    with caplog.at_level(logging.WARNING):
        result = pass_.run(dag)
    assert result is dag
    assert any(('not valid after a layout has been set' in rec.message for rec in caplog.records))

def test_run_returns_dag_when_rust_returns_none_s1_2():
    """When the Rust accelerator returns None, the original dag is returned untouched."""
    pass_ = ElidePermutations()
    dag = _make_dag()
    with patch('qiskit.transpiler.passes.optimization.elide_permutations.elide_permutations_rs.run', return_value=None):
        result = pass_.run(dag)
    assert result is dag
    assert pass_.property_set['original_layout'] is None
    assert pass_.property_set['virtual_permutation_layout'] is None

def test_run_sets_original_layout_and_qubit_indices_s1_3():
    """On success, original_layout and original_qubit_indices are populated."""
    pass_ = ElidePermutations()
    dag = _make_dag(3)
    new_dag = _make_dag(3)
    qubit_mapping = [0, 1, 2]
    with patch('qiskit.transpiler.passes.optimization.elide_permutations.elide_permutations_rs.run', return_value=(new_dag, qubit_mapping)):
        result = pass_.run(dag)
    assert result is new_dag
    assert pass_.property_set['original_layout'] is not None
    assert pass_.property_set['original_qubit_indices'] == {dag.qubits[0]: 0, dag.qubits[1]: 1, dag.qubits[2]: 2}

def test_run_preserves_existing_original_qubit_indices_s1_4():
    """If original_qubit_indices is already set, it must not be overwritten."""
    pass_ = ElidePermutations()
    dag = _make_dag(2)
    new_dag = _make_dag(2)
    sentinel = {'sentinel': 42}
    pass_.property_set['original_qubit_indices'] = sentinel
    with patch('qiskit.transpiler.passes.optimization.elide_permutations.elide_permutations_rs.run', return_value=(new_dag, [0, 1])):
        pass_.run(dag)
    assert pass_.property_set['original_qubit_indices'] is sentinel

def test_run_sets_virtual_permutation_layout_when_absent_s1_5():
    """When no virtual_permutation_layout exists, it is set to the new layout."""
    pass_ = ElidePermutations()
    dag = _make_dag(2)
    new_dag = _make_dag(2)
    with patch('qiskit.transpiler.passes.optimization.elide_permutations.elide_permutations_rs.run', return_value=(new_dag, [1, 0])):
        pass_.run(dag)
    vpl = pass_.property_set['virtual_permutation_layout']
    assert isinstance(vpl, Layout)
    assert vpl[dag.qubits[1]] == 0
    assert vpl[dag.qubits[0]] == 1

def test_run_composes_virtual_permutation_layout_when_present_s1_6():
    """When a virtual_permutation_layout already exists, it is composed with the new layout."""
    pass_ = ElidePermutations()
    dag = _make_dag(2)
    new_dag = _make_dag(2)
    existing = Layout({dag.qubits[0]: 1, dag.qubits[1]: 0})
    pass_.property_set['virtual_permutation_layout'] = existing
    with patch('qiskit.transpiler.passes.optimization.elide_permutations.elide_permutations_rs.run', return_value=(new_dag, [0, 1])):
        pass_.run(dag)
    vpl = pass_.property_set['virtual_permutation_layout']
    assert isinstance(vpl, Layout)
    assert vpl[dag.qubits[0]] == 1
    assert vpl[dag.qubits[1]] == 0

def test_run_handles_empty_qubit_mapping_s1_7():
    """An empty qubit_mapping should still produce a valid (empty) layout."""
    pass_ = ElidePermutations()
    dag = _make_dag(0)
    new_dag = _make_dag(0)
    with patch('qiskit.transpiler.passes.optimization.elide_permutations.elide_permutations_rs.run', return_value=(new_dag, [])):
        result = pass_.run(dag)
    assert result is new_dag
    assert pass_.property_set['virtual_permutation_layout'] is not None

def test_run_does_not_mutate_input_dag_qubits_s1_8():
    """The pass should not alter the input dag's qubit list."""
    pass_ = ElidePermutations()
    dag = _make_dag(3)
    original_qubits = list(dag.qubits)
    new_dag = _make_dag(3)
    with patch('qiskit.transpiler.passes.optimization.elide_permutations.elide_permutations_rs.run', return_value=(new_dag, [2, 1, 0])):
        pass_.run(dag)
    assert list(dag.qubits) == original_qubits

def test_run_returns_new_dag_object_on_success_s1_9():
    """The returned object should be the new_dag from the accelerator, not the input."""
    pass_ = ElidePermutations()
    dag = _make_dag(2)
    new_dag = _make_dag(2)
    with patch('qiskit.transpiler.passes.optimization.elide_permutations.elide_permutations_rs.run', return_value=(new_dag, [0, 1])):
        result = pass_.run(dag)
    assert result is new_dag
    assert result is not dag

def test_run_propagates_exception_from_accelerator_s1_10():
    """Exceptions raised by the Rust accelerator should propagate to the caller."""
    pass_ = ElidePermutations()
    dag = _make_dag(2)
    with patch('qiskit.transpiler.passes.optimization.elide_permutations.elide_permutations_rs.run', side_effect=RuntimeError('boom')):
        with pytest.raises(RuntimeError, match='boom'):
            pass_.run(dag)

def test_run_with_property_set_none_values_s1_11():
    """Pass should work when property_set values are explicitly None."""
    pass_ = ElidePermutations()
    dag = _make_dag(2)
    new_dag = _make_dag(2)
    pass_.property_set['layout'] = None
    pass_.property_set['original_qubit_indices'] = None
    pass_.property_set['virtual_permutation_layout'] = None
    with patch('qiskit.transpiler.passes.optimization.elide_permutations.elide_permutations_rs.run', return_value=(new_dag, [1, 0])):
        result = pass_.run(dag)
    assert result is new_dag
    assert pass_.property_set['original_qubit_indices'] is not None
    assert pass_.property_set['virtual_permutation_layout'] is not None

def test_run_identity_mapping_produces_identity_layout_s1_12():
    """An identity qubit_mapping should produce an identity virtual_permutation_layout."""
    pass_ = ElidePermutations()
    dag = _make_dag(3)
    new_dag = _make_dag(3)
    with patch('qiskit.transpiler.passes.optimization.elide_permutations.elide_permutations_rs.run', return_value=(new_dag, [0, 1, 2])):
        pass_.run(dag)
    vpl = pass_.property_set['virtual_permutation_layout']
    for idx, qubit in enumerate(dag.qubits):
        assert vpl[qubit] == idx
