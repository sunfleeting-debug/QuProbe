# === Segment 0 ===
import logging
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit.library import SwapGate
from qiskit.converters import circuit_to_dag
from qiskit.transpiler.layout import Layout
from qiskit.transpiler.passes.optimization.elide_permutations import ElidePermutations

def _make_swap_circuit():
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 1)
    qc.append(SwapGate(), [0, 1])
    qc.cx(1, 2)
    return qc

def test_elide_permutations_noop_when_layout_set_s0_1(caplog):
    """Lines 62-67: layout already set -> warn and return dag unchanged."""
    qc = _make_swap_circuit()
    dag = circuit_to_dag(qc)
    pass_ = ElidePermutations()
    pass_.property_set['layout'] = Layout({dag.qubits[0]: 0, dag.qubits[1]: 1, dag.qubits[2]: 2})
    with caplog.at_level(logging.WARNING):
        result = pass_.run(dag)
    assert result is dag
    assert any(('ElidePermutations is not valid after a layout has been set' in rec.message for rec in caplog.records))

def test_elide_permutations_noop_when_no_permutations_s0_2():
    """Lines 72-73: no swaps/permutations -> result is None -> return dag unchanged."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    dag = circuit_to_dag(qc)
    pass_ = ElidePermutations()
    result = pass_.run(dag)
    assert result is dag
    assert pass_.property_set['original_layout'] is None
    assert pass_.property_set['virtual_permutation_layout'] is None

def test_elide_permutations_elides_swap_and_sets_properties_s0_3():
    """Lines 77-91 (else branch): swap elided, properties set, no prior virtual layout."""
    qc = _make_swap_circuit()
    dag = circuit_to_dag(qc)
    pass_ = ElidePermutations()
    result = pass_.run(dag)
    assert result is not dag
    assert not any((isinstance(node.op, SwapGate) for node in result.op_nodes()))
    original_layout = pass_.property_set['original_layout']
    assert original_layout is not None
    assert original_layout == Layout({dag.qubits[0]: 0, dag.qubits[1]: 1, dag.qubits[2]: 2})
    assert pass_.property_set['original_qubit_indices'] == {dag.qubits[0]: 0, dag.qubits[1]: 1, dag.qubits[2]: 2}
    vpl = pass_.property_set['virtual_permutation_layout']
    assert vpl is not None
    assert isinstance(vpl, Layout)

def test_elide_permutations_composes_existing_virtual_layout_s0_4():
    """Lines 85-88: existing virtual_permutation_layout -> compose branch."""
    qc = _make_swap_circuit()
    dag = circuit_to_dag(qc)
    pass_ = ElidePermutations()
    existing = Layout({dag.qubits[0]: 1, dag.qubits[1]: 0, dag.qubits[2]: 2})
    pass_.property_set['virtual_permutation_layout'] = existing
    result = pass_.run(dag)
    assert result is not dag
    vpl = pass_.property_set['virtual_permutation_layout']
    assert vpl is not None
    assert isinstance(vpl, Layout)
    assert vpl != existing

def test_elide_permutations_preserves_existing_original_qubit_indices_s0_5():
    """Line 81-82 false branch: original_qubit_indices already set is not overwritten."""
    qc = _make_swap_circuit()
    dag = circuit_to_dag(qc)
    pass_ = ElidePermutations()
    sentinel = {dag.qubits[0]: 99}
    pass_.property_set['original_qubit_indices'] = sentinel
    result = pass_.run(dag)
    assert result is not dag
    assert pass_.property_set['original_qubit_indices'] is sentinel
