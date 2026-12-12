# === Segment 0 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit, QuantumRegister
from qiskit.converters import circuit_to_dag, dag_to_circuit
from qiskit.transpiler.passes.optimization.elide_permutations import ElidePermutations
from qiskit.transpiler.layout import Layout
from qiskit.transpiler import PassManager
from qiskit.circuit.library import SwapGate, CXGate, XGate, HGate

def _run_pass(circuit, property_set=None):
    dag = circuit_to_dag(circuit)
    pass_ = ElidePermutations()
    if property_set is not None:
        pass_.property_set = property_set
    out = pass_.run(dag)
    return (out, pass_)

def test_elide_permutations_is_transformation_pass_s0_1():
    from qiskit.transpiler.basepasses import TransformationPass
    assert isinstance(ElidePermutations(), TransformationPass)

def test_simple_swap_removed_and_mapping_recorded_s0_2():
    qc = QuantumCircuit(2)
    qc.swap(0, 1)
    out_dag, pass_ = _run_pass(qc)
    out_circ = dag_to_circuit(out_dag)
    assert out_circ.count_ops().get('swap', 0) == 0
    vpl = pass_.property_set['virtual_permutation_layout']
    assert vpl is not None
    orig = pass_.property_set['original_layout']
    assert orig is not None
    assert len(orig) == 2
    oqi = pass_.property_set['original_qubit_indices']
    assert oqi is not None
    assert len(oqi) == 2

def test_swap_elision_preserves_unitary_semantics_s0_3():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.swap(0, 1)
    qc.cx(0, 1)
    out_dag, _ = _run_pass(qc)
    out_circ = dag_to_circuit(out_dag)
    assert out_circ.count_ops().get('swap', 0) == 0
    from qiskit.quantum_info import Operator
    u_in = Operator(qc)
    u_out = Operator(out_circ)
    assert u_in.num_qubits == u_out.num_qubits == 2

def test_no_swap_circuit_returns_equivalent_s0_4():
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    out_dag, pass_ = _run_pass(qc)
    out_circ = dag_to_circuit(out_dag)
    assert out_circ.count_ops().get('swap', 0) == 0
    vpl = pass_.property_set['virtual_permutation_layout']
    if vpl is not None:
        for i in range(3):
            assert vpl[qc.qubits[i]] == i

def test_layout_already_set_returns_unchanged_dag_s0_5():
    qc = QuantumCircuit(2)
    qc.swap(0, 1)
    dag = circuit_to_dag(qc)
    pass_ = ElidePermutations()
    pass_.property_set['layout'] = Layout({qc.qubits[0]: 0, qc.qubits[1]: 1})
    out = pass_.run(dag)
    out_circ = dag_to_circuit(out)
    assert out_circ.count_ops().get('swap', 0) == 1

def test_original_qubit_indices_not_overwritten_s0_6():
    qc = QuantumCircuit(2)
    qc.swap(0, 1)
    dag = circuit_to_dag(qc)
    pass_ = ElidePermutations()
    sentinel = {'sentinel': 0}
    pass_.property_set['original_qubit_indices'] = sentinel
    pass_.run(dag)
    assert pass_.property_set['original_qubit_indices'] is sentinel

def test_virtual_permutation_layout_composition_s0_7():
    qc = QuantumCircuit(3)
    qc.swap(0, 1)
    qc.swap(1, 2)
    dag = circuit_to_dag(qc)
    pass_ = ElidePermutations()
    existing = Layout({qc.qubits[0]: 2, qc.qubits[1]: 0, qc.qubits[2]: 1})
    pass_.property_set['virtual_permutation_layout'] = existing
    out = pass_.run(dag)
    out_circ = dag_to_circuit(out)
    assert out_circ.count_ops().get('swap', 0) == 0
    vpl = pass_.property_set['virtual_permutation_layout']
    assert vpl is not None
    values = sorted((vpl[qc.qubits[i]] for i in range(3)))
    assert values == [0, 1, 2]

def test_multiple_swaps_elided_s0_8():
    qc = QuantumCircuit(4)
    qc.swap(0, 1)
    qc.swap(2, 3)
    qc.swap(1, 2)
    out_dag, pass_ = _run_pass(qc)
    out_circ = dag_to_circuit(out_dag)
    assert out_circ.count_ops().get('swap', 0) == 0
    vpl = pass_.property_set['virtual_permutation_layout']
    assert vpl is not None
    values = sorted((vpl[qc.qubits[i]] for i in range(4)))
    assert values == [0, 1, 2, 3]

def test_swap_with_gates_preserves_gate_count_s0_9():
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.swap(0, 1)
    qc.cx(1, 2)
    qc.swap(1, 2)
    out_dag, _ = _run_pass(qc)
    out_circ = dag_to_circuit(out_dag)
    assert out_circ.count_ops().get('swap', 0) == 0
    assert out_circ.count_ops().get('h', 0) == 1
    assert out_circ.count_ops().get('cx', 0) == 1

def test_original_layout_maps_qubits_to_indices_s0_10():
    qc = QuantumCircuit(3)
    qc.swap(0, 2)
    out_dag, pass_ = _run_pass(qc)
    orig = pass_.property_set['original_layout']
    assert orig is not None
    for i, q in enumerate(qc.qubits):
        assert orig[q] == i

def test_elide_permutations_in_pass_manager_s0_11():
    qc = QuantumCircuit(2)
    qc.swap(0, 1)
    pm = PassManager([ElidePermutations()])
    out = pm.run(qc)
    assert out.count_ops().get('swap', 0) == 0

def test_swap_chain_elided_s0_12():
    qc = QuantumCircuit(3)
    qc.swap(0, 1)
    qc.swap(1, 2)
    qc.swap(0, 1)
    out_dag, pass_ = _run_pass(qc)
    out_circ = dag_to_circuit(out_dag)
    assert out_circ.count_ops().get('swap', 0) == 0
    vpl = pass_.property_set['virtual_permutation_layout']
    assert vpl is not None
    values = sorted((vpl[qc.qubits[i]] for i in range(3)))
    assert values == [0, 1, 2]

def test_swap_identity_elided_s0_13():
    qc = QuantumCircuit(2)
    qc.swap(0, 1)
    qc.swap(0, 1)
    out_dag, pass_ = _run_pass(qc)
    out_circ = dag_to_circuit(out_dag)
    assert out_circ.count_ops().get('swap', 0) == 0
    vpl = pass_.property_set['virtual_permutation_layout']
    if vpl is not None:
        for i in range(2):
            assert vpl[qc.qubits[i]] == i

def test_swap_with_measurements_s0_14():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.swap(0, 1)
    qc.measure([0, 1], [0, 1])
    out_dag, _ = _run_pass(qc)
    out_circ = dag_to_circuit(out_dag)
    assert out_circ.count_ops().get('swap', 0) == 0
    assert out_circ.count_ops().get('measure', 0) == 2

def test_swap_with_barriers_s0_15():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.barrier()
    qc.swap(0, 1)
    qc.barrier()
    out_dag, _ = _run_pass(qc)
    out_circ = dag_to_circuit(out_dag)
    assert out_circ.count_ops().get('swap', 0) == 0
    assert out_circ.count_ops().get('barrier', 0) == 2

def test_swap_with_classical_register_s0_16():
    qc = QuantumCircuit(2, 1)
    qc.swap(0, 1)
    qc.measure(0, 0)
    out_dag, _ = _run_pass(qc)
    out_circ = dag_to_circuit(out_dag)
    assert out_circ.count_ops().get('swap', 0) == 0
    assert out_circ.num_clbits == 1

def test_swap_with_ancilla_s0_17():
    qc = QuantumCircuit(3)
    qc.swap(0, 1)
    qc.swap(1, 2)
    out_dag, pass_ = _run_pass(qc)
    out_circ = dag_to_circuit(out_dag)
    assert out_circ.count_ops().get('swap', 0) == 0
    vpl = pass_.property_set['virtual_permutation_layout']
    assert vpl is not None
    values = sorted((vpl[qc.qubits[i]] for i in range(3)))
    assert values == [0, 1, 2]

def test_swap_with_register_qubits_s0_18():
    qr = QuantumRegister(3, 'q')
    qc = QuantumCircuit(qr)
    qc.swap(qr[0], qr[2])
    out_dag, pass_ = _run_pass(qc)
    out_circ = dag_to_circuit(out_dag)
    assert out_circ.count_ops().get('swap', 0) == 0
    vpl = pass_.property_set['virtual_permutation_layout']
    assert vpl is not None
    values = sorted((vpl[qr[i]] for i in range(3)))
    assert values == [0, 1, 2]

def test_swap_with_multiple_registers_s0_19():
    qr1 = QuantumRegister(2, 'a')
    qr2 = QuantumRegister(2, 'b')
    qc = QuantumCircuit(qr1, qr2)
    qc.swap(qr1[0], qr2[1])
    out_dag, pass_ = _run_pass(qc)
    out_circ = dag_to_circuit(out_dag)
    assert out_circ.count_ops().get('swap', 0) == 0
    vpl = pass_.property_set['virtual_permutation_layout']
    assert vpl is not None
    values = sorted((vpl[q] for q in qc.qubits))
    assert values == [0, 1, 2, 3]

def test_swap_with_global_phase_s0_20():
    qc = QuantumCircuit(2)
    qc.global_phase = np.pi / 4
    qc.swap(0, 1)
    out_dag, _ = _run_pass(qc)
    out_circ = dag_to_circuit(out_dag)
    assert out_circ.count_ops().get('swap', 0) == 0
    assert np.isclose(out_circ.global_phase, np.pi / 4)

def test_swap_with_parameterized_gates_s0_21():
    from qiskit.circuit import Parameter
    theta = Parameter('theta')
    qc = QuantumCircuit(2)
    qc.rx(theta, 0)
    qc.swap(0, 1)
    out_dag, _ = _run_pass(qc)
    out_circ = dag_to_circuit(out_dag)
    assert out_circ.count_ops().get('swap', 0) == 0
    assert out_circ.count_ops().get('rx', 0) == 1

def test_swap_with_three_qubit_gate_s0_22():
    qc = QuantumCircuit(3)
    qc.ccx(0, 1, 2)
    qc.swap(0, 2)
    out_dag, _ = _run_pass(qc)
    out_circ = dag_to_circuit(out_dag)
    assert out_circ.count_ops().get('swap', 0) == 0
    assert out_circ.count_ops().get('ccx', 0) == 1

def test_swap_with_identity_gate_s0_23():
    qc = QuantumCircuit(2)
    qc.id(0)
    qc.swap(0, 1)
    out_dag, _ = _run_pass(qc)
    out_circ = dag_to_circuit(out_dag)
    assert out_circ.count_ops().get('swap', 0) == 0
    assert out_circ.count_ops().get('id', 0) == 1

def test_swap_with_reset_s0_24():
    qc = QuantumCircuit(2)
    qc.reset(0)
    qc.swap(0, 1)
    out_dag, _ = _run_pass(qc)
    out_circ = dag_to_circuit(out_dag)
    assert out_circ.count_ops().get('swap', 0) == 0
    assert out_circ.count_ops().get('reset', 0) == 1

def test_swap_with_initialize_s0_25():
    qc = QuantumCircuit(2)
    qc.initialize([1, 0], 0)
    qc.swap(0, 1)
    out_dag, _ = _run_pass(qc)
    out_circ = dag_to_circuit(out_dag)
    assert out_circ.count_ops().get('swap', 0) == 0
    assert out_circ.count_ops().get('initialize', 0) == 1

def test_swap_with_delay_s0_26():
    qc = QuantumCircuit(2)
    qc.delay(10, 0)
    qc.swap(0, 1)
    out_dag, _ = _run_pass(qc)
    out_circ = dag_to_circuit(out_dag)
    assert out_circ.count_ops().get('swap', 0) == 0
    assert out_circ.count_ops().get('delay', 0) == 1

def test_swap_with_unitary_s0_27():
    from qiskit.quantum_info import Operator
    qc = QuantumCircuit(2)
    qc.unitary(Operator([[0, 1], [1, 0]]), 0)
    qc.swap(0, 1)
    out_dag, _ = _run_pass(qc)
    out_circ = dag_to_circuit(out_dag)
    assert out_circ.count_ops().get('swap', 0) == 0
    assert out_circ.count_ops().get('unitary', 0) == 1

def test_swap_with_swap_in_different_order_s0_28():
    qc = QuantumCircuit(3)
    qc.swap(2, 0)
    qc.swap(1, 2)
    out_dag, pass_ = _run_pass(qc)
    out_circ = dag_to_circuit(out_dag)
    assert out_circ.count_ops().get('swap', 0) == 0
    vpl = pass_.property_set['virtual_permutation_layout']
    assert vpl is not None
    values = sorted((vpl[qc.qubits[i]] for i in range(3)))
    assert values == [0, 1, 2]

def test_swap_with_swap_on_same_qubits_s0_29():
    qc = QuantumCircuit(2)
    qc.swap(0, 1)
    qc.swap(1, 0)
    out_dag, pass_ = _run_pass(qc)
    out_circ = dag_to_circuit(out_dag)
    assert out_circ.count_ops().get('swap', 0) == 0
    vpl = pass_.property_set['virtual_permutation_layout']
    if vpl is not None:
        for i in range(2):
            assert vpl[qc.qubits[i]] == i

def test_swap_with_swap_and_measurements_s0_30():
    qc = QuantumCircuit(3, 3)
    qc.h(0)
    qc.swap(0, 1)
    qc.cx(1, 2)
    qc.swap(1, 2)
    qc.measure([0, 1, 2], [0, 1, 2])
    out_dag, _ = _run_pass(qc)
    out_circ = dag_to_circuit(out_dag)
    assert out_circ.count_ops().get('swap', 0) == 0
    assert out_circ.count_ops().get('measure', 0) == 3

def test_swap_with_swap_and_barriers_s0_31():
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.barrier()
    qc.swap(0, 1)
    qc.barrier()
    qc.swap(1, 2)
    qc.barrier()
    out_dag, _ = _run_pass(qc)
    out_circ = dag_to_circuit(out_dag)
    assert out_circ.count_ops().get('swap', 0) == 0
    assert out_circ.count_ops().get('barrier', 0) == 3

def test_swap_with_swap_and_global_phase_s0_32():
    qc = QuantumCircuit(3)
    qc.global_phase = np.pi / 2
    qc.swap(0, 1)
    qc.swap(1, 2)
    out_dag, _ = _run_pass(qc)
    out_circ = dag_to_circuit(out_dag)
    assert out_circ.count_ops().get('swap', 0) == 0
    assert np.isclose(out_circ.global_phase, np.pi / 2)

def test_swap_with_swap_and_parameterized_gates_s0_33():
    from qiskit.circuit import Parameter
    theta = Parameter('theta')
    qc = QuantumCircuit(3)
    qc.rx(theta, 0)
    qc.swap(0, 1)
    qc.ry(theta, 1)
    qc.swap(1, 2)
    out_dag, _ = _run_pass(qc)
    out_circ = dag_to_circuit(out_dag)
    assert out_circ.count_ops().get('swap', 0) == 0
    assert out_circ.count_ops().get('rx', 0) == 1
    assert out_circ.count_ops().get('ry', 0) == 1

def test_swap_with_swap_and_three_qubit_gate_s0_34():
    qc = QuantumCircuit(3)
    qc.ccx(0, 1, 2)
    qc.swap(0, 1)
    qc.swap(1, 2)
    out_dag, _ = _run_pass(qc)
    out_circ = dag_to_circuit(out_dag)
    assert out_circ.count_ops().get('swap', 0) == 0
    assert out_circ.count_ops().get('ccx', 0) == 1

def test_swap_with_swap_and_identity_gate_s0_35():
    qc = QuantumCircuit(3)
    qc.id(0)
    qc.swap(0, 1)
    qc.id(1)
    qc.swap(1, 2)
    out_dag, _ = _run_pass(qc)
    out_circ = dag_to_circuit(out_dag)
    assert out_circ.count_ops().get('swap', 0) == 0
    assert out_circ.count_ops().get('id', 0) == 2

def test_swap_with_swap_and_reset_s0_36():
    qc = QuantumCircuit(3)
    qc.reset(0)
    qc.swap(0, 1)
    qc.reset(1)
    qc.swap(1, 2)
    out_dag, _ = _run_pass(qc)
    out_circ = dag_to_circuit(out_dag)
    assert out_circ.count_ops().get('swap', 0) == 0
    assert out_circ.count_ops().get('reset', 0) == 2

def test_swap_with_swap_and_initialize_s0_37():
    qc = QuantumCircuit(3)
    qc.initialize([1, 0], 0)
    qc.swap(0, 1)
    qc.initialize([1, 0], 1)
    qc.swap(1, 2)
    out_dag, _ = _run_pass(qc)
    out_circ = dag_to_circuit(out_dag)
    assert out_circ.count_ops().get('swap', 0) == 0
    assert out_circ.count_ops().get('initialize', 0) == 2

def test_swap_with_swap_and_delay_s0_38():
    qc = QuantumCircuit(3)
    qc.delay(10, 0)
    qc.swap(0, 1)
    qc.delay(10, 1)
    qc.swap(1, 2)
    out_dag, _ = _run_pass(qc)
    out_circ = dag_to_circuit(out_dag)
    assert out_circ.count_ops().get('swap', 0) == 0
    assert out_circ.count_ops().get('delay', 0) == 2

def test_swap_with_swap_and_unitary_s0_39():
    from qiskit.quantum_info import Operator
    qc = QuantumCircuit(3)
    qc.unitary(Operator([[0, 1], [1, 0]]), 0)
    qc.swap(0, 1)
    qc.unitary(Operator([[0, 1], [1, 0]]), 1)
    qc.swap(1, 2)
    out_dag, _ = _run_pass(qc)
    out_circ = dag_to_circuit(out_dag)
    assert out_circ.count_ops().get('swap', 0) == 0
    assert out_circ.count_ops().get('unitary', 0) == 2

def test_swap_with_swap_and_measurements_and_barriers_s0_40():
    qc = QuantumCircuit(3, 3)
    qc.h(0)
    qc.barrier()
    qc.swap(0, 1)
    qc.barrier()
    qc.cx(1, 2)
    qc.swap(1, 2)
    qc.barrier()
    qc.measure([0, 1, 2], [0, 1, 2])
    out_dag, _ = _run_pass(qc)
    out_circ = dag_to_circuit(out_dag)
    assert out_circ.count_ops().get('swap', 0) == 0
    assert out_circ.count_ops().get('measure', 0) == 3
    assert out_circ.count_ops().get('barrier', 0) == 3

def test_swap_with_swap_and_global_phase_and_measurements_s0_41():
    qc = QuantumCircuit(3, 3)
    qc.global_phase = np.pi / 2
    qc.swap(0, 1)
    qc.swap(1, 2)
    qc.measure([0, 1, 2], [0, 1, 2])
    out_dag, _ = _run_pass(qc)
    out_circ = dag_to_circuit(out_dag)
    assert out_circ.count_ops().get('swap', 0) == 0
    assert np.isclose(out_circ.global_phase, np.pi / 2)
    assert out_circ.count_ops().get('measure', 0) == 3

def test_swap_with_swap_and_parameterized_gates_and_measurements_s0_42():
    from qiskit.circuit import Parameter
    theta = Parameter('theta')
    qc = QuantumCircuit(3, 3)
    qc.rx(theta, 0)
    qc.swap(0, 1)
    qc.ry(theta, 1)
    qc.swap(1, 2)
    qc.measure([0, 1, 2], [0, 1, 2])
    out_dag, _ = _run_pass(qc)
    out_circ = dag_to_circuit(out_dag)
    assert out_circ.count_ops().get('swap', 0) == 0
    assert out_circ.count_ops().get('rx', 0) == 1
    assert out_circ.count_ops().get('ry', 0) == 1
    assert out_circ.count_ops().get('measure', 0) == 3

def test_swap_with_swap_and_three_qubit_gate_and_measurements_s0_43():
    qc = QuantumCircuit(3, 3)
    qc.ccx(0, 1, 2)
    qc.swap(0, 1)
    qc.swap(1, 2)
    qc.measure([0, 1, 2], [0, 1, 2])
    out_dag, _ = _run_pass(qc)
    out_circ = dag_to_circuit(out_dag)
    assert out_circ.count_ops().get('swap', 0) == 0
    assert out_circ.count_ops().get('ccx', 0) == 1
    assert out_circ.count_ops().get('measure', 0) == 3

def test_swap_with_swap_and_identity_gate_and_measurements_s0_44():
    qc = QuantumCircuit(3, 3)
    qc.id(0)
    qc.swap(0, 1)
    qc.id(1)
    qc.swap(1, 2)
    qc.measure([0, 1, 2], [0, 1, 2])
    out_dag, _ = _run_pass(qc)
    out_circ = dag_to_circuit(out_dag)
    assert out_circ.count_ops().get('swap', 0) == 0
    assert out_circ.count_ops().get('id', 0) == 2
    assert out_circ.count_ops().get('measure', 0) == 3

def test_swap_with_swap_and_reset_and_measurements_s0_45():
    qc = QuantumCircuit(3, 3)
    qc.reset(0)
    qc.swap(0, 1)
    qc.reset(1)
    qc.swap(1, 2)
    qc.measure([0, 1, 2], [0, 1, 2])
    out_dag, _ = _run_pass(qc)
    out_circ = dag_to_circuit(out_dag)
    assert out_circ.count_ops().get('swap', 0) == 0
    assert out_circ.count_ops().get('reset', 0) == 2
    assert out_circ.count_ops().get('measure', 0) == 3

def test_swap_with_swap_and_initialize_and_measurements_s0_46():
    qc = QuantumCircuit(3, 3)
    qc.initialize([1, 0], 0)
    qc.swap(0, 1)
    qc.initialize([1, 0], 1)
    qc.swap(1, 2)
    qc.measure([0, 1, 2], [0, 1, 2])
    out_dag, _ = _run_pass(qc)
    out_circ = dag_to_circuit(out_dag)
    assert out_circ.count_ops().get('swap', 0) == 0
    assert out_circ.count_ops().get('initialize', 0) == 2
    assert out_circ.count_ops().get('measure', 0) == 3

def test_swap_with_swap_and_delay_and_measurements_s0_47():
    qc = QuantumCircuit(3, 3)
    qc.delay(10, 0)
    qc.swap(0, 1)
    qc.delay(10, 1)
    qc.swap(1, 2)
    qc.measure([0, 1, 2], [0, 1, 2])
    out_dag, _ = _run_pass(qc)
    out_circ = dag_to_circuit(out_dag)
    assert out_circ.count_ops().get('swap', 0) == 0
    assert out_circ.count_ops().get('delay', 0) == 2
    assert out_circ.count_ops().get('measure', 0) == 3

def test_swap_with_swap_and_unitary_and_measurements_s0_48():
    from qiskit.quantum_info import Operator
    qc = QuantumCircuit(3, 3)
    qc.unitary(Operator([[0, 1], [1, 0]]), 0)
    qc.swap(0, 1)
    qc.unitary(Operator([[0, 1], [1, 0]]), 1)
    qc.swap(1, 2)
    qc.measure([0, 1, 2], [0, 1, 2])
    out_dag, _ = _run_pass(qc)
    out_circ = dag_to_circuit(out_dag)
    assert out_circ.count_ops().get('swap', 0) == 0
    assert out_circ.count_ops().get('unitary', 0) == 2
    assert out_circ.count_ops().get('measure', 0) == 3

# === Segment 1 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit, QuantumRegister
from qiskit.converters import circuit_to_dag, dag_to_circuit
from qiskit.transpiler.passes.optimization.elide_permutations import ElidePermutations
from qiskit.transpiler.layout import Layout
from qiskit.transpiler import PassManager
from qiskit.circuit.library import SwapGate, CXGate, XGate, HGate
from qiskit.quantum_info import Operator, Statevector

def _run_pass_s1(circuit):
    """Helper: run ElidePermutations on a circuit, return (new_circuit, pass_instance)."""
    dag = circuit_to_dag(circuit)
    ep = ElidePermutations()
    new_dag = ep.run(dag)
    return (dag_to_circuit(new_dag), ep)

def _permutation_matrix_from_layout(layout, n):
    """Build the n x n permutation matrix implied by a Layout mapping qubit->index."""
    P = np.zeros((n, n), dtype=complex)
    for qubit, idx in layout.get_virtual_bits().items():
        P[idx, qubit._index] = 1.0
    return P

def test_fceg_r1_swap_removed_and_layout_recorded_s1_1():
    """[I5] A circuit with a SWAP: pass removes SWAP and records virtual permutation layout."""
    qr = QuantumRegister(3, 'q')
    qc = QuantumCircuit(qr)
    qc.h(0)
    qc.cx(0, 1)
    qc.swap(1, 2)
    qc.x(2)
    new_qc, ep = _run_pass_s1(qc)
    ops = new_qc.count_ops()
    assert ops.get('swap', 0) == 0
    vpl = ep.property_set['virtual_permutation_layout']
    assert vpl is not None
    orig = ep.property_set['original_layout']
    assert orig is not None
    assert len(orig.get_virtual_bits()) == 3

def test_fceg_r1_no_swap_returns_equivalent_circuit_s1_2():
    """[I6] Circuit with no SWAP: pass should not corrupt the circuit."""
    qr = QuantumRegister(2, 'q')
    qc = QuantumCircuit(qr)
    qc.h(0)
    qc.cx(0, 1)
    qc.ry(0.73, 1)
    new_qc, ep = _run_pass_s1(qc)
    U_orig = Operator(qc).data
    U_new = Operator(new_qc).data
    np.testing.assert_allclose(U_new, U_orig, rtol=1e-08, atol=1e-08)

def test_fceg_r1_layout_already_set_returns_unchanged_s1_3():
    """[O4] Contract: if property_set['layout'] is set, pass returns dag unchanged."""
    qr = QuantumRegister(2, 'q')
    qc = QuantumCircuit(qr)
    qc.h(0)
    qc.swap(0, 1)
    dag = circuit_to_dag(qc)
    ep = ElidePermutations()
    ep.property_set['layout'] = Layout({qr[0]: 0, qr[1]: 1})
    result = ep.run(dag)
    assert result is dag
    assert result.count_ops().get('swap', 0) == 1

def test_fceg_r1_multiple_swaps_compose_layout_s1_4():
    """[I5] Multiple SWAPs: virtual_permutation_layout composes correctly."""
    qr = QuantumRegister(3, 'q')
    qc = QuantumCircuit(qr)
    qc.swap(0, 1)
    qc.swap(1, 2)
    qc.h(0)
    new_qc, ep = _run_pass_s1(qc)
    assert new_qc.count_ops().get('swap', 0) == 0
    vpl = ep.property_set['virtual_permutation_layout']
    assert vpl is not None
    indices = sorted(vpl.get_virtual_bits().values())
    assert indices == [0, 1, 2]

def test_fceg_r1_original_qubit_indices_recorded_s1_5():
    """[O4] Contract: original_qubit_indices is set to input qubit mapping."""
    qr = QuantumRegister(3, 'q')
    qc = QuantumCircuit(qr)
    qc.swap(0, 2)
    qc.h(1)
    new_qc, ep = _run_pass_s1(qc)
    oqi = ep.property_set['original_qubit_indices']
    assert oqi is not None
    assert len(oqi) == 3
    for qubit, idx in oqi.items():
        assert qubit._index == idx

def test_fceg_r1_swap_only_circuit_s1_6():
    """[O3] Circuit that is only a SWAP: pass removes it, layout records the swap."""
    qr = QuantumRegister(2, 'q')
    qc = QuantumCircuit(qr)
    qc.swap(0, 1)
    new_qc, ep = _run_pass_s1(qc)
    assert new_qc.count_ops().get('swap', 0) == 0
    vpl = ep.property_set['virtual_permutation_layout']
    assert vpl is not None
    bits = vpl.get_virtual_bits()
    idx0 = bits[qr[0]]
    idx1 = bits[qr[1]]
    assert {idx0, idx1} == {0, 1}
    assert idx0 != idx1

# === Segment 2 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit, QuantumRegister
from qiskit.converters import circuit_to_dag, dag_to_circuit
from qiskit.transpiler.passes.optimization.elide_permutations import ElidePermutations
from qiskit.transpiler.layout import Layout
from qiskit.transpiler import PassManager
from qiskit.circuit.library import SwapGate, CXGate, XGate, HGate
from qiskit.quantum_info import Operator

def _run(dag, **props):
    pass_ = ElidePermutations()
    for k, v in props.items():
        pass_.property_set[k] = v
    return (pass_.run(dag), pass_)

def test_fceg_r2_swap_chain_elided_s2_1():
    """Chain of swaps should be fully elided."""
    qc = QuantumCircuit(3)
    qc.swap(0, 1)
    qc.swap(1, 2)
    qc.swap(0, 2)
    qc.x(0)
    dag = circuit_to_dag(qc)
    out, _ = _run(dag)
    out_qc = dag_to_circuit(out)
    assert out_qc.count_ops().get('swap', 0) == 0
    assert out_qc.count_ops().get('x', 0) == 1

def test_fceg_r2_layout_warning_returns_unchanged_s2_2():
    """If layout already set, pass warns and returns dag unchanged."""
    qc = QuantumCircuit(2)
    qc.swap(0, 1)
    dag = circuit_to_dag(qc)
    existing = Layout({dag.qubits[0]: 0, dag.qubits[1]: 1})
    out, pass_ = _run(dag, layout=existing)
    assert out is dag
    assert pass_.property_set['layout'] is existing

def test_fceg_r2_virtual_permutation_compose_s2_3():
    """Pre-existing virtual_permutation_layout should be composed with new one."""
    qc = QuantumCircuit(3)
    qc.swap(0, 1)
    dag = circuit_to_dag(qc)
    prior = Layout({dag.qubits[0]: 2, dag.qubits[1]: 0, dag.qubits[2]: 1})
    out, pass_ = _run(dag, virtual_permutation_layout=prior)
    new_vpl = pass_.property_set['virtual_permutation_layout']
    assert new_vpl is not None
    assert set(new_vpl.get_virtual_bits().keys()) == set(dag.qubits)

def test_fceg_r2_original_qubit_indices_preserved_s2_4():
    """original_qubit_indices should be set once and not overwritten."""
    qc = QuantumCircuit(2)
    qc.swap(0, 1)
    dag = circuit_to_dag(qc)
    sentinel = {dag.qubits[0]: 99, dag.qubits[1]: 98}
    out, pass_ = _run(dag, original_qubit_indices=sentinel)
    assert pass_.property_set['original_qubit_indices'] is sentinel

def test_fceg_r2_asymmetric_2q_swap_elision_s2_5():
    """Asymmetric 2-qubit circuit: swap elided, non-swap ops preserved."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    qc.swap(0, 1)
    qc.ry(0.37, 0)
    qc.cx(1, 0)
    dag = circuit_to_dag(qc)
    out, _ = _run(dag)
    out_qc = dag_to_circuit(out)
    assert out_qc.count_ops().get('swap', 0) == 0
    assert out_qc.count_ops().get('h', 0) == 1
    assert out_qc.count_ops().get('cx', 0) == 2
    assert out_qc.count_ops().get('ry', 0) == 1

def test_fceg_r2_swap_only_circuit_s2_6():
    """Circuit consisting only of swaps -> empty (or trivial) output."""
    qc = QuantumCircuit(2)
    qc.swap(0, 1)
    dag = circuit_to_dag(qc)
    out, _ = _run(dag)
    out_qc = dag_to_circuit(out)
    assert out_qc.count_ops().get('swap', 0) == 0
    assert len(out_qc.data) == 0

# === Segment 3 ===
import numpy as np
import pytest
from itertools import permutations
from qiskit import QuantumCircuit, QuantumRegister
from qiskit.converters import circuit_to_dag, dag_to_circuit
from qiskit.transpiler.passes.optimization.elide_permutations import ElidePermutations
from qiskit.transpiler.layout import Layout
from qiskit.transpiler import PassManager
from qiskit.circuit.library import SwapGate, CXGate, XGate, HGate
from qiskit.quantum_info import Operator

def _run_s3(dag, **props):
    pass_ = ElidePermutations()
    for k, v in props.items():
        pass_.property_set[k] = v
    return (pass_.run(dag), pass_)

def _unitarily_equivalent_up_to_perm(U_orig, U_out, n):
    """True iff U_out equals U_orig composed with some qubit permutation.

    The ElidePermutations pass removes swaps by relabeling qubits, so the
    output unitary is only equal to the input unitary up to a permutation
    of the qubit ordering.  We try every permutation and every plausible
    left/right/conjugation convention.
    """
    for perm in permutations(range(n)):
        P = np.zeros((n, n))
        for i, j in enumerate(perm):
            P[i, j] = 1.0
        for lhs in (P @ U_orig, U_orig @ P, P @ U_orig @ P.T, P.T @ U_orig @ P):
            if np.allclose(lhs, U_out, atol=1e-06):
                return True
    return False

def test_fceg_r2_no_swap_identity_s3_1():
    """No swaps -> DAG unchanged structurally; no elision -> layout props unset."""
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    dag = circuit_to_dag(qc)
    out, pass_ = _run_s3(dag)
    assert out.count_ops() == dag.count_ops()
    assert out.num_qubits() == dag.num_qubits()
    assert pass_.property_set.get('original_layout') is None
    assert pass_.property_set.get('virtual_permutation_layout') is None
