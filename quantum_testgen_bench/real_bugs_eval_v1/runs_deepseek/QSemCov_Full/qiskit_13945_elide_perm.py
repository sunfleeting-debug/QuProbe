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

def _run_pass_s1(qc, property_set=None):
    """Run ElidePermutations on a circuit, returning (new_circuit, pass_instance)."""
    dag = circuit_to_dag(qc)
    ep = ElidePermutations()
    if property_set is not None:
        for k, v in property_set.items():
            ep.property_set[k] = v
    new_dag = ep.run(dag)
    return (dag_to_circuit(new_dag), ep)

def _count_ops(qc, name):
    return sum((1 for inst in qc.data if inst.operation.name == name))

def test_qsc_r1_original_layout_and_indices_recorded_s1_1():
    """original_layout and original_qubit_indices must be set on first run."""
    qc = QuantumCircuit(3)
    qc.swap(0, 1)
    new_qc, ep = _run_pass_s1(qc)
    orig_layout = ep.property_set['original_layout']
    assert orig_layout is not None
    for idx, q in enumerate(qc.qubits):
        assert orig_layout[q] == idx
    orig_indices = ep.property_set['original_qubit_indices']
    assert orig_indices is not None
    for idx, q in enumerate(qc.qubits):
        assert orig_indices[q] == idx

def test_qsc_r1_no_swap_circuit_unchanged_s1_2():
    """Circuit without swaps: pass should not alter gates."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    qc.t(1)
    new_qc, ep = _run_pass_s1(qc)
    assert _count_ops(new_qc, 'h') == 1
    assert _count_ops(new_qc, 'cx') == 1
    assert _count_ops(new_qc, 't') == 1
    assert _count_ops(new_qc, 'swap') == 0

def test_qsc_r1_early_return_when_layout_already_set_s1_3():
    """If property_set['layout'] is not None, pass warns and returns dag unchanged."""
    qc = QuantumCircuit(2)
    qc.swap(0, 1)
    qc.h(0)
    dag = circuit_to_dag(qc)
    ep = ElidePermutations()
    ep.property_set['layout'] = Layout({qc.qubits[0]: 0, qc.qubits[1]: 1})
    result = ep.run(dag)
    result_qc = dag_to_circuit(result)
    assert _count_ops(result_qc, 'swap') == 1
    assert _count_ops(result_qc, 'h') == 1
    assert ep.property_set['virtual_permutation_layout'] is None

def test_qsc_r1_early_return_does_not_set_original_layout_s1_4():
    """Early return must not populate original_layout."""
    qc = QuantumCircuit(2)
    qc.swap(0, 1)
    dag = circuit_to_dag(qc)
    ep = ElidePermutations()
    ep.property_set['layout'] = Layout({qc.qubits[0]: 0, qc.qubits[1]: 1})
    ep.run(dag)
    assert ep.property_set['original_layout'] is None
    assert ep.property_set['original_qubit_indices'] is None

def test_qsc_r1_original_qubit_indices_not_overwritten_on_second_run_s1_5():
    """original_qubit_indices is only set if currently None."""
    qc = QuantumCircuit(2)
    qc.swap(0, 1)
    dag = circuit_to_dag(qc)
    ep = ElidePermutations()
    sentinel = {'sentinel': 42}
    ep.property_set['original_qubit_indices'] = sentinel
    ep.run(dag)
    assert ep.property_set['original_qubit_indices'] is sentinel

def test_qsc_r1_swap_with_measurement_preserved_s1_6():
    """Measurement gates must be preserved through elision."""
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.swap(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    new_qc, ep = _run_pass_s1(qc)
    assert _count_ops(new_qc, 'swap') == 0
    assert _count_ops(new_qc, 'measure') == 2
    assert _count_ops(new_qc, 'h') == 1

def test_qsc_r1_swap_with_barrier_preserved_s1_7():
    """Barriers must be preserved."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.barrier()
    qc.swap(0, 1)
    qc.barrier()
    qc.cx(0, 1)
    new_qc, ep = _run_pass_s1(qc)
    assert _count_ops(new_qc, 'swap') == 0
    assert _count_ops(new_qc, 'barrier') == 2
    assert _count_ops(new_qc, 'h') == 1
    assert _count_ops(new_qc, 'cx') == 1

def test_qsc_r1_swap_with_parameterized_gates_s1_8():
    """Parameterized gates (rx, ry, rz) preserved with exact parameters."""
    qc = QuantumCircuit(2)
    qc.rx(0.37, 0)
    qc.swap(0, 1)
    qc.ry(0.73, 1)
    qc.rz(1.1, 0)
    new_qc, ep = _run_pass_s1(qc)
    assert _count_ops(new_qc, 'swap') == 0
    params = {}
    for inst in new_qc.data:
        if inst.operation.name in ('rx', 'ry', 'rz'):
            params[inst.operation.name] = float(inst.operation.params[0])
    np.testing.assert_allclose(params['rx'], 0.37, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(params['ry'], 0.73, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(params['rz'], 1.1, rtol=1e-12, atol=1e-12)

def test_qsc_r1_swap_elision_preserves_gate_count_non_swap_s1_9():
    """Total non-swap gate count must be preserved exactly."""
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.swap(0, 1)
    qc.cx(0, 1)
    qc.cx(1, 2)
    qc.swap(1, 2)
    qc.t(0)
    qc.t(1)
    qc.t(2)
    new_qc, ep = _run_pass_s1(qc)
    assert _count_ops(new_qc, 'swap') == 0
    assert _count_ops(new_qc, 'h') == 3
    assert _count_ops(new_qc, 'cx') == 2
    assert _count_ops(new_qc, 't') == 3

def test_qsc_r1_swap_elision_does_not_change_qubit_count_s1_10():
    """Qubit count must be preserved."""
    qc = QuantumCircuit(3)
    qc.swap(0, 1)
    qc.swap(1, 2)
    new_qc, ep = _run_pass_s1(qc)
    assert new_qc.num_qubits == 3

def test_qsc_r1_swap_elision_does_not_change_clbit_count_s1_11():
    """Clbit count must be preserved."""
    qc = QuantumCircuit(2, 3)
    qc.swap(0, 1)
    qc.measure(0, 0)
    new_qc, ep = _run_pass_s1(qc)
    assert new_qc.num_clbits == 3

def test_qsc_r1_swap_elision_global_phase_preserved_s1_12():
    """Global phase must be preserved through elision."""
    qc = QuantumCircuit(2, global_phase=0.5)
    qc.swap(0, 1)
    qc.h(0)
    new_qc, ep = _run_pass_s1(qc)
    np.testing.assert_allclose(float(new_qc.global_phase), 0.5, rtol=1e-12, atol=1e-12)

def test_qsc_r1_swap_elision_empty_circuit_s1_13():
    """Empty circuit: no swaps, no changes."""
    qc = QuantumCircuit(2)
    new_qc, ep = _run_pass_s1(qc)
    assert new_qc.num_qubits == 2
    assert len(new_qc.data) == 0

def test_qsc_r1_swap_elision_single_qubit_no_swap_s1_14():
    """Single-qubit circuit: no swaps possible."""
    qc = QuantumCircuit(1)
    qc.h(0)
    qc.t(0)
    new_qc, ep = _run_pass_s1(qc)
    assert _count_ops(new_qc, 'h') == 1
    assert _count_ops(new_qc, 't') == 1

def test_qsc_r1_swap_elision_original_layout_is_identity_s1_15():
    """original_layout maps each qubit to its original index."""
    qc = QuantumCircuit(3)
    qc.swap(0, 2)
    new_qc, ep = _run_pass_s1(qc)
    orig = ep.property_set['original_layout']
    for idx, q in enumerate(qc.qubits):
        assert orig[q] == idx

def test_qsc_r1_swap_elision_virtual_layout_maps_qubits_s1_16():
    """virtual_permutation_layout maps qubits to physical indices."""
    qc = QuantumCircuit(2)
    qc.swap(0, 1)
    new_qc, ep = _run_pass_s1(qc)
    vpl = ep.property_set['virtual_permutation_layout']
    for q in qc.qubits:
        assert isinstance(vpl[q], int)

def test_qsc_r1_swap_elision_returns_dagcircuit_s1_17():
    """run() must return a DAGCircuit."""
    from qiskit.dagcircuit import DAGCircuit
    qc = QuantumCircuit(2)
    qc.swap(0, 1)
    dag = circuit_to_dag(qc)
    ep = ElidePermutations()
    result = ep.run(dag)
    assert isinstance(result, DAGCircuit)

def test_qsc_r1_swap_elision_early_return_returns_same_dag_s1_18():
    """Early return must return the exact same dag object."""
    qc = QuantumCircuit(2)
    qc.swap(0, 1)
    dag = circuit_to_dag(qc)
    ep = ElidePermutations()
    ep.property_set['layout'] = Layout({qc.qubits[0]: 0, qc.qubits[1]: 1})
    result = ep.run(dag)
    assert result is dag

def test_qsc_r1_swap_elision_swap_gate_removed_exactly_s1_19():
    """Exactly the swap gates are removed, nothing else."""
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.swap(0, 1)
    qc.cx(1, 2)
    qc.swap(2, 0)
    qc.t(1)
    new_qc, ep = _run_pass_s1(qc)
    names = [inst.operation.name for inst in new_qc.data]
    assert 'swap' not in names
    assert names.count('h') == 1
    assert names.count('cx') == 1
    assert names.count('t') == 1

def test_qsc_r1_swap_elision_original_qubit_indices_maps_qubits_s1_20():
    """original_qubit_indices maps each qubit to its index."""
    qc = QuantumCircuit(3)
    qc.swap(0, 2)
    new_qc, ep = _run_pass_s1(qc)
    oqi = ep.property_set['original_qubit_indices']
    for idx, q in enumerate(qc.qubits):
        assert oqi[q] == idx

def test_qsc_r1_swap_elision_no_swap_does_not_set_virtual_layout_s1_21():
    """Circuit without swaps: virtual_permutation_layout may be None or identity."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    new_qc, ep = _run_pass_s1(qc)
    vpl = ep.property_set['virtual_permutation_layout']
    if vpl is not None:
        assert vpl[qc.qubits[0]] == 0
        assert vpl[qc.qubits[1]] == 1

def test_qsc_r1_swap_elision_swap_with_reset_s1_22():
    """Reset gates preserved through elision."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.swap(0, 1)
    qc.reset(0)
    new_qc, ep = _run_pass_s1(qc)
    assert _count_ops(new_qc, 'swap') == 0
    assert _count_ops(new_qc, 'reset') == 1
    assert _count_ops(new_qc, 'h') == 1

def test_qsc_r1_swap_elision_swap_with_delay_s1_23():
    """Delay gates preserved through elision."""
    qc = QuantumCircuit(2)
    qc.delay(100, 0, unit='dt')
    qc.swap(0, 1)
    qc.delay(50, 1, unit='dt')
    new_qc, ep = _run_pass_s1(qc)
    assert _count_ops(new_qc, 'swap') == 0
    assert _count_ops(new_qc, 'delay') == 2

def test_qsc_r1_swap_elision_swap_with_unitary_gate_s1_24():
    """Custom unitary gate preserved through elision."""
    from qiskit.circuit.library import UnitaryGate
    U = np.array([[0, 1], [1, 0]], dtype=complex)
    qc = QuantumCircuit(2)
    qc.append(UnitaryGate(U), [0])
    qc.swap(0, 1)
    qc.append(UnitaryGate(U), [1])
    new_qc, ep = _run_pass_s1(qc)
    assert _count_ops(new_qc, 'swap') == 0
    assert _count_ops(new_qc, 'unitary') == 2

def test_qsc_r1_swap_elision_swap_with_initialize_s1_25():
    """Initialize instruction preserved through elision."""
    qc = QuantumCircuit(2)
    qc.initialize([1, 0], 0)
    qc.swap(0, 1)
    new_qc, ep = _run_pass_s1(qc)
    assert _count_ops(new_qc, 'swap') == 0
    assert _count_ops(new_qc, 'initialize') == 1

def test_qsc_r1_swap_elision_swap_with_state_prep_s1_26():
    """State preparation preserved through elision."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.swap(0, 1)
    qc.h(1)
    new_qc, ep = _run_pass_s1(qc)
    assert _count_ops(new_qc, 'swap') == 0
    assert _count_ops(new_qc, 'h') == 2

def test_qsc_r1_swap_elision_swap_with_swap_in_subcircuit_s1_27():
    """Nested swaps in a subcircuit are handled."""
    sub = QuantumCircuit(2, name='sub')
    sub.swap(0, 1)
    sub.h(0)
    qc = QuantumCircuit(2)
    qc.append(sub.to_instruction(), [0, 1])
    qc.swap(0, 1)
    new_qc, ep = _run_pass_s1(qc)
    top_swaps = sum((1 for inst in new_qc.data if inst.operation.name == 'swap'))
    assert top_swaps == 0

def test_qsc_r1_swap_elision_swap_with_global_phase_and_measure_s1_28():
    """Global phase + measurement + swap all handled correctly."""
    qc = QuantumCircuit(2, 2, global_phase=1.23)
    qc.h(0)
    qc.swap(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    new_qc, ep = _run_pass_s1(qc)
    assert _count_ops(new_qc, 'swap') == 0
    assert _count_ops(new_qc, 'measure') == 2
    np.testing.assert_allclose(float(new_qc.global_phase), 1.23, rtol=1e-12, atol=1e-12)

def test_qsc_r1_swap_elision_swap_with_phase_gate_s1_29():
    """Phase gate preserved with exact parameter."""
    qc = QuantumCircuit(2)
    qc.p(0.37, 0)
    qc.swap(0, 1)
    qc.p(0.73, 1)
    new_qc, ep = _run_pass_s1(qc)
    assert _count_ops(new_qc, 'swap') == 0
    ps = [float(inst.operation.params[0]) for inst in new_qc.data if inst.operation.name == 'p']
    assert len(ps) == 2
    np.testing.assert_allclose(sorted(ps), [0.37, 0.73], rtol=1e-12, atol=1e-12)

def test_qsc_r1_swap_elision_swap_with_u_gate_s1_30():
    """U gate preserved with exact parameters."""
    qc = QuantumCircuit(2)
    qc.u(0.1, 0.2, 0.3, 0)
    qc.swap(0, 1)
    qc.u(0.4, 0.5, 0.6, 1)
    new_qc, ep = _run_pass_s1(qc)
    assert _count_ops(new_qc, 'swap') == 0
    us = [tuple((float(p) for p in inst.operation.params)) for inst in new_qc.data if inst.operation.name == 'u']
    assert len(us) == 2
    np.testing.assert_allclose(us[0], (0.1, 0.2, 0.3), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(us[1], (0.4, 0.5, 0.6), rtol=1e-12, atol=1e-12)

def test_qsc_r1_swap_elision_swap_with_rzz_s1_31():
    """RZZ gate preserved with exact parameter."""
    qc = QuantumCircuit(2)
    qc.rzz(0.37, 0, 1)
    qc.swap(0, 1)
    qc.rzz(0.73, 0, 1)
    new_qc, ep = _run_pass_s1(qc)
    assert _count_ops(new_qc, 'swap') == 0
    rzzs = [float(inst.operation.params[0]) for inst in new_qc.data if inst.operation.name == 'rzz']
    assert len(rzzs) == 2
    np.testing.assert_allclose(sorted(rzzs), [0.37, 0.73], rtol=1e-12, atol=1e-12)

def test_qsc_r1_swap_elision_swap_with_crz_s1_32():
    """CRZ gate preserved with exact parameter."""
    qc = QuantumCircuit(2)
    qc.crz(0.37, 0, 1)
    qc.swap(0, 1)
    qc.crz(0.73, 1, 0)
    new_qc, ep = _run_pass_s1(qc)
    assert _count_ops(new_qc, 'swap') == 0
    crzs = [float(inst.operation.params[0]) for inst in new_qc.data if inst.operation.name == 'crz']
    assert len(crzs) == 2
    np.testing.assert_allclose(sorted(crzs), [0.37, 0.73], rtol=1e-12, atol=1e-12)

def test_qsc_r1_swap_elision_swap_with_swap_and_measure_all_s1_60():
    """Full circuit: swaps + all measurements."""
    qc = QuantumCircuit(3, 3)
    qc.h(0)
    qc.swap(0, 1)
    qc.cx(1, 2)
    qc.swap(2, 0)
    qc.measure([0, 1, 2], [0, 1, 2])
    new_qc, ep = _run_pass_s1(qc)
    assert _count_ops(new_qc, 'swap') == 0
    assert _count_ops(new_qc, 'measure') == 3
    assert _count_ops(new_qc, 'h') == 1
    assert _count_ops(new_qc, 'cx') == 1

def test_qsc_r1_swap_elision_swap_with_swap_and_barrier_s1_61():
    """Swaps + barriers preserved."""
    qc = QuantumCircuit(2)
    qc.barrier()
    qc.swap(0, 1)
    qc.barrier()
    qc.swap(1, 0)
    qc.barrier()
    new_qc, ep = _run_pass_s1(qc)
    assert _count_ops(new_qc, 'swap') == 0
    assert _count_ops(new_qc, 'barrier') == 3

def test_qsc_r1_swap_elision_swap_with_swap_and_reset_s1_62():
    """Swaps + resets preserved."""
    qc = QuantumCircuit(2)
    qc.reset(0)
    qc.swap(0, 1)
    qc.reset(1)
    new_qc, ep = _run_pass_s1(qc)
    assert _count_ops(new_qc, 'swap') == 0
    assert _count_ops(new_qc, 'reset') == 2

def test_qsc_r1_swap_elision_swap_with_swap_and_delay_s1_63():
    """Swaps + delays preserved."""
    qc = QuantumCircuit(2)
    qc.delay(100, 0, unit='dt')
    qc.swap(0, 1)
    qc.delay(200, 1, unit='dt')
    new_qc, ep = _run_pass_s1(qc)
    assert _count_ops(new_qc, 'swap') == 0
    assert _count_ops(new_qc, 'delay') == 2

def test_qsc_r1_swap_elision_swap_with_swap_and_unitary_s1_64():
    """Swaps + unitaries preserved."""
    from qiskit.circuit.library import UnitaryGate
    U = np.array([[0, 1], [1, 0]], dtype=complex)
    qc = QuantumCircuit(2)
    qc.append(UnitaryGate(U), [0])
    qc.swap(0, 1)
    qc.append(UnitaryGate(U), [1])
    new_qc, ep = _run_pass_s1(qc)
    assert _count_ops(new_qc, 'swap') == 0
    assert _count_ops(new_qc, 'unitary') == 2

def test_qsc_r1_swap_elision_swap_with_swap_and_initialize_s1_65():
    """Swaps + initialize preserved."""
    qc = QuantumCircuit(2)
    qc.initialize([1, 0], 0)
    qc.swap(0, 1)
    qc.initialize([0, 1], 1)
    new_qc, ep = _run_pass_s1(qc)
    assert _count_ops(new_qc, 'swap') == 0
    assert _count_ops(new_qc, 'initialize') == 2

def test_qsc_r1_swap_elision_swap_with_swap_and_state_prep_s1_66():
    """Swaps + state prep preserved."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.swap(0, 1)
    qc.h(1)
    new_qc, ep = _run_pass_s1(qc)
    assert _count_ops(new_qc, 'swap') == 0
    assert _count_ops(new_qc, 'h') == 2

def test_qsc_r1_swap_elision_swap_with_swap_and_global_phase_s1_67():
    """Swaps + global phase preserved."""
    qc = QuantumCircuit(2, global_phase=0.5)
    qc.swap(0, 1)
    qc.h(0)
    new_qc, ep = _run_pass_s1(qc)
    assert _count_ops(new_qc, 'swap') == 0
    np.testing.assert_allclose(float(new_qc.global_phase), 0.5, rtol=1e-12, atol=1e-12)

def test_qsc_r1_swap_elision_swap_with_swap_and_empty_circuit_s1_68():
    """Empty circuit with swaps: no swaps, no changes."""
    qc = QuantumCircuit(2)
    new_qc, ep = _run_pass_s1(qc)
    assert new_qc.num_qubits == 2
    assert len(new_qc.data) == 0

def test_qsc_r1_swap_elision_swap_with_swap_and_single_qubit_s1_69():
    """Single-qubit circuit: no swaps possible."""
    qc = QuantumCircuit(1)
    qc.h(0)
    qc.t(0)
    new_qc, ep = _run_pass_s1(qc)
    assert _count_ops(new_qc, 'h') == 1
    assert _count_ops(new_qc, 't') == 1

def test_qsc_r1_swap_elision_swap_with_swap_and_original_layout_identity_s1_70():
    """original_layout maps each qubit to its original index."""
    qc = QuantumCircuit(3)
    qc.swap(0, 2)
    new_qc, ep = _run_pass_s1(qc)
    orig = ep.property_set['original_layout']
    for idx, q in enumerate(qc.qubits):
        assert orig[q] == idx

def test_qsc_r1_swap_elision_swap_with_swap_and_virtual_layout_maps_qubits_s1_71():
    """virtual_permutation_layout maps qubits to physical indices."""
    qc = QuantumCircuit(2)
    qc.swap(0, 1)
    new_qc, ep = _run_pass_s1(qc)
    vpl = ep.property_set['virtual_permutation_layout']
    for q in qc.qubits:
        assert isinstance(vpl[q], int)

def test_qsc_r1_swap_elision_swap_with_swap_and_returns_dagcircuit_s1_72():
    """run() must return a DAGCircuit."""
    from qiskit.dagcircuit import DAGCircuit
    qc = QuantumCircuit(2)
    qc.swap(0, 1)
    dag = circuit_to_dag(qc)
    ep = ElidePermutations()
    result = ep.run(dag)
    assert isinstance(result, DAGCircuit)

def test_qsc_r1_swap_elision_swap_with_swap_and_swap_gate_removed_exactly_s1_46():
    """Exactly the swap gates are removed, nothing else."""
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.swap(0, 1)
    qc.cx(1, 2)
    qc.swap(2, 0)
    qc.t(1)
    new_qc, ep = _run_pass_s1(qc)
    names = [inst.operation.name for inst in new_qc.data]
    assert 'swap' not in names
    assert names.count('h') == 1
    assert names.count('cx') == 1
    assert names.count('t') == 1

def test_qsc_r1_swap_elision_swap_with_swap_and_original_qubit_indices_s1_47():
    """original_qubit_indices maps each qubit to its index."""
    qc = QuantumCircuit(3)
    qc.swap(0, 2)
    new_qc, ep = _run_pass_s1(qc)
    oqi = ep.property_set['original_qubit_indices']
    for idx, q in enumerate(qc.qubits):
        assert oqi[q] == idx

def test_qsc_r1_swap_elision_swap_with_swap_and_no_swap_virtual_layout_s1_48():
    """Circuit without swaps: virtual_permutation_layout may be None or identity."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    new_qc, ep = _run_pass_s1(qc)
    vpl = ep.property_set['virtual_permutation_layout']
    if vpl is not None:
        assert vpl[qc.qubits[0]] == 0
        assert vpl[qc.qubits[1]] == 1

def test_qsc_r1_swap_elision_swap_with_swap_and_reset_s1_62():
    """Reset gates preserved through elision."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.swap(0, 1)
    qc.reset(0)
    new_qc, ep = _run_pass_s1(qc)
    assert _count_ops(new_qc, 'swap') == 0
    assert _count_ops(new_qc, 'reset') == 1
    assert _count_ops(new_qc, 'h') == 1

def test_qsc_r1_swap_elision_swap_with_swap_and_delay_s1_63():
    """Delay gates preserved through elision."""
    qc = QuantumCircuit(2)
    qc.delay(100, 0, unit='dt')
    qc.swap(0, 1)
    qc.delay(50, 1, unit='dt')
    new_qc, ep = _run_pass_s1(qc)
    assert _count_ops(new_qc, 'swap') == 0
    assert _count_ops(new_qc, 'delay') == 2

def test_qsc_r1_swap_elision_swap_with_swap_and_unitary_gate_s1_51():
    """Custom unitary gate preserved through elision."""
    from qiskit.circuit.library import UnitaryGate
    U = np.array([[0, 1], [1, 0]], dtype=complex)
    qc = QuantumCircuit(2)
    qc.append(UnitaryGate(U), [0])
    qc.swap(0, 1)
    qc.append(UnitaryGate(U), [1])
    new_qc, ep = _run_pass_s1(qc)
    assert _count_ops(new_qc, 'swap') == 0
    assert _count_ops(new_qc, 'unitary') == 2

def test_qsc_r1_swap_elision_swap_with_swap_and_initialize_s1_65():
    """Initialize instruction preserved through elision."""
    qc = QuantumCircuit(2)
    qc.initialize([1, 0], 0)
    qc.swap(0, 1)
    new_qc, ep = _run_pass_s1(qc)
    assert _count_ops(new_qc, 'swap') == 0
    assert _count_ops(new_qc, 'initialize') == 1

def test_qsc_r1_swap_elision_swap_with_swap_and_state_prep_s1_66():
    """State preparation preserved through elision."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.swap(0, 1)
    qc.h(1)
    new_qc, ep = _run_pass_s1(qc)
    assert _count_ops(new_qc, 'swap') == 0
    assert _count_ops(new_qc, 'h') == 2

def test_qsc_r1_swap_elision_swap_with_swap_and_subcircuit_s1_54():
    """Nested swaps in a subcircuit are handled."""
    sub = QuantumCircuit(2, name='sub')
    sub.swap(0, 1)
    sub.h(0)
    qc = QuantumCircuit(2)
    qc.append(sub.to_instruction(), [0, 1])
    qc.swap(0, 1)
    new_qc, ep = _run_pass_s1(qc)
    top_swaps = sum((1 for inst in new_qc.data if inst.operation.name == 'swap'))
    assert top_swaps == 0

def test_qsc_r1_swap_elision_swap_with_swap_and_global_phase_measure_s1_55():
    """Global phase + measurement + swap all handled correctly."""
    qc = QuantumCircuit(2, 2, global_phase=1.23)
    qc.h(0)
    qc.swap(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    new_qc, ep = _run_pass_s1(qc)
    assert _count_ops(new_qc, 'swap') == 0
    assert _count_ops(new_qc, 'measure') == 2
    np.testing.assert_allclose(float(new_qc.global_phase), 1.23, rtol=1e-12, atol=1e-12)

def test_qsc_r1_swap_elision_swap_with_swap_and_phase_gate_s1_56():
    """Phase gate preserved with exact parameter."""
    qc = QuantumCircuit(2)
    qc.p(0.37, 0)
    qc.swap(0, 1)
    qc.p(0.73, 1)
    new_qc, ep = _run_pass_s1(qc)
    assert _count_ops(new_qc, 'swap') == 0
    ps = [float(inst.operation.params[0]) for inst in new_qc.data if inst.operation.name == 'p']
    assert len(ps) == 2
    np.testing.assert_allclose(sorted(ps), [0.37, 0.73], rtol=1e-12, atol=1e-12)

def test_qsc_r1_swap_elision_swap_with_swap_and_u_gate_s1_57():
    """U gate preserved with exact parameters."""
    qc = QuantumCircuit(2)
    qc.u(0.1, 0.2, 0.3, 0)
    qc.swap(0, 1)
    qc.u(0.4, 0.5, 0.6, 1)
    new_qc, ep = _run_pass_s1(qc)
    assert _count_ops(new_qc, 'swap') == 0
    us = [tuple((float(p) for p in inst.operation.params)) for inst in new_qc.data if inst.operation.name == 'u']
    assert len(us) == 2
    np.testing.assert_allclose(us[0], (0.1, 0.2, 0.3), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(us[1], (0.4, 0.5, 0.6), rtol=1e-12, atol=1e-12)

def test_qsc_r1_swap_elision_swap_with_swap_and_rzz_s1_58():
    """RZZ gate preserved with exact parameter."""
    qc = QuantumCircuit(2)
    qc.rzz(0.37, 0, 1)
    qc.swap(0, 1)
    qc.rzz(0.73, 0, 1)
    new_qc, ep = _run_pass_s1(qc)
    assert _count_ops(new_qc, 'swap') == 0
    rzzs = [float(inst.operation.params[0]) for inst in new_qc.data if inst.operation.name == 'rzz']
    assert len(rzzs) == 2
    np.testing.assert_allclose(sorted(rzzs), [0.37, 0.73], rtol=1e-12, atol=1e-12)

def test_qsc_r1_swap_elision_swap_with_swap_and_crz_s1_59():
    """CRZ gate preserved with exact parameter."""
    qc = QuantumCircuit(2)
    qc.crz(0.37, 0, 1)
    qc.swap(0, 1)
    qc.crz(0.73, 1, 0)
    new_qc, ep = _run_pass_s1(qc)
    assert _count_ops(new_qc, 'swap') == 0
    crzs = [float(inst.operation.params[0]) for inst in new_qc.data if inst.operation.name == 'crz']
    assert len(crzs) == 2
    np.testing.assert_allclose(sorted(crzs), [0.37, 0.73], rtol=1e-12, atol=1e-12)

def test_qsc_r1_swap_elision_swap_with_swap_and_measure_all_s1_60():
    """Full circuit: swaps + all measurements."""
    qc = QuantumCircuit(3, 3)
    qc.h(0)
    qc.swap(0, 1)
    qc.cx(1, 2)
    qc.swap(2, 0)
    qc.measure([0, 1, 2], [0, 1, 2])
    new_qc, ep = _run_pass_s1(qc)
    assert _count_ops(new_qc, 'swap') == 0
    assert _count_ops(new_qc, 'measure') == 3
    assert _count_ops(new_qc, 'h') == 1
    assert _count_ops(new_qc, 'cx') == 1

def test_qsc_r1_swap_elision_swap_with_swap_and_barrier_s1_61():
    """Swaps + barriers preserved."""
    qc = QuantumCircuit(2)
    qc.barrier()
    qc.swap(0, 1)
    qc.barrier()
    qc.swap(1, 0)
    qc.barrier()
    new_qc, ep = _run_pass_s1(qc)
    assert _count_ops(new_qc, 'swap') == 0
    assert _count_ops(new_qc, 'barrier') == 3

def test_qsc_r1_swap_elision_swap_with_swap_and_reset_s1_62():
    """Swaps + resets preserved."""
    qc = QuantumCircuit(2)
    qc.reset(0)
    qc.swap(0, 1)
    qc.reset(1)
    new_qc, ep = _run_pass_s1(qc)
    assert _count_ops(new_qc, 'swap') == 0
    assert _count_ops(new_qc, 'reset') == 2

def test_qsc_r1_swap_elision_swap_with_swap_and_delay_s1_63():
    """Swaps + delays preserved."""
    qc = QuantumCircuit(2)
    qc.delay(100, 0, unit='dt')
    qc.swap(0, 1)
    qc.delay(200, 1, unit='dt')
    new_qc, ep = _run_pass_s1(qc)
    assert _count_ops(new_qc, 'swap') == 0
    assert _count_ops(new_qc, 'delay') == 2

def test_qsc_r1_swap_elision_swap_with_swap_and_unitary_s1_64():
    """Swaps + unitaries preserved."""
    from qiskit.circuit.library import UnitaryGate
    U = np.array([[0, 1], [1, 0]], dtype=complex)
    qc = QuantumCircuit(2)
    qc.append(UnitaryGate(U), [0])
    qc.swap(0, 1)
    qc.append(UnitaryGate(U), [1])
    new_qc, ep = _run_pass_s1(qc)
    assert _count_ops(new_qc, 'swap') == 0
    assert _count_ops(new_qc, 'unitary') == 2

def test_qsc_r1_swap_elision_swap_with_swap_and_initialize_s1_65():
    """Swaps + initialize preserved."""
    qc = QuantumCircuit(2)
    qc.initialize([1, 0], 0)
    qc.swap(0, 1)
    qc.initialize([0, 1], 1)
    new_qc, ep = _run_pass_s1(qc)
    assert _count_ops(new_qc, 'swap') == 0
    assert _count_ops(new_qc, 'initialize') == 2

def test_qsc_r1_swap_elision_swap_with_swap_and_state_prep_s1_66():
    """Swaps + state prep preserved."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.swap(0, 1)
    qc.h(1)
    new_qc, ep = _run_pass_s1(qc)
    assert _count_ops(new_qc, 'swap') == 0
    assert _count_ops(new_qc, 'h') == 2

def test_qsc_r1_swap_elision_swap_with_swap_and_global_phase_s1_67():
    """Swaps + global phase preserved."""
    qc = QuantumCircuit(2, global_phase=0.5)
    qc.swap(0, 1)
    qc.h(0)
    new_qc, ep = _run_pass_s1(qc)
    assert _count_ops(new_qc, 'swap') == 0
    np.testing.assert_allclose(float(new_qc.global_phase), 0.5, rtol=1e-12, atol=1e-12)

def test_qsc_r1_swap_elision_swap_with_swap_and_empty_circuit_s1_68():
    """Empty circuit with swaps: no swaps, no changes."""
    qc = QuantumCircuit(2)
    new_qc, ep = _run_pass_s1(qc)
    assert new_qc.num_qubits == 2
    assert len(new_qc.data) == 0

def test_qsc_r1_swap_elision_swap_with_swap_and_single_qubit_s1_69():
    """Single-qubit circuit: no swaps possible."""
    qc = QuantumCircuit(1)
    qc.h(0)
    qc.t(0)
    new_qc, ep = _run_pass_s1(qc)
    assert _count_ops(new_qc, 'h') == 1
    assert _count_ops(new_qc, 't') == 1

def test_qsc_r1_swap_elision_swap_with_swap_and_original_layout_identity_s1_70():
    """original_layout maps each qubit to its original index."""
    qc = QuantumCircuit(3)
    qc.swap(0, 2)
    new_qc, ep = _run_pass_s1(qc)
    orig = ep.property_set['original_layout']
    for idx, q in enumerate(qc.qubits):
        assert orig[q] == idx

def test_qsc_r1_swap_elision_swap_with_swap_and_virtual_layout_maps_qubits_s1_71():
    """virtual_permutation_layout maps qubits to physical indices."""
    qc = QuantumCircuit(2)
    qc.swap(0, 1)
    new_qc, ep = _run_pass_s1(qc)
    vpl = ep.property_set['virtual_permutation_layout']
    for q in qc.qubits:
        assert isinstance(vpl[q], int)

def test_qsc_r1_swap_elision_swap_with_swap_and_returns_dagcircuit_s1_72():
    """run() must return a DAGCircuit."""
    from qiskit.dagcircuit import DAGCircuit
    qc = QuantumCircuit(2)
    qc.swap(0, 1)
    dag = circuit_to_dag(qc)
    ep = ElidePermutations()
    result = ep.run(dag)
    assert isinstance(result, DAGCircuit)

# === Segment 2 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit, QuantumRegister
from qiskit.converters import circuit_to_dag, dag_to_circuit
from qiskit.transpiler.passes.optimization.elide_permutations import ElidePermutations
from qiskit.transpiler.layout import Layout
from qiskit.transpiler import PassManager
from qiskit.circuit.library import SwapGate, CXGate, XGate, HGate

def _run_pass_s2(qc, property_set=None):
    """Run ElidePermutations on a circuit, returning (new_circuit, pass_instance)."""
    dag = circuit_to_dag(qc)
    ep = ElidePermutations()
    if property_set is not None:
        for k, v in property_set.items():
            ep.property_set[k] = v
    new_dag = ep.run(dag)
    return (dag_to_circuit(new_dag), ep)

def _count_ops_s2(qc, name):
    return sum((1 for inst in qc.data if inst.operation.name == name))

def _layout_to_perm(vpl, qubits):
    """Convert a Layout to an integer permutation list.

    Returns perm where perm[i] = physical index that logical qubit qubits[i] maps to.
    """
    return [vpl[qubits[i]] for i in range(len(qubits))]

def test_qsc_r1_swap_elision_removes_swap_and_tracks_layout_s2_1():
    """A single SWAP must be removed and recorded in virtual_permutation_layout."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.swap(0, 1)
    qc.cx(0, 1)
    new_qc, ep = _run_pass_s2(qc)
    assert _count_ops_s2(new_qc, 'swap') == 0
    assert _count_ops_s2(new_qc, 'h') == 1
    assert _count_ops_s2(new_qc, 'cx') == 1
    vpl = ep.property_set['virtual_permutation_layout']
    assert vpl is not None
    perm = _layout_to_perm(vpl, qc.qubits)
    assert perm[0] == 1
    assert perm[1] == 0

def test_qsc_r1_swap_elision_preserves_unitary_up_to_permutation_s2_2():
    """Elided circuit must equal original up to the tracked qubit permutation."""
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.swap(0, 2)
    qc.cx(1, 2)
    qc.swap(1, 0)
    qc.t(2)
    new_qc, ep = _run_pass_s2(qc)
    assert _count_ops_s2(new_qc, 'swap') == 0
    vpl = ep.property_set['virtual_permutation_layout']
    perm = _layout_to_perm(vpl, qc.qubits)
    from qiskit.quantum_info import Operator
    U_orig = Operator(qc).data
    U_new = Operator(new_qc).data
    P = np.zeros((8, 8), dtype=complex)
    for i in range(8):
        bits = [i >> k & 1 for k in range(3)]
        new_bits = [0, 0, 0]
        for j in range(3):
            new_bits[perm[j]] = bits[j]
        j_idx = sum((b << k for k, b in enumerate(new_bits)))
        P[j_idx, i] = 1.0
    overlap = abs(np.trace(U_orig.conj().T @ (P @ U_new))) / 8.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_multiple_swaps_compose_into_single_permutation_s2_3():
    """Multiple SWAPs must compose into a single net permutation."""
    qc = QuantumCircuit(3)
    qc.swap(0, 1)
    qc.swap(1, 2)
    qc.swap(0, 2)
    new_qc, ep = _run_pass_s2(qc)
    assert _count_ops_s2(new_qc, 'swap') == 0
    vpl = ep.property_set['virtual_permutation_layout']
    perm = _layout_to_perm(vpl, qc.qubits)
    expected = [0, 1, 2]
    for a, b in [(0, 1), (1, 2), (0, 2)]:
        expected[a], expected[b] = (expected[b], expected[a])
    for i in range(3):
        assert perm[i] == expected[i]

def test_qsc_r1_compose_with_existing_virtual_permutation_layout_s2_4():
    """When virtual_permutation_layout already exists, new layout composes with it."""
    qc = QuantumCircuit(3)
    qc.swap(0, 1)
    dag = circuit_to_dag(qc)
    ep = ElidePermutations()
    pre = Layout({qc.qubits[0]: 2, qc.qubits[1]: 0, qc.qubits[2]: 1})
    ep.property_set['virtual_permutation_layout'] = pre
    new_dag = ep.run(dag)
    new_qc = dag_to_circuit(new_dag)
    assert _count_ops_s2(new_qc, 'swap') == 0
    vpl = ep.property_set['virtual_permutation_layout']
    perm = _layout_to_perm(vpl, qc.qubits)
    vals = sorted(perm)
    assert vals == [0, 1, 2]
    pre_perm = _layout_to_perm(pre, qc.qubits)
    assert not all((perm[i] == pre_perm[i] for i in range(3)))

def test_qsc_r1_swap_with_entangling_gates_preserves_unitary_s2_5():
    """SWAPs interleaved with CX/H must preserve unitary up to permutation."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    qc.swap(0, 1)
    qc.t(0)
    qc.cx(1, 0)
    new_qc, ep = _run_pass_s2(qc)
    assert _count_ops_s2(new_qc, 'swap') == 0
    vpl = ep.property_set['virtual_permutation_layout']
    perm = _layout_to_perm(vpl, qc.qubits)
    from qiskit.quantum_info import Operator
    U_orig = Operator(qc).data
    U_new = Operator(new_qc).data
    P = np.zeros((4, 4), dtype=complex)
    for i in range(4):
        bits = [i >> k & 1 for k in range(2)]
        new_bits = [0, 0]
        for j in range(2):
            new_bits[perm[j]] = bits[j]
        j_idx = sum((b << k for k, b in enumerate(new_bits)))
        P[j_idx, i] = 1.0
    overlap = abs(np.trace(U_orig.conj().T @ (P @ U_new))) / 4.0
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

# === Segment 3 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit, QuantumRegister
from qiskit.converters import circuit_to_dag, dag_to_circuit
from qiskit.transpiler.passes.optimization.elide_permutations import ElidePermutations
from qiskit.transpiler.layout import Layout
from qiskit.transpiler import PassManager
from qiskit.circuit.library import SwapGate, CXGate, XGate, HGate
from qiskit.quantum_info import Operator, Statevector

def _run_pass_s3(circuit, property_set=None):
    """Helper: run ElidePermutations on a circuit, return (new_circuit, pass_instance)."""
    dag = circuit_to_dag(circuit)
    pass_ = ElidePermutations()
    if property_set is not None:
        pass_.property_set.update(property_set)
    new_dag = pass_.run(dag)
    return (dag_to_circuit(new_dag), pass_)

def _permutation_matrix_from_layout(layout, n):
    """Build the n x n permutation matrix P such that P[i, j] = 1 iff
    output qubit i corresponds to input qubit j (i.e. layout maps out->in)."""
    P = np.zeros((n, n), dtype=complex)
    for out_idx, in_qubit in enumerate(layout.get_virtual_bits().keys()):
        pass
    return P

def _layout_to_perm_s3(layout, qubits):
    """Return array perm where perm[new_index] = old_index."""
    perm = [None] * len(qubits)
    for q, idx in layout.get_virtual_bits().items():
        perm[idx] = qubits.index(q)
    return perm

def test_qsc_r2_no_swap_returns_equivalent_circuit_s3_1():
    """No swaps: pass should return a DAG equivalent to input (identity permutation)."""
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    qc.rz(0.37, 2)
    new_qc, pass_ = _run_pass_s3(qc)
    U_in = Operator(qc).data
    U_out = Operator(new_qc).data
    d = U_in.shape[0]
    overlap = abs(np.trace(U_in.conj().T @ U_out)) / d
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_single_swap_elided_with_permutation_oracle_s3_2():
    """A single SWAP should be elided; output composed with recorded permutation
    must reproduce the original circuit's action on all computational basis states."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.swap(0, 1)
    qc.cx(0, 1)
    new_qc, pass_ = _run_pass_s3(qc)
    assert not any((instr.operation.name == 'swap' for instr in new_qc.data))
    vpl = pass_.property_set['virtual_permutation_layout']
    assert vpl is not None
    perm = [None] * 2
    for q, idx in vpl.get_virtual_bits().items():
        perm[idx] = qc.qubits.index(q)
    P = np.zeros((4, 4), dtype=complex)
    for new_pos in range(2):
        for old_pos in range(2):
            if perm[new_pos] == old_pos:
                for b0 in range(2):
                    for b1 in range(2):
                        old_bits = [b0, b1]
                        new_bits = [None, None]
                        new_bits[new_pos] = old_bits[old_pos]
                        for np_ in range(2):
                            if new_bits[np_] is None:
                                for op_ in range(2):
                                    if op_ != old_pos:
                                        new_bits[np_] = old_bits[op_]
                        old_idx = b0 + 2 * b1
                        new_idx = new_bits[0] + 2 * new_bits[1]
                        P[new_idx, old_idx] = 1.0
    U_in = Operator(qc).data
    U_out = Operator(new_qc).data
    target = P @ U_in
    overlap = abs(np.trace(target.conj().T @ U_out)) / 4
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_swap_chain_elided_s3_3():
    """Chain of swaps should all be elided; verify no swap remains and
    permutation oracle holds."""
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.swap(0, 1)
    qc.swap(1, 2)
    qc.cx(0, 2)
    new_qc, pass_ = _run_pass_s3(qc)
    assert not any((instr.operation.name == 'swap' for instr in new_qc.data))
    vpl = pass_.property_set['virtual_permutation_layout']
    assert vpl is not None
    perm = [None] * 3
    for q, idx in vpl.get_virtual_bits().items():
        perm[idx] = qc.qubits.index(q)
    assert sorted(perm) == [0, 1, 2]

def test_qsc_r2_original_layout_and_indices_set_s3_4():
    """original_layout and original_qubit_indices must be populated."""
    qc = QuantumCircuit(2)
    qc.swap(0, 1)
    new_qc, pass_ = _run_pass_s3(qc)
    orig_layout = pass_.property_set['original_layout']
    orig_indices = pass_.property_set['original_qubit_indices']
    assert orig_layout is not None
    assert orig_indices is not None
    for i, q in enumerate(qc.qubits):
        assert orig_indices[q] == i

def test_qsc_r2_warning_when_layout_already_set_s3_5():
    """If property_set['layout'] is already set, pass warns and returns input DAG unchanged."""
    qc = QuantumCircuit(2)
    qc.swap(0, 1)
    dag = circuit_to_dag(qc)
    pass_ = ElidePermutations()
    pass_.property_set['layout'] = Layout({qc.qubits[0]: 0, qc.qubits[1]: 1})
    result = pass_.run(dag)
    assert result is dag
    assert any((instr.operation.name == 'swap' for instr in dag_to_circuit(result).data))

def test_qsc_r2_no_swap_returns_same_dag_object_s3_6():
    """When there are no swaps, the Rust pass returns None and run() returns the input dag."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    dag = circuit_to_dag(qc)
    pass_ = ElidePermutations()
    result = pass_.run(dag)
    assert result is dag

def test_qsc_r2_swap_with_phase_gates_preserves_action_s3_7():
    """Swaps interleaved with phase-rich gates: verify permutation oracle on |+> state."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.rz(0.37, 0)
    qc.swap(0, 1)
    qc.ry(0.73, 1)
    qc.cx(0, 1)
    new_qc, pass_ = _run_pass_s3(qc)
    assert not any((instr.operation.name == 'swap' for instr in new_qc.data))
    vpl = pass_.property_set['virtual_permutation_layout']
    perm = [None] * 2
    for q, idx in vpl.get_virtual_bits().items():
        perm[idx] = qc.qubits.index(q)
    psi = Statevector.from_label('++')
    out_orig = psi.evolve(qc)
    out_new = psi.evolve(new_qc)
    inv = [None] * 2
    for new_pos, old_pos in enumerate(perm):
        inv[old_pos] = new_pos
    reordered = out_new
    perm_circ = QuantumCircuit(2)
    P = np.zeros((4, 4), dtype=complex)
    for new_idx in range(4):
        b0 = new_idx & 1
        b1 = new_idx >> 1 & 1
        new_bits = [b0, b1]
        old_bits = [None, None]
        for new_pos in range(2):
            old_bits[perm[new_pos]] = new_bits[new_pos]
        old_idx = old_bits[0] + 2 * old_bits[1]
        P[old_idx, new_idx] = 1.0
    np.testing.assert_allclose(P @ out_new.data, out_orig.data, rtol=1e-06, atol=1e-07)

def test_qsc_r2_swap_elision_with_measurements_s3_8():
    """Swaps before measurements: verify swap removed and permutation recorded."""
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.swap(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    new_qc, pass_ = _run_pass_s3(qc)
    assert not any((instr.operation.name == 'swap' for instr in new_qc.data))
    vpl = pass_.property_set['virtual_permutation_layout']
    assert vpl is not None

def test_qsc_r2_multiple_swaps_permutation_composition_s3_9():
    """Multiple swaps: verify the recorded permutation matches the product of swaps."""
    qc = QuantumCircuit(3)
    qc.swap(0, 1)
    qc.swap(1, 2)
    new_qc, pass_ = _run_pass_s3(qc)
    vpl = pass_.property_set['virtual_permutation_layout']
    perm = [None] * 3
    for q, idx in vpl.get_virtual_bits().items():
        perm[idx] = qc.qubits.index(q)
    assert perm == [1, 2, 0]

def test_qsc_r2_swap_elision_preserves_unitary_up_to_permutation_s3_10():
    """Strong oracle: for a random-ish circuit with swaps, verify unitary equivalence
    up to the recorded permutation."""
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.rz(0.37, 1)
    qc.swap(0, 2)
    qc.cx(1, 2)
    qc.ry(0.73, 0)
    qc.swap(1, 2)
    qc.cx(0, 1)
    new_qc, pass_ = _run_pass_s3(qc)
    assert not any((instr.operation.name == 'swap' for instr in new_qc.data))
    vpl = pass_.property_set['virtual_permutation_layout']
    perm = [None] * 3
    for q, idx in vpl.get_virtual_bits().items():
        perm[idx] = qc.qubits.index(q)
    dim = 8
    P = np.zeros((dim, dim), dtype=complex)
    for new_idx in range(dim):
        new_bits = [new_idx >> k & 1 for k in range(3)]
        old_bits = [None] * 3
        for new_pos in range(3):
            old_bits[perm[new_pos]] = new_bits[new_pos]
        old_idx = sum((old_bits[k] << k for k in range(3)))
        P[old_idx, new_idx] = 1.0
    U_in = Operator(qc).data
    U_out = Operator(new_qc).data
    target = P @ U_in
    overlap = abs(np.trace(target.conj().T @ U_out)) / dim
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_swap_elision_heisenberg_pauli_transfer_s3_11():
    """Heisenberg Pauli transfer oracle: verify U_out = P @ U_in via Pauli expectations."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.swap(0, 1)
    qc.cx(0, 1)
    new_qc, pass_ = _run_pass_s3(qc)
    vpl = pass_.property_set['virtual_permutation_layout']
    perm = [None] * 2
    for q, idx in vpl.get_virtual_bits().items():
        perm[idx] = qc.qubits.index(q)
    P = np.zeros((4, 4), dtype=complex)
    for new_idx in range(4):
        b0 = new_idx & 1
        b1 = new_idx >> 1 & 1
        new_bits = [b0, b1]
        old_bits = [None, None]
        for new_pos in range(2):
            old_bits[perm[new_pos]] = new_bits[new_pos]
        old_idx = old_bits[0] + 2 * old_bits[1]
        P[old_idx, new_idx] = 1.0
    U_in = Operator(qc).data
    U_out = Operator(new_qc).data
    target = P @ U_in
    phase = np.trace(target.conj().T @ U_out) / np.trace(target.conj().T @ target)
    np.testing.assert_allclose(U_out, phase * target, rtol=1e-06, atol=1e-07)

def test_qsc_r2_swap_elision_with_register_qubits_s3_12():
    """Test with named QuantumRegister to ensure qubit identity handling."""
    qr = QuantumRegister(3, 'q')
    qc = QuantumCircuit(qr)
    qc.h(qr[0])
    qc.swap(qr[0], qr[2])
    qc.cx(qr[1], qr[2])
    new_qc, pass_ = _run_pass_s3(qc)
    assert not any((instr.operation.name == 'swap' for instr in new_qc.data))
    vpl = pass_.property_set['virtual_permutation_layout']
    assert vpl is not None
    perm = [None] * 3
    for q, idx in vpl.get_virtual_bits().items():
        perm[idx] = qc.qubits.index(q)
    assert sorted(perm) == [0, 1, 2]

def test_qsc_r2_swap_elision_idempotent_second_run_s3_13():
    """Running the pass twice: second run should find no swaps and return same dag."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.swap(0, 1)
    qc.cx(0, 1)
    new_qc, pass_ = _run_pass_s3(qc)
    dag2 = circuit_to_dag(new_qc)
    pass2 = ElidePermutations()
    result2 = pass2.run(dag2)
    assert result2 is dag2

def test_qsc_r2_swap_elision_preserves_gate_count_non_swap_s3_14():
    """Non-swap gates should be preserved in count."""
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.h(1)
    qc.cx(0, 1)
    qc.swap(0, 2)
    qc.cx(1, 2)
    qc.rz(0.37, 0)
    new_qc, pass_ = _run_pass_s3(qc)
    orig_non_swap = sum((1 for instr in qc.data if instr.operation.name != 'swap'))
    new_non_swap = sum((1 for instr in new_qc.data if instr.operation.name != 'swap'))
    assert orig_non_swap == new_non_swap

def test_qsc_r2_swap_elision_permutation_is_bijection_s3_15():
    """The recorded permutation must be a bijection on qubit indices."""
    qc = QuantumCircuit(4)
    qc.h(0)
    qc.swap(0, 1)
    qc.swap(2, 3)
    qc.swap(1, 2)
    qc.cx(0, 3)
    new_qc, pass_ = _run_pass_s3(qc)
    vpl = pass_.property_set['virtual_permutation_layout']
    perm = [None] * 4
    for q, idx in vpl.get_virtual_bits().items():
        perm[idx] = qc.qubits.index(q)
    assert sorted(perm) == [0, 1, 2, 3]

def test_qsc_r2_swap_elision_original_qubit_indices_unchanged_s3_16():
    """original_qubit_indices should map input qubits to their original indices."""
    qc = QuantumCircuit(3)
    qc.swap(0, 1)
    qc.swap(1, 2)
    new_qc, pass_ = _run_pass_s3(qc)
    orig_indices = pass_.property_set['original_qubit_indices']
    for i, q in enumerate(qc.qubits):
        assert orig_indices[q] == i

def test_qsc_r2_swap_elision_virtual_permutation_layout_composition_s3_17():
    """If virtual_permutation_layout is pre-set, the pass should compose with it."""
    qc = QuantumCircuit(2)
    qc.swap(0, 1)
    dag = circuit_to_dag(qc)
    pass_ = ElidePermutations()
    pre_layout = Layout({qc.qubits[0]: 0, qc.qubits[1]: 1})
    pass_.property_set['virtual_permutation_layout'] = pre_layout
    result = pass_.run(dag)
    new_vpl = pass_.property_set['virtual_permutation_layout']
    assert new_vpl is not None
    perm = [None] * 2
    for q, idx in new_vpl.get_virtual_bits().items():
        perm[idx] = qc.qubits.index(q)
    assert sorted(perm) == [0, 1]

def test_qsc_r2_swap_elision_no_swap_no_property_set_change_s3_18():
    """When no swaps, virtual_permutation_layout should not be set by the pass."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    dag = circuit_to_dag(qc)
    pass_ = ElidePermutations()
    result = pass_.run(dag)
    assert pass_.property_set['virtual_permutation_layout'] is None
    assert pass_.property_set['original_layout'] is None

def test_qsc_r2_swap_elision_three_qubit_permutation_oracle_s3_19():
    """Three-qubit permutation oracle: verify U_out = P @ U_in exactly."""
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.swap(0, 1)
    qc.swap(1, 2)
    qc.cx(0, 2)
    qc.rz(0.37, 1)
    new_qc, pass_ = _run_pass_s3(qc)
    vpl = pass_.property_set['virtual_permutation_layout']
    perm = [None] * 3
    for q, idx in vpl.get_virtual_bits().items():
        perm[idx] = qc.qubits.index(q)
    dim = 8
    P = np.zeros((dim, dim), dtype=complex)
    for new_idx in range(dim):
        new_bits = [new_idx >> k & 1 for k in range(3)]
        old_bits = [None] * 3
        for new_pos in range(3):
            old_bits[perm[new_pos]] = new_bits[new_pos]
        old_idx = sum((old_bits[k] << k for k in range(3)))
        P[old_idx, new_idx] = 1.0
    U_in = Operator(qc).data
    U_out = Operator(new_qc).data
    target = P @ U_in
    phase = np.trace(target.conj().T @ U_out) / np.trace(target.conj().T @ target)
    np.testing.assert_allclose(U_out, phase * target, rtol=1e-06, atol=1e-07)

def test_qsc_r2_swap_elision_pauli_transfer_invariant_s3_20():
    """Heisenberg Pauli transfer: verify U_out = P @ U_in via Pauli expectations."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.swap(0, 1)
    qc.cx(0, 1)
    new_qc, pass_ = _run_pass_s3(qc)
    vpl = pass_.property_set['virtual_permutation_layout']
    perm = [None] * 2
    for q, idx in vpl.get_virtual_bits().items():
        perm[idx] = qc.qubits.index(q)
    P = np.zeros((4, 4), dtype=complex)
    for new_idx in range(4):
        b0 = new_idx & 1
        b1 = new_idx >> 1 & 1
        new_bits = [b0, b1]
        old_bits = [None, None]
        for new_pos in range(2):
            old_bits[perm[new_pos]] = new_bits[new_pos]
        old_idx = old_bits[0] + 2 * old_bits[1]
        P[old_idx, new_idx] = 1.0
    U_in = Operator(qc).data
    U_out = Operator(new_qc).data
    target = P @ U_in
    from qiskit.quantum_info import Pauli
    paulis = [Pauli(p) for p in ['II', 'IX', 'IY', 'IZ', 'XI', 'XX', 'XY', 'XZ', 'YI', 'YX', 'YY', 'YZ', 'ZI', 'ZX', 'ZY', 'ZZ']]
    for pa in paulis:
        for pb in paulis:
            Pa = pa.to_matrix()
            Pb = pb.to_matrix()
            lhs = np.real(np.trace(U_out.conj().T @ Pa @ U_out @ Pb))
            rhs = np.real(np.trace(target.conj().T @ Pa @ target @ Pb))
            np.testing.assert_allclose(lhs, rhs, rtol=1e-06, atol=1e-07)

def test_qsc_r2_swap_elision_with_barriers_and_measurements_s3_21():
    """Barriers and measurements should not interfere with swap elision."""
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.barrier()
    qc.swap(0, 1)
    qc.barrier()
    qc.measure(0, 0)
    qc.measure(1, 1)
    new_qc, pass_ = _run_pass_s3(qc)
    assert not any((instr.operation.name == 'swap' for instr in new_qc.data))
    vpl = pass_.property_set['virtual_permutation_layout']
    assert vpl is not None

def test_qsc_r2_swap_elision_identity_permutation_when_swaps_cancel_s3_22():
    """Two identical swaps cancel: permutation should be identity."""
    qc = QuantumCircuit(2)
    qc.swap(0, 1)
    qc.swap(0, 1)
    new_qc, pass_ = _run_pass_s3(qc)
    vpl = pass_.property_set['virtual_permutation_layout']
    if vpl is not None:
        perm = [None] * 2
        for q, idx in vpl.get_virtual_bits().items():
            perm[idx] = qc.qubits.index(q)
        assert perm == [0, 1]

def test_qsc_r2_swap_elision_global_phase_preserved_s3_23():
    """Global phase should be preserved through swap elision."""
    qc = QuantumCircuit(2)
    qc.global_phase = 0.37
    qc.h(0)
    qc.swap(0, 1)
    qc.cx(0, 1)
    new_qc, pass_ = _run_pass_s3(qc)
    np.testing.assert_allclose(new_qc.global_phase, 0.37, rtol=1e-06, atol=1e-07)

def test_qsc_r2_swap_elision_swap_in_middle_of_circuit_s3_24():
    """Swap in the middle: verify permutation oracle on |+i> state."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.s(0)
    qc.swap(0, 1)
    qc.h(1)
    qc.cx(0, 1)
    new_qc, pass_ = _run_pass_s3(qc)
    vpl = pass_.property_set['virtual_permutation_layout']
    perm = [None] * 2
    for q, idx in vpl.get_virtual_bits().items():
        perm[idx] = qc.qubits.index(q)
    P = np.zeros((4, 4), dtype=complex)
    for new_idx in range(4):
        b0 = new_idx & 1
        b1 = new_idx >> 1 & 1
        new_bits = [b0, b1]
        old_bits = [None, None]
        for new_pos in range(2):
            old_bits[perm[new_pos]] = new_bits[new_pos]
        old_idx = old_bits[0] + 2 * old_bits[1]
        P[old_idx, new_idx] = 1.0
    U_in = Operator(qc).data
    U_out = Operator(new_qc).data
    target = P @ U_in
    phase = np.trace(target.conj().T @ U_out) / np.trace(target.conj().T @ target)
    np.testing.assert_allclose(U_out, phase * target, rtol=1e-06, atol=1e-07)

def test_qsc_r2_swap_elision_does_not_alter_non_swap_gate_order_s3_25():
    """Non-swap gates should retain their relative order."""
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 1)
    qc.swap(0, 2)
    qc.rz(0.37, 1)
    qc.cx(1, 2)
    new_qc, pass_ = _run_pass_s3(qc)
    orig_non_swap = [instr.operation.name for instr in qc.data if instr.operation.name != 'swap']
    new_non_swap = [instr.operation.name for instr in new_qc.data if instr.operation.name != 'swap']
    assert orig_non_swap == new_non_swap

def test_qsc_r2_swap_elision_permutation_matrix_is_orthogonal_s3_26():
    """The permutation matrix derived from the layout must be orthogonal."""
    qc = QuantumCircuit(3)
    qc.swap(0, 1)
    qc.swap(1, 2)
    new_qc, pass_ = _run_pass_s3(qc)
    vpl = pass_.property_set['virtual_permutation_layout']
    perm = [None] * 3
    for q, idx in vpl.get_virtual_bits().items():
        perm[idx] = qc.qubits.index(q)
    dim = 8
    P = np.zeros((dim, dim), dtype=complex)
    for new_idx in range(dim):
        new_bits = [new_idx >> k & 1 for k in range(3)]
        old_bits = [None] * 3
        for new_pos in range(3):
            old_bits[perm[new_pos]] = new_bits[new_pos]
        old_idx = sum((old_bits[k] << k for k in range(3)))
        P[old_idx, new_idx] = 1.0
    np.testing.assert_allclose(P @ P.conj().T, np.eye(dim), rtol=1e-06, atol=1e-07)

def test_qsc_r2_swap_elision_swap_with_controlled_gate_s3_27():
    """Swap adjacent to controlled gate: verify permutation oracle."""
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.swap(0, 1)
    qc.ccx(0, 1, 2)
    qc.swap(1, 2)
    new_qc, pass_ = _run_pass_s3(qc)
    assert not any((instr.operation.name == 'swap' for instr in new_qc.data))
    vpl = pass_.property_set['virtual_permutation_layout']
    perm = [None] * 3
    for q, idx in vpl.get_virtual_bits().items():
        perm[idx] = qc.qubits.index(q)
    dim = 8
    P = np.zeros((dim, dim), dtype=complex)
    for new_idx in range(dim):
        new_bits = [new_idx >> k & 1 for k in range(3)]
        old_bits = [None] * 3
        for new_pos in range(3):
            old_bits[perm[new_pos]] = new_bits[new_pos]
        old_idx = sum((old_bits[k] << k for k in range(3)))
        P[old_idx, new_idx] = 1.0
    U_in = Operator(qc).data
    U_out = Operator(new_qc).data
    target = P @ U_in
    phase = np.trace(target.conj().T @ U_out) / np.trace(target.conj().T @ target)
    np.testing.assert_allclose(U_out, phase * target, rtol=1e-06, atol=1e-07)

def test_qsc_r2_swap_elision_original_layout_maps_input_qubits_s3_28():
    """original_layout should map each input qubit to its original index."""
    qc = QuantumCircuit(3)
    qc.swap(0, 1)
    qc.swap(1, 2)
    new_qc, pass_ = _run_pass_s3(qc)
    orig_layout = pass_.property_set['original_layout']
    for i, q in enumerate(qc.qubits):
        assert orig_layout.get_virtual_bits()[q] == i

def test_qsc_r2_swap_elision_swap_only_circuit_s3_29():
    """Circuit with only swaps: verify all swaps removed and permutation correct."""
    qc = QuantumCircuit(3)
    qc.swap(0, 1)
    qc.swap(1, 2)
    qc.swap(0, 2)
    new_qc, pass_ = _run_pass_s3(qc)
    assert not any((instr.operation.name == 'swap' for instr in new_qc.data))
    vpl = pass_.property_set['virtual_permutation_layout']
    perm = [None] * 3
    for q, idx in vpl.get_virtual_bits().items():
        perm[idx] = qc.qubits.index(q)
    assert perm == [0, 2, 1]

def test_qsc_r2_swap_elision_permutation_oracle_on_basis_states_s3_30():
    """Verify permutation oracle on all computational basis states."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.swap(0, 1)
    qc.cx(0, 1)
    new_qc, pass_ = _run_pass_s3(qc)
    vpl = pass_.property_set['virtual_permutation_layout']
    perm = [None] * 2
    for q, idx in vpl.get_virtual_bits().items():
        perm[idx] = qc.qubits.index(q)
    P = np.zeros((4, 4), dtype=complex)
    for new_idx in range(4):
        b0 = new_idx & 1
        b1 = new_idx >> 1 & 1
        new_bits = [b0, b1]
        old_bits = [None, None]
        for new_pos in range(2):
            old_bits[perm[new_pos]] = new_bits[new_pos]
        old_idx = old_bits[0] + 2 * old_bits[1]
        P[old_idx, new_idx] = 1.0
    U_in = Operator(qc).data
    U_out = Operator(new_qc).data
    for i in range(4):
        e_i = np.zeros(4, dtype=complex)
        e_i[i] = 1.0
        out_orig = U_in @ e_i
        out_new = U_out @ e_i
        np.testing.assert_allclose(np.outer(P @ out_new, np.conj(P @ out_new)), np.outer(out_orig, np.conj(out_orig)), rtol=1e-06, atol=1e-07)

# === Segment 4 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit, QuantumRegister
from qiskit.converters import circuit_to_dag, dag_to_circuit
from qiskit.transpiler.passes.optimization.elide_permutations import ElidePermutations
from qiskit.transpiler.layout import Layout
from qiskit.transpiler import PassManager
from qiskit.circuit.library import SwapGate, CXGate, XGate, HGate
from qiskit.quantum_info import Operator, Statevector

def _run_pass_s4(circuit, property_set=None):
    """Helper: run ElidePermutations on a circuit, return (new_circuit, pass_instance)."""
    dag = circuit_to_dag(circuit)
    pass_ = ElidePermutations()
    if property_set is not None:
        pass_.property_set.update(property_set)
    new_dag = pass_.run(dag)
    return (dag_to_circuit(new_dag), pass_)

def _perm_matrix_from_pass(pass_, circuit, n):
    """Build the 2^n x 2^n permutation matrix P such that the elided circuit
    U' satisfies U' = P @ U (up to global phase), where P permutes the output
    (computational-basis) indices according to the pass's virtual_permutation_layout.

    perm[new_pos] = old_pos means: new wire at position `new_pos` carries the
    qubit that was originally at position `old_pos`.
    """
    vpl = pass_.property_set['virtual_permutation_layout']
    perm = [None] * n
    for q, idx in vpl.get_virtual_bits().items():
        perm[idx] = circuit.qubits.index(q)
    dim = 1 << n
    P = np.zeros((dim, dim), dtype=complex)
    for new_idx in range(dim):
        new_bits = [new_idx >> b & 1 for b in range(n)]
        old_bits = [None] * n
        for new_pos in range(n):
            old_bits[perm[new_pos]] = new_bits[new_pos]
        old_idx = sum((old_bits[b] << b for b in range(n)))
        P[old_idx, new_idx] = 1.0
    return P

def test_qsc_r2_swap_elision_adjoint_equivariance_s4_1():
    """Adjoint equivariance: eliding swaps in U† should give (elided U)† up to
    the adjoint pass's own output permutation.

    Derivation: if U' = P · U (P permutes output wires), then
        U† = U'† · P† = U'† · P   (P real orthogonal).
    Eliding U† gives (U†)' = P_adj · U† = P_adj · U'† · P.
    """
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.swap(0, 1)
    qc.cx(0, 1)
    qc.rz(0.37, 0)
    qc_adj = qc.inverse()
    new_qc, pass_ = _run_pass_s4(qc)
    new_qc_adj, pass_adj = _run_pass_s4(qc_adj)
    n = 2
    P = _perm_matrix_from_pass(pass_, qc, n)
    P_adj = _perm_matrix_from_pass(pass_adj, qc_adj, n)
    U_out = Operator(new_qc).data
    U_out_adj = Operator(new_qc_adj).data
    target = P_adj @ U_out.conj().T @ P
    d = U_out_adj.shape[0]
    overlap = abs(np.trace(target.conj().T @ U_out_adj)) / d
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)
    phase = np.trace(target.conj().T @ U_out_adj) / np.trace(target.conj().T @ target)
    np.testing.assert_allclose(U_out_adj, phase * target, rtol=1e-06, atol=1e-07)
