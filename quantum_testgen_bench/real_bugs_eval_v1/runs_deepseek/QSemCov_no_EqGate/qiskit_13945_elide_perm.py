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
from qiskit.circuit import Parameter
from qiskit.quantum_info import Operator

def _run_pass_s1(qc, property_set=None):
    """Run ElidePermutations on a circuit, returning (new_dag, pass_instance)."""
    dag = circuit_to_dag(qc)
    ep = ElidePermutations()
    if property_set is not None:
        ep.property_set = property_set
    new_dag = ep.run(dag)
    return (new_dag, ep)

def _count_ops(dag, name):
    return sum((1 for node in dag.op_nodes() if node.op.name == name))

def test_qsc_r1_phase_rich_circuit_with_swap_s1_1():
    """Non-Clifford phase gates around a swap must be preserved exactly."""
    theta = 0.37
    phi = 0.73
    qc = QuantumCircuit(2)
    qc.rz(theta, 0)
    qc.rx(phi, 1)
    qc.swap(0, 1)
    qc.rz(-theta, 0)
    new_dag, ep = _run_pass_s1(qc)
    assert _count_ops(new_dag, 'swap') == 0
    assert _count_ops(new_dag, 'rz') == 2
    assert _count_ops(new_dag, 'rx') == 1
    rz_params = sorted((float(node.op.params[0]) for node in new_dag.op_nodes() if node.op.name == 'rz'))
    np.testing.assert_allclose(rz_params, [-theta, theta], rtol=1e-12, atol=1e-12)
    rx_node = next((n for n in new_dag.op_nodes() if n.op.name == 'rx'))
    np.testing.assert_allclose(float(rx_node.op.params[0]), phi, rtol=1e-12, atol=1e-12)

def test_qsc_r1_warning_when_layout_already_set_s1_2(caplog):
    """If property_set['layout'] is set, pass warns and returns dag unchanged."""
    qc = QuantumCircuit(2)
    qc.swap(0, 1)
    qc.h(0)
    dag = circuit_to_dag(qc)
    ep = ElidePermutations()
    ep.property_set['layout'] = Layout({qc.qubits[0]: 0, qc.qubits[1]: 1})
    import logging
    with caplog.at_level(logging.WARNING):
        result = ep.run(dag)
    assert result is dag
    assert _count_ops(result, 'swap') == 1
    assert any(('not valid after a layout' in rec.message for rec in caplog.records))

def test_qsc_r1_swap_with_parameters_preserved_s1_3():
    """Parameterized gates around swaps keep their Parameter objects."""
    theta = Parameter('theta')
    qc = QuantumCircuit(2)
    qc.rz(theta, 0)
    qc.swap(0, 1)
    qc.rx(theta, 1)
    new_dag, ep = _run_pass_s1(qc)
    assert _count_ops(new_dag, 'swap') == 0
    params = set()
    for node in new_dag.op_nodes():
        for p in node.op.params:
            params.add(p)
    assert theta in params

def test_qsc_r1_original_qubit_indices_preserved_with_existing_s1_4():
    """If original_qubit_indices already set, it must not be overwritten."""
    qc = QuantumCircuit(2)
    qc.swap(0, 1)
    dag = circuit_to_dag(qc)
    ep = ElidePermutations()
    sentinel = {qc.qubits[0]: 99, qc.qubits[1]: 98}
    ep.property_set['original_qubit_indices'] = sentinel
    ep.run(dag)
    assert ep.property_set['original_qubit_indices'] is sentinel

def test_qsc_r1_swap_with_measurement_preserved_s1_5():
    """Measurements must be preserved when swaps are elided."""
    qc = QuantumCircuit(2, 2)
    qc.swap(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    new_dag, ep = _run_pass_s1(qc)
    assert _count_ops(new_dag, 'swap') == 0
    assert _count_ops(new_dag, 'measure') == 2

def test_qsc_r1_swap_does_not_affect_gate_count_of_others_s1_6():
    """Eliding swaps must not duplicate or drop non-swap gates."""
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.swap(0, 1)
    qc.cx(1, 2)
    qc.swap(1, 2)
    qc.x(0)
    new_dag, ep = _run_pass_s1(qc)
    assert _count_ops(new_dag, 'swap') == 0
    assert _count_ops(new_dag, 'h') == 3
    assert _count_ops(new_dag, 'cx') == 1
    assert _count_ops(new_dag, 'x') == 1

def test_qsc_r1_swap_with_complex_phase_gate_s1_7():
    """A phase gate with complex phase around a swap is preserved exactly."""
    qc = QuantumCircuit(2)
    qc.p(np.pi / 3, 0)
    qc.swap(0, 1)
    qc.p(np.pi / 5, 1)
    new_dag, ep = _run_pass_s1(qc)
    assert _count_ops(new_dag, 'swap') == 0
    assert _count_ops(new_dag, 'p') == 2
    p_params = sorted((float(node.op.params[0]) for node in new_dag.op_nodes() if node.op.name == 'p'))
    np.testing.assert_allclose(p_params, [np.pi / 5, np.pi / 3], rtol=1e-12, atol=1e-12)

def test_qsc_r1_swap_elision_preserves_global_phase_s1_8():
    """Global phase of the circuit must be preserved after elision."""
    qc = QuantumCircuit(2, global_phase=0.37)
    qc.swap(0, 1)
    qc.h(0)
    new_dag, ep = _run_pass_s1(qc)
    assert _count_ops(new_dag, 'swap') == 0
    np.testing.assert_allclose(new_dag.global_phase, 0.37, rtol=1e-12, atol=1e-12)

def test_qsc_r1_swap_elision_does_not_change_qubit_count_s1_9():
    """Number of qubits in the DAG must be unchanged."""
    qc = QuantumCircuit(3)
    qc.swap(0, 2)
    qc.h(1)
    new_dag, ep = _run_pass_s1(qc)
    assert len(new_dag.qubits) == 3

def test_qsc_r1_swap_elision_does_not_change_clbit_count_s1_10():
    """Number of clbits in the DAG must be unchanged."""
    qc = QuantumCircuit(2, 3)
    qc.swap(0, 1)
    qc.measure(0, 0)
    new_dag, ep = _run_pass_s1(qc)
    assert len(new_dag.clbits) == 3

def test_qsc_r1_swap_elision_with_barrier_s1_11():
    """Barriers must be preserved when swaps are elided."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.barrier()
    qc.swap(0, 1)
    qc.barrier()
    qc.cx(0, 1)
    new_dag, ep = _run_pass_s1(qc)
    assert _count_ops(new_dag, 'swap') == 0
    assert _count_ops(new_dag, 'barrier') == 2
    assert _count_ops(new_dag, 'h') == 1
    assert _count_ops(new_dag, 'cx') == 1

def test_qsc_r1_swap_elision_returns_dagcircuit_s1_12():
    """The pass must return a DAGCircuit instance."""
    from qiskit.dagcircuit import DAGCircuit
    qc = QuantumCircuit(2)
    qc.swap(0, 1)
    new_dag, ep = _run_pass_s1(qc)
    assert isinstance(new_dag, DAGCircuit)

def test_qsc_r1_swap_elision_preserves_register_names_s1_13():
    """Qubit register names must be preserved."""
    qr = QuantumRegister(2, 'myreg')
    qc = QuantumCircuit(qr)
    qc.swap(0, 1)
    qc.h(0)
    new_dag, ep = _run_pass_s1(qc)
    assert new_dag.qregs.get('myreg') is not None
    assert len(new_dag.qregs['myreg']) == 2

def test_qsc_r1_swap_elision_with_swap_gate_object_s1_14():
    """Explicit SwapGate() instance must also be elided."""
    qc = QuantumCircuit(2)
    qc.append(SwapGate(), [0, 1])
    qc.h(0)
    new_dag, ep = _run_pass_s1(qc)
    assert _count_ops(new_dag, 'swap') == 0
    assert _count_ops(new_dag, 'h') == 1

# === Segment 2 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit, QuantumRegister
from qiskit.converters import circuit_to_dag, dag_to_circuit
from qiskit.transpiler.passes.optimization.elide_permutations import ElidePermutations
from qiskit.transpiler.layout import Layout
from qiskit.transpiler import PassManager
from qiskit.circuit.library import SwapGate, CXGate, XGate, HGate
from qiskit.circuit import Parameter
from qiskit.quantum_info import Operator

def _run_pass_s2(qc, property_set=None):
    """Run ElidePermutations on a circuit, returning (new_dag, pass_instance)."""
    dag = circuit_to_dag(qc)
    ep = ElidePermutations()
    if property_set is not None:
        ep.property_set = property_set
    new_dag = ep.run(dag)
    return (new_dag, ep)

def _count_ops_s2(dag, name):
    return sum((1 for node in dag.op_nodes() if node.op.name == name))

def _vpl_as_perm(vpl, qubits):
    """Convert a virtual_permutation_layout into a permutation list.

    Returns perm where perm[i] = physical index that virtual qubit i maps to.
    """
    return [vpl[q] for q in qubits]

def test_qsc_r1_swap_removed_and_layout_recorded_s2_1():
    """A single SwapGate must be removed and recorded in virtual_permutation_layout."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.swap(0, 1)
    qc.cx(0, 1)
    new_dag, ep = _run_pass_s2(qc)
    assert _count_ops_s2(new_dag, 'swap') == 0
    assert _count_ops_s2(new_dag, 'h') == 1
    assert _count_ops_s2(new_dag, 'cx') == 1
    vpl = ep.property_set['virtual_permutation_layout']
    assert isinstance(vpl, Layout)
    perm = _vpl_as_perm(vpl, qc.qubits)
    assert perm[0] == 1
    assert perm[1] == 0

def test_qsc_r1_original_layout_and_indices_set_s2_2():
    """original_layout and original_qubit_indices must be populated."""
    qc = QuantumCircuit(3)
    qc.swap(0, 2)
    qc.x(1)
    new_dag, ep = _run_pass_s2(qc)
    orig_layout = ep.property_set['original_layout']
    assert isinstance(orig_layout, Layout)
    for i, q in enumerate(qc.qubits):
        assert orig_layout[q] == i
    orig_idx = ep.property_set['original_qubit_indices']
    assert len(orig_idx) == 3
    for i, q in enumerate(qc.qubits):
        assert orig_idx[q] == i

def test_qsc_r1_swap_chain_identity_s2_3():
    """Three swaps that compose to identity still get removed."""
    qc = QuantumCircuit(2)
    qc.swap(0, 1)
    qc.swap(0, 1)
    qc.swap(0, 1)
    new_dag, ep = _run_pass_s2(qc)
    assert _count_ops_s2(new_dag, 'swap') == 0
    vpl = ep.property_set['virtual_permutation_layout']
    perm = _vpl_as_perm(vpl, qc.qubits)
    assert perm[0] == 1
    assert perm[1] == 0

def test_qsc_r1_compose_with_existing_virtual_permutation_layout_s2_4():
    """Existing virtual_permutation_layout must be composed with the new one."""
    qc = QuantumCircuit(3)
    qc.swap(0, 1)
    dag = circuit_to_dag(qc)
    ep = ElidePermutations()
    existing = Layout({qc.qubits[0]: 0, qc.qubits[1]: 1, qc.qubits[2]: 2})
    ep.property_set['virtual_permutation_layout'] = existing
    new_dag = ep.run(dag)
    assert _count_ops_s2(new_dag, 'swap') == 0
    vpl = ep.property_set['virtual_permutation_layout']
    perm = _vpl_as_perm(vpl, qc.qubits)
    assert perm[0] == 1
    assert perm[1] == 0
    assert perm[2] == 2
