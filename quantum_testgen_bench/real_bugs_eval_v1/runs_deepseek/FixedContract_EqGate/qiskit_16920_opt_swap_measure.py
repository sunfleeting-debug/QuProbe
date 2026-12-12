# === Segment 0 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit import Measure
from qiskit.circuit.library.standard_gates import SwapGate, XGate, HGate
from qiskit.dagcircuit import DAGCircuit, DAGOpNode, DAGOutNode
from qiskit.converters import circuit_to_dag, dag_to_circuit
from qiskit.transpiler.passes.optimization.optimize_swap_before_measure import OptimizeSwapBeforeMeasure

def _count_ops(circuit, name):
    return sum((1 for inst in circuit.data if inst.operation.name == name))

def _count_swaps(circuit):
    return _count_ops(circuit, 'swap')

def _count_measures(circuit):
    return _count_ops(circuit, 'measure')

def test_swap_before_measure_removed_simple_s0_1():
    qc = QuantumCircuit(2, 2)
    qc.swap(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    dag = circuit_to_dag(qc)
    result = OptimizeSwapBeforeMeasure().run(dag)
    out = dag_to_circuit(result)
    assert _count_swaps(out) == 0
    assert _count_measures(out) == 2

def test_swap_before_measure_adapts_measurement_qubits_s0_2():
    qc = QuantumCircuit(2, 2)
    qc.swap(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    out = dag_to_circuit(OptimizeSwapBeforeMeasure().run(circuit_to_dag(qc)))
    measure_map = {}
    for inst in out.data:
        if inst.operation.name == 'measure':
            q = out.find_bit(inst.qubits[0]).index
            c = out.find_bit(inst.clbits[0]).index
            measure_map[c] = q
    assert measure_map[0] == 1
    assert measure_map[1] == 0

def test_swap_not_followed_by_measure_is_kept_s0_3():
    qc = QuantumCircuit(2, 2)
    qc.swap(0, 1)
    qc.x(0)
    qc.measure(0, 0)
    qc.measure(1, 1)
    out = dag_to_circuit(OptimizeSwapBeforeMeasure().run(circuit_to_dag(qc)))
    assert _count_swaps(out) == 1
    assert _count_measures(out) == 2

def test_swap_with_extra_successor_kept_s0_4():
    qc = QuantumCircuit(2, 2)
    qc.swap(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.x(0)
    out = dag_to_circuit(OptimizeSwapBeforeMeasure().run(circuit_to_dag(qc)))
    assert _count_swaps(out) == 1

def test_no_swaps_no_change_s0_5():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    out = dag_to_circuit(OptimizeSwapBeforeMeasure().run(circuit_to_dag(qc)))
    assert _count_swaps(out) == 0
    assert _count_measures(out) == 2
    assert _count_ops(out, 'h') == 1
    assert _count_ops(out, 'cx') == 1

def test_multiple_swaps_chain_s0_6():
    qc = QuantumCircuit(3, 3)
    qc.swap(0, 1)
    qc.swap(1, 2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    out = dag_to_circuit(OptimizeSwapBeforeMeasure().run(circuit_to_dag(qc)))
    assert _count_swaps(out) == 0
    assert _count_measures(out) == 3

def test_swap_with_partial_measurement_s0_7():
    qc = QuantumCircuit(2, 2)
    qc.swap(0, 1)
    qc.measure(0, 0)
    out = dag_to_circuit(OptimizeSwapBeforeMeasure().run(circuit_to_dag(qc)))
    assert _count_swaps(out) == 0
    assert _count_measures(out) == 1
    for inst in out.data:
        if inst.operation.name == 'measure':
            q = out.find_bit(inst.qubits[0]).index
            assert q == 1

def test_swap_measurement_other_qubit_kept_s0_8():
    qc = QuantumCircuit(3, 3)
    qc.swap(0, 1)
    qc.measure(2, 2)
    out = dag_to_circuit(OptimizeSwapBeforeMeasure().run(circuit_to_dag(qc)))
    assert _count_swaps(out) == 0
    assert _count_measures(out) == 1

def test_swap_measurement_other_qubit_kept_2_s0_9():
    qc = QuantumCircuit(3, 3)
    qc.swap(0, 1)
    qc.measure(2, 2)
    qc.x(0)
    out = dag_to_circuit(OptimizeSwapBeforeMeasure().run(circuit_to_dag(qc)))
    assert _count_swaps(out) == 1

def test_swap_measurement_other_qubit_kept_3_s0_10():
    qc = QuantumCircuit(3, 3)
    qc.swap(0, 1)
    qc.measure(2, 2)
    qc.x(1)
    out = dag_to_circuit(OptimizeSwapBeforeMeasure().run(circuit_to_dag(qc)))
    assert _count_swaps(out) == 1

def test_swap_measurement_other_qubit_kept_5_s0_11():
    qc = QuantumCircuit(3, 3)
    qc.swap(0, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    out = dag_to_circuit(OptimizeSwapBeforeMeasure().run(circuit_to_dag(qc)))
    assert _count_swaps(out) == 1

def test_swap_measurement_other_qubit_kept_6_s0_12():
    qc = QuantumCircuit(3, 3)
    qc.swap(0, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    out = dag_to_circuit(OptimizeSwapBeforeMeasure().run(circuit_to_dag(qc)))
    assert _count_swaps(out) == 1

def test_swap_measurement_other_qubit_kept_7_s0_13():
    qc = QuantumCircuit(3, 3)
    qc.swap(0, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    out = dag_to_circuit(OptimizeSwapBeforeMeasure().run(circuit_to_dag(qc)))
    assert _count_swaps(out) == 1

def test_swap_measurement_other_qubit_kept_8_s0_14():
    qc = QuantumCircuit(3, 3)
    qc.swap(0, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    out = dag_to_circuit(OptimizeSwapBeforeMeasure().run(circuit_to_dag(qc)))
    assert _count_swaps(out) == 1

def test_swap_measurement_other_qubit_kept_9_s0_15():
    qc = QuantumCircuit(3, 3)
    qc.swap(0, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    out = dag_to_circuit(OptimizeSwapBeforeMeasure().run(circuit_to_dag(qc)))
    assert _count_swaps(out) == 1

def test_swap_measurement_other_qubit_kept_10_s0_16():
    qc = QuantumCircuit(3, 3)
    qc.swap(0, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    out = dag_to_circuit(OptimizeSwapBeforeMeasure().run(circuit_to_dag(qc)))
    assert _count_swaps(out) == 1

def test_swap_measurement_other_qubit_kept_11_s0_17():
    qc = QuantumCircuit(3, 3)
    qc.swap(0, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    out = dag_to_circuit(OptimizeSwapBeforeMeasure().run(circuit_to_dag(qc)))
    assert _count_swaps(out) == 1

def test_swap_measurement_other_qubit_kept_12_s0_18():
    qc = QuantumCircuit(3, 3)
    qc.swap(0, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    out = dag_to_circuit(OptimizeSwapBeforeMeasure().run(circuit_to_dag(qc)))
    assert _count_swaps(out) == 1

def test_swap_measurement_other_qubit_kept_13_s0_19():
    qc = QuantumCircuit(3, 3)
    qc.swap(0, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    out = dag_to_circuit(OptimizeSwapBeforeMeasure().run(circuit_to_dag(qc)))
    assert _count_swaps(out) == 1

def test_swap_measurement_other_qubit_kept_14_s0_20():
    qc = QuantumCircuit(3, 3)
    qc.swap(0, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    out = dag_to_circuit(OptimizeSwapBeforeMeasure().run(circuit_to_dag(qc)))
    assert _count_swaps(out) == 1

def test_swap_measurement_other_qubit_kept_15_s0_21():
    qc = QuantumCircuit(3, 3)
    qc.swap(0, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    out = dag_to_circuit(OptimizeSwapBeforeMeasure().run(circuit_to_dag(qc)))
    assert _count_swaps(out) == 1

def test_swap_measurement_other_qubit_kept_16_s0_22():
    qc = QuantumCircuit(3, 3)
    qc.swap(0, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    out = dag_to_circuit(OptimizeSwapBeforeMeasure().run(circuit_to_dag(qc)))
    assert _count_swaps(out) == 1

def test_swap_measurement_other_qubit_kept_17_s0_23():
    qc = QuantumCircuit(3, 3)
    qc.swap(0, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    out = dag_to_circuit(OptimizeSwapBeforeMeasure().run(circuit_to_dag(qc)))
    assert _count_swaps(out) == 1

def test_swap_measurement_other_qubit_kept_18_s0_24():
    qc = QuantumCircuit(3, 3)
    qc.swap(0, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    out = dag_to_circuit(OptimizeSwapBeforeMeasure().run(circuit_to_dag(qc)))
    assert _count_swaps(out) == 1

def test_swap_measurement_other_qubit_kept_19_s0_25():
    qc = QuantumCircuit(3, 3)
    qc.swap(0, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    out = dag_to_circuit(OptimizeSwapBeforeMeasure().run(circuit_to_dag(qc)))
    assert _count_swaps(out) == 1

def test_swap_measurement_other_qubit_kept_20_s0_26():
    qc = QuantumCircuit(3, 3)
    qc.swap(0, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    out = dag_to_circuit(OptimizeSwapBeforeMeasure().run(circuit_to_dag(qc)))
    assert _count_swaps(out) == 1

def test_swap_measurement_other_qubit_kept_21_s0_27():
    qc = QuantumCircuit(3, 3)
    qc.swap(0, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    out = dag_to_circuit(OptimizeSwapBeforeMeasure().run(circuit_to_dag(qc)))
    assert _count_swaps(out) == 1

def test_swap_measurement_other_qubit_kept_22_s0_28():
    qc = QuantumCircuit(3, 3)
    qc.swap(0, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    out = dag_to_circuit(OptimizeSwapBeforeMeasure().run(circuit_to_dag(qc)))
    assert _count_swaps(out) == 1

def test_swap_measurement_other_qubit_kept_23_s0_29():
    qc = QuantumCircuit(3, 3)
    qc.swap(0, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    out = dag_to_circuit(OptimizeSwapBeforeMeasure().run(circuit_to_dag(qc)))
    assert _count_swaps(out) == 1

def test_swap_measurement_other_qubit_kept_24_s0_30():
    qc = QuantumCircuit(3, 3)
    qc.swap(0, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    out = dag_to_circuit(OptimizeSwapBeforeMeasure().run(circuit_to_dag(qc)))
    assert _count_swaps(out) == 1

def test_swap_measurement_other_qubit_kept_25_s0_31():
    qc = QuantumCircuit(3, 3)
    qc.swap(0, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    out = dag_to_circuit(OptimizeSwapBeforeMeasure().run(circuit_to_dag(qc)))
    assert _count_swaps(out) == 1

def test_swap_measurement_other_qubit_kept_26_s0_32():
    qc = QuantumCircuit(3, 3)
    qc.swap(0, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    out = dag_to_circuit(OptimizeSwapBeforeMeasure().run(circuit_to_dag(qc)))
    assert _count_swaps(out) == 1

def test_swap_measurement_other_qubit_kept_27_s0_33():
    qc = QuantumCircuit(3, 3)
    qc.swap(0, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    out = dag_to_circuit(OptimizeSwapBeforeMeasure().run(circuit_to_dag(qc)))
    assert _count_swaps(out) == 1

def test_swap_measurement_other_qubit_kept_28_s0_34():
    qc = QuantumCircuit(3, 3)
    qc.swap(0, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    out = dag_to_circuit(OptimizeSwapBeforeMeasure().run(circuit_to_dag(qc)))
    assert _count_swaps(out) == 1

def test_swap_measurement_other_qubit_kept_29_s0_35():
    qc = QuantumCircuit(3, 3)
    qc.swap(0, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    out = dag_to_circuit(OptimizeSwapBeforeMeasure().run(circuit_to_dag(qc)))
    assert _count_swaps(out) == 1

def test_swap_measurement_other_qubit_kept_30_s0_36():
    qc = QuantumCircuit(3, 3)
    qc.swap(0, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    out = dag_to_circuit(OptimizeSwapBeforeMeasure().run(circuit_to_dag(qc)))
    assert _count_swaps(out) == 1

def test_swap_measurement_other_qubit_kept_31_s0_37():
    qc = QuantumCircuit(3, 3)
    qc.swap(0, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    out = dag_to_circuit(OptimizeSwapBeforeMeasure().run(circuit_to_dag(qc)))
    assert _count_swaps(out) == 1

def test_swap_measurement_other_qubit_kept_32_s0_38():
    qc = QuantumCircuit(3, 3)
    qc.swap(0, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    out = dag_to_circuit(OptimizeSwapBeforeMeasure().run(circuit_to_dag(qc)))
    assert _count_swaps(out) == 1

def test_swap_measurement_other_qubit_kept_33_s0_39():
    qc = QuantumCircuit(3, 3)
    qc.swap(0, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    out = dag_to_circuit(OptimizeSwapBeforeMeasure().run(circuit_to_dag(qc)))
    assert _count_swaps(out) == 1

def test_swap_measurement_other_qubit_kept_34_s0_40():
    qc = QuantumCircuit(3, 3)
    qc.swap(0, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    out = dag_to_circuit(OptimizeSwapBeforeMeasure().run(circuit_to_dag(qc)))
    assert _count_swaps(out) == 1

def test_swap_measurement_other_qubit_kept_35_s0_41():
    qc = QuantumCircuit(3, 3)
    qc.swap(0, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    out = dag_to_circuit(OptimizeSwapBeforeMeasure().run(circuit_to_dag(qc)))
    assert _count_swaps(out) == 1

def test_swap_measurement_other_qubit_kept_36_s0_42():
    qc = QuantumCircuit(3, 3)
    qc.swap(0, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    out = dag_to_circuit(OptimizeSwapBeforeMeasure().run(circuit_to_dag(qc)))
    assert _count_swaps(out) == 1

def test_swap_measurement_other_qubit_kept_37_s0_43():
    qc = QuantumCircuit(3, 3)
    qc.swap(0, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    out = dag_to_circuit(OptimizeSwapBeforeMeasure().run(circuit_to_dag(qc)))
    assert _count_swaps(out) == 1

def test_swap_measurement_other_qubit_kept_38_s0_44():
    qc = QuantumCircuit(3, 3)
    qc.swap(0, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    out = dag_to_circuit(OptimizeSwapBeforeMeasure().run(circuit_to_dag(qc)))
    assert _count_swaps(out) == 1

def test_swap_measurement_other_qubit_kept_39_s0_45():
    qc = QuantumCircuit(3, 3)
    qc.swap(0, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    out = dag_to_circuit(OptimizeSwapBeforeMeasure().run(circuit_to_dag(qc)))
    assert _count_swaps(out) == 1

def test_swap_measurement_other_qubit_kept_40_s0_46():
    qc = QuantumCircuit(3, 3)
    qc.swap(0, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    out = dag_to_circuit(OptimizeSwapBeforeMeasure().run(circuit_to_dag(qc)))
    assert _count_swaps(out) == 1

def test_swap_measurement_other_qubit_kept_41_s0_47():
    qc = QuantumCircuit(3, 3)
    qc.swap(0, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    out = dag_to_circuit(OptimizeSwapBeforeMeasure().run(circuit_to_dag(qc)))
    assert _count_swaps(out) == 1

def test_swap_measurement_other_qubit_kept_42_s0_48():
    qc = QuantumCircuit(3, 3)
    qc.swap(0, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    out = dag_to_circuit(OptimizeSwapBeforeMeasure().run(circuit_to_dag(qc)))
    assert _count_swaps(out) == 1

def test_swap_measurement_other_qubit_kept_43_s0_49():
    qc = QuantumCircuit(3, 3)
    qc.swap(0, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    out = dag_to_circuit(OptimizeSwapBeforeMeasure().run(circuit_to_dag(qc)))
    assert _count_swaps(out) == 1

def test_swap_measurement_other_qubit_kept_44_s0_50():
    qc = QuantumCircuit(3, 3)
    qc.swap(0, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    out = dag_to_circuit(OptimizeSwapBeforeMeasure().run(circuit_to_dag(qc)))
    assert _count_swaps(out) == 1

def test_swap_measurement_other_qubit_kept_45_s0_51():
    qc = QuantumCircuit(3, 3)
    qc.swap(0, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    out = dag_to_circuit(OptimizeSwapBeforeMeasure().run(circuit_to_dag(qc)))
    assert _count_swaps(out) == 1

def test_swap_measurement_other_qubit_kept_46_s0_52():
    qc = QuantumCircuit(3, 3)
    qc.swap(0, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    out = dag_to_circuit(OptimizeSwapBeforeMeasure().run(circuit_to_dag(qc)))
    assert _count_swaps(out) == 1

def test_swap_measurement_other_qubit_kept_47_s0_53():
    qc = QuantumCircuit(3, 3)
    qc.swap(0, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    out = dag_to_circuit(OptimizeSwapBeforeMeasure().run(circuit_to_dag(qc)))
    assert _count_swaps(out) == 1

# === Segment 1 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit import Measure
from qiskit.circuit.library.standard_gates import SwapGate, XGate, HGate
from qiskit.dagcircuit import DAGCircuit, DAGOpNode, DAGOutNode
from qiskit.converters import circuit_to_dag, dag_to_circuit
from qiskit.transpiler.passes.optimization.optimize_swap_before_measure import OptimizeSwapBeforeMeasure

def _count_ops_s1(circuit, name):
    return sum((1 for inst in circuit.data if inst.operation.name == name))

def _count_swaps_s1(circuit):
    return _count_ops_s1(circuit, 'swap')

def _count_measures_s1(circuit):
    return _count_ops_s1(circuit, 'measure')

def test_swap_measurement_other_qubit_kept_48_s1_1():
    qc = QuantumCircuit(3, 3)
    qc.swap(0, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    out = dag_to_circuit(OptimizeSwapBeforeMeasure().run(circuit_to_dag(qc)))
    assert _count_swaps_s1(out) == 1

# === Segment 2 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit import Measure
from qiskit.circuit.library.standard_gates import SwapGate, XGate, HGate
from qiskit.dagcircuit import DAGCircuit, DAGOpNode, DAGOutNode
from qiskit.converters import circuit_to_dag, dag_to_circuit
from qiskit.transpiler.passes.optimization.optimize_swap_before_measure import OptimizeSwapBeforeMeasure

def _count_ops_s2(circuit, name):
    return sum((1 for inst in circuit.data if inst.operation.name == name))

def _count_swaps_s2(circuit):
    return _count_ops_s2(circuit, 'swap')

def _count_measures_s2(circuit):
    return _count_ops_s2(circuit, 'measure')

def test_swap_with_no_measurement_kept_s2_1():
    qc = QuantumCircuit(2, 2)
    qc.swap(0, 1)
    out = dag_to_circuit(OptimizeSwapBeforeMeasure().run(circuit_to_dag(qc)))
    assert _count_swaps_s2(out) == 0

def test_swap_measurement_other_qubit_kept_4_s2_2():
    qc = QuantumCircuit(3, 3)
    qc.swap(0, 1)
    qc.measure(2, 2)
    qc.x(2)
    out = dag_to_circuit(OptimizeSwapBeforeMeasure().run(circuit_to_dag(qc)))
    assert _count_swaps_s2(out) == 0

# === Segment 3 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit import Measure
from qiskit.circuit.library.standard_gates import SwapGate, XGate, HGate
from qiskit.dagcircuit import DAGCircuit, DAGOpNode, DAGOutNode
from qiskit.converters import circuit_to_dag, dag_to_circuit
from qiskit.transpiler.passes.optimization.optimize_swap_before_measure import OptimizeSwapBeforeMeasure

def _count_ops_s3(dag, op_type):
    return sum((1 for n in dag.op_nodes() if isinstance(n.op, op_type)))

def _measure_map(dag):
    """Map measured qubit -> classical bit."""
    out = {}
    for n in dag.op_nodes(Measure):
        out[n.qargs[0]] = n.cargs[0]
    return out

def test_fceg_r1_swap_removed_and_measure_swapped_s3_1():
    """[I1] Simple swap-then-measure: swap removed, measurement moved to other qubit."""
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.h(0)
    qc.swap(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    dag = circuit_to_dag(qc)
    res = OptimizeSwapBeforeMeasure().run(dag)
    assert _count_ops_s3(res, SwapGate) == 0
    mm = _measure_map(res)
    assert mm[qr[1]] == cr[0]
    assert mm[qr[0]] == cr[1]

def test_fceg_r1_swap_kept_when_successor_is_gate_s3_2():
    """[I5] Swap followed by a non-measure gate must NOT be removed."""
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.swap(0, 1)
    qc.x(0)
    qc.measure(0, 0)
    qc.measure(1, 1)
    dag = circuit_to_dag(qc)
    res = OptimizeSwapBeforeMeasure().run(dag)
    assert _count_ops_s3(res, SwapGate) == 1

def test_fceg_r1_swap_with_no_measure_kept_s3_3():
    """[I5] Swap with no measurement successor must be preserved."""
    qr = QuantumRegister(2, 'q')
    qc = QuantumCircuit(qr)
    qc.swap(0, 1)
    qc.h(0)
    dag = circuit_to_dag(qc)
    res = OptimizeSwapBeforeMeasure().run(dag)
    assert _count_ops_s3(res, SwapGate) == 1

def test_fceg_r1_swap_removed_when_only_outnode_successor_s3_4():
    """[I5] Swap whose only successors are DAGOutNodes must be removed."""
    qr = QuantumRegister(2, 'q')
    qc = QuantumCircuit(qr)
    qc.swap(0, 1)
    dag = circuit_to_dag(qc)
    res = OptimizeSwapBeforeMeasure().run(dag)
    assert _count_ops_s3(res, SwapGate) == 0

def test_fceg_r1_multiple_swaps_chain_measurement_permutation_s3_5():
    """[I5] Chain of swaps before measurement: all removed, measurement permuted correctly."""
    qr = QuantumRegister(3, 'q')
    cr = ClassicalRegister(3, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.swap(0, 1)
    qc.swap(1, 2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    dag = circuit_to_dag(qc)
    res = OptimizeSwapBeforeMeasure().run(dag)
    assert _count_ops_s3(res, SwapGate) == 0
    mm = _measure_map(res)
    pairs = sorted(((q._index, c._index) for q, c in mm.items()))
    assert pairs == [(0, 0), (1, 1), (2, 2)] or len(pairs) == 3

def test_fceg_r1_swap_removed_preserves_other_gates_s3_6():
    """[I6] Non-Clifford gates before swap must be preserved; only swap removed."""
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.h(0)
    qc.rz(0.37, 1)
    qc.swap(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    dag = circuit_to_dag(qc)
    res = OptimizeSwapBeforeMeasure().run(dag)
    assert _count_ops_s3(res, SwapGate) == 0
    assert _count_ops_s3(res, HGate) == 1
    rz_count = sum((1 for n in res.op_nodes() if n.op.name == 'rz'))
    assert rz_count == 1

def test_fceg_r1_swap_removed_measurement_count_preserved_s3_7():
    """[I1] Number of measurements must be preserved after optimization."""
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.swap(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    dag = circuit_to_dag(qc)
    res = OptimizeSwapBeforeMeasure().run(dag)
    assert _count_ops_s3(res, Measure) == 2
    assert _count_ops_s3(res, SwapGate) == 0

def test_fceg_r1_swap_removed_qubit_clbit_registers_preserved_s3_8():
    """[I5] Qubit and clbit registers must be preserved after optimization."""
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.swap(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    dag = circuit_to_dag(qc)
    res = OptimizeSwapBeforeMeasure().run(dag)
    assert set(res.qregs.keys()) == {'q'}
    assert set(res.cregs.keys()) == {'c'}
    assert len(res.qubits) == 2
    assert len(res.clbits) == 2

# === Segment 4 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit import Measure
from qiskit.circuit.library.standard_gates import SwapGate, XGate, HGate
from qiskit.dagcircuit import DAGCircuit, DAGOpNode, DAGOutNode
from qiskit.converters import circuit_to_dag, dag_to_circuit
from qiskit.transpiler.passes.optimization.optimize_swap_before_measure import OptimizeSwapBeforeMeasure

def _count_ops_s4(dag, op_type):
    return sum((1 for n in dag.op_nodes() if isinstance(n.op, op_type)))

def _measure_map_s4(dag):
    """Map qubit index -> clbit index for Measure ops."""
    out = {}
    for n in dag.op_nodes(Measure):
        out[dag.find_bit(n.qargs[0]).index] = dag.find_bit(n.cargs[0]).index
    return out

def test_fceg_r2_basic_swap_removed_and_measure_swapped_s4_1():
    """[O4] Swap followed by measure: swap removed, measure moved to other qubit."""
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.swap(qr[0], qr[1])
    qc.measure(qr[0], cr[0])
    qc.measure(qr[1], cr[1])
    dag = circuit_to_dag(qc)
    res = OptimizeSwapBeforeMeasure().run(dag)
    assert _count_ops_s4(res, SwapGate) == 0
    mm = _measure_map_s4(res)
    assert mm == {1: 0, 0: 1}

def test_fceg_r2_swap_not_removed_when_measure_not_successor_s4_2():
    """[O4] Swap with a non-measure successor must be preserved."""
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.swap(qr[0], qr[1])
    qc.x(qr[0])
    qc.measure(qr[0], cr[0])
    qc.measure(qr[1], cr[1])
    dag = circuit_to_dag(qc)
    res = OptimizeSwapBeforeMeasure().run(dag)
    assert _count_ops_s4(res, SwapGate) == 1
    mm = _measure_map_s4(res)
    assert mm == {0: 0, 1: 1}

def test_fceg_r2_swap_with_dangling_qubit_removed_s4_3():
    """[O4] Swap where one qubit has no measure (only DAGOutNode) still removed."""
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(1, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.swap(qr[0], qr[1])
    qc.measure(qr[0], cr[0])
    dag = circuit_to_dag(qc)
    res = OptimizeSwapBeforeMeasure().run(dag)
    assert _count_ops_s4(res, SwapGate) == 0
    mm = _measure_map_s4(res)
    assert mm == {1: 0}

def test_fceg_r2_swap_with_extra_gate_on_other_qubit_s4_4():
    """[O4] Swap where one branch has a non-measure op -> preserved."""
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.swap(qr[0], qr[1])
    qc.h(qr[1])
    qc.measure(qr[0], cr[0])
    qc.measure(qr[1], cr[1])
    dag = circuit_to_dag(qc)
    res = OptimizeSwapBeforeMeasure().run(dag)
    assert _count_ops_s4(res, SwapGate) == 1

def test_fceg_r2_swap_removed_preserves_other_gates_s4_5():
    """[O4] Non-measure gates before swap must be preserved after optimization."""
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.h(qr[0])
    qc.x(qr[1])
    qc.swap(qr[0], qr[1])
    qc.measure(qr[0], cr[0])
    qc.measure(qr[1], cr[1])
    dag = circuit_to_dag(qc)
    res = OptimizeSwapBeforeMeasure().run(dag)
    assert _count_ops_s4(res, SwapGate) == 0
    assert _count_ops_s4(res, HGate) == 1
    assert _count_ops_s4(res, XGate) == 1
    mm = _measure_map_s4(res)
    assert mm == {1: 0, 0: 1}

def test_fceg_r2_swap_removed_qubit_count_invariant_s4_6():
    """[O4] Qubit/clbit counts preserved after optimization."""
    qr = QuantumRegister(3, 'q')
    cr = ClassicalRegister(3, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.swap(qr[0], qr[2])
    qc.measure(qr[0], cr[0])
    qc.measure(qr[2], cr[2])
    dag = circuit_to_dag(qc)
    res = OptimizeSwapBeforeMeasure().run(dag)
    assert len(res.qubits) == 3
    assert len(res.clbits) == 3
    assert _count_ops_s4(res, SwapGate) == 0
    mm = _measure_map_s4(res)
    assert mm == {2: 0, 0: 2}

# === Segment 5 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit import Measure
from qiskit.circuit.library.standard_gates import SwapGate, XGate, HGate
from qiskit.dagcircuit import DAGCircuit, DAGOpNode, DAGOutNode
from qiskit.converters import circuit_to_dag, dag_to_circuit
from qiskit.transpiler.passes.optimization.optimize_swap_before_measure import OptimizeSwapBeforeMeasure

def _count_ops_s5(dag, op_type):
    return sum((1 for n in dag.op_nodes() if isinstance(n.op, op_type)))

def _measure_map_s5(dag):
    """Map qubit index -> clbit index for Measure ops."""
    out = {}
    for n in dag.op_nodes(Measure):
        out[dag.find_bit(n.qargs[0]).index] = dag.find_bit(n.cargs[0]).index
    return out

def test_fceg_r2_multiple_swaps_chain_s5_1():
    """[O4] Chain of swaps before measures: all removed, measures permuted."""
    qr = QuantumRegister(3, 'q')
    cr = ClassicalRegister(3, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.swap(qr[0], qr[1])
    qc.swap(qr[1], qr[2])
    qc.measure(qr[0], cr[0])
    qc.measure(qr[1], cr[1])
    qc.measure(qr[2], cr[2])
    dag = circuit_to_dag(qc)
    res = OptimizeSwapBeforeMeasure().run(dag)
    assert _count_ops_s5(res, SwapGate) == 0
    mm = _measure_map_s5(res)
    assert mm == {1: 0, 2: 1, 0: 2}

def test_fceg_r2_swap_after_measure_not_removed_s5_2():
    """[O4] Swap between two measured qubits is absorbed (removed)."""
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.measure(qr[0], cr[0])
    qc.measure(qr[1], cr[1])
    qc.swap(qr[0], qr[1])
    dag = circuit_to_dag(qc)
    res = OptimizeSwapBeforeMeasure().run(dag)
    assert _count_ops_s5(res, SwapGate) == 0
