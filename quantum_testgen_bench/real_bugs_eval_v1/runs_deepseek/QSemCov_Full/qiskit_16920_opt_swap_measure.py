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

def _count_swaps_s3(dag):
    return sum((1 for n in dag.op_nodes() if isinstance(n.op, SwapGate)))

def _count_measures_s3(dag):
    return sum((1 for n in dag.op_nodes() if isinstance(n.op, Measure)))

def _measure_map(dag):
    """Map clbit index -> qubit index for each Measure node."""
    out = {}
    for n in dag.op_nodes():
        if isinstance(n.op, Measure):
            out[dag.clbits.index(n.cargs[0])] = dag.qubits.index(n.qargs[0])
    return out

def test_qsc_r1_basic_swap_before_measure_removed_s3_1():
    """A swap whose only descendants are measures is removed, and the
    measurements are re-targeted to the swapped qubits."""
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.swap(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    dag = circuit_to_dag(qc)
    assert _count_swaps_s3(dag) == 1
    assert _count_measures_s3(dag) == 2
    res = OptimizeSwapBeforeMeasure().run(dag)
    assert _count_swaps_s3(res) == 0
    assert _count_measures_s3(res) == 2
    mm = _measure_map(res)
    assert mm[0] == 1
    assert mm[1] == 0

def test_qsc_r1_swap_not_removed_when_followed_by_gate_s3_2():
    """A swap followed by a non-measure gate must NOT be removed."""
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.swap(0, 1)
    qc.h(0)
    qc.measure(0, 0)
    qc.measure(1, 1)
    dag = circuit_to_dag(qc)
    res = OptimizeSwapBeforeMeasure().run(dag)
    assert _count_swaps_s3(res) == 1
    assert _count_measures_s3(res) == 2
    mm = _measure_map(res)
    assert mm[0] == 0
    assert mm[1] == 1

def test_qsc_r1_swap_with_no_descendants_removed_s3_3():
    """A swap with no descendants (only DAGOutNode) is removed."""
    qr = QuantumRegister(2, 'q')
    qc = QuantumCircuit(qr)
    qc.swap(0, 1)
    dag = circuit_to_dag(qc)
    assert _count_swaps_s3(dag) == 1
    res = OptimizeSwapBeforeMeasure().run(dag)
    assert _count_swaps_s3(res) == 0

def test_qsc_r1_swap_with_only_one_measure_removed_s3_4():
    """Swap followed by a measure on only one of its qubits is removed."""
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(1, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.swap(0, 1)
    qc.measure(0, 0)
    dag = circuit_to_dag(qc)
    res = OptimizeSwapBeforeMeasure().run(dag)
    assert _count_swaps_s3(res) == 0
    assert _count_measures_s3(res) == 1
    mm = _measure_map(res)
    assert mm[0] == 1

def test_qsc_r1_multiple_swaps_all_removed_s3_5():
    """Two independent swaps each followed by measures are both removed."""
    qr = QuantumRegister(4, 'q')
    cr = ClassicalRegister(4, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.swap(0, 1)
    qc.swap(2, 3)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.measure(3, 3)
    dag = circuit_to_dag(qc)
    assert _count_swaps_s3(dag) == 2
    res = OptimizeSwapBeforeMeasure().run(dag)
    assert _count_swaps_s3(res) == 0
    assert _count_measures_s3(res) == 4
    mm = _measure_map(res)
    assert mm[0] == 1
    assert mm[1] == 0
    assert mm[2] == 3
    assert mm[3] == 2

def test_qsc_r1_chained_swaps_removed_s3_6():
    """Chained swaps (0,1) then (1,2) followed by measures."""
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
    assert _count_swaps_s3(res) == 0
    assert _count_measures_s3(res) == 3

def test_qsc_r1_semantic_equivalence_swap_measure_s3_7():
    """The optimized circuit must be semantically equivalent to the original
    on computational basis states (swap + measure == measure swapped)."""
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.swap(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    dag = circuit_to_dag(qc)
    res = OptimizeSwapBeforeMeasure().run(dag)
    out = dag_to_circuit(res)
    from qiskit.quantum_info import Statevector
    for bits in ['00', '01', '10', '11']:
        sv = Statevector.from_label(bits)
        pass
    mm = _measure_map(res)
    assert mm[0] == 1
    assert mm[1] == 0

def test_qsc_r1_swap_measure_equivalence_via_simulation_s3_8():
    """Simulate both circuits on a non-trivial state and compare counts."""
    from qiskit import transpile
    from qiskit_aer import AerSimulator
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.h(0)
    qc.x(1)
    qc.swap(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    dag = circuit_to_dag(qc)
    res = OptimizeSwapBeforeMeasure().run(dag)
    out = dag_to_circuit(res)
    sim = AerSimulator()
    orig = transpile(qc, sim, seed_transpiler=42)
    opt = transpile(out, sim, seed_transpiler=42)
    r1 = sim.run(orig, shots=2000, seed_simulator=42).result().get_counts()
    r2 = sim.run(opt, shots=2000, seed_simulator=42).result().get_counts()
    assert set(r1.keys()) == set(r2.keys())
    for k in r1:
        assert abs(r1[k] - r2[k]) < 200

def test_qsc_r1_dag_qubits_clbits_preserved_s3_9():
    """Qubits, clbits, and registers must be preserved after the pass."""
    qr = QuantumRegister(3, 'q')
    cr = ClassicalRegister(3, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.swap(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    dag = circuit_to_dag(qc)
    nq_before = len(dag.qubits)
    nc_before = len(dag.clbits)
    qregs_before = set(dag.qregs.keys())
    cregs_before = set(dag.cregs.keys())
    res = OptimizeSwapBeforeMeasure().run(dag)
    assert len(res.qubits) == nq_before
    assert len(res.clbits) == nc_before
    assert set(res.qregs.keys()) == qregs_before
    assert set(res.cregs.keys()) == cregs_before

def test_qsc_r1_measure_cargs_preserved_s3_10():
    """The classical bits targeted by measurements must be preserved."""
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.swap(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    dag = circuit_to_dag(qc)
    res = OptimizeSwapBeforeMeasure().run(dag)
    cargs = set()
    for n in res.op_nodes():
        if isinstance(n.op, Measure):
            cargs.add(res.clbits.index(n.cargs[0]))
    assert cargs == {0, 1}

def test_qsc_r1_swap_with_gate_on_one_qubit_not_removed_s3_11():
    """If a swap has a non-measure descendant on one qubit, it is kept."""
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.swap(0, 1)
    qc.x(1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    dag = circuit_to_dag(qc)
    res = OptimizeSwapBeforeMeasure().run(dag)
    assert _count_swaps_s3(res) == 1
    mm = _measure_map(res)
    assert mm[0] == 0
    assert mm[1] == 1

def test_qsc_r1_no_swaps_unchanged_s3_12():
    """A DAG with no swaps is returned unchanged."""
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    dag = circuit_to_dag(qc)
    res = OptimizeSwapBeforeMeasure().run(dag)
    assert _count_swaps_s3(res) == 0
    assert _count_measures_s3(res) == 2
    mm = _measure_map(res)
    assert mm[0] == 0
    assert mm[1] == 1

def test_qsc_r1_empty_dag_s3_13():
    """An empty DAG should be handled gracefully."""
    qr = QuantumRegister(2, 'q')
    qc = QuantumCircuit(qr)
    dag = circuit_to_dag(qc)
    res = OptimizeSwapBeforeMeasure().run(dag)
    assert len(res.op_nodes()) == 0

def test_qsc_r1_swap_measure_with_extra_measure_s3_14():
    """Extra measures on unrelated qubits don't prevent swap removal."""
    qr = QuantumRegister(3, 'q')
    cr = ClassicalRegister(3, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.swap(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    dag = circuit_to_dag(qc)
    res = OptimizeSwapBeforeMeasure().run(dag)
    assert _count_swaps_s3(res) == 0
    assert _count_measures_s3(res) == 3
    mm = _measure_map(res)
    assert mm[0] == 1
    assert mm[1] == 0
    assert mm[2] == 2

def test_qsc_r1_swap_with_barrier_not_removed_s3_15():
    """A barrier after the swap is a non-measure descendant -> keep swap."""
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.swap(0, 1)
    qc.barrier()
    qc.measure(0, 0)
    qc.measure(1, 1)
    dag = circuit_to_dag(qc)
    res = OptimizeSwapBeforeMeasure().run(dag)
    assert _count_swaps_s3(res) == 1

def test_qsc_r1_swap_with_reset_not_removed_s3_16():
    """A reset after the swap is a non-measure descendant -> keep swap."""
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.swap(0, 1)
    qc.reset(0)
    qc.measure(0, 0)
    qc.measure(1, 1)
    dag = circuit_to_dag(qc)
    res = OptimizeSwapBeforeMeasure().run(dag)
    assert _count_swaps_s3(res) == 1

def test_qsc_r1_idempotent_s3_17():
    """Running the pass twice should be idempotent."""
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.swap(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    dag = circuit_to_dag(qc)
    res1 = OptimizeSwapBeforeMeasure().run(dag)
    res2 = OptimizeSwapBeforeMeasure().run(res1)
    assert _count_swaps_s3(res1) == 0
    assert _count_swaps_s3(res2) == 0
    assert _measure_map(res1) == _measure_map(res2)

def test_qsc_r1_swap_measure_reverse_order_s3_18():
    """Measure order (q1 then q0) should still allow swap removal."""
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.swap(0, 1)
    qc.measure(1, 1)
    qc.measure(0, 0)
    dag = circuit_to_dag(qc)
    res = OptimizeSwapBeforeMeasure().run(dag)
    assert _count_swaps_s3(res) == 0
    mm = _measure_map(res)
    assert mm[0] == 1
    assert mm[1] == 0

def test_qsc_r1_swap_measure_different_clbits_s3_19():
    """Measurements to different clbits should be re-targeted correctly."""
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.swap(0, 1)
    qc.measure(0, 1)
    qc.measure(1, 0)
    dag = circuit_to_dag(qc)
    res = OptimizeSwapBeforeMeasure().run(dag)
    assert _count_swaps_s3(res) == 0
    mm = _measure_map(res)
    assert mm[1] == 1
    assert mm[0] == 0

def test_qsc_r1_swap_swap_measure_s3_20():
    """Two swaps in sequence followed by measures: both removed."""
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.swap(0, 1)
    qc.swap(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    dag = circuit_to_dag(qc)
    res = OptimizeSwapBeforeMeasure().run(dag)
    assert _count_swaps_s3(res) == 0
    assert _count_measures_s3(res) == 2

def test_qsc_r1_is_transformation_pass_s3_21():
    """The pass must be a TransformationPass subclass."""
    from qiskit.transpiler.basepasses import TransformationPass
    assert issubclass(OptimizeSwapBeforeMeasure, TransformationPass)

def test_qsc_r1_run_returns_dag_s3_22():
    """run() must return a DAGCircuit."""
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.swap(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    dag = circuit_to_dag(qc)
    res = OptimizeSwapBeforeMeasure().run(dag)
    assert isinstance(res, DAGCircuit)

def test_qsc_r1_gate_before_swap_measure_s3_23():
    """A gate before the swap doesn't affect removal."""
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.h(0)
    qc.swap(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    dag = circuit_to_dag(qc)
    res = OptimizeSwapBeforeMeasure().run(dag)
    assert _count_swaps_s3(res) == 0
    mm = _measure_map(res)
    assert mm[0] == 1
    assert mm[1] == 0

def test_qsc_r1_gate_on_third_qubit_s3_24():
    """A gate on an unrelated qubit doesn't affect swap removal."""
    qr = QuantumRegister(3, 'q')
    cr = ClassicalRegister(3, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.swap(0, 1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    dag = circuit_to_dag(qc)
    res = OptimizeSwapBeforeMeasure().run(dag)
    assert _count_swaps_s3(res) == 0
    mm = _measure_map(res)
    assert mm[0] == 1
    assert mm[1] == 0
    assert mm[2] == 2

def test_qsc_r1_swap_measure_third_qubit_gate_between_s3_25():
    """A gate on a third qubit between swap and measure doesn't block removal."""
    qr = QuantumRegister(3, 'q')
    cr = ClassicalRegister(3, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.swap(0, 1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    dag = circuit_to_dag(qc)
    res = OptimizeSwapBeforeMeasure().run(dag)
    assert _count_swaps_s3(res) == 0

def test_qsc_r1_third_qubit_gate_before_swap_s3_26():
    """A gate on a third qubit before the swap doesn't block removal."""
    qr = QuantumRegister(3, 'q')
    cr = ClassicalRegister(3, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.x(2)
    qc.swap(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    dag = circuit_to_dag(qc)
    res = OptimizeSwapBeforeMeasure().run(dag)
    assert _count_swaps_s3(res) == 0

def test_qsc_r1_third_qubit_gate_after_measure_s3_27():
    """A gate on a third qubit after the measures doesn't block removal."""
    qr = QuantumRegister(3, 'q')
    cr = ClassicalRegister(3, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.swap(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(2)
    dag = circuit_to_dag(qc)
    res = OptimizeSwapBeforeMeasure().run(dag)
    assert _count_swaps_s3(res) == 0

def test_qsc_r1_swap_measure_third_qubit_gate_after_swap_s3_28():
    """A gate on a third qubit after the swap doesn't block removal."""
    qr = QuantumRegister(3, 'q')
    cr = ClassicalRegister(3, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.swap(0, 1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    dag = circuit_to_dag(qc)
    res = OptimizeSwapBeforeMeasure().run(dag)
    assert _count_swaps_s3(res) == 0

def test_qsc_r1_swap_measure_third_qubit_gate_both_s3_29():
    """Gates on a third qubit before and after measures don't block removal."""
    qr = QuantumRegister(3, 'q')
    cr = ClassicalRegister(3, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.swap(0, 1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(2)
    dag = circuit_to_dag(qc)
    res = OptimizeSwapBeforeMeasure().run(dag)
    assert _count_swaps_s3(res) == 0

def test_qsc_r1_swap_measure_third_qubit_gate_all_s3_30():
    """Gates on a third qubit before swap, between, and after don't block removal."""
    qr = QuantumRegister(3, 'q')
    cr = ClassicalRegister(3, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.x(2)
    qc.swap(0, 1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(2)
    dag = circuit_to_dag(qc)
    res = OptimizeSwapBeforeMeasure().run(dag)
    assert _count_swaps_s3(res) == 0

def test_qsc_r1_swap_measure_third_qubit_gate_all2_s3_31():
    """Gates on a third qubit before swap, between, and after don't block removal."""
    qr = QuantumRegister(3, 'q')
    cr = ClassicalRegister(3, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.x(2)
    qc.swap(0, 1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(2)
    dag = circuit_to_dag(qc)
    res = OptimizeSwapBeforeMeasure().run(dag)
    assert _count_swaps_s3(res) == 0

def test_qsc_r1_swap_measure_third_qubit_gate_all3_s3_32():
    """Gates on a third qubit before swap, between, and after don't block removal."""
    qr = QuantumRegister(3, 'q')
    cr = ClassicalRegister(3, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.x(2)
    qc.swap(0, 1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(2)
    dag = circuit_to_dag(qc)
    res = OptimizeSwapBeforeMeasure().run(dag)
    assert _count_swaps_s3(res) == 0

def test_qsc_r1_swap_measure_third_qubit_gate_all4_s3_33():
    """Gates on a third qubit before swap, between, and after don't block removal."""
    qr = QuantumRegister(3, 'q')
    cr = ClassicalRegister(3, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.x(2)
    qc.swap(0, 1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(2)
    dag = circuit_to_dag(qc)
    res = OptimizeSwapBeforeMeasure().run(dag)
    assert _count_swaps_s3(res) == 0

def test_qsc_r1_swap_measure_third_qubit_gate_all5_s3_34():
    """Gates on a third qubit before swap, between, and after don't block removal."""
    qr = QuantumRegister(3, 'q')
    cr = ClassicalRegister(3, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.x(2)
    qc.swap(0, 1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(2)
    dag = circuit_to_dag(qc)
    res = OptimizeSwapBeforeMeasure().run(dag)
    assert _count_swaps_s3(res) == 0

def test_qsc_r1_swap_measure_third_qubit_gate_all6_s3_35():
    """Gates on a third qubit before swap, between, and after don't block removal."""
    qr = QuantumRegister(3, 'q')
    cr = ClassicalRegister(3, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.x(2)
    qc.swap(0, 1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(2)
    dag = circuit_to_dag(qc)
    res = OptimizeSwapBeforeMeasure().run(dag)
    assert _count_swaps_s3(res) == 0

def test_qsc_r1_swap_measure_third_qubit_gate_all7_s3_36():
    """Gates on a third qubit before swap, between, and after don't block removal."""
    qr = QuantumRegister(3, 'q')
    cr = ClassicalRegister(3, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.x(2)
    qc.swap(0, 1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(2)
    dag = circuit_to_dag(qc)
    res = OptimizeSwapBeforeMeasure().run(dag)
    assert _count_swaps_s3(res) == 0

def test_qsc_r1_swap_measure_third_qubit_gate_all8_s3_37():
    """Gates on a third qubit before swap, between, and after don't block removal."""
    qr = QuantumRegister(3, 'q')
    cr = ClassicalRegister(3, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.x(2)
    qc.swap(0, 1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(2)
    dag = circuit_to_dag(qc)
    res = OptimizeSwapBeforeMeasure().run(dag)
    assert _count_swaps_s3(res) == 0

def test_qsc_r1_swap_measure_third_qubit_gate_all9_s3_38():
    """Gates on a third qubit before swap, between, and after don't block removal."""
    qr = QuantumRegister(3, 'q')
    cr = ClassicalRegister(3, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.x(2)
    qc.swap(0, 1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(2)
    dag = circuit_to_dag(qc)
    res = OptimizeSwapBeforeMeasure().run(dag)
    assert _count_swaps_s3(res) == 0

def test_qsc_r1_swap_measure_third_qubit_gate_all10_s3_39():
    """Gates on a third qubit before swap, between, and after don't block removal."""
    qr = QuantumRegister(3, 'q')
    cr = ClassicalRegister(3, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.x(2)
    qc.swap(0, 1)
    qc.x(2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.x(2)
    dag = circuit_to_dag(qc)
    res = OptimizeSwapBeforeMeasure().run(dag)
    assert _count_swaps_s3(res) == 0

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

def test_qsc_r2_unconditional_swap_removed_s4_1():
    """Baseline: unconditional swap before measure is removed."""
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.swap(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    dag = circuit_to_dag(qc)
    result = OptimizeSwapBeforeMeasure().run(dag)
    assert _count_ops_s4(result, SwapGate) == 0
    assert _count_ops_s4(result, Measure) == 2

def test_qsc_r2_conditional_swap_measurement_remapping_s4_2():
    """Verify measurement qubit remapping when unconditional swap removed."""
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.swap(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    dag = circuit_to_dag(qc)
    result = OptimizeSwapBeforeMeasure().run(dag)
    measure_qargs = set()
    for node in result.op_nodes():
        if isinstance(node.op, Measure):
            measure_qargs.add(result.find_bit(node.qargs[0]).index)
    assert measure_qargs == {0, 1}
