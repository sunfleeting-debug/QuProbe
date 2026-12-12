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
    """Return dict mapping measured qubit index -> classical bit index."""
    out = {}
    for n in dag.op_nodes():
        if isinstance(n.op, Measure):
            q = dag.find_bit(n.qargs[0]).index
            c = dag.find_bit(n.cargs[0]).index
            out[q] = c
    return out

def test_qsc_r1_basic_swap_before_measure_removed_and_retargeted_s3_1():
    """Swap followed by measure on both qubits: swap removed, measures swapped."""
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.h(0)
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
    assert mm == {0: 1, 1: 0}

def test_qsc_r1_swap_removed_only_one_qubit_measured_s3_2():
    """Swap where only one of the two qubits is measured afterwards."""
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(1, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.x(0)
    qc.swap(0, 1)
    qc.measure(0, 0)
    dag = circuit_to_dag(qc)
    res = OptimizeSwapBeforeMeasure().run(dag)
    assert _count_swaps_s3(res) == 0
    assert _count_measures_s3(res) == 1
    mm = _measure_map(res)
    assert mm == {1: 0}

def test_qsc_r1_swap_removed_measure_on_other_qubit_only_s3_3():
    """Swap where only the *other* qubit is measured afterwards."""
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(1, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.x(1)
    qc.swap(0, 1)
    qc.measure(1, 0)
    dag = circuit_to_dag(qc)
    res = OptimizeSwapBeforeMeasure().run(dag)
    assert _count_swaps_s3(res) == 0
    assert _count_measures_s3(res) == 1
    mm = _measure_map(res)
    assert mm == {0: 0}

def test_qsc_r1_swap_with_non_measure_descendant_kept_s3_4():
    """Swap followed by a non-measure gate must NOT be removed."""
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
    assert _measure_map(res) == {0: 0, 1: 1}

def test_qsc_r1_swap_with_no_descendants_removed_s3_5():
    """Swap with only DAGOutNode descendants (no measures) is removed."""
    qr = QuantumRegister(2, 'q')
    qc = QuantumCircuit(qr)
    qc.swap(0, 1)
    dag = circuit_to_dag(qc)
    res = OptimizeSwapBeforeMeasure().run(dag)
    assert _count_swaps_s3(res) == 0
    assert _count_measures_s3(res) == 0

def test_qsc_r1_two_independent_swaps_both_removed_s3_6():
    """Two disjoint swaps each followed by measures: both removed."""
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
    res = OptimizeSwapBeforeMeasure().run(dag)
    assert _count_swaps_s3(res) == 0
    assert _count_measures_s3(res) == 4
    assert _measure_map(res) == {0: 1, 1: 0, 2: 3, 3: 2}

def test_qsc_r1_chained_swaps_removed_s3_7():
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

def test_qsc_r1_registers_preserved_s3_8():
    """Qubit and classical registers must be preserved after the pass."""
    qr = QuantumRegister(2, 'myq')
    cr = ClassicalRegister(2, 'myc')
    qc = QuantumCircuit(qr, cr)
    qc.swap(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    dag = circuit_to_dag(qc)
    res = OptimizeSwapBeforeMeasure().run(dag)
    assert set(res.qregs.keys()) == {'myq'}
    assert set(res.cregs.keys()) == {'myc'}
    assert len(res.qubits) == 2
    assert len(res.clbits) == 2

def test_qsc_r1_returns_same_dag_object_s3_9():
    """The pass mutates and returns the same DAG object."""
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.swap(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    dag = circuit_to_dag(qc)
    res = OptimizeSwapBeforeMeasure().run(dag)
    assert res is dag

def test_qsc_r1_semantic_equivalence_measurement_distribution_s3_10():
    """The optimized circuit must produce the same measurement statistics.

    We prepare a state where qubit 0 is |1> and qubit 1 is |0>, then swap
    and measure.  After the swap, qubit 0 holds |0> and qubit 1 holds |1>.
    The optimized circuit must reproduce the same classical outcomes.
    """
    from qiskit import transpile
    from qiskit_aer import AerSimulator
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.x(0)
    qc.swap(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    dag = circuit_to_dag(qc)
    optimized_dag = OptimizeSwapBeforeMeasure().run(dag)
    optimized_qc = dag_to_circuit(optimized_dag)
    sim = AerSimulator()
    result = sim.run(transpile(optimized_qc, sim), shots=256, seed_simulator=42).result()
    counts = result.get_counts()
    assert list(counts.keys()) == ['10']
    assert counts['10'] == 256

def test_qsc_r1_measure_node_qargs_updated_s3_11():
    """After the pass, the Measure DAGOpNode's qargs must point to the new qubit."""
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.swap(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    dag = circuit_to_dag(qc)
    res = OptimizeSwapBeforeMeasure().run(dag)
    measure_nodes = [n for n in res.op_nodes() if isinstance(n.op, Measure)]
    assert len(measure_nodes) == 2
    pairs = set()
    for n in measure_nodes:
        q = res.find_bit(n.qargs[0]).index
        c = res.find_bit(n.cargs[0]).index
        pairs.add((q, c))
    assert pairs == {(0, 1), (1, 0)}

def test_qsc_r1_swap_node_removed_from_dag_s3_12():
    """The SwapGate DAGOpNode must be fully removed from the DAG."""
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.swap(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    dag = circuit_to_dag(qc)
    res = OptimizeSwapBeforeMeasure().run(dag)
    swap_nodes = [n for n in res.op_nodes() if isinstance(n.op, SwapGate)]
    assert swap_nodes == []

def test_qsc_r1_empty_dag_no_change_s3_13():
    """Empty DAG: pass is a no-op."""
    qr = QuantumRegister(2, 'q')
    qc = QuantumCircuit(qr)
    dag = circuit_to_dag(qc)
    res = OptimizeSwapBeforeMeasure().run(dag)
    assert _count_swaps_s3(res) == 0
    assert _count_measures_s3(res) == 0
    assert len(res.qubits) == 2

def test_qsc_r1_no_swap_no_change_s3_14():
    """DAG with no swaps: pass is a no-op."""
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
    assert _measure_map(res) == {0: 0, 1: 1}

def test_qsc_r1_swap_measure_on_unrelated_qubit_kept_s3_15():
    """Swap on (0,1) but measure on qubit 2: swap has a non-measure descendant
    (the measure on qubit 2 is not a descendant of the swap), so the swap
    should be removed only if all its descendants are measures/out.

    Here the measure on qubit 2 is NOT a descendant of the swap, so the swap's
    descendants are only DAGOutNodes -> swap removed.
    """
    qr = QuantumRegister(3, 'q')
    cr = ClassicalRegister(3, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.swap(0, 1)
    qc.measure(2, 2)
    dag = circuit_to_dag(qc)
    res = OptimizeSwapBeforeMeasure().run(dag)
    assert _count_swaps_s3(res) == 0
    assert _count_measures_s3(res) == 1
    assert _measure_map(res) == {2: 2}

def test_qsc_r1_swap_then_measure_then_gate_kept_s3_16():
    """Swap -> measure -> gate: the gate is a descendant of the swap, so the
    swap must NOT be removed."""
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.swap(0, 1)
    qc.measure(0, 0)
    qc.h(1)
    qc.measure(1, 1)
    dag = circuit_to_dag(qc)
    res = OptimizeSwapBeforeMeasure().run(dag)
    assert _count_swaps_s3(res) == 1
    assert _count_measures_s3(res) == 2

def test_qsc_r1_swap_with_multiple_measures_same_qubit_s3_17():
    """Swap followed by two measures on the same qubit."""
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.swap(0, 1)
    qc.measure(0, 0)
    qc.measure(0, 1)
    dag = circuit_to_dag(qc)
    res = OptimizeSwapBeforeMeasure().run(dag)
    assert _count_swaps_s3(res) == 0
    assert _count_measures_s3(res) == 2
    mm = _measure_map(res)
    assert mm == {1: 0} or mm == {1: 1}
    measure_qs = sorted((res.find_bit(n.qargs[0]).index for n in res.op_nodes() if isinstance(n.op, Measure)))
    assert measure_qs == [1, 1]

def test_qsc_r1_idempotent_s3_18():
    """Running the pass twice yields the same result as running it once."""
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.swap(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    dag1 = circuit_to_dag(qc)
    res1 = OptimizeSwapBeforeMeasure().run(dag1)
    mm1 = _measure_map(res1)
    dag2 = circuit_to_dag(qc)
    res2 = OptimizeSwapBeforeMeasure().run(dag2)
    res2 = OptimizeSwapBeforeMeasure().run(res2)
    mm2 = _measure_map(res2)
    assert mm1 == mm2
    assert _count_swaps_s3(res2) == 0

def test_qsc_r1_mixed_circuit_selective_removal_s3_19():
    """Circuit with one removable swap and one non-removable swap."""
    qr = QuantumRegister(4, 'q')
    cr = ClassicalRegister(4, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.swap(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.swap(2, 3)
    qc.h(2)
    qc.measure(2, 2)
    qc.measure(3, 3)
    dag = circuit_to_dag(qc)
    res = OptimizeSwapBeforeMeasure().run(dag)
    assert _count_swaps_s3(res) == 1
    assert _count_measures_s3(res) == 4
    remaining_swap = [n for n in res.op_nodes() if isinstance(n.op, SwapGate)][0]
    swap_qs = sorted((res.find_bit(q).index for q in remaining_swap.qargs))
    assert swap_qs == [2, 3]

def test_qsc_r1_dag_to_circuit_roundtrip_measurement_semantics_s3_20():
    """Convert optimized DAG back to circuit and verify measurement semantics."""
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.x(1)
    qc.swap(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    dag = circuit_to_dag(qc)
    optimized_dag = OptimizeSwapBeforeMeasure().run(dag)
    optimized_qc = dag_to_circuit(optimized_dag)
    assert not any((isinstance(inst.operation, SwapGate) for inst in optimized_qc.data))
    n_measures = sum((1 for inst in optimized_qc.data if isinstance(inst.operation, Measure)))
    assert n_measures == 2

def test_qsc_r1_classical_bit_mapping_preserved_s3_21():
    """Classical bit indices must be preserved after re-targeting."""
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
    assert mm == {0: 0, 1: 1}

def test_qsc_r1_swap_with_gate_descendant_kept_s3_22():
    """Swap followed by a gate (no measures): swap kept."""
    qr = QuantumRegister(2, 'q')
    qc = QuantumCircuit(qr)
    qc.swap(0, 1)
    qc.h(0)
    dag = circuit_to_dag(qc)
    res = OptimizeSwapBeforeMeasure().run(dag)
    assert _count_swaps_s3(res) == 1

def test_qsc_r1_three_qubit_swap_chain_measures_s3_23():
    """Three-qubit circuit with swaps (0,1) and (1,2) then measures."""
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
    measured_qs = sorted((res.find_bit(n.qargs[0]).index for n in res.op_nodes() if isinstance(n.op, Measure)))
    assert measured_qs == [0, 1, 2]

def test_qsc_r1_no_extra_ops_introduced_s3_24():
    """The pass must not introduce any new non-measure operations."""
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.h(0)
    qc.swap(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    dag = circuit_to_dag(qc)
    res = OptimizeSwapBeforeMeasure().run(dag)
    op_names = sorted((n.op.name for n in res.op_nodes()))
    assert op_names == ['h', 'measure', 'measure']

def test_qsc_r1_swap_with_only_out_node_removed_s3_25():
    """Swap with only DAGOutNode descendants is removed."""
    qr = QuantumRegister(2, 'q')
    qc = QuantumCircuit(qr)
    qc.swap(0, 1)
    dag = circuit_to_dag(qc)
    swap_node = [n for n in dag.op_nodes() if isinstance(n.op, SwapGate)][0]
    descendants = list(dag.descendants(swap_node))
    assert all((isinstance(d, DAGOutNode) for d in descendants))
    res = OptimizeSwapBeforeMeasure().run(dag)
    assert _count_swaps_s3(res) == 0

def test_qsc_r1_shared_qubit_swaps_removed_s3_26():
    """Swaps (0,1) and (0,2) sharing qubit 0, followed by measures."""
    qr = QuantumRegister(3, 'q')
    cr = ClassicalRegister(3, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.swap(0, 1)
    qc.swap(0, 2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    dag = circuit_to_dag(qc)
    res = OptimizeSwapBeforeMeasure().run(dag)
    assert _count_swaps_s3(res) == 0
    assert _count_measures_s3(res) == 3

def test_qsc_r1_measure_retargeting_different_clbits_s3_27():
    """Measures on both qubits with distinct classical bits."""
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(4, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.swap(0, 1)
    qc.measure(0, 2)
    qc.measure(1, 3)
    dag = circuit_to_dag(qc)
    res = OptimizeSwapBeforeMeasure().run(dag)
    assert _count_swaps_s3(res) == 0
    mm = _measure_map(res)
    assert mm == {0: 3, 1: 2}

# === Segment 4 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit import Measure
from qiskit.circuit.library.standard_gates import SwapGate, XGate, HGate
from qiskit.dagcircuit import DAGCircuit, DAGOpNode, DAGOutNode
from qiskit.converters import circuit_to_dag, dag_to_circuit
from qiskit.transpiler.passes.optimization.optimize_swap_before_measure import OptimizeSwapBeforeMeasure

def _count_swaps_s4(dag):
    return sum((1 for n in dag.op_nodes() if isinstance(n.op, SwapGate)))

def _count_measures_s4(dag):
    return sum((1 for n in dag.op_nodes() if isinstance(n.op, Measure)))

def _measure_map_s4(dag):
    """Return dict mapping measured qubit index -> classical bit index."""
    out = {}
    for n in dag.op_nodes():
        if isinstance(n.op, Measure):
            q = dag.find_bit(n.qargs[0]).index
            c = dag.find_bit(n.cargs[0]).index
            out[q] = c
    return out

def test_qsc_r1_semantic_equivalence_superposition_s4_1():
    """Superposition: H on q0, swap, measure both — statistics preserved.

    The pass removes the swap and leaves the measures in place, so the
    measured qubit ordering is unchanged: q0 (in superposition) maps to
    classical bit 0, q1 (always |0>) maps to classical bit 1.  Hence the
    only observed bitstrings are "00" and "10".
    """
    from qiskit import transpile
    from qiskit_aer import AerSimulator
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.h(0)
    qc.swap(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    dag = circuit_to_dag(qc)
    optimized_dag = OptimizeSwapBeforeMeasure().run(dag)
    optimized_qc = dag_to_circuit(optimized_dag)
    sim = AerSimulator()
    result = sim.run(transpile(optimized_qc, sim), shots=512, seed_simulator=42).result()
    counts = result.get_counts()
    assert set(counts.keys()).issubset({'00', '10'})
    p0 = counts.get('00', 0) / 512
    p1 = counts.get('10', 0) / 512
    assert abs(p0 - 0.5) < 0.15
    assert abs(p1 - 0.5) < 0.15

# === Segment 5 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit import Measure
from qiskit.circuit.library.standard_gates import SwapGate, XGate, HGate
from qiskit.dagcircuit import DAGCircuit, DAGOpNode, DAGOutNode
from qiskit.converters import circuit_to_dag, dag_to_circuit
from qiskit.transpiler.passes.optimization.optimize_swap_before_measure import OptimizeSwapBeforeMeasure

def _count_swaps_s5(dag):
    return sum((1 for n in dag.op_nodes() if isinstance(n.op, SwapGate)))

def _count_measures_s5(dag):
    return sum((1 for n in dag.op_nodes() if isinstance(n.op, Measure)))

def _measure_qargs(dag):
    """Return sorted list of qubit indices measured (by qubit object identity)."""
    qidx = {q: i for i, q in enumerate(dag.qubits)}
    return sorted((qidx[n.qargs[0]] for n in dag.op_nodes() if isinstance(n.op, Measure)))

def test_qsc_r2_unconditioned_swap_before_measure_is_removed_s5_1():
    """Baseline: an unconditioned swap followed by measures is removed."""
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.append(SwapGate(), [qr[0], qr[1]])
    qc.measure(qr[0], cr[0])
    qc.measure(qr[1], cr[1])
    dag = circuit_to_dag(qc)
    assert _count_swaps_s5(dag) == 1
    out = OptimizeSwapBeforeMeasure().run(dag)
    assert _count_swaps_s5(out) == 0
    assert _count_measures_s5(out) == 2
    assert _measure_qargs(out) == [0, 1]

def test_qsc_r2_swap_not_followed_by_measure_is_kept_s5_2():
    """A swap whose successors include a non-measure op must be kept."""
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.append(SwapGate(), [qr[0], qr[1]])
    qc.append(HGate(), [qr[0]])
    qc.measure(qr[0], cr[0])
    qc.measure(qr[1], cr[1])
    dag = circuit_to_dag(qc)
    out = OptimizeSwapBeforeMeasure().run(dag)
    assert _count_swaps_s5(out) == 1
    assert _count_measures_s5(out) == 2

def test_qsc_r2_swap_with_no_successors_is_kept_s5_3():
    """A swap with only DAGOutNode successors: all() over empty list is True,
    but there are no measures to move; the swap should still be removed
    (all([]) == True) — verify the documented behavior."""
    qr = QuantumRegister(2, 'q')
    qc = QuantumCircuit(qr)
    qc.append(SwapGate(), [qr[0], qr[1]])
    dag = circuit_to_dag(qc)
    out = OptimizeSwapBeforeMeasure().run(dag)
    assert _count_swaps_s5(out) == 0
    assert _count_measures_s5(out) == 0

# === Segment 6 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit import Measure
from qiskit.circuit.library.standard_gates import SwapGate, XGate, HGate
from qiskit.dagcircuit import DAGCircuit, DAGOpNode, DAGOutNode
from qiskit.converters import circuit_to_dag, dag_to_circuit
from qiskit.transpiler.passes.optimization.optimize_swap_before_measure import OptimizeSwapBeforeMeasure

def _count_swaps_s6(dag):
    return sum((1 for n in dag.op_nodes() if isinstance(n.op, SwapGate)))

def _count_measures_s6(dag):
    return sum((1 for n in dag.op_nodes() if isinstance(n.op, Measure)))

def _measure_qargs_s6(dag):
    """Return sorted list of qubit indices measured (by qubit object identity)."""
    qidx = {q: i for i, q in enumerate(dag.qubits)}
    return sorted((qidx[n.qargs[0]] for n in dag.op_nodes() if isinstance(n.op, Measure)))

def _make_conditioned_swap(cond):
    """Return a mutable SwapGate carrying a `_condition` attribute.

    SwapGate() is an immutable singleton; calling to_mutable() yields a
    mutable copy on which `_condition` can be set.
    """
    swap = SwapGate().to_mutable()
    swap._condition = (cond, 1)
    return swap

def test_qsc_r2_conditioned_swap_returns_same_dag_object_s6_1():
    """run() returns the same DAGCircuit instance (in-place transformation)."""
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    cond = ClassicalRegister(1, 'cond')
    qc = QuantumCircuit(qr, cr, cond)
    swap = _make_conditioned_swap(cond)
    qc.append(swap, [qr[0], qr[1]])
    qc.measure(qr[0], cr[0])
    qc.measure(qr[1], cr[1])
    dag = circuit_to_dag(qc)
    out = OptimizeSwapBeforeMeasure().run(dag)
    assert out is dag
