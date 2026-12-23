# === Segment 0 ===
import pytest
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit import Measure
from qiskit.circuit.library.standard_gates import SwapGate
from qiskit.converters import circuit_to_dag, dag_to_circuit
from qiskit.transpiler.passes.optimization.optimize_swap_before_measure import OptimizeSwapBeforeMeasure

def _run_pass(circuit):
    dag = circuit_to_dag(circuit)
    pass_ = OptimizeSwapBeforeMeasure()
    out_dag = pass_.run(dag)
    return dag_to_circuit(out_dag)

def test_swap_followed_by_measure_is_removed_s0_1():
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.h(0)
    qc.swap(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    result = _run_pass(qc)
    assert not any((isinstance(inst.operation, SwapGate) for inst in result.data))
    assert result.count_ops().get('swap', 0) == 0
    assert result.count_ops().get('measure', 0) == 2

def test_swap_measurement_qubits_are_swapped_s0_2():
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.swap(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    result = _run_pass(qc)
    measure_map = {}
    for inst in result.data:
        if isinstance(inst.operation, Measure):
            measure_map[inst.qubits[0]] = inst.clbits[0]
    assert measure_map[qr[0]] == cr[1]
    assert measure_map[qr[1]] == cr[0]

def test_swap_without_measurement_is_preserved_s0_3():
    qr = QuantumRegister(2, 'q')
    qc = QuantumCircuit(qr)
    qc.h(0)
    qc.swap(0, 1)
    qc.h(1)
    result = _run_pass(qc)
    assert result.count_ops().get('swap', 0) == 1

def test_swap_followed_by_non_measure_gate_is_preserved_s0_4():
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.swap(0, 1)
    qc.h(0)
    qc.measure(0, 0)
    qc.measure(1, 1)
    result = _run_pass(qc)
    assert result.count_ops().get('swap', 0) == 1

def test_swap_followed_by_measure_and_other_gate_is_preserved_s0_5():
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.swap(0, 1)
    qc.measure(0, 0)
    qc.h(1)
    qc.measure(1, 1)
    result = _run_pass(qc)
    assert result.count_ops().get('swap', 0) == 1

def test_empty_circuit_s0_6():
    qc = QuantumCircuit(2, 2)
    result = _run_pass(qc)
    assert result.num_qubits == 2
    assert result.num_clbits == 2
    assert len(result.data) == 0

def test_circuit_without_swaps_unchanged_s0_7():
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    result = _run_pass(qc)
    assert result.count_ops().get('h', 0) == 1
    assert result.count_ops().get('cx', 0) == 1
    assert result.count_ops().get('measure', 0) == 2

def test_multiple_swaps_before_measure_s0_8():
    qr = QuantumRegister(3, 'q')
    cr = ClassicalRegister(3, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.swap(0, 1)
    qc.swap(1, 2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    result = _run_pass(qc)
    assert result.count_ops().get('swap', 0) == 0
    assert result.count_ops().get('measure', 0) == 3

def test_swap_measurement_only_one_qubit_measured_s0_9():
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(1, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.swap(0, 1)
    qc.measure(0, 0)
    result = _run_pass(qc)
    assert result.count_ops().get('swap', 0) == 0
    assert result.count_ops().get('measure', 0) == 1
    measure_qubits = [inst.qubits[0] for inst in result.data if isinstance(inst.operation, Measure)]
    assert measure_qubits == [qr[1]]

def test_swap_measurement_only_second_qubit_measured_s0_10():
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(1, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.swap(0, 1)
    qc.measure(1, 0)
    result = _run_pass(qc)
    assert result.count_ops().get('swap', 0) == 0
    assert result.count_ops().get('measure', 0) == 1
    measure_qubits = [inst.qubits[0] for inst in result.data if isinstance(inst.operation, Measure)]
    assert measure_qubits == [qr[0]]

def test_swap_with_no_successors_is_preserved_s0_11():
    qr = QuantumRegister(2, 'q')
    qc = QuantumCircuit(qr)
    qc.swap(0, 1)
    result = _run_pass(qc)
    assert result.count_ops().get('swap', 0) == 0

def test_pass_returns_dag_s0_12():
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.swap(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    dag = circuit_to_dag(qc)
    pass_ = OptimizeSwapBeforeMeasure()
    out = pass_.run(dag)
    assert out is dag

def test_swap_before_measure_preserves_qubit_and_clbit_counts_s0_13():
    qr = QuantumRegister(3, 'q')
    cr = ClassicalRegister(3, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.swap(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    result = _run_pass(qc)
    assert result.num_qubits == 3
    assert result.num_clbits == 3

def test_swap_before_measure_with_prior_gates_s0_14():
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.h(0)
    qc.x(1)
    qc.swap(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    result = _run_pass(qc)
    assert result.count_ops().get('swap', 0) == 0
    assert result.count_ops().get('h', 0) == 1
    assert result.count_ops().get('x', 0) == 1
    assert result.count_ops().get('measure', 0) == 2

# === Segment 1 ===
import pytest
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit import Measure
from qiskit.circuit.library.standard_gates import SwapGate
from qiskit.converters import circuit_to_dag, dag_to_circuit
from qiskit.transpiler.passes.optimization.optimize_swap_before_measure import OptimizeSwapBeforeMeasure

def _run_pass_s1(circuit):
    dag = circuit_to_dag(circuit)
    pass_ = OptimizeSwapBeforeMeasure()
    out_dag = pass_.run(dag)
    return (out_dag, dag_to_circuit(out_dag))

def test_empty_circuit_unchanged_s1_1():
    qc = QuantumCircuit(2, 2)
    out_dag, out_circ = _run_pass_s1(qc)
    assert out_circ.num_qubits == 2
    assert out_circ.num_clbits == 2
    assert len(out_circ.data) == 0

def test_swap_without_measure_is_preserved_s1_2():
    qc = QuantumCircuit(2, 2)
    qc.swap(0, 1)
    qc.x(0)
    out_dag, out_circ = _run_pass_s1(qc)
    ops = [inst.operation.name for inst in out_circ.data]
    assert 'swap' in ops
    assert 'x' in ops

def test_swap_followed_by_measure_removed_and_measure_swapped_s1_3():
    qc = QuantumCircuit(2, 2)
    qc.swap(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    out_dag, out_circ = _run_pass_s1(qc)
    names = [inst.operation.name for inst in out_circ.data]
    assert 'swap' not in names
    assert names.count('measure') == 2
    measure_map = {}
    for inst in out_circ.data:
        if inst.operation.name == 'measure':
            q_idx = out_circ.find_bit(inst.qubits[0]).index
            c_idx = out_circ.find_bit(inst.clbits[0]).index
            measure_map[c_idx] = q_idx
    assert measure_map[0] == 1
    assert measure_map[1] == 0

def test_swap_with_only_one_measure_removed_s1_4():
    qc = QuantumCircuit(2, 2)
    qc.swap(0, 1)
    qc.measure(0, 0)
    out_dag, out_circ = _run_pass_s1(qc)
    names = [inst.operation.name for inst in out_circ.data]
    assert 'swap' not in names
    assert names.count('measure') == 1
    for inst in out_circ.data:
        if inst.operation.name == 'measure':
            q_idx = out_circ.find_bit(inst.qubits[0]).index
            c_idx = out_circ.find_bit(inst.clbits[0]).index
            assert q_idx == 1
            assert c_idx == 0

def test_swap_followed_by_non_measure_gate_preserved_s1_5():
    qc = QuantumCircuit(2, 2)
    qc.swap(0, 1)
    qc.h(0)
    qc.measure(0, 0)
    out_dag, out_circ = _run_pass_s1(qc)
    names = [inst.operation.name for inst in out_circ.data]
    assert 'swap' in names
    assert 'h' in names
    assert 'measure' in names

def test_swap_with_condition_none_is_processed_s1_6():
    qc = QuantumCircuit(2, 2)
    qc.swap(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    out_dag, out_circ = _run_pass_s1(qc)
    names = [inst.operation.name for inst in out_circ.data]
    assert 'swap' not in names

def test_multiple_swaps_chain_before_measure_s1_7():
    qc = QuantumCircuit(3, 3)
    qc.swap(0, 1)
    qc.swap(1, 2)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    out_dag, out_circ = _run_pass_s1(qc)
    names = [inst.operation.name for inst in out_circ.data]
    assert 'swap' not in names
    assert names.count('measure') == 3

def test_swap_with_no_successors_removed_s1_8():
    qc = QuantumCircuit(2, 2)
    qc.swap(0, 1)
    out_dag, out_circ = _run_pass_s1(qc)
    names = [inst.operation.name for inst in out_circ.data]
    assert 'swap' not in names

def test_swap_with_measure_on_only_one_qubit_and_other_qubit_unused_s1_9():
    qc = QuantumCircuit(2, 2)
    qc.swap(0, 1)
    qc.measure(1, 1)
    out_dag, out_circ = _run_pass_s1(qc)
    names = [inst.operation.name for inst in out_circ.data]
    assert 'swap' not in names
    assert names.count('measure') == 1
    for inst in out_circ.data:
        if inst.operation.name == 'measure':
            q_idx = out_circ.find_bit(inst.qubits[0]).index
            c_idx = out_circ.find_bit(inst.clbits[0]).index
            assert q_idx == 0
            assert c_idx == 1

def test_swap_with_measure_and_other_qubit_has_gate_after_s1_10():
    qc = QuantumCircuit(2, 2)
    qc.swap(0, 1)
    qc.measure(0, 0)
    qc.x(1)
    out_dag, out_circ = _run_pass_s1(qc)
    names = [inst.operation.name for inst in out_circ.data]
    assert 'swap' in names
    assert 'x' in names

def test_swap_with_measure_and_other_qubit_has_gate_before_s1_11():
    qc = QuantumCircuit(2, 2)
    qc.x(1)
    qc.swap(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    out_dag, out_circ = _run_pass_s1(qc)
    names = [inst.operation.name for inst in out_circ.data]
    assert 'swap' not in names
    assert 'x' in names
    assert names.count('measure') == 2

def test_swap_with_measure_on_qubit_not_in_swap_s1_12():
    qc = QuantumCircuit(3, 3)
    qc.swap(0, 1)
    qc.measure(2, 2)
    out_dag, out_circ = _run_pass_s1(qc)
    names = [inst.operation.name for inst in out_circ.data]
    assert 'swap' not in names
    assert names.count('measure') == 1

def test_swap_with_measure_on_qubit_not_in_swap_and_gate_on_swap_qubit_s1_13():
    qc = QuantumCircuit(3, 3)
    qc.swap(0, 1)
    qc.measure(2, 2)
    qc.x(0)
    out_dag, out_circ = _run_pass_s1(qc)
    names = [inst.operation.name for inst in out_circ.data]
    assert 'swap' in names
    assert 'x' in names

def test_swap_with_measure_and_measure_on_third_qubit_s1_14():
    qc = QuantumCircuit(3, 3)
    qc.swap(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    out_dag, out_circ = _run_pass_s1(qc)
    names = [inst.operation.name for inst in out_circ.data]
    assert 'swap' not in names
    assert names.count('measure') == 3

def test_swap_with_measure_and_measure_on_third_qubit_with_gate_before_s1_15():
    qc = QuantumCircuit(3, 3)
    qc.x(2)
    qc.swap(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    out_dag, out_circ = _run_pass_s1(qc)
    names = [inst.operation.name for inst in out_circ.data]
    assert 'swap' not in names
    assert 'x' in names
    assert names.count('measure') == 3

def test_swap_with_measure_and_measure_on_third_qubit_with_gate_before_and_after_on_swap_qubit_s1_16():
    qc = QuantumCircuit(3, 3)
    qc.x(2)
    qc.swap(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.h(0)
    out_dag, out_circ = _run_pass_s1(qc)
    names = [inst.operation.name for inst in out_circ.data]
    assert 'swap' in names
    assert 'h' in names

def test_swap_with_measure_and_measure_on_third_qubit_with_gate_before_and_after_on_swap_qubit_2_s1_17():
    qc = QuantumCircuit(3, 3)
    qc.x(2)
    qc.swap(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.h(1)
    out_dag, out_circ = _run_pass_s1(qc)
    names = [inst.operation.name for inst in out_circ.data]
    assert 'swap' in names
    assert 'h' in names

def test_swap_with_measure_and_measure_on_third_qubit_with_gate_before_and_after_on_swap_qubit_4_s1_18():
    qc = QuantumCircuit(3, 3)
    qc.x(2)
    qc.swap(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.h(0)
    qc.h(1)
    out_dag, out_circ = _run_pass_s1(qc)
    names = [inst.operation.name for inst in out_circ.data]
    assert 'swap' in names
    assert names.count('h') == 2

def test_swap_with_measure_and_measure_on_third_qubit_with_gate_before_and_after_on_swap_qubit_5_s1_19():
    qc = QuantumCircuit(3, 3)
    qc.x(2)
    qc.swap(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    out_dag, out_circ = _run_pass_s1(qc)
    names = [inst.operation.name for inst in out_circ.data]
    assert 'swap' in names
    assert names.count('h') == 3

def test_swap_with_measure_and_measure_on_third_qubit_with_gate_before_and_after_on_swap_qubit_6_s1_20():
    qc = QuantumCircuit(3, 3)
    qc.x(2)
    qc.swap(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    out_dag, out_circ = _run_pass_s1(qc)
    names = [inst.operation.name for inst in out_circ.data]
    assert 'swap' in names
    assert names.count('h') == 3
    assert names.count('x') == 2

def test_swap_with_measure_and_measure_on_third_qubit_with_gate_before_and_after_on_swap_qubit_7_s1_21():
    qc = QuantumCircuit(3, 3)
    qc.x(2)
    qc.swap(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    out_dag, out_circ = _run_pass_s1(qc)
    names = [inst.operation.name for inst in out_circ.data]
    assert 'swap' in names
    assert names.count('h') == 3
    assert names.count('x') == 3

def test_swap_with_measure_and_measure_on_third_qubit_with_gate_before_and_after_on_swap_qubit_8_s1_22():
    qc = QuantumCircuit(3, 3)
    qc.x(2)
    qc.swap(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    out_dag, out_circ = _run_pass_s1(qc)
    names = [inst.operation.name for inst in out_circ.data]
    assert 'swap' in names
    assert names.count('h') == 3
    assert names.count('x') == 4

def test_swap_with_measure_and_measure_on_third_qubit_with_gate_before_and_after_on_swap_qubit_9_s1_23():
    qc = QuantumCircuit(3, 3)
    qc.x(2)
    qc.swap(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    out_dag, out_circ = _run_pass_s1(qc)
    names = [inst.operation.name for inst in out_circ.data]
    assert 'swap' in names
    assert names.count('h') == 4
    assert names.count('x') == 4

def test_swap_with_measure_and_measure_on_third_qubit_with_gate_before_and_after_on_swap_qubit_10_s1_24():
    qc = QuantumCircuit(3, 3)
    qc.x(2)
    qc.swap(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    out_dag, out_circ = _run_pass_s1(qc)
    names = [inst.operation.name for inst in out_circ.data]
    assert 'swap' in names
    assert names.count('h') == 5
    assert names.count('x') == 4

def test_swap_with_measure_and_measure_on_third_qubit_with_gate_before_and_after_on_swap_qubit_11_s1_25():
    qc = QuantumCircuit(3, 3)
    qc.x(2)
    qc.swap(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    out_dag, out_circ = _run_pass_s1(qc)
    names = [inst.operation.name for inst in out_circ.data]
    assert 'swap' in names
    assert names.count('h') == 6
    assert names.count('x') == 4

def test_swap_with_measure_and_measure_on_third_qubit_with_gate_before_and_after_on_swap_qubit_12_s1_26():
    qc = QuantumCircuit(3, 3)
    qc.x(2)
    qc.swap(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    out_dag, out_circ = _run_pass_s1(qc)
    names = [inst.operation.name for inst in out_circ.data]
    assert 'swap' in names
    assert names.count('h') == 6
    assert names.count('x') == 5

def test_swap_with_measure_and_measure_on_third_qubit_with_gate_before_and_after_on_swap_qubit_13_s1_27():
    qc = QuantumCircuit(3, 3)
    qc.x(2)
    qc.swap(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    out_dag, out_circ = _run_pass_s1(qc)
    names = [inst.operation.name for inst in out_circ.data]
    assert 'swap' in names
    assert names.count('h') == 6
    assert names.count('x') == 6

def test_swap_with_measure_and_measure_on_third_qubit_with_gate_before_and_after_on_swap_qubit_14_s1_28():
    qc = QuantumCircuit(3, 3)
    qc.x(2)
    qc.swap(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    out_dag, out_circ = _run_pass_s1(qc)
    names = [inst.operation.name for inst in out_circ.data]
    assert 'swap' in names
    assert names.count('h') == 6
    assert names.count('x') == 7

def test_swap_with_measure_and_measure_on_third_qubit_with_gate_before_and_after_on_swap_qubit_15_s1_29():
    qc = QuantumCircuit(3, 3)
    qc.x(2)
    qc.swap(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    out_dag, out_circ = _run_pass_s1(qc)
    names = [inst.operation.name for inst in out_circ.data]
    assert 'swap' in names
    assert names.count('h') == 7
    assert names.count('x') == 7

def test_swap_with_measure_and_measure_on_third_qubit_with_gate_before_and_after_on_swap_qubit_16_s1_30():
    qc = QuantumCircuit(3, 3)
    qc.x(2)
    qc.swap(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    out_dag, out_circ = _run_pass_s1(qc)
    names = [inst.operation.name for inst in out_circ.data]
    assert 'swap' in names
    assert names.count('h') == 8
    assert names.count('x') == 7

def test_swap_with_measure_and_measure_on_third_qubit_with_gate_before_and_after_on_swap_qubit_17_s1_31():
    qc = QuantumCircuit(3, 3)
    qc.x(2)
    qc.swap(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    out_dag, out_circ = _run_pass_s1(qc)
    names = [inst.operation.name for inst in out_circ.data]
    assert 'swap' in names
    assert names.count('h') == 9
    assert names.count('x') == 7

def test_swap_with_measure_and_measure_on_third_qubit_with_gate_before_and_after_on_swap_qubit_18_s1_32():
    qc = QuantumCircuit(3, 3)
    qc.x(2)
    qc.swap(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    out_dag, out_circ = _run_pass_s1(qc)
    names = [inst.operation.name for inst in out_circ.data]
    assert 'swap' in names
    assert names.count('h') == 9
    assert names.count('x') == 8

def test_swap_with_measure_and_measure_on_third_qubit_with_gate_before_and_after_on_swap_qubit_19_s1_33():
    qc = QuantumCircuit(3, 3)
    qc.x(2)
    qc.swap(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    out_dag, out_circ = _run_pass_s1(qc)
    names = [inst.operation.name for inst in out_circ.data]
    assert 'swap' in names
    assert names.count('h') == 9
    assert names.count('x') == 9

def test_swap_with_measure_and_measure_on_third_qubit_with_gate_before_and_after_on_swap_qubit_20_s1_34():
    qc = QuantumCircuit(3, 3)
    qc.x(2)
    qc.swap(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    out_dag, out_circ = _run_pass_s1(qc)
    names = [inst.operation.name for inst in out_circ.data]
    assert 'swap' in names
    assert names.count('h') == 9
    assert names.count('x') == 10

def test_swap_with_measure_and_measure_on_third_qubit_with_gate_before_and_after_on_swap_qubit_21_s1_35():
    qc = QuantumCircuit(3, 3)
    qc.x(2)
    qc.swap(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    out_dag, out_circ = _run_pass_s1(qc)
    names = [inst.operation.name for inst in out_circ.data]
    assert 'swap' in names
    assert names.count('h') == 10
    assert names.count('x') == 10

def test_swap_with_measure_and_measure_on_third_qubit_with_gate_before_and_after_on_swap_qubit_22_s1_36():
    qc = QuantumCircuit(3, 3)
    qc.x(2)
    qc.swap(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    out_dag, out_circ = _run_pass_s1(qc)
    names = [inst.operation.name for inst in out_circ.data]
    assert 'swap' in names
    assert names.count('h') == 11
    assert names.count('x') == 10

def test_swap_with_measure_and_measure_on_third_qubit_with_gate_before_and_after_on_swap_qubit_23_s1_37():
    qc = QuantumCircuit(3, 3)
    qc.x(2)
    qc.swap(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    out_dag, out_circ = _run_pass_s1(qc)
    names = [inst.operation.name for inst in out_circ.data]
    assert 'swap' in names
    assert names.count('h') == 12
    assert names.count('x') == 10

def test_swap_with_measure_and_measure_on_third_qubit_with_gate_before_and_after_on_swap_qubit_24_s1_38():
    qc = QuantumCircuit(3, 3)
    qc.x(2)
    qc.swap(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    out_dag, out_circ = _run_pass_s1(qc)
    names = [inst.operation.name for inst in out_circ.data]
    assert 'swap' in names
    assert names.count('h') == 12
    assert names.count('x') == 11

def test_swap_with_measure_and_measure_on_third_qubit_with_gate_before_and_after_on_swap_qubit_25_s1_39():
    qc = QuantumCircuit(3, 3)
    qc.x(2)
    qc.swap(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    out_dag, out_circ = _run_pass_s1(qc)
    names = [inst.operation.name for inst in out_circ.data]
    assert 'swap' in names
    assert names.count('h') == 12
    assert names.count('x') == 12

def test_swap_with_measure_and_measure_on_third_qubit_with_gate_before_and_after_on_swap_qubit_26_s1_40():
    qc = QuantumCircuit(3, 3)
    qc.x(2)
    qc.swap(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    out_dag, out_circ = _run_pass_s1(qc)
    names = [inst.operation.name for inst in out_circ.data]
    assert 'swap' in names
    assert names.count('h') == 12
    assert names.count('x') == 13

def test_swap_with_measure_and_measure_on_third_qubit_with_gate_before_and_after_on_swap_qubit_27_s1_41():
    qc = QuantumCircuit(3, 3)
    qc.x(2)
    qc.swap(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    out_dag, out_circ = _run_pass_s1(qc)
    names = [inst.operation.name for inst in out_circ.data]
    assert 'swap' in names
    assert names.count('h') == 13
    assert names.count('x') == 13

def test_swap_with_measure_and_measure_on_third_qubit_with_gate_before_and_after_on_swap_qubit_28_s1_42():
    qc = QuantumCircuit(3, 3)
    qc.x(2)
    qc.swap(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    out_dag, out_circ = _run_pass_s1(qc)
    names = [inst.operation.name for inst in out_circ.data]
    assert 'swap' in names
    assert names.count('h') == 14
    assert names.count('x') == 13

def test_swap_with_measure_and_measure_on_third_qubit_with_gate_before_and_after_on_swap_qubit_29_s1_43():
    qc = QuantumCircuit(3, 3)
    qc.x(2)
    qc.swap(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    out_dag, out_circ = _run_pass_s1(qc)
    names = [inst.operation.name for inst in out_circ.data]
    assert 'swap' in names
    assert names.count('h') == 15
    assert names.count('x') == 13

def test_swap_with_measure_and_measure_on_third_qubit_with_gate_before_and_after_on_swap_qubit_30_s1_44():
    qc = QuantumCircuit(3, 3)
    qc.x(2)
    qc.swap(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    out_dag, out_circ = _run_pass_s1(qc)
    names = [inst.operation.name for inst in out_circ.data]
    assert 'swap' in names
    assert names.count('h') == 15
    assert names.count('x') == 14

def test_swap_with_measure_and_measure_on_third_qubit_with_gate_before_and_after_on_swap_qubit_31_s1_45():
    qc = QuantumCircuit(3, 3)
    qc.x(2)
    qc.swap(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    out_dag, out_circ = _run_pass_s1(qc)
    names = [inst.operation.name for inst in out_circ.data]
    assert 'swap' in names
    assert names.count('h') == 15
    assert names.count('x') == 15

def test_swap_with_measure_and_measure_on_third_qubit_with_gate_before_and_after_on_swap_qubit_32_s1_46():
    qc = QuantumCircuit(3, 3)
    qc.x(2)
    qc.swap(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    out_dag, out_circ = _run_pass_s1(qc)
    names = [inst.operation.name for inst in out_circ.data]
    assert 'swap' in names
    assert names.count('h') == 15
    assert names.count('x') == 16

def test_swap_with_measure_and_measure_on_third_qubit_with_gate_before_and_after_on_swap_qubit_33_s1_47():
    qc = QuantumCircuit(3, 3)
    qc.x(2)
    qc.swap(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    out_dag, out_circ = _run_pass_s1(qc)
    names = [inst.operation.name for inst in out_circ.data]
    assert 'swap' in names
    assert names.count('h') == 16
    assert names.count('x') == 16

def test_swap_with_measure_and_measure_on_third_qubit_with_gate_before_and_after_on_swap_qubit_34_s1_48():
    qc = QuantumCircuit(3, 3)
    qc.x(2)
    qc.swap(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    out_dag, out_circ = _run_pass_s1(qc)
    names = [inst.operation.name for inst in out_circ.data]
    assert 'swap' in names
    assert names.count('h') == 17
    assert names.count('x') == 16

def test_swap_with_measure_and_measure_on_third_qubit_with_gate_before_and_after_on_swap_qubit_35_s1_49():
    qc = QuantumCircuit(3, 3)
    qc.x(2)
    qc.swap(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    out_dag, out_circ = _run_pass_s1(qc)
    names = [inst.operation.name for inst in out_circ.data]
    assert 'swap' in names
    assert names.count('h') == 18
    assert names.count('x') == 16

def test_swap_with_measure_and_measure_on_third_qubit_with_gate_before_and_after_on_swap_qubit_36_s1_50():
    qc = QuantumCircuit(3, 3)
    qc.x(2)
    qc.swap(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    out_dag, out_circ = _run_pass_s1(qc)
    names = [inst.operation.name for inst in out_circ.data]
    assert 'swap' in names
    assert names.count('h') == 18
    assert names.count('x') == 17

def test_swap_with_measure_and_measure_on_third_qubit_with_gate_before_and_after_on_swap_qubit_37_s1_51():
    qc = QuantumCircuit(3, 3)
    qc.x(2)
    qc.swap(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    out_dag, out_circ = _run_pass_s1(qc)
    names = [inst.operation.name for inst in out_circ.data]
    assert 'swap' in names
    assert names.count('h') == 18
    assert names.count('x') == 18

def test_swap_with_measure_and_measure_on_third_qubit_with_gate_before_and_after_on_swap_qubit_38_s1_52():
    qc = QuantumCircuit(3, 3)
    qc.x(2)
    qc.swap(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    out_dag, out_circ = _run_pass_s1(qc)
    names = [inst.operation.name for inst in out_circ.data]
    assert 'swap' in names
    assert names.count('h') == 18
    assert names.count('x') == 19

def test_swap_with_measure_and_measure_on_third_qubit_with_gate_before_and_after_on_swap_qubit_39_s1_53():
    qc = QuantumCircuit(3, 3)
    qc.x(2)
    qc.swap(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    out_dag, out_circ = _run_pass_s1(qc)
    names = [inst.operation.name for inst in out_circ.data]
    assert 'swap' in names
    assert names.count('h') == 19
    assert names.count('x') == 19

def test_swap_with_measure_and_measure_on_third_qubit_with_gate_before_and_after_on_swap_qubit_40_s1_54():
    qc = QuantumCircuit(3, 3)
    qc.x(2)
    qc.swap(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    out_dag, out_circ = _run_pass_s1(qc)
    names = [inst.operation.name for inst in out_circ.data]
    assert 'swap' in names
    assert names.count('h') == 20
    assert names.count('x') == 19

def test_swap_with_measure_and_measure_on_third_qubit_with_gate_before_and_after_on_swap_qubit_41_s1_55():
    qc = QuantumCircuit(3, 3)
    qc.x(2)
    qc.swap(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    out_dag, out_circ = _run_pass_s1(qc)
    names = [inst.operation.name for inst in out_circ.data]
    assert 'swap' in names
    assert names.count('h') == 21
    assert names.count('x') == 19

def test_swap_with_measure_and_measure_on_third_qubit_with_gate_before_and_after_on_swap_qubit_42_s1_56():
    qc = QuantumCircuit(3, 3)
    qc.x(2)
    qc.swap(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    out_dag, out_circ = _run_pass_s1(qc)
    names = [inst.operation.name for inst in out_circ.data]
    assert 'swap' in names
    assert names.count('h') == 21
    assert names.count('x') == 20

def test_swap_with_measure_and_measure_on_third_qubit_with_gate_before_and_after_on_swap_qubit_43_s1_57():
    qc = QuantumCircuit(3, 3)
    qc.x(2)
    qc.swap(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    out_dag, out_circ = _run_pass_s1(qc)
    names = [inst.operation.name for inst in out_circ.data]
    assert 'swap' in names
    assert names.count('h') == 21
    assert names.count('x') == 21

def test_swap_with_measure_and_measure_on_third_qubit_with_gate_before_and_after_on_swap_qubit_44_s1_58():
    qc = QuantumCircuit(3, 3)
    qc.x(2)
    qc.swap(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    qc.measure(2, 2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.x(0)
    qc.x(1)
    qc.x(2)
    out_dag, out_circ = _run_pass_s1(qc)
    names = [inst.operation.name for inst in out_circ.data]
    assert 'swap' in names
    assert names.count('h') == 21
    assert names.count('x') == 22
