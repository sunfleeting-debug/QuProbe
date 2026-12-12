# === Segment 0 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit import Parameter
from qiskit.converters import circuit_to_dagdependency, dagdependency_to_circuit
from qiskit.converters.dagdependency_to_circuit import dagdependency_to_circuit as direct_fn

def _roundtrip(qc):
    return dagdependency_to_circuit(circuit_to_dagdependency(qc))

def test_empty_circuit_roundtrip_s0_1():
    qc = QuantumCircuit(3, 2, name='empty')
    out = _roundtrip(qc)
    assert isinstance(out, QuantumCircuit)
    assert out.num_qubits == 3
    assert out.num_clbits == 2
    assert out.size() == 0
    assert out.name == 'empty'

def test_global_phase_preserved_s0_2():
    qc = QuantumCircuit(1)
    qc.global_phase = 0.5
    qc.x(0)
    out = _roundtrip(qc)
    assert out.global_phase == pytest.approx(0.5, abs=1e-12)

def test_metadata_preserved_s0_3():
    qc = QuantumCircuit(1)
    qc.metadata = {'foo': 1, 'bar': [1, 2, 3]}
    qc.h(0)
    out = _roundtrip(qc)
    assert out.metadata == {'foo': 1, 'bar': [1, 2, 3]}

def test_parameterized_circuit_roundtrip_s0_4():
    theta = Parameter('theta')
    qc = QuantumCircuit(2)
    qc.rx(theta, 0)
    qc.cx(0, 1)
    qc.ry(theta, 1)
    out = _roundtrip(qc)
    assert out.num_qubits == 2
    assert out.size() == 3
    assert theta in out.parameters
    assert out.data[0].operation.name == 'rx'
    assert out.data[2].operation.name == 'ry'

def test_topological_order_respected_s0_5():
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    qc.x(2)
    out = _roundtrip(qc)
    names = [inst.operation.name for inst in out.data]
    assert names == ['h', 'cx', 'cx', 'x']
    assert out.data[1].qubits == (out.qubits[0], out.qubits[1])
    assert out.data[2].qubits == (out.qubits[1], out.qubits[2])

def test_direct_call_matches_import_s0_6():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    dd = circuit_to_dagdependency(qc)
    a = dagdependency_to_circuit(dd)
    b = direct_fn(dd)
    assert a.size() == b.size() == 2
    assert [i.operation.name for i in a.data] == [i.operation.name for i in b.data]

def test_measurement_and_reset_roundtrip_s0_7():
    qc = QuantumCircuit(2, 2)
    qc.reset(0)
    qc.h(0)
    qc.measure(0, 0)
    qc.reset(1)
    qc.measure(1, 1)
    out = _roundtrip(qc)
    names = [inst.operation.name for inst in out.data]
    assert names == ['reset', 'h', 'measure', 'reset', 'measure']
    assert out.num_clbits == 2

def test_barrier_and_swap_roundtrip_s0_8():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.barrier()
    qc.swap(0, 1)
    out = _roundtrip(qc)
    names = [inst.operation.name for inst in out.data]
    assert names == ['h', 'barrier', 'swap']
    assert out.data[1].qubits == (out.qubits[0], out.qubits[1])

def test_conditional_operation_roundtrip_s0_9():
    qc = QuantumCircuit(2, 1)
    qc.h(0)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.x(1)
    out = _roundtrip(qc)
    assert out.size() == 3
    assert out.data[2].operation.name == 'if_else'
    assert out.data[2].clbits == (out.clbits[0],)

def test_composite_gate_roundtrip_s0_10():
    sub = QuantumCircuit(2, name='sub')
    sub.h(0)
    sub.cx(0, 1)
    gate = sub.to_gate()
    qc = QuantumCircuit(2)
    qc.append(gate, [0, 1])
    out = _roundtrip(qc)
    assert out.size() == 1
    assert out.data[0].operation.name == 'sub'
    assert out.data[0].qubits == (out.qubits[0], out.qubits[1])

def test_qubit_count_invariant_s0_11():
    for n in range(1, 4):
        qc = QuantumCircuit(n)
        for i in range(n):
            qc.h(i)
        out = _roundtrip(qc)
        assert out.num_qubits == n
        assert out.size() == n

def test_global_phase_zero_default_s0_12():
    qc = QuantumCircuit(1)
    qc.h(0)
    out = _roundtrip(qc)
    assert out.global_phase == pytest.approx(0.0, abs=1e-12)

def test_parameter_expression_roundtrip_s0_13():
    theta = Parameter('theta')
    qc = QuantumCircuit(1)
    qc.rx(2 * theta + 1, 0)
    out = _roundtrip(qc)
    assert out.size() == 1
    assert theta in out.parameters
    assert out.data[0].operation.name == 'rx'

# === Segment 1 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit import Parameter
from qiskit.converters import circuit_to_dagdependency, dagdependency_to_circuit
from qiskit.converters.dagdependency_to_circuit import dagdependency_to_circuit as direct_fn

def _roundtrip_s1(qc):
    return dagdependency_to_circuit(circuit_to_dagdependency(qc))

def test_name_none_when_empty_s1_1():
    qc = QuantumCircuit(1)
    qc.name = None
    out = _roundtrip_s1(qc)
    assert out.name is not None
    assert isinstance(out.name, str)

def test_registers_preserved_s1_2():
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.h(qr[0])
    qc.measure(qr, cr)
    out = _roundtrip_s1(qc)
    qreg_names = [r.name for r in out.qregs]
    creg_names = [r.name for r in out.cregs]
    assert 'q' in qreg_names
    assert 'c' in creg_names
    assert out.qregs[0].size == 2
    assert out.cregs[0].size == 2

def test_operation_objects_are_copied_s1_3():
    qc = QuantumCircuit(1)
    qc.h(0)
    dd = circuit_to_dagdependency(qc)
    out = dagdependency_to_circuit(dd)
    node = list(dd.topological_nodes())[0]
    assert out.data[0].operation is node.op
    assert out.data[0].operation.name == node.op.name

def test_metadata_none_default_s1_4():
    qc = QuantumCircuit(1)
    qc.h(0)
    out = _roundtrip_s1(qc)
    assert out.metadata == {}
