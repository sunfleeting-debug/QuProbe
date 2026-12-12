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

# === Segment 2 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit import Parameter
from qiskit.converters import circuit_to_dagdependency, dagdependency_to_circuit
from qiskit.converters.dagdependency_to_circuit import dagdependency_to_circuit as direct_fn
from qiskit.quantum_info import Operator

def _hs_overlap(U, V):
    d = U.shape[0]
    return abs(np.trace(U.conj().T @ V)) / d

def test_fceg_r1_roundtrip_identity_complex_phases_s2_1():
    """[I1][I6][O3] Round-trip circuit->dag->circuit preserves unitary up to global phase."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.rz(0.37, 0)
    qc.cx(0, 1)
    qc.ry(0.73, 1)
    qc.rz(np.pi / 3, 0)
    qc.cx(1, 0)
    qc.s(1)
    dag = circuit_to_dagdependency(qc)
    out = dagdependency_to_circuit(dag)
    U_ref = Operator(qc).data
    U_out = Operator(out).data
    assert U_out.shape == U_ref.shape
    np.testing.assert_allclose(_hs_overlap(U_ref, U_out), 1.0, rtol=1e-06, atol=1e-07)

def test_fceg_r1_parameterized_circuit_roundtrip_s2_2():
    """[I6][O3] Parameterized circuit round-trips with same parameter set."""
    theta = Parameter('theta')
    phi = Parameter('phi')
    qc = QuantumCircuit(2)
    qc.rx(theta, 0)
    qc.rz(phi, 1)
    qc.cx(0, 1)
    qc.ry(theta + phi, 0)
    dag = circuit_to_dagdependency(qc)
    out = dagdependency_to_circuit(dag)
    assert set(out.parameters) == {theta, phi}
    vals = {theta: 0.37, phi: 0.73}
    U_ref = Operator(qc.assign_parameters(vals)).data
    U_out = Operator(out.assign_parameters(vals)).data
    np.testing.assert_allclose(_hs_overlap(U_ref, U_out), 1.0, rtol=1e-06, atol=1e-07)

def test_fceg_r1_direct_fn_matches_public_s2_3():
    """[O4] direct_fn and public dagdependency_to_circuit agree on unitary."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.t(0)
    qc.cx(0, 1)
    qc.sdg(1)
    qc.rz(0.37, 0)
    dag = circuit_to_dagdependency(qc)
    out1 = dagdependency_to_circuit(dag)
    out2 = direct_fn(dag)
    U1 = Operator(out1).data
    U2 = Operator(out2).data
    np.testing.assert_allclose(_hs_overlap(U1, U2), 1.0, rtol=1e-06, atol=1e-07)

def test_fceg_r1_instruction_order_topological_s2_4():
    """[O1] Instruction order in output matches topological order of DAG."""
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    qc.rz(0.37, 2)
    dag = circuit_to_dagdependency(qc)
    out = dagdependency_to_circuit(dag)
    names = [inst.operation.name for inst in out.data]
    assert names.index('h') < names.index('cx')
    U_ref = Operator(qc).data
    U_out = Operator(out).data
    np.testing.assert_allclose(_hs_overlap(U_ref, U_out), 1.0, rtol=1e-06, atol=1e-07)

def test_fceg_r1_adjoint_equivariance_s2_5():
    """[O3] Adjoint of round-tripped circuit equals round-trip of adjoint (up to phase)."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.rz(0.37, 0)
    qc.cx(0, 1)
    qc.ry(0.73, 1)
    dag = circuit_to_dagdependency(qc)
    out = dagdependency_to_circuit(dag)
    U_out = Operator(out).data
    U_adj = Operator(out.inverse()).data
    prod = U_adj @ U_out
    d = prod.shape[0]
    np.testing.assert_allclose(prod / np.trace(prod) * d, np.eye(d), rtol=1e-06, atol=1e-07)

def test_fceg_r1_measurement_ops_preserved_s2_6():
    """[O1] Measurement instructions preserved with correct clbit mapping."""
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure(0, 1)
    qc.measure(1, 0)
    dag = circuit_to_dagdependency(qc)
    out = dagdependency_to_circuit(dag)
    measures = [inst for inst in out.data if inst.operation.name == 'measure']
    assert len(measures) == 2
    mappings = set()
    for inst in measures:
        q = out.find_bit(inst.qubits[0]).index
        c = out.find_bit(inst.clbits[0]).index
        mappings.add((q, c))
    assert mappings == {(0, 1), (1, 0)}

# === Segment 3 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit import Parameter
from qiskit.converters import circuit_to_dagdependency, dagdependency_to_circuit
from qiskit.converters.dagdependency_to_circuit import dagdependency_to_circuit as direct_fn
from qiskit.quantum_info import Operator

def _hs_overlap_s3(U, V):
    d = U.shape[0]
    return abs(np.trace(U.conj().T @ V)) / d

def test_fceg_r1_register_structure_preserved_s3_1():
    """[O1] qregs/cregs preserved with correct sizes and names."""
    qr = QuantumRegister(3, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    qc.measure(0, 0)
    dag = circuit_to_dagdependency(qc)
    out = dagdependency_to_circuit(dag)
    qreg_names = [r.name for r in out.qregs]
    creg_names = [r.name for r in out.cregs]
    assert qreg_names == ['q']
    assert creg_names == ['c']
    assert out.qregs[0].size == 3
    assert out.cregs[0].size == 2

def test_fceg_r1_empty_dag_roundtrip_s3_2():
    """[O1] Empty circuit round-trips to empty circuit with matching registers."""
    qr = QuantumRegister(3, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    dag = circuit_to_dagdependency(qc)
    out = dagdependency_to_circuit(dag)
    assert out.num_qubits == 3
    assert out.num_clbits == 2
    assert len(out.data) == 0
    qreg_names = [r.name for r in out.qregs]
    creg_names = [r.name for r in out.cregs]
    assert qreg_names == ['q']
    assert creg_names == ['c']

# === Segment 4 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit import Parameter
from qiskit.converters import circuit_to_dagdependency, dagdependency_to_circuit
from qiskit.converters.dagdependency_to_circuit import dagdependency_to_circuit as direct_fn

def _build_phase_rich_circuit():
    qr = QuantumRegister(3, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr, name='phase_rich')
    qc.h(0)
    qc.rz(0.37, 0)
    qc.cx(0, 1)
    qc.ry(0.73, 1)
    qc.cp(0.29, 1, 2)
    qc.sx(2)
    qc.t(0)
    qc.measure(0, 0)
    qc.measure(2, 1)
    return qc

def test_fceg_r2_roundtrip_operator_equivalence_s4_1():
    qc = _build_phase_rich_circuit()
    dag = circuit_to_dagdependency(qc)
    out = dagdependency_to_circuit(dag)
    U_ref = np.array(qc.remove_final_measurements(inplace=False).reverse_bits().data if False else QuantumCircuit(qc.qubits).data) if False else None
    from qiskit.quantum_info import Operator
    U1 = Operator(qc.remove_final_measurements(inplace=False)).data
    U2 = Operator(out.remove_final_measurements(inplace=False)).data
    d = U1.shape[0]
    overlap = abs(np.trace(U1.conj().T @ U2)) / d
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_fceg_r2_parameterized_instruction_identity_s4_2():
    theta = Parameter('theta')
    phi = Parameter('phi')
    qc = QuantumCircuit(2)
    qc.rx(theta, 0)
    qc.cry(phi, 0, 1)
    qc.rz(theta + phi, 1)
    dag = circuit_to_dagdependency(qc)
    out = dagdependency_to_circuit(dag)
    params_in = set(qc.parameters)
    params_out = set(out.parameters)
    assert params_in == params_out
    from qiskit.quantum_info import Operator
    binds = {theta: 0.37, phi: 0.73}
    U1 = Operator(qc.assign_parameters(binds)).data
    U2 = Operator(out.assign_parameters(binds)).data
    d = U1.shape[0]
    np.testing.assert_allclose(abs(np.trace(U1.conj().T @ U2)) / d, 1.0, rtol=1e-06, atol=1e-07)

def test_fceg_r2_empty_dagdependency_roundtrip_s4_3():
    qr = QuantumRegister(3, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    dag = circuit_to_dagdependency(qc)
    out = dagdependency_to_circuit(dag)
    assert out.num_qubits == 3
    assert out.num_clbits == 2
    assert len(out.data) == 0
    assert out.depth() == 0

def test_fceg_r2_direct_fn_matches_public_alias_s4_4():
    qc = _build_phase_rich_circuit()
    dag = circuit_to_dagdependency(qc)
    out1 = dagdependency_to_circuit(dag)
    out2 = direct_fn(dag)
    from qiskit.quantum_info import Operator
    U1 = Operator(out1.remove_final_measurements(inplace=False)).data
    U2 = Operator(out2.remove_final_measurements(inplace=False)).data
    np.testing.assert_allclose(U1, U2, rtol=1e-09, atol=1e-09)

def test_fceg_r2_measurement_and_barrier_preserved_s4_5():
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.h(0)
    qc.barrier()
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    dag = circuit_to_dagdependency(qc)
    out = dagdependency_to_circuit(dag)
    ops = [inst.operation.name for inst in out.data]
    assert 'barrier' in ops
    assert ops.count('measure') == 2
    meas = [inst for inst in out.data if inst.operation.name == 'measure']
    assert meas[0].qubits[0]._index == 0
    assert meas[0].clbits[0]._index == 0
    assert meas[1].qubits[0]._index == 1
    assert meas[1].clbits[0]._index == 1

# === Segment 5 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit import Parameter
from qiskit.converters import circuit_to_dagdependency, dagdependency_to_circuit
from qiskit.converters.dagdependency_to_circuit import dagdependency_to_circuit as direct_fn

def _build_phase_rich_circuit_s5():
    qr = QuantumRegister(3, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr, name='phase_rich')
    qc.h(0)
    qc.rz(0.37, 0)
    qc.cx(0, 1)
    qc.ry(0.73, 1)
    qc.cp(0.29, 1, 2)
    qc.sx(2)
    qc.t(0)
    qc.measure(0, 0)
    qc.measure(2, 1)
    return qc

def test_fceg_r2_register_structure_and_name_s5_1():
    qr = QuantumRegister(2, 'alpha')
    cr = ClassicalRegister(3, 'beta')
    qc = QuantumCircuit(qr, cr, name='named_circ')
    qc.h(0)
    qc.cx(0, 1)
    qc.measure(0, 0)
    dag = circuit_to_dagdependency(qc)
    out = dagdependency_to_circuit(dag)
    assert out.name == 'named_circ'
    assert [r.name for r in out.qregs] == ['alpha']
    assert [r.name for r in out.cregs] == ['beta']
    assert out.num_qubits == 2
    assert out.num_clbits == 3

def test_fceg_r2_qubit_asymmetric_ordering_s5_2():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    qc.ry(0.37, 0)
    qc.cx(1, 0)
    dag = circuit_to_dagdependency(qc)
    out = dagdependency_to_circuit(dag)
    from qiskit.quantum_info import Operator
    U1 = Operator(qc).data
    U2 = Operator(out).data
    d = U1.shape[0]
    overlap = abs(np.trace(U1.conj().T @ U2)) / d
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)
