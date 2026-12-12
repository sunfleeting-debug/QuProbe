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
from qiskit.quantum_info import Operator, Statevector, Pauli

def _hs_overlap(U, V):
    d = U.shape[0]
    return abs(np.trace(U.conj().T @ V)) / d

def test_qsc_r1_roundtrip_preserves_unitary_complex_phase_s2_1():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.rz(0.37, 0)
    qc.ry(0.73, 1)
    qc.cx(0, 1)
    qc.t(0)
    qc.s(1)
    qc.rx(0.19, 0)
    qc.cp(0.41, 0, 1)
    U_ref = Operator(qc).data
    dag = circuit_to_dagdependency(qc)
    qc2 = dagdependency_to_circuit(dag)
    U_out = Operator(qc2).data
    assert U_out.shape == U_ref.shape
    np.testing.assert_allclose(_hs_overlap(U_ref, U_out), 1.0, rtol=1e-09, atol=1e-09)

def test_qsc_r1_roundtrip_exact_matrix_3q_s2_2():
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    qc.rz(0.37, 2)
    qc.ry(0.73, 0)
    qc.ccx(0, 1, 2)
    qc.swap(0, 2)
    U_ref = Operator(qc).data
    dag = circuit_to_dagdependency(qc)
    qc2 = dagdependency_to_circuit(dag)
    U_out = Operator(qc2).data
    np.testing.assert_allclose(_hs_overlap(U_ref, U_out), 1.0, rtol=1e-09, atol=1e-09)
    phase = np.trace(U_ref.conj().T @ U_out) / U_ref.shape[0]
    np.testing.assert_allclose(U_out, phase * U_ref, rtol=1e-08, atol=1e-09)

def test_qsc_r1_metadata_name_global_phase_preserved_s2_3():
    qc = QuantumCircuit(2, name='mycirc')
    qc.h(0)
    qc.cx(0, 1)
    qc.global_phase = 0.37
    qc.metadata = {'key': 'value', 'num': 42}
    dag = circuit_to_dagdependency(qc)
    qc2 = dagdependency_to_circuit(dag)
    assert qc2.name == 'mycirc'
    assert qc2.global_phase == 0.37
    assert qc2.metadata == {'key': 'value', 'num': 42}

def test_qsc_r1_registers_preserved_s2_4():
    qr = QuantumRegister(3, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr)
    qc.h(0)
    qc.measure(0, 0)
    qc.measure(1, 1)
    dag = circuit_to_dagdependency(qc)
    qc2 = dagdependency_to_circuit(dag)
    assert len(qc2.qregs) == 1
    assert len(qc2.cregs) == 1
    assert qc2.qregs[0].name == 'q'
    assert qc2.qregs[0].size == 3
    assert qc2.cregs[0].name == 'c'
    assert qc2.cregs[0].size == 2
    assert qc2.num_qubits == 3
    assert qc2.num_clbits == 2

def test_qsc_r1_empty_circuit_s2_5():
    qc = QuantumCircuit(3, 2)
    dag = circuit_to_dagdependency(qc)
    qc2 = dagdependency_to_circuit(dag)
    assert qc2.num_qubits == 3
    assert qc2.num_clbits == 2
    assert len(qc2.data) == 0
    assert qc2.depth() == 0

def test_qsc_r1_measurements_preserved_s2_6():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure(0, 1)
    qc.measure(1, 0)
    dag = circuit_to_dagdependency(qc)
    qc2 = dagdependency_to_circuit(dag)
    measures = [inst for inst in qc2.data if inst.operation.name == 'measure']
    assert len(measures) == 2
    mapping = {}
    for inst in measures:
        q_idx = qc2.find_bit(inst.qubits[0]).index
        c_idx = qc2.find_bit(inst.clbits[0]).index
        mapping[q_idx] = c_idx
    assert mapping == {0: 1, 1: 0}

def test_qsc_r1_parameterized_circuit_s2_7():
    theta = Parameter('theta')
    phi = Parameter('phi')
    qc = QuantumCircuit(2)
    qc.rz(theta, 0)
    qc.ry(phi, 1)
    qc.cx(0, 1)
    dag = circuit_to_dagdependency(qc)
    qc2 = dagdependency_to_circuit(dag)
    params = qc2.parameters
    assert params == {theta, phi}
    bound = qc2.assign_parameters({theta: 0.37, phi: 0.73})
    ref = qc.assign_parameters({theta: 0.37, phi: 0.73})
    np.testing.assert_allclose(_hs_overlap(Operator(ref).data, Operator(bound).data), 1.0, rtol=1e-09, atol=1e-09)

def test_qsc_r1_direct_fn_import_equivalence_s2_8():
    assert direct_fn is dagdependency_to_circuit

def test_qsc_r1_roundtrip_idempotent_s2_9():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.rz(0.37, 0)
    qc.cx(0, 1)
    qc.t(1)
    dag1 = circuit_to_dagdependency(qc)
    qc1 = dagdependency_to_circuit(dag1)
    dag2 = circuit_to_dagdependency(qc1)
    qc2 = dagdependency_to_circuit(dag2)
    U0 = Operator(qc).data
    U1 = Operator(qc1).data
    U2 = Operator(qc2).data
    np.testing.assert_allclose(_hs_overlap(U0, U1), 1.0, rtol=1e-09, atol=1e-09)
    np.testing.assert_allclose(_hs_overlap(U1, U2), 1.0, rtol=1e-09, atol=1e-09)

def test_qsc_r1_adjoint_equivariance_s2_10():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.rz(0.37, 0)
    qc.cx(0, 1)
    qc.s(1)
    dag = circuit_to_dagdependency(qc)
    qc2 = dagdependency_to_circuit(dag)
    U = Operator(qc).data
    U2 = Operator(qc2).data
    np.testing.assert_allclose(_hs_overlap(U.conj().T, U2.conj().T), 1.0, rtol=1e-09, atol=1e-09)

def test_qsc_r1_pauli_transfer_heisenberg_s2_11():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.rz(0.37, 0)
    qc.ry(0.73, 1)
    qc.cx(0, 1)
    qc.t(0)
    dag = circuit_to_dagdependency(qc)
    qc2 = dagdependency_to_circuit(dag)
    U = Operator(qc).data
    U2 = Operator(qc2).data
    d = U.shape[0]
    for p_str, q_str in [('IX', 'XY'), ('ZI', 'YZ'), ('XX', 'YY'), ('IY', 'XI')]:
        P = Pauli(p_str).to_matrix()
        Q = Pauli(q_str).to_matrix()
        val_ref = np.real(np.trace(U.conj().T @ P @ U @ Q)) / d
        val_out = np.real(np.trace(U2.conj().T @ P @ U2 @ Q)) / d
        np.testing.assert_allclose(val_out, val_ref, rtol=1e-08, atol=1e-09)

def test_qsc_r1_odd_y_pauli_observable_s2_12():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.rz(0.37, 0)
    qc.cx(0, 1)
    qc.s(1)
    dag = circuit_to_dagdependency(qc)
    qc2 = dagdependency_to_circuit(dag)
    sv = Statevector.from_instruction(qc)
    sv2 = Statevector.from_instruction(qc2)
    for p_str in ['IY', 'YI', 'YY']:
        P = Pauli(p_str)
        e1 = np.real(sv.expectation_value(P))
        e2 = np.real(sv2.expectation_value(P))
        np.testing.assert_allclose(e2, e1, rtol=1e-08, atol=1e-09)

def test_qsc_r1_asymmetric_2q_gate_s2_13():
    qc = QuantumCircuit(2)
    qc.crz(0.37, 0, 1)
    qc.cu(0.19, 0.41, 0.73, 0.11, 0, 1)
    dag = circuit_to_dagdependency(qc)
    qc2 = dagdependency_to_circuit(dag)
    U = Operator(qc).data
    U2 = Operator(qc2).data
    phase = np.trace(U.conj().T @ U2) / U.shape[0]
    np.testing.assert_allclose(U2, phase * U, rtol=1e-08, atol=1e-09)

def test_qsc_r1_barrier_preserved_s2_14():
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.barrier()
    qc.cx(0, 1)
    qc.barrier([0, 2])
    dag = circuit_to_dagdependency(qc)
    qc2 = dagdependency_to_circuit(dag)
    barriers = [inst for inst in qc2.data if inst.operation.name == 'barrier']
    assert len(barriers) == 2
    assert len(barriers[0].qubits) == 3
    q_indices = sorted((qc2.find_bit(q).index for q in barriers[1].qubits))
    assert q_indices == [0, 2]

def test_qsc_r1_instruction_copy_independence_s2_15():
    qc = QuantumCircuit(1)
    qc.rz(0.37, 0)
    dag = circuit_to_dagdependency(qc)
    qc2 = dagdependency_to_circuit(dag)
    dag_op = list(dag.topological_nodes())[0].op
    circ_op = qc2.data[0].operation
    assert circ_op is not dag_op
    np.testing.assert_allclose(float(circ_op.params[0]), 0.37, rtol=1e-12)

def test_qsc_r1_global_phase_zero_default_s2_16():
    qc = QuantumCircuit(1)
    qc.h(0)
    dag = circuit_to_dagdependency(qc)
    qc2 = dagdependency_to_circuit(dag)
    assert qc2.global_phase == 0.0

def test_qsc_r1_metadata_dict_preserved_s2_17():
    qc = QuantumCircuit(1)
    qc.h(0)
    qc.metadata = {'a': 1, 'b': [1, 2, 3], 'c': {'nested': True}}
    dag = circuit_to_dagdependency(qc)
    qc2 = dagdependency_to_circuit(dag)
    assert qc2.metadata == {'a': 1, 'b': [1, 2, 3], 'c': {'nested': True}}

def test_qsc_r1_roundtrip_3q_complex_phase_s2_18():
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.rz(0.37, 0)
    qc.ry(0.73, 1)
    qc.rx(0.19, 2)
    qc.cx(0, 1)
    qc.cx(1, 2)
    qc.cp(0.41, 0, 2)
    qc.t(0)
    qc.s(1)
    qc.tdg(2)
    dag = circuit_to_dagdependency(qc)
    qc2 = dagdependency_to_circuit(dag)
    U = Operator(qc).data
    U2 = Operator(qc2).data
    phase = np.trace(U.conj().T @ U2) / U.shape[0]
    np.testing.assert_allclose(U2, phase * U, rtol=1e-08, atol=1e-09)

def test_qsc_r1_roundtrip_with_measure_and_reset_s2_19():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.reset(0)
    qc.cx(0, 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    dag = circuit_to_dagdependency(qc)
    qc2 = dagdependency_to_circuit(dag)
    names = [inst.operation.name for inst in qc2.data]
    assert 'reset' in names
    assert names.count('measure') == 2
    assert 'h' in names
    assert 'cx' in names

def test_qsc_r1_roundtrip_swap_and_ccx_s2_20():
    qc = QuantumCircuit(3)
    qc.swap(0, 2)
    qc.ccx(0, 1, 2)
    qc.cswap(0, 1, 2)
    dag = circuit_to_dagdependency(qc)
    qc2 = dagdependency_to_circuit(dag)
    U = Operator(qc).data
    U2 = Operator(qc2).data
    phase = np.trace(U.conj().T @ U2) / U.shape[0]
    np.testing.assert_allclose(U2, phase * U, rtol=1e-08, atol=1e-09)

def test_qsc_r1_roundtrip_1q_general_unitary_s2_21():
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    qc = QuantumCircuit(1)
    qc.unitary(U, [0])
    dag = circuit_to_dagdependency(qc)
    qc2 = dagdependency_to_circuit(dag)
    U_out = Operator(qc2).data
    phase = np.trace(U.conj().T @ U_out) / U.shape[0]
    np.testing.assert_allclose(U_out, phase * U, rtol=1e-08, atol=1e-09)

def test_qsc_r1_roundtrip_2q_general_unitary_s2_22():
    rng = np.random.default_rng(7)
    Z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    qc = QuantumCircuit(2)
    qc.unitary(U, [0, 1])
    dag = circuit_to_dagdependency(qc)
    qc2 = dagdependency_to_circuit(dag)
    U_out = Operator(qc2).data
    phase = np.trace(U.conj().T @ U_out) / U.shape[0]
    np.testing.assert_allclose(U_out, phase * U, rtol=1e-08, atol=1e-09)

def test_qsc_r1_roundtrip_global_phase_affects_unitary_s2_23():
    qc = QuantumCircuit(1)
    qc.h(0)
    qc.global_phase = 0.37
    dag = circuit_to_dagdependency(qc)
    qc2 = dagdependency_to_circuit(dag)
    U = Operator(qc).data
    U2 = Operator(qc2).data
    np.testing.assert_allclose(U2, U, rtol=1e-09, atol=1e-09)

def test_qsc_r1_roundtrip_phase_gate_exact_s2_24():
    qc = QuantumCircuit(1)
    qc.p(0.37, 0)
    dag = circuit_to_dagdependency(qc)
    qc2 = dagdependency_to_circuit(dag)
    U = Operator(qc).data
    U2 = Operator(qc2).data
    np.testing.assert_allclose(U2, U, rtol=1e-09, atol=1e-09)
    np.testing.assert_allclose(U2[1, 1], np.exp(1j * 0.37), rtol=1e-09, atol=1e-09)

def test_qsc_r1_roundtrip_rz_exact_s2_25():
    qc = QuantumCircuit(1)
    qc.rz(0.73, 0)
    dag = circuit_to_dagdependency(qc)
    qc2 = dagdependency_to_circuit(dag)
    U = Operator(qc).data
    U2 = Operator(qc2).data
    np.testing.assert_allclose(U2, U, rtol=1e-09, atol=1e-09)
    np.testing.assert_allclose(U2[0, 0], np.exp(-1j * 0.73 / 2), rtol=1e-09, atol=1e-09)
    np.testing.assert_allclose(U2[1, 1], np.exp(1j * 0.73 / 2), rtol=1e-09, atol=1e-09)

def test_qsc_r1_roundtrip_u_gate_exact_s2_26():
    qc = QuantumCircuit(1)
    qc.u(0.37, 0.73, 0.19, 0)
    dag = circuit_to_dagdependency(qc)
    qc2 = dagdependency_to_circuit(dag)
    U = Operator(qc).data
    U2 = Operator(qc2).data
    np.testing.assert_allclose(U2, U, rtol=1e-09, atol=1e-09)

def test_qsc_r1_roundtrip_cp_gate_exact_s2_27():
    qc = QuantumCircuit(2)
    qc.cp(0.41, 0, 1)
    dag = circuit_to_dagdependency(qc)
    qc2 = dagdependency_to_circuit(dag)
    U = Operator(qc).data
    U2 = Operator(qc2).data
    np.testing.assert_allclose(U2, U, rtol=1e-09, atol=1e-09)
    np.testing.assert_allclose(U2[3, 3], np.exp(1j * 0.41), rtol=1e-09, atol=1e-09)

def test_qsc_r1_roundtrip_crz_gate_exact_s2_28():
    qc = QuantumCircuit(2)
    qc.crz(0.37, 0, 1)
    dag = circuit_to_dagdependency(qc)
    qc2 = dagdependency_to_circuit(dag)
    U = Operator(qc).data
    U2 = Operator(qc2).data
    np.testing.assert_allclose(U2, U, rtol=1e-09, atol=1e-09)

def test_qsc_r1_roundtrip_cu_gate_exact_s2_29():
    qc = QuantumCircuit(2)
    qc.cu(0.19, 0.41, 0.73, 0.11, 0, 1)
    dag = circuit_to_dagdependency(qc)
    qc2 = dagdependency_to_circuit(dag)
    U = Operator(qc).data
    U2 = Operator(qc2).data
    np.testing.assert_allclose(U2, U, rtol=1e-09, atol=1e-09)

def test_qsc_r1_roundtrip_rxx_ryy_rzz_s2_30():
    qc = QuantumCircuit(2)
    qc.rxx(0.37, 0, 1)
    qc.ryy(0.73, 0, 1)
    qc.rzz(0.19, 0, 1)
    dag = circuit_to_dagdependency(qc)
    qc2 = dagdependency_to_circuit(dag)
    U = Operator(qc).data
    U2 = Operator(qc2).data
    np.testing.assert_allclose(U2, U, rtol=1e-09, atol=1e-09)

def test_qsc_r1_roundtrip_rzx_s2_31():
    qc = QuantumCircuit(2)
    qc.rzx(0.37, 0, 1)
    dag = circuit_to_dagdependency(qc)
    qc2 = dagdependency_to_circuit(dag)
    U = Operator(qc).data
    U2 = Operator(qc2).data
    np.testing.assert_allclose(U2, U, rtol=1e-09, atol=1e-09)

def test_qsc_r1_roundtrip_dcx_ecr_iswap_s2_32():
    qc = QuantumCircuit(2)
    qc.dcx(0, 1)
    qc.ecr(0, 1)
    qc.iswap(0, 1)
    dag = circuit_to_dagdependency(qc)
    qc2 = dagdependency_to_circuit(dag)
    U = Operator(qc).data
    U2 = Operator(qc2).data
    np.testing.assert_allclose(U2, U, rtol=1e-09, atol=1e-09)

def test_qsc_r1_roundtrip_rccx_rcccx_s2_33():
    qc = QuantumCircuit(4)
    qc.rccx(0, 1, 2)
    qc.rcccx(0, 1, 2, 3)
    dag = circuit_to_dagdependency(qc)
    qc2 = dagdependency_to_circuit(dag)
    U = Operator(qc).data
    U2 = Operator(qc2).data
    np.testing.assert_allclose(U2, U, rtol=1e-09, atol=1e-09)

def test_qsc_r1_roundtrip_mcp_s2_34():
    qc = QuantumCircuit(3)
    qc.mcp(0.37, [0, 1], 2)
    dag = circuit_to_dagdependency(qc)
    qc2 = dagdependency_to_circuit(dag)
    U = Operator(qc).data
    U2 = Operator(qc2).data
    np.testing.assert_allclose(U2, U, rtol=1e-09, atol=1e-09)

def test_qsc_r1_roundtrip_rxx_ryy_rzz_3q_s2_35():
    qc = QuantumCircuit(3)
    qc.rxx(0.37, 0, 1)
    qc.ryy(0.73, 1, 2)
    qc.rzz(0.19, 0, 2)
    dag = circuit_to_dagdependency(qc)
    qc2 = dagdependency_to_circuit(dag)
    U = Operator(qc).data
    U2 = Operator(qc2).data
    np.testing.assert_allclose(U2, U, rtol=1e-09, atol=1e-09)

def test_qsc_r1_roundtrip_state_prep_s2_36():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    qc = QuantumCircuit(1)
    qc.prepare_state(psi, [0])
    dag = circuit_to_dagdependency(qc)
    qc2 = dagdependency_to_circuit(dag)
    U = Operator(qc).data
    U2 = Operator(qc2).data
    np.testing.assert_allclose(U2, U, rtol=1e-09, atol=1e-09)

def test_qsc_r1_roundtrip_2q_entangled_state_prep_s2_37():
    psi = np.zeros(4, dtype=complex)
    psi[0] = 1 / np.sqrt(2)
    psi[3] = np.exp(1j * np.pi / 3) / np.sqrt(2)
    qc = QuantumCircuit(2)
    qc.prepare_state(psi, [0, 1])
    dag = circuit_to_dagdependency(qc)
    qc2 = dagdependency_to_circuit(dag)
    U = Operator(qc).data
    U2 = Operator(qc2).data
    np.testing.assert_allclose(U2, U, rtol=1e-09, atol=1e-09)

# === Segment 3 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit import Parameter
from qiskit.converters import circuit_to_dagdependency, dagdependency_to_circuit
from qiskit.converters.dagdependency_to_circuit import dagdependency_to_circuit as direct_fn
from qiskit.quantum_info import Operator, Statevector

def _hs_overlap_s3(U, V):
    d = U.shape[0]
    return abs(np.trace(U.conj().T @ V)) / d

def test_qsc_r2_direct_fn_matches_import_s3_1():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    dd = circuit_to_dagdependency(qc)
    a = dagdependency_to_circuit(dd)
    b = direct_fn(dd)
    np.testing.assert_allclose(Operator(a).data, Operator(b).data, rtol=1e-12, atol=1e-12)

def test_qsc_r2_global_phase_preserved_s3_2():
    qc = QuantumCircuit(2, name='gp')
    qc.h(0)
    qc.cx(0, 1)
    qc.global_phase = 0.37
    dd = circuit_to_dagdependency(qc)
    out = dagdependency_to_circuit(dd)
    assert out.global_phase == pytest.approx(0.37, abs=1e-12)
    np.testing.assert_allclose(Operator(out).data, Operator(qc).data, rtol=1e-09, atol=1e-09)

def test_qsc_r2_metadata_preserved_s3_3():
    qc = QuantumCircuit(1, name='md')
    qc.x(0)
    qc.metadata = {'key': 'value', 'n': 42}
    dd = circuit_to_dagdependency(qc)
    out = dagdependency_to_circuit(dd)
    assert out.metadata == {'key': 'value', 'n': 42}

def test_qsc_r2_empty_dagdependency_s3_4():
    qc = QuantumCircuit(3, 2, name='empty')
    dd = circuit_to_dagdependency(qc)
    out = dagdependency_to_circuit(dd)
    assert out.num_qubits == 3
    assert out.num_clbits == 2
    assert len(out.data) == 0
    assert out.name == 'empty'

def test_qsc_r2_parameterized_circuit_roundtrip_s3_5():
    theta = Parameter('theta')
    phi = Parameter('phi')
    qc = QuantumCircuit(2, name='param')
    qc.rx(theta, 0)
    qc.rz(phi, 1)
    qc.cx(0, 1)
    dd = circuit_to_dagdependency(qc)
    out = dagdependency_to_circuit(dd)
    assert set(out.parameters) == {theta, phi}
    bound_in = qc.assign_parameters({theta: 0.37, phi: 0.73})
    bound_out = out.assign_parameters({theta: 0.37, phi: 0.73})
    np.testing.assert_allclose(Operator(bound_in).data, Operator(bound_out).data, rtol=1e-09, atol=1e-09)

def test_qsc_r2_phase_rich_circuit_unitary_s3_6():
    qc = QuantumCircuit(2, name='phase_rich')
    qc.h(0)
    qc.rz(0.37, 0)
    qc.ry(0.73, 1)
    qc.cx(0, 1)
    qc.rz(1.13, 1)
    qc.sx(0)
    qc.t(1)
    dd = circuit_to_dagdependency(qc)
    out = dagdependency_to_circuit(dd)
    U_ref = Operator(qc).data
    U_out = Operator(out).data
    np.testing.assert_allclose(_hs_overlap_s3(U_ref, U_out), 1.0, rtol=1e-09, atol=1e-09)
    from qiskit.quantum_info import Pauli
    for p in ['IX', 'IY', 'XY', 'ZZ']:
        P = Pauli(p).to_matrix()
        val_ref = np.real(np.trace(U_ref.conj().T @ P @ U_ref @ P)) / 4
        val_out = np.real(np.trace(U_out.conj().T @ P @ U_out @ P)) / 4
        np.testing.assert_allclose(val_ref, val_out, rtol=1e-09, atol=1e-09)

def test_qsc_r2_action_on_superposition_states_s3_7():
    qc = QuantumCircuit(2, name='superpos')
    qc.h(0)
    qc.cx(0, 1)
    qc.rz(0.37, 0)
    qc.ry(0.73, 1)
    dd = circuit_to_dagdependency(qc)
    out = dagdependency_to_circuit(dd)
    for label in ['00', '01', '10', '11', '+0', '0+', '+i0']:
        try:
            sv = Statevector.from_label(label)
        except Exception:
            continue
        a = sv.evolve(qc)
        b = sv.evolve(out)
        np.testing.assert_allclose(a.data, b.data, rtol=1e-09, atol=1e-09)

def test_qsc_r2_measurement_ops_preserved_s3_8():
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr, name='meas')
    qc.h(0)
    qc.cx(0, 1)
    qc.measure(qr[0], cr[0])
    qc.measure(qr[1], cr[1])
    dd = circuit_to_dagdependency(qc)
    out = dagdependency_to_circuit(dd)
    assert out.num_clbits == 2
    n_meas = sum((1 for inst in out.data if inst.operation.name == 'measure'))
    assert n_meas == 2
    for inst in out.data:
        if inst.operation.name == 'measure':
            assert len(inst.clbits) == 1
            assert len(inst.qubits) == 1

def test_qsc_r2_noncommuting_gate_order_s3_9():
    qc = QuantumCircuit(1, name='order')
    qc.x(0)
    qc.y(0)
    dd = circuit_to_dagdependency(qc)
    out = dagdependency_to_circuit(dd)
    U_ref = Operator(qc).data
    U_out = Operator(out).data
    np.testing.assert_allclose(U_ref, U_out, rtol=1e-09, atol=1e-09)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    np.testing.assert_allclose(U_out, Y @ X, rtol=1e-09, atol=1e-09)

def test_qsc_r2_adjoint_equivariance_s3_10():
    qc = QuantumCircuit(2, name='adj')
    qc.h(0)
    qc.rz(0.37, 0)
    qc.cx(0, 1)
    qc.ry(0.73, 1)
    dd = circuit_to_dagdependency(qc)
    out = dagdependency_to_circuit(dd)
    U = Operator(out).data
    U_dag = Operator(out.inverse()).data
    np.testing.assert_allclose(U_dag, U.conj().T, rtol=1e-09, atol=1e-09)

def test_qsc_r2_roundtrip_dagdependency_equivalence_s3_11():
    qc = QuantumCircuit(3, name='rt_dd')
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    qc.rz(0.37, 2)
    dd1 = circuit_to_dagdependency(qc)
    out = dagdependency_to_circuit(dd1)
    dd2 = circuit_to_dagdependency(out)
    out2 = dagdependency_to_circuit(dd2)
    np.testing.assert_allclose(Operator(out).data, Operator(out2).data, rtol=1e-09, atol=1e-09)

def test_qsc_r2_instruction_copy_independence_s3_12():
    qc = QuantumCircuit(1, name='copy')
    qc.rx(0.37, 0)
    dd = circuit_to_dagdependency(qc)
    out = dagdependency_to_circuit(dd)
    inst = out.data[0]
    orig_param = inst.operation.params[0]
    out2 = dagdependency_to_circuit(dd)
    assert out2.data[0].operation.params[0] == pytest.approx(orig_param, abs=1e-12)

def test_qsc_r2_global_phase_zero_default_s3_13():
    qc = QuantumCircuit(2, name='gp0')
    qc.h(0)
    dd = circuit_to_dagdependency(qc)
    out = dagdependency_to_circuit(dd)
    assert out.global_phase == pytest.approx(0.0, abs=1e-12)

def test_qsc_r2_metadata_empty_dict_s3_14():
    qc = QuantumCircuit(1, name='mde')
    qc.x(0)
    qc.metadata = {}
    dd = circuit_to_dagdependency(qc)
    out = dagdependency_to_circuit(dd)
    assert out.metadata == {}

def test_qsc_r2_three_qubit_ghz_unitary_s3_15():
    qc = QuantumCircuit(3, name='ghz')
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    dd = circuit_to_dagdependency(qc)
    out = dagdependency_to_circuit(dd)
    U_ref = Operator(qc).data
    U_out = Operator(out).data
    np.testing.assert_allclose(_hs_overlap_s3(U_ref, U_out), 1.0, rtol=1e-09, atol=1e-09)
    sv = Statevector.from_label('000').evolve(out)
    expected = np.zeros(8, dtype=complex)
    expected[0] = 1 / np.sqrt(2)
    expected[7] = 1 / np.sqrt(2)
    np.testing.assert_allclose(sv.data, expected, rtol=1e-09, atol=1e-09)

def test_qsc_r2_qubit_swap_asymmetry_s3_16():
    qc = QuantumCircuit(2, name='asym')
    qc.h(0)
    qc.cx(0, 1)
    qc.rz(0.37, 0)
    dd = circuit_to_dagdependency(qc)
    out = dagdependency_to_circuit(dd)
    U = Operator(out).data
    SWAP = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)
    U_swapped = SWAP @ U @ SWAP
    assert not np.allclose(U, U_swapped, atol=1e-06)

def test_qsc_r2_parameter_expression_preserved_s3_17():
    theta = Parameter('theta')
    qc = QuantumCircuit(1, name='pexpr')
    qc.rx(2 * theta + 0.5, 0)
    dd = circuit_to_dagdependency(qc)
    out = dagdependency_to_circuit(dd)
    assert len(out.parameters) == 1
    p = list(out.parameters)[0]
    assert p.name == 'theta'
    bound = out.assign_parameters({theta: 0.37})
    expected = QuantumCircuit(1)
    expected.rx(2 * 0.37 + 0.5, 0)
    np.testing.assert_allclose(Operator(bound).data, Operator(expected).data, rtol=1e-09, atol=1e-09)

def test_qsc_r2_barrier_and_delay_preserved_s3_18():
    qc = QuantumCircuit(2, name='bar')
    qc.h(0)
    qc.barrier(0, 1)
    qc.cx(0, 1)
    dd = circuit_to_dagdependency(qc)
    out = dagdependency_to_circuit(dd)
    names = [inst.operation.name for inst in out.data]
    assert 'barrier' in names
    assert names.count('barrier') == 1

def test_qsc_r2_identity_circuit_s3_19():
    qc = QuantumCircuit(2, name='id')
    dd = circuit_to_dagdependency(qc)
    out = dagdependency_to_circuit(dd)
    np.testing.assert_allclose(Operator(out).data, np.eye(4), rtol=1e-12, atol=1e-12)

def test_qsc_r2_single_qubit_phase_gate_s3_20():
    qc = QuantumCircuit(1, name='phase')
    qc.p(0.37, 0)
    dd = circuit_to_dagdependency(qc)
    out = dagdependency_to_circuit(dd)
    expected = np.array([[1, 0], [0, np.exp(1j * 0.37)]], dtype=complex)
    np.testing.assert_allclose(Operator(out).data, expected, rtol=1e-09, atol=1e-09)

def test_qsc_r2_register_order_preserved_s3_21():
    qr1 = QuantumRegister(1, 'first')
    qr2 = QuantumRegister(1, 'second')
    qc = QuantumCircuit(qr1, qr2, name='order')
    qc.cx(qr1[0], qr2[0])
    dd = circuit_to_dagdependency(qc)
    out = dagdependency_to_circuit(dd)
    assert out.qubits[0] == qr1[0]
    assert out.qubits[1] == qr2[0]

def test_qsc_r2_creg_order_preserved_s3_22():
    cr1 = ClassicalRegister(1, 'c1')
    cr2 = ClassicalRegister(1, 'c2')
    qr = QuantumRegister(2, 'q')
    qc = QuantumCircuit(qr, cr1, cr2, name='corder')
    qc.measure(qr[0], cr1[0])
    qc.measure(qr[1], cr2[0])
    dd = circuit_to_dagdependency(qc)
    out = dagdependency_to_circuit(dd)
    assert out.clbits[0] == cr1[0]
    assert out.clbits[1] == cr2[0]

def test_qsc_r2_instruction_count_matches_s3_23():
    qc = QuantumCircuit(3, name='count')
    qc.h(0)
    qc.h(1)
    qc.h(2)
    qc.cx(0, 1)
    qc.cx(1, 2)
    qc.rz(0.37, 0)
    dd = circuit_to_dagdependency(qc)
    out = dagdependency_to_circuit(dd)
    assert len(out.data) == len(qc.data)

def test_qsc_r2_global_phase_complex_s3_24():
    qc = QuantumCircuit(1, name='gpc')
    qc.x(0)
    qc.global_phase = 1.23
    dd = circuit_to_dagdependency(qc)
    out = dagdependency_to_circuit(dd)
    assert out.global_phase == pytest.approx(1.23, abs=1e-12)
    U = Operator(out).data
    expected = np.exp(1j * 1.23) * np.array([[0, 1], [1, 0]], dtype=complex)
    np.testing.assert_allclose(U, expected, rtol=1e-09, atol=1e-09)

def test_qsc_r2_roundtrip_with_global_phase_s3_25():
    qc = QuantumCircuit(2, name='rtgp')
    qc.h(0)
    qc.cx(0, 1)
    qc.global_phase = 0.73
    dd = circuit_to_dagdependency(qc)
    out = dagdependency_to_circuit(dd)
    assert out.global_phase == pytest.approx(0.73, abs=1e-12)
    np.testing.assert_allclose(Operator(out).data, Operator(qc).data, rtol=1e-09, atol=1e-09)

def test_qsc_r2_measurement_clbit_mapping_s3_26():
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr, name='cmap')
    qc.measure(qr[0], cr[1])
    qc.measure(qr[1], cr[0])
    dd = circuit_to_dagdependency(qc)
    out = dagdependency_to_circuit(dd)
    for inst in out.data:
        if inst.operation.name == 'measure':
            q = inst.qubits[0]
            c = inst.clbits[0]
            if q == qr[0]:
                assert c == cr[1]
            elif q == qr[1]:
                assert c == cr[0]

def test_qsc_r2_swap_gate_unitary_s3_27():
    qc = QuantumCircuit(2, name='swap')
    qc.swap(0, 1)
    dd = circuit_to_dagdependency(qc)
    out = dagdependency_to_circuit(dd)
    expected = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)
    np.testing.assert_allclose(Operator(out).data, expected, rtol=1e-09, atol=1e-09)

def test_qsc_r2_ccx_gate_unitary_s3_28():
    qc = QuantumCircuit(3, name='ccx')
    qc.ccx(0, 1, 2)
    dd = circuit_to_dagdependency(qc)
    out = dagdependency_to_circuit(dd)
    U_ref = Operator(qc).data
    U_out = Operator(out).data
    np.testing.assert_allclose(U_ref, U_out, rtol=1e-09, atol=1e-09)

def test_qsc_r2_cp_gate_unitary_s3_29():
    qc = QuantumCircuit(2, name='cp')
    qc.cp(0.37, 0, 1)
    dd = circuit_to_dagdependency(qc)
    out = dagdependency_to_circuit(dd)
    expected = np.diag([1, 1, 1, np.exp(1j * 0.37)]).astype(complex)
    np.testing.assert_allclose(Operator(out).data, expected, rtol=1e-09, atol=1e-09)

def test_qsc_r2_crz_gate_unitary_s3_30():
    qc = QuantumCircuit(2, name='crz')
    qc.crz(0.37, 0, 1)
    dd = circuit_to_dagdependency(qc)
    out = dagdependency_to_circuit(dd)
    U_ref = Operator(qc).data
    U_out = Operator(out).data
    np.testing.assert_allclose(U_ref, U_out, rtol=1e-09, atol=1e-09)

def test_qsc_r2_ry_rz_sequence_s3_31():
    qc = QuantumCircuit(1, name='ryrz')
    qc.ry(0.37, 0)
    qc.rz(0.73, 0)
    dd = circuit_to_dagdependency(qc)
    out = dagdependency_to_circuit(dd)
    U_ref = Operator(qc).data
    U_out = Operator(out).data
    np.testing.assert_allclose(U_ref, U_out, rtol=1e-09, atol=1e-09)

def test_qsc_r2_instruction_qubit_indices_s3_32():
    qc = QuantumCircuit(3, name='qidx')
    qc.cx(0, 2)
    qc.cx(1, 2)
    dd = circuit_to_dagdependency(qc)
    out = dagdependency_to_circuit(dd)
    for inst in out.data:
        if inst.operation.name == 'cx':
            qs = [out.find_bit(q).index for q in inst.qubits]
            assert qs in ([0, 2], [1, 2])

def test_qsc_r2_roundtrip_preserves_parameters_count_s3_33():
    theta = Parameter('theta')
    phi = Parameter('phi')
    qc = QuantumCircuit(2, name='pcount')
    qc.rx(theta, 0)
    qc.ry(phi, 1)
    qc.cx(0, 1)
    dd = circuit_to_dagdependency(qc)
    out = dagdependency_to_circuit(dd)
    assert len(out.parameters) == 2
    assert {p.name for p in out.parameters} == {'theta', 'phi'}

def test_qsc_r2_metadata_nested_s3_34():
    qc = QuantumCircuit(1, name='mdnested')
    qc.x(0)
    qc.metadata = {'a': {'b': [1, 2, 3]}, 'c': 'str'}
    dd = circuit_to_dagdependency(qc)
    out = dagdependency_to_circuit(dd)
    assert out.metadata == {'a': {'b': [1, 2, 3]}, 'c': 'str'}

def test_qsc_r2_qubit_count_consistency_s3_35():
    for n in [1, 2, 3, 4]:
        qc = QuantumCircuit(n, name=f'n{n}')
        for i in range(n):
            qc.h(i)
        dd = circuit_to_dagdependency(qc)
        out = dagdependency_to_circuit(dd)
        assert out.num_qubits == n
        assert len(out.data) == n

def test_qsc_r2_clbit_count_consistency_s3_36():
    for n in [1, 2, 3]:
        qr = QuantumRegister(2, 'q')
        cr = ClassicalRegister(n, 'c')
        qc = QuantumCircuit(qr, cr, name=f'c{n}')
        for i in range(min(n, 2)):
            qc.measure(i, i)
        dd = circuit_to_dagdependency(qc)
        out = dagdependency_to_circuit(dd)
        assert out.num_clbits == n

def test_qsc_r2_rz_phase_accuracy_s3_37():
    angle = 0.37
    qc = QuantumCircuit(1, name='rzacc')
    qc.rz(angle, 0)
    dd = circuit_to_dagdependency(qc)
    out = dagdependency_to_circuit(dd)
    U = Operator(out).data
    expected = np.diag([np.exp(-1j * angle / 2), np.exp(1j * angle / 2)]).astype(complex)
    np.testing.assert_allclose(U, expected, rtol=1e-09, atol=1e-09)

def test_qsc_r2_rx_phase_accuracy_s3_38():
    angle = 0.73
    qc = QuantumCircuit(1, name='rxacc')
    qc.rx(angle, 0)
    dd = circuit_to_dagdependency(qc)
    out = dagdependency_to_circuit(dd)
    U = Operator(out).data
    c = np.cos(angle / 2)
    s = np.sin(angle / 2)
    expected = np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)
    np.testing.assert_allclose(U, expected, rtol=1e-09, atol=1e-09)

def test_qsc_r2_ry_phase_accuracy_s3_39():
    angle = 0.37
    qc = QuantumCircuit(1, name='ryacc')
    qc.ry(angle, 0)
    dd = circuit_to_dagdependency(qc)
    out = dagdependency_to_circuit(dd)
    U = Operator(out).data
    c = np.cos(angle / 2)
    s = np.sin(angle / 2)
    expected = np.array([[c, -s], [s, c]], dtype=complex)
    np.testing.assert_allclose(U, expected, rtol=1e-09, atol=1e-09)

def test_qsc_r2_roundtrip_three_times_s3_40():
    qc = QuantumCircuit(2, name='rt3x')
    qc.h(0)
    qc.rz(0.37, 0)
    qc.cx(0, 1)
    qc.ry(0.73, 1)
    current = qc
    for _ in range(3):
        dd = circuit_to_dagdependency(current)
        current = dagdependency_to_circuit(dd)
    np.testing.assert_allclose(Operator(current).data, Operator(qc).data, rtol=1e-09, atol=1e-09)

def test_qsc_r2_global_phase_roundtrip_three_times_s3_41():
    qc = QuantumCircuit(1, name='gprt3')
    qc.x(0)
    qc.global_phase = 0.37
    current = qc
    for _ in range(3):
        dd = circuit_to_dagdependency(current)
        current = dagdependency_to_circuit(dd)
    assert current.global_phase == pytest.approx(0.37, abs=1e-12)

def test_qsc_r2_metadata_roundtrip_three_times_s3_42():
    qc = QuantumCircuit(1, name='mdrt3')
    qc.x(0)
    qc.metadata = {'a': 1, 'b': [2, 3]}
    current = qc
    for _ in range(3):
        dd = circuit_to_dagdependency(current)
        current = dagdependency_to_circuit(dd)
    assert current.metadata == {'a': 1, 'b': [2, 3]}

def test_qsc_r2_instruction_operation_type_preserved_s3_43():
    qc = QuantumCircuit(2, name='optype')
    qc.h(0)
    qc.cx(0, 1)
    qc.rz(0.37, 1)
    dd = circuit_to_dagdependency(qc)
    out = dagdependency_to_circuit(dd)
    names = [inst.operation.name for inst in out.data]
    assert names == ['h', 'cx', 'rz']

def test_qsc_r2_instruction_qubit_args_preserved_s3_44():
    qc = QuantumCircuit(3, name='qargs')
    qc.cx(0, 2)
    qc.cx(1, 2)
    dd = circuit_to_dagdependency(qc)
    out = dagdependency_to_circuit(dd)
    for inst in out.data:
        if inst.operation.name == 'cx':
            qs = [out.find_bit(q).index for q in inst.qubits]
            assert qs in ([0, 2], [1, 2])

def test_qsc_r2_instruction_cargs_preserved_s3_45():
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr, name='cargs')
    qc.measure(qr[0], cr[1])
    qc.measure(qr[1], cr[0])
    dd = circuit_to_dagdependency(qc)
    out = dagdependency_to_circuit(dd)
    for inst in out.data:
        if inst.operation.name == 'measure':
            q = inst.qubits[0]
            c = inst.clbits[0]
            if q == qr[0]:
                assert c == cr[1]
            elif q == qr[1]:
                assert c == cr[0]

def test_qsc_r2_global_phase_pi_s3_46():
    qc = QuantumCircuit(1, name='gppi')
    qc.x(0)
    qc.global_phase = np.pi
    dd = circuit_to_dagdependency(qc)
    out = dagdependency_to_circuit(dd)
    assert out.global_phase == pytest.approx(np.pi, abs=1e-12)
    U = Operator(out).data
    expected = -np.array([[0, 1], [1, 0]], dtype=complex)
    np.testing.assert_allclose(U, expected, rtol=1e-09, atol=1e-09)

def test_qsc_r2_global_phase_pi_over_2_s3_47():
    qc = QuantumCircuit(1, name='gppi2')
    qc.x(0)
    qc.global_phase = np.pi / 2
    dd = circuit_to_dagdependency(qc)
    out = dagdependency_to_circuit(dd)
    assert out.global_phase == pytest.approx(np.pi / 2, abs=1e-12)
    U = Operator(out).data
    expected = 1j * np.array([[0, 1], [1, 0]], dtype=complex)
    np.testing.assert_allclose(U, expected, rtol=1e-09, atol=1e-09)

def test_qsc_r2_global_phase_arbitrary_s3_48():
    qc = QuantumCircuit(1, name='gparb')
    qc.x(0)
    qc.global_phase = 1.23456789
    dd = circuit_to_dagdependency(qc)
    out = dagdependency_to_circuit(dd)
    assert out.global_phase == pytest.approx(1.23456789, abs=1e-12)
    U = Operator(out).data
    expected = np.exp(1j * 1.23456789) * np.array([[0, 1], [1, 0]], dtype=complex)
    np.testing.assert_allclose(U, expected, rtol=1e-09, atol=1e-09)

def test_qsc_r2_global_phase_zero_explicit_s3_49():
    qc = QuantumCircuit(1, name='gp0e')
    qc.x(0)
    qc.global_phase = 0.0
    dd = circuit_to_dagdependency(qc)
    out = dagdependency_to_circuit(dd)
    assert out.global_phase == pytest.approx(0.0, abs=1e-12)

def test_qsc_r2_global_phase_negative_zero_s3_50():
    qc = QuantumCircuit(1, name='gpneg0')
    qc.x(0)
    qc.global_phase = -0.0
    dd = circuit_to_dagdependency(qc)
    out = dagdependency_to_circuit(dd)
    assert out.global_phase == pytest.approx(0.0, abs=1e-12)

def test_qsc_r2_global_phase_very_small_s3_51():
    qc = QuantumCircuit(1, name='gpsmall')
    qc.x(0)
    qc.global_phase = 1e-10
    dd = circuit_to_dagdependency(qc)
    out = dagdependency_to_circuit(dd)
    assert out.global_phase == pytest.approx(1e-10, abs=1e-15)

def test_qsc_r2_global_phase_3pi_over_2_s3_52():
    qc = QuantumCircuit(1, name='gp3pi2')
    qc.x(0)
    qc.global_phase = 3 * np.pi / 2
    dd = circuit_to_dagdependency(qc)
    out = dagdependency_to_circuit(dd)
    assert out.global_phase == pytest.approx(3 * np.pi / 2, abs=1e-12)
    U = Operator(out).data
    expected = -1j * np.array([[0, 1], [1, 0]], dtype=complex)
    np.testing.assert_allclose(U, expected, rtol=1e-09, atol=1e-09)

def test_qsc_r2_global_phase_pi_over_4_s3_53():
    qc = QuantumCircuit(1, name='gppi4')
    qc.x(0)
    qc.global_phase = np.pi / 4
    dd = circuit_to_dagdependency(qc)
    out = dagdependency_to_circuit(dd)
    assert out.global_phase == pytest.approx(np.pi / 4, abs=1e-12)
    U = Operator(out).data
    expected = np.exp(1j * np.pi / 4) * np.array([[0, 1], [1, 0]], dtype=complex)
    np.testing.assert_allclose(U, expected, rtol=1e-09, atol=1e-09)

def test_qsc_r2_global_phase_3pi_over_4_s3_54():
    qc = QuantumCircuit(1, name='gp3pi4')
    qc.x(0)
    qc.global_phase = 3 * np.pi / 4
    dd = circuit_to_dagdependency(qc)
    out = dagdependency_to_circuit(dd)
    assert out.global_phase == pytest.approx(3 * np.pi / 4, abs=1e-12)
    U = Operator(out).data
    expected = np.exp(1j * 3 * np.pi / 4) * np.array([[0, 1], [1, 0]], dtype=complex)
    np.testing.assert_allclose(U, expected, rtol=1e-09, atol=1e-09)

def test_qsc_r2_global_phase_5pi_over_4_s3_55():
    qc = QuantumCircuit(1, name='gp5pi4')
    qc.x(0)
    qc.global_phase = 5 * np.pi / 4
    dd = circuit_to_dagdependency(qc)
    out = dagdependency_to_circuit(dd)
    assert out.global_phase == pytest.approx(5 * np.pi / 4, abs=1e-12)
    U = Operator(out).data
    expected = np.exp(1j * 5 * np.pi / 4) * np.array([[0, 1], [1, 0]], dtype=complex)
    np.testing.assert_allclose(U, expected, rtol=1e-09, atol=1e-09)

def test_qsc_r2_global_phase_7pi_over_4_s3_56():
    qc = QuantumCircuit(1, name='gp7pi4')
    qc.x(0)
    qc.global_phase = 7 * np.pi / 4
    dd = circuit_to_dagdependency(qc)
    out = dagdependency_to_circuit(dd)
    assert out.global_phase == pytest.approx(7 * np.pi / 4, abs=1e-12)
    U = Operator(out).data
    expected = np.exp(1j * 7 * np.pi / 4) * np.array([[0, 1], [1, 0]], dtype=complex)
    np.testing.assert_allclose(U, expected, rtol=1e-09, atol=1e-09)

# === Segment 4 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit import Parameter
from qiskit.converters import circuit_to_dagdependency, dagdependency_to_circuit
from qiskit.converters.dagdependency_to_circuit import dagdependency_to_circuit as direct_fn
from qiskit.quantum_info import Operator, Statevector

def _hs_overlap_s4(U, V):
    d = U.shape[0]
    return abs(np.trace(U.conj().T @ V)) / d

def test_qsc_r2_roundtrip_identity_3q_s4_1():
    qr = QuantumRegister(3, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr, name='rt3')
    qc.h(0)
    qc.cx(0, 1)
    qc.rz(0.37, 2)
    qc.cx(1, 2)
    qc.ry(0.73, 0)
    qc.measure(0, 0)
    qc.measure(2, 1)
    dd = circuit_to_dagdependency(qc)
    out = dagdependency_to_circuit(dd)
    assert out.num_qubits == 3
    assert out.num_clbits == 2
    assert out.name == 'rt3'
    qc_no_meas = QuantumCircuit(qr, name='rt3')
    qc_no_meas.h(0)
    qc_no_meas.cx(0, 1)
    qc_no_meas.rz(0.37, 2)
    qc_no_meas.cx(1, 2)
    qc_no_meas.ry(0.73, 0)
    out_no_meas = QuantumCircuit(qr, name='rt3')
    for inst in out.data:
        if inst.operation.name == 'measure':
            continue
        out_no_meas.append(inst.operation, inst.qubits, inst.clbits)
    U1 = Operator(qc_no_meas).data
    U2 = Operator(out_no_meas).data
    np.testing.assert_allclose(_hs_overlap_s4(U1, U2), 1.0, rtol=1e-09, atol=1e-09)

def test_qsc_r2_none_name_preserved_s4_2():
    qc = QuantumCircuit(2)
    qc.h(0)
    dd = circuit_to_dagdependency(qc)
    dd.name = None
    out = dagdependency_to_circuit(dd)
    assert out.name is None or isinstance(out.name, str)

def test_qsc_r2_qubit_register_structure_s4_3():
    qr1 = QuantumRegister(2, 'a')
    qr2 = QuantumRegister(1, 'b')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr1, qr2, cr, name='regs')
    qc.h(qr1[0])
    qc.cx(qr1[0], qr2[0])
    dd = circuit_to_dagdependency(qc)
    out = dagdependency_to_circuit(dd)
    assert out.num_qubits == 3
    assert out.num_clbits == 2
    reg_names = {r.name for r in out.qregs}
    assert reg_names == {'a', 'b'}
    sizes = {r.name: r.size for r in out.qregs}
    assert sizes['a'] == 2
    assert sizes['b'] == 1

def test_qsc_r2_metadata_none_s4_4():
    qc = QuantumCircuit(1, name='mdn')
    qc.x(0)
    qc.metadata = {}
    dd = circuit_to_dagdependency(qc)
    out = dagdependency_to_circuit(dd)
    assert out.metadata is None or out.metadata == {}

def test_qsc_r2_global_phase_negative_s4_5():
    qc = QuantumCircuit(1, name='gpneg')
    qc.x(0)
    qc.global_phase = -0.5
    dd = circuit_to_dagdependency(qc)
    out = dagdependency_to_circuit(dd)
    np.testing.assert_allclose(np.exp(1j * out.global_phase), np.exp(1j * -0.5), rtol=1e-09, atol=1e-09)
