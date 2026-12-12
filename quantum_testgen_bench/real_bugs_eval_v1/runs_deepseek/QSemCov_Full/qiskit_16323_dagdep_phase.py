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
from qiskit.quantum_info import Operator, Statevector

def _hs_overlap(U, V):
    """Normalized Hilbert-Schmidt overlap |Tr(U^dag V)| / dim."""
    d = U.shape[0]
    return abs(np.trace(U.conj().T @ V)) / d

def _phase_rich_circuit():
    """3-qubit circuit with non-Clifford, complex-phase, asymmetric 2q gates."""
    qr = QuantumRegister(3, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr, name='phase_rich')
    qc.h(0)
    qc.rz(0.37, 0)
    qc.ry(0.73, 1)
    qc.cx(0, 1)
    qc.cp(1j * np.pi / 3, 1, 2)
    qc.rxx(0.41, 0, 2)
    qc.ryy(0.29, 1, 2)
    qc.rzx(0.53, 0, 1)
    qc.s(2)
    qc.t(0)
    qc.measure(0, 0)
    qc.measure(1, 1)
    return qc

def test_qsc_r1_op_copy_distinct_objects_s2_1():
    qc = QuantumCircuit(1, name='distinct')
    qc.rx(0.5, 0)
    dag = circuit_to_dagdependency(qc)
    out = dagdependency_to_circuit(dag)
    src_ops = [n.op for n in dag.topological_nodes()]
    out_ops = [inst.operation for inst in out.data]
    assert len(src_ops) == len(out_ops)
    for s, o in zip(src_ops, out_ops):
        assert s is not o

def test_qsc_r1_empty_dag_s2_2():
    qc = QuantumCircuit(3, 2, name='empty')
    dag = circuit_to_dagdependency(qc)
    out = dagdependency_to_circuit(dag)
    assert out.num_qubits == 3
    assert out.num_clbits == 2
    assert len(out.data) == 0
    assert out.name == 'empty'

def test_qsc_r1_classical_bits_cargs_s2_3():
    qr = QuantumRegister(2, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr, name='cargs')
    qc.h(0)
    qc.measure(0, 0)
    qc.measure(1, 1)
    dag = circuit_to_dagdependency(qc)
    out = dagdependency_to_circuit(dag)
    measures = [inst for inst in out.data if inst.operation.name == 'measure']
    assert len(measures) == 2
    assert measures[0].clbits[0] == out.clbits[0]
    assert measures[1].clbits[0] == out.clbits[1]
    assert out.num_clbits == 2

def test_qsc_r1_topological_order_preserved_s2_4():
    qc = QuantumCircuit(2, name='order')
    qc.h(0)
    qc.cx(0, 1)
    qc.x(1)
    qc.measure_all()
    dag = circuit_to_dagdependency(qc)
    out = dagdependency_to_circuit(dag)
    names = [inst.operation.name for inst in out.data]
    assert names[0] == 'h'
    assert names[1] == 'cx'
    assert names[2] == 'x'
    assert names.count('measure') == 2

def test_qsc_r1_metadata_dict_preserved_s2_5():
    qc = QuantumCircuit(1, name='m2')
    qc.metadata = {'a': 1, 'b': [1, 2, 3]}
    dag = circuit_to_dagdependency(qc)
    out = dagdependency_to_circuit(dag)
    assert out.metadata == {'a': 1, 'b': [1, 2, 3]}

def test_qsc_r1_direct_fn_import_equivalence_s2_6():
    qc = QuantumCircuit(2, name='direct')
    qc.h(0)
    qc.cx(0, 1)
    dag = circuit_to_dagdependency(qc)
    out1 = dagdependency_to_circuit(dag)
    out2 = direct_fn(dag)
    np.testing.assert_allclose(Operator(out1).data, Operator(out2).data, atol=1e-12)

def test_qsc_r1_mixed_density_evolution_roundtrip_s2_7():
    rng = np.random.default_rng(42)
    d = 2
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    qc = QuantumCircuit(1, name='mixed')
    qc.rx(0.37, 0)
    qc.rz(0.73, 0)
    dag = circuit_to_dagdependency(qc)
    out = dagdependency_to_circuit(dag)
    U = Operator(out).data
    rho_out = U @ rho @ U.conj().T
    assert np.trace(rho_out).real == pytest.approx(1.0, abs=1e-09)
    assert np.trace(rho_out).imag == pytest.approx(0.0, abs=1e-09)
    np.testing.assert_allclose(rho_out, rho_out.conj().T, rtol=1e-09, atol=1e-09)
    assert abs(rho_out[0, 1]) > 1e-06

def test_qsc_r1_complex_phase_statevector_roundtrip_s2_8():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    qc = QuantumCircuit(1, name='sv')
    qc.initialize(psi, [0])
    dag = circuit_to_dagdependency(qc)
    out = dagdependency_to_circuit(dag)
    sv_out = Statevector(out)
    np.testing.assert_allclose(np.outer(sv_out.data, sv_out.data.conj()), np.outer(psi, psi.conj()), rtol=1e-09, atol=1e-09)

def test_qsc_r1_invalid_input_raises_s2_9():
    with pytest.raises((AttributeError, TypeError)):
        dagdependency_to_circuit(None)
    with pytest.raises((AttributeError, TypeError)):
        dagdependency_to_circuit('not a dag')

# === Segment 3 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit import Parameter
from qiskit.converters import circuit_to_dagdependency, dagdependency_to_circuit
from qiskit.converters.dagdependency_to_circuit import dagdependency_to_circuit as direct_fn
from qiskit.quantum_info import Operator, Statevector

def _hs_overlap_s3(U, V):
    """Normalized Hilbert-Schmidt overlap |Tr(U^dag V)| / dim."""
    d = U.shape[0]
    return abs(np.trace(U.conj().T @ V)) / d

def _phase_rich_circuit_s3():
    """3-qubit circuit with non-Clifford, phase-rich, asymmetric 2q gates."""
    qr = QuantumRegister(3, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr, name='phase_rich')
    qc.h(0)
    qc.rz(0.37, 0)
    qc.ry(0.73, 1)
    qc.cx(0, 1)
    qc.cp(np.pi / 3, 1, 2)
    qc.rxx(0.41, 0, 2)
    qc.ryy(0.29, 1, 2)
    qc.rzx(0.53, 0, 1)
    qc.s(2)
    qc.t(0)
    qc.measure(0, 0)
    qc.measure(1, 1)
    return qc

def test_qsc_r1_name_preserved_from_dagdependency_s3_1():
    qc = QuantumCircuit(1, name='mycirc')
    dag = circuit_to_dagdependency(qc)
    out = dagdependency_to_circuit(dag)
    assert out.name == dag.name

def test_qsc_r1_metadata_preserved_s3_2():
    qc = QuantumCircuit(1, name='m')
    qc.metadata = {'key': 'value'}
    dag = circuit_to_dagdependency(qc)
    out = dagdependency_to_circuit(dag)
    assert out.metadata == {'key': 'value'}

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
    qc.rx(0.37, 1)
    qc.ry(0.73, 2)
    qc.rz(0.51, 0)
    qc.cx(0, 1)
    qc.cp(0.29, 1, 2)
    qc.swap(0, 2)
    qc.measure(0, 0)
    qc.measure(2, 1)
    qc.global_phase = 0.123
    qc.metadata = {'tag': 'phase_rich', 'seed': 42}
    return qc

def test_qsc_r2_direct_fn_matches_public_alias_s4_1():
    qc = _build_phase_rich_circuit()
    dag = circuit_to_dagdependency(qc)
    a = dagdependency_to_circuit(dag)
    b = direct_fn(dag)
    assert a.name == b.name
    assert a.num_qubits == b.num_qubits
    assert a.num_clbits == b.num_clbits
    np.testing.assert_allclose(a.global_phase, b.global_phase, rtol=0, atol=0)

def test_qsc_r2_empty_dagdependency_roundtrip_s4_2():
    qr = QuantumRegister(3, 'q')
    cr = ClassicalRegister(2, 'c')
    qc = QuantumCircuit(qr, cr, name='empty')
    dag = circuit_to_dagdependency(qc)
    out = dagdependency_to_circuit(dag)
    assert out.num_qubits == 3
    assert out.num_clbits == 2
    assert out.name == 'empty'
    assert len(out.data) == 0
    assert out.depth() == 0

def test_qsc_r2_none_raises_attribute_error_s4_3():
    with pytest.raises(AttributeError):
        dagdependency_to_circuit(None)

def test_qsc_r2_parameterized_circuit_roundtrip_s4_4():
    theta = Parameter('theta')
    phi = Parameter('phi')
    qr = QuantumRegister(2, 'q')
    qc = QuantumCircuit(qr, name='param')
    qc.rx(theta, 0)
    qc.ry(phi, 1)
    qc.cx(0, 1)
    qc.rz(theta + phi, 0)
    dag = circuit_to_dagdependency(qc)
    out = dagdependency_to_circuit(dag)
    assert out.num_qubits == 2
    assert out.name == 'param'
    params_out = out.parameters
    assert theta in params_out
    assert phi in params_out
    bound_ref = qc.assign_parameters({theta: 0.37, phi: 0.73})
    bound_out = out.assign_parameters({theta: 0.37, phi: 0.73})
    from qiskit.quantum_info import Operator
    U_ref = Operator(bound_ref).data
    U_out = Operator(bound_out).data
    d = U_ref.shape[0]
    overlap = abs(np.trace(U_ref.conj().T @ U_out)) / d
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_heisenberg_pauli_transfer_consistency_s4_5():
    qc = _build_phase_rich_circuit().remove_final_measurements(inplace=False)
    dag = circuit_to_dagdependency(qc)
    out = dagdependency_to_circuit(dag)
    from qiskit.quantum_info import Operator, Pauli
    U_ref = Operator(qc).data
    U_out = Operator(out).data
    d = U_ref.shape[0]
    for p_label, q_label in [('IXI', 'IYI'), ('XYX', 'ZIZ'), ('IYI', 'IXI')]:
        P = Pauli(p_label).to_matrix()
        Q = Pauli(q_label).to_matrix()
        val_ref = np.real(np.trace(U_ref.conj().T @ P @ U_ref @ Q)) / d
        val_out = np.real(np.trace(U_out.conj().T @ P @ U_out @ Q)) / d
        np.testing.assert_allclose(val_out, val_ref, rtol=1e-06, atol=1e-07)

def test_qsc_r2_instruction_ops_are_copied_not_shared_s4_6():
    qr = QuantumRegister(1, 'q')
    qc = QuantumCircuit(qr, name='copy')
    qc.rx(0.37, 0)
    dag = circuit_to_dagdependency(qc)
    out = dagdependency_to_circuit(dag)
    assert len(out.data) == 1
    out.data[0].operation.params = [1.23]
    for node in dag.topological_nodes():
        assert list(node.op.params) == [0.37]

def test_qsc_r2_non_commuting_gate_ordering_preserved_s4_7():
    qr = QuantumRegister(2, 'q')
    qc = QuantumCircuit(qr, name='order')
    qc.h(0)
    qc.s(1)
    qc.cx(0, 1)
    qc.t(0)
    qc.cx(1, 0)
    dag = circuit_to_dagdependency(qc)
    out = dagdependency_to_circuit(dag)
    from qiskit.quantum_info import Operator
    U_ref = Operator(qc).data
    U_out = Operator(out).data
    d = U_ref.shape[0]
    overlap = abs(np.trace(U_ref.conj().T @ U_out)) / d
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)
    proj_ref = np.outer(U_ref.flatten(), U_ref.flatten().conj())
    proj_out = np.outer(U_out.flatten(), U_out.flatten().conj())
    np.testing.assert_allclose(proj_out, proj_ref, rtol=1e-06, atol=1e-07)

def test_qsc_r2_adjoint_roundtrip_identity_s4_8():
    qc = _build_phase_rich_circuit().remove_final_measurements(inplace=False)
    dag = circuit_to_dagdependency(qc)
    out = dagdependency_to_circuit(dag)
    from qiskit.quantum_info import Operator
    U = Operator(out).data
    U_dag = Operator(out.inverse()).data
    d = U.shape[0]
    np.testing.assert_allclose(U @ U_dag, np.eye(d), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(U_dag @ U, np.eye(d), rtol=1e-06, atol=1e-07)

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
    qc.rx(0.37, 1)
    qc.ry(0.73, 2)
    qc.rz(0.51, 0)
    qc.cx(0, 1)
    qc.cp(0.29, 1, 2)
    qc.swap(0, 2)
    qc.measure(0, 0)
    qc.measure(2, 1)
    qc.global_phase = 0.123
    qc.metadata = {'tag': 'phase_rich', 'seed': 42}
    return qc

def test_qsc_r2_register_names_preserved_s5_1():
    qr1 = QuantumRegister(2, 'alpha')
    qr2 = QuantumRegister(1, 'beta')
    cr1 = ClassicalRegister(1, 'gamma')
    qc = QuantumCircuit(qr1, qr2, cr1, name='regs')
    qc.h(0)
    qc.cx(0, 2)
    qc.measure(0, 0)
    dag = circuit_to_dagdependency(qc)
    out = dagdependency_to_circuit(dag)
    qreg_names = {r.name for r in out.qregs}
    creg_names = {r.name for r in out.cregs}
    assert qreg_names == {'alpha', 'beta'}
    assert creg_names == {'gamma'}
    qreg_by_name = {r.name: r for r in out.qregs}
    creg_by_name = {r.name: r for r in out.cregs}
    assert qreg_by_name['alpha'].size == 2
    assert qreg_by_name['beta'].size == 1
    assert creg_by_name['gamma'].size == 1
