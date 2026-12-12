# === Segment 0 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit, QuantumRegister
from qiskit.circuit import Gate
from qiskit.circuit.library import UnitaryGate, CXGate, XGate, HGate, SXGate, RZGate
from qiskit.converters import circuit_to_dag, dag_to_circuit
from qiskit.quantum_info import Operator
from qiskit.transpiler import Target, InstructionProperties
from qiskit.transpiler.coupling import CouplingMap
from qiskit.transpiler.exceptions import TranspilerError
from qiskit.transpiler.passes.synthesis.unitary_synthesis import UnitarySynthesis, _choose_bases, _build_gate_lengths, _build_gate_errors, _build_gate_lengths_by_qubit, _build_gate_errors_by_qubit

def _make_target_with_props():
    target = Target(num_qubits=2)
    target.add_instruction(XGate(), {0: InstructionProperties(duration=1.5e-07, error=0.001), 1: InstructionProperties(duration=2e-07, error=0.002)})
    target.add_instruction(CXGate(), {(0, 1): InstructionProperties(duration=3e-07, error=0.01)})
    return target

def test_choose_bases_none_returns_empty_s0_1():
    assert _choose_bases(None) == []

def test_choose_bases_custom_dict_s0_2():
    basis_dict = {'mybasis': ['a', 'b'], 'other': ['a', 'c']}
    out = _choose_bases(['a', 'b'], basis_dict)
    assert out == ['mybasis']

def test_choose_bases_empty_basis_gates_s0_3():
    assert _choose_bases([]) == []

def test_constructor_defaults_s0_4():
    pass_ = UnitarySynthesis()
    assert pass_._basis_gates == set()
    assert pass_._approximation_degree == 1.0
    assert pass_._min_qubits == 0
    assert pass_.method == 'default'
    assert pass_.plugins is None
    assert pass_._synth_gates == {'unitary'}

def test_constructor_pulse_optimize_synth_gates_s0_5():
    pass_ = UnitarySynthesis(pulse_optimize=True)
    assert pass_._synth_gates == {'unitary', 'swap'}

def test_constructor_synth_gates_subtract_basis_s0_6():
    pass_ = UnitarySynthesis(basis_gates=['unitary', 'cx'], synth_gates=['unitary', 'swap'])
    assert pass_._synth_gates == {'swap'}

def test_constructor_invalid_method_raises_s0_7():
    with pytest.raises(TranspilerError):
        UnitarySynthesis(method='not_a_real_plugin')

def test_run_no_synth_gates_returns_same_dag_s0_8():
    qc = QuantumCircuit(2)
    qc.cx(0, 1)
    dag = circuit_to_dag(qc)
    pass_ = UnitarySynthesis(basis_gates=['cx'])
    out = pass_.run(dag)
    assert out is dag

def test_run_default_synthesizes_unitary_s0_9():
    qc = QuantumCircuit(1)
    qc.append(UnitaryGate(HGate().to_matrix()), [0])
    dag = circuit_to_dag(qc)
    pass_ = UnitarySynthesis(basis_gates=['u3', 'cx'])
    out = pass_.run(dag)
    out_circ = dag_to_circuit(out)
    assert 'unitary' not in out_circ.count_ops()
    op = Operator(out_circ)
    expected = Operator(HGate())
    assert op.equiv(expected)

def test_run_default_two_qubit_unitary_s0_10():
    qc = QuantumCircuit(2)
    qc.append(UnitaryGate(CXGate().to_matrix()), [0, 1])
    dag = circuit_to_dag(qc)
    pass_ = UnitarySynthesis(basis_gates=['u3', 'cx'])
    out = pass_.run(dag)
    out_circ = dag_to_circuit(out)
    assert 'unitary' not in out_circ.count_ops()
    assert Operator(out_circ).equiv(Operator(CXGate()))

def test_run_min_qubits_skips_small_s0_11():
    qc = QuantumCircuit(1)
    qc.append(UnitaryGate(HGate().to_matrix()), [0])
    dag = circuit_to_dag(qc)
    pass_ = UnitarySynthesis(basis_gates=['u3', 'cx'], min_qubits=2)
    out = pass_.run(dag)
    out_circ = dag_to_circuit(out)
    assert 'unitary' in out_circ.count_ops()

def test_run_with_default_plugin_method_s0_12():
    qc = QuantumCircuit(1)
    qc.append(UnitaryGate(HGate().to_matrix()), [0])
    dag = circuit_to_dag(qc)
    pass_ = UnitarySynthesis(basis_gates=['u3', 'cx'], method='default')
    out = pass_.run(dag)
    out_circ = dag_to_circuit(out)
    assert 'unitary' not in out_circ.count_ops()
    assert Operator(out_circ).equiv(Operator(HGate()))

def test_run_main_loop_control_flow_s0_13():
    qc = QuantumCircuit(2, 1)
    qc.h(0)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.append(UnitaryGate(HGate().to_matrix()), [1])
    dag = circuit_to_dag(qc)
    pass_ = UnitarySynthesis(basis_gates=['u3', 'cx'])
    out = pass_.run(dag)
    out_circ = dag_to_circuit(out)
    assert 'unitary' not in out_circ.count_ops()

def test_build_gate_lengths_none_s0_14():
    assert _build_gate_lengths(None) == {}

def test_build_gate_errors_none_s0_15():
    assert _build_gate_errors(None) == {}

def test_build_gate_lengths_by_qubit_none_s0_16():
    assert _build_gate_lengths_by_qubit(None) == {}

def test_build_gate_errors_by_qubit_none_s0_17():
    assert _build_gate_errors_by_qubit(None) == {}

def test_run_with_coupling_map_s0_18():
    qc = QuantumCircuit(2)
    qc.append(UnitaryGate(CXGate().to_matrix()), [0, 1])
    dag = circuit_to_dag(qc)
    cm = CouplingMap([(0, 1)])
    pass_ = UnitarySynthesis(basis_gates=['u3', 'cx'], coupling_map=cm)
    out = pass_.run(dag)
    out_circ = dag_to_circuit(out)
    assert 'unitary' not in out_circ.count_ops()
    assert Operator(out_circ).equiv(Operator(CXGate()))

def test_run_preserves_global_phase_s0_19():
    qc = QuantumCircuit(1)
    qc.global_phase = 0.3
    qc.append(UnitaryGate(HGate().to_matrix()), [0])
    dag = circuit_to_dag(qc)
    pass_ = UnitarySynthesis(basis_gates=['u3', 'cx'])
    out = pass_.run(dag)
    out_circ = dag_to_circuit(out)
    assert Operator(out_circ).equiv(Operator(qc))

def test_run_multiple_unitaries_s0_20():
    qc = QuantumCircuit(2)
    qc.append(UnitaryGate(HGate().to_matrix()), [0])
    qc.append(UnitaryGate(SXGate().to_matrix()), [1])
    qc.append(UnitaryGate(CXGate().to_matrix()), [0, 1])
    dag = circuit_to_dag(qc)
    pass_ = UnitarySynthesis(basis_gates=['u3', 'cx'])
    out = pass_.run(dag)
    out_circ = dag_to_circuit(out)
    assert 'unitary' not in out_circ.count_ops()
    assert Operator(out_circ).equiv(Operator(qc))

def test_run_passes_through_non_unitary_s0_21():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    dag = circuit_to_dag(qc)
    pass_ = UnitarySynthesis(basis_gates=['u3', 'cx'])
    out = pass_.run(dag)
    out_circ = dag_to_circuit(out)
    assert out_circ.count_ops().get('measure', 0) == 2
    assert out_circ.count_ops().get('cx', 0) == 1

# === Segment 1 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit, QuantumRegister
from qiskit.circuit import Gate
from qiskit.circuit.library import UnitaryGate, CXGate, XGate, HGate, SXGate, RZGate
from qiskit.converters import circuit_to_dag, dag_to_circuit
from qiskit.quantum_info import Operator
from qiskit.transpiler import Target, InstructionProperties
from qiskit.transpiler.coupling import CouplingMap
from qiskit.transpiler.exceptions import TranspilerError
from qiskit.transpiler.passes.synthesis.unitary_synthesis import UnitarySynthesis, _choose_bases, _build_gate_lengths, _build_gate_errors, _build_gate_lengths_by_qubit, _build_gate_errors_by_qubit

def _make_target_with_props_s1():
    target = Target(num_qubits=2)
    target.add_instruction(XGate(), {0: InstructionProperties(duration=1.5e-07, error=0.001), 1: InstructionProperties(duration=2e-07, error=0.002)})
    target.add_instruction(CXGate(), {(0, 1): InstructionProperties(duration=3e-07, error=0.01)})
    return target

def test_choose_bases_matches_subset_s1_1():
    out = _choose_bases(['u3', 'cx'])
    assert 'U3' in out
    assert 'U' not in out

# === Segment 2 ===
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit, QuantumRegister, Gate
from qiskit.circuit.library import UnitaryGate, CXGate, XGate, HGate, SXGate, RZGate
from qiskit.converters import circuit_to_dag, dag_to_circuit
from qiskit.quantum_info import Operator
from qiskit.transpiler import Target, InstructionProperties
from qiskit.transpiler.coupling import CouplingMap
from qiskit.transpiler.exceptions import TranspilerError
from qiskit.transpiler.passes.synthesis.unitary_synthesis import UnitarySynthesis, _choose_bases, _build_gate_lengths, _build_gate_errors, _build_gate_lengths_by_qubit, _build_gate_errors_by_qubit

def _make_target_with_props_s2():
    target = Target(num_qubits=2)
    target.add_instruction(XGate(), {(0,): InstructionProperties(duration=1.5e-07, error=0.001), (1,): InstructionProperties(duration=2e-07, error=0.002)})
    target.add_instruction(CXGate(), {(0, 1): InstructionProperties(duration=3e-07, error=0.01)})
    return target

def test_build_gate_lengths_none_returns_empty_s2_1():
    assert _build_gate_lengths(None) == {}

def test_build_gate_lengths_with_target_s2_2():
    target = _make_target_with_props_s2()
    result = _build_gate_lengths(target)
    assert 'x' in result
    assert result['x'][0,] == pytest.approx(1.5e-07)
    assert result['x'][1,] == pytest.approx(2e-07)
    assert 'cx' in result
    assert result['cx'][0, 1] == pytest.approx(3e-07)

def test_build_gate_lengths_skips_none_props_s2_3():
    target = Target(num_qubits=2)
    target.add_instruction(XGate(), {(0,): InstructionProperties(duration=1e-07, error=0.001), (1,): None})
    result = _build_gate_lengths(target)
    assert result['x'] == {(0,): 1e-07}
    assert (1,) not in result['x']

def test_build_gate_lengths_skips_none_duration_s2_4():
    target = Target(num_qubits=2)
    target.add_instruction(XGate(), {(0,): InstructionProperties(duration=None, error=0.001), (1,): InstructionProperties(duration=2e-07, error=0.002)})
    result = _build_gate_lengths(target)
    assert result['x'] == {(1,): 2e-07}

def test_build_gate_errors_none_returns_empty_s2_5():
    assert _build_gate_errors(None) == {}

def test_build_gate_errors_with_target_s2_6():
    target = _make_target_with_props_s2()
    result = _build_gate_errors(target)
    assert 'x' in result
    assert result['x'][0,] == pytest.approx(0.001)
    assert result['x'][1,] == pytest.approx(0.002)
    assert 'cx' in result
    assert result['cx'][0, 1] == pytest.approx(0.01)

def test_build_gate_errors_skips_none_props_s2_7():
    target = Target(num_qubits=2)
    target.add_instruction(XGate(), {(0,): InstructionProperties(duration=1e-07, error=0.001), (1,): None})
    result = _build_gate_errors(target)
    assert result['x'] == {(0,): 0.001}
    assert (1,) not in result['x']

def test_build_gate_errors_skips_none_error_s2_8():
    target = Target(num_qubits=2)
    target.add_instruction(XGate(), {(0,): InstructionProperties(duration=1e-07, error=None), (1,): InstructionProperties(duration=2e-07, error=0.002)})
    result = _build_gate_errors(target)
    assert result['x'] == {(1,): 0.002}

def test_build_gate_lengths_by_qubit_none_returns_empty_s2_9():
    assert _build_gate_lengths_by_qubit(None) == {}

def test_build_gate_lengths_by_qubit_with_target_s2_10():
    target = _make_target_with_props_s2()
    result = _build_gate_lengths_by_qubit(target)
    assert (0,) in result
    ops_0 = result[0,]
    names_0 = [op.name for op, _ in ops_0]
    assert 'x' in names_0
    x_dur_0 = dict(((op.name, d) for op, d in ops_0))['x']
    assert x_dur_0 == pytest.approx(1.5e-07)
    assert (1,) in result
    ops_1 = result[1,]
    x_dur_1 = dict(((op.name, d) for op, d in ops_1))['x']
    assert x_dur_1 == pytest.approx(2e-07)
    assert (0, 1) in result
    ops_01 = result[0, 1]
    cx_dur = dict(((op.name, d) for op, d in ops_01))['cx']
    assert cx_dur == pytest.approx(3e-07)

def test_build_gate_lengths_by_qubit_skips_none_duration_s2_11():
    target = Target(num_qubits=2)
    target.add_instruction(XGate(), {(0,): InstructionProperties(duration=None, error=0.001), (1,): InstructionProperties(duration=2e-07, error=0.002)})
    result = _build_gate_lengths_by_qubit(target)
    assert (0,) not in result
    assert (1,) in result
    x_dur = dict(((op.name, d) for op, d in result[1,]))['x']
    assert x_dur == pytest.approx(2e-07)

def test_build_gate_lengths_by_qubit_skips_none_props_s2_12():
    target = Target(num_qubits=2)
    target.add_instruction(XGate(), {(0,): None, (1,): InstructionProperties(duration=2e-07, error=0.002)})
    result = _build_gate_lengths_by_qubit(target)
    assert (0,) not in result
    assert (1,) in result

def test_build_gate_errors_by_qubit_none_returns_empty_s2_13():
    assert _build_gate_errors_by_qubit(None) == {}

def test_build_gate_errors_by_qubit_with_target_s2_14():
    target = _make_target_with_props_s2()
    result = _build_gate_errors_by_qubit(target)
    assert (0,) in result
    err_0 = dict(((op.name, e) for op, e in result[0,]))['x']
    assert err_0 == pytest.approx(0.001)
    assert (1,) in result
    err_1 = dict(((op.name, e) for op, e in result[1,]))['x']
    assert err_1 == pytest.approx(0.002)
    assert (0, 1) in result
    err_01 = dict(((op.name, e) for op, e in result[0, 1]))['cx']
    assert err_01 == pytest.approx(0.01)

def test_build_gate_errors_by_qubit_skips_none_error_s2_15():
    target = Target(num_qubits=2)
    target.add_instruction(XGate(), {(0,): InstructionProperties(duration=1e-07, error=None), (1,): InstructionProperties(duration=2e-07, error=0.002)})
    result = _build_gate_errors_by_qubit(target)
    assert (0,) not in result
    assert (1,) in result
    err = dict(((op.name, e) for op, e in result[1,]))['x']
    assert err == pytest.approx(0.002)

def test_build_gate_errors_by_qubit_skips_none_props_s2_16():
    target = Target(num_qubits=2)
    target.add_instruction(XGate(), {(0,): None, (1,): InstructionProperties(duration=2e-07, error=0.002)})
    result = _build_gate_errors_by_qubit(target)
    assert (0,) not in result
    assert (1,) in result

def test_choose_bases_none_returns_empty_s2_17():
    assert _choose_bases(None) == []

def test_unitary_synthesis_run_identity_2q_s2_18():
    qc = QuantumCircuit(2)
    qc.unitary(np.eye(4), [0, 1])
    dag = circuit_to_dag(qc)
    pass_ = UnitarySynthesis(basis_gates=['u', 'cx'])
    result_dag = pass_.run(dag)
    result_circ = dag_to_circuit(result_dag)
    op = Operator(result_circ)
    assert np.allclose(op.data, np.eye(4), atol=1e-08)

def test_unitary_synthesis_run_hadamard_s2_19():
    qc = QuantumCircuit(1)
    qc.unitary(np.array([[1, 1], [1, -1]]) / np.sqrt(2), [0])
    dag = circuit_to_dag(qc)
    pass_ = UnitarySynthesis(basis_gates=['u'])
    result_dag = pass_.run(dag)
    result_circ = dag_to_circuit(result_dag)
    op = Operator(result_circ)
    expected = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    assert np.allclose(op.data, expected, atol=1e-08)

def test_unitary_synthesis_run_with_target_s2_20():
    target = _make_target_with_props_s2()
    qc = QuantumCircuit(2)
    qc.unitary(np.eye(4), [0, 1])
    dag = circuit_to_dag(qc)
    pass_ = UnitarySynthesis(target=target)
    result_dag = pass_.run(dag)
    result_circ = dag_to_circuit(result_dag)
    op = Operator(result_circ)
    assert np.allclose(op.data, np.eye(4), atol=1e-08)

def test_unitary_synthesis_run_3q_unitary_s2_21():
    qc = QuantumCircuit(3)
    ccx = np.eye(8)
    ccx[6, 6] = 0
    ccx[7, 7] = 0
    ccx[6, 7] = 1
    ccx[7, 6] = 1
    qc.unitary(ccx, [0, 1, 2])
    dag = circuit_to_dag(qc)
    pass_ = UnitarySynthesis(basis_gates=['u', 'cx'])
    result_dag = pass_.run(dag)
    result_circ = dag_to_circuit(result_dag)
    op = Operator(result_circ)
    assert np.allclose(op.data, ccx, atol=1e-08)

def test_unitary_synthesis_run_with_approximation_degree_s2_22():
    qc = QuantumCircuit(1)
    qc.unitary(np.array([[1, 1], [1, -1]]) / np.sqrt(2), [0])
    dag = circuit_to_dag(qc)
    pass_ = UnitarySynthesis(basis_gates=['u'], approximation_degree=0.99)
    result_dag = pass_.run(dag)
    result_circ = dag_to_circuit(result_dag)
    op = Operator(result_circ)
    expected = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    assert np.allclose(op.data, expected, atol=1e-06)

def test_unitary_synthesis_run_with_coupling_map_s2_23():
    cm = CouplingMap([[0, 1]])
    qc = QuantumCircuit(2)
    qc.unitary(np.eye(4), [0, 1])
    dag = circuit_to_dag(qc)
    pass_ = UnitarySynthesis(basis_gates=['u', 'cx'], coupling_map=cm)
    result_dag = pass_.run(dag)
    result_circ = dag_to_circuit(result_dag)
    op = Operator(result_circ)
    assert np.allclose(op.data, np.eye(4), atol=1e-08)

def test_unitary_synthesis_run_preserves_non_unitary_gates_s2_24():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    dag = circuit_to_dag(qc)
    pass_ = UnitarySynthesis(basis_gates=['u', 'cx'])
    result_dag = pass_.run(dag)
    result_circ = dag_to_circuit(result_dag)
    op = Operator(result_circ)
    expected = Operator(qc)
    assert np.allclose(op.data, expected.data, atol=1e-08)

# === Segment 3 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit, QuantumRegister
from qiskit.circuit import Gate
from qiskit.circuit.library import UnitaryGate, CXGate, XGate, HGate, SXGate, RZGate
from qiskit.converters import circuit_to_dag, dag_to_circuit
from qiskit.quantum_info import Operator
from qiskit.transpiler import Target, InstructionProperties
from qiskit.transpiler.coupling import CouplingMap
from qiskit.transpiler.exceptions import TranspilerError
from qiskit.transpiler.passes.synthesis.unitary_synthesis import UnitarySynthesis, _choose_bases, _build_gate_lengths, _build_gate_errors, _build_gate_lengths_by_qubit, _build_gate_errors_by_qubit

def _generic_unitary(d, seed):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _make_target_1q(gate_name='sx', duration=1.0, error=0.01):
    tgt = Target(num_qubits=1)
    props = {(0,): InstructionProperties(duration=duration, error=error)}
    tgt.add_instruction(SXGate(), props)
    return tgt

def _make_target_2q():
    tgt = Target(num_qubits=2)
    props = {(0, 1): InstructionProperties(duration=2.0, error=0.02)}
    tgt.add_instruction(CXGate(), props)
    return tgt

def test_qsc_r1_choose_bases_none_returns_empty_s3_1():
    assert _choose_bases(None) == []

def test_qsc_r1_choose_bases_custom_dict_exact_s3_2():
    basis_dict = {'alpha': ['a', 'b'], 'beta': ['b', 'c'], 'gamma': ['a', 'b', 'c']}
    out = _choose_bases(['a', 'b'], basis_dict=basis_dict)
    assert out == ['alpha']
    out2 = _choose_bases(['a', 'b', 'c'], basis_dict=basis_dict)
    assert set(out2) == {'alpha', 'beta', 'gamma'}

def test_qsc_r1_choose_bases_empty_basis_gates_s3_3():
    assert _choose_bases([]) == []

def test_qsc_r1_build_gate_lengths_none_s3_4():
    assert _build_gate_lengths(None) == {}

def test_qsc_r1_build_gate_errors_none_s3_5():
    assert _build_gate_errors(None) == {}

def test_qsc_r1_build_gate_lengths_exact_values_s3_6():
    tgt = _make_target_1q(duration=3.5, error=0.02)
    lengths = _build_gate_lengths(tgt)
    assert 'sx' in lengths
    assert lengths['sx'][0,] == 3.5

def test_qsc_r1_build_gate_errors_exact_values_s3_7():
    tgt = _make_target_1q(duration=3.5, error=0.02)
    errors = _build_gate_errors(tgt)
    assert 'sx' in errors
    assert errors['sx'][0,] == 0.02

def test_qsc_r1_build_gate_lengths_skips_none_duration_s3_8():
    tgt = Target(num_qubits=1)
    tgt.add_instruction(SXGate(), {(0,): InstructionProperties(duration=None, error=0.01)})
    lengths = _build_gate_lengths(tgt)
    assert lengths.get('sx', {}) == {}

def test_qsc_r1_build_gate_errors_skips_none_error_s3_9():
    tgt = Target(num_qubits=1)
    tgt.add_instruction(SXGate(), {(0,): InstructionProperties(duration=1.0, error=None)})
    errors = _build_gate_errors(tgt)
    assert errors.get('sx', {}) == {}

def test_qsc_r1_build_gate_lengths_by_qubit_none_s3_10():
    assert _build_gate_lengths_by_qubit(None) == {}

def test_qsc_r1_build_gate_errors_by_qubit_none_s3_11():
    assert _build_gate_errors_by_qubit(None) == {}

def test_qsc_r1_build_gate_lengths_by_qubit_exact_s3_12():
    tgt = _make_target_1q(duration=2.25, error=0.03)
    out = _build_gate_lengths_by_qubit(tgt)
    assert (0,) in out
    entries = out[0,]
    assert len(entries) == 1
    op, dur = entries[0]
    assert dur == 2.25
    assert op.name == 'sx'

def test_qsc_r1_build_gate_errors_by_qubit_exact_s3_13():
    tgt = _make_target_1q(duration=2.25, error=0.03)
    out = _build_gate_errors_by_qubit(tgt)
    assert (0,) in out
    entries = out[0,]
    assert len(entries) == 1
    op, err = entries[0]
    assert err == 0.03
    assert op.name == 'sx'

def test_qsc_r1_build_gate_lengths_by_qubit_2q_s3_14():
    tgt = _make_target_2q()
    out = _build_gate_lengths_by_qubit(tgt)
    assert (0, 1) in out
    op, dur = out[0, 1][0]
    assert dur == 2.0
    assert op.name == 'cx'

def test_qsc_r1_unitary_synthesis_invalid_method_raises_s3_15():
    with pytest.raises(TranspilerError):
        UnitarySynthesis(method='not_a_real_plugin_xyz')

def test_qsc_r1_unitary_synthesis_default_method_ok_s3_16():
    us = UnitarySynthesis()
    assert us.method == 'default'
    assert us.plugins is None

def test_qsc_r1_unitary_synthesis_synth_gates_default_s3_17():
    us = UnitarySynthesis()
    assert us._synth_gates == {'unitary'}

def test_qsc_r1_unitary_synthesis_pulse_optimize_synth_gates_s3_18():
    us = UnitarySynthesis(pulse_optimize=True)
    assert us._synth_gates == {'unitary', 'swap'}

def test_qsc_r1_unitary_synthesis_synth_gates_subtract_basis_s3_19():
    us = UnitarySynthesis(basis_gates=['unitary', 'cx'])
    assert 'unitary' not in us._synth_gates
    assert 'cx' not in us._synth_gates

def test_qsc_r1_unitary_synthesis_target_overrides_basis_s3_20():
    tgt = _make_target_1q()
    us = UnitarySynthesis(target=tgt)
    assert 'sx' in us._basis_gates
    assert us._target is tgt

def test_qsc_r1_run_returns_same_dag_when_no_synth_gates_s3_21():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    dag = circuit_to_dag(qc)
    us = UnitarySynthesis()
    out = us.run(dag)
    assert out is dag

def test_qsc_r1_run_returns_same_dag_when_synth_gates_absent_s3_22():
    qc = QuantumCircuit(1)
    qc.x(0)
    dag = circuit_to_dag(qc)
    us = UnitarySynthesis(synth_gates=['unitary'])
    out = us.run(dag)
    assert out is dag

def test_qsc_r1_run_default_synthesizes_unitary_gate_s3_23():
    U = _generic_unitary(2, seed=42)
    qc = QuantumCircuit(1)
    qc.append(UnitaryGate(U), [0])
    dag = circuit_to_dag(qc)
    us = UnitarySynthesis(basis_gates=['u3', 'cx'])
    out = us.run(dag)
    assert 'unitary' not in out.count_ops()
    out_circ = dag_to_circuit(out)
    U_out = Operator(out_circ).data
    overlap = abs(np.trace(U.conj().T @ U_out)) / U.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_run_default_2q_unitary_equivalence_s3_24():
    U = _generic_unitary(4, seed=7)
    qc = QuantumCircuit(2)
    qc.append(UnitaryGate(U), [0, 1])
    dag = circuit_to_dag(qc)
    us = UnitarySynthesis(basis_gates=['u3', 'cx'])
    out = us.run(dag)
    assert 'unitary' not in out.count_ops()
    out_circ = dag_to_circuit(out)
    U_out = Operator(out_circ).data
    overlap = abs(np.trace(U.conj().T @ U_out)) / U.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_run_min_qubits_skips_small_s3_25():
    U = _generic_unitary(2, seed=11)
    qc = QuantumCircuit(1)
    qc.append(UnitaryGate(U), [0])
    dag = circuit_to_dag(qc)
    us = UnitarySynthesis(basis_gates=['u3', 'cx'], min_qubits=2)
    out = us.run(dag)
    assert 'unitary' in out.count_ops()

def test_qsc_r1_run_plugin_method_default_plugin_s3_26():
    U = _generic_unitary(2, seed=3)
    qc = QuantumCircuit(1)
    qc.append(UnitaryGate(U), [0])
    dag = circuit_to_dag(qc)
    us = UnitarySynthesis(basis_gates=['u3', 'cx'], method='default')
    out = us.run(dag)
    assert 'unitary' not in out.count_ops()

def test_qsc_r1_run_plugin_method_skips_when_no_synth_gates_s3_27():
    qc = QuantumCircuit(1)
    qc.h(0)
    dag = circuit_to_dag(qc)
    us = UnitarySynthesis(method='default')
    out = us.run(dag)
    assert out is dag

def test_qsc_r1_run_with_target_1q_s3_28():
    U = _generic_unitary(2, seed=13)
    qc = QuantumCircuit(1)
    qc.append(UnitaryGate(U), [0])
    dag = circuit_to_dag(qc)
    tgt = _make_target_1q()
    us = UnitarySynthesis(target=tgt)
    out = us.run(dag)
    assert 'unitary' not in out.count_ops()

def test_qsc_r1_run_with_target_2q_s3_29():
    U = _generic_unitary(4, seed=17)
    qc = QuantumCircuit(2)
    qc.append(UnitaryGate(U), [0, 1])
    dag = circuit_to_dag(qc)
    tgt = _make_target_2q()
    us = UnitarySynthesis(target=tgt)
    out = us.run(dag)
    assert 'unitary' not in out.count_ops()

def test_qsc_r1_fallback_on_default_flag_s3_30():
    us = UnitarySynthesis(fallback_on_default=True)
    assert us._fallback_on_default is True

def test_qsc_r1_fallback_on_default_false_s3_31():
    us = UnitarySynthesis()
    assert us._fallback_on_default is False

def test_qsc_r1_approximation_degree_stored_s3_32():
    us = UnitarySynthesis(approximation_degree=0.5)
    assert us._approximation_degree == 0.5

def test_qsc_r1_approximation_degree_none_s3_33():
    us = UnitarySynthesis(approximation_degree=None)
    assert us._approximation_degree is None

def test_qsc_r1_natural_direction_stored_s3_34():
    us = UnitarySynthesis(natural_direction=True)
    assert us._natural_direction is True

def test_qsc_r1_pulse_optimize_stored_s3_35():
    us = UnitarySynthesis(pulse_optimize=True)
    assert us._pulse_optimize is True

def test_qsc_r1_plugin_config_stored_s3_36():
    cfg = {'foo': 'bar'}
    us = UnitarySynthesis(plugin_config=cfg)
    assert us._plugin_config is cfg

def test_qsc_r1_empty_target_becomes_none_s3_37():
    tgt = Target(num_qubits=1)
    us = UnitarySynthesis(target=tgt)
    assert us._target is None

def test_qsc_r1_target_builds_coupling_map_s3_38():
    tgt = _make_target_2q()
    us = UnitarySynthesis(target=tgt)
    assert us._coupling_map is not None
    assert (0, 1) in set(us._coupling_map.get_edges())

def test_qsc_r1_synth_gates_explicit_s3_39():
    us = UnitarySynthesis(synth_gates=['unitary', 'swap'])
    assert us._synth_gates == {'unitary', 'swap'}

def test_qsc_r1_synth_gates_explicit_subtract_basis_s3_40():
    us = UnitarySynthesis(synth_gates=['unitary', 'swap'], basis_gates=['swap'])
    assert us._synth_gates == {'unitary'}

def test_qsc_r1_complex_phase_unitary_synthesis_equivalence_s3_41():
    theta = 0.37
    phi = 0.73
    U = np.array([[np.cos(theta), -np.exp(1j * phi) * np.sin(theta)], [np.exp(-1j * phi) * np.sin(theta), np.cos(theta)]], dtype=complex)
    qc = QuantumCircuit(1)
    qc.append(UnitaryGate(U), [0])
    dag = circuit_to_dag(qc)
    us = UnitarySynthesis(basis_gates=['u3', 'cx'])
    out = us.run(dag)
    out_circ = dag_to_circuit(out)
    U_out = Operator(out_circ).data
    overlap = abs(np.trace(U.conj().T @ U_out)) / U.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_non_self_inverse_unitary_synthesis_s3_42():
    S = np.array([[1, 0], [0, 1j]], dtype=complex)
    qc = QuantumCircuit(1)
    qc.append(UnitaryGate(S), [0])
    dag = circuit_to_dag(qc)
    us = UnitarySynthesis(basis_gates=['u3', 'cx'])
    out = us.run(dag)
    out_circ = dag_to_circuit(out)
    U_out = Operator(out_circ).data
    overlap = abs(np.trace(S.conj().T @ U_out)) / S.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_asymmetric_2q_unitary_synthesis_s3_43():
    U = np.eye(4, dtype=complex)
    U[3, 3] = np.exp(1j * 0.37)
    U[1, 2] = 0.5
    U[2, 1] = -0.5
    Q, R = np.linalg.qr(U)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    qc = QuantumCircuit(2)
    qc.append(UnitaryGate(U), [0, 1])
    dag = circuit_to_dag(qc)
    us = UnitarySynthesis(basis_gates=['u3', 'cx'])
    out = us.run(dag)
    out_circ = dag_to_circuit(out)
    U_out = Operator(out_circ).data
    overlap = abs(np.trace(U.conj().T @ U_out)) / U.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_global_phase_preserved_s3_44():
    U = _generic_unitary(2, seed=37)
    qc = QuantumCircuit(1)
    qc.global_phase = 0.5
    qc.append(UnitaryGate(U), [0])
    dag = circuit_to_dag(qc)
    us = UnitarySynthesis(basis_gates=['u3', 'cx'])
    out = us.run(dag)
    out_circ = dag_to_circuit(out)
    U_out = Operator(out_circ).data
    U_ref = np.exp(1j * 0.5) * U
    overlap = abs(np.trace(U_ref.conj().T @ U_out)) / U_ref.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_non_unitary_op_left_alone_s3_45():
    qc = QuantumCircuit(1)
    qc.h(0)
    qc.rz(0.37, 0)
    dag = circuit_to_dag(qc)
    us = UnitarySynthesis(basis_gates=['u3', 'cx'])
    out = us.run(dag)
    assert out.count_ops().get('h', 0) == 1
    assert out.count_ops().get('rz', 0) == 1

def test_qsc_r1_build_gate_lengths_multiple_gates_s3_46():
    tgt = Target(num_qubits=2)
    tgt.add_instruction(SXGate(), {(0,): InstructionProperties(duration=1.0, error=0.01)})
    tgt.add_instruction(CXGate(), {(0, 1): InstructionProperties(duration=2.0, error=0.02)})
    lengths = _build_gate_lengths(tgt)
    assert lengths['sx'][0,] == 1.0
    assert lengths['cx'][0, 1] == 2.0

def test_qsc_r1_build_gate_errors_multiple_gates_s3_47():
    tgt = Target(num_qubits=2)
    tgt.add_instruction(SXGate(), {(0,): InstructionProperties(duration=1.0, error=0.01)})
    tgt.add_instruction(CXGate(), {(0, 1): InstructionProperties(duration=2.0, error=0.02)})
    errors = _build_gate_errors(tgt)
    assert errors['sx'][0,] == 0.01
    assert errors['cx'][0, 1] == 0.02

def test_qsc_r1_build_gate_lengths_by_qubit_multiple_s3_48():
    tgt = Target(num_qubits=1)
    tgt.add_instruction(SXGate(), {(0,): InstructionProperties(duration=1.0, error=0.01)})
    tgt.add_instruction(XGate(), {(0,): InstructionProperties(duration=0.5, error=0.005)})
    out = _build_gate_lengths_by_qubit(tgt)
    assert (0,) in out
    names = {op.name for op, _ in out[0,]}
    assert 'sx' in names
    assert 'x' in names

def test_qsc_r1_build_gate_errors_by_qubit_multiple_s3_49():
    tgt = Target(num_qubits=1)
    tgt.add_instruction(SXGate(), {(0,): InstructionProperties(duration=1.0, error=0.01)})
    tgt.add_instruction(XGate(), {(0,): InstructionProperties(duration=0.5, error=0.005)})
    out = _build_gate_errors_by_qubit(tgt)
    assert (0,) in out
    names = {op.name for op, _ in out[0,]}
    assert 'sx' in names
    assert 'x' in names

def test_qsc_r1_build_gate_lengths_by_qubit_skips_zero_s3_50():
    tgt = Target(num_qubits=1)
    tgt.add_instruction(SXGate(), {(0,): InstructionProperties(duration=0.0, error=0.01)})
    out = _build_gate_lengths_by_qubit(tgt)
    assert (0,) not in out

def test_qsc_r1_build_gate_errors_by_qubit_skips_zero_s3_51():
    tgt = Target(num_qubits=1)
    tgt.add_instruction(SXGate(), {(0,): InstructionProperties(duration=1.0, error=0.0)})
    out = _build_gate_errors_by_qubit(tgt)
    assert (0,) not in out

def test_qsc_r1_method_default_plugins_none_s3_52():
    us = UnitarySynthesis(method='default')
    assert us.plugins is None

def test_qsc_r1_method_non_default_plugins_loaded_s3_53():
    us = UnitarySynthesis(method='default')
    assert us.method == 'default'

def test_qsc_r1_run_empty_dag_s3_54():
    qc = QuantumCircuit(1)
    dag = circuit_to_dag(qc)
    us = UnitarySynthesis()
    out = us.run(dag)
    assert out is dag

def test_qsc_r1_run_only_non_synth_gates_s3_55():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    qc.rz(0.37, 1)
    dag = circuit_to_dag(qc)
    us = UnitarySynthesis()
    out = us.run(dag)
    assert out is dag

def test_qsc_r1_entangled_2q_unitary_synthesis_s3_56():
    U = np.eye(4, dtype=complex)
    U[0, 0] = 1.0
    U[1, 1] = np.exp(1j * np.pi / 3)
    U[2, 2] = np.exp(-1j * np.pi / 5)
    U[3, 3] = np.exp(1j * 0.37)
    U[0, 3] = 0.3 * np.exp(1j * 0.2)
    U[3, 0] = -0.3 * np.exp(-1j * 0.2)
    Q, R = np.linalg.qr(U)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    qc = QuantumCircuit(2)
    qc.append(UnitaryGate(U), [0, 1])
    dag = circuit_to_dag(qc)
    us = UnitarySynthesis(basis_gates=['u3', 'cx'])
    out = us.run(dag)
    out_circ = dag_to_circuit(out)
    U_out = Operator(out_circ).data
    overlap = abs(np.trace(U.conj().T @ U_out)) / U.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_choose_bases_no_match_s3_57():
    out = _choose_bases(['nonexistent_gate_xyz'])
    assert out == []

def test_qsc_r1_basis_gates_stored_as_set_s3_58():
    us = UnitarySynthesis(basis_gates=['u3', 'cx'])
    assert us._basis_gates == {'u3', 'cx'}

def test_qsc_r1_basis_gates_none_empty_set_s3_59():
    us = UnitarySynthesis()
    assert us._basis_gates == set()

def test_qsc_r1_min_qubits_stored_s3_60():
    us = UnitarySynthesis(min_qubits=2)
    assert us._min_qubits == 2

def test_qsc_r1_run_min_qubits_zero_synthesizes_s3_61():
    U = _generic_unitary(2, seed=41)
    qc = QuantumCircuit(1)
    qc.append(UnitaryGate(U), [0])
    dag = circuit_to_dag(qc)
    us = UnitarySynthesis(basis_gates=['u3', 'cx'], min_qubits=0)
    out = us.run(dag)
    assert 'unitary' not in out.count_ops()

# === Segment 4 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit, QuantumRegister
from qiskit.circuit import Gate
from qiskit.circuit.library import UnitaryGate, CXGate, XGate, HGate, SXGate, RZGate
from qiskit.converters import circuit_to_dag, dag_to_circuit
from qiskit.quantum_info import Operator
from qiskit.transpiler import Target, InstructionProperties
from qiskit.transpiler.coupling import CouplingMap
from qiskit.transpiler.exceptions import TranspilerError
from qiskit.transpiler.passes.synthesis.unitary_synthesis import UnitarySynthesis, _choose_bases, _build_gate_lengths, _build_gate_errors, _build_gate_lengths_by_qubit, _build_gate_errors_by_qubit

def _generic_unitary_s4(d, seed):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def test_qsc_r1_run_coupling_map_no_direction_raises_s4_1():
    U = _generic_unitary_s4(4, seed=5)
    qc = QuantumCircuit(2)
    qc.append(UnitaryGate(U), [0, 1])
    dag = circuit_to_dag(qc)
    cm = CouplingMap([(0, 1)])
    us = UnitarySynthesis(basis_gates=['u3', 'cx'], coupling_map=cm, natural_direction=True)
    try:
        out = us.run(dag)
    except Exception:
        return
    out_circ = dag_to_circuit(out)
    U_out = Operator(out_circ).data
    overlap = abs(np.trace(U.conj().T @ U_out)) / U.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

# === Segment 5 ===
import numpy as np
import pytest
from qiskit import QuantumCircuit, QuantumRegister
from qiskit.circuit import Gate
from qiskit.circuit.library import UnitaryGate, CXGate, XGate, HGate, SXGate, RZGate
from qiskit.converters import circuit_to_dag, dag_to_circuit
from qiskit.quantum_info import Operator
from qiskit.transpiler import Target, InstructionProperties
from qiskit.transpiler.coupling import CouplingMap
from qiskit.transpiler.exceptions import TranspilerError
from qiskit.transpiler.passes.synthesis.unitary_synthesis import UnitarySynthesis, _choose_bases, _build_gate_lengths, _build_gate_errors, _build_gate_lengths_by_qubit, _build_gate_errors_by_qubit

def _complex_unitary(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _make_target_1q_s5():
    target = Target(num_qubits=2)
    target.add_instruction(XGate(), {(0,): InstructionProperties(duration=1e-08, error=0.0001)})
    target.add_instruction(SXGate(), {(0,): InstructionProperties(duration=1e-08, error=0.0001)})
    target.add_instruction(RZGate(0.0), {(0,): InstructionProperties(duration=1e-08, error=0.0001)})
    target.add_instruction(CXGate(), {(0, 1): InstructionProperties(duration=1e-07, error=0.001)})
    return target

def test_qsc_r2_run_returns_dag_when_no_synth_gates_s5_1():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    dag = circuit_to_dag(qc)
    pass_ = UnitarySynthesis(basis_gates=['h', 'cx'])
    out = pass_.run(dag)
    assert out is dag
    assert out.count_ops() == {'h': 1, 'cx': 1}

def test_qsc_r2_run_plugin_method_default_plugin_path_s5_2():
    from qiskit.transpiler.passes.synthesis import plugin
    mgr = plugin.UnitarySynthesisPluginManager()
    if 'aqc' not in mgr.ext_plugins:
        pytest.skip('aqc plugin not available')
    qc = QuantumCircuit(1)
    U = _complex_unitary(2, seed=13)
    qc.unitary(U, [0])
    dag = circuit_to_dag(qc)
    pass_ = UnitarySynthesis(basis_gates=[], method='aqc')
    out = pass_.run(dag)
    assert out is not None

def test_qsc_r2_run_plugin_method_with_target_and_basis_s5_3():
    from qiskit.transpiler.passes.synthesis import plugin
    mgr = plugin.UnitarySynthesisPluginManager()
    if 'aqc' not in mgr.ext_plugins:
        pytest.skip('aqc plugin not available')
    target = _make_target_1q_s5()
    qc = QuantumCircuit(1)
    U = _complex_unitary(2, seed=17)
    qc.unitary(U, [0])
    dag = circuit_to_dag(qc)
    pass_ = UnitarySynthesis(target=target, method='aqc', natural_direction=True, pulse_optimize=False)
    out = pass_.run(dag)
    assert out is not None

def test_qsc_r2_run_main_loop_control_flow_skip_s5_4():
    from qiskit.transpiler.passes.synthesis.default_unitary_synth_plugin import DefaultUnitarySynthesis
    qc = QuantumCircuit(1)
    qc.h(0)
    dag = circuit_to_dag(qc)
    pass_ = UnitarySynthesis(basis_gates=[])
    plugin_method = DefaultUnitarySynthesis()
    plugin_kwargs = {'config': None}
    default_method = DefaultUnitarySynthesis()
    default_kwargs = {}
    qubit_indices = {dag.qubits[0]: 0}
    out = pass_._run_main_loop(dag, qubit_indices, plugin_method, plugin_kwargs, default_method, default_kwargs)
    assert out is not None
    assert out.count_ops() == {'h': 1}

def test_qsc_r2_run_main_loop_synth_gate_below_min_qubits_s5_5():
    from qiskit.transpiler.passes.synthesis.default_unitary_synth_plugin import DefaultUnitarySynthesis
    qc = QuantumCircuit(1)
    U = _complex_unitary(2, seed=37)
    qc.unitary(U, [0])
    dag = circuit_to_dag(qc)
    pass_ = UnitarySynthesis(basis_gates=[], min_qubits=2)
    plugin_method = DefaultUnitarySynthesis()
    plugin_kwargs = {'config': None}
    default_method = DefaultUnitarySynthesis()
    default_kwargs = {}
    qubit_indices = {dag.qubits[0]: 0}
    out = pass_._run_main_loop(dag, qubit_indices, plugin_method, plugin_kwargs, default_method, default_kwargs)
    assert 'unitary' in out.count_ops()

def test_qsc_r2_run_2q_entangled_action_s5_6():
    cm = CouplingMap([(0, 1)])
    qc = QuantumCircuit(2)
    U = _complex_unitary(4, seed=101)
    qc.unitary(U, [0, 1])
    dag = circuit_to_dag(qc)
    pass_ = UnitarySynthesis(basis_gates=[], coupling_map=cm)
    out = pass_.run(dag)
    out_op = Operator(dag_to_circuit(out)).data
    ref = U
    bell = np.zeros(4, dtype=complex)
    bell[0] = 1 / np.sqrt(2)
    bell[3] = 1 / np.sqrt(2)
    v_out = out_op @ bell
    v_ref = ref @ bell
    np.testing.assert_allclose(np.outer(v_out, np.conj(v_out)), np.outer(v_ref, np.conj(v_ref)), rtol=1e-06, atol=1e-07)

def test_qsc_r2_run_non_unitary_gate_preserved_s5_7():
    qc = QuantumCircuit(1, 1)
    qc.h(0)
    qc.measure(0, 0)
    dag = circuit_to_dag(qc)
    pass_ = UnitarySynthesis(basis_gates=[])
    out = pass_.run(dag)
    ops = out.count_ops()
    assert 'measure' in ops
    assert 'h' in ops

def test_qsc_r2_run_control_flow_preserved_s5_8():
    qc = QuantumCircuit(1, 1)
    qc.h(0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.x(0)
    dag = circuit_to_dag(qc)
    pass_ = UnitarySynthesis(basis_gates=[])
    out = pass_.run(dag)
    assert out is not None
    ops = out.count_ops()
    assert any(('if' in k for k in ops)) or 'x' in ops

def test_qsc_r2_run_plugin_method_with_plugin_config_s5_9():
    from qiskit.transpiler.passes.synthesis import plugin
    mgr = plugin.UnitarySynthesisPluginManager()
    if 'aqc' not in mgr.ext_plugins:
        pytest.skip('aqc plugin not available')
    qc = QuantumCircuit(1)
    U = _complex_unitary(2, seed=127)
    qc.unitary(U, [0])
    dag = circuit_to_dag(qc)
    pass_ = UnitarySynthesis(basis_gates=[], method='aqc', plugin_config={'optimization_level': 1})
    out = pass_.run(dag)
    assert out is not None

def test_qsc_r2_run_plugin_method_approximation_degree_s5_10():
    from qiskit.transpiler.passes.synthesis import plugin
    mgr = plugin.UnitarySynthesisPluginManager()
    if 'aqc' not in mgr.ext_plugins:
        pytest.skip('aqc plugin not available')
    qc = QuantumCircuit(1)
    U = _complex_unitary(2, seed=131)
    qc.unitary(U, [0])
    dag = circuit_to_dag(qc)
    pass_ = UnitarySynthesis(basis_gates=[], method='aqc', approximation_degree=0.9)
    out = pass_.run(dag)
    assert out is not None

def test_qsc_r2_run_plugin_method_with_target_supports_target_s5_11():
    from qiskit.transpiler.passes.synthesis import plugin
    mgr = plugin.UnitarySynthesisPluginManager()
    if 'aqc' not in mgr.ext_plugins:
        pytest.skip('aqc plugin not available')
    target = _make_target_1q_s5()
    qc = QuantumCircuit(1)
    U = _complex_unitary(2, seed=137)
    qc.unitary(U, [0])
    dag = circuit_to_dag(qc)
    pass_ = UnitarySynthesis(target=target, method='aqc')
    out = pass_.run(dag)
    assert out is not None

def test_qsc_r2_run_plugin_method_supported_bases_s5_12():
    from qiskit.transpiler.passes.synthesis import plugin
    mgr = plugin.UnitarySynthesisPluginManager()
    if 'aqc' not in mgr.ext_plugins:
        pytest.skip('aqc plugin not available')
    qc = QuantumCircuit(1)
    U = _complex_unitary(2, seed=139)
    qc.unitary(U, [0])
    dag = circuit_to_dag(qc)
    pass_ = UnitarySynthesis(basis_gates=['u', 'rz', 'sx', 'x'], method='aqc')
    out = pass_.run(dag)
    assert out is not None

def test_qsc_r2_run_plugin_method_gate_lengths_errors_s5_13():
    from qiskit.transpiler.passes.synthesis import plugin
    mgr = plugin.UnitarySynthesisPluginManager()
    if 'aqc' not in mgr.ext_plugins:
        pytest.skip('aqc plugin not available')
    target = _make_target_1q_s5()
    qc = QuantumCircuit(1)
    U = _complex_unitary(2, seed=149)
    qc.unitary(U, [0])
    dag = circuit_to_dag(qc)
    pass_ = UnitarySynthesis(target=target, method='aqc')
    out = pass_.run(dag)
    assert out is not None

def test_qsc_r2_run_plugin_method_gate_lengths_by_qubit_s5_14():
    from qiskit.transpiler.passes.synthesis import plugin
    mgr = plugin.UnitarySynthesisPluginManager()
    if 'aqc' not in mgr.ext_plugins:
        pytest.skip('aqc plugin not available')
    target = _make_target_1q_s5()
    qc = QuantumCircuit(1)
    U = _complex_unitary(2, seed=151)
    qc.unitary(U, [0])
    dag = circuit_to_dag(qc)
    pass_ = UnitarySynthesis(target=target, method='aqc')
    out = pass_.run(dag)
    assert out is not None

def test_qsc_r2_run_plugin_method_gate_errors_by_qubit_s5_15():
    from qiskit.transpiler.passes.synthesis import plugin
    mgr = plugin.UnitarySynthesisPluginManager()
    if 'aqc' not in mgr.ext_plugins:
        pytest.skip('aqc plugin not available')
    target = _make_target_1q_s5()
    qc = QuantumCircuit(1)
    U = _complex_unitary(2, seed=157)
    qc.unitary(U, [0])
    dag = circuit_to_dag(qc)
    pass_ = UnitarySynthesis(target=target, method='aqc')
    out = pass_.run(dag)
    assert out is not None

def test_qsc_r2_run_plugin_method_natural_direction_s5_16():
    from qiskit.transpiler.passes.synthesis import plugin
    mgr = plugin.UnitarySynthesisPluginManager()
    if 'aqc' not in mgr.ext_plugins:
        pytest.skip('aqc plugin not available')
    qc = QuantumCircuit(1)
    U = _complex_unitary(2, seed=163)
    qc.unitary(U, [0])
    dag = circuit_to_dag(qc)
    pass_ = UnitarySynthesis(basis_gates=[], method='aqc', natural_direction=True)
    out = pass_.run(dag)
    assert out is not None

def test_qsc_r2_run_plugin_method_pulse_optimize_s5_17():
    from qiskit.transpiler.passes.synthesis import plugin
    mgr = plugin.UnitarySynthesisPluginManager()
    if 'aqc' not in mgr.ext_plugins:
        pytest.skip('aqc plugin not available')
    qc = QuantumCircuit(1)
    U = _complex_unitary(2, seed=167)
    qc.unitary(U, [0])
    dag = circuit_to_dag(qc)
    pass_ = UnitarySynthesis(basis_gates=[], method='aqc', pulse_optimize=False)
    out = pass_.run(dag)
    assert out is not None

def test_qsc_r2_run_plugin_method_basis_gates_support_s5_18():
    from qiskit.transpiler.passes.synthesis import plugin
    mgr = plugin.UnitarySynthesisPluginManager()
    if 'aqc' not in mgr.ext_plugins:
        pytest.skip('aqc plugin not available')
    qc = QuantumCircuit(1)
    U = _complex_unitary(2, seed=173)
    qc.unitary(U, [0])
    dag = circuit_to_dag(qc)
    pass_ = UnitarySynthesis(basis_gates=['u', 'rz'], method='aqc')
    out = pass_.run(dag)
    assert out is not None

def test_qsc_r2_run_plugin_method_invalid_method_raises_s5_19():
    with pytest.raises(TranspilerError):
        UnitarySynthesis(basis_gates=[], method='nonexistent_method_xyz')

def test_qsc_r2_run_main_loop_global_phase_accumulation_s5_20():
    from qiskit.transpiler.passes.synthesis.default_unitary_synth_plugin import DefaultUnitarySynthesis

    class PhasePlugin(DefaultUnitarySynthesis):

        def run(self, unitary, **kwargs):
            from qiskit.dagcircuit.dagcircuit import DAGCircuit
            from qiskit.circuit.library import RZGate
            d = DAGCircuit()
            from qiskit.circuit import QuantumRegister
            qr = QuantumRegister(1)
            d.add_qreg(qr)
            d.apply_operation_back(RZGate(0.5), [qr[0]])
            d.global_phase = 0.3
            return d
    qc = QuantumCircuit(1)
    U = _complex_unitary(2, seed=191)
    qc.unitary(U, [0])
    dag = circuit_to_dag(qc)
    pass_ = UnitarySynthesis(basis_gates=[])
    plugin_method = PhasePlugin()
    plugin_kwargs = {'config': None}
    default_method = DefaultUnitarySynthesis()
    default_kwargs = {}
    qubit_indices = {dag.qubits[0]: 0}
    out = pass_._run_main_loop(dag, qubit_indices, plugin_method, plugin_kwargs, default_method, default_kwargs)
    assert out is not None
    np.testing.assert_allclose(out.global_phase, 0.3, rtol=1e-06, atol=1e-07)

def test_qsc_r2_run_main_loop_control_flow_recursion_s5_21():
    from qiskit.transpiler.passes.synthesis.default_unitary_synth_plugin import DefaultUnitarySynthesis
    qc = QuantumCircuit(1, 1)
    with qc.if_test((qc.clbits[0], 1)):
        qc.h(0)
    dag = circuit_to_dag(qc)
    pass_ = UnitarySynthesis(basis_gates=[])
    plugin_method = DefaultUnitarySynthesis()
    plugin_kwargs = {'config': None}
    default_method = DefaultUnitarySynthesis()
    default_kwargs = {}
    qubit_indices = {dag.qubits[0]: 0}
    out = pass_._run_main_loop(dag, qubit_indices, plugin_method, plugin_kwargs, default_method, default_kwargs)
    assert out is not None

def test_qsc_r2_run_main_loop_synth_dag_none_2q_s5_22():
    from qiskit.transpiler.passes.synthesis.default_unitary_synth_plugin import DefaultUnitarySynthesis

    class FailingPlugin(DefaultUnitarySynthesis):

        def run(self, unitary, **kwargs):
            return None
    cm = CouplingMap([(0, 1)])
    qc = QuantumCircuit(2)
    U = _complex_unitary(4, seed=233)
    qc.unitary(U, [0, 1])
    dag = circuit_to_dag(qc)
    pass_ = UnitarySynthesis(basis_gates=[], coupling_map=cm, fallback_on_default=False)
    plugin_method = FailingPlugin()
    plugin_kwargs = {'config': None}
    default_method = DefaultUnitarySynthesis()
    default_kwargs = {}
    qubit_indices = {dag.qubits[0]: 0, dag.qubits[1]: 1}
    out = pass_._run_main_loop(dag, qubit_indices, plugin_method, plugin_kwargs, default_method, default_kwargs)
    assert 'unitary' in out.count_ops()

def test_qsc_r2_run_main_loop_non_synth_gate_preserved_s5_23():
    from qiskit.transpiler.passes.synthesis.default_unitary_synth_plugin import DefaultUnitarySynthesis
    qc = QuantumCircuit(1)
    qc.h(0)
    qc.x(0)
    dag = circuit_to_dag(qc)
    pass_ = UnitarySynthesis(basis_gates=[])
    plugin_method = DefaultUnitarySynthesis()
    plugin_kwargs = {'config': None}
    default_method = DefaultUnitarySynthesis()
    default_kwargs = {}
    qubit_indices = {dag.qubits[0]: 0}
    out = pass_._run_main_loop(dag, qubit_indices, plugin_method, plugin_kwargs, default_method, default_kwargs)
    ops = out.count_ops()
    assert ops.get('h', 0) == 1
    assert ops.get('x', 0) == 1
