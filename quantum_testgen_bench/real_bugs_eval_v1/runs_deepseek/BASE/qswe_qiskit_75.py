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
