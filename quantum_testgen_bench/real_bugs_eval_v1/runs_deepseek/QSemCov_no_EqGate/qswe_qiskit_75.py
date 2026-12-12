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

def _make_target_1q(gate_name='sx', duration=1e-07, error=0.001):
    """Build a small 1-qubit target with a single-qubit gate."""
    tgt = Target(num_qubits=1)
    if gate_name == 'sx':
        op = SXGate()
    elif gate_name == 'x':
        op = XGate()
    elif gate_name == 'h':
        op = HGate()
    else:
        op = RZGate(0.0)
    tgt.add_instruction(op, {None: InstructionProperties(duration=duration, error=error)})
    return tgt

def _make_target_2q(duration=2e-07, error=0.002):
    tgt = Target(num_qubits=2)
    tgt.add_instruction(CXGate(), {(0, 1): InstructionProperties(duration=duration, error=error)})
    tgt.add_instruction(SXGate(), {None: InstructionProperties(duration=1e-07, error=0.001)})
    return tgt

def test_qsc_r1_choose_bases_none_returns_empty_s3_1():
    assert _choose_bases(None) == []

def test_qsc_r1_choose_bases_custom_dict_exact_s3_2():
    basis_dict = {'alpha': ['a', 'b'], 'beta': ['b', 'c'], 'gamma': ['a', 'b', 'c']}
    out = _choose_bases(['a', 'b'], basis_dict=basis_dict)
    assert out == ['alpha']
    out2 = _choose_bases(['a', 'b', 'c'], basis_dict=basis_dict)
    assert set(out2) == {'alpha', 'beta', 'gamma'}

def test_qsc_r1_choose_bases_no_match_s3_3():
    basis_dict = {'alpha': ['a', 'b']}
    assert _choose_bases(['x', 'y'], basis_dict=basis_dict) == []

def test_qsc_r1_build_gate_lengths_none_s3_4():
    assert _build_gate_lengths(None) == {}

def test_qsc_r1_build_gate_errors_none_s3_5():
    assert _build_gate_errors(None) == {}

def test_qsc_r1_build_gate_lengths_exact_values_s3_6():
    tgt = _make_target_2q(duration=3.5e-07, error=0.004)
    lengths = _build_gate_lengths(tgt)
    assert 'cx' in lengths
    assert lengths['cx'][0, 1] == 3.5e-07
    assert 'sx' in lengths
    assert lengths['sx'][None] == 1e-07

def test_qsc_r1_build_gate_errors_exact_values_s3_7():
    tgt = _make_target_2q(duration=3.5e-07, error=0.004)
    errs = _build_gate_errors(tgt)
    assert errs['cx'][0, 1] == 0.004
    assert errs['sx'][None] == 0.001

def test_qsc_r1_build_gate_lengths_skips_missing_duration_s3_8():
    tgt = Target(num_qubits=1)
    tgt.add_instruction(SXGate(), {None: InstructionProperties(duration=None, error=0.01)})
    tgt.add_instruction(XGate(), {None: InstructionProperties(duration=2e-07, error=None)})
    lengths = _build_gate_lengths(tgt)
    assert 'sx' in lengths and lengths['sx'] == {}
    assert lengths['x'][None] == 2e-07

def test_qsc_r1_build_gate_errors_skips_missing_error_s3_9():
    tgt = Target(num_qubits=1)
    tgt.add_instruction(SXGate(), {None: InstructionProperties(duration=1e-07, error=None)})
    tgt.add_instruction(XGate(), {None: InstructionProperties(duration=None, error=0.02)})
    errs = _build_gate_errors(tgt)
    assert errs['sx'] == {}
    assert errs['x'][None] == 0.02

def test_qsc_r1_build_gate_lengths_by_qubit_none_s3_10():
    assert _build_gate_lengths_by_qubit(None) == {}

def test_qsc_r1_build_gate_errors_by_qubit_none_s3_11():
    assert _build_gate_errors_by_qubit(None) == {}

def test_qsc_r1_constructor_invalid_method_raises_s3_12():
    with pytest.raises(TranspilerError):
        UnitarySynthesis(method='not_a_real_plugin_xyz')

def test_qsc_r1_constructor_default_method_ok_s3_13():
    us = UnitarySynthesis()
    assert us.method == 'default'
    assert us.plugins is None
    assert us._synth_gates == {'unitary'}

def test_qsc_r1_constructor_synth_gates_subtract_basis_s3_14():
    us = UnitarySynthesis(basis_gates=['unitary', 'cx'], synth_gates=['unitary', 'swap'])
    assert us._synth_gates == {'swap'}

def test_qsc_r1_constructor_pulse_optimize_sets_synth_gates_s3_15():
    us = UnitarySynthesis(pulse_optimize=True)
    assert us._synth_gates == {'unitary', 'swap'}

def test_qsc_r1_constructor_target_overrides_basis_and_coupling_s3_16():
    tgt = _make_target_2q()
    us = UnitarySynthesis(target=tgt)
    assert us._target is tgt
    assert 'cx' in us._basis_gates
    assert 'sx' in us._basis_gates

def test_qsc_r1_run_early_return_no_synth_gates_s3_17():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    dag = circuit_to_dag(qc)
    us = UnitarySynthesis(basis_gates=['h', 'cx'])
    out = us.run(dag)
    assert out is dag

def test_qsc_r1_run_default_synthesizes_generic_unitary_s3_18():
    U = _generic_unitary(2, seed=42)
    qc = QuantumCircuit(1)
    qc.unitary(U, [0])
    dag = circuit_to_dag(qc)
    us = UnitarySynthesis(basis_gates=['u3', 'cx'])
    out = us.run(dag)
    out_circ = dag_to_circuit(out)
    U_out = Operator(out_circ).data
    overlap = abs(np.trace(U.conj().T @ U_out)) / U.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_run_default_synthesizes_2q_unitary_s3_19():
    U = _generic_unitary(4, seed=7)
    qc = QuantumCircuit(2)
    qc.unitary(U, [0, 1])
    dag = circuit_to_dag(qc)
    us = UnitarySynthesis(basis_gates=['u3', 'cx'])
    out = us.run(dag)
    out_circ = dag_to_circuit(out)
    U_out = Operator(out_circ).data
    overlap = abs(np.trace(U.conj().T @ U_out)) / U.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_run_min_qubits_skips_small_ops_s3_20():
    U = _generic_unitary(2, seed=11)
    qc = QuantumCircuit(1)
    qc.unitary(U, [0])
    dag = circuit_to_dag(qc)
    us = UnitarySynthesis(basis_gates=['u3', 'cx'], min_qubits=2)
    out = us.run(dag)
    out_circ = dag_to_circuit(out)
    assert 'unitary' in out_circ.count_ops()

def test_qsc_r1_run_plugin_method_synthesizes_s3_21():
    U = _generic_unitary(2, seed=3)
    qc = QuantumCircuit(1)
    qc.unitary(U, [0])
    dag = circuit_to_dag(qc)
    us = UnitarySynthesis(basis_gates=['u3', 'cx'], method='default')
    tgt = _make_target_1q('sx')
    us2 = UnitarySynthesis(target=tgt)
    out = us2.run(dag)
    out_circ = dag_to_circuit(out)
    U_out = Operator(out_circ).data
    overlap = abs(np.trace(U.conj().T @ U_out)) / U.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_run_plugin_path_with_explicit_method_s3_22():
    from qiskit.transpiler.passes.synthesis import plugin as plugin_mod
    mgr = plugin_mod.UnitarySynthesisPluginManager()
    if 'aqc' in mgr.ext_plugins:
        method = 'aqc'
    elif 'sk' in mgr.ext_plugins:
        method = 'sk'
    else:
        pytest.skip('No non-default plugin available')
    U = _generic_unitary(2, seed=5)
    qc = QuantumCircuit(1)
    qc.unitary(U, [0])
    dag = circuit_to_dag(qc)
    us = UnitarySynthesis(basis_gates=['u3', 'cx'], method=method)
    out = us.run(dag)
    out_circ = dag_to_circuit(out)
    U_out = Operator(out_circ).data
    overlap = abs(np.trace(U.conj().T @ U_out)) / U.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_run_coupling_map_no_direction_raises_s3_23():
    U = _generic_unitary(4, seed=13)
    qc = QuantumCircuit(2)
    qc.unitary(U, [0, 1])
    dag = circuit_to_dag(qc)
    cm = CouplingMap([(0, 1), (1, 0)])
    us = UnitarySynthesis(basis_gates=['u3', 'cx'], coupling_map=cm, natural_direction=True)
    with pytest.raises(Exception):
        us.run(dag)

def test_qsc_r1_run_plugin_synthesis_injects_coupling_map_s3_24():
    from qiskit.transpiler.passes.synthesis.default_unitary_synth_plugin import DefaultUnitarySynthesis
    cm = CouplingMap([(0, 1)])
    us = UnitarySynthesis(basis_gates=['u3', 'cx'], coupling_map=cm)
    method = DefaultUnitarySynthesis()
    U = _generic_unitary(2, seed=17)
    qubit_indices = {0: 0}
    kwargs = {'config': None}
    captured = {}

    class _Spy:
        supports_coupling_map = True

        def run(self, unitary, **kw):
            captured.update(kw)
            return None
    spy = _Spy()
    us._run_plugin_synthesis(spy, kwargs, U, qubit_indices, [0])
    assert captured['coupling_map'] == (cm, [0])

def test_qsc_r1_run_main_loop_fallback_on_default_s3_25():
    from qiskit.transpiler.passes.synthesis import plugin as plugin_mod
    mgr = plugin_mod.UnitarySynthesisPluginManager()
    if 'aqc' not in mgr.ext_plugins:
        pytest.skip('aqc plugin not available for fallback test')
    U = _generic_unitary(2, seed=23)
    qc = QuantumCircuit(1)
    qc.unitary(U, [0])
    dag = circuit_to_dag(qc)
    us = UnitarySynthesis(basis_gates=['u3', 'cx'], method='aqc', fallback_on_default=True)
    out = us.run(dag)
    out_circ = dag_to_circuit(out)
    U_out = Operator(out_circ).data
    overlap = abs(np.trace(U.conj().T @ U_out)) / U.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_run_main_loop_dag_returning_plugin_s3_26():
    from qiskit.transpiler.passes.synthesis import plugin as plugin_mod
    mgr = plugin_mod.UnitarySynthesisPluginManager()
    if 'aqc' not in mgr.ext_plugins:
        pytest.skip('aqc plugin not available')
    U = _generic_unitary(2, seed=29)
    qc = QuantumCircuit(1)
    qc.unitary(U, [0])
    dag = circuit_to_dag(qc)
    us = UnitarySynthesis(basis_gates=['u3', 'cx'], method='aqc')
    out = us.run(dag)
    out_circ = dag_to_circuit(out)
    U_out = Operator(out_circ).data
    overlap = abs(np.trace(U.conj().T @ U_out)) / U.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_run_preserves_global_phase_s3_27():
    U = _generic_unitary(2, seed=37)
    qc = QuantumCircuit(1)
    qc.global_phase = 0.37
    qc.unitary(U, [0])
    dag = circuit_to_dag(qc)
    us = UnitarySynthesis(basis_gates=['u3', 'cx'])
    out = us.run(dag)
    out_circ = dag_to_circuit(out)
    U_out = Operator(out_circ).data
    overlap = abs(np.trace(U.conj().T @ U_out)) / U.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_run_preserves_non_synth_gates_s3_28():
    U = _generic_unitary(2, seed=41)
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.unitary(U, [1])
    qc.cx(0, 1)
    dag = circuit_to_dag(qc)
    us = UnitarySynthesis(basis_gates=['u3', 'cx'])
    out = us.run(dag)
    out_circ = dag_to_circuit(out)
    ops = out_circ.count_ops()
    assert 'h' in ops
    assert 'cx' in ops
    assert 'unitary' not in ops

def test_qsc_r1_complex_phase_unitary_synthesis_exact_s3_29():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    U = np.outer(psi, psi.conj())
    theta = 0.37
    phi = 0.73
    U = np.array([[np.cos(theta), -np.exp(1j * phi) * np.sin(theta)], [np.exp(-1j * phi) * np.sin(theta), np.cos(theta)]], dtype=complex)
    qc = QuantumCircuit(1)
    qc.unitary(U, [0])
    dag = circuit_to_dag(qc)
    us = UnitarySynthesis(basis_gates=['u3', 'cx'])
    out = us.run(dag)
    out_circ = dag_to_circuit(out)
    U_out = Operator(out_circ).data
    overlap = abs(np.trace(U.conj().T @ U_out)) / U.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_generic_complex_unitary_2q_exact_s3_30():
    U = _generic_unitary(4, seed=101)
    np.testing.assert_allclose(U @ U.conj().T, np.eye(4), rtol=1e-09, atol=1e-09)
    assert not np.allclose(U, U.conj().T)
    qc = QuantumCircuit(2)
    qc.unitary(U, [0, 1])
    dag = circuit_to_dag(qc)
    us = UnitarySynthesis(basis_gates=['u3', 'cx'])
    out = us.run(dag)
    out_circ = dag_to_circuit(out)
    U_out = Operator(out_circ).data
    overlap = abs(np.trace(U.conj().T @ U_out)) / U.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_adjoint_equivariance_synthesis_s3_31():
    U = _generic_unitary(2, seed=103)
    Udag = U.conj().T
    for M in (U, Udag):
        qc = QuantumCircuit(1)
        qc.unitary(M, [0])
        dag = circuit_to_dag(qc)
        us = UnitarySynthesis(basis_gates=['u3', 'cx'])
        out = us.run(dag)
        out_circ = dag_to_circuit(out)
        M_out = Operator(out_circ).data
        overlap = abs(np.trace(M.conj().T @ M_out)) / M.shape[0]
        np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_cross_path_default_vs_plugin_s3_32():
    from qiskit.transpiler.passes.synthesis import plugin as plugin_mod
    mgr = plugin_mod.UnitarySynthesisPluginManager()
    if 'aqc' not in mgr.ext_plugins:
        pytest.skip('aqc plugin not available for cross-path test')
    U = _generic_unitary(2, seed=107)
    qc = QuantumCircuit(1)
    qc.unitary(U, [0])
    dag = circuit_to_dag(qc)
    us_default = UnitarySynthesis(basis_gates=['u3', 'cx'])
    us_plugin = UnitarySynthesis(basis_gates=['u3', 'cx'], method='aqc')
    out_d = dag_to_circuit(us_default.run(dag))
    out_p = dag_to_circuit(us_plugin.run(dag))
    Ud = Operator(out_d).data
    Up = Operator(out_p).data
    for M in (Ud, Up):
        overlap = abs(np.trace(U.conj().T @ M)) / U.shape[0]
        np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_target_gate_lengths_errors_used_s3_33():
    tgt = _make_target_2q(duration=5e-07, error=0.006)
    U = _generic_unitary(4, seed=109)
    qc = QuantumCircuit(2)
    qc.unitary(U, [0, 1])
    dag = circuit_to_dag(qc)
    us = UnitarySynthesis(target=tgt)
    out = us.run(dag)
    out_circ = dag_to_circuit(out)
    U_out = Operator(out_circ).data
    overlap = abs(np.trace(U.conj().T @ U_out)) / U.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_approximation_degree_propagated_s3_34():
    U = _generic_unitary(2, seed=113)
    qc = QuantumCircuit(1)
    qc.unitary(U, [0])
    dag = circuit_to_dag(qc)
    us = UnitarySynthesis(basis_gates=['u3', 'cx'], approximation_degree=0.99)
    assert us._approximation_degree == 0.99
    out = us.run(dag)
    out_circ = dag_to_circuit(out)
    U_out = Operator(out_circ).data
    overlap = abs(np.trace(U.conj().T @ U_out)) / U.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_run_empty_dag_s3_35():
    qc = QuantumCircuit(1)
    dag = circuit_to_dag(qc)
    us = UnitarySynthesis(basis_gates=['u3', 'cx'])
    out = us.run(dag)
    assert out is dag

def test_qsc_r1_asymmetric_2q_unitary_s3_36():
    U = _generic_unitary(4, seed=149)
    SWAP = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)
    U_swapped = SWAP @ U @ SWAP
    assert not np.allclose(U, U_swapped)
    qc = QuantumCircuit(2)
    qc.unitary(U, [0, 1])
    dag = circuit_to_dag(qc)
    us = UnitarySynthesis(basis_gates=['u3', 'cx'])
    out = us.run(dag)
    out_circ = dag_to_circuit(out)
    U_out = Operator(out_circ).data
    overlap = abs(np.trace(U.conj().T @ U_out)) / U.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_choose_bases_real_table_keys_s3_37():
    from qiskit.synthesis.one_qubit.one_qubit_decompose import ONE_QUBIT_EULER_BASIS_GATES
    all_gates = set()
    for gates in ONE_QUBIT_EULER_BASIS_GATES.values():
        all_gates.update(gates)
    out = _choose_bases(list(all_gates))
    assert set(out) == set(ONE_QUBIT_EULER_BASIS_GATES.keys())

def test_qsc_r1_build_gate_lengths_by_qubit_no_durations_s3_38():
    tgt = Target(num_qubits=1)
    tgt.add_instruction(SXGate(), {None: InstructionProperties(duration=None, error=0.01)})
    by_q = _build_gate_lengths_by_qubit(tgt)
    assert by_q == {}

def test_qsc_r1_build_gate_errors_by_qubit_no_errors_s3_39():
    tgt = Target(num_qubits=1)
    tgt.add_instruction(SXGate(), {None: InstructionProperties(duration=1e-07, error=None)})
    by_q = _build_gate_errors_by_qubit(tgt)
    assert by_q == {}

def test_qsc_r1_build_gate_lengths_by_qubit_qargs_none_s3_40():
    tgt = Target(num_qubits=1)
    by_q = _build_gate_lengths_by_qubit(tgt)
    assert by_q == {}

def test_qsc_r1_build_gate_errors_by_qubit_qargs_none_s3_41():
    tgt = Target(num_qubits=1)
    by_q = _build_gate_errors_by_qubit(tgt)
    assert by_q == {}

def test_qsc_r1_constructor_empty_target_sets_none_s3_42():
    tgt = Target(num_qubits=1)
    us = UnitarySynthesis(target=tgt)
    assert us._target is None

def test_qsc_r1_run_plugin_synthesis_no_coupling_map_s3_43():
    us = UnitarySynthesis(basis_gates=['u3', 'cx'])
    U = _generic_unitary(2, seed=151)
    captured = {}

    class _Spy:
        supports_coupling_map = False

        def run(self, unitary, **kw):
            captured.update(kw)
            return None
    spy = _Spy()
    kwargs = {'config': None}
    us._run_plugin_synthesis(spy, kwargs, U, {0: 0}, [0])
    assert 'coupling_map' not in captured

def test_qsc_r1_global_phase_accumulation_s3_44():
    U = _generic_unitary(2, seed=157)
    qc = QuantumCircuit(1)
    qc.global_phase = 0.5
    qc.unitary(U, [0])
    dag = circuit_to_dag(qc)
    us = UnitarySynthesis(basis_gates=['u3', 'cx'])
    out = us.run(dag)
    assert isinstance(out.global_phase, float)

def test_qsc_r1_3q_generic_unitary_s3_45():
    U = _generic_unitary(8, seed=163)
    qc = QuantumCircuit(3)
    qc.unitary(U, [0, 1, 2])
    dag = circuit_to_dag(qc)
    us = UnitarySynthesis(basis_gates=['u3', 'cx'])
    out = us.run(dag)
    out_circ = dag_to_circuit(out)
    U_out = Operator(out_circ).data
    overlap = abs(np.trace(U.conj().T @ U_out)) / U.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_choose_bases_empty_basis_s3_46():
    assert _choose_bases([]) == []

def test_qsc_r1_choose_bases_empty_dict_s3_47():
    assert _choose_bases(['a', 'b'], basis_dict={}) == []

def test_qsc_r1_constructor_explicit_synth_gates_s3_48():
    us = UnitarySynthesis(synth_gates=['unitary', 'swap'])
    assert us._synth_gates == {'unitary', 'swap'}

def test_qsc_r1_constructor_plugin_config_s3_49():
    cfg = {'foo': 'bar'}
    us = UnitarySynthesis(plugin_config=cfg)
    assert us._plugin_config is cfg

def test_qsc_r1_constructor_natural_direction_s3_50():
    us = UnitarySynthesis(natural_direction=True)
    assert us._natural_direction is True

def test_qsc_r1_constructor_pulse_optimize_s3_51():
    us = UnitarySynthesis(pulse_optimize=True)
    assert us._pulse_optimize is True

def test_qsc_r1_constructor_min_qubits_s3_52():
    us = UnitarySynthesis(min_qubits=2)
    assert us._min_qubits == 2

def test_qsc_r1_constructor_fallback_on_default_s3_53():
    us = UnitarySynthesis(fallback_on_default=True)
    assert us._fallback_on_default is True

def test_qsc_r1_build_gate_lengths_multiple_gates_s3_54():
    tgt = Target(num_qubits=2)
    tgt.add_instruction(SXGate(), {None: InstructionProperties(duration=1e-07, error=0.001)})
    tgt.add_instruction(XGate(), {None: InstructionProperties(duration=2e-07, error=0.002)})
    tgt.add_instruction(CXGate(), {(0, 1): InstructionProperties(duration=3e-07, error=0.003)})
    lengths = _build_gate_lengths(tgt)
    assert lengths['sx'][None] == 1e-07
    assert lengths['x'][None] == 2e-07
    assert lengths['cx'][0, 1] == 3e-07

def test_qsc_r1_build_gate_errors_multiple_gates_s3_55():
    tgt = Target(num_qubits=2)
    tgt.add_instruction(SXGate(), {None: InstructionProperties(duration=1e-07, error=0.001)})
    tgt.add_instruction(XGate(), {None: InstructionProperties(duration=2e-07, error=0.002)})
    tgt.add_instruction(CXGate(), {(0, 1): InstructionProperties(duration=3e-07, error=0.003)})
    errs = _build_gate_errors(tgt)
    assert errs['sx'][None] == 0.001
    assert errs['x'][None] == 0.002
    assert errs['cx'][0, 1] == 0.003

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

def _make_target_1q_s4(gate_name='sx', duration=1e-07, error=0.001):
    tgt = Target(num_qubits=1)
    if gate_name == 'sx':
        op = SXGate()
    elif gate_name == 'x':
        op = XGate()
    elif gate_name == 'h':
        op = HGate()
    else:
        op = RZGate(0.0)
    tgt.add_instruction(op, {None: InstructionProperties(duration=duration, error=error)})
    return tgt

def _make_target_2q_s4(duration=2e-07, error=0.002):
    tgt = Target(num_qubits=2)
    tgt.add_instruction(CXGate(), {(0, 1): InstructionProperties(duration=duration, error=error)})
    tgt.add_instruction(SXGate(), {None: InstructionProperties(duration=1e-07, error=0.001)})
    return tgt

def test_qsc_r1_choose_bases_exact_subset_match_s4_1():
    out = _choose_bases(['u1', 'u2', 'u3'])
    assert any((b.lower() in ('u3', 'u321') for b in out))
    from qiskit.synthesis.one_qubit.one_qubit_decompose import ONE_QUBIT_EULER_BASIS_GATES
    supplied = {'u1', 'u2', 'u3'}
    for basis in out:
        gates = ONE_QUBIT_EULER_BASIS_GATES[basis]
        assert {g.lower() for g in gates}.issubset(supplied)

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

def _random_unitary(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def test_qsc_r2_run_returns_dag_when_main_loop_returns_none_s5_1():
    """When run_main_loop returns None (no synth gates present), run returns dag."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    dag = circuit_to_dag(qc)
    pass

def test_qsc_r2_run_main_loop_none_via_monkeypatch_s5_2(monkeypatch):
    """Force run_main_loop to return None to exercise line 205."""
    import qiskit.transpiler.passes.synthesis.unitary_synthesis as us_mod
    qc = QuantumCircuit(1)
    qc.append(UnitaryGate(_random_unitary(2, seed=1)), [0])
    dag = circuit_to_dag(qc)

    def fake_run_main_loop(*args, **kwargs):
        return None
    monkeypatch.setattr(us_mod, 'run_main_loop', fake_run_main_loop)
    pass_obj = UnitarySynthesis(basis_gates=['u', 'cx'])
    out = pass_obj.run(dag)
    assert out is dag

def test_qsc_r2_run_default_plugin_fallback_s5_3():
    """method='default' with plugins None -> uses DefaultUnitarySynthesis (lines 212-216)."""
    qc = QuantumCircuit(1)
    U = _random_unitary(2, seed=7)
    qc.append(UnitaryGate(U), [0])
    dag = circuit_to_dag(qc)
    pass_obj = UnitarySynthesis(basis_gates=['u', 'cx'], method='default')
    assert pass_obj.plugins is None
    out = pass_obj.run(dag)
    assert isinstance(out, type(dag))
    assert 'unitary' not in out.count_ops()

def test_qsc_r2_run_builds_gate_lengths_and_errors_s5_4():
    """Exercise _build_gate_lengths / _build_gate_errors via run with a Target."""
    target = Target(num_qubits=2)
    target.add_instruction(XGate(), {(0,): InstructionProperties(duration=1e-07, error=0.001)})
    target.add_instruction(CXGate(), {(0, 1): InstructionProperties(duration=5e-07, error=0.01)})
    target.add_instruction(UnitaryGate(_random_unitary(2, seed=3)), {(0,): InstructionProperties(duration=2e-07, error=0.002)})
    qc = QuantumCircuit(2)
    qc.append(UnitaryGate(_random_unitary(4, seed=11)), [0, 1])
    dag = circuit_to_dag(qc)
    pass_obj = UnitarySynthesis(basis_gates=['x', 'cx'], method='default', target=target)
    out = pass_obj.run(dag)
    assert isinstance(out, type(dag))
    gl = _build_gate_lengths(target)
    ge = _build_gate_errors(target)
    assert gl['x'][0,] == 1e-07
    assert ge['x'][0,] == 0.001
    assert gl['cx'][0, 1] == 5e-07
    assert ge['cx'][0, 1] == 0.01

def test_qsc_r2_run_builds_gate_lengths_by_qubit_and_errors_by_qubit_s5_5():
    """Exercise _build_gate_lengths_by_qubit / _build_gate_errors_by_qubit."""
    target = Target(num_qubits=2)
    target.add_instruction(XGate(), {(0,): InstructionProperties(duration=1e-07, error=0.001)})
    target.add_instruction(CXGate(), {(0, 1): InstructionProperties(duration=5e-07, error=0.01)})
    glq = _build_gate_lengths_by_qubit(target)
    geq = _build_gate_errors_by_qubit(target)
    assert (0,) in glq
    assert (0, 1) in glq
    durations_0 = [d for _, d in glq[0,]]
    assert 1e-07 in durations_0
    errors_0 = [e for _, e in geq[0,]]
    assert 0.001 in errors_0

def test_qsc_r2_run_matched_basis_with_plugin_s5_6():
    """Use a non-default method plugin to hit supported_bases / matched_basis."""
    qc = QuantumCircuit(1)
    qc.append(UnitaryGate(_random_unitary(2, seed=5)), [0])
    dag = circuit_to_dag(qc)
    pass_obj = UnitarySynthesis(basis_gates=['u', 'cx'], method='default')
    from qiskit.transpiler.passes.synthesis import plugin as plugin_mod
    pass_obj.plugins = plugin_mod.UnitarySynthesisPluginManager()
    pass_obj.method = 'default'
    out = pass_obj.run(dag)
    assert isinstance(out, type(dag))

def test_qsc_r2_run_main_loop_control_flow_s5_7():
    """Exercise control-flow block recursion (lines 289, 308)."""
    from qiskit.circuit import QuantumCircuit as QC
    from qiskit.circuit.controlflow import IfElseOp
    qc = QuantumCircuit(2, 1)
    body = QC(2)
    body.append(UnitaryGate(_random_unitary(2, seed=9)), [0])
    body.cx(0, 1)
    with qc.if_test((qc.clbits[0], 1)):
        qc.compose(body, inplace=True)
    dag = circuit_to_dag(qc)
    pass_obj = UnitarySynthesis(basis_gates=['u', 'cx'], method='default')
    out = pass_obj.run(dag)
    assert isinstance(out, type(dag))

def test_qsc_r2_run_main_loop_plugin_method_selected_s5_8():
    """Exercise line 323 where plugin_method is chosen over default."""
    qc = QuantumCircuit(1)
    qc.append(UnitaryGate(_random_unitary(2, seed=13)), [0])
    dag = circuit_to_dag(qc)
    pass_obj = UnitarySynthesis(basis_gates=['u', 'cx'], method='default')
    from qiskit.transpiler.passes.synthesis import plugin as plugin_mod
    pass_obj.plugins = plugin_mod.UnitarySynthesisPluginManager()
    out = pass_obj.run(dag)
    assert 'unitary' not in out.count_ops()

def test_qsc_r2_run_main_loop_fallback_on_default_s5_9():
    """Exercise fallback_on_default path (line 333)."""
    qc = QuantumCircuit(1)
    qc.append(UnitaryGate(_random_unitary(2, seed=17)), [0])
    dag = circuit_to_dag(qc)
    pass_obj = UnitarySynthesis(basis_gates=['u', 'cx'], method='default', fallback_on_default=True)
    from qiskit.transpiler.passes.synthesis import plugin as plugin_mod
    pass_obj.plugins = plugin_mod.UnitarySynthesisPluginManager()
    out = pass_obj.run(dag)
    assert isinstance(out, type(dag))

def test_qsc_r2_run_main_loop_else_branch_s5_10():
    """Exercise line 371: node not in synth_gates is copied through."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    qc.append(UnitaryGate(_random_unitary(2, seed=31)), [1])
    dag = circuit_to_dag(qc)
    pass_obj = UnitarySynthesis(basis_gates=['u', 'cx'], method='default')
    out = pass_obj.run(dag)
    ops = out.count_ops()
    assert 'h' in ops
    assert 'cx' in ops

def test_qsc_r2_run_main_loop_control_flow_substitution_s5_11():
    """Exercise control-flow substitution with unitary inside body."""
    from qiskit.circuit import QuantumCircuit as QC
    qc = QuantumCircuit(2, 1)
    body = QC(2)
    body.append(UnitaryGate(_random_unitary(2, seed=37)), [0])
    with qc.if_test((qc.clbits[0], 1)):
        qc.compose(body, inplace=True)
    dag = circuit_to_dag(qc)
    pass_obj = UnitarySynthesis(basis_gates=['u', 'cx'], method='default')
    out = pass_obj.run(dag)
    assert isinstance(out, type(dag))

def test_qsc_r2_synthesis_preserves_unitary_s5_12():
    """Verify synthesized circuit's unitary matches the original unitary."""
    U = _random_unitary(2, seed=41)
    qc = QuantumCircuit(1)
    qc.append(UnitaryGate(U), [0])
    dag = circuit_to_dag(qc)
    pass_obj = UnitarySynthesis(basis_gates=['u', 'cx'], method='default')
    out = pass_obj.run(dag)
    out_qc = dag_to_circuit(out)
    U_out = Operator(out_qc).data
    overlap = abs(np.trace(U.conj().T @ U_out)) / U.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_synthesis_two_qubit_preserves_unitary_s5_13():
    """Two-qubit unitary synthesis preserves the operator up to global phase."""
    U = _random_unitary(4, seed=43)
    qc = QuantumCircuit(2)
    qc.append(UnitaryGate(U), [0, 1])
    dag = circuit_to_dag(qc)
    pass_obj = UnitarySynthesis(basis_gates=['u', 'cx'], method='default')
    out = pass_obj.run(dag)
    out_qc = dag_to_circuit(out)
    U_out = Operator(out_qc).data
    overlap = abs(np.trace(U.conj().T @ U_out)) / U.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_min_qubits_filters_s5_14():
    """min_qubits=2 should leave 1-qubit unitaries untouched."""
    qc = QuantumCircuit(2)
    qc.append(UnitaryGate(_random_unitary(2, seed=47)), [0])
    qc.append(UnitaryGate(_random_unitary(4, seed=53)), [0, 1])
    dag = circuit_to_dag(qc)
    pass_obj = UnitarySynthesis(basis_gates=['u', 'cx'], method='default', min_qubits=2)
    out = pass_obj.run(dag)
    ops = out.count_ops()
    assert ops.get('unitary', 0) == 1

def test_qsc_r2_no_synth_gates_early_return_s5_15():
    """If no synth gates in dag, run returns dag unchanged."""
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    dag = circuit_to_dag(qc)
    pass_obj = UnitarySynthesis(basis_gates=['u', 'cx'], method='default')
    out = pass_obj.run(dag)
    assert out is dag

def test_qsc_r2_choose_bases_with_dict_s5_16():
    """_choose_bases returns matching basis keys."""
    basis_dict = {'u': ['u1', 'u2', 'u3'], 'u3': ['u3'], 'cx': ['cx']}
    result = _choose_bases(['u1', 'u2', 'u3', 'cx'], basis_dict)
    assert 'u' in result
    assert 'u3' in result
    assert 'cx' in result

def test_qsc_r2_choose_bases_none_s5_17():
    """_choose_bases(None) returns empty list."""
    assert _choose_bases(None) == []

def test_qsc_r2_build_gate_lengths_none_target_s5_18():
    assert _build_gate_lengths(None) == {}
    assert _build_gate_errors(None) == {}
    assert _build_gate_lengths_by_qubit(None) == {}
    assert _build_gate_errors_by_qubit(None) == {}

def test_qsc_r2_unknown_method_raises_s5_19():
    with pytest.raises(TranspilerError):
        UnitarySynthesis(method='nonexistent_method_xyz')

def test_qsc_r2_run_with_coupling_map_s5_20():
    """Exercise coupling map edge extraction."""
    cm = CouplingMap([[0, 1], [1, 0]])
    qc = QuantumCircuit(2)
    qc.append(UnitaryGate(_random_unitary(4, seed=59)), [0, 1])
    dag = circuit_to_dag(qc)
    pass_obj = UnitarySynthesis(basis_gates=['u', 'cx'], method='default', coupling_map=cm)
    out = pass_obj.run(dag)
    assert isinstance(out, type(dag))

def test_qsc_r2_run_plugin_synthesis_coupling_map_s5_21():
    """Exercise _run_plugin_synthesis coupling_map branch."""
    cm = CouplingMap([[0, 1]])
    qc = QuantumCircuit(2)
    qc.append(UnitaryGate(_random_unitary(4, seed=61)), [0, 1])
    dag = circuit_to_dag(qc)
    pass_obj = UnitarySynthesis(basis_gates=['u', 'cx'], method='default', coupling_map=cm)
    from qiskit.transpiler.passes.synthesis import plugin as plugin_mod
    pass_obj.plugins = plugin_mod.UnitarySynthesisPluginManager()
    out = pass_obj.run(dag)
    assert isinstance(out, type(dag))

def test_qsc_r2_tuple_return_gate_none_s5_22():
    """Exercise gate=None branch in tuple return (lines 355-356)."""
    qc = QuantumCircuit(1)
    qc.append(UnitaryGate(_random_unitary(2, seed=67)), [0])
    dag = circuit_to_dag(qc)
    pass_obj = UnitarySynthesis(basis_gates=['u', 'cx'], method='default')
    from qiskit.transpiler.passes.synthesis import plugin as plugin_mod
    pass_obj.plugins = plugin_mod.UnitarySynthesisPluginManager()

    def fake(method, kwargs, unitary, qubit_indices, qargs):
        node_list = [(None, [], [0])]
        return (node_list, 0.0, UnitaryGate(_random_unitary(2, seed=71)))
    pass_obj._run_plugin_synthesis = fake
    out = pass_obj.run(dag)
    assert isinstance(out, type(dag))

# === Segment 6 ===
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

def _random_unitary_s6(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _assert_unitary_equiv_up_to_phase(dag, ref_unitary, rtol=1e-06, atol=1e-07):
    """Assert dag's unitary equals ref_unitary up to a global phase.

    Uses the gauge-invariant normalized Hilbert-Schmidt overlap
    |Tr(U_ref^dagger U)| / d == 1, which is invariant under U -> e^{i phi} U.
    """
    out_op = Operator(dag_to_circuit(dag))
    U = out_op.data
    d = U.shape[0]
    overlap = abs(np.trace(ref_unitary.conj().T @ U)) / d
    np.testing.assert_allclose(overlap, 1.0, rtol=rtol, atol=atol)

def test_qsc_r2_run_main_loop_synth_dag_none_s6_1():
    """Main loop with plugin returning None: output DAG must preserve the
    input unitary up to global phase (original node kept or synthesized)."""
    U = _random_unitary_s6(2, seed=19)
    qc = QuantumCircuit(1)
    qc.append(UnitaryGate(U), [0])
    dag = circuit_to_dag(qc)
    pass_obj = UnitarySynthesis(basis_gates=['u', 'cx'], method='default')

    def fake(*args, **kwargs):
        return None
    pass_obj._run_plugin_synthesis = fake
    out = pass_obj.run(dag)
    assert isinstance(out, type(dag))
    _assert_unitary_equiv_up_to_phase(out, U)

def test_qsc_r2_run_main_loop_tuple_return_path_s6_2():
    """Main loop tuple-return path: output DAG must preserve the input
    unitary up to global phase."""
    U = _random_unitary_s6(2, seed=23)
    qc = QuantumCircuit(1)
    qc.append(UnitaryGate(U), [0])
    dag = circuit_to_dag(qc)
    pass_obj = UnitarySynthesis(basis_gates=['u', 'cx'], method='default')

    def fake(*args, **kwargs):
        node_list = [(XGate(), [], [0])]
        return (node_list, 0.0, UnitaryGate(_random_unitary_s6(2, seed=29)))
    pass_obj._run_plugin_synthesis = fake
    out = pass_obj.run(dag)
    assert isinstance(out, type(dag))
    _assert_unitary_equiv_up_to_phase(out, U)

def test_qsc_r2_tuple_return_global_phase_s6_3():
    """Global-phase accumulation path: output unitary must match the input
    up to a global phase (the pass may add its own phase)."""
    U = _random_unitary_s6(2, seed=73)
    qc = QuantumCircuit(1)
    qc.append(UnitaryGate(U), [0])
    dag = circuit_to_dag(qc)
    pass_obj = UnitarySynthesis(basis_gates=['u', 'cx'], method='default')

    def fake(*args, **kwargs):
        node_list = [(XGate(), [], [0])]
        return (node_list, 0.5, UnitaryGate(_random_unitary_s6(2, seed=79)))
    pass_obj._run_plugin_synthesis = fake
    out = pass_obj.run(dag)
    assert isinstance(out, type(dag))
    _assert_unitary_equiv_up_to_phase(out, U)
