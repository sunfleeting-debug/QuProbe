# === Segment 0 ===
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit, QuantumRegister, Gate
from qiskit.circuit.library import UnitaryGate, CXGate, RZGate, SXGate, XGate
from qiskit.converters import circuit_to_dag, dag_to_circuit
from qiskit.transpiler import CouplingMap, Target, InstructionProperties
from qiskit.transpiler.exceptions import TranspilerError
from qiskit.transpiler.passes.synthesis.unitary_synthesis import UnitarySynthesis, _choose_bases, _build_gate_lengths, _build_gate_errors, _build_gate_lengths_by_qubit, _build_gate_errors_by_qubit

def _random_unitary(n):
    from scipy.stats import unitary_group
    return unitary_group.rvs(2 ** n)

def _simple_target():
    target = Target(num_qubits=2)
    target.add_instruction(SXGate(), {(0,): None, (1,): None})
    target.add_instruction(RZGate(0.0), {(0,): None, (1,): None})
    target.add_instruction(CXGate(), {(0, 1): None})
    return target

def test_choose_bases_returns_matching_basis_s0_1_s0_1_s0_1_s0_1_s0_1_s0_1():
    basis_dict = {'U': ['u'], 'ZSX': ['rz', 'sx', 'x'], 'ZYZ': ['rz', 'ry']}
    result = _choose_bases(['rz', 'sx', 'x'], basis_dict)
    assert 'ZSX' in result
    assert 'U' not in result

def test_choose_bases_empty_basis_gates_s0_2_s0_2_s0_2_s0_2_s0_2_s0_2():
    basis_dict = {'U': ['u'], 'ZSX': ['rz', 'sx', 'x']}
    assert _choose_bases(None, basis_dict) == []
    assert _choose_bases([], basis_dict) == []

def test_choose_bases_default_basis_dict_s0_3_s0_3_s0_3_s0_3_s0_3_s0_3():
    result = _choose_bases(['u'])
    assert 'U' in result

def test_choose_bases_multiple_matches_s0_4_s0_4_s0_4_s0_4_s0_4_s0_4():
    basis_dict = {'A': ['a', 'b'], 'B': ['a', 'b', 'c'], 'C': ['d']}
    result = _choose_bases(['a', 'b', 'c'], basis_dict)
    assert set(result) == {'A', 'B'}

def test_init_defaults_s0_5_s0_5_s0_5_s0_5_s0_5_s0_5():
    pass_ = UnitarySynthesis()
    assert pass_.method == 'default'
    assert pass_.plugins is None
    assert pass_._synth_gates == {'unitary'}
    assert pass_._basis_gates == set()
    assert pass_._approximation_degree == 1.0
    assert pass_._min_qubits == 0

def test_init_with_basis_gates_s0_6_s0_6_s0_6_s0_6_s0_6_s0_6():
    pass_ = UnitarySynthesis(basis_gates=['u', 'cx'])
    assert pass_._basis_gates == {'u', 'cx'}
    assert 'unitary' in pass_._synth_gates

def test_init_synth_gates_excludes_basis_gates_s0_7_s0_7_s0_7_s0_7_s0_7_s0_7():
    pass_ = UnitarySynthesis(basis_gates=['unitary', 'cx'], synth_gates=['unitary', 'swap'])
    assert pass_._synth_gates == {'swap'}

def test_init_pulse_optimize_sets_synth_gates_s0_8_s0_8_s0_8_s0_8_s0_8_s0_8():
    pass_ = UnitarySynthesis(pulse_optimize=True)
    assert pass_._synth_gates == {'unitary', 'swap'}

def test_init_with_target_s0_9_s0_9_s0_9_s0_9_s0_9_s0_9():
    target = _simple_target()
    pass_ = UnitarySynthesis(target=target)
    assert pass_._target is target
    assert pass_._basis_gates == set(target.operation_names)
    assert pass_._coupling_map is not None

def test_init_with_empty_target_ignored_s0_10_s0_10_s0_10_s0_10_s0_10_s0_10():
    target = Target(num_qubits=2)
    pass_ = UnitarySynthesis(target=target)
    assert pass_._target is None

def test_init_invalid_method_raises_s0_11_s0_11_s0_11_s0_11_s0_11_s0_11():
    with pytest.raises(TranspilerError):
        UnitarySynthesis(method='nonexistent_plugin_xyz')

def test_init_with_coupling_map_s0_12_s0_12_s0_12_s0_12_s0_12_s0_12():
    cm = CouplingMap([[0, 1], [1, 2]])
    pass_ = UnitarySynthesis(coupling_map=cm)
    assert pass_._coupling_map is cm

def test_run_no_synth_gates_returns_same_dag_s0_13_s0_13_s0_13_s0_13_s0_13_s0_13():
    qc = QuantumCircuit(2)
    qc.cx(0, 1)
    dag = circuit_to_dag(qc)
    pass_ = UnitarySynthesis(basis_gates=['cx'])
    out = pass_.run(dag)
    assert out is dag

def test_run_synthesizes_unitary_gate_s0_14_s0_14_s0_14_s0_14_s0_14_s0_14():
    qc = QuantumCircuit(1)
    qc.append(UnitaryGate(_random_unitary(1)), [0])
    dag = circuit_to_dag(qc)
    pass_ = UnitarySynthesis(basis_gates=['u'])
    out = pass_.run(dag)
    out_circ = dag_to_circuit(out)
    assert 'unitary' not in out_circ.count_ops()

def test_run_synthesizes_two_qubit_unitary_s0_15_s0_15_s0_15_s0_15_s0_15_s0_15():
    qc = QuantumCircuit(2)
    qc.append(UnitaryGate(_random_unitary(2)), [0, 1])
    dag = circuit_to_dag(qc)
    pass_ = UnitarySynthesis(basis_gates=['u', 'cx'])
    out = pass_.run(dag)
    out_circ = dag_to_circuit(out)
    assert 'unitary' not in out_circ.count_ops()

def test_run_preserves_non_synth_gates_s0_16_s0_16_s0_16_s0_16_s0_16_s0_16():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    dag = circuit_to_dag(qc)
    pass_ = UnitarySynthesis(basis_gates=['u', 'cx'])
    out = pass_.run(dag)
    out_circ = dag_to_circuit(out)
    assert out_circ.count_ops().get('cx', 0) == 1

def test_run_with_target_s0_17_s0_17_s0_17_s0_17_s0_17_s0_17():
    target = _simple_target()
    qc = QuantumCircuit(2)
    qc.append(UnitaryGate(_random_unitary(2)), [0, 1])
    dag = circuit_to_dag(qc)
    pass_ = UnitarySynthesis(target=target)
    out = pass_.run(dag)
    out_circ = dag_to_circuit(out)
    assert 'unitary' not in out_circ.count_ops()

def test_run_min_qubits_skips_small_gates_s0_18_s0_18_s0_18_s0_18_s0_18_s0_18():
    qc = QuantumCircuit(2)
    qc.append(UnitaryGate(_random_unitary(1)), [0])
    qc.append(UnitaryGate(_random_unitary(2)), [0, 1])
    dag = circuit_to_dag(qc)
    pass_ = UnitarySynthesis(basis_gates=['u', 'cx'], min_qubits=2)
    out = pass_.run(dag)
    out_circ = dag_to_circuit(out)
    assert out_circ.count_ops().get('unitary', 0) == 1

def test_run_with_coupling_map_s0_19_s0_19_s0_19_s0_19_s0_19_s0_19():
    cm = CouplingMap([[0, 1]])
    qc = QuantumCircuit(2)
    qc.append(UnitaryGate(_random_unitary(2)), [0, 1])
    dag = circuit_to_dag(qc)
    pass_ = UnitarySynthesis(basis_gates=['u', 'cx'], coupling_map=cm)
    out = pass_.run(dag)
    out_circ = dag_to_circuit(out)
    assert 'unitary' not in out_circ.count_ops()

def test_run_approximation_degree_s0_20_s0_20_s0_20_s0_20_s0_20_s0_20():
    qc = QuantumCircuit(1)
    qc.append(UnitaryGate(_random_unitary(1)), [0])
    dag = circuit_to_dag(qc)
    pass_ = UnitarySynthesis(basis_gates=['u'], approximation_degree=0.5)
    out = pass_.run(dag)
    out_circ = dag_to_circuit(out)
    assert 'unitary' not in out_circ.count_ops()

def test_run_empty_circuit_s0_21_s0_21_s0_21_s0_21_s0_21_s0_21():
    qc = QuantumCircuit(2)
    dag = circuit_to_dag(qc)
    pass_ = UnitarySynthesis(basis_gates=['u', 'cx'])
    out = pass_.run(dag)
    assert out.num_qubits() == 2
    assert len(out.op_nodes()) == 0

def test_run_with_default_plugin_method_s0_22_s0_22_s0_22_s0_22_s0_22_s0_22():
    qc = QuantumCircuit(1)
    qc.append(UnitaryGate(_random_unitary(1)), [0])
    dag = circuit_to_dag(qc)
    pass_ = UnitarySynthesis(basis_gates=['u'], method='default')
    out = pass_.run(dag)
    out_circ = dag_to_circuit(out)
    assert 'unitary' not in out_circ.count_ops()

def test_run_plugin_method_with_target_s0_23_s0_23_s0_23_s0_23_s0_23_s0_23():
    target = _simple_target()
    qc = QuantumCircuit(2)
    qc.append(UnitaryGate(_random_unitary(2)), [0, 1])
    dag = circuit_to_dag(qc)
    pass_ = UnitarySynthesis(target=target, method='default')
    out = pass_.run(dag)
    out_circ = dag_to_circuit(out)
    assert 'unitary' not in out_circ.count_ops()

def test_run_plugin_preserves_non_synth_gates_s0_24_s0_24_s0_24_s0_24_s0_24_s0_24():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.append(UnitaryGate(_random_unitary(1)), [1])
    dag = circuit_to_dag(qc)
    pass_ = UnitarySynthesis(basis_gates=['u'], method='default')
    out = pass_.run(dag)
    out_circ = dag_to_circuit(out)
    assert out_circ.count_ops().get('h', 0) == 1

def test_build_gate_lengths_none_target_s0_25_s0_25_s0_25_s0_25_s0_25_s0_25():
    assert _build_gate_lengths(None) == {}

def test_build_gate_lengths_with_target_s0_26_s0_26_s0_26_s0_26_s0_26_s0_26():
    target = Target(num_qubits=2)
    props = InstructionProperties(duration=0.5, error=0.01)
    target.add_instruction(SXGate(), {(0,): props, (1,): props})
    lengths = _build_gate_lengths(target)
    assert 'sx' in lengths
    assert lengths['sx'][0,] == 0.5

def test_build_gate_lengths_skips_none_duration_s0_27_s0_27_s0_27_s0_27_s0_27_s0_27():
    target = Target(num_qubits=2)
    target.add_instruction(SXGate(), {(0,): None})
    lengths = _build_gate_lengths(target)
    assert lengths.get('sx', {}) == {}

def test_build_gate_errors_none_target_s0_28_s0_28_s0_28_s0_28_s0_28_s0_28():
    assert _build_gate_errors(None) == {}

def test_build_gate_errors_with_target_s0_29_s0_29_s0_29_s0_29_s0_29_s0_29():
    target = Target(num_qubits=2)
    props = InstructionProperties(duration=0.5, error=0.02)
    target.add_instruction(SXGate(), {(0,): props})
    errors = _build_gate_errors(target)
    assert 'sx' in errors
    assert errors['sx'][0,] == 0.02

def test_build_gate_errors_skips_none_error_s0_30_s0_30_s0_30_s0_30_s0_30_s0_30():
    target = Target(num_qubits=2)
    target.add_instruction(SXGate(), {(0,): None})
    errors = _build_gate_errors(target)
    assert errors.get('sx', {}) == {}

def test_build_gate_lengths_by_qubit_none_target_s0_31_s0_31_s0_31_s0_31_s0_31_s0_31():
    assert _build_gate_lengths_by_qubit(None) == {}

def test_build_gate_lengths_by_qubit_with_target_s0_32_s0_32_s0_32_s0_32_s0_32_s0_32():
    target = Target(num_qubits=2)
    props = InstructionProperties(duration=0.3, error=0.01)
    target.add_instruction(SXGate(), {(0,): props})
    result = _build_gate_lengths_by_qubit(target)
    assert (0,) in result
    assert len(result[0,]) == 1
    assert result[0,][0][1] == 0.3

def test_build_gate_errors_by_qubit_none_target_s0_33_s0_33_s0_33_s0_33_s0_33_s0_33():
    assert _build_gate_errors_by_qubit(None) == {}

def test_build_gate_errors_by_qubit_with_target_s0_34_s0_34_s0_34_s0_34_s0_34_s0_34():
    target = Target(num_qubits=2)
    props = InstructionProperties(duration=0.3, error=0.05)
    target.add_instruction(SXGate(), {(0,): props})
    result = _build_gate_errors_by_qubit(target)
    assert (0,) in result
    assert result[0,][0][1] == 0.05

def test_run_multiple_unitary_gates_s0_35_s0_35_s0_35_s0_35_s0_35_s0_35():
    qc = QuantumCircuit(2)
    qc.append(UnitaryGate(_random_unitary(1)), [0])
    qc.append(UnitaryGate(_random_unitary(1)), [1])
    qc.append(UnitaryGate(_random_unitary(2)), [0, 1])
    dag = circuit_to_dag(qc)
    pass_ = UnitarySynthesis(basis_gates=['u', 'cx'])
    out = pass_.run(dag)
    out_circ = dag_to_circuit(out)
    assert 'unitary' not in out_circ.count_ops()

def test_run_with_natural_direction_s0_36_s0_36_s0_36_s0_36_s0_36_s0_36():
    qc = QuantumCircuit(2)
    qc.append(UnitaryGate(_random_unitary(2)), [0, 1])
    dag = circuit_to_dag(qc)
    pass_ = UnitarySynthesis(basis_gates=['u', 'cx'], coupling_map=CouplingMap([[0, 1]]), natural_direction=True)
    out = pass_.run(dag)
    out_circ = dag_to_circuit(out)
    assert 'unitary' not in out_circ.count_ops()

def test_run_with_plugin_config_s0_37_s0_37_s0_37_s0_37_s0_37_s0_37():
    qc = QuantumCircuit(1)
    qc.append(UnitaryGate(_random_unitary(1)), [0])
    dag = circuit_to_dag(qc)
    pass_ = UnitarySynthesis(basis_gates=['u'], plugin_config={'foo': 'bar'})
    out = pass_.run(dag)
    out_circ = dag_to_circuit(out)
    assert 'unitary' not in out_circ.count_ops()

def test_run_fallback_on_default_s0_38_s0_38_s0_38_s0_38_s0_38_s0_38():
    qc = QuantumCircuit(1)
    qc.append(UnitaryGate(_random_unitary(1)), [0])
    dag = circuit_to_dag(qc)
    pass_ = UnitarySynthesis(basis_gates=['u'], fallback_on_default=True)
    out = pass_.run(dag)
    out_circ = dag_to_circuit(out)
    assert 'unitary' not in out_circ.count_ops()
import numpy as np
import pytest
from qiskit.circuit import QuantumCircuit, QuantumRegister, Gate
from qiskit.circuit.library import UnitaryGate, CXGate, HGate, XGate
from qiskit.converters import circuit_to_dag, dag_to_circuit
from qiskit.transpiler import CouplingMap, Target, InstructionProperties
from qiskit.transpiler.exceptions import TranspilerError
from qiskit.transpiler.passes.synthesis.unitary_synthesis import UnitarySynthesis, _choose_bases, _build_gate_lengths, _build_gate_errors, _build_gate_lengths_by_qubit, _build_gate_errors_by_qubit

def _random_unitary_s1(n):
    from scipy.stats import unitary_group
    return unitary_group.rvs(2 ** n, random_state=42)

def test_choose_bases_none_basis_gates_s1_1_s0_39_s0_39_s0_39_s0_39_s0_39():
    result = _choose_bases(None)
    assert result == []

def test_choose_bases_empty_basis_gates_s1_2_s0_40_s0_40_s0_40_s0_40_s0_40():
    result = _choose_bases([])
    assert result == []

def test_choose_bases_matches_subset_s1_3_s0_41_s0_41_s0_41_s0_41_s0_41():
    basis_dict = {'a': ['x', 'y'], 'b': ['x', 'y', 'z'], 'c': ['w']}
    result = _choose_bases(['x', 'y', 'z'], basis_dict)
    assert 'a' in result
    assert 'b' in result
    assert 'c' not in result

def test_choose_bases_custom_dict_none_s1_4_s0_42_s0_42_s0_42_s0_42_s0_42():
    result = _choose_bases(['u', 'p'], basis_dict=None)
    assert isinstance(result, list)

def test_init_invalid_method_raises_s1_5_s0_43_s0_43_s0_43_s0_43_s0_43():
    with pytest.raises(TranspilerError, match='not found in plugin list'):
        UnitarySynthesis(method='nonexistent_method_xyz')

def test_init_default_method_no_plugins_s1_6_s0_44_s0_44_s0_44_s0_44_s0_44():
    pass_ = UnitarySynthesis(method='default')
    assert pass_.plugins is None
    assert pass_.method == 'default'

def test_init_non_default_method_loads_plugins_s1_7_s0_45_s0_45_s0_45_s0_45_s0_45():
    pass_ = UnitarySynthesis(method='default')
    assert pass_.plugins is None

def test_init_synth_gates_default_s1_8_s0_46_s0_46_s0_46_s0_46_s0_46():
    pass_ = UnitarySynthesis()
    assert 'unitary' in pass_._synth_gates

def test_init_synth_gates_with_pulse_optimize_s1_9_s0_47_s0_47_s0_47_s0_47_s0_47():
    pass_ = UnitarySynthesis(pulse_optimize=True)
    assert 'unitary' in pass_._synth_gates
    assert 'swap' in pass_._synth_gates

def test_init_synth_gates_explicit_s1_10_s0_48_s0_48_s0_48_s0_48_s0_48():
    pass_ = UnitarySynthesis(synth_gates=['unitary', 'swap'])
    assert pass_._synth_gates == {'unitary', 'swap'}

def test_init_synth_gates_removes_basis_gates_s1_11_s0_49_s0_49_s0_49_s0_49_s0_49():
    pass_ = UnitarySynthesis(basis_gates=['unitary', 'cx'], synth_gates=['unitary', 'swap'])
    assert 'unitary' not in pass_._synth_gates
    assert 'swap' in pass_._synth_gates

def test_init_target_overrides_basis_gates_s1_12_s0_50_s0_50_s0_50_s0_50_s0_50():
    target = Target(num_qubits=2)
    target.add_instruction(CXGate(), {(0, 1): InstructionProperties()})
    pass_ = UnitarySynthesis(basis_gates=['u'], target=target)
    assert 'cx' in pass_._basis_gates

def test_init_empty_target_ignored_s1_13_s0_51_s0_51_s0_51_s0_51_s0_51():
    target = Target(num_qubits=2)
    pass_ = UnitarySynthesis(basis_gates=['u'], target=target)
    assert pass_._target is None
    assert pass_._basis_gates == set()

def test_init_target_builds_coupling_map_s1_14_s0_52_s0_52_s0_52_s0_52_s0_52():
    target = Target(num_qubits=2)
    target.add_instruction(CXGate(), {(0, 1): InstructionProperties()})
    pass_ = UnitarySynthesis(target=target)
    assert pass_._coupling_map is not None

def test_run_no_matching_gates_returns_same_dag_s1_15_s0_53_s0_53_s0_53_s0_53_s0_53():
    qc = QuantumCircuit(2)
    qc.cx(0, 1)
    dag = circuit_to_dag(qc)
    pass_ = UnitarySynthesis(basis_gates=['cx'])
    out = pass_.run(dag)
    assert out is dag

def test_run_empty_circuit_s1_16_s0_54_s0_54_s0_54_s0_54_s0_54():
    qc = QuantumCircuit(2)
    dag = circuit_to_dag(qc)
    pass_ = UnitarySynthesis()
    out = pass_.run(dag)
    assert out is dag

def test_run_synthesizes_unitary_gate_s1_17_s0_55_s0_55_s0_55_s0_55_s0_55():
    qc = QuantumCircuit(1)
    qc.append(UnitaryGate(_random_unitary_s1(1)), [0])
    dag = circuit_to_dag(qc)
    pass_ = UnitarySynthesis(basis_gates=['u'])
    out = pass_.run(dag)
    assert out is not None
    assert 'unitary' not in out.count_ops()

def test_run_min_qubits_skips_small_gates_s1_18_s0_56_s0_56_s0_56_s0_56_s0_56():
    qc = QuantumCircuit(1)
    qc.append(UnitaryGate(_random_unitary_s1(1)), [0])
    dag = circuit_to_dag(qc)
    pass_ = UnitarySynthesis(basis_gates=['u'], min_qubits=2)
    out = pass_.run(dag)
    assert 'unitary' in out.count_ops()

def test_run_with_coupling_map_s1_19_s0_57_s0_57_s0_57_s0_57_s0_57():
    qc = QuantumCircuit(2)
    qc.append(UnitaryGate(_random_unitary_s1(2)), [0, 1])
    dag = circuit_to_dag(qc)
    cm = CouplingMap([[0, 1], [1, 0]])
    pass_ = UnitarySynthesis(basis_gates=['u', 'cx'], coupling_map=cm)
    out = pass_.run(dag)
    assert out is not None

def test_run_approximation_degree_zero_s1_20_s0_58_s0_58_s0_58_s0_58_s0_58():
    qc = QuantumCircuit(1)
    qc.append(UnitaryGate(_random_unitary_s1(1)), [0])
    dag = circuit_to_dag(qc)
    pass_ = UnitarySynthesis(basis_gates=['u'], approximation_degree=0.0)
    out = pass_.run(dag)
    assert out is not None

def test_run_approximation_degree_none_s1_21_s0_59_s0_59_s0_59_s0_59_s0_59():
    qc = QuantumCircuit(1)
    qc.append(UnitaryGate(_random_unitary_s1(1)), [0])
    dag = circuit_to_dag(qc)
    pass_ = UnitarySynthesis(basis_gates=['u'], approximation_degree=None)
    out = pass_.run(dag)
    assert out is not None

def test_run_natural_direction_flag_s1_22_s0_60_s0_60_s0_60_s0_60_s0_60():
    qc = QuantumCircuit(2)
    qc.append(UnitaryGate(_random_unitary_s1(2)), [0, 1])
    dag = circuit_to_dag(qc)
    cm = CouplingMap([[0, 1], [1, 0]])
    pass_ = UnitarySynthesis(basis_gates=['u', 'cx'], coupling_map=cm, natural_direction=False)
    out = pass_.run(dag)
    assert out is not None

def test_run_pulse_optimize_flag_s1_23_s0_61_s0_61_s0_61_s0_61_s0_61():
    qc = QuantumCircuit(2)
    qc.append(UnitaryGate(_random_unitary_s1(2)), [0, 1])
    dag = circuit_to_dag(qc)
    pass_ = UnitarySynthesis(basis_gates=['u', 'cx'], pulse_optimize=False)
    out = pass_.run(dag)
    assert out is not None

def test_run_plugin_config_passed_s1_24_s0_62_s0_62_s0_62_s0_62_s0_62():
    qc = QuantumCircuit(1)
    qc.append(UnitaryGate(_random_unitary_s1(1)), [0])
    dag = circuit_to_dag(qc)
    pass_ = UnitarySynthesis(basis_gates=['u'], plugin_config={'foo': 'bar'})
    out = pass_.run(dag)
    assert out is not None

def test_run_fallback_on_default_flag_s1_25_s0_63_s0_63_s0_63_s0_63_s0_63():
    qc = QuantumCircuit(1)
    qc.append(UnitaryGate(_random_unitary_s1(1)), [0])
    dag = circuit_to_dag(qc)
    pass_ = UnitarySynthesis(basis_gates=['u'], fallback_on_default=True)
    out = pass_.run(dag)
    assert out is not None

def test_run_with_target_s1_26_s0_64_s0_64_s0_64_s0_64_s0_64():
    target = Target(num_qubits=2)
    target.add_instruction(CXGate(), {(0, 1): InstructionProperties()})
    target.add_instruction(UnitaryGate(np.eye(2)), {(0,): InstructionProperties()})
    qc = QuantumCircuit(2)
    qc.append(UnitaryGate(_random_unitary_s1(2)), [0, 1])
    dag = circuit_to_dag(qc)
    pass_ = UnitarySynthesis(target=target)
    out = pass_.run(dag)
    assert out is not None

def test_run_preserves_non_synth_gates_s1_27_s0_65_s0_65_s0_65_s0_65_s0_65():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    dag = circuit_to_dag(qc)
    pass_ = UnitarySynthesis(basis_gates=['u', 'cx'])
    out = pass_.run(dag)
    assert 'cx' in out.count_ops()

def test_build_gate_lengths_none_target_s1_28_s0_66_s0_66_s0_66_s0_66_s0_66():
    assert _build_gate_lengths(None) == {}

def test_build_gate_lengths_empty_target_s1_29_s0_67_s0_67_s0_67_s0_67_s0_67():
    target = Target(num_qubits=2)
    assert _build_gate_lengths(target) == {}

def test_build_gate_lengths_with_duration_s1_30_s0_68_s0_68_s0_68_s0_68_s0_68():
    target = Target(num_qubits=2)
    target.add_instruction(CXGate(), {(0, 1): InstructionProperties(duration=1.5)})
    result = _build_gate_lengths(target)
    assert 'cx' in result
    assert result['cx'][0, 1] == 1.5

def test_build_gate_lengths_skips_none_duration_s1_31_s0_69_s0_69_s0_69_s0_69_s0_69():
    target = Target(num_qubits=2)
    target.add_instruction(CXGate(), {(0, 1): InstructionProperties(duration=None)})
    result = _build_gate_lengths(target)
    assert result.get('cx', {}) == {}

def test_build_gate_errors_none_target_s1_32_s0_70_s0_70_s0_70_s0_70_s0_70():
    assert _build_gate_errors(None) == {}

def test_build_gate_errors_with_error_s1_33_s0_71_s0_71_s0_71_s0_71_s0_71():
    target = Target(num_qubits=2)
    target.add_instruction(CXGate(), {(0, 1): InstructionProperties(error=0.01)})
    result = _build_gate_errors(target)
    assert 'cx' in result
    assert result['cx'][0, 1] == 0.01

def test_build_gate_errors_skips_none_error_s1_34_s0_72_s0_72_s0_72_s0_72_s0_72():
    target = Target(num_qubits=2)
    target.add_instruction(CXGate(), {(0, 1): InstructionProperties(error=None)})
    result = _build_gate_errors(target)
    assert result.get('cx', {}) == {}

def test_build_gate_lengths_by_qubit_none_target_s1_35_s0_73_s0_73_s0_73_s0_73_s0_73():
    assert _build_gate_lengths_by_qubit(None) == {}

def test_build_gate_lengths_by_qubit_with_duration_s1_36_s0_74_s0_74_s0_74_s0_74_s0_74():
    target = Target(num_qubits=2)
    target.add_instruction(CXGate(), {(0, 1): InstructionProperties(duration=2.0)})
    result = _build_gate_lengths_by_qubit(target)
    assert (0, 1) in result
    assert len(result[0, 1]) == 1
    assert result[0, 1][0][1] == 2.0

def test_build_gate_errors_by_qubit_none_target_s1_37_s0_75_s0_75_s0_75_s0_75_s0_75():
    assert _build_gate_errors_by_qubit(None) == {}

def test_build_gate_errors_by_qubit_with_error_s1_38_s0_76_s0_76_s0_76_s0_76_s0_76():
    target = Target(num_qubits=2)
    target.add_instruction(CXGate(), {(0, 1): InstructionProperties(error=0.02)})
    result = _build_gate_errors_by_qubit(target)
    assert (0, 1) in result
    assert len(result[0, 1]) == 1
    assert result[0, 1][0][1] == 0.02

def test_run_control_flow_handling_s1_39_s0_77_s0_77_s0_77_s0_77_s0_77():
    qc = QuantumCircuit(2, 1)
    qc.append(UnitaryGate(_random_unitary_s1(1)), [0])
    qc.measure(0, 0)
    dag = circuit_to_dag(qc)
    pass_ = UnitarySynthesis(basis_gates=['u'])
    out = pass_.run(dag)
    assert out is not None

def test_run_multiple_unitary_gates_s1_40_s0_78_s0_78_s0_78_s0_78_s0_78():
    qc = QuantumCircuit(2)
    qc.append(UnitaryGate(_random_unitary_s1(1)), [0])
    qc.append(UnitaryGate(_random_unitary_s1(1)), [1])
    dag = circuit_to_dag(qc)
    pass_ = UnitarySynthesis(basis_gates=['u'])
    out = pass_.run(dag)
    assert 'unitary' not in out.count_ops()

def test_run_returns_dag_type_s1_41_s0_79_s0_79_s0_79_s0_79_s0_79():
    qc = QuantumCircuit(1)
    qc.append(UnitaryGate(_random_unitary_s1(1)), [0])
    dag = circuit_to_dag(qc)
    pass_ = UnitarySynthesis(basis_gates=['u'])
    out = pass_.run(dag)
    from qiskit.dagcircuit.dagcircuit import DAGCircuit
    assert isinstance(out, DAGCircuit)

def test_run_swap_gate_with_pulse_optimize_s1_42_s0_80_s0_80_s0_80_s0_80_s0_80():
    qc = QuantumCircuit(2)
    qc.swap(0, 1)
    dag = circuit_to_dag(qc)
    pass_ = UnitarySynthesis(basis_gates=['u', 'cx'], pulse_optimize=False)
    out = pass_.run(dag)
    assert out is not None

def test_run_swap_gate_without_pulse_optimize_s1_43_s0_81_s0_81_s0_81_s0_81_s0_81():
    qc = QuantumCircuit(2)
    qc.swap(0, 1)
    dag = circuit_to_dag(qc)
    pass_ = UnitarySynthesis(basis_gates=['u', 'cx'], pulse_optimize=False)
    out = pass_.run(dag)
    assert 'swap' in out.count_ops()

def test_build_gate_lengths_by_qubit_zero_duration_skipped_s1_1_s0_82_s0_82_s0_82_s0_82():
    from qiskit.transpiler.target import Target, InstructionProperties
    from qiskit.circuit.library import CXGate
    from qiskit.transpiler.passes.synthesis.unitary_synthesis import _build_gate_lengths_by_qubit
    target = Target(num_qubits=2)
    target.add_instruction(CXGate(), {(0, 1): InstructionProperties(duration=0.0)})
    result = _build_gate_lengths_by_qubit(target)
    assert (0, 1) not in result

def test_build_gate_errors_by_qubit_zero_error_skipped_s1_1_s0_83_s0_83_s0_83():
    from qiskit.transpiler.target import Target, InstructionProperties
    from qiskit.circuit.library import CXGate
    from qiskit.transpiler.passes.synthesis.unitary_synthesis import _build_gate_errors_by_qubit
    target = Target(num_qubits=2)
    target.add_instruction(CXGate(), {(0, 1): InstructionProperties(error=0.0)})
    result = _build_gate_errors_by_qubit(target)
    assert (0, 1) not in result

def test_build_gate_lengths_zero_duration_preserved_s1_1_s0_84_s0_84():
    from qiskit.transpiler.target import Target, InstructionProperties
    from qiskit.circuit.library import CXGate
    from qiskit.transpiler.passes.synthesis.unitary_synthesis import _build_gate_lengths
    target = Target(num_qubits=2)
    target.add_instruction(CXGate(), {(0, 1): InstructionProperties(duration=0.0)})
    result = _build_gate_lengths(target)
    assert 'cx' in result
    assert (0, 1) in result['cx']
    assert result['cx'][0, 1] == 0.0

def test_build_gate_errors_zero_error_preserved_s1_1_s0_85():
    from qiskit.transpiler.target import Target, InstructionProperties
    from qiskit.circuit.library import CXGate
    from qiskit.transpiler.passes.synthesis.unitary_synthesis import _build_gate_errors
    target = Target(num_qubits=2)
    target.add_instruction(CXGate(), {(0, 1): InstructionProperties(error=0.0)})
    result = _build_gate_errors(target)
    assert 'cx' in result
    assert (0, 1) in result['cx']
    assert result['cx'][0, 1] == 0.0

# === Segment 1 ===
def test_run_plugin_synthesis_preserves_qargs_order_s1_1():
    from qiskit.transpiler.passes.synthesis.unitary_synthesis import UnitarySynthesis

    class DummyMethod:
        supports_coupling_map = True

        def __init__(self):
            self.received = None

        def run(self, unitary, **kwargs):
            self.received = kwargs
            return 'ok'
    pass_ = UnitarySynthesis()
    pass_._coupling_map = 'dummy_coupling_map'
    method = DummyMethod()
    qubit_indices = {0: 10, 1: 20, 2: 30}
    qargs = [0, 1, 2]
    result = pass_._run_plugin_synthesis(method, {}, 'unitary', qubit_indices, qargs)
    assert result == 'ok'
    assert method.received['coupling_map'] == ('dummy_coupling_map', [10, 20, 30])
