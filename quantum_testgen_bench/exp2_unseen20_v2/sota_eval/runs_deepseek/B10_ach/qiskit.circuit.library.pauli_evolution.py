# === Segment 0 ===
"""Tests for qiskit.circuit.library.pauli_evolution."""
import numpy as np
import pytest
from qiskit.circuit import Parameter, QuantumCircuit
from qiskit.circuit.library.pauli_evolution import PauliEvolutionGate, _get_default_label, _merge_two_pauli_evolutions, _pauli_rotation_trace_and_dim, _to_sparse_op, _to_sparse_observable
from qiskit.quantum_info import Pauli, SparsePauliOp, SparseObservable
from qiskit.synthesis.evolution import LieTrotter

def test_init_with_pauli_s0_1_s0_1():
    gate = PauliEvolutionGate(Pauli('X'), time=0.5)
    assert gate.num_qubits == 1
    assert gate.time == 0.5
    assert gate.name == 'PauliEvolution'
    assert isinstance(gate.operator, SparsePauliOp)

def test_init_with_sparse_pauli_op_s0_2_s0_2():
    op = SparsePauliOp.from_list([('XX', 1.0), ('YY', 0.5)])
    gate = PauliEvolutionGate(op, time=1.0)
    assert gate.num_qubits == 2
    assert gate.time == 1.0

def test_init_with_sparse_observable_s0_3_s0_3():
    op = SparseObservable.from_sparse_pauli_op(SparsePauliOp.from_list([('XZ', 1.0)]))
    gate = PauliEvolutionGate(op, time=2.0)
    assert gate.num_qubits == 2
    assert gate.time == 2.0

def test_init_with_list_of_operators_s0_4_s0_4():
    ops = [SparsePauliOp.from_list([('X', 1.0)]), SparsePauliOp.from_list([('Z', 1.0)])]
    gate = PauliEvolutionGate(ops, time=1.0)
    assert gate.num_qubits == 1
    assert isinstance(gate.operator, list)
    assert len(gate.operator) == 2

def test_init_empty_list_raises_s0_5_s0_5():
    with pytest.raises(ValueError, match='empty list'):
        PauliEvolutionGate([], time=1.0)

def test_init_list_mismatched_qubits_raises_s0_6_s0_6():
    ops = [SparsePauliOp.from_list([('X', 1.0)]), SparsePauliOp.from_list([('XX', 1.0)])]
    with pytest.raises(ValueError, match='same number of qubits'):
        PauliEvolutionGate(ops, time=1.0)

def test_init_default_synthesis_is_lie_trotter_s0_7_s0_7():
    gate = PauliEvolutionGate(Pauli('X'))
    assert isinstance(gate.synthesis, LieTrotter)

def test_init_custom_synthesis_s0_8_s0_8():
    synth = LieTrotter(reps=3)
    gate = PauliEvolutionGate(Pauli('X'), synthesis=synth)
    assert gate.synthesis is synth

def test_init_custom_label_s0_9_s0_9():
    gate = PauliEvolutionGate(Pauli('X'), label='my_label')
    assert gate.label == 'my_label'

def test_init_default_label_single_pauli_s0_10_s0_10():
    gate = PauliEvolutionGate(Pauli('X'))
    assert gate.label == 'exp(-it X)'

def test_init_default_label_sum_s0_11_s0_11():
    op = SparsePauliOp.from_list([('X', 1.0), ('Z', 1.0)])
    gate = PauliEvolutionGate(op)
    assert 'X' in gate.label
    assert 'Z' in gate.label

def test_init_default_label_list_s0_12_s0_12():
    ops = [SparsePauliOp.from_list([('X', 1.0)]), SparsePauliOp.from_list([('Z', 1.0)])]
    gate = PauliEvolutionGate(ops)
    assert gate.label.startswith('exp(-it [')

def test_time_property_and_setter_s0_13_s0_13():
    gate = PauliEvolutionGate(Pauli('X'), time=1.0)
    assert gate.time == 1.0
    gate.time = 2.5
    assert gate.time == 2.5
    assert gate.params[0] == 2.5

def test_time_with_parameter_s0_14_s0_14():
    param = Parameter('t')
    gate = PauliEvolutionGate(Pauli('X'), time=param)
    assert gate.time is param
    assert gate.is_parameterized()

def test_validate_parameter_int_to_float_s0_15_s0_15():
    gate = PauliEvolutionGate(Pauli('X'), time=1)
    assert isinstance(gate.time, float)
    assert gate.time == 1.0

def test_to_matrix_single_pauli_s0_16_s0_16():
    gate = PauliEvolutionGate(Pauli('X'), time=np.pi / 2)
    mat = gate.to_matrix()
    expected = np.array([[0, -1j], [-1j, 0]])
    np.testing.assert_allclose(mat, expected, atol=1e-10)

def test_to_matrix_identity_s0_17_s0_17():
    gate = PauliEvolutionGate(Pauli('I'), time=1.0)
    mat = gate.to_matrix()
    expected = np.exp(-1j * 1.0) * np.eye(2)
    np.testing.assert_allclose(mat, expected, atol=1e-10)

def test_to_matrix_sum_s0_18_s0_18():
    op = SparsePauliOp.from_list([('X', 1.0), ('Z', 1.0)])
    gate = PauliEvolutionGate(op, time=0.5)
    mat = gate.to_matrix()
    assert mat.shape == (2, 2)

def test_to_matrix_list_operator_s0_19_s0_19():
    ops = [SparsePauliOp.from_list([('X', 1.0)]), SparsePauliOp.from_list([('Z', 1.0)])]
    gate = PauliEvolutionGate(ops, time=0.5)
    mat = gate.to_matrix()
    assert mat.shape == (2, 2)

def test_to_matrix_with_numeric_parameter_s0_20_s0_20():
    param = Parameter('t')
    gate = PauliEvolutionGate(Pauli('X'), time=param)
    bound_gate = PauliEvolutionGate(gate.operator, time=0.5)
    mat = bound_gate.to_matrix()
    assert mat.shape == (2, 2)

def test_to_matrix_non_numeric_parameter_raises_s0_21_s0_21():
    param = Parameter('t')
    gate = PauliEvolutionGate(Pauli('X'), time=param)
    with pytest.raises(ValueError, match='non-numeric parameter'):
        gate.to_matrix()

def test_inverse_s0_22_s0_22():
    gate = PauliEvolutionGate(Pauli('X'), time=1.5)
    inv = gate.inverse()
    assert isinstance(inv, PauliEvolutionGate)
    assert inv.time == -1.5

def test_power_s0_23_s0_23():
    gate = PauliEvolutionGate(Pauli('X'), time=1.0)
    powered = gate.power(2.0)
    assert isinstance(powered, PauliEvolutionGate)
    assert powered.time == 2.0

def test_return_repeat_s0_24_s0_24():
    gate = PauliEvolutionGate(Pauli('X'), time=1.0)
    repeated = gate._return_repeat(3.0)
    assert isinstance(repeated, PauliEvolutionGate)
    assert repeated.time == 3.0

def test_control_default_s0_25_s0_25():
    gate = PauliEvolutionGate(Pauli('X'), time=1.0)
    ctrl = gate.control()
    assert isinstance(ctrl, PauliEvolutionGate)
    assert ctrl.num_qubits == 2

def test_control_multiple_s0_26_s0_26():
    gate = PauliEvolutionGate(Pauli('X'), time=1.0)
    ctrl = gate.control(num_ctrl_qubits=2)
    assert ctrl.num_qubits == 3

def test_control_with_int_ctrl_state_s0_27_s0_27():
    gate = PauliEvolutionGate(Pauli('X'), time=1.0)
    ctrl = gate.control(num_ctrl_qubits=2, ctrl_state=1)
    assert ctrl.num_qubits == 3

def test_control_with_str_ctrl_state_s0_28_s0_28():
    gate = PauliEvolutionGate(Pauli('X'), time=1.0)
    ctrl = gate.control(num_ctrl_qubits=2, ctrl_state='01')
    assert ctrl.num_qubits == 3

def test_control_invalid_ctrl_state_length_s0_29_s0_29():
    gate = PauliEvolutionGate(Pauli('X'), time=1.0)
    with pytest.raises(ValueError, match='Length of ctrl_state'):
        gate.control(num_ctrl_qubits=2, ctrl_state='1')

def test_control_list_operator_s0_30_s0_30():
    ops = [SparsePauliOp.from_list([('X', 1.0)]), SparsePauliOp.from_list([('Z', 1.0)])]
    gate = PauliEvolutionGate(ops, time=1.0)
    ctrl = gate.control()
    assert ctrl.num_qubits == 2

def test_define_s0_31_s0_31():
    gate = PauliEvolutionGate(Pauli('X'), time=1.0)
    gate._define()
    assert gate.definition is not None

def test_extract_sparse_observable_single_s0_32_s0_32():
    gate = PauliEvolutionGate(Pauli('X'), time=1.0)
    obs = gate._extract_sparse_observable()
    assert isinstance(obs, SparseObservable)

def test_extract_sparse_observable_list_s0_33_s0_33():
    ops = [SparsePauliOp.from_list([('X', 1.0)]), SparsePauliOp.from_list([('Z', 1.0)])]
    gate = PauliEvolutionGate(ops, time=1.0)
    obs = gate._extract_sparse_observable()
    assert isinstance(obs, SparseObservable)

def test_to_sparse_op_pauli_s0_34_s0_34():
    result = _to_sparse_op(Pauli('X'))
    assert isinstance(result, SparsePauliOp)

def test_to_sparse_op_sparse_pauli_op_s0_35_s0_35():
    op = SparsePauliOp.from_list([('X', 1.0)])
    result = _to_sparse_op(op)
    assert result is op

def test_to_sparse_op_sparse_observable_s0_36_s0_36():
    op = SparseObservable.from_sparse_pauli_op(SparsePauliOp.from_list([('X', 1.0)]))
    result = _to_sparse_op(op)
    assert result is op

def test_to_sparse_op_invalid_type_s0_37_s0_37():
    with pytest.raises(ValueError, match='Unsupported operator type'):
        _to_sparse_op('not an operator')

def test_to_sparse_op_complex_coeffs_raises_s0_38_s0_38():
    op = SparsePauliOp.from_list([('X', 1.0 + 1j)])
    with pytest.raises(ValueError, match='complex coefficients'):
        _to_sparse_op(op)

def test_to_sparse_op_parameter_expression_raises_s0_39_s0_39():
    param = Parameter('t')
    op = SparsePauliOp.from_list([('X', param)])
    with pytest.raises(ValueError, match='ParameterExpression'):
        _to_sparse_op(op)

def test_to_sparse_observable_from_sparse_pauli_op_s0_40_s0_40():
    op = SparsePauliOp.from_list([('X', 1.0)])
    result = _to_sparse_observable(op)
    assert isinstance(result, SparseObservable)

def test_to_sparse_observable_passthrough_s0_41_s0_41():
    op = SparseObservable.from_sparse_pauli_op(SparsePauliOp.from_list([('X', 1.0)]))
    result = _to_sparse_observable(op)
    assert result is op

def test_get_default_label_single_s0_42_s0_42():
    op = SparsePauliOp.from_list([('X', 1.0)])
    label = _get_default_label(op)
    assert label == 'exp(-it X)'

def test_get_default_label_list_s0_43_s0_43():
    ops = [SparsePauliOp.from_list([('X', 1.0)]), SparsePauliOp.from_list([('Z', 1.0)])]
    label = _get_default_label(ops)
    assert label.startswith('exp(-it [')
    assert label.endswith('])')

def test_merge_two_pauli_evolutions_same_operator_s0_44_s0_44():
    gate1 = PauliEvolutionGate(Pauli('X'), time=1.0)
    gate2 = PauliEvolutionGate(Pauli('X'), time=2.0)
    merged = _merge_two_pauli_evolutions(gate1, gate2)
    assert merged is not None
    assert merged.time == 3.0

def test_merge_two_pauli_evolutions_different_operator_s0_45_s0_45():
    gate1 = PauliEvolutionGate(Pauli('X'), time=1.0)
    gate2 = PauliEvolutionGate(Pauli('Z'), time=2.0)
    merged = _merge_two_pauli_evolutions(gate1, gate2)
    assert merged is None

def test_merge_two_pauli_evolutions_non_gate_s0_46_s0_46():
    gate1 = PauliEvolutionGate(Pauli('X'), time=1.0)
    merged = _merge_two_pauli_evolutions(gate1, 'not a gate')
    assert merged is None

def test_pauli_rotation_trace_and_dim_single_pauli_s0_47_s0_47():
    gate = PauliEvolutionGate(Pauli('X'), time=0.5)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace, dim = result
    assert dim == 2
    np.testing.assert_allclose(trace, np.cos(0.5), atol=1e-10)

def test_pauli_rotation_trace_and_dim_identity_s0_48_s0_48():
    gate = PauliEvolutionGate(Pauli('I'), time=0.5)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace, dim = result
    assert dim == 1
    np.testing.assert_allclose(trace, np.exp(-1j * 0.5), atol=1e-10)

def test_pauli_rotation_trace_and_dim_parameterized_returns_none_s0_49_s0_49():
    param = Parameter('t')
    gate = PauliEvolutionGate(Pauli('X'), time=param)
    assert _pauli_rotation_trace_and_dim(gate) is None

def test_pauli_rotation_trace_and_dim_sum_returns_none_s0_50_s0_50():
    op = SparsePauliOp.from_list([('X', 1.0), ('Z', 1.0)])
    gate = PauliEvolutionGate(op, time=0.5)
    assert _pauli_rotation_trace_and_dim(gate) is None

def test_pauli_rotation_trace_and_dim_non_gate_s0_51_s0_51():
    assert _pauli_rotation_trace_and_dim('not a gate') is None

def test_pauli_rotation_trace_and_dim_list_single_s0_52_s0_52():
    ops = [SparsePauliOp.from_list([('X', 1.0)])]
    gate = PauliEvolutionGate(ops, time=0.5)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace, dim = result
    assert dim == 2

def test_pauli_rotation_trace_and_dim_list_multiple_returns_none_s0_53_s0_53():
    ops = [SparsePauliOp.from_list([('X', 1.0)]), SparsePauliOp.from_list([('Z', 1.0)])]
    gate = PauliEvolutionGate(ops, time=0.5)
    assert _pauli_rotation_trace_and_dim(gate) is None

def test_gate_in_circuit_s0_54_s0_54():
    gate = PauliEvolutionGate(Pauli('X'), time=1.0)
    qc = QuantumCircuit(1)
    qc.append(gate, [0])
    assert qc.size() == 1

def test_gate_definition_in_circuit_s0_55_s0_55():
    gate = PauliEvolutionGate(Pauli('X'), time=1.0)
    qc = QuantumCircuit(1)
    qc.append(gate, [0])
    decomposed = qc.decompose()
    assert decomposed.size() >= 1
import numpy as np
import pytest
from qiskit.circuit import Parameter
from qiskit.circuit.library.pauli_evolution import PauliEvolutionGate, _get_default_label, _merge_two_pauli_evolutions, _pauli_rotation_trace_and_dim, _to_sparse_op
from qiskit.quantum_info import Pauli, SparsePauliOp, SparseObservable

def test_empty_list_raises_s1_1_s0_56():
    with pytest.raises(ValueError, match='empty list'):
        PauliEvolutionGate([])

def test_mismatched_qubit_counts_raises_s1_2_s0_57():
    op1 = SparsePauliOp('X')
    op2 = SparsePauliOp('XX')
    with pytest.raises(ValueError, match='same number of qubits'):
        PauliEvolutionGate([op1, op2])

def test_unsupported_operator_type_raises_s1_3_s0_58():
    with pytest.raises(ValueError, match='Unsupported operator type'):
        PauliEvolutionGate('not an operator')

def test_complex_coefficients_raise_s1_4_s0_59():
    op = SparsePauliOp('X', coeffs=[1j])
    with pytest.raises(ValueError, match='complex coefficients'):
        PauliEvolutionGate(op)

def test_parameter_expression_coefficients_raise_s1_5_s0_60():
    param = Parameter('t')
    op = SparsePauliOp('X', coeffs=[param])
    with pytest.raises(ValueError, match='ParameterExpression'):
        PauliEvolutionGate(op)

def test_default_label_single_pauli_s1_6_s0_61():
    op = SparsePauliOp('X')
    gate = PauliEvolutionGate(op)
    assert gate.label == 'exp(-it X)'

def test_default_label_multi_pauli_s1_7_s0_62():
    op = SparsePauliOp(['X', 'Z'])
    gate = PauliEvolutionGate(op)
    assert gate.label == 'exp(-it (X + Z))'

def test_default_label_list_s1_8_s0_63():
    op1 = SparsePauliOp('X')
    op2 = SparsePauliOp('Z')
    gate = PauliEvolutionGate([op1, op2])
    assert gate.label == 'exp(-it [X, Z])'

def test_custom_label_preserved_s1_9_s0_64():
    op = SparsePauliOp('X')
    gate = PauliEvolutionGate(op, label='my_label')
    assert gate.label == 'my_label'

def test_time_setter_s1_10_s0_65():
    op = SparsePauliOp('X')
    gate = PauliEvolutionGate(op, time=1.0)
    gate.time = 2.5
    assert gate.time == 2.5
    assert gate.params[0] == 2.5

def test_validate_parameter_int_to_float_s1_11_s0_66():
    op = SparsePauliOp('X')
    gate = PauliEvolutionGate(op, time=2)
    assert isinstance(gate.time, float)
    assert gate.time == 2.0

def test_to_matrix_parameterized_raises_s1_12_s0_67():
    op = SparsePauliOp('X')
    param = Parameter('t')
    gate = PauliEvolutionGate(op, time=param)
    with pytest.raises(ValueError, match='non-numeric parameter'):
        gate.to_matrix()

def test_to_matrix_parameterized_numeric_s1_13_s0_68():
    op = SparsePauliOp('X')
    param = Parameter('t')
    gate = PauliEvolutionGate(op, time=param)
    gate.time = 0.5
    mat = gate.to_matrix()
    assert mat.shape == (2, 2)

def test_to_matrix_list_operator_s1_14_s0_69():
    op1 = SparsePauliOp('X')
    op2 = SparsePauliOp('Z')
    gate = PauliEvolutionGate([op1, op2], time=0.3)
    mat = gate.to_matrix()
    assert mat.shape == (2, 2)

def test_to_matrix_sparse_observable_s1_15_s0_70():
    obs = SparseObservable('X')
    gate = PauliEvolutionGate(obs, time=0.5)
    mat = gate.to_matrix()
    assert mat.shape == (2, 2)

def test_inverse_flips_time_s1_16_s0_71():
    op = SparsePauliOp('X')
    gate = PauliEvolutionGate(op, time=1.5)
    inv = gate.inverse()
    assert inv.time == -1.5
    assert isinstance(inv, PauliEvolutionGate)

def test_power_scales_time_s1_17_s0_72():
    op = SparsePauliOp('X')
    gate = PauliEvolutionGate(op, time=2.0)
    powered = gate.power(3)
    assert powered.time == 6.0

def test_return_repeat_matches_power_s1_18_s0_73():
    op = SparsePauliOp('X')
    gate = PauliEvolutionGate(op, time=1.0)
    assert gate._return_repeat(2).time == gate.power(2).time

def test_control_default_ctrl_state_s1_19_s0_74():
    op = SparsePauliOp('X')
    gate = PauliEvolutionGate(op, time=1.0)
    ctrl = gate.control(num_ctrl_qubits=2)
    assert ctrl.num_qubits == 3

def test_control_int_ctrl_state_s1_20_s0_75():
    op = SparsePauliOp('X')
    gate = PauliEvolutionGate(op, time=1.0)
    ctrl = gate.control(num_ctrl_qubits=2, ctrl_state=1)
    assert ctrl.num_qubits == 3

def test_control_bad_ctrl_state_length_s1_21_s0_76():
    op = SparsePauliOp('X')
    gate = PauliEvolutionGate(op, time=1.0)
    with pytest.raises(ValueError, match='Length of ctrl_state'):
        gate.control(num_ctrl_qubits=2, ctrl_state='1')

def test_control_list_operator_s1_22_s0_77():
    op1 = SparsePauliOp('X')
    op2 = SparsePauliOp('Z')
    gate = PauliEvolutionGate([op1, op2], time=1.0)
    ctrl = gate.control(num_ctrl_qubits=1)
    assert ctrl.num_qubits == 2

def test_extract_sparse_observable_single_s1_23_s0_78():
    op = SparsePauliOp('X')
    gate = PauliEvolutionGate(op)
    obs = gate._extract_sparse_observable()
    assert isinstance(obs, SparseObservable)

def test_extract_sparse_observable_list_s1_24_s0_79():
    op1 = SparsePauliOp('X')
    op2 = SparsePauliOp('Z')
    gate = PauliEvolutionGate([op1, op2])
    obs = gate._extract_sparse_observable()
    assert isinstance(obs, SparseObservable)

def test_to_sparse_op_pauli_s1_25_s0_80():
    result = _to_sparse_op(Pauli('X'))
    assert isinstance(result, SparsePauliOp)

def test_to_sparse_op_sparse_pauli_op_s1_26_s0_81():
    op = SparsePauliOp('X')
    assert _to_sparse_op(op) is op

def test_to_sparse_op_sparse_observable_s1_27_s0_82():
    obs = SparseObservable('X')
    assert _to_sparse_op(obs) is obs

def test_merge_two_pauli_evolutions_same_operator_s1_28_s0_83():
    op = SparsePauliOp('X')
    g1 = PauliEvolutionGate(op, time=1.0)
    g2 = PauliEvolutionGate(op, time=2.0)
    merged = _merge_two_pauli_evolutions(g1, g2)
    assert merged is not None
    assert merged.time == 3.0

def test_merge_two_pauli_evolutions_different_operator_s1_29_s0_84():
    g1 = PauliEvolutionGate(SparsePauliOp('X'), time=1.0)
    g2 = PauliEvolutionGate(SparsePauliOp('Z'), time=2.0)
    assert _merge_two_pauli_evolutions(g1, g2) is None

def test_merge_two_pauli_evolutions_non_gate_s1_30_s0_85():
    g1 = PauliEvolutionGate(SparsePauliOp('X'), time=1.0)
    assert _merge_two_pauli_evolutions(g1, 'not a gate') is None

def test_merge_two_pauli_evolutions_sparse_observable_s1_31_s0_86():
    obs = SparseObservable('X')
    g1 = PauliEvolutionGate(obs, time=1.0)
    g2 = PauliEvolutionGate(obs, time=2.0)
    merged = _merge_two_pauli_evolutions(g1, g2)
    assert merged is not None
    assert merged.time == 3.0

def test_pauli_rotation_trace_and_dim_non_gate_s1_32_s0_87():
    assert _pauli_rotation_trace_and_dim('not a gate') is None

def test_pauli_rotation_trace_and_dim_parameterized_s1_33_s0_88():
    op = SparsePauliOp('X')
    param = Parameter('t')
    gate = PauliEvolutionGate(op, time=param)
    assert _pauli_rotation_trace_and_dim(gate) is None

def test_pauli_rotation_trace_and_dim_single_pauli_s1_34_s0_89():
    op = SparsePauliOp('X')
    gate = PauliEvolutionGate(op, time=0.5)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace_val, dim = result
    assert dim == 2
    assert np.isclose(trace_val, np.cos(0.5))

def test_pauli_rotation_trace_and_dim_identity_s1_35_s0_90():
    op = SparsePauliOp('I')
    gate = PauliEvolutionGate(op, time=0.5)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace_val, dim = result
    assert dim == 1
    assert np.isclose(trace_val, np.exp(-1j * 0.5))

def test_pauli_rotation_trace_and_dim_multi_term_s1_36_s0_91():
    op = SparsePauliOp(['X', 'Z'])
    gate = PauliEvolutionGate(op, time=0.5)
    assert _pauli_rotation_trace_and_dim(gate) is None

def test_pauli_rotation_trace_and_dim_list_single_s1_37_s0_92():
    op = SparsePauliOp('X')
    gate = PauliEvolutionGate([op], time=0.5)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None

def test_pauli_rotation_trace_and_dim_list_multi_s1_38_s0_93():
    op1 = SparsePauliOp('X')
    op2 = SparsePauliOp('Z')
    gate = PauliEvolutionGate([op1, op2], time=0.5)
    assert _pauli_rotation_trace_and_dim(gate) is None

def test_pauli_rotation_trace_and_dim_sparse_observable_s1_39_s0_94():
    obs = SparseObservable('X')
    gate = PauliEvolutionGate(obs, time=0.5)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace_val, dim = result
    assert dim == 2

def test_pauli_rotation_trace_and_dim_sparse_observable_multi_s1_40_s0_95():
    obs = SparseObservable('X') + SparseObservable('Z')
    gate = PauliEvolutionGate(obs, time=0.5)
    assert _pauli_rotation_trace_and_dim(gate) is None

def test_get_default_label_single_s1_41_s0_96():
    op = SparsePauliOp('X')
    assert _get_default_label(op) == 'exp(-it X)'

def test_get_default_label_list_s1_42_s0_97():
    op1 = SparsePauliOp('X')
    op2 = SparsePauliOp('Z')
    assert _get_default_label([op1, op2]) == 'exp(-it [X, Z])'

def test_define_creates_definition_s1_43_s0_98():
    op = SparsePauliOp('X')
    gate = PauliEvolutionGate(op, time=0.5)
    gate._define()
    assert gate.definition is not None
    assert gate.definition.num_qubits == 1

def test_synthesis_default_is_lie_trotter_s1_44_s0_99():
    from qiskit.synthesis.evolution import LieTrotter
    op = SparsePauliOp('X')
    gate = PauliEvolutionGate(op)
    assert isinstance(gate.synthesis, LieTrotter)

def test_synthesis_custom_s1_45_s0_100():
    from qiskit.synthesis.evolution import MatrixExponential
    op = SparsePauliOp('X')
    synth = MatrixExponential()
    gate = PauliEvolutionGate(op, synthesis=synth)
    assert gate.synthesis is synth

# === Segment 1 ===
import numpy as np
from qiskit.circuit.library.pauli_evolution import PauliEvolutionGate
from qiskit.quantum_info import SparsePauliOp
from qiskit.circuit import Parameter

def test_extract_sparse_observable_list_order_s1_mutant_s1_1():
    """The mutated version drops the first operator and duplicates the last.

    With a list of two distinct operators, the original sums op0 + op1, while
    the mutant sums op1 + op1 (since operator[:-1] == [op0] is mapped, but the
    start value is operator[-1] == op1, so the result is op0 + op1 in the
    original and op1 + op1 in the mutant). We detect this by comparing the
    extracted observable against the expected sum.
    """
    op0 = SparsePauliOp('X')
    op1 = SparsePauliOp('Z')
    gate = PauliEvolutionGate([op0, op1], time=0.5)
    extracted = gate._extract_sparse_observable()
    from qiskit.quantum_info import SparseObservable
    expected = SparseObservable('X') + SparseObservable('Z')
    assert extracted == expected

def test_extract_sparse_observable_list_three_terms_s1_mutant_s1_2():
    """With three operators, the mutant drops the first and duplicates the last.

    Original: op0 + op1 + op2.
    Mutant:   op0 + op1 + op2 + op2  (start is op2, iterable is [op0, op1]).
    """
    op0 = SparsePauliOp('X')
    op1 = SparsePauliOp('Y')
    op2 = SparsePauliOp('Z')
    gate = PauliEvolutionGate([op0, op1, op2], time=0.5)
    extracted = gate._extract_sparse_observable()
    from qiskit.quantum_info import SparseObservable
    expected = SparseObservable('X') + SparseObservable('Y') + SparseObservable('Z')
    assert extracted == expected
