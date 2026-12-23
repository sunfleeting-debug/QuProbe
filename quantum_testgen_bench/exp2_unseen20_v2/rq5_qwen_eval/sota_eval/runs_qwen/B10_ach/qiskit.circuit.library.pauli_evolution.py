# === Segment 0 ===
import numpy as np
import pytest
from scipy.linalg import expm
from qiskit.circuit.library.pauli_evolution import PauliEvolutionGate, _to_sparse_op, _to_sparse_observable, _operator_label, _sparse_term_label, _get_default_label, _merge_two_pauli_evolutions, _pauli_rotation_trace_and_dim
from qiskit.quantum_info import Pauli, SparsePauliOp, SparseObservable
from qiskit.circuit import Parameter
from qiskit.circuit.library import XGate

def _make_simple_gate():
    """Return a PauliEvolutionGate for a single-qubit Z operator with time=1."""
    return PauliEvolutionGate(Pauli('Z'), time=1.0)

def _make_two_qubit_gate():
    """Return a PauliEvolutionGate for a two-qubit ZZ operator with time=0.5."""
    return PauliEvolutionGate(Pauli('ZZ'), time=0.5)

def test_init_with_pauli_operator_s0_1_s0_1_s0_1_s0_1_s0_1():
    gate = PauliEvolutionGate(Pauli('XYZ'), time=2.0)
    assert gate.name == 'PauliEvolution'
    assert gate.num_qubits == 3
    assert gate.time == 2.0
    assert isinstance(gate.operator, SparsePauliOp)

def test_init_with_sparse_pauli_op_s0_2_s0_2_s0_2_s0_2_s0_2():
    op = SparsePauliOp(['XY', 'IZ'], coeffs=[0.5, 1.5])
    gate = PauliEvolutionGate(op, time=1.0)
    assert gate.num_qubits == 2
    assert isinstance(gate.operator, SparsePauliOp)

def test_init_with_sparse_observable_s0_3_s0_3_s0_3_s0_3_s0_3():
    obs = SparseObservable('01')
    gate = PauliEvolutionGate(obs, time=1.0)
    assert gate.num_qubits == 2
    assert isinstance(gate.operator, SparseObservable)

def test_init_with_list_of_operators_s0_4_s0_4_s0_4_s0_4_s0_4():
    ops = [Pauli('X'), Pauli('Z')]
    gate = PauliEvolutionGate(ops, time=1.0)
    assert isinstance(gate.operator, list)
    assert len(gate.operator) == 2
    assert gate.num_qubits == 1

def test_init_default_time_s0_5_s0_5_s0_5_s0_5_s0_5():
    gate = PauliEvolutionGate(Pauli('Z'))
    assert gate.time == 1.0

def test_init_custom_label_s0_6_s0_6_s0_6_s0_6_s0_6():
    gate = PauliEvolutionGate(Pauli('Z'), time=1.0, label='my_label')
    assert gate.label == 'my_label'

def test_init_default_label_generated_s0_7_s0_7_s0_7_s0_7_s0_7():
    gate = PauliEvolutionGate(Pauli('Z'), time=1.0)
    assert gate.label is not None
    assert 'exp(-it' in gate.label

def test_init_with_synthesis_s0_8_s0_8_s0_8_s0_8_s0_8():
    from qiskit.synthesis.evolution import LieTrotter
    synth = LieTrotter(reps=3)
    gate = PauliEvolutionGate(Pauli('ZZ'), time=1.0, synthesis=synth)
    assert gate.synthesis is synth

def test_init_default_synthesis_is_lie_trotter_s0_9_s0_9_s0_9_s0_9_s0_9():
    from qiskit.synthesis.evolution import LieTrotter
    gate = PauliEvolutionGate(Pauli('Z'), time=1.0)
    assert isinstance(gate.synthesis, LieTrotter)

def test_init_empty_list_raises_s0_10_s0_10_s0_10_s0_10_s0_10():
    with pytest.raises(ValueError, match='empty list'):
        PauliEvolutionGate([], time=1.0)

def test_init_list_mismatched_qubits_raises_s0_11_s0_11_s0_11_s0_11_s0_11():
    with pytest.raises(ValueError, match='same number of qubits'):
        PauliEvolutionGate([Pauli('X'), Pauli('XY')], time=1.0)

def test_init_complex_coeff_raises_s0_12_s0_12_s0_12_s0_12_s0_12():
    op = SparsePauliOp('Z', coeffs=[1 + 1j])
    with pytest.raises(ValueError, match='complex coefficients'):
        PauliEvolutionGate(op, time=1.0)

def test_init_parameter_expression_coeff_raises_s0_13_s0_13_s0_13_s0_13_s0_13():
    p = Parameter('t')
    op = SparsePauliOp('Z', coeffs=[p])
    with pytest.raises(ValueError, match='ParameterExpression'):
        PauliEvolutionGate(op, time=1.0)

def test_init_unsupported_operator_type_raises_s0_14_s0_14_s0_14_s0_14_s0_14():
    with pytest.raises(ValueError, match='Unsupported operator type'):
        PauliEvolutionGate('not_an_operator', time=1.0)

def test_time_getter_s0_15_s0_15_s0_15_s0_15_s0_15():
    gate = PauliEvolutionGate(Pauli('Z'), time=3.14)
    assert gate.time == pytest.approx(3.14)

def test_time_setter_s0_16_s0_16_s0_16_s0_16_s0_16():
    gate = PauliEvolutionGate(Pauli('Z'), time=1.0)
    gate.time = 2.5
    assert gate.time == pytest.approx(2.5)

def test_time_setter_with_parameter_s0_17_s0_17_s0_17_s0_17_s0_17():
    p = Parameter('theta')
    gate = PauliEvolutionGate(Pauli('Z'), time=1.0)
    gate.time = p
    assert gate.time == p

def test_to_matrix_single_qubit_z_s0_18_s0_18_s0_18_s0_18_s0_18():
    """exp(-i * t * Z) for t=pi/4 should match the known diagonal matrix."""
    t = np.pi / 4
    gate = PauliEvolutionGate(Pauli('Z'), time=t)
    mat = gate.to_matrix()
    expected = np.array([[np.exp(-1j * t), 0], [0, np.exp(1j * t)]])
    np.testing.assert_allclose(mat, expected, atol=1e-12)

def test_to_matrix_single_qubit_x_s0_19_s0_19_s0_19_s0_19_s0_19():
    t = 0.7
    gate = PauliEvolutionGate(Pauli('X'), time=t)
    mat = gate.to_matrix()
    expected = np.cos(t) * np.eye(2) - 1j * np.sin(t) * np.array([[0, 1], [1, 0]])
    np.testing.assert_allclose(mat, expected, atol=1e-12)

def test_to_matrix_two_qubit_zz_s0_20_s0_20_s0_20_s0_20_s0_20():
    t = 0.3
    gate = PauliEvolutionGate(Pauli('ZZ'), time=t)
    mat = gate.to_matrix()
    zz = np.kron(np.array([[1, 0], [0, -1]]), np.array([[1, 0], [0, -1]]))
    expected = expm(-1j * t * zz)
    np.testing.assert_allclose(mat, expected, atol=1e-12)

def test_to_matrix_identity_unitary_s0_21_s0_21_s0_21_s0_21_s0_21():
    """exp(-i * 0 * H) = I."""
    gate = PauliEvolutionGate(Pauli('Z'), time=0.0)
    mat = gate.to_matrix()
    np.testing.assert_allclose(mat, np.eye(2), atol=1e-12)

def test_to_matrix_with_parameter_expression_s0_22_s0_22_s0_22_s0_22_s0_22():
    p = Parameter('t')
    gate = PauliEvolutionGate(Pauli('Z'), time=p)
    bound = PauliEvolutionGate(Pauli('Z'), time=0.5)
    mat = bound.to_matrix()
    t = 0.5
    expected = np.array([[np.exp(-1j * t), 0], [0, np.exp(1j * t)]])
    np.testing.assert_allclose(mat, expected, atol=1e-12)

def test_to_matrix_non_numeric_parameter_raises_s0_23_s0_23_s0_23_s0_23_s0_23():
    p = Parameter('t')
    gate = PauliEvolutionGate(Pauli('Z'), time=p)
    with pytest.raises(ValueError, match='non-numeric parameter'):
        gate.to_matrix()

def test_to_matrix_list_of_operators_s0_24_s0_24_s0_24_s0_24_s0_24():
    ops = [Pauli('X'), Pauli('Z')]
    gate = PauliEvolutionGate(ops, time=0.5)
    mat = gate.to_matrix()
    ham = np.array([[0, 1], [1, 0]]) + np.array([[1, 0], [0, -1]])
    expected = expm(-1j * 0.5 * ham)
    np.testing.assert_allclose(mat, expected, atol=1e-12)

def test_to_matrix_sparse_observable_s0_25_s0_25_s0_25_s0_25_s0_25():
    obs = SparseObservable('01')
    gate = PauliEvolutionGate(obs, time=1.0)
    mat = gate.to_matrix()
    assert mat.shape == (4, 4)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(4), atol=1e-10)

def test_inverse_flips_time_s0_26_s0_26_s0_26_s0_26_s0_26():
    gate = PauliEvolutionGate(Pauli('Z'), time=1.5)
    inv = gate.inverse()
    assert inv.time == pytest.approx(-1.5)

def test_inverse_matrix_is_conjugate_transpose_s0_27_s0_27_s0_27_s0_27_s0_27():
    gate = PauliEvolutionGate(Pauli('ZZ'), time=0.4)
    inv = gate.inverse()
    mat = gate.to_matrix()
    inv_mat = inv.to_matrix()
    np.testing.assert_allclose(inv_mat, mat.conj().T, atol=1e-10)

def test_inverse_preserves_operator_s0_28_s0_28_s0_28_s0_28_s0_28():
    op = SparsePauliOp('XY', coeffs=[1.0])
    gate = PauliEvolutionGate(op, time=1.0)
    inv = gate.inverse()
    assert inv.operator.equiv(gate.operator)

def test_power_scales_time_s0_29_s0_29_s0_29_s0_29_s0_29():
    gate = PauliEvolutionGate(Pauli('Z'), time=1.0)
    powered = gate.power(3)
    assert powered.time == pytest.approx(3.0)

def test_power_matrix_s0_30_s0_30_s0_30_s0_30_s0_30():
    t = 0.5
    gate = PauliEvolutionGate(Pauli('X'), time=t)
    powered = gate.power(2)
    mat = powered.to_matrix()
    expected = expm(-1j * 2 * t * np.array([[0, 1], [1, 0]]))
    np.testing.assert_allclose(mat, expected, atol=1e-12)

def test_power_zero_s0_31_s0_31_s0_31_s0_31_s0_31():
    gate = PauliEvolutionGate(Pauli('Z'), time=1.0)
    powered = gate.power(0)
    assert powered.time == pytest.approx(0.0)

def test_control_default_s0_32_s0_32_s0_32_s0_32_s0_32():
    gate = PauliEvolutionGate(Pauli('Z'), time=1.0)
    ctrl = gate.control()
    assert isinstance(ctrl, PauliEvolutionGate)
    assert ctrl.num_qubits == 2

def test_control_multiple_ctrl_qubits_s0_33_s0_33_s0_33_s0_33_s0_33():
    gate = PauliEvolutionGate(Pauli('X'), time=0.5)
    ctrl = gate.control(num_ctrl_qubits=2)
    assert ctrl.num_qubits == 3

def test_control_with_ctrl_state_int_s0_34_s0_34_s0_34_s0_34_s0_34():
    gate = PauliEvolutionGate(Pauli('Z'), time=1.0)
    ctrl = gate.control(num_ctrl_qubits=2, ctrl_state=1)
    assert ctrl.num_qubits == 3

def test_control_with_ctrl_state_string_s0_35_s0_35_s0_35_s0_35_s0_35():
    gate = PauliEvolutionGate(Pauli('Z'), time=1.0)
    ctrl = gate.control(num_ctrl_qubits=2, ctrl_state='01')
    assert ctrl.num_qubits == 3

def test_control_ctrl_state_length_mismatch_raises_s0_36_s0_36_s0_36_s0_36_s0_36():
    gate = PauliEvolutionGate(Pauli('Z'), time=1.0)
    with pytest.raises(ValueError, match='Length of ctrl_state'):
        gate.control(num_ctrl_qubits=2, ctrl_state='1')

def test_control_preserves_time_s0_37_s0_37_s0_37_s0_37_s0_37():
    gate = PauliEvolutionGate(Pauli('Z'), time=2.0)
    ctrl = gate.control()
    assert ctrl.time == pytest.approx(2.0)

def test_define_produces_definition_s0_38_s0_38_s0_38_s0_38_s0_38():
    gate = PauliEvolutionGate(Pauli('Z'), time=1.0)
    gate._define()
    assert gate.definition is not None
    assert gate.definition.num_qubits == gate.num_qubits

def test_define_two_qubit_s0_39_s0_39_s0_39_s0_39_s0_39():
    gate = PauliEvolutionGate(Pauli('ZZ'), time=0.5)
    gate._define()
    assert gate.definition is not None
    assert gate.definition.num_qubits == 2

def test_validate_parameter_int_converted_to_float_s0_40_s0_40_s0_40_s0_40_s0_40():
    gate = PauliEvolutionGate(Pauli('Z'), time=1.0)
    result = gate.validate_parameter(2)
    assert isinstance(result, float)
    assert result == 2.0

def test_validate_parameter_float_s0_41_s0_41_s0_41_s0_41_s0_41():
    gate = PauliEvolutionGate(Pauli('Z'), time=1.0)
    result = gate.validate_parameter(3.14)
    assert isinstance(result, float)

def test_extract_sparse_observable_single_s0_42_s0_42_s0_42_s0_42_s0_42():
    gate = PauliEvolutionGate(Pauli('Z'), time=1.0)
    obs = gate._extract_sparse_observable()
    assert isinstance(obs, SparseObservable)

def test_extract_sparse_observable_list_s0_43_s0_43_s0_43_s0_43_s0_43():
    ops = [Pauli('X'), Pauli('Z')]
    gate = PauliEvolutionGate(ops, time=1.0)
    obs = gate._extract_sparse_observable()
    assert isinstance(obs, SparseObservable)

def test_to_sparse_op_from_pauli_s0_44_s0_44_s0_44_s0_44_s0_44():
    result = _to_sparse_op(Pauli('XYZ'))
    assert isinstance(result, SparsePauliOp)

def test_to_sparse_op_from_sparse_pauli_op_s0_45_s0_45_s0_45_s0_45_s0_45():
    op = SparsePauliOp('XY', coeffs=[1.0])
    result = _to_sparse_op(op)
    assert result is op

def test_to_sparse_op_from_sparse_observable_s0_46_s0_46_s0_46_s0_46_s0_46():
    obs = SparseObservable('01')
    result = _to_sparse_op(obs)
    assert result is obs

def test_to_sparse_op_invalid_type_s0_47_s0_47_s0_47_s0_47_s0_47():
    with pytest.raises(ValueError, match='Unsupported operator type'):
        _to_sparse_op(42)

def test_to_sparse_observable_from_sparse_pauli_op_s0_48_s0_48_s0_48_s0_48_s0_48():
    op = SparsePauliOp('Z', coeffs=[1.0])
    result = _to_sparse_observable(op)
    assert isinstance(result, SparseObservable)

def test_to_sparse_observable_passthrough_s0_49_s0_49_s0_49_s0_49_s0_49():
    obs = SparseObservable('01')
    result = _to_sparse_observable(obs)
    assert result is obs

def test_operator_label_single_pauli_s0_50_s0_50_s0_50_s0_50_s0_50():
    op = SparsePauliOp('XYZ', coeffs=[1.0])
    label = _operator_label(op)
    assert 'XYZ' in label

def test_operator_label_multiple_paulis_s0_51_s0_51_s0_51_s0_51_s0_51():
    op = SparsePauliOp(['XY', 'IZ'], coeffs=[1.0, 2.0])
    label = _operator_label(op)
    assert '(' in label
    assert '+' in label

def test_operator_label_sparse_observable_single_s0_52_s0_52_s0_52_s0_52_s0_52():
    obs = SparseObservable('01')
    label = _operator_label(obs)
    assert isinstance(label, str)
    assert len(label) > 0

def test_sparse_term_label_s0_53_s0_53_s0_53_s0_53_s0_53():
    obs = SparseObservable('01')
    term = obs[0]
    label = _sparse_term_label(term)
    assert isinstance(label, str)
    assert len(label) > 0

def test_get_default_label_single_s0_54_s0_54_s0_54_s0_54_s0_54():
    op = SparsePauliOp('Z', coeffs=[1.0])
    label = _get_default_label(op)
    assert label.startswith('exp(-it')

def test_get_default_label_list_s0_55_s0_55_s0_55_s0_55_s0_55():
    ops = [SparsePauliOp('X', coeffs=[1.0]), SparsePauliOp('Z', coeffs=[1.0])]
    label = _get_default_label(ops)
    assert label.startswith('exp(-it [')

def test_merge_two_gates_same_operator_s0_56_s0_56_s0_56_s0_56_s0_56():
    g1 = PauliEvolutionGate(Pauli('Z'), time=1.0)
    g2 = PauliEvolutionGate(Pauli('Z'), time=2.0)
    merged = _merge_two_pauli_evolutions(g1, g2)
    assert merged is not None
    assert merged.time == pytest.approx(3.0)

def test_merge_two_gates_different_operator_s0_57_s0_57_s0_57_s0_57_s0_57():
    g1 = PauliEvolutionGate(Pauli('Z'), time=1.0)
    g2 = PauliEvolutionGate(Pauli('X'), time=2.0)
    merged = _merge_two_pauli_evolutions(g1, g2)
    assert merged is None

def test_merge_non_pauli_evolution_gate_s0_58_s0_58_s0_58_s0_58_s0_58():
    g1 = XGate()
    g2 = PauliEvolutionGate(Pauli('Z'), time=1.0)
    merged = _merge_two_pauli_evolutions(g1, g2)
    assert merged is None

def test_merge_sparse_observable_gates_s0_59_s0_59_s0_59_s0_59_s0_59():
    obs = SparseObservable('01')
    g1 = PauliEvolutionGate(obs, time=1.0)
    g2 = PauliEvolutionGate(obs, time=0.5)
    merged = _merge_two_pauli_evolutions(g1, g2)
    assert merged is not None
    assert merged.time == pytest.approx(1.5)

def test_pauli_rotation_trace_and_dim_single_pauli_s0_60_s0_60_s0_60_s0_60_s0_60():
    gate = PauliEvolutionGate(Pauli('Z'), time=0.5)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace_over_dim, dim = result
    assert dim == 2
    assert trace_over_dim == pytest.approx(np.cos(0.5))

def test_pauli_rotation_trace_and_dim_parameterized_s0_61_s0_61_s0_61_s0_61_s0_61():
    p = Parameter('t')
    gate = PauliEvolutionGate(Pauli('Z'), time=p)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is None

def test_pauli_rotation_trace_and_dim_not_pauli_evolution_s0_62_s0_62_s0_62_s0_62_s0_62():
    result = _pauli_rotation_trace_and_dim(XGate())
    assert result is None

def test_pauli_rotation_trace_and_dim_list_single_element_s0_63_s0_63_s0_63_s0_63_s0_63():
    gate = PauliEvolutionGate([Pauli('X')], time=0.5)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace_over_dim, dim = result
    assert dim == 2

def test_pauli_rotation_trace_and_dim_list_multiple_elements_s0_64_s0_64_s0_64_s0_64_s0_64():
    gate = PauliEvolutionGate([Pauli('X'), Pauli('Z')], time=0.5)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is None

def test_pauli_rotation_trace_and_dim_sparse_observable_single_s0_65_s0_65_s0_65_s0_65_s0_65():
    obs = SparseObservable('01')
    gate = PauliEvolutionGate(obs, time=0.5)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is None

def test_roundtrip_bind_and_matrix_s0_66_s0_66_s0_66_s0_66_s0_66():
    p = Parameter('t')
    gate = PauliEvolutionGate(Pauli('X'), time=p)
    bound = PauliEvolutionGate(Pauli('X'), time=1.0)
    mat = bound.to_matrix()
    expected = expm(-1j * np.array([[0, 1], [1, 0]]))
    np.testing.assert_allclose(mat, expected, atol=1e-12)

def test_gate_is_unitary_s0_67_s0_67_s0_67_s0_67_s0_67():
    gate = PauliEvolutionGate(Pauli('ZZ'), time=0.7)
    mat = gate.to_matrix()
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(4), atol=1e-10)

def test_gate_with_sparse_pauli_op_multiple_terms_s0_68_s0_68_s0_68_s0_68_s0_68():
    op = SparsePauliOp(['XX', 'YY'], coeffs=[0.5, 0.3])
    gate = PauliEvolutionGate(op, time=1.0)
    mat = gate.to_matrix()
    assert mat.shape == (4, 4)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(4), atol=1e-10)

def test_control_matrix_is_unitary_s0_69_s0_69_s0_69_s0_69_s0_69():
    gate = PauliEvolutionGate(Pauli('Z'), time=0.5)
    ctrl = gate.control()
    mat = ctrl.to_matrix()
    dim = 2 ** ctrl.num_qubits
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(dim), atol=1e-10)

def test_inverse_of_inverse_returns_original_time_s0_70_s0_70_s0_70_s0_70_s0_70():
    gate = PauliEvolutionGate(Pauli('Z'), time=1.5)
    inv_inv = gate.inverse().inverse()
    assert inv_inv.time == pytest.approx(1.5)

def test_power_one_returns_same_time_s0_71_s0_71_s0_71_s0_71_s0_71():
    gate = PauliEvolutionGate(Pauli('Z'), time=2.0)
    assert gate.power(1).time == pytest.approx(2.0)
import numpy as np
import pytest
from qiskit.circuit.library.pauli_evolution import PauliEvolutionGate, _to_sparse_op, _to_sparse_observable, _operator_label, _sparse_term_label, _get_default_label, _merge_two_pauli_evolutions, _pauli_rotation_trace_and_dim
from qiskit.quantum_info import Pauli, SparsePauliOp, SparseObservable
from qiskit.circuit import Parameter
from qiskit.circuit.gate import Gate

def test_empty_list_operator_raises_s1_1_s0_72_s0_72_s0_72_s0_72():
    with pytest.raises(ValueError, match='cannot be an empty list'):
        PauliEvolutionGate([], time=1.0)

def test_list_with_mismatched_qubit_counts_raises_s1_2_s0_73_s0_73_s0_73_s0_73():
    ops = [SparsePauliOp('XYZ'), SparsePauliOp('XX')]
    with pytest.raises(ValueError, match='same number of qubits'):
        PauliEvolutionGate(ops, time=1.0)

def test_unsupported_operator_type_raises_s1_3_s0_74_s0_74_s0_74_s0_74():
    with pytest.raises(ValueError, match='Unsupported operator type'):
        PauliEvolutionGate('not_an_operator', time=1.0)

def test_complex_coefficients_raises_s1_4_s0_75_s0_75_s0_75_s0_75():
    op = SparsePauliOp('Z', coeffs=[1 + 1j])
    with pytest.raises(ValueError, match='complex coefficients'):
        PauliEvolutionGate(op, time=1.0)

def test_parameter_expression_coeff_raises_s1_5_s0_76_s0_76_s0_76_s0_76():
    p = Parameter('theta')
    op = SparsePauliOp('Z', coeffs=[p])
    with pytest.raises(ValueError, match='ParameterExpression'):
        PauliEvolutionGate(op, time=1.0)

def test_default_label_is_set_for_single_operator_s1_6_s0_77_s0_77_s0_77_s0_77():
    op = SparsePauliOp('Z')
    gate = PauliEvolutionGate(op, time=0.5)
    assert gate.label is not None
    assert 'exp(-it' in gate.label

def test_default_label_for_list_of_operators_s1_7_s0_78_s0_78_s0_78_s0_78():
    ops = [SparsePauliOp('Z'), SparsePauliOp('X')]
    gate = PauliEvolutionGate(ops, time=1.0)
    assert gate.label is not None
    assert gate.label.startswith('exp(-it [')

def test_explicit_label_overrides_default_s1_8_s0_79_s0_79_s0_79_s0_79():
    op = SparsePauliOp('Z')
    gate = PauliEvolutionGate(op, time=1.0, label='my_label')
    assert gate.label == 'my_label'

def test_time_setter_s1_9_s0_80_s0_80_s0_80_s0_80():
    op = SparsePauliOp('Z')
    gate = PauliEvolutionGate(op, time=1.0)
    gate.time = 2.5
    assert gate.time == 2.5

def test_time_property_returns_param_s1_10_s0_81_s0_81_s0_81_s0_81():
    op = SparsePauliOp('Z')
    gate = PauliEvolutionGate(op, time=3.0)
    assert gate.time == 3.0

def test_int_time_converted_to_float_s1_11_s0_82_s0_82_s0_82_s0_82():
    op = SparsePauliOp('Z')
    gate = PauliEvolutionGate(op, time=2)
    assert isinstance(gate.time, float)

def test_parameter_time_s1_12_s0_83_s0_83_s0_83_s0_83():
    op = SparsePauliOp('Z')
    t = Parameter('t')
    gate = PauliEvolutionGate(op, time=t)
    assert gate.time == t
    assert gate.is_parameterized()

def test_to_matrix_with_non_numeric_parameter_raises_s1_13_s0_84_s0_84_s0_84_s0_84():
    op = SparsePauliOp('Z')
    t = Parameter('t')
    gate = PauliEvolutionGate(op, time=t)
    with pytest.raises(ValueError, match='non-numeric parameter'):
        gate.to_matrix()

def test_to_matrix_single_pauli_s1_14_s0_85_s0_85_s0_85_s0_85():
    op = SparsePauliOp('Z')
    gate = PauliEvolutionGate(op, time=0.0)
    mat = gate.to_matrix()
    np.testing.assert_allclose(mat, np.eye(2), atol=1e-12)

def test_to_matrix_list_operator_s1_15_s0_86_s0_86_s0_86_s0_86():
    ops = [SparsePauliOp('Z'), SparsePauliOp('X')]
    gate = PauliEvolutionGate(ops, time=0.0)
    mat = gate.to_matrix()
    np.testing.assert_allclose(mat, np.eye(2), atol=1e-12)

def test_to_matrix_sparse_observable_operator_s1_16_s0_87_s0_87_s0_87_s0_87():
    op = SparseObservable('Z')
    gate = PauliEvolutionGate(op, time=0.0)
    mat = gate.to_matrix()
    np.testing.assert_allclose(mat, np.eye(2), atol=1e-12)

def test_inverse_flips_time_s1_17_s0_88_s0_88_s0_88_s0_88():
    op = SparsePauliOp('Z')
    gate = PauliEvolutionGate(op, time=1.5)
    inv = gate.inverse()
    assert inv.time == -1.5

def test_inverse_of_negative_time_s1_18_s0_89_s0_89_s0_89_s0_89():
    op = SparsePauliOp('Z')
    gate = PauliEvolutionGate(op, time=-2.0)
    inv = gate.inverse()
    assert inv.time == 2.0

def test_power_scales_time_s1_19_s0_90_s0_90_s0_90_s0_90():
    op = SparsePauliOp('Z')
    gate = PauliEvolutionGate(op, time=1.0)
    p = gate.power(3)
    assert p.time == 3.0

def test_power_zero_s1_20_s0_91_s0_91_s0_91_s0_91():
    op = SparsePauliOp('Z')
    gate = PauliEvolutionGate(op, time=2.0)
    p = gate.power(0)
    assert p.time == 0.0

def test_return_repeat_delegates_to_power_s1_21_s0_92_s0_92_s0_92_s0_92():
    op = SparsePauliOp('Z')
    gate = PauliEvolutionGate(op, time=1.0)
    rep = gate._return_repeat(4)
    assert rep.time == 4.0

def test_control_default_ctrl_state_s1_22_s0_93_s0_93_s0_93_s0_93():
    op = SparsePauliOp('Z')
    gate = PauliEvolutionGate(op, time=1.0)
    ctrl = gate.control(num_ctrl_qubits=2)
    assert ctrl.num_qubits == 3

def test_control_int_ctrl_state_s1_23_s0_94_s0_94_s0_94_s0_94():
    op = SparsePauliOp('Z')
    gate = PauliEvolutionGate(op, time=1.0)
    ctrl = gate.control(num_ctrl_qubits=2, ctrl_state=1)
    assert ctrl.num_qubits == 3

def test_control_string_ctrl_state_wrong_length_raises_s1_24_s0_95_s0_95_s0_95_s0_95():
    op = SparsePauliOp('Z')
    gate = PauliEvolutionGate(op, time=1.0)
    with pytest.raises(ValueError, match='Length of ctrl_state'):
        gate.control(num_ctrl_qubits=2, ctrl_state='1')

def test_control_preserves_time_s1_25_s0_96_s0_96_s0_96_s0_96():
    op = SparsePauliOp('Z')
    gate = PauliEvolutionGate(op, time=2.5)
    ctrl = gate.control(num_ctrl_qubits=1)
    assert ctrl.time == 2.5

def test_validate_parameter_int_becomes_float_s1_26_s0_97_s0_97_s0_97_s0_97():
    op = SparsePauliOp('Z')
    gate = PauliEvolutionGate.__new__(PauliEvolutionGate)
    result = gate.validate_parameter(3)
    assert isinstance(result, float)
    assert result == 3.0

def test_validate_parameter_float_passes_s1_27_s0_98_s0_98_s0_98_s0_98():
    op = SparsePauliOp('Z')
    gate = PauliEvolutionGate.__new__(PauliEvolutionGate)
    result = gate.validate_parameter(1.5)
    assert result == 1.5

def test_to_sparse_op_from_pauli_s1_28_s0_99_s0_99_s0_99_s0_99():
    p = Pauli('XYZ')
    result = _to_sparse_op(p)
    assert isinstance(result, SparsePauliOp)

def test_to_sparse_op_passthrough_sparse_pauli_op_s1_29_s0_100_s0_100_s0_100_s0_100():
    op = SparsePauliOp('XY')
    result = _to_sparse_op(op)
    assert result is op

def test_to_sparse_op_passthrough_sparse_observable_s1_30_s0_101_s0_101_s0_101_s0_101():
    op = SparseObservable('XY')
    result = _to_sparse_op(op)
    assert result is op

def test_to_sparse_observable_from_sparse_pauli_op_s1_31_s0_102_s0_102_s0_102_s0_102():
    op = SparsePauliOp('XYZ')
    result = _to_sparse_observable(op)
    assert isinstance(result, SparseObservable)

def test_to_sparse_observable_passthrough_s1_32_s0_103_s0_103_s0_103_s0_103():
    op = SparseObservable('XYZ')
    result = _to_sparse_observable(op)
    assert result is op

def test_operator_label_single_sparse_pauli_op_s1_33_s0_104_s0_104_s0_104_s0_104():
    op = SparsePauliOp('XYZ')
    label = _operator_label(op)
    assert 'XYZ' in label

def test_operator_label_multi_term_sparse_pauli_op_s1_34_s0_105_s0_105_s0_105_s0_105():
    op = SparsePauliOp.from_list([('XY', 1.0), ('YZ', 0.5)])
    label = _operator_label(op)
    assert '(' in label
    assert '+' in label

def test_sparse_term_label_s1_35_s0_106_s0_106_s0_106_s0_106():
    obs = SparseObservable('XZ')
    term = obs[0]
    label = _sparse_term_label(term)
    assert isinstance(label, str)
    assert len(label) > 0

def test_get_default_label_single_s1_36_s0_107_s0_107_s0_107_s0_107():
    op = SparsePauliOp('Z')
    label = _get_default_label(op)
    assert label.startswith('exp(-it ')

def test_get_default_label_list_s1_37_s0_108_s0_108_s0_108_s0_108():
    ops = [SparsePauliOp('Z'), SparsePauliOp('X')]
    label = _get_default_label(ops)
    assert label.startswith('exp(-it [')

def test_merge_returns_none_for_non_pauli_gate_s1_38_s0_109_s0_109_s0_109_s0_109():
    g1 = PauliEvolutionGate(SparsePauliOp('Z'), time=1.0)
    assert _merge_two_pauli_evolutions(g1, 'not_a_gate') is None

def test_merge_returns_none_for_different_operators_s1_39_s0_110_s0_110_s0_110_s0_110():
    g1 = PauliEvolutionGate(SparsePauliOp('Z'), time=1.0)
    g2 = PauliEvolutionGate(SparsePauliOp('X'), time=1.0)
    assert _merge_two_pauli_evolutions(g1, g2) is None

def test_merge_same_operator_sums_time_s1_40_s0_111_s0_111_s0_111_s0_111():
    g1 = PauliEvolutionGate(SparsePauliOp('Z'), time=1.0)
    g2 = PauliEvolutionGate(SparsePauliOp('Z'), time=2.0)
    merged = _merge_two_pauli_evolutions(g1, g2)
    assert merged is not None
    assert merged.time == 3.0

def test_merge_sparse_observables_s1_41_s0_112_s0_112_s0_112_s0_112():
    g1 = PauliEvolutionGate(SparseObservable('XYZ'), time=1.0)
    g2 = PauliEvolutionGate(SparseObservable('XYZ'), time=0.5)
    merged = _merge_two_pauli_evolutions(g1, g2)
    assert merged is not None
    assert merged.time == 1.5

def test_pauli_rotation_trace_non_gate_returns_none_s1_42_s0_113_s0_113_s0_113_s0_113():
    assert _pauli_rotation_trace_and_dim('not_a_gate') is None

def test_pauli_rotation_trace_parameterized_returns_none_s1_43_s0_114_s0_114_s0_114_s0_114():
    op = SparsePauliOp('Z')
    gate = PauliEvolutionGate(op, time=Parameter('t'))
    assert _pauli_rotation_trace_and_dim(gate) is None

def test_pauli_rotation_trace_list_multiple_returns_none_s1_44_s0_115_s0_115_s0_115_s0_115():
    ops = [SparsePauliOp('Z'), SparsePauliOp('X')]
    gate = PauliEvolutionGate(ops, time=1.0)
    assert _pauli_rotation_trace_and_dim(gate) is None

def test_pauli_rotation_trace_list_single_element_s1_45_s0_116_s0_116_s0_116_s0_116():
    ops = [SparsePauliOp('Z')]
    gate = PauliEvolutionGate(ops, time=1.0)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace, dim = result
    assert dim == 2

def test_pauli_rotation_trace_multi_term_sparse_pauli_op_returns_none_s1_46_s0_117_s0_117_s0_117_s0_117():
    op = SparsePauliOp.from_list([('XY', 1.0), ('YZ', 0.5)])
    gate = PauliEvolutionGate(op, time=1.0)
    assert _pauli_rotation_trace_and_dim(gate) is None

def test_pauli_rotation_trace_single_pauli_s1_47_s0_118_s0_118_s0_118_s0_118():
    op = SparsePauliOp('XYZ')
    gate = PauliEvolutionGate(op, time=1.0)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace, dim = result
    assert dim == 8

def test_pauli_rotation_trace_sparse_observable_single_term_s1_48_s0_119_s0_119_s0_119_s0_119():
    op = SparseObservable('XY')
    gate = PauliEvolutionGate(op, time=1.0)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace, dim = result
    assert dim == 4

def test_pauli_rotation_trace_sparse_observable_multi_term_returns_none_s1_49_s0_120_s0_120_s0_120_s0_120():
    op = SparseObservable('XY') + SparseObservable('YZ')
    gate = PauliEvolutionGate(op, time=1.0)
    assert _pauli_rotation_trace_and_dim(gate) is None

def test_define_creates_definition_s1_50_s0_121_s0_121_s0_121_s0_121():
    op = SparsePauliOp('Z')
    gate = PauliEvolutionGate(op, time=0.5)
    gate._define()
    assert gate.definition is not None

def test_custom_synthesis_is_stored_s1_51_s0_122_s0_122_s0_122_s0_122():
    from qiskit.synthesis.evolution import LieTrotter
    syn = LieTrotter(reps=3)
    op = SparsePauliOp('Z')
    gate = PauliEvolutionGate(op, time=1.0, synthesis=syn)
    assert gate.synthesis is syn

def test_default_synthesis_is_lie_trotter_s1_52_s0_123_s0_123_s0_123_s0_123():
    from qiskit.synthesis.evolution import LieTrotter
    op = SparsePauliOp('Z')
    gate = PauliEvolutionGate(op, time=1.0)
    assert isinstance(gate.synthesis, LieTrotter)

def test_extract_sparse_observable_single_s1_53_s0_124_s0_124_s0_124_s0_124():
    op = SparsePauliOp('XYZ')
    gate = PauliEvolutionGate(op, time=1.0)
    obs = gate._extract_sparse_observable()
    assert isinstance(obs, SparseObservable)

def test_extract_sparse_observable_list_s1_54_s0_125_s0_125_s0_125_s0_125():
    ops = [SparsePauliOp('XYZ'), SparsePauliOp('XYZ')]
    gate = PauliEvolutionGate(ops, time=1.0)
    obs = gate._extract_sparse_observable()
    assert isinstance(obs, SparseObservable)

def test_pauli_input_converted_to_sparse_pauli_op_s1_55_s0_126_s0_126_s0_126_s0_126():
    p = Pauli('XYZ')
    gate = PauliEvolutionGate(p, time=1.0)
    assert isinstance(gate.operator, SparsePauliOp)

def test_control_with_list_operator_s1_56_s0_127_s0_127_s0_127_s0_127():
    ops = [SparsePauliOp('Z'), SparsePauliOp('X')]
    gate = PauliEvolutionGate(ops, time=1.0)
    ctrl = gate.control(num_ctrl_qubits=1)
    assert ctrl.num_qubits == 2
    assert isinstance(ctrl.operator, list)

def test_default_synthesis_uses_single_repetition_s1_1_s0_128_s0_128_s0_128():
    from qiskit.quantum_info import SparsePauliOp
    from qiskit.synthesis.evolution import LieTrotter
    from qiskit.circuit.library import PauliEvolutionGate
    op = SparsePauliOp('Z')
    gate = PauliEvolutionGate(op, time=1.0)
    assert isinstance(gate.synthesis, LieTrotter)
    assert gate.synthesis.reps == 1

def test_validate_parameter_converts_bool_to_float_s1_1_s0_129_s0_129():
    """In the original version, bool (subclass of int) is converted to float.
    The mutant excludes bool, so True/False pass through unconverted."""
    from qiskit.circuit.library import PauliEvolutionGate
    from qiskit.quantum_info import SparsePauliOp
    op = SparsePauliOp('Z')
    gate = PauliEvolutionGate(op, time=1.0)
    result = gate.validate_parameter(True)
    assert isinstance(result, float)
    assert result == 1.0
    result_false = gate.validate_parameter(False)
    assert isinstance(result_false, float)
    assert result_false == 0.0

def test_inverse_does_not_preserve_label_s1_1_s0_130():
    """The inverse of a PauliEvolutionGate should not carry over the original label."""
    from qiskit.circuit.library import PauliEvolutionGate
    from qiskit.quantum_info import SparsePauliOp
    op = SparsePauliOp('Z')
    gate = PauliEvolutionGate(op, time=1.0, label='my_custom_label')
    inv = gate.inverse()
    assert inv.label != 'my_custom_label'

# === Segment 1 ===
def test_extract_sparse_observable_tuple_operator_s1_1():
    """When self.operator is a tuple, _extract_sparse_observable should pass the
    entire tuple to _to_sparse_observable (original behavior), not just the first element."""
    from unittest.mock import patch, MagicMock
    from qiskit.circuit.library import PauliEvolutionGate
    from qiskit.quantum_info import SparsePauliOp
    op = SparsePauliOp('Z')
    gate = PauliEvolutionGate(op, time=1.0)
    gate.operator = (op, op)
    with patch('qiskit.circuit.library.pauli_evolution._to_sparse_observable') as mock_to_sparse:
        mock_to_sparse.return_value = MagicMock()
        gate._extract_sparse_observable()
        mock_to_sparse.assert_called_once_with((op, op))
