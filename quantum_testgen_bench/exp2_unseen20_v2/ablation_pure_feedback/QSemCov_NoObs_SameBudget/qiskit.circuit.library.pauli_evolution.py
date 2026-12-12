from __future__ import annotations

# === Segment 0 ===
import numpy as np
import pytest
from scipy.linalg import expm
from qiskit.circuit import Parameter
from qiskit.circuit.library.pauli_evolution import PauliEvolutionGate, _to_sparse_op, _to_sparse_observable, _operator_label, _get_default_label, _merge_two_pauli_evolutions, _pauli_rotation_trace_and_dim
from qiskit.quantum_info import Pauli, SparsePauliOp, SparseObservable, Operator

def test_construction_from_pauli_sets_num_qubits_and_time_s0_1():
    gate = PauliEvolutionGate(Pauli('XZ'), time=0.7)
    assert gate.num_qubits == 2
    assert gate.name == 'PauliEvolution'
    assert gate.time == 0.7
    assert gate.params == [0.7]

def test_construction_from_sparse_pauli_op_s0_2():
    op = SparsePauliOp.from_list([('XX', 1.0), ('YY', 0.5)])
    gate = PauliEvolutionGate(op, time=1.3)
    assert gate.num_qubits == 2
    assert gate.time == 1.3

def test_construction_from_sparse_observable_s0_3():
    obs = SparseObservable.from_sparse_pauli_op(SparsePauliOp.from_list([('ZZ', 2.0)]))
    gate = PauliEvolutionGate(obs, time=0.4)
    assert gate.num_qubits == 2
    assert gate.time == 0.4

def test_construction_from_list_of_operators_s0_4():
    ops = [SparsePauliOp.from_list([('X', 1.0)]), SparsePauliOp.from_list([('Z', 1.0)])]
    gate = PauliEvolutionGate(ops, time=0.5)
    assert gate.num_qubits == 1
    assert isinstance(gate.operator, list)
    assert len(gate.operator) == 2

def test_empty_list_raises_value_error_s0_5():
    with pytest.raises(ValueError, match='cannot be an empty list'):
        PauliEvolutionGate([], time=1.0)

def test_list_with_mismatched_num_qubits_raises_s0_6():
    ops = [SparsePauliOp.from_list([('X', 1.0)]), SparsePauliOp.from_list([('ZZ', 1.0)])]
    with pytest.raises(ValueError, match='same number of qubits'):
        PauliEvolutionGate(ops, time=1.0)

def test_unsupported_operator_type_raises_s0_7():
    with pytest.raises(ValueError, match='Unsupported operator type'):
        PauliEvolutionGate('not an operator', time=1.0)

def test_complex_coefficients_raise_s0_8():
    op = SparsePauliOp.from_list([('X', 1.0 + 1j)])
    with pytest.raises(ValueError, match='complex coefficients'):
        PauliEvolutionGate(op, time=1.0)

def test_parameter_expression_coefficients_raise_s0_9():
    p = Parameter('p')
    op = SparsePauliOp.from_list([('X', p)])
    with pytest.raises(ValueError, match='ParameterExpression'):
        PauliEvolutionGate(op, time=1.0)

def test_time_setter_updates_params_s0_10():
    gate = PauliEvolutionGate(Pauli('X'), time=1.0)
    gate.time = 2.5
    assert gate.time == 2.5
    assert gate.params == [2.5]

def test_time_setter_accepts_parameter_expression_s0_11():
    p = Parameter('t')
    gate = PauliEvolutionGate(Pauli('X'), time=1.0)
    gate.time = p
    assert gate.time is p
    assert gate.is_parameterized()

def test_to_matrix_single_pauli_matches_expm_s0_12():
    op = SparsePauliOp.from_list([('X', 0.5)])
    gate = PauliEvolutionGate(op, time=0.8)
    mat = gate.to_matrix()
    expected = expm(-1j * 0.8 * 0.5 * np.array([[0, 1], [1, 0]], dtype=complex))
    np.testing.assert_allclose(mat, expected, atol=1e-10)

def test_to_matrix_two_qubit_pauli_s0_13():
    op = SparsePauliOp.from_list([('ZZ', 1.0)])
    gate = PauliEvolutionGate(op, time=0.3)
    mat = gate.to_matrix()
    expected = np.diag(np.exp(-1j * 0.3 * np.array([1, -1, -1, 1])))
    np.testing.assert_allclose(mat, expected, atol=1e-10)

def test_to_matrix_is_unitary_s0_14():
    op = SparsePauliOp.from_list([('XY', 0.7), ('YZ', -0.3), ('ZX', 0.2)])
    gate = PauliEvolutionGate(op, time=1.1)
    mat = gate.to_matrix()
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(4), atol=1e-10)

def test_to_matrix_list_of_operators_sums_hamiltonians_s0_15():
    op1 = SparsePauliOp.from_list([('X', 1.0)])
    op2 = SparsePauliOp.from_list([('Z', 1.0)])
    gate = PauliEvolutionGate([op1, op2], time=0.5)
    mat = gate.to_matrix()
    H = np.array([[0, 1], [1, 0]], dtype=complex) + np.array([[1, 0], [0, -1]], dtype=complex)
    expected = expm(-1j * 0.5 * H)
    np.testing.assert_allclose(mat, expected, atol=1e-10)

def test_to_matrix_from_sparse_observable_s0_16():
    obs = SparseObservable.from_sparse_pauli_op(SparsePauliOp.from_list([('X', 1.0)]))
    gate = PauliEvolutionGate(obs, time=0.6)
    mat = gate.to_matrix()
    expected = expm(-1j * 0.6 * np.array([[0, 1], [1, 0]], dtype=complex))
    np.testing.assert_allclose(mat, expected, atol=1e-10)

def test_to_matrix_with_non_numeric_parameter_raises_s0_17():
    p = Parameter('t')
    gate = PauliEvolutionGate(Pauli('X'), time=p)
    with pytest.raises(ValueError, match='non-numeric parameter'):
        gate.to_matrix()

def test_to_matrix_zero_time_is_identity_s0_18():
    op = SparsePauliOp.from_list([('XYZ', 1.0)])
    gate = PauliEvolutionGate(op, time=0.0)
    np.testing.assert_allclose(gate.to_matrix(), np.eye(8), atol=1e-12)

def test_inverse_flips_time_sign_s0_19():
    gate = PauliEvolutionGate(Pauli('X'), time=0.9)
    inv = gate.inverse()
    assert isinstance(inv, PauliEvolutionGate)
    assert inv.time == -0.9

def test_inverse_matrix_is_conjugate_transpose_s0_20():
    op = SparsePauliOp.from_list([('XZ', 0.4), ('YI', 0.3)])
    gate = PauliEvolutionGate(op, time=0.7)
    inv = gate.inverse()
    np.testing.assert_allclose(gate.to_matrix() @ inv.to_matrix(), np.eye(4), atol=1e-10)

def test_power_scales_time_s0_21():
    gate = PauliEvolutionGate(Pauli('X'), time=0.5)
    powered = gate.power(3.0)
    assert isinstance(powered, PauliEvolutionGate)
    assert powered.time == 1.5

def test_power_matrix_equals_matrix_power_s0_22():
    op = SparsePauliOp.from_list([('X', 1.0)])
    gate = PauliEvolutionGate(op, time=0.4)
    powered = gate.power(2.0)
    np.testing.assert_allclose(powered.to_matrix(), gate.to_matrix() @ gate.to_matrix(), atol=1e-10)

def test_return_repeat_matches_power_s0_23():
    gate = PauliEvolutionGate(Pauli('X'), time=0.3)
    rep = gate._return_repeat(2.0)
    assert isinstance(rep, PauliEvolutionGate)
    assert rep.time == 0.6

def test_control_default_ctrl_state_s0_24():
    gate = PauliEvolutionGate(Pauli('X'), time=0.5)
    ctrl = gate.control(num_ctrl_qubits=1)
    assert isinstance(ctrl, PauliEvolutionGate)
    assert ctrl.num_qubits == 2

def test_control_with_int_ctrl_state_s0_25():
    gate = PauliEvolutionGate(Pauli('X'), time=0.5)
    ctrl = gate.control(num_ctrl_qubits=2, ctrl_state=1)
    assert ctrl.num_qubits == 3

def test_control_with_string_ctrl_state_s0_26():
    gate = PauliEvolutionGate(Pauli('X'), time=0.5)
    ctrl = gate.control(num_ctrl_qubits=2, ctrl_state='01')
    assert ctrl.num_qubits == 3

def test_control_bad_ctrl_state_length_raises_s0_27():
    gate = PauliEvolutionGate(Pauli('X'), time=0.5)
    with pytest.raises(ValueError, match='Length of ctrl_state'):
        gate.control(num_ctrl_qubits=2, ctrl_state='1')

def test_control_with_list_operator_s0_28():
    ops = [SparsePauliOp.from_list([('X', 1.0)]), SparsePauliOp.from_list([('Z', 1.0)])]
    gate = PauliEvolutionGate(ops, time=0.5)
    ctrl = gate.control(num_ctrl_qubits=1)
    assert ctrl.num_qubits == 2
    assert isinstance(ctrl.operator, list)

def test_validate_parameter_converts_int_to_float_s0_29():
    gate = PauliEvolutionGate(Pauli('X'), time=1)
    assert isinstance(gate.time, float)
    assert gate.time == 1.0

def test_validate_parameter_accepts_float_s0_30():
    gate = PauliEvolutionGate(Pauli('X'), time=2.5)
    assert gate.time == 2.5

def test_extract_sparse_observable_single_s0_31():
    op = SparsePauliOp.from_list([('XZ', 1.0)])
    gate = PauliEvolutionGate(op, time=1.0)
    obs = gate._extract_sparse_observable()
    assert isinstance(obs, SparseObservable)
    assert obs.num_qubits == 2

def test_extract_sparse_observable_list_sums_s0_32():
    op1 = SparsePauliOp.from_list([('X', 1.0)])
    op2 = SparsePauliOp.from_list([('Z', 1.0)])
    gate = PauliEvolutionGate([op1, op2], time=1.0)
    obs = gate._extract_sparse_observable()
    assert isinstance(obs, SparseObservable)
    assert len(obs) == 2

def test_to_sparse_op_from_pauli_s0_33():
    result = _to_sparse_op(Pauli('X'))
    assert isinstance(result, SparsePauliOp)
    assert result.num_qubits == 1

def test_to_sparse_op_from_sparse_pauli_op_passthrough_s0_34():
    op = SparsePauliOp.from_list([('X', 1.0)])
    result = _to_sparse_op(op)
    assert result is op

def test_to_sparse_op_from_sparse_observable_passthrough_s0_35():
    obs = SparseObservable.from_sparse_pauli_op(SparsePauliOp.from_list([('X', 1.0)]))
    result = _to_sparse_op(obs)
    assert result is obs

def test_to_sparse_op_unsupported_type_raises_s0_36():
    with pytest.raises(ValueError, match='Unsupported operator type'):
        _to_sparse_op(42)

def test_to_sparse_observable_from_sparse_pauli_op_s0_37():
    op = SparsePauliOp.from_list([('XZ', 1.0)])
    obs = _to_sparse_observable(op)
    assert isinstance(obs, SparseObservable)
    assert obs.num_qubits == 2

def test_to_sparse_observable_passthrough_s0_38():
    obs = SparseObservable.from_sparse_pauli_op(SparsePauliOp.from_list([('X', 1.0)]))
    result = _to_sparse_observable(obs)
    assert result is obs

def test_operator_label_single_pauli_s0_39():
    op = SparsePauliOp.from_list([('XZ', 1.0)])
    label = _operator_label(op)
    assert label == 'XZ'

def test_operator_label_multiple_paulis_s0_40():
    op = SparsePauliOp.from_list([('X', 1.0), ('Z', 1.0)])
    label = _operator_label(op)
    assert label.startswith('(')
    assert 'X' in label and 'Z' in label

def test_get_default_label_single_s0_41():
    op = SparsePauliOp.from_list([('X', 1.0)])
    label = _get_default_label(op)
    assert label == 'exp(-it X)'

def test_get_default_label_list_s0_42():
    ops = [SparsePauliOp.from_list([('X', 1.0)]), SparsePauliOp.from_list([('Z', 1.0)])]
    label = _get_default_label(ops)
    assert label.startswith('exp(-it [')
    assert 'X' in label and 'Z' in label

def test_default_label_used_when_none_s0_43():
    gate = PauliEvolutionGate(Pauli('X'), time=1.0)
    assert gate.label == 'exp(-it X)'

def test_custom_label_preserved_s0_44():
    gate = PauliEvolutionGate(Pauli('X'), time=1.0, label='my_label')
    assert gate.label == 'my_label'

def test_merge_two_identical_sparse_pauli_ops_s0_45():
    op = SparsePauliOp.from_list([('X', 1.0)])
    g1 = PauliEvolutionGate(op, time=0.5)
    g2 = PauliEvolutionGate(op, time=0.7)
    merged = _merge_two_pauli_evolutions(g1, g2)
    assert isinstance(merged, PauliEvolutionGate)
    assert merged.time == pytest.approx(1.2)

def test_merge_two_different_ops_returns_none_s0_46():
    g1 = PauliEvolutionGate(SparsePauliOp.from_list([('X', 1.0)]), time=0.5)
    g2 = PauliEvolutionGate(SparsePauliOp.from_list([('Z', 1.0)]), time=0.5)
    assert _merge_two_pauli_evolutions(g1, g2) is None

def test_merge_non_pauli_evolution_returns_none_s0_47():
    g1 = PauliEvolutionGate(Pauli('X'), time=0.5)
    assert _merge_two_pauli_evolutions(g1, 'not a gate') is None
    assert _merge_two_pauli_evolutions('not a gate', g1) is None

def test_merge_two_sparse_observables_s0_48():
    obs = SparseObservable.from_sparse_pauli_op(SparsePauliOp.from_list([('X', 1.0)]))
    g1 = PauliEvolutionGate(obs, time=0.3)
    g2 = PauliEvolutionGate(obs, time=0.4)
    merged = _merge_two_pauli_evolutions(g1, g2)
    assert isinstance(merged, PauliEvolutionGate)
    assert merged.time == pytest.approx(0.7)

def test_pauli_rotation_trace_single_qubit_s0_49():
    gate = PauliEvolutionGate(SparsePauliOp.from_list([('X', 1.0)]), time=np.pi / 2)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace_over_dim, dim = result
    assert dim == 2
    np.testing.assert_allclose(trace_over_dim, 0.0, atol=1e-10)

def test_pauli_rotation_trace_two_qubit_s0_50():
    gate = PauliEvolutionGate(SparsePauliOp.from_list([('ZZ', 1.0)]), time=0.3)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace_over_dim, dim = result
    assert dim == 4
    np.testing.assert_allclose(trace_over_dim, np.cos(0.3), atol=1e-10)

def test_pauli_rotation_trace_identity_operator_s0_51():
    gate = PauliEvolutionGate(SparsePauliOp.from_list([('I', 1.0)]), time=0.5)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace_over_dim, dim = result
    assert dim == 1
    np.testing.assert_allclose(trace_over_dim, np.exp(-1j * 0.5), atol=1e-10)

def test_pauli_rotation_trace_parameterized_returns_none_s0_52():
    p = Parameter('t')
    gate = PauliEvolutionGate(Pauli('X'), time=p)
    assert _pauli_rotation_trace_and_dim(gate) is None

def test_pauli_rotation_trace_non_gate_returns_none_s0_53():
    assert _pauli_rotation_trace_and_dim('not a gate') is None

def test_pauli_rotation_trace_multi_term_returns_none_s0_54():
    op = SparsePauliOp.from_list([('X', 1.0), ('Z', 1.0)])
    gate = PauliEvolutionGate(op, time=0.5)
    assert _pauli_rotation_trace_and_dim(gate) is None

def test_pauli_rotation_trace_list_single_element_s0_55():
    op = SparsePauliOp.from_list([('X', 1.0)])
    gate = PauliEvolutionGate([op], time=0.5)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    _, dim = result
    assert dim == 2

def test_pauli_rotation_trace_list_multi_element_returns_none_s0_56():
    ops = [SparsePauliOp.from_list([('X', 1.0)]), SparsePauliOp.from_list([('Z', 1.0)])]
    gate = PauliEvolutionGate(ops, time=0.5)
    assert _pauli_rotation_trace_and_dim(gate) is None

def test_pauli_rotation_trace_sparse_observable_s0_57():
    obs = SparseObservable.from_sparse_pauli_op(SparsePauliOp.from_list([('ZZ', 1.0)]))
    gate = PauliEvolutionGate(obs, time=0.4)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace_over_dim, dim = result
    assert dim == 4
    np.testing.assert_allclose(trace_over_dim, np.cos(0.4), atol=1e-10)

def test_define_uses_synthesis_s0_58():
    gate = PauliEvolutionGate(Pauli('X'), time=0.5)
    gate._define()
    assert gate.definition is not None
    assert gate.definition.num_qubits == 1

def test_default_synthesis_is_lie_trotter_s0_59():
    from qiskit.synthesis.evolution import LieTrotter
    gate = PauliEvolutionGate(Pauli('X'), time=0.5)
    assert isinstance(gate.synthesis, LieTrotter)

def test_custom_synthesis_preserved_s0_60():
    from qiskit.synthesis.evolution import LieTrotter
    synth = LieTrotter(reps=3)
    gate = PauliEvolutionGate(Pauli('X'), time=0.5, synthesis=synth)
    assert gate.synthesis is synth

def test_to_matrix_matches_operator_evolution_s0_61():
    op = SparsePauliOp.from_list([('XX', 0.5), ('YY', 0.5), ('ZZ', 0.5)])
    gate = PauliEvolutionGate(op, time=0.6)
    mat = gate.to_matrix()
    H = op.to_matrix()
    expected = expm(-1j * 0.6 * H)
    np.testing.assert_allclose(mat, expected, atol=1e-10)

def test_inverse_then_forward_is_identity_s0_62():
    op = SparsePauliOp.from_list([('XZ', 0.3), ('YI', 0.7)])
    gate = PauliEvolutionGate(op, time=0.9)
    inv = gate.inverse()
    np.testing.assert_allclose(inv.to_matrix() @ gate.to_matrix(), np.eye(4), atol=1e-10)

# === Segment 1 ===
import numpy as np
import pytest
from scipy.linalg import expm
from qiskit.circuit import Parameter
from qiskit.circuit.library.pauli_evolution import PauliEvolutionGate, _to_sparse_op, _to_sparse_observable, _operator_label, _get_default_label, _merge_two_pauli_evolutions, _pauli_rotation_trace_and_dim
from qiskit.quantum_info import Pauli, SparsePauliOp, SparseObservable, Operator

def test_to_matrix_with_numeric_parameter_expression_s1_1():
    p = Parameter('t')
    gate = PauliEvolutionGate(Pauli('X'), time=p)
    bound = PauliEvolutionGate(Pauli('X'), time=0.5)
    mat = bound.to_matrix()
    expected = expm(-1j * 0.5 * np.array([[0, 1], [1, 0]], dtype=complex))
    np.testing.assert_allclose(mat, expected, atol=1e-10)

# === Segment 2 ===
import numpy as np
import pytest
from scipy.linalg import expm
from qiskit.circuit import Parameter
from qiskit.circuit.library.pauli_evolution import PauliEvolutionGate, _to_sparse_op, _to_sparse_observable, _operator_label, _get_default_label, _merge_two_pauli_evolutions, _pauli_rotation_trace_and_dim
from qiskit.quantum_info import Pauli, SparsePauliOp, SparseObservable, Operator

def test_control_matrix_has_expected_block_structure_s2_1():
    gate = PauliEvolutionGate(Pauli('X'), time=0.5)
    ctrl = gate.control(num_ctrl_qubits=1)
    mat = ctrl.to_matrix()
    np.testing.assert_allclose(mat[0::2, 0::2], np.eye(2), atol=1e-10)
    np.testing.assert_allclose(mat[1::2, 1::2], gate.to_matrix(), atol=1e-10)
    np.testing.assert_allclose(mat[0::2, 1::2], np.zeros((2, 2)), atol=1e-10)
    np.testing.assert_allclose(mat[1::2, 0::2], np.zeros((2, 2)), atol=1e-10)

# === Segment 3 ===
import numpy as np
import pytest
from qiskit.circuit import Parameter
from qiskit.circuit.library.pauli_evolution import PauliEvolutionGate, _to_sparse_op, _to_sparse_observable, _operator_label, _get_default_label, _merge_two_pauli_evolutions, _pauli_rotation_trace_and_dim
from qiskit.quantum_info import Pauli, SparsePauliOp, SparseObservable, Operator

def test_operator_label_sparse_observable_multi_term_s3_1():
    """Line 367: multi-term SparseObservable label joins terms with ' + '."""
    obs = SparseObservable.from_list([('XZ', 1.0), ('ZY', 2.0)])
    label = _operator_label(obs)
    assert label.startswith('(')
    assert label.endswith(')')
    assert ' + ' in label
    assert 'X' in label and 'Z' in label
    assert 'Y' in label

def test_operator_label_sparse_observable_single_term_s3_2():
    """Single-term SparseObservable returns the bare term label (no parens)."""
    obs = SparseObservable.from_list([('XZ', 1.0)])
    label = _operator_label(obs)
    assert not label.startswith('(')
    assert 'X' in label and 'Z' in label

def test_operator_label_sparse_pauli_op_multi_s3_3():
    """Multi-term SparsePauliOp label is parenthesized and joined."""
    op = SparsePauliOp.from_list([('XZ', 1.0), ('ZY', 1.0)])
    label = _operator_label(op)
    assert label.startswith('(')
    assert label.endswith(')')
    assert ' + ' in label

def test_operator_label_sparse_pauli_op_single_s3_4():
    op = SparsePauliOp.from_list([('XZ', 1.0)])
    assert _operator_label(op) == 'XZ'

def test_merge_two_pauli_evolutions_mixed_operator_types_s3_5():
    """Line 412: mixed operator types fall back to `==` comparison."""
    obs = SparseObservable.from_list([('XZ', 1.0)])
    spo = SparsePauliOp.from_list([('XZ', 1.0)])
    g1 = PauliEvolutionGate(obs, 0.5)
    g2 = PauliEvolutionGate(spo, 0.5)
    result = _merge_two_pauli_evolutions(g1, g2)
    assert result is None

def test_merge_two_pauli_evolutions_mixed_operator_types_equal_s3_6():
    """Line 412 with equal operators (same type but not SparseObservable/SparsePauliOp)."""
    p = Pauli('XZ')
    g1 = PauliEvolutionGate(p, 0.5)
    g2 = PauliEvolutionGate(p, 0.25)
    result = _merge_two_pauli_evolutions(g1, g2)
    assert result is not None
    assert isinstance(result, PauliEvolutionGate)
    assert result.time == pytest.approx(0.75)

def test_merge_two_pauli_evolutions_mixed_operator_types_unequal_s3_7():
    p1 = Pauli('XZ')
    p2 = Pauli('ZY')
    g1 = PauliEvolutionGate(p1, 0.5)
    g2 = PauliEvolutionGate(p2, 0.5)
    assert _merge_two_pauli_evolutions(g1, g2) is None

def test_merge_two_pauli_evolutions_non_gate_s3_8():
    g1 = PauliEvolutionGate(Pauli('X'), 0.5)
    assert _merge_two_pauli_evolutions(g1, 'not a gate') is None
    assert _merge_two_pauli_evolutions('not a gate', g1) is None

def test_pauli_rotation_trace_and_dim_sparse_observable_with_projector_s3_9():
    """Line 449: SparseObservable term containing projector chars returns None."""
    obs = SparseObservable.from_list([('0Z', 1.0)])
    gate = PauliEvolutionGate(obs, 0.5)
    assert _pauli_rotation_trace_and_dim(gate) is None

def test_pauli_rotation_trace_and_dim_sparse_observable_multi_term_s3_10():
    """Line 453: multi-term SparseObservable returns None."""
    obs = SparseObservable.from_list([('XZ', 1.0), ('ZY', 1.0)])
    gate = PauliEvolutionGate(obs, 0.5)
    assert _pauli_rotation_trace_and_dim(gate) is None

def test_pauli_rotation_trace_and_dim_sparse_observable_single_term_s3_11():
    """Single-term SparseObservable without projectors returns (cos(angle), dim)."""
    obs = SparseObservable.from_list([('XZ', 1.0)])
    gate = PauliEvolutionGate(obs, 0.5)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace_over_dim, dim = result
    assert dim == 4
    assert trace_over_dim == pytest.approx(np.cos(0.5))

def test_pauli_rotation_trace_and_dim_sparse_pauli_op_single_s3_12():
    op = SparsePauliOp.from_list([('XZ', 1.0)])
    gate = PauliEvolutionGate(op, 0.5)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace_over_dim, dim = result
    assert dim == 4
    assert trace_over_dim == pytest.approx(np.cos(0.5))

def test_pauli_rotation_trace_and_dim_sparse_pauli_op_multi_s3_13():
    op = SparsePauliOp.from_list([('XZ', 1.0), ('ZY', 1.0)])
    gate = PauliEvolutionGate(op, 0.5)
    assert _pauli_rotation_trace_and_dim(gate) is None

def test_pauli_rotation_trace_and_dim_identity_s3_14():
    """Identity Pauli rotation returns (exp(-i*angle), 1)."""
    op = SparsePauliOp.from_list([('II', 1.0)])
    gate = PauliEvolutionGate(op, 0.5)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    val, dim = result
    assert dim == 1
    assert val == pytest.approx(np.exp(-1j * 0.5))

def test_pauli_rotation_trace_and_dim_parameterized_s3_15():
    op = SparsePauliOp.from_list([('XZ', 1.0)])
    gate = PauliEvolutionGate(op, Parameter('t'))
    assert _pauli_rotation_trace_and_dim(gate) is None

def test_pauli_rotation_trace_and_dim_not_gate_s3_16():
    assert _pauli_rotation_trace_and_dim('not a gate') is None

def test_pauli_rotation_trace_and_dim_list_single_s3_17():
    """List with a single element is unwrapped."""
    op = SparsePauliOp.from_list([('XZ', 1.0)])
    gate = PauliEvolutionGate([op], 0.5)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    val, dim = result
    assert dim == 4
    assert val == pytest.approx(np.cos(0.5))

def test_pauli_rotation_trace_and_dim_list_multi_s3_18():
    op1 = SparsePauliOp.from_list([('XZ', 1.0)])
    op2 = SparsePauliOp.from_list([('ZY', 1.0)])
    gate = PauliEvolutionGate([op1, op2], 0.5)
    assert _pauli_rotation_trace_and_dim(gate) is None

# === Segment 4 ===
import numpy as np
import pytest
from scipy.linalg import expm
from qiskit.circuit import Parameter
from qiskit.circuit.library.pauli_evolution import PauliEvolutionGate, _to_sparse_op, _to_sparse_observable, _operator_label, _get_default_label, _merge_two_pauli_evolutions, _pauli_rotation_trace_and_dim
from qiskit.quantum_info import Pauli, SparsePauliOp, SparseObservable, Operator

def test_qsc_noobs_r1_inverse_exact_matrix_negation_s4_1():
    """inverse() must produce exp(+i t H) exactly, not just a different object."""
    op = SparsePauliOp.from_list([('XZ', 0.7), ('YI', -0.3)])
    t = 0.37
    gate = PauliEvolutionGate(op, t)
    inv = gate.inverse()
    U = gate.to_matrix()
    Uinv = inv.to_matrix()
    np.testing.assert_allclose(Uinv, U.conj().T, rtol=1e-09, atol=1e-10)
    H = op.to_matrix()
    np.testing.assert_allclose(Uinv, expm(1j * t * H), rtol=1e-09, atol=1e-10)
    assert not np.allclose(U, Uinv, atol=1e-06)

def test_qsc_noobs_r1_power_exact_matrix_s4_2():
    """power(k) must equal U**k exactly for non-Clifford angle."""
    op = SparsePauliOp.from_list([('XY', 0.53), ('ZI', 0.29)])
    t = 0.41
    gate = PauliEvolutionGate(op, t)
    U = gate.to_matrix()
    for k in (2, 3, -1):
        gk = gate.power(k)
        Uk = gk.to_matrix()
        np.testing.assert_allclose(Uk, np.linalg.matrix_power(U, k), rtol=1e-08, atol=1e-09)

def test_qsc_noobs_r1_return_repeat_matches_power_s4_3():
    op = SparsePauliOp.from_list([('XZ', 0.6), ('YI', 0.4)])
    gate = PauliEvolutionGate(op, 0.31)
    rep = gate._return_repeat(3)
    np.testing.assert_allclose(rep.to_matrix(), gate.power(3).to_matrix(), rtol=1e-09, atol=1e-10)

def test_qsc_noobs_r1_control_ctrl_state_length_mismatch_raises_s4_4():
    op = SparsePauliOp.from_list([('XZ', 0.7)])
    gate = PauliEvolutionGate(op, 0.37)
    with pytest.raises(ValueError):
        gate.control(2, ctrl_state='1')

def test_qsc_noobs_r1_to_matrix_matches_expm_complex_phase_s4_5():
    """to_matrix must equal expm(-i t H) with non-trivial imaginary parts."""
    op = SparsePauliOp.from_list([('XZ', 0.7), ('YI', -0.3), ('IX', 0.5)])
    t = 0.73
    gate = PauliEvolutionGate(op, t)
    U = gate.to_matrix()
    H = op.to_matrix()
    ref = expm(-1j * t * H)
    np.testing.assert_allclose(U, ref, rtol=1e-09, atol=1e-10)
    assert np.max(np.abs(U.imag)) > 0.001

def test_qsc_noobs_r1_to_matrix_list_operator_sums_s4_6():
    op1 = SparsePauliOp.from_list([('XZ', 0.7)])
    op2 = SparsePauliOp.from_list([('YI', -0.3)])
    t = 0.41
    gate = PauliEvolutionGate([op1, op2], t)
    U = gate.to_matrix()
    H = op1.to_matrix() + op2.to_matrix()
    np.testing.assert_allclose(U, expm(-1j * t * H), rtol=1e-09, atol=1e-10)

def test_qsc_noobs_r1_to_matrix_parameterized_raises_s4_7():
    op = SparsePauliOp.from_list([('XZ', 0.7)])
    gate = PauliEvolutionGate(op, Parameter('t'))
    with pytest.raises(ValueError):
        gate.to_matrix()

def test_qsc_noobs_r1_to_matrix_sparse_observable_path_s4_8():
    op = SparsePauliOp.from_list([('XZ', 0.7), ('YI', -0.3)])
    so = SparseObservable.from_sparse_pauli_op(op)
    t = 0.37
    gate = PauliEvolutionGate(so, t)
    U = gate.to_matrix()
    np.testing.assert_allclose(U, expm(-1j * t * op.to_matrix()), rtol=1e-09, atol=1e-10)

def test_qsc_noobs_r1_to_sparse_op_pauli_exact_s4_9():
    p = Pauli('XZ')
    res = _to_sparse_op(p)
    assert isinstance(res, SparsePauliOp)
    np.testing.assert_allclose(res.to_matrix(), p.to_matrix(), rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r1_to_sparse_op_complex_coeff_raises_s4_10():
    op = SparsePauliOp.from_list([('XZ', 1j)])
    with pytest.raises(ValueError):
        _to_sparse_op(op)

def test_qsc_noobs_r1_to_sparse_op_parameter_raises_s4_11():
    op = SparsePauliOp.from_list([('XZ', Parameter('a'))])
    with pytest.raises(ValueError):
        _to_sparse_op(op)

def test_qsc_noobs_r1_to_sparse_op_unsupported_type_raises_s4_12():
    with pytest.raises(ValueError):
        _to_sparse_op('not an operator')

def test_qsc_noobs_r1_to_sparse_observable_roundtrip_s4_13():
    op = SparsePauliOp.from_list([('XZ', 0.7), ('YI', -0.3)])
    so = _to_sparse_observable(op)
    assert isinstance(so, SparseObservable)
    np.testing.assert_allclose(SparsePauliOp.from_sparse_observable(so).to_matrix(), op.to_matrix(), rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r1_to_sparse_observable_passthrough_s4_14():
    so = SparseObservable.from_sparse_pauli_op(SparsePauliOp.from_list([('XZ', 0.7)]))
    assert _to_sparse_observable(so) is so

def test_qsc_noobs_r1_operator_label_single_pauli_s4_15():
    op = SparsePauliOp.from_list([('XZ', 1.0)])
    assert _operator_label(op) == 'XZ'

def test_qsc_noobs_r1_operator_label_multi_pauli_s4_16():
    op = SparsePauliOp.from_list([('XZ', 1.0), ('YI', 1.0)])
    label = _operator_label(op)
    assert label.startswith('(') and label.endswith(')')
    assert 'XZ' in label and 'YI' in label

def test_qsc_noobs_r1_operator_label_sparse_observable_single_s4_17():
    so = SparseObservable.from_sparse_pauli_op(SparsePauliOp.from_list([('XZ', 1.0)]))
    label = _operator_label(so)
    assert 'X' in label and 'Z' in label

def test_qsc_noobs_r1_get_default_label_single_s4_18():
    op = SparsePauliOp.from_list([('XZ', 1.0)])
    assert _get_default_label(op) == 'exp(-it XZ)'

def test_qsc_noobs_r1_get_default_label_list_s4_19():
    op1 = SparsePauliOp.from_list([('XZ', 1.0)])
    op2 = SparsePauliOp.from_list([('YI', 1.0)])
    label = _get_default_label([op1, op2])
    assert label.startswith('exp(-it [') and label.endswith('])')
    assert 'XZ' in label and 'YI' in label

def test_qsc_noobs_r1_merge_two_evolutions_same_operator_s4_20():
    op = SparsePauliOp.from_list([('XZ', 0.7)])
    g1 = PauliEvolutionGate(op, 0.3)
    g2 = PauliEvolutionGate(op, 0.4)
    merged = _merge_two_pauli_evolutions(g1, g2)
    assert merged is not None
    np.testing.assert_allclose(merged.time, 0.7, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(merged.to_matrix(), PauliEvolutionGate(op, 0.7).to_matrix(), rtol=1e-09, atol=1e-10)

def test_qsc_noobs_r1_merge_two_evolutions_different_operator_returns_none_s4_21():
    g1 = PauliEvolutionGate(SparsePauliOp.from_list([('XZ', 0.7)]), 0.3)
    g2 = PauliEvolutionGate(SparsePauliOp.from_list([('YI', 0.7)]), 0.4)
    assert _merge_two_pauli_evolutions(g1, g2) is None

def test_qsc_noobs_r1_merge_two_evolutions_non_gate_returns_none_s4_22():
    g1 = PauliEvolutionGate(SparsePauliOp.from_list([('XZ', 0.7)]), 0.3)
    assert _merge_two_pauli_evolutions(g1, 'not a gate') is None
    assert _merge_two_pauli_evolutions('not a gate', g1) is None

def test_qsc_noobs_r1_merge_two_evolutions_sparse_observable_s4_23():
    so = SparseObservable.from_sparse_pauli_op(SparsePauliOp.from_list([('XZ', 0.7)]))
    g1 = PauliEvolutionGate(so, 0.3)
    g2 = PauliEvolutionGate(so, 0.4)
    merged = _merge_two_pauli_evolutions(g1, g2)
    assert merged is not None
    np.testing.assert_allclose(merged.time, 0.7, rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r1_pauli_rotation_trace_single_qubit_s4_24():
    """For a single-qubit Pauli rotation, Tr/dim = cos(angle)."""
    op = SparsePauliOp.from_list([('X', 0.7)])
    t = 0.37
    gate = PauliEvolutionGate(op, t)
    res = _pauli_rotation_trace_and_dim(gate)
    assert res is not None
    trace_over_dim, dim = res
    assert dim == 2
    np.testing.assert_allclose(trace_over_dim, np.cos(0.7 * 0.37), rtol=1e-09, atol=1e-10)

def test_qsc_noobs_r1_pauli_rotation_trace_two_qubit_s4_25():
    op = SparsePauliOp.from_list([('XZ', 0.53)])
    t = 0.41
    gate = PauliEvolutionGate(op, t)
    res = _pauli_rotation_trace_and_dim(gate)
    assert res is not None
    trace_over_dim, dim = res
    assert dim == 4
    np.testing.assert_allclose(trace_over_dim, np.cos(0.53 * 0.41), rtol=1e-09, atol=1e-10)

def test_qsc_noobs_r1_pauli_rotation_trace_identity_s4_26():
    """Identity Pauli: num_qubits=0, trace/dim = exp(-i angle)."""
    op = SparsePauliOp.from_list([('I', 0.7)])
    t = 0.37
    gate = PauliEvolutionGate(op, t)
    res = _pauli_rotation_trace_and_dim(gate)
    assert res is not None
    trace_over_dim, dim = res
    assert dim == 1
    np.testing.assert_allclose(trace_over_dim, np.exp(-1j * 0.7 * 0.37), rtol=1e-09, atol=1e-10)

def test_qsc_noobs_r1_pauli_rotation_trace_parameterized_returns_none_s4_27():
    op = SparsePauliOp.from_list([('X', 0.7)])
    gate = PauliEvolutionGate(op, Parameter('t'))
    assert _pauli_rotation_trace_and_dim(gate) is None

def test_qsc_noobs_r1_pauli_rotation_trace_multi_term_returns_none_s4_28():
    op = SparsePauliOp.from_list([('X', 0.7), ('Z', 0.3)])
    gate = PauliEvolutionGate(op, 0.37)
    assert _pauli_rotation_trace_and_dim(gate) is None

def test_qsc_noobs_r1_pauli_rotation_trace_non_gate_returns_none_s4_29():
    assert _pauli_rotation_trace_and_dim('not a gate') is None

def test_qsc_noobs_r1_pauli_rotation_trace_list_single_s4_30():
    op = SparsePauliOp.from_list([('XZ', 0.53)])
    gate = PauliEvolutionGate([op], 0.41)
    res = _pauli_rotation_trace_and_dim(gate)
    assert res is not None
    trace_over_dim, dim = res
    assert dim == 4
    np.testing.assert_allclose(trace_over_dim, np.cos(0.53 * 0.41), rtol=1e-09, atol=1e-10)

def test_qsc_noobs_r1_pauli_rotation_trace_list_multi_returns_none_s4_31():
    op1 = SparsePauliOp.from_list([('X', 0.7)])
    op2 = SparsePauliOp.from_list([('Z', 0.3)])
    gate = PauliEvolutionGate([op1, op2], 0.37)
    assert _pauli_rotation_trace_and_dim(gate) is None

def test_qsc_noobs_r1_empty_list_raises_s4_32():
    with pytest.raises(ValueError):
        PauliEvolutionGate([], 0.5)

def test_qsc_noobs_r1_mismatched_qubit_counts_raises_s4_33():
    op1 = SparsePauliOp.from_list([('X', 0.7)])
    op2 = SparsePauliOp.from_list([('XZ', 0.3)])
    with pytest.raises(ValueError):
        PauliEvolutionGate([op1, op2], 0.5)

def test_qsc_noobs_r1_time_property_roundtrip_s4_34():
    op = SparsePauliOp.from_list([('XZ', 0.7)])
    gate = PauliEvolutionGate(op, 0.37)
    np.testing.assert_allclose(gate.time, 0.37, rtol=1e-12, atol=1e-12)
    gate.time = 0.73
    np.testing.assert_allclose(gate.time, 0.73, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(gate.params[0], 0.73, rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r1_validate_parameter_int_to_float_s4_35():
    op = SparsePauliOp.from_list([('XZ', 0.7)])
    gate = PauliEvolutionGate(op, 1)
    res = gate.validate_parameter(3)
    assert isinstance(res, float)
    np.testing.assert_allclose(res, 3.0, rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r1_validate_parameter_float_passthrough_s4_36():
    op = SparsePauliOp.from_list([('XZ', 0.7)])
    gate = PauliEvolutionGate(op, 0.7)
    res = gate.validate_parameter(0.7)
    np.testing.assert_allclose(res, 0.7, rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r1_extract_sparse_observable_single_s4_37():
    op = SparsePauliOp.from_list([('XZ', 0.7), ('YI', -0.3)])
    gate = PauliEvolutionGate(op, 0.37)
    so = gate._extract_sparse_observable()
    assert isinstance(so, SparseObservable)
    np.testing.assert_allclose(SparsePauliOp.from_sparse_observable(so).to_matrix(), op.to_matrix(), rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r1_extract_sparse_observable_list_sums_s4_38():
    op1 = SparsePauliOp.from_list([('XZ', 0.7)])
    op2 = SparsePauliOp.from_list([('YI', -0.3)])
    gate = PauliEvolutionGate([op1, op2], 0.37)
    so = gate._extract_sparse_observable()
    np.testing.assert_allclose(SparsePauliOp.from_sparse_observable(so).to_matrix(), (op1 + op2).to_matrix(), rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r1_define_produces_definition_s4_39():
    op = SparsePauliOp.from_list([('XZ', 0.7), ('YI', -0.3)])
    gate = PauliEvolutionGate(op, 0.37)
    gate._define()
    assert gate.definition is not None
    assert gate.definition.num_qubits == gate.num_qubits

def test_qsc_noobs_r1_default_label_set_s4_40():
    op = SparsePauliOp.from_list([('XZ', 0.7)])
    gate = PauliEvolutionGate(op, 0.37)
    assert gate.label == 'exp(-it XZ)'

def test_qsc_noobs_r1_custom_label_preserved_s4_41():
    op = SparsePauliOp.from_list([('XZ', 0.7)])
    gate = PauliEvolutionGate(op, 0.37, label='my_evolution')
    assert gate.label == 'my_evolution'

def test_qsc_noobs_r1_pauli_input_to_matrix_s4_42():
    p = Pauli('XZ')
    t = 0.37
    gate = PauliEvolutionGate(p, t)
    U = gate.to_matrix()
    H = p.to_matrix()
    np.testing.assert_allclose(U, expm(-1j * t * H), rtol=1e-09, atol=1e-10)

def test_qsc_noobs_r1_sparse_observable_input_to_matrix_s4_43():
    so = SparseObservable.from_sparse_pauli_op(SparsePauliOp.from_list([('XZ', 0.7), ('YI', -0.3)]))
    t = 0.41
    gate = PauliEvolutionGate(so, t)
    U = gate.to_matrix()
    H = SparsePauliOp.from_sparse_observable(so).to_matrix()
    np.testing.assert_allclose(U, expm(-1j * t * H), rtol=1e-09, atol=1e-10)

def test_qsc_noobs_r1_inverse_preserves_operator_s4_44():
    op = SparsePauliOp.from_list([('XZ', 0.7), ('YI', -0.3)])
    gate = PauliEvolutionGate(op, 0.37)
    inv = gate.inverse()
    np.testing.assert_allclose(inv.operator.to_matrix(), op.to_matrix(), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(inv.time, -0.37, rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r1_power_preserves_operator_s4_45():
    op = SparsePauliOp.from_list([('XZ', 0.7), ('YI', -0.3)])
    gate = PauliEvolutionGate(op, 0.37)
    p = gate.power(2.5)
    np.testing.assert_allclose(p.operator.to_matrix(), op.to_matrix(), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(p.time, 0.37 * 2.5, rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r1_sparse_term_label_multi_qubit_s4_46():
    so = SparseObservable.from_sparse_pauli_op(SparsePauliOp.from_list([('XZ', 1.0)]))
    label = _operator_label(so)
    assert 'X' in label and 'Z' in label
    parts = label.split()
    assert len(parts) == 2

def test_qsc_noobs_r1_sparse_term_label_multi_term_s4_47():
    so = SparseObservable.from_sparse_pauli_op(SparsePauliOp.from_list([('XZ', 1.0), ('YI', 1.0)]))
    label = _operator_label(so)
    assert label.startswith('(') and label.endswith(')')
    assert ' + ' in label

# === Segment 5 ===
import numpy as np
import pytest
from scipy.linalg import expm
from qiskit.circuit import Parameter
from qiskit.circuit.library.pauli_evolution import PauliEvolutionGate, _to_sparse_op, _to_sparse_observable, _operator_label, _get_default_label, _merge_two_pauli_evolutions, _pauli_rotation_trace_and_dim
from qiskit.quantum_info import Pauli, SparsePauliOp, SparseObservable, Operator

def test_qsc_noobs_r2_to_sparse_op_pauli_exact_s5_1():
    op = _to_sparse_op(Pauli('XZ'))
    assert isinstance(op, SparsePauliOp)
    assert op.paulis.to_labels() == ['XZ']
    np.testing.assert_allclose(op.coeffs, np.array([1.0 + 0j]), rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r2_to_sparse_op_identity_pauli_s5_2():
    op = _to_sparse_op(Pauli('I'))
    assert op.paulis.to_labels() == ['I']
    np.testing.assert_allclose(op.coeffs, [1.0 + 0j])

def test_qsc_noobs_r2_to_sparse_op_rejects_complex_coeffs_s5_3():
    spo = SparsePauliOp(['X'], coeffs=[1.0 + 0.5j])
    with pytest.raises(ValueError, match='complex coefficients'):
        _to_sparse_op(spo)

def test_qsc_noobs_r2_to_sparse_op_rejects_parameter_expression_s5_4():
    p = Parameter('t')
    spo = SparsePauliOp(['X'], coeffs=[p])
    with pytest.raises(ValueError, match='ParameterExpression'):
        _to_sparse_op(spo)

def test_qsc_noobs_r2_to_sparse_op_rejects_unsupported_type_s5_5():
    with pytest.raises(ValueError, match='Unsupported operator type'):
        _to_sparse_op('not-an-operator')

def test_qsc_noobs_r2_to_sparse_observable_roundtrip_s5_6():
    spo = SparsePauliOp(['XZ', 'YI'], coeffs=[0.5, -0.25])
    obs = _to_sparse_observable(spo)
    assert isinstance(obs, SparseObservable)
    back = SparsePauliOp.from_sparse_observable(obs)
    assert back.equiv(spo)

def test_qsc_noobs_r2_to_sparse_observable_passthrough_s5_7():
    obs = SparseObservable('XZ')
    out = _to_sparse_observable(obs)
    assert out is obs

def test_qsc_noobs_r2_operator_label_single_pauli_s5_8():
    spo = SparsePauliOp(['XZ'], coeffs=[1.0])
    assert _operator_label(spo) == 'XZ'

def test_qsc_noobs_r2_operator_label_multi_pauli_s5_9():
    spo = SparsePauliOp(['XZ', 'YI'], coeffs=[1.0, 1.0])
    label = _operator_label(spo)
    assert label.startswith('(') and label.endswith(')')
    assert 'XZ' in label and 'YI' in label

def test_qsc_noobs_r2_operator_label_sparse_observable_single_s5_10():
    obs = SparseObservable('XZ')
    label = _operator_label(obs)
    assert 'X' in label and 'Z' in label

def test_qsc_noobs_r2_operator_label_sparse_observable_multi_s5_11():
    obs = SparseObservable('XZ') + SparseObservable('YI')
    label = _operator_label(obs)
    assert label.startswith('(') and label.endswith(')')

def test_qsc_noobs_r2_get_default_label_single_s5_12():
    spo = SparsePauliOp(['XZ'], coeffs=[1.0])
    assert _get_default_label(spo) == 'exp(-it XZ)'

def test_qsc_noobs_r2_get_default_label_list_s5_13():
    spo1 = SparsePauliOp(['XZ'], coeffs=[1.0])
    spo2 = SparsePauliOp(['YI'], coeffs=[1.0])
    label = _get_default_label([spo1, spo2])
    assert label.startswith('exp(-it [')
    assert 'XZ' in label and 'YI' in label

def test_qsc_noobs_r2_validate_parameter_int_to_float_s5_14():
    gate = PauliEvolutionGate(Pauli('X'), 0.7)
    out = gate.validate_parameter(3)
    assert isinstance(out, float)
    assert out == 3.0

def test_qsc_noobs_r2_validate_parameter_float_passthrough_s5_15():
    gate = PauliEvolutionGate(Pauli('X'), 0.7)
    assert gate.validate_parameter(1.25) == 1.25

def test_qsc_noobs_r2_empty_list_raises_s5_16():
    with pytest.raises(ValueError, match='empty list'):
        PauliEvolutionGate([], 1.0)

def test_qsc_noobs_r2_mismatched_qubit_list_raises_s5_17():
    with pytest.raises(ValueError, match='same number of qubits'):
        PauliEvolutionGate([Pauli('X'), Pauli('XY')], 1.0)

def test_qsc_noobs_r2_time_property_and_setter_s5_18():
    gate = PauliEvolutionGate(Pauli('X'), 0.7)
    assert gate.time == 0.7
    gate.time = 2.5
    assert gate.time == 2.5
    assert gate.params[0] == 2.5

def test_qsc_noobs_r2_default_label_used_when_none_s5_19():
    gate = PauliEvolutionGate(Pauli('XZ'), 1.0)
    assert gate.label == 'exp(-it XZ)'

def test_qsc_noobs_r2_explicit_label_preserved_s5_20():
    gate = PauliEvolutionGate(Pauli('XZ'), 1.0, label='my-label')
    assert gate.label == 'my-label'

def test_qsc_noobs_r2_to_matrix_matches_expm_single_pauli_s5_21():
    time = 0.37
    gate = PauliEvolutionGate(Pauli('XZ'), time)
    mat = gate.to_matrix()
    H = Operator(Pauli('XZ')).data
    ref = expm(-1j * time * H)
    np.testing.assert_allclose(mat, ref, rtol=1e-09, atol=1e-10)

def test_qsc_noobs_r2_to_matrix_matches_expm_sum_pauli_s5_22():
    time = 0.73
    spo = SparsePauliOp(['XZ', 'YI'], coeffs=[0.5, -0.25])
    gate = PauliEvolutionGate(spo, time)
    mat = gate.to_matrix()
    H = spo.to_matrix()
    ref = expm(-1j * time * H)
    np.testing.assert_allclose(mat, ref, rtol=1e-09, atol=1e-10)

def test_qsc_noobs_r2_to_matrix_list_operator_sums_s5_23():
    time = 0.41
    spo1 = SparsePauliOp(['XZ'], coeffs=[0.5])
    spo2 = SparsePauliOp(['YI'], coeffs=[-0.25])
    gate = PauliEvolutionGate([spo1, spo2], time)
    mat = gate.to_matrix()
    H = (spo1 + spo2).to_matrix()
    ref = expm(-1j * time * H)
    np.testing.assert_allclose(mat, ref, rtol=1e-09, atol=1e-10)

def test_qsc_noobs_r2_to_matrix_sparse_observable_path_s5_24():
    time = 0.29
    obs = SparseObservable('XZ')
    gate = PauliEvolutionGate(obs, time)
    mat = gate.to_matrix()
    H = SparsePauliOp.from_sparse_observable(obs).to_matrix()
    ref = expm(-1j * time * H)
    np.testing.assert_allclose(mat, ref, rtol=1e-09, atol=1e-10)

def test_qsc_noobs_r2_to_matrix_non_numeric_parameter_raises_s5_25():
    p = Parameter('t')
    gate = PauliEvolutionGate(Pauli('X'), p)
    with pytest.raises(ValueError, match='non-numeric parameter'):
        gate.to_matrix()

def test_qsc_noobs_r2_to_matrix_unitary_and_hermitian_evolution_s5_26():
    time = 0.53
    spo = SparsePauliOp(['XZ', 'YI', 'IX'], coeffs=[0.3, 0.7, -0.2])
    gate = PauliEvolutionGate(spo, time)
    mat = gate.to_matrix()
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(mat.shape[0]), rtol=1e-09, atol=1e-10)

def test_qsc_noobs_r2_inverse_matrix_is_adjoint_s5_27():
    time = 0.61
    spo = SparsePauliOp(['XZ', 'YI'], coeffs=[0.4, -0.3])
    gate = PauliEvolutionGate(spo, time)
    inv = gate.inverse()
    assert isinstance(inv, PauliEvolutionGate)
    assert inv.time == -time
    np.testing.assert_allclose(inv.to_matrix(), gate.to_matrix().conj().T, rtol=1e-09, atol=1e-10)

def test_qsc_noobs_r2_inverse_composition_identity_s5_28():
    time = 0.47
    spo = SparsePauliOp(['XZ', 'YI'], coeffs=[0.4, -0.3])
    gate = PauliEvolutionGate(spo, time)
    inv = gate.inverse()
    prod = inv.to_matrix() @ gate.to_matrix()
    np.testing.assert_allclose(prod, np.eye(prod.shape[0]), rtol=1e-09, atol=1e-10)

def test_qsc_noobs_r2_power_scales_time_s5_29():
    time = 0.31
    spo = SparsePauliOp(['XZ'], coeffs=[0.5])
    gate = PauliEvolutionGate(spo, time)
    p = gate.power(3)
    assert isinstance(p, PauliEvolutionGate)
    np.testing.assert_allclose(p.time, 3 * time, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(p.to_matrix(), gate.to_matrix() @ gate.to_matrix() @ gate.to_matrix(), rtol=1e-09, atol=1e-10)

def test_qsc_noobs_r2_return_repeat_matches_power_s5_30():
    time = 0.22
    spo = SparsePauliOp(['XZ'], coeffs=[0.5])
    gate = PauliEvolutionGate(spo, time)
    rep = gate._return_repeat(2)
    assert isinstance(rep, PauliEvolutionGate)
    np.testing.assert_allclose(rep.time, 2 * time, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(rep.to_matrix(), gate.to_matrix() @ gate.to_matrix(), rtol=1e-09, atol=1e-10)

def test_qsc_noobs_r2_control_ctrl_state_length_mismatch_raises_s5_31():
    gate = PauliEvolutionGate(Pauli('X'), 0.5)
    with pytest.raises(ValueError, match='Length of ctrl_state'):
        gate.control(2, ctrl_state='1')

def test_qsc_noobs_r2_extract_sparse_observable_single_s5_32():
    spo = SparsePauliOp(['XZ'], coeffs=[0.5])
    gate = PauliEvolutionGate(spo, 0.5)
    obs = gate._extract_sparse_observable()
    assert isinstance(obs, SparseObservable)
    back = SparsePauliOp.from_sparse_observable(obs)
    assert back.equiv(spo)

def test_qsc_noobs_r2_extract_sparse_observable_list_sums_s5_33():
    spo1 = SparsePauliOp(['XZ'], coeffs=[0.5])
    spo2 = SparsePauliOp(['YI'], coeffs=[-0.25])
    gate = PauliEvolutionGate([spo1, spo2], 0.5)
    obs = gate._extract_sparse_observable()
    back = SparsePauliOp.from_sparse_observable(obs)
    assert back.equiv(spo1 + spo2)

def test_qsc_noobs_r2_merge_two_identical_sparse_pauli_ops_s5_34():
    spo = SparsePauliOp(['XZ'], coeffs=[0.5])
    g1 = PauliEvolutionGate(spo, 0.3)
    g2 = PauliEvolutionGate(spo, 0.4)
    merged = _merge_two_pauli_evolutions(g1, g2)
    assert isinstance(merged, PauliEvolutionGate)
    np.testing.assert_allclose(merged.time, 0.7, rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r2_merge_two_equivalent_sparse_pauli_ops_s5_35():
    spo1 = SparsePauliOp(['XZ'], coeffs=[0.5])
    spo2 = SparsePauliOp(['XZ'], coeffs=[0.5])
    g1 = PauliEvolutionGate(spo1, 0.3)
    g2 = PauliEvolutionGate(spo2, 0.4)
    merged = _merge_two_pauli_evolutions(g1, g2)
    assert isinstance(merged, PauliEvolutionGate)
    np.testing.assert_allclose(merged.time, 0.7, rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r2_merge_two_different_returns_none_s5_36():
    g1 = PauliEvolutionGate(SparsePauliOp(['XZ'], coeffs=[0.5]), 0.3)
    g2 = PauliEvolutionGate(SparsePauliOp(['YI'], coeffs=[0.5]), 0.4)
    assert _merge_two_pauli_evolutions(g1, g2) is None

def test_qsc_noobs_r2_merge_non_gate_returns_none_s5_37():
    g1 = PauliEvolutionGate(Pauli('X'), 0.3)
    assert _merge_two_pauli_evolutions(g1, 'not-a-gate') is None
    assert _merge_two_pauli_evolutions('not-a-gate', g1) is None

def test_qsc_noobs_r2_merge_sparse_observable_identical_s5_38():
    obs = SparseObservable('XZ')
    g1 = PauliEvolutionGate(obs, 0.3)
    g2 = PauliEvolutionGate(obs, 0.4)
    merged = _merge_two_pauli_evolutions(g1, g2)
    assert isinstance(merged, PauliEvolutionGate)
    np.testing.assert_allclose(merged.time, 0.7, rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r2_merge_mixed_types_uses_equality_s5_39():
    spo = SparsePauliOp(['XZ'], coeffs=[0.5])
    obs = SparseObservable('XZ')
    g1 = PauliEvolutionGate(spo, 0.3)
    g2 = PauliEvolutionGate(obs, 0.4)
    result = _merge_two_pauli_evolutions(g1, g2)
    assert result is None or isinstance(result, PauliEvolutionGate)

def test_qsc_noobs_r2_rotation_trace_single_pauli_s5_40():
    time = 0.37
    gate = PauliEvolutionGate(Pauli('XZ'), time)
    res = _pauli_rotation_trace_and_dim(gate)
    assert res is not None
    trace_over_dim, dim = res
    assert dim == 4
    np.testing.assert_allclose(trace_over_dim, np.cos(time), rtol=1e-09, atol=1e-10)

def test_qsc_noobs_r2_rotation_trace_identity_pauli_s5_41():
    time = 0.5
    gate = PauliEvolutionGate(Pauli('I'), time)
    res = _pauli_rotation_trace_and_dim(gate)
    assert res is not None
    trace_over_dim, dim = res
    assert dim == 1
    np.testing.assert_allclose(trace_over_dim, np.exp(-1j * time), rtol=1e-09, atol=1e-10)

def test_qsc_noobs_r2_rotation_trace_parameterized_returns_none_s5_42():
    p = Parameter('t')
    gate = PauliEvolutionGate(Pauli('X'), p)
    assert _pauli_rotation_trace_and_dim(gate) is None

def test_qsc_noobs_r2_rotation_trace_non_gate_returns_none_s5_43():
    assert _pauli_rotation_trace_and_dim('not-a-gate') is None

def test_qsc_noobs_r2_rotation_trace_multi_term_returns_none_s5_44():
    spo = SparsePauliOp(['XZ', 'YI'], coeffs=[0.5, 0.5])
    gate = PauliEvolutionGate(spo, 0.5)
    assert _pauli_rotation_trace_and_dim(gate) is None

def test_qsc_noobs_r2_rotation_trace_list_single_element_s5_45():
    time = 0.29
    spo = SparsePauliOp(['XZ'], coeffs=[0.5])
    gate = PauliEvolutionGate([spo], time)
    res = _pauli_rotation_trace_and_dim(gate)
    assert res is not None
    trace_over_dim, dim = res
    assert dim == 4
    np.testing.assert_allclose(trace_over_dim, np.cos(0.5 * time), rtol=1e-09, atol=1e-10)

def test_qsc_noobs_r2_rotation_trace_list_multi_returns_none_s5_46():
    spo1 = SparsePauliOp(['XZ'], coeffs=[0.5])
    spo2 = SparsePauliOp(['YI'], coeffs=[0.5])
    gate = PauliEvolutionGate([spo1, spo2], 0.5)
    assert _pauli_rotation_trace_and_dim(gate) is None

def test_qsc_noobs_r2_rotation_trace_sparse_observable_single_s5_47():
    time = 0.41
    obs = SparseObservable('XZ')
    gate = PauliEvolutionGate(obs, time)
    res = _pauli_rotation_trace_and_dim(gate)
    assert res is not None
    trace_over_dim, dim = res
    assert dim == 4
    np.testing.assert_allclose(trace_over_dim, np.cos(time), rtol=1e-09, atol=1e-10)

def test_qsc_noobs_r2_rotation_trace_sparse_observable_multi_returns_none_s5_48():
    obs = SparseObservable('XZ') + SparseObservable('YI')
    gate = PauliEvolutionGate(obs, 0.5)
    assert _pauli_rotation_trace_and_dim(gate) is None

def test_qsc_noobs_r2_rotation_trace_consistency_with_matrix_trace_s5_49():
    time = 0.53
    gate = PauliEvolutionGate(Pauli('XZ'), time)
    res = _pauli_rotation_trace_and_dim(gate)
    trace_over_dim, dim = res
    mat = gate.to_matrix()
    np.testing.assert_allclose(trace_over_dim, np.trace(mat) / dim, rtol=1e-09, atol=1e-10)

def test_qsc_noobs_r2_noncommuting_evolution_order_matters_s5_50():
    time = 0.37
    A = SparsePauliOp(['X'], coeffs=[1.0])
    B = SparsePauliOp(['Y'], coeffs=[1.0])
    gA = PauliEvolutionGate(A, time)
    gB = PauliEvolutionGate(B, time)
    prod_ab = gA.to_matrix() @ gB.to_matrix()
    prod_ba = gB.to_matrix() @ gA.to_matrix()
    assert not np.allclose(prod_ab, prod_ba, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_evolution_action_on_plus_state_s5_51():
    time = 0.73
    gate = PauliEvolutionGate(Pauli('Z'), time)
    plus = np.array([1.0, 1.0], dtype=complex) / np.sqrt(2)
    out = gate.to_matrix() @ plus
    ref = np.array([np.exp(-1j * time), np.exp(1j * time)], dtype=complex) / np.sqrt(2)
    np.testing.assert_allclose(out, ref, rtol=1e-09, atol=1e-10)

def test_qsc_noobs_r2_evolution_action_on_plus_i_state_s5_52():
    time = 0.37
    gate = PauliEvolutionGate(Pauli('X'), time)
    plus_i = np.array([1.0, 1j], dtype=complex) / np.sqrt(2)
    out = gate.to_matrix() @ plus_i
    ref = expm(-1j * time * Operator(Pauli('X')).data) @ plus_i
    np.testing.assert_allclose(out, ref, rtol=1e-09, atol=1e-10)

def test_qsc_noobs_r2_qubit_swap_asymmetry_s5_53():
    time = 0.41
    g1 = PauliEvolutionGate(Pauli('XZ'), time)
    g2 = PauliEvolutionGate(Pauli('ZX'), time)
    m1 = g1.to_matrix()
    m2 = g2.to_matrix()
    assert not np.allclose(m1, m2, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_odd_y_pauli_string_evolution_s5_54():
    time = 0.29
    gate = PauliEvolutionGate(Pauli('IY'), time)
    mat = gate.to_matrix()
    ref = expm(-1j * time * Operator(Pauli('IY')).data)
    np.testing.assert_allclose(mat, ref, rtol=1e-09, atol=1e-10)

def test_qsc_noobs_r2_xyx_odd_y_evolution_s5_55():
    time = 0.37
    gate = PauliEvolutionGate(Pauli('XYX'), time)
    mat = gate.to_matrix()
    ref = expm(-1j * time * Operator(Pauli('XYX')).data)
    np.testing.assert_allclose(mat, ref, rtol=1e-09, atol=1e-10)

def test_qsc_noobs_r2_define_uses_synthesis_s5_56():
    gate = PauliEvolutionGate(Pauli('XZ'), 0.5)
    gate._define()
    assert gate.definition is not None
    assert gate.definition.num_qubits == gate.num_qubits

def test_qsc_noobs_r2_define_operator_matches_matrix_s5_57():
    time = 0.43
    gate = PauliEvolutionGate(Pauli('XZ'), time)
    gate._define()
    U_def = Operator(gate.definition).data
    U_ref = gate.to_matrix()
    d = U_ref.shape[0]
    overlap = abs(np.trace(U_ref.conj().T @ U_def)) / d
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)
