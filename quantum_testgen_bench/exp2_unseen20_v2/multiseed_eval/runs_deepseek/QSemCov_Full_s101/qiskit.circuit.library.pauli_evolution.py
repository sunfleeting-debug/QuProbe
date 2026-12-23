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

def _dense_evolution(operator, time):
    """First-principles reference: exp(-i t H) via dense scipy expm."""
    if isinstance(operator, SparseObservable):
        operator = SparsePauliOp.from_sparse_observable(operator)
    if isinstance(operator, list):
        op = sum(operator[1:], start=operator[0])
        if isinstance(op, SparseObservable):
            op = SparsePauliOp.from_sparse_observable(op)
        operator = op
    return expm(-1j * time * operator.to_matrix())

def _random_complex_unitary(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def test_qsc_r1_to_matrix_exact_complex_single_pauli_s4_1():
    """to_matrix must equal exp(-i t H) with exact complex entries (nonzero imag)."""
    op = SparsePauliOp(['XZ'], coeffs=[1.0])
    t = 0.73
    gate = PauliEvolutionGate(op, time=t)
    mat = gate.to_matrix()
    ref = _dense_evolution(op, t)
    np.testing.assert_allclose(mat, ref, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(mat.imag)) > 0.001
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(4), rtol=1e-06, atol=1e-07)

def test_qsc_r1_to_matrix_multi_term_noncommuting_s4_2():
    """Multi-term non-commuting Hamiltonian: exact complex matrix."""
    op = SparsePauliOp(['XZ', 'YI', 'ZZ'], coeffs=[0.5, 1.3, -0.7])
    t = 0.37
    gate = PauliEvolutionGate(op, time=t)
    mat = gate.to_matrix()
    ref = _dense_evolution(op, t)
    np.testing.assert_allclose(mat, ref, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(mat.imag)) > 0.001

def test_qsc_r1_to_matrix_list_of_operators_s4_3():
    """List of operators is summed before exponentiation."""
    ops = [SparsePauliOp(['XI'], coeffs=[0.4]), SparsePauliOp(['IZ'], coeffs=[0.9])]
    t = 0.61
    gate = PauliEvolutionGate(ops, time=t)
    mat = gate.to_matrix()
    ref = _dense_evolution(ops, t)
    np.testing.assert_allclose(mat, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_to_matrix_sparse_observable_s4_4():
    """SparseObservable operator path in to_matrix."""
    obs = SparseObservable.from_sparse_pauli_op(SparsePauliOp(['XY'], coeffs=[1.2]))
    t = 0.45
    gate = PauliEvolutionGate(obs, time=t)
    mat = gate.to_matrix()
    ref = _dense_evolution(obs, t)
    np.testing.assert_allclose(mat, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_inverse_flips_time_and_matrix_s4_5():
    """inverse() must negate time and produce adjoint matrix (not identity)."""
    op = SparsePauliOp(['XZ', 'YI'], coeffs=[0.8, 0.3])
    t = 0.73
    gate = PauliEvolutionGate(op, time=t)
    inv = gate.inverse()
    assert inv.time == -t
    np.testing.assert_allclose(inv.to_matrix(), gate.to_matrix().conj().T, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(inv.inverse().to_matrix(), gate.to_matrix(), rtol=1e-06, atol=1e-07)

def test_qsc_r1_power_scales_time_and_matrix_s4_6():
    """power(exponent) scales time; matrix equals exp(-i (t*e) H)."""
    op = SparsePauliOp(['ZZ'], coeffs=[1.0])
    t = 0.37
    gate = PauliEvolutionGate(op, time=t)
    p = gate.power(3)
    assert p.time == pytest.approx(3 * t)
    np.testing.assert_allclose(p.to_matrix(), _dense_evolution(op, 3 * t), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(gate.power(2).to_matrix(), gate.to_matrix() @ gate.to_matrix(), rtol=1e-06, atol=1e-07)

def test_qsc_r1_return_repeat_matches_power_s4_7():
    """_return_repeat delegates to power with identical semantics."""
    op = SparsePauliOp(['XI'], coeffs=[0.5])
    gate = PauliEvolutionGate(op, time=0.61)
    rep = gate._return_repeat(2)
    assert rep.time == pytest.approx(1.22)
    np.testing.assert_allclose(rep.to_matrix(), gate.power(2).to_matrix(), rtol=1e-06, atol=1e-07)

def test_qsc_r1_control_invalid_ctrl_state_length_s4_8():
    """ctrl_state length mismatch raises ValueError."""
    gate = PauliEvolutionGate(SparsePauliOp(['X'], coeffs=[1.0]), time=0.5)
    with pytest.raises(ValueError):
        gate.control(2, ctrl_state='1')

def test_qsc_r1_to_sparse_op_pauli_and_errors_s4_9():
    """_to_sparse_op casts Pauli; rejects complex coeffs, params, bad types."""
    sp = _to_sparse_op(Pauli('XZ'))
    assert isinstance(sp, SparsePauliOp)
    assert sp.paulis.to_labels() == ['XZ']
    assert sp.coeffs[0] == pytest.approx(1.0)
    with pytest.raises(ValueError):
        _to_sparse_op(SparsePauliOp(['X'], coeffs=[1j]))
    with pytest.raises(ValueError):
        _to_sparse_op(SparsePauliOp(['X'], coeffs=[Parameter('a')]))
    with pytest.raises(ValueError):
        _to_sparse_op('not-an-operator')

def test_qsc_r1_to_sparse_observable_roundtrip_s4_10():
    """_to_sparse_observable converts SparsePauliOp and passes through SparseObservable."""
    spo = SparsePauliOp(['XZ'], coeffs=[1.0])
    obs = _to_sparse_observable(spo)
    assert isinstance(obs, SparseObservable)
    back = SparsePauliOp.from_sparse_observable(obs)
    np.testing.assert_allclose(back.to_matrix(), spo.to_matrix(), rtol=1e-06, atol=1e-07)
    assert _to_sparse_observable(obs) is obs

def test_qsc_r1_get_default_label_list_and_single_s4_11():
    """_get_default_label formats single operator and list of operators."""
    single = SparsePauliOp(['XZ'], coeffs=[1.0])
    assert _get_default_label(single) == 'exp(-it XZ)'
    ops = [SparsePauliOp(['XZ'], coeffs=[1.0]), SparsePauliOp(['YI'], coeffs=[1.0])]
    assert _get_default_label(ops) == 'exp(-it [XZ, YI])'

def test_qsc_r1_init_empty_list_and_mismatched_qubits_s4_12():
    """Empty list and mismatched qubit counts raise ValueError."""
    with pytest.raises(ValueError):
        PauliEvolutionGate([], time=1.0)
    with pytest.raises(ValueError):
        PauliEvolutionGate([SparsePauliOp(['X'], coeffs=[1.0]), SparsePauliOp(['XZ'], coeffs=[1.0])], time=1.0)

def test_qsc_r1_time_setter_and_validate_parameter_s4_13():
    """time setter updates params; validate_parameter casts int to float."""
    gate = PauliEvolutionGate(SparsePauliOp(['X'], coeffs=[1.0]), time=0.5)
    gate.time = 1.25
    assert gate.time == pytest.approx(1.25)
    assert gate.params == [1.25]
    assert isinstance(gate.validate_parameter(3), float)
    assert gate.validate_parameter(3) == 3.0

def test_qsc_r1_merge_two_pauli_evolutions_equal_ops_s4_14():
    """Merging two gates with equivalent operators sums their times."""
    op = SparsePauliOp(['XZ'], coeffs=[1.0])
    g1 = PauliEvolutionGate(op, time=0.3)
    g2 = PauliEvolutionGate(op, time=0.7)
    merged = _merge_two_pauli_evolutions(g1, g2)
    assert merged is not None
    assert merged.time == pytest.approx(1.0)
    np.testing.assert_allclose(merged.to_matrix(), _dense_evolution(op, 1.0), rtol=1e-06, atol=1e-07)

def test_qsc_r1_merge_two_pauli_evolutions_non_equal_and_non_gate_s4_15():
    """Non-equivalent operators or non-gate inputs return None."""
    g1 = PauliEvolutionGate(SparsePauliOp(['X'], coeffs=[1.0]), time=0.3)
    g2 = PauliEvolutionGate(SparsePauliOp(['Z'], coeffs=[1.0]), time=0.7)
    assert _merge_two_pauli_evolutions(g1, g2) is None
    assert _merge_two_pauli_evolutions(g1, 'not-a-gate') is None

def test_qsc_r1_merge_two_sparse_observables_s4_16():
    """Merging SparseObservable-backed gates uses simplify() equality."""
    obs = SparseObservable.from_sparse_pauli_op(SparsePauliOp(['XZ'], coeffs=[1.0]))
    g1 = PauliEvolutionGate(obs, time=0.4)
    g2 = PauliEvolutionGate(obs, time=0.6)
    merged = _merge_two_pauli_evolutions(g1, g2)
    assert merged is not None
    assert merged.time == pytest.approx(1.0)

def test_qsc_r1_pauli_rotation_trace_and_dim_single_pauli_s4_17():
    """Trace/dim for single-Pauli rotation equals cos(angle) and 2**n."""
    op = SparsePauliOp(['XZ'], coeffs=[1.0])
    t = 0.73
    gate = PauliEvolutionGate(op, time=t)
    res = _pauli_rotation_trace_and_dim(gate)
    assert res is not None
    trace_val, dim = res
    assert dim == 4
    assert trace_val == pytest.approx(np.cos(t), rel=1e-06, abs=1e-07)

def test_qsc_r1_pauli_rotation_trace_and_dim_identity_s4_18():
    """Identity-only operator yields exp(-i angle) and dim 1."""
    op = SparsePauliOp(['II'], coeffs=[1.0])
    t = 0.73
    gate = PauliEvolutionGate(op, time=t)
    res = _pauli_rotation_trace_and_dim(gate)
    assert res is not None
    trace_val, dim = res
    assert dim == 1
    assert trace_val == pytest.approx(np.exp(-1j * t), rel=1e-06, abs=1e-07)

def test_qsc_r1_pauli_rotation_trace_and_dim_none_cases_s4_19():
    """Returns None for non-gate, parameterized, multi-term, or list>1."""
    op = SparsePauliOp(['X'], coeffs=[1.0])
    gate = PauliEvolutionGate(op, time=0.5)
    assert _pauli_rotation_trace_and_dim('not-a-gate') is None
    theta = Parameter('theta')
    pgate = PauliEvolutionGate(op, time=theta)
    assert _pauli_rotation_trace_and_dim(pgate) is None
    multi = PauliEvolutionGate(SparsePauliOp(['X', 'Z'], coeffs=[1.0, 1.0]), time=0.5)
    assert _pauli_rotation_trace_and_dim(multi) is None
    lst = PauliEvolutionGate([SparsePauliOp(['X'], coeffs=[1.0]), SparsePauliOp(['Z'], coeffs=[1.0])], time=0.5)
    assert _pauli_rotation_trace_and_dim(lst) is None

def test_qsc_r1_pauli_rotation_trace_and_dim_list_single_s4_20():
    """List with exactly one operator is accepted."""
    op = SparsePauliOp(['X'], coeffs=[1.0])
    gate = PauliEvolutionGate([op], time=0.73)
    res = _pauli_rotation_trace_and_dim(gate)
    assert res is not None
    trace_val, dim = res
    assert dim == 2
    assert trace_val == pytest.approx(np.cos(0.73), rel=1e-06, abs=1e-07)

def test_qsc_r1_pauli_rotation_trace_and_dim_sparse_observable_s4_21():
    """SparseObservable single-term path computes cos(angle)."""
    obs = SparseObservable.from_sparse_pauli_op(SparsePauliOp(['XZ'], coeffs=[1.0]))
    gate = PauliEvolutionGate(obs, time=0.73)
    res = _pauli_rotation_trace_and_dim(gate)
    assert res is not None
    trace_val, dim = res
    assert dim == 4
    assert trace_val == pytest.approx(np.cos(0.73), rel=1e-06, abs=1e-07)

def test_qsc_r1_fractional_time_phase_sensitive_s4_22():
    """Fractional time produces exact complex phase in matrix entries."""
    op = SparsePauliOp(['Z'], coeffs=[1.0])
    t = 0.37
    gate = PauliEvolutionGate(op, time=t)
    mat = gate.to_matrix()
    expected = np.diag([np.exp(-1j * t), np.exp(1j * t)])
    np.testing.assert_allclose(mat, expected, rtol=1e-06, atol=1e-07)
    assert abs(mat[0, 0].imag) > 0.001
    assert abs(mat[1, 1].imag) > 0.001

def test_qsc_r1_extract_sparse_observable_list_and_single_s4_23():
    """_extract_sparse_observable sums list terms and converts single."""
    op = SparsePauliOp(['XZ'], coeffs=[1.0])
    gate = PauliEvolutionGate(op, time=0.5)
    obs = gate._extract_sparse_observable()
    assert isinstance(obs, SparseObservable)
    np.testing.assert_allclose(SparsePauliOp.from_sparse_observable(obs).to_matrix(), op.to_matrix(), rtol=1e-06, atol=1e-07)
    ops = [SparsePauliOp(['XI'], coeffs=[0.4]), SparsePauliOp(['IZ'], coeffs=[0.9])]
    lgate = PauliEvolutionGate(ops, time=0.5)
    lobs = lgate._extract_sparse_observable()
    expected = ops[0].to_matrix() + ops[1].to_matrix()
    np.testing.assert_allclose(SparsePauliOp.from_sparse_observable(lobs).to_matrix(), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_adjoint_equivariance_s4_24():
    """f(H†) == f(H)† for Hermitian H (time real)."""
    op = SparsePauliOp(['XZ', 'YI'], coeffs=[0.8, 0.3])
    t = 0.61
    gate = PauliEvolutionGate(op, time=t)
    mat = gate.to_matrix()
    inv = PauliEvolutionGate(op, time=-t)
    np.testing.assert_allclose(mat.conj().T, inv.to_matrix(), rtol=1e-06, atol=1e-07)

def test_qsc_r1_definition_synthesis_matches_matrix_s4_25():
    """_define() synthesizes a circuit whose unitary matches to_matrix (up to phase)."""
    op = SparsePauliOp(['XZ'], coeffs=[1.0])
    t = 0.73
    gate = PauliEvolutionGate(op, time=t)
    gate._define()
    assert gate.definition is not None
    u_circ = Operator(gate.definition).data
    u_ref = gate.to_matrix()
    d = u_ref.shape[0]
    overlap = abs(np.trace(u_ref.conj().T @ u_circ)) / d
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_control_roundtrip_adjoint_s4_26():
    """Controlled gate adjoint equals controlled inverse."""
    op = SparsePauliOp(['X'], coeffs=[1.0])
    t = 0.73
    gate = PauliEvolutionGate(op, time=t)
    ctrl = gate.control(1)
    ctrl_inv = gate.inverse().control(1)
    np.testing.assert_allclose(ctrl.to_matrix().conj().T, ctrl_inv.to_matrix(), rtol=1e-06, atol=1e-07)

# === Segment 5 ===
import numpy as np
import pytest
from scipy.linalg import expm
from qiskit.circuit import Parameter
from qiskit.circuit.library.pauli_evolution import PauliEvolutionGate, _to_sparse_op, _to_sparse_observable, _operator_label, _get_default_label, _merge_two_pauli_evolutions, _pauli_rotation_trace_and_dim
from qiskit.quantum_info import Pauli, SparsePauliOp, SparseObservable, Operator

def _dense_evolution_s5(operator, time):
    """First-principles reference: exp(-i t H) via dense scipy expm."""
    if isinstance(operator, SparseObservable):
        operator = SparsePauliOp.from_sparse_observable(operator)
    if isinstance(operator, list):
        op = sum(operator[1:], start=operator[0])
        if isinstance(op, SparseObservable):
            op = SparsePauliOp.from_sparse_observable(op)
        operator = op
    return expm(-1j * time * operator.to_matrix())

def _random_complex_unitary_s5(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _assert_equivalent_up_to_global_phase(u, ref, rtol=1e-06, atol=1e-07):
    """Assert two unitaries agree up to a global phase (gauge-invariant)."""
    d = ref.shape[0]
    overlap = abs(np.trace(ref.conj().T @ u)) / d
    np.testing.assert_allclose(overlap, 1.0, rtol=rtol, atol=atol)

def test_qsc_r1_to_matrix_parameterized_numeric_and_error_s5_1():
    """ParameterExpression: numeric() works; unbound raises ValueError."""
    theta = Parameter('theta')
    op = SparsePauliOp(['X'], coeffs=[1.0])
    gate = PauliEvolutionGate(op, time=theta)
    with pytest.raises(ValueError):
        gate.to_matrix()
    bound = PauliEvolutionGate(op, time=0.73)
    mat = bound.to_matrix()
    ref = _dense_evolution_s5(op, 0.73)
    np.testing.assert_allclose(mat, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_operator_label_single_and_multi_s5_2():
    """_operator_label formats single and multi-term labels."""
    single = SparsePauliOp(['XZ'], coeffs=[1.0])
    assert _operator_label(single) == 'XZ'
    multi = SparsePauliOp(['XZ', 'YI'], coeffs=[1.0, 1.0])
    assert _operator_label(multi) == '(XZ + YI)'
    obs = SparseObservable.from_sparse_pauli_op(single)
    label = _operator_label(obs)
    assert label.replace(' ', '') in ('X1Z0', 'Z0X1')

# === Segment 6 ===
import numpy as np
import pytest
from scipy.linalg import expm
from qiskit.circuit import Parameter
from qiskit.circuit.library.pauli_evolution import PauliEvolutionGate, _to_sparse_op, _to_sparse_observable, _operator_label, _get_default_label, _merge_two_pauli_evolutions, _pauli_rotation_trace_and_dim
from qiskit.quantum_info import Pauli, SparsePauliOp, SparseObservable, Operator

def _random_unitary(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _random_density(d, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    return rho / np.trace(rho)

def test_qsc_r2_to_sparse_op_pauli_exact_s6_1():
    op = _to_sparse_op(Pauli('XZ'))
    assert isinstance(op, SparsePauliOp)
    assert op.paulis.to_labels() == ['XZ']
    np.testing.assert_allclose(op.coeffs, [1.0 + 0j], rtol=1e-12, atol=1e-12)

def test_qsc_r2_to_sparse_op_passthrough_sparse_pauli_op_s6_2():
    spo = SparsePauliOp(['XY', 'ZI'], coeffs=[0.5, -1.25])
    out = _to_sparse_op(spo)
    assert out is spo
    np.testing.assert_allclose(out.coeffs, [0.5, -1.25], rtol=1e-12, atol=1e-12)

def test_qsc_r2_to_sparse_op_passthrough_sparse_observable_s6_3():
    so = SparseObservable('XZ')
    out = _to_sparse_op(so)
    assert out is so

def test_qsc_r2_to_sparse_op_rejects_unsupported_type_s6_4():
    with pytest.raises(ValueError, match='Unsupported operator type'):
        _to_sparse_op('XZ')

def test_qsc_r2_to_sparse_op_rejects_complex_coeffs_s6_5():
    spo = SparsePauliOp(['X'], coeffs=[1.0 + 2j])
    with pytest.raises(ValueError, match='complex coefficients'):
        _to_sparse_op(spo)

def test_qsc_r2_to_sparse_op_rejects_parameter_expression_coeffs_s6_6():
    p = Parameter('a')
    spo = SparsePauliOp(['X'], coeffs=[p])
    with pytest.raises(ValueError, match='ParameterExpression'):
        _to_sparse_op(spo)

def test_qsc_r2_to_sparse_observable_passthrough_s6_7():
    so = SparseObservable('YZ')
    out = _to_sparse_observable(so)
    assert out is so

def test_qsc_r2_operator_label_single_spo_s6_8():
    spo = SparsePauliOp(['XZ'], coeffs=[1.0])
    assert _operator_label(spo) == 'XZ'

def test_qsc_r2_operator_label_multi_spo_s6_9():
    spo = SparsePauliOp(['XZ', 'IY'], coeffs=[1.0, 1.0])
    assert _operator_label(spo) == '(XZ + IY)'

def test_qsc_r2_get_default_label_single_s6_10():
    spo = SparsePauliOp(['XZ'], coeffs=[1.0])
    assert _get_default_label(spo) == 'exp(-it XZ)'

def test_qsc_r2_get_default_label_list_s6_11():
    spo1 = SparsePauliOp(['XZ'], coeffs=[1.0])
    spo2 = SparsePauliOp(['IY'], coeffs=[1.0])
    label = _get_default_label([spo1, spo2])
    assert label == 'exp(-it [XZ, IY])'

def test_qsc_r2_init_empty_list_raises_s6_12():
    with pytest.raises(ValueError, match='empty list'):
        PauliEvolutionGate([])

def test_qsc_r2_init_mismatched_qubit_list_raises_s6_13():
    op1 = SparsePauliOp(['X'], coeffs=[1.0])
    op2 = SparsePauliOp(['XZ'], coeffs=[1.0])
    with pytest.raises(ValueError, match='same number of qubits'):
        PauliEvolutionGate([op1, op2])

def test_qsc_r2_init_default_label_and_time_s6_14():
    gate = PauliEvolutionGate(SparsePauliOp(['XZ'], coeffs=[1.0]), time=0.7)
    assert gate.label == 'exp(-it XZ)'
    assert gate.time == 0.7
    assert gate.num_qubits == 2

def test_qsc_r2_validate_parameter_int_to_float_s6_15():
    gate = PauliEvolutionGate(SparsePauliOp(['X'], coeffs=[1.0]), time=1.0)
    out = gate.validate_parameter(3)
    assert isinstance(out, float)
    assert out == 3.0

def test_qsc_r2_validate_parameter_float_passthrough_s6_16():
    gate = PauliEvolutionGate(SparsePauliOp(['X'], coeffs=[1.0]), time=1.0)
    assert gate.validate_parameter(0.7) == 0.7

def test_qsc_r2_time_setter_updates_params_s6_17():
    gate = PauliEvolutionGate(SparsePauliOp(['X'], coeffs=[1.0]), time=0.5)
    gate.time = 1.25
    assert gate.time == 1.25
    assert gate.params == [1.25]

def test_qsc_r2_to_matrix_matches_expm_single_pauli_s6_18():
    spo = SparsePauliOp(['XZ'], coeffs=[1.0])
    t = 0.73
    gate = PauliEvolutionGate(spo, time=t)
    mat = gate.to_matrix()
    H = spo.to_matrix()
    ref = expm(-1j * t * H)
    np.testing.assert_allclose(mat, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r2_to_matrix_matches_expm_multi_term_s6_19():
    spo = SparsePauliOp(['XZ', 'IY', 'ZI'], coeffs=[0.5, -1.25, 0.75])
    t = 0.37
    gate = PauliEvolutionGate(spo, time=t)
    mat = gate.to_matrix()
    ref = expm(-1j * t * spo.to_matrix())
    np.testing.assert_allclose(mat, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r2_to_matrix_list_operator_sums_s6_20():
    op1 = SparsePauliOp(['XZ'], coeffs=[0.5])
    op2 = SparsePauliOp(['IY'], coeffs=[-1.25])
    t = 0.37
    gate = PauliEvolutionGate([op1, op2], time=t)
    mat = gate.to_matrix()
    H = op1.to_matrix() + op2.to_matrix()
    ref = expm(-1j * t * H)
    np.testing.assert_allclose(mat, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r2_to_matrix_sparse_observable_operator_s6_21():
    so = SparseObservable('XZ')
    t = 0.73
    gate = PauliEvolutionGate(so, time=t)
    mat = gate.to_matrix()
    H = SparsePauliOp.from_sparse_observable(so).to_matrix()
    ref = expm(-1j * t * H)
    np.testing.assert_allclose(mat, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r2_to_matrix_parameterized_non_numeric_raises_s6_22():
    p = Parameter('t')
    gate = PauliEvolutionGate(SparsePauliOp(['X'], coeffs=[1.0]), time=p)
    with pytest.raises(ValueError, match='non-numeric parameter'):
        gate.to_matrix()

def test_qsc_r2_inverse_flips_time_and_matrix_s6_23():
    spo = SparsePauliOp(['XZ', 'IY'], coeffs=[0.5, -1.25])
    t = 0.73
    gate = PauliEvolutionGate(spo, time=t)
    inv = gate.inverse()
    assert inv.time == -t
    np.testing.assert_allclose(inv.to_matrix(), gate.to_matrix().conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_r2_power_scales_time_and_matrix_s6_24():
    spo = SparsePauliOp(['XZ'], coeffs=[1.0])
    t = 0.37
    gate = PauliEvolutionGate(spo, time=t)
    p = gate.power(3)
    assert p.time == pytest.approx(3 * t)
    np.testing.assert_allclose(p.to_matrix(), expm(-1j * 3 * t * spo.to_matrix()), rtol=1e-06, atol=1e-07)

def test_qsc_r2_return_repeat_matches_power_s6_25():
    spo = SparsePauliOp(['XZ'], coeffs=[1.0])
    t = 0.37
    gate = PauliEvolutionGate(spo, time=t)
    r = gate._return_repeat(2)
    assert r.time == pytest.approx(2 * t)
    np.testing.assert_allclose(r.to_matrix(), gate.power(2).to_matrix(), rtol=1e-06, atol=1e-07)

def test_qsc_r2_control_ctrl_state_length_mismatch_raises_s6_26():
    spo = SparsePauliOp(['X'], coeffs=[1.0])
    gate = PauliEvolutionGate(spo, time=0.73)
    with pytest.raises(ValueError, match='Length of ctrl_state'):
        gate.control(num_ctrl_qubits=2, ctrl_state='1')

def test_qsc_r2_merge_non_gates_returns_none_s6_27():
    assert _merge_two_pauli_evolutions('a', 'b') is None

def test_qsc_r2_merge_spo_equivalent_s6_28():
    spo = SparsePauliOp(['XZ'], coeffs=[1.0])
    g1 = PauliEvolutionGate(spo, time=0.3)
    g2 = PauliEvolutionGate(spo, time=0.4)
    merged = _merge_two_pauli_evolutions(g1, g2)
    assert merged is not None
    assert merged.time == pytest.approx(0.7)
    np.testing.assert_allclose(merged.to_matrix(), expm(-1j * 0.7 * spo.to_matrix()), rtol=1e-06, atol=1e-07)

def test_qsc_r2_merge_spo_non_equivalent_returns_none_s6_29():
    g1 = PauliEvolutionGate(SparsePauliOp(['XZ'], coeffs=[1.0]), time=0.3)
    g2 = PauliEvolutionGate(SparsePauliOp(['IY'], coeffs=[1.0]), time=0.4)
    assert _merge_two_pauli_evolutions(g1, g2) is None

def test_qsc_r2_merge_sparse_observable_equivalent_s6_30():
    so = SparseObservable('XZ')
    g1 = PauliEvolutionGate(so, time=0.3)
    g2 = PauliEvolutionGate(so, time=0.4)
    merged = _merge_two_pauli_evolutions(g1, g2)
    assert merged is not None
    assert merged.time == pytest.approx(0.7)

def test_qsc_r2_merge_sparse_observable_non_equivalent_returns_none_s6_31():
    g1 = PauliEvolutionGate(SparseObservable('XZ'), time=0.3)
    g2 = PauliEvolutionGate(SparseObservable('IY'), time=0.4)
    assert _merge_two_pauli_evolutions(g1, g2) is None

def test_qsc_r2_merge_mixed_types_returns_none_s6_32():
    g1 = PauliEvolutionGate(SparsePauliOp(['XZ'], coeffs=[1.0]), time=0.3)
    g2 = PauliEvolutionGate(SparseObservable('XZ'), time=0.4)
    assert _merge_two_pauli_evolutions(g1, g2) is None

def test_qsc_r2_rotation_trace_non_gate_returns_none_s6_33():
    assert _pauli_rotation_trace_and_dim('not a gate') is None

def test_qsc_r2_rotation_trace_parameterized_returns_none_s6_34():
    p = Parameter('t')
    gate = PauliEvolutionGate(SparsePauliOp(['X'], coeffs=[1.0]), time=p)
    assert _pauli_rotation_trace_and_dim(gate) is None

def test_qsc_r2_rotation_trace_single_spo_s6_35():
    spo = SparsePauliOp(['XZ'], coeffs=[1.0])
    t = 0.73
    gate = PauliEvolutionGate(spo, time=t)
    res = _pauli_rotation_trace_and_dim(gate)
    assert res is not None
    tr, dim = res
    assert dim == 4
    np.testing.assert_allclose(tr, np.cos(t), rtol=1e-12, atol=1e-12)

def test_qsc_r2_rotation_trace_identity_only_s6_36():
    spo = SparsePauliOp(['II'], coeffs=[1.0])
    t = 0.73
    gate = PauliEvolutionGate(spo, time=t)
    res = _pauli_rotation_trace_and_dim(gate)
    assert res is not None
    tr, dim = res
    assert dim == 1
    np.testing.assert_allclose(tr, np.exp(-1j * t), rtol=1e-12, atol=1e-12)

def test_qsc_r2_rotation_trace_multi_term_returns_none_s6_37():
    spo = SparsePauliOp(['XZ', 'IY'], coeffs=[1.0, 1.0])
    gate = PauliEvolutionGate(spo, time=0.73)
    assert _pauli_rotation_trace_and_dim(gate) is None

def test_qsc_r2_rotation_trace_list_single_element_s6_38():
    spo = SparsePauliOp(['XZ'], coeffs=[1.0])
    t = 0.73
    gate = PauliEvolutionGate([spo], time=t)
    res = _pauli_rotation_trace_and_dim(gate)
    assert res is not None
    tr, dim = res
    assert dim == 4
    np.testing.assert_allclose(tr, np.cos(t), rtol=1e-12, atol=1e-12)

def test_qsc_r2_rotation_trace_list_multi_element_returns_none_s6_39():
    op1 = SparsePauliOp(['XZ'], coeffs=[1.0])
    op2 = SparsePauliOp(['IY'], coeffs=[1.0])
    gate = PauliEvolutionGate([op1, op2], time=0.73)
    assert _pauli_rotation_trace_and_dim(gate) is None

def test_qsc_r2_rotation_trace_sparse_observable_projector_returns_none_s6_40():
    so = SparseObservable('0')
    gate = PauliEvolutionGate(so, time=0.73)
    assert _pauli_rotation_trace_and_dim(gate) is None

def test_qsc_r2_rotation_trace_sparse_observable_plus_minus_returns_none_s6_41():
    so = SparseObservable('+')
    gate = PauliEvolutionGate(so, time=0.73)
    assert _pauli_rotation_trace_and_dim(gate) is None

def test_qsc_r2_rotation_trace_coeff_scales_angle_s6_42():
    spo = SparsePauliOp(['XZ'], coeffs=[2.0])
    t = 0.37
    gate = PauliEvolutionGate(spo, time=t)
    res = _pauli_rotation_trace_and_dim(gate)
    assert res is not None
    tr, dim = res
    assert dim == 4
    np.testing.assert_allclose(tr, np.cos(2.0 * t), rtol=1e-12, atol=1e-12)

def test_qsc_r2_define_sets_definition_s6_43():
    spo = SparsePauliOp(['XZ'], coeffs=[1.0])
    gate = PauliEvolutionGate(spo, time=0.73)
    gate._define()
    assert gate.definition is not None
    U_def = Operator(gate.definition).data
    U_ref = gate.to_matrix()
    overlap = abs(np.trace(U_ref.conj().T @ U_def)) / U_ref.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_differential_spo_vs_sparse_observable_matrix_s6_44():
    spo = SparsePauliOp(['XZ', 'IY'], coeffs=[0.5, -1.25])
    so = SparseObservable.from_sparse_pauli_op(spo)
    t = 0.37
    g_spo = PauliEvolutionGate(spo, time=t)
    g_so = PauliEvolutionGate(so, time=t)
    np.testing.assert_allclose(g_spo.to_matrix(), g_so.to_matrix(), rtol=1e-06, atol=1e-07)

def test_qsc_r2_differential_inverse_roundtrip_s6_45():
    spo = SparsePauliOp(['XZ', 'IY'], coeffs=[0.5, -1.25])
    t = 0.73
    gate = PauliEvolutionGate(spo, time=t)
    U = gate.to_matrix()
    U_inv = gate.inverse().to_matrix()
    np.testing.assert_allclose(U @ U_inv, np.eye(4), rtol=1e-06, atol=1e-07)

def test_qsc_r2_differential_power_additivity_s6_46():
    spo = SparsePauliOp(['XZ'], coeffs=[1.0])
    t = 0.37
    gate = PauliEvolutionGate(spo, time=t)
    U1 = gate.power(2).to_matrix()
    U2 = gate.power(3).to_matrix()
    U5 = gate.power(5).to_matrix()
    np.testing.assert_allclose(U1 @ U2, U5, rtol=1e-06, atol=1e-07)

def test_qsc_r2_differential_merge_matches_sequential_evolution_s6_47():
    spo = SparsePauliOp(['XZ'], coeffs=[1.0])
    g1 = PauliEvolutionGate(spo, time=0.3)
    g2 = PauliEvolutionGate(spo, time=0.4)
    merged = _merge_two_pauli_evolutions(g1, g2)
    assert merged is not None
    np.testing.assert_allclose(merged.to_matrix(), g1.to_matrix() @ g2.to_matrix(), rtol=1e-06, atol=1e-07)

def test_qsc_r2_differential_rotation_trace_matches_matrix_trace_s6_48():
    spo = SparsePauliOp(['XZ'], coeffs=[1.0])
    t = 0.73
    gate = PauliEvolutionGate(spo, time=t)
    tr, dim = _pauli_rotation_trace_and_dim(gate)
    mat = gate.to_matrix()
    np.testing.assert_allclose(tr, np.trace(mat) / dim, rtol=1e-06, atol=1e-07)

def test_qsc_r2_differential_odd_y_pauli_evolution_s6_49():
    spo = SparsePauliOp(['IY'], coeffs=[1.0])
    t = 0.73
    gate = PauliEvolutionGate(spo, time=t)
    mat = gate.to_matrix()
    ref = expm(-1j * t * spo.to_matrix())
    np.testing.assert_allclose(mat, ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(4), rtol=1e-06, atol=1e-07)

def test_qsc_r2_differential_xyx_odd_y_pauli_evolution_s6_50():
    spo = SparsePauliOp(['XYX'], coeffs=[0.5])
    t = 0.37
    gate = PauliEvolutionGate(spo, time=t)
    mat = gate.to_matrix()
    ref = expm(-1j * t * spo.to_matrix())
    np.testing.assert_allclose(mat, ref, rtol=1e-06, atol=1e-07)

def test_qsc_r2_differential_qubit_asymmetric_evolution_s6_51():
    spo = SparsePauliOp(['XZ'], coeffs=[1.0])
    t = 0.73
    gate = PauliEvolutionGate(spo, time=t)
    mat = gate.to_matrix()
    ref = expm(-1j * t * spo.to_matrix())
    np.testing.assert_allclose(mat, ref, rtol=1e-06, atol=1e-07)
    swap = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)
    assert not np.allclose(swap @ mat @ swap, mat, atol=1e-06)

def test_qsc_r2_differential_non_commuting_terms_matrix_s6_52():
    spo = SparsePauliOp(['X', 'Z'], coeffs=[1.0, 0.5])
    t = 0.37
    gate = PauliEvolutionGate(spo, time=t)
    mat = gate.to_matrix()
    ref = expm(-1j * t * spo.to_matrix())
    np.testing.assert_allclose(mat, ref, rtol=1e-06, atol=1e-07)
    Ux = expm(-1j * t * SparsePauliOp(['X'], coeffs=[1.0]).to_matrix())
    Uz = expm(-1j * t * SparsePauliOp(['Z'], coeffs=[0.5]).to_matrix())
    assert not np.allclose(mat, Ux @ Uz, atol=1e-06)

def test_qsc_r2_differential_control_preserves_synthesis_s6_53():
    spo = SparsePauliOp(['X'], coeffs=[1.0])
    gate = PauliEvolutionGate(spo, time=0.73)
    ctrl = gate.control()
    assert ctrl.synthesis is gate.synthesis

def test_qsc_r2_differential_inverse_preserves_synthesis_s6_54():
    spo = SparsePauliOp(['X'], coeffs=[1.0])
    gate = PauliEvolutionGate(spo, time=0.73)
    inv = gate.inverse()
    assert inv.synthesis is gate.synthesis

def test_qsc_r2_differential_power_preserves_synthesis_s6_55():
    spo = SparsePauliOp(['X'], coeffs=[1.0])
    gate = PauliEvolutionGate(spo, time=0.73)
    p = gate.power(2)
    assert p.synthesis is gate.synthesis

def test_qsc_r2_differential_evolution_on_complex_state_s6_56():
    spo = SparsePauliOp(['XZ', 'IY'], coeffs=[0.5, -1.25])
    t = 0.37
    gate = PauliEvolutionGate(spo, time=t)
    U = gate.to_matrix()
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3), 0.3, 0.4 * np.exp(1j * np.pi / 5)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    out = U @ psi
    ref = expm(-1j * t * spo.to_matrix()) @ psi
    np.testing.assert_allclose(out, ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.linalg.norm(out), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_differential_evolution_on_mixed_state_s6_57():
    spo = SparsePauliOp(['XZ', 'IY'], coeffs=[0.5, -1.25])
    t = 0.37
    gate = PauliEvolutionGate(spo, time=t)
    U = gate.to_matrix()
    rho = _random_density(4, seed=42)
    out = U @ rho @ U.conj().T
    ref = expm(-1j * t * spo.to_matrix()) @ rho @ expm(1j * t * spo.to_matrix())
    np.testing.assert_allclose(out, ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.trace(out), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_differential_adjoint_equivariance_s6_58():
    spo = SparsePauliOp(['XZ', 'IY'], coeffs=[0.5, -1.25])
    t = 0.73
    gate = PauliEvolutionGate(spo, time=t)
    U = gate.to_matrix()
    U_dag = gate.inverse().to_matrix()
    np.testing.assert_allclose(U_dag, U.conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_r2_differential_merge_three_sequential_s6_59():
    spo = SparsePauliOp(['XZ'], coeffs=[1.0])
    g1 = PauliEvolutionGate(spo, time=0.2)
    g2 = PauliEvolutionGate(spo, time=0.3)
    g3 = PauliEvolutionGate(spo, time=0.5)
    m12 = _merge_two_pauli_evolutions(g1, g2)
    assert m12 is not None
    m123 = _merge_two_pauli_evolutions(m12, g3)
    assert m123 is not None
    assert m123.time == pytest.approx(1.0)
    np.testing.assert_allclose(m123.to_matrix(), expm(-1j * 1.0 * spo.to_matrix()), rtol=1e-06, atol=1e-07)

# === Segment 7 ===
import numpy as np
import pytest
from scipy.linalg import expm
from qiskit.circuit import Parameter
from qiskit.circuit.library.pauli_evolution import PauliEvolutionGate, _to_sparse_op, _to_sparse_observable, _operator_label, _get_default_label, _merge_two_pauli_evolutions, _pauli_rotation_trace_and_dim
from qiskit.quantum_info import Pauli, SparsePauliOp, SparseObservable, Operator

def _random_unitary_s7(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _random_density_s7(d, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    return rho / np.trace(rho)

def _sparse_observable_to_matrix(so):
    """Convert a SparseObservable to a dense matrix via its Operator representation."""
    return Operator(so).data

def test_qsc_r2_to_matrix_parameterized_numeric_s7_1():
    p = Parameter('t')
    gate = PauliEvolutionGate(SparsePauliOp(['X'], coeffs=[1.0]), time=p)
    gate = PauliEvolutionGate(SparsePauliOp(['X'], coeffs=[1.0]), time=0.73)
    mat = gate.to_matrix()
    ref = expm(-1j * 0.73 * SparsePauliOp(['X'], coeffs=[1.0]).to_matrix())
    np.testing.assert_allclose(mat, ref, rtol=1e-06, atol=1e-07)
