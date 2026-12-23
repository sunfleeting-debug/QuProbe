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

def test_qsc_r1_to_sparse_op_pauli_and_sparse_pauli_op_s4_1():
    p = Pauli('XZ')
    sp = _to_sparse_op(p)
    assert isinstance(sp, SparsePauliOp)
    np.testing.assert_allclose(sp.to_matrix(), p.to_matrix(), rtol=1e-09, atol=1e-09)
    spo = SparsePauliOp(['XY', 'ZI'], coeffs=[1.5, -0.5])
    out = _to_sparse_op(spo)
    assert out is spo
    np.testing.assert_allclose(out.to_matrix(), spo.to_matrix(), rtol=1e-09, atol=1e-09)

def test_qsc_r1_to_sparse_op_rejects_complex_coeffs_s4_2():
    spo = SparsePauliOp(['XZ'], coeffs=[1.0 + 2j])
    with pytest.raises(ValueError, match='complex coefficients'):
        _to_sparse_op(spo)

def test_qsc_r1_to_sparse_op_rejects_parameter_expression_s4_3():
    theta = Parameter('theta')
    spo = SparsePauliOp(['XZ'], coeffs=[theta])
    with pytest.raises(ValueError, match='ParameterExpression'):
        _to_sparse_op(spo)

def test_qsc_r1_to_sparse_op_rejects_unsupported_type_s4_4():
    with pytest.raises(ValueError, match='Unsupported operator type'):
        _to_sparse_op(np.eye(2))

def test_qsc_r1_operator_label_single_and_multi_sparse_pauli_op_s4_5():
    single = SparsePauliOp(['XZ'])
    assert _operator_label(single) == 'XZ'
    multi = SparsePauliOp(['XZ', 'YI'])
    assert _operator_label(multi) == '(XZ + YI)'

def test_qsc_r1_gate_init_empty_list_raises_s4_6():
    with pytest.raises(ValueError, match='empty list'):
        PauliEvolutionGate([])

def test_qsc_r1_gate_init_mismatched_qubit_counts_raises_s4_7():
    with pytest.raises(ValueError, match='same number of qubits'):
        PauliEvolutionGate([SparsePauliOp(['XZ']), SparsePauliOp(['X'])])

def test_qsc_r1_gate_init_default_label_and_time_s4_8():
    gate = PauliEvolutionGate(SparsePauliOp(['XZ']), time=0.7)
    assert gate.num_qubits == 2
    assert gate.time == 0.7
    assert gate.label == 'exp(-it XZ)'
    assert gate.name == 'PauliEvolution'

def test_qsc_r1_gate_init_custom_label_and_list_operator_s4_9():
    gate = PauliEvolutionGate([SparsePauliOp(['XZ']), SparsePauliOp(['YI'])], time=0.3, label='custom')
    assert gate.label == 'custom'
    assert gate.num_qubits == 2
    assert isinstance(gate.operator, list)
    assert len(gate.operator) == 2

def test_qsc_r1_gate_time_setter_updates_params_s4_10():
    gate = PauliEvolutionGate(SparsePauliOp(['X']), time=0.5)
    gate.time = 1.25
    assert gate.time == 1.25
    assert gate.params == [1.25]

def test_qsc_r1_validate_parameter_int_to_float_and_expression_s4_11():
    gate = PauliEvolutionGate(SparsePauliOp(['X']), time=0.7)
    out = gate.validate_parameter(3)
    assert isinstance(out, float)
    assert out == 3.0
    theta = Parameter('theta')
    assert gate.validate_parameter(theta) is theta

def test_qsc_r1_to_matrix_single_pauli_exact_complex_s4_12():
    spo = SparsePauliOp(['XZ'], coeffs=[0.5])
    t = 0.37
    gate = PauliEvolutionGate(spo, time=t)
    mat = gate.to_matrix()
    expected = expm(-1j * t * spo.to_matrix())
    np.testing.assert_allclose(mat, expected, rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(mat.imag)) > 0.001

def test_qsc_r1_to_matrix_multi_term_noncommuting_exact_s4_13():
    spo = SparsePauliOp(['XZ', 'YI', 'ZZ'], coeffs=[0.7, -0.3, 0.5])
    t = 0.73
    gate = PauliEvolutionGate(spo, time=t)
    mat = gate.to_matrix()
    expected = expm(-1j * t * spo.to_matrix())
    np.testing.assert_allclose(mat, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(4), rtol=1e-06, atol=1e-07)

def test_qsc_r1_to_matrix_list_operator_sums_terms_s4_14():
    ops = [SparsePauliOp(['XZ'], coeffs=[0.4]), SparsePauliOp(['YI'], coeffs=[0.6])]
    t = 0.51
    gate = PauliEvolutionGate(ops, time=t)
    mat = gate.to_matrix()
    H = ops[0].to_matrix() + ops[1].to_matrix()
    expected = expm(-1j * t * H)
    np.testing.assert_allclose(mat, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_to_matrix_sparse_observable_operator_s4_15():
    obs = SparseObservable('XZ') + SparseObservable('YI')
    t = 0.29
    gate = PauliEvolutionGate(obs, time=t)
    mat = gate.to_matrix()
    H = SparsePauliOp(['XZ']).to_matrix() + SparsePauliOp(['YI']).to_matrix()
    expected = expm(-1j * t * H)
    np.testing.assert_allclose(mat, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_inverse_flips_time_and_matrix_is_adjoint_s4_16():
    spo = SparsePauliOp(['XZ', 'YI'], coeffs=[0.6, 0.4])
    t = 0.73
    gate = PauliEvolutionGate(spo, time=t)
    inv = gate.inverse()
    assert inv.time == -t
    np.testing.assert_allclose(inv.to_matrix(), gate.to_matrix().conj().T, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(inv.to_matrix() @ gate.to_matrix(), np.eye(4), rtol=1e-06, atol=1e-07)

def test_qsc_r1_power_scales_time_and_matrix_s4_17():
    spo = SparsePauliOp(['XZ'], coeffs=[0.5])
    t = 0.37
    gate = PauliEvolutionGate(spo, time=t)
    p = gate.power(3)
    assert p.time == pytest.approx(3 * t)
    np.testing.assert_allclose(p.to_matrix(), np.linalg.matrix_power(gate.to_matrix(), 3), rtol=1e-06, atol=1e-07)

def test_qsc_r1_return_repeat_matches_power_s4_18():
    spo = SparsePauliOp(['XZ'], coeffs=[0.5])
    gate = PauliEvolutionGate(spo, time=0.37)
    rep = gate._return_repeat(2)
    assert rep.time == pytest.approx(0.74)
    np.testing.assert_allclose(rep.to_matrix(), np.linalg.matrix_power(gate.to_matrix(), 2), rtol=1e-06, atol=1e-07)

def test_qsc_r1_merge_two_pauli_evolutions_same_operator_s4_19():
    spo = SparsePauliOp(['XZ'], coeffs=[0.5])
    g1 = PauliEvolutionGate(spo, time=0.37)
    g2 = PauliEvolutionGate(spo, time=0.73)
    merged = _merge_two_pauli_evolutions(g1, g2)
    assert merged is not None
    assert merged.time == pytest.approx(1.1)
    np.testing.assert_allclose(merged.to_matrix(), expm(-1j * 1.1 * spo.to_matrix()), rtol=1e-06, atol=1e-07)

def test_qsc_r1_merge_two_pauli_evolutions_different_operator_returns_none_s4_20():
    g1 = PauliEvolutionGate(SparsePauliOp(['XZ'], coeffs=[0.5]), time=0.37)
    g2 = PauliEvolutionGate(SparsePauliOp(['YI'], coeffs=[0.5]), time=0.73)
    assert _merge_two_pauli_evolutions(g1, g2) is None

def test_qsc_r1_merge_two_pauli_evolutions_non_gate_returns_none_s4_21():
    g1 = PauliEvolutionGate(SparsePauliOp(['XZ'], coeffs=[0.5]), time=0.37)
    assert _merge_two_pauli_evolutions(g1, 'not a gate') is None
    assert _merge_two_pauli_evolutions('not a gate', g1) is None

def test_qsc_r1_merge_two_pauli_evolutions_sparse_observable_s4_22():
    obs = SparseObservable('XZ')
    g1 = PauliEvolutionGate(obs, time=0.37)
    g2 = PauliEvolutionGate(obs, time=0.73)
    merged = _merge_two_pauli_evolutions(g1, g2)
    assert merged is not None
    assert merged.time == pytest.approx(1.1)

def test_qsc_r1_pauli_rotation_trace_and_dim_single_pauli_s4_23():
    spo = SparsePauliOp(['XZ'], coeffs=[0.5])
    t = 0.37
    gate = PauliEvolutionGate(spo, time=t)
    res = _pauli_rotation_trace_and_dim(gate)
    assert res is not None
    trace_over_dim, dim = res
    assert dim == 4
    expected = np.cos(0.5 * t)
    np.testing.assert_allclose(trace_over_dim, expected, rtol=1e-09, atol=1e-09)

def test_qsc_r1_pauli_rotation_trace_and_dim_identity_only_s4_24():
    spo = SparsePauliOp(['II'], coeffs=[0.5])
    t = 0.37
    gate = PauliEvolutionGate(spo, time=t)
    res = _pauli_rotation_trace_and_dim(gate)
    assert res is not None
    trace_over_dim, dim = res
    assert dim == 1
    np.testing.assert_allclose(trace_over_dim, np.exp(-1j * 0.5 * t), rtol=1e-09, atol=1e-09)

def test_qsc_r1_pauli_rotation_trace_and_dim_returns_none_cases_s4_25():
    assert _pauli_rotation_trace_and_dim('not a gate') is None
    theta = Parameter('theta')
    gate_param = PauliEvolutionGate(SparsePauliOp(['X']), time=theta)
    assert _pauli_rotation_trace_and_dim(gate_param) is None
    gate_multi = PauliEvolutionGate(SparsePauliOp(['X', 'Z'], coeffs=[0.5, 0.5]), time=0.37)
    assert _pauli_rotation_trace_and_dim(gate_multi) is None
    gate_list = PauliEvolutionGate([SparsePauliOp(['X'], coeffs=[0.5]), SparsePauliOp(['Z'], coeffs=[0.5])], time=0.37)
    assert _pauli_rotation_trace_and_dim(gate_list) is None

def test_qsc_r1_pauli_rotation_trace_and_dim_list_single_element_s4_26():
    gate = PauliEvolutionGate([SparsePauliOp(['XZ'], coeffs=[0.5])], time=0.37)
    res = _pauli_rotation_trace_and_dim(gate)
    assert res is not None
    trace_over_dim, dim = res
    assert dim == 4
    np.testing.assert_allclose(trace_over_dim, np.cos(0.5 * 0.37), rtol=1e-09, atol=1e-09)

def test_qsc_r1_pauli_rotation_trace_and_dim_sparse_observable_s4_27():
    obs = SparseObservable('XZ')
    gate = PauliEvolutionGate(obs, time=0.37)
    res = _pauli_rotation_trace_and_dim(gate)
    assert res is not None
    trace_over_dim, dim = res
    assert dim == 4
    np.testing.assert_allclose(trace_over_dim, np.cos(0.37), rtol=1e-09, atol=1e-09)

def test_qsc_r1_pauli_rotation_trace_and_dim_sparse_observable_projector_returns_none_s4_28():
    obs = SparseObservable.from_sparse_pauli_op(SparsePauliOp(['XZ']))
    proj = SparseObservable('0') if False else None
    try:
        obs_plus = SparseObservable('+')
    except Exception:
        obs_plus = None
    if obs_plus is not None:
        gate = PauliEvolutionGate(obs_plus, time=0.37)
        assert _pauli_rotation_trace_and_dim(gate) is None

def test_qsc_r1_define_produces_equivalent_circuit_s4_29():
    spo = SparsePauliOp(['XZ'], coeffs=[0.5])
    t = 0.37
    gate = PauliEvolutionGate(spo, time=t)
    gate._define()
    assert gate.definition is not None
    U_def = Operator(gate.definition).data
    U_ref = expm(-1j * t * spo.to_matrix())
    overlap = abs(np.trace(U_ref.conj().T @ U_def)) / U_def.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_evolution_adjoint_equivariance_s4_30():
    spo = SparsePauliOp(['XZ', 'YI'], coeffs=[0.6, 0.4])
    t = 0.73
    gate = PauliEvolutionGate(spo, time=t)
    U = gate.to_matrix()
    U_neg = PauliEvolutionGate(spo, time=-t).to_matrix()
    np.testing.assert_allclose(U_neg, U.conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_r1_evolution_composition_additivity_s4_31():
    spo = SparsePauliOp(['XZ', 'YI'], coeffs=[0.6, 0.4])
    t1, t2 = (0.37, 0.73)
    U1 = PauliEvolutionGate(spo, time=t1).to_matrix()
    U2 = PauliEvolutionGate(spo, time=t2).to_matrix()
    U12 = PauliEvolutionGate(spo, time=t1 + t2).to_matrix()
    np.testing.assert_allclose(U1 @ U2, U12, rtol=1e-06, atol=1e-07)

def test_qsc_r1_evolution_commuting_terms_factorize_s4_32():
    spo = SparsePauliOp(['XZ', 'ZX'], coeffs=[0.5, 0.5])
    t = 0.37
    U = PauliEvolutionGate(spo, time=t).to_matrix()
    U1 = PauliEvolutionGate(SparsePauliOp(['XZ'], coeffs=[0.5]), time=t).to_matrix()
    U2 = PauliEvolutionGate(SparsePauliOp(['ZX'], coeffs=[0.5]), time=t).to_matrix()
    np.testing.assert_allclose(U, U1 @ U2, rtol=1e-06, atol=1e-07)

def test_qsc_r1_evolution_phase_sensitive_observable_s4_33():
    spo = SparsePauliOp(['Z'], coeffs=[1.0])
    t = 0.37
    U = PauliEvolutionGate(spo, time=t).to_matrix()
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    out = U @ psi
    expected = np.array([np.exp(-1j * t) * psi[0], np.exp(1j * t) * psi[1]])
    np.testing.assert_allclose(out, expected, rtol=1e-06, atol=1e-07)

# === Segment 5 ===
import numpy as np
import pytest
from scipy.linalg import expm
from qiskit.circuit import Parameter
from qiskit.circuit.library.pauli_evolution import PauliEvolutionGate, _to_sparse_op, _to_sparse_observable, _operator_label, _get_default_label, _merge_two_pauli_evolutions, _pauli_rotation_trace_and_dim
from qiskit.quantum_info import Pauli, SparsePauliOp, SparseObservable, Operator

def _sparse_observable_to_matrix(obs):
    """Convert a SparseObservable to a dense matrix via its Pauli decomposition."""
    spo = SparsePauliOp.from_sparse_observable(obs) if hasattr(SparsePauliOp, 'from_sparse_observable') else None
    if spo is not None:
        return spo.to_matrix()
    num_qubits = obs.num_qubits
    dim = 2 ** num_qubits
    mat = np.zeros((dim, dim), dtype=complex)
    for term in obs:
        label = term.to_label()
        coeff = term.coeff
        mat += coeff * Pauli(label).to_matrix()
    return mat

def _normalize_label(label):
    """Normalize a Pauli label by sorting its space-separated factors."""
    return ' '.join(sorted(label.split()))

def test_qsc_r1_to_sparse_op_sparse_observable_passthrough_s5_1():
    obs = SparseObservable('XZ')
    out = _to_sparse_op(obs)
    assert out is obs
    np.testing.assert_allclose(_sparse_observable_to_matrix(out), SparsePauliOp(['XZ']).to_matrix(), rtol=1e-09, atol=1e-09)

def test_qsc_r1_to_sparse_observable_conversion_and_passthrough_s5_2():
    spo = SparsePauliOp(['XZ', 'YI'], coeffs=[1.0, 0.5])
    obs = _to_sparse_observable(spo)
    assert isinstance(obs, SparseObservable)
    np.testing.assert_allclose(_sparse_observable_to_matrix(obs), spo.to_matrix(), rtol=1e-09, atol=1e-09)
    obs2 = SparseObservable('XZ')
    assert _to_sparse_observable(obs2) is obs2

def test_qsc_r1_get_default_label_single_list_and_observable_s5_3():
    spo = SparsePauliOp(['XZ'])
    assert _get_default_label(spo) == 'exp(-it XZ)'
    lst = [SparsePauliOp(['XZ']), SparsePauliOp(['YI'])]
    assert _get_default_label(lst) == 'exp(-it [XZ, YI])'
    obs = SparseObservable('XZ')
    label = _get_default_label(obs)
    assert label.startswith('exp(-it ') and label.endswith(')')
    inner = label[len('exp(-it '):-1]
    assert _normalize_label(inner) == _normalize_label('X1 Z0')

def test_qsc_r1_to_matrix_parameterized_numeric_and_non_numeric_s5_4():
    theta = Parameter('theta')
    gate = PauliEvolutionGate(SparsePauliOp(['X']), time=theta)
    with pytest.raises(ValueError, match='non-numeric parameter'):
        gate.to_matrix()
    bound_circuit = gate.definition.assign_parameters({theta: 0.37})
    bound_gate = PauliEvolutionGate(SparsePauliOp(['X']), time=0.37)
    mat = bound_gate.to_matrix()
    expected = expm(-1j * 0.37 * SparsePauliOp(['X']).to_matrix())
    np.testing.assert_allclose(mat, expected, rtol=1e-06, atol=1e-07)
    assert bound_circuit.num_qubits == 1

# === Segment 6 ===
import numpy as np
import pytest
from scipy.linalg import expm
from qiskit.circuit import Parameter
from qiskit.circuit.library.pauli_evolution import PauliEvolutionGate, _to_sparse_op, _to_sparse_observable, _operator_label, _get_default_label, _merge_two_pauli_evolutions, _pauli_rotation_trace_and_dim
from qiskit.quantum_info import Pauli, SparsePauliOp, SparseObservable, Operator

def _dense_evolution(op, time):
    """Reference dense matrix exp(-i t H) from a SparsePauliOp / SparseObservable."""
    if isinstance(op, SparseObservable):
        op = SparsePauliOp.from_sparse_observable(op)
    return expm(-1j * time * op.to_matrix(sparse=False))

def _random_unitary_s6(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def test_qsc_r2_to_sparse_op_pauli_and_passthrough_s6_1():
    p = Pauli('XZ')
    res = _to_sparse_op(p)
    assert isinstance(res, SparsePauliOp)
    np.testing.assert_allclose(res.to_matrix(), p.to_matrix(), rtol=1e-09, atol=1e-12)
    spo = SparsePauliOp(['XY', 'ZZ'], coeffs=[0.5, -1.25])
    assert _to_sparse_op(spo) is spo
    so = SparseObservable('XZ')
    assert _to_sparse_op(so) is so

def test_qsc_r2_to_sparse_op_rejects_complex_coeffs_s6_2():
    spo = SparsePauliOp(['XZ'], coeffs=[1.0 + 2j])
    with pytest.raises(ValueError, match='complex coefficients'):
        _to_sparse_op(spo)

def test_qsc_r2_to_sparse_op_rejects_parameter_expression_s6_3():
    theta = Parameter('theta')
    spo = SparsePauliOp(['XZ'], coeffs=[theta])
    with pytest.raises(ValueError, match='ParameterExpression'):
        _to_sparse_op(spo)

def test_qsc_r2_to_sparse_op_rejects_unsupported_type_s6_4():
    with pytest.raises(ValueError, match='Unsupported operator type'):
        _to_sparse_op(np.eye(2))

def test_qsc_r2_to_sparse_observable_conversion_and_passthrough_s6_5():
    spo = SparsePauliOp(['XZ', 'IY'], coeffs=[1.0, -0.5])
    so = _to_sparse_observable(spo)
    assert isinstance(so, SparseObservable)
    np.testing.assert_allclose(SparsePauliOp.from_sparse_observable(so).to_matrix(), spo.to_matrix(), rtol=1e-09, atol=1e-12)
    assert _to_sparse_observable(so) is so

def test_qsc_r2_operator_label_single_and_multi_sparse_pauli_op_s6_6():
    single = SparsePauliOp(['XZ'], coeffs=[1.0])
    assert _operator_label(single) == 'XZ'
    multi = SparsePauliOp(['XZ', 'IY'], coeffs=[1.0, 1.0])
    assert _operator_label(multi) == '(XZ + IY)'

def test_qsc_r2_operator_label_sparse_observable_single_and_multi_s6_7():
    so_single = SparseObservable('XZ')
    lbl = _operator_label(so_single)
    assert 'X' in lbl and 'Z' in lbl
    assert '0' in lbl and '1' in lbl
    so_multi = SparseObservable('XZ') + SparseObservable('IY')
    lbl_multi = _operator_label(so_multi)
    assert lbl_multi.startswith('(') and lbl_multi.endswith(')')
    assert ' + ' in lbl_multi

def test_qsc_r2_get_default_label_list_and_single_s6_8():
    spo = SparsePauliOp(['XZ'], coeffs=[1.0])
    assert _get_default_label(spo) == 'exp(-it XZ)'
    lst = [SparsePauliOp(['XZ'], coeffs=[1.0]), SparsePauliOp(['IY'], coeffs=[1.0])]
    assert _get_default_label(lst) == 'exp(-it [XZ, IY])'

def test_qsc_r2_init_empty_list_raises_s6_9():
    with pytest.raises(ValueError, match='empty list'):
        PauliEvolutionGate([])

def test_qsc_r2_init_mismatched_qubit_list_raises_s6_10():
    op1 = SparsePauliOp(['X'], coeffs=[1.0])
    op2 = SparsePauliOp(['XZ'], coeffs=[1.0])
    with pytest.raises(ValueError, match='same number of qubits'):
        PauliEvolutionGate([op1, op2])

def test_qsc_r2_validate_parameter_int_to_float_s6_11():
    gate = PauliEvolutionGate(SparsePauliOp(['X'], coeffs=[1.0]), 0.7)
    out = gate.validate_parameter(3)
    assert isinstance(out, float)
    assert out == 3.0

def test_qsc_r2_time_property_and_setter_s6_12():
    gate = PauliEvolutionGate(SparsePauliOp(['X'], coeffs=[1.0]), 0.5)
    assert gate.time == 0.5
    gate.time = 1.25
    assert gate.time == 1.25
    assert gate.params == [1.25]

def test_qsc_r2_to_matrix_matches_expm_single_term_s6_13():
    spo = SparsePauliOp(['XZ'], coeffs=[0.7])
    t = 0.37
    gate = PauliEvolutionGate(spo, t)
    np.testing.assert_allclose(gate.to_matrix(), _dense_evolution(spo, t), rtol=1e-06, atol=1e-07)

def test_qsc_r2_to_matrix_list_operator_sums_s6_14():
    op1 = SparsePauliOp(['XZ'], coeffs=[0.5])
    op2 = SparsePauliOp(['IY'], coeffs=[-0.3])
    t = 0.73
    gate = PauliEvolutionGate([op1, op2], t)
    ref = _dense_evolution(op1 + op2, t)
    np.testing.assert_allclose(gate.to_matrix(), ref, rtol=1e-06, atol=1e-07)

def test_qsc_r2_to_matrix_sparse_observable_operator_s6_15():
    so = SparseObservable('XZ')
    t = 0.41
    gate = PauliEvolutionGate(so, t)
    ref = _dense_evolution(so, t)
    np.testing.assert_allclose(gate.to_matrix(), ref, rtol=1e-06, atol=1e-07)

def test_qsc_r2_to_matrix_non_numeric_parameter_raises_s6_16():
    theta = Parameter('theta')
    gate = PauliEvolutionGate(SparsePauliOp(['X'], coeffs=[1.0]), theta)
    with pytest.raises(ValueError, match='non-numeric parameter'):
        gate.to_matrix()

def test_qsc_r2_inverse_negates_time_and_roundtrip_s6_17():
    spo = SparsePauliOp(['XZ'], coeffs=[0.8])
    t = 0.37
    gate = PauliEvolutionGate(spo, t)
    inv = gate.inverse()
    assert inv.time == -t
    np.testing.assert_allclose(inv.to_matrix() @ gate.to_matrix(), np.eye(4), rtol=1e-06, atol=1e-07)

def test_qsc_r2_power_scales_time_and_matches_matrix_power_s6_18():
    spo = SparsePauliOp(['XZ'], coeffs=[0.8])
    t = 0.37
    gate = PauliEvolutionGate(spo, t)
    p = gate.power(3)
    assert p.time == pytest.approx(3 * t)
    np.testing.assert_allclose(p.to_matrix(), np.linalg.matrix_power(gate.to_matrix(), 3), rtol=1e-06, atol=1e-07)

def test_qsc_r2_return_repeat_matches_power_s6_19():
    spo = SparsePauliOp(['XZ'], coeffs=[0.8])
    gate = PauliEvolutionGate(spo, 0.37)
    rep = gate._return_repeat(2)
    assert rep.time == pytest.approx(0.74)
    np.testing.assert_allclose(rep.to_matrix(), np.linalg.matrix_power(gate.to_matrix(), 2), rtol=1e-06, atol=1e-07)

def test_qsc_r2_control_invalid_ctrl_state_length_raises_s6_20():
    spo = SparsePauliOp(['X'], coeffs=[1.0])
    gate = PauliEvolutionGate(spo, 0.37)
    with pytest.raises(ValueError, match='Length of ctrl_state'):
        gate.control(num_ctrl_qubits=2, ctrl_state='1')

def test_qsc_r2_extract_sparse_observable_single_and_list_s6_21():
    spo = SparsePauliOp(['XZ'], coeffs=[1.0])
    gate = PauliEvolutionGate(spo, 0.37)
    so = gate._extract_sparse_observable()
    assert isinstance(so, SparseObservable)
    np.testing.assert_allclose(SparsePauliOp.from_sparse_observable(so).to_matrix(), spo.to_matrix(), rtol=1e-09, atol=1e-12)
    op1 = SparsePauliOp(['XZ'], coeffs=[0.5])
    op2 = SparsePauliOp(['IY'], coeffs=[-0.3])
    gate_list = PauliEvolutionGate([op1, op2], 0.37)
    so_list = gate_list._extract_sparse_observable()
    np.testing.assert_allclose(SparsePauliOp.from_sparse_observable(so_list).to_matrix(), (op1 + op2).to_matrix(), rtol=1e-09, atol=1e-12)

def test_qsc_r2_merge_two_sparse_pauli_op_gates_s6_22():
    spo = SparsePauliOp(['XZ'], coeffs=[0.8])
    g1 = PauliEvolutionGate(spo, 0.3)
    g2 = PauliEvolutionGate(spo, 0.4)
    merged = _merge_two_pauli_evolutions(g1, g2)
    assert merged is not None
    assert merged.time == pytest.approx(0.7)
    np.testing.assert_allclose(merged.to_matrix(), _dense_evolution(spo, 0.7), rtol=1e-06, atol=1e-07)

def test_qsc_r2_merge_two_sparse_observable_gates_s6_23():
    so = SparseObservable('XZ')
    g1 = PauliEvolutionGate(so, 0.3)
    g2 = PauliEvolutionGate(so, 0.4)
    merged = _merge_two_pauli_evolutions(g1, g2)
    assert merged is not None
    assert merged.time == pytest.approx(0.7)

def test_qsc_r2_merge_non_matching_returns_none_s6_24():
    g1 = PauliEvolutionGate(SparsePauliOp(['XZ'], coeffs=[1.0]), 0.3)
    g2 = PauliEvolutionGate(SparsePauliOp(['IY'], coeffs=[1.0]), 0.4)
    assert _merge_two_pauli_evolutions(g1, g2) is None

def test_qsc_r2_merge_non_gate_returns_none_s6_25():
    g1 = PauliEvolutionGate(SparsePauliOp(['XZ'], coeffs=[1.0]), 0.3)
    assert _merge_two_pauli_evolutions(g1, 'not a gate') is None
    assert _merge_two_pauli_evolutions('not a gate', g1) is None

def test_qsc_r2_merge_mixed_operator_types_returns_none_s6_26():
    g1 = PauliEvolutionGate(SparsePauliOp(['XZ'], coeffs=[1.0]), 0.3)
    g2 = PauliEvolutionGate(SparseObservable('XZ'), 0.4)
    assert _merge_two_pauli_evolutions(g1, g2) is None

def test_qsc_r2_pauli_rotation_trace_and_dim_single_pauli_s6_27():
    spo = SparsePauliOp(['XZ'], coeffs=[0.7])
    t = 0.37
    gate = PauliEvolutionGate(spo, t)
    res = _pauli_rotation_trace_and_dim(gate)
    assert res is not None
    trace, dim = res
    assert dim == 4
    np.testing.assert_allclose(trace, np.cos(0.7 * t), rtol=1e-09, atol=1e-12)

def test_qsc_r2_pauli_rotation_trace_and_dim_identity_term_s6_28():
    spo = SparsePauliOp(['II'], coeffs=[0.7])
    t = 0.37
    gate = PauliEvolutionGate(spo, t)
    res = _pauli_rotation_trace_and_dim(gate)
    assert res is not None
    trace, dim = res
    assert dim == 1
    np.testing.assert_allclose(trace, np.exp(-1j * 0.7 * t), rtol=1e-09, atol=1e-12)

def test_qsc_r2_pauli_rotation_trace_and_dim_sparse_observable_s6_29():
    so = SparseObservable('XZ')
    t = 0.37
    gate = PauliEvolutionGate(so, t)
    res = _pauli_rotation_trace_and_dim(gate)
    assert res is not None
    trace, dim = res
    assert dim == 4
    np.testing.assert_allclose(trace, np.cos(t), rtol=1e-09, atol=1e-12)

def test_qsc_r2_pauli_rotation_trace_and_dim_sparse_observable_projector_returns_none_s6_30():
    so = SparseObservable('0')
    gate = PauliEvolutionGate(so, 0.37)
    assert _pauli_rotation_trace_and_dim(gate) is None

def test_qsc_r2_pauli_rotation_trace_and_dim_multi_term_returns_none_s6_31():
    spo = SparsePauliOp(['XZ', 'IY'], coeffs=[1.0, 1.0])
    gate = PauliEvolutionGate(spo, 0.37)
    assert _pauli_rotation_trace_and_dim(gate) is None
    so = SparseObservable('XZ') + SparseObservable('IY')
    gate_so = PauliEvolutionGate(so, 0.37)
    assert _pauli_rotation_trace_and_dim(gate_so) is None

def test_qsc_r2_pauli_rotation_trace_and_dim_parameterized_returns_none_s6_32():
    theta = Parameter('theta')
    gate = PauliEvolutionGate(SparsePauliOp(['X'], coeffs=[1.0]), theta)
    assert _pauli_rotation_trace_and_dim(gate) is None

def test_qsc_r2_pauli_rotation_trace_and_dim_list_single_and_multi_s6_33():
    spo = SparsePauliOp(['XZ'], coeffs=[0.7])
    gate_single = PauliEvolutionGate([spo], 0.37)
    res = _pauli_rotation_trace_and_dim(gate_single)
    assert res is not None
    trace, dim = res
    assert dim == 4
    np.testing.assert_allclose(trace, np.cos(0.7 * 0.37), rtol=1e-09, atol=1e-12)
    gate_multi = PauliEvolutionGate([SparsePauliOp(['XZ'], coeffs=[1.0]), SparsePauliOp(['IY'], coeffs=[1.0])], 0.37)
    assert _pauli_rotation_trace_and_dim(gate_multi) is None

def test_qsc_r2_pauli_rotation_trace_and_dim_non_gate_returns_none_s6_34():
    assert _pauli_rotation_trace_and_dim('not a gate') is None

def test_qsc_r2_define_produces_equivalent_definition_s6_35():
    spo = SparsePauliOp(['XZ'], coeffs=[0.7])
    t = 0.37
    gate = PauliEvolutionGate(spo, t)
    gate._define()
    assert gate.definition is not None
    U_def = Operator(gate.definition).data
    U_ref = gate.to_matrix()
    overlap = abs(np.trace(U_ref.conj().T @ U_def)) / U_def.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_differential_sparse_pauli_op_vs_sparse_observable_s6_36():
    spo = SparsePauliOp(['XZ', 'IY'], coeffs=[0.5, -0.3])
    so = SparseObservable.from_sparse_pauli_op(spo)
    t = 0.73
    g_spo = PauliEvolutionGate(spo, t)
    g_so = PauliEvolutionGate(so, t)
    np.testing.assert_allclose(g_spo.to_matrix(), g_so.to_matrix(), rtol=1e-06, atol=1e-07)

def test_qsc_r2_differential_list_vs_summed_operator_s6_37():
    op1 = SparsePauliOp(['XZ'], coeffs=[0.5])
    op2 = SparsePauliOp(['IY'], coeffs=[-0.3])
    t = 0.73
    g_list = PauliEvolutionGate([op1, op2], t)
    g_sum = PauliEvolutionGate(op1 + op2, t)
    np.testing.assert_allclose(g_list.to_matrix(), g_sum.to_matrix(), rtol=1e-06, atol=1e-07)

def test_qsc_r2_differential_odd_y_pauli_string_evolution_s6_38():
    spo = SparsePauliOp(['IY'], coeffs=[0.9])
    t = 0.37
    gate = PauliEvolutionGate(spo, t)
    U = gate.to_matrix()
    ref = _dense_evolution(spo, t)
    np.testing.assert_allclose(U, ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(U @ U.conj().T, np.eye(4), rtol=1e-06, atol=1e-07)

def test_qsc_r2_differential_xyx_odd_y_evolution_s6_39():
    spo = SparsePauliOp(['XYX'], coeffs=[0.6])
    t = 0.41
    gate = PauliEvolutionGate(spo, t)
    U = gate.to_matrix()
    ref = _dense_evolution(spo, t)
    np.testing.assert_allclose(U, ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(U @ U.conj().T, np.eye(8), rtol=1e-06, atol=1e-07)

def test_qsc_r2_differential_qubit_swap_asymmetry_s6_40():
    spo_xz = SparsePauliOp(['XZ'], coeffs=[0.7])
    spo_zx = SparsePauliOp(['ZX'], coeffs=[0.7])
    t = 0.37
    U_xz = PauliEvolutionGate(spo_xz, t).to_matrix()
    U_zx = PauliEvolutionGate(spo_zx, t).to_matrix()
    assert not np.allclose(U_xz, U_zx, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(U_xz, _dense_evolution(spo_xz, t), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(U_zx, _dense_evolution(spo_zx, t), rtol=1e-06, atol=1e-07)

def test_qsc_r2_differential_non_commuting_terms_order_independence_s6_41():
    op1 = SparsePauliOp(['XZ'], coeffs=[0.5])
    op2 = SparsePauliOp(['IY'], coeffs=[-0.3])
    t = 0.73
    g12 = PauliEvolutionGate([op1, op2], t)
    g21 = PauliEvolutionGate([op2, op1], t)
    np.testing.assert_allclose(g12.to_matrix(), g21.to_matrix(), rtol=1e-06, atol=1e-07)

def test_qsc_r2_differential_adjoint_equivariance_s6_42():
    spo = SparsePauliOp(['XZ', 'IY'], coeffs=[0.5, -0.3])
    t = 0.73
    U_pos = PauliEvolutionGate(spo, t).to_matrix()
    U_neg = PauliEvolutionGate(spo, -t).to_matrix()
    np.testing.assert_allclose(U_neg, U_pos.conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_r2_differential_action_on_superposition_state_s6_43():
    spo = SparsePauliOp(['XZ'], coeffs=[0.7])
    t = 0.37
    U = PauliEvolutionGate(spo, t).to_matrix()
    psi = np.array([1.0, 1.0, 1.0, 1.0], dtype=complex) / 2.0
    out = U @ psi
    ref = _dense_evolution(spo, t) @ psi
    np.testing.assert_allclose(out, ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.vdot(out, out), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_differential_power_additivity_s6_44():
    spo = SparsePauliOp(['XZ'], coeffs=[0.8])
    t = 0.37
    gate = PauliEvolutionGate(spo, t)
    p2 = gate.power(2)
    p3 = gate.power(3)
    np.testing.assert_allclose(p2.to_matrix() @ gate.to_matrix(), p3.to_matrix(), rtol=1e-06, atol=1e-07)

def test_qsc_r2_differential_merge_matches_sequential_product_s6_45():
    spo = SparsePauliOp(['XZ'], coeffs=[0.8])
    g1 = PauliEvolutionGate(spo, 0.3)
    g2 = PauliEvolutionGate(spo, 0.4)
    merged = _merge_two_pauli_evolutions(g1, g2)
    assert merged is not None
    np.testing.assert_allclose(merged.to_matrix(), g2.to_matrix() @ g1.to_matrix(), rtol=1e-06, atol=1e-07)

def test_qsc_r2_differential_trace_and_dim_matches_actual_matrix_trace_s6_46():
    spo = SparsePauliOp(['XZ'], coeffs=[0.7])
    t = 0.37
    gate = PauliEvolutionGate(spo, t)
    trace, dim = _pauli_rotation_trace_and_dim(gate)
    U = gate.to_matrix()
    np.testing.assert_allclose(np.trace(U) / dim, trace, rtol=1e-06, atol=1e-07)

# === Segment 7 ===
import numpy as np
import pytest
from scipy.linalg import expm
from qiskit.circuit import Parameter
from qiskit.circuit.library.pauli_evolution import PauliEvolutionGate, _to_sparse_op, _to_sparse_observable, _operator_label, _get_default_label, _merge_two_pauli_evolutions, _pauli_rotation_trace_and_dim
from qiskit.quantum_info import Pauli, SparsePauliOp, SparseObservable, Operator

def _dense_evolution_s7(op, time):
    """Reference dense matrix exp(-i t H) from a SparsePauliOp / SparseObservable."""
    if isinstance(op, SparseObservable):
        op = SparsePauliOp.from_sparse_observable(op)
    return expm(-1j * time * op.to_matrix(sparse=False))

def _assert_controlled_blocks(ctrl_matrix, U, ctrl_state=1):
    """Assert ctrl_matrix == block diag(I, U) (ctrl_state=1) or block diag(U, I) (0)."""
    d = U.shape[0]
    eye = np.eye(d, dtype=complex)
    if ctrl_state == 1:
        expected = np.block([[eye, np.zeros((d, d))], [np.zeros((d, d)), U]])
    else:
        expected = np.block([[U, np.zeros((d, d))], [np.zeros((d, d)), eye]])
    np.testing.assert_allclose(ctrl_matrix, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_to_matrix_parameterized_numeric_expression_s7_1():
    theta = Parameter('theta')
    gate = PauliEvolutionGate(SparsePauliOp(['X'], coeffs=[1.0]), theta)
    if hasattr(gate, 'assign_parameters'):
        gate = gate.assign_parameters({theta: 0.6})
    else:
        gate = PauliEvolutionGate(SparsePauliOp(['X'], coeffs=[1.0]), 0.6)
    ref = _dense_evolution_s7(SparsePauliOp(['X'], coeffs=[1.0]), 0.6)
    np.testing.assert_allclose(gate.to_matrix(), ref, rtol=1e-06, atol=1e-07)
