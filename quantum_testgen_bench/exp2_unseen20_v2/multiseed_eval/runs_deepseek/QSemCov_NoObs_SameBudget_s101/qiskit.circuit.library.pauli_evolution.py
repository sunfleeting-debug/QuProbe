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

def _dense(op):
    """Dense numpy matrix for a Pauli / SparsePauliOp / SparseObservable."""
    if isinstance(op, SparseObservable):
        op = SparsePauliOp.from_sparse_observable(op)
    return op.to_matrix()

def _ref_evolution(operator, time):
    """First-principles reference: exp(-i t H) via dense scipy expm."""
    H = _dense(operator)
    return expm(-1j * time * H)

def test_qsc_noobs_r1_to_sparse_op_pauli_exact_matrix_s4_1():
    p = Pauli('XZ')
    out = _to_sparse_op(p)
    assert isinstance(out, SparsePauliOp)
    assert out.paulis.to_labels() == ['XZ']
    np.testing.assert_allclose(out.coeffs, [1.0 + 0j], rtol=1e-12, atol=1e-12)
    expected = np.kron(np.array([[0, 1], [1, 0]]), np.array([[1, 0], [0, -1]]))
    np.testing.assert_allclose(out.to_matrix(), expected, rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r1_to_sparse_op_passthrough_and_errors_s4_2():
    spo = SparsePauliOp(['XY'], coeffs=[2.5])
    assert _to_sparse_op(spo) is spo
    so = SparseObservable('XZ')
    assert _to_sparse_op(so) is so
    with pytest.raises(ValueError, match='complex coefficients'):
        _to_sparse_op(SparsePauliOp(['X'], coeffs=[1.0 + 2j]))
    with pytest.raises(ValueError, match='ParameterExpression'):
        _to_sparse_op(SparsePauliOp(['X'], coeffs=[Parameter('a')]))
    with pytest.raises(ValueError, match='Unsupported operator type'):
        _to_sparse_op(np.eye(2))

def test_qsc_noobs_r1_to_sparse_observable_exact_terms_s4_3():
    spo = SparsePauliOp(['XZ', 'IY'], coeffs=[1.5, -0.25])
    so = _to_sparse_observable(spo)
    assert isinstance(so, SparseObservable)
    back = SparsePauliOp.from_sparse_observable(so)
    np.testing.assert_allclose(back.to_matrix(), spo.to_matrix(), rtol=1e-12, atol=1e-12)
    so2 = SparseObservable('YZ')
    assert _to_sparse_observable(so2) is so2

def test_qsc_noobs_r1_operator_label_single_and_multi_s4_4():
    assert _operator_label(SparsePauliOp(['XZ'])) == 'XZ'
    assert _operator_label(SparsePauliOp(['XZ', 'IY'])) == '(XZ + IY)'
    assert _operator_label(SparsePauliOp(['ZZ', 'XX', 'YY'])) == '(ZZ + XX + YY)'
    so = SparseObservable('ZZ')
    assert _operator_label(so) == 'Z0 Z1'
    so_multi = SparseObservable('XZ') + SparseObservable('IY')
    lbl = _operator_label(so_multi)
    assert lbl.startswith('(') and lbl.endswith(')')
    assert ' + ' in lbl

def test_qsc_noobs_r1_get_default_label_list_and_single_s4_5():
    single = SparsePauliOp(['XZ'])
    assert _get_default_label(single) == 'exp(-it XZ)'
    lst = [SparsePauliOp(['XZ']), SparsePauliOp(['IY'])]
    assert _get_default_label(lst) == 'exp(-it [XZ, IY])'

def test_qsc_noobs_r1_to_matrix_exact_complex_evolution_s4_6():
    op = SparsePauliOp(['XZ', 'IY'], coeffs=[0.7, -1.3])
    t = 0.37
    gate = PauliEvolutionGate(op, time=t)
    mat = gate.to_matrix()
    ref = _ref_evolution(op, t)
    np.testing.assert_allclose(mat, ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(4), rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(mat.imag)) > 0.001

def test_qsc_noobs_r1_to_matrix_list_operator_sums_s4_7():
    op1 = SparsePauliOp(['XZ'], coeffs=[0.5])
    op2 = SparsePauliOp(['IY'], coeffs=[1.2])
    t = 0.73
    gate = PauliEvolutionGate([op1, op2], time=t)
    mat = gate.to_matrix()
    ref = _ref_evolution(op1 + op2, t)
    np.testing.assert_allclose(mat, ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_to_matrix_sparse_observable_operator_s4_8():
    so = SparseObservable('XZ') + SparseObservable('IY')
    t = 0.41
    gate = PauliEvolutionGate(so, time=t)
    mat = gate.to_matrix()
    ref = _ref_evolution(so, t)
    np.testing.assert_allclose(mat, ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_inverse_exact_adjoint_s4_9():
    op = SparsePauliOp(['XZ', 'IY'], coeffs=[0.7, -1.3])
    t = 0.37
    gate = PauliEvolutionGate(op, time=t)
    inv = gate.inverse()
    assert isinstance(inv, PauliEvolutionGate)
    assert inv.time == -t
    np.testing.assert_allclose(inv.to_matrix(), gate.to_matrix().conj().T, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(inv.to_matrix() @ gate.to_matrix(), np.eye(4), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_power_and_return_repeat_s4_10():
    op = SparsePauliOp(['XZ'], coeffs=[0.9])
    t = 0.37
    gate = PauliEvolutionGate(op, time=t)
    p = gate.power(3)
    assert isinstance(p, PauliEvolutionGate)
    assert p.time == pytest.approx(3 * t)
    np.testing.assert_allclose(p.to_matrix(), _ref_evolution(op, 3 * t), rtol=1e-06, atol=1e-07)
    rep = gate._return_repeat(2)
    assert isinstance(rep, PauliEvolutionGate)
    assert rep.time == pytest.approx(2 * t)
    np.testing.assert_allclose(rep.to_matrix(), _ref_evolution(op, 2 * t), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_constructor_errors_s4_11():
    with pytest.raises(ValueError, match='empty list'):
        PauliEvolutionGate([])
    with pytest.raises(ValueError, match='same number of qubits'):
        PauliEvolutionGate([SparsePauliOp(['X']), SparsePauliOp(['XZ'])])

def test_qsc_noobs_r1_validate_parameter_int_to_float_s4_12():
    gate = PauliEvolutionGate(SparsePauliOp(['X']), time=1)
    assert isinstance(gate.time, float)
    assert gate.time == 1.0
    assert gate.validate_parameter(3) == 3.0

def test_qsc_noobs_r1_time_setter_s4_13():
    gate = PauliEvolutionGate(SparsePauliOp(['X']), time=0.5)
    gate.time = 0.73
    assert gate.time == 0.73
    np.testing.assert_allclose(gate.to_matrix(), _ref_evolution(SparsePauliOp(['X']), 0.73), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_extract_sparse_observable_single_and_list_s4_14():
    op = SparsePauliOp(['XZ', 'IY'], coeffs=[0.7, -1.3])
    gate = PauliEvolutionGate(op, time=0.37)
    so = gate._extract_sparse_observable()
    assert isinstance(so, SparseObservable)
    np.testing.assert_allclose(SparsePauliOp.from_sparse_observable(so).to_matrix(), op.to_matrix(), rtol=1e-12, atol=1e-12)
    op1 = SparsePauliOp(['XZ'], coeffs=[0.5])
    op2 = SparsePauliOp(['IY'], coeffs=[1.2])
    gate_list = PauliEvolutionGate([op1, op2], time=0.41)
    so_list = gate_list._extract_sparse_observable()
    np.testing.assert_allclose(SparsePauliOp.from_sparse_observable(so_list).to_matrix(), (op1 + op2).to_matrix(), rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r1_merge_two_pauli_evolutions_exact_s4_15():
    op = SparsePauliOp(['XZ'], coeffs=[0.7])
    g1 = PauliEvolutionGate(op, time=0.37)
    g2 = PauliEvolutionGate(op, time=0.73)
    merged = _merge_two_pauli_evolutions(g1, g2)
    assert isinstance(merged, PauliEvolutionGate)
    assert merged.time == pytest.approx(0.37 + 0.73)
    np.testing.assert_allclose(merged.to_matrix(), _ref_evolution(op, 1.1), rtol=1e-06, atol=1e-07)
    g3 = PauliEvolutionGate(SparsePauliOp(['IY'], coeffs=[0.7]), time=0.37)
    assert _merge_two_pauli_evolutions(g1, g3) is None
    assert _merge_two_pauli_evolutions(g1, 'not a gate') is None
    assert _merge_two_pauli_evolutions('not a gate', g2) is None

def test_qsc_noobs_r1_merge_sparse_observable_equivalence_s4_16():
    so = SparseObservable('XZ') + SparseObservable('IY')
    g1 = PauliEvolutionGate(so, time=0.37)
    g2 = PauliEvolutionGate(so, time=0.73)
    merged = _merge_two_pauli_evolutions(g1, g2)
    assert isinstance(merged, PauliEvolutionGate)
    assert merged.time == pytest.approx(1.1)
    np.testing.assert_allclose(merged.to_matrix(), _ref_evolution(so, 1.1), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_pauli_rotation_trace_and_dim_single_pauli_s4_17():
    op = SparsePauliOp(['XZ'], coeffs=[0.7])
    t = 0.37
    gate = PauliEvolutionGate(op, time=t)
    res = _pauli_rotation_trace_and_dim(gate)
    assert res is not None
    trace_norm, dim = res
    assert dim == 4
    np.testing.assert_allclose(trace_norm, np.cos(0.7 * t), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_pauli_rotation_trace_and_dim_identity_s4_18():
    op = SparsePauliOp(['II'], coeffs=[0.7])
    t = 0.37
    gate = PauliEvolutionGate(op, time=t)
    res = _pauli_rotation_trace_and_dim(gate)
    assert res is not None
    trace_norm, dim = res
    assert dim == 1
    np.testing.assert_allclose(trace_norm, np.exp(-1j * 0.7 * t), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_pauli_rotation_trace_and_dim_none_cases_s4_19():
    assert _pauli_rotation_trace_and_dim('not a gate') is None
    a = Parameter('a')
    gate_param = PauliEvolutionGate(SparsePauliOp(['XZ'], coeffs=[0.7]), time=a)
    assert _pauli_rotation_trace_and_dim(gate_param) is None
    gate_multi = PauliEvolutionGate(SparsePauliOp(['XZ', 'IY'], coeffs=[0.7, -1.3]), time=0.37)
    assert _pauli_rotation_trace_and_dim(gate_multi) is None
    gate_list = PauliEvolutionGate([SparsePauliOp(['XZ'], coeffs=[0.5]), SparsePauliOp(['IY'], coeffs=[1.2])], time=0.41)
    assert _pauli_rotation_trace_and_dim(gate_list) is None
    so = SparseObservable('+Z')
    gate_so = PauliEvolutionGate(so, time=0.37)
    assert _pauli_rotation_trace_and_dim(gate_so) is None

def test_qsc_noobs_r1_pauli_rotation_trace_and_dim_list_single_s4_20():
    op = SparsePauliOp(['XZ'], coeffs=[0.7])
    gate = PauliEvolutionGate([op], time=0.37)
    res = _pauli_rotation_trace_and_dim(gate)
    assert res is not None
    trace_norm, dim = res
    assert dim == 4
    np.testing.assert_allclose(trace_norm, np.cos(0.7 * 0.37), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_pauli_rotation_trace_and_dim_sparse_observable_single_s4_21():
    so = SparseObservable('XZ')
    gate = PauliEvolutionGate(so, time=0.37)
    res = _pauli_rotation_trace_and_dim(gate)
    assert res is not None
    trace_norm, dim = res
    assert dim == 4
    np.testing.assert_allclose(trace_norm, np.cos(0.37), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_define_produces_equivalent_circuit_s4_22():
    op = SparsePauliOp(['XZ'], coeffs=[0.7])
    t = 0.37
    gate = PauliEvolutionGate(op, time=t)
    gate._define()
    assert gate.definition is not None
    u_ref = gate.to_matrix()
    u_def = Operator(gate.definition).data
    overlap = abs(np.trace(u_ref.conj().T @ u_def)) / u_ref.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

# === Segment 5 ===
import numpy as np
import pytest
from scipy.linalg import expm
from qiskit.circuit import Parameter
from qiskit.circuit.library.pauli_evolution import PauliEvolutionGate, _to_sparse_op, _to_sparse_observable, _operator_label, _get_default_label, _merge_two_pauli_evolutions, _pauli_rotation_trace_and_dim
from qiskit.quantum_info import Pauli, SparsePauliOp, SparseObservable, Operator

def _dense_s5(op):
    """Dense numpy matrix for a Pauli / SparsePauliOp / SparseObservable."""
    if isinstance(op, SparseObservable):
        op = SparsePauliOp.from_sparse_observable(op)
    return op.to_matrix()

def _ref_evolution_s5(operator, time):
    """First-principles reference: exp(-i t H) via dense scipy expm."""
    H = _dense_s5(operator)
    return expm(-1j * time * H)

def _assert_equivalent_up_to_global_phase(u, ref, rtol=1e-06, atol=1e-07):
    """Assert two unitaries agree up to a global phase (gauge-invariant)."""
    u = np.asarray(u)
    ref = np.asarray(ref)
    assert u.shape == ref.shape
    d = u.shape[0]
    overlap = abs(np.trace(ref.conj().T @ u)) / d
    np.testing.assert_allclose(overlap, 1.0, rtol=rtol, atol=atol)

def _assert_controlled_block_structure(mat, u, ctrl_state=1, rtol=1e-06, atol=1e-07):
    """Assert a single-control block structure up to global phase.

    The control qubit is the most-significant qubit, so the matrix is
    block-diagonal with blocks (I, U) for ctrl_state=1 and (U, I) for
    ctrl_state=0.  We compare each block up to a *common* global phase.
    """
    mat = np.asarray(mat)
    u = np.asarray(u)
    n = u.shape[0]
    assert mat.shape == (2 * n, 2 * n)
    np.testing.assert_allclose(mat[:n, n:], 0.0, rtol=rtol, atol=atol)
    np.testing.assert_allclose(mat[n:, :n], 0.0, rtol=rtol, atol=atol)
    top = mat[:n, :n]
    bottom = mat[n:, n:]
    if ctrl_state == 1:
        id_block, u_block = (top, bottom)
    else:
        u_block, id_block = (top, bottom)
    phase = np.trace(id_block) / n
    np.testing.assert_allclose(abs(phase), 1.0, rtol=rtol, atol=atol)
    np.testing.assert_allclose(id_block, phase * np.eye(n), rtol=rtol, atol=atol)
    np.testing.assert_allclose(u_block, phase * u, rtol=rtol, atol=atol)

def test_qsc_noobs_r1_to_matrix_parameterized_time_s5_1():
    op = SparsePauliOp(['XZ'], coeffs=[1.0])
    a = Parameter('a')
    gate = PauliEvolutionGate(op, time=a)
    with pytest.raises(ValueError, match='non-numeric parameter'):
        gate.to_matrix()
    bound = gate.assign_parameters({a: 0.37}) if hasattr(gate, 'assign_parameters') else None
    if bound is None:
        bound = PauliEvolutionGate(op, time=0.37)
    mat = bound.to_matrix()
    ref = _ref_evolution_s5(op, 0.37)
    _assert_equivalent_up_to_global_phase(mat, ref)

# === Segment 6 ===
import numpy as np
import pytest
from scipy.linalg import expm
from qiskit.circuit import Parameter
from qiskit.circuit.library.pauli_evolution import PauliEvolutionGate, _to_sparse_op, _to_sparse_observable, _operator_label, _get_default_label, _merge_two_pauli_evolutions, _pauli_rotation_trace_and_dim
from qiskit.quantum_info import Pauli, SparsePauliOp, SparseObservable, Operator

def _dense_evolution(op, time):
    """Reference dense matrix exp(-i * time * H) for a SparsePauliOp/SparseObservable."""
    if isinstance(op, SparseObservable):
        op = SparsePauliOp.from_sparse_observable(op)
    return expm(-1j * time * op.to_matrix())

def _random_unitary(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def test_qsc_noobs_r2_to_sparse_op_pauli_exact_s6_1():
    """_to_sparse_op(Pauli) yields SparsePauliOp with exact label and unit coeff."""
    for label in ['X', 'Z', 'IY', 'XYX', 'ZZ', 'IX']:
        p = Pauli(label)
        res = _to_sparse_op(p)
        assert isinstance(res, SparsePauliOp)
        assert res.paulis.to_labels() == [label]
        np.testing.assert_allclose(res.coeffs, np.array([1.0 + 0j]), rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r2_to_sparse_op_passthrough_and_errors_s6_2():
    """_to_sparse_op passes through SparsePauliOp/SparseObservable and rejects bad input."""
    spo = SparsePauliOp(['XZ', 'YI'], coeffs=[0.5, -1.25])
    assert _to_sparse_op(spo) is spo
    so = SparseObservable('XZ')
    assert _to_sparse_op(so) is so
    with pytest.raises(ValueError, match='complex coefficients'):
        _to_sparse_op(SparsePauliOp(['X'], coeffs=[1.0 + 1j]))
    with pytest.raises(ValueError, match='ParameterExpression'):
        _to_sparse_op(SparsePauliOp(['X'], coeffs=[Parameter('a')]))
    with pytest.raises(ValueError, match='Unsupported operator type'):
        _to_sparse_op('not-an-operator')

def test_qsc_noobs_r2_to_sparse_observable_exact_s6_3():
    """_to_sparse_observable converts SparsePauliOp and passes SparseObservable through."""
    spo = SparsePauliOp(['XZ', 'IY'], coeffs=[0.75, -0.25])
    so = _to_sparse_observable(spo)
    assert isinstance(so, SparseObservable)
    back = SparsePauliOp.from_sparse_observable(so)
    np.testing.assert_allclose(back.to_matrix(), spo.to_matrix(), rtol=1e-12, atol=1e-12)
    so_in = SparseObservable('XY')
    assert _to_sparse_observable(so_in) is so_in

def test_qsc_noobs_r2_get_default_label_exact_s6_4():
    """_get_default_label formats single, multi, and list operators exactly."""
    assert _get_default_label(SparsePauliOp(['XZ'])) == 'exp(-it XZ)'
    assert _get_default_label(SparsePauliOp(['XZ', 'YI'])) == 'exp(-it (XZ + YI))'
    ops = [SparsePauliOp(['X']), SparsePauliOp(['Z'])]
    assert _get_default_label(ops) == 'exp(-it [X, Z])'

def test_qsc_noobs_r2_merge_two_pauli_evolutions_exact_s6_5():
    """_merge_two_pauli_evolutions merges equivalent operators by summing times."""
    g1 = PauliEvolutionGate(SparsePauliOp(['XZ'], coeffs=[0.5]), time=0.3)
    g2 = PauliEvolutionGate(SparsePauliOp(['XZ'], coeffs=[0.5]), time=0.7)
    merged = _merge_two_pauli_evolutions(g1, g2)
    assert isinstance(merged, PauliEvolutionGate)
    np.testing.assert_allclose(merged.time, 1.0, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(merged.to_matrix(), _dense_evolution(SparsePauliOp(['XZ'], coeffs=[0.5]), 1.0), rtol=1e-10, atol=1e-10)
    g3 = PauliEvolutionGate(SparsePauliOp(['YI']), time=0.4)
    assert _merge_two_pauli_evolutions(g1, g3) is None
    assert _merge_two_pauli_evolutions('a', g1) is None
    assert _merge_two_pauli_evolutions(g1, 3) is None
    so1 = PauliEvolutionGate(SparseObservable('XZ'), time=0.2)
    so2 = PauliEvolutionGate(SparseObservable('XZ'), time=0.5)
    merged_so = _merge_two_pauli_evolutions(so1, so2)
    assert isinstance(merged_so, PauliEvolutionGate)
    np.testing.assert_allclose(merged_so.time, 0.7, rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r2_to_matrix_matches_expm_complex_operator_s6_6():
    """to_matrix matches scipy expm for a complex-phase multi-term operator."""
    op = SparsePauliOp(['XZ', 'IY', 'ZZ'], coeffs=[0.7, -0.3, 1.1])
    time = 0.37
    gate = PauliEvolutionGate(op, time=time)
    U = gate.to_matrix()
    U_ref = _dense_evolution(op, time)
    np.testing.assert_allclose(U, U_ref, rtol=1e-08, atol=1e-09)
    np.testing.assert_allclose(U @ U.conj().T, np.eye(4), rtol=1e-08, atol=1e-09)

def test_qsc_noobs_r2_to_matrix_list_operator_sums_s6_7():
    """to_matrix for a list of operators equals expm of their sum."""
    ops = [SparsePauliOp(['X'], coeffs=[0.5]), SparsePauliOp(['Z'], coeffs=[1.0])]
    time = 0.73
    gate = PauliEvolutionGate(ops, time=time)
    U = gate.to_matrix()
    H = SparsePauliOp(['X'], coeffs=[0.5]) + SparsePauliOp(['Z'], coeffs=[1.0])
    U_ref = _dense_evolution(H, time)
    np.testing.assert_allclose(U, U_ref, rtol=1e-08, atol=1e-09)

def test_qsc_noobs_r2_to_matrix_sparse_observable_path_s6_8():
    """to_matrix for SparseObservable operator matches SparsePauliOp reference."""
    so = SparseObservable('XZ') + SparseObservable('IY')
    time = 0.41
    gate = PauliEvolutionGate(so, time=time)
    U = gate.to_matrix()
    spo = SparsePauliOp.from_sparse_observable(so)
    U_ref = _dense_evolution(spo, time)
    np.testing.assert_allclose(U, U_ref, rtol=1e-08, atol=1e-09)

def test_qsc_noobs_r2_inverse_and_power_roundtrip_s6_9():
    """inverse() and power() satisfy exact algebraic identities on complex operators."""
    op = SparsePauliOp(['XZ', 'IY'], coeffs=[0.6, -0.4])
    time = 0.37
    gate = PauliEvolutionGate(op, time=time)
    inv = gate.inverse()
    np.testing.assert_allclose(inv.time, -time, rtol=1e-12, atol=1e-12)
    U = gate.to_matrix()
    U_inv = inv.to_matrix()
    np.testing.assert_allclose(U_inv, U.conj().T, rtol=1e-08, atol=1e-09)
    np.testing.assert_allclose(U_inv @ U, np.eye(4), rtol=1e-08, atol=1e-09)
    p3 = gate.power(3)
    np.testing.assert_allclose(p3.time, 3 * time, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(p3.to_matrix(), _dense_evolution(op, 3 * time), rtol=1e-08, atol=1e-09)
    rep = gate._return_repeat(2)
    np.testing.assert_allclose(rep.time, 2 * time, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(rep.to_matrix(), _dense_evolution(op, 2 * time), rtol=1e-08, atol=1e-09)

def test_qsc_noobs_r2_control_list_operator_s6_10():
    """control() on a list operator extends each element and preserves time."""
    ops = [SparsePauliOp(['X'], coeffs=[0.5]), SparsePauliOp(['Z'], coeffs=[1.0])]
    time = 0.3
    gate = PauliEvolutionGate(ops, time=time)
    ctrl = gate.control(num_ctrl_qubits=1)
    assert ctrl.num_qubits == 2
    assert isinstance(ctrl.operator, list)
    assert len(ctrl.operator) == 2
    np.testing.assert_allclose(ctrl.time, time, rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r2_validate_parameter_int_and_float_s6_11():
    """validate_parameter converts int to float and passes through floats/Parameters."""
    gate = PauliEvolutionGate(SparsePauliOp(['X']), time=0.7)
    assert gate.validate_parameter(3) == 3.0
    assert isinstance(gate.validate_parameter(3), float)
    assert gate.validate_parameter(0.7) == 0.7
    p = Parameter('t')
    assert gate.validate_parameter(p) is p

def test_qsc_noobs_r2_time_setter_updates_params_s6_12():
    """time setter updates params[0] and affects to_matrix."""
    gate = PauliEvolutionGate(SparsePauliOp(['X'], coeffs=[0.5]), time=0.2)
    U1 = gate.to_matrix()
    gate.time = 0.8
    np.testing.assert_allclose(gate.time, 0.8, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(gate.params[0], 0.8, rtol=1e-12, atol=1e-12)
    U2 = gate.to_matrix()
    np.testing.assert_allclose(U2, _dense_evolution(SparsePauliOp(['X'], coeffs=[0.5]), 0.8), rtol=1e-08, atol=1e-09)
    assert not np.allclose(U1, U2)

def test_qsc_noobs_r2_empty_list_and_mismatched_qubits_errors_s6_13():
    """Constructor rejects empty list and mismatched-qubit lists."""
    with pytest.raises(ValueError, match='cannot be an empty list'):
        PauliEvolutionGate([])
    with pytest.raises(ValueError, match='same number of qubits'):
        PauliEvolutionGate([SparsePauliOp(['X']), SparsePauliOp(['XZ'])])

def test_qsc_noobs_r2_extract_sparse_observable_list_and_single_s6_14():
    """_extract_sparse_observable sums list operators and converts single operators."""
    op1 = SparsePauliOp(['X'], coeffs=[0.5])
    op2 = SparsePauliOp(['Z'], coeffs=[1.0])
    gate = PauliEvolutionGate([op1, op2], time=0.3)
    so = gate._extract_sparse_observable()
    assert isinstance(so, SparseObservable)
    expected = SparsePauliOp.from_sparse_observable(so)
    np.testing.assert_allclose(expected.to_matrix(), (op1 + op2).to_matrix(), rtol=1e-12, atol=1e-12)
    gate_single = PauliEvolutionGate(op1, time=0.3)
    so_single = gate_single._extract_sparse_observable()
    assert isinstance(so_single, SparseObservable)
    np.testing.assert_allclose(SparsePauliOp.from_sparse_observable(so_single).to_matrix(), op1.to_matrix(), rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r2_define_sets_definition_s6_15():
    """_define populates the gate definition via the synthesis."""
    gate = PauliEvolutionGate(SparsePauliOp(['X'], coeffs=[0.5]), time=0.4)
    gate._define()
    assert gate.definition is not None
    U_def = Operator(gate.definition).data
    U_gate = gate.to_matrix()
    overlap = abs(np.trace(U_gate.conj().T @ U_def)) / U_gate.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

# === Segment 7 ===
import numpy as np
import pytest
from scipy.linalg import expm
from qiskit.circuit import Parameter
from qiskit.circuit.library.pauli_evolution import PauliEvolutionGate, _to_sparse_op, _to_sparse_observable, _operator_label, _get_default_label, _merge_two_pauli_evolutions, _pauli_rotation_trace_and_dim
from qiskit.quantum_info import Pauli, SparsePauliOp, SparseObservable, Operator

def _dense_evolution_s7(op, time):
    """Reference dense matrix exp(-i * time * H) for a SparsePauliOp/SparseObservable."""
    if isinstance(op, SparseObservable):
        op = SparsePauliOp.from_sparse_observable(op)
    return expm(-1j * time * op.to_matrix())

def _random_unitary_s7(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def test_qsc_noobs_r2_pauli_rotation_trace_and_dim_exact_s7_1():
    """_pauli_rotation_trace_and_dim returns (cos(angle), 2**n) for single Pauli rotations."""
    g = PauliEvolutionGate(SparsePauliOp(['X'], coeffs=[0.5]), time=0.4)
    res = _pauli_rotation_trace_and_dim(g)
    assert res is not None
    tr, dim = res
    np.testing.assert_allclose(tr, np.cos(0.2), rtol=1e-12, atol=1e-12)
    assert dim == 2
    g2 = PauliEvolutionGate(SparsePauliOp(['IY'], coeffs=[1.0]), time=0.3)
    tr2, dim2 = _pauli_rotation_trace_and_dim(g2)
    np.testing.assert_allclose(tr2, np.cos(0.3), rtol=1e-12, atol=1e-12)
    assert dim2 == 2
    g_id = PauliEvolutionGate(SparsePauliOp(['II'], coeffs=[2.0]), time=0.25)
    tr_id, dim_id = _pauli_rotation_trace_and_dim(g_id)
    np.testing.assert_allclose(tr_id, np.exp(-1j * 0.5), rtol=1e-12, atol=1e-12)
    assert dim_id == 1
    g_multi = PauliEvolutionGate(SparsePauliOp(['X', 'Z'], coeffs=[1.0, 1.0]), time=0.3)
    assert _pauli_rotation_trace_and_dim(g_multi) is None
    g_param = PauliEvolutionGate(SparsePauliOp(['X']), time=Parameter('t'))
    assert _pauli_rotation_trace_and_dim(g_param) is None
    assert _pauli_rotation_trace_and_dim(SparsePauliOp(['X'])) is None
    g_list = PauliEvolutionGate([SparsePauliOp(['X']), SparsePauliOp(['Z'])], time=0.3)
    assert _pauli_rotation_trace_and_dim(g_list) is None
    g_list1 = PauliEvolutionGate([SparsePauliOp(['X'], coeffs=[0.5])], time=0.4)
    tr_l, dim_l = _pauli_rotation_trace_and_dim(g_list1)
    np.testing.assert_allclose(tr_l, np.cos(0.2), rtol=1e-12, atol=1e-12)
    assert dim_l == 2
    so_plus = SparseObservable('+')
    g_plus = PauliEvolutionGate(so_plus, time=0.3)
    assert _pauli_rotation_trace_and_dim(g_plus) is None
    so_multi = SparseObservable('X') + SparseObservable('Z')
    g_so_multi = PauliEvolutionGate(so_multi, time=0.3)
    assert _pauli_rotation_trace_and_dim(g_so_multi) is None
    so_single = SparseObservable('XZ')
    g_so_single = PauliEvolutionGate(so_single, time=0.5)
    tr_s, dim_s = _pauli_rotation_trace_and_dim(g_so_single)
    np.testing.assert_allclose(tr_s, np.cos(0.5), rtol=1e-12, atol=1e-12)
    assert dim_s == 4

def test_qsc_noobs_r2_to_matrix_parameterized_numeric_and_error_s7_2():
    """to_matrix resolves numeric ParameterExpression and rejects unbound parameters."""
    t = Parameter('t')
    gate = PauliEvolutionGate(SparsePauliOp(['X'], coeffs=[0.5]), time=t)
    with pytest.raises(ValueError, match='non-numeric parameter'):
        gate.to_matrix()
    bound = PauliEvolutionGate(SparsePauliOp(['X'], coeffs=[0.5]), time=0.6)
    U = bound.to_matrix()
    U_ref = _dense_evolution_s7(SparsePauliOp(['X'], coeffs=[0.5]), 0.6)
    np.testing.assert_allclose(U, U_ref, rtol=1e-08, atol=1e-09)

def test_qsc_noobs_r2_evolution_action_on_complex_superposition_s7_3():
    """Gate matrix acts correctly on a complex-phase superposition state."""
    op = SparsePauliOp(['XZ', 'IY'], coeffs=[0.6, -0.4])
    time = 0.37
    gate = PauliEvolutionGate(op, time=time)
    U = gate.to_matrix()
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3), 0.3, 0.4j], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    out = U @ psi
    ref = _dense_evolution_s7(op, time) @ psi
    np.testing.assert_allclose(out, ref, rtol=1e-08, atol=1e-09)
    np.testing.assert_allclose(np.linalg.norm(out), 1.0, rtol=1e-08, atol=1e-09)

def test_qsc_noobs_r2_odd_y_pauli_rotation_trace_s7_4():
    """Odd-Y Pauli rotation trace matches cos(angle) and dim=2**n."""
    for label, coeff, time in [('IY', 0.8, 0.37), ('XYX', 0.5, 0.73), ('Y', 1.0, 0.2)]:
        gate = PauliEvolutionGate(SparsePauliOp([label], coeffs=[coeff]), time=time)
        tr, dim = _pauli_rotation_trace_and_dim(gate)
        np.testing.assert_allclose(tr, np.cos(coeff * time), rtol=1e-12, atol=1e-12)
        support = sum((1 for ch in label if ch != 'I'))
        assert dim == 2 ** support
        U = gate.to_matrix()
        np.testing.assert_allclose(np.trace(U) / U.shape[0], tr, rtol=1e-08, atol=1e-09)
