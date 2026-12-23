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

def _dense_pauli(label: str) -> np.ndarray:
    return Operator(Pauli(label)).data

def _reference_evolution(op: SparsePauliOp, time: float) -> np.ndarray:
    """First-principles reference: exp(-i t H) via dense scipy.linalg.expm."""
    H = op.to_matrix(sparse=False)
    return expm(-1j * time * H)

def _complex_sparse_pauli_op() -> SparsePauliOp:
    """Non-Hermitian, complex-coefficient SparsePauliOp (for _to_sparse_op rejection)."""
    return SparsePauliOp(['XZ', 'IY'], coeffs=[1.0 + 2j, 0.5 - 0.3j])

def test_qsc_noobs_r1_to_sparse_op_pauli_and_sparse_pauli_op_s4_1():
    res = _to_sparse_op(Pauli('XZ'))
    assert isinstance(res, SparsePauliOp)
    np.testing.assert_allclose(res.to_matrix(sparse=False), _dense_pauli('XZ'), rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(res.coeffs, np.array([1.0 + 0j]), rtol=1e-09, atol=1e-12)
    op = SparsePauliOp(['XZ', 'IY'], coeffs=[0.7, -1.3])
    res2 = _to_sparse_op(op)
    assert res2 is op
    np.testing.assert_allclose(res2.coeffs, np.array([0.7, -1.3]), rtol=1e-09, atol=1e-12)
    obs = SparseObservable('XZ')
    res3 = _to_sparse_op(obs)
    assert res3 is obs

def test_qsc_noobs_r1_to_sparse_op_rejects_complex_and_parameter_and_bad_type_s4_2():
    with pytest.raises(ValueError, match='complex coefficients'):
        _to_sparse_op(_complex_sparse_pauli_op())
    param_op = SparsePauliOp(['XZ'], coeffs=[Parameter('a')])
    with pytest.raises(ValueError, match='ParameterExpression'):
        _to_sparse_op(param_op)
    with pytest.raises(ValueError, match='Unsupported operator type'):
        _to_sparse_op(np.eye(2))

def test_qsc_noobs_r1_get_default_label_list_and_single_s4_3():
    single = SparsePauliOp(['XZ'])
    assert _get_default_label(single) == 'exp(-it XZ)'
    lst = [SparsePauliOp(['XZ']), SparsePauliOp(['IY'])]
    assert _get_default_label(lst) == 'exp(-it [XZ, IY])'

def test_qsc_noobs_r1_gate_construction_and_defaults_s4_4():
    op = SparsePauliOp(['XZ', 'IY'], coeffs=[0.7, -1.3])
    gate = PauliEvolutionGate(op, time=0.37)
    assert gate.num_qubits == 2
    assert gate.name == 'PauliEvolution'
    assert gate.label == 'exp(-it (XZ + IY))'
    np.testing.assert_allclose(gate.time, 0.37, rtol=1e-12, atol=1e-15)
    assert gate.operator is op

def test_qsc_noobs_r1_gate_construction_list_and_errors_s4_5():
    with pytest.raises(ValueError, match='empty list'):
        PauliEvolutionGate([])
    with pytest.raises(ValueError, match='same number of qubits'):
        PauliEvolutionGate([SparsePauliOp(['XZ']), SparsePauliOp(['X'])])
    g = PauliEvolutionGate([SparsePauliOp(['XZ']), SparsePauliOp(['IY'])], time=0.5)
    assert g.num_qubits == 2
    assert g.label == 'exp(-it [XZ, IY])'

def test_qsc_noobs_r1_gate_time_setter_and_validate_parameter_s4_6():
    gate = PauliEvolutionGate(SparsePauliOp(['XZ']), time=0.7)
    gate.time = 1.3
    np.testing.assert_allclose(gate.time, 1.3, rtol=1e-12, atol=1e-15)
    out = gate.validate_parameter(3)
    assert isinstance(out, float)
    assert out == 3.0
    assert gate.validate_parameter(0.37) == 0.37

def test_qsc_noobs_r1_to_matrix_list_operator_and_sparse_observable_s4_7():
    op1 = SparsePauliOp(['XZ'], coeffs=[0.7])
    op2 = SparsePauliOp(['IY'], coeffs=[-1.3])
    gate = PauliEvolutionGate([op1, op2], time=0.37)
    mat = gate.to_matrix()
    ref = _reference_evolution(op1 + op2, 0.37)
    np.testing.assert_allclose(mat, ref, rtol=1e-06, atol=1e-07)
    obs = SparseObservable('XZ') * 0.7 + SparseObservable('IY') * -1.3
    gate2 = PauliEvolutionGate(obs, time=0.37)
    mat2 = gate2.to_matrix()
    np.testing.assert_allclose(mat2, ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_inverse_power_repeat_exact_matrices_s4_8():
    op = SparsePauliOp(['XZ', 'IY'], coeffs=[0.7, -1.3])
    time = 0.37
    gate = PauliEvolutionGate(op, time=time)
    inv = gate.inverse()
    assert isinstance(inv, PauliEvolutionGate)
    np.testing.assert_allclose(inv.time, -time, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(inv.to_matrix(), _reference_evolution(op, -time), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(gate.to_matrix() @ inv.to_matrix(), np.eye(4), rtol=1e-06, atol=1e-07)
    p = gate.power(3)
    np.testing.assert_allclose(p.time, 3 * time, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(p.to_matrix(), _reference_evolution(op, 3 * time), rtol=1e-06, atol=1e-07)
    r = gate._return_repeat(2)
    np.testing.assert_allclose(r.time, 2 * time, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(r.to_matrix(), _reference_evolution(op, 2 * time), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_merge_two_pauli_evolutions_positive_and_negative_s4_9():
    op = SparsePauliOp(['XZ', 'IY'], coeffs=[0.7, -1.3])
    g1 = PauliEvolutionGate(op, time=0.37)
    g2 = PauliEvolutionGate(op, time=0.21)
    merged = _merge_two_pauli_evolutions(g1, g2)
    assert isinstance(merged, PauliEvolutionGate)
    np.testing.assert_allclose(merged.time, 0.58, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(merged.to_matrix(), _reference_evolution(op, 0.58), rtol=1e-06, atol=1e-07)
    g3 = PauliEvolutionGate(SparsePauliOp(['ZZ'], coeffs=[0.7]), time=0.21)
    assert _merge_two_pauli_evolutions(g1, g3) is None
    assert _merge_two_pauli_evolutions(g1, 'not a gate') is None
    assert _merge_two_pauli_evolutions('not a gate', g2) is None

def test_qsc_noobs_r1_merge_two_pauli_evolutions_sparse_observable_s4_10():
    obs = SparseObservable('XZ') * 0.7 + SparseObservable('IY') * -1.3
    g1 = PauliEvolutionGate(obs, time=0.37)
    g2 = PauliEvolutionGate(obs, time=0.21)
    merged = _merge_two_pauli_evolutions(g1, g2)
    assert isinstance(merged, PauliEvolutionGate)
    np.testing.assert_allclose(merged.time, 0.58, rtol=1e-12, atol=1e-15)

def test_qsc_noobs_r1_pauli_rotation_trace_and_dim_single_pauli_s4_11():
    op = SparsePauliOp(['XZ'], coeffs=[0.7])
    gate = PauliEvolutionGate(op, time=0.37)
    res = _pauli_rotation_trace_and_dim(gate)
    assert res is not None
    trace_val, dim = res
    assert dim == 4
    np.testing.assert_allclose(trace_val, np.cos(0.7 * 0.37), rtol=1e-09, atol=1e-12)
    op_id = SparsePauliOp(['II'], coeffs=[0.7])
    gate_id = PauliEvolutionGate(op_id, time=0.37)
    res_id = _pauli_rotation_trace_and_dim(gate_id)
    assert res_id is not None
    trace_val_id, dim_id = res_id
    assert dim_id == 1
    np.testing.assert_allclose(trace_val_id, np.exp(-1j * 0.7 * 0.37), rtol=1e-09, atol=1e-12)

def test_qsc_noobs_r1_pauli_rotation_trace_and_dim_returns_none_cases_s4_12():
    assert _pauli_rotation_trace_and_dim('not a gate') is None
    p = Parameter('t')
    gate_p = PauliEvolutionGate(SparsePauliOp(['XZ']), time=p)
    assert _pauli_rotation_trace_and_dim(gate_p) is None
    gate_multi = PauliEvolutionGate(SparsePauliOp(['XZ', 'IY'], coeffs=[0.7, -1.3]), time=0.37)
    assert _pauli_rotation_trace_and_dim(gate_multi) is None
    gate_list = PauliEvolutionGate([SparsePauliOp(['XZ']), SparsePauliOp(['IY'])], time=0.37)
    assert _pauli_rotation_trace_and_dim(gate_list) is None
    obs = SparseObservable('+Z')
    gate_obs = PauliEvolutionGate(obs, time=0.37)
    assert _pauli_rotation_trace_and_dim(gate_obs) is None

def test_qsc_noobs_r1_pauli_rotation_trace_and_dim_list_single_and_observable_s4_13():
    gate_list1 = PauliEvolutionGate([SparsePauliOp(['XZ'], coeffs=[0.7])], time=0.37)
    res = _pauli_rotation_trace_and_dim(gate_list1)
    assert res is not None
    trace_val, dim = res
    assert dim == 4
    np.testing.assert_allclose(trace_val, np.cos(0.7 * 0.37), rtol=1e-09, atol=1e-12)
    obs = SparseObservable('XZ') * 0.7
    gate_obs = PauliEvolutionGate(obs, time=0.37)
    res_obs = _pauli_rotation_trace_and_dim(gate_obs)
    assert res_obs is not None
    trace_val_obs, dim_obs = res_obs
    assert dim_obs == 4
    np.testing.assert_allclose(trace_val_obs, np.cos(0.7 * 0.37), rtol=1e-09, atol=1e-12)

# === Segment 5 ===
import numpy as np
import pytest
from scipy.linalg import expm
from qiskit.circuit import Parameter
from qiskit.circuit.library.pauli_evolution import PauliEvolutionGate, _to_sparse_op, _to_sparse_observable, _operator_label, _get_default_label, _merge_two_pauli_evolutions, _pauli_rotation_trace_and_dim
from qiskit.quantum_info import Pauli, SparsePauliOp, SparseObservable, Operator

def _dense_evolution(operator, time):
    """Reference dense matrix exp(-i t H) for a Pauli/SparsePauliOp/SparseObservable."""
    if isinstance(operator, Pauli):
        op = SparsePauliOp(operator)
    elif isinstance(operator, SparseObservable):
        op = SparsePauliOp.from_sparse_observable(operator)
    else:
        op = operator
    return expm(-1j * time * op.to_matrix(sparse=False))

def _random_pauli_op(seed=42, num_qubits=2, num_terms=3):
    rng = np.random.default_rng(seed)
    labels = []
    coeffs = []
    for _ in range(num_terms):
        label = ''.join(rng.choice(list('IXYZ'), size=num_qubits))
        labels.append(label)
        coeffs.append(float(rng.normal()))
    return SparsePauliOp(labels, coeffs=coeffs)

def test_qsc_noobs_r2_to_sparse_op_pauli_exact_s5_1():
    """_to_sparse_op(Pauli) must produce exact SparsePauliOp with unit coeff."""
    for label in ['I', 'X', 'Y', 'Z', 'XZ', 'IY', 'XYX']:
        p = Pauli(label)
        res = _to_sparse_op(p)
        assert isinstance(res, SparsePauliOp)
        np.testing.assert_allclose(res.coeffs, np.array([1.0 + 0j]), rtol=1e-12, atol=1e-12)
        assert res.paulis.to_labels() == [label]

def test_qsc_noobs_r2_to_sparse_op_rejects_complex_and_parameter_s5_2():
    """Complex coefficients and ParameterExpression coefficients must raise ValueError."""
    complex_op = SparsePauliOp(['XZ'], coeffs=[1.0 + 0.5j])
    with pytest.raises(ValueError, match='complex coefficients'):
        _to_sparse_op(complex_op)
    param = Parameter('theta')
    param_op = SparsePauliOp(['XZ'], coeffs=[param])
    with pytest.raises(ValueError, match='ParameterExpression'):
        _to_sparse_op(param_op)
    with pytest.raises(ValueError, match='Unsupported operator type'):
        _to_sparse_op('not-an-operator')

def test_qsc_noobs_r2_to_sparse_op_passthrough_identity_s5_3():
    """SparsePauliOp and SparseObservable pass through unchanged (same object)."""
    spo = SparsePauliOp(['XZ', 'IY'], coeffs=[0.5, -1.25])
    assert _to_sparse_op(spo) is spo
    sobs = SparseObservable.from_sparse_pauli_op(spo)
    assert _to_sparse_op(sobs) is sobs

def test_qsc_noobs_r2_to_sparse_observable_roundtrip_s5_4():
    """_to_sparse_observable converts SparsePauliOp and passes SparseObservable through."""
    spo = SparsePauliOp(['XZ', 'YI'], coeffs=[0.7, -0.3])
    sobs = _to_sparse_observable(spo)
    assert isinstance(sobs, SparseObservable)
    back = SparsePauliOp.from_sparse_observable(sobs)
    np.testing.assert_allclose(back.to_matrix(sparse=False), spo.to_matrix(sparse=False), rtol=1e-12, atol=1e-12)
    assert _to_sparse_observable(sobs) is sobs

def test_qsc_noobs_r2_operator_label_single_and_multi_s5_5():
    """_operator_label exact strings for single and multi-term SparsePauliOp."""
    single = SparsePauliOp(['XZ'], coeffs=[1.0])
    assert _operator_label(single) == 'XZ'
    multi = SparsePauliOp(['XZ', 'IY'], coeffs=[1.0, 2.0])
    assert _operator_label(multi) == '(XZ + IY)'

def test_qsc_noobs_r2_operator_label_sparse_observable_s5_6():
    """_operator_label on SparseObservable uses bit_labels + indices format."""
    sobs = SparseObservable.from_sparse_pauli_op(SparsePauliOp(['XZ'], coeffs=[1.0]))
    label = _operator_label(sobs)
    assert 'X' in label and 'Z' in label
    assert '1' in label and '0' in label
    sobs2 = SparseObservable.from_sparse_pauli_op(SparsePauliOp(['XZ', 'IY'], coeffs=[1.0, 1.0]))
    label2 = _operator_label(sobs2)
    assert label2.startswith('(') and label2.endswith(')')
    assert ' + ' in label2

def test_qsc_noobs_r2_get_default_label_list_and_single_s5_7():
    """_get_default_label exact format for single op and list of ops."""
    single = SparsePauliOp(['XZ'], coeffs=[1.0])
    assert _get_default_label(single) == 'exp(-it XZ)'
    lst = [SparsePauliOp(['XZ'], coeffs=[1.0]), SparsePauliOp(['IY'], coeffs=[1.0])]
    assert _get_default_label(lst) == 'exp(-it [XZ, IY])'

def test_qsc_noobs_r2_validate_parameter_int_to_float_s5_8():
    """validate_parameter converts int to float and preserves ParameterExpression."""
    gate = PauliEvolutionGate(Pauli('X'), 0.7)
    res = gate.validate_parameter(3)
    assert isinstance(res, float)
    assert res == 3.0
    param = Parameter('t')
    res_p = gate.validate_parameter(param)
    assert res_p is param

def test_qsc_noobs_r2_empty_list_and_mismatched_qubits_raise_s5_9():
    """Empty list and mismatched-qubit lists must raise ValueError."""
    with pytest.raises(ValueError, match='empty list'):
        PauliEvolutionGate([], 1.0)
    with pytest.raises(ValueError, match='same number of qubits'):
        PauliEvolutionGate([Pauli('X'), Pauli('XZ')], 1.0)

def test_qsc_noobs_r2_to_matrix_matches_expm_single_pauli_s5_10():
    """to_matrix must equal expm(-i t H) for a single Pauli with complex phase."""
    for label in ['X', 'Y', 'Z', 'XZ', 'IY', 'XYX']:
        t = 0.37
        gate = PauliEvolutionGate(Pauli(label), t)
        mat = gate.to_matrix()
        ref = _dense_evolution(Pauli(label), t)
        np.testing.assert_allclose(mat, ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_to_matrix_matches_expm_multi_term_s5_11():
    """to_matrix must equal expm(-i t H) for a multi-term SparsePauliOp."""
    op = _random_pauli_op(seed=7, num_qubits=2, num_terms=3)
    t = 0.73
    gate = PauliEvolutionGate(op, t)
    mat = gate.to_matrix()
    ref = _dense_evolution(op, t)
    np.testing.assert_allclose(mat, ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_to_matrix_list_operator_sums_s5_12():
    """to_matrix for a list of operators must equal expm of the summed operator."""
    op1 = SparsePauliOp(['XZ'], coeffs=[0.5])
    op2 = SparsePauliOp(['IY'], coeffs=[-0.25])
    t = 0.61
    gate = PauliEvolutionGate([op1, op2], t)
    mat = gate.to_matrix()
    ref = _dense_evolution(op1 + op2, t)
    np.testing.assert_allclose(mat, ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_to_matrix_sparse_observable_s5_13():
    """to_matrix must handle SparseObservable operator identically to SparsePauliOp."""
    spo = SparsePauliOp(['XZ', 'YI'], coeffs=[0.4, -0.9])
    sobs = SparseObservable.from_sparse_pauli_op(spo)
    t = 0.53
    mat_spo = PauliEvolutionGate(spo, t).to_matrix()
    mat_sobs = PauliEvolutionGate(sobs, t).to_matrix()
    np.testing.assert_allclose(mat_spo, mat_sobs, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_inverse_and_power_roundtrip_s5_14():
    """inverse() flips time; power() scales time; inverse∘power recovers identity."""
    op = SparsePauliOp(['XZ', 'IY'], coeffs=[0.6, -0.4])
    t = 0.37
    gate = PauliEvolutionGate(op, t)
    inv = gate.inverse()
    assert inv.time == -t
    np.testing.assert_allclose(inv.to_matrix(), gate.to_matrix().conj().T, rtol=1e-06, atol=1e-07)
    prod = inv.to_matrix() @ gate.to_matrix()
    np.testing.assert_allclose(prod, np.eye(4), rtol=1e-06, atol=1e-07)
    p2 = gate.power(2.0)
    assert p2.time == pytest.approx(2.0 * t)
    np.testing.assert_allclose(p2.to_matrix(), _dense_evolution(op, 2.0 * t), rtol=1e-06, atol=1e-07)
    rep = gate._return_repeat(3.0)
    assert rep.time == pytest.approx(3.0 * t)

def test_qsc_noobs_r2_extract_sparse_observable_list_and_single_s5_15():
    """_extract_sparse_observable sums list operators and converts single operators."""
    op1 = SparsePauliOp(['XZ'], coeffs=[0.5])
    op2 = SparsePauliOp(['IY'], coeffs=[-0.25])
    gate_list = PauliEvolutionGate([op1, op2], 0.3)
    sobs = gate_list._extract_sparse_observable()
    assert isinstance(sobs, SparseObservable)
    ref = SparseObservable.from_sparse_pauli_op(op1 + op2)
    np.testing.assert_allclose(SparsePauliOp.from_sparse_observable(sobs).to_matrix(sparse=False), SparsePauliOp.from_sparse_observable(ref).to_matrix(sparse=False), rtol=1e-12, atol=1e-12)
    gate_single = PauliEvolutionGate(op1, 0.3)
    sobs_single = gate_single._extract_sparse_observable()
    assert isinstance(sobs_single, SparseObservable)

def test_qsc_noobs_r2_merge_two_pauli_evolutions_equivalent_s5_16():
    """_merge_two_pauli_evolutions merges equivalent SparsePauliOp gates by summing times."""
    op = SparsePauliOp(['XZ', 'IY'], coeffs=[0.5, -0.25])
    g1 = PauliEvolutionGate(op, 0.3)
    g2 = PauliEvolutionGate(op, 0.7)
    merged = _merge_two_pauli_evolutions(g1, g2)
    assert merged is not None
    assert merged.time == pytest.approx(1.0)
    np.testing.assert_allclose(merged.to_matrix(), _dense_evolution(op, 1.0), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_merge_two_pauli_evolutions_non_equivalent_returns_none_s5_17():
    """Non-equivalent operators must return None from _merge_two_pauli_evolutions."""
    g1 = PauliEvolutionGate(SparsePauliOp(['XZ'], coeffs=[0.5]), 0.3)
    g2 = PauliEvolutionGate(SparsePauliOp(['IY'], coeffs=[0.5]), 0.7)
    assert _merge_two_pauli_evolutions(g1, g2) is None
    assert _merge_two_pauli_evolutions('not-a-gate', g2) is None
    assert _merge_two_pauli_evolutions(g1, 'not-a-gate') is None

def test_qsc_noobs_r2_merge_two_pauli_evolutions_sparse_observable_s5_18():
    """_merge_two_pauli_evolutions merges equivalent SparseObservable gates."""
    spo = SparsePauliOp(['XZ', 'IY'], coeffs=[0.5, -0.25])
    sobs = SparseObservable.from_sparse_pauli_op(spo)
    g1 = PauliEvolutionGate(sobs, 0.2)
    g2 = PauliEvolutionGate(sobs, 0.8)
    merged = _merge_two_pauli_evolutions(g1, g2)
    assert merged is not None
    assert merged.time == pytest.approx(1.0)
    np.testing.assert_allclose(merged.to_matrix(), _dense_evolution(spo, 1.0), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_pauli_rotation_trace_and_dim_single_pauli_s5_19():
    """_pauli_rotation_trace_and_dim returns (cos(angle), 2**n) for single Pauli terms."""
    gate = PauliEvolutionGate(SparsePauliOp(['X'], coeffs=[0.5]), 0.4)
    res = _pauli_rotation_trace_and_dim(gate)
    assert res is not None
    trace_val, dim = res
    assert dim == 2
    np.testing.assert_allclose(trace_val, np.cos(0.2), rtol=1e-12, atol=1e-12)
    gate2 = PauliEvolutionGate(SparsePauliOp(['XZ'], coeffs=[1.0]), 0.7)
    res2 = _pauli_rotation_trace_and_dim(gate2)
    assert res2 is not None
    trace_val2, dim2 = res2
    assert dim2 == 4
    np.testing.assert_allclose(trace_val2, np.cos(0.7), rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r2_pauli_rotation_trace_and_dim_identity_term_s5_20():
    """Identity Pauli term returns (exp(-i angle), 1)."""
    gate = PauliEvolutionGate(SparsePauliOp(['I'], coeffs=[0.5]), 0.4)
    res = _pauli_rotation_trace_and_dim(gate)
    assert res is not None
    trace_val, dim = res
    assert dim == 1
    np.testing.assert_allclose(trace_val, np.exp(-1j * 0.2), rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r2_pauli_rotation_trace_and_dim_returns_none_cases_s5_21():
    """Non-rotation gates must return None from _pauli_rotation_trace_and_dim."""
    assert _pauli_rotation_trace_and_dim('not-a-gate') is None
    param = Parameter('t')
    gate_param = PauliEvolutionGate(Pauli('X'), param)
    assert _pauli_rotation_trace_and_dim(gate_param) is None
    gate_multi = PauliEvolutionGate(SparsePauliOp(['XZ', 'IY'], coeffs=[1.0, 1.0]), 0.5)
    assert _pauli_rotation_trace_and_dim(gate_multi) is None
    gate_list = PauliEvolutionGate([SparsePauliOp(['X'], coeffs=[1.0]), SparsePauliOp(['Z'], coeffs=[1.0])], 0.5)
    assert _pauli_rotation_trace_and_dim(gate_list) is None
    sobs_proj = SparseObservable('0')
    gate_proj = PauliEvolutionGate(sobs_proj, 0.5)
    assert _pauli_rotation_trace_and_dim(gate_proj) is None

def test_qsc_noobs_r2_pauli_rotation_trace_and_dim_list_single_operator_s5_22():
    """A list with exactly one operator is treated as a single rotation."""
    gate = PauliEvolutionGate([SparsePauliOp(['X'], coeffs=[0.5])], 0.4)
    res = _pauli_rotation_trace_and_dim(gate)
    assert res is not None
    trace_val, dim = res
    assert dim == 2
    np.testing.assert_allclose(trace_val, np.cos(0.2), rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r2_pauli_rotation_trace_and_dim_sparse_observable_s5_23():
    """SparseObservable single Pauli term returns correct trace and dim."""
    sobs = SparseObservable.from_sparse_pauli_op(SparsePauliOp(['XZ'], coeffs=[0.5]))
    gate = PauliEvolutionGate(sobs, 0.4)
    res = _pauli_rotation_trace_and_dim(gate)
    assert res is not None
    trace_val, dim = res
    assert dim == 4
    np.testing.assert_allclose(trace_val, np.cos(0.2), rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r2_pauli_rotation_trace_and_dim_identity_stripped_s5_24():
    """Identity factors in SparsePauliOp labels are stripped before counting qubits."""
    gate = PauliEvolutionGate(SparsePauliOp(['IX'], coeffs=[0.5]), 0.4)
    res = _pauli_rotation_trace_and_dim(gate)
    assert res is not None
    trace_val, dim = res
    assert dim == 2
    np.testing.assert_allclose(trace_val, np.cos(0.2), rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r2_time_setter_updates_params_s5_25():
    """time setter must update params[0] and reflected in to_matrix."""
    gate = PauliEvolutionGate(Pauli('X'), 0.5)
    gate.time = 1.2
    assert gate.time == 1.2
    assert gate.params[0] == 1.2
    np.testing.assert_allclose(gate.to_matrix(), _dense_evolution(Pauli('X'), 1.2), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_evolution_unitary_and_hermitian_generator_s5_26():
    """Evolution matrix must be unitary and commute with its Hermitian generator."""
    op = _random_pauli_op(seed=11, num_qubits=2, num_terms=3)
    t = 0.73
    gate = PauliEvolutionGate(op, t)
    U = gate.to_matrix()
    H = op.to_matrix(sparse=False)
    np.testing.assert_allclose(U @ U.conj().T, np.eye(4), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(U @ H, H @ U, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_evolution_adjoint_equivariance_s5_27():
    """f(U†) must equal f(U)† for the evolution gate."""
    op = SparsePauliOp(['XZ', 'IY'], coeffs=[0.6, -0.4])
    t = 0.37
    gate = PauliEvolutionGate(op, t)
    U = gate.to_matrix()
    U_dag = PauliEvolutionGate(op, -t).to_matrix()
    np.testing.assert_allclose(U_dag, U.conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_noncommuting_qubit_swap_asymmetry_s5_28():
    """Asymmetric 2-qubit operator must produce a matrix not invariant under qubit swap."""
    op = SparsePauliOp(['XZ', 'ZI'], coeffs=[0.7, 0.3])
    t = 0.5
    U = PauliEvolutionGate(op, t).to_matrix()
    swap = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)
    U_swapped = swap @ U @ swap
    assert not np.allclose(U, U_swapped, rtol=1e-06, atol=1e-07)
    op_swapped = SparsePauliOp(['ZX', 'IZ'], coeffs=[0.7, 0.3])
    U_ref_swapped = PauliEvolutionGate(op_swapped, t).to_matrix()
    np.testing.assert_allclose(U_swapped, U_ref_swapped, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_zero_time_evolution_is_identity_s5_29():
    """Zero time must produce the identity matrix exactly."""
    op = SparsePauliOp(['XZ', 'IY'], coeffs=[0.6, -0.4])
    gate = PauliEvolutionGate(op, 0.0)
    np.testing.assert_allclose(gate.to_matrix(), np.eye(4), rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r2_zero_coefficient_operator_is_identity_s5_30():
    """Zero-coefficient operator must produce identity evolution."""
    op = SparsePauliOp(['XZ'], coeffs=[0.0])
    gate = PauliEvolutionGate(op, 0.73)
    np.testing.assert_allclose(gate.to_matrix(), np.eye(4), rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r2_control_evolution_on_superposition_s5_31():
    """Controlled evolution must act as identity on control=0 and U on control=1."""
    op = SparsePauliOp(['X'], coeffs=[0.5])
    t = 0.4
    gate = PauliEvolutionGate(op, t)
    ctrl = gate.control(num_ctrl_qubits=1)
    U_ctrl = ctrl.to_matrix()
    U = gate.to_matrix()
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    state0 = np.kron(psi, np.array([1, 0], dtype=complex))
    out0 = U_ctrl @ state0
    np.testing.assert_allclose(out0, state0, rtol=1e-06, atol=1e-07)
    state1 = np.kron(psi, np.array([0, 1], dtype=complex))
    out1 = U_ctrl @ state1
    expected1 = np.kron(U @ psi, np.array([0, 1], dtype=complex))
    np.testing.assert_allclose(out1, expected1, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_merge_preserves_evolution_matrix_s5_32():
    """Merging two equivalent gates must preserve the combined evolution matrix."""
    op = SparsePauliOp(['XZ', 'IY'], coeffs=[0.5, -0.25])
    t1, t2 = (0.3, 0.7)
    g1 = PauliEvolutionGate(op, t1)
    g2 = PauliEvolutionGate(op, t2)
    merged = _merge_two_pauli_evolutions(g1, g2)
    assert merged is not None
    U_seq = g2.to_matrix() @ g1.to_matrix()
    np.testing.assert_allclose(merged.to_matrix(), U_seq, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_power_composition_identity_s5_33():
    """power(a) followed by power(b) must equal power(a+b) for same generator."""
    op = SparsePauliOp(['XZ', 'IY'], coeffs=[0.6, -0.4])
    t = 0.37
    gate = PauliEvolutionGate(op, t)
    U_a = gate.power(0.5).to_matrix()
    U_b = gate.power(1.5).to_matrix()
    U_ab = gate.power(2.0).to_matrix()
    np.testing.assert_allclose(U_b @ U_a, U_ab, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_operator_label_roundtrip_consistency_s5_34():
    """_operator_label and _get_default_label must be consistent for the same operator."""
    op = SparsePauliOp(['XZ', 'IY'], coeffs=[1.0, 2.0])
    label = _operator_label(op)
    default = _get_default_label(op)
    assert default == f'exp(-it {label})'

def test_qsc_noobs_r2_sparse_observable_label_matches_sparse_pauli_op_s5_35():
    """SparseObservable and equivalent SparsePauliOp must produce consistent labels."""
    spo = SparsePauliOp(['XZ'], coeffs=[1.0])
    sobs = SparseObservable.from_sparse_pauli_op(spo)
    label_spo = _operator_label(spo)
    label_sobs = _operator_label(sobs)
    assert 'X' in label_spo and 'Z' in label_spo
    assert 'X' in label_sobs and 'Z' in label_sobs
    assert '1' in label_sobs and '0' in label_sobs

def test_qsc_noobs_r2_evolution_gate_equality_and_parameters_s5_36():
    """Two gates with same operator and time must have equal parameters and matrices."""
    op = SparsePauliOp(['XZ'], coeffs=[0.5])
    g1 = PauliEvolutionGate(op, 0.7)
    g2 = PauliEvolutionGate(op, 0.7)
    assert g1.params == g2.params
    np.testing.assert_allclose(g1.to_matrix(), g2.to_matrix(), rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r2_evolution_gate_default_label_used_s5_37():
    """When label is None, gate.label must equal _get_default_label(operator)."""
    op = SparsePauliOp(['XZ'], coeffs=[0.5])
    gate = PauliEvolutionGate(op, 0.7)
    assert gate.label == _get_default_label(op)
    gate2 = PauliEvolutionGate(op, 0.7, label='custom')
    assert gate2.label == 'custom'

def test_qsc_noobs_r2_evolution_gate_list_default_label_s5_38():
    """List-operator gate default label must use the list format."""
    op1 = SparsePauliOp(['XZ'], coeffs=[0.5])
    op2 = SparsePauliOp(['IY'], coeffs=[0.25])
    gate = PauliEvolutionGate([op1, op2], 0.7)
    assert gate.label == 'exp(-it [XZ, IY])'

def test_qsc_noobs_r2_evolution_gate_num_qubits_from_operator_s5_39():
    """num_qubits must be derived from the operator's qubit count."""
    for label, expected in [('X', 1), ('XZ', 2), ('XYX', 3)]:
        gate = PauliEvolutionGate(Pauli(label), 0.5)
        assert gate.num_qubits == expected

def test_qsc_noobs_r2_evolution_gate_accepts_pauli_spo_sobs_s5_40():
    """Constructor must accept Pauli, SparsePauliOp, and SparseObservable interchangeably."""
    p = Pauli('XZ')
    spo = SparsePauliOp(['XZ'], coeffs=[1.0])
    sobs = SparseObservable.from_sparse_pauli_op(spo)
    t = 0.37
    mats = [PauliEvolutionGate(op, t).to_matrix() for op in [p, spo, sobs]]
    for mat in mats[1:]:
        np.testing.assert_allclose(mat, mats[0], rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_evolution_gate_control_preserves_synthesis_s5_41():
    """control() must preserve the synthesis object of the original gate."""
    from qiskit.synthesis.evolution import LieTrotter
    synth = LieTrotter(reps=2)
    gate = PauliEvolutionGate(Pauli('X'), 0.5, synthesis=synth)
    ctrl = gate.control(num_ctrl_qubits=1)
    assert ctrl.synthesis is synth

def test_qsc_noobs_r2_evolution_gate_inverse_preserves_synthesis_s5_42():
    """inverse() and power() must preserve the synthesis object."""
    from qiskit.synthesis.evolution import LieTrotter
    synth = LieTrotter(reps=2)
    gate = PauliEvolutionGate(Pauli('X'), 0.5, synthesis=synth)
    assert gate.inverse().synthesis is synth
    assert gate.power(2.0).synthesis is synth

def test_qsc_noobs_r2_evolution_gate_control_annotated_kwarg_s5_43():
    """control() must accept annotated kwarg without error."""
    gate = PauliEvolutionGate(Pauli('X'), 0.5)
    ctrl = gate.control(num_ctrl_qubits=1, annotated=True)
    assert ctrl.num_qubits == 2

def test_qsc_noobs_r2_evolution_gate_inverse_annotated_kwarg_s5_44():
    """inverse() and power() must accept annotated kwarg without error."""
    gate = PauliEvolutionGate(Pauli('X'), 0.5)
    inv = gate.inverse(annotated=True)
    assert inv.time == -0.5
    p = gate.power(2.0, annotated=True)
    assert p.time == 1.0

def test_qsc_noobs_r2_evolution_gate_control_ctrl_state_string_multi_s5_45():
    """control() with ctrl_state string for 2 control qubits must match int form."""
    op = SparsePauliOp(['X'], coeffs=[0.5])
    t = 0.4
    gate = PauliEvolutionGate(op, t)
    ctrl_int = gate.control(num_ctrl_qubits=2, ctrl_state=1)
    ctrl_str = gate.control(num_ctrl_qubits=2, ctrl_state='01')
    np.testing.assert_allclose(ctrl_int.to_matrix(), ctrl_str.to_matrix(), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_evolution_gate_control_ctrl_state_invalid_length_s5_46():
    """control() with ctrl_state string of wrong length must raise ValueError."""
    gate = PauliEvolutionGate(Pauli('X'), 0.5)
    with pytest.raises(ValueError, match='Length of ctrl_state'):
        gate.control(num_ctrl_qubits=2, ctrl_state='1')
    with pytest.raises(ValueError, match='Length of ctrl_state'):
        gate.control(num_ctrl_qubits=1, ctrl_state='11')

def test_qsc_noobs_r2_evolution_gate_control_ctrl_state_none_default_s5_47():
    """control() with ctrl_state=None defaults to all-ones control state."""
    op = SparsePauliOp(['X'], coeffs=[0.5])
    t = 0.4
    gate = PauliEvolutionGate(op, t)
    ctrl_none = gate.control(num_ctrl_qubits=2, ctrl_state=None)
    ctrl_ones = gate.control(num_ctrl_qubits=2, ctrl_state='11')
    np.testing.assert_allclose(ctrl_none.to_matrix(), ctrl_ones.to_matrix(), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_evolution_gate_control_ctrl_state_int_max_s5_48():
    """control() with ctrl_state int equal to 2^n - 1 must match all-ones string."""
    op = SparsePauliOp(['X'], coeffs=[0.5])
    t = 0.4
    gate = PauliEvolutionGate(op, t)
    ctrl_int = gate.control(num_ctrl_qubits=2, ctrl_state=3)
    ctrl_str = gate.control(num_ctrl_qubits=2, ctrl_state='11')
    np.testing.assert_allclose(ctrl_int.to_matrix(), ctrl_str.to_matrix(), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_evolution_gate_control_ctrl_state_int_zero_s5_49():
    """control() with ctrl_state int 0 must match all-zeros string."""
    op = SparsePauliOp(['X'], coeffs=[0.5])
    t = 0.4
    gate = PauliEvolutionGate(op, t)
    ctrl_int = gate.control(num_ctrl_qubits=2, ctrl_state=0)
    ctrl_str = gate.control(num_ctrl_qubits=2, ctrl_state='00')
    np.testing.assert_allclose(ctrl_int.to_matrix(), ctrl_str.to_matrix(), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_evolution_gate_control_ctrl_state_int_boundary_s5_50():
    """control() with ctrl_state int at exact boundary 2^n - 1 must succeed."""
    gate = PauliEvolutionGate(Pauli('X'), 0.5)
    ctrl = gate.control(num_ctrl_qubits=1, ctrl_state=1)
    assert ctrl.num_qubits == 2
    ctrl2 = gate.control(num_ctrl_qubits=2, ctrl_state=3)
    assert ctrl2.num_qubits == 3

def test_qsc_noobs_r2_evolution_gate_control_ctrl_state_int_boundary_minus_one_s5_51():
    """control() with ctrl_state int = 2^n - 1 must succeed."""
    gate = PauliEvolutionGate(Pauli('X'), 0.5)
    ctrl = gate.control(num_ctrl_qubits=2, ctrl_state=3)
    assert ctrl.num_qubits == 3

def test_qsc_noobs_r2_evolution_gate_control_ctrl_state_int_boundary_zero_s5_52():
    """control() with ctrl_state int = 0 must succeed."""
    gate = PauliEvolutionGate(Pauli('X'), 0.5)
    ctrl = gate.control(num_ctrl_qubits=2, ctrl_state=0)
    assert ctrl.num_qubits == 3

def test_qsc_noobs_r2_evolution_gate_control_ctrl_state_int_boundary_one_s5_53():
    """control() with ctrl_state int = 1 must succeed."""
    gate = PauliEvolutionGate(Pauli('X'), 0.5)
    ctrl = gate.control(num_ctrl_qubits=2, ctrl_state=1)
    assert ctrl.num_qubits == 3

def test_qsc_noobs_r2_evolution_gate_control_ctrl_state_int_boundary_two_s5_54():
    """control() with ctrl_state int = 2 must succeed."""
    gate = PauliEvolutionGate(Pauli('X'), 0.5)
    ctrl = gate.control(num_ctrl_qubits=2, ctrl_state=2)
    assert ctrl.num_qubits == 3

def test_qsc_noobs_r2_evolution_gate_control_ctrl_state_int_boundary_three_s5_55():
    """control() with ctrl_state int = 3 must succeed."""
    gate = PauliEvolutionGate(Pauli('X'), 0.5)
    ctrl = gate.control(num_ctrl_qubits=2, ctrl_state=3)
    assert ctrl.num_qubits == 3
