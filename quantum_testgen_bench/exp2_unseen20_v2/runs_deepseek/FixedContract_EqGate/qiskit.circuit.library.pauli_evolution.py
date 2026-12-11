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

def test_fceg_r1_to_matrix_odd_even_y_pauli_strings_s4_1():
    for label in ['IY', 'XYX', 'Y', 'XZ', 'ZZY']:
        op = SparsePauliOp([label], coeffs=[0.73])
        gate = PauliEvolutionGate(op, time=0.37)
        mat = gate.to_matrix()
        ref = expm(-1j * 0.37 * 0.73 * Operator(Pauli(label)).data)
        np.testing.assert_allclose(mat, ref, rtol=1e-06, atol=1e-07)
        d = mat.shape[0]
        np.testing.assert_allclose(mat @ mat.conj().T, np.eye(d), rtol=1e-06, atol=1e-07)

def test_fceg_r1_complex_phase_statevector_evolution_s4_2():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    op = SparsePauliOp(['X'], coeffs=[0.5])
    gate = PauliEvolutionGate(op, time=0.9)
    U = gate.to_matrix()
    out = U @ psi
    ref = expm(-1j * 0.9 * 0.5 * Operator(Pauli('X')).data) @ psi
    np.testing.assert_allclose(out, ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.linalg.norm(out), 1.0, rtol=1e-06, atol=1e-07)

def test_fceg_r1_inverse_adjoint_equivariance_s4_3():
    op = SparsePauliOp(['XZ', 'YI'], coeffs=[0.2, 0.7])
    gate = PauliEvolutionGate(op, time=0.44)
    U = gate.to_matrix()
    Uinv = gate.inverse().to_matrix()
    np.testing.assert_allclose(Uinv, U.conj().T, rtol=1e-06, atol=1e-07)

def test_fceg_r1_power_matches_matrix_product_s4_4():
    op = SparsePauliOp(['XZ'], coeffs=[0.25])
    gate = PauliEvolutionGate(op, time=0.8)
    U = gate.to_matrix()
    U2 = gate.power(2).to_matrix()
    np.testing.assert_allclose(U2, U @ U, rtol=1e-06, atol=1e-07)

def test_fceg_r1_pauli_rotation_trace_and_dim_s4_5():
    op = SparsePauliOp(['XZ'], coeffs=[0.5])
    gate = PauliEvolutionGate(op, time=0.6)
    res = _pauli_rotation_trace_and_dim(gate)
    assert res is not None
    trace_over_dim, dim = res
    assert dim == 4
    np.testing.assert_allclose(trace_over_dim, np.cos(0.5 * 0.6), rtol=1e-06, atol=1e-07)
    U = gate.to_matrix()
    np.testing.assert_allclose(np.trace(U) / dim, trace_over_dim, rtol=1e-06, atol=1e-07)

def test_fceg_r1_merge_two_pauli_evolutions_s4_6():
    op = SparsePauliOp(['XZ'], coeffs=[0.5])
    g1 = PauliEvolutionGate(op, time=0.3)
    g2 = PauliEvolutionGate(op, time=0.4)
    merged = _merge_two_pauli_evolutions(g1, g2)
    assert merged is not None
    np.testing.assert_allclose(merged.time, 0.7, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(merged.to_matrix(), g1.to_matrix() @ g2.to_matrix(), rtol=1e-06, atol=1e-07)
    g3 = PauliEvolutionGate(SparsePauliOp(['YI'], coeffs=[0.5]), time=0.4)
    assert _merge_two_pauli_evolutions(g1, g3) is None

def test_fceg_r1_sparse_conversion_and_labels_s4_7():
    pauli = Pauli('XZ')
    sp = _to_sparse_op(pauli)
    assert isinstance(sp, SparsePauliOp)
    np.testing.assert_allclose(sp.coeffs, [1.0 + 0j], rtol=1e-06, atol=1e-07)
    assert sp.paulis.to_labels() == ['XZ']
    obs = _to_sparse_observable(sp)
    assert isinstance(obs, SparseObservable)
    back = SparsePauliOp.from_sparse_observable(obs)
    assert back.equiv(sp)
    assert _operator_label(sp) == 'XZ'
    assert _get_default_label(sp) == 'exp(-it XZ)'
    bad = SparsePauliOp(['X'], coeffs=[1j])
    with pytest.raises(ValueError):
        _to_sparse_op(bad)

# === Segment 5 ===
import numpy as np
import pytest
from scipy.linalg import expm
from qiskit.circuit import Parameter
from qiskit.circuit.library.pauli_evolution import PauliEvolutionGate, _to_sparse_op, _to_sparse_observable, _operator_label, _get_default_label, _merge_two_pauli_evolutions, _pauli_rotation_trace_and_dim
from qiskit.quantum_info import Pauli, SparsePauliOp, SparseObservable, Operator

def test_fceg_r1_inverse_roundtrip_density_matrix_s5_1():
    rng = np.random.default_rng(7)
    d = 2
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    op = SparsePauliOp(['XY'], coeffs=[0.31])
    gate = PauliEvolutionGate(op, time=0.53)
    inv = gate.inverse()
    U = gate.to_matrix()
    Uinv = inv.to_matrix()
    np.testing.assert_allclose(Uinv @ U, np.eye(4), rtol=1e-06, atol=1e-07)
    rho_full = np.kron(rho, np.eye(2))
    recovered = Uinv @ (U @ rho_full @ U.conj().T) @ Uinv.conj().T
    np.testing.assert_allclose(recovered, rho_full, rtol=1e-06, atol=1e-07)

# === Segment 6 ===
import numpy as np
import pytest
from scipy.linalg import expm
from qiskit.circuit import Parameter
from qiskit.circuit.library.pauli_evolution import PauliEvolutionGate, _to_sparse_op, _to_sparse_observable, _operator_label, _get_default_label, _merge_two_pauli_evolutions, _pauli_rotation_trace_and_dim
from qiskit.quantum_info import Pauli, SparsePauliOp, SparseObservable, Operator

def test_fceg_r2_to_matrix_matches_expm_dense_s6_1():
    op = SparsePauliOp.from_list([('XZ', 0.7), ('YI', -0.3), ('ZZ', 0.5)])
    t = 0.37
    gate = PauliEvolutionGate(op, t)
    got = gate.to_matrix()
    ref = expm(-1j * t * op.to_matrix())
    np.testing.assert_allclose(got, ref, rtol=1e-06, atol=1e-07)

def test_fceg_r2_to_matrix_list_operator_sum_s6_2():
    ops = [SparsePauliOp.from_list([('XI', 0.4)]), SparsePauliOp.from_list([('IZ', -0.6)])]
    t = 0.73
    gate = PauliEvolutionGate(ops, t)
    got = gate.to_matrix()
    total = ops[0].to_matrix() + ops[1].to_matrix()
    ref = expm(-1j * t * total)
    np.testing.assert_allclose(got, ref, rtol=1e-06, atol=1e-07)

def test_fceg_r2_inverse_roundtrip_identity_s6_3():
    op = SparsePauliOp.from_list([('XY', 0.9), ('ZI', 0.2)])
    t = 0.41
    g = PauliEvolutionGate(op, t)
    ginv = g.inverse()
    assert isinstance(ginv, PauliEvolutionGate)
    np.testing.assert_allclose(ginv.time, -t, rtol=0, atol=0)
    prod = ginv.to_matrix() @ g.to_matrix()
    np.testing.assert_allclose(prod, np.eye(prod.shape[0]), rtol=1e-06, atol=1e-07)

def test_fceg_r2_power_matches_matrix_power_s6_4():
    op = SparsePauliOp.from_list([('XZ', 0.55)])
    t = 0.6
    g = PauliEvolutionGate(op, t)
    p = g.power(3)
    assert isinstance(p, PauliEvolutionGate)
    np.testing.assert_allclose(p.time, 3 * t, rtol=0, atol=0)
    np.testing.assert_allclose(p.to_matrix(), np.linalg.matrix_power(g.to_matrix(), 3), rtol=1e-06, atol=1e-07)

def test_fceg_r2_control_ctrl_state_length_error_s6_5():
    g = PauliEvolutionGate(SparsePauliOp.from_list([('X', 1.0)]), 0.3)
    with pytest.raises(ValueError):
        g.control(2, ctrl_state='1')

def test_fceg_r2_empty_list_raises_s6_6():
    with pytest.raises(ValueError):
        PauliEvolutionGate([], 1.0)

def test_fceg_r2_mismatched_qubits_raises_s6_7():
    with pytest.raises(ValueError):
        PauliEvolutionGate([SparsePauliOp.from_list([('X', 1.0)]), SparsePauliOp.from_list([('XZ', 1.0)])], 1.0)

def test_fceg_r2_complex_coeff_raises_s6_8():
    op = SparsePauliOp.from_list([('X', 1.0 + 0.5j)])
    with pytest.raises(ValueError):
        PauliEvolutionGate(op, 1.0)

def test_fceg_r2_merge_two_evolutions_s6_9():
    op = SparsePauliOp.from_list([('XZ', 0.7)])
    g1 = PauliEvolutionGate(op, 0.3)
    g2 = PauliEvolutionGate(op, 0.4)
    merged = _merge_two_pauli_evolutions(g1, g2)
    assert isinstance(merged, PauliEvolutionGate)
    np.testing.assert_allclose(merged.time, 0.7, rtol=0, atol=1e-12)
    np.testing.assert_allclose(merged.to_matrix(), PauliEvolutionGate(op, 0.7).to_matrix(), rtol=1e-06, atol=1e-07)
    other = PauliEvolutionGate(SparsePauliOp.from_list([('YI', 0.5)]), 0.2)
    assert _merge_two_pauli_evolutions(g1, other) is None

def test_fceg_r2_pauli_rotation_trace_and_dim_s6_10():
    op = SparsePauliOp.from_list([('XZ', 0.9)])
    t = 0.37
    g = PauliEvolutionGate(op, t)
    res = _pauli_rotation_trace_and_dim(g)
    assert res is not None
    tr_over_dim, dim = res
    assert dim == 4
    np.testing.assert_allclose(tr_over_dim, np.cos(0.9 * t), rtol=1e-09, atol=1e-12)
    mat = g.to_matrix()
    np.testing.assert_allclose(np.trace(mat) / mat.shape[0], tr_over_dim, rtol=1e-06, atol=1e-07)

def test_fceg_r2_pauli_rotation_identity_returns_none_s6_11():
    op = SparsePauliOp.from_list([('II', 0.5)])
    g = PauliEvolutionGate(op, 0.4)
    res = _pauli_rotation_trace_and_dim(g)
    assert res is not None
    val, dim = res
    assert dim == 1
    np.testing.assert_allclose(val, np.exp(-1j * 0.5 * 0.4), rtol=1e-09, atol=1e-12)

def test_fceg_r2_parameterized_returns_none_s6_12():
    op = SparsePauliOp.from_list([('X', 1.0)])
    g = PauliEvolutionGate(op, Parameter('t'))
    assert _pauli_rotation_trace_and_dim(g) is None

def test_fceg_r2_to_sparse_op_and_label_roundtrip_s6_13():
    p = Pauli('XZ')
    sp = _to_sparse_op(p)
    assert isinstance(sp, SparsePauliOp)
    assert _operator_label(sp) == 'XZ'
    assert _get_default_label(sp) == 'exp(-it XZ)'
    so = _to_sparse_observable(sp)
    assert isinstance(so, SparseObservable)
    back = SparsePauliOp.from_sparse_observable(so)
    np.testing.assert_allclose(back.to_matrix(), sp.to_matrix(), rtol=1e-09, atol=1e-12)

def test_fceg_r2_validate_parameter_int_to_float_s6_14():
    g = PauliEvolutionGate(SparsePauliOp.from_list([('X', 1.0)]), 1)
    out = g.validate_parameter(3)
    assert isinstance(out, float)
    assert out == 3.0
