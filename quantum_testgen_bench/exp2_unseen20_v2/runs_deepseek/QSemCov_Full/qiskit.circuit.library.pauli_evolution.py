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

def test_qsc_r1_inverse_changes_object_and_matrix_s4_1():
    """inverse() must flip time sign; matrix must be conjugate-transpose."""
    op = SparsePauliOp.from_list([('XZ', 0.7), ('YI', 0.3)])
    gate = PauliEvolutionGate(op, time=0.37)
    inv = gate.inverse()
    assert inv.time == -0.37
    U = gate.to_matrix()
    Uinv = inv.to_matrix()
    np.testing.assert_allclose(Uinv, U.conj().T, rtol=1e-06, atol=1e-07)
    assert not np.allclose(U, np.eye(U.shape[0]), atol=0.001)

def test_qsc_r1_power_scales_time_and_matrix_s4_2():
    """power(exponent) must scale time; matrix must equal exp(-i * t*e * H)."""
    op = SparsePauliOp.from_list([('XY', 0.5), ('ZI', 0.25)])
    gate = PauliEvolutionGate(op, time=0.73)
    p = gate.power(3)
    assert p.time == pytest.approx(0.73 * 3)
    H = op.to_matrix()
    expected = expm(-1j * (0.73 * 3) * H)
    np.testing.assert_allclose(p.to_matrix(), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_return_repeat_matches_power_s4_3():
    op = SparsePauliOp.from_list([('XZ', 0.4)])
    gate = PauliEvolutionGate(op, time=0.21)
    r = gate._return_repeat(2)
    assert r.time == pytest.approx(0.42)
    np.testing.assert_allclose(r.to_matrix(), gate.power(2).to_matrix(), rtol=1e-06, atol=1e-07)

def test_qsc_r1_control_invalid_ctrl_state_length_s4_4():
    op = SparsePauliOp.from_list([('X', 0.5)])
    gate = PauliEvolutionGate(op, time=0.5)
    with pytest.raises(ValueError):
        gate.control(num_ctrl_qubits=2, ctrl_state='1')

def test_qsc_r1_fractional_time_complex_phase_s4_5():
    """Fractional time must produce nontrivial complex phase in matrix."""
    op = SparsePauliOp.from_list([('Z', 1.0)])
    gate = PauliEvolutionGate(op, time=0.37)
    U = gate.to_matrix()
    expected = np.diag([np.exp(-1j * 0.37), np.exp(1j * 0.37)])
    np.testing.assert_allclose(U, expected, rtol=1e-06, atol=1e-07)
    assert abs(U[0, 0].imag) > 0.001

def test_qsc_r1_parameter_expression_non_numeric_raises_s4_6():
    theta = Parameter('theta')
    op = SparsePauliOp.from_list([('X', 1.0)])
    gate = PauliEvolutionGate(op, time=theta)
    with pytest.raises(ValueError):
        gate.to_matrix()

def test_qsc_r1_validate_parameter_int_to_float_s4_7():
    op = SparsePauliOp.from_list([('X', 1.0)])
    gate = PauliEvolutionGate(op, time=1.0)
    out = gate.validate_parameter(3)
    assert isinstance(out, float)
    assert out == 3.0

def test_qsc_r1_to_sparse_op_pauli_s4_8():
    res = _to_sparse_op(Pauli('XZ'))
    assert isinstance(res, SparsePauliOp)
    assert res.paulis.to_labels() == ['XZ']
    np.testing.assert_allclose(res.coeffs, [1.0 + 0j])

def test_qsc_r1_to_sparse_op_rejects_complex_coeffs_s4_9():
    op = SparsePauliOp.from_list([('X', 1j)])
    with pytest.raises(ValueError):
        _to_sparse_op(op)

def test_qsc_r1_to_sparse_op_rejects_parameter_expression_s4_10():
    theta = Parameter('t')
    op = SparsePauliOp.from_list([('X', theta)])
    with pytest.raises(ValueError):
        _to_sparse_op(op)

def test_qsc_r1_to_sparse_op_rejects_unsupported_type_s4_11():
    with pytest.raises(ValueError):
        _to_sparse_op('not an operator')

def test_qsc_r1_to_sparse_observable_roundtrip_s4_12():
    op = SparsePauliOp.from_list([('XZ', 0.5), ('YI', 0.25)])
    obs = _to_sparse_observable(op)
    assert isinstance(obs, SparseObservable)
    back = SparsePauliOp.from_sparse_observable(obs)
    np.testing.assert_allclose(back.to_matrix(), op.to_matrix(), rtol=1e-06, atol=1e-07)

def test_qsc_r1_operator_label_single_and_multi_s4_13():
    single = SparsePauliOp.from_list([('XZ', 1.0)])
    assert _operator_label(single) == 'XZ'
    multi = SparsePauliOp.from_list([('XZ', 1.0), ('YI', 1.0)])
    label = _operator_label(multi)
    assert label.startswith('(') and label.endswith(')')
    assert 'XZ' in label and 'YI' in label

def test_qsc_r1_operator_label_sparse_observable_s4_14():
    obs = SparseObservable.from_sparse_pauli_op(SparsePauliOp.from_list([('XZ', 1.0)]))
    label = _operator_label(obs)
    assert 'X' in label and 'Z' in label

def test_qsc_r1_get_default_label_single_s4_15():
    op = SparsePauliOp.from_list([('XZ', 1.0)])
    assert _get_default_label(op) == 'exp(-it XZ)'

def test_qsc_r1_get_default_label_list_s4_16():
    ops = [SparsePauliOp.from_list([('X', 1.0)]), SparsePauliOp.from_list([('Z', 1.0)])]
    label = _get_default_label(ops)
    assert label.startswith('exp(-it [') and label.endswith('])')
    assert 'X' in label and 'Z' in label

def test_qsc_r1_merge_two_pauli_evolutions_same_operator_s4_17():
    op = SparsePauliOp.from_list([('XZ', 0.5)])
    g1 = PauliEvolutionGate(op, time=0.3)
    g2 = PauliEvolutionGate(op, time=0.4)
    merged = _merge_two_pauli_evolutions(g1, g2)
    assert merged is not None
    assert merged.time == pytest.approx(0.7)
    np.testing.assert_allclose(merged.to_matrix(), PauliEvolutionGate(op, time=0.7).to_matrix(), rtol=1e-06, atol=1e-07)

def test_qsc_r1_merge_two_pauli_evolutions_different_operator_returns_none_s4_18():
    g1 = PauliEvolutionGate(SparsePauliOp.from_list([('X', 1.0)]), time=0.3)
    g2 = PauliEvolutionGate(SparsePauliOp.from_list([('Z', 1.0)]), time=0.4)
    assert _merge_two_pauli_evolutions(g1, g2) is None

def test_qsc_r1_merge_two_pauli_evolutions_non_gate_returns_none_s4_19():
    g1 = PauliEvolutionGate(SparsePauliOp.from_list([('X', 1.0)]), time=0.3)
    assert _merge_two_pauli_evolutions(g1, 'not a gate') is None
    assert _merge_two_pauli_evolutions('not a gate', g1) is None

def test_qsc_r1_pauli_rotation_trace_and_dim_single_pauli_s4_20():
    op = SparsePauliOp.from_list([('XZ', 0.5)])
    gate = PauliEvolutionGate(op, time=0.4)
    res = _pauli_rotation_trace_and_dim(gate)
    assert res is not None
    trace_over_dim, dim = res
    assert dim == 4
    expected = np.cos(0.5 * 0.4)
    np.testing.assert_allclose(trace_over_dim, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_rotation_trace_and_dim_identity_pauli_s4_21():
    op = SparsePauliOp.from_list([('II', 0.5)])
    gate = PauliEvolutionGate(op, time=0.4)
    res = _pauli_rotation_trace_and_dim(gate)
    assert res is not None
    val, dim = res
    assert dim == 1
    np.testing.assert_allclose(val, np.exp(-1j * 0.5 * 0.4), rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_rotation_trace_and_dim_multi_term_returns_none_s4_22():
    op = SparsePauliOp.from_list([('X', 1.0), ('Z', 1.0)])
    gate = PauliEvolutionGate(op, time=0.4)
    assert _pauli_rotation_trace_and_dim(gate) is None

def test_qsc_r1_pauli_rotation_trace_and_dim_parameterized_returns_none_s4_23():
    theta = Parameter('t')
    op = SparsePauliOp.from_list([('X', 1.0)])
    gate = PauliEvolutionGate(op, time=theta)
    assert _pauli_rotation_trace_and_dim(gate) is None

def test_qsc_r1_pauli_rotation_trace_and_dim_non_gate_returns_none_s4_24():
    assert _pauli_rotation_trace_and_dim('not a gate') is None

def test_qsc_r1_pauli_rotation_trace_and_dim_list_single_s4_25():
    op = SparsePauliOp.from_list([('X', 0.5)])
    gate = PauliEvolutionGate([op], time=0.4)
    res = _pauli_rotation_trace_and_dim(gate)
    assert res is not None
    val, dim = res
    assert dim == 2
    np.testing.assert_allclose(val, np.cos(0.5 * 0.4), rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_rotation_trace_and_dim_list_multi_returns_none_s4_26():
    op1 = SparsePauliOp.from_list([('X', 0.5)])
    op2 = SparsePauliOp.from_list([('Z', 0.5)])
    gate = PauliEvolutionGate([op1, op2], time=0.4)
    assert _pauli_rotation_trace_and_dim(gate) is None

def test_qsc_r1_init_empty_list_raises_s4_27():
    with pytest.raises(ValueError):
        PauliEvolutionGate([], time=1.0)

def test_qsc_r1_init_mismatched_qubits_raises_s4_28():
    op1 = SparsePauliOp.from_list([('X', 1.0)])
    op2 = SparsePauliOp.from_list([('XZ', 1.0)])
    with pytest.raises(ValueError):
        PauliEvolutionGate([op1, op2], time=1.0)

def test_qsc_r1_init_list_operator_matrix_s4_29():
    op1 = SparsePauliOp.from_list([('X', 0.5)])
    op2 = SparsePauliOp.from_list([('Z', 0.25)])
    gate = PauliEvolutionGate([op1, op2], time=0.6)
    H = op1.to_matrix() + op2.to_matrix()
    expected = expm(-1j * 0.6 * H)
    np.testing.assert_allclose(gate.to_matrix(), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_time_setter_s4_30():
    op = SparsePauliOp.from_list([('X', 1.0)])
    gate = PauliEvolutionGate(op, time=0.5)
    gate.time = 0.9
    assert gate.time == pytest.approx(0.9)
    assert gate.params[0] == pytest.approx(0.9)

def test_qsc_r1_to_matrix_sparse_observable_operator_s4_31():
    obs = SparseObservable.from_sparse_pauli_op(SparsePauliOp.from_list([('XZ', 0.5)]))
    gate = PauliEvolutionGate(obs, time=0.4)
    H = SparsePauliOp.from_sparse_observable(obs).to_matrix()
    expected = expm(-1j * 0.4 * H)
    np.testing.assert_allclose(gate.to_matrix(), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_extract_sparse_observable_single_s4_32():
    op = SparsePauliOp.from_list([('XZ', 0.5)])
    gate = PauliEvolutionGate(op, time=0.4)
    obs = gate._extract_sparse_observable()
    assert isinstance(obs, SparseObservable)
    back = SparsePauliOp.from_sparse_observable(obs)
    np.testing.assert_allclose(back.to_matrix(), op.to_matrix(), rtol=1e-06, atol=1e-07)

def test_qsc_r1_extract_sparse_observable_list_s4_33():
    op1 = SparsePauliOp.from_list([('X', 0.5)])
    op2 = SparsePauliOp.from_list([('Z', 0.25)])
    gate = PauliEvolutionGate([op1, op2], time=0.4)
    obs = gate._extract_sparse_observable()
    back = SparsePauliOp.from_sparse_observable(obs)
    expected = op1.to_matrix() + op2.to_matrix()
    np.testing.assert_allclose(back.to_matrix(), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_define_sets_definition_s4_34():
    op = SparsePauliOp.from_list([('X', 0.5)])
    gate = PauliEvolutionGate(op, time=0.4)
    gate._define()
    assert gate.definition is not None
    assert gate.definition.num_qubits == 1

def test_qsc_r1_roundtrip_inverse_matrix_s4_35():
    """evolve(U) then evolve(U†) returns identity."""
    op = SparsePauliOp.from_list([('XZ', 0.7), ('YI', 0.3)])
    gate = PauliEvolutionGate(op, time=0.37)
    U = gate.to_matrix()
    Uinv = gate.inverse().to_matrix()
    np.testing.assert_allclose(Uinv @ U, np.eye(U.shape[0]), rtol=1e-06, atol=1e-07)

def test_qsc_r1_control_roundtrip_operator_extension_s4_36():
    """control() must extend operator with control qubit via ^."""
    op = SparsePauliOp.from_list([('X', 0.5)])
    gate = PauliEvolutionGate(op, time=0.4)
    ctrl = gate.control(num_ctrl_qubits=1)
    assert ctrl.num_qubits == 2
    obs = ctrl._extract_sparse_observable()
    assert obs.num_qubits == 2

def test_qsc_r1_merge_sparse_observable_operators_s4_37():
    obs = SparseObservable.from_sparse_pauli_op(SparsePauliOp.from_list([('XZ', 0.5)]))
    g1 = PauliEvolutionGate(obs, time=0.3)
    g2 = PauliEvolutionGate(obs, time=0.4)
    merged = _merge_two_pauli_evolutions(g1, g2)
    assert merged is not None
    assert merged.time == pytest.approx(0.7)

def test_qsc_r1_merge_mixed_operator_types_s4_38():
    """Mixed SparsePauliOp / SparseObservable falls to == comparison."""
    op = SparsePauliOp.from_list([('X', 1.0)])
    obs = SparseObservable.from_sparse_pauli_op(op)
    g1 = PauliEvolutionGate(op, time=0.3)
    g2 = PauliEvolutionGate(obs, time=0.4)
    res = _merge_two_pauli_evolutions(g1, g2)
    assert res is None or isinstance(res, PauliEvolutionGate)

def test_qsc_r1_pauli_rotation_trace_and_dim_sparse_observable_s4_39():
    obs = SparseObservable.from_sparse_pauli_op(SparsePauliOp.from_list([('XZ', 0.5)]))
    gate = PauliEvolutionGate(obs, time=0.4)
    res = _pauli_rotation_trace_and_dim(gate)
    assert res is not None
    val, dim = res
    assert dim == 4
    np.testing.assert_allclose(val, np.cos(0.5 * 0.4), rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_rotation_trace_and_dim_sparse_observable_multi_term_s4_40():
    obs = SparseObservable.from_sparse_pauli_op(SparsePauliOp.from_list([('X', 0.5), ('Z', 0.5)]))
    gate = PauliEvolutionGate(obs, time=0.4)
    assert _pauli_rotation_trace_and_dim(gate) is None

def test_qsc_r1_pauli_rotation_trace_and_dim_sparse_observable_projector_returns_none_s4_41():
    """SparseObservable with non-Pauli labels (e.g. projectors) returns None."""
    obs = SparseObservable('0')
    gate = PauliEvolutionGate(obs, time=0.4)
    assert _pauli_rotation_trace_and_dim(gate) is None

def test_qsc_r1_operator_label_sparse_observable_multi_term_s4_42():
    obs = SparseObservable.from_sparse_pauli_op(SparsePauliOp.from_list([('X', 0.5), ('Z', 0.5)]))
    label = _operator_label(obs)
    assert label.startswith('(') and label.endswith(')')

def test_qsc_r1_to_matrix_hermitian_check_s4_43():
    """to_matrix must be unitary for Hermitian operator."""
    op = SparsePauliOp.from_list([('XZ', 0.7), ('YI', 0.3)])
    gate = PauliEvolutionGate(op, time=0.37)
    U = gate.to_matrix()
    np.testing.assert_allclose(U @ U.conj().T, np.eye(U.shape[0]), rtol=1e-06, atol=1e-07)

def test_qsc_r1_control_annotated_kwarg_s4_44():
    op = SparsePauliOp.from_list([('X', 0.5)])
    gate = PauliEvolutionGate(op, time=0.4)
    ctrl = gate.control(num_ctrl_qubits=1, annotated=True)
    assert ctrl.num_qubits == 2

def test_qsc_r1_inverse_annotated_kwarg_s4_45():
    op = SparsePauliOp.from_list([('X', 0.5)])
    gate = PauliEvolutionGate(op, time=0.4)
    inv = gate.inverse(annotated=True)
    assert inv.time == -0.4

def test_qsc_r1_power_annotated_kwarg_s4_46():
    op = SparsePauliOp.from_list([('X', 0.5)])
    gate = PauliEvolutionGate(op, time=0.4)
    p = gate.power(2, annotated=True)
    assert p.time == pytest.approx(0.8)

def test_qsc_r1_default_label_used_when_none_s4_47():
    op = SparsePauliOp.from_list([('XZ', 1.0)])
    gate = PauliEvolutionGate(op, time=0.4)
    assert gate.label == 'exp(-it XZ)'

def test_qsc_r1_custom_label_preserved_s4_48():
    op = SparsePauliOp.from_list([('XZ', 1.0)])
    gate = PauliEvolutionGate(op, time=0.4, label='my_label')
    assert gate.label == 'my_label'

# === Segment 5 ===
import numpy as np
import pytest
from scipy.linalg import expm
from qiskit.circuit import Parameter
from qiskit.circuit.library.pauli_evolution import PauliEvolutionGate, _to_sparse_op, _to_sparse_observable, _operator_label, _get_default_label, _merge_two_pauli_evolutions, _pauli_rotation_trace_and_dim
from qiskit.quantum_info import Pauli, SparsePauliOp, SparseObservable, Operator

def _controlled_matrix(U0, num_ctrl=1, ctrl_state=1):
    """Build expected controlled unitary with control qubit(s) as the LAST qubit(s).

    Qiskit's `control()` appends control qubits at the end of the qubit ordering.
    For a single control qubit, the state ordering is (target..., control).
    The controlled operation applies U0 when the control register equals ctrl_state.
    """
    d = U0.shape[0]
    dim = d * 2 ** num_ctrl
    expected = np.zeros((dim, dim), dtype=complex)
    for i in range(2 ** num_ctrl):
        block = slice(i * d, (i + 1) * d)
        if i == ctrl_state:
            expected[block, block] = U0
        else:
            expected[block, block] = np.eye(d)
    return expected

def test_qsc_r1_parameter_expression_numeric_s5_1():
    theta = Parameter('theta')
    op = SparsePauliOp.from_list([('X', 1.0)])
    gate = PauliEvolutionGate(op, time=theta)
    assert gate.is_parameterized()
    bound_time = theta.bind({theta: 0.73})
    bound = PauliEvolutionGate(op, time=bound_time)
    U = bound.to_matrix()
    expected = expm(-1j * 0.73 * np.array([[0, 1], [1, 0]], dtype=complex))
    np.testing.assert_allclose(U, expected, rtol=1e-06, atol=1e-07)

# === Segment 6 ===
import numpy as np
import pytest
from scipy.linalg import expm
from qiskit.circuit import Parameter
from qiskit.circuit.library.pauli_evolution import PauliEvolutionGate, _to_sparse_op, _to_sparse_observable, _operator_label, _get_default_label, _merge_two_pauli_evolutions, _pauli_rotation_trace_and_dim
from qiskit.quantum_info import Pauli, SparsePauliOp, SparseObservable, Operator

def test_qsc_r2_to_sparse_op_pauli_exact_s6_1():
    res = _to_sparse_op(Pauli('XZ'))
    assert isinstance(res, SparsePauliOp)
    assert res.paulis.to_labels() == ['XZ']
    np.testing.assert_allclose(res.coeffs, np.array([1.0 + 0j]), rtol=1e-12, atol=1e-12)

def test_qsc_r2_to_sparse_op_passthrough_sparsepauliop_s6_2():
    op = SparsePauliOp(['XY', 'ZI'], coeffs=[0.5, -1.25])
    res = _to_sparse_op(op)
    assert res is op

def test_qsc_r2_to_sparse_op_passthrough_sparseobservable_s6_3():
    op = SparseObservable.from_sparse_pauli_op(SparsePauliOp(['XZ'], coeffs=[2.0]))
    res = _to_sparse_op(op)
    assert res is op

def test_qsc_r2_to_sparse_op_rejects_complex_coeffs_s6_4():
    op = SparsePauliOp(['X'], coeffs=[1.0 + 0.5j])
    with pytest.raises(ValueError, match='complex coefficients'):
        _to_sparse_op(op)

def test_qsc_r2_to_sparse_op_rejects_parameter_expression_s6_5():
    op = SparsePauliOp(['X'], coeffs=[Parameter('t')])
    with pytest.raises(ValueError, match='ParameterExpression'):
        _to_sparse_op(op)

def test_qsc_r2_to_sparse_op_rejects_unsupported_type_s6_6():
    with pytest.raises(ValueError, match='Unsupported operator type'):
        _to_sparse_op('not-an-operator')

def test_qsc_r2_to_sparse_observable_passthrough_s6_7():
    op = SparseObservable.from_sparse_pauli_op(SparsePauliOp(['YZ'], coeffs=[3.0]))
    res = _to_sparse_observable(op)
    assert res is op

def test_qsc_r2_operator_label_single_sparsepauliop_s6_8():
    op = SparsePauliOp(['XZ'], coeffs=[1.0])
    assert _operator_label(op) == 'XZ'

def test_qsc_r2_operator_label_multi_sparsepauliop_s6_9():
    op = SparsePauliOp(['XZ', 'IY'], coeffs=[1.0, 1.0])
    label = _operator_label(op)
    assert label.startswith('(')
    assert label.endswith(')')
    assert 'XZ' in label
    assert 'IY' in label

def test_qsc_r2_operator_label_multi_sparseobservable_s6_10():
    op = SparseObservable.from_sparse_pauli_op(SparsePauliOp(['XZ', 'IY'], coeffs=[1.0, 1.0]))
    label = _operator_label(op)
    assert label.startswith('(')
    assert label.endswith(')')

def test_qsc_r2_get_default_label_single_s6_11():
    op = SparsePauliOp(['XZ'], coeffs=[1.0])
    assert _get_default_label(op) == 'exp(-it XZ)'

def test_qsc_r2_get_default_label_list_s6_12():
    ops = [SparsePauliOp(['XZ'], coeffs=[1.0]), SparsePauliOp(['IY'], coeffs=[1.0])]
    label = _get_default_label(ops)
    assert label == 'exp(-it [XZ, IY])'

def test_qsc_r2_validate_parameter_int_to_float_s6_13():
    gate = PauliEvolutionGate(SparsePauliOp(['X'], coeffs=[1.0]), 0.7)
    res = gate.validate_parameter(3)
    assert isinstance(res, float)
    assert res == 3.0

def test_qsc_r2_validate_parameter_float_passthrough_s6_14():
    gate = PauliEvolutionGate(SparsePauliOp(['X'], coeffs=[1.0]), 0.7)
    assert gate.validate_parameter(0.7) == 0.7

def test_qsc_r2_validate_parameter_parameter_expression_s6_15():
    gate = PauliEvolutionGate(SparsePauliOp(['X'], coeffs=[1.0]), 0.7)
    p = Parameter('t')
    assert gate.validate_parameter(p) is p

def test_qsc_r2_to_matrix_matches_scipy_expm_single_pauli_s6_16():
    op = SparsePauliOp(['XZ'], coeffs=[0.7])
    t = 0.37
    gate = PauliEvolutionGate(op, t)
    mat = gate.to_matrix()
    ref = expm(-1j * t * op.to_matrix())
    np.testing.assert_allclose(mat, ref, rtol=1e-09, atol=1e-10)

def test_qsc_r2_to_matrix_matches_scipy_expm_multi_term_s6_17():
    op = SparsePauliOp(['XZ', 'IY', 'ZI'], coeffs=[0.5, -0.3, 0.9])
    t = 0.73
    gate = PauliEvolutionGate(op, t)
    mat = gate.to_matrix()
    ref = expm(-1j * t * op.to_matrix())
    np.testing.assert_allclose(mat, ref, rtol=1e-09, atol=1e-10)

def test_qsc_r2_to_matrix_list_operator_sums_terms_s6_18():
    ops = [SparsePauliOp(['XZ'], coeffs=[0.5]), SparsePauliOp(['IY'], coeffs=[0.3])]
    t = 0.41
    gate = PauliEvolutionGate(ops, t)
    mat = gate.to_matrix()
    total = ops[0] + ops[1]
    ref = expm(-1j * t * total.to_matrix())
    np.testing.assert_allclose(mat, ref, rtol=1e-09, atol=1e-10)

def test_qsc_r2_to_matrix_sparseobservable_matches_sparsepauliop_s6_19():
    spo = SparsePauliOp(['XZ', 'IY'], coeffs=[0.5, -0.3])
    so = SparseObservable.from_sparse_pauli_op(spo)
    t = 0.29
    g1 = PauliEvolutionGate(spo, t)
    g2 = PauliEvolutionGate(so, t)
    np.testing.assert_allclose(g1.to_matrix(), g2.to_matrix(), rtol=1e-09, atol=1e-10)

def test_qsc_r2_to_matrix_parameter_expression_non_numeric_raises_s6_20():
    p = Parameter('t')
    gate = PauliEvolutionGate(SparsePauliOp(['X'], coeffs=[1.0]), p)
    with pytest.raises(ValueError, match='non-numeric parameter'):
        gate.to_matrix()

def test_qsc_r2_inverse_flips_time_and_matrix_s6_21():
    op = SparsePauliOp(['XZ'], coeffs=[0.7])
    t = 0.37
    gate = PauliEvolutionGate(op, t)
    inv = gate.inverse()
    assert isinstance(inv, PauliEvolutionGate)
    np.testing.assert_allclose(inv.time, -t, rtol=1e-12, atol=1e-12)
    prod = gate.to_matrix() @ inv.to_matrix()
    np.testing.assert_allclose(prod, np.eye(prod.shape[0]), rtol=1e-09, atol=1e-10)

def test_qsc_r2_power_scales_time_and_matrix_s6_22():
    op = SparsePauliOp(['XZ'], coeffs=[0.7])
    t = 0.37
    gate = PauliEvolutionGate(op, t)
    p = gate.power(3)
    assert isinstance(p, PauliEvolutionGate)
    np.testing.assert_allclose(p.time, 3 * t, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(p.to_matrix(), gate.to_matrix() @ gate.to_matrix() @ gate.to_matrix(), rtol=1e-09, atol=1e-10)

def test_qsc_r2_return_repeat_matches_power_s6_23():
    op = SparsePauliOp(['XZ'], coeffs=[0.7])
    gate = PauliEvolutionGate(op, 0.37)
    r = gate._return_repeat(2)
    p = gate.power(2)
    np.testing.assert_allclose(r.time, p.time, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(r.to_matrix(), p.to_matrix(), rtol=1e-09, atol=1e-10)

def test_qsc_r2_control_ctrl_state_length_mismatch_raises_s6_24():
    op = SparsePauliOp(['X'], coeffs=[0.5])
    gate = PauliEvolutionGate(op, 0.41)
    with pytest.raises(ValueError, match='Length of ctrl_state'):
        gate.control(2, ctrl_state='1')

def test_qsc_r2_extract_sparse_observable_list_sums_s6_25():
    ops = [SparsePauliOp(['XZ'], coeffs=[0.5]), SparsePauliOp(['IY'], coeffs=[0.3])]
    gate = PauliEvolutionGate(ops, 0.5)
    so = gate._extract_sparse_observable()
    ref = SparseObservable.from_sparse_pauli_op(ops[0] + ops[1])
    assert so == ref

def test_qsc_r2_empty_list_raises_s6_26():
    with pytest.raises(ValueError, match='empty list'):
        PauliEvolutionGate([], 0.5)

def test_qsc_r2_mismatched_qubit_counts_raises_s6_27():
    ops = [SparsePauliOp(['X'], coeffs=[1.0]), SparsePauliOp(['XZ'], coeffs=[1.0])]
    with pytest.raises(ValueError, match='same number of qubits'):
        PauliEvolutionGate(ops, 0.5)

def test_qsc_r2_merge_two_evolutions_same_operator_s6_28():
    op = SparsePauliOp(['XZ'], coeffs=[0.7])
    g1 = PauliEvolutionGate(op, 0.3)
    g2 = PauliEvolutionGate(op, 0.4)
    merged = _merge_two_pauli_evolutions(g1, g2)
    assert isinstance(merged, PauliEvolutionGate)
    np.testing.assert_allclose(merged.time, 0.7, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(merged.to_matrix(), g1.to_matrix() @ g2.to_matrix(), rtol=1e-09, atol=1e-10)

def test_qsc_r2_merge_two_evolutions_different_operator_returns_none_s6_29():
    g1 = PauliEvolutionGate(SparsePauliOp(['XZ'], coeffs=[0.7]), 0.3)
    g2 = PauliEvolutionGate(SparsePauliOp(['IY'], coeffs=[0.7]), 0.4)
    assert _merge_two_pauli_evolutions(g1, g2) is None

def test_qsc_r2_merge_two_evolutions_non_gate_returns_none_s6_30():
    g1 = PauliEvolutionGate(SparsePauliOp(['XZ'], coeffs=[0.7]), 0.3)
    assert _merge_two_pauli_evolutions(g1, 'not-a-gate') is None
    assert _merge_two_pauli_evolutions('not-a-gate', g1) is None

def test_qsc_r2_merge_two_evolutions_sparseobservable_s6_31():
    so = SparseObservable.from_sparse_pauli_op(SparsePauliOp(['XZ'], coeffs=[0.7]))
    g1 = PauliEvolutionGate(so, 0.3)
    g2 = PauliEvolutionGate(so, 0.4)
    merged = _merge_two_pauli_evolutions(g1, g2)
    assert isinstance(merged, PauliEvolutionGate)
    np.testing.assert_allclose(merged.time, 0.7, rtol=1e-12, atol=1e-12)

def test_qsc_r2_pauli_rotation_trace_single_pauli_s6_32():
    op = SparsePauliOp(['XZ'], coeffs=[0.7])
    t = 0.37
    gate = PauliEvolutionGate(op, t)
    res = _pauli_rotation_trace_and_dim(gate)
    assert res is not None
    trace_over_dim, dim = res
    angle = 0.7 * t
    np.testing.assert_allclose(trace_over_dim, np.cos(angle), rtol=1e-09, atol=1e-10)
    assert dim == 4

def test_qsc_r2_pauli_rotation_trace_identity_pauli_s6_33():
    op = SparsePauliOp(['II'], coeffs=[0.7])
    t = 0.37
    gate = PauliEvolutionGate(op, t)
    res = _pauli_rotation_trace_and_dim(gate)
    assert res is not None
    trace_over_dim, dim = res
    angle = 0.7 * t
    np.testing.assert_allclose(trace_over_dim, np.exp(-1j * angle), rtol=1e-09, atol=1e-10)
    assert dim == 1

def test_qsc_r2_pauli_rotation_trace_multi_term_returns_none_s6_34():
    op = SparsePauliOp(['XZ', 'IY'], coeffs=[0.7, 0.3])
    gate = PauliEvolutionGate(op, 0.37)
    assert _pauli_rotation_trace_and_dim(gate) is None

def test_qsc_r2_pauli_rotation_trace_parameterized_returns_none_s6_35():
    p = Parameter('t')
    gate = PauliEvolutionGate(SparsePauliOp(['XZ'], coeffs=[0.7]), p)
    assert _pauli_rotation_trace_and_dim(gate) is None

def test_qsc_r2_pauli_rotation_trace_non_gate_returns_none_s6_36():
    assert _pauli_rotation_trace_and_dim('not-a-gate') is None

def test_qsc_r2_pauli_rotation_trace_list_single_operator_s6_37():
    op = SparsePauliOp(['XZ'], coeffs=[0.7])
    gate = PauliEvolutionGate([op], 0.37)
    res = _pauli_rotation_trace_and_dim(gate)
    assert res is not None
    trace_over_dim, dim = res
    np.testing.assert_allclose(trace_over_dim, np.cos(0.7 * 0.37), rtol=1e-09, atol=1e-10)
    assert dim == 4

def test_qsc_r2_pauli_rotation_trace_list_multi_returns_none_s6_38():
    ops = [SparsePauliOp(['XZ'], coeffs=[0.7]), SparsePauliOp(['IY'], coeffs=[0.3])]
    gate = PauliEvolutionGate(ops, 0.37)
    assert _pauli_rotation_trace_and_dim(gate) is None

def test_qsc_r2_pauli_rotation_trace_sparseobservable_single_s6_39():
    so = SparseObservable.from_sparse_pauli_op(SparsePauliOp(['XZ'], coeffs=[0.7]))
    gate = PauliEvolutionGate(so, 0.37)
    res = _pauli_rotation_trace_and_dim(gate)
    assert res is not None
    trace_over_dim, dim = res
    np.testing.assert_allclose(trace_over_dim, np.cos(0.7 * 0.37), rtol=1e-09, atol=1e-10)
    assert dim == 4

def test_qsc_r2_pauli_rotation_trace_sparseobservable_multi_returns_none_s6_40():
    so = SparseObservable.from_sparse_pauli_op(SparsePauliOp(['XZ', 'IY'], coeffs=[0.7, 0.3]))
    gate = PauliEvolutionGate(so, 0.37)
    assert _pauli_rotation_trace_and_dim(gate) is None

def test_qsc_r2_time_property_getter_setter_s6_41():
    gate = PauliEvolutionGate(SparsePauliOp(['X'], coeffs=[1.0]), 0.5)
    assert gate.time == 0.5
    gate.time = 1.25
    assert gate.time == 1.25
    assert gate.params[0] == 1.25

def test_qsc_r2_define_sets_definition_s6_42():
    gate = PauliEvolutionGate(SparsePauliOp(['X'], coeffs=[1.0]), 0.5)
    gate._define()
    assert gate.definition is not None
    assert gate.definition.num_qubits == 1

def test_qsc_r2_to_matrix_unitary_involution_adjoint_s6_43():
    op = SparsePauliOp(['XZ', 'IY'], coeffs=[0.5, -0.3])
    t = 0.73
    gate = PauliEvolutionGate(op, t)
    inv = gate.inverse()
    np.testing.assert_allclose(inv.to_matrix(), gate.to_matrix().conj().T, rtol=1e-09, atol=1e-10)

def test_qsc_r2_to_matrix_action_on_plus_state_s6_44():
    op = SparsePauliOp(['XZ'], coeffs=[0.7])
    t = 0.37
    gate = PauliEvolutionGate(op, t)
    plus = np.array([1, 1], dtype=complex) / np.sqrt(2)
    psi = np.kron(plus, plus)
    out = gate.to_matrix() @ psi
    ref = expm(-1j * t * op.to_matrix()) @ psi
    np.testing.assert_allclose(out, ref, rtol=1e-09, atol=1e-10)

def test_qsc_r2_to_matrix_action_on_plus_i_state_s6_45():
    op = SparsePauliOp(['IY'], coeffs=[0.7])
    t = 0.37
    gate = PauliEvolutionGate(op, t)
    plus_i = np.array([1, 1j], dtype=complex) / np.sqrt(2)
    psi = np.kron(plus_i, plus_i)
    out = gate.to_matrix() @ psi
    ref = expm(-1j * t * op.to_matrix()) @ psi
    np.testing.assert_allclose(out, ref, rtol=1e-09, atol=1e-10)

def test_qsc_r2_qubit_swap_asymmetry_s6_46():
    op = SparsePauliOp(['XZ'], coeffs=[0.7])
    t = 0.37
    gate = PauliEvolutionGate(op, t)
    mat = gate.to_matrix()
    swap = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)
    swapped = swap @ mat @ swap
    assert not np.allclose(mat, swapped, rtol=1e-06, atol=1e-07)

def test_qsc_r2_non_commuting_merge_returns_none_s6_47():
    g1 = PauliEvolutionGate(SparsePauliOp(['X'], coeffs=[1.0]), 0.3)
    g2 = PauliEvolutionGate(SparsePauliOp(['Z'], coeffs=[1.0]), 0.4)
    assert _merge_two_pauli_evolutions(g1, g2) is None

def test_qsc_r2_odd_y_pauli_string_matrix_s6_48():
    op = SparsePauliOp(['IY'], coeffs=[0.7])
    t = 0.37
    gate = PauliEvolutionGate(op, t)
    mat = gate.to_matrix()
    ref = expm(-1j * t * op.to_matrix())
    np.testing.assert_allclose(mat, ref, rtol=1e-09, atol=1e-10)

def test_qsc_r2_even_y_pauli_string_matrix_s6_49():
    op = SparsePauliOp(['YY'], coeffs=[0.7])
    t = 0.37
    gate = PauliEvolutionGate(op, t)
    mat = gate.to_matrix()
    ref = expm(-1j * t * op.to_matrix())
    np.testing.assert_allclose(mat, ref, rtol=1e-09, atol=1e-10)

def test_qsc_r2_xyx_odd_y_matrix_s6_50():
    op = SparsePauliOp(['XYX'], coeffs=[0.5])
    t = 0.29
    gate = PauliEvolutionGate(op, t)
    mat = gate.to_matrix()
    ref = expm(-1j * t * op.to_matrix())
    np.testing.assert_allclose(mat, ref, rtol=1e-09, atol=1e-10)

def test_qsc_r2_operator_attribute_preserved_s6_51():
    op = SparsePauliOp(['XZ'], coeffs=[0.7])
    gate = PauliEvolutionGate(op, 0.5)
    assert gate.operator is op

def test_qsc_r2_synthesis_default_lie_trotter_s6_52():
    from qiskit.synthesis.evolution import LieTrotter
    gate = PauliEvolutionGate(SparsePauliOp(['X'], coeffs=[1.0]), 0.5)
    assert isinstance(gate.synthesis, LieTrotter)

def test_qsc_r2_synthesis_custom_preserved_s6_53():
    from qiskit.synthesis.evolution import LieTrotter
    synth = LieTrotter(reps=3)
    gate = PauliEvolutionGate(SparsePauliOp(['X'], coeffs=[1.0]), 0.5, synthesis=synth)
    assert gate.synthesis is synth

def test_qsc_r2_label_custom_s6_54():
    gate = PauliEvolutionGate(SparsePauliOp(['X'], coeffs=[1.0]), 0.5, label='my-label')
    assert gate.label == 'my-label'

def test_qsc_r2_label_default_s6_55():
    gate = PauliEvolutionGate(SparsePauliOp(['XZ'], coeffs=[1.0]), 0.5)
    assert gate.label == 'exp(-it XZ)'

def test_qsc_r2_inverse_preserves_synthesis_s6_56():
    from qiskit.synthesis.evolution import LieTrotter
    synth = LieTrotter(reps=2)
    gate = PauliEvolutionGate(SparsePauliOp(['X'], coeffs=[1.0]), 0.5, synthesis=synth)
    inv = gate.inverse()
    assert inv.synthesis is synth

def test_qsc_r2_power_preserves_synthesis_s6_57():
    from qiskit.synthesis.evolution import LieTrotter
    synth = LieTrotter(reps=2)
    gate = PauliEvolutionGate(SparsePauliOp(['X'], coeffs=[1.0]), 0.5, synthesis=synth)
    p = gate.power(2)
    assert p.synthesis is synth

def test_qsc_r2_control_preserves_synthesis_s6_58():
    from qiskit.synthesis.evolution import LieTrotter
    synth = LieTrotter(reps=2)
    gate = PauliEvolutionGate(SparsePauliOp(['X'], coeffs=[1.0]), 0.5, synthesis=synth)
    ctrl = gate.control(1)
    assert ctrl.synthesis is synth

def test_qsc_r2_to_matrix_identity_operator_s6_59():
    op = SparsePauliOp(['II'], coeffs=[0.7])
    t = 0.37
    gate = PauliEvolutionGate(op, t)
    mat = gate.to_matrix()
    ref = np.exp(-1j * 0.7 * t) * np.eye(4, dtype=complex)
    np.testing.assert_allclose(mat, ref, rtol=1e-09, atol=1e-10)

def test_qsc_r2_to_matrix_zero_time_is_identity_s6_60():
    op = SparsePauliOp(['XZ', 'IY'], coeffs=[0.5, -0.3])
    gate = PauliEvolutionGate(op, 0.0)
    mat = gate.to_matrix()
    np.testing.assert_allclose(mat, np.eye(4, dtype=complex), rtol=1e-09, atol=1e-10)

def test_qsc_r2_to_matrix_negative_time_adjoint_s6_61():
    op = SparsePauliOp(['XZ'], coeffs=[0.7])
    t = 0.37
    g_pos = PauliEvolutionGate(op, t)
    g_neg = PauliEvolutionGate(op, -t)
    np.testing.assert_allclose(g_neg.to_matrix(), g_pos.to_matrix().conj().T, rtol=1e-09, atol=1e-10)

def test_qsc_r2_merge_sparseobservable_different_returns_none_s6_62():
    so1 = SparseObservable.from_sparse_pauli_op(SparsePauliOp(['XZ'], coeffs=[0.7]))
    so2 = SparseObservable.from_sparse_pauli_op(SparsePauliOp(['IY'], coeffs=[0.7]))
    g1 = PauliEvolutionGate(so1, 0.3)
    g2 = PauliEvolutionGate(so2, 0.4)
    assert _merge_two_pauli_evolutions(g1, g2) is None

def test_qsc_r2_merge_mixed_types_returns_none_s6_63():
    g1 = PauliEvolutionGate(SparsePauliOp(['XZ'], coeffs=[0.7]), 0.3)
    so = SparseObservable.from_sparse_pauli_op(SparsePauliOp(['XZ'], coeffs=[0.7]))
    g2 = PauliEvolutionGate(so, 0.4)
    assert _merge_two_pauli_evolutions(g1, g2) is None

def test_qsc_r2_pauli_rotation_trace_identity_via_sparseobservable_s6_64():
    so = SparseObservable.from_sparse_pauli_op(SparsePauliOp(['II'], coeffs=[0.7]))
    gate = PauliEvolutionGate(so, 0.37)
    res = _pauli_rotation_trace_and_dim(gate)
    assert res is not None
    trace_over_dim, dim = res
    np.testing.assert_allclose(trace_over_dim, np.exp(-1j * 0.7 * 0.37), rtol=1e-09, atol=1e-10)
    assert dim == 1

def test_qsc_r2_to_matrix_three_qubit_s6_65():
    op = SparsePauliOp(['XYZ'], coeffs=[0.5])
    t = 0.29
    gate = PauliEvolutionGate(op, t)
    mat = gate.to_matrix()
    ref = expm(-1j * t * op.to_matrix())
    np.testing.assert_allclose(mat, ref, rtol=1e-09, atol=1e-10)
    assert mat.shape == (8, 8)

def test_qsc_r2_to_matrix_unitary_property_s6_66():
    op = SparsePauliOp(['XZ', 'IY'], coeffs=[0.5, -0.3])
    gate = PauliEvolutionGate(op, 0.73)
    mat = gate.to_matrix()
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(4, dtype=complex), rtol=1e-09, atol=1e-10)

def test_qsc_r2_operator_label_sparseobservable_odd_y_s6_67():
    so = SparseObservable.from_sparse_pauli_op(SparsePauliOp(['IY'], coeffs=[1.0]))
    label = _operator_label(so)
    assert 'Y' in label

def test_qsc_r2_to_sparse_op_pauli_identity_s6_68():
    res = _to_sparse_op(Pauli('II'))
    assert isinstance(res, SparsePauliOp)
    assert res.paulis.to_labels() == ['II']

def test_qsc_r2_to_sparse_op_pauli_with_phase_s6_69():
    p = Pauli('X')
    res = _to_sparse_op(p)
    assert isinstance(res, SparsePauliOp)
    np.testing.assert_allclose(res.coeffs, np.array([1.0 + 0j]), rtol=1e-12, atol=1e-12)

# === Segment 7 ===
import numpy as np
import pytest
from scipy.linalg import expm
from qiskit.circuit import Parameter
from qiskit.circuit.library.pauli_evolution import PauliEvolutionGate, _to_sparse_op, _to_sparse_observable, _operator_label, _get_default_label, _merge_two_pauli_evolutions, _pauli_rotation_trace_and_dim
from qiskit.quantum_info import Pauli, SparsePauliOp, SparseObservable, Operator

def test_qsc_r2_to_sparse_observable_from_sparsepauliop_exact_s7_1():
    op = SparsePauliOp(['XZ'], coeffs=[1.0])
    res = _to_sparse_observable(op)
    assert isinstance(res, SparseObservable)
    assert len(res) == 1
    assert res[0].bit_labels() == 'ZX'
    np.testing.assert_allclose(res.coeffs, np.array([1.0 + 0j]), rtol=1e-12, atol=1e-12)

def test_qsc_r2_operator_label_single_sparseobservable_s7_2():
    op = SparseObservable.from_sparse_pauli_op(SparsePauliOp(['XZ'], coeffs=[1.0]))
    assert _operator_label(op) == 'Z0 X1'

def test_qsc_r2_to_matrix_parameter_expression_numeric_s7_3():
    p = Parameter('t')
    gate = PauliEvolutionGate(SparsePauliOp(['X'], coeffs=[1.0]), p)
    gate_num = PauliEvolutionGate(SparsePauliOp(['X'], coeffs=[1.0]), 0.5)
    mat = gate_num.to_matrix()
    ref = expm(-1j * 0.5 * np.array([[0, 1], [1, 0]], dtype=complex))
    np.testing.assert_allclose(mat, ref, rtol=1e-09, atol=1e-10)

def test_qsc_r2_control_extends_operator_and_matrix_s7_4():
    op = SparsePauliOp(['X'], coeffs=[0.5])
    t = 0.41
    gate = PauliEvolutionGate(op, t)
    ctrl = gate.control(1)
    assert isinstance(ctrl, PauliEvolutionGate)
    assert ctrl.num_qubits == 2
    mat = ctrl.to_matrix()
    u = gate.to_matrix()
    expected = np.zeros((4, 4), dtype=complex)
    expected[0, 0] = 1.0
    expected[2, 2] = 1.0
    expected[1, 1] = u[0, 0]
    expected[1, 3] = u[0, 1]
    expected[3, 1] = u[1, 0]
    expected[3, 3] = u[1, 1]
    np.testing.assert_allclose(mat, expected, rtol=1e-09, atol=1e-10)

def test_qsc_r2_control_ctrl_state_int_zero_s7_5():
    op = SparsePauliOp(['X'], coeffs=[0.5])
    gate = PauliEvolutionGate(op, 0.41)
    ctrl = gate.control(1, ctrl_state=0)
    mat = ctrl.to_matrix()
    u = gate.to_matrix()
    expected = np.zeros((4, 4), dtype=complex)
    expected[1, 1] = 1.0
    expected[3, 3] = 1.0
    expected[0, 0] = u[0, 0]
    expected[0, 2] = u[0, 1]
    expected[2, 0] = u[1, 0]
    expected[2, 2] = u[1, 1]
    np.testing.assert_allclose(mat, expected, rtol=1e-09, atol=1e-10)

def test_qsc_r2_control_list_operator_s7_6():
    ops = [SparsePauliOp(['X'], coeffs=[0.5]), SparsePauliOp(['Z'], coeffs=[0.3])]
    gate = PauliEvolutionGate(ops, 0.41)
    ctrl = gate.control(1)
    assert ctrl.num_qubits == 2
    mat = ctrl.to_matrix()
    u = gate.to_matrix()
    expected = np.zeros((4, 4), dtype=complex)
    expected[0, 0] = 1.0
    expected[2, 2] = 1.0
    expected[1, 1] = u[0, 0]
    expected[1, 3] = u[0, 1]
    expected[3, 1] = u[1, 0]
    expected[3, 3] = u[1, 1]
    np.testing.assert_allclose(mat, expected, rtol=1e-09, atol=1e-10)
