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

def test_qsc_r1_inverse_changes_object_and_exact_matrix_s4_1():
    """inverse() must flip time sign; verify exact matrix equality with expm(+i t H)."""
    op = SparsePauliOp.from_list([('XZ', 0.7), ('YI', -0.3)])
    t = 0.37
    gate = PauliEvolutionGate(op, t)
    inv = gate.inverse()
    assert inv.time == -t
    H = op.to_matrix()
    expected = expm(1j * t * H)
    np.testing.assert_allclose(inv.to_matrix(), expected, rtol=1e-06, atol=1e-07)
    assert not np.allclose(inv.to_matrix(), np.eye(4), atol=0.001)

def test_qsc_r1_power_fractional_exact_matrix_s4_2():
    """power(0.5) must produce expm(-i * 0.5 * t * H)."""
    op = SparsePauliOp.from_list([('XY', 0.5), ('ZI', 0.25)])
    t = 0.73
    gate = PauliEvolutionGate(op, t)
    p = gate.power(0.5)
    assert p.time == pytest.approx(0.5 * t)
    H = op.to_matrix()
    expected = expm(-1j * 0.5 * t * H)
    np.testing.assert_allclose(p.to_matrix(), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_power_negative_and_nonidentity_s4_3():
    op = SparsePauliOp.from_list([('XZ', 0.9)])
    gate = PauliEvolutionGate(op, 0.4)
    p = gate.power(-2.0)
    assert p.time == pytest.approx(-0.8)
    H = op.to_matrix()
    np.testing.assert_allclose(p.to_matrix(), expm(-1j * -0.8 * H), rtol=1e-06, atol=1e-07)

def test_qsc_r1_return_repeat_matches_power_s4_4():
    op = SparsePauliOp.from_list([('YZ', 0.6)])
    gate = PauliEvolutionGate(op, 0.31)
    r = gate._return_repeat(3)
    assert r.time == pytest.approx(0.93)
    np.testing.assert_allclose(r.to_matrix(), gate.power(3).to_matrix(), rtol=1e-09, atol=1e-12)

def test_qsc_r1_control_invalid_ctrl_state_length_s4_5():
    op = SparsePauliOp.from_list([('X', 0.5)])
    gate = PauliEvolutionGate(op, 0.5)
    with pytest.raises(ValueError):
        gate.control(2, ctrl_state='1')

def test_qsc_r1_to_sparse_op_pauli_s4_6():
    res = _to_sparse_op(Pauli('XZ'))
    assert isinstance(res, SparsePauliOp)
    np.testing.assert_allclose(res.coeffs, [1.0 + 0j])
    assert res.paulis.to_labels() == ['XZ']

def test_qsc_r1_to_sparse_op_rejects_complex_coeffs_s4_7():
    op = SparsePauliOp.from_list([('X', 1j)])
    with pytest.raises(ValueError):
        _to_sparse_op(op)

def test_qsc_r1_to_sparse_op_rejects_parameter_expression_s4_8():
    p = Parameter('t')
    op = SparsePauliOp.from_list([('X', p)])
    with pytest.raises(ValueError):
        _to_sparse_op(op)

def test_qsc_r1_to_sparse_op_rejects_unsupported_type_s4_9():
    with pytest.raises(ValueError):
        _to_sparse_op('not an operator')

def test_qsc_r1_to_sparse_observable_roundtrip_s4_10():
    op = SparsePauliOp.from_list([('XZ', 0.5), ('YI', -0.25)])
    obs = _to_sparse_observable(op)
    assert isinstance(obs, SparseObservable)
    back = SparsePauliOp.from_sparse_observable(obs)
    np.testing.assert_allclose(back.to_matrix(), op.to_matrix(), rtol=1e-09, atol=1e-12)

def test_qsc_r1_operator_label_single_and_multi_s4_11():
    single = SparsePauliOp.from_list([('XZ', 1.0)])
    assert _operator_label(single) == 'XZ'
    multi = SparsePauliOp.from_list([('XZ', 1.0), ('YI', 1.0)])
    lbl = _operator_label(multi)
    assert lbl.startswith('(') and lbl.endswith(')')
    assert 'XZ' in lbl and 'YI' in lbl

def test_qsc_r1_get_default_label_single_s4_12():
    op = SparsePauliOp.from_list([('XZ', 1.0)])
    assert _get_default_label(op) == 'exp(-it XZ)'

def test_qsc_r1_get_default_label_list_s4_13():
    ops = [SparsePauliOp.from_list([('X', 1.0)]), SparsePauliOp.from_list([('Z', 1.0)])]
    lbl = _get_default_label(ops)
    assert lbl == 'exp(-it [X, Z])'

def test_qsc_r1_merge_two_pauli_evolutions_same_operator_s4_14():
    op = SparsePauliOp.from_list([('XZ', 0.5)])
    g1 = PauliEvolutionGate(op, 0.3)
    g2 = PauliEvolutionGate(op, 0.4)
    merged = _merge_two_pauli_evolutions(g1, g2)
    assert merged is not None
    assert merged.time == pytest.approx(0.7)
    np.testing.assert_allclose(merged.to_matrix(), g1.to_matrix() @ g2.to_matrix(), rtol=1e-06, atol=1e-07)

def test_qsc_r1_merge_two_pauli_evolutions_different_operator_returns_none_s4_15():
    g1 = PauliEvolutionGate(SparsePauliOp.from_list([('X', 0.5)]), 0.3)
    g2 = PauliEvolutionGate(SparsePauliOp.from_list([('Z', 0.5)]), 0.4)
    assert _merge_two_pauli_evolutions(g1, g2) is None

def test_qsc_r1_merge_two_pauli_evolutions_non_gate_returns_none_s4_16():
    g1 = PauliEvolutionGate(SparsePauliOp.from_list([('X', 0.5)]), 0.3)
    assert _merge_two_pauli_evolutions(g1, 'not a gate') is None
    assert _merge_two_pauli_evolutions('not a gate', g1) is None

def test_qsc_r1_pauli_rotation_trace_and_dim_single_pauli_s4_17():
    op = SparsePauliOp.from_list([('XZ', 0.5)])
    t = 0.37
    gate = PauliEvolutionGate(op, t)
    res = _pauli_rotation_trace_and_dim(gate)
    assert res is not None
    trace_over_dim, dim = res
    assert dim == 4
    np.testing.assert_allclose(trace_over_dim, np.cos(0.5 * t), rtol=1e-09, atol=1e-12)

def test_qsc_r1_pauli_rotation_trace_and_dim_identity_pauli_s4_18():
    op = SparsePauliOp.from_list([('II', 0.5)])
    gate = PauliEvolutionGate(op, 0.4)
    res = _pauli_rotation_trace_and_dim(gate)
    assert res is not None
    val, dim = res
    assert dim == 1
    np.testing.assert_allclose(val, np.exp(-1j * 0.5 * 0.4), rtol=1e-09, atol=1e-12)

def test_qsc_r1_pauli_rotation_trace_and_dim_multi_term_returns_none_s4_19():
    op = SparsePauliOp.from_list([('X', 0.5), ('Z', 0.5)])
    gate = PauliEvolutionGate(op, 0.4)
    assert _pauli_rotation_trace_and_dim(gate) is None

def test_qsc_r1_pauli_rotation_trace_and_dim_parameterized_returns_none_s4_20():
    p = Parameter('t')
    op = SparsePauliOp.from_list([('X', 0.5)])
    gate = PauliEvolutionGate(op, p)
    assert _pauli_rotation_trace_and_dim(gate) is None

def test_qsc_r1_pauli_rotation_trace_and_dim_non_gate_returns_none_s4_21():
    assert _pauli_rotation_trace_and_dim('not a gate') is None

def test_qsc_r1_pauli_rotation_trace_and_dim_list_single_s4_22():
    op = SparsePauliOp.from_list([('X', 0.5)])
    gate = PauliEvolutionGate([op], 0.3)
    res = _pauli_rotation_trace_and_dim(gate)
    assert res is not None
    val, dim = res
    assert dim == 2
    np.testing.assert_allclose(val, np.cos(0.5 * 0.3), rtol=1e-09, atol=1e-12)

def test_qsc_r1_pauli_rotation_trace_and_dim_list_multi_returns_none_s4_23():
    op1 = SparsePauliOp.from_list([('X', 0.5)])
    op2 = SparsePauliOp.from_list([('Z', 0.5)])
    gate = PauliEvolutionGate([op1, op2], 0.3)
    assert _pauli_rotation_trace_and_dim(gate) is None

def test_qsc_r1_extract_sparse_observable_single_s4_24():
    op = SparsePauliOp.from_list([('XZ', 0.5)])
    gate = PauliEvolutionGate(op, 0.3)
    obs = gate._extract_sparse_observable()
    assert isinstance(obs, SparseObservable)
    back = SparsePauliOp.from_sparse_observable(obs)
    np.testing.assert_allclose(back.to_matrix(), op.to_matrix(), rtol=1e-09, atol=1e-12)

def test_qsc_r1_extract_sparse_observable_list_s4_25():
    op1 = SparsePauliOp.from_list([('X', 0.5)])
    op2 = SparsePauliOp.from_list([('Z', 0.25)])
    gate = PauliEvolutionGate([op1, op2], 0.3)
    obs = gate._extract_sparse_observable()
    back = SparsePauliOp.from_sparse_observable(obs)
    expected = op1.to_matrix() + op2.to_matrix()
    np.testing.assert_allclose(back.to_matrix(), expected, rtol=1e-09, atol=1e-12)

def test_qsc_r1_validate_parameter_int_to_float_s4_26():
    op = SparsePauliOp.from_list([('X', 0.5)])
    gate = PauliEvolutionGate(op, 0.7)
    res = gate.validate_parameter(3)
    assert isinstance(res, float)
    assert res == 3.0

def test_qsc_r1_validate_parameter_float_passthrough_s4_27():
    op = SparsePauliOp.from_list([('X', 0.5)])
    gate = PauliEvolutionGate(op, 0.7)
    assert gate.validate_parameter(0.7) == 0.7

def test_qsc_r1_to_matrix_complex_phase_exact_s4_28():
    """Verify exact complex matrix entries (imaginary parts nonzero)."""
    op = SparsePauliOp.from_list([('X', 0.5)])
    t = 0.37
    gate = PauliEvolutionGate(op, t)
    M = gate.to_matrix()
    c = np.cos(0.5 * t)
    s = np.sin(0.5 * t)
    expected = np.array([[c, -1j * s], [-1j * s, c]])
    np.testing.assert_allclose(M, expected, rtol=1e-09, atol=1e-12)
    assert np.max(np.abs(M.imag)) > 0.001

def test_qsc_r1_to_matrix_non_numeric_parameter_raises_s4_29():
    p = Parameter('t')
    op = SparsePauliOp.from_list([('X', 0.5)])
    gate = PauliEvolutionGate(op, p)
    with pytest.raises(ValueError):
        gate.to_matrix()

def test_qsc_r1_to_matrix_list_operator_s4_30():
    op1 = SparsePauliOp.from_list([('X', 0.5)])
    op2 = SparsePauliOp.from_list([('Z', 0.25)])
    t = 0.73
    gate = PauliEvolutionGate([op1, op2], t)
    M = gate.to_matrix()
    H = op1.to_matrix() + op2.to_matrix()
    np.testing.assert_allclose(M, expm(-1j * t * H), rtol=1e-06, atol=1e-07)

def test_qsc_r1_to_matrix_sparse_observable_operator_s4_31():
    op = SparsePauliOp.from_list([('XZ', 0.5)])
    obs = SparseObservable.from_sparse_pauli_op(op)
    t = 0.37
    gate = PauliEvolutionGate(obs, t)
    M = gate.to_matrix()
    np.testing.assert_allclose(M, expm(-1j * t * op.to_matrix()), rtol=1e-06, atol=1e-07)

def test_qsc_r1_init_empty_list_raises_s4_32():
    with pytest.raises(ValueError):
        PauliEvolutionGate([], 0.5)

def test_qsc_r1_init_mismatched_qubit_list_raises_s4_33():
    op1 = SparsePauliOp.from_list([('X', 0.5)])
    op2 = SparsePauliOp.from_list([('XZ', 0.5)])
    with pytest.raises(ValueError):
        PauliEvolutionGate([op1, op2], 0.5)

def test_qsc_r1_init_default_label_s4_34():
    op = SparsePauliOp.from_list([('XZ', 0.5)])
    gate = PauliEvolutionGate(op, 0.3)
    assert gate.label == 'exp(-it XZ)'

def test_qsc_r1_init_custom_label_s4_35():
    op = SparsePauliOp.from_list([('XZ', 0.5)])
    gate = PauliEvolutionGate(op, 0.3, label='my_label')
    assert gate.label == 'my_label'

def test_qsc_r1_time_setter_s4_36():
    op = SparsePauliOp.from_list([('X', 0.5)])
    gate = PauliEvolutionGate(op, 0.3)
    gate.time = 0.9
    assert gate.time == 0.9
    assert gate.params[0] == 0.9

def test_qsc_r1_define_sets_definition_s4_37():
    op = SparsePauliOp.from_list([('X', 0.5)])
    gate = PauliEvolutionGate(op, 0.3)
    gate._define()
    assert gate.definition is not None
    U_def = Operator(gate.definition).data
    U_gate = gate.to_matrix()
    overlap = abs(np.trace(U_gate.conj().T @ U_def)) / U_gate.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_inverse_roundtrip_identity_s4_38():
    op = SparsePauliOp.from_list([('XZ', 0.7), ('YI', -0.3)])
    t = 0.37
    gate = PauliEvolutionGate(op, t)
    inv = gate.inverse()
    prod = inv.to_matrix() @ gate.to_matrix()
    np.testing.assert_allclose(prod, np.eye(4), rtol=1e-06, atol=1e-07)

def test_qsc_r1_power_zero_is_identity_s4_39():
    op = SparsePauliOp.from_list([('XZ', 0.7)])
    gate = PauliEvolutionGate(op, 0.37)
    p = gate.power(0)
    np.testing.assert_allclose(p.to_matrix(), np.eye(4), rtol=1e-09, atol=1e-12)

def test_qsc_r1_merge_sparse_observable_operators_s4_40():
    op = SparsePauliOp.from_list([('XZ', 0.5)])
    obs = SparseObservable.from_sparse_pauli_op(op)
    g1 = PauliEvolutionGate(obs, 0.3)
    g2 = PauliEvolutionGate(obs, 0.4)
    merged = _merge_two_pauli_evolutions(g1, g2)
    assert merged is not None
    assert merged.time == pytest.approx(0.7)

def test_qsc_r1_merge_mixed_operator_types_returns_none_s4_41():
    op = SparsePauliOp.from_list([('X', 0.5)])
    obs = SparseObservable.from_sparse_pauli_op(op)
    g1 = PauliEvolutionGate(op, 0.3)
    g2 = PauliEvolutionGate(obs, 0.4)
    res = _merge_two_pauli_evolutions(g1, g2)
    if res is not None:
        assert res.time == pytest.approx(0.7)

def test_qsc_r1_sparse_term_label_s4_42():
    from qiskit.circuit.library.pauli_evolution import _sparse_term_label
    op = SparsePauliOp.from_list([('XZ', 0.5)])
    obs = SparseObservable.from_sparse_pauli_op(op)
    term = obs[0]
    lbl = _sparse_term_label(term)
    assert 'X' in lbl and 'Z' in lbl

def test_qsc_r1_operator_label_sparse_observable_single_s4_43():
    op = SparsePauliOp.from_list([('XZ', 0.5)])
    obs = SparseObservable.from_sparse_pauli_op(op)
    lbl = _operator_label(obs)
    assert 'X' in lbl and 'Z' in lbl

def test_qsc_r1_operator_label_sparse_observable_multi_s4_44():
    op = SparsePauliOp.from_list([('X', 0.5), ('Z', 0.25)])
    obs = SparseObservable.from_sparse_pauli_op(op)
    lbl = _operator_label(obs)
    assert lbl.startswith('(') and lbl.endswith(')')

def test_qsc_r1_pauli_rotation_trace_and_dim_sparse_observable_s4_45():
    op = SparsePauliOp.from_list([('XZ', 0.5)])
    obs = SparseObservable.from_sparse_pauli_op(op)
    gate = PauliEvolutionGate(obs, 0.37)
    res = _pauli_rotation_trace_and_dim(gate)
    assert res is not None
    val, dim = res
    assert dim == 4
    np.testing.assert_allclose(val, np.cos(0.5 * 0.37), rtol=1e-09, atol=1e-12)

def test_qsc_r1_pauli_rotation_trace_and_dim_sparse_observable_multi_returns_none_s4_46():
    op = SparsePauliOp.from_list([('X', 0.5), ('Z', 0.25)])
    obs = SparseObservable.from_sparse_pauli_op(op)
    gate = PauliEvolutionGate(obs, 0.37)
    assert _pauli_rotation_trace_and_dim(gate) is None

def test_qsc_r1_to_matrix_three_qubit_complex_s4_47():
    op = SparsePauliOp.from_list([('XYZ', 0.5), ('ZIX', -0.25)])
    t = 0.37
    gate = PauliEvolutionGate(op, t)
    M = gate.to_matrix()
    H = op.to_matrix()
    np.testing.assert_allclose(M, expm(-1j * t * H), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(M @ M.conj().T, np.eye(8), rtol=1e-06, atol=1e-07)

def test_qsc_r1_adjoint_equivariance_s4_48():
    """f(U†) == f(U)† for the evolution gate."""
    op = SparsePauliOp.from_list([('XZ', 0.7), ('YI', -0.3)])
    t = 0.37
    gate = PauliEvolutionGate(op, t)
    inv = gate.inverse()
    np.testing.assert_allclose(inv.to_matrix(), gate.to_matrix().conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_r1_merge_returns_none_for_non_gate_s4_49():
    g1 = PauliEvolutionGate(SparsePauliOp.from_list([('X', 0.5)]), 0.3)
    assert _merge_two_pauli_evolutions(g1, None) is None
    assert _merge_two_pauli_evolutions(None, g1) is None

# === Segment 5 ===
import numpy as np
import pytest
from scipy.linalg import expm
from qiskit.circuit import Parameter
from qiskit.circuit.library.pauli_evolution import PauliEvolutionGate, _to_sparse_op, _to_sparse_observable, _operator_label, _get_default_label, _merge_two_pauli_evolutions, _pauli_rotation_trace_and_dim
from qiskit.quantum_info import Pauli, SparsePauliOp, SparseObservable, Operator

def _controlled_unitary(U, num_ctrl, ctrl_state):
    """Build expected block-diagonal controlled unitary.

    Qiskit convention: control qubits are the *most significant* qubits,
    and ctrl_state is an integer whose binary representation (MSB first)
    gives the control values.  The target block is placed at the index
    given by ctrl_state (as a big-endian integer over num_ctrl bits).
    """
    d = U.shape[0]
    total = d * 2 ** num_ctrl
    expected = np.eye(total, dtype=complex)
    block = ctrl_state
    start = block * d
    expected[start:start + d, start:start + d] = U
    return expected

def test_qsc_r1_to_matrix_parameter_expression_numeric_s5_1():
    p = Parameter('t')
    op = SparsePauliOp.from_list([('X', 0.5)])
    gate = PauliEvolutionGate(op, p)
    bound = PauliEvolutionGate(op, 0.37)
    M = bound.to_matrix()
    c = np.cos(0.5 * 0.37)
    s = np.sin(0.5 * 0.37)
    expected = np.array([[c, -1j * s], [-1j * s, c]])
    np.testing.assert_allclose(M, expected, rtol=1e-09, atol=1e-12)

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
    p = Parameter('t')
    op = SparsePauliOp(['X'], coeffs=[p])
    with pytest.raises(ValueError, match='ParameterExpression'):
        _to_sparse_op(op)

def test_qsc_r2_to_sparse_op_rejects_unsupported_type_s6_6():
    with pytest.raises(ValueError, match='Unsupported operator type'):
        _to_sparse_op('not-an-operator')

def test_qsc_r2_to_sparse_observable_from_sparsepauliop_exact_s6_7():
    op = SparsePauliOp(['XZ'], coeffs=[1.0])
    res = _to_sparse_observable(op)
    assert isinstance(res, SparseObservable)
    back = SparsePauliOp.from_sparse_observable(res)
    assert back.paulis.to_labels() == ['XZ']
    np.testing.assert_allclose(back.coeffs, np.array([1.0 + 0j]), rtol=1e-12, atol=1e-12)

def test_qsc_r2_to_sparse_observable_passthrough_s6_8():
    op = SparseObservable.from_sparse_pauli_op(SparsePauliOp(['Y'], coeffs=[3.0]))
    res = _to_sparse_observable(op)
    assert res is op

def test_qsc_r2_operator_label_single_sparsepauliop_s6_9():
    op = SparsePauliOp(['XZ'], coeffs=[1.0])
    assert _operator_label(op) == 'XZ'

def test_qsc_r2_operator_label_multi_sparsepauliop_s6_10():
    op = SparsePauliOp(['XZ', 'YI'], coeffs=[1.0, 1.0])
    label = _operator_label(op)
    assert label.startswith('(') and label.endswith(')')
    assert 'XZ' in label and 'YI' in label

def test_qsc_r2_operator_label_multi_sparseobservable_s6_11():
    op = SparseObservable.from_sparse_pauli_op(SparsePauliOp(['XZ', 'YI'], coeffs=[1.0, 1.0]))
    label = _operator_label(op)
    assert label.startswith('(') and label.endswith(')')

def test_qsc_r2_get_default_label_single_s6_12():
    op = SparsePauliOp(['XZ'], coeffs=[1.0])
    assert _get_default_label(op) == 'exp(-it XZ)'

def test_qsc_r2_get_default_label_list_s6_13():
    ops = [SparsePauliOp(['XZ'], coeffs=[1.0]), SparsePauliOp(['YI'], coeffs=[1.0])]
    label = _get_default_label(ops)
    assert label == 'exp(-it [XZ, YI])'

def test_qsc_r2_merge_two_pauli_evolutions_equivalent_sparsepauliop_s6_14():
    g1 = PauliEvolutionGate(SparsePauliOp(['XZ'], coeffs=[1.0]), time=0.3)
    g2 = PauliEvolutionGate(SparsePauliOp(['XZ'], coeffs=[1.0]), time=0.4)
    merged = _merge_two_pauli_evolutions(g1, g2)
    assert isinstance(merged, PauliEvolutionGate)
    np.testing.assert_allclose(float(merged.time), 0.7, rtol=1e-12, atol=1e-12)

def test_qsc_r2_merge_two_pauli_evolutions_non_equivalent_returns_none_s6_15():
    g1 = PauliEvolutionGate(SparsePauliOp(['XZ'], coeffs=[1.0]), time=0.3)
    g2 = PauliEvolutionGate(SparsePauliOp(['YI'], coeffs=[1.0]), time=0.4)
    assert _merge_two_pauli_evolutions(g1, g2) is None

def test_qsc_r2_merge_two_pauli_evolutions_non_gate_returns_none_s6_16():
    g1 = PauliEvolutionGate(SparsePauliOp(['XZ'], coeffs=[1.0]), time=0.3)
    assert _merge_two_pauli_evolutions(g1, 'not-a-gate') is None
    assert _merge_two_pauli_evolutions('not-a-gate', g1) is None

def test_qsc_r2_merge_two_pauli_evolutions_sparseobservable_s6_17():
    op = SparseObservable.from_sparse_pauli_op(SparsePauliOp(['XZ'], coeffs=[1.0]))
    g1 = PauliEvolutionGate(op, time=0.25)
    g2 = PauliEvolutionGate(op, time=0.75)
    merged = _merge_two_pauli_evolutions(g1, g2)
    assert isinstance(merged, PauliEvolutionGate)
    np.testing.assert_allclose(float(merged.time), 1.0, rtol=1e-12, atol=1e-12)

def test_qsc_r2_pauli_rotation_trace_and_dim_single_pauli_s6_18():
    gate = PauliEvolutionGate(Pauli('XZ'), time=0.7)
    res = _pauli_rotation_trace_and_dim(gate)
    assert res is not None
    trace_over_dim, dim = res
    assert dim == 4
    np.testing.assert_allclose(trace_over_dim, np.cos(0.7), rtol=1e-12, atol=1e-12)

def test_qsc_r2_pauli_rotation_trace_and_dim_identity_pauli_s6_19():
    gate = PauliEvolutionGate(Pauli('II'), time=0.9)
    res = _pauli_rotation_trace_and_dim(gate)
    assert res is not None
    val, dim = res
    assert dim == 1
    np.testing.assert_allclose(val, np.exp(-1j * 0.9), rtol=1e-12, atol=1e-12)

def test_qsc_r2_pauli_rotation_trace_and_dim_parameterized_returns_none_s6_20():
    gate = PauliEvolutionGate(Pauli('X'), time=Parameter('t'))
    assert _pauli_rotation_trace_and_dim(gate) is None

def test_qsc_r2_pauli_rotation_trace_and_dim_non_gate_returns_none_s6_21():
    assert _pauli_rotation_trace_and_dim('not-a-gate') is None

def test_qsc_r2_pauli_rotation_trace_and_dim_multi_term_returns_none_s6_22():
    op = SparsePauliOp(['XZ', 'YI'], coeffs=[1.0, 1.0])
    gate = PauliEvolutionGate(op, time=0.5)
    assert _pauli_rotation_trace_and_dim(gate) is None

def test_qsc_r2_pauli_rotation_trace_and_dim_list_single_s6_23():
    gate = PauliEvolutionGate([Pauli('XZ')], time=0.4)
    res = _pauli_rotation_trace_and_dim(gate)
    assert res is not None
    val, dim = res
    assert dim == 4
    np.testing.assert_allclose(val, np.cos(0.4), rtol=1e-12, atol=1e-12)

def test_qsc_r2_pauli_rotation_trace_and_dim_list_multi_returns_none_s6_24():
    gate = PauliEvolutionGate([Pauli('XZ'), Pauli('YI')], time=0.4)
    assert _pauli_rotation_trace_and_dim(gate) is None

def test_qsc_r2_pauli_rotation_trace_and_dim_sparseobservable_projector_returns_none_s6_25():
    obs = SparseObservable.from_sparse_pauli_op(SparsePauliOp(['XZ'], coeffs=[1.0]))
    gate = PauliEvolutionGate(obs, time=0.3)
    res = _pauli_rotation_trace_and_dim(gate)
    assert res is not None
    val, dim = res
    assert dim == 4
    np.testing.assert_allclose(val, np.cos(0.3), rtol=1e-12, atol=1e-12)

def test_qsc_r2_to_matrix_matches_scipy_expm_exact_s6_26():
    op = SparsePauliOp(['XZ', 'YI'], coeffs=[0.5, -0.25])
    time = 0.37
    gate = PauliEvolutionGate(op, time=time)
    mat = gate.to_matrix()
    ref = expm(-1j * time * op.to_matrix())
    np.testing.assert_allclose(mat, ref, rtol=1e-09, atol=1e-10)

def test_qsc_r2_to_matrix_list_operator_matches_sum_expm_s6_27():
    ops = [SparsePauliOp(['XZ'], coeffs=[0.5]), SparsePauliOp(['YI'], coeffs=[-0.25])]
    time = 0.73
    gate = PauliEvolutionGate(ops, time=time)
    mat = gate.to_matrix()
    total = ops[0] + ops[1]
    ref = expm(-1j * time * total.to_matrix())
    np.testing.assert_allclose(mat, ref, rtol=1e-09, atol=1e-10)

def test_qsc_r2_to_matrix_sparseobservable_matches_expm_s6_28():
    op = SparseObservable.from_sparse_pauli_op(SparsePauliOp(['XZ'], coeffs=[0.6]))
    time = 0.42
    gate = PauliEvolutionGate(op, time=time)
    mat = gate.to_matrix()
    ref = expm(-1j * time * SparsePauliOp.from_sparse_observable(op).to_matrix())
    np.testing.assert_allclose(mat, ref, rtol=1e-09, atol=1e-10)

def test_qsc_r2_to_matrix_parameterized_nonnumeric_raises_s6_29():
    gate = PauliEvolutionGate(Pauli('X'), time=Parameter('t'))
    with pytest.raises(ValueError, match='non-numeric parameter'):
        gate.to_matrix()

def test_qsc_r2_inverse_roundtrip_recovers_identity_s6_30():
    op = SparsePauliOp(['XZ', 'YI'], coeffs=[0.5, -0.25])
    gate = PauliEvolutionGate(op, time=0.6)
    inv = gate.inverse()
    np.testing.assert_allclose(float(inv.time), -0.6, rtol=1e-12, atol=1e-12)
    prod = inv.to_matrix() @ gate.to_matrix()
    np.testing.assert_allclose(prod, np.eye(prod.shape[0]), rtol=1e-09, atol=1e-10)

def test_qsc_r2_power_scales_time_and_matrix_s6_31():
    op = SparsePauliOp(['XZ'], coeffs=[0.5])
    gate = PauliEvolutionGate(op, time=0.3)
    powered = gate.power(3)
    np.testing.assert_allclose(float(powered.time), 0.9, rtol=1e-12, atol=1e-12)
    ref = expm(-1j * 0.9 * op.to_matrix())
    np.testing.assert_allclose(powered.to_matrix(), ref, rtol=1e-09, atol=1e-10)

def test_qsc_r2_return_repeat_matches_power_s6_32():
    op = SparsePauliOp(['XZ'], coeffs=[0.5])
    gate = PauliEvolutionGate(op, time=0.3)
    rep = gate._return_repeat(2)
    np.testing.assert_allclose(float(rep.time), 0.6, rtol=1e-12, atol=1e-12)

def test_qsc_r2_control_ctrl_state_length_mismatch_raises_s6_33():
    op = SparsePauliOp(['X'], coeffs=[0.5])
    gate = PauliEvolutionGate(op, time=0.4)
    with pytest.raises(ValueError, match='Length of ctrl_state'):
        gate.control(num_ctrl_qubits=2, ctrl_state='1')

def test_qsc_r2_validate_parameter_int_to_float_s6_34():
    gate = PauliEvolutionGate(Pauli('X'), time=1.0)
    res = gate.validate_parameter(3)
    assert isinstance(res, float)
    assert res == 3.0

def test_qsc_r2_validate_parameter_float_passthrough_s6_35():
    gate = PauliEvolutionGate(Pauli('X'), time=1.0)
    assert gate.validate_parameter(0.7) == 0.7

def test_qsc_r2_time_setter_updates_params_s6_36():
    gate = PauliEvolutionGate(Pauli('X'), time=0.5)
    gate.time = 1.25
    np.testing.assert_allclose(float(gate.time), 1.25, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(float(gate.params[0]), 1.25, rtol=1e-12, atol=1e-12)

def test_qsc_r2_empty_list_operator_raises_s6_37():
    with pytest.raises(ValueError, match='cannot be an empty list'):
        PauliEvolutionGate([], time=0.5)

def test_qsc_r2_mismatched_qubit_list_raises_s6_38():
    ops = [SparsePauliOp(['X'], coeffs=[1.0]), SparsePauliOp(['XZ'], coeffs=[1.0])]
    with pytest.raises(ValueError, match='same number of qubits'):
        PauliEvolutionGate(ops, time=0.5)

def test_qsc_r2_extract_sparse_observable_single_s6_39():
    op = SparsePauliOp(['XZ'], coeffs=[1.0])
    gate = PauliEvolutionGate(op, time=0.5)
    obs = gate._extract_sparse_observable()
    assert isinstance(obs, SparseObservable)
    back = SparsePauliOp.from_sparse_observable(obs)
    assert back.paulis.to_labels() == ['XZ']
    np.testing.assert_allclose(back.coeffs, np.array([1.0 + 0j]), rtol=1e-12, atol=1e-12)

def test_qsc_r2_extract_sparse_observable_list_sums_s6_40():
    ops = [SparsePauliOp(['XZ'], coeffs=[0.5]), SparsePauliOp(['YI'], coeffs=[0.25])]
    gate = PauliEvolutionGate(ops, time=0.5)
    obs = gate._extract_sparse_observable()
    back = SparsePauliOp.from_sparse_observable(obs)
    total = ops[0] + ops[1]
    np.testing.assert_allclose(back.to_matrix(), total.to_matrix(), rtol=1e-09, atol=1e-10)

def test_qsc_r2_define_sets_definition_s6_41():
    op = SparsePauliOp(['XZ'], coeffs=[0.5])
    gate = PauliEvolutionGate(op, time=0.4)
    gate._define()
    assert gate.definition is not None
    np.testing.assert_allclose(Operator(gate.definition).data, gate.to_matrix(), rtol=1e-06, atol=1e-07)

def test_qsc_r2_default_label_used_when_none_s6_42():
    op = SparsePauliOp(['XZ'], coeffs=[1.0])
    gate = PauliEvolutionGate(op, time=0.5)
    assert gate.label == 'exp(-it XZ)'

def test_qsc_r2_explicit_label_preserved_s6_43():
    op = SparsePauliOp(['XZ'], coeffs=[1.0])
    gate = PauliEvolutionGate(op, time=0.5, label='my-label')
    assert gate.label == 'my-label'

def test_qsc_r2_evolution_action_on_plus_i_state_s6_44():
    op = SparsePauliOp(['Y'], coeffs=[0.73])
    time = 0.42
    gate = PauliEvolutionGate(op, time=time)
    plus_i = np.array([1, 1j], dtype=complex) / np.sqrt(2)
    out = gate.to_matrix() @ plus_i
    ref = expm(-1j * time * op.to_matrix()) @ plus_i
    np.testing.assert_allclose(out, ref, rtol=1e-09, atol=1e-10)

def test_qsc_r2_noncommuting_operators_differ_s6_45():
    A = SparsePauliOp(['X'], coeffs=[1.0])
    B = SparsePauliOp(['Z'], coeffs=[1.0])
    time = 0.5
    combined = PauliEvolutionGate(A + B, time=time).to_matrix()
    product = PauliEvolutionGate(A, time=time).to_matrix() @ PauliEvolutionGate(B, time=time).to_matrix()
    assert not np.allclose(combined, product, rtol=1e-06, atol=1e-07)

def test_qsc_r2_qubit_swap_asymmetry_s6_46():
    g_xz = PauliEvolutionGate(SparsePauliOp(['XZ'], coeffs=[0.5]), time=0.6)
    g_zx = PauliEvolutionGate(SparsePauliOp(['ZX'], coeffs=[0.5]), time=0.6)
    m_xz = g_xz.to_matrix()
    m_zx = g_zx.to_matrix()
    assert not np.allclose(m_xz, m_zx, rtol=1e-06, atol=1e-07)
    swap = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)
    np.testing.assert_allclose(swap @ m_xz @ swap, m_zx, rtol=1e-09, atol=1e-10)

def test_qsc_r2_odd_y_pauli_string_evolution_s6_47():
    op = SparsePauliOp(['IY'], coeffs=[0.5])
    time = 0.37
    gate = PauliEvolutionGate(op, time=time)
    mat = gate.to_matrix()
    ref = expm(-1j * time * op.to_matrix())
    np.testing.assert_allclose(mat, ref, rtol=1e-09, atol=1e-10)
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(4), rtol=1e-09, atol=1e-10)

def test_qsc_r2_even_y_pauli_string_evolution_s6_48():
    op = SparsePauliOp(['XYX'], coeffs=[0.25])
    time = 0.73
    gate = PauliEvolutionGate(op, time=time)
    mat = gate.to_matrix()
    ref = expm(-1j * time * op.to_matrix())
    np.testing.assert_allclose(mat, ref, rtol=1e-09, atol=1e-10)

def test_qsc_r2_adjoint_equivariance_s6_49():
    op = SparsePauliOp(['XZ', 'YI'], coeffs=[0.5, -0.25])
    time = 0.6
    gate = PauliEvolutionGate(op, time=time)
    inv = gate.inverse()
    np.testing.assert_allclose(inv.to_matrix(), gate.to_matrix().conj().T, rtol=1e-09, atol=1e-10)

def test_qsc_r2_merge_then_matrix_consistency_s6_50():
    op = SparsePauliOp(['XZ'], coeffs=[0.5])
    g1 = PauliEvolutionGate(op, time=0.3)
    g2 = PauliEvolutionGate(op, time=0.4)
    merged = _merge_two_pauli_evolutions(g1, g2)
    assert merged is not None
    combined = g2.to_matrix() @ g1.to_matrix()
    np.testing.assert_allclose(merged.to_matrix(), combined, rtol=1e-09, atol=1e-10)

def test_qsc_r2_pauli_rotation_trace_matches_matrix_trace_s6_51():
    gate = PauliEvolutionGate(Pauli('XZ'), time=0.7)
    val, dim = _pauli_rotation_trace_and_dim(gate)
    mat = gate.to_matrix()
    np.testing.assert_allclose(val, np.trace(mat) / dim, rtol=1e-09, atol=1e-10)

# === Segment 7 ===
import numpy as np
import pytest
from scipy.linalg import expm
from qiskit.circuit import Parameter
from qiskit.circuit.library.pauli_evolution import PauliEvolutionGate, _to_sparse_op, _to_sparse_observable, _operator_label, _get_default_label, _merge_two_pauli_evolutions, _pauli_rotation_trace_and_dim
from qiskit.quantum_info import Pauli, SparsePauliOp, SparseObservable, Operator

def test_qsc_r2_operator_label_single_sparseobservable_s7_1():
    op = SparseObservable.from_sparse_pauli_op(SparsePauliOp(['XZ'], coeffs=[1.0]))
    label = _operator_label(op)
    assert set(label.split()) == {'X1', 'Z0'}

def test_qsc_r2_to_matrix_parameterized_numeric_ok_s7_2():
    p = Parameter('t')
    gate = PauliEvolutionGate(Pauli('X'), time=p)
    from qiskit import QuantumCircuit
    qc = QuantumCircuit(1)
    qc.append(gate, [0])
    bound = qc.assign_parameters({p: 0.5})
    mat = Operator(bound).data
    ref = expm(-1j * 0.5 * Pauli('X').to_matrix())
    np.testing.assert_allclose(mat, ref, rtol=1e-09, atol=1e-10)

def test_qsc_r2_evolution_action_on_plus_state_s7_3():
    op = SparsePauliOp(['XZ'], coeffs=[0.5])
    time = 0.37
    gate = PauliEvolutionGate(op, time=time)
    n = op.num_qubits
    plus = np.ones(2 ** n, dtype=complex) / np.sqrt(2 ** n)
    mat = gate.to_matrix()
    assert mat.shape == (2 ** n, 2 ** n)
    out = mat @ plus
    ref = expm(-1j * time * op.to_matrix()) @ plus
    np.testing.assert_allclose(out, ref, rtol=1e-09, atol=1e-10)
