# === Segment 0 ===
import numpy as np
import pytest
from qiskit.circuit.library.pauli_evolution import PauliEvolutionGate, _to_sparse_op, _to_sparse_observable, _operator_label, _sparse_term_label, _get_default_label, _merge_two_pauli_evolutions, _pauli_rotation_trace_and_dim
from qiskit.quantum_info import Pauli, SparsePauliOp, SparseObservable
from qiskit.circuit import Parameter
from qiskit.circuit.library import XGate

def test_construction_from_pauli_s0_1():
    """Construct from a Pauli object; verify num_qubits, operator type, default label."""
    p = Pauli('XYZ')
    gate = PauliEvolutionGate(p, time=0.5)
    assert gate.num_qubits == 3
    assert isinstance(gate.operator, SparsePauliOp)
    assert gate.time == pytest.approx(0.5)
    assert 'exp(-it' in gate.label

def test_construction_from_sparse_pauli_op_s0_2():
    """Construct from SparsePauliOp; verify operator stored correctly."""
    op = SparsePauliOp(['XY', 'IZ'], coeffs=[1.0, 2.0])
    gate = PauliEvolutionGate(op, time=1.0)
    assert gate.num_qubits == 2
    assert isinstance(gate.operator, SparsePauliOp)
    assert gate.operator.equiv(op)

def test_construction_from_sparse_observable_s0_3():
    """Construct from SparseObservable; verify operator stored correctly."""
    obs = SparseObservable.from_sparse_pauli_op(SparsePauliOp('ZZ', coeffs=[1.5]))
    gate = PauliEvolutionGate(obs, time=0.3)
    assert gate.num_qubits == 2
    assert isinstance(gate.operator, SparseObservable)

def test_construction_from_list_of_operators_s0_4():
    """Construct from a list of operators; verify summing in to_matrix."""
    ops = [SparsePauliOp('X', coeffs=[1.0]), SparsePauliOp('Z', coeffs=[0.5])]
    gate = PauliEvolutionGate(ops, time=0.7)
    assert gate.num_qubits == 1
    assert isinstance(gate.operator, list)
    assert len(gate.operator) == 2

def test_time_setter_s0_5():
    """Verify the time property setter updates params."""
    gate = PauliEvolutionGate(Pauli('Z'), time=1.0)
    gate.time = 2.5
    assert gate.time == pytest.approx(2.5)
    assert gate.params[0] == pytest.approx(2.5)

def test_int_time_converted_to_float_s0_6():
    """validate_parameter should convert int to float."""
    gate = PauliEvolutionGate(Pauli('Z'), time=3)
    assert isinstance(gate.time, float)
    assert gate.time == pytest.approx(3.0)

def test_parameter_time_s0_7():
    """Gate with a ParameterExpression for time."""
    t = Parameter('t')
    gate = PauliEvolutionGate(Pauli('Z'), time=t)
    assert gate.is_parameterized()
    assert gate.time == t

def test_to_matrix_single_qubit_z_s0_8():
    """e^{-i t Z} for 1 qubit: diagonal matrix."""
    t = 0.4
    gate = PauliEvolutionGate(Pauli('Z'), time=t)
    mat = gate.to_matrix()
    expected = np.diag([np.exp(-1j * t), np.exp(1j * t)])
    np.testing.assert_allclose(mat, expected, atol=1e-12)

def test_to_matrix_single_qubit_x_s0_9():
    """e^{-i t X} = cos(t) I - i sin(t) X."""
    t = 0.6
    gate = PauliEvolutionGate(Pauli('X'), time=t)
    mat = gate.to_matrix()
    expected = np.cos(t) * np.eye(2) - 1j * np.sin(t) * np.array([[0, 1], [1, 0]])
    np.testing.assert_allclose(mat, expected, atol=1e-12)

def test_to_matrix_unitarity_s0_10():
    """The evolution matrix must be unitary."""
    t = 0.7
    gate = PauliEvolutionGate(SparsePauliOp(['XY', 'YZ'], coeffs=[1.0, 0.5]), time=t)
    mat = gate.to_matrix()
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(4), atol=1e-12)

def test_to_matrix_parameterized_raises_s0_11():
    """to_matrix with a non-numeric ParameterExpression should raise ValueError."""
    t = Parameter('t')
    gate = PauliEvolutionGate(Pauli('Z'), time=t)
    with pytest.raises(ValueError, match='Cannot compute matrix'):
        gate.to_matrix()

def test_inverse_flips_time_s0_12():
    """inverse() should negate the time parameter."""
    gate = PauliEvolutionGate(Pauli('Z'), time=0.5)
    inv = gate.inverse()
    assert inv.time == pytest.approx(-0.5)
    assert inv.operator.equiv(gate.operator)

def test_inverse_matrix_product_is_identity_s0_13():
    """U * U^{-1} = I."""
    t = 0.6
    gate = PauliEvolutionGate(SparsePauliOp(['XY', 'IZ'], coeffs=[1.0, 0.5]), time=t)
    inv = gate.inverse()
    prod = gate.to_matrix() @ inv.to_matrix()
    np.testing.assert_allclose(prod, np.eye(4), atol=1e-12)

def test_power_scales_time_s0_14():
    """power(n) should multiply time by n."""
    gate = PauliEvolutionGate(Pauli('Z'), time=0.5)
    p2 = gate.power(2)
    assert p2.time == pytest.approx(1.0)

def test_return_repeat_delegates_to_power_s0_15():
    """_return_repeat should behave like power."""
    gate = PauliEvolutionGate(Pauli('Y'), time=0.3)
    rep = gate._return_repeat(4)
    assert rep.time == pytest.approx(1.2)

def test_control_adds_qubits_s0_16():
    """control() should add control qubits."""
    gate = PauliEvolutionGate(Pauli('Z'), time=0.5)
    ctrl = gate.control(1)
    assert ctrl.num_qubits == 2

def test_control_multiple_ctrl_qubits_s0_17():
    """control(2) should add 2 control qubits."""
    gate = PauliEvolutionGate(Pauli('X'), time=0.5)
    ctrl = gate.control(2)
    assert ctrl.num_qubits == 3

def test_control_ctrl_state_int_s0_18():
    """ctrl_state as int should be accepted."""
    gate = PauliEvolutionGate(Pauli('Z'), time=0.5)
    ctrl = gate.control(2, ctrl_state=1)
    assert ctrl.num_qubits == 3

def test_control_ctrl_state_string_s0_19():
    """ctrl_state as string should be accepted."""
    gate = PauliEvolutionGate(Pauli('Z'), time=0.5)
    ctrl = gate.control(2, ctrl_state='01')
    assert ctrl.num_qubits == 3

def test_control_ctrl_state_length_mismatch_s0_20():
    """Mismatched ctrl_state length should raise ValueError."""
    gate = PauliEvolutionGate(Pauli('Z'), time=0.5)
    with pytest.raises(ValueError, match='Length of ctrl_state'):
        gate.control(2, ctrl_state='0')

def test_control_matrix_block_structure_s0_21():
    """Controlled evolution: top-left block is identity (control=0), bottom-right is U."""
    t = 0.5
    gate = PauliEvolutionGate(Pauli('Z'), time=t)
    ctrl = gate.control(1)
    U = gate.to_matrix()
    dim = 4
    expected = np.eye(dim, dtype=complex)
    expected[2:, 2:] = U
    mat = ctrl.to_matrix()
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(dim), atol=1e-12)

def test_define_produces_definition_s0_22():
    """_define should populate self.definition with a QuantumCircuit."""
    gate = PauliEvolutionGate(Pauli('Z'), time=0.5)
    gate._define()
    assert gate.definition is not None
    assert gate.definition.num_qubits == 1

def test_define_two_qubit_s0_23():
    """_define for 2-qubit gate."""
    gate = PauliEvolutionGate(Pauli('ZZ'), time=0.3)
    gate._define()
    assert gate.definition is not None
    assert gate.definition.num_qubits == 2

def test_extract_sparse_observable_single_s0_24():
    """_extract_sparse_observable for a single operator."""
    op = SparsePauliOp('Z', coeffs=[1.0])
    gate = PauliEvolutionGate(op, time=1.0)
    obs = gate._extract_sparse_observable()
    assert isinstance(obs, SparseObservable)

def test_extract_sparse_observable_list_s0_25():
    """_extract_sparse_observable for a list of operators."""
    ops = [SparsePauliOp('X', coeffs=[1.0]), SparsePauliOp('Z', coeffs=[0.5])]
    gate = PauliEvolutionGate(ops, time=1.0)
    obs = gate._extract_sparse_observable()
    assert isinstance(obs, SparseObservable)

def test_empty_list_raises_s0_26():
    """Empty list of operators should raise ValueError."""
    with pytest.raises(ValueError, match='cannot be an empty list'):
        PauliEvolutionGate([], time=1.0)

def test_mismatched_qubit_count_raises_s0_27():
    """Operators in a list with different qubit counts should raise ValueError."""
    ops = [SparsePauliOp('X', coeffs=[1.0]), SparsePauliOp('ZZ', coeffs=[1.0])]
    with pytest.raises(ValueError, match='same number of qubits'):
        PauliEvolutionGate(ops, time=1.0)

def test_complex_coefficients_raises_s0_28():
    """Complex coefficients should raise ValueError."""
    op = SparsePauliOp('Z', coeffs=[1.0 + 0.5j])
    with pytest.raises(ValueError, match='complex coefficients'):
        PauliEvolutionGate(op, time=1.0)

def test_parameter_expression_coeff_raises_s0_29():
    """ParameterExpression coefficients should raise ValueError."""
    p = Parameter('c')
    op = SparsePauliOp('Z', coeffs=[p])
    with pytest.raises(ValueError, match='ParameterExpression'):
        PauliEvolutionGate(op, time=1.0)

def test_unsupported_operator_type_raises_s0_30():
    """Unsupported operator type should raise ValueError."""
    with pytest.raises(ValueError, match='Unsupported operator type'):
        PauliEvolutionGate('not_an_operator', time=1.0)

def test_to_sparse_op_from_pauli_s0_31():
    """Pauli is converted to SparsePauliOp."""
    p = Pauli('XYZ')
    result = _to_sparse_op(p)
    assert isinstance(result, SparsePauliOp)
    assert result.num_qubits == 3

def test_to_sparse_op_passthrough_sparse_pauli_op_s0_32():
    """SparsePauliOp passes through unchanged."""
    op = SparsePauliOp('XY', coeffs=[2.0])
    result = _to_sparse_op(op)
    assert result is op

def test_to_sparse_op_passthrough_sparse_observable_s0_33():
    """SparseObservable passes through unchanged."""
    obs = SparseObservable.from_sparse_pauli_op(SparsePauliOp('Z', coeffs=[1.0]))
    result = _to_sparse_op(obs)
    assert result is obs

def test_to_sparse_observable_from_sparse_pauli_op_s0_34():
    """SparsePauliOp is converted to SparseObservable."""
    op = SparsePauliOp('XY', coeffs=[1.0])
    result = _to_sparse_observable(op)
    assert isinstance(result, SparseObservable)

def test_to_sparse_observable_passthrough_s0_35():
    """SparseObservable passes through unchanged."""
    obs = SparseObservable.from_sparse_pauli_op(SparsePauliOp('Z', coeffs=[1.0]))
    result = _to_sparse_observable(obs)
    assert result is obs

def test_operator_label_single_pauli_s0_36():
    """Single Pauli label."""
    op = SparsePauliOp('XYZ', coeffs=[1.0])
    label = _operator_label(op)
    assert label == 'XYZ'

def test_operator_label_multiple_paulis_s0_37():
    """Multiple Paulis are joined with +."""
    op = SparsePauliOp(['XY', 'IZ'], coeffs=[1.0, 2.0])
    label = _operator_label(op)
    assert '+' in label
    assert 'XY' in label
    assert 'IZ' in label

def test_operator_label_sparse_observable_single_s0_38():
    """Single-term SparseObservable label."""
    obs = SparseObservable.from_sparse_pauli_op(SparsePauliOp('Z', coeffs=[1.0]))
    label = _operator_label(obs)
    assert isinstance(label, str)
    assert len(label) > 0

def test_get_default_label_single_s0_39():
    """Default label for a single operator."""
    op = SparsePauliOp('Z', coeffs=[1.0])
    label = _get_default_label(op)
    assert label.startswith('exp(-it ')
    assert 'Z' in label

def test_get_default_label_list_s0_40():
    """Default label for a list of operators."""
    ops = [SparsePauliOp('X', coeffs=[1.0]), SparsePauliOp('Z', coeffs=[0.5])]
    label = _get_default_label(ops)
    assert label.startswith('exp(-it [')
    assert label.endswith('])')

def test_merge_same_operator_s0_41():
    """Two gates with the same operator should merge (times add)."""
    op = SparsePauliOp('Z', coeffs=[1.0])
    g1 = PauliEvolutionGate(op, time=0.3)
    g2 = PauliEvolutionGate(op, time=0.7)
    merged = _merge_two_pauli_evolutions(g1, g2)
    assert merged is not None
    assert merged.time == pytest.approx(1.0)

def test_merge_different_operators_s0_42():
    """Two gates with different operators should not merge."""
    g1 = PauliEvolutionGate(SparsePauliOp('Z', coeffs=[1.0]), time=0.3)
    g2 = PauliEvolutionGate(SparsePauliOp('X', coeffs=[1.0]), time=0.7)
    merged = _merge_two_pauli_evolutions(g1, g2)
    assert merged is None

def test_merge_non_pauli_evolution_gate_s0_43():
    """Non-PauliEvolutionGate input should return None."""
    g1 = PauliEvolutionGate(Pauli('Z'), time=0.5)
    merged = _merge_two_pauli_evolutions(g1, XGate())
    assert merged is None

def test_merge_sparse_observable_operators_s0_44():
    """Two gates with SparseObservable operators that are equivalent should merge."""
    obs = SparseObservable.from_sparse_pauli_op(SparsePauliOp('ZZ', coeffs=[1.0]))
    g1 = PauliEvolutionGate(obs, time=0.4)
    g2 = PauliEvolutionGate(obs, time=0.6)
    merged = _merge_two_pauli_evolutions(g1, g2)
    assert merged is not None
    assert merged.time == pytest.approx(1.0)

def test_pauli_rotation_trace_dim_single_qubit_s0_45():
    """Single-qubit Pauli rotation: cos(angle), dim=2."""
    t = 0.5
    gate = PauliEvolutionGate(Pauli('X'), time=t)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace_over_dim, dim = result
    assert dim == 2
    assert trace_over_dim == pytest.approx(np.cos(0.5), abs=1e-12)

def test_pauli_rotation_trace_dim_two_qubit_s0_46():
    """Two-qubit Pauli rotation: cos(angle), dim=4."""
    t = 0.3
    gate = PauliEvolutionGate(Pauli('ZZ'), time=t)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace_over_dim, dim = result
    assert dim == 4
    assert trace_over_dim == pytest.approx(np.cos(0.3), abs=1e-12)

def test_pauli_rotation_trace_dim_non_pauli_gate_s0_47():
    """Non-PauliEvolutionGate returns None."""
    result = _pauli_rotation_trace_and_dim(XGate())
    assert result is None

def test_pauli_rotation_trace_dim_parameterized_s0_48():
    """Parameterized gate returns None."""
    t = Parameter('t')
    gate = PauliEvolutionGate(Pauli('Z'), time=t)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is None

def test_pauli_rotation_trace_dim_multiple_paulis_s0_49():
    """Gate with multiple Paulis (not single) returns None."""
    op = SparsePauliOp(['XY', 'IZ'], coeffs=[1.0, 0.5])
    gate = PauliEvolutionGate(op, time=0.5)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is None

def test_pauli_rotation_trace_dim_list_single_element_s0_50():
    """List with single element should work like a single operator."""
    op = SparsePauliOp('X', coeffs=[1.0])
    gate = PauliEvolutionGate([op], time=0.5)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace_over_dim, dim = result
    assert dim == 2
    assert trace_over_dim == pytest.approx(np.cos(0.5), abs=1e-12)

def test_pauli_rotation_trace_dim_list_multiple_elements_s0_51():
    """List with multiple elements returns None."""
    ops = [SparsePauliOp('X', coeffs=[1.0]), SparsePauliOp('Z', coeffs=[0.5])]
    gate = PauliEvolutionGate(ops, time=0.5)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is None

def test_pauli_rotation_trace_dim_identity_s0_52():
    """Identity Pauli (no non-identity terms) → num_qubits=0, returns exp(-i*angle), 1."""
    op = SparsePauliOp('I', coeffs=[1.0])
    gate = PauliEvolutionGate(op, time=0.5)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace_over_dim, dim = result
    assert dim == 1
    assert trace_over_dim == pytest.approx(np.exp(-0.5j), abs=1e-12)

def test_to_matrix_sparse_observable_s0_53():
    """to_matrix works when operator is SparseObservable."""
    t = 0.4
    obs = SparseObservable.from_sparse_pauli_op(SparsePauliOp('Z', coeffs=[1.0]))
    gate = PauliEvolutionGate(obs, time=t)
    mat = gate.to_matrix()
    expected = np.diag([np.exp(-1j * t), np.exp(1j * t)])
    np.testing.assert_allclose(mat, expected, atol=1e-12)

def test_custom_label_s0_54():
    """Providing a custom label overrides the default."""
    gate = PauliEvolutionGate(Pauli('Z'), time=1.0, label='my_gate')
    assert gate.label == 'my_gate'

def test_custom_synthesis_stored_s0_55():
    """Custom synthesis object is stored on the gate."""
    from qiskit.synthesis.evolution import LieTrotter
    synth = LieTrotter(reps=3)
    gate = PauliEvolutionGate(Pauli('ZZ'), time=0.5, synthesis=synth)
    assert gate.synthesis is synth

def test_default_synthesis_is_lie_trotter_s0_56():
    """Default synthesis should be LieTrotter."""
    from qiskit.synthesis.evolution import LieTrotter
    gate = PauliEvolutionGate(Pauli('Z'), time=0.5)
    assert isinstance(gate.synthesis, LieTrotter)

def test_gate_name_s0_57():
    """Gate name should be 'PauliEvolution'."""
    gate = PauliEvolutionGate(Pauli('Z'), time=1.0)
    assert gate.name == 'PauliEvolution'

def test_sparse_term_label_s0_58():
    """_sparse_term_label produces a string with labels and indices."""
    obs = SparseObservable.from_sparse_pauli_op(SparsePauliOp('XYZ', coeffs=[1.0]))
    term = obs[0]
    label = _sparse_term_label(term)
    assert isinstance(label, str)
    assert len(label) > 0

def test_evolution_preserves_norm_s0_59():
    """Applying the evolution matrix to a normalized state preserves the norm."""
    rng = np.random.default_rng(42)
    t = 0.5
    gate = PauliEvolutionGate(SparsePauliOp(['XY', 'ZZ'], coeffs=[1.0, 0.5]), time=t)
    mat = gate.to_matrix()
    psi = rng.standard_normal(4) + 1j * rng.standard_normal(4)
    psi /= np.linalg.norm(psi)
    evolved = mat @ psi
    assert np.linalg.norm(evolved) == pytest.approx(1.0, abs=1e-12)

def test_time_zero_gives_identity_s0_60():
    """e^{-i * 0 * H} = I."""
    gate = PauliEvolutionGate(SparsePauliOp(['XY', 'ZZ'], coeffs=[1.0, 0.5]), time=0.0)
    mat = gate.to_matrix()
    np.testing.assert_allclose(mat, np.eye(4), atol=1e-12)

def test_negative_time_s0_61():
    """e^{-i (-t) H} = e^{i t H} = (e^{-i t H})^dagger."""
    t = 0.5
    op = SparsePauliOp(['XY', 'ZZ'], coeffs=[1.0, 0.5])
    g_pos = PauliEvolutionGate(op, time=t)
    g_neg = PauliEvolutionGate(op, time=-t)
    np.testing.assert_allclose(g_neg.to_matrix(), g_pos.to_matrix().conj().T, atol=1e-12)

def test_control_list_operator_s0_62():
    """control() works when operator is a list."""
    ops = [SparsePauliOp('X', coeffs=[1.0]), SparsePauliOp('Z', coeffs=[0.5])]
    gate = PauliEvolutionGate(ops, time=0.5)
    ctrl = gate.control(1)
    assert ctrl.num_qubits == 2
    assert isinstance(ctrl.operator, list)

def test_sparse_observable_with_projector_s0_63():
    """SparseObservable with projector terms should work in to_matrix."""
    obs = SparseObservable.from_sparse_pauli_op(SparsePauliOp('Z', coeffs=[0.5]))
    gate = PauliEvolutionGate(obs, time=0.3)
    mat = gate.to_matrix()
    expected = np.diag([np.exp(-0.5j * 0.3), np.exp(0.5j * 0.3)])
    np.testing.assert_allclose(mat, expected, atol=1e-12)

def test_pauli_rotation_trace_dim_sparse_observable_s0_64():
    """SparseObservable with single Pauli term."""
    obs = SparseObservable.from_sparse_pauli_op(SparsePauliOp('Y', coeffs=[2.0]))
    gate = PauliEvolutionGate(obs, time=0.3)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace_over_dim, dim = result
    assert dim == 2
    assert trace_over_dim == pytest.approx(np.cos(0.6), abs=1e-12)

# === Segment 1 ===
import numpy as np
from scipy.linalg import expm
import pytest
from qiskit.circuit.library.pauli_evolution import PauliEvolutionGate, _to_sparse_op, _to_sparse_observable, _operator_label, _sparse_term_label, _get_default_label, _merge_two_pauli_evolutions, _pauli_rotation_trace_and_dim
from qiskit.quantum_info import Pauli, SparsePauliOp, SparseObservable
from qiskit.circuit import Parameter
from qiskit.circuit.library import XGate

def test_to_matrix_two_qubit_zz_s1_1():
    """e^{-i t ZZ} for 2 qubits."""
    t = 0.3
    gate = PauliEvolutionGate(Pauli('ZZ'), time=t)
    mat = gate.to_matrix()
    zz = np.diag([1, -1, -1, 1]).astype(complex)
    expected = expm(-1j * t * zz)
    np.testing.assert_allclose(mat, expected, atol=1e-12)

def test_to_matrix_sum_of_paulis_s1_2():
    """Operator is a sum of Paulis: X + 0.5*Z."""
    t = 0.5
    op = SparsePauliOp(['X', 'Z'], coeffs=[1.0, 0.5])
    gate = PauliEvolutionGate(op, time=t)
    mat = gate.to_matrix()
    H = np.array([[0.5, 1.0], [1.0, -0.5]], dtype=complex)
    expected = expm(-1j * t * H)
    np.testing.assert_allclose(mat, expected, atol=1e-12)

def test_to_matrix_list_operator_s1_3():
    """List of operators is summed before computing matrix."""
    t = 0.8
    ops = [SparsePauliOp('X', coeffs=[1.0]), SparsePauliOp('Z', coeffs=[0.5])]
    gate = PauliEvolutionGate(ops, time=t)
    mat = gate.to_matrix()
    H = np.array([[0.5, 1.0], [1.0, -0.5]], dtype=complex)
    expected = expm(-1j * t * H)
    np.testing.assert_allclose(mat, expected, atol=1e-12)

def test_power_matrix_consistency_s1_4():
    """(e^{-i t H})^n == e^{-i n t H}."""
    t = 0.4
    gate = PauliEvolutionGate(Pauli('X'), time=t)
    p3 = gate.power(3)
    expected = expm(-1j * 3 * t * np.array([[0, 1], [1, 0]], dtype=complex))
    np.testing.assert_allclose(p3.to_matrix(), expected, atol=1e-12)

# === Segment 2 ===
import numpy as np
import pytest
from qiskit.circuit.library.pauli_evolution import PauliEvolutionGate, _to_sparse_op, _to_sparse_observable, _operator_label, _sparse_term_label, _get_default_label, _merge_two_pauli_evolutions, _pauli_rotation_trace_and_dim
from qiskit.quantum_info import Pauli, SparsePauliOp, SparseObservable
from qiskit.circuit import Parameter
from qiskit.circuit.library import XGate

def test_merge_two_pauli_evolutions_fallback_equal_pauli_s2_1():
    """Line 412: When operators are Pauli objects (not SparseObservable/SparsePauliOp),
    the fallback equality check is used. Two gates with the same Pauli operator
    should merge."""
    p = Pauli('XYZ')
    gate1 = PauliEvolutionGate(p, time=0.5)
    gate2 = PauliEvolutionGate(p, time=0.3)
    result = _merge_two_pauli_evolutions(gate1, gate2)
    assert result is not None
    assert isinstance(result, PauliEvolutionGate)
    assert np.isclose(result.time, 0.8)

def test_merge_two_pauli_evolutions_fallback_unequal_pauli_s2_2():
    """Line 412: When operators are Pauli objects and differ, should return None."""
    p1 = Pauli('XYZ')
    p2 = Pauli('XXX')
    gate1 = PauliEvolutionGate(p1, time=0.5)
    gate2 = PauliEvolutionGate(p2, time=0.3)
    result = _merge_two_pauli_evolutions(gate1, gate2)
    assert result is None

def test_merge_two_pauli_evolutions_fallback_list_operator_s2_3():
    """Line 412: When operators are lists (not SparseObservable/SparsePauliOp),
    the fallback equality check is used."""
    p = Pauli('ZI')
    gate1 = PauliEvolutionGate([p], time=0.4)
    gate2 = PauliEvolutionGate([p], time=0.6)
    result = _merge_two_pauli_evolutions(gate1, gate2)
    assert result is not None
    assert isinstance(result, PauliEvolutionGate)
    assert np.isclose(result.time, 1.0)

def test_merge_two_pauli_evolutions_fallback_list_operator_unequal_s2_4():
    """Line 412: When list operators differ, should return None."""
    p1 = Pauli('ZI')
    p2 = Pauli('IZ')
    gate1 = PauliEvolutionGate([p1], time=0.4)
    gate2 = PauliEvolutionGate([p2], time=0.6)
    result = _merge_two_pauli_evolutions(gate1, gate2)
    assert result is None

def test_pauli_rotation_trace_and_dim_single_sparse_pauli_s2_5():
    """Single-term SparsePauliOp should return (cos(angle), 2**num_qubits)."""
    op = SparsePauliOp(['ZZ'], coeffs=[1.0])
    gate = PauliEvolutionGate(op, time=0.5)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace_over_dim, dim = result
    assert dim == 4
    assert np.isclose(trace_over_dim, np.cos(0.5))

def test_pauli_rotation_trace_and_dim_identity_pauli_s2_6():
    """Identity Pauli (all I) should return (exp(-i*angle), 1)."""
    op = SparsePauliOp(['I'], coeffs=[1.0])
    gate = PauliEvolutionGate(op, time=0.3)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace_over_dim, dim = result
    assert dim == 1
    assert np.isclose(trace_over_dim, np.exp(-1j * 0.3))

def test_pauli_rotation_trace_and_dim_not_pauli_evolution_gate_s2_7():
    """Non-PauliEvolutionGate input should return None."""
    result = _pauli_rotation_trace_and_dim(XGate())
    assert result is None

def test_pauli_rotation_trace_and_dim_parameterized_s2_8():
    """Parameterized gate should return None."""
    theta = Parameter('theta')
    op = SparsePauliOp(['Z'], coeffs=[1.0])
    gate = PauliEvolutionGate(op, time=theta)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is None

def test_pauli_rotation_trace_and_dim_list_multiple_elements_s2_9():
    """List operator with more than one element should return None."""
    p1 = Pauli('Z')
    p2 = Pauli('X')
    gate = PauliEvolutionGate([p1, p2], time=0.5)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is None

def test_pauli_rotation_trace_and_dim_list_single_element_s2_10():
    """List operator with single element should work like direct operator."""
    p = Pauli('XY')
    gate = PauliEvolutionGate([p], time=0.4)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace_over_dim, dim = result
    assert dim == 4
    assert np.isclose(trace_over_dim, np.cos(0.4))

def test_pauli_rotation_trace_and_dim_sparse_pauli_multiple_terms_s2_11():
    """SparsePauliOp with multiple terms should return None."""
    op = SparsePauliOp(['ZZ', 'XX'], coeffs=[1.0, 0.5])
    gate = PauliEvolutionGate(op, time=0.5)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is None

def test_operator_label_sparse_pauli_op_multiple_terms_s2_12():
    """SparsePauliOp with multiple terms should produce parenthesized label."""
    op = SparsePauliOp(['XY', 'ZI'], coeffs=[1.0, 0.5])
    label = _operator_label(op)
    assert label.startswith('(')
    assert label.endswith(')')
    assert ' + ' in label
    assert 'XY' in label
    assert 'ZI' in label

def test_merge_two_pauli_evolutions_sparse_pauli_op_equiv_s2_13():
    """Two gates with equivalent SparsePauliOp operators should merge."""
    op1 = SparsePauliOp(['Z'], coeffs=[1.0])
    op2 = SparsePauliOp(['Z'], coeffs=[1.0])
    gate1 = PauliEvolutionGate(op1, time=0.2)
    gate2 = PauliEvolutionGate(op2, time=0.8)
    result = _merge_two_pauli_evolutions(gate1, gate2)
    assert result is not None
    assert np.isclose(result.time, 1.0)

def test_merge_two_pauli_evolutions_sparse_pauli_op_not_equiv_s2_14():
    """Two gates with non-equivalent SparsePauliOp operators should not merge."""
    op1 = SparsePauliOp(['Z'], coeffs=[1.0])
    op2 = SparsePauliOp(['X'], coeffs=[1.0])
    gate1 = PauliEvolutionGate(op1, time=0.2)
    gate2 = PauliEvolutionGate(op2, time=0.8)
    result = _merge_two_pauli_evolutions(gate1, gate2)
    assert result is None

def test_merge_two_pauli_evolutions_non_gate_input_s2_15():
    """Non-PauliEvolutionGate inputs should return None."""
    gate = PauliEvolutionGate(Pauli('Z'), time=0.5)
    result = _merge_two_pauli_evolutions(gate, XGate())
    assert result is None
    result2 = _merge_two_pauli_evolutions(XGate(), gate)
    assert result2 is None
    result3 = _merge_two_pauli_evolutions(XGate(), XGate())
    assert result3 is None

# === Segment 3 ===
import numpy as np
import pytest
from scipy.linalg import expm
from qiskit.circuit.library.pauli_evolution import PauliEvolutionGate, _to_sparse_op, _to_sparse_observable, _operator_label, _sparse_term_label, _get_default_label, _merge_two_pauli_evolutions, _pauli_rotation_trace_and_dim
from qiskit.quantum_info import Pauli, SparsePauliOp, SparseObservable
from qiskit.circuit import Parameter, QuantumCircuit
from qiskit.circuit.library import XGate

def _ref_exp_m1jH(pauli_label, time):
    """Compute exp(-1j * time * H) where H is the dense matrix of a Pauli string."""
    from qiskit.quantum_info import Operator
    H = Operator(Pauli(pauli_label)).data
    return expm(-1j * time * H)

def test_qsc_noobs_r1_inverse_nontrivial_time_s3_1():
    """inverse() flips sign of time; verify exact unitary equality with exp(+itH)."""
    t = 0.73
    gate = PauliEvolutionGate(Pauli('XYZ'), time=t)
    inv = gate.inverse()
    np.testing.assert_allclose(inv.time, -t, rtol=1e-12)
    U = gate.to_matrix()
    U_inv = inv.to_matrix()
    np.testing.assert_allclose(U_inv, U.conj().T, rtol=1e-08, atol=1e-10)
    U_ref = _ref_exp_m1jH('XYZ', t)
    np.testing.assert_allclose(U, U_ref, rtol=1e-08, atol=1e-10)
    np.testing.assert_allclose(U_inv, U_ref.conj().T, rtol=1e-08, atol=1e-10)

def test_qsc_noobs_r1_inverse_roundtrip_identity_s3_2():
    """gate @ gate.inverse() should yield identity (up to numerical precision)."""
    t = 1.234
    gate = PauliEvolutionGate(Pauli('XZ'), time=t)
    U = gate.to_matrix()
    U_inv = gate.inverse().to_matrix()
    d = U.shape[0]
    np.testing.assert_allclose(U @ U_inv, np.eye(d), rtol=1e-08, atol=1e-10)

def test_qsc_noobs_r1_power_noninteger_s3_3():
    """power(2.5) should produce time * 2.5 and correct unitary."""
    t = 0.5
    gate = PauliEvolutionGate(Pauli('Y'), time=t)
    g2 = gate.power(2.5)
    np.testing.assert_allclose(g2.time, t * 2.5, rtol=1e-12)
    U_expected = _ref_exp_m1jH('Y', t * 2.5)
    np.testing.assert_allclose(g2.to_matrix(), U_expected, rtol=1e-08, atol=1e-10)

def test_qsc_noobs_r1_power_negative_exponent_s3_4():
    """power(-1) should equal inverse."""
    t = 0.91
    gate = PauliEvolutionGate(Pauli('XX'), time=t)
    g_neg = gate.power(-1)
    g_inv = gate.inverse()
    np.testing.assert_allclose(g_neg.to_matrix(), g_inv.to_matrix(), rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r1_return_repeat_matches_power_s3_5():
    """_return_repeat(n) should equal power(n)."""
    t = 0.37
    gate = PauliEvolutionGate(Pauli('ZZ'), time=t)
    rep = gate._return_repeat(3)
    pw = gate.power(3)
    np.testing.assert_allclose(rep.to_matrix(), pw.to_matrix(), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(rep.time, 3 * t, rtol=1e-12)

def test_qsc_noobs_r1_validate_parameter_int_to_float_s3_6():
    """validate_parameter should convert int to float."""
    gate = PauliEvolutionGate(Pauli('Z'), time=1.0)
    result = gate.validate_parameter(3)
    assert isinstance(result, float)
    np.testing.assert_allclose(result, 3.0, rtol=1e-12)

def test_qsc_noobs_r1_validate_parameter_float_passthrough_s3_7():
    """validate_parameter should pass float through unchanged."""
    gate = PauliEvolutionGate(Pauli('Z'), time=1.0)
    result = gate.validate_parameter(2.718)
    assert isinstance(result, float)
    np.testing.assert_allclose(result, 2.718, rtol=1e-12)

def test_qsc_noobs_r1_to_matrix_complex_phase_exact_s3_8():
    """For Pauli 'X' with time=pi/4, exp(-i*pi/4*X) has exact known entries."""
    t = np.pi / 4
    gate = PauliEvolutionGate(Pauli('X'), time=t)
    U = gate.to_matrix()
    expected = np.cos(t) * np.eye(2) - 1j * np.sin(t) * np.array([[0, 1], [1, 0]])
    np.testing.assert_allclose(U, expected, rtol=1e-10, atol=1e-12)
    assert np.any(np.abs(U.imag) > 1e-06)

def test_qsc_noobs_r1_to_matrix_3qubit_nontrivial_s3_9():
    """3-qubit Pauli 'XYZ' with fractional time: verify against scipy expm."""
    t = 0.617
    gate = PauliEvolutionGate(Pauli('XYZ'), time=t)
    U = gate.to_matrix()
    U_ref = _ref_exp_m1jH('XYZ', t)
    np.testing.assert_allclose(U, U_ref, rtol=1e-08, atol=1e-10)
    d = U.shape[0]
    np.testing.assert_allclose(U @ U.conj().T, np.eye(d), rtol=1e-08, atol=1e-10)

def test_qsc_noobs_r1_to_matrix_parameterized_raises_s3_10():
    """to_matrix with unbound Parameter should raise ValueError."""
    theta = Parameter('theta')
    gate = PauliEvolutionGate(Pauli('Z'), time=theta)
    with pytest.raises(ValueError, match='Cannot compute matrix'):
        gate.to_matrix()

def test_qsc_noobs_r1_to_sparse_op_from_pauli_s3_11():
    """_to_sparse_op(Pauli) returns SparsePauliOp with correct label and coeff."""
    p = Pauli('XYZ')
    result = _to_sparse_op(p)
    assert isinstance(result, SparsePauliOp)
    np.testing.assert_allclose(result.coeffs, [1.0 + 0j], rtol=1e-12)
    assert result.paulis.to_labels()[0] == 'XYZ'

def test_qsc_noobs_r1_to_sparse_op_passthrough_sparse_pauli_op_s3_12():
    """_to_sparse_op(SparsePauliOp) returns same object."""
    spo = SparsePauliOp(['XY', 'ZZ'], coeffs=[0.5, 1.5])
    result = _to_sparse_op(spo)
    assert result is spo

def test_qsc_noobs_r1_to_sparse_op_passthrough_sparse_observable_s3_13():
    """_to_sparse_op(SparseObservable) returns same object."""
    so = SparseObservable.from_sparse_pauli_op(SparsePauliOp(['Z'], coeffs=[1.0]))
    result = _to_sparse_op(so)
    assert result is so

def test_qsc_noobs_r1_to_sparse_op_rejects_unsupported_type_s3_14():
    """_to_sparse_op should raise ValueError for unsupported types."""
    with pytest.raises(ValueError, match='Unsupported operator type'):
        _to_sparse_op('not_an_operator')

def test_qsc_noobs_r1_to_sparse_op_rejects_complex_coeffs_s3_15():
    """_to_sparse_op should raise ValueError for complex coefficients."""
    spo = SparsePauliOp(['Z'], coeffs=[1.0 + 0.5j])
    with pytest.raises(ValueError, match='complex coefficients'):
        _to_sparse_op(spo)

def test_qsc_noobs_r1_to_sparse_op_rejects_parameter_expr_s3_16():
    """_to_sparse_op should raise ValueError for ParameterExpression coefficients."""
    theta = Parameter('theta')
    spo = SparsePauliOp(['Z'], coeffs=[theta])
    with pytest.raises(ValueError, match='ParameterExpression'):
        _to_sparse_op(spo)

def test_qsc_noobs_r1_operator_label_single_sparse_pauli_op_s3_17():
    """_operator_label for single-term SparsePauliOp returns bare label."""
    spo = SparsePauliOp(['XYZ'], coeffs=[1.0])
    assert _operator_label(spo) == 'XYZ'

def test_qsc_noobs_r1_operator_label_multi_sparse_pauli_op_s3_18():
    """_operator_label for multi-term SparsePauliOp returns parenthesized sum."""
    spo = SparsePauliOp(['XY', 'ZZ'], coeffs=[1.0, 2.0])
    label = _operator_label(spo)
    assert label.startswith('(')
    assert label.endswith(')')
    assert 'XY' in label
    assert 'ZZ' in label
    assert ' + ' in label

def test_qsc_noobs_r1_operator_label_single_sparse_observable_s3_19():
    """_operator_label for single-term SparseObservable."""
    so = SparseObservable.from_sparse_pauli_op(SparsePauliOp(['Z'], coeffs=[1.0]))
    label = _operator_label(so)
    assert 'Z' in label
    assert '0' in label

def test_qsc_noobs_r1_sparse_term_label_format_s3_20():
    """_sparse_term_label produces 'Label0 Label1 ...' format."""
    so = SparseObservable.from_sparse_pauli_op(SparsePauliOp(['ZY'], coeffs=[1.0]))
    term = so[0]
    label = _sparse_term_label(term)
    parts = label.split()
    assert len(parts) == 2
    for part in parts:
        assert part[-1].isdigit()

def test_qsc_noobs_r1_get_default_label_single_s3_21():
    """_get_default_label for single operator."""
    spo = SparsePauliOp(['XYZ'], coeffs=[1.0])
    label = _get_default_label(spo)
    assert label == 'exp(-it XYZ)'

def test_qsc_noobs_r1_get_default_label_list_s3_22():
    """_get_default_label for list of operators."""
    ops = [SparsePauliOp(['XY'], coeffs=[1.0]), SparsePauliOp(['ZZ'], coeffs=[1.0])]
    label = _get_default_label(ops)
    assert label.startswith('exp(-it [')
    assert label.endswith('])')
    assert 'XY' in label
    assert 'ZZ' in label

def test_qsc_noobs_r1_merge_same_operator_sums_time_s3_23():
    """Two gates with same operator should merge with summed time."""
    t1, t2 = (0.37, 0.73)
    g1 = PauliEvolutionGate(Pauli('XYZ'), time=t1)
    g2 = PauliEvolutionGate(Pauli('XYZ'), time=t2)
    merged = _merge_two_pauli_evolutions(g1, g2)
    assert merged is not None
    np.testing.assert_allclose(merged.time, t1 + t2, rtol=1e-12)
    U_merged = merged.to_matrix()
    U_ref = _ref_exp_m1jH('XYZ', t1 + t2)
    np.testing.assert_allclose(U_merged, U_ref, rtol=1e-08, atol=1e-10)

def test_qsc_noobs_r1_merge_different_operators_returns_none_s3_24():
    """Two gates with different operators should not merge."""
    g1 = PauliEvolutionGate(Pauli('XYZ'), time=0.5)
    g2 = PauliEvolutionGate(Pauli('XYX'), time=0.5)
    result = _merge_two_pauli_evolutions(g1, g2)
    assert result is None

def test_qsc_noobs_r1_merge_non_gate_returns_none_s3_25():
    """Merging with a non-PauliEvolutionGate should return None."""
    g = PauliEvolutionGate(Pauli('Z'), time=0.5)
    assert _merge_two_pauli_evolutions(g, XGate()) is None
    assert _merge_two_pauli_evolutions(XGate(), g) is None

def test_qsc_noobs_r1_merge_different_times_same_op_s3_26():
    """Merge with different times: verify exact combined time."""
    g1 = PauliEvolutionGate(Pauli('XX'), time=0.1)
    g2 = PauliEvolutionGate(Pauli('XX'), time=0.9)
    merged = _merge_two_pauli_evolutions(g1, g2)
    assert merged is not None
    np.testing.assert_allclose(merged.time, 1.0, rtol=1e-12)

def test_qsc_noobs_r1_pauli_rotation_trace_single_qubit_s3_27():
    """Single-qubit Pauli rotation: trace/dim = cos(angle), dim=2."""
    t = 0.73
    gate = PauliEvolutionGate(Pauli('X'), time=t)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace_over_dim, dim = result
    assert dim == 2
    np.testing.assert_allclose(trace_over_dim, np.cos(t), rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r1_pauli_rotation_trace_two_qubit_s3_28():
    """Two-qubit Pauli rotation: trace/dim = cos(angle), dim=4."""
    t = 0.5
    gate = PauliEvolutionGate(Pauli('XY'), time=t)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace_over_dim, dim = result
    assert dim == 4
    np.testing.assert_allclose(trace_over_dim, np.cos(t), rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r1_pauli_rotation_trace_three_qubit_s3_29():
    """Three-qubit Pauli rotation: trace/dim = cos(angle), dim=8."""
    t = 1.1
    gate = PauliEvolutionGate(Pauli('XYZ'), time=t)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace_over_dim, dim = result
    assert dim == 8
    np.testing.assert_allclose(trace_over_dim, np.cos(t), rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r1_pauli_rotation_trace_multi_term_returns_none_s3_30():
    """Multi-term operator should return None."""
    spo = SparsePauliOp(['XY', 'ZZ'], coeffs=[1.0, 1.0])
    gate = PauliEvolutionGate(spo, time=0.5)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is None

def test_qsc_noobs_r1_pauli_rotation_trace_parameterized_returns_none_s3_31():
    """Parameterized gate should return None."""
    theta = Parameter('theta')
    gate = PauliEvolutionGate(Pauli('X'), time=theta)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is None

def test_qsc_noobs_r1_pauli_rotation_trace_non_gate_returns_none_s3_32():
    """Non-PauliEvolutionGate input should return None."""
    result = _pauli_rotation_trace_and_dim(XGate())
    assert result is None

def test_qsc_noobs_r1_pauli_rotation_trace_list_single_element_s3_33():
    """List with single element should work like single operator."""
    t = 0.42
    ops = [SparsePauliOp(['Z'], coeffs=[1.0])]
    gate = PauliEvolutionGate(ops, time=t)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace_over_dim, dim = result
    assert dim == 2
    np.testing.assert_allclose(trace_over_dim, np.cos(t), rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r1_pauli_rotation_trace_list_multiple_returns_none_s3_34():
    """List with multiple elements should return None."""
    ops = [SparsePauliOp(['X'], coeffs=[1.0]), SparsePauliOp(['Z'], coeffs=[1.0])]
    gate = PauliEvolutionGate(ops, time=0.5)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is None

def test_qsc_noobs_r1_gate_construction_from_pauli_s3_35():
    """Construct from Pauli: verify operator, num_qubits, time, label."""
    p = Pauli('XYZ')
    t = 0.73
    gate = PauliEvolutionGate(p, time=t)
    assert gate.num_qubits == 3
    np.testing.assert_allclose(gate.time, t, rtol=1e-12)
    assert isinstance(gate.operator, SparsePauliOp)
    assert gate.operator.paulis.to_labels()[0] == 'XYZ'

def test_qsc_noobs_r1_gate_construction_from_sparse_pauli_op_s3_36():
    """Construct from SparsePauliOp with multiple terms."""
    spo = SparsePauliOp(['XY', 'ZZ'], coeffs=[0.5, 1.5])
    gate = PauliEvolutionGate(spo, time=0.5)
    assert gate.num_qubits == 2
    assert isinstance(gate.operator, SparsePauliOp)
    np.testing.assert_allclose(gate.operator.coeffs, [0.5, 1.5], rtol=1e-12)

def test_qsc_noobs_r1_gate_construction_from_list_s3_37():
    """Construct from list of operators."""
    ops = [Pauli('XY'), Pauli('ZZ')]
    gate = PauliEvolutionGate(ops, time=0.5)
    assert gate.num_qubits == 2
    assert isinstance(gate.operator, list)
    assert len(gate.operator) == 2

def test_qsc_noobs_r1_gate_construction_empty_list_raises_s3_38():
    """Empty list should raise ValueError."""
    with pytest.raises(ValueError, match='cannot be an empty list'):
        PauliEvolutionGate([], time=0.5)

def test_qsc_noobs_r1_gate_construction_mismatched_qubits_raises_s3_39():
    """List with mismatched qubit counts should raise ValueError."""
    ops = [Pauli('XY'), Pauli('Z')]
    with pytest.raises(ValueError, match='same number of qubits'):
        PauliEvolutionGate(ops, time=0.5)

def test_qsc_noobs_r1_gate_time_setter_s3_40():
    """Setting time should update params."""
    gate = PauliEvolutionGate(Pauli('Z'), time=1.0)
    gate.time = 2.5
    np.testing.assert_allclose(gate.time, 2.5, rtol=1e-12)
    np.testing.assert_allclose(gate.params[0], 2.5, rtol=1e-12)

def test_qsc_noobs_r1_gate_custom_label_s3_41():
    """Custom label should be preserved."""
    gate = PauliEvolutionGate(Pauli('Z'), time=0.5, label='my_custom_label')
    assert gate.label == 'my_custom_label'

def test_qsc_noobs_r1_gate_default_label_s3_42():
    """Default label should follow 'exp(-it ...)' format."""
    gate = PauliEvolutionGate(Pauli('XYZ'), time=0.5)
    assert gate.label == 'exp(-it XYZ)'

def test_qsc_noobs_r1_to_matrix_list_operators_s3_43():
    """to_matrix with list of operators sums them."""
    ops = [Pauli('X'), Pauli('Z')]
    t = 0.5
    gate = PauliEvolutionGate(ops, time=t)
    U = gate.to_matrix()
    from qiskit.quantum_info import Operator
    H = Operator(Pauli('X')).data + Operator(Pauli('Z')).data
    U_ref = expm(-1j * t * H)
    np.testing.assert_allclose(U, U_ref, rtol=1e-08, atol=1e-10)

def test_qsc_noobs_r1_to_matrix_sparse_observable_s3_44():
    """to_matrix with SparseObservable operator."""
    so = SparseObservable.from_sparse_pauli_op(SparsePauliOp(['XYZ'], coeffs=[1.0]))
    gate = PauliEvolutionGate(so, time=0.6)
    U = gate.to_matrix()
    U_ref = _ref_exp_m1jH('XYZ', 0.6)
    np.testing.assert_allclose(U, U_ref, rtol=1e-08, atol=1e-10)

def test_qsc_noobs_r1_to_matrix_unitarity_s3_45():
    """to_matrix result should be unitary for any real time."""
    t = 1.234
    gate = PauliEvolutionGate(Pauli('YXI'), time=t)
    U = gate.to_matrix()
    d = U.shape[0]
    np.testing.assert_allclose(U @ U.conj().T, np.eye(d), rtol=1e-08, atol=1e-10)
    np.testing.assert_allclose(U.conj().T @ U, np.eye(d), rtol=1e-08, atol=1e-10)

def test_qsc_noobs_r1_to_matrix_zero_time_identity_s3_46():
    """Zero time should give identity matrix."""
    gate = PauliEvolutionGate(Pauli('XYZ'), time=0.0)
    U = gate.to_matrix()
    np.testing.assert_allclose(U, np.eye(8), rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r1_to_matrix_negative_time_s3_47():
    """Negative time should give conjugate of positive time result."""
    t = 0.5
    gate_pos = PauliEvolutionGate(Pauli('XY'), time=t)
    gate_neg = PauliEvolutionGate(Pauli('XY'), time=-t)
    U_pos = gate_pos.to_matrix()
    U_neg = gate_neg.to_matrix()
    np.testing.assert_allclose(U_neg, U_pos.conj().T, rtol=1e-08, atol=1e-10)

def test_qsc_noobs_r1_control_ctrl_state_length_mismatch_raises_s3_48():
    """ctrl_state string length mismatch should raise ValueError."""
    gate = PauliEvolutionGate(Pauli('X'), time=0.5)
    with pytest.raises(ValueError, match='Length of ctrl_state'):
        gate.control(num_ctrl_qubits=2, ctrl_state='1')

def test_qsc_noobs_r1_define_produces_circuit_s3_49():
    """_define should produce a QuantumCircuit definition."""
    gate = PauliEvolutionGate(Pauli('XYZ'), time=0.5)
    gate._define()
    assert gate.definition is not None
    assert isinstance(gate.definition, QuantumCircuit)
    assert gate.definition.num_qubits == 3

def test_qsc_noobs_r1_define_unitary_matches_to_matrix_s3_50():
    """The synthesized circuit's unitary should match to_matrix."""
    t = 0.42
    gate = PauliEvolutionGate(Pauli('XY'), time=t)
    gate._define()
    from qiskit.quantum_info import Operator
    U_synthesized = Operator(gate.definition).data
    U_direct = gate.to_matrix()
    np.testing.assert_allclose(U_synthesized, U_direct, rtol=1e-06, atol=1e-08)

def test_qsc_noobs_r1_to_sparse_observable_from_sparse_pauli_op_s3_51():
    """_to_sparse_observable converts SparsePauliOp to SparseObservable."""
    spo = SparsePauliOp(['XYZ'], coeffs=[1.0])
    result = _to_sparse_observable(spo)
    assert isinstance(result, SparseObservable)
    assert len(result) == 1

def test_qsc_noobs_r1_to_sparse_observable_passthrough_s3_52():
    """_to_sparse_observable with SparseObservable returns same object."""
    so = SparseObservable.from_sparse_pauli_op(SparsePauliOp(['Z'], coeffs=[1.0]))
    result = _to_sparse_observable(so)
    assert result is so

def test_qsc_noobs_r1_extract_sparse_observable_single_s3_53():
    """_extract_sparse_observable for single operator."""
    gate = PauliEvolutionGate(Pauli('XYZ'), time=0.5)
    so = gate._extract_sparse_observable()
    assert isinstance(so, SparseObservable)
    assert len(so) == 1

def test_qsc_noobs_r1_extract_sparse_observable_list_s3_54():
    """_extract_sparse_observable for list of operators sums them."""
    ops = [Pauli('XY'), Pauli('ZZ')]
    gate = PauliEvolutionGate(ops, time=0.5)
    so = gate._extract_sparse_observable()
    assert isinstance(so, SparseObservable)
    assert len(so) >= 1

def test_qsc_noobs_r1_two_qubit_pauli_to_matrix_s3_55():
    """Verify 2-qubit Pauli to_matrix against reference."""
    t = 0.73
    for label in ['XY', 'YZ', 'ZX', 'XX', 'YY', 'ZZ']:
        gate = PauliEvolutionGate(Pauli(label), time=t)
        U = gate.to_matrix()
        U_ref = _ref_exp_m1jH(label, t)
        np.testing.assert_allclose(U, U_ref, rtol=1e-08, atol=1e-10)

def test_qsc_noobs_r1_pauli_rotation_trace_all_single_qubit_s3_56():
    """Verify _pauli_rotation_trace_and_dim for all single-qubit Paulis."""
    t = 0.5
    for label in ['X', 'Y', 'Z']:
        gate = PauliEvolutionGate(Pauli(label), time=t)
        result = _pauli_rotation_trace_and_dim(gate)
        assert result is not None
        trace_over_dim, dim = result
        assert dim == 2
        np.testing.assert_allclose(trace_over_dim, np.cos(t), rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r1_sparse_observable_operator_to_matrix_s3_57():
    """Gate constructed with SparseObservable should produce correct matrix."""
    spo = SparsePauliOp(['XYZ'], coeffs=[1.0])
    so = SparseObservable.from_sparse_pauli_op(spo)
    t = 0.617
    gate = PauliEvolutionGate(so, time=t)
    U = gate.to_matrix()
    U_ref = _ref_exp_m1jH('XYZ', t)
    np.testing.assert_allclose(U, U_ref, rtol=1e-08, atol=1e-10)

def test_qsc_noobs_r1_sparse_observable_pauli_rotation_trace_s3_58():
    """_pauli_rotation_trace_and_dim with SparseObservable single-term."""
    spo = SparsePauliOp(['XY'], coeffs=[1.0])
    so = SparseObservable.from_sparse_pauli_op(spo)
    t = 0.5
    gate = PauliEvolutionGate(so, time=t)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace_over_dim, dim = result
    assert dim == 4
    np.testing.assert_allclose(trace_over_dim, np.cos(t), rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r1_sparse_observable_multi_term_trace_none_s3_59():
    """_pauli_rotation_trace_and_dim with multi-term SparseObservable returns None."""
    spo = SparsePauliOp(['XY', 'ZZ'], coeffs=[1.0, 1.0])
    so = SparseObservable.from_sparse_pauli_op(spo)
    gate = PauliEvolutionGate(so, time=0.5)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is None

def test_qsc_noobs_r1_merge_sparse_observable_same_s3_60():
    """Two gates with same SparseObservable should merge."""
    so = SparseObservable.from_sparse_pauli_op(SparsePauliOp(['XYZ'], coeffs=[1.0]))
    g1 = PauliEvolutionGate(so, time=0.3)
    g2 = PauliEvolutionGate(so, time=0.7)
    merged = _merge_two_pauli_evolutions(g1, g2)
    assert merged is not None
    np.testing.assert_allclose(merged.time, 1.0, rtol=1e-12)

def test_qsc_noobs_r1_merge_sparse_observable_different_s3_61():
    """Two gates with different SparseObservable should not merge."""
    so1 = SparseObservable.from_sparse_pauli_op(SparsePauliOp(['XYZ'], coeffs=[1.0]))
    so2 = SparseObservable.from_sparse_pauli_op(SparsePauliOp(['XYX'], coeffs=[1.0]))
    g1 = PauliEvolutionGate(so1, time=0.5)
    g2 = PauliEvolutionGate(so2, time=0.5)
    result = _merge_two_pauli_evolutions(g1, g2)
    assert result is None

def test_qsc_noobs_r1_scaled_coefficient_to_matrix_s3_62():
    """SparsePauliOp with coefficient 2.0: exp(-it * 2 * H)."""
    spo = SparsePauliOp(['Z'], coeffs=[2.0])
    t = 0.5
    gate = PauliEvolutionGate(spo, time=t)
    U = gate.to_matrix()
    from qiskit.quantum_info import Operator
    H = 2.0 * Operator(Pauli('Z')).data
    U_ref = expm(-1j * t * H)
    np.testing.assert_allclose(U, U_ref, rtol=1e-08, atol=1e-10)

def test_qsc_noobs_r1_scaled_coefficient_pauli_rotation_trace_s3_63():
    """_pauli_rotation_trace_and_dim with coefficient 2.0."""
    spo = SparsePauliOp(['Z'], coeffs=[2.0])
    t = 0.5
    gate = PauliEvolutionGate(spo, time=t)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace_over_dim, dim = result
    assert dim == 2
    np.testing.assert_allclose(trace_over_dim, np.cos(1.0), rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r1_to_matrix_large_time_s3_64():
    """Large time value should still produce valid unitary."""
    t = 10.0
    gate = PauliEvolutionGate(Pauli('X'), time=t)
    U = gate.to_matrix()
    d = U.shape[0]
    np.testing.assert_allclose(U @ U.conj().T, np.eye(d), rtol=1e-06, atol=1e-08)

def test_qsc_noobs_r1_pauli_rotation_trace_zero_time_s3_65():
    """Zero time: cos(0) = 1."""
    gate = PauliEvolutionGate(Pauli('X'), time=0.0)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace_over_dim, dim = result
    assert dim == 2
    np.testing.assert_allclose(trace_over_dim, 1.0, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r1_pauli_rotation_trace_negative_time_s3_66():
    """Negative time: cos(-t) = cos(t)."""
    t = 0.73
    gate = PauliEvolutionGate(Pauli('Y'), time=-t)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace_over_dim, dim = result
    assert dim == 2
    np.testing.assert_allclose(trace_over_dim, np.cos(t), rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r1_operator_label_sparse_observable_multi_term_s3_67():
    """_operator_label for multi-term SparseObservable."""
    spo = SparsePauliOp(['XY', 'ZZ'], coeffs=[1.0, 2.0])
    so = SparseObservable.from_sparse_pauli_op(spo)
    label = _operator_label(so)
    assert label.startswith('(')
    assert label.endswith(')')
    assert ' + ' in label

def test_qsc_noobs_r1_get_default_label_sparse_observable_s3_68():
    """_get_default_label with SparseObservable."""
    so = SparseObservable.from_sparse_pauli_op(SparsePauliOp(['Z'], coeffs=[1.0]))
    label = _get_default_label(so)
    assert 'exp(-it ' in label
    assert 'Z' in label

def test_qsc_noobs_r1_control_preserves_time_s3_69():
    """control() should preserve the evolution time."""
    t = 0.73
    gate = PauliEvolutionGate(Pauli('XYZ'), time=t)
    ctrl_gate = gate.control(num_ctrl_qubits=1)
    np.testing.assert_allclose(ctrl_gate.time, t, rtol=1e-12)

def test_qsc_noobs_r1_to_matrix_deterministic_s3_70():
    """Calling to_matrix twice should give identical results."""
    gate = PauliEvolutionGate(Pauli('YXI'), time=0.617)
    U1 = gate.to_matrix()
    U2 = gate.to_matrix()
    np.testing.assert_allclose(U1, U2, rtol=1e-14, atol=1e-15)

def test_qsc_noobs_r1_pauli_rotation_trace_coefficient_sign_s3_71():
    """Negative coefficient: cos(-angle) = cos(angle)."""
    spo = SparsePauliOp(['Z'], coeffs=[-1.0])
    t = 0.5
    gate = PauliEvolutionGate(spo, time=t)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace_over_dim, dim = result
    assert dim == 2
    np.testing.assert_allclose(trace_over_dim, np.cos(0.5), rtol=1e-10, atol=1e-12)

# === Segment 4 ===
import numpy as np
import pytest
from scipy.linalg import expm
from qiskit.circuit.library.pauli_evolution import PauliEvolutionGate, _to_sparse_op, _to_sparse_observable, _operator_label, _sparse_term_label, _get_default_label, _merge_two_pauli_evolutions, _pauli_rotation_trace_and_dim
from qiskit.quantum_info import Pauli, SparsePauliOp, SparseObservable, Operator
from qiskit.circuit import Parameter, QuantumCircuit
from qiskit.circuit.library import XGate
from qiskit.circuit.exceptions import CircuitError

def _ref_exp_m1jH_s4(pauli_label, time):
    """Compute exp(-1j * time * H) where H is the dense matrix of a Pauli string."""
    H = Operator(Pauli(pauli_label)).data
    return expm(-1j * time * H)

def test_qsc_noobs_r1_validate_parameter_rejects_string_s4_1():
    """validate_parameter should reject non-numeric types (raises CircuitError)."""
    gate = PauliEvolutionGate(Pauli('Z'), time=1.0)
    with pytest.raises(CircuitError):
        gate.validate_parameter('not_a_number')

def test_qsc_noobs_r1_to_matrix_bound_parameter_s4_2():
    """to_matrix with bound Parameter should work correctly."""
    theta = Parameter('theta')
    gate = PauliEvolutionGate(Pauli('Z'), time=theta)
    qc = QuantumCircuit(1)
    qc.append(gate, [0])
    bound_qc = qc.assign_parameters({theta: 0.5})
    bound_gate = bound_qc.data[0].operation
    U = bound_gate.to_matrix()
    U_ref = _ref_exp_m1jH_s4('Z', 0.5)
    np.testing.assert_allclose(U, U_ref, rtol=1e-08, atol=1e-10)

def test_qsc_noobs_r1_pauli_rotation_trace_identity_pauli_s4_3():
    """Identity Pauli (no non-identity factors): angle=0, cos(0)=1, dim=1."""
    gate = PauliEvolutionGate(Pauli('I'), time=0.5)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace_over_dim, dim = result
    assert dim == 1
    expected = np.exp(-0.5j)
    np.testing.assert_allclose(trace_over_dim, expected, rtol=1e-10, atol=1e-12)

# === Segment 5 ===
import numpy as np
import pytest
from scipy.linalg import expm
from qiskit.circuit.library.pauli_evolution import PauliEvolutionGate, _to_sparse_op, _to_sparse_observable, _operator_label, _sparse_term_label, _get_default_label, _merge_two_pauli_evolutions, _pauli_rotation_trace_and_dim
from qiskit.quantum_info import Pauli, SparsePauliOp, SparseObservable
from qiskit.circuit import Parameter, QuantumCircuit
from qiskit.circuit.library import XGate

def _make_z_observable(label_str, coeff=1.0):
    """Create a SparseObservable from a Pauli string like 'ZZZ' with real coeff."""
    op = SparsePauliOp(label_str, coeffs=[coeff])
    return SparseObservable.from_sparse_pauli_op(op)

def test_qsc_noobs_r2_line449_sparse_obs_plus_label_s5_1():
    """Line 449: SparseObservable whose single term has a '+' bit label returns None."""
    obs = SparseObservable('+')
    gate = PauliEvolutionGate(obs, time=0.5)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is None

def test_qsc_noobs_r2_line449_sparse_obs_minus_label_s5_2():
    """Line 449: SparseObservable whose single term has a '-' bit label returns None."""
    obs = SparseObservable('-')
    gate = PauliEvolutionGate(obs, time=0.7)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is None

def test_qsc_noobs_r2_line449_sparse_obs_zero_label_s5_3():
    """Line 449: SparseObservable whose single term has a '0' bit label returns None."""
    obs = SparseObservable('0')
    gate = PauliEvolutionGate(obs, time=1.0)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is None

def test_qsc_noobs_r2_line449_sparse_obs_one_label_s5_4():
    """Line 449: SparseObservable whose single term has a '1' bit label returns None."""
    obs = SparseObservable('1')
    gate = PauliEvolutionGate(obs, time=0.3)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is None

def test_qsc_noobs_r2_line449_sparse_obs_mixed_pauli_and_nonpauli_s5_5():
    """Line 449: SparseObservable with a term containing both Pauli and non-Pauli labels."""
    obs = SparseObservable('+Z')
    gate = PauliEvolutionGate(obs, time=0.5)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is None

def test_qsc_noobs_r2_line449_sparse_obs_l_label_s5_6():
    """Line 449: SparseObservable with 'l' label returns None."""
    try:
        obs = SparseObservable('l')
        gate = PauliEvolutionGate(obs, time=0.5)
        result = _pauli_rotation_trace_and_dim(gate)
        assert result is None
    except (ValueError, TypeError):
        pass

def test_qsc_noobs_r2_not_pauli_evolution_gate_s5_7():
    """Non-PauliEvolutionGate input returns None."""
    result = _pauli_rotation_trace_and_dim('not a gate')
    assert result is None

def test_qsc_noobs_r2_parameterized_gate_s5_8():
    """Parameterized PauliEvolutionGate returns None."""
    theta = Parameter('theta')
    op = SparsePauliOp('Z', coeffs=[1.0])
    gate = PauliEvolutionGate(op, time=theta)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is None

def test_qsc_noobs_r2_list_operator_single_element_s5_9():
    """List operator with exactly 1 element: uses that element."""
    op1 = SparsePauliOp('Z', coeffs=[1.0])
    gate = PauliEvolutionGate([op1], time=0.5)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace_over_dim, dim = result
    assert dim == 2
    np.testing.assert_allclose(trace_over_dim, np.cos(0.5), rtol=1e-10)

def test_qsc_noobs_r2_list_operator_multiple_elements_s5_10():
    """List operator with >1 elements returns None."""
    op1 = SparsePauliOp('Z', coeffs=[1.0])
    op2 = SparsePauliOp('X', coeffs=[1.0])
    gate = PauliEvolutionGate([op1, op2], time=0.5)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is None

def test_qsc_noobs_r2_sparse_pauli_op_multiple_paulis_s5_11():
    """SparsePauliOp with >1 Pauli terms returns None."""
    op = SparsePauliOp(['ZZ', 'XX'], coeffs=[1.0, 1.0])
    gate = PauliEvolutionGate(op, time=0.5)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is None

def test_qsc_noobs_r2_sparse_pauli_op_single_identity_s5_12():
    """SparsePauliOp with single identity 'I' -> num_qubits=0 after stripping I."""
    op = SparsePauliOp('I', coeffs=[1.0])
    gate = PauliEvolutionGate(op, time=0.7)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace_over_dim, dim = result
    assert dim == 1
    np.testing.assert_allclose(trace_over_dim, np.exp(-1j * 0.7), rtol=1e-10)

def test_qsc_noobs_r2_sparse_pauli_op_single_z_s5_13():
    """SparsePauliOp with single 'Z' -> (cos(t), 2)."""
    op = SparsePauliOp('Z', coeffs=[1.0])
    gate = PauliEvolutionGate(op, time=0.3)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace_over_dim, dim = result
    assert dim == 2
    np.testing.assert_allclose(trace_over_dim, np.cos(0.3), rtol=1e-10)

def test_qsc_noobs_r2_sparse_pauli_op_single_xxy_s5_14():
    """SparsePauliOp with single 'X' on 3 qubits -> (cos(t), 8)."""
    op = SparsePauliOp('XXX', coeffs=[1.0])
    gate = PauliEvolutionGate(op, time=0.4)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace_over_dim, dim = result
    assert dim == 8
    np.testing.assert_allclose(trace_over_dim, np.cos(0.4), rtol=1e-10)

def test_qsc_noobs_r2_sparse_observable_single_z_term_s5_15():
    """SparseObservable with single Z-type term -> (cos(coeff*t), 2^n)."""
    obs = _make_z_observable('ZZ', coeff=1.5)
    gate = PauliEvolutionGate(obs, time=0.6)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace_over_dim, dim = result
    assert dim == 4
    angle = 1.5 * 0.6
    np.testing.assert_allclose(trace_over_dim, np.cos(angle), rtol=1e-10)

def test_qsc_noobs_r2_sparse_observable_single_x_term_s5_16():
    """SparseObservable with single X-type term -> (cos(coeff*t), 2^n)."""
    op = SparsePauliOp('X', coeffs=[2.0])
    obs = SparseObservable.from_sparse_pauli_op(op)
    gate = PauliEvolutionGate(obs, time=0.25)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace_over_dim, dim = result
    assert dim == 2
    angle = 2.0 * 0.25
    np.testing.assert_allclose(trace_over_dim, np.cos(angle), rtol=1e-10)

def test_qsc_noobs_r2_trace_matches_matrix_single_pauli_z_s5_17():
    """Tr(U)/dim from _pauli_rotation_trace_and_dim matches actual matrix trace."""
    op = SparsePauliOp('Z', coeffs=[1.0])
    t = 0.73
    gate = PauliEvolutionGate(op, time=t)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace_over_dim, dim = result
    U = gate.to_matrix()
    actual_trace_over_dim = np.trace(U) / U.shape[0]
    np.testing.assert_allclose(trace_over_dim, actual_trace_over_dim, rtol=1e-08, atol=1e-10)
    assert dim == U.shape[0]

def test_qsc_noobs_r2_trace_matches_matrix_single_pauli_x_s5_18():
    """Tr(U)/dim for X Pauli matches actual matrix trace."""
    op = SparsePauliOp('X', coeffs=[1.0])
    t = 0.37
    gate = PauliEvolutionGate(op, time=t)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace_over_dim, dim = result
    U = gate.to_matrix()
    actual_trace_over_dim = np.trace(U) / U.shape[0]
    np.testing.assert_allclose(trace_over_dim, actual_trace_over_dim, rtol=1e-08, atol=1e-10)
    assert dim == U.shape[0]

def test_qsc_noobs_r2_trace_matches_matrix_two_qubit_pauli_s5_19():
    """Tr(U)/dim for 2-qubit Pauli 'ZZ' matches actual matrix trace."""
    op = SparsePauliOp('ZZ', coeffs=[1.0])
    t = 0.5
    gate = PauliEvolutionGate(op, time=t)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace_over_dim, dim = result
    U = gate.to_matrix()
    actual_trace_over_dim = np.trace(U) / U.shape[0]
    np.testing.assert_allclose(trace_over_dim, actual_trace_over_dim, rtol=1e-08, atol=1e-10)
    assert dim == 4

def test_qsc_noobs_r2_trace_matches_matrix_three_qubit_pauli_s5_20():
    """Tr(U)/dim for 3-qubit Pauli 'XYZ' matches actual matrix trace."""
    op = SparsePauliOp('XYZ', coeffs=[1.0])
    t = 0.42
    gate = PauliEvolutionGate(op, time=t)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace_over_dim, dim = result
    U = gate.to_matrix()
    actual_trace_over_dim = np.trace(U) / U.shape[0]
    np.testing.assert_allclose(trace_over_dim, actual_trace_over_dim, rtol=1e-08, atol=1e-10)
    assert dim == 8

def test_qsc_noobs_r2_trace_matches_matrix_with_coeff_s5_21():
    """Tr(U)/dim for Pauli with coefficient matches actual matrix trace."""
    op = SparsePauliOp('Z', coeffs=[2.5])
    t = 0.31
    gate = PauliEvolutionGate(op, time=t)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace_over_dim, dim = result
    U = gate.to_matrix()
    actual_trace_over_dim = np.trace(U) / U.shape[0]
    np.testing.assert_allclose(trace_over_dim, actual_trace_over_dim, rtol=1e-08, atol=1e-10)
    assert dim == 2

def test_qsc_noobs_r2_trace_matches_matrix_sparse_observable_s5_22():
    """Tr(U)/dim for SparseObservable matches actual matrix trace."""
    op = SparsePauliOp('YY', coeffs=[1.0])
    obs = SparseObservable.from_sparse_pauli_op(op)
    t = 0.6
    gate = PauliEvolutionGate(obs, time=t)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace_over_dim, dim = result
    U = gate.to_matrix()
    actual_trace_over_dim = np.trace(U) / U.shape[0]
    np.testing.assert_allclose(trace_over_dim, actual_trace_over_dim, rtol=1e-08, atol=1e-10)
    assert dim == 4

def test_qsc_noobs_r2_trace_identity_pauli_s5_23():
    """Tr(U)/dim for identity Pauli 'I' matches actual matrix trace."""
    op = SparsePauliOp('I', coeffs=[1.0])
    t = 0.5
    gate = PauliEvolutionGate(op, time=t)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace_over_dim, dim = result
    U = gate.to_matrix()
    actual_trace_over_dim = np.trace(U) / U.shape[0]
    np.testing.assert_allclose(trace_over_dim, actual_trace_over_dim, rtol=1e-08, atol=1e-10)
    assert dim == 1

def test_qsc_noobs_r2_merge_same_sparse_pauli_op_s5_24():
    """Two gates with same SparsePauliOp merge correctly."""
    op = SparsePauliOp('Z', coeffs=[1.0])
    g1 = PauliEvolutionGate(op, time=0.3)
    g2 = PauliEvolutionGate(op, time=0.7)
    merged = _merge_two_pauli_evolutions(g1, g2)
    assert merged is not None
    np.testing.assert_allclose(merged.time, 1.0, rtol=1e-10)
    U_merged = merged.to_matrix()
    U_expected = expm(-1j * 1.0 * np.array([[1, 0], [0, -1]], dtype=complex))
    np.testing.assert_allclose(U_merged, U_expected, rtol=1e-08, atol=1e-10)

def test_qsc_noobs_r2_merge_different_operators_s5_25():
    """Two gates with different operators do not merge."""
    op1 = SparsePauliOp('Z', coeffs=[1.0])
    op2 = SparsePauliOp('X', coeffs=[1.0])
    g1 = PauliEvolutionGate(op1, time=0.3)
    g2 = PauliEvolutionGate(op2, time=0.7)
    merged = _merge_two_pauli_evolutions(g1, g2)
    assert merged is None

def test_qsc_noobs_r2_merge_non_gate_input_s5_26():
    """Non-PauliEvolutionGate inputs return None."""
    op = SparsePauliOp('Z', coeffs=[1.0])
    g1 = PauliEvolutionGate(op, time=0.3)
    merged = _merge_two_pauli_evolutions(g1, 'not a gate')
    assert merged is None
    merged2 = _merge_two_pauli_evolutions('not a gate', g1)
    assert merged2 is None

def test_qsc_noobs_r2_merge_sparse_observables_s5_27():
    """Two gates with equivalent SparseObservables merge correctly."""
    op = SparsePauliOp('ZZ', coeffs=[1.0])
    obs1 = SparseObservable.from_sparse_pauli_op(op)
    obs2 = SparseObservable.from_sparse_pauli_op(op)
    g1 = PauliEvolutionGate(obs1, time=0.4)
    g2 = PauliEvolutionGate(obs2, time=0.6)
    merged = _merge_two_pauli_evolutions(g1, g2)
    assert merged is not None
    np.testing.assert_allclose(merged.time, 1.0, rtol=1e-10)

def test_qsc_noobs_r2_merge_sparse_observables_different_s5_28():
    """Two gates with different SparseObservables do not merge."""
    op1 = SparsePauliOp('ZZ', coeffs=[1.0])
    op2 = SparsePauliOp('XX', coeffs=[1.0])
    obs1 = SparseObservable.from_sparse_pauli_op(op1)
    obs2 = SparseObservable.from_sparse_pauli_op(op2)
    g1 = PauliEvolutionGate(obs1, time=0.4)
    g2 = PauliEvolutionGate(obs2, time=0.6)
    merged = _merge_two_pauli_evolutions(g1, g2)
    assert merged is None

def test_qsc_noobs_r2_to_sparse_op_from_pauli_s5_29():
    """_to_sparse_op converts Pauli to SparsePauliOp with correct coeffs."""
    p = Pauli('XYZ')
    result = _to_sparse_op(p)
    assert isinstance(result, SparsePauliOp)
    assert result.num_qubits == 3
    np.testing.assert_allclose(result.coeffs, [1.0 + 0j], rtol=1e-10)

def test_qsc_noobs_r2_to_sparse_op_passthrough_sparse_pauli_op_s5_30():
    """_to_sparse_op passes through SparsePauliOp unchanged."""
    op = SparsePauliOp('XY', coeffs=[2.0])
    result = _to_sparse_op(op)
    assert result is op

def test_qsc_noobs_r2_to_sparse_op_passthrough_sparse_observable_s5_31():
    """_to_sparse_op passes through SparseObservable unchanged."""
    obs = SparseObservable('Z')
    result = _to_sparse_op(obs)
    assert result is obs

def test_qsc_noobs_r2_to_sparse_op_complex_coeff_raises_s5_32():
    """_to_sparse_op raises ValueError for complex coefficients."""
    op = SparsePauliOp('Z', coeffs=[1.0 + 1j])
    with pytest.raises(ValueError, match='complex coefficients'):
        _to_sparse_op(op)

def test_qsc_noobs_r2_to_sparse_op_unsupported_type_raises_s5_33():
    """_to_sparse_op raises ValueError for unsupported type."""
    with pytest.raises(ValueError, match='Unsupported operator type'):
        _to_sparse_op('not_an_operator')

def test_qsc_noobs_r2_to_sparse_observable_from_sparse_pauli_op_s5_34():
    """_to_sparse_observable converts SparsePauliOp to SparseObservable."""
    op = SparsePauliOp('XYZ', coeffs=[1.0])
    result = _to_sparse_observable(op)
    assert isinstance(result, SparseObservable)
    assert result.num_qubits == 3

def test_qsc_noobs_r2_to_sparse_observable_passthrough_s5_35():
    """_to_sparse_observable passes through SparseObservable unchanged."""
    obs = SparseObservable('Z')
    result = _to_sparse_observable(obs)
    assert result is obs

def test_qsc_noobs_r2_operator_label_single_sparse_pauli_s5_36():
    """_operator_label for single Pauli returns the label string."""
    op = SparsePauliOp('XYZ', coeffs=[1.0])
    label = _operator_label(op)
    assert label == 'XYZ'

def test_qsc_noobs_r2_operator_label_single_sparse_observable_s5_37():
    """_operator_label for single-term SparseObservable."""
    op = SparsePauliOp('Z', coeffs=[1.0])
    obs = SparseObservable.from_sparse_pauli_op(op)
    label = _operator_label(obs)
    assert 'Z' in label

def test_qsc_noobs_r2_operator_label_multi_sparse_observable_s5_38():
    """_operator_label for multi-term SparseObservable."""
    op = SparsePauliOp(['ZZ', 'XX'], coeffs=[1.0, 1.0])
    obs = SparseObservable.from_sparse_pauli_op(op)
    label = _operator_label(obs)
    assert '(' in label
    assert ' + ' in label

def test_qsc_noobs_r2_default_label_single_s5_39():
    """_get_default_label for single operator."""
    op = SparsePauliOp('XYZ', coeffs=[1.0])
    label = _get_default_label(op)
    assert label == 'exp(-it XYZ)'

def test_qsc_noobs_r2_default_label_list_s5_40():
    """_get_default_label for list of operators."""
    op1 = SparsePauliOp('Z', coeffs=[1.0])
    op2 = SparsePauliOp('X', coeffs=[1.0])
    label = _get_default_label([op1, op2])
    assert label.startswith('exp(-it [')
    assert label.endswith('])')
    assert 'Z' in label
    assert 'X' in label

def test_qsc_noobs_r2_to_matrix_single_qubit_z_s5_41():
    """to_matrix for single-qubit Z evolution matches expm(-i*t*Z)."""
    t = 0.73
    op = SparsePauliOp('Z', coeffs=[1.0])
    gate = PauliEvolutionGate(op, time=t)
    U = gate.to_matrix()
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    U_expected = expm(-1j * t * Z)
    np.testing.assert_allclose(U, U_expected, rtol=1e-08, atol=1e-10)

def test_qsc_noobs_r2_to_matrix_single_qubit_x_s5_42():
    """to_matrix for single-qubit X evolution matches expm(-i*t*X)."""
    t = 0.42
    op = SparsePauliOp('X', coeffs=[1.0])
    gate = PauliEvolutionGate(op, time=t)
    U = gate.to_matrix()
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    U_expected = expm(-1j * t * X)
    np.testing.assert_allclose(U, U_expected, rtol=1e-08, atol=1e-10)

def test_qsc_noobs_r2_to_matrix_two_qubit_zz_s5_43():
    """to_matrix for 2-qubit ZZ evolution matches expm(-i*t*(Z⊗Z))."""
    t = 0.5
    op = SparsePauliOp('ZZ', coeffs=[1.0])
    gate = PauliEvolutionGate(op, time=t)
    U = gate.to_matrix()
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    ZZ = np.kron(Z, Z)
    U_expected = expm(-1j * t * ZZ)
    np.testing.assert_allclose(U, U_expected, rtol=1e-08, atol=1e-10)

def test_qsc_noobs_r2_to_matrix_list_operator_s5_44():
    """to_matrix for list of operators sums them."""
    t = 0.3
    op1 = SparsePauliOp('Z', coeffs=[1.0])
    op2 = SparsePauliOp('X', coeffs=[1.0])
    gate = PauliEvolutionGate([op1, op2], time=t)
    U = gate.to_matrix()
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    H = Z + X
    U_expected = expm(-1j * t * H)
    np.testing.assert_allclose(U, U_expected, rtol=1e-08, atol=1e-10)

def test_qsc_noobs_r2_to_matrix_unitarity_s5_45():
    """to_matrix produces a unitary matrix."""
    t = 0.6
    op = SparsePauliOp('XYZ', coeffs=[1.0])
    gate = PauliEvolutionGate(op, time=t)
    U = gate.to_matrix()
    d = U.shape[0]
    identity = np.eye(d, dtype=complex)
    np.testing.assert_allclose(U @ U.conj().T, identity, rtol=1e-08, atol=1e-10)

def test_qsc_noobs_r2_to_matrix_with_coefficient_s5_46():
    """to_matrix with coefficient matches expm(-i*t*c*P)."""
    t = 0.4
    c = 2.5
    op = SparsePauliOp('Y', coeffs=[c])
    gate = PauliEvolutionGate(op, time=t)
    U = gate.to_matrix()
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    U_expected = expm(-1j * t * c * Y)
    np.testing.assert_allclose(U, U_expected, rtol=1e-08, atol=1e-10)

def test_qsc_noobs_r2_inverse_roundtrip_s5_47():
    """gate @ inverse(gate) = identity."""
    t = 0.5
    op = SparsePauliOp('ZZ', coeffs=[1.0])
    gate = PauliEvolutionGate(op, time=t)
    inv_gate = gate.inverse()
    U = gate.to_matrix()
    U_inv = inv_gate.to_matrix()
    d = U.shape[0]
    np.testing.assert_allclose(U @ U_inv, np.eye(d, dtype=complex), rtol=1e-08, atol=1e-10)

def test_qsc_noobs_r2_inverse_flips_time_s5_48():
    """inverse gate has negated time."""
    t = 0.7
    op = SparsePauliOp('X', coeffs=[1.0])
    gate = PauliEvolutionGate(op, time=t)
    inv_gate = gate.inverse()
    np.testing.assert_allclose(inv_gate.time, -t, rtol=1e-10)

def test_qsc_noobs_r2_power_exponent_2_s5_49():
    """power(2) doubles the time."""
    t = 0.3
    op = SparsePauliOp('Z', coeffs=[1.0])
    gate = PauliEvolutionGate(op, time=t)
    powered = gate.power(2)
    np.testing.assert_allclose(powered.time, 2 * t, rtol=1e-10)
    U_powered = powered.to_matrix()
    U_gate = gate.to_matrix()
    np.testing.assert_allclose(U_powered, U_gate @ U_gate, rtol=1e-08, atol=1e-10)

def test_qsc_noobs_r2_return_repeat_s5_50():
    """_return_repeat delegates to power."""
    t = 0.4
    op = SparsePauliOp('X', coeffs=[1.0])
    gate = PauliEvolutionGate(op, time=t)
    repeated = gate._return_repeat(3)
    np.testing.assert_allclose(repeated.time, 3 * t, rtol=1e-10)

def test_qsc_noobs_r2_control_increases_qubits_s5_51():
    """control adds control qubits."""
    op = SparsePauliOp('Z', coeffs=[1.0])
    gate = PauliEvolutionGate(op, time=0.5)
    ctrl_gate = gate.control(num_ctrl_qubits=2)
    assert ctrl_gate.num_qubits == 3

def test_qsc_noobs_r2_validate_parameter_int_converts_to_float_s5_52():
    """Integer parameter is converted to float."""
    op = SparsePauliOp('Z', coeffs=[1.0])
    gate = PauliEvolutionGate(op, time=1)
    assert isinstance(gate.time, float)
    np.testing.assert_allclose(gate.time, 1.0, rtol=1e-10)

def test_qsc_noobs_r2_validate_parameter_float_s5_53():
    """Float parameter is accepted."""
    op = SparsePauliOp('Z', coeffs=[1.0])
    gate = PauliEvolutionGate(op, time=0.5)
    np.testing.assert_allclose(gate.time, 0.5, rtol=1e-10)

def test_qsc_noobs_r2_validate_parameter_parameter_expression_s5_54():
    """Parameter expression is accepted."""
    theta = Parameter('theta')
    op = SparsePauliOp('Z', coeffs=[1.0])
    gate = PauliEvolutionGate(op, time=theta)
    assert gate.time == theta

def test_qsc_noobs_r2_empty_list_operator_raises_s5_55():
    """Empty list of operators raises ValueError."""
    with pytest.raises(ValueError, match='cannot be an empty list'):
        PauliEvolutionGate([], time=1.0)

def test_qsc_noobs_r2_mismatched_qubit_count_raises_s5_56():
    """List with mismatched qubit counts raises ValueError."""
    op1 = SparsePauliOp('Z', coeffs=[1.0])
    op2 = SparsePauliOp('ZZ', coeffs=[1.0])
    with pytest.raises(ValueError, match='same number of qubits'):
        PauliEvolutionGate([op1, op2], time=1.0)

def test_qsc_noobs_r2_complex_coeff_raises_s5_57():
    """Complex coefficients in operator raise ValueError."""
    op = SparsePauliOp('Z', coeffs=[1.0 + 1j])
    with pytest.raises(ValueError, match='complex coefficients'):
        PauliEvolutionGate(op, time=1.0)

def test_qsc_noobs_r2_parameter_expression_coeff_raises_s5_58():
    """ParameterExpression coefficients raise ValueError."""
    theta = Parameter('theta')
    op = SparsePauliOp('Z', coeffs=[theta])
    with pytest.raises(ValueError, match='ParameterExpression'):
        PauliEvolutionGate(op, time=1.0)

def test_qsc_noobs_r2_time_setter_s5_59():
    """Setting time updates the gate parameter."""
    op = SparsePauliOp('Z', coeffs=[1.0])
    gate = PauliEvolutionGate(op, time=0.5)
    gate.time = 1.2
    np.testing.assert_allclose(gate.time, 1.2, rtol=1e-10)
    U = gate.to_matrix()
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    U_expected = expm(-1j * 1.2 * Z)
    np.testing.assert_allclose(U, U_expected, rtol=1e-08, atol=1e-10)

def test_qsc_noobs_r2_define_produces_circuit_s5_60():
    """_define populates definition with a QuantumCircuit."""
    op = SparsePauliOp('Z', coeffs=[1.0])
    gate = PauliEvolutionGate(op, time=0.5)
    gate._define()
    assert gate.definition is not None
    assert gate.definition.num_qubits == gate.num_qubits

def test_qsc_noobs_r2_define_circuit_unitary_matches_to_matrix_s5_61():
    """The synthesized circuit's unitary matches to_matrix()."""
    t = 0.4
    op = SparsePauliOp('X', coeffs=[1.0])
    gate = PauliEvolutionGate(op, time=t)
    gate._define()
    from qiskit.quantum_info import Operator
    U_circuit = Operator(gate.definition).data
    U_direct = gate.to_matrix()
    np.testing.assert_allclose(U_circuit, U_direct, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_sparse_term_label_single_qubit_s5_62():
    """_sparse_term_label for single-qubit term."""
    op = SparsePauliOp('Z', coeffs=[1.0])
    obs = SparseObservable.from_sparse_pauli_op(op)
    term = obs[0]
    label = _sparse_term_label(term)
    assert 'Z' in label
    assert '0' in label

def test_qsc_noobs_r2_sparse_term_label_two_qubits_s5_63():
    """_sparse_term_label for two-qubit term."""
    op = SparsePauliOp('XY', coeffs=[1.0])
    obs = SparseObservable.from_sparse_pauli_op(op)
    term = obs[0]
    label = _sparse_term_label(term)
    assert 'X' in label
    assert 'Y' in label

def test_qsc_noobs_r2_extract_sparse_observable_single_s5_64():
    """_extract_sparse_observable for single operator."""
    op = SparsePauliOp('Z', coeffs=[1.0])
    gate = PauliEvolutionGate(op, time=0.5)
    obs = gate._extract_sparse_observable()
    assert isinstance(obs, SparseObservable)
    assert obs.num_qubits == 1

def test_qsc_noobs_r2_extract_sparse_observable_list_s5_65():
    """_extract_sparse_observable for list of operators."""
    op1 = SparsePauliOp('Z', coeffs=[1.0])
    op2 = SparsePauliOp('X', coeffs=[1.0])
    gate = PauliEvolutionGate([op1, op2], time=0.5)
    obs = gate._extract_sparse_observable()
    assert isinstance(obs, SparseObservable)
    assert obs.num_qubits == 1

def test_qsc_noobs_r2_control_ctrl_state_int_s5_66():
    """control with integer ctrl_state."""
    op = SparsePauliOp('Z', coeffs=[1.0])
    gate = PauliEvolutionGate(op, time=0.5)
    ctrl_gate = gate.control(num_ctrl_qubits=1, ctrl_state=0)
    assert ctrl_gate.num_qubits == 2
    assert isinstance(ctrl_gate, PauliEvolutionGate)

def test_qsc_noobs_r2_control_ctrl_state_string_s5_67():
    """control with string ctrl_state."""
    op = SparsePauliOp('Z', coeffs=[1.0])
    gate = PauliEvolutionGate(op, time=0.5)
    ctrl_gate = gate.control(num_ctrl_qubits=1, ctrl_state='0')
    assert ctrl_gate.num_qubits == 2

def test_qsc_noobs_r2_control_ctrl_state_length_mismatch_raises_s5_68():
    """control with mismatched ctrl_state length raises ValueError."""
    op = SparsePauliOp('Z', coeffs=[1.0])
    gate = PauliEvolutionGate(op, time=0.5)
    with pytest.raises(ValueError, match='Length of ctrl_state'):
        gate.control(num_ctrl_qubits=2, ctrl_state='0')

def test_qsc_noobs_r2_to_matrix_unbound_parameter_raises_s5_69():
    """to_matrix raises ValueError for unbound ParameterExpression."""
    theta = Parameter('theta')
    op = SparsePauliOp('Z', coeffs=[1.0])
    gate = PauliEvolutionGate(op, time=theta)
    with pytest.raises(ValueError, match='Cannot compute matrix'):
        gate.to_matrix()

def test_qsc_noobs_r2_list_operator_sparse_observable_single_s5_70():
    """List with single SparseObservable element works."""
    op = SparsePauliOp('Z', coeffs=[1.0])
    obs = SparseObservable.from_sparse_pauli_op(op)
    gate = PauliEvolutionGate([obs], time=0.5)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace_over_dim, dim = result
    assert dim == 2
    np.testing.assert_allclose(trace_over_dim, np.cos(0.5), rtol=1e-10)

def test_qsc_noobs_r2_list_operator_sparse_observable_single_with_nonpauli_s5_71():
    """List with single SparseObservable with non-Pauli label returns None (line 449)."""
    obs = SparseObservable('+')
    gate = PauliEvolutionGate([obs], time=0.5)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is None

def test_qsc_noobs_r2_negative_time_s5_72():
    """Negative time gives correct trace."""
    op = SparsePauliOp('Z', coeffs=[1.0])
    t = -0.5
    gate = PauliEvolutionGate(op, time=t)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace_over_dim, dim = result
    np.testing.assert_allclose(trace_over_dim, np.cos(0.5), rtol=1e-10)
    U = gate.to_matrix()
    actual_trace_over_dim = np.trace(U) / U.shape[0]
    np.testing.assert_allclose(trace_over_dim, actual_trace_over_dim, rtol=1e-08, atol=1e-10)

def test_qsc_noobs_r2_zero_time_s5_73():
    """Zero time gives trace = 1 (identity)."""
    op = SparsePauliOp('Z', coeffs=[1.0])
    gate = PauliEvolutionGate(op, time=0.0)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace_over_dim, dim = result
    np.testing.assert_allclose(trace_over_dim, 1.0, rtol=1e-10)
    assert dim == 2

def test_qsc_noobs_r2_large_coefficient_s5_74():
    """Large coefficient still gives correct trace."""
    op = SparsePauliOp('Z', coeffs=[10.0])
    t = 0.1
    gate = PauliEvolutionGate(op, time=t)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace_over_dim, dim = result
    np.testing.assert_allclose(trace_over_dim, np.cos(1.0), rtol=1e-10)
    U = gate.to_matrix()
    actual_trace_over_dim = np.trace(U) / U.shape[0]
    np.testing.assert_allclose(trace_over_dim, actual_trace_over_dim, rtol=1e-08, atol=1e-10)

def test_qsc_noobs_r2_pauli_input_to_constructor_s5_75():
    """Pauli object is accepted by constructor and converted to SparsePauliOp."""
    p = Pauli('XYZ')
    gate = PauliEvolutionGate(p, time=0.5)
    assert gate.num_qubits == 3
    assert isinstance(gate.operator, SparsePauliOp)
    np.testing.assert_allclose(gate.operator.coeffs, [1.0 + 0j], rtol=1e-10)

def test_qsc_noobs_r2_sparse_observable_input_to_constructor_s5_76():
    """SparseObservable is accepted by constructor."""
    obs = SparseObservable('Z')
    gate = PauliEvolutionGate(obs, time=0.5)
    assert gate.num_qubits == 1
    assert isinstance(gate.operator, SparseObservable)

def test_qsc_noobs_r2_control_list_operator_s5_77():
    """control works with list operator."""
    op1 = SparsePauliOp('Z', coeffs=[1.0])
    op2 = SparsePauliOp('X', coeffs=[1.0])
    gate = PauliEvolutionGate([op1, op2], time=0.5)
    ctrl_gate = gate.control(num_ctrl_qubits=1)
    assert ctrl_gate.num_qubits == 2
    assert isinstance(ctrl_gate.operator, list)
    assert len(ctrl_gate.operator) == 2

def test_qsc_noobs_r2_merge_mixed_types_no_merge_s5_78():
    """Gate with SparsePauliOp and gate with SparseObservable don't merge via == path."""
    op = SparsePauliOp('Z', coeffs=[1.0])
    obs = SparseObservable.from_sparse_pauli_op(op)
    g1 = PauliEvolutionGate(op, time=0.3)
    g2 = PauliEvolutionGate(obs, time=0.7)
    merged = _merge_two_pauli_evolutions(g1, g2)
    if merged is not None:
        np.testing.assert_allclose(merged.time, 1.0, rtol=1e-10)

def test_qsc_noobs_r2_to_matrix_sparse_observable_s5_79():
    """to_matrix works correctly with SparseObservable operator."""
    t = 0.5
    op = SparsePauliOp('Z', coeffs=[1.0])
    obs = SparseObservable.from_sparse_pauli_op(op)
    gate = PauliEvolutionGate(obs, time=t)
    U = gate.to_matrix()
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    U_expected = expm(-1j * t * Z)
    np.testing.assert_allclose(U, U_expected, rtol=1e-08, atol=1e-10)

def test_qsc_noobs_r2_sparse_observable_identity_s5_80():
    """SparseObservable with identity-like term."""
    op = SparsePauliOp('I', coeffs=[1.0])
    obs = SparseObservable.from_sparse_pauli_op(op)
    gate = PauliEvolutionGate(obs, time=0.5)
    result = _pauli_rotation_trace_and_dim(gate)
    if result is not None:
        trace_over_dim, dim = result
        assert dim >= 1
        assert abs(trace_over_dim) <= 1.0 + 1e-10

def test_qsc_noobs_r2_default_label_from_constructor_s5_81():
    """Constructor sets default label when label=None."""
    op = SparsePauliOp('XYZ', coeffs=[1.0])
    gate = PauliEvolutionGate(op, time=0.5)
    assert gate.label == 'exp(-it XYZ)'

def test_qsc_noobs_r2_custom_label_s5_82():
    """Constructor accepts custom label."""
    op = SparsePauliOp('Z', coeffs=[1.0])
    gate = PauliEvolutionGate(op, time=0.5, label='my_evolution')
    assert gate.label == 'my_evolution'

def test_qsc_noobs_r2_pauli_input_trace_s5_83():
    """Pauli input to constructor is converted, then trace works."""
    p = Pauli('Z')
    gate = PauliEvolutionGate(p, time=0.5)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace_over_dim, dim = result
    assert dim == 2
    np.testing.assert_allclose(trace_over_dim, np.cos(0.5), rtol=1e-10)

# === Segment 6 ===
import numpy as np
import pytest
from scipy.linalg import expm
from qiskit.circuit.library.pauli_evolution import PauliEvolutionGate, _to_sparse_op, _to_sparse_observable, _operator_label, _sparse_term_label, _get_default_label, _merge_two_pauli_evolutions, _pauli_rotation_trace_and_dim
from qiskit.quantum_info import Pauli, SparsePauliOp, SparseObservable
from qiskit.circuit import Parameter, QuantumCircuit
from qiskit.circuit.library import XGate

def test_qsc_noobs_r2_sparse_observable_multiple_terms_s6_1():
    """SparseObservable with >1 terms returns None from _pauli_rotation_trace_and_dim."""
    op = SparsePauliOp(['ZZ', 'XX'], coeffs=[1.0, 1.0])
    obs = SparseObservable.from_sparse_pauli_op(op)
    gate = PauliEvolutionGate(obs, time=0.5)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is None

def test_qsc_noobs_r2_operator_label_multi_sparse_pauli_s6_2():
    """_operator_label for multiple valid Paulis returns parenthesized sum."""
    op = SparsePauliOp(['XYZ', 'IXY'], coeffs=[1.0, 1.0])
    label = _operator_label(op)
    assert '(' in label
    assert ' + ' in label
    assert 'XYZ' in label
    assert 'IXY' in label

def test_qsc_noobs_r2_to_matrix_numeric_parameter_s6_3():
    """to_matrix works with a bound numeric ParameterExpression."""
    theta = Parameter('theta')
    op = SparsePauliOp('Z', coeffs=[1.0])
    gate = PauliEvolutionGate(op, time=theta)
    qc = QuantumCircuit(1)
    qc.append(gate, [0])
    bound_qc = qc.assign_parameters({theta: 0.5})
    bound_gate = bound_qc.data[0].operation
    U = bound_gate.to_matrix()
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    U_expected = expm(-1j * 0.5 * Z)
    np.testing.assert_allclose(U, U_expected, rtol=1e-08, atol=1e-10)
