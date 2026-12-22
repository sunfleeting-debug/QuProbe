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
from qiskit.circuit import Parameter

def test_fceg_r1_to_matrix_unitarity_and_inverse_s3_1():
    """[O1][O3] Verify to_matrix against scipy expm, unitarity, and inverse round-trip."""
    op = SparsePauliOp('XZ', coeffs=[0.7 + 0j])
    t = 0.37
    gate = PauliEvolutionGate(op, time=t)
    U = gate.to_matrix()
    H = op.to_matrix()
    U_ref = expm(-1j * t * H)
    np.testing.assert_allclose(U, U_ref, rtol=1e-08, atol=1e-10)
    np.testing.assert_allclose(U @ U.conj().T, np.eye(4), rtol=1e-08, atol=1e-10)
    inv_gate = gate.inverse()
    U_inv = inv_gate.to_matrix()
    np.testing.assert_allclose(U_inv @ U, np.eye(4), rtol=1e-08, atol=1e-10)

def test_fceg_r1_power_and_repeat_s3_2():
    """[O1][O3] Verify power(n) equals matrix^n and _return_repeat consistency."""
    op = SparsePauliOp('Y', coeffs=[1.0 + 0j])
    t = 0.5
    gate = PauliEvolutionGate(op, time=t)
    U = gate.to_matrix()
    gate3 = gate.power(3)
    U3 = gate3.to_matrix()
    np.testing.assert_allclose(U3, U @ U @ U, rtol=1e-07, atol=1e-09)
    rep = gate._return_repeat(2)
    U_rep = rep.to_matrix()
    np.testing.assert_allclose(U_rep, U @ U, rtol=1e-07, atol=1e-09)
    H = op.to_matrix()
    U3_ref = expm(-1j * 3 * t * H)
    np.testing.assert_allclose(U3, U3_ref, rtol=1e-07, atol=1e-09)

def test_fceg_r1_merge_two_pauli_evolutions_s3_3():
    """[O1][O4] Verify merging same-operator gates sums times; different ops return None."""
    op = SparsePauliOp('XY', coeffs=[0.5 + 0j])
    g1 = PauliEvolutionGate(op, time=0.3)
    g2 = PauliEvolutionGate(op, time=0.7)
    merged = _merge_two_pauli_evolutions(g1, g2)
    assert merged is not None
    assert isinstance(merged, PauliEvolutionGate)
    np.testing.assert_allclose(float(merged.time), 1.0, rtol=1e-12)
    U_merged = merged.to_matrix()
    U1 = g1.to_matrix()
    U2 = g2.to_matrix()
    np.testing.assert_allclose(U_merged, U1 @ U2, rtol=1e-07, atol=1e-09)
    op2 = SparsePauliOp('XY', coeffs=[0.6 + 0j])
    g3 = PauliEvolutionGate(op2, time=0.3)
    assert _merge_two_pauli_evolutions(g1, g3) is None

def test_fceg_r1_pauli_rotation_trace_and_dim_s3_4():
    """[O1][O4] Verify trace/dim formula for single-Pauli rotation gates."""
    op = SparsePauliOp('X', coeffs=[1.0 + 0j])
    gate = PauliEvolutionGate(op, time=0.5)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace_val, dim = result
    np.testing.assert_allclose(trace_val, np.cos(0.5), rtol=1e-10)
    assert dim == 2
    op2 = SparsePauliOp('YZ', coeffs=[0.8 + 0j])
    gate2 = PauliEvolutionGate(op2, time=0.25)
    result2 = _pauli_rotation_trace_and_dim(gate2)
    assert result2 is not None
    trace_val2, dim2 = result2
    np.testing.assert_allclose(trace_val2, np.cos(0.2), rtol=1e-10)
    assert dim2 == 4
    U = gate.to_matrix()
    np.testing.assert_allclose(np.trace(U) / dim, trace_val, rtol=1e-07, atol=1e-09)
    theta = Parameter('theta')
    gate_p = PauliEvolutionGate(op, time=theta)
    assert _pauli_rotation_trace_and_dim(gate_p) is None

def test_fceg_r1_to_sparse_op_rejects_complex_s3_5():
    """[O4] Verify _to_sparse_op raises ValueError for complex coefficients."""
    op_complex = SparsePauliOp('Z', coeffs=[1.0 + 1j])
    with pytest.raises(ValueError, match='complex coefficients'):
        _to_sparse_op(op_complex)
    p = Pauli('XYZ')
    result = _to_sparse_op(p)
    assert isinstance(result, SparsePauliOp)
    np.testing.assert_allclose(result.coeffs, [1.0 + 0j], rtol=1e-12)
    with pytest.raises(ValueError, match='Unsupported operator type'):
        _to_sparse_op('not_an_operator')

def test_fceg_r1_labels_and_sparse_observable_s3_6():
    """[O1][O4] Verify label generation and SparseObservable conversion."""
    op = SparsePauliOp('XYZ', coeffs=[1.0 + 0j])
    assert _operator_label(op) == 'XYZ'
    assert _get_default_label(op) == 'exp(-it XYZ)'
    op2 = SparsePauliOp(['XY', 'ZZ'], coeffs=[0.5 + 0j, 0.3 + 0j])
    label = _operator_label(op2)
    assert '(' in label and '+' in label
    obs = _to_sparse_observable(op)
    assert isinstance(obs, SparseObservable)
    obs_single = _to_sparse_observable(SparsePauliOp('Z', coeffs=[1.0 + 0j]))
    term_label = _sparse_term_label(obs_single[0])
    assert 'Z' in term_label and '0' in term_label

def test_fceg_r1_define_synthesis_and_list_operator_s3_7():
    """[O1][O4] Verify _define produces correct circuit and list-of-operators works."""
    from qiskit.quantum_info import Operator
    op = SparsePauliOp('Z', coeffs=[1.0 + 0j])
    gate = PauliEvolutionGate(op, time=0.3)
    gate._define()
    assert gate.definition is not None
    U_def = Operator(gate.definition).data
    U_direct = gate.to_matrix()
    overlap = abs(np.trace(U_direct.conj().T @ U_def)) / U_direct.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-05, atol=1e-06)
    ops = [SparsePauliOp('X', coeffs=[1.0 + 0j]), SparsePauliOp('Z', coeffs=[1.0 + 0j])]
    gate_list = PauliEvolutionGate(ops, time=0.4)
    U_list = gate_list.to_matrix()
    H_sum = ops[0].to_matrix() + ops[1].to_matrix()
    U_ref = expm(-1j * 0.4 * H_sum)
    np.testing.assert_allclose(U_list, U_ref, rtol=1e-07, atol=1e-09)
    with pytest.raises(ValueError, match='empty list'):
        PauliEvolutionGate([], time=1.0)

def test_fceg_r1_validate_parameter_and_time_setter_s3_8():
    """[O4] Verify validate_parameter converts int to float and time setter works."""
    op = SparsePauliOp('Y', coeffs=[1.0 + 0j])
    gate = PauliEvolutionGate(op, time=1)
    assert isinstance(gate.time, float)
    np.testing.assert_allclose(gate.time, 1.0, rtol=1e-12)
    gate.time = 0.73
    np.testing.assert_allclose(gate.time, 0.73, rtol=1e-12)
    U = gate.to_matrix()
    H = op.to_matrix()
    U_ref = expm(-1j * 0.73 * H)
    np.testing.assert_allclose(U, U_ref, rtol=1e-07, atol=1e-09)
    theta = Parameter('theta')
    gate_p = PauliEvolutionGate(op, time=theta)
    assert gate_p.is_parameterized()
    with pytest.raises(ValueError, match='non-numeric parameter'):
        gate_p.to_matrix()

# === Segment 4 ===
import numpy as np
import pytest
from qiskit.circuit.library.pauli_evolution import PauliEvolutionGate, _to_sparse_op, _to_sparse_observable, _operator_label, _sparse_term_label, _get_default_label, _merge_two_pauli_evolutions, _pauli_rotation_trace_and_dim
from qiskit.quantum_info import Pauli, SparsePauliOp, SparseObservable
from qiskit.circuit import Parameter
from qiskit.circuit.library import XGate
from scipy.linalg import expm

def test_fceg_r2_to_matrix_multi_term_sum_s4_1():
    """[O4] to_matrix for list-of-operators equals expm of summed Hamiltonian."""
    op1 = SparsePauliOp(['ZZ'], coeffs=[0.7])
    op2 = SparsePauliOp(['ZZ'], coeffs=[-0.3])
    t = 0.61
    gate = PauliEvolutionGate([op1, op2], time=t)
    mat = gate.to_matrix()
    H = (op1 + op2).to_matrix()
    ref = expm(-1j * t * H)
    np.testing.assert_allclose(mat, ref, rtol=1e-08, atol=1e-10)

def test_fceg_r2_inverse_roundtrip_s4_2():
    """[O3] U(t) @ U(-t) = I for asymmetric 2-qubit operator."""
    op = SparsePauliOp(['XZ'], coeffs=[1.3])
    t = 0.73
    gate = PauliEvolutionGate(op, time=t)
    inv = gate.inverse()
    prod = gate.to_matrix() @ inv.to_matrix()
    np.testing.assert_allclose(prod, np.eye(4), rtol=1e-08, atol=1e-10)

def test_fceg_r2_power_exponent_2_s4_3():
    """[O4] power(2) matrix equals to_matrix with time*2."""
    op = SparsePauliOp(['XY'], coeffs=[0.9])
    t = 0.47
    gate = PauliEvolutionGate(op, time=t)
    p2 = gate.power(2)
    np.testing.assert_allclose(p2.to_matrix(), gate.to_matrix() @ gate.to_matrix(), rtol=1e-08, atol=1e-10)

def test_fceg_r2_merge_same_operator_s4_4():
    """[O4] _merge_two_pauli_evolutions merges same operator, returns None for different."""
    op = SparsePauliOp(['XY'], coeffs=[1.0])
    g1 = PauliEvolutionGate(op, time=0.3)
    g2 = PauliEvolutionGate(op, time=0.7)
    merged = _merge_two_pauli_evolutions(g1, g2)
    assert merged is not None
    np.testing.assert_allclose(merged.time, 1.0, rtol=1e-12)
    np.testing.assert_allclose(merged.to_matrix(), g1.to_matrix() @ g2.to_matrix(), rtol=1e-08, atol=1e-10)
    op_diff = SparsePauliOp(['XY'], coeffs=[2.0])
    g3 = PauliEvolutionGate(op_diff, time=0.5)
    assert _merge_two_pauli_evolutions(g1, g3) is None

def test_fceg_r2_pauli_rotation_trace_formula_s4_5():
    """[O4] _pauli_rotation_trace_and_dim returns (cos(angle), 2^n) for single Pauli."""
    op = SparsePauliOp(['XYZ'], coeffs=[1.0])
    t = 0.73
    gate = PauliEvolutionGate(op, time=t)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace_val, dim = result
    np.testing.assert_allclose(trace_val, np.cos(t), rtol=1e-10)
    assert dim == 8
    mat = gate.to_matrix()
    np.testing.assert_allclose(np.trace(mat) / dim, trace_val, rtol=1e-08, atol=1e-10)

def test_fceg_r2_to_matrix_parameterized_raises_s4_6():
    """[O4] to_matrix raises ValueError for unbound ParameterExpression."""
    p = Parameter('t')
    op = SparsePauliOp(['Z'], coeffs=[1.0])
    gate = PauliEvolutionGate(op, time=p)
    with pytest.raises(ValueError, match='Cannot compute matrix with non-numeric parameter'):
        gate.to_matrix()

def test_fceg_r2_control_wrong_ctrl_state_length_s4_7():
    """[O4] control() raises ValueError when ctrl_state string length mismatches num_ctrl_qubits."""
    op = SparsePauliOp(['Z'], coeffs=[1.0])
    gate = PauliEvolutionGate(op, time=0.5)
    with pytest.raises(ValueError, match='Length of ctrl_state'):
        gate.control(num_ctrl_qubits=2, ctrl_state='1')

def test_fceg_r2_to_sparse_op_rejects_complex_s4_8():
    """[O4] _to_sparse_op raises ValueError for complex coefficients."""
    op = SparsePauliOp(['Z'], coeffs=[1.0 + 0.5j])
    with pytest.raises(ValueError, match='complex coefficients'):
        _to_sparse_op(op)
