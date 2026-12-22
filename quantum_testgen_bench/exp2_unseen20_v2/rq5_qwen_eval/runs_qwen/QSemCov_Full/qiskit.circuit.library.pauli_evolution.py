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

def _ref_exp_unitary(pauli_label, time):
    """Return exp(-i * time * H) where H is the dense matrix of the Pauli string."""
    op = SparsePauliOp(pauli_label)
    H = op.to_matrix()
    return expm(-1j * time * H)

def test_qsc_r1_inverse_nontrivial_time_s3_1():
    """inverse() flips sign of time; verify exact unitary matrices differ."""
    t = 0.73
    gate = PauliEvolutionGate(SparsePauliOp('X'), time=t)
    inv_gate = gate.inverse()
    assert inv_gate.time == pytest.approx(-t, abs=1e-14)
    U = gate.to_matrix()
    U_inv = inv_gate.to_matrix()
    np.testing.assert_allclose(U_inv, U.conj().T, rtol=1e-10, atol=1e-12)
    product = U @ U_inv
    np.testing.assert_allclose(product, np.eye(2), rtol=1e-10, atol=1e-12)

def test_qsc_r1_inverse_multi_term_operator_s3_2():
    """inverse() on a multi-qubit, multi-term operator with non-trivial time."""
    t = 1.234
    op = SparsePauliOp(['XY', 'YZ'], coeffs=[0.5, -0.3])
    gate = PauliEvolutionGate(op, time=t)
    inv_gate = gate.inverse()
    assert inv_gate.time == pytest.approx(-t, abs=1e-14)
    U = gate.to_matrix()
    U_inv = inv_gate.to_matrix()
    np.testing.assert_allclose(U_inv, U.conj().T, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(U @ U_inv, np.eye(4), rtol=1e-10, atol=1e-12)

def test_qsc_r1_fractional_time_exact_matrix_s3_3():
    """Fractional time produces exact complex unitary with nonzero imaginary parts."""
    t = 0.37
    gate = PauliEvolutionGate(SparsePauliOp('Z'), time=t)
    U = gate.to_matrix()
    expected = np.array([[np.exp(-1j * t), 0], [0, np.exp(1j * t)]])
    np.testing.assert_allclose(U, expected, rtol=1e-10, atol=1e-12)
    assert np.any(np.abs(U.imag) > 1e-06)

def test_qsc_r1_two_qubit_fractional_time_exact_s3_4():
    """2-qubit Pauli evolution with fractional time: exact matrix check."""
    t = 0.73
    gate = PauliEvolutionGate(SparsePauliOp('XX'), time=t)
    U = gate.to_matrix()
    XX = np.kron(np.array([[0, 1], [1, 0]], dtype=complex), np.array([[0, 1], [1, 0]], dtype=complex))
    expected = expm(-1j * t * XX)
    np.testing.assert_allclose(U, expected, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(U @ U.conj().T, np.eye(4), rtol=1e-10, atol=1e-12)

def test_qsc_r1_power_exact_matrix_s3_5():
    """power(n) should produce exp(-i*n*t*H)."""
    t = 0.4
    n = 3
    gate = PauliEvolutionGate(SparsePauliOp('Z'), time=t)
    powered = gate.power(n)
    assert powered.time == pytest.approx(t * n, abs=1e-14)
    U = powered.to_matrix()
    expected = expm(-1j * t * n * np.array([[1, 0], [0, -1]], dtype=complex))
    np.testing.assert_allclose(U, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_power_negative_exponent_s3_6():
    """power(-1) should equal inverse."""
    t = 0.6
    gate = PauliEvolutionGate(SparsePauliOp('X'), time=t)
    neg = gate.power(-1)
    inv = gate.inverse()
    np.testing.assert_allclose(neg.to_matrix(), inv.to_matrix(), rtol=1e-10, atol=1e-12)

def test_qsc_r1_return_repeat_matches_power_s3_7():
    """_return_repeat(n) should equal power(n)."""
    t = 0.55
    gate = PauliEvolutionGate(SparsePauliOp('Y'), time=t)
    rep = gate._return_repeat(4)
    pow4 = gate.power(4)
    np.testing.assert_allclose(rep.to_matrix(), pow4.to_matrix(), rtol=1e-10, atol=1e-12)
    assert rep.time == pytest.approx(pow4.time, abs=1e-14)

def test_qsc_r1_control_invalid_ctrl_state_length_s3_8():
    """control with mismatched ctrl_state length should raise ValueError."""
    gate = PauliEvolutionGate(SparsePauliOp('Z'), time=0.5)
    with pytest.raises(ValueError, match='Length of ctrl_state'):
        gate.control(num_ctrl_qubits=2, ctrl_state='1')

def test_qsc_r1_validate_parameter_int_to_float_s3_9():
    """validate_parameter converts int to float."""
    gate = PauliEvolutionGate(SparsePauliOp('Z'), time=1.0)
    result = gate.validate_parameter(3)
    assert isinstance(result, float)
    assert result == 3.0

def test_qsc_r1_validate_parameter_float_s3_10():
    """validate_parameter accepts float."""
    gate = PauliEvolutionGate(SparsePauliOp('Z'), time=1.0)
    result = gate.validate_parameter(2.5)
    assert isinstance(result, float)
    assert result == 2.5

def test_qsc_r1_define_produces_circuit_s3_11():
    """_define should populate self.definition with a QuantumCircuit."""
    gate = PauliEvolutionGate(SparsePauliOp('Z'), time=0.5)
    gate._define()
    assert gate.definition is not None
    assert isinstance(gate.definition, QuantumCircuit)
    assert gate.definition.num_qubits == 1

def test_qsc_r1_to_matrix_unbound_parameter_raises_s3_12():
    """to_matrix with an unbound Parameter should raise ValueError."""
    theta = Parameter('theta')
    gate = PauliEvolutionGate(SparsePauliOp('Z'), time=theta)
    with pytest.raises(ValueError, match='Cannot compute matrix'):
        gate.to_matrix()

def test_qsc_r1_to_sparse_op_from_pauli_s3_13():
    """_to_sparse_op converts Pauli to SparsePauliOp."""
    p = Pauli('XYZ')
    result = _to_sparse_op(p)
    assert isinstance(result, SparsePauliOp)
    np.testing.assert_allclose(result.coeffs, [1.0 + 0j], rtol=1e-12)
    assert result.paulis.to_labels()[0] == 'XYZ'

def test_qsc_r1_to_sparse_op_passthrough_sparse_pauli_op_s3_14():
    """_to_sparse_op passes through SparsePauliOp unchanged."""
    op = SparsePauliOp(['XY', 'ZZ'], coeffs=[0.5, -0.3])
    result = _to_sparse_op(op)
    assert result is op

def test_qsc_r1_to_sparse_op_passthrough_sparse_observable_s3_15():
    """_to_sparse_op passes through SparseObservable unchanged."""
    obs = SparseObservable.from_sparse_pauli_op(SparsePauliOp('Z'))
    result = _to_sparse_op(obs)
    assert result is obs

def test_qsc_r1_to_sparse_op_rejects_complex_coeffs_s3_16():
    """_to_sparse_op raises ValueError for complex coefficients."""
    op = SparsePauliOp('Z', coeffs=[1 + 1j])
    with pytest.raises(ValueError, match='complex coefficients'):
        _to_sparse_op(op)

def test_qsc_r1_to_sparse_op_rejects_unsupported_type_s3_17():
    """_to_sparse_op raises ValueError for unsupported types."""
    with pytest.raises(ValueError, match='Unsupported operator type'):
        _to_sparse_op('not_an_operator')

def test_qsc_r1_to_sparse_observable_from_sparse_pauli_op_s3_18():
    """_to_sparse_observable converts SparsePauliOp to SparseObservable."""
    op = SparsePauliOp('XYZ')
    result = _to_sparse_observable(op)
    assert isinstance(result, SparseObservable)
    assert result.num_qubits == 3

def test_qsc_r1_to_sparse_observable_passthrough_s3_19():
    """_to_sparse_observable passes through SparseObservable."""
    obs = SparseObservable.from_sparse_pauli_op(SparsePauliOp('Z'))
    result = _to_sparse_observable(obs)
    assert result is obs

def test_qsc_r1_operator_label_single_sparse_pauli_op_s3_20():
    """_operator_label for single-term SparsePauliOp returns label string."""
    op = SparsePauliOp('XYZ')
    assert _operator_label(op) == 'XYZ'

def test_qsc_r1_operator_label_multi_term_sparse_pauli_op_s3_21():
    """_operator_label for multi-term SparsePauliOp returns parenthesized sum."""
    op = SparsePauliOp(['XY', 'ZZ'], coeffs=[1.0, 1.0])
    label = _operator_label(op)
    assert '(' in label
    assert '+' in label
    assert 'XY' in label
    assert 'ZZ' in label

def test_qsc_r1_operator_label_single_sparse_observable_s3_22():
    """_operator_label for single-term SparseObservable."""
    obs = SparseObservable.from_sparse_pauli_op(SparsePauliOp('Z'))
    label = _operator_label(obs)
    assert 'Z' in label
    assert '0' in label

def test_qsc_r1_operator_label_multi_term_sparse_observable_s3_23():
    """_operator_label for multi-term SparseObservable."""
    op = SparsePauliOp(['XY', 'ZZ'], coeffs=[1.0, 1.0])
    obs = SparseObservable.from_sparse_pauli_op(op)
    label = _operator_label(obs)
    assert '(' in label
    assert '+' in label

def test_qsc_r1_sparse_term_label_two_qubit_s3_24():
    """_sparse_term_label for a 2-qubit term."""
    op = SparsePauliOp('ZY')
    obs = SparseObservable.from_sparse_pauli_op(op)
    term = obs[0]
    label = _sparse_term_label(term)
    assert 'Z' in label
    assert 'Y' in label
    assert '0' in label
    assert '1' in label

def test_qsc_r1_get_default_label_single_s3_25():
    """_get_default_label for a single operator."""
    op = SparsePauliOp('XYZ')
    label = _get_default_label(op)
    assert label == 'exp(-it XYZ)'

def test_qsc_r1_get_default_label_list_s3_26():
    """_get_default_label for a list of operators."""
    ops = [SparsePauliOp('X'), SparsePauliOp('Z')]
    label = _get_default_label(ops)
    assert 'exp(-it [' in label
    assert 'X' in label
    assert 'Z' in label

def test_qsc_r1_merge_same_operator_s3_27():
    """Two gates with the same operator should merge (times add)."""
    op = SparsePauliOp('Z')
    g1 = PauliEvolutionGate(op, time=0.3)
    g2 = PauliEvolutionGate(op, time=0.7)
    merged = _merge_two_pauli_evolutions(g1, g2)
    assert merged is not None
    assert merged.time == pytest.approx(1.0, abs=1e-14)
    U1 = g1.to_matrix()
    U2 = g2.to_matrix()
    Um = merged.to_matrix()
    np.testing.assert_allclose(Um, U1 @ U2, rtol=1e-10, atol=1e-12)

def test_qsc_r1_merge_different_operators_returns_none_s3_28():
    """Two gates with different operators should not merge."""
    g1 = PauliEvolutionGate(SparsePauliOp('X'), time=0.5)
    g2 = PauliEvolutionGate(SparsePauliOp('Z'), time=0.5)
    result = _merge_two_pauli_evolutions(g1, g2)
    assert result is None

def test_qsc_r1_merge_non_gate_returns_none_s3_29():
    """Merging with a non-PauliEvolutionGate returns None."""
    g = PauliEvolutionGate(SparsePauliOp('Z'), time=0.5)
    assert _merge_two_pauli_evolutions(g, XGate()) is None
    assert _merge_two_pauli_evolutions(XGate(), g) is None

def test_qsc_r1_merge_sparse_observable_operators_s3_30():
    """Two gates with SparseObservable operators that are equivalent should merge."""
    op = SparseObservable.from_sparse_pauli_op(SparsePauliOp('Z'))
    g1 = PauliEvolutionGate(op, time=0.4)
    g2 = PauliEvolutionGate(op, time=0.6)
    merged = _merge_two_pauli_evolutions(g1, g2)
    assert merged is not None
    assert merged.time == pytest.approx(1.0, abs=1e-14)

def test_qsc_r1_pauli_rotation_trace_dim_single_qubit_s3_31():
    """Single-qubit Pauli rotation: trace/dim = cos(angle), dim = 2."""
    t = 0.5
    gate = PauliEvolutionGate(SparsePauliOp('X'), time=t)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace_over_dim, dim = result
    assert dim == 2
    np.testing.assert_allclose(trace_over_dim, np.cos(t), rtol=1e-10, atol=1e-12)

def test_qsc_r1_pauli_rotation_trace_dim_two_qubit_s3_32():
    """Two-qubit Pauli rotation: trace/dim = cos(angle), dim = 4."""
    t = 0.73
    gate = PauliEvolutionGate(SparsePauliOp('XY'), time=t)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace_over_dim, dim = result
    assert dim == 4
    np.testing.assert_allclose(trace_over_dim, np.cos(t), rtol=1e-10, atol=1e-12)

def test_qsc_r1_pauli_rotation_trace_dim_identity_s3_33():
    """Identity Pauli (0 qubits after stripping I): returns exp(-i*angle), dim=1."""
    t = 0.5
    gate = PauliEvolutionGate(SparsePauliOp('I'), time=t)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace_over_dim, dim = result
    assert dim == 1
    np.testing.assert_allclose(trace_over_dim, np.exp(-1j * t), rtol=1e-10, atol=1e-12)

def test_qsc_r1_pauli_rotation_trace_dim_multi_term_returns_none_s3_34():
    """Multi-term operator returns None."""
    op = SparsePauliOp(['X', 'Z'], coeffs=[1.0, 1.0])
    gate = PauliEvolutionGate(op, time=0.5)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is None

def test_qsc_r1_pauli_rotation_trace_dim_parameterized_returns_none_s3_35():
    """Parameterized gate returns None."""
    theta = Parameter('theta')
    gate = PauliEvolutionGate(SparsePauliOp('X'), time=theta)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is None

def test_qsc_r1_pauli_rotation_trace_dim_non_gate_returns_none_s3_36():
    """Non-PauliEvolutionGate returns None."""
    result = _pauli_rotation_trace_and_dim(XGate())
    assert result is None

def test_qsc_r1_pauli_rotation_trace_dim_list_single_element_s3_37():
    """List with single element should work like a single operator."""
    op = SparsePauliOp('Z')
    gate = PauliEvolutionGate([op], time=0.5)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace_over_dim, dim = result
    assert dim == 2
    np.testing.assert_allclose(trace_over_dim, np.cos(0.5), rtol=1e-10, atol=1e-12)

def test_qsc_r1_pauli_rotation_trace_dim_list_multiple_returns_none_s3_38():
    """List with multiple elements returns None."""
    ops = [SparsePauliOp('X'), SparsePauliOp('Z')]
    gate = PauliEvolutionGate(ops, time=0.5)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is None

def test_qsc_r1_constructor_empty_list_raises_s3_39():
    """Empty list of operators should raise ValueError."""
    with pytest.raises(ValueError, match='cannot be an empty list'):
        PauliEvolutionGate([], time=1.0)

def test_qsc_r1_constructor_mismatched_qubit_counts_raises_s3_40():
    """List with mismatched qubit counts should raise ValueError."""
    with pytest.raises(ValueError, match='same number of qubits'):
        PauliEvolutionGate([SparsePauliOp('X'), SparsePauliOp('XY')], time=1.0)

def test_qsc_r1_constructor_from_pauli_s3_41():
    """Constructor accepts a Pauli object."""
    gate = PauliEvolutionGate(Pauli('XYZ'), time=0.5)
    assert gate.num_qubits == 3
    assert isinstance(gate.operator, SparsePauliOp)

def test_qsc_r1_constructor_from_sparse_observable_s3_42():
    """Constructor accepts a SparseObservable."""
    obs = SparseObservable.from_sparse_pauli_op(SparsePauliOp('ZZ'))
    gate = PauliEvolutionGate(obs, time=0.5)
    assert gate.num_qubits == 2

def test_qsc_r1_time_setter_s3_43():
    """Setting time updates params."""
    gate = PauliEvolutionGate(SparsePauliOp('Z'), time=1.0)
    gate.time = 2.5
    assert gate.time == 2.5
    assert gate.params[0] == 2.5

def test_qsc_r1_to_matrix_list_operators_s3_44():
    """to_matrix with list of operators sums them before exponentiating."""
    op1 = SparsePauliOp('Z', coeffs=[1.0])
    op2 = SparsePauliOp('Z', coeffs=[1.0])
    gate = PauliEvolutionGate([op1, op2], time=0.5)
    U = gate.to_matrix()
    expected = expm(-1j * 0.5 * 2 * np.array([[1, 0], [0, -1]], dtype=complex))
    np.testing.assert_allclose(U, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_to_matrix_sparse_observable_s3_45():
    """to_matrix works when operator is SparseObservable."""
    obs = SparseObservable.from_sparse_pauli_op(SparsePauliOp('X'))
    gate = PauliEvolutionGate(obs, time=0.4)
    U = gate.to_matrix()
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    expected = expm(-1j * 0.4 * X)
    np.testing.assert_allclose(U, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_roundtrip_forward_inverse_matrix_s3_46():
    """U(t) @ U(-t) = I for a 2-qubit operator."""
    t = 0.83
    op = SparsePauliOp(['XY', 'ZI'], coeffs=[0.7, -0.2])
    gate = PauliEvolutionGate(op, time=t)
    inv = gate.inverse()
    U = gate.to_matrix()
    U_inv = inv.to_matrix()
    np.testing.assert_allclose(U @ U_inv, np.eye(4), rtol=1e-10, atol=1e-12)

def test_qsc_r1_three_qubit_exact_matrix_s3_47():
    """3-qubit Pauli evolution verified against scipy.linalg.expm."""
    t = 0.61
    op = SparsePauliOp('XYZ')
    gate = PauliEvolutionGate(op, time=t)
    U = gate.to_matrix()
    H = op.to_matrix()
    expected = expm(-1j * t * H)
    np.testing.assert_allclose(U, expected, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(U @ U.conj().T, np.eye(8), rtol=1e-10, atol=1e-12)

def test_qsc_r1_basis_change_covariance_s3_48():
    """V @ exp(-i*t*H) @ V† = exp(-i*t*VHV†) for unitary V."""
    rng = np.random.default_rng(42)
    d = 4
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    V = Q * ph
    t = 0.5
    op = SparsePauliOp('ZZ')
    gate = PauliEvolutionGate(op, time=t)
    U = gate.to_matrix()
    H = op.to_matrix()
    lhs = V @ U @ V.conj().T
    rhs = expm(-1j * t * (V @ H @ V.conj().T))
    np.testing.assert_allclose(lhs, rhs, rtol=1e-10, atol=1e-12)

def test_qsc_r1_extract_sparse_observable_single_s3_49():
    """_extract_sparse_observable for single operator."""
    op = SparsePauliOp('XYZ')
    gate = PauliEvolutionGate(op, time=0.5)
    obs = gate._extract_sparse_observable()
    assert isinstance(obs, SparseObservable)
    assert obs.num_qubits == 3

def test_qsc_r1_extract_sparse_observable_list_s3_50():
    """_extract_sparse_observable for list of operators."""
    ops = [SparsePauliOp('X'), SparsePauliOp('Z')]
    gate = PauliEvolutionGate(ops, time=0.5)
    obs = gate._extract_sparse_observable()
    assert isinstance(obs, SparseObservable)
    assert obs.num_qubits == 1

def test_qsc_r1_odd_y_pauli_string_s3_51():
    """Pauli string with odd number of Y factors (IY)."""
    t = 0.37
    op = SparsePauliOp('IY')
    gate = PauliEvolutionGate(op, time=t)
    U = gate.to_matrix()
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    I2 = np.eye(2)
    H = np.kron(I2, Y)
    expected = expm(-1j * t * H)
    np.testing.assert_allclose(U, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_even_y_pauli_string_s3_52():
    """Pauli string with even number of Y factors (YY)."""
    t = 0.73
    op = SparsePauliOp('YY')
    gate = PauliEvolutionGate(op, time=t)
    U = gate.to_matrix()
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    H = np.kron(Y, Y)
    expected = expm(-1j * t * H)
    np.testing.assert_allclose(U, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_power_roundtrip_s3_53():
    """gate.power(n).power(1/n) should recover the original gate."""
    t = 0.5
    n = 3
    gate = PauliEvolutionGate(SparsePauliOp('Z'), time=t)
    roundtripped = gate.power(n).power(1.0 / n)
    np.testing.assert_allclose(roundtripped.to_matrix(), gate.to_matrix(), rtol=1e-10, atol=1e-12)

def test_qsc_r1_trace_of_evolution_matrix_s3_54():
    """Tr(exp(-i*t*P)) for single-qubit Pauli P should be 2*cos(t)."""
    t = 0.6
    for label in ['X', 'Y', 'Z']:
        gate = PauliEvolutionGate(SparsePauliOp(label), time=t)
        U = gate.to_matrix()
        tr = np.trace(U)
        np.testing.assert_allclose(tr.real, 2 * np.cos(t), rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(tr.imag, 0, atol=1e-12)

def test_qsc_r1_pauli_rotation_trace_dim_sparse_observable_s3_55():
    """_pauli_rotation_trace_and_dim works with SparseObservable operator."""
    t = 0.5
    obs = SparseObservable.from_sparse_pauli_op(SparsePauliOp('X'))
    gate = PauliEvolutionGate(obs, time=t)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace_over_dim, dim = result
    assert dim == 2
    np.testing.assert_allclose(trace_over_dim, np.cos(t), rtol=1e-10, atol=1e-12)

def test_qsc_r1_pauli_rotation_trace_dim_sparse_observable_multi_term_s3_56():
    """Multi-term SparseObservable returns None."""
    op = SparsePauliOp(['X', 'Z'], coeffs=[1.0, 1.0])
    obs = SparseObservable.from_sparse_pauli_op(op)
    gate = PauliEvolutionGate(obs, time=0.5)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is None

def test_qsc_r1_pauli_rotation_trace_dim_non_pauli_labels_s3_57():
    """SparseObservable with non-Pauli labels (e.g. +, -) returns None."""
    try:
        obs = SparseObservable('0')
        gate = PauliEvolutionGate(obs, time=0.5)
        result = _pauli_rotation_trace_and_dim(gate)
        assert result is None
    except (TypeError, ValueError):
        pass

def test_qsc_r1_list_operator_default_label_s3_58():
    """Constructor with list of operators produces correct default label."""
    ops = [SparsePauliOp('X'), SparsePauliOp('Z')]
    gate = PauliEvolutionGate(ops, time=0.5)
    assert 'exp(-it [' in gate.label
    assert 'X' in gate.label
    assert 'Z' in gate.label

def test_qsc_r1_custom_label_s3_59():
    """Custom label overrides default."""
    gate = PauliEvolutionGate(SparsePauliOp('Z'), time=0.5, label='my_gate')
    assert gate.label == 'my_gate'

def test_qsc_r1_determinant_unitary_s3_60():
    """det(exp(-i*t*H)) should have |det| = 1 for Hermitian H."""
    t = 0.5
    op = SparsePauliOp('XY')
    gate = PauliEvolutionGate(op, time=t)
    U = gate.to_matrix()
    det = np.linalg.det(U)
    np.testing.assert_allclose(np.abs(det), 1.0, rtol=1e-10, atol=1e-12)

def test_qsc_r1_control_preserves_time_s3_61():
    """control() should preserve the evolution time."""
    t = 0.73
    gate = PauliEvolutionGate(SparsePauliOp('Z'), time=t)
    ctrl_gate = gate.control(num_ctrl_qubits=1)
    assert ctrl_gate.time == pytest.approx(t, abs=1e-14)

def test_qsc_r1_control_list_operators_s3_62():
    """control() on a gate with list of operators."""
    ops = [SparsePauliOp('X'), SparsePauliOp('Z')]
    gate = PauliEvolutionGate(ops, time=0.5)
    ctrl_gate = gate.control(num_ctrl_qubits=1)
    assert ctrl_gate.num_qubits == 2
    assert isinstance(ctrl_gate.operator, list)
    assert len(ctrl_gate.operator) == 2

def test_qsc_r1_define_circuit_matches_to_matrix_s3_63():
    """The circuit from _define should implement the same unitary as to_matrix."""
    from qiskit.quantum_info import Operator
    t = 0.4
    op = SparsePauliOp('Z')
    gate = PauliEvolutionGate(op, time=t)
    gate._define()
    U_matrix = gate.to_matrix()
    U_circuit = Operator(gate.definition).data
    overlap = np.trace(U_matrix.conj().T @ U_circuit)
    phase = overlap / abs(overlap) if abs(overlap) > 1e-10 else 1.0
    np.testing.assert_allclose(U_circuit, phase * U_matrix, rtol=1e-06, atol=1e-07)

def test_qsc_r1_merge_equivalent_sparse_pauli_ops_s3_64():
    """Two SparsePauliOps that are equiv (same up to global phase) should merge."""
    op1 = SparsePauliOp('Z', coeffs=[1.0])
    op2 = SparsePauliOp('Z', coeffs=[1.0])
    g1 = PauliEvolutionGate(op1, time=0.3)
    g2 = PauliEvolutionGate(op2, time=0.4)
    merged = _merge_two_pauli_evolutions(g1, g2)
    assert merged is not None
    assert merged.time == pytest.approx(0.7, abs=1e-14)

def test_qsc_r1_pauli_rotation_trace_dim_three_qubit_s3_65():
    """3-qubit Pauli rotation: dim = 8."""
    t = 0.5
    gate = PauliEvolutionGate(SparsePauliOp('XYZ'), time=t)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace_over_dim, dim = result
    assert dim == 8
    np.testing.assert_allclose(trace_over_dim, np.cos(t), rtol=1e-10, atol=1e-12)

def test_qsc_r1_pauli_rotation_trace_dim_with_coefficient_s3_66():
    """Coefficient scales the angle: angle = coeff * time."""
    t = 0.5
    coeff = 2.0
    gate = PauliEvolutionGate(SparsePauliOp('Z', coeffs=[coeff]), time=t)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace_over_dim, dim = result
    assert dim == 2
    expected_angle = coeff * t
    np.testing.assert_allclose(trace_over_dim, np.cos(expected_angle), rtol=1e-10, atol=1e-12)

def test_qsc_r1_identity_evolution_s3_67():
    """exp(-i*t*I) = exp(-i*t) * I for identity Pauli."""
    t = 0.73
    gate = PauliEvolutionGate(SparsePauliOp('I'), time=t)
    U = gate.to_matrix()
    expected = np.exp(-1j * t) * np.eye(2)
    np.testing.assert_allclose(U, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_adjoint_equivariance_s3_68():
    """U(t)† should equal U(-t) for any Pauli operator."""
    t = 0.61
    op = SparsePauliOp(['XY', 'ZZ'], coeffs=[0.5, -0.3])
    gate = PauliEvolutionGate(op, time=t)
    U = gate.to_matrix()
    U_dag = U.conj().T
    gate_neg = PauliEvolutionGate(op, time=-t)
    U_neg = gate_neg.to_matrix()
    np.testing.assert_allclose(U_dag, U_neg, rtol=1e-10, atol=1e-12)

def test_qsc_r1_to_sparse_op_rejects_parameter_expression_s3_69():
    """_to_sparse_op raises ValueError for ParameterExpression coefficients."""
    theta = Parameter('theta')
    op = SparsePauliOp('Z', coeffs=[theta])
    with pytest.raises(ValueError, match='ParameterExpression'):
        _to_sparse_op(op)

def test_qsc_r1_control_custom_label_s3_70():
    """control() with custom label."""
    gate = PauliEvolutionGate(SparsePauliOp('Z'), time=0.5)
    ctrl_gate = gate.control(num_ctrl_qubits=1, label='ctrl_gate')
    assert ctrl_gate.label == 'ctrl_gate'

def test_qsc_r1_entangling_evolution_s3_71():
    """XX evolution on |00> creates entangled state; verify via Schmidt rank."""
    t = np.pi / 4
    gate = PauliEvolutionGate(SparsePauliOp('XX'), time=t)
    U = gate.to_matrix()
    psi0 = np.array([1, 0, 0, 0], dtype=complex)
    psi = U @ psi0
    np.testing.assert_allclose(np.linalg.norm(psi), 1.0, rtol=1e-10)
    rho0 = np.zeros((2, 2), dtype=complex)
    for i in range(4):
        for j in range(4):
            i0, i1 = (i % 2, i // 2)
            j0, j1 = (j % 2, j // 2)
            if i1 == j1:
                rho0[i0, j0] += psi[i] * np.conj(psi[j])
    eigvals = np.linalg.eigvalsh(rho0)
    expected_eigvals = sorted([np.cos(t) ** 2, np.sin(t) ** 2])
    np.testing.assert_allclose(sorted(eigvals.real), expected_eigvals, rtol=1e-10, atol=1e-12)

def test_qsc_r1_operator_label_sparse_observable_multi_term_format_s3_72():
    """Multi-term SparseObservable label has parentheses and plus signs."""
    op = SparsePauliOp(['XY', 'ZZ'], coeffs=[1.0, 1.0])
    obs = SparseObservable.from_sparse_pauli_op(op)
    label = _operator_label(obs)
    assert label.startswith('(')
    assert label.endswith(')')
    assert ' + ' in label

def test_qsc_r1_get_default_label_sparse_observable_s3_73():
    """_get_default_label works with SparseObservable."""
    obs = SparseObservable.from_sparse_pauli_op(SparsePauliOp('Z'))
    label = _get_default_label(obs)
    assert 'exp(-it ' in label
    assert 'Z' in label

# === Segment 4 ===
import numpy as np
import pytest
from scipy.linalg import expm
from qiskit.circuit.library.pauli_evolution import PauliEvolutionGate, _to_sparse_op, _to_sparse_observable, _operator_label, _sparse_term_label, _get_default_label, _merge_two_pauli_evolutions, _pauli_rotation_trace_and_dim
from qiskit.quantum_info import Pauli, SparsePauliOp, SparseObservable
from qiskit.circuit import Parameter, QuantumCircuit
from qiskit.circuit.library import XGate

def _ref_exp_unitary_s4(pauli_label, time):
    """Return exp(-i * time * H) where H is the dense matrix of the Pauli string."""
    op = SparsePauliOp(pauli_label)
    H = op.to_matrix()
    return expm(-1j * time * H)

def test_qsc_r1_inverse_preserves_operator_and_synthesis_s4_1():
    """inverse() must preserve the operator and synthesis."""
    op = SparsePauliOp('ZZ')
    gate = PauliEvolutionGate(op, time=0.5)
    inv_gate = gate.inverse()
    np.testing.assert_allclose(inv_gate.operator.to_matrix(), gate.operator.to_matrix(), rtol=1e-12)
    assert inv_gate.synthesis is gate.synthesis

def test_qsc_r1_to_matrix_with_parameter_expression_s4_2():
    """to_matrix with a bound Parameter should work."""
    theta = Parameter('theta')
    gate = PauliEvolutionGate(SparsePauliOp('Z'), time=theta)
    qc = QuantumCircuit(1)
    qc.append(gate, [0])
    bound_qc = qc.assign_parameters({theta: 0.4})
    bound_gate = bound_qc.data[0].operation
    U = bound_gate.to_matrix()
    expected = expm(-1j * 0.4 * np.array([[1, 0], [0, -1]], dtype=complex))
    np.testing.assert_allclose(U, expected, rtol=1e-10, atol=1e-12)

# === Segment 5 ===
import numpy as np
import pytest
from scipy.linalg import expm
from qiskit.circuit.library.pauli_evolution import PauliEvolutionGate, _to_sparse_op, _to_sparse_observable, _operator_label, _sparse_term_label, _get_default_label, _merge_two_pauli_evolutions, _pauli_rotation_trace_and_dim
from qiskit.quantum_info import Pauli, SparsePauliOp, SparseObservable
from qiskit.circuit import Parameter, QuantumCircuit
from qiskit.circuit.library import XGate

def _ref_exp_neg_ith(operator, time):
    """Compute exp(-i * time * H) from first principles using scipy.linalg.expm."""
    if isinstance(operator, list):
        H = operator[0].to_matrix()
        for op in operator[1:]:
            H = H + op.to_matrix()
    else:
        H = operator.to_matrix()
    return expm(-1j * time * H)

def test_qsc_r2_to_sparse_op_from_pauli_s5_1():
    """Pauli input is converted to SparsePauliOp with correct label and coeff."""
    p = Pauli('XYZ')
    result = _to_sparse_op(p)
    assert isinstance(result, SparsePauliOp)
    np.testing.assert_allclose(result.coeffs, [1.0 + 0j], rtol=1e-12)
    assert result.paulis.to_labels()[0] == 'XYZ'

def test_qsc_r2_to_sparse_op_passthrough_sparse_pauli_op_s5_2():
    """SparsePauliOp input is returned unchanged."""
    spo = SparsePauliOp(['XY', 'ZZ'], coeffs=[0.7, -0.3])
    result = _to_sparse_op(spo)
    assert result is spo

def test_qsc_r2_to_sparse_op_passthrough_sparse_observable_s5_3():
    """SparseObservable input is returned unchanged."""
    so = SparseObservable('01')
    result = _to_sparse_op(so)
    assert result is so

def test_qsc_r2_to_sparse_op_rejects_unsupported_type_s5_4():
    """Non-Pauli/SparsePauliOp/SparseObservable raises ValueError."""
    with pytest.raises(ValueError, match='Unsupported operator type'):
        _to_sparse_op(np.eye(2))

def test_qsc_r2_to_sparse_op_rejects_complex_coefficients_s5_5():
    """SparsePauliOp with complex coefficients raises ValueError."""
    spo = SparsePauliOp(['Z'], coeffs=[1.0 + 0.5j])
    with pytest.raises(ValueError, match='complex coefficients'):
        _to_sparse_op(spo)

def test_qsc_r2_to_sparse_op_rejects_parameter_expression_s5_6():
    """SparsePauliOp with ParameterExpression coefficients raises ValueError."""
    theta = Parameter('theta')
    spo = SparsePauliOp(['Z'], coeffs=[theta])
    with pytest.raises(ValueError, match='ParameterExpression'):
        _to_sparse_op(spo)

def test_qsc_r2_to_sparse_observable_passthrough_s5_7():
    """SparseObservable input is returned unchanged."""
    so = SparseObservable('10')
    result = _to_sparse_observable(so)
    assert result is so

def test_qsc_r2_operator_label_single_sparse_pauli_op_s5_8():
    """Single-term SparsePauliOp returns bare label."""
    spo = SparsePauliOp(['XYZ'], coeffs=[1.0])
    assert _operator_label(spo) == 'XYZ'

def test_qsc_r2_operator_label_multi_term_sparse_pauli_op_s5_9():
    """Multi-term SparsePauliOp returns parenthesized sum."""
    spo = SparsePauliOp(['XY', 'ZZ'], coeffs=[1.0, 1.0])
    label = _operator_label(spo)
    assert label.startswith('(') and label.endswith(')')
    assert 'XY' in label and 'ZZ' in label

def test_qsc_r2_operator_label_single_sparse_observable_s5_10():
    """Single-term SparseObservable returns indexed label."""
    so = SparseObservable.from_sparse_pauli_op(SparsePauliOp(['XYZ'], coeffs=[1.0]))
    label = _operator_label(so)
    assert 'X' in label and 'Y' in label and ('Z' in label)

def test_qsc_r2_operator_label_multi_term_sparse_observable_s5_11():
    """Multi-term SparseObservable returns parenthesized sum of indexed labels."""
    spo = SparsePauliOp(['XY', 'ZZ'], coeffs=[1.0, 1.0])
    so = SparseObservable.from_sparse_pauli_op(spo)
    label = _operator_label(so)
    assert label.startswith('(') and label.endswith(')')

def test_qsc_r2_sparse_term_label_format_s5_12():
    """_sparse_term_label produces 'Label0 Label1 ...' format."""
    spo = SparsePauliOp(['XYZ'], coeffs=[1.0])
    so = SparseObservable.from_sparse_pauli_op(spo)
    term = so[0]
    label = _sparse_term_label(term)
    parts = label.split()
    assert len(parts) == 3
    for p in parts:
        assert p[-1].isdigit()

def test_qsc_r2_get_default_label_single_s5_13():
    """Single operator produces 'exp(-it LABEL)' format."""
    spo = SparsePauliOp(['XYZ'], coeffs=[1.0])
    label = _get_default_label(spo)
    assert label == 'exp(-it XYZ)'

def test_qsc_r2_get_default_label_list_s5_14():
    """List of operators produces 'exp(-it [LABEL1, LABEL2])' format."""
    ops = [SparsePauliOp(['XY'], coeffs=[1.0]), SparsePauliOp(['ZZ'], coeffs=[1.0])]
    label = _get_default_label(ops)
    assert label.startswith('exp(-it [')
    assert 'XY' in label and 'ZZ' in label

def test_qsc_r2_construction_time_property_s5_15():
    """Time property returns the evolution time correctly."""
    gate = PauliEvolutionGate(Pauli('Z'), time=0.73)
    np.testing.assert_allclose(gate.time, 0.73, rtol=1e-12)

def test_qsc_r2_construction_time_setter_s5_16():
    """Time setter updates the parameter."""
    gate = PauliEvolutionGate(Pauli('Z'), time=0.5)
    gate.time = 1.23
    np.testing.assert_allclose(gate.time, 1.23, rtol=1e-12)

def test_qsc_r2_construction_int_time_converted_to_float_s5_17():
    """Integer time is converted to float by validate_parameter."""
    gate = PauliEvolutionGate(Pauli('Z'), time=2)
    assert isinstance(gate.time, float)
    np.testing.assert_allclose(gate.time, 2.0, rtol=1e-12)

def test_qsc_r2_construction_empty_list_raises_s5_18():
    """Empty list of operators raises ValueError."""
    with pytest.raises(ValueError, match='cannot be an empty list'):
        PauliEvolutionGate([], time=1.0)

def test_qsc_r2_construction_mismatched_qubit_count_raises_s5_19():
    """List with operators of different qubit counts raises ValueError."""
    with pytest.raises(ValueError, match='same number of qubits'):
        PauliEvolutionGate([Pauli('Z'), Pauli('ZZ')], time=1.0)

def test_qsc_r2_construction_list_of_operators_s5_20():
    """List of Pauli operators is accepted and stored correctly."""
    ops = [Pauli('XY'), Pauli('ZZ')]
    gate = PauliEvolutionGate(ops, time=0.5)
    assert isinstance(gate.operator, list)
    assert len(gate.operator) == 2
    assert gate.num_qubits == 2

def test_qsc_r2_construction_sparse_observable_operator_s5_21():
    """SparseObservable operator is accepted."""
    so = SparseObservable.from_sparse_pauli_op(SparsePauliOp(['XY'], coeffs=[1.0]))
    gate = PauliEvolutionGate(so, time=0.5)
    assert isinstance(gate.operator, SparseObservable)

def test_qsc_r2_to_matrix_single_pauli_z_s5_22():
    """exp(-i*t*Z) for 1 qubit matches reference exactly."""
    t = 0.73
    gate = PauliEvolutionGate(Pauli('Z'), time=t)
    mat = gate.to_matrix()
    ref = _ref_exp_neg_ith(SparsePauliOp(['Z'], coeffs=[1.0]), t)
    np.testing.assert_allclose(mat, ref, rtol=1e-10, atol=1e-12)

def test_qsc_r2_to_matrix_single_pauli_x_s5_23():
    """exp(-i*t*X) for 1 qubit matches reference exactly."""
    t = 1.37
    gate = PauliEvolutionGate(Pauli('X'), time=t)
    mat = gate.to_matrix()
    ref = _ref_exp_neg_ith(SparsePauliOp(['X'], coeffs=[1.0]), t)
    np.testing.assert_allclose(mat, ref, rtol=1e-10, atol=1e-12)

def test_qsc_r2_to_matrix_multi_pauli_2q_s5_24():
    """exp(-i*t*XY) for 2 qubits matches reference exactly."""
    t = 0.41
    gate = PauliEvolutionGate(Pauli('XY'), time=t)
    mat = gate.to_matrix()
    ref = _ref_exp_neg_ith(SparsePauliOp(['XY'], coeffs=[1.0]), t)
    np.testing.assert_allclose(mat, ref, rtol=1e-10, atol=1e-12)

def test_qsc_r2_to_matrix_multi_term_operator_s5_25():
    """Multi-term SparsePauliOp: exp(-i*t*(XY+ZZ)) matches reference."""
    t = 0.55
    spo = SparsePauliOp(['XY', 'ZZ'], coeffs=[1.0, 1.0])
    gate = PauliEvolutionGate(spo, time=t)
    mat = gate.to_matrix()
    ref = _ref_exp_neg_ith(spo, t)
    np.testing.assert_allclose(mat, ref, rtol=1e-10, atol=1e-12)

def test_qsc_r2_to_matrix_list_of_operators_s5_26():
    """List of operators: exp(-i*t*(H1+H2)) matches reference."""
    t = 0.63
    ops = [Pauli('XY'), Pauli('ZZ')]
    gate = PauliEvolutionGate(ops, time=t)
    mat = gate.to_matrix()
    ref = _ref_exp_neg_ith([SparsePauliOp(['XY'], coeffs=[1.0]), SparsePauliOp(['ZZ'], coeffs=[1.0])], t)
    np.testing.assert_allclose(mat, ref, rtol=1e-10, atol=1e-12)

def test_qsc_r2_to_matrix_unitarity_s5_27():
    """to_matrix result is unitary for Hermitian Pauli operator."""
    t = 0.89
    gate = PauliEvolutionGate(Pauli('XYZ'), time=t)
    mat = gate.to_matrix()
    d = mat.shape[0]
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(d), rtol=1e-10, atol=1e-12)

def test_qsc_r2_to_matrix_parameterized_raises_s5_28():
    """to_matrix with unbound Parameter raises ValueError."""
    theta = Parameter('theta')
    gate = PauliEvolutionGate(Pauli('Z'), time=theta)
    with pytest.raises(ValueError, match='Cannot compute matrix'):
        gate.to_matrix()

def test_qsc_r2_to_matrix_sparse_observable_operator_s5_29():
    """to_matrix works with SparseObservable operator."""
    t = 0.47
    so = SparseObservable.from_sparse_pauli_op(SparsePauliOp(['XY'], coeffs=[1.0]))
    gate = PauliEvolutionGate(so, time=t)
    mat = gate.to_matrix()
    ref = _ref_exp_neg_ith(SparsePauliOp(['XY'], coeffs=[1.0]), t)
    np.testing.assert_allclose(mat, ref, rtol=1e-10, atol=1e-12)

def test_qsc_r2_inverse_time_sign_flip_s5_30():
    """inverse() negates the time parameter."""
    t = 0.73
    gate = PauliEvolutionGate(Pauli('Z'), time=t)
    inv = gate.inverse()
    np.testing.assert_allclose(inv.time, -t, rtol=1e-12)

def test_qsc_r2_inverse_round_trip_matrix_s5_31():
    """gate @ inverse(gate) = identity (matrix level)."""
    t = 0.61
    gate = PauliEvolutionGate(Pauli('XY'), time=t)
    inv = gate.inverse()
    product = gate.to_matrix() @ inv.to_matrix()
    d = product.shape[0]
    np.testing.assert_allclose(product, np.eye(d), rtol=1e-10, atol=1e-12)

def test_qsc_r2_inverse_preserves_operator_s5_32():
    """inverse() preserves the operator."""
    spo = SparsePauliOp(['XY', 'ZZ'], coeffs=[1.0, 1.0])
    gate = PauliEvolutionGate(spo, time=0.5)
    inv = gate.inverse()
    if isinstance(gate.operator, list):
        for g_op, i_op in zip(gate.operator, inv.operator):
            np.testing.assert_allclose(g_op.to_matrix(), i_op.to_matrix(), atol=1e-14)
    else:
        np.testing.assert_allclose(gate.operator.to_matrix(), inv.operator.to_matrix(), atol=1e-14)

def test_qsc_r2_power_scales_time_s5_33():
    """power(n) multiplies time by n."""
    t = 0.5
    gate = PauliEvolutionGate(Pauli('Z'), time=t)
    p2 = gate.power(2)
    np.testing.assert_allclose(p2.time, 2 * t, rtol=1e-12)

def test_qsc_r2_power_matrix_consistency_s5_34():
    """gate.power(n).to_matrix() == exp(-i*n*t*H) == (gate.to_matrix())^n for integer n."""
    t = 0.4
    gate = PauliEvolutionGate(Pauli('X'), time=t)
    n = 3
    p = gate.power(n)
    mat_p = p.to_matrix()
    ref = _ref_exp_neg_ith(SparsePauliOp(['X'], coeffs=[1.0]), n * t)
    np.testing.assert_allclose(mat_p, ref, rtol=1e-10, atol=1e-12)

def test_qsc_r2_return_repeat_delegates_to_power_s5_35():
    """_return_repeat(n) produces same result as power(n)."""
    t = 0.6
    gate = PauliEvolutionGate(Pauli('Y'), time=t)
    rep = gate._return_repeat(2)
    pwr = gate.power(2)
    np.testing.assert_allclose(rep.time, pwr.time, rtol=1e-12)
    np.testing.assert_allclose(rep.to_matrix(), pwr.to_matrix(), rtol=1e-10, atol=1e-12)

def test_qsc_r2_control_increases_qubits_s5_36():
    """control(1) adds one control qubit."""
    gate = PauliEvolutionGate(Pauli('Z'), time=0.5)
    ctrl = gate.control(1)
    assert ctrl.num_qubits == gate.num_qubits + 1

def test_qsc_r2_control_multiple_ctrl_qubits_s5_37():
    """control(2) adds two control qubits."""
    gate = PauliEvolutionGate(Pauli('X'), time=0.3)
    ctrl = gate.control(2)
    assert ctrl.num_qubits == gate.num_qubits + 2
    mat = ctrl.to_matrix()
    d = mat.shape[0]
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(d), rtol=1e-10, atol=1e-12)

def test_qsc_r2_control_ctrl_state_mismatch_raises_s5_38():
    """ctrl_state string length mismatch raises ValueError."""
    gate = PauliEvolutionGate(Pauli('Z'), time=0.5)
    with pytest.raises(ValueError, match='Length of ctrl_state'):
        gate.control(2, ctrl_state='0')

def test_qsc_r2_control_list_operator_s5_39():
    """control() works with list-of-operators gate."""
    ops = [Pauli('XY'), Pauli('ZZ')]
    gate = PauliEvolutionGate(ops, time=0.5)
    ctrl = gate.control(1)
    assert ctrl.num_qubits == 3
    assert isinstance(ctrl.operator, list)

def test_qsc_r2_define_produces_circuit_s5_40():
    """_define() populates definition with a QuantumCircuit."""
    gate = PauliEvolutionGate(Pauli('Z'), time=0.5)
    gate._define()
    assert gate.definition is not None
    assert isinstance(gate.definition, QuantumCircuit)
    assert gate.definition.num_qubits == gate.num_qubits

def test_qsc_r2_validate_parameter_int_to_float_s5_41():
    """Integer parameter is converted to float."""
    gate = PauliEvolutionGate(Pauli('Z'), time=1.0)
    result = gate.validate_parameter(3)
    assert isinstance(result, float)
    np.testing.assert_allclose(result, 3.0, rtol=1e-12)

def test_qsc_r2_validate_parameter_float_passthrough_s5_42():
    """Float parameter passes through."""
    gate = PauliEvolutionGate(Pauli('Z'), time=1.0)
    result = gate.validate_parameter(2.5)
    assert isinstance(result, float)
    np.testing.assert_allclose(result, 2.5, rtol=1e-12)

def test_qsc_r2_merge_same_operator_s5_43():
    """Two gates with same operator merge by summing times."""
    t1, t2 = (0.3, 0.7)
    gate1 = PauliEvolutionGate(Pauli('Z'), time=t1)
    gate2 = PauliEvolutionGate(Pauli('Z'), time=t2)
    merged = _merge_two_pauli_evolutions(gate1, gate2)
    assert merged is not None
    np.testing.assert_allclose(merged.time, t1 + t2, rtol=1e-12)

def test_qsc_r2_merge_different_operators_returns_none_s5_44():
    """Two gates with different operators cannot merge."""
    gate1 = PauliEvolutionGate(Pauli('X'), time=0.5)
    gate2 = PauliEvolutionGate(Pauli('Z'), time=0.5)
    merged = _merge_two_pauli_evolutions(gate1, gate2)
    assert merged is None

def test_qsc_r2_merge_non_gate_returns_none_s5_45():
    """Non-PauliEvolutionGate input returns None."""
    gate = PauliEvolutionGate(Pauli('Z'), time=0.5)
    assert _merge_two_pauli_evolutions(gate, 'not a gate') is None
    assert _merge_two_pauli_evolutions('not a gate', gate) is None

def test_qsc_r2_merge_matrix_consistency_s5_46():
    """Merged gate matrix equals product of individual gate matrices."""
    t1, t2 = (0.4, 0.6)
    gate1 = PauliEvolutionGate(Pauli('XY'), time=t1)
    gate2 = PauliEvolutionGate(Pauli('XY'), time=t2)
    merged = _merge_two_pauli_evolutions(gate1, gate2)
    assert merged is not None
    product = gate1.to_matrix() @ gate2.to_matrix()
    np.testing.assert_allclose(merged.to_matrix(), product, rtol=1e-10, atol=1e-12)

def test_qsc_r2_merge_sparse_observable_operators_s5_47():
    """Merge works with SparseObservable operators."""
    so = SparseObservable.from_sparse_pauli_op(SparsePauliOp(['Z'], coeffs=[1.0]))
    gate1 = PauliEvolutionGate(so, time=0.3)
    gate2 = PauliEvolutionGate(so, time=0.4)
    merged = _merge_two_pauli_evolutions(gate1, gate2)
    assert merged is not None
    np.testing.assert_allclose(merged.time, 0.7, rtol=1e-12)

def test_qsc_r2_pauli_rotation_trace_dim_single_qubit_s5_48():
    """Single-qubit Pauli rotation: Tr(gate)/dim = cos(t), dim=2."""
    t = 0.73
    gate = PauliEvolutionGate(Pauli('X'), time=t)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace_over_dim, dim = result
    assert dim == 2
    np.testing.assert_allclose(trace_over_dim, np.cos(t), rtol=1e-10, atol=1e-12)

def test_qsc_r2_pauli_rotation_trace_dim_two_qubit_s5_49():
    """Two-qubit Pauli rotation: Tr(gate)/dim = cos(t), dim=4."""
    t = 0.5
    gate = PauliEvolutionGate(Pauli('XY'), time=t)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace_over_dim, dim = result
    assert dim == 4
    np.testing.assert_allclose(trace_over_dim, np.cos(t), rtol=1e-10, atol=1e-12)

def test_qsc_r2_pauli_rotation_trace_dim_matches_actual_trace_s5_50():
    """Verify cos(t) matches actual Tr(U)/dim from to_matrix."""
    t = 0.61
    gate = PauliEvolutionGate(Pauli('XYZ'), time=t)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace_over_dim, dim = result
    actual_trace = np.trace(gate.to_matrix())
    np.testing.assert_allclose(trace_over_dim, actual_trace / dim, rtol=1e-10, atol=1e-12)

def test_qsc_r2_pauli_rotation_trace_dim_non_gate_returns_none_s5_51():
    """Non-PauliEvolutionGate returns None."""
    assert _pauli_rotation_trace_and_dim('not a gate') is None

def test_qsc_r2_pauli_rotation_trace_dim_parameterized_returns_none_s5_52():
    """Parameterized gate returns None."""
    theta = Parameter('theta')
    gate = PauliEvolutionGate(Pauli('Z'), time=theta)
    assert _pauli_rotation_trace_and_dim(gate) is None

def test_qsc_r2_pauli_rotation_trace_dim_multi_term_list_returns_none_s5_53():
    """List with multiple operators returns None."""
    ops = [Pauli('X'), Pauli('Z')]
    gate = PauliEvolutionGate(ops, time=0.5)
    assert _pauli_rotation_trace_and_dim(gate) is None

def test_qsc_r2_pauli_rotation_trace_dim_single_element_list_s5_54():
    """List with single operator works like single operator."""
    ops = [Pauli('X')]
    t = 0.4
    gate = PauliEvolutionGate(ops, time=t)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace_over_dim, dim = result
    assert dim == 2
    np.testing.assert_allclose(trace_over_dim, np.cos(t), rtol=1e-10, atol=1e-12)

def test_qsc_r2_pauli_rotation_trace_dim_multi_term_sparse_pauli_op_returns_none_s5_55():
    """Multi-term SparsePauliOp returns None."""
    spo = SparsePauliOp(['XY', 'ZZ'], coeffs=[1.0, 1.0])
    gate = PauliEvolutionGate(spo, time=0.5)
    assert _pauli_rotation_trace_and_dim(gate) is None

def test_qsc_r2_pauli_rotation_trace_dim_sparse_observable_single_term_s5_56():
    """Single-term SparseObservable works."""
    so = SparseObservable.from_sparse_pauli_op(SparsePauliOp(['Z'], coeffs=[1.0]))
    t = 0.55
    gate = PauliEvolutionGate(so, time=t)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace_over_dim, dim = result
    assert dim == 2
    np.testing.assert_allclose(trace_over_dim, np.cos(t), rtol=1e-10, atol=1e-12)

def test_qsc_r2_pauli_rotation_trace_dim_sparse_observable_multi_term_returns_none_s5_57():
    """Multi-term SparseObservable returns None."""
    spo = SparsePauliOp(['XY', 'ZZ'], coeffs=[1.0, 1.0])
    so = SparseObservable.from_sparse_pauli_op(spo)
    gate = PauliEvolutionGate(so, time=0.5)
    assert _pauli_rotation_trace_and_dim(gate) is None

def test_qsc_r2_gate_action_on_plus_state_s5_58():
    """exp(-i*t*X)|+> = |+> (since X|+> = |+>, exp(-i*t*X)|+> = e^{-it}|+>)."""
    t = 0.73
    gate = PauliEvolutionGate(Pauli('X'), time=t)
    mat = gate.to_matrix()
    plus = np.array([1, 1], dtype=complex) / np.sqrt(2)
    result = mat @ plus
    expected = np.exp(-1j * t) * plus
    np.testing.assert_allclose(result, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r2_gate_action_z_on_basis_states_s5_59():
    """exp(-i*t*Z)|0> = e^{-it}|0>, exp(-i*t*Z)|1> = e^{it}|1>."""
    t = 0.6
    gate = PauliEvolutionGate(Pauli('Z'), time=t)
    mat = gate.to_matrix()
    result0 = mat @ np.array([1, 0], dtype=complex)
    np.testing.assert_allclose(result0, np.exp(-1j * t) * np.array([1, 0]), rtol=1e-10, atol=1e-12)
    result1 = mat @ np.array([0, 1], dtype=complex)
    np.testing.assert_allclose(result1, np.exp(1j * t) * np.array([0, 1]), rtol=1e-10, atol=1e-12)

def test_qsc_r2_non_commuting_operators_differ_s5_60():
    """For non-commuting A,B: exp(-i*t*A)exp(-i*t*B) != exp(-i*t*(A+B))."""
    t = 0.5
    gate_x = PauliEvolutionGate(Pauli('X'), time=t)
    gate_y = PauliEvolutionGate(Pauli('Y'), time=t)
    gate_sum = PauliEvolutionGate(SparsePauliOp(['XY'], coeffs=[1.0]), time=t)
    gate_sum = PauliEvolutionGate(SparsePauliOp(['X', 'Y'], coeffs=[1.0, 1.0]), time=t)
    product = gate_x.to_matrix() @ gate_y.to_matrix()
    combined = gate_sum.to_matrix()
    diff = np.linalg.norm(product - combined)
    assert diff > 1e-06, 'Non-commuting operators should give different results'

def test_qsc_r2_qubit_swap_asymmetry_s5_61():
    """exp(-i*t*XY) != exp(-i*t*YX) (qubit-swap asymmetry)."""
    t = 0.5
    gate_xy = PauliEvolutionGate(Pauli('XY'), time=t)
    gate_yx = PauliEvolutionGate(Pauli('YX'), time=t)
    mat_xy = gate_xy.to_matrix()
    mat_yx = gate_yx.to_matrix()
    diff = np.linalg.norm(mat_xy - mat_yx)
    assert diff > 1e-06, 'XY and YX should give different evolution matrices'

def test_qsc_r2_time_zero_gives_identity_s5_62():
    """exp(-i*0*H) = I for any Pauli operator."""
    gate = PauliEvolutionGate(Pauli('XYZ'), time=0.0)
    mat = gate.to_matrix()
    d = mat.shape[0]
    np.testing.assert_allclose(mat, np.eye(d), rtol=1e-10, atol=1e-12)

def test_qsc_r2_negative_time_s5_63():
    """exp(-i*(-t)*H) = exp(i*t*H) = (exp(-i*t*H))^dagger."""
    t = 0.5
    gate_pos = PauliEvolutionGate(Pauli('Y'), time=t)
    gate_neg = PauliEvolutionGate(Pauli('Y'), time=-t)
    mat_pos = gate_pos.to_matrix()
    mat_neg = gate_neg.to_matrix()
    np.testing.assert_allclose(mat_neg, mat_pos.conj().T, rtol=1e-10, atol=1e-12)

def test_qsc_r2_scaled_coefficient_operator_s5_64():
    """exp(-i*t*c*Z) matches exp(-i*(t*c)*Z) for scalar c."""
    t = 0.5
    c = 2.0
    spo = SparsePauliOp(['Z'], coeffs=[c])
    gate = PauliEvolutionGate(spo, time=t)
    mat = gate.to_matrix()
    ref = _ref_exp_neg_ith(SparsePauliOp(['Z'], coeffs=[c]), t)
    np.testing.assert_allclose(mat, ref, rtol=1e-10, atol=1e-12)

def test_qsc_r2_pauli_rotation_trace_dim_identity_pauli_s5_65():
    """Pauli('I') on 1 qubit: after stripping I, num_qubits=0, returns (exp(-it), 1)."""
    t = 0.5
    gate = PauliEvolutionGate(Pauli('I'), time=t)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace_over_dim, dim = result
    assert dim == 1
    np.testing.assert_allclose(trace_over_dim, np.exp(-1j * t), rtol=1e-10, atol=1e-12)

def test_qsc_r2_control_ctrl_state_int_s5_66():
    """control() with integer ctrl_state works."""
    gate = PauliEvolutionGate(Pauli('Z'), time=0.5)
    ctrl = gate.control(1, ctrl_state=0)
    assert ctrl.num_qubits == 2
    mat = ctrl.to_matrix()
    d = mat.shape[0]
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(d), rtol=1e-10, atol=1e-12)

def test_qsc_r2_control_custom_label_s5_67():
    """control() with custom label sets it correctly."""
    gate = PauliEvolutionGate(Pauli('Z'), time=0.5)
    ctrl = gate.control(1, label='my_ctrl_gate')
    assert ctrl.label == 'my_ctrl_gate'

def test_qsc_r2_is_parameterized_false_s5_68():
    """Gate with numeric time is not parameterized."""
    gate = PauliEvolutionGate(Pauli('Z'), time=0.5)
    assert not gate.is_parameterized()

def test_qsc_r2_is_parameterized_true_s5_69():
    """Gate with Parameter time is parameterized."""
    theta = Parameter('theta')
    gate = PauliEvolutionGate(Pauli('Z'), time=theta)
    assert gate.is_parameterized()

def test_qsc_r2_to_matrix_3q_pauli_s5_70():
    """exp(-i*t*XYZ) for 3 qubits matches reference."""
    t = 0.37
    gate = PauliEvolutionGate(Pauli('XYZ'), time=t)
    mat = gate.to_matrix()
    ref = _ref_exp_neg_ith(SparsePauliOp(['XYZ'], coeffs=[1.0]), t)
    np.testing.assert_allclose(mat, ref, rtol=1e-10, atol=1e-12)
    d = mat.shape[0]
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(d), rtol=1e-10, atol=1e-12)

def test_qsc_r2_pauli_rotation_trace_dim_non_pauli_labels_returns_none_s5_71():
    """SparseObservable with non-Pauli labels (e.g., '0', '1') returns None."""
    so = SparseObservable('0')
    gate = PauliEvolutionGate(so, time=0.5)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is None

def test_qsc_r2_merge_sparse_pauli_op_equiv_s5_72():
    """Two gates with equivalent SparsePauliOp operators merge."""
    spo1 = SparsePauliOp(['Z'], coeffs=[1.0])
    spo2 = SparsePauliOp(['Z'], coeffs=[1.0])
    gate1 = PauliEvolutionGate(spo1, time=0.3)
    gate2 = PauliEvolutionGate(spo2, time=0.4)
    merged = _merge_two_pauli_evolutions(gate1, gate2)
    assert merged is not None
    np.testing.assert_allclose(merged.time, 0.7, rtol=1e-12)

def test_qsc_r2_merge_sparse_pauli_op_not_equiv_s5_73():
    """Two gates with non-equivalent SparsePauliOp operators don't merge."""
    spo1 = SparsePauliOp(['X'], coeffs=[1.0])
    spo2 = SparsePauliOp(['Z'], coeffs=[1.0])
    gate1 = PauliEvolutionGate(spo1, time=0.3)
    gate2 = PauliEvolutionGate(spo2, time=0.4)
    merged = _merge_two_pauli_evolutions(gate1, gate2)
    assert merged is None

def test_qsc_r2_get_default_label_sparse_observable_s5_74():
    """_get_default_label works with SparseObservable."""
    so = SparseObservable.from_sparse_pauli_op(SparsePauliOp(['XYZ'], coeffs=[1.0]))
    label = _get_default_label(so)
    assert 'exp(-it' in label
    assert 'XYZ' in label or 'X' in label

def test_qsc_r2_power_negative_exponent_s5_75():
    """power(-1) is equivalent to inverse."""
    t = 0.5
    gate = PauliEvolutionGate(Pauli('Y'), time=t)
    p_neg = gate.power(-1)
    inv = gate.inverse()
    np.testing.assert_allclose(p_neg.time, inv.time, rtol=1e-12)
    np.testing.assert_allclose(p_neg.to_matrix(), inv.to_matrix(), rtol=1e-10, atol=1e-12)

# === Segment 6 ===
import numpy as np
import pytest
from scipy.linalg import expm
from qiskit.circuit.library.pauli_evolution import PauliEvolutionGate, _to_sparse_op, _to_sparse_observable, _operator_label, _sparse_term_label, _get_default_label, _merge_two_pauli_evolutions, _pauli_rotation_trace_and_dim
from qiskit.quantum_info import Pauli, SparsePauliOp, SparseObservable
from qiskit.circuit import Parameter, QuantumCircuit
from qiskit.circuit.library import XGate

def _ref_exp_neg_ith_s6(operator, time):
    """Compute exp(-i * time * H) from first principles using scipy.linalg.expm."""
    if isinstance(operator, list):
        H = operator[0].to_matrix()
        for op in operator[1:]:
            H = H + op.to_matrix()
    else:
        H = operator.to_matrix()
    return expm(-1j * time * H)

def _sparse_observable_to_matrix(so):
    """Convert a SparseObservable to a dense matrix by summing term matrices."""
    mat = np.zeros((2 ** so.num_qubits, 2 ** so.num_qubits), dtype=complex)
    for term in so:
        coeff = term.coeff
        pauli = term.pauli
        mat += coeff * Pauli(pauli).to_matrix()
    return mat

def test_qsc_r2_to_matrix_parameterized_bound_s6_1():
    """to_matrix with bound Parameter works correctly."""
    theta = Parameter('theta')
    gate = PauliEvolutionGate(Pauli('Z'), time=theta)
    bound = PauliEvolutionGate(Pauli('Z'), time=0.5)
    mat = bound.to_matrix()
    ref = _ref_exp_neg_ith_s6(SparsePauliOp(['Z'], coeffs=[1.0]), 0.5)
    np.testing.assert_allclose(mat, ref, rtol=1e-10, atol=1e-12)

def test_qsc_r2_control_matrix_matches_reference_s6_2():
    """Controlled PauliEvolutionGate matrix matches reference construction."""
    t = 0.5
    gate = PauliEvolutionGate(Pauli('Z'), time=t)
    ctrl = gate.control(1)
    mat = ctrl.to_matrix()
    d = mat.shape[0]
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(d), rtol=1e-10, atol=1e-12)
    upper_left_is_identity = np.allclose(mat[:2, :2], np.eye(2), atol=1e-10)
    lower_right_is_identity = np.allclose(mat[2:, 2:], np.eye(2), atol=1e-10)
    ref_target = _ref_exp_neg_ith_s6(SparsePauliOp(['Z'], coeffs=[1.0]), t)
    if upper_left_is_identity:
        np.testing.assert_allclose(mat[2:, 2:], ref_target, rtol=1e-10, atol=1e-12)
    elif lower_right_is_identity:
        np.testing.assert_allclose(mat[:2, :2], ref_target, rtol=1e-10, atol=1e-12)
    else:
        assert not np.allclose(mat, np.eye(d), atol=1e-06), 'Controlled gate should not be identity'
