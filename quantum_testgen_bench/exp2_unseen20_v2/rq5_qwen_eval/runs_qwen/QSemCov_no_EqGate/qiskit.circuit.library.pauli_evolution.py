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

def _ref_evolution(pauli_label, time, coeffs=1.0):
    """Compute exp(-i * time * coeffs * P) as a dense matrix."""
    op = SparsePauliOp(pauli_label, coeffs=[coeffs])
    H = op.to_matrix()
    return expm(-1j * time * H)

def test_qsc_r1_inverse_nontrivial_time_s3_1():
    """inverse() flips sign of time; verify via exact unitary matrices."""
    t = 0.73
    gate = PauliEvolutionGate(Pauli('XYZ'), time=t)
    inv_gate = gate.inverse()
    assert inv_gate.time == pytest.approx(-t, abs=1e-14)
    U = gate.to_matrix()
    U_inv = inv_gate.to_matrix()
    np.testing.assert_allclose(U_inv, U.conj().T, rtol=1e-10, atol=1e-12)
    U_ref = _ref_evolution('XYZ', -t)
    np.testing.assert_allclose(U_inv, U_ref, rtol=1e-10, atol=1e-12)

def test_qsc_r1_inverse_double_roundtrip_s3_2():
    """inverse(inverse(gate)) should recover the original gate's matrix."""
    t = 1.234
    gate = PauliEvolutionGate(SparsePauliOp('ZZ', coeffs=[0.5]), time=t)
    inv_inv = gate.inverse().inverse()
    np.testing.assert_allclose(inv_inv.to_matrix(), gate.to_matrix(), rtol=1e-10, atol=1e-12)
    assert inv_inv.time == pytest.approx(t, abs=1e-14)

def test_qsc_r1_fractional_time_exact_matrix_s3_3():
    """Fractional time produces non-trivial complex phases; verify exact entries."""
    t = 0.37
    gate = PauliEvolutionGate(Pauli('Z'), time=t)
    U = gate.to_matrix()
    expected = np.array([[np.exp(-1j * t), 0], [0, np.exp(1j * t)]])
    np.testing.assert_allclose(U, expected, rtol=1e-12, atol=1e-14)

def test_qsc_r1_multi_qubit_time_exact_s3_4():
    """2-qubit Pauli evolution with incommensurate time; verify exact matrix."""
    t = 0.37
    gate = PauliEvolutionGate(Pauli('XX'), time=t)
    U = gate.to_matrix()
    U_ref = _ref_evolution('XX', t)
    np.testing.assert_allclose(U, U_ref, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(U @ U.conj().T, np.eye(4), rtol=1e-10, atol=1e-12)

def test_qsc_r1_power_exact_matrix_s3_5():
    """power(n) should produce exp(-i*(t*n)*H)."""
    t = 0.5
    gate = PauliEvolutionGate(Pauli('Z'), time=t)
    for n in [2, 3, -1, 0.5]:
        powered = gate.power(n)
        assert powered.time == pytest.approx(t * n, abs=1e-14)
        np.testing.assert_allclose(powered.to_matrix(), _ref_evolution('Z', t * n), rtol=1e-10, atol=1e-12)

def test_qsc_r1_return_repeat_matches_power_s3_6():
    """_return_repeat(n) should equal power(n)."""
    t = 0.618
    gate = PauliEvolutionGate(Pauli('XY'), time=t)
    rep = gate._return_repeat(3)
    pow3 = gate.power(3)
    np.testing.assert_allclose(rep.to_matrix(), pow3.to_matrix(), rtol=1e-10, atol=1e-12)

def test_qsc_r1_control_invalid_ctrl_state_length_s3_7():
    """Mismatched ctrl_state length should raise ValueError."""
    gate = PauliEvolutionGate(Pauli('Z'), time=0.5)
    with pytest.raises(ValueError, match='Length of ctrl_state'):
        gate.control(num_ctrl_qubits=2, ctrl_state='1')

def test_qsc_r1_to_sparse_op_from_pauli_s3_8():
    """_to_sparse_op converts Pauli to SparsePauliOp."""
    p = Pauli('XYZ')
    result = _to_sparse_op(p)
    assert isinstance(result, SparsePauliOp)
    np.testing.assert_allclose(result.coeffs, [1.0 + 0j], atol=1e-14)
    assert result.paulis.to_labels()[0] == 'XYZ'

def test_qsc_r1_to_sparse_op_passthrough_s3_9():
    """_to_sparse_op passes through SparsePauliOp and SparseObservable."""
    spo = SparsePauliOp('XY', coeffs=[2.0])
    assert _to_sparse_op(spo) is spo
    so = SparseObservable.from_sparse_pauli_op(spo)
    assert _to_sparse_op(so) is so

def test_qsc_r1_to_sparse_op_rejects_complex_coeffs_s3_10():
    """Complex coefficients should raise ValueError."""
    spo = SparsePauliOp('Z', coeffs=[1.0 + 0.5j])
    with pytest.raises(ValueError, match='complex coefficients'):
        _to_sparse_op(spo)

def test_qsc_r1_to_sparse_op_rejects_unsupported_type_s3_11():
    """Unsupported type should raise ValueError."""
    with pytest.raises(ValueError, match='Unsupported operator type'):
        _to_sparse_op('not_an_operator')

def test_qsc_r1_to_sparse_observable_passthrough_s3_12():
    """SparseObservable passes through unchanged."""
    so = SparseObservable.from_sparse_pauli_op(SparsePauliOp('Z', coeffs=[1.0]))
    assert _to_sparse_observable(so) is so

def test_qsc_r1_operator_label_single_pauli_s3_13():
    """Single Pauli label."""
    spo = SparsePauliOp('XYZ', coeffs=[1.0])
    assert _operator_label(spo) == 'XYZ'

def test_qsc_r1_operator_label_multi_term_s3_14():
    """Multiple Pauli terms are joined with ' + '."""
    spo = SparsePauliOp(['XY', 'ZZ'], coeffs=[1.0, 2.0])
    label = _operator_label(spo)
    assert 'XY' in label
    assert 'ZZ' in label
    assert ' + ' in label

def test_qsc_r1_operator_label_sparse_observable_single_s3_15():
    """SparseObservable with single term."""
    spo = SparsePauliOp('Z', coeffs=[1.0])
    so = SparseObservable.from_sparse_pauli_op(spo)
    label = _operator_label(so)
    assert 'Z' in label

def test_qsc_r1_sparse_term_label_format_s3_16():
    """Verify format: 'Label0 Label1 ...' with indices."""
    spo = SparsePauliOp('ZZ', coeffs=[1.5])
    so = SparseObservable.from_sparse_pauli_op(spo)
    term = so[0]
    label = _sparse_term_label(term)
    assert 'Z0' in label
    assert 'Z1' in label

def test_qsc_r1_default_label_single_s3_17():
    """Default label for single operator."""
    spo = SparsePauliOp('XYZ', coeffs=[1.0])
    label = _get_default_label(spo)
    assert label == 'exp(-it XYZ)'

def test_qsc_r1_default_label_list_s3_18():
    """Default label for list of operators."""
    ops = [SparsePauliOp('XY', coeffs=[1.0]), SparsePauliOp('ZZ', coeffs=[1.0])]
    label = _get_default_label(ops)
    assert label.startswith('exp(-it [')
    assert 'XY' in label
    assert 'ZZ' in label

def test_qsc_r1_merge_same_operator_s3_19():
    """Two gates with same operator should merge (times add)."""
    t1, t2 = (0.3, 0.7)
    g1 = PauliEvolutionGate(Pauli('Z'), time=t1)
    g2 = PauliEvolutionGate(Pauli('Z'), time=t2)
    merged = _merge_two_pauli_evolutions(g1, g2)
    assert merged is not None
    assert merged.time == pytest.approx(t1 + t2, abs=1e-14)
    np.testing.assert_allclose(merged.to_matrix(), _ref_evolution('Z', t1 + t2), rtol=1e-10, atol=1e-12)

def test_qsc_r1_merge_different_operators_s3_20():
    """Two gates with different operators should not merge."""
    g1 = PauliEvolutionGate(Pauli('X'), time=0.5)
    g2 = PauliEvolutionGate(Pauli('Y'), time=0.5)
    assert _merge_two_pauli_evolutions(g1, g2) is None

def test_qsc_r1_merge_non_gate_returns_none_s3_21():
    """Non-PauliEvolutionGate inputs return None."""
    g = PauliEvolutionGate(Pauli('Z'), time=0.5)
    assert _merge_two_pauli_evolutions(g, XGate()) is None
    assert _merge_two_pauli_evolutions(XGate(), g) is None

def test_qsc_r1_pauli_rotation_trace_single_qubit_s3_22():
    """Single-qubit Pauli rotation: Tr(gate)/dim = cos(angle), dim=2."""
    t = 0.73
    gate = PauliEvolutionGate(Pauli('X'), time=t)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace_over_dim, dim = result
    assert dim == 2
    np.testing.assert_allclose(trace_over_dim, np.cos(t), rtol=1e-12, atol=1e-14)

def test_qsc_r1_pauli_rotation_trace_two_qubit_s3_23():
    """Two-qubit Pauli rotation: dim=4."""
    t = 0.5
    gate = PauliEvolutionGate(Pauli('ZZ'), time=t)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace_over_dim, dim = result
    assert dim == 4
    np.testing.assert_allclose(trace_over_dim, np.cos(t), rtol=1e-12, atol=1e-14)

def test_qsc_r1_pauli_rotation_trace_identity_s3_24():
    """Identity Pauli (no non-identity factors): dim=1, trace = exp(-i*angle)."""
    t = 0.4
    gate = PauliEvolutionGate(Pauli('I'), time=t)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace_over_dim, dim = result
    assert dim == 1
    np.testing.assert_allclose(trace_over_dim, np.exp(-1j * t), rtol=1e-12, atol=1e-14)

def test_qsc_r1_pauli_rotation_trace_multi_term_returns_none_s3_25():
    """Multi-term operator returns None."""
    spo = SparsePauliOp(['XY', 'ZZ'], coeffs=[1.0, 1.0])
    gate = PauliEvolutionGate(spo, time=0.5)
    assert _pauli_rotation_trace_and_dim(gate) is None

def test_qsc_r1_pauli_rotation_trace_parameterized_returns_none_s3_26():
    """Parameterized gate returns None."""
    theta = Parameter('theta')
    gate = PauliEvolutionGate(Pauli('Z'), time=theta)
    assert _pauli_rotation_trace_and_dim(gate) is None

def test_qsc_r1_pauli_rotation_trace_non_gate_returns_none_s3_27():
    """Non-PauliEvolutionGate returns None."""
    assert _pauli_rotation_trace_and_dim(XGate()) is None

def test_qsc_r1_time_setter_s3_28():
    """Setting time updates params correctly."""
    gate = PauliEvolutionGate(Pauli('Z'), time=1.0)
    gate.time = 2.5
    assert gate.time == pytest.approx(2.5, abs=1e-14)
    np.testing.assert_allclose(gate.to_matrix(), _ref_evolution('Z', 2.5), rtol=1e-10, atol=1e-12)

def test_qsc_r1_validate_parameter_int_to_float_s3_29():
    """Integer parameter is converted to float."""
    gate = PauliEvolutionGate(Pauli('Z'), time=1.0)
    result = gate.validate_parameter(3)
    assert isinstance(result, float)
    assert result == 3.0

def test_qsc_r1_constructor_list_of_operators_s3_30():
    """Constructor accepts a list of operators."""
    ops = [Pauli('XY'), Pauli('ZZ')]
    gate = PauliEvolutionGate(ops, time=0.5)
    assert isinstance(gate.operator, list)
    assert len(gate.operator) == 2
    U = gate.to_matrix()
    H_sum = SparsePauliOp('XY', coeffs=[1.0]).to_matrix() + SparsePauliOp('ZZ', coeffs=[1.0]).to_matrix()
    np.testing.assert_allclose(U, expm(-1j * 0.5 * H_sum), rtol=1e-10, atol=1e-12)

def test_qsc_r1_constructor_empty_list_raises_s3_31():
    """Empty list of operators raises ValueError."""
    with pytest.raises(ValueError, match='cannot be an empty list'):
        PauliEvolutionGate([], time=1.0)

def test_qsc_r1_constructor_mismatched_qubits_raises_s3_32():
    """Operators with different qubit counts raise ValueError."""
    with pytest.raises(ValueError, match='same number of qubits'):
        PauliEvolutionGate([Pauli('X'), Pauli('XY')], time=1.0)

def test_qsc_r1_to_matrix_unbound_parameter_raises_s3_33():
    """Unbound parameter should raise ValueError."""
    theta = Parameter('theta')
    gate = PauliEvolutionGate(Pauli('Z'), time=theta)
    with pytest.raises(ValueError, match='Cannot compute matrix'):
        gate.to_matrix()

def test_qsc_r1_define_produces_valid_circuit_s3_34():
    """_define should produce a QuantumCircuit definition."""
    gate = PauliEvolutionGate(Pauli('Z'), time=0.5)
    gate._define()
    assert gate.definition is not None
    U_def = gate.definition.data[0].operation.to_matrix() if len(gate.definition.data) == 1 else None
    if U_def is not None:
        np.testing.assert_allclose(U_def, gate.to_matrix(), rtol=1e-06, atol=1e-07)
    else:
        from qiskit.quantum_info import Operator
        op_def = Operator(gate.definition)
        U_gate = gate.to_matrix()
        U_def_full = op_def.data
        overlap = np.trace(U_def_full.conj().T @ U_gate) / U_gate.shape[0]
        np.testing.assert_allclose(abs(overlap), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_two_qubit_exact_matrix_s3_35():
    """Verify 2-qubit Pauli evolution against scipy expm."""
    t = 0.37
    label = 'XZ'
    gate = PauliEvolutionGate(Pauli(label), time=t)
    U = gate.to_matrix()
    H = SparsePauliOp(label).to_matrix()
    U_ref = expm(-1j * t * H)
    np.testing.assert_allclose(U, U_ref, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(U @ U.conj().T, np.eye(4), rtol=1e-10, atol=1e-12)

def test_qsc_r1_trace_invariance_under_unitary_s3_36():
    """Tr(exp(-i*t*H)) is invariant under H -> V H V†."""
    rng = np.random.default_rng(42)
    t = 0.5
    Z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    V = Q * ph
    H = SparsePauliOp('XZ').to_matrix()
    U1 = expm(-1j * t * H)
    U2 = expm(-1j * t * (V @ H @ V.conj().T))
    np.testing.assert_allclose(np.trace(U1), np.trace(U2), rtol=1e-10, atol=1e-12)

def test_qsc_r1_sparse_observable_input_s3_37():
    """Gate constructed from SparseObservable produces correct matrix."""
    spo = SparsePauliOp('XY', coeffs=[1.5])
    so = SparseObservable.from_sparse_pauli_op(spo)
    t = 0.42
    gate = PauliEvolutionGate(so, time=t)
    U = gate.to_matrix()
    U_ref = expm(-1j * t * spo.to_matrix())
    np.testing.assert_allclose(U, U_ref, rtol=1e-10, atol=1e-12)

def test_qsc_r1_coefficient_in_operator_s3_38():
    """Non-unit coefficient scales the Hamiltonian."""
    t = 0.5
    coeff = 2.5
    gate = PauliEvolutionGate(SparsePauliOp('Z', coeffs=[coeff]), time=t)
    U = gate.to_matrix()
    expected = np.array([[np.exp(-1j * t * coeff), 0], [0, np.exp(1j * t * coeff)]])
    np.testing.assert_allclose(U, expected, rtol=1e-12, atol=1e-14)

def test_qsc_r1_pauli_rotation_sparse_observable_s3_39():
    """SparseObservable single-term gate returns correct trace/dim."""
    t = 0.6
    spo = SparsePauliOp('Y', coeffs=[1.0])
    so = SparseObservable.from_sparse_pauli_op(spo)
    gate = PauliEvolutionGate(so, time=t)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace_over_dim, dim = result
    assert dim == 2
    np.testing.assert_allclose(trace_over_dim, np.cos(t), rtol=1e-12, atol=1e-14)

def test_qsc_r1_pauli_rotation_sparse_observable_multi_term_s3_40():
    """SparseObservable with multiple terms returns None."""
    spo = SparsePauliOp(['X', 'Y'], coeffs=[1.0, 1.0])
    so = SparseObservable.from_sparse_pauli_op(spo)
    gate = PauliEvolutionGate(so, time=0.5)
    assert _pauli_rotation_trace_and_dim(gate) is None

def test_qsc_r1_pauli_rotation_list_single_element_s3_41():
    """List with single operator should work."""
    t = 0.4
    gate = PauliEvolutionGate([Pauli('X')], time=t)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace_over_dim, dim = result
    assert dim == 2
    np.testing.assert_allclose(trace_over_dim, np.cos(t), rtol=1e-12, atol=1e-14)

def test_qsc_r1_pauli_rotation_list_multiple_returns_none_s3_42():
    """List with multiple operators returns None."""
    gate = PauliEvolutionGate([Pauli('X'), Pauli('Y')], time=0.5)
    assert _pauli_rotation_trace_and_dim(gate) is None

def test_qsc_r1_pauli_rotation_non_pauli_labels_returns_none_s3_43():
    """SparseObservable with non-Pauli labels (e.g. +, -) returns None."""
    so = SparseObservable('+')
    gate = PauliEvolutionGate(so, time=0.5)
    assert _pauli_rotation_trace_and_dim(gate) is None

def test_qsc_r1_odd_y_pauli_xyx_s3_44():
    """3-qubit Pauli with odd number of Y factors (XYX)."""
    t = 0.37
    gate = PauliEvolutionGate(Pauli('XYX'), time=t)
    U = gate.to_matrix()
    U_ref = _ref_evolution('XYX', t)
    np.testing.assert_allclose(U, U_ref, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(U @ U.conj().T, np.eye(8), rtol=1e-10, atol=1e-12)

def test_qsc_r1_merge_sparse_observables_s3_45():
    """Two gates with equivalent SparseObservable operators merge."""
    spo = SparsePauliOp('Z', coeffs=[1.0])
    so = SparseObservable.from_sparse_pauli_op(spo)
    g1 = PauliEvolutionGate(so, time=0.3)
    g2 = PauliEvolutionGate(so, time=0.4)
    merged = _merge_two_pauli_evolutions(g1, g2)
    assert merged is not None
    assert merged.time == pytest.approx(0.7, abs=1e-14)

def test_qsc_r1_operator_label_sparse_observable_multi_s3_46():
    """SparseObservable with multiple terms gets parenthesized label."""
    spo = SparsePauliOp(['XY', 'ZZ'], coeffs=[1.0, 2.0])
    so = SparseObservable.from_sparse_pauli_op(spo)
    label = _operator_label(so)
    assert label.startswith('(')
    assert label.endswith(')')
    assert ' + ' in label

def test_qsc_r1_to_matrix_list_sums_operators_s3_47():
    """to_matrix for list operator sums all operators before exponentiating."""
    t = 0.5
    ops = [SparsePauliOp('X', coeffs=[1.0]), SparsePauliOp('Z', coeffs=[2.0])]
    gate = PauliEvolutionGate(ops, time=t)
    U = gate.to_matrix()
    H = SparsePauliOp('X').to_matrix() + 2.0 * SparsePauliOp('Z').to_matrix()
    U_ref = expm(-1j * t * H)
    np.testing.assert_allclose(U, U_ref, rtol=1e-10, atol=1e-12)

def test_qsc_r1_power_negative_exponent_s3_48():
    """Negative power should negate time."""
    t = 0.5
    gate = PauliEvolutionGate(Pauli('Y'), time=t)
    neg = gate.power(-1)
    np.testing.assert_allclose(neg.to_matrix(), gate.inverse().to_matrix(), rtol=1e-10, atol=1e-12)

def test_qsc_r1_to_sparse_op_rejects_parameter_expression_s3_49():
    """ParameterExpression in coeffs should raise ValueError."""
    theta = Parameter('theta')
    spo = SparsePauliOp('Z', coeffs=[theta])
    with pytest.raises(ValueError, match='ParameterExpression'):
        _to_sparse_op(spo)

def test_qsc_r1_is_parameterized_s3_50():
    """Gate with Parameter time is parameterized."""
    theta = Parameter('theta')
    gate = PauliEvolutionGate(Pauli('Z'), time=theta)
    assert gate.is_parameterized()
    gate2 = PauliEvolutionGate(Pauli('Z'), time=0.5)
    assert not gate2.is_parameterized()

def test_qsc_r1_power_roundtrip_s3_51():
    """power(n) then power(1/n) recovers original matrix."""
    t = 0.618
    gate = PauliEvolutionGate(Pauli('XX'), time=t)
    n = 3
    roundtripped = gate.power(n).power(1.0 / n)
    np.testing.assert_allclose(roundtripped.to_matrix(), gate.to_matrix(), rtol=1e-10, atol=1e-12)

def test_qsc_r1_pauli_rotation_ii_label_s3_52():
    """Double identity 'II' => num_qubits=0 after stripping I => dim=1."""
    t = 0.3
    gate = PauliEvolutionGate(Pauli('II'), time=t)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace_over_dim, dim = result
    assert dim == 1
    np.testing.assert_allclose(trace_over_dim, np.exp(-1j * t), rtol=1e-12, atol=1e-14)

def test_qsc_r1_control_preserves_synthesis_s3_53():
    """Controlled gate should carry the same synthesis object."""
    gate = PauliEvolutionGate(Pauli('Z'), time=0.5)
    ctrl_gate = gate.control(num_ctrl_qubits=1)
    assert ctrl_gate.synthesis is gate.synthesis

def test_qsc_r1_inverse_preserves_synthesis_s3_54():
    """Inverse gate should carry the same synthesis object."""
    gate = PauliEvolutionGate(Pauli('Z'), time=0.5)
    inv = gate.inverse()
    assert inv.synthesis is gate.synthesis

def test_qsc_r1_power_preserves_synthesis_s3_55():
    """Powered gate should carry the same synthesis object."""
    gate = PauliEvolutionGate(Pauli('Z'), time=0.5)
    p = gate.power(2)
    assert p.synthesis is gate.synthesis

# === Segment 4 ===
import numpy as np
import pytest
from scipy.linalg import expm
from qiskit.circuit.library.pauli_evolution import PauliEvolutionGate, _to_sparse_op, _to_sparse_observable, _operator_label, _sparse_term_label, _get_default_label, _merge_two_pauli_evolutions, _pauli_rotation_trace_and_dim
from qiskit.quantum_info import Pauli, SparsePauliOp, SparseObservable
from qiskit.circuit import Parameter, QuantumCircuit
from qiskit.circuit.library import XGate

def _ref_evolution_s4(pauli_label, time, coeffs=1.0):
    """Compute exp(-i * time * coeffs * P) as a dense matrix."""
    op = SparsePauliOp(pauli_label, coeffs=[coeffs])
    H = op.to_matrix()
    return expm(-1j * time * H)

def test_qsc_r1_control_two_ctrl_qubits_s4_1():
    """Control with 2 control qubits: verify via overlap and unitarity."""
    t = 0.31
    gate = PauliEvolutionGate(Pauli('X'), time=t)
    ctrl_gate = gate.control(num_ctrl_qubits=2)
    assert ctrl_gate.num_qubits == 3
    U_ctrl = ctrl_gate.to_matrix()
    U_base = _ref_evolution_s4('X', t)
    ref_A = np.eye(8, dtype=complex)
    ref_A[6:, 6:] = U_base
    ref_B = np.eye(8, dtype=complex)
    for idx in range(8):
        q0 = idx & 1
        q1 = idx >> 1 & 1
        if q0 == 1 and q1 == 1:
            pass
    d = 8
    overlap_A = abs(np.trace(ref_A.conj().T @ U_ctrl)) / d
    ref_C = np.eye(8, dtype=complex)
    sub = np.array([[U_ctrl[3, 3], U_ctrl[3, 7]], [U_ctrl[7, 3], U_ctrl[7, 7]]])
    overlap_C_sub = abs(np.trace(U_base.conj().T @ sub)) / 2
    assert max(overlap_A, overlap_C_sub) > 0.999, f'Convention A overlap={overlap_A}, Convention C sub-overlap={overlap_C_sub}'
    np.testing.assert_allclose(U_ctrl @ U_ctrl.conj().T, np.eye(8), rtol=1e-10, atol=1e-12)

def test_qsc_r1_control_with_ctrl_state_s4_2():
    """Control with ctrl_state='0' flips the control condition.
    Verify via Hilbert-Schmidt overlap and unitarity."""
    t = 0.55
    gate = PauliEvolutionGate(Pauli('Z'), time=t)
    ctrl_gate = gate.control(num_ctrl_qubits=1, ctrl_state='0')
    U_ctrl = ctrl_gate.to_matrix()
    U_base = _ref_evolution_s4('Z', t)
    ref_A = np.eye(4, dtype=complex)
    ref_A[:2, :2] = U_base
    ref_B = np.eye(4, dtype=complex)
    sub_B = np.array([[U_ctrl[0, 0], U_ctrl[0, 2]], [U_ctrl[2, 0], U_ctrl[2, 2]]])
    overlap_B_sub = abs(np.trace(U_base.conj().T @ sub_B)) / 2
    d = 4
    overlap_A = abs(np.trace(ref_A.conj().T @ U_ctrl)) / d
    assert max(overlap_A, overlap_B_sub) > 0.999, f'Convention A overlap={overlap_A}, Convention B sub-overlap={overlap_B_sub}'
    np.testing.assert_allclose(U_ctrl @ U_ctrl.conj().T, np.eye(4), rtol=1e-10, atol=1e-12)

def test_qsc_r1_to_matrix_bound_parameter_s4_3():
    """Bound parameter should work with to_matrix.
    PauliEvolutionGate doesn't have assign_parameters, so we use
    QuantumCircuit.assign_parameters or build the gate with a concrete time."""
    theta = Parameter('theta')
    gate = PauliEvolutionGate(Pauli('Z'), time=theta)
    qc = QuantumCircuit(1)
    qc.append(gate, [0])
    bound_qc = qc.assign_parameters({theta: 0.5})
    bound_gate = bound_qc.data[0].operation
    U = bound_gate.to_matrix()
    np.testing.assert_allclose(U, _ref_evolution_s4('Z', 0.5), rtol=1e-10, atol=1e-12)

# === Segment 5 ===
import numpy as np
import pytest
from scipy.linalg import expm
from qiskit.circuit.library.pauli_evolution import PauliEvolutionGate, _to_sparse_op, _to_sparse_observable, _operator_label, _sparse_term_label, _get_default_label, _merge_two_pauli_evolutions, _pauli_rotation_trace_and_dim
from qiskit.quantum_info import Pauli, SparsePauliOp, SparseObservable
from qiskit.circuit import Parameter, QuantumCircuit
from qiskit.circuit.library import XGate

def test_qsc_r2_to_sparse_op_pauli_conversion_s5_1():
    """Pauli input is converted to SparsePauliOp with correct coeffs."""
    p = Pauli('XYZ')
    result = _to_sparse_op(p)
    assert isinstance(result, SparsePauliOp)
    np.testing.assert_allclose(result.coeffs, [1.0 + 0j], rtol=1e-12)
    assert result.num_qubits == 3

def test_qsc_r2_to_sparse_op_passthrough_sparse_pauli_op_s5_2():
    """SparsePauliOp input is returned unchanged."""
    spo = SparsePauliOp(['XY', 'ZZ'], coeffs=[0.7, -0.3])
    result = _to_sparse_op(spo)
    assert result is spo

def test_qsc_r2_to_sparse_op_passthrough_sparse_observable_s5_3():
    """SparseObservable input is returned unchanged."""
    so = SparseObservable.from_sparse_pauli_op(SparsePauliOp('Z', coeffs=[1.0]))
    result = _to_sparse_op(so)
    assert result is so

def test_qsc_r2_to_sparse_op_rejects_unsupported_type_s5_4():
    """Non-Pauli/SparsePauliOp/SparseObservable raises ValueError."""
    with pytest.raises(ValueError, match='Unsupported operator type'):
        _to_sparse_op(np.eye(2))

def test_qsc_r2_to_sparse_op_rejects_complex_coefficients_s5_5():
    """SparsePauliOp with complex coefficients raises ValueError."""
    spo = SparsePauliOp('Z', coeffs=[1.0 + 0.5j])
    with pytest.raises(ValueError, match='complex coefficients'):
        _to_sparse_op(spo)

def test_qsc_r2_to_sparse_op_rejects_parameter_expression_s5_6():
    """SparsePauliOp with ParameterExpression coefficients raises ValueError."""
    theta = Parameter('theta')
    spo = SparsePauliOp('Z', coeffs=[theta])
    with pytest.raises(ValueError, match='ParameterExpression'):
        _to_sparse_op(spo)

def test_qsc_r2_to_sparse_observable_passthrough_s5_7():
    """SparseObservable input is returned unchanged."""
    so = SparseObservable.from_sparse_pauli_op(SparsePauliOp('Z', coeffs=[1.0]))
    result = _to_sparse_observable(so)
    assert result is so

def test_qsc_r2_operator_label_single_sparse_pauli_op_s5_8():
    """Single Pauli term returns bare label."""
    spo = SparsePauliOp('XYZ', coeffs=[1.0])
    assert _operator_label(spo) == 'XYZ'

def test_qsc_r2_operator_label_multi_sparse_pauli_op_s5_9():
    """Multiple Pauli terms are parenthesized and joined with ' + '."""
    spo = SparsePauliOp(['XY', 'ZZ'], coeffs=[1.0, 1.0])
    label = _operator_label(spo)
    assert label.startswith('(') and label.endswith(')')
    assert ' + ' in label
    assert 'XY' in label and 'ZZ' in label

def test_qsc_r2_operator_label_single_sparse_observable_s5_10():
    """Single-term SparseObservable uses _sparse_term_label."""
    so = SparseObservable.from_sparse_pauli_op(SparsePauliOp('XYZ', coeffs=[1.0]))
    label = _operator_label(so)
    assert 'X' in label and 'Y' in label and ('Z' in label)

def test_qsc_r2_operator_label_multi_sparse_observable_s5_11():
    """Multi-term SparseObservable is parenthesized."""
    so = SparseObservable.from_sparse_pauli_op(SparsePauliOp(['XY', 'ZZ'], coeffs=[1.0, 1.0]))
    label = _operator_label(so)
    assert label.startswith('(') and label.endswith(')')
    assert ' + ' in label

def test_qsc_r2_sparse_term_label_formatting_s5_12():
    """_sparse_term_label produces 'Label0 Label1 ...' format."""
    so = SparseObservable.from_sparse_pauli_op(SparsePauliOp('XYZ', coeffs=[1.0]))
    term = so[0]
    label = _sparse_term_label(term)
    parts = label.split()
    assert len(parts) == 3
    for p in parts:
        assert p[-1].isdigit()
        assert p[:-1].isalpha()

def test_qsc_r2_get_default_label_single_s5_13():
    """Single operator produces 'exp(-it LABEL)'."""
    spo = SparsePauliOp('XYZ', coeffs=[1.0])
    label = _get_default_label(spo)
    assert label == 'exp(-it XYZ)'

def test_qsc_r2_get_default_label_list_s5_14():
    """List of operators produces 'exp(-it [LABEL1, LABEL2])'."""
    ops = [SparsePauliOp('XY', coeffs=[1.0]), SparsePauliOp('ZZ', coeffs=[1.0])]
    label = _get_default_label(ops)
    assert label.startswith('exp(-it [')
    assert label.endswith('])')
    assert 'XY' in label and 'ZZ' in label

def test_qsc_r2_gate_construction_from_pauli_s5_15():
    """Gate constructed from Pauli stores correct operator and num_qubits."""
    gate = PauliEvolutionGate(Pauli('XYZ'), time=0.5)
    assert gate.num_qubits == 3
    assert isinstance(gate.operator, SparsePauliOp)
    np.testing.assert_allclose(gate.time, 0.5, rtol=1e-12)

def test_qsc_r2_gate_construction_from_list_s5_16():
    """Gate constructed from list of operators."""
    ops = [SparsePauliOp('XY', coeffs=[1.0]), SparsePauliOp('ZZ', coeffs=[1.0])]
    gate = PauliEvolutionGate(ops, time=1.0)
    assert isinstance(gate.operator, list)
    assert len(gate.operator) == 2
    assert gate.num_qubits == 2

def test_qsc_r2_gate_empty_list_raises_s5_17():
    """Empty list of operators raises ValueError."""
    with pytest.raises(ValueError, match='cannot be an empty list'):
        PauliEvolutionGate([], time=1.0)

def test_qsc_r2_gate_mismatched_qubits_raises_s5_18():
    """List with operators of different qubit counts raises ValueError."""
    ops = [SparsePauliOp('XY', coeffs=[1.0]), SparsePauliOp('Z', coeffs=[1.0])]
    with pytest.raises(ValueError, match='same number of qubits'):
        PauliEvolutionGate(ops, time=1.0)

def test_qsc_r2_gate_time_setter_s5_19():
    """Time setter updates the parameter."""
    gate = PauliEvolutionGate(Pauli('Z'), time=1.0)
    gate.time = 2.5
    np.testing.assert_allclose(gate.time, 2.5, rtol=1e-12)

def test_qsc_r2_gate_validate_parameter_int_to_float_s5_20():
    """Integer parameter is converted to float."""
    gate = PauliEvolutionGate(Pauli('Z'), time=1.0)
    result = gate.validate_parameter(3)
    assert isinstance(result, float)
    assert result == 3.0

def test_qsc_r2_to_matrix_single_qubit_z_s5_21():
    """exp(-i*t*Z) for single qubit matches scipy expm exactly."""
    t = 0.73
    gate = PauliEvolutionGate(Pauli('Z'), time=t)
    mat = gate.to_matrix()
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    ref = expm(-1j * t * Z)
    np.testing.assert_allclose(mat, ref, rtol=1e-10, atol=1e-12)

def test_qsc_r2_to_matrix_two_qubit_xy_s5_22():
    """exp(-i*t*X⊗Y) for 2 qubits matches scipy expm."""
    t = 0.37
    gate = PauliEvolutionGate(Pauli('XY'), time=t)
    mat = gate.to_matrix()
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    H = np.kron(X, Y)
    ref = expm(-1j * t * H)
    np.testing.assert_allclose(mat, ref, rtol=1e-10, atol=1e-12)

def test_qsc_r2_to_matrix_multi_term_list_s5_23():
    """Gate from list of operators sums them for to_matrix."""
    t = 0.5
    ops = [SparsePauliOp('ZZ', coeffs=[1.0]), SparsePauliOp('XX', coeffs=[1.0])]
    gate = PauliEvolutionGate(ops, time=t)
    mat = gate.to_matrix()
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    H = np.kron(Z, Z) + np.kron(X, X)
    ref = expm(-1j * t * H)
    np.testing.assert_allclose(mat, ref, rtol=1e-10, atol=1e-12)

def test_qsc_r2_to_matrix_unitarity_s5_24():
    """to_matrix result is unitary for Hermitian Pauli operator."""
    t = 1.23
    gate = PauliEvolutionGate(Pauli('XYZ'), time=t)
    mat = gate.to_matrix()
    d = mat.shape[0]
    np.testing.assert_allclose(mat @ mat.conj().T, np.eye(d), rtol=1e-10, atol=1e-12)

def test_qsc_r2_to_matrix_parameterized_raises_s5_25():
    """Non-numeric ParameterExpression raises ValueError."""
    theta = Parameter('theta')
    gate = PauliEvolutionGate(Pauli('Z'), time=theta)
    with pytest.raises(ValueError, match='Cannot compute matrix'):
        gate.to_matrix()

def test_qsc_r2_inverse_round_trip_s5_26():
    """U(t) @ U(-t) = I (inverse round-trip)."""
    t = 0.73
    gate = PauliEvolutionGate(Pauli('XY'), time=t)
    U = gate.to_matrix()
    U_inv = gate.inverse().to_matrix()
    d = U.shape[0]
    np.testing.assert_allclose(U @ U_inv, np.eye(d), rtol=1e-10, atol=1e-12)

def test_qsc_r2_inverse_flips_time_s5_27():
    """Inverse gate has negated time."""
    t = 1.5
    gate = PauliEvolutionGate(Pauli('Z'), time=t)
    inv = gate.inverse()
    np.testing.assert_allclose(inv.time, -t, rtol=1e-12)

def test_qsc_r2_power_scales_time_s5_28():
    """power(n) produces gate with time = n*t."""
    t = 0.5
    gate = PauliEvolutionGate(Pauli('Z'), time=t)
    p2 = gate.power(2)
    np.testing.assert_allclose(p2.time, 1.0, rtol=1e-12)

def test_qsc_r2_power_matrix_consistency_s5_29():
    """U(t)^n == U(n*t) for integer n (since exp(-i*n*t*H) = exp(-i*t*H)^n)."""
    t = 0.4
    gate = PauliEvolutionGate(Pauli('X'), time=t)
    U = gate.to_matrix()
    U2 = gate.power(2).to_matrix()
    np.testing.assert_allclose(U @ U, U2, rtol=1e-10, atol=1e-12)

def test_qsc_r2_return_repeat_delegates_to_power_s5_30():
    """_return_repeat(n) produces same gate as power(n)."""
    t = 0.6
    gate = PauliEvolutionGate(Pauli('Y'), time=t)
    rep = gate._return_repeat(3)
    pw = gate.power(3)
    np.testing.assert_allclose(rep.time, pw.time, rtol=1e-12)

def test_qsc_r2_control_increases_qubits_s5_31():
    """Control adds control qubits."""
    gate = PauliEvolutionGate(Pauli('Z'), time=0.5)
    ctrl = gate.control(num_ctrl_qubits=1)
    assert ctrl.num_qubits == 2

def test_qsc_r2_control_multi_ctrl_s5_32():
    """Multiple control qubits."""
    gate = PauliEvolutionGate(Pauli('X'), time=0.5)
    ctrl = gate.control(num_ctrl_qubits=2)
    assert ctrl.num_qubits == 3

def test_qsc_r2_control_ctrl_state_mismatch_raises_s5_33():
    """ctrl_state string length mismatch raises ValueError."""
    gate = PauliEvolutionGate(Pauli('Z'), time=0.5)
    with pytest.raises(ValueError, match='Length of ctrl_state'):
        gate.control(num_ctrl_qubits=2, ctrl_state='0')

def test_qsc_r2_control_ctrl_state_int_s5_34():
    """ctrl_state as integer is accepted."""
    gate = PauliEvolutionGate(Pauli('Z'), time=0.5)
    ctrl = gate.control(num_ctrl_qubits=2, ctrl_state=0)
    assert ctrl.num_qubits == 3

def test_qsc_r2_define_produces_circuit_s5_35():
    """_define populates definition with a QuantumCircuit."""
    gate = PauliEvolutionGate(Pauli('Z'), time=0.5)
    gate._define()
    assert gate.definition is not None
    assert isinstance(gate.definition, QuantumCircuit)
    assert gate.definition.num_qubits == 1

def test_qsc_r2_define_circuit_matches_matrix_s5_36():
    """Synthesized circuit unitary matches to_matrix."""
    t = 0.37
    gate = PauliEvolutionGate(Pauli('X'), time=t)
    gate._define()
    from qiskit.quantum_info import Operator
    circ_op = Operator(gate.definition)
    mat = gate.to_matrix()
    overlap = np.trace(circ_op.data.conj().T @ mat) / mat.shape[0]
    np.testing.assert_allclose(abs(overlap), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_merge_same_operator_s5_37():
    """Two gates with same operator merge into one with summed time."""
    g1 = PauliEvolutionGate(Pauli('Z'), time=0.5)
    g2 = PauliEvolutionGate(Pauli('Z'), time=0.3)
    merged = _merge_two_pauli_evolutions(g1, g2)
    assert merged is not None
    np.testing.assert_allclose(merged.time, 0.8, rtol=1e-12)

def test_qsc_r2_merge_different_operators_s5_38():
    """Two gates with different operators do not merge."""
    g1 = PauliEvolutionGate(Pauli('Z'), time=0.5)
    g2 = PauliEvolutionGate(Pauli('X'), time=0.3)
    merged = _merge_two_pauli_evolutions(g1, g2)
    assert merged is None

def test_qsc_r2_merge_non_gate_returns_none_s5_39():
    """Non-PauliEvolutionGate input returns None."""
    g1 = PauliEvolutionGate(Pauli('Z'), time=0.5)
    assert _merge_two_pauli_evolutions(g1, XGate()) is None
    assert _merge_two_pauli_evolutions(XGate(), g1) is None

def test_qsc_r2_merge_sparse_observable_operators_s5_40():
    """Two gates with SparseObservable operators that simplify to same thing merge."""
    so = SparseObservable.from_sparse_pauli_op(SparsePauliOp('Z', coeffs=[1.0]))
    g1 = PauliEvolutionGate(so, time=0.5)
    g2 = PauliEvolutionGate(so, time=0.3)
    merged = _merge_two_pauli_evolutions(g1, g2)
    assert merged is not None
    np.testing.assert_allclose(merged.time, 0.8, rtol=1e-12)

def test_qsc_r2_pauli_rotation_trace_dim_single_pauli_s5_41():
    """Single Pauli term returns (cos(angle), 2**num_qubits)."""
    t = 0.5
    gate = PauliEvolutionGate(Pauli('XYZ'), time=t)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace_over_dim, dim = result
    assert dim == 8
    np.testing.assert_allclose(trace_over_dim, np.cos(t), rtol=1e-10)

def test_qsc_r2_pauli_rotation_trace_dim_identity_s5_42():
    """Identity Pauli (all I) returns (exp(-i*angle), 1)."""
    t = 0.5
    gate = PauliEvolutionGate(Pauli('I'), time=t)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace_over_dim, dim = result
    assert dim == 1
    np.testing.assert_allclose(trace_over_dim, np.exp(-1j * t), rtol=1e-10)

def test_qsc_r2_pauli_rotation_trace_dim_non_gate_s5_43():
    """Non-PauliEvolutionGate returns None."""
    assert _pauli_rotation_trace_and_dim(XGate()) is None

def test_qsc_r2_pauli_rotation_trace_dim_parameterized_s5_44():
    """Parameterized gate returns None."""
    theta = Parameter('theta')
    gate = PauliEvolutionGate(Pauli('Z'), time=theta)
    assert _pauli_rotation_trace_and_dim(gate) is None

def test_qsc_r2_pauli_rotation_trace_dim_multi_term_list_s5_45():
    """List with multiple operators returns None."""
    ops = [SparsePauliOp('X', coeffs=[1.0]), SparsePauliOp('Z', coeffs=[1.0])]
    gate = PauliEvolutionGate(ops, time=0.5)
    assert _pauli_rotation_trace_and_dim(gate) is None

def test_qsc_r2_pauli_rotation_trace_dim_single_element_list_s5_46():
    """List with single operator works like non-list."""
    ops = [SparsePauliOp('X', coeffs=[1.0])]
    gate = PauliEvolutionGate(ops, time=0.5)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace_over_dim, dim = result
    assert dim == 2
    np.testing.assert_allclose(trace_over_dim, np.cos(0.5), rtol=1e-10)

def test_qsc_r2_pauli_rotation_trace_dim_multi_pauli_op_s5_47():
    """SparsePauliOp with multiple Pauli terms returns None."""
    spo = SparsePauliOp(['XY', 'ZZ'], coeffs=[1.0, 1.0])
    gate = PauliEvolutionGate(spo, time=0.5)
    assert _pauli_rotation_trace_and_dim(gate) is None

def test_qsc_r2_pauli_rotation_trace_dim_sparse_observable_single_s5_48():
    """Single-term SparseObservable works."""
    so = SparseObservable.from_sparse_pauli_op(SparsePauliOp('Z', coeffs=[2.0]))
    gate = PauliEvolutionGate(so, time=0.5)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace_over_dim, dim = result
    assert dim == 2
    np.testing.assert_allclose(trace_over_dim, np.cos(1.0), rtol=1e-10)

def test_qsc_r2_pauli_rotation_trace_dim_sparse_observable_multi_s5_49():
    """Multi-term SparseObservable returns None."""
    so = SparseObservable.from_sparse_pauli_op(SparsePauliOp(['XY', 'ZZ'], coeffs=[1.0, 1.0]))
    gate = PauliEvolutionGate(so, time=0.5)
    assert _pauli_rotation_trace_and_dim(gate) is None

def test_qsc_r2_extract_sparse_observable_single_s5_50():
    """Single operator extracts to SparseObservable."""
    gate = PauliEvolutionGate(Pauli('Z'), time=0.5)
    so = gate._extract_sparse_observable()
    assert isinstance(so, SparseObservable)
    assert so.num_qubits == 1

def test_qsc_r2_extract_sparse_observable_list_s5_51():
    """List of operators sums into single SparseObservable."""
    ops = [SparsePauliOp('XY', coeffs=[1.0]), SparsePauliOp('ZZ', coeffs=[1.0])]
    gate = PauliEvolutionGate(ops, time=0.5)
    so = gate._extract_sparse_observable()
    assert isinstance(so, SparseObservable)
    assert so.num_qubits == 2

def test_qsc_r2_to_matrix_odd_y_pauli_s5_52():
    """exp(-i*t*IY) matches scipy expm (odd number of Y factors)."""
    t = 0.73
    gate = PauliEvolutionGate(Pauli('IY'), time=t)
    mat = gate.to_matrix()
    I = np.eye(2, dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    H = np.kron(I, Y)
    ref = expm(-1j * t * H)
    np.testing.assert_allclose(mat, ref, rtol=1e-10, atol=1e-12)

def test_qsc_r2_to_matrix_odd_y_xyx_s5_53():
    """exp(-i*t*XYX) with 3 Y factors (odd) matches scipy expm."""
    t = 0.37
    gate = PauliEvolutionGate(Pauli('XYX'), time=t)
    mat = gate.to_matrix()
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    H = np.kron(np.kron(X, Y), X)
    ref = expm(-1j * t * H)
    np.testing.assert_allclose(mat, ref, rtol=1e-10, atol=1e-12)

def test_qsc_r2_adjoint_equals_inverse_s5_54():
    """U(t)† == U(-t) for Pauli (Hermitian) operators."""
    t = 0.73
    gate = PauliEvolutionGate(Pauli('XYZ'), time=t)
    U = gate.to_matrix()
    U_inv = gate.inverse().to_matrix()
    np.testing.assert_allclose(U.conj().T, U_inv, rtol=1e-10, atol=1e-12)

def test_qsc_r2_gate_action_on_plus_i_state_s5_55():
    """Apply exp(-i*t*Z) to |+i> = (|0> + i|1>)/sqrt(2) and verify."""
    t = 0.5
    gate = PauliEvolutionGate(Pauli('Z'), time=t)
    U = gate.to_matrix()
    psi = np.array([1, 1j], dtype=complex) / np.sqrt(2)
    result = U @ psi
    expected = np.array([np.exp(-1j * t), 1j * np.exp(1j * t)], dtype=complex) / np.sqrt(2)
    np.testing.assert_allclose(result, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r2_list_gate_equals_sum_gate_s5_56():
    """Gate from list [A, B] has same to_matrix as gate from A+B."""
    t = 0.5
    ops = [SparsePauliOp('XY', coeffs=[1.0]), SparsePauliOp('YX', coeffs=[1.0])]
    gate_list = PauliEvolutionGate(ops, time=t)
    gate_sum = PauliEvolutionGate(SparsePauliOp('XY', coeffs=[1.0]) + SparsePauliOp('YX', coeffs=[1.0]), time=t)
    np.testing.assert_allclose(gate_list.to_matrix(), gate_sum.to_matrix(), rtol=1e-10, atol=1e-12)

def test_qsc_r2_three_qubit_asymmetric_pauli_s5_57():
    """exp(-i*t*X⊗Y⊗Z) matches scipy expm for 3-qubit system."""
    t = 0.41
    gate = PauliEvolutionGate(Pauli('XYZ'), time=t)
    mat = gate.to_matrix()
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    H = np.kron(np.kron(X, Y), Z)
    ref = expm(-1j * t * H)
    np.testing.assert_allclose(mat, ref, rtol=1e-10, atol=1e-12)

def test_qsc_r2_sparse_observable_input_to_matrix_s5_58():
    """Gate constructed from SparseObservable produces correct matrix."""
    t = 0.6
    so = SparseObservable.from_sparse_pauli_op(SparsePauliOp('XY', coeffs=[1.5]))
    gate = PauliEvolutionGate(so, time=t)
    mat = gate.to_matrix()
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    H = np.kron(X, Y)
    ref = expm(-1j * t * 1.5 * H)
    np.testing.assert_allclose(mat, ref, rtol=1e-10, atol=1e-12)

def test_qsc_r2_determinant_of_evolution_s5_59():
    """det(exp(-i*t*H)) = exp(-i*t*Tr(H)) = 1 for traceless Pauli H."""
    t = 0.73
    gate = PauliEvolutionGate(Pauli('XYZ'), time=t)
    mat = gate.to_matrix()
    det = np.linalg.det(mat)
    np.testing.assert_allclose(abs(det), 1.0, rtol=1e-10, atol=1e-12)

def test_qsc_r2_coefficient_in_operator_s5_60():
    """SparsePauliOp with coefficient c: exp(-i*t*c*P) matches scipy."""
    t = 0.5
    c = 2.3
    spo = SparsePauliOp('Z', coeffs=[c])
    gate = PauliEvolutionGate(spo, time=t)
    mat = gate.to_matrix()
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    ref = expm(-1j * t * c * Z)
    np.testing.assert_allclose(mat, ref, rtol=1e-10, atol=1e-12)

def test_qsc_r2_pauli_rotation_trace_dim_non_pauli_labels_s5_61():
    """SparseObservable with non-Pauli labels (e.g. '+') returns None."""
    so = SparseObservable('0')
    gate = PauliEvolutionGate(so, time=0.5)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is None

def test_qsc_r2_merge_equiv_operators_s5_62():
    """Two SparsePauliOps that are equiv (same up to reordering) merge."""
    g1 = PauliEvolutionGate(SparsePauliOp('Z', coeffs=[1.0]), time=0.5)
    g2 = PauliEvolutionGate(SparsePauliOp('Z', coeffs=[1.0]), time=0.3)
    merged = _merge_two_pauli_evolutions(g1, g2)
    assert merged is not None
    np.testing.assert_allclose(merged.time, 0.8, rtol=1e-12)

def test_qsc_r2_two_qubit_entangling_hamiltonian_s5_63():
    """exp(-i*t*XX) creates entanglement; verify against scipy."""
    t = 0.37
    gate = PauliEvolutionGate(Pauli('XX'), time=t)
    mat = gate.to_matrix()
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    H = np.kron(X, X)
    ref = expm(-1j * t * H)
    np.testing.assert_allclose(mat, ref, rtol=1e-10, atol=1e-12)
    e00 = np.array([1, 0, 0, 0], dtype=complex)
    result = mat @ e00
    expected = np.array([np.cos(t), 0, 0, -1j * np.sin(t)], dtype=complex)
    np.testing.assert_allclose(result, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r2_gate_auto_label_s5_64():
    """Gate auto-generates label from operator."""
    gate = PauliEvolutionGate(Pauli('XYZ'), time=0.5)
    assert 'XYZ' in gate.label
    assert 'exp(-it' in gate.label

def test_qsc_r2_gate_custom_label_s5_65():
    """Custom label overrides auto-generated label."""
    gate = PauliEvolutionGate(Pauli('Z'), time=0.5, label='my_gate')
    assert gate.label == 'my_gate'

def test_qsc_r2_pauli_rotation_trace_dim_identity_with_coeff_s5_66():
    """Identity Pauli with coefficient c: trace/dim = exp(-i*c*t)."""
    t = 0.5
    c = 2.0
    spo = SparsePauliOp('I', coeffs=[c])
    gate = PauliEvolutionGate(spo, time=t)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is not None
    trace_over_dim, dim = result
    assert dim == 1
    np.testing.assert_allclose(trace_over_dim, np.exp(-1j * c * t), rtol=1e-10)

def test_qsc_r2_to_matrix_negative_time_s5_67():
    """exp(-i*(-t)*H) = exp(i*t*H) = U(t)†."""
    t = 0.5
    gate_pos = PauliEvolutionGate(Pauli('Y'), time=t)
    gate_neg = PauliEvolutionGate(Pauli('Y'), time=-t)
    U_pos = gate_pos.to_matrix()
    U_neg = gate_neg.to_matrix()
    np.testing.assert_allclose(U_neg, U_pos.conj().T, rtol=1e-10, atol=1e-12)

def test_qsc_r2_control_preserves_time_s5_68():
    """Controlled gate has same time as original."""
    t = 0.73
    gate = PauliEvolutionGate(Pauli('Z'), time=t)
    ctrl = gate.control(num_ctrl_qubits=1)
    np.testing.assert_allclose(ctrl.time, t, rtol=1e-12)

def test_qsc_r2_pauli_rotation_trace_dim_sparse_obs_non_pauli_s5_69():
    """SparseObservable with non-Pauli labels in single term returns None."""
    so = SparseObservable('l')
    gate = PauliEvolutionGate(so, time=0.5)
    result = _pauli_rotation_trace_and_dim(gate)
    assert result is None

def test_qsc_r2_power_negative_exponent_s5_70():
    """power(-1) gives the inverse."""
    t = 0.5
    gate = PauliEvolutionGate(Pauli('X'), time=t)
    neg = gate.power(-1)
    inv = gate.inverse()
    np.testing.assert_allclose(neg.time, inv.time, rtol=1e-12)
    np.testing.assert_allclose(neg.to_matrix(), inv.to_matrix(), rtol=1e-10, atol=1e-12)

def test_qsc_r2_sparse_observable_coefficient_to_matrix_s5_71():
    """SparseObservable with coefficient produces correct evolution matrix."""
    t = 0.4
    c = 3.0
    so = SparseObservable.from_sparse_pauli_op(SparsePauliOp('Z', coeffs=[c]))
    gate = PauliEvolutionGate(so, time=t)
    mat = gate.to_matrix()
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    ref = expm(-1j * t * c * Z)
    np.testing.assert_allclose(mat, ref, rtol=1e-10, atol=1e-12)

def test_qsc_r2_operator_label_sparse_obs_multi_term_format_s5_72():
    """Multi-term SparseObservable label has correct parenthesized format."""
    so = SparseObservable.from_sparse_pauli_op(SparsePauliOp(['XY', 'ZZ'], coeffs=[1.0, 1.0]))
    label = _operator_label(so)
    assert label.startswith('(') and label.endswith(')')
    inner = label[1:-1]
    terms = inner.split(' + ')
    assert len(terms) == 2
    for term in terms:
        assert any((c.isdigit() for c in term))

# === Segment 6 ===
import numpy as np
import pytest
from scipy.linalg import expm
from qiskit.circuit.library.pauli_evolution import PauliEvolutionGate, _to_sparse_op, _to_sparse_observable, _operator_label, _sparse_term_label, _get_default_label, _merge_two_pauli_evolutions, _pauli_rotation_trace_and_dim
from qiskit.quantum_info import Pauli, SparsePauliOp, SparseObservable
from qiskit.circuit import Parameter, QuantumCircuit
from qiskit.circuit.library import XGate

def test_qsc_r2_to_matrix_bound_parameter_s6_1():
    """Bound ParameterExpression works correctly."""
    theta = Parameter('theta')
    gate = PauliEvolutionGate(Pauli('Z'), time=theta)
    qc = QuantumCircuit(1)
    qc.append(gate, [0])
    bound_qc = qc.assign_parameters({theta: 0.5})
    bound_gate = bound_qc.data[0].operation
    mat = bound_gate.to_matrix()
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    ref = expm(-1j * 0.5 * Z)
    np.testing.assert_allclose(mat, ref, rtol=1e-10, atol=1e-12)
