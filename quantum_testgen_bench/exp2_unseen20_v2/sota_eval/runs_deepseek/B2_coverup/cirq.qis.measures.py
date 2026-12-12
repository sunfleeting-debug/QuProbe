# === Segment 0 ===
import numpy as np
import pytest
import cirq
from cirq.qis.measures import von_neumann_entropy
from cirq.qis.states import QuantumState, quantum_state

def test_von_neumann_entropy_quantum_state_density_matrix_s0_1():
    rho = np.array([[0.5, 0.0], [0.0, 0.5]])
    qstate = QuantumState(data=rho, qid_shape=(2,), dtype=rho.dtype)
    assert qstate._is_density_matrix()
    result = von_neumann_entropy(qstate)
    assert np.isclose(result, 1.0)

def test_von_neumann_entropy_ndarray_density_matrix_no_qid_shape_s0_2():
    rho = np.array([[1.0, 0.0], [0.0, 0.0]])
    result = von_neumann_entropy(rho)
    assert np.isclose(result, 0.0)

def test_von_neumann_entropy_ndarray_density_matrix_with_qid_shape_s0_3():
    rho = np.array([[0.5, 0.0], [0.0, 0.5]])
    result = von_neumann_entropy(rho, qid_shape=(2,))
    assert np.isclose(result, 1.0)

def test_von_neumann_entropy_ndarray_density_matrix_no_validate_s0_4():
    rho = np.array([[0.5, 0.0], [0.0, 0.5]])
    result = von_neumann_entropy(rho, validate=False)
    assert np.isclose(result, 1.0)

def test_von_neumann_entropy_pure_state_tensor_s0_5():
    state = np.array([1.0, 0.0], dtype=np.complex64)
    result = von_neumann_entropy(state, qid_shape=(2,))
    assert result == 0.0

def test_von_neumann_entropy_pure_state_tensor_no_validate_s0_6():
    state = np.array([1.0, 0.0], dtype=np.complex64)
    result = von_neumann_entropy(state, qid_shape=(2,), validate=False)
    assert result == 0.0

def test_von_neumann_entropy_invalid_state_raises_s0_7():
    bad = np.array([1.0, 1.0, 1.0], dtype=np.complex64)
    with pytest.raises(ValueError):
        von_neumann_entropy(bad, qid_shape=(2,))

# === Segment 1 ===
import numpy as np
import pytest
import cirq
from cirq.qis.measures import entanglement_fidelity

def test_entanglement_fidelity_identity_channel_s1_1():
    """Identity channel has entanglement fidelity 1."""
    op = cirq.I
    assert entanglement_fidelity(op) == pytest.approx(1.0)

def test_entanglement_fidelity_depolarizing_channel_s1_2():
    """Depolarizing channel on one qubit: only the identity Kraus op is traceless-free."""
    p = 0.25
    op = cirq.DepolarizingChannel(p, n_qubits=1)
    expected = 1.0 - p
    assert entanglement_fidelity(op) == pytest.approx(expected)

def test_entanglement_fidelity_two_qubit_depolarizing_s1_3():
    """Two-qubit depolarizing channel exercises the 4**n_qubits denominator."""
    p = 0.3
    op = cirq.DepolarizingChannel(p, n_qubits=2)
    expected = 1.0 - p
    assert entanglement_fidelity(op) == pytest.approx(expected)

def test_entanglement_fidelity_custom_kraus_channel_s1_4():
    """A custom Kraus channel exercises the loop over multiple Kraus operators."""
    kraus_ops = [np.array([[1.0, 0.0], [0.0, 1.0]]) / np.sqrt(2), np.array([[1.0, 0.0], [0.0, -1.0]]) / np.sqrt(2)]
    op = cirq.KrausChannel(kraus_ops, validate=True)
    assert entanglement_fidelity(op) == pytest.approx(0.5)

def test_entanglement_fidelity_returns_float_s1_5():
    """Return type is a plain Python float."""
    result = entanglement_fidelity(cirq.I)
    assert isinstance(result, float)

# === Segment 2 ===
import numpy as np
import pytest
import cirq

def test_state_tensor_conversion_ndim_gt_2_s2_1():
    state1 = np.zeros((2, 2, 2), dtype=np.complex128)
    state1[0, 0, 0] = 1.0
    state2 = np.zeros((2, 2, 2), dtype=np.complex128)
    state2[0, 0, 0] = 1.0
    s1, s2 = cirq.qis.measures._numpy_arrays_to_state_vectors_or_density_matrices(state1, state2, qid_shape=(2, 2, 2), validate=True, atol=1e-08)
    assert s1.shape == (8,)
    assert s2.shape == (8,)

def test_state_tensor_conversion_ndim_2_non_square_s2_2():
    state1 = np.zeros((2, 4), dtype=np.complex128)
    state1[0, 0] = 1.0
    state2 = np.zeros((2, 4), dtype=np.complex128)
    state2[0, 0] = 1.0
    s1, s2 = cirq.qis.measures._numpy_arrays_to_state_vectors_or_density_matrices(state1, state2, qid_shape=(8,), validate=True, atol=1e-08)
    assert s1.shape == (8,)
    assert s2.shape == (8,)

def test_ambiguous_qid_shape_raises_s2_3():
    state1 = np.eye(2, dtype=np.complex128)
    state2 = np.eye(2, dtype=np.complex128)
    with pytest.raises(ValueError, match='ambiguous'):
        cirq.qis.measures._numpy_arrays_to_state_vectors_or_density_matrices(state1, state2, qid_shape=None, validate=True, atol=1e-08)

def test_square_matrices_matching_qid_shape_are_state_tensors_s2_4():
    state1 = np.zeros((2, 2), dtype=np.complex128)
    state1[0, 0] = 1.0
    state2 = np.zeros((2, 2), dtype=np.complex128)
    state2[0, 0] = 1.0
    s1, s2 = cirq.qis.measures._numpy_arrays_to_state_vectors_or_density_matrices(state1, state2, qid_shape=(2, 2), validate=True, atol=1e-08)
    assert s1.shape == (4,)
    assert s2.shape == (4,)

def test_state1_tensor_state2_density_matrix_s2_5():
    state1 = np.zeros((2, 2), dtype=np.complex128)
    state1[0, 0] = 1.0
    state2 = np.eye(4, dtype=np.complex128) / 4.0
    s1, s2 = cirq.qis.measures._numpy_arrays_to_state_vectors_or_density_matrices(state1, state2, qid_shape=(4,), validate=True, atol=1e-08)
    assert s1.shape == (4,)
    assert s2.shape == (4, 4)

def test_state1_density_matrix_state2_tensor_s2_6():
    state1 = np.eye(4, dtype=np.complex128) / 4.0
    state2 = np.zeros((2, 2), dtype=np.complex128)
    state2[0, 0] = 1.0
    s1, s2 = cirq.qis.measures._numpy_arrays_to_state_vectors_or_density_matrices(state1, state2, qid_shape=(4,), validate=True, atol=1e-08)
    assert s1.shape == (4, 4)
    assert s2.shape == (4,)

def test_state1_tensor_state2_vector_s2_7():
    state1 = np.zeros((2, 2), dtype=np.complex128)
    state1[0, 0] = 1.0
    state2 = np.zeros(4, dtype=np.complex128)
    state2[0] = 1.0
    s1, s2 = cirq.qis.measures._numpy_arrays_to_state_vectors_or_density_matrices(state1, state2, qid_shape=(4,), validate=True, atol=1e-08)
    assert s1.shape == (4,)
    assert s2.shape == (4,)

def test_state1_vector_state2_tensor_s2_8():
    state1 = np.zeros(4, dtype=np.complex128)
    state1[0] = 1.0
    state2 = np.zeros((2, 2), dtype=np.complex128)
    state2[0, 0] = 1.0
    s1, s2 = cirq.qis.measures._numpy_arrays_to_state_vectors_or_density_matrices(state1, state2, qid_shape=(4,), validate=True, atol=1e-08)
    assert s1.shape == (4,)
    assert s2.shape == (4,)

def test_mismatched_dimensions_raises_s2_9():
    state1 = np.zeros(2, dtype=np.complex128)
    state1[0] = 1.0
    state2 = np.zeros(4, dtype=np.complex128)
    state2[0] = 1.0
    with pytest.raises(ValueError, match='Mismatched dimensions'):
        cirq.qis.measures._numpy_arrays_to_state_vectors_or_density_matrices(state1, state2, qid_shape=None, validate=True, atol=1e-08)

def test_invalid_dimension_for_qid_shape_raises_s2_10():
    state1 = np.zeros(2, dtype=np.complex128)
    state1[0] = 1.0
    state2 = np.zeros(2, dtype=np.complex128)
    state2[0] = 1.0
    with pytest.raises(ValueError, match='Invalid state dimension'):
        cirq.qis.measures._numpy_arrays_to_state_vectors_or_density_matrices(state1, state2, qid_shape=(4,), validate=True, atol=1e-08)

def test_validate_false_skips_validation_s2_11():
    state1 = np.zeros(2, dtype=np.complex128)
    state1[0] = 1.0
    state2 = np.zeros(2, dtype=np.complex128)
    state2[0] = 1.0
    s1, s2 = cirq.qis.measures._numpy_arrays_to_state_vectors_or_density_matrices(state1, state2, qid_shape=None, validate=False, atol=1e-08)
    assert s1.shape == (2,)
    assert s2.shape == (2,)

# === Segment 3 ===
import numpy as np
import pytest
import cirq

def test_state1_tensor_state2_vector_branch_191_s3_1():
    state1 = np.zeros((2, 2), dtype=np.complex128)
    state1[0, 0] = 1.0
    state2 = np.zeros(4, dtype=np.complex128)
    state2[0] = 1.0
    s1, s2 = cirq.qis.measures._numpy_arrays_to_state_vectors_or_density_matrices(state1, state2, qid_shape=(4,), validate=True, atol=1e-08)
    assert s1.shape == (4,)
    assert s2.shape == (4,)

def test_state1_vector_state2_tensor_branch_198_s3_2():
    state1 = np.zeros(4, dtype=np.complex128)
    state1[0] = 1.0
    state2 = np.zeros((2, 2), dtype=np.complex128)
    state2[0, 0] = 1.0
    s1, s2 = cirq.qis.measures._numpy_arrays_to_state_vectors_or_density_matrices(state1, state2, qid_shape=(4,), validate=True, atol=1e-08)
    assert s1.shape == (4,)
    assert s2.shape == (4,)

def test_validate_true_qid_shape_none_branch_206_207_s3_3():
    state1 = np.zeros(2, dtype=np.complex128)
    state1[0] = 1.0
    state2 = np.zeros(2, dtype=np.complex128)
    state2[0] = 1.0
    s1, s2 = cirq.qis.measures._numpy_arrays_to_state_vectors_or_density_matrices(state1, state2, qid_shape=None, validate=True, atol=1e-08)
    assert s1.shape == (2,)
    assert s2.shape == (2,)

def test_validate_true_qid_shape_given_branch_218_s3_4():
    state1 = np.zeros(4, dtype=np.complex128)
    state1[0] = 1.0
    state2 = np.zeros(4, dtype=np.complex128)
    state2[0] = 1.0
    s1, s2 = cirq.qis.measures._numpy_arrays_to_state_vectors_or_density_matrices(state1, state2, qid_shape=(2, 2), validate=True, atol=1e-08)
    assert s1.shape == (4,)
    assert s2.shape == (4,)

def test_validate_density_matrix_branch_226_227_s3_5():
    state1 = np.eye(2, dtype=np.complex128) / 2.0
    state2 = np.eye(2, dtype=np.complex128) / 2.0
    s1, s2 = cirq.qis.measures._numpy_arrays_to_state_vectors_or_density_matrices(state1, state2, qid_shape=(2,), validate=True, atol=1e-08)
    assert s1.shape == (2, 2)
    assert s2.shape == (2, 2)

def test_validate_normalized_state_vector_branch_229_s3_6():
    state1 = np.zeros(2, dtype=np.complex128)
    state1[0] = 1.0
    state2 = np.zeros(2, dtype=np.complex128)
    state2[0] = 1.0
    s1, s2 = cirq.qis.measures._numpy_arrays_to_state_vectors_or_density_matrices(state1, state2, qid_shape=(2,), validate=True, atol=1e-08)
    assert s1.shape == (2,)
    assert s2.shape == (2,)

def test_validate_false_branch_206_s3_7():
    state1 = np.zeros(2, dtype=np.complex128)
    state1[0] = 1.0
    state2 = np.zeros(2, dtype=np.complex128)
    state2[0] = 1.0
    s1, s2 = cirq.qis.measures._numpy_arrays_to_state_vectors_or_density_matrices(state1, state2, qid_shape=None, validate=False, atol=1e-08)
    assert s1.shape == (2,)
    assert s2.shape == (2,)

# === Segment 4 ===
import numpy as np
import pytest
from cirq.qis.measures import _fidelity_state_vectors_or_density_matrices

def test_fidelity_both_state_vectors_s4_1():
    """Covers lines 235-237: both inputs are state vectors."""
    state1 = np.array([1.0, 0.0], dtype=np.complex128)
    state2 = np.array([1.0, 0.0], dtype=np.complex128)
    result = _fidelity_state_vectors_or_density_matrices(state1, state2)
    assert np.isclose(result, 1.0)
    state3 = np.array([0.0, 1.0], dtype=np.complex128)
    assert np.isclose(_fidelity_state_vectors_or_density_matrices(state1, state3), 0.0)
    plus = np.array([1.0, 1.0], dtype=np.complex128) / np.sqrt(2)
    assert np.isclose(_fidelity_state_vectors_or_density_matrices(state1, plus), 0.5)

def test_fidelity_state_vector_and_density_matrix_s4_2():
    """Covers lines 238-240: state1 is a vector, state2 is a density matrix."""
    state1 = np.array([1.0, 0.0], dtype=np.complex128)
    density2 = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
    result = _fidelity_state_vectors_or_density_matrices(state1, density2)
    assert np.isclose(result, 1.0)
    density_orth = np.array([[0.0, 0.0], [0.0, 1.0]], dtype=np.complex128)
    assert np.isclose(_fidelity_state_vectors_or_density_matrices(state1, density_orth), 0.0)
    plus = np.array([1.0, 1.0], dtype=np.complex128) / np.sqrt(2)
    assert np.isclose(_fidelity_state_vectors_or_density_matrices(plus, density2), 0.5)

def test_fidelity_density_matrix_and_state_vector_s4_3():
    """Covers lines 241-243: state1 is a density matrix, state2 is a vector."""
    density1 = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
    state2 = np.array([1.0, 0.0], dtype=np.complex128)
    result = _fidelity_state_vectors_or_density_matrices(density1, state2)
    assert np.isclose(result, 1.0)
    density_orth = np.array([[0.0, 0.0], [0.0, 1.0]], dtype=np.complex128)
    assert np.isclose(_fidelity_state_vectors_or_density_matrices(density_orth, state2), 0.0)
    plus = np.array([1.0, 1.0], dtype=np.complex128) / np.sqrt(2)
    assert np.isclose(_fidelity_state_vectors_or_density_matrices(density1, plus), 0.5)

def test_fidelity_both_density_matrices_s4_4():
    """Covers lines 244-248: both inputs are density matrices (SVD-based path)."""
    density1 = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
    density2 = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
    result = _fidelity_state_vectors_or_density_matrices(density1, density2)
    assert np.isclose(result, 1.0)
    density_orth = np.array([[0.0, 0.0], [0.0, 1.0]], dtype=np.complex128)
    assert np.isclose(_fidelity_state_vectors_or_density_matrices(density1, density_orth), 0.0)
    mixed = np.eye(2, dtype=np.complex128) / 2
    assert np.isclose(_fidelity_state_vectors_or_density_matrices(mixed, density1), 0.5)
    assert np.isclose(_fidelity_state_vectors_or_density_matrices(mixed, mixed), 1.0)
    theta = 0.3
    psi = np.array([np.cos(theta), np.sin(theta)], dtype=np.complex128)
    rho = np.outer(psi, np.conjugate(psi))
    assert np.isclose(_fidelity_state_vectors_or_density_matrices(rho, rho), 1.0)
    assert np.isclose(_fidelity_state_vectors_or_density_matrices(rho, density1), np.cos(theta) ** 2)

def test_fidelity_invalid_dimensions_raises_s4_5():
    """Covers line 250: the fall-through ValueError for invalid ndim."""
    state1 = np.zeros((2, 2, 2), dtype=np.complex128)
    state2 = np.zeros((2, 2, 2), dtype=np.complex128)
    with pytest.raises(ValueError, match='one- or two-dimensional'):
        _fidelity_state_vectors_or_density_matrices(state1, state2)
    valid = np.array([1.0, 0.0], dtype=np.complex128)
    with pytest.raises(ValueError, match='one- or two-dimensional'):
        _fidelity_state_vectors_or_density_matrices(valid, state2)

# === Segment 5 ===
import numpy as np
import pytest
import cirq

def test_validate_int_state_negative_s5_1():
    with pytest.raises(ValueError, match='must be non-negative'):
        cirq.qis.measures._validate_int_state(-1, None)

def test_validate_int_state_negative_with_shape_s5_2():
    with pytest.raises(ValueError, match='must be non-negative'):
        cirq.qis.measures._validate_int_state(-5, (2, 3))

def test_validate_int_state_out_of_range_s5_3():
    with pytest.raises(ValueError, match='maximum computational basis state'):
        cirq.qis.measures._validate_int_state(6, (2, 3))

def test_validate_int_state_valid_s5_4():
    cirq.qis.measures._validate_int_state(0, None)
    cirq.qis.measures._validate_int_state(5, (2, 3))
    cirq.qis.measures._validate_int_state(0, (2, 3))

# === Segment 6 ===
import numpy as np
import pytest
import cirq
from cirq.qis import measures

def test_validate_product_state_raises_on_mismatched_qid_shape_s6_1():
    """Cover lines 64-65: qid_shape is not None and != (2,) * len(state)."""
    state = cirq.KET_ZERO(cirq.LineQubit(0)) * cirq.KET_ZERO(cirq.LineQubit(1))
    assert len(state) == 2
    with pytest.raises(ValueError, match='Invalid state for given qid shape'):
        measures._validate_product_state(state, (3, 3))
    single = cirq.KET_ZERO(cirq.LineQubit(0))
    with pytest.raises(ValueError, match='Invalid state for given qid shape'):
        measures._validate_product_state(single, (2, 2))

def test_validate_product_state_accepts_matching_and_none_s6_2():
    """Ensure the non-raising branches still behave correctly."""
    state = cirq.KET_ZERO(cirq.LineQubit(0)) * cirq.KET_ZERO(cirq.LineQubit(1))
    assert measures._validate_product_state(state, None) is None
    assert measures._validate_product_state(state, (2, 2)) is None

def test_validate_product_state_via_public_api_s6_3():
    """Exercise the same branch through a public entry point if available."""
    state = cirq.KET_ZERO(cirq.LineQubit(0)) * cirq.KET_ZERO(cirq.LineQubit(1))
    with pytest.raises(ValueError):
        cirq.quantum_state(state, qid_shape=(3, 3))

# === Segment 7 ===
import numpy as np
import pytest
from cirq.qis.measures import _sqrt_positive_semidefinite_matrix

def test_sqrt_positive_semidefinite_matrix_identity_s7_1():
    mat = np.eye(3)
    result = _sqrt_positive_semidefinite_matrix(mat)
    np.testing.assert_allclose(result, np.eye(3), atol=1e-08)
    np.testing.assert_allclose(result @ result, mat, atol=1e-08)

def test_sqrt_positive_semidefinite_matrix_diagonal_s7_2():
    mat = np.diag([4.0, 9.0, 16.0])
    result = _sqrt_positive_semidefinite_matrix(mat)
    np.testing.assert_allclose(result, np.diag([2.0, 3.0, 4.0]), atol=1e-08)
    np.testing.assert_allclose(result @ result, mat, atol=1e-08)

def test_sqrt_positive_semidefinite_matrix_general_s7_3():
    rng = np.random.RandomState(0)
    a = rng.randn(4, 4) + 1j * rng.randn(4, 4)
    mat = a @ a.conj().T
    result = _sqrt_positive_semidefinite_matrix(mat)
    np.testing.assert_allclose(result @ result, mat, atol=1e-06)
    np.testing.assert_allclose(result, result.conj().T, atol=1e-06)

def test_sqrt_positive_semidefinite_matrix_singular_s7_4():
    v = np.array([1.0, 1.0, 0.0])
    mat = np.outer(v, v)
    result = _sqrt_positive_semidefinite_matrix(mat)
    np.testing.assert_allclose(result @ result, mat, atol=1e-08)
    np.testing.assert_allclose(result, result.conj().T, atol=1e-08)

# === Segment 8 ===
import numpy as np
import pytest
import cirq
from cirq.qis import measures

def test_fidelity_two_ints_valid_s8_1():
    assert measures.fidelity(0, 0) == 1.0
    assert measures.fidelity(1, 0) == 0.0
    assert measures.fidelity(3, 3, qid_shape=(4,)) == 1.0

def test_fidelity_two_ints_validate_false_s8_2():
    assert measures.fidelity(0, 0, validate=False) == 1.0
    assert measures.fidelity(5, 5, validate=False) == 1.0

def test_fidelity_two_ints_invalid_negative_s8_3():
    with pytest.raises(ValueError, match='must be non-negative'):
        measures.fidelity(-1, 0)

def test_fidelity_two_ints_invalid_too_large_s8_4():
    with pytest.raises(ValueError, match='maximum computational basis state'):
        measures.fidelity(4, 0, qid_shape=(4,))

def test_fidelity_two_product_states_s8_5():
    q0, q1 = cirq.LineQubit.range(2)
    s1 = cirq.KET_ZERO(q0) * cirq.KET_ZERO(q1)
    s2 = cirq.KET_ZERO(q0) * cirq.KET_ZERO(q1)
    assert measures.fidelity(s1, s2) == pytest.approx(1.0)
    s3 = cirq.KET_ONE(q0) * cirq.KET_ZERO(q1)
    assert measures.fidelity(s1, s3) == pytest.approx(0.0)

def test_fidelity_two_product_states_mismatched_length_s8_6():
    q0, q1 = cirq.LineQubit.range(2)
    s1 = cirq.KET_ZERO(q0)
    s2 = cirq.KET_ZERO(q0) * cirq.KET_ZERO(q1)
    with pytest.raises(ValueError, match='Mismatched number of qubits'):
        measures.fidelity(s1, s2)

def test_fidelity_two_product_states_validate_false_s8_7():
    q0 = cirq.LineQubit(0)
    s1 = cirq.KET_ZERO(q0)
    s2 = cirq.KET_ZERO(q0)
    assert measures.fidelity(s1, s2, validate=False) == pytest.approx(1.0)

def test_fidelity_two_product_states_invalid_qid_shape_s8_8():
    q0 = cirq.LineQubit(0)
    s1 = cirq.KET_ZERO(q0)
    s2 = cirq.KET_ZERO(q0)
    with pytest.raises(ValueError, match='Invalid state for given qid shape'):
        measures.fidelity(s1, s2, qid_shape=(3,))

def test_fidelity_two_numpy_arrays_state_vectors_s8_9():
    a = np.array([1.0, 0.0], dtype=np.complex128)
    b = np.array([1.0, 0.0], dtype=np.complex128)
    assert measures.fidelity(a, b) == pytest.approx(1.0)
    c = np.array([0.0, 1.0], dtype=np.complex128)
    assert measures.fidelity(a, c) == pytest.approx(0.0)

def test_fidelity_two_numpy_arrays_density_matrices_s8_10():
    rho = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
    sigma = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
    assert measures.fidelity(rho, sigma, qid_shape=(2,)) == pytest.approx(1.0)

def test_fidelity_numpy_array_and_state_vector_mixed_s8_11():
    rho = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
    v = np.array([1.0, 0.0], dtype=np.complex128)
    assert measures.fidelity(rho, v, qid_shape=(2,)) == pytest.approx(1.0)
    assert measures.fidelity(v, rho, qid_shape=(2,)) == pytest.approx(1.0)

def test_fidelity_general_case_infer_qid_shape_s8_12():
    q0 = cirq.LineQubit(0)
    s1 = cirq.KET_ZERO(q0)
    s2 = cirq.KET_ZERO(q0)
    tensor1 = np.zeros((2, 2), dtype=np.complex128)
    tensor1[0, 0] = 1.0
    tensor2 = np.zeros((2, 2), dtype=np.complex128)
    tensor2[0, 0] = 1.0
    tensor1 = tensor1.reshape(2, 2, 1)
    tensor2 = tensor2.reshape(2, 2, 1)
    assert measures.fidelity(tensor1, tensor2, qid_shape=(2, 2)) == pytest.approx(1.0)

def test_fidelity_general_case_explicit_qid_shape_s8_13():
    q0 = cirq.LineQubit(0)
    s1 = cirq.KET_ZERO(q0)
    s2 = cirq.KET_ZERO(q0)
    qs1 = cirq.quantum_state(s1)
    qs2 = cirq.quantum_state(s2)
    assert measures.fidelity(qs1, qs2, qid_shape=(2,)) == pytest.approx(1.0)

def test_fidelity_general_case_infer_failure_s8_14():

    class Weird:
        pass
    with pytest.raises(ValueError, match='Failed to infer the qid shape'):
        measures.fidelity(Weird(), Weird())

def test_fidelity_general_case_infer_success_s8_15():
    q0 = cirq.LineQubit(0)
    qs1 = cirq.quantum_state(cirq.KET_ZERO(q0))
    qs2 = cirq.quantum_state(cirq.KET_ZERO(q0))
    assert measures.fidelity(qs1, qs2) == pytest.approx(1.0)
