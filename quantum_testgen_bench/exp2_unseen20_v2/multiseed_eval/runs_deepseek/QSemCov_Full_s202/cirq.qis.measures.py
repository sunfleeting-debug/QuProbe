# === Segment 0 ===
import numpy as np
import pytest
import cirq
from cirq.qis.measures import fidelity, von_neumann_entropy, entanglement_fidelity, _sqrt_positive_semidefinite_matrix, _validate_int_state, _validate_product_state, _fidelity_state_vectors_or_density_matrices, _numpy_arrays_to_state_vectors_or_density_matrices

def test_fidelity_int_states_equal_and_unequal_s0_1():
    assert fidelity(0, 0) == 1.0
    assert fidelity(1, 1) == 1.0
    assert fidelity(0, 1) == 0.0
    assert fidelity(3, 2) == 0.0

def test_fidelity_int_states_with_qid_shape_s0_2():
    assert fidelity(0, 0, qid_shape=(2, 2)) == 1.0
    assert fidelity(3, 3, qid_shape=(2, 2)) == 1.0
    assert fidelity(0, 3, qid_shape=(2, 2)) == 0.0

def test_fidelity_int_state_invalid_negative_s0_3():
    with pytest.raises(ValueError, match='non-negative'):
        fidelity(-1, 0)

def test_fidelity_int_state_out_of_range_s0_4():
    with pytest.raises(ValueError, match='maximum computational basis state'):
        fidelity(4, 0, qid_shape=(2, 2))

def test_fidelity_state_vectors_identical_s0_5():
    v = np.array([1, 0], dtype=np.complex128)
    assert fidelity(v, v) == pytest.approx(1.0)

def test_fidelity_state_vectors_orthogonal_s0_6():
    v1 = np.array([1, 0], dtype=np.complex128)
    v2 = np.array([0, 1], dtype=np.complex128)
    assert fidelity(v1, v2) == pytest.approx(0.0)

def test_fidelity_state_vectors_superposition_s0_7():
    v1 = np.array([1, 0], dtype=np.complex128)
    v2 = np.array([1, 1], dtype=np.complex128) / np.sqrt(2)
    assert fidelity(v1, v2) == pytest.approx(0.5)

def test_fidelity_state_vectors_global_phase_invariant_s0_8():
    v1 = np.array([1, 0], dtype=np.complex128)
    v2 = np.array([1j, 0], dtype=np.complex128)
    assert fidelity(v1, v2) == pytest.approx(1.0)

def test_fidelity_state_vectors_2qubit_s0_9():
    v1 = np.array([1, 0, 0, 0], dtype=np.complex128)
    v2 = np.array([1, 1, 0, 0], dtype=np.complex128) / np.sqrt(2)
    assert fidelity(v1, v2) == pytest.approx(0.5)

def test_fidelity_density_matrix_vs_state_vector_s0_10():
    rho = np.array([[1, 0], [0, 0]], dtype=np.complex128)
    v = np.array([1, 0], dtype=np.complex128)
    assert fidelity(rho, v) == pytest.approx(1.0)
    assert fidelity(v, rho) == pytest.approx(1.0)

def test_fidelity_density_matrix_vs_orthogonal_vector_s0_11():
    rho = np.array([[1, 0], [0, 0]], dtype=np.complex128)
    v = np.array([0, 1], dtype=np.complex128)
    assert fidelity(rho, v) == pytest.approx(0.0)

def test_fidelity_density_matrix_vs_superposition_vector_s0_12():
    rho = np.array([[1, 0], [0, 0]], dtype=np.complex128)
    v = np.array([1, 1], dtype=np.complex128) / np.sqrt(2)
    assert fidelity(rho, v) == pytest.approx(0.5)

def test_fidelity_mixed_representations_s0_13():
    v = np.array([1, 0], dtype=np.complex128)
    rho = np.array([[1, 0], [0, 0]], dtype=np.complex128)
    assert fidelity(v, rho) == pytest.approx(1.0)

def test_fidelity_with_qid_shape_s0_14():
    v1 = np.array([1, 0, 0, 0], dtype=np.complex128)
    v2 = np.array([1, 1, 0, 0], dtype=np.complex128) / np.sqrt(2)
    assert fidelity(v1, v2, qid_shape=(2, 2)) == pytest.approx(0.5)

def test_fidelity_mismatched_dimensions_s0_15():
    v1 = np.array([1, 0], dtype=np.complex128)
    v2 = np.array([1, 0, 0, 0], dtype=np.complex128)
    with pytest.raises(ValueError, match='Mismatched dimensions'):
        fidelity(v1, v2)

def test_fidelity_invalid_qid_shape_dimension_s0_16():
    v1 = np.array([1, 0], dtype=np.complex128)
    v2 = np.array([1, 0], dtype=np.complex128)
    with pytest.raises(ValueError, match='Invalid state dimension'):
        fidelity(v1, v2, qid_shape=(2, 2))

def test_fidelity_ambiguous_density_matrices_s0_17():
    rho = np.eye(2, dtype=np.complex128) / 2
    with pytest.raises(ValueError, match='ambiguous'):
        fidelity(rho, rho)

def test_fidelity_validate_false_skips_checks_s0_18():
    v1 = np.array([1, 0], dtype=np.complex128)
    v2 = np.array([1, 0], dtype=np.complex128)
    assert fidelity(v1, v2, validate=False) == pytest.approx(1.0)

def test_von_neumann_entropy_pure_state_vector_s0_19():
    v = np.array([1, 0], dtype=np.complex128)
    assert von_neumann_entropy(v) == pytest.approx(0.0)

def test_von_neumann_entropy_pure_density_matrix_s0_20():
    rho = np.array([[1, 0], [0, 0]], dtype=np.complex128)
    assert von_neumann_entropy(rho) == pytest.approx(0.0)

def test_von_neumann_entropy_maximally_mixed_s0_21():
    rho = np.eye(2, dtype=np.complex128) / 2
    assert von_neumann_entropy(rho) == pytest.approx(1.0)

def test_von_neumann_entropy_qubit_mixed_s0_22():
    p = 0.25
    rho = np.array([[1 - p, 0], [0, p]], dtype=np.complex128)
    expected = -((1 - p) * np.log2(1 - p) + p * np.log2(p))
    assert von_neumann_entropy(rho) == pytest.approx(expected)

def test_von_neumann_entropy_3dim_mixed_s0_23():
    rho = np.diag([0.5, 0.25, 0.25]).astype(np.complex128)
    expected = -(0.5 * np.log2(0.5) + 0.25 * np.log2(0.25) + 0.25 * np.log2(0.25))
    assert von_neumann_entropy(rho) == pytest.approx(expected)

def test_von_neumann_entropy_quantum_state_density_matrix_s0_24():
    dm = cirq.density_matrix(np.eye(2, dtype=np.complex128) / 2)
    assert von_neumann_entropy(dm) == pytest.approx(1.0)

def test_von_neumann_entropy_with_qid_shape_s0_25():
    rho = np.eye(4, dtype=np.complex128) / 4
    assert von_neumann_entropy(rho, qid_shape=(2, 2)) == pytest.approx(2.0)

def test_von_neumann_entropy_invalid_density_matrix_s0_26():
    rho = np.array([[2, 0], [0, 0]], dtype=np.complex128)
    with pytest.raises(ValueError):
        von_neumann_entropy(rho)

def test_von_neumann_entropy_validate_false_s0_27():
    rho = np.eye(2, dtype=np.complex128) / 2
    assert von_neumann_entropy(rho, validate=False) == pytest.approx(1.0)

def test_entanglement_fidelity_identity_channel_s0_28():
    q = cirq.LineQubit(0)
    assert entanglement_fidelity(cirq.I(q)) == pytest.approx(1.0)

def test_entanglement_fidelity_bit_flip_channel_s0_29():
    q = cirq.LineQubit(0)
    channel = cirq.bit_flip(0.0)
    assert entanglement_fidelity(channel) == pytest.approx(1.0)

def test_entanglement_fidelity_two_qubit_identity_s0_30():
    q0, q1 = cirq.LineQubit.range(2)
    assert entanglement_fidelity(cirq.I(q0).controlled_by(q1)) == pytest.approx(1.0)

def test_entanglement_fidelity_unitary_channel_s0_31():
    q = cirq.LineQubit(0)
    assert entanglement_fidelity(cirq.X(q)) == pytest.approx(0.0)

def test_sqrt_psd_identity_s0_32():
    mat = np.eye(2, dtype=np.complex128)
    result = _sqrt_positive_semidefinite_matrix(mat)
    np.testing.assert_allclose(result, np.eye(2), atol=1e-10)

def test_sqrt_psd_diagonal_s0_33():
    mat = np.diag([4.0, 9.0]).astype(np.complex128)
    result = _sqrt_positive_semidefinite_matrix(mat)
    np.testing.assert_allclose(result, np.diag([2.0, 3.0]), atol=1e-10)

def test_sqrt_psd_squared_equals_original_s0_34():
    rng = np.random.default_rng(42)
    a = rng.standard_normal((3, 3)) + 1j * rng.standard_normal((3, 3))
    mat = a @ a.conj().T
    result = _sqrt_positive_semidefinite_matrix(mat)
    np.testing.assert_allclose(result @ result, mat, atol=1e-08)

def test_sqrt_psd_zero_matrix_s0_35():
    mat = np.zeros((2, 2), dtype=np.complex128)
    result = _sqrt_positive_semidefinite_matrix(mat)
    np.testing.assert_allclose(result, np.zeros((2, 2)), atol=1e-10)

def test_validate_int_state_valid_s0_36():
    _validate_int_state(0, None)
    _validate_int_state(5, None)
    _validate_int_state(0, (2, 2))
    _validate_int_state(3, (2, 2))

def test_validate_int_state_negative_s0_37():
    with pytest.raises(ValueError, match='non-negative'):
        _validate_int_state(-1, None)

def test_validate_int_state_out_of_range_s0_38():
    with pytest.raises(ValueError, match='maximum computational basis state'):
        _validate_int_state(4, (2, 2))

def test_fidelity_helper_vec_vec_s0_39():
    v1 = np.array([1, 0], dtype=np.complex128)
    v2 = np.array([1, 1], dtype=np.complex128) / np.sqrt(2)
    assert _fidelity_state_vectors_or_density_matrices(v1, v2) == pytest.approx(0.5)

def test_fidelity_helper_vec_mat_s0_40():
    v = np.array([1, 0], dtype=np.complex128)
    rho = np.array([[1, 0], [0, 0]], dtype=np.complex128)
    assert _fidelity_state_vectors_or_density_matrices(v, rho) == pytest.approx(1.0)

def test_fidelity_helper_mat_vec_s0_41():
    v = np.array([1, 0], dtype=np.complex128)
    rho = np.array([[1, 0], [0, 0]], dtype=np.complex128)
    assert _fidelity_state_vectors_or_density_matrices(rho, v) == pytest.approx(1.0)

def test_fidelity_helper_mat_mat_s0_42():
    rho1 = np.array([[1, 0], [0, 0]], dtype=np.complex128)
    rho2 = np.array([[1, 0], [0, 0]], dtype=np.complex128)
    assert _fidelity_state_vectors_or_density_matrices(rho1, rho2) == pytest.approx(1.0)

def test_fidelity_helper_mat_mat_orthogonal_s0_43():
    rho1 = np.array([[1, 0], [0, 0]], dtype=np.complex128)
    rho2 = np.array([[0, 0], [0, 1]], dtype=np.complex128)
    assert _fidelity_state_vectors_or_density_matrices(rho1, rho2) == pytest.approx(0.0)

def test_numpy_arrays_reshape_high_dim_s0_44():
    v1 = np.array([1, 0, 0, 0], dtype=np.complex128).reshape(2, 2)
    v2 = np.array([1, 0, 0, 0], dtype=np.complex128)
    s1, s2 = _numpy_arrays_to_state_vectors_or_density_matrices(v1, v2, qid_shape=None, validate=False, atol=1e-07)
    assert s1.ndim == 1
    assert s2.ndim == 1

def test_numpy_arrays_both_density_matrices_s0_45():
    rho1 = np.eye(2, dtype=np.complex128) / 2
    rho2 = np.eye(2, dtype=np.complex128) / 2
    s1, s2 = _numpy_arrays_to_state_vectors_or_density_matrices(rho1, rho2, qid_shape=(2,), validate=False, atol=1e-07)
    assert s1.ndim == 2
    assert s2.ndim == 2

def test_numpy_arrays_mismatched_dims_raises_s0_46():
    v1 = np.array([1, 0], dtype=np.complex128)
    v2 = np.array([1, 0, 0, 0], dtype=np.complex128)
    with pytest.raises(ValueError, match='Mismatched dimensions'):
        _numpy_arrays_to_state_vectors_or_density_matrices(v1, v2, qid_shape=None, validate=True, atol=1e-07)

def test_numpy_arrays_invalid_qid_shape_s0_47():
    v1 = np.array([1, 0], dtype=np.complex128)
    v2 = np.array([1, 0], dtype=np.complex128)
    with pytest.raises(ValueError, match='Invalid state dimension'):
        _numpy_arrays_to_state_vectors_or_density_matrices(v1, v2, qid_shape=(2, 2), validate=True, atol=1e-07)

def test_numpy_arrays_validate_density_matrix_s0_48():
    rho = np.array([[1, 0], [0, 0]], dtype=np.complex128)
    s1, s2 = _numpy_arrays_to_state_vectors_or_density_matrices(rho, rho, qid_shape=(2,), validate=True, atol=1e-07)
    assert s1.ndim == 2

def test_numpy_arrays_validate_state_vector_s0_49():
    v = np.array([1, 0], dtype=np.complex128)
    s1, s2 = _numpy_arrays_to_state_vectors_or_density_matrices(v, v, qid_shape=(2,), validate=True, atol=1e-07)
    assert s1.ndim == 1

def test_fidelity_symmetry_s0_50():
    v1 = np.array([1, 1j], dtype=np.complex128) / np.sqrt(2)
    v2 = np.array([1, -1], dtype=np.complex128) / np.sqrt(2)
    assert fidelity(v1, v2) == pytest.approx(fidelity(v2, v1))

def test_fidelity_bounded_0_1_s0_51():
    rng = np.random.default_rng(42)
    for _ in range(5):
        v1 = rng.standard_normal(4) + 1j * rng.standard_normal(4)
        v1 /= np.linalg.norm(v1)
        v2 = rng.standard_normal(4) + 1j * rng.standard_normal(4)
        v2 /= np.linalg.norm(v2)
        f = fidelity(v1, v2)
        assert 0.0 - 1e-10 <= f <= 1.0 + 1e-10

def test_fidelity_self_is_one_s0_52():
    rng = np.random.default_rng(42)
    v = rng.standard_normal(4) + 1j * rng.standard_normal(4)
    v /= np.linalg.norm(v)
    assert fidelity(v, v) == pytest.approx(1.0)

def test_entropy_non_negative_s0_53():
    rng = np.random.default_rng(42)
    for _ in range(5):
        a = rng.standard_normal((3, 3)) + 1j * rng.standard_normal((3, 3))
        rho = a @ a.conj().T
        rho /= np.trace(rho)
        assert von_neumann_entropy(rho) >= -1e-10

def test_entropy_maximally_mixed_3dim_s0_54():
    rho = np.eye(3, dtype=np.complex128) / 3
    assert von_neumann_entropy(rho) == pytest.approx(np.log2(3))

def test_entropy_pure_state_zero_s0_55():
    rng = np.random.default_rng(42)
    v = rng.standard_normal(4) + 1j * rng.standard_normal(4)
    v /= np.linalg.norm(v)
    assert von_neumann_entropy(v) == pytest.approx(0.0)

# === Segment 1 ===
import numpy as np
import pytest
import cirq
from cirq.qis.measures import fidelity, von_neumann_entropy, entanglement_fidelity, _sqrt_positive_semidefinite_matrix, _validate_int_state, _validate_product_state, _fidelity_state_vectors_or_density_matrices, _numpy_arrays_to_state_vectors_or_density_matrices

def test_fidelity_two_ints_equal_and_unequal_s1_1():
    assert fidelity(0, 0) == 1.0
    assert fidelity(3, 3) == 1.0
    assert fidelity(0, 1) == 0.0
    assert fidelity(2, 5) == 0.0

def test_fidelity_two_ints_validate_false_skips_validation_s1_2():
    assert fidelity(-1, -1, validate=False) == 1.0
    assert fidelity(-1, 0, validate=False) == 0.0

def test_fidelity_two_ints_invalid_raises_s1_3():
    with pytest.raises(ValueError, match='non-negative'):
        fidelity(-1, 0)
    with pytest.raises(ValueError, match='non-negative'):
        fidelity(0, -2)

def test_fidelity_numpy_state_vectors_s1_4():
    a = np.array([1.0, 0.0], dtype=np.complex128)
    b = np.array([1.0, 0.0], dtype=np.complex128)
    assert fidelity(a, b) == pytest.approx(1.0)
    c = np.array([0.0, 1.0], dtype=np.complex128)
    assert fidelity(a, c) == pytest.approx(0.0)

def test_fidelity_numpy_state_vector_and_density_matrix_s1_5():
    sv = np.array([1.0, 0.0], dtype=np.complex128)
    dm = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
    assert fidelity(sv, dm) == pytest.approx(1.0)
    assert fidelity(dm, sv) == pytest.approx(1.0)

def test_fidelity_numpy_ambiguous_raises_s1_6():
    dm = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
    with pytest.raises(ValueError, match='ambiguous'):
        fidelity(dm, dm)

def test_fidelity_numpy_ambiguous_with_qid_shape_s1_7():
    dm = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
    assert fidelity(dm, dm, qid_shape=(2,)) == pytest.approx(1.0)

def test_fidelity_numpy_mismatched_dimensions_raises_s1_8():
    a = np.array([1.0, 0.0], dtype=np.complex128)
    b = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.complex128)
    with pytest.raises(ValueError, match='Mismatched dimensions'):
        fidelity(a, b)

def test_fidelity_numpy_validate_false_skips_dim_check_s1_9():
    a = np.array([1.0, 0.0], dtype=np.complex128)
    b = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.complex128)
    try:
        fidelity(a, b, validate=False)
    except ValueError as e:
        assert 'Mismatched dimensions' not in str(e)

def test_numpy_arrays_state_tensor_ndim_gt_2_s1_10():
    t1 = np.zeros((2, 2, 2), dtype=np.complex128)
    t1[0, 0, 0] = 1.0
    t2 = np.zeros((2, 2, 2), dtype=np.complex128)
    t2[0, 0, 0] = 1.0
    r1, r2 = _numpy_arrays_to_state_vectors_or_density_matrices(t1, t2, qid_shape=None, validate=False, atol=1e-07)
    assert r1.shape == (8,)
    assert r2.shape == (8,)

def test_numpy_arrays_non_square_2d_reshaped_s1_11():
    t1 = np.zeros((2, 4), dtype=np.complex128)
    t1[0, 0] = 1.0
    t2 = np.zeros((2, 4), dtype=np.complex128)
    t2[0, 0] = 1.0
    r1, r2 = _numpy_arrays_to_state_vectors_or_density_matrices(t1, t2, qid_shape=None, validate=False, atol=1e-07)
    assert r1.shape == (8,)
    assert r2.shape == (8,)

def test_numpy_arrays_square_with_qid_shape_matching_s1_12():
    t1 = np.zeros((2, 2), dtype=np.complex128)
    t1[0, 0] = 1.0
    t2 = np.zeros((2, 2), dtype=np.complex128)
    t2[0, 0] = 1.0
    r1, r2 = _numpy_arrays_to_state_vectors_or_density_matrices(t1, t2, qid_shape=(2, 2), validate=False, atol=1e-07)
    assert r1.shape == (4,)
    assert r2.shape == (4,)

def test_numpy_arrays_state_tensor_and_density_matrix_s1_13():
    t1 = np.zeros((2, 2), dtype=np.complex128)
    t1[0, 0] = 1.0
    dm2 = np.zeros((4, 4), dtype=np.complex128)
    dm2[0, 0] = 1.0
    r1, r2 = _numpy_arrays_to_state_vectors_or_density_matrices(t1, dm2, qid_shape=None, validate=False, atol=1e-07)
    assert r1.shape == (4,)
    assert r2.shape == (4, 4)

def test_numpy_arrays_density_matrix_and_state_tensor_s1_14():
    dm1 = np.zeros((4, 4), dtype=np.complex128)
    dm1[0, 0] = 1.0
    t2 = np.zeros((2, 2), dtype=np.complex128)
    t2[0, 0] = 1.0
    r1, r2 = _numpy_arrays_to_state_vectors_or_density_matrices(dm1, t2, qid_shape=None, validate=False, atol=1e-07)
    assert r1.shape == (4, 4)
    assert r2.shape == (4,)

def test_numpy_arrays_2d_and_1d_matching_prod_s1_15():
    t1 = np.zeros((2, 2), dtype=np.complex128)
    t1[0, 0] = 1.0
    v2 = np.zeros(4, dtype=np.complex128)
    v2[0] = 1.0
    r1, r2 = _numpy_arrays_to_state_vectors_or_density_matrices(t1, v2, qid_shape=None, validate=False, atol=1e-07)
    assert r1.shape == (4,)
    assert r2.shape == (4,)

def test_numpy_arrays_1d_and_2d_matching_prod_s1_16():
    v1 = np.zeros(4, dtype=np.complex128)
    v1[0] = 1.0
    t2 = np.zeros((2, 2), dtype=np.complex128)
    t2[0, 0] = 1.0
    r1, r2 = _numpy_arrays_to_state_vectors_or_density_matrices(v1, t2, qid_shape=None, validate=False, atol=1e-07)
    assert r1.shape == (4,)
    assert r2.shape == (4,)

def test_validate_int_state_valid_s1_17():
    assert _validate_int_state(0, None) is None
    assert _validate_int_state(5, None) is None
    assert _validate_int_state(0, (2,)) is None

def test_validate_int_state_negative_raises_s1_18():
    with pytest.raises(ValueError, match='non-negative'):
        _validate_int_state(-1, None)

def test_validate_int_state_qid_shape_mismatch_raises_s1_19():
    with pytest.raises(ValueError):
        _validate_int_state(4, (2,))

def test_fidelity_state_vectors_or_density_matrices_vectors_s1_20():
    a = np.array([1.0, 0.0], dtype=np.complex128)
    b = np.array([1.0, 0.0], dtype=np.complex128)
    assert _fidelity_state_vectors_or_density_matrices(a, b) == pytest.approx(1.0)
    c = np.array([0.0, 1.0], dtype=np.complex128)
    assert _fidelity_state_vectors_or_density_matrices(a, c) == pytest.approx(0.0)

def test_fidelity_state_vectors_or_density_matrices_mixed_s1_21():
    sv = np.array([1.0, 0.0], dtype=np.complex128)
    dm = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
    assert _fidelity_state_vectors_or_density_matrices(sv, dm) == pytest.approx(1.0)
    assert _fidelity_state_vectors_or_density_matrices(dm, sv) == pytest.approx(1.0)

def test_fidelity_state_vectors_or_density_matrices_density_matrices_s1_22():
    dm1 = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
    dm2 = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
    assert _fidelity_state_vectors_or_density_matrices(dm1, dm2) == pytest.approx(1.0)
    dm3 = np.array([[0.0, 0.0], [0.0, 1.0]], dtype=np.complex128)
    assert _fidelity_state_vectors_or_density_matrices(dm1, dm3) == pytest.approx(0.0)

def test_sqrt_positive_semidefinite_matrix_identity_s1_23():
    m = np.eye(2, dtype=np.complex128)
    r = _sqrt_positive_semidefinite_matrix(m)
    np.testing.assert_allclose(r, np.eye(2), atol=1e-07)

def test_sqrt_positive_semidefinite_matrix_diagonal_s1_24():
    m = np.diag([4.0, 9.0]).astype(np.complex128)
    r = _sqrt_positive_semidefinite_matrix(m)
    np.testing.assert_allclose(r, np.diag([2.0, 3.0]), atol=1e-07)

def test_von_neumann_entropy_pure_state_s1_25():
    sv = np.array([1.0, 0.0], dtype=np.complex128)
    assert von_neumann_entropy(sv) == pytest.approx(0.0)

def test_von_neumann_entropy_maximally_mixed_s1_26():
    dm = np.eye(2, dtype=np.complex128) / 2.0
    assert von_neumann_entropy(dm) == pytest.approx(1.0)

def test_von_neumann_entropy_invalid_trace_raises_s1_27():
    dm = np.eye(2, dtype=np.complex128) * 2.0
    with pytest.raises(ValueError, match='trace'):
        von_neumann_entropy(dm)

def test_entanglement_fidelity_identity_gate_s1_28():
    op = cirq.I(cirq.LineQubit(0))
    assert entanglement_fidelity(op) == pytest.approx(1.0)

# === Segment 2 ===
import numpy as np
import pytest
import cirq
from cirq.qis.measures import fidelity, von_neumann_entropy, entanglement_fidelity, _sqrt_positive_semidefinite_matrix, _validate_int_state, _validate_product_state, _fidelity_state_vectors_or_density_matrices, _numpy_arrays_to_state_vectors_or_density_matrices

def test_validate_product_state_none_qid_shape_ok_s2_1():
    assert _validate_product_state(cirq.KET_ZERO, None) is None

def test_fidelity_numpy_state_vectors_s2_2():
    a = np.array([1.0, 0.0], dtype=np.complex128)
    b = np.array([0.0, 1.0], dtype=np.complex128)
    assert fidelity(a, b) == pytest.approx(0.0)
    assert fidelity(a, a) == pytest.approx(1.0)

def test_fidelity_numpy_state_vectors_superposition_s2_3():
    a = np.array([1.0, 0.0], dtype=np.complex128)
    b = np.array([1.0, 1.0], dtype=np.complex128) / np.sqrt(2)
    assert fidelity(a, b) == pytest.approx(0.5)

def test_fidelity_numpy_density_matrix_vs_state_vector_s2_4():
    rho = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
    psi = np.array([1.0, 0.0], dtype=np.complex128)
    assert fidelity(rho, psi) == pytest.approx(1.0)

def test_fidelity_numpy_state_tensor_vs_density_matrix_s2_5():
    psi_tensor = np.zeros((2, 2), dtype=np.complex128)
    psi_tensor[0, 0] = 1.0
    rho = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
    rho4 = np.zeros((4, 4), dtype=np.complex128)
    rho4[0, 0] = 1.0
    assert fidelity(psi_tensor, rho4, qid_shape=(2, 2)) == pytest.approx(1.0)

def test_numpy_arrays_state_tensor_vs_state_vector_branch_191_s2_6():
    state1 = np.zeros((2, 2), dtype=np.complex128)
    state1[0, 0] = 1.0
    state2 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.complex128)
    s1, s2 = _numpy_arrays_to_state_vectors_or_density_matrices(state1, state2, qid_shape=None, validate=True, atol=1e-07)
    assert s1.shape == (4,)
    assert s2.shape == (4,)
    assert np.allclose(s1, state2)

def test_numpy_arrays_state_vector_vs_state_tensor_branch_198_s2_7():
    state1 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.complex128)
    state2 = np.zeros((2, 2), dtype=np.complex128)
    state2[0, 0] = 1.0
    s1, s2 = _numpy_arrays_to_state_vectors_or_density_matrices(state1, state2, qid_shape=None, validate=True, atol=1e-07)
    assert s1.shape == (4,)
    assert s2.shape == (4,)
    assert np.allclose(s2, state1)

def test_numpy_arrays_state_tensor_3d_reshape_s2_8():
    state1 = np.zeros((2, 2, 2), dtype=np.complex128)
    state1[0, 0, 0] = 1.0
    state2 = np.zeros((8,), dtype=np.complex128)
    state2[0] = 1.0
    s1, s2 = _numpy_arrays_to_state_vectors_or_density_matrices(state1, state2, qid_shape=None, validate=True, atol=1e-07)
    assert s1.shape == (8,)
    assert s2.shape == (8,)

def test_numpy_arrays_both_2d_same_shape_no_qid_shape_raises_s2_9():
    state1 = np.eye(2, dtype=np.complex128)
    state2 = np.eye(2, dtype=np.complex128)
    with pytest.raises(ValueError, match='ambiguous'):
        _numpy_arrays_to_state_vectors_or_density_matrices(state1, state2, qid_shape=None, validate=True, atol=1e-07)

def test_numpy_arrays_both_2d_same_shape_matching_qid_shape_s2_10():
    state1 = np.zeros((2, 2), dtype=np.complex128)
    state1[0, 0] = 1.0
    state2 = np.zeros((2, 2), dtype=np.complex128)
    state2[0, 0] = 1.0
    s1, s2 = _numpy_arrays_to_state_vectors_or_density_matrices(state1, state2, qid_shape=(2, 2), validate=True, atol=1e-07)
    assert s1.shape == (4,)
    assert s2.shape == (4,)

def test_numpy_arrays_both_2d_different_shapes_state_tensor_vs_dm_s2_11():
    state1 = np.zeros((2, 2), dtype=np.complex128)
    state1[0, 0] = 1.0
    state2 = np.zeros((4, 4), dtype=np.complex128)
    state2[0, 0] = 1.0
    s1, s2 = _numpy_arrays_to_state_vectors_or_density_matrices(state1, state2, qid_shape=None, validate=True, atol=1e-07)
    assert s1.shape == (4,)
    assert s2.shape == (4, 4)

def test_numpy_arrays_both_2d_different_shapes_dm_vs_state_tensor_s2_12():
    state1 = np.zeros((4, 4), dtype=np.complex128)
    state1[0, 0] = 1.0
    state2 = np.zeros((2, 2), dtype=np.complex128)
    state2[0, 0] = 1.0
    s1, s2 = _numpy_arrays_to_state_vectors_or_density_matrices(state1, state2, qid_shape=None, validate=True, atol=1e-07)
    assert s1.shape == (4, 4)
    assert s2.shape == (4,)

def test_fidelity_ints_equal_s2_13():
    assert fidelity(0, 0) == 1.0
    assert fidelity(3, 3) == 1.0

def test_fidelity_ints_different_s2_14():
    assert fidelity(0, 1) == 0.0
    assert fidelity(2, 5) == 0.0

def test_fidelity_ints_negative_raises_s2_15():
    with pytest.raises(ValueError, match='non-negative'):
        fidelity(-1, 0)
    with pytest.raises(ValueError, match='non-negative'):
        fidelity(0, -1)

def test_fidelity_ints_validate_false_skips_s2_16():
    assert fidelity(-1, -1, validate=False) == 1.0
    assert fidelity(-1, 0, validate=False) == 0.0

def test_validate_int_state_ok_s2_17():
    assert _validate_int_state(0, None) is None
    assert _validate_int_state(5, None) is None

def test_validate_int_state_negative_raises_s2_18():
    with pytest.raises(ValueError, match='non-negative'):
        _validate_int_state(-1, None)

def test_fidelity_state_vectors_identical_s2_19():
    a = np.array([1.0, 0.0], dtype=np.complex128)
    assert _fidelity_state_vectors_or_density_matrices(a, a) == pytest.approx(1.0)

def test_fidelity_state_vectors_orthogonal_s2_20():
    a = np.array([1.0, 0.0], dtype=np.complex128)
    b = np.array([0.0, 1.0], dtype=np.complex128)
    assert _fidelity_state_vectors_or_density_matrices(a, b) == pytest.approx(0.0)

def test_fidelity_density_matrices_identical_s2_21():
    rho = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=np.complex128)
    assert _fidelity_state_vectors_or_density_matrices(rho, rho) == pytest.approx(1.0)

def test_fidelity_density_matrices_orthogonal_s2_22():
    rho = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
    sigma = np.array([[0.0, 0.0], [0.0, 1.0]], dtype=np.complex128)
    assert _fidelity_state_vectors_or_density_matrices(rho, sigma) == pytest.approx(0.0)

def test_fidelity_state_vector_vs_density_matrix_s2_23():
    psi = np.array([1.0, 0.0], dtype=np.complex128)
    rho = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
    assert _fidelity_state_vectors_or_density_matrices(psi, rho) == pytest.approx(1.0)

def test_fidelity_density_matrix_vs_state_vector_s2_24():
    psi = np.array([1.0, 0.0], dtype=np.complex128)
    rho = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
    assert _fidelity_state_vectors_or_density_matrices(rho, psi) == pytest.approx(1.0)

def test_fidelity_state_vectors_mismatched_dims_raises_s2_25():
    a = np.array([1.0, 0.0], dtype=np.complex128)
    b = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.complex128)
    with pytest.raises(ValueError):
        _fidelity_state_vectors_or_density_matrices(a, b)

def test_sqrt_psd_identity_s2_26():
    m = np.eye(2, dtype=np.complex128)
    result = _sqrt_positive_semidefinite_matrix(m)
    assert np.allclose(result, np.eye(2))

def test_sqrt_psd_diagonal_s2_27():
    m = np.diag([4.0, 9.0]).astype(np.complex128)
    result = _sqrt_positive_semidefinite_matrix(m)
    assert np.allclose(result, np.diag([2.0, 3.0]))

def test_sqrt_psd_projector_s2_28():
    v = np.array([1.0, 1.0], dtype=np.complex128) / np.sqrt(2)
    m = np.outer(v, v.conj())
    result = _sqrt_positive_semidefinite_matrix(m)
    assert np.allclose(result, m)

def test_von_neumann_entropy_pure_state_zero_s2_29():
    psi = np.array([1.0, 0.0], dtype=np.complex128)
    assert von_neumann_entropy(psi) == pytest.approx(0.0)

def test_von_neumann_entropy_maximally_mixed_s2_30():
    rho = np.eye(2, dtype=np.complex128) / 2
    assert von_neumann_entropy(rho) == pytest.approx(1.0)

def test_von_neumann_entropy_product_state_zero_s2_31():
    rho = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)
    assert von_neumann_entropy(rho) == pytest.approx(0.0)

def test_von_neumann_entropy_bad_trace_raises_s2_32():
    rho = np.eye(2, dtype=np.complex128) * 2.0
    with pytest.raises(ValueError, match='trace'):
        von_neumann_entropy(rho)

def test_entanglement_fidelity_identity_gate_s2_33():
    op = cirq.I.on(cirq.LineQubit(0))
    assert entanglement_fidelity(op) == pytest.approx(1.0)

# === Segment 3 ===
import numpy as np
import pytest
import cirq
from cirq.qis.measures import fidelity, von_neumann_entropy, entanglement_fidelity, _sqrt_positive_semidefinite_matrix, _validate_int_state, _validate_product_state, _fidelity_state_vectors_or_density_matrices, _numpy_arrays_to_state_vectors_or_density_matrices

def _complex_phase_state(d=2, seed=42):
    """[I1] normalized complex statevector with distinct magnitudes & phases."""
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    return v / np.linalg.norm(v)

def _complex_density_matrix(d=2, seed=42):
    """[I2] Hermitian PSD trace-1 complex density matrix with complex off-diagonals."""
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    return rho / np.trace(rho)

def _complex_unitary(d=2, seed=42):
    """[I3] generic complex unitary with entry-wise phases."""
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def test_qsc_r1_aic_collapsed_l240_state1_vec_state2_dm_complex_phase_s3_1():
    """L240: np.real(np.conjugate(state1) @ state2 @ state1).

    Use a complex statevector with nontrivial phases so np.conjugate is NOT
    the identity, and a complex non-diagonal density matrix.  The result must
    equal <psi|rho|psi> (real), which differs from the naive
    psi^T rho psi (no conjugation) value.
    """
    psi = _complex_phase_state(d=2, seed=7)
    assert not np.allclose(np.conjugate(psi), psi)
    rho = _complex_density_matrix(d=2, seed=11)
    assert np.max(np.abs(np.imag(rho))) > 0.001
    got = _fidelity_state_vectors_or_density_matrices(psi, rho)
    expected = float(np.real(np.conjugate(psi) @ rho @ psi))
    np.testing.assert_allclose(got, expected, rtol=1e-06, atol=1e-07)
    wrong = float(np.real(psi @ rho @ psi))
    assert abs(got - wrong) > 0.001
    got_pub = fidelity(psi, rho, qid_shape=(2,))
    np.testing.assert_allclose(got_pub, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_aic_collapsed_l243_state1_dm_state2_vec_complex_phase_s3_2():
    """L243: np.real(np.conjugate(state2) @ state1 @ state2).

    Mirror of L240: state1 is a complex density matrix, state2 is a complex
    phase-rich statevector.  Conjugation must be applied to state2.
    """
    rho = _complex_density_matrix(d=2, seed=13)
    psi = _complex_phase_state(d=2, seed=17)
    assert not np.allclose(np.conjugate(psi), psi)
    assert np.max(np.abs(np.imag(rho))) > 0.001
    got = _fidelity_state_vectors_or_density_matrices(rho, psi)
    expected = float(np.real(np.conjugate(psi) @ rho @ psi))
    np.testing.assert_allclose(got, expected, rtol=1e-06, atol=1e-07)
    wrong = float(np.real(psi @ rho @ psi))
    assert abs(got - wrong) > 0.001
    got_pub = fidelity(rho, psi, qid_shape=(2,))
    np.testing.assert_allclose(got_pub, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(got_pub, fidelity(psi, rho, qid_shape=(2,)), rtol=1e-06, atol=1e-07)

def test_qsc_r1_aic_collapsed_l240_l243_d3_complex_s3_3():
    """Higher-dimensional (d=3) complex distinguishing inputs for L240/L243."""
    psi = _complex_phase_state(d=3, seed=23)
    rho = _complex_density_matrix(d=3, seed=29)
    assert not np.allclose(np.conjugate(psi), psi)
    assert np.max(np.abs(np.imag(rho))) > 0.001
    expected = float(np.real(np.conjugate(psi) @ rho @ psi))
    got_240 = _fidelity_state_vectors_or_density_matrices(psi, rho)
    got_243 = _fidelity_state_vectors_or_density_matrices(rho, psi)
    np.testing.assert_allclose(got_240, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(got_243, expected, rtol=1e-06, atol=1e-07)
    wrong = float(np.real(psi @ rho @ psi))
    assert abs(got_240 - wrong) > 0.001

def test_qsc_r1_fidelity_statevector_statevector_complex_phase_s3_4():
    """Fidelity of two complex phase-rich statevectors: |<psi|phi>|^2."""
    psi = _complex_phase_state(d=2, seed=31)
    phi = _complex_phase_state(d=2, seed=37)
    got = fidelity(psi, phi, qid_shape=(2,))
    expected = float(np.abs(np.vdot(psi, phi)) ** 2)
    np.testing.assert_allclose(got, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(fidelity(psi, psi, qid_shape=(2,)), 1.0, atol=1e-07)
    phase = np.exp(1j * 0.73)
    np.testing.assert_allclose(fidelity(psi, phase * phi, qid_shape=(2,)), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_fidelity_density_matrix_density_matrix_complex_s3_5():
    """Fidelity between two complex non-diagonal density matrices."""
    rho1 = _complex_density_matrix(d=2, seed=41)
    rho2 = _complex_density_matrix(d=2, seed=43)
    got = fidelity(rho1, rho2, qid_shape=(2,))
    from scipy import linalg as sla
    s1 = sla.sqrtm(rho1)
    s2 = sla.sqrtm(rho2)
    expected = float(np.sum(sla.svdvals(s1 @ s2)) ** 2)
    np.testing.assert_allclose(got, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(fidelity(rho1, rho1, qid_shape=(2,)), 1.0, atol=1e-06)

def test_qsc_r1_fidelity_unitary_covariance_s3_6():
    """[O2] Fidelity is invariant under simultaneous unitary conjugation."""
    rho1 = _complex_density_matrix(d=2, seed=47)
    rho2 = _complex_density_matrix(d=2, seed=53)
    U = _complex_unitary(d=2, seed=59)
    base = fidelity(rho1, rho2, qid_shape=(2,))
    transformed = fidelity(U @ rho1 @ U.conj().T, U @ rho2 @ U.conj().T, qid_shape=(2,))
    np.testing.assert_allclose(base, transformed, rtol=1e-06, atol=1e-07)

def test_qsc_r1_fidelity_int_states_and_validation_s3_7():
    """Integer-state fidelity and validation contracts."""
    assert fidelity(0, 0) == 1.0
    assert fidelity(0, 1) == 0.0
    assert fidelity(3, 3, qid_shape=(2, 2)) == 1.0
    assert fidelity(1, 2, qid_shape=(2, 2)) == 0.0
    with pytest.raises(ValueError, match='non-negative'):
        fidelity(-1, 0)
    with pytest.raises(ValueError, match='Invalid state for given qid shape'):
        fidelity(4, 0, qid_shape=(2, 2))

def test_qsc_r1_validate_int_state_contracts_s3_8():
    """_validate_int_state accepts valid and rejects invalid states."""
    assert _validate_int_state(0, None) is None
    assert _validate_int_state(3, (2, 2)) is None
    with pytest.raises(ValueError, match='non-negative'):
        _validate_int_state(-1, None)
    with pytest.raises(ValueError, match='maximum computational basis state'):
        _validate_int_state(4, (2, 2))

def test_qsc_r1_validate_product_state_contracts_s3_9():
    """_validate_product_state checks qid_shape compatibility."""
    q0 = cirq.LineQubit(0)
    ps = cirq.ProductState({q0: cirq.PauliString(cirq.X(q0))})
    assert _validate_product_state(ps, None) is None
    assert _validate_product_state(ps, (2,)) is None
    with pytest.raises(ValueError, match='Invalid state for given qid shape'):
        _validate_product_state(ps, (3,))

def test_qsc_r1_numpy_arrays_ambiguous_qid_shape_s3_10():
    """Two square density matrices with no qid_shape raise ambiguity error."""
    rho1 = _complex_density_matrix(d=2, seed=61)
    rho2 = _complex_density_matrix(d=2, seed=67)
    with pytest.raises(ValueError, match='ambiguous'):
        _numpy_arrays_to_state_vectors_or_density_matrices(rho1, rho2, qid_shape=None, validate=True, atol=1e-07)

def test_qsc_r1_numpy_arrays_mixed_ndim_reshape_s3_11():
    """A 2D density matrix and a 1D statevector of matching dim reshape correctly."""
    rho = _complex_density_matrix(d=2, seed=71)
    psi = _complex_phase_state(d=2, seed=73)
    s1, s2 = _numpy_arrays_to_state_vectors_or_density_matrices(rho, psi, qid_shape=(2,), validate=True, atol=1e-07)
    assert s1.ndim == 2
    assert s2.ndim == 1
    np.testing.assert_allclose(s1, rho)
    np.testing.assert_allclose(s2, psi)

def test_qsc_r1_numpy_arrays_mismatched_dimensions_s3_12():
    """Mismatched dimensions raise ValueError when validate=True."""
    psi2 = _complex_phase_state(d=2, seed=79)
    psi4 = _complex_phase_state(d=4, seed=83)
    with pytest.raises(ValueError, match='Mismatched dimensions'):
        _numpy_arrays_to_state_vectors_or_density_matrices(psi2, psi4, qid_shape=None, validate=True, atol=1e-07)

def test_qsc_r1_von_neumann_entropy_complex_density_matrix_s3_13():
    """Entropy of a complex non-diagonal density matrix matches eigenvalue oracle."""
    rho = _complex_density_matrix(d=2, seed=89)
    got = von_neumann_entropy(rho, qid_shape=(2,))
    eigs = np.linalg.eigvalsh(rho)
    eigs = np.abs(eigs)
    eigs = eigs[eigs > 1e-12]
    expected = float(-np.sum(eigs * np.log2(eigs)))
    np.testing.assert_allclose(got, expected, rtol=1e-06, atol=1e-07)
    U = _complex_unitary(d=2, seed=97)
    got2 = von_neumann_entropy(U @ rho @ U.conj().T, qid_shape=(2,))
    np.testing.assert_allclose(got, got2, rtol=1e-06, atol=1e-07)

def test_qsc_r1_von_neumann_entropy_pure_state_is_zero_s3_14():
    """Pure statevector has zero von Neumann entropy."""
    psi = _complex_phase_state(d=2, seed=101)
    np.testing.assert_allclose(von_neumann_entropy(psi, qid_shape=(2,)), 0.0, atol=1e-07)
    rho_pure = np.outer(psi, psi.conj())
    np.testing.assert_allclose(von_neumann_entropy(rho_pure, qid_shape=(2,)), 0.0, atol=1e-07)

def test_qsc_r1_von_neumann_entropy_maximally_mixed_s3_15():
    """Maximally mixed d=2 state has entropy 1 bit."""
    rho = np.eye(2, dtype=complex) / 2
    np.testing.assert_allclose(von_neumann_entropy(rho, qid_shape=(2,)), 1.0, atol=1e-07)

def test_qsc_r1_von_neumann_entropy_invalid_trace_s3_16():
    """Density matrix with trace != 1 raises ValueError."""
    bad = np.eye(2, dtype=complex) * 1.0
    with pytest.raises(ValueError, match='trace'):
        von_neumann_entropy(bad, qid_shape=(2,))

def test_qsc_r1_sqrt_positive_semidefinite_matrix_complex_s3_17():
    """Square root of a complex PSD matrix satisfies S @ S == mat."""
    rho = _complex_density_matrix(d=2, seed=103)
    S = _sqrt_positive_semidefinite_matrix(rho)
    np.testing.assert_allclose(S @ S, rho, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(S, S.conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_r1_entanglement_fidelity_identity_channel_s3_18():
    """Entanglement fidelity of the identity channel on 1 qubit is 1."""
    q = cirq.LineQubit(0)
    op = cirq.I(q)
    got = entanglement_fidelity(op)
    np.testing.assert_allclose(got, 1.0, atol=1e-07)

def test_qsc_r1_fidelity_global_phase_invariance_statevector_s3_19():
    """Fidelity is invariant under independent global phases on both states."""
    psi = _complex_phase_state(d=3, seed=109)
    phi = _complex_phase_state(d=3, seed=113)
    base = fidelity(psi, phi, qid_shape=(3,))
    p1 = np.exp(1j * 0.37)
    p2 = np.exp(1j * 0.73)
    np.testing.assert_allclose(fidelity(p1 * psi, p2 * phi, qid_shape=(3,)), base, rtol=1e-06, atol=1e-07)

def test_qsc_r1_fidelity_adjoint_equivariance_s3_20():
    """[O3] fidelity(psi, phi) == fidelity(phi, psi) for complex states."""
    psi = _complex_phase_state(d=2, seed=127)
    phi = _complex_phase_state(d=2, seed=131)
    np.testing.assert_allclose(fidelity(psi, phi, qid_shape=(2,)), fidelity(phi, psi, qid_shape=(2,)), rtol=1e-06, atol=1e-07)

# === Segment 4 ===
import numpy as np
import pytest
import cirq
from cirq.qis.measures import fidelity, von_neumann_entropy, entanglement_fidelity, _sqrt_positive_semidefinite_matrix, _validate_int_state, _validate_product_state, _fidelity_state_vectors_or_density_matrices, _numpy_arrays_to_state_vectors_or_density_matrices

def _complex_phase_state_s4(d=2, seed=42):
    """[I1] normalized complex statevector with distinct magnitudes & phases."""
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    return v / np.linalg.norm(v)

def _complex_density_matrix_s4(d=2, seed=42):
    """[I2] Hermitian PSD trace-1 complex density matrix with complex off-diagonals."""
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    return rho / np.trace(rho)

def _complex_unitary_s4(d=2, seed=42):
    """[I3] generic complex unitary with entry-wise phases."""
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def test_qsc_r1_fidelity_product_states_s4_1():
    """Product-state fidelity uses per-qubit overlaps."""
    q0, q1 = cirq.LineQubit.range(2)
    ps1 = cirq.ProductState({q0: cirq.KET_PLUS, q1: cirq.KET_ZERO})
    ps2 = cirq.ProductState({q0: cirq.KET_PLUS, q1: cirq.KET_ZERO})
    np.testing.assert_allclose(fidelity(ps1, ps2), 1.0, atol=1e-07)
    ps_orth = cirq.ProductState({q0: cirq.KET_PLUS, q1: cirq.KET_ONE})
    np.testing.assert_allclose(fidelity(ps1, ps_orth), 0.0, atol=1e-07)
    ps3 = cirq.ProductState({q0: cirq.KET_PLUS})
    with pytest.raises(ValueError, match='Mismatched number of qubits'):
        fidelity(ps1, ps3)

# === Segment 5 ===
import numpy as np
import pytest
import cirq
from cirq.qis.measures import fidelity, von_neumann_entropy, entanglement_fidelity, _sqrt_positive_semidefinite_matrix, _validate_int_state, _validate_product_state, _fidelity_state_vectors_or_density_matrices, _numpy_arrays_to_state_vectors_or_density_matrices

def _rand_density_matrix(d: int, seed: int=42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    return rho / np.trace(rho)

def _rand_unitary(d: int, seed: int=42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _rand_statevector(d: int, seed: int=42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    return v / np.linalg.norm(v)

def test_qsc_r2_fidelity_complex_ndarray_statevectors_s5_1():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    phi = np.array([0.8, 0.6 * np.exp(-1j * np.pi / 5)], dtype=complex)
    expected = np.abs(np.vdot(psi, phi)) ** 2
    got = fidelity(psi, phi)
    np.testing.assert_allclose(got, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(fidelity(psi, psi), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_fidelity_complex_ndarray_mixed_vector_matrix_s5_2():
    psi = _rand_statevector(3, seed=13)
    rho = _rand_density_matrix(3, seed=17)
    expected = np.real(np.conjugate(psi) @ rho @ psi)
    np.testing.assert_allclose(fidelity(psi, rho), expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(fidelity(rho, psi), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_fidelity_complex_ndarray_reshapes_2d_non_square_s5_3():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi2 = np.array([0.8, 0.6 * np.exp(1j * np.pi / 5)], dtype=complex)
    a = psi.reshape(1, 2)
    b = psi2.reshape(1, 2)
    expected = np.abs(np.vdot(psi, psi2)) ** 2
    np.testing.assert_allclose(fidelity(a, b), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_fidelity_complex_ndarray_2d_vs_1d_same_dim_s5_4():
    psi = _rand_statevector(2, seed=21)
    rho = _rand_density_matrix(2, seed=23)
    psi4 = _rand_statevector(4, seed=25)
    expected = np.abs(np.vdot(rho.reshape(-1), psi4)) ** 2
    got = fidelity(rho, psi4, validate=False)
    np.testing.assert_allclose(got, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_fidelity_complex_ndarray_1d_vs_2d_same_dim_s5_5():
    psi4 = _rand_statevector(4, seed=27)
    rho = _rand_density_matrix(2, seed=29)
    expected = np.abs(np.vdot(psi4, rho.reshape(-1))) ** 2
    got = fidelity(psi4, rho, validate=False)
    np.testing.assert_allclose(got, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_fidelity_complex_ndarray_2d_vs_2d_different_shapes_s5_6():
    rho2 = _rand_density_matrix(2, seed=31)
    rho4 = _rand_density_matrix(4, seed=33)
    expected = np.real(np.conjugate(rho2.reshape(-1)) @ rho4 @ rho2.reshape(-1))
    got = fidelity(rho2, rho4, validate=False)
    np.testing.assert_allclose(got, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_fidelity_complex_ndarray_2d_vs_2d_different_shapes_reverse_s5_7():
    rho4 = _rand_density_matrix(4, seed=35)
    rho2 = _rand_density_matrix(2, seed=37)
    expected = np.real(np.conjugate(rho2.reshape(-1)) @ rho4 @ rho2.reshape(-1))
    got = fidelity(rho4, rho2, validate=False)
    np.testing.assert_allclose(got, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_fidelity_complex_ndarray_2d_vs_2d_same_shape_with_qid_shape_s5_8():
    psi = _rand_statevector(2, seed=41)
    phi = _rand_statevector(2, seed=43)
    a = psi.reshape(2, 1)
    b = phi.reshape(2, 1)
    expected = np.abs(np.vdot(psi, phi)) ** 2
    got = fidelity(a, b, qid_shape=(2, 1), validate=False)
    np.testing.assert_allclose(got, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_fidelity_complex_ndarray_2d_vs_2d_same_shape_ambiguous_s5_9():
    rho = _rand_density_matrix(2, seed=45)
    with pytest.raises(ValueError, match='ambiguous'):
        fidelity(rho, rho)

def test_qsc_r2_fidelity_non_ndarray_infer_qid_shape_failure_s5_10():

    class _BadState:
        pass
    with pytest.raises(ValueError, match='Failed to infer the qid shape'):
        fidelity(_BadState(), _BadState())

def test_qsc_r2_numpy_arrays_2d_vs_1d_same_dim_s5_11():
    rho = _rand_density_matrix(2, seed=71)
    psi4 = _rand_statevector(4, seed=73)
    s1, s2 = _numpy_arrays_to_state_vectors_or_density_matrices(rho, psi4, qid_shape=None, validate=False, atol=1e-07)
    assert s1.ndim == 1
    assert s2.ndim == 1
    np.testing.assert_allclose(s1, rho.reshape(-1))
    np.testing.assert_allclose(s2, psi4)

def test_qsc_r2_numpy_arrays_1d_vs_2d_same_dim_s5_12():
    psi4 = _rand_statevector(4, seed=75)
    rho = _rand_density_matrix(2, seed=77)
    s1, s2 = _numpy_arrays_to_state_vectors_or_density_matrices(psi4, rho, qid_shape=None, validate=False, atol=1e-07)
    assert s1.ndim == 1
    assert s2.ndim == 1
    np.testing.assert_allclose(s1, psi4)
    np.testing.assert_allclose(s2, rho.reshape(-1))

def test_qsc_r2_numpy_arrays_2d_vs_1d_different_dim_no_reshape_s5_13():
    rho = _rand_density_matrix(2, seed=79)
    psi2 = _rand_statevector(2, seed=81)
    s1, s2 = _numpy_arrays_to_state_vectors_or_density_matrices(rho, psi2, qid_shape=None, validate=False, atol=1e-07)
    assert s1.ndim == 2
    assert s2.ndim == 1

def test_qsc_r2_numpy_arrays_validate_mismatched_dims_s5_14():
    psi2 = _rand_statevector(2, seed=83)
    psi4 = _rand_statevector(4, seed=85)
    with pytest.raises(ValueError, match='Mismatched dimensions'):
        _numpy_arrays_to_state_vectors_or_density_matrices(psi2, psi4, qid_shape=None, validate=True, atol=1e-07)

def test_qsc_r2_numpy_arrays_validate_qid_shape_mismatch_s5_15():
    psi4 = _rand_statevector(4, seed=87)
    phi4 = _rand_statevector(4, seed=89)
    with pytest.raises(ValueError, match='Invalid state dimension for given qid shape'):
        _numpy_arrays_to_state_vectors_or_density_matrices(psi4, phi4, qid_shape=(2,), validate=True, atol=1e-07)

def test_qsc_r2_numpy_arrays_validate_density_matrix_s5_16():
    rho = _rand_density_matrix(2, seed=91)
    sigma = _rand_density_matrix(2, seed=93)
    s1, s2 = _numpy_arrays_to_state_vectors_or_density_matrices(rho, sigma, qid_shape=(2,), validate=True, atol=1e-07)
    np.testing.assert_allclose(s1, rho)
    np.testing.assert_allclose(s2, sigma)

def test_qsc_r2_numpy_arrays_validate_statevector_s5_17():
    psi = _rand_statevector(2, seed=95)
    phi = _rand_statevector(2, seed=97)
    s1, s2 = _numpy_arrays_to_state_vectors_or_density_matrices(psi, phi, qid_shape=(2,), validate=True, atol=1e-07)
    np.testing.assert_allclose(s1, psi)
    np.testing.assert_allclose(s2, phi)

def test_qsc_r2_fidelity_state_vectors_or_density_matrices_invalid_ndim_s5_18():
    a = np.zeros((2, 2, 2), dtype=complex)
    b = np.zeros((2, 2, 2), dtype=complex)
    with pytest.raises(ValueError, match='must be one- or two-dimensional'):
        _fidelity_state_vectors_or_density_matrices(a, b)

def test_qsc_r2_fidelity_state_vectors_or_density_matrices_all_branches_s5_19():
    psi = _rand_statevector(2, seed=101)
    phi = _rand_statevector(2, seed=103)
    rho = _rand_density_matrix(2, seed=105)
    sigma = _rand_density_matrix(2, seed=107)
    np.testing.assert_allclose(_fidelity_state_vectors_or_density_matrices(psi, phi), np.abs(np.vdot(psi, phi)) ** 2, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(_fidelity_state_vectors_or_density_matrices(psi, rho), np.real(np.conjugate(psi) @ rho @ psi), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(_fidelity_state_vectors_or_density_matrices(rho, psi), np.real(np.conjugate(psi) @ rho @ psi), rtol=1e-06, atol=1e-07)
    rho_sqrt = _sqrt_positive_semidefinite_matrix(rho)
    sigma_sqrt = _sqrt_positive_semidefinite_matrix(sigma)
    expected = np.sum(np.linalg.svdvals(rho_sqrt @ sigma_sqrt)) ** 2
    np.testing.assert_allclose(_fidelity_state_vectors_or_density_matrices(rho, sigma), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_fidelity_pure_state_unitary_invariance_s5_20():
    psi = _rand_statevector(3, seed=117)
    phi = _rand_statevector(3, seed=119)
    U = _rand_unitary(3, seed=121)
    f1 = fidelity(psi, phi)
    f2 = fidelity(U @ psi, U @ phi)
    np.testing.assert_allclose(f1, f2, rtol=1e-06, atol=1e-07)

def test_qsc_r2_fidelity_orthogonal_states_s5_21():
    psi = np.array([1.0, 0.0], dtype=complex)
    phi = np.array([0.0, 1.0], dtype=complex)
    np.testing.assert_allclose(fidelity(psi, phi), 0.0, atol=1e-07)

def test_qsc_r2_fidelity_phase_invariance_s5_22():
    psi = _rand_statevector(3, seed=131)
    phi = _rand_statevector(3, seed=133)
    phase = np.exp(1j * 0.73)
    np.testing.assert_allclose(fidelity(psi, phase * phi), fidelity(psi, phi), rtol=1e-06, atol=1e-07)

def test_qsc_r2_fidelity_int_states_s5_23():
    np.testing.assert_allclose(fidelity(0, 0), 1.0)
    np.testing.assert_allclose(fidelity(0, 1), 0.0)
    np.testing.assert_allclose(fidelity(2, 2, qid_shape=(2, 2)), 1.0)
    with pytest.raises(ValueError, match='non-negative'):
        fidelity(-1, 0)
    with pytest.raises(ValueError, match='Invalid state for given qid shape'):
        fidelity(4, 0, qid_shape=(2, 2))

def test_qsc_r2_von_neumann_entropy_pure_state_s5_24():
    psi = _rand_statevector(3, seed=141)
    np.testing.assert_allclose(von_neumann_entropy(psi), 0.0, atol=1e-07)

def test_qsc_r2_von_neumann_entropy_maximally_mixed_s5_25():
    rho = np.eye(4, dtype=complex) / 4
    np.testing.assert_allclose(von_neumann_entropy(rho), 2.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_von_neumann_entropy_complex_density_matrix_s5_26():
    rho = _rand_density_matrix(3, seed=143)
    eigs = np.linalg.eigvalsh(rho)
    eigs = np.abs(eigs)
    eigs = eigs[eigs > 1e-12]
    expected = -np.sum(eigs * np.log2(eigs))
    np.testing.assert_allclose(von_neumann_entropy(rho), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_von_neumann_entropy_unitary_invariance_s5_27():
    rho = _rand_density_matrix(3, seed=145)
    U = _rand_unitary(3, seed=147)
    np.testing.assert_allclose(von_neumann_entropy(rho), von_neumann_entropy(U @ rho @ U.conj().T), rtol=1e-06, atol=1e-07)

def test_qsc_r2_von_neumann_entropy_invalid_trace_s5_28():
    rho = np.eye(2, dtype=complex) * 2
    with pytest.raises(ValueError, match='trace 1'):
        von_neumann_entropy(rho)

def test_qsc_r2_entanglement_fidelity_identity_channel_s5_29():
    op = cirq.I
    np.testing.assert_allclose(entanglement_fidelity(op), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_entanglement_fidelity_depolarizing_channel_s5_30():
    p = 0.37
    ks = [np.sqrt(1 - p) * cirq.unitary(cirq.I), np.sqrt(p / 3) * cirq.unitary(cirq.X), np.sqrt(p / 3) * cirq.unitary(cirq.Y), np.sqrt(p / 3) * cirq.unitary(cirq.Z)]
    channel = cirq.KrausChannel(ks)
    expected = 1 - p
    np.testing.assert_allclose(entanglement_fidelity(channel), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_entanglement_fidelity_generic_unitary_s5_31():
    U = _rand_unitary(2, seed=151)
    op = cirq.MatrixGate(U)
    expected = np.abs(np.trace(U)) ** 2 / 4
    np.testing.assert_allclose(entanglement_fidelity(op), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_entanglement_fidelity_two_qubit_unitary_s5_32():
    U = _rand_unitary(4, seed=153)
    op = cirq.MatrixGate(U)
    expected = np.abs(np.trace(U)) ** 2 / 16
    np.testing.assert_allclose(entanglement_fidelity(op), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_entanglement_fidelity_amplitude_damping_s5_33():
    gamma = 0.42
    K0 = np.array([[1, 0], [0, np.sqrt(1 - gamma)]], dtype=complex)
    K1 = np.array([[0, np.sqrt(gamma)], [0, 0]], dtype=complex)
    channel = cirq.KrausChannel([K0, K1])
    expected = (np.abs(np.trace(K0)) ** 2 + np.abs(np.trace(K1)) ** 2) / 4
    np.testing.assert_allclose(entanglement_fidelity(channel), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_sqrt_psd_matrix_squared_equals_input_s5_34():
    rho = _rand_density_matrix(3, seed=161)
    sqrt_rho = _sqrt_positive_semidefinite_matrix(rho)
    np.testing.assert_allclose(sqrt_rho @ sqrt_rho, rho, rtol=1e-06, atol=1e-07)

def test_qsc_r2_sqrt_psd_matrix_hermitian_psd_s5_35():
    rho = _rand_density_matrix(3, seed=163)
    sqrt_rho = _sqrt_positive_semidefinite_matrix(rho)
    np.testing.assert_allclose(sqrt_rho, sqrt_rho.conj().T, rtol=1e-06, atol=1e-07)
    eigs = np.linalg.eigvalsh(sqrt_rho)
    assert np.all(eigs >= -1e-07)

def test_qsc_r2_sqrt_psd_matrix_identity_s5_36():
    I = np.eye(3, dtype=complex)
    np.testing.assert_allclose(_sqrt_positive_semidefinite_matrix(I), I, rtol=1e-06, atol=1e-07)

def test_qsc_r2_validate_int_state_valid_s5_37():
    _validate_int_state(0, None)
    _validate_int_state(3, (2, 2))
    _validate_int_state(0, (2,))

def test_qsc_r2_validate_int_state_negative_s5_38():
    with pytest.raises(ValueError, match='non-negative'):
        _validate_int_state(-1, None)

def test_qsc_r2_validate_int_state_out_of_range_s5_39():
    with pytest.raises(ValueError, match='Invalid state for given qid shape'):
        _validate_int_state(4, (2, 2))

# === Segment 6 ===
import numpy as np
import pytest
import cirq
from cirq.qis.measures import fidelity, von_neumann_entropy, entanglement_fidelity, _sqrt_positive_semidefinite_matrix, _validate_int_state, _validate_product_state, _fidelity_state_vectors_or_density_matrices, _numpy_arrays_to_state_vectors_or_density_matrices

def _rand_density_matrix_s6(d: int, seed: int=42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    return rho / np.trace(rho)

def _rand_unitary_s6(d: int, seed: int=42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _rand_statevector_s6(d: int, seed: int=42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    return v / np.linalg.norm(v)

def _make_statevector(psi: np.ndarray, qid_shape=None):
    """Build a cirq state-vector wrapper across cirq versions."""
    if hasattr(cirq, 'Statevector'):
        if qid_shape is None:
            return cirq.Statevector(psi)
        return cirq.Statevector(psi, qid_shape=qid_shape)
    if qid_shape is None:
        return _numpy_arrays_to_state_vectors_or_density_matrices(psi)[0]
    return _numpy_arrays_to_state_vectors_or_density_matrices(psi, qid_shape=qid_shape)[0]

def _make_density_matrix(rho: np.ndarray, qid_shape=None):
    """Build a cirq density-matrix wrapper across cirq versions."""
    if hasattr(cirq, 'DensityMatrix'):
        if qid_shape is None:
            return cirq.DensityMatrix(rho)
        return cirq.DensityMatrix(rho, qid_shape=qid_shape)
    if qid_shape is None:
        return _numpy_arrays_to_state_vectors_or_density_matrices(rho)[0]
    return _numpy_arrays_to_state_vectors_or_density_matrices(rho, qid_shape=qid_shape)[0]

def test_qsc_r2_fidelity_complex_ndarray_density_matrices_s6_1():
    qid_shape = (3,)
    rho = _rand_density_matrix_s6(3, seed=7)
    sigma = _rand_density_matrix_s6(3, seed=11)
    rho_sqrt = _sqrt_positive_semidefinite_matrix(rho)
    sigma_sqrt = _sqrt_positive_semidefinite_matrix(sigma)
    expected = np.sum(np.linalg.svdvals(rho_sqrt @ sigma_sqrt)) ** 2
    got = fidelity(rho, sigma, qid_shape=qid_shape)
    np.testing.assert_allclose(got, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(fidelity(rho, rho, qid_shape=qid_shape), 1.0, rtol=1e-06, atol=1e-07)
