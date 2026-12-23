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

def _rand_density(d: int, seed: int=42) -> np.ndarray:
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

def _rand_state(d: int, seed: int=42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    return v / np.linalg.norm(v)

def test_qsc_noobs_r1_sqrt_psd_complex_density_matrix_s3_1():
    rho = _rand_density(3, seed=7)
    s = _sqrt_positive_semidefinite_matrix(rho)
    np.testing.assert_allclose(s @ s, rho, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(s, s.conj().T, rtol=1e-06, atol=1e-07)
    eigs = np.linalg.eigvalsh(s)
    assert np.all(eigs >= -1e-09)
    assert np.max(np.abs(np.imag(rho))) > 0.001

def test_qsc_noobs_r1_sqrt_psd_rank_deficient_s3_2():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    rho = np.outer(psi, psi.conj())
    s = _sqrt_positive_semidefinite_matrix(rho)
    np.testing.assert_allclose(s @ s, rho, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(s, rho, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_sqrt_psd_identity_and_zero_s3_3():
    eye = np.eye(4, dtype=complex)
    np.testing.assert_allclose(_sqrt_positive_semidefinite_matrix(eye), eye, atol=1e-09)
    zero = np.zeros((3, 3), dtype=complex)
    np.testing.assert_allclose(_sqrt_positive_semidefinite_matrix(zero), zero, atol=1e-09)

def test_qsc_noobs_r1_validate_int_state_valid_and_bounds_s3_4():
    assert _validate_int_state(0, None) is None
    assert _validate_int_state(5, None) is None
    assert _validate_int_state(3, (2, 2)) is None
    assert _validate_int_state(0, (2, 2)) is None
    with pytest.raises(ValueError, match='non-negative'):
        _validate_int_state(-1, None)
    with pytest.raises(ValueError, match='maximum computational basis state'):
        _validate_int_state(4, (2, 2))
    with pytest.raises(ValueError, match='maximum computational basis state'):
        _validate_int_state(2, (2,))

def test_qsc_noobs_r1_fidelity_state_vectors_complex_s3_5():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    phi = np.array([0.8, 0.6 * np.exp(-1j * np.pi / 5)], dtype=complex)
    expected = np.abs(np.vdot(psi, phi)) ** 2
    got = fidelity(psi, phi)
    assert got == pytest.approx(expected, rel=1e-06, abs=1e-07)
    assert fidelity(psi, psi) == pytest.approx(1.0, abs=1e-09)
    assert fidelity(psi, np.exp(1j * 0.7) * psi) == pytest.approx(1.0, abs=1e-09)

def test_qsc_noobs_r1_fidelity_state_vectors_entangled_2q_s3_6():
    psi = np.array([1, 0, 0, np.exp(1j * np.pi / 3)], dtype=complex) / np.sqrt(2)
    phi = np.array([1, 0, 0, -1], dtype=complex) / np.sqrt(2)
    expected = np.abs(np.vdot(psi, phi)) ** 2
    got = fidelity(psi, phi, qid_shape=(2, 2))
    assert got == pytest.approx(expected, rel=1e-06, abs=1e-07)
    assert got == pytest.approx(0.25, abs=1e-07)

def test_qsc_noobs_r1_fidelity_density_matrices_complex_s3_7():
    rho = _rand_density(2, seed=11)
    sigma = _rand_density(2, seed=13)
    import scipy.linalg as sla
    r1 = sla.sqrtm(rho)
    r2 = sla.sqrtm(sigma)
    expected = np.sum(sla.svdvals(r1 @ r2)) ** 2
    got = fidelity(rho, sigma, qid_shape=(2,))
    assert got == pytest.approx(expected, rel=1e-06, abs=1e-07)
    assert fidelity(rho, rho, qid_shape=(2,)) == pytest.approx(1.0, abs=1e-06)

def test_qsc_noobs_r1_fidelity_mixed_vector_density_s3_8():
    psi = _rand_state(2, seed=17)
    rho = _rand_density(2, seed=19)
    expected = np.real(np.conjugate(psi) @ rho @ psi)
    got = fidelity(psi, rho, qid_shape=(2,))
    assert got == pytest.approx(expected, rel=1e-06, abs=1e-07)
    got2 = fidelity(rho, psi, qid_shape=(2,))
    assert got2 == pytest.approx(expected, rel=1e-06, abs=1e-07)

def test_qsc_noobs_r1_fidelity_pure_density_equals_vector_s3_9():
    psi = _rand_state(3, seed=23)
    rho = np.outer(psi, psi.conj())
    assert fidelity(psi, rho, qid_shape=(3,)) == pytest.approx(1.0, abs=1e-06)
    assert fidelity(rho, rho, qid_shape=(3,)) == pytest.approx(1.0, abs=1e-06)

def test_qsc_noobs_r1_fidelity_ambiguous_density_matrices_s3_10():
    rho = _rand_density(2, seed=29)
    sigma = _rand_density(2, seed=31)
    with pytest.raises(ValueError, match='ambiguous'):
        fidelity(rho, sigma)

def test_qsc_noobs_r1_fidelity_mismatched_dimensions_s3_11():
    psi = _rand_state(2, seed=37)
    phi = _rand_state(4, seed=41)
    with pytest.raises(ValueError):
        fidelity(psi, phi)

def test_qsc_noobs_r1_fidelity_qid_shape_mismatch_s3_12():
    psi = _rand_state(4, seed=43)
    phi = _rand_state(4, seed=47)
    with pytest.raises(ValueError, match='Invalid state dimension'):
        fidelity(psi, phi, qid_shape=(2,))

def test_qsc_noobs_r1_fidelity_validate_false_skips_checks_s3_13():
    psi = np.array([1.0, 0.0], dtype=complex)
    phi = np.array([2.0, 0.0], dtype=complex)
    got = fidelity(psi, phi, validate=False)
    assert got == pytest.approx(4.0, abs=1e-09)

def test_qsc_noobs_r1_numpy_arrays_conversion_vectors_s3_14():
    psi = _rand_state(2, seed=53)
    phi = _rand_state(2, seed=59)
    s1, s2 = _numpy_arrays_to_state_vectors_or_density_matrices(psi, phi, qid_shape=None, validate=True, atol=1e-07)
    np.testing.assert_allclose(s1, psi, atol=1e-12)
    np.testing.assert_allclose(s2, phi, atol=1e-12)

def test_qsc_noobs_r1_numpy_arrays_conversion_mixed_s3_15():
    psi = _rand_state(2, seed=61)
    rho = _rand_density(2, seed=67)
    s1, s2 = _numpy_arrays_to_state_vectors_or_density_matrices(psi, rho, qid_shape=(2,), validate=True, atol=1e-07)
    assert s1.ndim == 1
    assert s2.ndim == 2
    np.testing.assert_allclose(s1, psi, atol=1e-12)
    np.testing.assert_allclose(s2, rho, atol=1e-12)

def test_qsc_noobs_r1_numpy_arrays_conversion_reshapes_2d_vector_s3_16():
    psi = _rand_state(4, seed=71)
    psi_mat = psi.reshape(2, 2)
    phi = _rand_state(4, seed=73)
    s1, s2 = _numpy_arrays_to_state_vectors_or_density_matrices(psi_mat, phi, qid_shape=(2, 2), validate=True, atol=1e-07)
    assert s1.ndim == 1
    np.testing.assert_allclose(s1, psi, atol=1e-12)

def test_qsc_noobs_r1_numpy_arrays_conversion_ambiguous_raises_s3_17():
    rho = _rand_density(2, seed=79)
    sigma = _rand_density(2, seed=83)
    with pytest.raises(ValueError, match='ambiguous'):
        _numpy_arrays_to_state_vectors_or_density_matrices(rho, sigma, qid_shape=None, validate=True, atol=1e-07)

def test_qsc_noobs_r1_numpy_arrays_conversion_mismatched_dims_s3_18():
    psi = _rand_state(2, seed=89)
    phi = _rand_state(4, seed=97)
    with pytest.raises(ValueError, match='Mismatched dimensions'):
        _numpy_arrays_to_state_vectors_or_density_matrices(psi, phi, qid_shape=None, validate=True, atol=1e-07)

def test_qsc_noobs_r1_fidelity_helper_all_combinations_s3_19():
    psi = _rand_state(3, seed=101)
    phi = _rand_state(3, seed=103)
    rho = _rand_density(3, seed=107)
    sigma = _rand_density(3, seed=109)
    assert _fidelity_state_vectors_or_density_matrices(psi, phi) == pytest.approx(np.abs(np.vdot(psi, phi)) ** 2, rel=1e-06, abs=1e-07)
    assert _fidelity_state_vectors_or_density_matrices(psi, rho) == pytest.approx(np.real(np.conjugate(psi) @ rho @ psi), rel=1e-06, abs=1e-07)
    assert _fidelity_state_vectors_or_density_matrices(rho, psi) == pytest.approx(np.real(np.conjugate(psi) @ rho @ psi), rel=1e-06, abs=1e-07)
    import scipy.linalg as sla
    expected = np.sum(sla.svdvals(sla.sqrtm(rho) @ sla.sqrtm(sigma))) ** 2
    assert _fidelity_state_vectors_or_density_matrices(rho, sigma) == pytest.approx(expected, rel=1e-06, abs=1e-07)

def test_qsc_noobs_r1_von_neumann_entropy_pure_state_s3_20():
    psi = _rand_state(4, seed=113)
    assert von_neumann_entropy(psi) == pytest.approx(0.0, abs=1e-09)

def test_qsc_noobs_r1_von_neumann_entropy_maximally_mixed_s3_21():
    rho = np.eye(4, dtype=complex) / 4
    assert von_neumann_entropy(rho) == pytest.approx(2.0, abs=1e-09)

def test_qsc_noobs_r1_von_neumann_entropy_complex_density_matrix_s3_22():
    rho = _rand_density(3, seed=127)
    eigs = np.linalg.eigvalsh(rho)
    eigs = np.abs(eigs)
    expected = -np.sum(eigs * np.log2(eigs + 1e-300))
    got = von_neumann_entropy(rho)
    assert got == pytest.approx(expected, rel=1e-06, abs=1e-07)
    assert 0.0 < got < np.log2(3) + 1e-06

def test_qsc_noobs_r1_von_neumann_entropy_unitary_invariance_s3_23():
    rho = _rand_density(3, seed=131)
    U = _rand_unitary(3, seed=137)
    rho2 = U @ rho @ U.conj().T
    assert von_neumann_entropy(rho) == pytest.approx(von_neumann_entropy(rho2), rel=1e-06, abs=1e-07)

def test_qsc_noobs_r1_von_neumann_entropy_invalid_trace_s3_24():
    bad = np.eye(2, dtype=complex) * 2
    with pytest.raises(ValueError, match='trace'):
        von_neumann_entropy(bad)

def test_qsc_noobs_r1_von_neumann_entropy_validate_false_s3_25():
    bad_vec = np.array([2.0, 0.0], dtype=complex)
    assert von_neumann_entropy(bad_vec, validate=False) == 0.0

def test_qsc_noobs_r1_entanglement_fidelity_identity_channel_s3_26():
    assert entanglement_fidelity(cirq.I) == pytest.approx(1.0, abs=1e-09)

def test_qsc_noobs_r1_entanglement_fidelity_depolarizing_channel_s3_27():
    p = 0.3
    ks = [np.sqrt(1 - p) * np.eye(2, dtype=complex), np.sqrt(p / 3) * cirq.unitary(cirq.X), np.sqrt(p / 3) * cirq.unitary(cirq.Y), np.sqrt(p / 3) * cirq.unitary(cirq.Z)]
    channel = cirq.KrausChannel(ks)
    expected = np.abs(np.trace(ks[0])) ** 2 / 4
    got = entanglement_fidelity(channel)
    assert got == pytest.approx(expected, rel=1e-06, abs=1e-07)
    assert got == pytest.approx(1 - p, rel=1e-06, abs=1e-07)

def test_qsc_noobs_r1_entanglement_fidelity_amplitude_damping_s3_28():
    gamma = 0.25
    k0 = np.array([[1, 0], [0, np.sqrt(1 - gamma)]], dtype=complex)
    k1 = np.array([[0, np.sqrt(gamma)], [0, 0]], dtype=complex)
    channel = cirq.KrausChannel([k0, k1])
    expected = (np.abs(np.trace(k0)) ** 2 + np.abs(np.trace(k1)) ** 2) / 4
    got = entanglement_fidelity(channel)
    assert got == pytest.approx(expected, rel=1e-06, abs=1e-07)

def test_qsc_noobs_r1_entanglement_fidelity_two_qubit_unitary_s3_29():
    U = _rand_unitary(4, seed=151)
    gate = cirq.MatrixGate(U)
    expected = np.abs(np.trace(U)) ** 2 / 16
    got = entanglement_fidelity(gate)
    assert got == pytest.approx(expected, rel=1e-06, abs=1e-07)

# === Segment 4 ===
import numpy as np
import pytest
import cirq
from cirq.qis.measures import fidelity, von_neumann_entropy, entanglement_fidelity, _sqrt_positive_semidefinite_matrix, _validate_int_state, _validate_product_state, _fidelity_state_vectors_or_density_matrices, _numpy_arrays_to_state_vectors_or_density_matrices

def _rand_density_s4(d: int, seed: int=42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    return rho / np.trace(rho)

def _rand_unitary_s4(d: int, seed: int=42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _rand_state_s4(d: int, seed: int=42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    return v / np.linalg.norm(v)

def test_qsc_noobs_r1_von_neumann_entropy_quantum_state_wrapper_s4_1():
    rho = _rand_density_s4(2, seed=139)
    qs = cirq.density_matrix(rho)
    assert von_neumann_entropy(qs) == pytest.approx(von_neumann_entropy(rho), rel=1e-06, abs=1e-07)

# === Segment 5 ===
import numpy as np
import pytest
import cirq
from cirq.qis.measures import fidelity, von_neumann_entropy, entanglement_fidelity, _sqrt_positive_semidefinite_matrix, _validate_int_state, _validate_product_state, _fidelity_state_vectors_or_density_matrices, _numpy_arrays_to_state_vectors_or_density_matrices

def _rand_density_s5(d: int, seed: int=42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    return rho / np.trace(rho)

def _rand_unitary_s5(d: int, seed: int=42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _rand_state_s5(d: int, seed: int=42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    return v / np.linalg.norm(v)

def test_qsc_noobs_r2_fidelity_product_state_values_s5_1():
    q0, q1 = cirq.LineQubit.range(2)
    s1 = cirq.KET_PLUS(q0) * cirq.KET_ZERO(q1)
    s2 = cirq.KET_PLUS(q0) * cirq.KET_ZERO(q1)
    assert fidelity(s1, s2) == pytest.approx(1.0, abs=1e-09)
    s3 = cirq.KET_MINUS(q0) * cirq.KET_ZERO(q1)
    assert fidelity(s1, s3) == pytest.approx(0.0, abs=1e-09)
    s4 = cirq.KET_ZERO(q0) * cirq.KET_ZERO(q1)
    assert fidelity(s1, s4) == pytest.approx(0.5, abs=1e-09)
    s5 = cirq.KET_ZERO(q0) * cirq.KET_ONE(q1)
    assert fidelity(s1, s5) == pytest.approx(0.0, abs=1e-09)
    s6 = cirq.KET_ZERO(q0) * cirq.KET_ZERO(q1)
    s7 = cirq.KET_PLUS(q0) * cirq.KET_PLUS(q1)
    assert fidelity(s6, s7) == pytest.approx(0.25, abs=1e-09)

def test_qsc_noobs_r2_fidelity_product_state_validate_qid_shape_s5_2():
    q0, q1 = cirq.LineQubit.range(2)
    s1 = cirq.KET_ZERO(q0) * cirq.KET_ZERO(q1)
    s2 = cirq.KET_ONE(q0) * cirq.KET_ONE(q1)
    assert fidelity(s1, s2, qid_shape=(2, 2)) == pytest.approx(0.0, abs=1e-09)
    with pytest.raises(ValueError, match='Invalid state for given qid shape'):
        fidelity(s1, s2, qid_shape=(2, 3))

def test_qsc_noobs_r2_fidelity_product_state_complex_phase_s5_3():
    q = cirq.LineQubit(0)
    v = np.array([1.0, 1j], dtype=complex) / np.sqrt(2)
    s1 = cirq.KET_ZERO(q)
    s2 = cirq.KET_ONE(q)
    assert fidelity(s1, s2) == pytest.approx(0.0, abs=1e-09)
    assert fidelity(s1, s1) == pytest.approx(1.0, abs=1e-09)

def test_qsc_noobs_r2_fidelity_numpy_arrays_state_vectors_s5_4():
    psi = _rand_state_s5(4, seed=7)
    phi = _rand_state_s5(4, seed=11)
    expected = np.abs(np.vdot(psi, phi)) ** 2
    assert fidelity(psi, phi) == pytest.approx(expected, abs=1e-09)
    assert fidelity(psi, psi) == pytest.approx(1.0, abs=1e-09)

def test_qsc_noobs_r2_fidelity_numpy_arrays_mixed_s5_5():
    psi = _rand_state_s5(3, seed=19)
    rho = _rand_density_s5(3, seed=23)
    expected = np.real(np.conjugate(psi) @ rho @ psi)
    assert fidelity(psi, rho) == pytest.approx(expected, abs=1e-09)
    assert fidelity(rho, psi) == pytest.approx(expected, abs=1e-09)

def test_qsc_noobs_r2_fidelity_numpy_arrays_qid_shape_s5_6():
    psi = _rand_state_s5(4, seed=29)
    phi = _rand_state_s5(4, seed=31)
    expected = np.abs(np.vdot(psi, phi)) ** 2
    assert fidelity(psi, phi, qid_shape=(2, 2)) == pytest.approx(expected, abs=1e-09)

def test_qsc_noobs_r2_fidelity_infer_qid_shape_failure_s5_7():

    class _Bad:
        pass
    with pytest.raises(ValueError, match='Failed to infer the qid shape'):
        fidelity(_Bad(), _Bad())

def test_qsc_noobs_r2_fidelity_helper_all_branches_s5_8():
    psi = _rand_state_s5(3, seed=73)
    phi = _rand_state_s5(3, seed=79)
    rho = _rand_density_s5(3, seed=83)
    sigma = _rand_density_s5(3, seed=89)
    assert _fidelity_state_vectors_or_density_matrices(psi, phi) == pytest.approx(np.abs(np.vdot(psi, phi)) ** 2, abs=1e-09)
    assert _fidelity_state_vectors_or_density_matrices(psi, rho) == pytest.approx(np.real(np.conjugate(psi) @ rho @ psi), abs=1e-09)
    assert _fidelity_state_vectors_or_density_matrices(rho, psi) == pytest.approx(np.real(np.conjugate(psi) @ rho @ psi), abs=1e-09)
    from scipy import linalg
    r1 = linalg.sqrtm(rho)
    r2 = linalg.sqrtm(sigma)
    expected = np.sum(linalg.svdvals(r1 @ r2)) ** 2
    assert _fidelity_state_vectors_or_density_matrices(rho, sigma) == pytest.approx(expected, abs=1e-07)

def test_qsc_noobs_r2_fidelity_int_states_s5_9():
    assert fidelity(0, 0) == 1.0
    assert fidelity(0, 1) == 0.0
    assert fidelity(3, 3, qid_shape=(2, 2)) == 1.0
    assert fidelity(3, 2, qid_shape=(2, 2)) == 0.0
    with pytest.raises(ValueError, match='must be non-negative'):
        fidelity(-1, 0)
    with pytest.raises(ValueError, match='Invalid state for given qid shape'):
        fidelity(4, 0, qid_shape=(2, 2))

def test_qsc_noobs_r2_von_neumann_entropy_density_matrix_s5_10():
    psi = _rand_state_s5(2, seed=97)
    rho_pure = np.outer(psi, psi.conj())
    assert von_neumann_entropy(rho_pure) == pytest.approx(0.0, abs=1e-09)
    rho_mixed = np.eye(4, dtype=complex) / 4
    assert von_neumann_entropy(rho_mixed) == pytest.approx(2.0, abs=1e-09)
    rho = _rand_density_s5(3, seed=101)
    eigs = np.linalg.eigvalsh(rho)
    expected = -np.sum(np.abs(eigs) * np.log2(np.abs(eigs) + 1e-300))
    from scipy import stats
    expected = stats.entropy(np.abs(eigs), base=2)
    assert von_neumann_entropy(rho) == pytest.approx(expected, abs=1e-09)

def test_qsc_noobs_r2_von_neumann_entropy_validation_error_s5_11():
    bad = np.eye(2, dtype=complex) * 2
    with pytest.raises(ValueError, match='Density matrix does not have trace 1'):
        von_neumann_entropy(bad)

def test_qsc_noobs_r2_entanglement_fidelity_identity_and_unitary_s5_12():
    q = cirq.LineQubit(0)
    assert entanglement_fidelity(cirq.I(q)) == pytest.approx(1.0, abs=1e-09)
    assert entanglement_fidelity(cirq.X(q)) == pytest.approx(0.0, abs=1e-09)
    assert entanglement_fidelity(cirq.Z(q)) == pytest.approx(0.0, abs=1e-09)
    assert entanglement_fidelity(cirq.H(q)) == pytest.approx(0.0, abs=1e-09)

def test_qsc_noobs_r2_entanglement_fidelity_complex_unitary_s5_13():
    q = cirq.LineQubit(0)
    U = _rand_unitary_s5(2, seed=109)
    gate = cirq.MatrixGate(U)
    expected = np.abs(np.trace(U)) ** 2 / 4
    assert entanglement_fidelity(gate(q)) == pytest.approx(expected, abs=1e-09)

def test_qsc_noobs_r2_entanglement_fidelity_two_qubit_s5_14():
    q0, q1 = cirq.LineQubit.range(2)
    U = _rand_unitary_s5(4, seed=113)
    gate = cirq.MatrixGate(U)
    expected = np.abs(np.trace(U)) ** 2 / 16
    assert entanglement_fidelity(gate(q0, q1)) == pytest.approx(expected, abs=1e-09)

def test_qsc_noobs_r2_sqrt_psd_matrix_s5_15():
    rho = _rand_density_s5(3, seed=127)
    sqrt_rho = _sqrt_positive_semidefinite_matrix(rho)
    np.testing.assert_allclose(sqrt_rho @ sqrt_rho, rho, rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(sqrt_rho, sqrt_rho.conj().T, rtol=1e-07, atol=1e-08)
    eigs_rho = np.sort(np.linalg.eigvalsh(rho))
    eigs_sqrt = np.sort(np.linalg.eigvalsh(sqrt_rho))
    np.testing.assert_allclose(eigs_sqrt, np.sqrt(np.abs(eigs_rho)), rtol=1e-07, atol=1e-08)

def test_qsc_noobs_r2_validate_int_state_s5_16():
    assert _validate_int_state(0, None) is None
    assert _validate_int_state(3, (2, 2)) is None
    with pytest.raises(ValueError, match='must be non-negative'):
        _validate_int_state(-1, None)
    with pytest.raises(ValueError, match='Invalid state for given qid shape'):
        _validate_int_state(4, (2, 2))
    with pytest.raises(ValueError, match='Invalid state for given qid shape'):
        _validate_int_state(2, (2,))

def test_qsc_noobs_r2_von_neumann_entropy_unitary_invariance_s5_17():
    rho = _rand_density_s5(3, seed=191)
    V = _rand_unitary_s5(3, seed=193)
    s1 = von_neumann_entropy(rho)
    s2 = von_neumann_entropy(V @ rho @ V.conj().T)
    assert s1 == pytest.approx(s2, abs=1e-09)

def test_qsc_noobs_r2_von_neumann_entropy_bounds_s5_18():
    rho = _rand_density_s5(4, seed=197)
    s = von_neumann_entropy(rho)
    assert 0.0 <= s <= np.log2(4) + 1e-09

# === Segment 6 ===
import numpy as np
import pytest
import cirq
from cirq.qis.measures import fidelity, von_neumann_entropy, entanglement_fidelity, _sqrt_positive_semidefinite_matrix, _validate_int_state, _validate_product_state, _fidelity_state_vectors_or_density_matrices, _numpy_arrays_to_state_vectors_or_density_matrices

def _rand_density_s6(d: int, seed: int=42) -> np.ndarray:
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

def _rand_state_s6(d: int, seed: int=42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    return v / np.linalg.norm(v)

def test_qsc_noobs_r2_fidelity_numpy_arrays_density_matrices_s6_1():
    rho = _rand_density_s6(3, seed=13)
    sigma = _rand_density_s6(3, seed=17)
    from scipy import linalg
    r1 = linalg.sqrtm(rho)
    r2 = linalg.sqrtm(sigma)
    expected = np.sum(linalg.svdvals(r1 @ r2)) ** 2
    dm_rho = cirq.density_matrix(rho, qid_shape=(3,))
    dm_sigma = cirq.density_matrix(sigma, qid_shape=(3,))
    assert fidelity(dm_rho, dm_sigma) == pytest.approx(expected, abs=1e-07)
    assert fidelity(dm_rho, dm_rho) == pytest.approx(1.0, abs=1e-07)

def test_qsc_noobs_r2_fidelity_infer_qid_shape_and_quantum_state_s6_2():
    psi = _rand_state_s6(4, seed=37)
    phi = _rand_state_s6(4, seed=41)
    sv1 = cirq.quantum_state(psi, qid_shape=(2, 2))
    sv2 = cirq.quantum_state(phi, qid_shape=(2, 2))
    expected = np.abs(np.vdot(psi, phi)) ** 2
    assert fidelity(sv1, sv2) == pytest.approx(expected, abs=1e-09)

def test_qsc_noobs_r2_fidelity_quantum_state_density_matrix_s6_3():
    rho = _rand_density_s6(2, seed=43)
    sigma = _rand_density_s6(2, seed=47)
    dm1 = cirq.density_matrix(rho, qid_shape=(2,))
    dm2 = cirq.density_matrix(sigma, qid_shape=(2,))
    from scipy import linalg
    r1 = linalg.sqrtm(rho)
    r2 = linalg.sqrtm(sigma)
    expected = np.sum(linalg.svdvals(r1 @ r2)) ** 2
    assert fidelity(dm1, dm2) == pytest.approx(expected, abs=1e-07)

def test_qsc_noobs_r2_fidelity_quantum_state_explicit_qid_shape_s6_4():
    psi = _rand_state_s6(4, seed=53)
    phi = _rand_state_s6(4, seed=59)
    sv1 = cirq.quantum_state(psi, qid_shape=(2, 2))
    sv2 = cirq.quantum_state(phi, qid_shape=(2, 2))
    expected = np.abs(np.vdot(psi, phi)) ** 2
    assert fidelity(sv1, sv2, qid_shape=(2, 2)) == pytest.approx(expected, abs=1e-09)
