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

def test_qsc_r1_aic_L240_statevec_density_complex_phase_s3_1():
    """L240: np.real(np.conjugate(state1) @ state2 @ state1).

    Use a complex statevector with nontrivial phases and a complex
    non-diagonal density matrix.  np.conjugate(state1) must NOT collapse
    to identity, so we assert the exact quantitative value.
    """
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    phi = np.array([0.8 * np.exp(1j * np.pi / 5), 0.6 * np.exp(-1j * np.pi / 7)], dtype=complex)
    phi = phi / np.linalg.norm(phi)
    rho = np.outer(phi, phi.conj())
    assert not np.allclose(np.conjugate(psi), psi)
    got = _fidelity_state_vectors_or_density_matrices(psi, rho)
    expected = np.abs(np.vdot(psi, phi)) ** 2
    np.testing.assert_allclose(got, expected, rtol=1e-09, atol=1e-12)
    got_pub = fidelity(psi, rho, qid_shape=(2,))
    np.testing.assert_allclose(got_pub, expected, rtol=1e-09, atol=1e-12)
    assert 0.0 < got < 1.0

def test_qsc_r1_aic_L240_conjugate_not_identity_s3_2():
    """Explicitly demonstrate that np.conjugate(state1) != state1 for our input,
    and that using state1 (without conjugate) would give a different answer."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    phi = np.array([0.8 * np.exp(1j * np.pi / 5), 0.6 * np.exp(-1j * np.pi / 7)], dtype=complex)
    phi = phi / np.linalg.norm(phi)
    rho = np.outer(phi, phi.conj())
    correct = np.real(np.conjugate(psi) @ rho @ psi)
    collapsed = np.real(psi @ rho @ psi)
    assert not np.isclose(correct, collapsed, atol=1e-06)
    got = _fidelity_state_vectors_or_density_matrices(psi, rho)
    np.testing.assert_allclose(got, correct, rtol=1e-09, atol=1e-12)

def test_qsc_r1_aic_L243_density_statevec_complex_phase_s3_3():
    """L243: np.real(np.conjugate(state2) @ state1 @ state2).

    Mirror of L240: state1 is a density matrix, state2 is a statevector.
    """
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    phi = np.array([0.8 * np.exp(1j * np.pi / 5), 0.6 * np.exp(-1j * np.pi / 7)], dtype=complex)
    phi = phi / np.linalg.norm(phi)
    rho = np.outer(phi, phi.conj())
    assert not np.allclose(np.conjugate(psi), psi)
    got = _fidelity_state_vectors_or_density_matrices(rho, psi)
    expected = np.abs(np.vdot(psi, phi)) ** 2
    np.testing.assert_allclose(got, expected, rtol=1e-09, atol=1e-12)
    got_pub = fidelity(rho, psi, qid_shape=(2,))
    np.testing.assert_allclose(got_pub, expected, rtol=1e-09, atol=1e-12)
    assert 0.0 < got < 1.0

def test_qsc_r1_aic_L243_conjugate_not_identity_s3_4():
    """Show that conjugate(state2) != state2 and that the collapsed version
    would give a different answer."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    phi = np.array([0.8 * np.exp(1j * np.pi / 5), 0.6 * np.exp(-1j * np.pi / 7)], dtype=complex)
    phi = phi / np.linalg.norm(phi)
    rho = np.outer(phi, phi.conj())
    correct = np.real(np.conjugate(psi) @ rho @ psi)
    collapsed = np.real(psi @ rho @ psi)
    assert not np.isclose(correct, collapsed, atol=1e-06)
    got = _fidelity_state_vectors_or_density_matrices(rho, psi)
    np.testing.assert_allclose(got, correct, rtol=1e-09, atol=1e-12)

def test_qsc_r1_aic_L240_L243_symmetry_and_swap_s3_5():
    """Fidelity is symmetric: f(vec, rho) == f(rho, vec)."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    phi = np.array([0.8 * np.exp(1j * np.pi / 5), 0.6 * np.exp(-1j * np.pi / 7)], dtype=complex)
    phi = phi / np.linalg.norm(phi)
    rho = np.outer(phi, phi.conj())
    f1 = _fidelity_state_vectors_or_density_matrices(psi, rho)
    f2 = _fidelity_state_vectors_or_density_matrices(rho, psi)
    np.testing.assert_allclose(f1, f2, rtol=1e-09, atol=1e-12)

def test_qsc_r1_aic_L240_L243_three_dim_complex_s3_6():
    """Use d=3 complex inputs to further stress the conjugate branches."""
    rng = np.random.default_rng(42)
    psi = rng.normal(size=3) + 1j * rng.normal(size=3)
    psi = psi / np.linalg.norm(psi)
    phi = rng.normal(size=3) + 1j * rng.normal(size=3)
    phi = phi / np.linalg.norm(phi)
    rho = np.outer(phi, phi.conj())
    assert not np.allclose(np.conjugate(psi), psi)
    expected = np.abs(np.vdot(psi, phi)) ** 2
    f1 = _fidelity_state_vectors_or_density_matrices(psi, rho)
    f2 = _fidelity_state_vectors_or_density_matrices(rho, psi)
    np.testing.assert_allclose(f1, expected, rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(f2, expected, rtol=1e-09, atol=1e-12)

def test_qsc_r1_fidelity_statevec_statevec_complex_s3_7():
    """Pure state-vector fidelity: |<psi|phi>|^2 with complex phases."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    phi = np.array([0.8 * np.exp(1j * np.pi / 5), 0.6 * np.exp(-1j * np.pi / 7)], dtype=complex)
    phi = phi / np.linalg.norm(phi)
    expected = np.abs(np.vdot(psi, phi)) ** 2
    got = _fidelity_state_vectors_or_density_matrices(psi, phi)
    np.testing.assert_allclose(got, expected, rtol=1e-09, atol=1e-12)
    got_pub = fidelity(psi, phi, qid_shape=(2,))
    np.testing.assert_allclose(got_pub, expected, rtol=1e-09, atol=1e-12)

def test_qsc_r1_fidelity_density_density_complex_s3_8():
    """Density-density fidelity via sqrtm/SVD oracle."""
    rng = np.random.default_rng(7)
    d = 2
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho1 = A @ A.conj().T
    rho1 = rho1 / np.trace(rho1)
    B = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho2 = B @ B.conj().T
    rho2 = rho2 / np.trace(rho2)
    got = _fidelity_state_vectors_or_density_matrices(rho1, rho2)
    import scipy.linalg as sla
    s1 = sla.sqrtm(rho1)
    s2 = sla.sqrtm(rho2)
    expected = np.sum(sla.svdvals(s1 @ s2)) ** 2
    np.testing.assert_allclose(got, expected, rtol=1e-06, atol=1e-08)
    got2 = _fidelity_state_vectors_or_density_matrices(rho2, rho1)
    np.testing.assert_allclose(got, got2, rtol=1e-06, atol=1e-08)

def test_qsc_r1_fidelity_identical_states_is_one_s3_9():
    """fidelity(x, x) == 1 for complex pure and mixed states."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    rho = np.outer(psi, psi.conj())
    np.testing.assert_allclose(fidelity(psi, psi, qid_shape=(2,)), 1.0, atol=1e-09)
    np.testing.assert_allclose(fidelity(rho, rho, qid_shape=(2,)), 1.0, atol=1e-06)
    np.testing.assert_allclose(fidelity(psi, rho, qid_shape=(2,)), 1.0, atol=1e-09)
    np.testing.assert_allclose(fidelity(rho, psi, qid_shape=(2,)), 1.0, atol=1e-09)

def test_qsc_r1_fidelity_orthogonal_states_is_zero_s3_10():
    """fidelity of orthogonal complex states is 0."""
    psi = np.array([1.0, 0.0], dtype=complex)
    phi = np.array([0.0, np.exp(1j * np.pi / 3)], dtype=complex)
    np.testing.assert_allclose(fidelity(psi, phi, qid_shape=(2,)), 0.0, atol=1e-09)

def test_qsc_r1_fidelity_int_states_s3_11():
    """Integer states: fidelity(0,0)==1, fidelity(0,1)==0."""
    assert fidelity(0, 0) == 1.0
    assert fidelity(0, 1) == 0.0
    assert fidelity(3, 3) == 1.0
    assert fidelity(2, 5) == 0.0

def test_qsc_r1_fidelity_int_state_validation_s3_12():
    """Negative int state raises ValueError."""
    with pytest.raises(ValueError, match='non-negative'):
        _validate_int_state(-1, None)
    with pytest.raises(ValueError, match='non-negative'):
        fidelity(-1, 0)
    with pytest.raises(ValueError, match='non-negative'):
        fidelity(0, -3)

def test_qsc_r1_validate_int_state_qid_shape_s3_13():
    """Int state >= dim raises ValueError."""
    with pytest.raises(ValueError, match='maximum computational basis state'):
        _validate_int_state(4, (2, 2))
    _validate_int_state(3, (2, 2))
    _validate_int_state(0, (2, 2))

def test_qsc_r1_fidelity_product_states_s3_14():
    """Product state fidelity: product of |<s1|s2>|^2 over qubits."""
    q0, q1 = cirq.LineQubit.range(2)
    ps1 = cirq.KET_PLUS(q0) * cirq.KET_ZERO(q1)
    ps2 = cirq.KET_PLUS(q0) * cirq.KET_ZERO(q1)
    np.testing.assert_allclose(fidelity(ps1, ps2), 1.0, atol=1e-09)
    ps3 = cirq.KET_MINUS(q0) * cirq.KET_ZERO(q1)
    np.testing.assert_allclose(fidelity(ps1, ps3), 0.0, atol=1e-09)

def test_qsc_r1_fidelity_product_state_mismatched_qubits_s3_15():
    """Mismatched number of qubits in product states raises ValueError."""
    q0, q1 = cirq.LineQubit.range(2)
    ps1 = cirq.KET_ZERO(q0)
    ps2 = cirq.KET_ZERO(q0) * cirq.KET_ZERO(q1)
    with pytest.raises(ValueError, match='Mismatched number of qubits'):
        fidelity(ps1, ps2)

def test_qsc_r1_validate_product_state_qid_shape_s3_16():
    """Product state with wrong qid_shape raises ValueError."""
    q0 = cirq.LineQubit(0)
    ps = cirq.KET_ZERO(q0)
    with pytest.raises(ValueError, match='Invalid state for given qid shape'):
        _validate_product_state(ps, (3,))
    _validate_product_state(ps, (2,))

def test_qsc_r1_von_neumann_entropy_pure_state_s3_17():
    """Pure state has zero entropy."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    np.testing.assert_allclose(von_neumann_entropy(psi, qid_shape=(2,)), 0.0, atol=1e-09)

def test_qsc_r1_von_neumann_entropy_maximally_mixed_s3_18():
    """Maximally mixed 2-dim state has entropy 1 bit."""
    rho = np.eye(2, dtype=complex) / 2
    np.testing.assert_allclose(von_neumann_entropy(rho), 1.0, atol=1e-09)

def test_qsc_r1_von_neumann_entropy_complex_mixed_s3_19():
    """Complex mixed state entropy matches eigenvalue-based oracle."""
    rng = np.random.default_rng(11)
    d = 3
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    got = von_neumann_entropy(rho)
    eigs = np.linalg.eigvalsh(rho)
    eigs = np.abs(eigs)
    eigs = eigs[eigs > 1e-12]
    expected = -np.sum(eigs * np.log2(eigs))
    np.testing.assert_allclose(got, expected, rtol=1e-09, atol=1e-09)

def test_qsc_r1_von_neumann_entropy_bad_trace_s3_20():
    """Density matrix with trace != 1 raises ValueError."""
    rho = np.eye(2, dtype=complex) * 2.0
    with pytest.raises(ValueError, match='trace'):
        von_neumann_entropy(rho)

def test_qsc_r1_sqrt_psd_matrix_complex_s3_21():
    """sqrt of a complex PSD matrix: S @ S == mat."""
    rng = np.random.default_rng(3)
    d = 3
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    mat = A @ A.conj().T
    mat = mat / np.trace(mat)
    s = _sqrt_positive_semidefinite_matrix(mat)
    np.testing.assert_allclose(s @ s, mat, rtol=1e-06, atol=1e-08)
    np.testing.assert_allclose(s, s.conj().T, rtol=1e-06, atol=1e-08)

def test_qsc_r1_sqrt_psd_matrix_identity_s3_22():
    """sqrt(I) == I."""
    s = _sqrt_positive_semidefinite_matrix(np.eye(2, dtype=complex))
    np.testing.assert_allclose(s, np.eye(2), rtol=1e-09, atol=1e-09)

def test_qsc_r1_entanglement_fidelity_identity_channel_s3_23():
    """Entanglement fidelity of identity channel on 1 qubit is 1."""
    q = cirq.LineQubit(0)
    op = cirq.I(q)
    np.testing.assert_allclose(entanglement_fidelity(op), 1.0, atol=1e-09)

def test_qsc_r1_entanglement_fidelity_depolarizing_s3_24():
    """Entanglement fidelity of depolarizing channel with p=1 is 1/4 for 1 qubit."""
    q = cirq.LineQubit(0)
    ks = [np.sqrt(0.25) * cirq.unitary(g).astype(complex) for g in (cirq.I, cirq.X, cirq.Y, cirq.Z)]
    op = cirq.KrausChannel.from_channel(cirq.KrausChannel(ks))
    got = entanglement_fidelity(op)
    np.testing.assert_allclose(got, 0.25, atol=1e-09)

def test_qsc_r1_entanglement_fidelity_generic_kraus_s3_25():
    """Entanglement fidelity matches sum |tr(k)|^2 / 4^n oracle."""
    q = cirq.LineQubit(0)
    rng = np.random.default_rng(5)
    ks = []
    for _ in range(2):
        m = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
        ks.append(m)
    op = cirq.KrausChannel(ks)
    got = entanglement_fidelity(op)
    expected = sum((np.abs(np.trace(k)) ** 2 for k in ks)) / 4.0
    np.testing.assert_allclose(got, expected, rtol=1e-09, atol=1e-09)

def test_qsc_r1_numpy_arrays_to_states_ambiguous_s3_26():
    """Two same-shape 2D arrays with qid_shape=None raise ValueError."""
    rho = np.eye(2, dtype=complex) / 2
    with pytest.raises(ValueError, match='ambiguous'):
        _numpy_arrays_to_state_vectors_or_density_matrices(rho, rho, qid_shape=None, validate=True, atol=1e-07)

def test_qsc_r1_numpy_arrays_to_states_mismatched_dims_s3_27():
    """Mismatched dimensions raise ValueError."""
    v1 = np.array([1.0, 0.0], dtype=complex)
    v2 = np.array([1.0, 0.0, 0.0, 0.0], dtype=complex)
    with pytest.raises(ValueError, match='Mismatched dimensions'):
        _numpy_arrays_to_state_vectors_or_density_matrices(v1, v2, qid_shape=None, validate=True, atol=1e-07)

def test_qsc_r1_numpy_arrays_to_states_qid_shape_mismatch_s3_28():
    """qid_shape inconsistent with dim raises ValueError."""
    v1 = np.array([1.0, 0.0], dtype=complex)
    v2 = np.array([1.0, 0.0], dtype=complex)
    with pytest.raises(ValueError, match='Invalid state dimension'):
        _numpy_arrays_to_state_vectors_or_density_matrices(v1, v2, qid_shape=(3,), validate=True, atol=1e-07)

def test_qsc_r1_fidelity_ndarray_complex_dispatch_s3_29():
    """fidelity on complex ndarrays dispatches through the numpy path."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    phi = np.array([0.8 * np.exp(1j * np.pi / 5), 0.6 * np.exp(-1j * np.pi / 7)], dtype=complex)
    phi = phi / np.linalg.norm(phi)
    expected = np.abs(np.vdot(psi, phi)) ** 2
    got = fidelity(psi, phi, qid_shape=(2,))
    np.testing.assert_allclose(got, expected, rtol=1e-09, atol=1e-12)

def test_qsc_r1_fidelity_qid_shape_inference_failure_s3_30():
    """Uninferable qid shape raises ValueError."""
    v1 = np.array([1.0, 0.0], dtype=complex)
    v2 = np.array([1.0, 0.0, 0.0], dtype=complex)
    with pytest.raises(ValueError):
        fidelity(v1, v2)

def test_qsc_r1_fidelity_validate_false_skips_checks_s3_31():
    """validate=False skips validation (allows unnormalized input)."""
    psi = np.array([1.0, 1.0], dtype=complex)
    phi = np.array([1.0, 0.0], dtype=complex)
    got = fidelity(psi, phi, qid_shape=(2,), validate=False)
    np.testing.assert_allclose(got, 1.0, atol=1e-09)

def test_qsc_r1_fidelity_2d_reshaped_ndarray_s3_32():
    """A 2D non-square ndarray is reshaped to a vector."""
    psi = np.array([[0.6], [0.8 * np.exp(1j * np.pi / 3)]], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    phi = np.array([0.8 * np.exp(1j * np.pi / 5), 0.6 * np.exp(-1j * np.pi / 7)], dtype=complex)
    phi = phi / np.linalg.norm(phi)
    expected = np.abs(np.vdot(psi.reshape(-1), phi)) ** 2
    got = fidelity(psi, phi, qid_shape=(2,))
    np.testing.assert_allclose(got, expected, rtol=1e-09, atol=1e-12)

def test_qsc_r1_fidelity_2qubit_entangled_s3_33():
    """2-qubit entangled state fidelity with complex phases."""
    psi = np.zeros(4, dtype=complex)
    psi[0] = 1.0 / np.sqrt(2)
    psi[3] = np.exp(1j * np.pi / 3) / np.sqrt(2)
    phi = np.zeros(4, dtype=complex)
    phi[0] = 1.0 / np.sqrt(2)
    phi[3] = np.exp(-1j * np.pi / 5) / np.sqrt(2)
    expected = np.abs(np.vdot(psi, phi)) ** 2
    got = fidelity(psi, phi, qid_shape=(2, 2))
    np.testing.assert_allclose(got, expected, rtol=1e-09, atol=1e-12)

def test_qsc_r1_von_neumann_entropy_validate_false_s3_34():
    """validate=False skips trace check."""
    rho = np.eye(2, dtype=complex) * 2.0
    got = von_neumann_entropy(rho, validate=False)
    np.testing.assert_allclose(got, 1.0, atol=1e-09)

def test_qsc_r1_entanglement_fidelity_2qubit_s3_35():
    """Entanglement fidelity of 2-qubit identity channel is 1."""
    q0, q1 = cirq.LineQubit.range(2)
    op = cirq.IdentityGate(2).on(q0, q1)
    np.testing.assert_allclose(entanglement_fidelity(op), 1.0, atol=1e-09)

def test_qsc_r1_entanglement_fidelity_2qubit_generic_s3_36():
    """Entanglement fidelity of 2-qubit channel matches oracle."""
    q0, q1 = cirq.LineQubit.range(2)
    rng = np.random.default_rng(9)
    ks = []
    for _ in range(2):
        m = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
        ks.append(m)
    op = cirq.KrausChannel(ks)
    got = entanglement_fidelity(op)
    expected = sum((np.abs(np.trace(k)) ** 2 for k in ks)) / 16.0
    np.testing.assert_allclose(got, expected, rtol=1e-09, atol=1e-09)

# === Segment 4 ===
import numpy as np
import pytest
import cirq
from cirq.qis.measures import fidelity, von_neumann_entropy, entanglement_fidelity, _sqrt_positive_semidefinite_matrix, _validate_int_state, _validate_product_state, _fidelity_state_vectors_or_density_matrices, _numpy_arrays_to_state_vectors_or_density_matrices

def test_qsc_r1_numpy_arrays_to_states_vector_matrix_mix_s4_1():
    """Vector + matrix with matching dims: matrix reshaped to vector."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    rho = np.outer(psi, psi.conj())
    s1, s2 = _numpy_arrays_to_state_vectors_or_density_matrices(rho, psi, qid_shape=(2,), validate=True, atol=1e-07)
    if s1.ndim == 1:
        np.testing.assert_allclose(s1, psi, rtol=1e-09, atol=1e-09)
    else:
        np.testing.assert_allclose(s1, rho, rtol=1e-09, atol=1e-09)
    assert s2.ndim == 1
    np.testing.assert_allclose(s2, psi, rtol=1e-09, atol=1e-09)

def test_qsc_r1_fidelity_density_matrix_objects_s4_2():
    """fidelity works on DensityMatrix wrappers."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    phi = np.array([0.8 * np.exp(1j * np.pi / 5), 0.6 * np.exp(-1j * np.pi / 7)], dtype=complex)
    phi = phi / np.linalg.norm(phi)
    dm1 = cirq.density_matrix(np.outer(psi, psi.conj()))
    dm2 = cirq.density_matrix(np.outer(phi, phi.conj()))
    expected = np.abs(np.vdot(psi, phi)) ** 2
    got = fidelity(dm1, dm2)
    np.testing.assert_allclose(got, expected, rtol=1e-06, atol=1e-08)

def test_qsc_r1_von_neumann_entropy_quantum_state_s4_3():
    """von_neumann_entropy on a DensityMatrix wrapper."""
    rho = np.eye(2, dtype=complex) / 2
    dm = cirq.density_matrix(rho)
    np.testing.assert_allclose(von_neumann_entropy(dm), 1.0, atol=1e-09)

# === Segment 5 ===
import numpy as np
import pytest
import cirq
from cirq.qis.measures import fidelity, von_neumann_entropy, entanglement_fidelity, _sqrt_positive_semidefinite_matrix, _validate_int_state, _validate_product_state, _fidelity_state_vectors_or_density_matrices, _numpy_arrays_to_state_vectors_or_density_matrices

def test_qsc_r2_fidelity_complex_ndarray_statevectors_exact_s5_1():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    phi = np.array([0.8, 0.6 * np.exp(-1j * np.pi / 5)], dtype=complex)
    expected = np.abs(np.vdot(psi, phi)) ** 2
    got = fidelity(psi, phi)
    np.testing.assert_allclose(got, expected, rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(fidelity(psi, psi), 1.0, rtol=1e-09, atol=1e-12)

def test_qsc_r2_fidelity_complex_ndarray_mixed_vector_matrix_s5_2():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    rho = np.outer(psi, psi.conj())
    got = fidelity(psi, rho)
    np.testing.assert_allclose(got, 1.0, rtol=1e-09, atol=1e-12)
    got2 = fidelity(rho, psi)
    np.testing.assert_allclose(got2, 1.0, rtol=1e-09, atol=1e-12)

def test_qsc_r2_fidelity_infer_qid_shape_failure_raises_s5_3():

    class Weird:
        pass
    with pytest.raises(ValueError, match='Failed to infer the qid shape'):
        fidelity(Weird(), Weird())

def test_qsc_r2_numpy_arrays_2d_vs_1d_via_fidelity_s5_4():
    psi = np.array([0.5, 0.5, 0.5, 0.5], dtype=complex)
    rho = np.outer(psi, psi.conj())
    np.testing.assert_allclose(fidelity(rho, psi), 1.0, rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(fidelity(psi, rho), 1.0, rtol=1e-09, atol=1e-12)

def test_qsc_r2_fidelity_state_vectors_or_density_matrices_bad_ndim_s5_5():
    a = np.zeros((2, 2, 2), dtype=complex)
    b = np.zeros((2, 2, 2), dtype=complex)
    with pytest.raises(ValueError, match='must be one- or two-dimensional'):
        _fidelity_state_vectors_or_density_matrices(a, b)

def test_qsc_r2_fidelity_orthogonal_statevectors_zero_s5_6():
    psi = np.array([1.0, 0.0], dtype=complex)
    phi = np.array([0.0, 1j], dtype=complex)
    np.testing.assert_allclose(fidelity(psi, phi), 0.0, atol=1e-12)

def test_qsc_r2_fidelity_2d_vs_1d_validate_true_s5_7():
    psi = np.array([0.5, 0.5, 0.5, 0.5], dtype=complex)
    rho = np.outer(psi, psi.conj())
    got = fidelity(rho, psi, qid_shape=(4,), validate=True)
    np.testing.assert_allclose(got, 1.0, rtol=1e-09, atol=1e-12)
    got2 = fidelity(psi, rho, qid_shape=(4,), validate=True)
    np.testing.assert_allclose(got2, 1.0, rtol=1e-09, atol=1e-12)
