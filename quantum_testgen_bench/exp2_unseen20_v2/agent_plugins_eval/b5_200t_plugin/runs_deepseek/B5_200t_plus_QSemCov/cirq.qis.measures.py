from __future__ import annotations

# === Segment 0 ===
"""Unit tests for cirq.qis.measures."""
import contextlib
import warnings
import numpy as np
import pytest
import cirq
from cirq.qis import measures

@contextlib.contextmanager
def _silence_sqrtm_warnings():
    """Context manager to silence scipy sqrtm warnings for singular matrices."""
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        yield

def _ket0_2() -> np.ndarray:
    return np.array([1, 0], dtype=np.complex128)

def _ket1_2() -> np.ndarray:
    return np.array([0, 1], dtype=np.complex128)

def _dm(v: np.ndarray) -> np.ndarray:
    return np.outer(v, v.conj())

def test_sqrt_psd_identity_s0_1():
    result = measures._sqrt_positive_semidefinite_matrix(np.eye(2))
    np.testing.assert_allclose(result, np.eye(2), atol=1e-12)

def test_sqrt_psd_projection_s0_2():
    mat = np.array([[1, 0], [0, 0]], dtype=np.complex128)
    result = measures._sqrt_positive_semidefinite_matrix(mat)
    np.testing.assert_allclose(result, mat, atol=1e-12)

def test_sqrt_psd_rank_one_s0_3():
    mat = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=np.complex128)
    result = measures._sqrt_positive_semidefinite_matrix(mat)
    np.testing.assert_allclose(result, mat, atol=1e-12)

def test_sqrt_psd_diagonal_s0_4():
    mat = np.diag([4.0, 1.0, 0.25]).astype(np.complex128)
    result = measures._sqrt_positive_semidefinite_matrix(mat)
    np.testing.assert_allclose(result, np.diag([2.0, 1.0, 0.5]), atol=1e-12)

def test_sqrt_psd_uses_abs_of_eigenvalues_s0_5():
    mat = np.diag([4.0, -1.0]).astype(np.complex128)
    result = measures._sqrt_positive_semidefinite_matrix(mat)
    np.testing.assert_allclose(result, np.diag([2.0, 1.0]), atol=1e-12)

def test_sqrt_psd_squares_back_to_matrix_s0_6():
    rng = np.random.default_rng(1234)
    a = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    mat = a @ a.conj().T
    root = measures._sqrt_positive_semidefinite_matrix(mat)
    np.testing.assert_allclose(root @ root, mat, atol=1e-08)

def test_validate_int_state_accepts_non_negative_s0_7():
    assert measures._validate_int_state(0, None) is None
    assert measures._validate_int_state(5, None) is None

def test_validate_int_state_rejects_negative_s0_8():
    with pytest.raises(ValueError, match='must be non-negative'):
        measures._validate_int_state(-1, None)

def test_validate_int_state_respects_qid_shape_s0_9():
    assert measures._validate_int_state(3, (2, 2)) is None
    with pytest.raises(ValueError, match='maximum computational basis state'):
        measures._validate_int_state(4, (2, 2))

def test_validate_int_state_qid_shape_boundary_s0_10():
    assert measures._validate_int_state(0, (2, 2)) is None
    with pytest.raises(ValueError, match='is 3, but 4 was given'):
        measures._validate_int_state(4, (2, 2))

def test_validate_int_state_negative_with_qid_shape_s0_11():
    with pytest.raises(ValueError, match='must be non-negative'):
        measures._validate_int_state(-3, (2, 2))

def test_validate_product_state_no_qid_shape_s0_12():
    q0, q1 = cirq.LineQubit.range(2)
    state = cirq.ProductState({q0: cirq.KET_ZERO, q1: cirq.KET_ZERO})
    assert measures._validate_product_state(state, None) is None

def test_validate_product_state_matching_qid_shape_s0_13():
    q0, q1 = cirq.LineQubit.range(2)
    state = cirq.ProductState({q0: cirq.KET_ZERO, q1: cirq.KET_ZERO})
    assert measures._validate_product_state(state, (2, 2)) is None

def test_validate_product_state_mismatched_qid_shape_s0_14():
    q0, q1 = cirq.LineQubit.range(2)
    state = cirq.ProductState({q0: cirq.KET_ZERO, q1: cirq.KET_ZERO})
    with pytest.raises(ValueError, match='Specified shape'):
        measures._validate_product_state(state, (2,))

def test_validate_product_state_non_qubit_qid_shape_s0_15():
    q0 = cirq.LineQubit(0)
    state = cirq.ProductState({q0: cirq.KET_ZERO})
    with pytest.raises(ValueError, match='product state'):
        measures._validate_product_state(state, (3,))

def test_validate_product_state_empty_s0_16():
    state = cirq.ProductState({})
    assert measures._validate_product_state(state, ()) is None
    with pytest.raises(ValueError, match='Specified shape'):
        measures._validate_product_state(state, (2,))

def test_fidelity_ints_equal_s0_17():
    result = measures.fidelity(0, 0)
    assert isinstance(result, float)
    assert result == 1.0

def test_fidelity_ints_unequal_s0_18():
    assert measures.fidelity(0, 1) == 0.0
    assert measures.fidelity(2, 1) == 0.0

def test_fidelity_ints_with_qid_shape_s0_19():
    assert measures.fidelity(3, 3, qid_shape=(2, 2)) == 1.0
    assert measures.fidelity(0, 3, qid_shape=(2, 2)) == 0.0

def test_fidelity_ints_negative_raises_s0_20():
    with pytest.raises(ValueError, match='must be non-negative'):
        measures.fidelity(-1, 0)
    with pytest.raises(ValueError, match='must be non-negative'):
        measures.fidelity(0, -1)

def test_fidelity_ints_out_of_range_raises_s0_21():
    with pytest.raises(ValueError, match='maximum computational basis state'):
        measures.fidelity(4, 0, qid_shape=(2, 2))
    with pytest.raises(ValueError, match='maximum computational basis state'):
        measures.fidelity(0, 4, qid_shape=(2, 2))

def test_fidelity_ints_validate_false_skips_checks_s0_22():
    assert measures.fidelity(-1, -1, validate=False) == 1.0
    assert measures.fidelity(100, 100, qid_shape=(2, 2), validate=False) == 1.0
    assert measures.fidelity(-1, 0, validate=False) == 0.0

def test_fidelity_product_states_equal_s0_23():
    q0, q1 = cirq.LineQubit.range(2)
    p = cirq.ProductState({q0: cirq.KET_PLUS, q1: cirq.KET_ZERO})
    assert measures.fidelity(p, p) == pytest.approx(1.0)

def test_fidelity_product_states_orthogonal_s0_24():
    q0, q1 = cirq.LineQubit.range(2)
    p1 = cirq.ProductState({q0: cirq.KET_PLUS, q1: cirq.KET_ZERO})
    p2 = cirq.ProductState({q0: cirq.KET_PLUS, q1: cirq.KET_ONE})
    assert measures.fidelity(p1, p2) == pytest.approx(0.0, abs=1e-12)

def test_fidelity_product_states_partial_overlap_s0_25():
    q0, q1 = cirq.LineQubit.range(2)
    p1 = cirq.ProductState({q0: cirq.KET_ZERO, q1: cirq.KET_ZERO})
    p2 = cirq.ProductState({q0: cirq.KET_PLUS, q1: cirq.KET_ZERO})
    assert measures.fidelity(p1, p2) == pytest.approx(0.5, abs=1e-06)

def test_fidelity_product_states_different_qubit_order_s0_26():
    q0, q1 = cirq.LineQubit.range(2)
    p1 = cirq.ProductState({q0: cirq.KET_PLUS, q1: cirq.KET_ZERO})
    p2 = cirq.ProductState({q1: cirq.KET_ZERO, q0: cirq.KET_PLUS})
    assert measures.fidelity(p1, p2) == pytest.approx(1.0)

def test_fidelity_product_states_mismatched_lengths_s0_27():
    q0, q1 = cirq.LineQubit.range(2)
    p1 = cirq.ProductState({q0: cirq.KET_PLUS, q1: cirq.KET_ZERO})
    p2 = cirq.ProductState({q0: cirq.KET_ZERO})
    with pytest.raises(ValueError, match='Mismatched number of qubits'):
        measures.fidelity(p1, p2)

def test_fidelity_product_states_qid_shape_validation_s0_28():
    q0, q1 = cirq.LineQubit.range(2)
    p = cirq.ProductState({q0: cirq.KET_PLUS, q1: cirq.KET_ZERO})
    assert measures.fidelity(p, p, qid_shape=(2, 2)) == pytest.approx(1.0)
    with pytest.raises(ValueError, match='Specified shape'):
        measures.fidelity(p, p, qid_shape=(3, 3))

def test_fidelity_product_states_validate_false_s0_29():
    q0, q1 = cirq.LineQubit.range(2)
    p = cirq.ProductState({q0: cirq.KET_PLUS, q1: cirq.KET_ZERO})
    assert measures.fidelity(p, p, qid_shape=(3, 3), validate=False) == pytest.approx(1.0)

def test_fidelity_state_vectors_same_s0_30():
    v = _ket0_2()
    assert measures.fidelity(v, v) == pytest.approx(1.0)

def test_fidelity_state_vectors_orthogonal_s0_31():
    assert measures.fidelity(_ket0_2(), _ket1_2()) == pytest.approx(0.0)

def test_fidelity_state_vectors_superposition_s0_32():
    a = np.array([1, 1], dtype=np.complex128) / np.sqrt(2)
    b = np.array([1, -1], dtype=np.complex128) / np.sqrt(2)
    assert measures.fidelity(a, b) == pytest.approx(0.0, abs=1e-12)
    assert measures.fidelity(a, a) == pytest.approx(1.0)

def test_fidelity_state_vectors_phase_invariant_s0_33():
    a = np.array([1, 1j], dtype=np.complex128) / np.sqrt(2)
    b = np.array([1j, -1], dtype=np.complex128) / np.sqrt(2)
    assert measures.fidelity(a, b) == pytest.approx(1.0)

def test_fidelity_state_vectors_with_qid_shape_s0_34():
    v = np.zeros(4, dtype=np.complex128)
    v[0] = 1
    assert measures.fidelity(v, v, qid_shape=(2, 2)) == pytest.approx(1.0)

def test_fidelity_state_vectors_wrong_qid_shape_raises_s0_35():
    v = np.zeros(4, dtype=np.complex128)
    v[0] = 1
    with pytest.raises(ValueError, match='Invalid state dimension for given qid shape'):
        measures.fidelity(v, v, qid_shape=(3, 3))

def test_fidelity_state_vectors_mismatched_dimensions_s0_36():
    a = np.array([1, 0, 0, 0], dtype=np.complex128)
    b = np.array([1, 0], dtype=np.complex128)
    with pytest.raises(ValueError, match='Mismatched dimensions'):
        measures.fidelity(a, b)

def test_fidelity_state_vectors_not_normalized_s0_37():
    bad = np.array([1, 1], dtype=np.complex128)
    with pytest.raises(ValueError, match='not normalized'):
        measures.fidelity(bad, bad)

def test_fidelity_state_vectors_atol_s0_38():
    v = np.array([1, 0.01], dtype=np.complex128)
    with pytest.raises(ValueError, match='not normalized'):
        measures.fidelity(v, v, atol=1e-07)
    assert measures.fidelity(v, v, atol=0.001) == pytest.approx(1.0, abs=0.001)

def test_fidelity_state_vectors_validate_false_s0_39():
    bad = np.array([1, 1], dtype=np.complex128)
    assert measures.fidelity(bad, bad, validate=False) == pytest.approx(4.0)

def test_fidelity_density_matrices_ambiguous_qid_shape_s0_40():
    rho = _dm(_ket0_2())
    with pytest.raises(ValueError, match='ambiguous'):
        measures.fidelity(rho, rho)

def test_fidelity_density_matrices_with_qid_shape_s0_41():
    rho = _dm(_ket0_2())
    with _silence_sqrtm_warnings():
        result = measures.fidelity(rho, rho, qid_shape=(2,))
    assert result == pytest.approx(1.0)

def test_fidelity_density_matrices_orthogonal_s0_42():
    rho0 = _dm(_ket0_2())
    rho1 = _dm(_ket1_2())
    with _silence_sqrtm_warnings():
        result = measures.fidelity(rho0, rho1, qid_shape=(2,))
    assert result == pytest.approx(0.0, abs=1e-10)

def test_fidelity_density_matrices_mixed_s0_43():
    rho = np.eye(2, dtype=np.complex128) / 2
    pure = _dm(_ket0_2())
    with _silence_sqrtm_warnings():
        result = measures.fidelity(rho, pure, qid_shape=(2,))
    assert result == pytest.approx(0.5, abs=1e-10)

def test_fidelity_density_matrices_diagonal_formula_s0_44():
    p = np.array([0.5, 0.25, 0.25])
    q = np.array([0.25, 0.25, 0.5])
    rho = np.diag(p).astype(np.complex128)
    sig = np.diag(q).astype(np.complex128)
    expected = np.sum(np.sqrt(p * q)) ** 2
    result = measures.fidelity(rho, sig, qid_shape=(3,))
    assert result == pytest.approx(expected, abs=1e-10)

def test_fidelity_density_matrix_not_hermitian_s0_45():
    bad = np.array([[1, 0], [0.5, 0]], dtype=np.complex128)
    with pytest.raises(ValueError, match='not Hermitian'):
        measures.fidelity(bad, bad, qid_shape=(2,))

def test_fidelity_density_matrix_bad_trace_s0_46():
    bad = np.eye(2, dtype=np.complex128)
    with pytest.raises(ValueError, match='trace'):
        measures.fidelity(bad, bad, qid_shape=(2,))

def test_fidelity_density_matrix_validate_false_s0_47():
    bad = np.eye(2, dtype=np.complex128)
    with _silence_sqrtm_warnings():
        result = measures.fidelity(bad, bad, qid_shape=(2,), validate=False)
    assert result == pytest.approx(4.0)

def test_fidelity_state_vector_vs_density_matrix_s0_48():
    v = _ket0_2()
    rho = _dm(v)
    with _silence_sqrtm_warnings():
        assert measures.fidelity(v, rho) == pytest.approx(1.0)
        assert measures.fidelity(rho, v) == pytest.approx(1.0)

def test_fidelity_state_vector_vs_density_matrix_orthogonal_s0_49():
    v = _ket0_2()
    rho1 = _dm(_ket1_2())
    with _silence_sqrtm_warnings():
        assert measures.fidelity(v, rho1) == pytest.approx(0.0, abs=1e-10)
        assert measures.fidelity(rho1, v) == pytest.approx(0.0, abs=1e-10)

def test_fidelity_state_tensor_vs_state_vector_s0_50():
    tensor = np.zeros((2, 2), dtype=np.complex128)
    tensor[0, 0] = 1
    vec = np.array([1, 0, 0, 0], dtype=np.complex128)
    assert measures.fidelity(tensor, vec) == pytest.approx(1.0)
    assert measures.fidelity(vec, tensor) == pytest.approx(1.0)

def test_fidelity_state_tensor_vs_density_matrix_s0_51():
    tensor = np.zeros((2, 2), dtype=np.complex128)
    tensor[0, 0] = 1
    rho = np.eye(4, dtype=np.complex128) / 4
    assert measures.fidelity(tensor, rho) == pytest.approx(0.25)
    assert measures.fidelity(rho, tensor) == pytest.approx(0.25)

def test_fidelity_state_tensor_square_with_qid_shape_s0_52():
    tensor = np.zeros((2, 2), dtype=np.complex128)
    tensor[0, 0] = 1
    assert measures.fidelity(tensor, tensor, qid_shape=(2, 2)) == pytest.approx(1.0)

def test_fidelity_state_tensor_square_wrong_qid_shape_s0_53():
    tensor = np.zeros((2, 2), dtype=np.complex128)
    tensor[0, 0] = 1
    with pytest.raises(ValueError, match='Invalid state dimension'):
        measures.fidelity(tensor, tensor, qid_shape=(4,))

def test_fidelity_three_dimensional_tensor_s0_54():
    tensor = np.zeros((2, 2, 2), dtype=np.complex128)
    tensor[0, 0, 0] = 1
    assert measures.fidelity(tensor, tensor) == pytest.approx(1.0)
    assert measures.fidelity(tensor, tensor, qid_shape=(2, 2, 2)) == pytest.approx(1.0)

def test_fidelity_non_square_2d_reshaped_s0_55():
    arr = np.zeros((2, 4), dtype=np.complex128)
    arr[0, 0] = 1
    vec = np.zeros(8, dtype=np.complex128)
    vec[0] = 1
    assert measures.fidelity(arr, vec) == pytest.approx(1.0)
    assert measures.fidelity(vec, arr) == pytest.approx(1.0)

def test_fidelity_non_square_2d_vs_square_mismatch_s0_56():
    arr = np.zeros((2, 4), dtype=np.complex128)
    arr[0, 0] = 1
    sq = np.eye(4, dtype=np.complex128) / 4
    with pytest.raises(ValueError, match='Mismatched dimensions'):
        measures.fidelity(arr, sq)

def test_fidelity_complex_vs_real_array_falls_back_to_general_path_s0_57():
    c = _ket0_2()
    r = np.array([1.0, 0.0])
    assert measures.fidelity(c, r) == pytest.approx(1.0)
    assert measures.fidelity(r, c) == pytest.approx(1.0)
    assert measures.fidelity(c, r, qid_shape=(2,)) == pytest.approx(1.0)
    assert measures.fidelity(r, c, qid_shape=(2,)) == pytest.approx(1.0)

def test_fidelity_lists_requires_qid_shape_s0_58():
    with pytest.raises(ValueError, match='Failed to infer the qid shape'):
        measures.fidelity([1, 0], [1, 0])

def test_fidelity_lists_with_qid_shape_s0_59():
    assert measures.fidelity([1, 0], [1, 0], qid_shape=(2,)) == pytest.approx(1.0)
    assert measures.fidelity([1, 0], [0, 1], qid_shape=(2,)) == pytest.approx(0.0)

def test_fidelity_lists_four_dimensional_s0_60():
    assert measures.fidelity([1, 0, 0, 0], [1, 0, 0, 0], qid_shape=(2, 2)) == pytest.approx(1.0)
    assert measures.fidelity([1, 0, 0, 0], [0, 1, 0, 0], qid_shape=(2, 2)) == pytest.approx(0.0)

def test_fidelity_list_dimension_mismatch_s0_61():
    with pytest.raises(ValueError):
        measures.fidelity([1, 0], [1, 0, 0, 0], qid_shape=(2,))

def test_fidelity_quantum_state_objects_s0_62():
    qs0 = cirq.quantum_state([1, 0], qid_shape=(2,))
    qs1 = cirq.quantum_state([0, 1], qid_shape=(2,))
    assert measures.fidelity(qs0, qs0) == pytest.approx(1.0)
    assert measures.fidelity(qs0, qs1) == pytest.approx(0.0)

def test_fidelity_quantum_state_density_matrix_vs_state_vector_s0_63():
    rho = np.eye(2, dtype=np.complex128) / 2
    qs_dm = cirq.quantum_state(rho, qid_shape=(2,))
    qs_sv = cirq.quantum_state([1, 0], qid_shape=(2,))
    assert measures.fidelity(qs_dm, qs_sv) == pytest.approx(0.5)
    assert measures.fidelity(qs_sv, qs_dm) == pytest.approx(0.5)

def test_fidelity_density_matrix_wrapper_s0_64():
    dm0 = cirq.density_matrix(np.array([[1, 0], [0, 0]], dtype=np.complex128))
    dm1 = cirq.density_matrix(np.array([[0, 0], [0, 1]], dtype=np.complex128))
    with _silence_sqrtm_warnings():
        assert measures.fidelity(dm0, dm0) == pytest.approx(1.0)
        assert measures.fidelity(dm0, dm1) == pytest.approx(0.0, abs=1e-10)

def test_fidelity_quantum_state_validate_false_s0_65():
    bad = np.array([1, 1], dtype=np.complex128)
    result = measures.fidelity(bad, bad, qid_shape=(2,), validate=False)
    assert result == pytest.approx(4.0)

def test_fidelity_quantum_state_atol_s0_66():
    v = np.array([1, 0.01], dtype=np.complex128)
    with pytest.raises(ValueError, match='not normalized'):
        measures.fidelity(v, v, qid_shape=(2,), atol=1e-07)
    assert measures.fidelity(v, v, qid_shape=(2,), atol=0.001) == pytest.approx(1.0, abs=0.001)

def test_fidelity_int_and_product_state_s0_67():
    q0, q1 = cirq.LineQubit.range(2)
    p = cirq.ProductState({q0: cirq.KET_ZERO, q1: cirq.KET_ZERO})
    assert measures.fidelity(0, p) == pytest.approx(1.0)
    assert measures.fidelity(p, 0) == pytest.approx(1.0)
    assert measures.fidelity(1, p) == pytest.approx(0.0)

def test_fidelity_int_and_product_state_explicit_qid_shape_s0_68():
    q0, q1 = cirq.LineQubit.range(2)
    p = cirq.ProductState({q0: cirq.KET_ZERO, q1: cirq.KET_ZERO})
    assert measures.fidelity(0, p, qid_shape=(2, 2)) == pytest.approx(1.0)
    assert measures.fidelity(3, p, qid_shape=(2, 2)) == pytest.approx(0.0)

def test_fidelity_product_state_and_array_s0_69():
    q0, q1 = cirq.LineQubit.range(2)
    p = cirq.ProductState({q0: cirq.KET_ZERO, q1: cirq.KET_ZERO})
    vec = np.array([1, 0, 0, 0], dtype=np.complex128)
    assert measures.fidelity(p, vec) == pytest.approx(1.0)
    assert measures.fidelity(vec, p) == pytest.approx(1.0)

def test_fidelity_product_state_and_list_s0_70():
    q0, q1 = cirq.LineQubit.range(2)
    p = cirq.ProductState({q0: cirq.KET_ZERO, q1: cirq.KET_ZERO})
    assert measures.fidelity(p, [1, 0, 0, 0]) == pytest.approx(1.0)

def test_fidelity_int_and_list_requires_qid_shape_s0_71():
    with pytest.raises(ValueError, match='Failed to infer the qid shape'):
        measures.fidelity(0, [1, 0])

def test_fidelity_symmetry_and_range_s0_72():
    rng = np.random.default_rng(42)
    for _ in range(5):
        a = rng.normal(size=4) + 1j * rng.normal(size=4)
        b = rng.normal(size=4) + 1j * rng.normal(size=4)
        a /= np.linalg.norm(a)
        b /= np.linalg.norm(b)
        fab = measures.fidelity(a, b)
        fba = measures.fidelity(b, a)
        assert fab == pytest.approx(fba, abs=1e-12)
        assert 0.0 - 1e-12 <= fab <= 1.0 + 1e-12

def test_fidelity_matches_vdot_formula_s0_73():
    rng = np.random.default_rng(7)
    a = rng.normal(size=4) + 1j * rng.normal(size=4)
    b = rng.normal(size=4) + 1j * rng.normal(size=4)
    a /= np.linalg.norm(a)
    b /= np.linalg.norm(b)
    expected = abs(np.vdot(a, b)) ** 2
    assert measures.fidelity(a, b) == pytest.approx(expected, abs=1e-12)

def test_convert_arrays_state_vectors_s0_74():
    a = _ket0_2()
    b = _ket0_2()
    out_a, out_b = measures._numpy_arrays_to_state_vectors_or_density_matrices(a, b, None, True, 1e-07)
    assert out_a.shape == (2,)
    assert out_b.shape == (2,)

def test_convert_arrays_tensor_to_vector_s0_75():
    tensor = np.zeros((2, 2), dtype=np.complex128)
    tensor[0, 0] = 1
    out_a, out_b = measures._numpy_arrays_to_state_vectors_or_density_matrices(tensor, tensor, (2, 2), True, 1e-07)
    assert out_a.shape == (4,)
    assert out_b.shape == (4,)

def test_convert_arrays_density_matrices_s0_76():
    rho = np.eye(4, dtype=np.complex128) / 4
    out_a, out_b = measures._numpy_arrays_to_state_vectors_or_density_matrices(rho, rho, (2, 2), True, 1e-07)
    assert out_a.shape == (4, 4)
    assert out_b.shape == (4, 4)

def test_convert_arrays_ambiguous_square_matrices_s0_77():
    rho = np.eye(2, dtype=np.complex128) / 2
    with pytest.raises(ValueError, match='ambiguous'):
        measures._numpy_arrays_to_state_vectors_or_density_matrices(rho, rho, None, True, 1e-07)

def test_convert_arrays_tensor_and_density_matrix_s0_78():
    tensor = np.zeros((2, 2), dtype=np.complex128)
    tensor[0, 0] = 1
    rho = np.eye(4, dtype=np.complex128) / 4
    out_a, out_b = measures._numpy_arrays_to_state_vectors_or_density_matrices(tensor, rho, None, True, 1e-07)
    assert out_a.shape == (4,)
    assert out_b.shape == (4, 4)

def test_convert_arrays_density_matrix_and_tensor_s0_79():
    tensor = np.zeros((2, 2), dtype=np.complex128)
    tensor[0, 0] = 1
    rho = np.eye(4, dtype=np.complex128) / 4
    out_a, out_b = measures._numpy_arrays_to_state_vectors_or_density_matrices(rho, tensor, None, True, 1e-07)
    assert out_a.shape == (4, 4)
    assert out_b.shape == (4,)

def test_convert_arrays_tensor_and_vector_s0_80():
    tensor = np.zeros((2, 2), dtype=np.complex128)
    tensor[0, 0] = 1
    vec = np.zeros(4, dtype=np.complex128)
    vec[0] = 1
    out_a, out_b = measures._numpy_arrays_to_state_vectors_or_density_matrices(tensor, vec, None, True, 1e-07)
    assert out_a.shape == (4,)
    assert out_b.shape == (4,)

def test_convert_arrays_vector_and_tensor_s0_81():
    tensor = np.zeros((2, 2), dtype=np.complex128)
    tensor[0, 0] = 1
    vec = np.zeros(4, dtype=np.complex128)
    vec[0] = 1
    out_a, out_b = measures._numpy_arrays_to_state_vectors_or_density_matrices(vec, tensor, None, True, 1e-07)
    assert out_a.shape == (4,)
    assert out_b.shape == (4,)

def test_convert_arrays_mismatched_dimensions_s0_82():
    a = np.zeros(2, dtype=np.complex128)
    a[0] = 1
    b = np.zeros(4, dtype=np.complex128)
    b[0] = 1
    with pytest.raises(ValueError, match='Mismatched dimensions'):
        measures._numpy_arrays_to_state_vectors_or_density_matrices(a, b, None, True, 1e-07)

def test_convert_arrays_wrong_qid_shape_dimension_s0_83():
    a = np.zeros(2, dtype=np.complex128)
    a[0] = 1
    with pytest.raises(ValueError, match='Invalid state dimension'):
        measures._numpy_arrays_to_state_vectors_or_density_matrices(a, a, (2, 2), True, 1e-07)

def test_convert_arrays_validate_false_skips_checks_s0_84():
    a = np.array([1, 1], dtype=np.complex128)
    out_a, out_b = measures._numpy_arrays_to_state_vectors_or_density_matrices(a, a, None, False, 1e-07)
    assert out_a.shape == (2,)
    assert out_b.shape == (2,)

def test_fidelity_helper_vector_vector_s0_85():
    a = _ket0_2()
    b = _ket0_2()
    assert measures._fidelity_state_vectors_or_density_matrices(a, b) == pytest.approx(1.0)

def test_fidelity_helper_vector_density_matrix_s0_86():
    v = _ket0_2()
    rho = _dm(v)
    with _silence_sqrtm_warnings():
        result = measures._fidelity_state_vectors_or_density_matrices(v, rho)
    assert result == pytest.approx(1.0)

def test_fidelity_helper_density_matrix_vector_s0_87():
    v = _ket0_2()
    rho = _dm(v)
    with _silence_sqrtm_warnings():
        result = measures._fidelity_state_vectors_or_density_matrices(rho, v)
    assert result == pytest.approx(1.0)

def test_fidelity_helper_density_matrix_density_matrix_s0_88():
    rho = np.eye(2, dtype=np.complex128) / 2
    result = measures._fidelity_state_vectors_or_density_matrices(rho, rho)
    assert result == pytest.approx(1.0)

def test_fidelity_helper_invalid_ndim_raises_s0_89():
    arr = np.zeros((2, 2, 2), dtype=np.complex128)
    with pytest.raises(ValueError, match='one- or two-dimensional'):
        measures._fidelity_state_vectors_or_density_matrices(arr, arr)

def test_von_neumann_entropy_maximally_mixed_qubit_s0_90():
    rho = np.eye(2, dtype=np.complex128) / 2
    assert measures.von_neumann_entropy(rho) == pytest.approx(1.0)

def test_von_neumann_entropy_pure_density_matrix_s0_91():
    rho = np.diag([1.0, 0.0]).astype(np.complex128)
    assert measures.von_neumann_entropy(rho) == pytest.approx(0.0, abs=1e-12)

def test_von_neumann_entropy_maximally_mixed_qutrit_s0_92():
    rho = np.eye(3, dtype=np.complex128) / 3
    expected = np.log2(3)
    assert measures.von_neumann_entropy(rho) == pytest.approx(expected)

def test_von_neumann_entropy_maximally_mixed_two_qubits_s0_93():
    rho = np.eye(4, dtype=np.complex128) / 4
    assert measures.von_neumann_entropy(rho) == pytest.approx(2.0)
    assert measures.von_neumann_entropy(rho, qid_shape=(2, 2)) == pytest.approx(2.0)

def test_von_neumann_entropy_diagonal_distribution_s0_94():
    p = np.array([0.5, 0.25, 0.25])
    rho = np.diag(p).astype(np.complex128)
    expected = -np.sum(p * np.log2(p))
    assert measures.von_neumann_entropy(rho) == pytest.approx(expected)

def test_von_neumann_entropy_bell_state_density_matrix_s0_95():
    bell = np.array([1, 0, 0, 1], dtype=np.complex128) / np.sqrt(2)
    rho = _dm(bell)
    assert measures.von_neumann_entropy(rho) == pytest.approx(0.0, abs=1e-10)

def test_von_neumann_entropy_state_vector_is_zero_s0_96():
    assert measures.von_neumann_entropy([1, 0], qid_shape=(2,)) == 0.0
    assert measures.von_neumann_entropy(_ket0_2()) == 0.0
    bell = np.array([1, 0, 0, 1], dtype=np.complex128) / np.sqrt(2)
    assert measures.von_neumann_entropy(bell) == 0.0

def test_von_neumann_entropy_state_tensor_is_zero_s0_97():
    tensor = np.zeros((2, 2, 2), dtype=np.complex128)
    tensor[0, 0, 0] = 1
    assert measures.von_neumann_entropy(tensor) == 0.0
    assert measures.von_neumann_entropy(tensor, qid_shape=(2, 2, 2)) == 0.0

def test_von_neumann_entropy_quantum_state_density_matrix_s0_98():
    rho = np.eye(2, dtype=np.complex128) / 2
    qs = cirq.quantum_state(rho, qid_shape=(2,))
    assert measures.von_neumann_entropy(qs) == pytest.approx(1.0)
    assert measures.von_neumann_entropy(qs, qid_shape=(2,)) == pytest.approx(1.0)

def test_von_neumann_entropy_quantum_state_state_vector_s0_99():
    qs = cirq.quantum_state([1, 0], qid_shape=(2,))
    assert measures.von_neumann_entropy(qs) == 0.0

def test_von_neumann_entropy_product_state_s0_100():
    q0 = cirq.LineQubit(0)
    p = cirq.ProductState({q0: cirq.KET_ZERO})
    assert measures.von_neumann_entropy(p, qid_shape=(2,)) == 0.0

def test_von_neumann_entropy_real_density_matrix_s0_101():
    rho = np.array([[0.5, 0.0], [0.0, 0.5]])
    assert measures.von_neumann_entropy(rho) == pytest.approx(1.0)

def test_von_neumann_entropy_wrong_qid_shape_raises_s0_102():
    rho = np.eye(2, dtype=np.complex128) / 2
    with pytest.raises(ValueError, match='Incorrect shape for density matrix'):
        measures.von_neumann_entropy(rho, qid_shape=(2, 2))

def test_von_neumann_entropy_qid_shape_mismatch_for_4x4_s0_103():
    rho = np.eye(4, dtype=np.complex128) / 4
    with pytest.raises(ValueError, match='Incorrect shape for density matrix'):
        measures.von_neumann_entropy(rho, qid_shape=(2,))

def test_von_neumann_entropy_invalid_density_matrix_trace_s0_104():
    bad = np.eye(2, dtype=np.complex128)
    with pytest.raises(ValueError, match='trace'):
        measures.von_neumann_entropy(bad)

def test_von_neumann_entropy_invalid_density_matrix_not_hermitian_s0_105():
    bad = np.array([[1, 0], [0.5, 0]], dtype=np.complex128)
    with pytest.raises(ValueError, match='not Hermitian'):
        measures.von_neumann_entropy(bad)

def test_von_neumann_entropy_invalid_density_matrix_not_psd_s0_106():
    bad = np.array([[1.5, 0], [0, -0.5]], dtype=np.complex128)
    with pytest.raises(ValueError, match='positive semidefinite'):
        measures.von_neumann_entropy(bad)

def test_von_neumann_entropy_invalid_state_vector_s0_107():
    bad = np.array([1, 1], dtype=np.complex128)
    with pytest.raises(ValueError, match='not normalized'):
        measures.von_neumann_entropy(bad)

def test_von_neumann_entropy_validate_false_skips_checks_s0_108():
    bad = np.eye(2, dtype=np.complex128)
    assert measures.von_neumann_entropy(bad, validate=False) == pytest.approx(1.0)
    bad_sv = np.array([1, 1], dtype=np.complex128)
    assert measures.von_neumann_entropy(bad_sv, validate=False) == 0.0

def test_von_neumann_entropy_validate_false_uses_abs_eigenvalues_s0_109():
    npsd = np.diag([1.5, -0.5]).astype(np.complex128)
    p = np.array([1.5, 0.5])
    p = p / p.sum()
    expected = -np.sum(p * np.log2(p))
    assert measures.von_neumann_entropy(npsd, validate=False) == pytest.approx(expected)

def test_von_neumann_entropy_atol_s0_110():
    rho = np.eye(2, dtype=np.complex128) / 2
    assert measures.von_neumann_entropy(rho, atol=0.001) == pytest.approx(1.0)

def test_von_neumann_entropy_ambiguous_list_raises_s0_111():
    with pytest.raises(ValueError, match='ambiguous'):
        measures.von_neumann_entropy([1, 0])

def test_von_neumann_entropy_quantum_state_wrong_qid_shape_s0_112():
    qs = cirq.quantum_state(np.eye(2, dtype=np.complex128) / 2, qid_shape=(2,))
    with pytest.raises(ValueError, match='Incorrect shape for density matrix'):
        measures.von_neumann_entropy(qs, qid_shape=(3,))

def test_entanglement_fidelity_identity_s0_113():
    q = cirq.LineQubit(0)
    assert measures.entanglement_fidelity(cirq.I(q)) == pytest.approx(1.0)

def test_entanglement_fidelity_pauli_x_s0_114():
    q = cirq.LineQubit(0)
    assert measures.entanglement_fidelity(cirq.X(q)) == pytest.approx(0.0)

def test_entanglement_fidelity_pauli_y_z_s0_115():
    q = cirq.LineQubit(0)
    assert measures.entanglement_fidelity(cirq.Y(q)) == pytest.approx(0.0)
    assert measures.entanglement_fidelity(cirq.Z(q)) == pytest.approx(0.0)

def test_entanglement_fidelity_hadamard_s0_116():
    q = cirq.LineQubit(0)
    assert measures.entanglement_fidelity(cirq.H(q)) == pytest.approx(0.0)

def test_entanglement_fidelity_phase_gates_s0_117():
    q = cirq.LineQubit(0)
    assert measures.entanglement_fidelity(cirq.S(q)) == pytest.approx(0.5)
    assert measures.entanglement_fidelity(cirq.T(q)) == pytest.approx(0.5 + 0.5 / np.sqrt(2))

def test_entanglement_fidelity_depolarizing_s0_118():
    q = cirq.LineQubit(0)
    result = measures.entanglement_fidelity(cirq.depolarize(0.1).on(q))
    assert result == pytest.approx(0.9)

def test_entanglement_fidelity_amplitude_damping_s0_119():
    q = cirq.LineQubit(0)
    p = 0.2
    expected = (1 + np.sqrt(1 - p)) ** 2 / 4
    assert measures.entanglement_fidelity(cirq.amplitude_damp(p).on(q)) == pytest.approx(expected)

def test_entanglement_fidelity_bit_flip_s0_120():
    q = cirq.LineQubit(0)
    assert measures.entanglement_fidelity(cirq.bit_flip(0.3).on(q)) == pytest.approx(0.7)

def test_entanglement_fidelity_phase_damp_s0_121():
    q = cirq.LineQubit(0)
    p = 0.25
    expected = ((1 + np.sqrt(1 - p)) ** 2 + p) / 4
    assert measures.entanglement_fidelity(cirq.phase_damp(p).on(q)) == pytest.approx(expected)

def test_entanglement_fidelity_two_qubit_gates_s0_122():
    q0, q1 = cirq.LineQubit.range(2)
    assert measures.entanglement_fidelity(cirq.CNOT(q0, q1)) == pytest.approx(0.25)
    assert measures.entanglement_fidelity(cirq.CZ(q0, q1)) == pytest.approx(0.25)
    assert measures.entanglement_fidelity(cirq.SWAP(q0, q1)) == pytest.approx(0.25)

def test_entanglement_fidelity_identity_gate_two_qubits_s0_123():
    q0, q1 = cirq.LineQubit.range(2)
    assert measures.entanglement_fidelity(cirq.IdentityGate(2)) == pytest.approx(1.0)
    assert measures.entanglement_fidelity(cirq.IdentityGate(2).on(q0, q1)) == pytest.approx(1.0)

def test_entanglement_fidelity_measurement_is_half_s0_124():
    q = cirq.LineQubit(0)
    assert measures.entanglement_fidelity(cirq.measure(q)) == pytest.approx(0.5)

def test_entanglement_fidelity_kraus_channel_mixture_s0_125():
    k1 = np.sqrt(0.5) * np.eye(2)
    k2 = np.sqrt(0.5) * np.array([[0, 1], [1, 0]])
    channel = cirq.KrausChannel([k1, k2])
    assert measures.entanglement_fidelity(channel) == pytest.approx(0.5)

def test_entanglement_fidelity_two_qubit_kraus_channel_s0_126():
    k1 = np.sqrt(0.5) * np.eye(4)
    k2 = np.sqrt(0.5) * np.kron(np.array([[0, 1], [1, 0]]), np.eye(2))
    channel = cirq.KrausChannel([k1, k2])
    assert measures.entanglement_fidelity(channel) == pytest.approx(0.5)

def test_entanglement_fidelity_single_qubit_kraus_channel_identity_s0_127():
    channel = cirq.KrausChannel([np.eye(2)])
    assert measures.entanglement_fidelity(channel) == pytest.approx(1.0)

def test_entanglement_fidelity_custom_kraus_object_s0_128():

    class MyChannel:

        def _kraus_(self):
            return [np.eye(2)]

        def _num_qubits_(self):
            return 1
    assert measures.entanglement_fidelity(MyChannel()) == pytest.approx(1.0)

def test_entanglement_fidelity_custom_mixture_object_s0_129():

    class MyMixture:

        def _mixture_(self):
            return [(0.5, np.eye(2)), (0.5, np.array([[0, 1], [1, 0]]))]

        def _num_qubits_(self):
            return 1
    assert measures.entanglement_fidelity(MyMixture()) == pytest.approx(0.5)

def test_entanglement_fidelity_custom_unitary_object_s0_130():

    class MyUnitary:

        def _unitary_(self):
            return np.eye(2)

        def _num_qubits_(self):
            return 1
    assert measures.entanglement_fidelity(MyUnitary()) == pytest.approx(1.0)

def test_entanglement_fidelity_no_kraus_raises_s0_131():

    class NoKraus:
        pass
    with pytest.raises(TypeError, match='has no _kraus_'):
        measures.entanglement_fidelity(NoKraus())

def test_entanglement_fidelity_returns_float_s0_132():
    q = cirq.LineQubit(0)
    result = measures.entanglement_fidelity(cirq.I(q))
    assert isinstance(result, float)

def test_fidelity_qutrit_state_vectors_s0_133():
    v0 = np.array([1, 0, 0], dtype=np.complex128)
    v1 = np.array([0, 1, 0], dtype=np.complex128)
    assert measures.fidelity(v0, v0, qid_shape=(3,)) == pytest.approx(1.0)
    assert measures.fidelity(v0, v1, qid_shape=(3,)) == pytest.approx(0.0)

def test_fidelity_qutrit_lists_s0_134():
    assert measures.fidelity([1, 0, 0], [1, 0, 0], qid_shape=(3,)) == pytest.approx(1.0)
    assert measures.fidelity([1, 0, 0], [0, 1, 0], qid_shape=(3,)) == pytest.approx(0.0)

def test_fidelity_qid_shape_as_list_s0_135():
    assert measures.fidelity([1, 0], [1, 0], qid_shape=[2]) == pytest.approx(1.0)

def test_fidelity_tuple_states_s0_136():
    assert measures.fidelity((1, 0), (1, 0), qid_shape=(2,)) == pytest.approx(1.0)
    assert measures.fidelity((1, 0), (0, 1), qid_shape=(2,)) == pytest.approx(0.0)

def test_fidelity_complex64_arrays_s0_137():
    a = np.array([1, 0], dtype=np.complex64)
    b = np.array([0, 1], dtype=np.complex64)
    assert measures.fidelity(a, a) == pytest.approx(1.0)
    assert measures.fidelity(a, b) == pytest.approx(0.0)

def test_fidelity_product_states_length_mismatch_even_without_validation_s0_138():
    q0, q1 = cirq.LineQubit.range(2)
    p1 = cirq.ProductState({q0: cirq.KET_ZERO, q1: cirq.KET_ZERO})
    p2 = cirq.ProductState({q0: cirq.KET_ZERO})
    with pytest.raises(ValueError, match='Mismatched number of qubits'):
        measures.fidelity(p1, p2, validate=False)

def test_fidelity_mixed_density_matrices_known_value_s0_139():
    rho = np.eye(2, dtype=np.complex128) / 2
    sig = np.diag([0.75, 0.25]).astype(np.complex128)
    expected = (np.sqrt(3 / 8) + np.sqrt(1 / 8)) ** 2
    result = measures.fidelity(rho, sig, qid_shape=(2,))
    assert result == pytest.approx(expected, abs=1e-10)

def test_fidelity_four_dimensional_density_matrices_s0_140():
    rho = np.eye(4, dtype=np.complex128) / 4
    sig = np.diag([0.5, 0.5, 0.0, 0.0]).astype(np.complex128)
    with _silence_sqrtm_warnings():
        result = measures.fidelity(rho, sig, qid_shape=(2, 2))
    assert result == pytest.approx(0.5, abs=1e-08)

def test_fidelity_density_matrix_bounded_unit_interval_s0_141():
    rng = np.random.default_rng(2024)
    for _ in range(5):
        a = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
        rho = a @ a.conj().T
        rho /= np.trace(rho)
        b = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
        sig = b @ b.conj().T
        sig /= np.trace(sig)
        result = measures.fidelity(rho, sig, qid_shape=(2,))
        assert 0.0 - 1e-09 <= result <= 1.0 + 1e-09

def test_fidelity_density_matrix_symmetric_s0_142():
    rng = np.random.default_rng(99)
    a = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = a @ a.conj().T
    rho /= np.trace(rho)
    b = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    sig = b @ b.conj().T
    sig /= np.trace(sig)
    assert measures.fidelity(rho, sig, qid_shape=(2,)) == pytest.approx(measures.fidelity(sig, rho, qid_shape=(2,)), abs=1e-08)

def test_fidelity_identity_density_matrix_with_pure_state_s0_143():
    rho = np.eye(2, dtype=np.complex128) / 2
    result = measures.fidelity(rho, _ket0_2())
    assert result == pytest.approx(0.5)

def test_von_neumann_entropy_qutrit_density_matrix_with_qid_shape_s0_144():
    rho = np.eye(3, dtype=np.complex128) / 3
    assert measures.von_neumann_entropy(rho, qid_shape=(3,)) == pytest.approx(np.log2(3))

def test_von_neumann_entropy_qutrit_state_vector_s0_145():
    v = np.array([1, 0, 0], dtype=np.complex128)
    assert measures.von_neumann_entropy(v, qid_shape=(3,)) == 0.0

def test_von_neumann_entropy_square_state_tensor_treated_as_density_matrix_s0_146():
    tensor = np.array([[1, 0], [0, 0]], dtype=np.complex128)
    assert measures.von_neumann_entropy(tensor) == pytest.approx(0.0, abs=1e-12)

def test_von_neumann_entropy_mixed_entropy_bounds_s0_147():
    rng = np.random.default_rng(11)
    for d in (2, 3, 4):
        a = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
        rho = a @ a.conj().T
        rho /= np.trace(rho)
        entropy = measures.von_neumann_entropy(rho)
        assert 0.0 - 1e-09 <= entropy <= np.log2(d) + 1e-09

def test_von_neumann_entropy_returns_float_s0_148():
    rho = np.eye(2, dtype=np.complex128) / 2
    result = measures.von_neumann_entropy(rho)
    assert isinstance(result, float)

def test_von_neumann_entropy_returns_float_for_state_vector_s0_149():
    result = measures.von_neumann_entropy(_ket0_2())
    assert isinstance(result, float)
    assert result == 0.0

def test_entanglement_fidelity_two_qubit_depolarizing_s0_150():
    p = 0.1
    channel = cirq.DepolarizingChannel(p, n_qubits=2)
    kraus = cirq.kraus(channel)
    expected = sum((abs(np.trace(k)) ** 2 for k in kraus)) / 4 ** 2
    assert measures.entanglement_fidelity(channel) == pytest.approx(expected)
    assert measures.entanglement_fidelity(channel) == pytest.approx(1 - p)

def test_entanglement_fidelity_kraus_channel_two_nonzero_traces_s0_151():
    k1 = np.sqrt(0.5) * np.eye(2)
    k2 = np.sqrt(0.5) * np.diag([1.0, 0.0])
    channel = cirq.KrausChannel([k1, k2])
    assert measures.entanglement_fidelity(channel) == pytest.approx(0.625)

def test_entanglement_fidelity_bounded_unit_interval_s0_152():
    q0, q1 = cirq.LineQubit.range(2)
    channels = [cirq.I(q0), cirq.X(q0), cirq.H(q0), cirq.depolarize(0.3).on(q0), cirq.amplitude_damp(0.4).on(q0), cirq.bit_flip(0.2).on(q0), cirq.phase_flip(0.2).on(q0), cirq.CNOT(q0, q1), cirq.SWAP(q0, q1)]
    for ch in channels:
        value = measures.entanglement_fidelity(ch)
        assert 0.0 - 1e-09 <= value <= 1.0 + 1e-09

def test_entanglement_fidelity_identity_gate_one_qubit_s0_153():
    assert measures.entanglement_fidelity(cirq.IdentityGate(1)) == pytest.approx(1.0)

def test_entanglement_fidelity_phase_flip_s0_154():
    q = cirq.LineQubit(0)
    assert measures.entanglement_fidelity(cirq.phase_flip(0.2).on(q)) == pytest.approx(0.8)

def test_entanglement_fidelity_amplitude_damp_extremes_s0_155():
    q = cirq.LineQubit(0)
    assert measures.entanglement_fidelity(cirq.amplitude_damp(0.0).on(q)) == pytest.approx(1.0)
    assert measures.entanglement_fidelity(cirq.amplitude_damp(1.0).on(q)) == pytest.approx(0.25)

def test_entanglement_fidelity_depolarize_extremes_s0_156():
    q = cirq.LineQubit(0)
    assert measures.entanglement_fidelity(cirq.depolarize(0.0).on(q)) == pytest.approx(1.0)
    assert measures.entanglement_fidelity(cirq.depolarize(1.0).on(q)) == pytest.approx(0.0)

def test_fidelity_int_and_complex_array_with_qid_shape_s0_157():
    v = _ket0_2()
    assert measures.fidelity(0, v, qid_shape=(2,)) == pytest.approx(1.0)
    assert measures.fidelity(v, 0, qid_shape=(2,)) == pytest.approx(1.0)
    assert measures.fidelity(1, v, qid_shape=(2,)) == pytest.approx(0.0)

def test_fidelity_validate_false_mismatched_vector_sizes_raises_s0_158():
    a = np.array([1, 0], dtype=np.complex128)
    b = np.array([1, 0, 0, 0], dtype=np.complex128)
    with pytest.raises(ValueError):
        measures.fidelity(a, b, validate=False)

def test_fidelity_square_density_matrix_vs_larger_density_matrix_raises_s0_159():
    rho2 = np.eye(2, dtype=np.complex128) / 2
    rho4 = np.eye(4, dtype=np.complex128) / 4
    with pytest.raises(ValueError, match='not normalized'):
        measures.fidelity(rho2, rho4)
    with pytest.raises(ValueError, match='not normalized'):
        measures.fidelity(rho4, rho2)

def test_fidelity_non_square_matrices_different_shapes_s0_160():
    a = np.zeros((2, 4), dtype=np.complex128)
    a[0, 0] = 1
    b = np.zeros((4, 2), dtype=np.complex128)
    b[0, 0] = 1
    assert measures.fidelity(a, b) == pytest.approx(1.0)
    assert measures.fidelity(a, a) == pytest.approx(1.0)

def test_fidelity_2x2_square_vs_2x3_non_square_mismatch_s0_161():
    a = np.zeros((2, 2), dtype=np.complex128)
    a[0, 0] = 1
    b = np.zeros((2, 3), dtype=np.complex128)
    b[0, 0] = 1
    with pytest.raises(ValueError, match='Mismatched dimensions'):
        measures.fidelity(a, b)
    with pytest.raises(ValueError, match='Mismatched dimensions'):
        measures.fidelity(b, a)

def test_fidelity_state_tensor_vs_density_matrix_with_qid_shape_s0_162():
    tensor = np.zeros((2, 2), dtype=np.complex128)
    tensor[0, 0] = 1
    rho = np.eye(4, dtype=np.complex128) / 4
    assert measures.fidelity(tensor, rho, qid_shape=(2, 2)) == pytest.approx(0.25)
    assert measures.fidelity(rho, tensor, qid_shape=(2, 2)) == pytest.approx(0.25)

def test_fidelity_qid_shape_wrong_length_list_s0_163():
    with pytest.raises(ValueError, match='Invalid quantum state'):
        measures.fidelity([1, 0], [1, 0], qid_shape=(2, 2, 2))

def test_fidelity_list_reshaped_into_state_tensor_by_qid_shape_s0_164():
    result = measures.fidelity([1, 0], [1, 0], qid_shape=(2, 2))
    assert result == pytest.approx(1.0)

def test_validate_int_state_empty_qid_shape_s0_165():
    assert measures._validate_int_state(0, ()) is None
    with pytest.raises(ValueError, match='maximum computational basis state'):
        measures._validate_int_state(1, ())

def test_von_neumann_entropy_non_square_matrix_ambiguous_s0_166():
    arr = np.zeros((2, 4), dtype=np.complex128)
    arr[0, 0] = 1
    with pytest.raises(ValueError, match='ambiguous'):
        measures.von_neumann_entropy(arr)

def test_von_neumann_entropy_quantum_state_two_qubit_density_matrix_s0_167():
    qs = cirq.quantum_state(np.eye(4, dtype=np.complex128) / 4, qid_shape=(2, 2))
    assert measures.von_neumann_entropy(qs) == pytest.approx(2.0)

def test_entanglement_fidelity_zero_qubit_channel_s0_168():

    class ZeroQubitChannel:

        def _kraus_(self):
            return [np.eye(1)]

        def _qid_shape_(self):
            return ()
    assert measures.entanglement_fidelity(ZeroQubitChannel()) == pytest.approx(1.0)

def test_fidelity_returns_float_for_product_state_inputs_s0_169():
    q0, q1 = cirq.LineQubit.range(2)
    p = cirq.ProductState({q0: cirq.KET_PLUS, q1: cirq.KET_ZERO})
    result = measures.fidelity(p, p)
    assert isinstance(result, (float, np.floating))
    assert result == pytest.approx(1.0)

def test_fidelity_accepts_keyword_arguments_s0_170():
    v = _ket0_2()
    result = measures.fidelity(state1=v, state2=v, qid_shape=(2,), validate=True, atol=1e-07)
    assert result == pytest.approx(1.0)

def test_von_neumann_entropy_accepts_keyword_arguments_s0_171():
    rho = np.eye(2, dtype=np.complex128) / 2
    result = measures.von_neumann_entropy(state=rho, qid_shape=(2,), validate=True, atol=1e-07)
    assert result == pytest.approx(1.0)

def test_entanglement_fidelity_accepts_keyword_argument_s0_172():
    q = cirq.LineQubit(0)
    assert measures.entanglement_fidelity(operation=cirq.I(q)) == pytest.approx(1.0)

# === Segment 1 ===
import numpy as np
import pytest
import cirq
from cirq.qis import measures

def _complex_phase_state(d: int=2, seed: int=42) -> np.ndarray:
    """[I1] Normalized complex statevector with distinct magnitudes and phases."""
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v + 0.3j * np.arange(1, d + 1)
    return v / np.linalg.norm(v)

def _complex_density_matrix(d: int=2, seed: int=42) -> np.ndarray:
    """[I2] Complex mixed non-diagonal density matrix."""
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return rho

def _complex_unitary(d: int=2, seed: int=42) -> np.ndarray:
    """[I3] Generic complex unitary with entry-wise phases."""
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def test_qsc_r1_fidelity_state_vector_density_matrix_complex_phase_s1_1():
    """[AIC-COLLAPSED] L240: np.conjugate(state1) @ state2 @ state1 must not collapse.

    Use a complex statevector with nontrivial phases and a complex non-diagonal
    density matrix so that conjugation strictly changes the result.
    """
    psi = _complex_phase_state(d=2, seed=7)
    rho = _complex_density_matrix(d=2, seed=11)
    assert not np.allclose(np.conjugate(psi), psi)
    expected = float(np.real(np.conjugate(psi) @ rho @ psi))
    got = measures.fidelity(psi, rho, qid_shape=(2,))
    np.testing.assert_allclose(got, expected, rtol=1e-06, atol=1e-07)
    collapsed = float(np.real(psi @ rho @ psi))
    assert not np.isclose(got, collapsed, atol=1e-06), 'Conjugation appears to have collapsed to identity.'

def test_qsc_r1_fidelity_density_matrix_state_vector_complex_phase_s1_2():
    """[AIC-COLLAPSED] L243: np.conjugate(state2) @ state1 @ state2 must not collapse.

    Symmetric counterpart: state1 is density matrix, state2 is complex statevector.
    """
    rho = _complex_density_matrix(d=2, seed=13)
    psi = _complex_phase_state(d=2, seed=17)
    assert not np.allclose(np.conjugate(psi), psi)
    expected = float(np.real(np.conjugate(psi) @ rho @ psi))
    got = measures.fidelity(rho, psi, qid_shape=(2,))
    np.testing.assert_allclose(got, expected, rtol=1e-06, atol=1e-07)
    collapsed = float(np.real(psi @ rho @ psi))
    assert not np.isclose(got, collapsed, atol=1e-06)

def test_qsc_r1_fidelity_state_vector_density_matrix_d3_complex_s1_3():
    """[AIC-COLLAPSED] L240 with d=3 complex state and density matrix."""
    psi = _complex_phase_state(d=3, seed=23)
    rho = _complex_density_matrix(d=3, seed=29)
    expected = float(np.real(np.conjugate(psi) @ rho @ psi))
    got = measures.fidelity(psi, rho, qid_shape=(3,))
    np.testing.assert_allclose(got, expected, rtol=1e-06, atol=1e-07)
    collapsed = float(np.real(psi @ rho @ psi))
    assert not np.isclose(got, collapsed, atol=1e-06)

def test_qsc_r1_fidelity_density_matrix_state_vector_d3_complex_s1_4():
    """[AIC-COLLAPSED] L243 with d=3 complex density matrix and state."""
    rho = _complex_density_matrix(d=3, seed=31)
    psi = _complex_phase_state(d=3, seed=37)
    expected = float(np.real(np.conjugate(psi) @ rho @ psi))
    got = measures.fidelity(rho, psi, qid_shape=(3,))
    np.testing.assert_allclose(got, expected, rtol=1e-06, atol=1e-07)
    collapsed = float(np.real(psi @ rho @ psi))
    assert not np.isclose(got, collapsed, atol=1e-06)

def test_qsc_r1_fidelity_state_vectors_complex_phase_s1_5():
    """Fidelity between two complex statevectors with nontrivial relative phase."""
    psi1 = _complex_phase_state(d=2, seed=41)
    psi2 = _complex_phase_state(d=2, seed=43)
    expected = float(np.abs(np.vdot(psi1, psi2)) ** 2)
    got = measures.fidelity(psi1, psi2, qid_shape=(2,))
    np.testing.assert_allclose(got, expected, rtol=1e-06, atol=1e-07)
    got_rev = measures.fidelity(psi2, psi1, qid_shape=(2,))
    np.testing.assert_allclose(got, got_rev, rtol=1e-06, atol=1e-07)

def test_qsc_r1_fidelity_density_matrices_complex_s1_6():
    """Fidelity between two complex mixed density matrices via sqrtm/SVD oracle."""
    rho1 = _complex_density_matrix(d=2, seed=47)
    rho2 = _complex_density_matrix(d=2, seed=53)
    import scipy.linalg as sla
    s1 = sla.sqrtm(rho1)
    s2 = sla.sqrtm(rho2)
    expected = float(np.sum(sla.svdvals(s1 @ s2)) ** 2)
    got = measures.fidelity(rho1, rho2, qid_shape=(2,))
    np.testing.assert_allclose(got, expected, rtol=1e-06, atol=1e-07)
    got_rev = measures.fidelity(rho2, rho1, qid_shape=(2,))
    np.testing.assert_allclose(got, got_rev, rtol=1e-06, atol=1e-07)

def test_qsc_r1_fidelity_int_states_s1_7():
    """Fidelity of integer computational basis states."""
    assert measures.fidelity(0, 0) == 1.0
    assert measures.fidelity(0, 1) == 0.0
    assert measures.fidelity(2, 2, qid_shape=(3,)) == 1.0
    assert measures.fidelity(0, 2, qid_shape=(3,)) == 0.0

def test_qsc_r1_fidelity_int_state_validation_s1_8():
    """Invalid integer states raise ValueError."""
    with pytest.raises(ValueError, match='non-negative'):
        measures.fidelity(-1, 0)
    with pytest.raises(ValueError, match='maximum computational basis state'):
        measures.fidelity(4, 0, qid_shape=(2, 2))

def test_qsc_r1_fidelity_product_state_mismatched_qubits_s1_9():
    """Mismatched number of qubits in ProductStates raises ValueError."""
    q0, q1 = cirq.LineQubit.range(2)
    psi = _complex_phase_state(d=2, seed=71)
    ps1 = cirq.ProductState({q0: psi})
    ps2 = cirq.ProductState({q0: psi, q1: psi})
    with pytest.raises(ValueError, match='Mismatched number of qubits'):
        measures.fidelity(ps1, ps2)

def test_qsc_r1_fidelity_product_state_qid_shape_validation_s1_10():
    """ProductState with non-qubit qid_shape raises ValueError."""
    q0 = cirq.LineQubit(0)
    psi = _complex_phase_state(d=2, seed=73)
    ps = cirq.ProductState({q0: psi})
    with pytest.raises(ValueError, match='Invalid state for given qid shape'):
        measures.fidelity(ps, ps, qid_shape=(3,))

def test_qsc_r1_fidelity_ambiguous_qid_shape_s1_11():
    """Two square arrays of same shape without qid_shape raise ValueError."""
    rho1 = _complex_density_matrix(d=2, seed=79)
    rho2 = _complex_density_matrix(d=2, seed=83)
    with pytest.raises(ValueError, match='ambiguous'):
        measures.fidelity(rho1, rho2)

def test_qsc_r1_fidelity_mismatched_dimensions_s1_12():
    """Mismatched dimensions raise ValueError when validate=True."""
    psi1 = _complex_phase_state(d=2, seed=89)
    psi2 = _complex_phase_state(d=3, seed=97)
    with pytest.raises(ValueError, match='Mismatched dimensions'):
        measures.fidelity(psi1, psi2)

def test_qsc_r1_fidelity_invalid_qid_shape_dimension_s1_13():
    """State dimension inconsistent with qid_shape raises ValueError."""
    psi = _complex_phase_state(d=2, seed=101)
    with pytest.raises(ValueError, match='Invalid state dimension'):
        measures.fidelity(psi, psi, qid_shape=(3,))

def test_qsc_r1_fidelity_reshape_ndim_gt_2_s1_14():
    """Arrays with ndim > 2 are reshaped to statevectors."""
    psi = _complex_phase_state(d=4, seed=103)
    psi_reshaped = psi.reshape(2, 2)
    got = measures.fidelity(psi_reshaped, psi, qid_shape=(2, 2))
    np.testing.assert_allclose(got, 1.0, atol=1e-07)

def test_qsc_r1_fidelity_state_vector_vs_density_matrix_reshape_s1_15():
    """Statevector and density matrix with matching total dimension are handled."""
    psi = _complex_phase_state(d=4, seed=107)
    rho = np.outer(psi, psi.conj())
    got = measures.fidelity(psi, rho, qid_shape=(2, 2))
    np.testing.assert_allclose(got, 1.0, atol=1e-07)

def test_qsc_r1_fidelity_qid_shape_equals_array_shape_s1_16():
    """When qid_shape matches the 2D array shape, arrays are treated as statevectors."""
    psi = _complex_phase_state(d=4, seed=109)
    psi_2d = psi.reshape(2, 2)
    got = measures.fidelity(psi_2d, psi_2d, qid_shape=(2, 2))
    np.testing.assert_allclose(got, 1.0, atol=1e-07)

def test_qsc_r1_fidelity_quantum_state_objects_s1_17():
    """Fidelity between QuantumState objects (statevector and density matrix)."""
    psi = _complex_phase_state(d=2, seed=113)
    rho = np.outer(psi, psi.conj())
    qs_vec = cirq.quantum_state(psi, qid_shape=(2,))
    qs_dm = cirq.quantum_state(rho, qid_shape=(2,))
    got = measures.fidelity(qs_vec, qs_dm)
    np.testing.assert_allclose(got, 1.0, atol=1e-07)

def test_qsc_r1_von_neumann_entropy_pure_state_s1_18():
    """von_neumann_entropy of a pure statevector is 0."""
    psi = _complex_phase_state(d=2, seed=127)
    assert measures.von_neumann_entropy(psi, qid_shape=(2,)) == 0.0

def test_qsc_r1_von_neumann_entropy_mixed_complex_s1_19():
    """von_neumann_entropy of a complex mixed density matrix matches eigvalsh oracle."""
    rho = _complex_density_matrix(d=2, seed=131)
    eigs = np.linalg.eigvalsh(rho)
    expected = float(-np.sum(np.abs(eigs) * np.log2(np.abs(eigs) + 1e-300)))
    import scipy.stats as sstats
    expected = float(sstats.entropy(np.abs(eigs), base=2))
    got = measures.von_neumann_entropy(rho, qid_shape=(2,))
    np.testing.assert_allclose(got, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_von_neumann_entropy_maximally_mixed_s1_20():
    """von_neumann_entropy of maximally mixed d=2 state is 1 bit."""
    rho = np.eye(2, dtype=complex) / 2
    got = measures.von_neumann_entropy(rho, qid_shape=(2,))
    np.testing.assert_allclose(got, 1.0, atol=1e-07)

def test_qsc_r1_von_neumann_entropy_quantum_state_density_matrix_s1_21():
    """von_neumann_entropy accepts QuantumState wrapping a density matrix."""
    rho = _complex_density_matrix(d=2, seed=137)
    qs = cirq.quantum_state(rho, qid_shape=(2,))
    got = measures.von_neumann_entropy(qs)
    import scipy.stats as sstats
    expected = float(sstats.entropy(np.abs(np.linalg.eigvalsh(rho)), base=2))
    np.testing.assert_allclose(got, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_von_neumann_entropy_validation_s1_22():
    """Invalid density matrix raises ValueError when validate=True."""
    bad = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex)
    bad = np.array([[0.5, 0.5j], [0.5j, 0.5]], dtype=complex)
    with pytest.raises(ValueError):
        measures.von_neumann_entropy(bad, qid_shape=(2,))

def test_qsc_r1_entanglement_fidelity_identity_channel_s1_23():
    """Entanglement fidelity of identity channel on 1 qubit is 1."""
    q = cirq.LineQubit(0)
    op = cirq.IdentityGate(1).on(q)
    got = measures.entanglement_fidelity(op)
    np.testing.assert_allclose(got, 1.0, atol=1e-07)

def test_qsc_r1_entanglement_fidelity_complex_unitary_s1_24():
    """Entanglement fidelity of a complex unitary channel matches |Tr(U)|^2 / 4^n."""
    q = cirq.LineQubit(0)
    U = _complex_unitary(d=2, seed=139)
    gate = cirq.MatrixGate(U)
    op = gate.on(q)
    expected = float(np.abs(np.trace(U)) ** 2 / 4)
    got = measures.entanglement_fidelity(op)
    np.testing.assert_allclose(got, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_entanglement_fidelity_two_qubit_complex_unitary_s1_25():
    """Entanglement fidelity of a 2-qubit complex unitary channel."""
    q0, q1 = cirq.LineQubit.range(2)
    U = _complex_unitary(d=4, seed=149)
    gate = cirq.MatrixGate(U)
    op = gate.on(q0, q1)
    expected = float(np.abs(np.trace(U)) ** 2 / 4 ** 2)
    got = measures.entanglement_fidelity(op)
    np.testing.assert_allclose(got, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_sqrt_positive_semidefinite_matrix_s1_26():
    """_sqrt_positive_semidefinite_matrix returns a valid square root."""
    rho = _complex_density_matrix(d=2, seed=151)
    sqrt_rho = measures._sqrt_positive_semidefinite_matrix(rho)
    np.testing.assert_allclose(sqrt_rho @ sqrt_rho, rho, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sqrt_rho, sqrt_rho.conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_r1_validate_int_state_s1_27():
    """_validate_int_state accepts valid and rejects invalid states."""
    measures._validate_int_state(0, None)
    measures._validate_int_state(3, (2, 2))
    with pytest.raises(ValueError, match='non-negative'):
        measures._validate_int_state(-1, None)
    with pytest.raises(ValueError, match='maximum computational basis state'):
        measures._validate_int_state(4, (2, 2))

def test_qsc_r1_validate_product_state_s1_28():
    """_validate_product_state accepts qubit shapes and rejects others."""
    q0 = cirq.LineQubit(0)
    psi = _complex_phase_state(d=2, seed=157)
    ps = cirq.ProductState({q0: psi})
    measures._validate_product_state(ps, (2,))
    measures._validate_product_state(ps, None)
    with pytest.raises(ValueError, match='Invalid state for given qid shape'):
        measures._validate_product_state(ps, (3,))

def test_qsc_r1_fidelity_validate_false_skips_checks_s1_29():
    """validate=False skips dimension/state validation."""
    psi1 = _complex_phase_state(d=2, seed=163)
    psi2 = _complex_phase_state(d=2, seed=167)
    got = measures.fidelity(psi1, psi2, qid_shape=(2,), validate=False)
    expected = float(np.abs(np.vdot(psi1, psi2)) ** 2)
    np.testing.assert_allclose(got, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_fidelity_entangled_two_qubit_state_s1_30():
    """Fidelity of entangled 2-qubit state with itself and a rotated version."""
    psi = np.array([1, 0, 0, np.exp(1j * np.pi / 3)], dtype=complex) / np.sqrt(2)
    got = measures.fidelity(psi, psi, qid_shape=(2, 2))
    np.testing.assert_allclose(got, 1.0, atol=1e-07)
    U = _complex_unitary(d=4, seed=173)
    psi2 = U @ psi
    expected = float(np.abs(np.vdot(psi, psi2)) ** 2)
    got2 = measures.fidelity(psi, psi2, qid_shape=(2, 2))
    np.testing.assert_allclose(got2, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_fidelity_density_matrix_unitary_covariance_s1_31():
    """[O2] Fidelity is invariant under simultaneous unitary conjugation."""
    rho1 = _complex_density_matrix(d=2, seed=179)
    rho2 = _complex_density_matrix(d=2, seed=181)
    U = _complex_unitary(d=2, seed=191)
    f_orig = measures.fidelity(rho1, rho2, qid_shape=(2,))
    rho1_u = U @ rho1 @ U.conj().T
    rho2_u = U @ rho2 @ U.conj().T
    f_rot = measures.fidelity(rho1_u, rho2_u, qid_shape=(2,))
    np.testing.assert_allclose(f_orig, f_rot, rtol=1e-06, atol=1e-07)

def test_qsc_r1_von_neumann_entropy_unitary_invariance_s1_32():
    """[O2] von Neumann entropy is invariant under unitary conjugation."""
    rho = _complex_density_matrix(d=3, seed=193)
    U = _complex_unitary(d=3, seed=197)
    s_orig = measures.von_neumann_entropy(rho, qid_shape=(3,))
    s_rot = measures.von_neumann_entropy(U @ rho @ U.conj().T, qid_shape=(3,))
    np.testing.assert_allclose(s_orig, s_rot, rtol=1e-06, atol=1e-07)

def test_qsc_r1_fidelity_state_vector_density_matrix_equivalence_s1_33():
    """Fidelity(psi, rho) equals <psi|rho|psi> and is real in [0,1]."""
    psi = _complex_phase_state(d=2, seed=199)
    rho = _complex_density_matrix(d=2, seed=211)
    got = measures.fidelity(psi, rho, qid_shape=(2,))
    assert 0.0 <= got <= 1.0 + 1e-07
    expected = float(np.real(np.conjugate(psi) @ rho @ psi))
    np.testing.assert_allclose(got, expected, rtol=1e-06, atol=1e-07)

# === Segment 2 ===
import numpy as np
import pytest
import cirq
from cirq.qis import measures

def _complex_phase_state_s2(d: int=2, seed: int=42) -> np.ndarray:
    """[I1] Normalized complex statevector with distinct magnitudes and phases."""
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    v = v + 0.3j * np.arange(1, d + 1)
    return v / np.linalg.norm(v)

def _complex_density_matrix_s2(d: int=2, seed: int=42) -> np.ndarray:
    """[I2] Complex mixed non-diagonal density matrix."""
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return rho

def _complex_unitary_s2(d: int=2, seed: int=42) -> np.ndarray:
    """[I3] Generic complex unitary with entry-wise phases."""
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def test_qsc_r1_fidelity_infer_qid_shape_failure_s2_1():
    """Uninferable qid_shape raises ValueError."""
    with pytest.raises(ValueError, match='Invalid quantum state'):
        measures.fidelity([[1, 0]], [[1, 0, 0]])

# === Segment 3 ===
import numpy as np
import pytest
import cirq
from cirq.qis import measures

def _complex_statevector(d: int=2, seed: int=42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    return v / np.linalg.norm(v)

def _complex_density_matrix_s3(d: int=2, seed: int=42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = a @ a.conj().T
    return rho / np.trace(rho)

def _complex_unitary_s3(d: int=2, seed: int=42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    q, r = np.linalg.qr(z)
    ph = np.diag(r) / np.abs(np.diag(r))
    return q * ph

def test_qsc_r2_fidelity_complex_ndarray_fast_path_statevector_vs_density_s3_1():
    psi = _complex_statevector(2, seed=7)
    rho = _complex_density_matrix_s3(2, seed=11)
    got = measures.fidelity(psi, rho)
    expected = float(np.real(np.conjugate(psi) @ rho @ psi))
    np.testing.assert_allclose(got, expected, rtol=1e-06, atol=1e-07)
    s1, s2 = measures._numpy_arrays_to_state_vectors_or_density_matrices(psi, rho, qid_shape=None, validate=True, atol=1e-07)
    assert s1.ndim == 1 and s2.ndim == 2
    np.testing.assert_allclose(measures._fidelity_state_vectors_or_density_matrices(s1, s2), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_fidelity_complex_ndarray_fast_path_statevector_vs_statevector_s3_2():
    psi = _complex_statevector(3, seed=13)
    phi = _complex_statevector(3, seed=17)
    got = measures.fidelity(psi, phi)
    expected = float(np.abs(np.vdot(psi, phi)) ** 2)
    np.testing.assert_allclose(got, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(measures.fidelity(psi, psi), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_fidelity_complex_ndarray_fast_path_density_vs_statevector_s3_3():
    psi = _complex_statevector(2, seed=29)
    rho = _complex_density_matrix_s3(2, seed=31)
    got = measures.fidelity(rho, psi)
    expected = float(np.real(np.conjugate(psi) @ rho @ psi))
    np.testing.assert_allclose(got, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_fidelity_complex_ndarray_fast_path_with_qid_shape_s3_4():
    psi = _complex_statevector(4, seed=37)
    rho = _complex_density_matrix_s3(4, seed=41)
    got = measures.fidelity(psi, rho, qid_shape=(2, 2))
    expected = float(np.real(np.conjugate(psi) @ rho @ psi))
    np.testing.assert_allclose(got, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_numpy_arrays_2d_vs_1d_reshape_state1_s3_5():
    rho = _complex_density_matrix_s3(2, seed=43)
    psi = _complex_statevector(4, seed=47)
    s1, s2 = measures._numpy_arrays_to_state_vectors_or_density_matrices(rho, psi, qid_shape=None, validate=False, atol=1e-07)
    assert s1.ndim == 1
    assert s2.ndim == 1
    np.testing.assert_allclose(s1, rho.reshape(-1), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(s2, psi, rtol=1e-06, atol=1e-07)

def test_qsc_r2_numpy_arrays_1d_vs_2d_reshape_state2_s3_6():
    psi = _complex_statevector(4, seed=53)
    rho = _complex_density_matrix_s3(2, seed=59)
    s1, s2 = measures._numpy_arrays_to_state_vectors_or_density_matrices(psi, rho, qid_shape=None, validate=False, atol=1e-07)
    assert s1.ndim == 1
    assert s2.ndim == 1
    np.testing.assert_allclose(s1, psi, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(s2, rho.reshape(-1), rtol=1e-06, atol=1e-07)

def test_qsc_r2_numpy_arrays_2d_vs_1d_validate_true_s3_7():
    psi = _complex_statevector(4, seed=61)
    rho_like = psi.reshape(2, 2)
    s1, s2 = measures._numpy_arrays_to_state_vectors_or_density_matrices(rho_like, psi, qid_shape=None, validate=True, atol=1e-07)
    assert s1.ndim == 1 and s2.ndim == 1
    np.testing.assert_allclose(s1, psi, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(s2, psi, rtol=1e-06, atol=1e-07)

def test_qsc_r2_numpy_arrays_1d_vs_2d_validate_true_s3_8():
    psi = _complex_statevector(4, seed=67)
    rho_like = psi.reshape(2, 2)
    s1, s2 = measures._numpy_arrays_to_state_vectors_or_density_matrices(psi, rho_like, qid_shape=None, validate=True, atol=1e-07)
    assert s1.ndim == 1 and s2.ndim == 1
    np.testing.assert_allclose(s1, psi, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(s2, psi, rtol=1e-06, atol=1e-07)

def test_qsc_r2_numpy_arrays_2d_vs_1d_mismatched_dim_raises_s3_9():
    rho = _complex_density_matrix_s3(2, seed=71)
    psi = _complex_statevector(3, seed=73)
    with pytest.raises(ValueError, match='Mismatched dimensions'):
        measures._numpy_arrays_to_state_vectors_or_density_matrices(rho, psi, qid_shape=None, validate=True, atol=1e-07)

def test_qsc_r2_numpy_arrays_1d_vs_2d_mismatched_dim_raises_s3_10():
    psi = _complex_statevector(3, seed=79)
    rho = _complex_density_matrix_s3(2, seed=83)
    with pytest.raises(ValueError, match='Mismatched dimensions'):
        measures._numpy_arrays_to_state_vectors_or_density_matrices(psi, rho, qid_shape=None, validate=True, atol=1e-07)

def test_qsc_r2_fidelity_int_states_and_validation_s3_11():
    assert measures.fidelity(0, 0) == 1.0
    assert measures.fidelity(0, 1) == 0.0
    assert measures.fidelity(1, 1, qid_shape=(2,)) == 1.0
    with pytest.raises(ValueError, match='non-negative'):
        measures.fidelity(-1, 0)
    with pytest.raises(ValueError, match='maximum computational basis state'):
        measures.fidelity(2, 0, qid_shape=(2,))

def test_qsc_r2_fidelity_product_states_s3_12():
    q0, q1 = cirq.LineQubit.range(2)
    a = cirq.KET_PLUS(q0) * cirq.KET_ZERO(q1)
    b = cirq.KET_PLUS(q0) * cirq.KET_ONE(q1)
    np.testing.assert_allclose(measures.fidelity(a, b), 0.0, atol=1e-07)
    np.testing.assert_allclose(measures.fidelity(a, a), 1.0, atol=1e-07)
    c = cirq.KET_PLUS(q0)
    with pytest.raises(ValueError, match='Mismatched number of qubits'):
        measures.fidelity(a, c)

def test_qsc_r2_fidelity_ambiguous_2d_arrays_raises_s3_13():
    rho = _complex_density_matrix_s3(2, seed=89)
    sigma = _complex_density_matrix_s3(2, seed=97)
    with pytest.raises(ValueError, match='ambiguous'):
        measures.fidelity(rho, sigma)

def test_qsc_r2_fidelity_2d_arrays_with_qid_shape_reshapes_s3_14():
    psi = _complex_statevector(4, seed=101)
    phi = _complex_statevector(4, seed=103)
    got = measures.fidelity(psi.reshape(2, 2), phi.reshape(2, 2), qid_shape=(2, 2))
    expected = float(np.abs(np.vdot(psi, phi)) ** 2)
    np.testing.assert_allclose(got, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_von_neumann_entropy_pure_and_mixed_s3_15():
    psi = _complex_statevector(2, seed=107)
    np.testing.assert_allclose(measures.von_neumann_entropy(psi), 0.0, atol=1e-07)
    rho = _complex_density_matrix_s3(2, seed=109)
    eigs = np.linalg.eigvalsh(rho)
    expected = float(-np.sum(np.abs(eigs) * np.log2(np.abs(eigs) + 1e-300)))
    got = measures.von_neumann_entropy(rho)
    np.testing.assert_allclose(got, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(measures.von_neumann_entropy(np.eye(2, dtype=complex) / 2), 1.0, atol=1e-07)

def test_qsc_r2_entanglement_fidelity_unitary_and_depolarizing_s3_16():
    u = _complex_unitary_s3(2, seed=113)
    gate = cirq.MatrixGate(u)
    expected = float(np.abs(np.trace(u)) ** 2 / 4)
    np.testing.assert_allclose(measures.entanglement_fidelity(gate), expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(measures.entanglement_fidelity(cirq.I), 1.0, rtol=1e-06, atol=1e-07)
    dep = cirq.depolarize(0.5)
    ks = cirq.kraus(dep)
    expected_dep = float(sum((np.abs(np.trace(k)) ** 2 for k in ks)) / 4)
    np.testing.assert_allclose(measures.entanglement_fidelity(dep), expected_dep, rtol=1e-06, atol=1e-07)

# === Segment 4 ===
import numpy as np
import pytest
import cirq
from cirq.qis import measures

def _complex_statevector_s4(d: int=2, seed: int=42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    return v / np.linalg.norm(v)

def _complex_density_matrix_s4(d: int=2, seed: int=42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = a @ a.conj().T
    return rho / np.trace(rho)

def _complex_unitary_s4(d: int=2, seed: int=42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    q, r = np.linalg.qr(z)
    ph = np.diag(r) / np.abs(np.diag(r))
    return q * ph

def test_qsc_r2_fidelity_complex_ndarray_fast_path_density_vs_density_s4_1():
    rho = _complex_density_matrix_s4(2, seed=19)
    sigma = _complex_density_matrix_s4(2, seed=23)
    rho_wrapped = cirq.density_matrix(rho)
    sigma_wrapped = cirq.density_matrix(sigma)
    got = measures.fidelity(rho_wrapped, sigma_wrapped)
    r1 = measures._sqrt_positive_semidefinite_matrix(rho)
    r2 = measures._sqrt_positive_semidefinite_matrix(sigma)
    expected = float(np.sum(np.linalg.svd(r1 @ r2, compute_uv=False)) ** 2)
    np.testing.assert_allclose(got, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(measures.fidelity(rho_wrapped, rho_wrapped), 1.0, rtol=1e-06, atol=1e-07)
