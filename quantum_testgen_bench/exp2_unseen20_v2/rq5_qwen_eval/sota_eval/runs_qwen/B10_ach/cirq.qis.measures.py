# === Segment 0 ===
import numpy as np
import pytest
import cirq
from cirq.qis.measures import fidelity, von_neumann_entropy, entanglement_fidelity, _sqrt_positive_semidefinite_matrix, _validate_int_state, _validate_product_state, _fidelity_state_vectors_or_density_matrices, _numpy_arrays_to_state_vectors_or_density_matrices

def test_sqrt_positive_semidefinite_matrix_identity_s0_1_s0_1():
    mat = np.eye(3, dtype=complex)
    result = _sqrt_positive_semidefinite_matrix(mat)
    np.testing.assert_allclose(result, np.eye(3, dtype=complex), atol=1e-10)

def test_sqrt_positive_semidefinite_matrix_diagonal_s0_2_s0_2():
    mat = np.diag([4.0, 9.0, 16.0]).astype(complex)
    result = _sqrt_positive_semidefinite_matrix(mat)
    expected = np.diag([2.0, 3.0, 4.0]).astype(complex)
    np.testing.assert_allclose(result, expected, atol=1e-10)

def test_sqrt_positive_semidefinite_matrix_squared_gives_original_s0_3_s0_3():
    np.random.seed(42)
    B = np.random.randn(4, 4) + 1j * np.random.randn(4, 4)
    mat = B @ B.conj().T
    sqrt_mat = _sqrt_positive_semidefinite_matrix(mat)
    reconstructed = sqrt_mat @ sqrt_mat
    np.testing.assert_allclose(reconstructed, mat, atol=1e-08)

def test_validate_int_state_valid_s0_4_s0_4():
    _validate_int_state(0, (2, 2))
    _validate_int_state(3, (2, 2))
    _validate_int_state(5, None)

def test_validate_int_state_negative_s0_5_s0_5():
    with pytest.raises(ValueError, match='must be non-negative'):
        _validate_int_state(-1, (2, 2))

def test_validate_int_state_exceeds_dim_s0_6_s0_6():
    with pytest.raises(ValueError, match='maximum computational basis state'):
        _validate_int_state(4, (2, 2))

def test_validate_int_state_no_qid_shape_s0_7_s0_7():
    _validate_int_state(1000, None)

def test_fidelity_int_same_s0_8_s0_8():
    assert fidelity(0, 0) == 1.0
    assert fidelity(3, 3) == 1.0

def test_fidelity_int_different_s0_9_s0_9():
    assert fidelity(0, 1) == 0.0
    assert fidelity(2, 5) == 0.0

def test_fidelity_int_with_qid_shape_validation_s0_10_s0_10():
    with pytest.raises(ValueError, match='must be non-negative'):
        fidelity(-1, 0, qid_shape=(2, 2))
    with pytest.raises(ValueError, match='maximum computational basis state'):
        fidelity(0, 4, qid_shape=(2, 2))

def test_fidelity_int_skip_validation_s0_11_s0_11():
    result = fidelity(-1, 0, validate=False)
    assert result == 0.0

def test_fidelity_numpy_identical_state_vectors_s0_12_s0_12():
    sv = np.array([1, 0], dtype=complex)
    result = fidelity(sv, sv)
    assert result == pytest.approx(1.0)

def test_fidelity_numpy_orthogonal_state_vectors_s0_13_s0_13():
    sv1 = np.array([1, 0], dtype=complex)
    sv2 = np.array([0, 1], dtype=complex)
    result = fidelity(sv1, sv2)
    assert result == pytest.approx(0.0)

def test_fidelity_numpy_partial_overlap_s0_14_s0_14():
    sv1 = np.array([1, 0], dtype=complex)
    sv2 = np.array([1, 1], dtype=complex) / np.sqrt(2)
    result = fidelity(sv1, sv2)
    assert result == pytest.approx(0.5)

def test_fidelity_numpy_density_matrices_identical_s0_15_s0_15():
    rho = np.array([[1, 0], [0, 0]], dtype=complex)
    result = fidelity(rho, rho, qid_shape=(2,))
    assert result == pytest.approx(1.0)

def test_fidelity_numpy_density_matrices_orthogonal_s0_16_s0_16():
    rho1 = np.array([[1, 0], [0, 0]], dtype=complex)
    rho2 = np.array([[0, 0], [0, 1]], dtype=complex)
    result = fidelity(rho1, rho2, qid_shape=(2,))
    assert result == pytest.approx(0.0)

def test_fidelity_numpy_mixed_vector_and_density_s0_17_s0_17():
    sv = np.array([1, 0], dtype=complex)
    rho = np.array([[1, 0], [0, 0]], dtype=complex)
    result = fidelity(sv, rho, qid_shape=(2,))
    assert result == pytest.approx(1.0)

def test_fidelity_numpy_mismatched_dimensions_s0_18_s0_18():
    sv1 = np.array([1, 0], dtype=complex)
    sv2 = np.array([1, 0, 0], dtype=complex)
    with pytest.raises(ValueError, match='Mismatched dimensions'):
        fidelity(sv1, sv2)

def test_fidelity_numpy_invalid_qid_shape_s0_19_s0_19():
    sv = np.array([1, 0], dtype=complex)
    with pytest.raises(ValueError, match='Invalid state dimension'):
        fidelity(sv, sv, qid_shape=(3,))

def test_fidelity_density_matrix_input_s0_20_s0_20():
    rho = np.array([[1, 0], [0, 0]], dtype=complex)
    result = fidelity(rho, rho, qid_shape=(2,))
    assert result == pytest.approx(1.0)

def test_fidelity_two_qubit_state_vectors_s0_21_s0_21():
    sv1 = np.array([1, 0, 0, 0], dtype=complex)
    sv2 = np.array([0, 0, 0, 1], dtype=complex)
    result = fidelity(sv1, sv2)
    assert result == pytest.approx(0.0)

def test_fidelity_two_qubit_same_state_s0_22_s0_22():
    sv = np.array([0, 1, 0, 0], dtype=complex)
    result = fidelity(sv, sv)
    assert result == pytest.approx(1.0)

def test_fidelity_sv_sv_identical_s0_23_s0_23():
    sv = np.array([1, 0], dtype=complex)
    assert _fidelity_state_vectors_or_density_matrices(sv, sv) == pytest.approx(1.0)

def test_fidelity_sv_dm_s0_24_s0_24():
    sv = np.array([1, 0], dtype=complex)
    rho = np.array([[1, 0], [0, 0]], dtype=complex)
    assert _fidelity_state_vectors_or_density_matrices(sv, rho) == pytest.approx(1.0)

def test_fidelity_dm_sv_s0_25_s0_25():
    sv = np.array([1, 0], dtype=complex)
    rho = np.array([[1, 0], [0, 0]], dtype=complex)
    assert _fidelity_state_vectors_or_density_matrices(rho, sv) == pytest.approx(1.0)

def test_fidelity_dm_dm_identical_s0_26_s0_26():
    rho = np.array([[0.5, 0], [0, 0.5]], dtype=complex)
    result = _fidelity_state_vectors_or_density_matrices(rho, rho)
    assert result == pytest.approx(1.0)

def test_von_neumann_entropy_pure_state_s0_27_s0_27():
    sv = np.array([1, 0], dtype=complex)
    result = von_neumann_entropy(sv)
    assert result == pytest.approx(0.0)

def test_von_neumann_entropy_maximally_mixed_qubit_s0_28_s0_28():
    rho = np.array([[0.5, 0], [0, 0.5]], dtype=complex)
    result = von_neumann_entropy(rho)
    assert result == pytest.approx(1.0)

def test_von_neumann_entropy_pure_density_matrix_s0_29_s0_29():
    rho = np.array([[1, 0], [0, 0]], dtype=complex)
    result = von_neumann_entropy(rho)
    assert result == pytest.approx(0.0)

def test_von_neumann_entropy_partial_mixed_s0_30_s0_30():
    rho = np.array([[0.9, 0], [0, 0.1]], dtype=complex)
    result = von_neumann_entropy(rho)
    expected = -0.9 * np.log2(0.9) - 0.1 * np.log2(0.1)
    assert result == pytest.approx(expected, abs=1e-06)

def test_von_neumann_entropy_with_qid_shape_s0_31_s0_31():
    rho = np.array([[0.5, 0], [0, 0.5]], dtype=complex)
    result = von_neumann_entropy(rho, qid_shape=(2,))
    assert result == pytest.approx(1.0)

def test_entanglement_fidelity_identity_s0_32_s0_32():
    result = entanglement_fidelity(cirq.IdentityGate(1))
    assert result == pytest.approx(1.0)

def test_entanglement_fidelity_x_gate_s0_33_s0_33():
    result = entanglement_fidelity(cirq.X)
    assert result == pytest.approx(0.0)

def test_entanglement_fidelity_h_gate_s0_34_s0_34():
    result = entanglement_fidelity(cirq.H)
    assert result == pytest.approx(0.0)

def test_entanglement_fidelity_amplitude_damping_s0_35_s0_35():
    op = cirq.amplitude_damp(0.01)
    result = entanglement_fidelity(op)
    assert result > 0.9

def test_entanglement_fidelity_two_qubit_cnot_s0_36_s0_36():
    result = entanglement_fidelity(cirq.CNOT)
    assert result == pytest.approx(0.25)

def test_entanglement_fidelity_range_s0_37_s0_37():
    for gate in [cirq.I, cirq.X, cirq.Y, cirq.Z, cirq.H, cirq.S]:
        result = entanglement_fidelity(gate)
        assert 0.0 <= result <= 1.0

def test_numpy_arrays_both_vectors_s0_38_s0_38():
    sv1 = np.array([1, 0], dtype=complex)
    sv2 = np.array([0, 1], dtype=complex)
    r1, r2 = _numpy_arrays_to_state_vectors_or_density_matrices(sv1, sv2, qid_shape=(2,), validate=True, atol=1e-07)
    assert r1.ndim == 1
    assert r2.ndim == 1

def test_numpy_arrays_both_density_matrices_s0_39_s0_39():
    rho1 = np.array([[1, 0], [0, 0]], dtype=complex)
    rho2 = np.array([[0, 0], [0, 1]], dtype=complex)
    r1, r2 = _numpy_arrays_to_state_vectors_or_density_matrices(rho1, rho2, qid_shape=(2,), validate=True, atol=1e-07)
    assert r1.ndim == 2
    assert r2.ndim == 2

def test_numpy_arrays_ambiguous_qid_shape_raises_s0_40_s0_40():
    rho1 = np.array([[1, 0], [0, 0]], dtype=complex)
    rho2 = np.array([[0, 0], [0, 1]], dtype=complex)
    with pytest.raises(ValueError, match='ambiguous'):
        _numpy_arrays_to_state_vectors_or_density_matrices(rho1, rho2, qid_shape=None, validate=True, atol=1e-07)

def test_fidelity_symmetric_s0_41_s0_41():
    sv1 = np.array([1, 1], dtype=complex) / np.sqrt(2)
    sv2 = np.array([1, 0], dtype=complex)
    f12 = fidelity(sv1, sv2)
    f21 = fidelity(sv2, sv1)
    assert f12 == pytest.approx(f21)

def test_fidelity_with_validate_false_s0_42_s0_42():
    sv1 = np.array([1, 0], dtype=complex)
    sv2 = np.array([1, 0], dtype=complex)
    result = fidelity(sv1, sv2, validate=False)
    assert result == pytest.approx(1.0)
import numpy as np
import pytest
import cirq
from cirq.qis.measures import fidelity, von_neumann_entropy, entanglement_fidelity, _validate_int_state, _validate_product_state, _sqrt_positive_semidefinite_matrix, _fidelity_state_vectors_or_density_matrices, _numpy_arrays_to_state_vectors_or_density_matrices

def test_validate_int_state_negative_raises_s1_1_s0_43():
    with pytest.raises(ValueError, match='must be non-negative'):
        _validate_int_state(-1, None)

def test_validate_int_state_exceeds_qid_shape_raises_s1_2_s0_44():
    with pytest.raises(ValueError, match='maximum computational basis state'):
        _validate_int_state(4, (2, 2))

def test_validate_int_state_at_boundary_ok_s1_3_s0_45():
    _validate_int_state(3, (2, 2))

def test_validate_int_state_qid_shape_none_no_dim_check_s1_4_s0_46():
    _validate_int_state(1000, None)

def test_validate_int_state_zero_ok_s1_5_s0_47():
    _validate_int_state(0, (2,))

def test_validate_product_state_shape_mismatch_raises_s1_6_s0_48():
    q0 = cirq.LineQubit(0)
    q1 = cirq.LineQubit(1)
    ps = cirq.ProductState({q0: cirq.quantum_state(np.array([1, 0], dtype=complex)), q1: cirq.quantum_state(np.array([0, 1], dtype=complex))})
    with pytest.raises(ValueError, match='Invalid state for given qid shape'):
        _validate_product_state(ps, (3, 3))

def test_validate_product_state_matching_shape_ok_s1_7_s0_49():
    q0 = cirq.LineQubit(0)
    q1 = cirq.LineQubit(1)
    ps = cirq.ProductState({q0: cirq.quantum_state(np.array([1, 0], dtype=complex)), q1: cirq.quantum_state(np.array([0, 1], dtype=complex))})
    _validate_product_state(ps, (2, 2))

def test_validate_product_state_qid_shape_none_ok_s1_8_s0_50():
    q0 = cirq.LineQubit(0)
    ps = cirq.ProductState({q0: cirq.quantum_state(np.array([1, 0], dtype=complex))})
    _validate_product_state(ps, None)

def test_fidelity_int_same_state_s1_9_s0_51():
    assert fidelity(0, 0) == 1.0

def test_fidelity_int_different_states_s1_10_s0_52():
    assert fidelity(0, 1) == 0.0

def test_fidelity_int_validate_false_skips_check_s1_11_s0_53():
    assert fidelity(-1, -1, validate=False) == 1.0

def test_fidelity_int_validate_true_raises_on_negative_s1_12_s0_54():
    with pytest.raises(ValueError, match='must be non-negative'):
        fidelity(-1, 0)

def test_fidelity_int_validate_true_raises_on_exceed_s1_13_s0_55():
    with pytest.raises(ValueError, match='maximum computational basis state'):
        fidelity(4, 0, qid_shape=(2, 2))

def test_fidelity_product_states_identical_s1_14_s0_56():
    q0 = cirq.LineQubit(0)
    q1 = cirq.LineQubit(1)
    ps = cirq.ProductState({q0: cirq.quantum_state(np.array([1, 0], dtype=complex)), q1: cirq.quantum_state(np.array([0, 1], dtype=complex))})
    assert fidelity(ps, ps) == pytest.approx(1.0)

def test_fidelity_product_states_orthogonal_s1_15_s0_57():
    q0 = cirq.LineQubit(0)
    ps1 = cirq.ProductState({q0: cirq.quantum_state(np.array([1, 0], dtype=complex))})
    ps2 = cirq.ProductState({q0: cirq.quantum_state(np.array([0, 1], dtype=complex))})
    assert fidelity(ps1, ps2) == pytest.approx(0.0)

def test_fidelity_product_states_mismatched_length_raises_s1_16_s0_58():
    q0 = cirq.LineQubit(0)
    q1 = cirq.LineQubit(1)
    ps1 = cirq.ProductState({q0: cirq.quantum_state(np.array([1, 0], dtype=complex))})
    ps2 = cirq.ProductState({q0: cirq.quantum_state(np.array([1, 0], dtype=complex)), q1: cirq.quantum_state(np.array([0, 1], dtype=complex))})
    with pytest.raises(ValueError, match='Mismatched number of qubits'):
        fidelity(ps1, ps2)

def test_fidelity_complex_vectors_identical_s1_17_s0_59():
    v = np.array([1, 0], dtype=complex)
    assert fidelity(v, v) == pytest.approx(1.0)

def test_fidelity_complex_vectors_orthogonal_s1_18_s0_60():
    v1 = np.array([1, 0], dtype=complex)
    v2 = np.array([0, 1], dtype=complex)
    assert fidelity(v1, v2) == pytest.approx(0.0)

def test_fidelity_complex_vectors_superposition_s1_19_s0_61():
    v1 = np.array([1, 0], dtype=complex)
    v2 = np.array([1, 1], dtype=complex) / np.sqrt(2)
    assert fidelity(v1, v2) == pytest.approx(0.5)

def test_fidelity_vector_vs_density_matrix_s1_20_s0_62():
    v = np.array([1, 0], dtype=complex)
    rho = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=complex)
    assert fidelity(v, rho) == pytest.approx(0.5)

def test_fidelity_density_matrix_vs_vector_s1_21_s0_63():
    rho = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=complex)
    v = np.array([1, 0], dtype=complex)
    assert fidelity(rho, v) == pytest.approx(0.5)

def test_fidelity_mismatched_dimensions_raises_s1_22_s0_64():
    v1 = np.array([1, 0], dtype=complex)
    v2 = np.array([1, 0, 0], dtype=complex)
    with pytest.raises(ValueError, match='Mismatched dimensions'):
        fidelity(v1, v2)

def test_fidelity_qid_shape_mismatch_raises_s1_23_s0_65():
    v = np.array([1, 0], dtype=complex)
    with pytest.raises(ValueError, match='Invalid state dimension for given qid shape'):
        fidelity(v, v, qid_shape=(2, 2))

def test_fidelity_validate_false_skips_dimension_check_s1_24_s0_66():
    v1b = np.array([1, 0], dtype=complex)
    v2b = np.array([1, 0], dtype=complex)
    result = fidelity(v1b, v2b, validate=False)
    assert result == pytest.approx(1.0)

def test_fidelity_2d_ambiguous_qid_shape_raises_s1_25_s0_67():
    rho = np.array([[1, 0], [0, 1]], dtype=complex)
    with pytest.raises(ValueError, match='ambiguous'):
        fidelity(rho, rho, qid_shape=None)

def test_fidelity_int_and_array_falls_through_to_quantum_state_s1_26_s0_68():
    v = np.array([1, 0], dtype=complex)
    result = fidelity(0, v, qid_shape=(2,))
    assert result == pytest.approx(1.0)

def test_fidelity_infer_qid_shape_failure_raises_s1_27_s0_69():
    v1 = np.array([1, 0], dtype=complex)
    v2 = np.array([1, 0, 0], dtype=complex)
    with pytest.raises(ValueError):
        fidelity(v1, v2, qid_shape=None)

def test_von_neumann_entropy_pure_state_s1_28_s0_70():
    v = np.array([1, 0], dtype=complex)
    assert von_neumann_entropy(v) == pytest.approx(0.0)

def test_von_neumann_entropy_maximally_mixed_qubit_s1_29_s0_71():
    rho = np.array([[0.5, 0], [0, 0.5]], dtype=complex)
    assert von_neumann_entropy(rho) == pytest.approx(1.0)

def test_von_neumann_entropy_partial_mixed_s1_30_s0_72():
    rho = np.array([[0.75, 0], [0, 0.25]], dtype=complex)
    expected = -0.75 * np.log2(0.75) - 0.25 * np.log2(0.25)
    assert von_neumann_entropy(rho) == pytest.approx(expected, abs=1e-06)

def test_von_neumann_entropy_density_matrix_with_qid_shape_s1_31_s0_73():
    rho = np.array([[0.5, 0], [0, 0.5]], dtype=complex)
    assert von_neumann_entropy(rho, qid_shape=(2,)) == pytest.approx(1.0)

def test_von_neumann_entropy_validate_false_s1_32_s0_74():
    rho = np.array([[0.5, 0], [0, 0.5]], dtype=complex)
    result = von_neumann_entropy(rho, validate=False)
    assert result == pytest.approx(1.0)

def test_von_neumann_entropy_non_density_matrix_returns_zero_s1_33_s0_75():
    v = np.array([1, 0], dtype=complex)
    assert von_neumann_entropy(v) == pytest.approx(0.0)

def test_von_neumann_entropy_invalid_density_matrix_raises_s1_34_s0_76():
    rho = np.array([[1, 2], [2, 1]], dtype=complex)
    with pytest.raises(Exception):
        von_neumann_entropy(rho, validate=True)

def test_entanglement_fidelity_identity_s1_35_s0_77():
    gate = cirq.I
    assert entanglement_fidelity(gate) == pytest.approx(1.0)

def test_entanglement_fidelity_x_gate_s1_36_s0_78():
    gate = cirq.X
    assert entanglement_fidelity(gate) == pytest.approx(0.0)

def test_entanglement_fidelity_h_gate_s1_37_s0_79():
    gate = cirq.H
    assert entanglement_fidelity(gate) == pytest.approx(0.0)

def test_entanglement_fidelity_two_qubit_cnot_s1_38_s0_80():
    gate = cirq.CNOT
    assert entanglement_fidelity(gate) == pytest.approx(0.25)

def test_entanglement_fidelity_amplitude_damping_s1_39_s0_81():
    op = cirq.amplitude_damp(0.1)
    result = entanglement_fidelity(op)
    assert 0.0 <= result <= 1.0

def test_sqrt_psd_identity_s1_40_s0_82():
    mat = np.eye(3, dtype=complex)
    result = _sqrt_positive_semidefinite_matrix(mat)
    np.testing.assert_allclose(result, np.eye(3), atol=1e-10)

def test_sqrt_psd_diagonal_s1_41_s0_83():
    mat = np.diag([4.0, 9.0, 16.0]).astype(complex)
    result = _sqrt_positive_semidefinite_matrix(mat)
    expected = np.diag([2.0, 3.0, 4.0]).astype(complex)
    np.testing.assert_allclose(result, expected, atol=1e-10)

def test_sqrt_psd_with_negative_eigenvalues_s1_42_s0_84():
    mat = np.array([[1, 0], [0, -1e-15]], dtype=complex)
    result = _sqrt_positive_semidefinite_matrix(mat)
    assert not np.any(np.isnan(result))

def test_fidelity_svdm_both_1d_s1_43_s0_85():
    v1 = np.array([1, 0], dtype=complex)
    v2 = np.array([0, 1], dtype=complex)
    assert _fidelity_state_vectors_or_density_matrices(v1, v2) == pytest.approx(0.0)

def test_fidelity_svdm_1d_2d_s1_44_s0_86():
    v = np.array([1, 0], dtype=complex)
    rho = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=complex)
    result = _fidelity_state_vectors_or_density_matrices(v, rho)
    assert result == pytest.approx(0.5)

def test_fidelity_svdm_2d_1d_s1_45_s0_87():
    rho = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=complex)
    v = np.array([1, 0], dtype=complex)
    result = _fidelity_state_vectors_or_density_matrices(rho, v)
    assert result == pytest.approx(0.5)

def test_fidelity_svdm_both_2d_s1_46_s0_88():
    rho1 = np.array([[1, 0], [0, 0]], dtype=complex)
    rho2 = np.array([[1, 0], [0, 0]], dtype=complex)
    result = _fidelity_state_vectors_or_density_matrices(rho1, rho2)
    assert result == pytest.approx(1.0)

def test_fidelity_svdm_2d_2d_orthogonal_s1_47_s0_89():
    rho1 = np.array([[1, 0], [0, 0]], dtype=complex)
    rho2 = np.array([[0, 0], [0, 1]], dtype=complex)
    result = _fidelity_state_vectors_or_density_matrices(rho1, rho2)
    assert result == pytest.approx(0.0)

def test_numpy_arrays_reshape_2d_nonsquare_s1_48_s0_90():
    arr = np.array([[1, 0, 0, 0]], dtype=complex)
    arr2 = np.array([1, 0, 0, 0], dtype=complex)
    s1, s2 = _numpy_arrays_to_state_vectors_or_density_matrices(arr, arr2, qid_shape=(2, 2), validate=True, atol=1e-07)
    assert s1.ndim == 1
    assert s2.ndim == 1

def test_numpy_arrays_mismatched_dims_raises_s1_49_s0_91():
    v1 = np.array([1, 0], dtype=complex)
    v2 = np.array([1, 0, 0], dtype=complex)
    with pytest.raises(ValueError, match='Mismatched dimensions'):
        _numpy_arrays_to_state_vectors_or_density_matrices(v1, v2, qid_shape=None, validate=True, atol=1e-07)

def test_numpy_arrays_qid_shape_mismatch_raises_s1_50_s0_92():
    v = np.array([1, 0], dtype=complex)
    with pytest.raises(ValueError, match='Invalid state dimension for given qid shape'):
        _numpy_arrays_to_state_vectors_or_density_matrices(v, v, qid_shape=(2, 2), validate=True, atol=1e-07)

def test_numpy_arrays_validate_false_skips_checks_s1_51_s0_93():
    v1 = np.array([1, 0], dtype=complex)
    v2 = np.array([1, 0], dtype=complex)
    s1, s2 = _numpy_arrays_to_state_vectors_or_density_matrices(v1, v2, qid_shape=None, validate=False, atol=1e-07)
    assert s1.ndim == 1
    assert s2.ndim == 1

def test_numpy_arrays_2d_vs_1d_compatible_prod_s1_52_s0_94():
    rho = np.array([[1, 0], [0, 0]], dtype=complex)
    v = np.array([1, 0, 0, 0], dtype=complex)
    s1, s2 = _numpy_arrays_to_state_vectors_or_density_matrices(rho, v, qid_shape=(4,), validate=True, atol=1e-07)
    assert s1.ndim == 1

def test_numpy_arrays_1d_vs_2d_compatible_prod_s1_53_s0_95():
    v = np.array([1, 0, 0, 0], dtype=complex)
    rho = np.array([[1, 0], [0, 0]], dtype=complex)
    s1, s2 = _numpy_arrays_to_state_vectors_or_density_matrices(v, rho, qid_shape=(4,), validate=True, atol=1e-07)
    assert s2.ndim == 1

def test_fidelity_real_dtype_not_complex_path_s1_54_s0_96():
    v = np.array([1.0, 0.0])
    result = fidelity(v, v, qid_shape=(2,))
    assert result == pytest.approx(1.0)

def test_fidelity_2d_different_shapes_smaller_first_s1_55_s0_97():
    rho1 = np.array([[1, 0], [0, 0]], dtype=complex)
    rho2 = np.array([[1, 0, 0], [0, 0, 0], [0, 0, 0]], dtype=complex)
    with pytest.raises(ValueError, match='Mismatched dimensions'):
        fidelity(rho1, rho2, qid_shape=None)

def test_fidelity_2d_different_shapes_larger_first_s1_56_s0_98():
    rho1 = np.array([[1, 0, 0], [0, 0, 0], [0, 0, 0]], dtype=complex)
    rho2 = np.array([[1, 0], [0, 0]], dtype=complex)
    with pytest.raises(ValueError, match='Mismatched dimensions'):
        fidelity(rho1, rho2, qid_shape=None)

def test_von_neumann_entropy_two_qubit_max_mixed_s1_57_s0_99():
    rho = np.eye(4, dtype=complex) / 4
    assert von_neumann_entropy(rho) == pytest.approx(2.0)

# === Segment 1 ===
import numpy as np
import pytest
from cirq.qis.measures import _fidelity_state_vectors_or_density_matrices

def test_fidelity_density_matrices_2d_2d_nontrivial_s1_1():
    """Test that the 2d-2d density matrix fidelity branch correctly squares the sum of SVD values.
    Uses two non-identity density matrices where the result differs from the un-squared sum."""
    rho1 = np.array([[0.5, 0], [0, 0.5]], dtype=complex)
    rho2 = np.array([[0.8, 0], [0, 0.2]], dtype=complex)
    result = _fidelity_state_vectors_or_density_matrices(rho1, rho2)
    expected = (np.sqrt(0.4) + np.sqrt(0.1)) ** 2
    assert result == pytest.approx(expected, abs=1e-10)
    assert result != pytest.approx(np.sqrt(0.4) + np.sqrt(0.1), abs=1e-06)
