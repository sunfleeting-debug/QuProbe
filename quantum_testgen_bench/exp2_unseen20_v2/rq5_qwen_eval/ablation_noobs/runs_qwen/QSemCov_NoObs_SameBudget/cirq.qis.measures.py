# === Segment 0 ===
import numpy as np
import pytest
import cirq
from cirq.qis.measures import fidelity, von_neumann_entropy, entanglement_fidelity, _sqrt_positive_semidefinite_matrix, _validate_int_state, _validate_product_state, _fidelity_state_vectors_or_density_matrices, _numpy_arrays_to_state_vectors_or_density_matrices

def test_sqrt_positive_semidefinite_identity_s0_1():
    """sqrt(I) should be I."""
    I = np.eye(3, dtype=complex)
    result = _sqrt_positive_semidefinite_matrix(I)
    np.testing.assert_allclose(result, I, atol=1e-10)

def test_sqrt_positive_semidefinite_diagonal_s0_2():
    """sqrt of diagonal matrix should give element-wise sqrt."""
    mat = np.diag([4.0, 9.0, 16.0]).astype(complex)
    result = _sqrt_positive_semidefinite_matrix(mat)
    expected = np.diag([2.0, 3.0, 4.0]).astype(complex)
    np.testing.assert_allclose(result, expected, atol=1e-10)

def test_sqrt_positive_semidefinite_squares_back_s0_3():
    """(sqrt(A))^2 should recover A for a PSD matrix."""
    rng = np.random.default_rng(42)
    A = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
    A = A @ A.conj().T
    sqrt_A = _sqrt_positive_semidefinite_matrix(A)
    np.testing.assert_allclose(sqrt_A @ sqrt_A, A, atol=1e-08)

def test_sqrt_positive_semidefinite_zero_s0_4():
    """sqrt of zero matrix is zero."""
    Z = np.zeros((2, 2), dtype=complex)
    result = _sqrt_positive_semidefinite_matrix(Z)
    np.testing.assert_allclose(result, Z, atol=1e-12)

def test_validate_int_state_valid_s0_5():
    """Should not raise for valid states."""
    _validate_int_state(0, (2, 2))
    _validate_int_state(3, (2, 2))
    _validate_int_state(5, None)

def test_validate_int_state_negative_s0_6():
    with pytest.raises(ValueError, match='must be non-negative'):
        _validate_int_state(-1, (2, 2))

def test_validate_int_state_exceeds_dim_s0_7():
    with pytest.raises(ValueError, match='maximum computational basis state'):
        _validate_int_state(4, (2, 2))

def test_validate_int_state_none_qid_shape_s0_8():
    """No shape check when qid_shape is None."""
    _validate_int_state(1000, None)

def test_validate_product_state_none_shape_s0_9():
    ps = cirq.ProductState(cirq.q(0))
    _validate_product_state(ps, None)

def test_fidelity_int_same_s0_10():
    assert fidelity(0, 0) == 1.0
    assert fidelity(3, 3) == 1.0

def test_fidelity_int_different_s0_11():
    assert fidelity(0, 1) == 0.0
    assert fidelity(2, 5) == 0.0

def test_fidelity_int_validation_negative_s0_12():
    with pytest.raises(ValueError, match='must be non-negative'):
        fidelity(-1, 0)

def test_fidelity_int_validation_exceeds_s0_13():
    with pytest.raises(ValueError, match='maximum computational basis state'):
        fidelity(4, 0, qid_shape=(2, 2))

def test_fidelity_int_no_validate_s0_14():
    """With validate=False, negative ints should not raise."""
    result = fidelity(-1, 0, validate=False)
    assert result == 0.0

def test_fidelity_state_vectors_identical_s0_15():
    v = np.array([1, 0, 0, 0], dtype=complex)
    assert np.isclose(fidelity(v, v), 1.0)

def test_fidelity_state_vectors_orthogonal_s0_16():
    v1 = np.array([1, 0], dtype=complex)
    v2 = np.array([0, 1], dtype=complex)
    assert np.isclose(fidelity(v1, v2), 0.0)

def test_fidelity_state_vectors_known_s0_17():
    v1 = np.array([1, 0], dtype=complex)
    v2 = np.array([1, 1], dtype=complex) / np.sqrt(2)
    assert np.isclose(fidelity(v1, v2), 0.5, atol=1e-10)

def test_fidelity_state_vectors_global_phase_s0_18():
    """Fidelity should be invariant under global phase."""
    v1 = np.array([1, 0], dtype=complex)
    v2 = np.array([1j, 0], dtype=complex)
    assert np.isclose(fidelity(v1, v2), 1.0, atol=1e-10)

def test_fidelity_state_vectors_mismatched_dim_s0_19():
    v1 = np.array([1, 0], dtype=complex)
    v2 = np.array([1, 0, 0], dtype=complex)
    with pytest.raises(ValueError, match='Mismatched dimensions'):
        fidelity(v1, v2)

def test_fidelity_state_vectors_with_qid_shape_s0_20():
    v1 = np.array([1, 0, 0, 0], dtype=complex)
    v2 = np.array([0, 1, 0, 0], dtype=complex)
    assert np.isclose(fidelity(v1, v2, qid_shape=(2, 2)), 0.0)

def test_fidelity_state_vectors_invalid_qid_shape_s0_21():
    v1 = np.array([1, 0], dtype=complex)
    v2 = np.array([0, 1], dtype=complex)
    with pytest.raises(ValueError, match='Invalid state dimension'):
        fidelity(v1, v2, qid_shape=(2, 2, 2))

def test_fidelity_density_matrices_identical_pure_s0_22():
    rho = np.array([[1, 0], [0, 0]], dtype=complex)
    assert np.isclose(fidelity(rho, rho, qid_shape=(2,)), 1.0, atol=1e-07)

def test_fidelity_density_matrices_orthogonal_pure_s0_23():
    rho1 = np.array([[1, 0], [0, 0]], dtype=complex)
    rho2 = np.array([[0, 0], [0, 1]], dtype=complex)
    assert np.isclose(fidelity(rho1, rho2, qid_shape=(2,)), 0.0, atol=1e-07)

def test_fidelity_density_matrices_mixed_s0_24():
    rho1 = np.array([[1, 0], [0, 0]], dtype=complex)
    rho2 = np.eye(2, dtype=complex) / 2
    expected = 0.5
    result = fidelity(rho1, rho2, qid_shape=(2,))
    assert np.isclose(result, expected, atol=1e-07)

def test_fidelity_vector_vs_density_matrix_s0_25():
    """Fidelity between a state vector and a density matrix."""
    v = np.array([1, 0], dtype=complex)
    rho = np.array([[0.5, 0], [0, 0.5]], dtype=complex)
    result = fidelity(v, rho, qid_shape=(2,))
    assert np.isclose(result, 0.5, atol=1e-07)

def test_fidelity_density_matrix_vs_vector_s0_26():
    rho = np.array([[0.5, 0], [0, 0.5]], dtype=complex)
    v = np.array([0, 1], dtype=complex)
    result = fidelity(rho, v, qid_shape=(2,))
    assert np.isclose(result, 0.5, atol=1e-07)

def test_fidelity_via_quantum_state_s0_27():
    """Test the general path using cirq state objects."""
    s1 = cirq.KET_ZERO(0)
    s2 = cirq.KET_ZERO(0)
    assert np.isclose(fidelity(s1, s2), 1.0)

def test_fidelity_via_quantum_state_orthogonal_s0_28():
    s1 = cirq.KET_ZERO(0)
    s2 = cirq.KET_ONE(0)
    assert np.isclose(fidelity(s1, s2), 0.0)

def test_fidelity_sv_sv_direct_s0_29():
    v1 = np.array([1, 0], dtype=complex)
    v2 = np.array([0, 1], dtype=complex)
    assert _fidelity_state_vectors_or_density_matrices(v1, v2) == 0.0

def test_fidelity_sv_dm_direct_s0_30():
    v = np.array([1, 0], dtype=complex)
    rho = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=complex)
    result = _fidelity_state_vectors_or_density_matrices(v, rho)
    assert np.isclose(result, 0.5, atol=1e-10)

def test_fidelity_dm_sv_direct_s0_31():
    rho = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=complex)
    v = np.array([1, 0], dtype=complex)
    result = _fidelity_state_vectors_or_density_matrices(rho, v)
    assert np.isclose(result, 0.5, atol=1e-10)

def test_fidelity_dm_dm_direct_s0_32():
    rho1 = np.array([[1, 0], [0, 0]], dtype=complex)
    rho2 = np.array([[1, 0], [0, 0]], dtype=complex)
    result = _fidelity_state_vectors_or_density_matrices(rho1, rho2)
    assert np.isclose(result, 1.0, atol=1e-07)

def test_numpy_arrays_reshape_2d_nonsquare_to_1d_s0_33():
    """A 2D non-square array should be reshaped to 1D."""
    arr = np.array([[1, 0, 0, 0]], dtype=complex)
    arr2 = np.array([1, 0, 0, 0], dtype=complex)
    r1, r2 = _numpy_arrays_to_state_vectors_or_density_matrices(arr, arr2, qid_shape=(2, 2), validate=True, atol=1e-07)
    assert r1.ndim == 1
    assert r2.ndim == 1

def test_numpy_arrays_ambiguous_qid_shape_raises_s0_34():
    """Two square density matrices with no qid_shape should raise."""
    rho1 = np.array([[1, 0], [0, 0]], dtype=complex)
    rho2 = np.array([[0, 0], [0, 1]], dtype=complex)
    with pytest.raises(ValueError, match='ambiguous'):
        _numpy_arrays_to_state_vectors_or_density_matrices(rho1, rho2, qid_shape=None, validate=True, atol=1e-07)

def test_von_neumann_entropy_pure_state_s0_35():
    """Pure state should have zero entropy."""
    v = np.array([1, 0], dtype=complex)
    result = von_neumann_entropy(v)
    assert np.isclose(result, 0.0, atol=1e-10)

def test_von_neumann_entropy_maximally_mixed_qubit_s0_36():
    """Maximally mixed qubit I/2 should have entropy 1 bit."""
    rho = np.eye(2, dtype=complex) / 2
    result = von_neumann_entropy(rho, qid_shape=(2,))
    assert np.isclose(result, 1.0, atol=1e-10)

def test_von_neumann_entropy_partial_mixed_s0_37():
    """rho = diag(0.5, 0.5, 0, 0) -> entropy = 1 bit."""
    rho = np.diag([0.5, 0.5, 0.0, 0.0]).astype(complex)
    result = von_neumann_entropy(rho, qid_shape=(2, 2))
    assert np.isclose(result, 1.0, atol=1e-10)

def test_von_neumann_entropy_classical_mixture_s0_38():
    """rho = diag(0.9, 0.1) -> entropy = -0.9*log2(0.9) - 0.1*log2(0.1)."""
    rho = np.diag([0.9, 0.1]).astype(complex)
    expected = -0.9 * np.log2(0.9) - 0.1 * np.log2(0.1)
    result = von_neumann_entropy(rho, qid_shape=(2,))
    assert np.isclose(result, expected, atol=1e-10)

def test_von_neumann_entropy_zero_state_s0_39():
    """|0> pure state -> entropy 0."""
    v = np.array([1, 0, 0, 0], dtype=complex)
    result = von_neumann_entropy(v, qid_shape=(2, 2))
    assert np.isclose(result, 0.0, atol=1e-10)

def test_von_neumann_entropy_3qubit_maximally_mixed_s0_40():
    """Maximally mixed 3-qubit state -> entropy = 3 bits."""
    rho = np.eye(8, dtype=complex) / 8
    result = von_neumann_entropy(rho, qid_shape=(2, 2, 2))
    assert np.isclose(result, 3.0, atol=1e-10)

def test_von_neumann_entropy_density_matrix_via_quantum_state_s0_41():
    """Pass a QuantumState density matrix."""
    rho = np.eye(2, dtype=complex) / 2
    qs = cirq.density_matrix(rho, qid_shape=(2,))
    result = von_neumann_entropy(qs)
    assert np.isclose(result, 1.0, atol=1e-10)

def test_von_neumann_entropy_nonnegative_s0_42():
    """Entropy should always be non-negative."""
    rng = np.random.default_rng(42)
    A = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    result = von_neumann_entropy(rho, qid_shape=(2, 2))
    assert result >= 0.0

def test_entanglement_fidelity_identity_s0_43():
    """Identity channel on 1 qubit -> F_e = 1."""
    op = cirq.I
    result = entanglement_fidelity(op)
    assert np.isclose(result, 1.0, atol=1e-10)

def test_entanglement_fidelity_amplitude_damping_s0_44():
    """Amplitude damping channel Kraus ops:
    K0 = [[1,0],[0,sqrt(1-g)]], K1 = [[0,sqrt(g)],[0,0]]
    tr(K0) = 1 + sqrt(1-g), tr(K1) = 0
    F_e = |1+sqrt(1-g)|^2 / 4
    """
    g = 0.3
    op = cirq.amplitude_damp(g)
    result = entanglement_fidelity(op)
    expected = (1 + np.sqrt(1 - g)) ** 2 / 4.0
    assert np.isclose(result, expected, atol=1e-07)

def test_entanglement_fidelity_two_qubit_identity_s0_45():
    """Identity on 2 qubits -> F_e = 1."""
    op = cirq.IdentityGate(2)
    result = entanglement_fidelity(op)
    assert np.isclose(result, 1.0, atol=1e-10)

def test_entanglement_fidelity_range_s0_46():
    """Entanglement fidelity should be in [0, 1]."""
    op = cirq.depolarize(0.5)
    result = entanglement_fidelity(op)
    assert 0.0 <= result <= 1.0

def test_fidelity_3qubit_ghz_s0_47():
    """GHZ state vs itself -> fidelity 1."""
    ghz = np.zeros(8, dtype=complex)
    ghz[0] = 1 / np.sqrt(2)
    ghz[7] = 1 / np.sqrt(2)
    assert np.isclose(fidelity(ghz, ghz, qid_shape=(2, 2, 2)), 1.0, atol=1e-10)

def test_fidelity_3qubit_ghz_vs_zero_s0_48():
    """GHZ vs |000> -> |<000|GHZ>|^2 = 1/2."""
    ghz = np.zeros(8, dtype=complex)
    ghz[0] = 1 / np.sqrt(2)
    ghz[7] = 1 / np.sqrt(2)
    zero = np.zeros(8, dtype=complex)
    zero[0] = 1
    assert np.isclose(fidelity(ghz, zero, qid_shape=(2, 2, 2)), 0.5, atol=1e-10)

def test_fidelity_two_density_matrices_2qubit_s0_49():
    """Fidelity of two 2-qubit density matrices."""
    rho1 = np.zeros((4, 4), dtype=complex)
    rho1[0, 0] = 1.0
    rho2 = np.zeros((4, 4), dtype=complex)
    rho2[0, 0] = 1.0
    result = fidelity(rho1, rho2, qid_shape=(2, 2))
    assert np.isclose(result, 1.0, atol=1e-07)

def test_fidelity_density_matrix_2qubit_orthogonal_s0_50():
    """rho1 = |00><00|, rho2 = |11><11| -> F = 0."""
    rho1 = np.zeros((4, 4), dtype=complex)
    rho1[0, 0] = 1.0
    rho2 = np.zeros((4, 4), dtype=complex)
    rho2[3, 3] = 1.0
    result = fidelity(rho1, rho2, qid_shape=(2, 2))
    assert np.isclose(result, 0.0, atol=1e-07)

def test_fidelity_vector_vs_density_2qubit_s0_51():
    """|00> vs I/4 (maximally mixed 2-qubit)."""
    v = np.zeros(4, dtype=complex)
    v[0] = 1.0
    rho = np.eye(4, dtype=complex) / 4
    result = fidelity(v, rho, qid_shape=(2, 2))
    assert np.isclose(result, 0.25, atol=1e-07)

def test_von_neumann_entropy_single_eigenvalue_s0_52():
    """rho = |0><0| -> entropy 0."""
    rho = np.array([[1, 0], [0, 0]], dtype=complex)
    result = von_neumann_entropy(rho, qid_shape=(2,))
    assert np.isclose(result, 0.0, atol=1e-10)

def test_von_neumann_entropy_entropy_bound_s0_53():
    """Entropy of d-dim system is at most log2(d)."""
    rho = np.eye(4, dtype=complex) / 4
    result = von_neumann_entropy(rho, qid_shape=(2, 2))
    assert np.isclose(result, 2.0, atol=1e-10)
    assert result <= 2.0 + 1e-10

def test_fidelity_no_validate_unnormalized_s0_54():
    """With validate=False, unnormalized vectors should still compute."""
    v1 = np.array([2, 0], dtype=complex)
    v2 = np.array([1, 0], dtype=complex)
    result = fidelity(v1, v2, validate=False)
    assert np.isclose(result, 4.0, atol=1e-10)

def test_fidelity_cirq_state_vs_int_s0_55():
    """Test fidelity between a cirq state and an integer (general path)."""
    s = cirq.KET_ZERO(0)
    result = fidelity(s, 0)
    assert np.isclose(result, 1.0)

def test_fidelity_cirq_state_vs_int_different_s0_56():
    s = cirq.KET_ZERO(0)
    result = fidelity(s, 1)
    assert np.isclose(result, 0.0)

def test_von_neumann_entropy_no_validate_s0_57():
    """With validate=False, should still compute entropy."""
    rho = np.diag([0.5, 0.5]).astype(complex)
    result = von_neumann_entropy(rho, qid_shape=(2,), validate=False)
    assert np.isclose(result, 1.0, atol=1e-10)

def test_fidelity_density_matrix_numerical_s0_58():
    """Test fidelity with a slightly noisy density matrix."""
    rho1 = np.array([[1, 0], [0, 0]], dtype=complex)
    rho2 = np.array([[0.99, 0.01], [0.01, 0.01]], dtype=complex)
    result = fidelity(rho1, rho2, qid_shape=(2,), atol=0.01)
    assert 0.9 < result <= 1.0

def test_entanglement_fidelity_phase_damp_s0_59():
    """Phase damping channel.
    K0 = [[1,0],[0,sqrt(1-l)]], K1 = [[0,0],[0,sqrt(l)]]
    tr(K0) = 1 + sqrt(1-l), tr(K1) = sqrt(l)
    F_e = [(1+sqrt(1-l))^2 + l] / 4
    """
    l = 0.2
    op = cirq.phase_damp(l)
    result = entanglement_fidelity(op)
    expected = ((1 + np.sqrt(1 - l)) ** 2 + l) / 4.0
    assert np.isclose(result, expected, atol=1e-07)

def test_fidelity_complex_superposition_s0_60():
    """Test fidelity with complex-valued state vectors."""
    v1 = np.array([1, 1j], dtype=complex) / np.sqrt(2)
    v2 = np.array([1, -1j], dtype=complex) / np.sqrt(2)
    assert np.isclose(fidelity(v1, v2), 0.0, atol=1e-10)

def test_fidelity_complex_superposition_same_s0_61():
    v = np.array([1, 1j], dtype=complex) / np.sqrt(2)
    assert np.isclose(fidelity(v, v), 1.0, atol=1e-10)

def test_fidelity_product_vs_entangled_s0_62():
    """|00> vs Bell state (|00>+|11>)/sqrt(2) -> F = 1/2."""
    v_product = np.array([1, 0, 0, 0], dtype=complex)
    v_bell = np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2)
    result = fidelity(v_product, v_bell, qid_shape=(2, 2))
    assert np.isclose(result, 0.5, atol=1e-10)

def test_von_neumann_entropy_bell_state_density_s0_63():
    """Reduced density matrix of Bell state is I/2 -> entropy = 1."""
    rho = np.eye(2, dtype=complex) / 2
    result = von_neumann_entropy(rho, qid_shape=(2,))
    assert np.isclose(result, 1.0, atol=1e-10)

def test_fidelity_density_matrix_no_qid_shape_raises_s0_64():
    """Two square density matrices without qid_shape should raise."""
    rho1 = np.array([[1, 0], [0, 0]], dtype=complex)
    rho2 = np.array([[0, 0], [0, 1]], dtype=complex)
    with pytest.raises(ValueError, match='ambiguous'):
        fidelity(rho1, rho2)

def test_fidelity_state_vector_no_qid_shape_s0_65():
    """State vectors with no qid_shape should work (inferred)."""
    v1 = np.array([1, 0], dtype=complex)
    v2 = np.array([0, 1], dtype=complex)
    result = fidelity(v1, v2)
    assert np.isclose(result, 0.0)

def test_entanglement_fidelity_manual_kraus_s0_66():
    """Manually construct a channel and verify F_e."""
    g = 0.5
    K0 = np.array([[1, 0], [0, np.sqrt(1 - g)]], dtype=complex)
    K1 = np.array([[0, np.sqrt(g)], [0, 0]], dtype=complex)
    expected = (np.abs(1 + np.sqrt(1 - g)) ** 2 + 0) / 4.0
    op = cirq.amplitude_damp(g)
    result = entanglement_fidelity(op)
    assert np.isclose(result, expected, atol=1e-07)

def test_fidelity_identity_vs_pure_s0_67():
    """I/2 vs |0><0| -> F = 0.5."""
    rho_id = np.eye(2, dtype=complex) / 2
    rho_pure = np.array([[1, 0], [0, 0]], dtype=complex)
    result = fidelity(rho_id, rho_pure, qid_shape=(2,))
    assert np.isclose(result, 0.5, atol=1e-07)

def test_von_neumann_entropy_near_zero_eigenvalue_s0_68():
    """Entropy should handle near-zero eigenvalues gracefully."""
    rho = np.diag([1.0, 1e-15]).astype(complex)
    result = von_neumann_entropy(rho, qid_shape=(2,))
    assert result < 0.01

def test_fidelity_mixed_states_formula_s0_69():
    """Verify F(rho1, rho2) = (tr sqrt(sqrt(rho1) rho2 sqrt(rho1)))^2."""
    rho1 = np.diag([0.7, 0.3]).astype(complex)
    rho2 = np.diag([0.4, 0.6]).astype(complex)
    result = fidelity(rho1, rho2, qid_shape=(2,))
    expected = (np.sqrt(0.7 * 0.4) + np.sqrt(0.3 * 0.6)) ** 2
    assert np.isclose(result, expected, atol=1e-07)

def test_fidelity_density_matrices_offdiag_s0_70():
    """Test fidelity with off-diagonal density matrices."""
    rho1 = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=complex)
    rho2 = np.array([[1, 0], [0, 0]], dtype=complex)
    result = fidelity(rho1, rho2, qid_shape=(2,))
    assert np.isclose(result, 0.5, atol=1e-07)

# === Segment 1 ===
import numpy as np
import pytest
import cirq
from cirq.qis.measures import fidelity, von_neumann_entropy, entanglement_fidelity, _sqrt_positive_semidefinite_matrix, _validate_int_state, _validate_product_state, _fidelity_state_vectors_or_density_matrices, _numpy_arrays_to_state_vectors_or_density_matrices

def test_validate_product_state_valid_s1_1():
    ps = cirq.ProductState([cirq.q(0), cirq.q(1)])
    _validate_product_state(ps, (2, 2))

def test_validate_product_state_mismatch_s1_2():
    ps = cirq.ProductState([cirq.q(0), cirq.q(1)])
    with pytest.raises(ValueError, match='Invalid state for given qid shape'):
        _validate_product_state(ps, (3, 3))

# === Segment 2 ===
import numpy as np
import pytest
import cirq
from cirq.qis.measures import fidelity, von_neumann_entropy, entanglement_fidelity, _sqrt_positive_semidefinite_matrix, _validate_int_state, _validate_product_state, _fidelity_state_vectors_or_density_matrices, _numpy_arrays_to_state_vectors_or_density_matrices

def test_fidelity_product_state_same_s2_1():
    ps1 = cirq.ProductState({cirq.q(0): cirq.KET_ZERO, cirq.q(1): cirq.KET_ZERO})
    ps2 = cirq.ProductState({cirq.q(0): cirq.KET_ZERO, cirq.q(1): cirq.KET_ZERO})
    assert np.isclose(fidelity(ps1, ps2), 1.0)

def test_fidelity_product_state_different_s2_2():
    ps1 = cirq.ProductState({cirq.q(0): cirq.KET_ZERO, cirq.q(1): cirq.KET_ZERO})
    ps2 = cirq.ProductState({cirq.q(0): cirq.KET_ZERO, cirq.q(1): cirq.KET_ONE})
    assert np.isclose(fidelity(ps1, ps2), 0.0)

def test_fidelity_product_state_partial_overlap_s2_3():
    ps1 = cirq.ProductState({cirq.q(0): cirq.KET_ZERO, cirq.q(1): cirq.KET_ZERO})
    ps2 = cirq.ProductState({cirq.q(0): cirq.KET_PLUS, cirq.q(1): cirq.KET_ZERO})
    assert np.isclose(fidelity(ps1, ps2), 0.5, atol=1e-10)

# === Segment 3 ===
import numpy as np
import pytest
import cirq
from cirq.qis.measures import fidelity, von_neumann_entropy, entanglement_fidelity, _sqrt_positive_semidefinite_matrix, _validate_int_state, _validate_product_state, _fidelity_state_vectors_or_density_matrices, _numpy_arrays_to_state_vectors_or_density_matrices

def test_fidelity_complex_ndarray_state_vectors_s3_1():
    """Two complex numpy state vectors should use the ndarray branch."""
    v1 = np.array([1.0, 0.0], dtype=np.complex128)
    v2 = np.array([1.0, 0.0], dtype=np.complex128)
    result = fidelity(v1, v2)
    assert result == pytest.approx(1.0, abs=1e-10)
    v3 = np.array([0.0, 1.0], dtype=np.complex128)
    result2 = fidelity(v1, v3)
    assert result2 == pytest.approx(0.0, abs=1e-10)
    v4 = np.array([1.0 / np.sqrt(2), 1.0 / np.sqrt(2)], dtype=np.complex128)
    result3 = fidelity(v1, v4)
    assert result3 == pytest.approx(0.5, abs=1e-10)

def test_fidelity_complex_ndarray_no_validate_s3_2():
    """Complex ndarray with validate=False."""
    v1 = np.array([1, 0], dtype=np.complex128)
    v2 = np.array([0, 1], dtype=np.complex128)
    result = fidelity(v1, v2, validate=False)
    assert result == pytest.approx(0.0, abs=1e-10)

def test_fidelity_complex_ndarray_mismatched_dims_s3_3():
    """Complex ndarray with mismatched dimensions should raise ValueError."""
    v1 = np.array([1, 0], dtype=np.complex128)
    v2 = np.array([1, 0, 0], dtype=np.complex128)
    with pytest.raises(ValueError, match='Mismatched dimensions'):
        fidelity(v1, v2)

def test_fidelity_complex_ndarray_3d_tensors_s3_4():
    """Complex ndarray with 3D state tensors should be handled."""
    t1 = np.zeros((2, 2, 2), dtype=np.complex128)
    t1[0, 0, 0] = 1.0
    t2 = np.zeros((2, 2, 2), dtype=np.complex128)
    t2[0, 0, 0] = 1.0
    result = fidelity(t1, t2)
    assert result == pytest.approx(1.0, abs=1e-10)

def test_fidelity_int_no_validate_s3_5():
    """Integer states with validate=False should skip validation."""
    result = fidelity(0, 1, validate=False)
    assert result == 0.0
    result2 = fidelity(1, 1, validate=False)
    assert result2 == 1.0

def test_numpy_arrays_state2_ndim_gt2_s3_6():
    """state2 with ndim > 2 should be reshaped to 1D (line 168)."""
    v1 = np.zeros(8, dtype=np.complex128)
    v1[0] = 1.0
    t2 = np.zeros((2, 2, 2), dtype=np.complex128)
    t2[0, 0, 0] = 1.0
    s1, s2 = _numpy_arrays_to_state_vectors_or_density_matrices(v1, t2, qid_shape=None, validate=True, atol=1e-07)
    assert s2.ndim == 1
    assert s2.shape == (8,)
    assert np.allclose(s2, v1)

def test_numpy_arrays_state1_ndim_gt2_s3_7():
    """state1 with ndim > 2 should be reshaped to 1D."""
    t1 = np.zeros((2, 2, 2), dtype=np.complex128)
    t1[0, 0, 0] = 1.0
    v2 = np.zeros(8, dtype=np.complex128)
    v2[0] = 1.0
    s1, s2 = _numpy_arrays_to_state_vectors_or_density_matrices(t1, v2, qid_shape=None, validate=True, atol=1e-07)
    assert s1.ndim == 1
    assert s1.shape == (8,)
    assert np.allclose(s1, v2)

def test_numpy_arrays_both_state_tensors_with_qid_shape_s3_8():
    """Both 2D square arrays matching qid_shape should be reshaped to 1D."""
    t1 = np.array([[1, 0], [0, 0]], dtype=np.complex128)
    t2 = np.array([[1, 0], [0, 0]], dtype=np.complex128)
    qid_shape = (2, 2)
    s1, s2 = _numpy_arrays_to_state_vectors_or_density_matrices(t1, t2, qid_shape=qid_shape, validate=True, atol=1e-07)
    assert s1.ndim == 1
    assert s2.ndim == 1
    assert s1.shape == (4,)
    assert s2.shape == (4,)
    assert np.allclose(s1, [1, 0, 0, 0])
    assert np.allclose(s2, [1, 0, 0, 0])

def test_numpy_arrays_both_2d_ambiguous_qid_shape_s3_9():
    """Both 2D square arrays with qid_shape=None should raise ValueError."""
    t1 = np.array([[1, 0], [0, 0]], dtype=np.complex128)
    t2 = np.array([[1, 0], [0, 0]], dtype=np.complex128)
    with pytest.raises(ValueError, match='ambiguous'):
        _numpy_arrays_to_state_vectors_or_density_matrices(t1, t2, qid_shape=None, validate=True, atol=1e-07)

def test_numpy_arrays_state1_tensor_state2_density_s3_10():
    """state1 is a state tensor (smaller), state2 is a density matrix (larger)."""
    t1 = np.array([[1, 0], [0, 0]], dtype=np.complex128)
    rho2 = np.zeros((4, 4), dtype=np.complex128)
    rho2[0, 0] = 1.0
    s1, s2 = _numpy_arrays_to_state_vectors_or_density_matrices(t1, rho2, qid_shape=None, validate=True, atol=1e-07)
    assert s1.ndim == 1
    assert s1.shape == (4,)
    assert s2.ndim == 2

def test_numpy_arrays_state1_density_state2_tensor_s3_11():
    """state1 is a density matrix (larger), state2 is a state tensor (smaller)."""
    rho1 = np.zeros((4, 4), dtype=np.complex128)
    rho1[0, 0] = 1.0
    t2 = np.array([[1, 0], [0, 0]], dtype=np.complex128)
    s1, s2 = _numpy_arrays_to_state_vectors_or_density_matrices(rho1, t2, qid_shape=None, validate=True, atol=1e-07)
    assert s1.ndim == 2
    assert s2.ndim == 1
    assert s2.shape == (4,)

def test_numpy_arrays_state1_tensor_state2_vector_s3_12():
    """state1 is a 2D state tensor, state2 is a 1D state vector."""
    t1 = np.array([[1, 0], [0, 0]], dtype=np.complex128)
    v2 = np.array([1, 0, 0, 0], dtype=np.complex128)
    s1, s2 = _numpy_arrays_to_state_vectors_or_density_matrices(t1, v2, qid_shape=None, validate=True, atol=1e-07)
    assert s1.ndim == 1
    assert s1.shape == (4,)
    assert s2.ndim == 1

def test_numpy_arrays_state1_vector_state2_tensor_s3_13():
    """state1 is a 1D state vector, state2 is a 2D state tensor."""
    v1 = np.array([1, 0, 0, 0], dtype=np.complex128)
    t2 = np.array([[1, 0], [0, 0]], dtype=np.complex128)
    s1, s2 = _numpy_arrays_to_state_vectors_or_density_matrices(v1, t2, qid_shape=None, validate=True, atol=1e-07)
    assert s1.ndim == 1
    assert s2.ndim == 1
    assert s2.shape == (4,)

def test_fidelity_state_vector_vs_density_matrix_s3_14():
    """Fidelity between a state vector and a density matrix."""
    vec = np.array([1, 0], dtype=np.complex128)
    rho = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=np.complex128)
    result = _fidelity_state_vectors_or_density_matrices(vec, rho)
    assert result == pytest.approx(0.5, abs=1e-10)

def test_fidelity_density_matrix_vs_state_vector_s3_15():
    """Fidelity between a density matrix and a state vector (reversed)."""
    rho = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=np.complex128)
    vec = np.array([1, 0], dtype=np.complex128)
    result = _fidelity_state_vectors_or_density_matrices(rho, vec)
    assert result == pytest.approx(0.5, abs=1e-10)

def test_fidelity_two_density_matrices_s3_16():
    """Fidelity between two density matrices."""
    rho1 = np.array([[1, 0], [0, 0]], dtype=np.complex128)
    rho2 = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=np.complex128)
    result = _fidelity_state_vectors_or_density_matrices(rho1, rho2)
    assert result == pytest.approx(0.5, abs=1e-07)

def test_fidelity_two_density_matrices_same_s3_17():
    """Fidelity of a density matrix with itself should be 1."""
    rho = np.array([[0.5, 0.5], [0.5, 0.5]], dtype=np.complex128)
    result = _fidelity_state_vectors_or_density_matrices(rho, rho)
    assert result == pytest.approx(1.0, abs=1e-07)

def test_fidelity_complex_ndarray_mixed_vector_density_s3_18():
    """Complex ndarray: one vector, one density matrix with qid_shape."""
    vec = np.array([1, 0], dtype=np.complex128)
    rho = np.array([[1, 0], [0, 0]], dtype=np.complex128)
    result = fidelity(vec, rho, qid_shape=(2,))
    assert result == pytest.approx(1.0, abs=1e-10)

# === Segment 4 ===
import numpy as np
import pytest
import cirq
from cirq.qis.measures import fidelity, von_neumann_entropy, entanglement_fidelity, _sqrt_positive_semidefinite_matrix, _validate_int_state, _validate_product_state, _fidelity_state_vectors_or_density_matrices, _numpy_arrays_to_state_vectors_or_density_matrices

def test_qsc_noobs_r1_sqrt_psd_complex_hermitian_s4_1():
    """[I2] Complex Hermitian PSD matrix: verify S@S† == rho and S is PSD."""
    rng = np.random.default_rng(42)
    d = 3
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho).real
    S = _sqrt_positive_semidefinite_matrix(rho)
    np.testing.assert_allclose(S @ S.conj().T, rho, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(S, S.conj().T, rtol=1e-06, atol=1e-07)
    eigvals = np.linalg.eigvalsh(S)
    assert np.all(eigvals >= -1e-10)

def test_qsc_noobs_r1_sqrt_psd_identity_s4_2():
    """Identity matrix: sqrt(I) = I."""
    I = np.eye(4, dtype=complex)
    S = _sqrt_positive_semidefinite_matrix(I)
    np.testing.assert_allclose(S, I, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_sqrt_psd_rank1_projector_s4_3():
    """Rank-1 projector |psi><psi|: sqrt should be the projector itself."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    rho = np.outer(psi, psi.conj())
    S = _sqrt_positive_semidefinite_matrix(rho)
    np.testing.assert_allclose(S, rho, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_validate_int_state_valid_s4_4():
    """Valid integer states pass without error."""
    _validate_int_state(0, (2, 2))
    _validate_int_state(3, (2, 2))
    _validate_int_state(7, (2, 2, 2))
    _validate_int_state(0, None)
    _validate_int_state(100, None)

def test_qsc_noobs_r1_validate_int_state_negative_s4_5():
    """Negative state raises ValueError with correct message."""
    with pytest.raises(ValueError, match='must be non-negative, but -1 was given'):
        _validate_int_state(-1, (2, 2))
    with pytest.raises(ValueError, match='must be non-negative, but -5 was given'):
        _validate_int_state(-5, None)

def test_qsc_noobs_r1_validate_int_state_exceeds_dim_s4_6():
    """State >= dim raises ValueError."""
    with pytest.raises(ValueError, match='maximum computational basis state'):
        _validate_int_state(4, (2, 2))
    with pytest.raises(ValueError, match='maximum computational basis state'):
        _validate_int_state(8, (2, 2, 2))

def test_qsc_noobs_r1_fidelity_int_same_s4_7():
    """fidelity(n, n) == 1.0 for various n."""
    assert fidelity(0, 0) == 1.0
    assert fidelity(3, 3) == 1.0
    assert fidelity(7, 7) == 1.0

def test_qsc_noobs_r1_fidelity_int_different_s4_8():
    """fidelity(m, n) == 0.0 for m != n."""
    assert fidelity(0, 1) == 0.0
    assert fidelity(2, 3) == 0.0

def test_qsc_noobs_r1_fidelity_int_invalid_s4_9():
    """Negative integer raises ValueError."""
    with pytest.raises(ValueError, match='must be non-negative'):
        fidelity(-1, 0)

def test_qsc_noobs_r1_fidelity_statevector_complex_s4_10():
    """[I1] Complex state vectors: fidelity = |<psi|phi>|^2."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    phi = np.array([0.8 * np.exp(-1j * np.pi / 4), 0.6 * np.exp(1j * np.pi / 6)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    phi = phi / np.linalg.norm(phi)
    result = fidelity(psi, phi)
    expected = np.abs(np.vdot(psi, phi)) ** 2
    np.testing.assert_allclose(result, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_fidelity_statevector_same_s4_11():
    """fidelity(psi, psi) == 1 for complex state."""
    psi = np.array([0.5, 0.5 * np.exp(1j * 0.7), 0.5 * np.exp(1j * 1.3), 0.5 * np.exp(-1j * 0.4)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    result = fidelity(psi, psi)
    np.testing.assert_allclose(result, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_fidelity_statevector_orthogonal_s4_12():
    """Orthogonal complex states: fidelity = 0."""
    psi = np.array([1, 0], dtype=complex)
    phi = np.array([0, 1], dtype=complex)
    result = fidelity(psi, phi)
    np.testing.assert_allclose(result, 0.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_fidelity_density_matrices_complex_s4_13():
    """[I2] Complex mixed states: fidelity via Tr(sqrt(sqrt(rho1) rho2 sqrt(rho1)))."""
    rng = np.random.default_rng(42)
    d = 3
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho1 = A @ A.conj().T
    rho1 = rho1 / np.trace(rho1).real
    B = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho2 = B @ B.conj().T
    rho2 = rho2 / np.trace(rho2).real
    result = fidelity(rho1, rho2, qid_shape=(d,))
    from scipy.linalg import sqrtm, svdvals
    s1 = sqrtm(rho1)
    s2 = sqrtm(rho2)
    expected = np.sum(svdvals(s1 @ s2)) ** 2
    np.testing.assert_allclose(result, expected, rtol=1e-05, atol=1e-06)

def test_qsc_noobs_r1_fidelity_density_matrix_same_s4_14():
    """fidelity(rho, rho) == 1 for complex density matrix."""
    rng = np.random.default_rng(123)
    d = 2
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho).real
    result = fidelity(rho, rho, qid_shape=(d,))
    np.testing.assert_allclose(result, 1.0, rtol=1e-05, atol=1e-06)

def test_qsc_noobs_r1_fidelity_vector_vs_density_s4_15():
    """Fidelity between pure state vector and density matrix."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    rho = np.outer(psi, psi.conj())
    result = fidelity(psi, rho, qid_shape=(2,))
    np.testing.assert_allclose(result, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_fidelity_vector_vs_mixed_density_s4_16():
    """Fidelity between complex state vector and mixed density matrix."""
    rng = np.random.default_rng(7)
    d = 2
    psi = np.array([0.7, 0.7 * np.exp(1j * 0.9)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho).real
    result = fidelity(psi, rho, qid_shape=(d,))
    expected = np.real(np.conjugate(psi) @ rho @ psi)
    np.testing.assert_allclose(result, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_numpy_arrays_mismatched_dims_s4_17():
    """Mismatched dimensions raise ValueError."""
    a = np.array([1, 0], dtype=complex)
    b = np.array([1, 0, 0], dtype=complex)
    with pytest.raises(ValueError, match='Mismatched dimensions'):
        _numpy_arrays_to_state_vectors_or_density_matrices(a, b, None, True, 1e-07)

def test_qsc_noobs_r1_numpy_arrays_vector_pair_s4_18():
    """Two 1D arrays pass through unchanged."""
    a = np.array([1, 0], dtype=complex)
    b = np.array([0, 1], dtype=complex)
    r1, r2 = _numpy_arrays_to_state_vectors_or_density_matrices(a, b, (2,), True, 1e-07)
    np.testing.assert_allclose(r1, a, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(r2, b, rtol=1e-10, atol=1e-10)

def test_qsc_noobs_r1_fidelity_internal_sv_sv_s4_19():
    """Two state vectors: |<psi|phi>|^2."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    phi = np.array([1, 0], dtype=complex)
    result = _fidelity_state_vectors_or_density_matrices(psi, phi)
    expected = np.abs(np.vdot(psi, phi)) ** 2
    np.testing.assert_allclose(result, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_fidelity_internal_sv_dm_s4_20():
    """State vector vs density matrix: <psi|rho|psi>."""
    psi = np.array([0.5 + 0.5j, 0.5 - 0.5j], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    rng = np.random.default_rng(99)
    d = 2
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho).real
    result = _fidelity_state_vectors_or_density_matrices(psi, rho)
    expected = np.real(np.conjugate(psi) @ rho @ psi)
    np.testing.assert_allclose(result, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_fidelity_internal_dm_dm_s4_21():
    """Two density matrices: Uhlmann fidelity."""
    from scipy.linalg import sqrtm, svdvals
    rng = np.random.default_rng(55)
    d = 2
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho1 = A @ A.conj().T
    rho1 = rho1 / np.trace(rho1).real
    B = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho2 = B @ B.conj().T
    rho2 = rho2 / np.trace(rho2).real
    result = _fidelity_state_vectors_or_density_matrices(rho1, rho2)
    s1 = sqrtm(rho1)
    s2 = sqrtm(rho2)
    expected = np.sum(svdvals(s1 @ s2)) ** 2
    np.testing.assert_allclose(result, expected, rtol=1e-05, atol=1e-06)

def test_qsc_noobs_r1_vn_entropy_pure_state_s4_22():
    """Pure state vector has zero von Neumann entropy."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    result = von_neumann_entropy(psi)
    np.testing.assert_allclose(result, 0.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_vn_entropy_maximally_mixed_s4_23():
    """Maximally mixed state I/d has entropy log2(d)."""
    d = 4
    rho = np.eye(d, dtype=complex) / d
    result = von_neumann_entropy(rho, qid_shape=(d,))
    np.testing.assert_allclose(result, np.log2(d), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_vn_entropy_complex_mixed_s4_24():
    """[I2] Complex mixed state: entropy matches eigenvalue-based formula."""
    rng = np.random.default_rng(42)
    d = 3
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho).real
    result = von_neumann_entropy(rho, qid_shape=(d,))
    eigenvalues = np.linalg.eigvalsh(rho)
    eigenvalues = np.abs(eigenvalues)
    from scipy.stats import entropy
    expected = entropy(eigenvalues, base=2)
    np.testing.assert_allclose(result, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_vn_entropy_pure_density_matrix_s4_25():
    """Pure state as density matrix: entropy = 0."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    rho = np.outer(psi, psi.conj())
    result = von_neumann_entropy(rho, qid_shape=(2,))
    np.testing.assert_allclose(result, 0.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_vn_entropy_rank2_mixed_s4_26():
    """Rank-2 mixed state in d=3: entropy = 1 bit (equal eigenvalues 0.5, 0.5, 0)."""
    rho = np.array([[0.5, 0, 0], [0, 0.5, 0], [0, 0, 0]], dtype=complex)
    result = von_neumann_entropy(rho, qid_shape=(3,))
    np.testing.assert_allclose(result, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_vn_entropy_unitary_invariance_s4_27():
    """[O2] Von Neumann entropy is invariant under unitary conjugation."""
    rng = np.random.default_rng(42)
    d = 3
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho).real
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    rho_prime = U @ rho @ U.conj().T
    s1 = von_neumann_entropy(rho, qid_shape=(d,))
    s2 = von_neumann_entropy(rho_prime, qid_shape=(d,))
    np.testing.assert_allclose(s1, s2, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_entanglement_fidelity_identity_s4_28():
    """Identity channel on 1 qubit: entanglement fidelity = 1."""
    result = entanglement_fidelity(cirq.IdentityGate(1))
    np.testing.assert_allclose(result, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_entanglement_fidelity_amplitude_damping_s4_29():
    """Amplitude damping channel: verify against Kraus decomposition."""
    gamma = 0.3
    channel = cirq.amplitude_damp(gamma)
    result = entanglement_fidelity(channel)
    K0 = np.array([[1, 0], [0, np.sqrt(1 - gamma)]], dtype=complex)
    K1 = np.array([[0, np.sqrt(gamma)], [0, 0]], dtype=complex)
    expected = (np.abs(np.trace(K0)) ** 2 + np.abs(np.trace(K1)) ** 2) / 4.0
    np.testing.assert_allclose(result, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_fidelity_3qubit_entangled_s4_30():
    """3-qubit complex entangled state fidelity."""
    rng = np.random.default_rng(42)
    d = 8
    psi = rng.normal(size=d) + 1j * rng.normal(size=d)
    psi = psi / np.linalg.norm(psi)
    phi = rng.normal(size=d) + 1j * rng.normal(size=d)
    phi = phi / np.linalg.norm(phi)
    result = fidelity(psi, phi, qid_shape=(2, 2, 2))
    expected = np.abs(np.vdot(psi, phi)) ** 2
    np.testing.assert_allclose(result, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_fidelity_no_validate_s4_31():
    """With validate=False, no error even for slightly unnormalized states."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi_bad = psi * 1.001
    phi = np.array([1, 0], dtype=complex)
    result = fidelity(psi_bad, phi, validate=False)
    assert isinstance(result, float)

def test_qsc_noobs_r1_vn_entropy_no_validate_s4_32():
    """With validate=False, no error for slightly unnormalized density matrix."""
    rho = np.array([[0.5, 0], [0, 0.5]], dtype=complex) * 1.001
    result = von_neumann_entropy(rho, validate=False)
    assert isinstance(result, float)
    assert result >= 0

def test_qsc_noobs_r1_entanglement_fidelity_custom_kraus_s4_33():
    """Custom Kraus channel with complex entries."""
    K0 = np.array([[1, 0], [0, 0]], dtype=complex)
    K1 = np.array([[0, 0], [0, 1]], dtype=complex)
    channel = cirq.KrausChannel([K0, K1])
    result = entanglement_fidelity(channel)
    np.testing.assert_allclose(result, 0.5, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_fidelity_int_qid_shape_exceeded_s4_34():
    """Integer state exceeding qid_shape dimension raises ValueError."""
    with pytest.raises(ValueError, match='maximum computational basis state'):
        fidelity(4, 0, qid_shape=(2, 2))

def test_qsc_noobs_r1_numpy_arrays_qid_shape_mismatch_s4_35():
    """Dimension mismatch with qid_shape raises ValueError."""
    a = np.array([1, 0, 0], dtype=complex)
    b = np.array([0, 1, 0], dtype=complex)
    with pytest.raises(ValueError, match='Invalid state dimension for given qid shape'):
        _numpy_arrays_to_state_vectors_or_density_matrices(a, b, (2, 2), True, 1e-07)

def test_qsc_noobs_r1_fidelity_2q_density_matrices_s4_36():
    """2-qubit complex density matrices fidelity."""
    rng = np.random.default_rng(42)
    d = 4
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho1 = A @ A.conj().T
    rho1 = rho1 / np.trace(rho1).real
    B = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho2 = B @ B.conj().T
    rho2 = rho2 / np.trace(rho2).real
    result = fidelity(rho1, rho2, qid_shape=(2, 2))
    from scipy.linalg import sqrtm, svdvals
    s1 = sqrtm(rho1)
    s2 = sqrtm(rho2)
    expected = np.sum(svdvals(s1 @ s2)) ** 2
    np.testing.assert_allclose(result, expected, rtol=1e-05, atol=1e-06)

def test_qsc_noobs_r1_vn_entropy_2qubit_mixed_s4_37():
    """2-qubit complex mixed state entropy."""
    rng = np.random.default_rng(42)
    d = 4
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho).real
    result = von_neumann_entropy(rho, qid_shape=(2, 2))
    eigenvalues = np.linalg.eigvalsh(rho)
    eigenvalues = np.abs(eigenvalues)
    from scipy.stats import entropy
    expected = entropy(eigenvalues, base=2)
    np.testing.assert_allclose(result, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_fidelity_internal_dm_vs_sv_s4_38():
    """Density matrix vs state vector (reversed order)."""
    rng = np.random.default_rng(42)
    d = 2
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho).real
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    result = _fidelity_state_vectors_or_density_matrices(rho, psi)
    expected = np.real(np.conjugate(psi) @ rho @ psi)
    np.testing.assert_allclose(result, expected, rtol=1e-06, atol=1e-07)

# === Segment 5 ===
import numpy as np
import pytest
import cirq
from cirq.qis.measures import fidelity, von_neumann_entropy, entanglement_fidelity, _sqrt_positive_semidefinite_matrix, _validate_int_state, _validate_product_state, _fidelity_state_vectors_or_density_matrices, _numpy_arrays_to_state_vectors_or_density_matrices

def test_qsc_noobs_r2_numpy_arrays_1d_2d_reshape_state1_s5_1():
    """Lines 191-197: state1 is 2D, state2 is 1D, same total elements -> state1 reshaped to 1D."""
    rng = np.random.default_rng(42)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    psi = np.array([0.5, 0.5, 0.5, 0.5], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    s1, s2 = _numpy_arrays_to_state_vectors_or_density_matrices(rho, psi, qid_shape=None, validate=False, atol=1e-07)
    assert s1.ndim == 1
    assert s2.ndim == 1
    assert s1.shape == (4,)
    assert s2.shape == (4,)

def test_qsc_noobs_r2_numpy_arrays_2d_1d_reshape_state2_s5_2():
    """Lines 198-204: state1 is 1D, state2 is 2D, same total elements -> state2 reshaped to 1D."""
    rng = np.random.default_rng(42)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    psi = np.array([0.5, 0.5, 0.5, 0.5], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    s1, s2 = _numpy_arrays_to_state_vectors_or_density_matrices(psi, rho, qid_shape=None, validate=False, atol=1e-07)
    assert s1.ndim == 1
    assert s2.ndim == 1
    assert s1.shape == (4,)
    assert s2.shape == (4,)

def test_qsc_noobs_r2_numpy_arrays_2d_2d_mismatched_shapes_state1_smaller_s5_3():
    """Lines 183-186: state1.shape[0] < state2.shape[0] -> state1 reshaped to 1D."""
    rng = np.random.default_rng(42)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho2 = A @ A.conj().T
    rho2 = rho2 / np.trace(rho2)
    B = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    rho4 = B @ B.conj().T
    rho4 = rho4 / np.trace(rho4)
    s1, s2 = _numpy_arrays_to_state_vectors_or_density_matrices(rho2, rho4, qid_shape=None, validate=False, atol=1e-07)
    assert s1.ndim == 1
    assert s1.shape == (4,)
    assert s2.ndim == 2
    assert s2.shape == (4, 4)

def test_qsc_noobs_r2_numpy_arrays_2d_2d_mismatched_shapes_state2_smaller_s5_4():
    """Lines 187-190: state1.shape[0] > state2.shape[0] -> state2 reshaped to 1D."""
    rng = np.random.default_rng(42)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    rho4 = A @ A.conj().T
    rho4 = rho4 / np.trace(rho4)
    B = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho2 = B @ B.conj().T
    rho2 = rho2 / np.trace(rho2)
    s1, s2 = _numpy_arrays_to_state_vectors_or_density_matrices(rho4, rho2, qid_shape=None, validate=False, atol=1e-07)
    assert s1.ndim == 2
    assert s1.shape == (4, 4)
    assert s2.ndim == 1
    assert s2.shape == (4,)

def test_qsc_noobs_r2_fidelity_numpy_complex_arrays_path_s5_5():
    """Lines 129-138: fidelity with complex numpy arrays triggers the ndarray path."""
    psi1 = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi1 /= np.linalg.norm(psi1)
    psi2 = np.array([0.8 * np.exp(-1j * np.pi / 6), 0.6], dtype=complex)
    psi2 /= np.linalg.norm(psi2)
    result = fidelity(psi1, psi2)
    expected = np.abs(np.vdot(psi1, psi2)) ** 2
    np.testing.assert_allclose(result, expected, rtol=1e-10)

def test_qsc_noobs_r2_fidelity_numpy_complex_density_matrices_s5_6():
    """fidelity with complex density matrices (2D arrays)."""
    rng = np.random.default_rng(42)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho1 = A @ A.conj().T
    rho1 = rho1 / np.trace(rho1)
    B = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho2 = B @ B.conj().T
    rho2 = rho2 / np.trace(rho2)
    result = fidelity(rho1, rho2, qid_shape=(2,), validate=True)
    from scipy.linalg import sqrtm, svdvals
    sqrt_rho1 = sqrtm(rho1)
    sqrt_rho2 = sqrtm(rho2)
    expected = np.sum(svdvals(sqrt_rho1 @ sqrt_rho2)) ** 2
    np.testing.assert_allclose(result, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_fidelity_mixed_vector_and_density_s5_7():
    """fidelity with one state vector and one density matrix (mixed path)."""
    psi = np.array([1, 0], dtype=complex)
    rho = np.array([[0.5, 0.5 * np.exp(1j * 0.3)], [0.5 * np.exp(-1j * 0.3), 0.5]], dtype=complex)
    result = fidelity(psi, rho, qid_shape=(2,), validate=True)
    expected = np.real(np.conjugate(psi) @ rho @ psi)
    np.testing.assert_allclose(result, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_fidelity_int_states_with_qid_shape_s5_8():
    """Integer states with qid_shape validation."""
    assert fidelity(0, 0, qid_shape=(2, 2)) == 1.0
    assert fidelity(0, 1, qid_shape=(2, 2)) == 0.0
    with pytest.raises(ValueError, match='Invalid state for given qid shape'):
        fidelity(0, 4, qid_shape=(2, 2))

def test_qsc_noobs_r2_fidelity_int_states_no_validation_s5_9():
    """Integer states with validate=False skips validation."""
    result = fidelity(-1, 0, validate=False)
    assert result == 0.0
    result2 = fidelity(3, 3, validate=False)
    assert result2 == 1.0

def test_qsc_noobs_r2_numpy_arrays_2d_2d_same_shape_no_qid_shape_s5_10():
    """Lines 171-178: two 2D arrays with same shape but no qid_shape raises ValueError."""
    rng = np.random.default_rng(42)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho1 = A @ A.conj().T
    rho1 = rho1 / np.trace(rho1)
    B = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho2 = B @ B.conj().T
    rho2 = rho2 / np.trace(rho2)
    with pytest.raises(ValueError, match='qid shape of the given states is ambiguous'):
        _numpy_arrays_to_state_vectors_or_density_matrices(rho1, rho2, qid_shape=None, validate=True, atol=1e-07)

def test_qsc_noobs_r2_numpy_arrays_2d_2d_same_shape_with_qid_shape_vector_s5_11():
    """Lines 179-182: two 2D arrays with same shape matching qid_shape -> reshape to 1D."""
    rng = np.random.default_rng(42)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho1 = A @ A.conj().T
    rho1 = rho1 / np.trace(rho1)
    B = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho2 = B @ B.conj().T
    rho2 = rho2 / np.trace(rho2)
    s1, s2 = _numpy_arrays_to_state_vectors_or_density_matrices(rho1, rho2, qid_shape=(2, 2), validate=False, atol=1e-07)
    assert s1.ndim == 1
    assert s2.ndim == 1
    assert s1.shape == (4,)
    assert s2.shape == (4,)

def test_qsc_noobs_r2_numpy_arrays_validation_dimension_mismatch_s5_12():
    """Lines 213-214: dimension mismatch after reshape raises ValueError."""
    psi1 = np.array([1, 0], dtype=complex)
    psi2 = np.array([1, 0, 0], dtype=complex)
    with pytest.raises(ValueError, match='Mismatched dimensions'):
        _numpy_arrays_to_state_vectors_or_density_matrices(psi1, psi2, qid_shape=None, validate=True, atol=1e-07)

def test_qsc_noobs_r2_numpy_arrays_validation_qid_shape_mismatch_s5_13():
    """Lines 218-224: dimension doesn't match expected from qid_shape."""
    psi1 = np.array([1, 0], dtype=complex)
    psi2 = np.array([0, 1], dtype=complex)
    with pytest.raises(ValueError, match='Invalid state dimension for given qid shape'):
        _numpy_arrays_to_state_vectors_or_density_matrices(psi1, psi2, qid_shape=(2, 2), validate=True, atol=1e-07)

def test_qsc_noobs_r2_numpy_arrays_validation_density_matrix_s5_14():
    """Lines 225-229: validation of density matrices."""
    rng = np.random.default_rng(42)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho1 = A @ A.conj().T
    rho1 = rho1 / np.trace(rho1)
    B = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho2 = B @ B.conj().T
    rho2 = rho2 / np.trace(rho2)
    s1, s2 = _numpy_arrays_to_state_vectors_or_density_matrices(rho1, rho2, qid_shape=(2,), validate=True, atol=1e-07)
    assert s1.ndim == 2
    assert s2.ndim == 2
    np.testing.assert_allclose(np.trace(s1), 1.0, rtol=1e-10)
    np.testing.assert_allclose(np.trace(s2), 1.0, rtol=1e-10)

def test_qsc_noobs_r2_numpy_arrays_validation_state_vector_s5_15():
    """Lines 225-229: validation of state vectors."""
    psi1 = np.array([1, 0], dtype=complex)
    psi2 = np.array([0, 1], dtype=complex)
    s1, s2 = _numpy_arrays_to_state_vectors_or_density_matrices(psi1, psi2, qid_shape=(2,), validate=True, atol=1e-07)
    assert s1.ndim == 1
    assert s2.ndim == 1
    np.testing.assert_allclose(np.linalg.norm(s1), 1.0, rtol=1e-10)
    np.testing.assert_allclose(np.linalg.norm(s2), 1.0, rtol=1e-10)

def test_qsc_noobs_r2_fidelity_state_vectors_or_density_matrices_1d_2d_s5_16():
    """Line 238-240: state1 is 1D, state2 is 2D."""
    psi = np.array([1, 0], dtype=complex)
    rho = np.array([[0.7, 0.3 * np.exp(1j * 0.5)], [0.3 * np.exp(-1j * 0.5), 0.3]], dtype=complex)
    result = _fidelity_state_vectors_or_density_matrices(psi, rho)
    expected = np.real(np.conjugate(psi) @ rho @ psi)
    np.testing.assert_allclose(result, expected, rtol=1e-10)

def test_qsc_noobs_r2_fidelity_state_vectors_or_density_matrices_2d_1d_s5_17():
    """Lines 241-243: state1 is 2D, state2 is 1D."""
    rho = np.array([[0.7, 0.3 * np.exp(1j * 0.5)], [0.3 * np.exp(-1j * 0.5), 0.3]], dtype=complex)
    psi = np.array([1, 0], dtype=complex)
    result = _fidelity_state_vectors_or_density_matrices(rho, psi)
    expected = np.real(np.conjugate(psi) @ rho @ psi)
    np.testing.assert_allclose(result, expected, rtol=1e-10)

def test_qsc_noobs_r2_fidelity_state_vectors_or_density_matrices_2d_2d_s5_18():
    """Lines 244-248: both state1 and state2 are 2D (density matrices)."""
    rng = np.random.default_rng(42)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho1 = A @ A.conj().T
    rho1 = rho1 / np.trace(rho1)
    B = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho2 = B @ B.conj().T
    rho2 = rho2 / np.trace(rho2)
    result = _fidelity_state_vectors_or_density_matrices(rho1, rho2)
    from scipy.linalg import sqrtm, svdvals
    sqrt_rho1 = sqrtm(rho1)
    sqrt_rho2 = sqrtm(rho2)
    expected = np.sum(svdvals(sqrt_rho1 @ sqrt_rho2)) ** 2
    np.testing.assert_allclose(result, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_fidelity_state_vectors_or_density_matrices_1d_1d_complex_s5_19():
    """Lines 235-237: both 1D complex state vectors with nontrivial phases."""
    psi1 = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi1 /= np.linalg.norm(psi1)
    psi2 = np.array([0.8 * np.exp(-1j * np.pi / 6), 0.6], dtype=complex)
    psi2 /= np.linalg.norm(psi2)
    result = _fidelity_state_vectors_or_density_matrices(psi1, psi2)
    expected = np.abs(np.vdot(psi1, psi2)) ** 2
    np.testing.assert_allclose(result, expected, rtol=1e-10)

def test_qsc_noobs_r2_fidelity_symmetry_complex_states_s5_20():
    """fidelity(a, b) == fidelity(b, a) for complex state vectors."""
    psi1 = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi1 /= np.linalg.norm(psi1)
    psi2 = np.array([0.3 + 0.4j, 0.5 - 0.2j], dtype=complex)
    psi2 /= np.linalg.norm(psi2)
    f12 = fidelity(psi1, psi2)
    f21 = fidelity(psi2, psi1)
    np.testing.assert_allclose(f12, f21, rtol=1e-10)

def test_qsc_noobs_r2_fidelity_self_is_one_s5_21():
    """fidelity(psi, psi) == 1 for any normalized state."""
    psi = np.array([0.5, 0.5 * np.exp(1j * 0.7), 0.5 * np.exp(1j * 1.3), 0.3], dtype=complex)
    psi /= np.linalg.norm(psi)
    result = fidelity(psi, psi)
    np.testing.assert_allclose(result, 1.0, rtol=1e-10)

def test_qsc_noobs_r2_fidelity_orthogonal_states_zero_s5_22():
    """fidelity of orthogonal states is 0."""
    psi1 = np.array([1, 0], dtype=complex)
    psi2 = np.array([0, 1], dtype=complex)
    result = fidelity(psi1, psi2)
    np.testing.assert_allclose(result, 0.0, atol=1e-10)

def test_qsc_noobs_r2_fidelity_density_matrix_self_is_one_s5_23():
    """fidelity(rho, rho) == 1 for any valid density matrix."""
    rng = np.random.default_rng(42)
    A = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    result = fidelity(rho, rho, qid_shape=(3,), validate=True)
    np.testing.assert_allclose(result, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_fidelity_pure_state_vs_density_consistency_s5_24():
    """fidelity(|psi><psi|, rho) should equal fidelity(|psi>, rho) when using same representation."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi /= np.linalg.norm(psi)
    rng = np.random.default_rng(42)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    f_mixed = fidelity(psi, rho, qid_shape=(2,), validate=True)
    rho_pure = np.outer(psi, psi.conj())
    f_dm = fidelity(rho_pure, rho, qid_shape=(2,), validate=True)
    np.testing.assert_allclose(f_mixed, f_dm, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_fidelity_unitary_covariance_s5_25():
    """fidelity(U|psi>, U|phi>) == fidelity(|psi>, |phi>) for unitary U."""
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    psi1 = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi1 /= np.linalg.norm(psi1)
    psi2 = np.array([0.3 + 0.4j, 0.5 - 0.2j], dtype=complex)
    psi2 /= np.linalg.norm(psi2)
    f_original = fidelity(psi1, psi2)
    f_transformed = fidelity(U @ psi1, U @ psi2)
    np.testing.assert_allclose(f_original, f_transformed, rtol=1e-10)

def test_qsc_noobs_r2_fidelity_density_unitary_covariance_s5_26():
    """fidelity(U rho U^dag, U sigma U^dag) == fidelity(rho, sigma)."""
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho1 = A @ A.conj().T
    rho1 = rho1 / np.trace(rho1)
    B = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho2 = B @ B.conj().T
    rho2 = rho2 / np.trace(rho2)
    f_original = fidelity(rho1, rho2, qid_shape=(2,), validate=True)
    f_transformed = fidelity(U @ rho1 @ U.conj().T, U @ rho2 @ U.conj().T, qid_shape=(2,), validate=True)
    np.testing.assert_allclose(f_original, f_transformed, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_fidelity_2qubit_entangled_states_s5_27():
    """fidelity of 2-qubit entangled states with complex phases."""
    psi1 = np.array([1, 0, 0, np.exp(1j * np.pi / 3)], dtype=complex) / np.sqrt(2)
    psi2 = np.array([1, 0, 0, np.exp(-1j * np.pi / 4)], dtype=complex) / np.sqrt(2)
    result = fidelity(psi1, psi2)
    expected = np.abs(np.vdot(psi1, psi2)) ** 2
    np.testing.assert_allclose(result, expected, rtol=1e-10)
    assert 0.0 <= result <= 1.0

def test_qsc_noobs_r2_fidelity_3qubit_states_s5_28():
    """fidelity of 3-qubit complex states."""
    rng = np.random.default_rng(42)
    psi1 = rng.normal(size=8) + 1j * rng.normal(size=8)
    psi1 /= np.linalg.norm(psi1)
    psi2 = rng.normal(size=8) + 1j * rng.normal(size=8)
    psi2 /= np.linalg.norm(psi2)
    result = fidelity(psi1, psi2)
    expected = np.abs(np.vdot(psi1, psi2)) ** 2
    np.testing.assert_allclose(result, expected, rtol=1e-10)

def test_qsc_noobs_r2_fidelity_int_state_negative_no_validation_s5_29():
    """Negative integer state with validate=False does not raise."""
    result = fidelity(-5, -5, validate=False)
    assert result == 1.0
    result2 = fidelity(-5, 3, validate=False)
    assert result2 == 0.0

def test_qsc_noobs_r2_fidelity_int_state_out_of_range_no_validation_s5_30():
    """Integer state out of qid_shape range with validate=False does not raise."""
    result = fidelity(0, 10, qid_shape=(2, 2), validate=False)
    assert result == 0.0

def test_qsc_noobs_r2_numpy_arrays_3d_reshape_s5_31():
    """state1.ndim > 2 triggers reshape to 1D."""
    psi = np.array([1, 0, 0, 0], dtype=complex)
    psi_3d = psi.reshape(2, 2, 1)
    psi2 = np.array([0, 1, 0, 0], dtype=complex)
    s1, s2 = _numpy_arrays_to_state_vectors_or_density_matrices(psi_3d, psi2, qid_shape=None, validate=False, atol=1e-07)
    assert s1.ndim == 1
    assert s1.shape == (4,)

def test_qsc_noobs_r2_numpy_arrays_non_square_2d_reshape_s5_32():
    """state1 is 2D but non-square triggers reshape to 1D."""
    psi = np.array([1, 0, 0, 0], dtype=complex)
    psi_2d_nonsquare = psi.reshape(4, 1)
    psi2 = np.array([0, 1, 0, 0], dtype=complex)
    s1, s2 = _numpy_arrays_to_state_vectors_or_density_matrices(psi_2d_nonsquare, psi2, qid_shape=None, validate=False, atol=1e-07)
    assert s1.ndim == 1
    assert s1.shape == (4,)

def test_qsc_noobs_r2_fidelity_numpy_real_dtype_not_complex_s5_33():
    """Real numpy arrays don't trigger the complex ndarray path (line 129 condition)."""
    psi1 = np.array([1.0, 0.0])
    psi2 = np.array([0.0, 1.0])
    result = fidelity(psi1, psi2)
    np.testing.assert_allclose(result, 0.0, atol=1e-10)

def test_qsc_noobs_r2_fidelity_numpy_one_complex_one_real_s5_34():
    """One complex and one real array: doesn't trigger the both-complex path."""
    psi1 = np.array([1, 0], dtype=complex)
    psi2 = np.array([0.0, 1.0])
    result = fidelity(psi1, psi2)
    np.testing.assert_allclose(result, 0.0, atol=1e-10)

def test_qsc_noobs_r2_fidelity_density_matrix_3d_s5_35():
    """fidelity of 3-qubit density matrices."""
    rng = np.random.default_rng(42)
    A = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    rho1 = A @ A.conj().T
    rho1 = rho1 / np.trace(rho1)
    B = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    rho2 = B @ B.conj().T
    rho2 = rho2 / np.trace(rho2)
    result = fidelity(rho1, rho2, qid_shape=(2, 2, 2), validate=True)
    from scipy.linalg import sqrtm, svdvals
    sqrt_rho1 = sqrtm(rho1)
    sqrt_rho2 = sqrtm(rho2)
    expected = np.sum(svdvals(sqrt_rho1 @ sqrt_rho2)) ** 2
    np.testing.assert_allclose(result, expected, rtol=1e-05, atol=1e-06)

def test_qsc_noobs_r2_fidelity_pure_vs_mixed_3qubit_s5_36():
    """fidelity of a pure state vector vs a mixed density matrix (3 qubits)."""
    rng = np.random.default_rng(42)
    psi = rng.normal(size=8) + 1j * rng.normal(size=8)
    psi /= np.linalg.norm(psi)
    B = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    rho = B @ B.conj().T
    rho = rho / np.trace(rho)
    result = fidelity(psi, rho, qid_shape=(2, 2, 2), validate=True)
    expected = np.real(np.conjugate(psi) @ rho @ psi)
    np.testing.assert_allclose(result, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_fidelity_mixed_vs_pure_3qubit_s5_37():
    """fidelity of a mixed density matrix vs a pure state vector (reversed order)."""
    rng = np.random.default_rng(42)
    psi = rng.normal(size=8) + 1j * rng.normal(size=8)
    psi /= np.linalg.norm(psi)
    B = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    rho = B @ B.conj().T
    rho = rho / np.trace(rho)
    result = fidelity(rho, psi, qid_shape=(2, 2, 2), validate=True)
    expected = np.real(np.conjugate(psi) @ rho @ psi)
    np.testing.assert_allclose(result, expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_fidelity_bounds_s5_38():
    """fidelity is always in [0, 1]."""
    rng = np.random.default_rng(42)
    for _ in range(5):
        psi1 = rng.normal(size=4) + 1j * rng.normal(size=4)
        psi1 /= np.linalg.norm(psi1)
        psi2 = rng.normal(size=4) + 1j * rng.normal(size=4)
        psi2 /= np.linalg.norm(psi2)
        f = fidelity(psi1, psi2)
        assert 0.0 <= f <= 1.0 + 1e-10

def test_qsc_noobs_r2_fidelity_known_value_2qubit_s5_39():
    """Exact known fidelity value for 2-qubit states."""
    psi1 = np.array([1, 0, 0, 0], dtype=complex)
    psi2 = np.array([1, 1, 1, 1], dtype=complex) / 2.0
    result = fidelity(psi1, psi2)
    np.testing.assert_allclose(result, 0.25, rtol=1e-10)

def test_qsc_noobs_r2_numpy_arrays_2d_2d_same_shape_qid_shape_mismatch_s5_40():
    """Lines 179: state1.shape != qid_shape -> falls through (no reshape)."""
    rng = np.random.default_rng(42)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho1 = A @ A.conj().T
    rho1 = rho1 / np.trace(rho1)
    B = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho2 = B @ B.conj().T
    rho2 = rho2 / np.trace(rho2)
    with pytest.raises(ValueError, match='Invalid state dimension for given qid shape'):
        _numpy_arrays_to_state_vectors_or_density_matrices(rho1, rho2, qid_shape=(4,), validate=True, atol=1e-07)

def test_qsc_noobs_r2_fidelity_int_state_qid_shape_none_s5_41():
    """Integer states with qid_shape=None (no dimension check)."""
    assert fidelity(0, 0, qid_shape=None) == 1.0
    assert fidelity(5, 5, qid_shape=None) == 1.0
    assert fidelity(0, 1, qid_shape=None) == 0.0

def test_qsc_noobs_r2_fidelity_int_state_qid_shape_validation_s5_42():
    """Integer states with qid_shape validation."""
    assert fidelity(0, 3, qid_shape=(2, 2)) == 0.0
    assert fidelity(3, 3, qid_shape=(2, 2)) == 1.0
    with pytest.raises(ValueError, match='Invalid state for given qid shape'):
        fidelity(0, 4, qid_shape=(2, 2))
    with pytest.raises(ValueError, match='Invalid state for given qid shape'):
        fidelity(4, 0, qid_shape=(2, 2))

def test_qsc_noobs_r2_fidelity_int_state_negative_validation_s5_43():
    """Negative integer state with validation raises ValueError."""
    with pytest.raises(ValueError, match='must be non-negative'):
        fidelity(-1, 0)
    with pytest.raises(ValueError, match='must be non-negative'):
        fidelity(0, -2)
