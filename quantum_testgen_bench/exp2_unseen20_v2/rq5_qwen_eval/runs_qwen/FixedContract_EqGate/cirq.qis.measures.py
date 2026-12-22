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

def test_fceg_r1_sqrt_psd_complex_s4_1():
    """[I2]+[O1]: _sqrt_positive_semidefinite_matrix on a complex PSD matrix.
    Verify S @ S† == rho (since rho is Hermitian PSD, sqrt(rho) is Hermitian)."""
    rng = np.random.default_rng(42)
    d = 3
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    S = _sqrt_positive_semidefinite_matrix(rho)
    np.testing.assert_allclose(S, S.conj().T, atol=1e-10)
    np.testing.assert_allclose(S @ S, rho, atol=1e-10)
    eig_rho = np.linalg.eigvalsh(rho)
    eig_S = np.linalg.eigvalsh(S)
    np.testing.assert_allclose(eig_S, np.sqrt(np.abs(eig_rho)), atol=1e-10)

def test_fceg_r1_validate_int_state_contracts_s4_2():
    """[O4]: _validate_int_state boundary/exception contracts."""
    _validate_int_state(0, (2, 2))
    _validate_int_state(3, (2, 2))
    _validate_int_state(0, None)
    with pytest.raises(ValueError, match='must be non-negative'):
        _validate_int_state(-1, (2, 2))
    with pytest.raises(ValueError, match='maximum computational basis state'):
        _validate_int_state(4, (2, 2))
    _validate_int_state(100, None)

def test_fceg_r1_fidelity_int_states_s4_3():
    """[O1]: fidelity of integer states — exact match=1, mismatch=0."""
    assert fidelity(0, 0) == 1.0
    assert fidelity(1, 1) == 1.0
    assert fidelity(0, 1) == 0.0
    assert fidelity(2, 3) == 0.0
    assert fidelity(0, 0, qid_shape=(2, 2)) == 1.0
    with pytest.raises(ValueError, match='must be non-negative'):
        fidelity(-1, 0)

def test_fceg_r1_fidelity_complex_statevectors_s4_4():
    """[I1]+[O1]: fidelity of complex statevectors with nontrivial phases.
    Fidelity = |<psi1|psi2>|^2."""
    psi1 = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi1 /= np.linalg.norm(psi1)
    psi2 = np.array([0.8 * np.exp(-1j * np.pi / 4), 0.6], dtype=complex)
    psi2 /= np.linalg.norm(psi2)
    result = fidelity(psi1, psi2)
    overlap = np.vdot(psi1, psi2)
    expected = np.abs(overlap) ** 2
    np.testing.assert_allclose(result, expected, rtol=1e-10)
    np.testing.assert_allclose(fidelity(psi1, psi1), 1.0, rtol=1e-10)

def test_fceg_r1_fidelity_density_matrices_s4_5():
    """[I2]+[O1]: fidelity of complex density matrices.
    F(rho1, rho2) = (Tr|sqrt(rho1) sqrt(rho2)|)^2."""
    from scipy.linalg import sqrtm, svdvals
    rng = np.random.default_rng(42)
    d = 2
    A1 = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho1 = A1 @ A1.conj().T
    rho1 /= np.trace(rho1)
    A2 = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho2 = A2 @ A2.conj().T
    rho2 /= np.trace(rho2)
    result = fidelity(rho1, rho2, qid_shape=(d,))
    s1 = sqrtm(rho1)
    s2 = sqrtm(rho2)
    expected = np.sum(svdvals(s1 @ s2)) ** 2
    np.testing.assert_allclose(result, expected, rtol=1e-06, atol=1e-07)
    psi = np.array([1 / np.sqrt(2), 1j / np.sqrt(2)], dtype=complex)
    rho_pure = np.outer(psi, psi.conj())
    np.testing.assert_allclose(fidelity(rho_pure, rho_pure, qid_shape=(2,)), 1.0, rtol=1e-06)

def test_fceg_r1_von_neumann_entropy_pure_vs_mixed_s4_6():
    """[I1]+[I2]+[O1]: von Neumann entropy — 0 for pure states, >0 for mixed."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi /= np.linalg.norm(psi)
    assert von_neumann_entropy(psi) == 0.0
    rho_pure = np.outer(psi, psi.conj())
    np.testing.assert_allclose(von_neumann_entropy(rho_pure), 0.0, atol=1e-10)
    rho_max = np.eye(4) / 4
    np.testing.assert_allclose(von_neumann_entropy(rho_max), 2.0, rtol=1e-10)
    rng = np.random.default_rng(42)
    d = 3
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho /= np.trace(rho)
    result = von_neumann_entropy(rho)
    eigvals = np.linalg.eigvalsh(rho)
    expected = -np.sum(eigvals * np.log2(np.abs(eigvals) + 1e-30))
    np.testing.assert_allclose(result, expected, rtol=1e-06, atol=1e-07)

def test_fceg_r1_numpy_arrays_to_sv_or_dm_mismatched_dims_s4_7():
    """[O4]: _numpy_arrays_to_state_vectors_or_density_matrices raises on mismatched dims."""
    psi1 = np.array([1, 0], dtype=complex)
    psi2 = np.array([1, 0, 0], dtype=complex)
    with pytest.raises(ValueError, match='Mismatched dimensions'):
        _numpy_arrays_to_state_vectors_or_density_matrices(psi1, psi2, qid_shape=None, validate=True, atol=1e-07)

def test_fceg_r1_fidelity_mixed_statevector_densitymatrix_s4_8():
    """[I1]+[I2]+[O1]: fidelity between a statevector and a density matrix.
    F(psi, rho) = <psi|rho|psi>."""
    rng = np.random.default_rng(42)
    d = 2
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi /= np.linalg.norm(psi)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho /= np.trace(rho)
    result = fidelity(psi, rho, qid_shape=(d,))
    expected = np.real(np.conjugate(psi) @ rho @ psi)
    np.testing.assert_allclose(result, expected, rtol=1e-06, atol=1e-07)

# === Segment 5 ===
import numpy as np
import pytest
import cirq
from cirq.qis.measures import fidelity, von_neumann_entropy, entanglement_fidelity, _sqrt_positive_semidefinite_matrix, _validate_int_state, _validate_product_state, _fidelity_state_vectors_or_density_matrices, _numpy_arrays_to_state_vectors_or_density_matrices

def test_fceg_r2_sqrt_psd_involution_and_complex_psd_s5_1():
    """[O3] Verify S @ S† == M for complex PSD matrices, and S² == M for real PSD."""
    rng = np.random.default_rng(42)
    A = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    M = A @ A.conj().T
    M = M / np.trace(M)
    S = _sqrt_positive_semidefinite_matrix(M)
    np.testing.assert_allclose(S @ S.conj().T, M, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(S, S.conj().T, rtol=1e-10, atol=1e-12)
    B = rng.normal(size=(2, 2))
    M2 = B @ B.T
    M2 = M2 / np.trace(M2)
    S2 = _sqrt_positive_semidefinite_matrix(M2)
    np.testing.assert_allclose(S2 @ S2, M2, rtol=1e-10, atol=1e-12)

def test_fceg_r2_validate_int_state_boundary_s5_2():
    """Boundary: state == dim-1 passes, state == dim raises ValueError."""
    _validate_int_state(3, (4,))
    with pytest.raises(ValueError, match='maximum computational basis state'):
        _validate_int_state(4, (4,))
    _validate_int_state(0, None)
    with pytest.raises(ValueError, match='must be non-negative'):
        _validate_int_state(-1, None)

def test_fceg_r2_fidelity_complex_statevector_vs_formula_s5_3():
    """[O1] Fidelity of complex statevectors matches |<psi1|psi2>|^2 exactly."""
    psi1 = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi2 = np.array([np.exp(1j * 0.2), np.sqrt(1 - 0.04) * np.exp(-1j * 0.5)], dtype=complex)
    psi1 = psi1 / np.linalg.norm(psi1)
    psi2 = psi2 / np.linalg.norm(psi2)
    result = fidelity(psi1, psi2)
    expected = float(np.abs(np.vdot(psi1, psi2)) ** 2)
    np.testing.assert_allclose(result, expected, rtol=1e-10, atol=1e-12)
    assert 0.0 <= result <= 1.0

def test_fceg_r2_fidelity_statevector_vs_density_matrix_s5_4():
    """[O4] Cross-path: F(|psi>, rho) == <psi|rho|psi> for pure rho=|psi><psi|."""
    psi = np.array([0.5 + 0.3j, 0.4 - 0.2j, 0.6 * np.exp(1j * 0.7)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    rho = np.outer(psi, psi.conj())
    f_sv_dm = fidelity(psi, rho)
    expected = float(np.real(psi.conj() @ rho @ psi))
    np.testing.assert_allclose(f_sv_dm, expected, rtol=1e-08, atol=1e-10)
    f_internal = _fidelity_state_vectors_or_density_matrices(psi, rho)
    np.testing.assert_allclose(f_internal, expected, rtol=1e-08, atol=1e-10)

def test_fceg_r2_von_neumann_entropy_pure_vs_mixed_s5_5():
    """Pure statevector => entropy 0; maximally mixed => log2(d)."""
    psi = np.array([1 / np.sqrt(2), 1j / np.sqrt(2)], dtype=complex)
    assert von_neumann_entropy(psi) == 0.0
    rho_max = np.eye(4, dtype=complex) / 4
    ent = von_neumann_entropy(rho_max)
    np.testing.assert_allclose(ent, 2.0, rtol=1e-10, atol=1e-12)
    rho_pure = np.outer(psi, psi.conj())
    ent_pure = von_neumann_entropy(rho_pure)
    np.testing.assert_allclose(ent_pure, 0.0, rtol=1e-10, atol=1e-12)

def test_fceg_r2_numpy_arrays_mixed_dim_and_reshape_s5_6():
    """[O4] _numpy_arrays_to_state_vectors_or_density_matrices handles mixed 1D/2D inputs."""
    psi = np.array([1 / np.sqrt(2), 1j / np.sqrt(2)], dtype=complex)
    rho = np.outer(psi, psi.conj())
    s1, s2 = _numpy_arrays_to_state_vectors_or_density_matrices(psi, rho, qid_shape=(2,), validate=True, atol=1e-07)
    assert s1.ndim == 1
    assert s2.ndim == 2
    np.testing.assert_allclose(s2, rho, rtol=1e-10, atol=1e-12)
    psi3 = np.array([1, 0, 0], dtype=complex)
    with pytest.raises(ValueError, match='Mismatched dimensions'):
        _numpy_arrays_to_state_vectors_or_density_matrices(psi, psi3, qid_shape=None, validate=True, atol=1e-07)
