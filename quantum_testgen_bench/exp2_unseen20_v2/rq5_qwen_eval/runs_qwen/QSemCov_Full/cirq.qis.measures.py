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

def test_qsc_r1_aic_l240_complex_statevec_vs_complex_dm_s4_1():
    """
    L240: np.real(np.conjugate(state1) @ state2 @ state1)
    state1 = complex state vector, state2 = complex density matrix.
    np.conjugate must produce a genuinely different vector (non-real input).
    """
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi /= np.linalg.norm(psi)
    rng = np.random.default_rng(42)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    assert not np.allclose(np.conjugate(psi), psi), 'conjugate collapsed to identity'
    expected = np.real(np.conjugate(psi) @ rho @ psi)
    result = _fidelity_state_vectors_or_density_matrices(psi, rho)
    np.testing.assert_allclose(result, expected, rtol=1e-10, atol=1e-12)
    assert 0.0 <= result <= 1.0 + 1e-10
    psi_real = np.array([0.6, 0.8], dtype=complex)
    psi_real /= np.linalg.norm(psi_real)
    result_real = _fidelity_state_vectors_or_density_matrices(psi_real, rho)
    assert not np.isclose(result, result_real, atol=1e-06), 'Complex phase had no effect — conjugate may have collapsed'

def test_qsc_r1_aic_l240_complex_statevec_vs_dm_3d_s4_2():
    """
    L240 with d=3 complex state vector and complex density matrix.
    Ensures conjugate is exercised in higher dimension.
    """
    psi = np.array([0.3 + 0.1j, 0.5 * np.exp(1j * 0.7), 0.4 * np.exp(-1j * 1.2)], dtype=complex)
    psi /= np.linalg.norm(psi)
    rng = np.random.default_rng(123)
    A = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    assert not np.allclose(np.conjugate(psi), psi), 'conjugate collapsed to identity'
    expected = np.real(np.conjugate(psi) @ rho @ psi)
    result = _fidelity_state_vectors_or_density_matrices(psi, rho)
    np.testing.assert_allclose(result, expected, rtol=1e-10, atol=1e-12)
    assert 0.0 <= result <= 1.0 + 1e-10

def test_qsc_r1_aic_l243_complex_dm_vs_complex_statevec_s4_3():
    """
    L243: np.real(np.conjugate(state2) @ state1 @ state2)
    state1 = complex density matrix, state2 = complex state vector.
    np.conjugate must produce a genuinely different vector.
    """
    rng = np.random.default_rng(42)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    psi = np.array([0.7 * np.exp(1j * 0.4), 0.3 * np.exp(-1j * 1.1)], dtype=complex)
    psi /= np.linalg.norm(psi)
    assert not np.allclose(np.conjugate(psi), psi), 'conjugate collapsed to identity'
    expected = np.real(np.conjugate(psi) @ rho @ psi)
    result = _fidelity_state_vectors_or_density_matrices(rho, psi)
    np.testing.assert_allclose(result, expected, rtol=1e-10, atol=1e-12)
    assert 0.0 <= result <= 1.0 + 1e-10
    psi_real = np.array([0.7, 0.3], dtype=complex)
    psi_real /= np.linalg.norm(psi_real)
    result_real = _fidelity_state_vectors_or_density_matrices(rho, psi_real)
    assert not np.isclose(result, result_real, atol=1e-06), 'Complex phase had no effect — conjugate may have collapsed'

def test_qsc_r1_aic_l243_complex_dm_vs_statevec_3d_s4_4():
    """
    L243 with d=3 complex density matrix and complex state vector.
    """
    rng = np.random.default_rng(99)
    A = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    psi = np.array([0.2 + 0.3j, 0.5 * np.exp(1j * 2.0), 0.4 * np.exp(-1j * 0.5)], dtype=complex)
    psi /= np.linalg.norm(psi)
    assert not np.allclose(np.conjugate(psi), psi), 'conjugate collapsed to identity'
    expected = np.real(np.conjugate(psi) @ rho @ psi)
    result = _fidelity_state_vectors_or_density_matrices(rho, psi)
    np.testing.assert_allclose(result, expected, rtol=1e-10, atol=1e-12)
    assert 0.0 <= result <= 1.0 + 1e-10

def test_qsc_r1_fidelity_vec_dm_symmetry_complex_s4_5():
    """
    fidelity(psi, rho) via L240 should equal fidelity(rho, psi) via L243
    for complex inputs — both compute <psi|rho|psi>.
    """
    rng = np.random.default_rng(42)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi /= np.linalg.norm(psi)
    f1 = _fidelity_state_vectors_or_density_matrices(psi, rho)
    f2 = _fidelity_state_vectors_or_density_matrices(rho, psi)
    np.testing.assert_allclose(f1, f2, rtol=1e-10, atol=1e-12)

def test_qsc_r1_fidelity_complex_statevectors_s4_6():
    """
    fidelity of two complex state vectors via the ndarray path.
    Oracle: |<psi1|psi2>|^2.
    """
    psi1 = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi1 /= np.linalg.norm(psi1)
    psi2 = np.array([0.3 * np.exp(1j * 0.5), 0.7 * np.exp(-1j * 0.9)], dtype=complex)
    psi2 /= np.linalg.norm(psi2)
    expected = np.abs(np.vdot(psi1, psi2)) ** 2
    result = fidelity(psi1, psi2)
    np.testing.assert_allclose(result, expected, rtol=1e-06, atol=1e-07)
    assert 0.0 <= result <= 1.0 + 1e-10

def test_qsc_r1_fidelity_int_states_s4_7():
    """fidelity of integer states: 1 if equal, 0 otherwise."""
    assert fidelity(0, 0) == 1.0
    assert fidelity(0, 1) == 0.0
    assert fidelity(3, 3) == 1.0
    assert fidelity(2, 5) == 0.0

def test_qsc_r1_fidelity_int_state_validation_s4_8():
    """Negative integer state raises ValueError."""
    with pytest.raises(ValueError, match='must be non-negative'):
        fidelity(-1, 0)
    with pytest.raises(ValueError, match='must be non-negative'):
        fidelity(0, -2)

def test_qsc_r1_fidelity_int_state_qid_shape_s4_9():
    """Integer state exceeding qid_shape dimension raises ValueError."""
    with pytest.raises(ValueError, match='maximum computational basis state'):
        fidelity(4, 0, qid_shape=(2, 2))

def test_qsc_r1_fidelity_statevec_vs_dm_complex_s4_10():
    """
    fidelity(complex_statevec, complex_dm) via the public API.
    """
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi /= np.linalg.norm(psi)
    rng = np.random.default_rng(42)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    result = fidelity(psi, rho)
    expected = np.real(np.conjugate(psi) @ rho @ psi)
    np.testing.assert_allclose(result, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_fidelity_dm_vs_statevec_complex_s4_11():
    """
    fidelity(complex_dm, complex_statevec) via the public API.
    """
    rng = np.random.default_rng(42)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    psi = np.array([0.7 * np.exp(1j * 0.4), 0.3 * np.exp(-1j * 1.1)], dtype=complex)
    psi /= np.linalg.norm(psi)
    result = fidelity(rho, psi)
    expected = np.real(np.conjugate(psi) @ rho @ psi)
    np.testing.assert_allclose(result, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_fidelity_self_consistency_s4_12():
    """fidelity(psi, psi) == 1 for complex state vectors."""
    psi = np.array([0.5, 0.5 * np.exp(1j * 0.7), 0.7071 * np.exp(-1j * 1.3)], dtype=complex)
    psi /= np.linalg.norm(psi)
    result = fidelity(psi, psi)
    np.testing.assert_allclose(result, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_fidelity_orthogonal_complex_s4_13():
    """fidelity of orthogonal complex state vectors == 0."""
    psi1 = np.array([1, 0], dtype=complex)
    psi2 = np.array([0, 1], dtype=complex)
    result = fidelity(psi1, psi2)
    np.testing.assert_allclose(result, 0.0, atol=1e-10)

def test_qsc_r1_numpy_arrays_validation_mismatched_dims_s4_14():
    """Mismatched dimensions in numpy arrays raises ValueError."""
    s1 = np.array([1, 0], dtype=complex)
    s2 = np.array([1, 0, 0], dtype=complex)
    with pytest.raises(ValueError, match='Mismatched dimensions'):
        _numpy_arrays_to_state_vectors_or_density_matrices(s1, s2, None, True, 1e-07)

def test_qsc_r1_numpy_arrays_validation_qid_shape_mismatch_s4_15():
    """Dimension mismatch with qid_shape raises ValueError."""
    s1 = np.array([1, 0], dtype=complex)
    s2 = np.array([0, 1], dtype=complex)
    with pytest.raises(ValueError, match='Invalid state dimension'):
        _numpy_arrays_to_state_vectors_or_density_matrices(s1, s2, (2, 2), True, 1e-07)

def test_qsc_r1_numpy_arrays_reshape_2d_to_1d_s4_16():
    """2D arrays that are actually flattened state vectors get reshaped."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi /= np.linalg.norm(psi)
    psi_2d = psi.reshape(2, 1)
    s1, s2 = _numpy_arrays_to_state_vectors_or_density_matrices(psi_2d, psi, qid_shape=(2,), validate=True, atol=1e-07)
    assert s1.ndim == 1
    assert s2.ndim == 1
    np.testing.assert_allclose(s1, psi, atol=1e-10)

def test_qsc_r1_validate_int_state_negative_s4_17():
    """_validate_int_state raises for negative state."""
    with pytest.raises(ValueError, match='must be non-negative'):
        _validate_int_state(-1, (2, 2))

def test_qsc_r1_validate_int_state_exceeds_dim_s4_18():
    """_validate_int_state raises for state >= dim."""
    with pytest.raises(ValueError, match='maximum computational basis state'):
        _validate_int_state(4, (2, 2))

def test_qsc_r1_validate_int_state_valid_s4_19():
    """_validate_int_state passes for valid states."""
    assert _validate_int_state(0, (2, 2)) is None
    assert _validate_int_state(3, (2, 2)) is None
    assert _validate_int_state(0, None) is None

def test_qsc_r1_sqrt_positive_semidefinite_complex_s4_20():
    """
    _sqrt_positive_semidefinite_matrix on a complex PSD matrix.
    Oracle: S @ S = mat (within tolerance).
    """
    rng = np.random.default_rng(42)
    A = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    mat = A @ A.conj().T
    mat = mat / np.linalg.norm(mat)
    sqrt_mat = _sqrt_positive_semidefinite_matrix(mat)
    reconstructed = sqrt_mat @ sqrt_mat
    np.testing.assert_allclose(reconstructed, mat, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sqrt_mat, sqrt_mat.conj().T, rtol=1e-06, atol=1e-07)
    eigvals = np.linalg.eigvalsh(sqrt_mat)
    assert np.all(eigvals >= -1e-10)

def test_qsc_r1_sqrt_positive_semidefinite_identity_s4_21():
    """sqrt(I) = I."""
    I = np.eye(3, dtype=complex)
    sqrt_I = _sqrt_positive_semidefinite_matrix(I)
    np.testing.assert_allclose(sqrt_I, I, rtol=1e-10, atol=1e-12)

def test_qsc_r1_von_neumann_entropy_pure_state_s4_22():
    """von Neumann entropy of a pure state (state vector) is 0."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    result = von_neumann_entropy(psi)
    np.testing.assert_allclose(result, 0.0, atol=1e-10)

def test_qsc_r1_von_neumann_entropy_complex_dm_s4_23():
    """
    von Neumann entropy of a complex density matrix.
    Oracle: -sum(lambda_i * log2(lambda_i)) for eigenvalues of rho.
    """
    rng = np.random.default_rng(42)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    eigenvalues = np.linalg.eigvalsh(rho)
    eigenvalues = np.abs(eigenvalues)
    eigenvalues = eigenvalues[eigenvalues > 1e-15]
    expected = -np.sum(eigenvalues * np.log2(eigenvalues))
    result = von_neumann_entropy(rho)
    np.testing.assert_allclose(result, expected, rtol=1e-05, atol=1e-06)
    assert result >= 0.0

def test_qsc_r1_von_neumann_entropy_maximally_mixed_s4_24():
    """von Neumann entropy of maximally mixed state = log2(d)."""
    rho = np.eye(4, dtype=complex) / 4.0
    result = von_neumann_entropy(rho)
    np.testing.assert_allclose(result, 2.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_von_neumann_entropy_pure_dm_s4_25():
    """von Neumann entropy of a pure state given as density matrix is 0."""
    psi = np.array([1, 0, 0], dtype=complex)
    rho = np.outer(psi, psi.conj())
    result = von_neumann_entropy(rho)
    np.testing.assert_allclose(result, 0.0, atol=1e-10)

def test_qsc_r1_entanglement_fidelity_identity_s4_26():
    """Entanglement fidelity of identity channel on 1 qubit = 1."""
    result = entanglement_fidelity(cirq.I)
    np.testing.assert_allclose(result, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_entanglement_fidelity_x_gate_s4_27():
    """
    Entanglement fidelity of X gate on 1 qubit.
    Kraus operator: K = [[0,1],[1,0]], trace = 0, |trace|^2 = 0.
    f = 0 / 4^1 = 0.
    """
    result = entanglement_fidelity(cirq.X)
    np.testing.assert_allclose(result, 0.0, atol=1e-10)

def test_qsc_r1_entanglement_fidelity_z_gate_s4_28():
    """
    Entanglement fidelity of Z gate on 1 qubit.
    Kraus operator: K = [[1,0],[0,-1]], trace = 0, |trace|^2 = 0.
    f = 0 / 4^1 = 0.
    """
    result = entanglement_fidelity(cirq.Z)
    np.testing.assert_allclose(result, 0.0, atol=1e-10)

def test_qsc_r1_entanglement_fidelity_h_gate_s4_29():
    """
    Entanglement fidelity of H gate on 1 qubit.
    Kraus operator: K = H = [[1,1],[1,-1]]/sqrt(2), trace = 0.
    f = 0 / 4 = 0.
    """
    result = entanglement_fidelity(cirq.H)
    np.testing.assert_allclose(result, 0.0, atol=1e-10)

def test_qsc_r1_entanglement_fidelity_complex_channel_s4_30():
    """
    Entanglement fidelity of a complex non-Clifford channel.
    Use a custom Kraus channel with a single Kraus operator that has nonzero trace.
    """
    t_gate = cirq.T
    result = entanglement_fidelity(t_gate)
    expected = (2 + np.sqrt(2)) / 4.0
    np.testing.assert_allclose(result, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_entanglement_fidelity_cnot_s4_31():
    """
    Entanglement fidelity of CNOT on 2 qubits.
    CNOT Kraus: single unitary, trace = 2 (|00> and |11> contribute 1 each).
    f = |2|^2 / 4^2 = 4/16 = 0.25.
    """
    result = entanglement_fidelity(cirq.CNOT)
    np.testing.assert_allclose(result, 0.25, rtol=1e-06, atol=1e-07)

def test_qsc_r1_fidelity_statevec_vs_dm_3d_complex_s4_32():
    """
    fidelity(complex_statevec_3d, complex_dm_3d) exercises L240 in d=3.
    """
    psi = np.array([0.3 + 0.1j, 0.5 * np.exp(1j * 0.7), 0.4 * np.exp(-1j * 1.2)], dtype=complex)
    psi /= np.linalg.norm(psi)
    rng = np.random.default_rng(77)
    A = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    result = fidelity(psi, rho)
    expected = np.real(np.conjugate(psi) @ rho @ psi)
    np.testing.assert_allclose(result, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_fidelity_dm_vs_statevec_3d_complex_s4_33():
    """
    fidelity(complex_dm_3d, complex_statevec_3d) exercises L243 in d=3.
    """
    rng = np.random.default_rng(77)
    A = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    psi = np.array([0.2 + 0.3j, 0.5 * np.exp(1j * 2.0), 0.4 * np.exp(-1j * 0.5)], dtype=complex)
    psi /= np.linalg.norm(psi)
    result = fidelity(rho, psi)
    expected = np.real(np.conjugate(psi) @ rho @ psi)
    np.testing.assert_allclose(result, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_fidelity_conjugate_nontriviality_check_s4_34():
    """
    Verify that for complex state vectors, fidelity(psi, rho) != fidelity(psi*, rho)
    when rho has complex off-diagonal elements. This proves conjugate is non-trivial.
    """
    rng = np.random.default_rng(42)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi /= np.linalg.norm(psi)
    f_psi = _fidelity_state_vectors_or_density_matrices(psi, rho)
    f_psi_star = _fidelity_state_vectors_or_density_matrices(psi.conj(), rho)
    assert not np.isclose(f_psi, f_psi_star, atol=1e-06), 'fidelity(psi, rho) == fidelity(psi*, rho) — conjugate may be trivial'

def test_qsc_r1_fidelity_conjugate_nontriviality_check_l243_s4_35():
    """
    Verify that for complex state vectors, fidelity(rho, psi) != fidelity(rho, psi*)
    when rho has complex off-diagonal elements. This proves conjugate is non-trivial on L243.
    """
    rng = np.random.default_rng(42)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    psi = np.array([0.7 * np.exp(1j * 0.4), 0.3 * np.exp(-1j * 1.1)], dtype=complex)
    psi /= np.linalg.norm(psi)
    f_psi = _fidelity_state_vectors_or_density_matrices(rho, psi)
    f_psi_star = _fidelity_state_vectors_or_density_matrices(rho, psi.conj())
    assert not np.isclose(f_psi, f_psi_star, atol=1e-06), 'fidelity(rho, psi) == fidelity(rho, psi*) — conjugate may be trivial'

def test_qsc_r1_fidelity_real_statevec_vs_real_dm_s4_36():
    """
    Baseline: real state vector vs real density matrix should still work.
    """
    psi = np.array([0.6, 0.8], dtype=complex)
    psi /= np.linalg.norm(psi)
    rho = np.outer(psi, psi.conj())
    result = fidelity(psi, rho)
    expected = np.real(np.conjugate(psi) @ rho @ psi)
    np.testing.assert_allclose(result, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(result, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_von_neumann_entropy_complex_statevec_s4_37():
    """
    von Neumann entropy of a complex state vector (pure state) is 0.
    """
    psi = np.array([0.3 + 0.4j, 0.5 * np.exp(1j * 1.2), 0.6 * np.exp(-1j * 0.3)], dtype=complex)
    psi /= np.linalg.norm(psi)
    result = von_neumann_entropy(psi)
    np.testing.assert_allclose(result, 0.0, atol=1e-10)

def test_qsc_r1_entanglement_fidelity_s_gate_s4_38():
    """
    Entanglement fidelity of S gate on 1 qubit.
    S = diag(1, i), trace = 1 + i, |trace|^2 = 2.
    f = 2 / 4 = 0.5.
    """
    result = entanglement_fidelity(cirq.S)
    np.testing.assert_allclose(result, 0.5, rtol=1e-06, atol=1e-07)

def test_qsc_r1_numpy_arrays_2d_density_matrix_path_s4_39():
    """
    _numpy_arrays_to_state_vectors_or_density_matrices with 2D density matrices
    and explicit qid_shape.
    """
    rng = np.random.default_rng(42)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    B = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho2 = B @ B.conj().T / np.trace(B @ B.conj().T)
    s1, s2 = _numpy_arrays_to_state_vectors_or_density_matrices(rho, rho2, qid_shape=(2,), validate=True, atol=1e-07)
    assert s1.ndim == 2
    assert s2.ndim == 2
    np.testing.assert_allclose(s1, rho, atol=1e-10)
    np.testing.assert_allclose(s2, rho2, atol=1e-10)

def test_qsc_r1_von_neumann_entropy_qubit_state_s4_40():
    """
    von Neumann entropy of a qubit density matrix with known eigenvalues.
    rho = diag(0.9, 0.1) => S = -0.9*log2(0.9) - 0.1*log2(0.1)
    """
    rho = np.array([[0.9, 0], [0, 0.1]], dtype=complex)
    expected = -0.9 * np.log2(0.9) - 0.1 * np.log2(0.1)
    result = von_neumann_entropy(rho)
    np.testing.assert_allclose(result, expected, rtol=1e-05, atol=1e-06)

def test_qsc_r1_entanglement_fidelity_two_qubit_channel_s4_41():
    """
    Entanglement fidelity of CZ gate on 2 qubits.
    CZ = diag(1, 1, 1, -1), trace = 2, |trace|^2 = 4.
    f = 4 / 4^2 = 4/16 = 0.25.
    """
    result = entanglement_fidelity(cirq.CZ)
    np.testing.assert_allclose(result, 0.25, rtol=1e-06, atol=1e-07)

# === Segment 5 ===
import numpy as np
import pytest
import cirq
from cirq.qis.measures import fidelity, von_neumann_entropy, entanglement_fidelity, _sqrt_positive_semidefinite_matrix, _validate_int_state, _validate_product_state, _fidelity_state_vectors_or_density_matrices, _numpy_arrays_to_state_vectors_or_density_matrices

def test_qsc_r1_fidelity_complex_density_matrices_s5_1():
    """
    fidelity of two complex density matrices via the ndarray path.
    Oracle: (sum of singular values of sqrtm(rho1) @ sqrtm(rho2)))^2.
    """
    rng = np.random.default_rng(42)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho1 = A @ A.conj().T / np.trace(A @ A.conj().T)
    B = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho2 = B @ B.conj().T / np.trace(B @ B.conj().T)
    from scipy import linalg as sp_linalg
    s1 = sp_linalg.sqrtm(rho1)
    s2 = sp_linalg.sqrtm(rho2)
    expected = np.sum(sp_linalg.svdvals(s1 @ s2)) ** 2
    result = fidelity(rho1, rho2, qid_shape=(2,))
    np.testing.assert_allclose(result, expected, rtol=1e-05, atol=1e-06)
    assert 0.0 <= result <= 1.0 + 1e-10

def test_qsc_r1_fidelity_complex_dm_pair_3d_s5_2():
    """
    fidelity(complex_dm_3d, complex_dm_3d) exercises the sqrtm path.
    """
    rng = np.random.default_rng(55)
    A = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    rho1 = A @ A.conj().T / np.trace(A @ A.conj().T)
    B = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    rho2 = B @ B.conj().T / np.trace(B @ B.conj().T)
    from scipy import linalg as sp_linalg
    s1 = sp_linalg.sqrtm(rho1)
    s2 = sp_linalg.sqrtm(rho2)
    expected = np.sum(sp_linalg.svdvals(s1 @ s2)) ** 2
    result = fidelity(rho1, rho2, qid_shape=(3,))
    np.testing.assert_allclose(result, expected, rtol=1e-05, atol=1e-06)
    assert 0.0 <= result <= 1.0 + 1e-10

# === Segment 6 ===
import numpy as np
import pytest
from scipy import linalg as sp_linalg
import cirq
from cirq.qis.measures import fidelity, von_neumann_entropy, entanglement_fidelity, _sqrt_positive_semidefinite_matrix, _validate_int_state, _validate_product_state, _fidelity_state_vectors_or_density_matrices, _numpy_arrays_to_state_vectors_or_density_matrices

def _random_density_matrix(d, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    return rho / np.trace(rho).real

def test_qsc_r2_fidelity_complex_ndarray_statevectors_s6_1():
    """Complex 1-D numpy arrays exercise the ndarray branch (line 129-138)."""
    psi1 = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi2 = np.array([0.8 * np.exp(-1j * np.pi / 4), 0.6 * np.exp(1j * np.pi / 6)], dtype=complex)
    result = fidelity(psi1, psi2)
    expected = float(np.abs(np.vdot(psi1, psi2)) ** 2)
    np.testing.assert_allclose(result, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r2_fidelity_complex_ndarray_identical_s6_2():
    """Identical complex state vectors must give fidelity 1."""
    psi = np.array([1 / np.sqrt(2), 1j / np.sqrt(2)], dtype=complex)
    result = fidelity(psi, psi)
    np.testing.assert_allclose(result, 1.0, rtol=1e-10, atol=1e-12)

def test_qsc_r2_fidelity_complex_ndarray_orthogonal_s6_3():
    """Orthogonal complex state vectors must give fidelity 0."""
    psi1 = np.array([1, 0], dtype=complex)
    psi2 = np.array([0, 1], dtype=complex)
    result = fidelity(psi1, psi2)
    np.testing.assert_allclose(result, 0.0, rtol=1e-10, atol=1e-12)

def test_qsc_r2_fidelity_complex_ndarray_mixed_vector_density_s6_4():
    """One state vector + one density matrix (complex ndarrays)."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 5)], dtype=complex)
    rho = _random_density_matrix(2, seed=30)
    result = fidelity(psi, rho)
    expected = float(np.real(np.conjugate(psi) @ rho @ psi))
    np.testing.assert_allclose(result, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_numpy_arrays_2d_and_1d_same_total_elements_s6_5():
    """
    state1 is 2-D (density matrix), state2 is 1-D (state vector) with
    matching total element count → exercises line 191-197.
    """
    rho = _random_density_matrix(2, seed=42)
    psi = np.array([1 / np.sqrt(2), 1j / np.sqrt(2)], dtype=complex)
    s1, s2 = _numpy_arrays_to_state_vectors_or_density_matrices(rho, psi, qid_shape=(2,), validate=True, atol=1e-07)
    assert s1.ndim == 2
    assert s2.ndim == 1
    np.testing.assert_allclose(s1, rho, atol=1e-12)
    np.testing.assert_allclose(s2, psi, atol=1e-12)

def test_qsc_r2_numpy_arrays_1d_and_2d_same_total_elements_s6_6():
    """
    state1 is 1-D (state vector), state2 is 2-D (density matrix) with
    matching total element count → exercises line 198-204.
    """
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    rho = _random_density_matrix(2, seed=55)
    s1, s2 = _numpy_arrays_to_state_vectors_or_density_matrices(psi, rho, qid_shape=(2,), validate=True, atol=1e-07)
    assert s1.ndim == 1
    assert s2.ndim == 2
    np.testing.assert_allclose(s1, psi, atol=1e-12)
    np.testing.assert_allclose(s2, rho, atol=1e-12)

def test_qsc_r2_fidelity_svdm_3d_raises_s6_7():
    """
    Passing 3-D arrays to _fidelity_state_vectors_or_density_matrices
    should hit the ValueError on line 250.
    """
    a = np.zeros((2, 2, 2), dtype=complex)
    b = np.zeros((2, 2, 2), dtype=complex)
    with pytest.raises(ValueError, match='must be one- or two-dimensional'):
        _fidelity_state_vectors_or_density_matrices(a, b)

def test_qsc_r2_fidelity_int_states_with_qid_shape_s6_8():
    """Integer states with qid_shape validation."""
    assert fidelity(0, 0, qid_shape=(2, 2)) == 1.0
    assert fidelity(0, 1, qid_shape=(2, 2)) == 0.0
    assert fidelity(3, 3, qid_shape=(2, 2)) == 1.0

def test_qsc_r2_fidelity_int_state_out_of_range_s6_9():
    """Integer state exceeding qid_shape dimension raises ValueError."""
    with pytest.raises(ValueError, match='maximum computational basis state'):
        fidelity(4, 0, qid_shape=(2, 2))

def test_qsc_r2_fidelity_negative_int_state_s6_10():
    """Negative integer state raises ValueError."""
    with pytest.raises(ValueError, match='must be non-negative'):
        fidelity(-1, 0)

def test_qsc_r2_fidelity_complex_ndarray_3qubit_s6_11():
    """3-qubit complex state vectors (dim=8) via ndarray branch."""
    rng = np.random.default_rng(42)
    v1 = rng.normal(size=8) + 1j * rng.normal(size=8)
    v1 /= np.linalg.norm(v1)
    v2 = rng.normal(size=8) + 1j * rng.normal(size=8)
    v2 /= np.linalg.norm(v2)
    result = fidelity(v1, v2)
    expected = float(np.abs(np.vdot(v1, v2)) ** 2)
    np.testing.assert_allclose(result, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r2_fidelity_complex_density_vs_vector_s6_12():
    """
    Fidelity between a complex density matrix and a state vector
    (both ndarrays) should equal <psi|rho|psi>.
    """
    rho = _random_density_matrix(3, seed=99)
    rng = np.random.default_rng(100)
    psi = rng.normal(size=3) + 1j * rng.normal(size=3)
    psi /= np.linalg.norm(psi)
    result = fidelity(rho, psi)
    expected = float(np.real(np.conjugate(psi) @ rho @ psi))
    np.testing.assert_allclose(result, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_fidelity_symmetry_complex_ndarrays_s6_13():
    """Fidelity must be symmetric: F(a, b) == F(b, a) for complex ndarrays."""
    rng = np.random.default_rng(123)
    v1 = rng.normal(size=4) + 1j * rng.normal(size=4)
    v1 /= np.linalg.norm(v1)
    v2 = rng.normal(size=4) + 1j * rng.normal(size=4)
    v2 /= np.linalg.norm(v2)
    f12 = fidelity(v1, v2)
    f21 = fidelity(v2, v1)
    np.testing.assert_allclose(f12, f21, rtol=1e-10, atol=1e-12)

def test_qsc_r2_numpy_arrays_mismatched_dims_raises_s6_14():
    """Mismatched dimensions raise ValueError."""
    v1 = np.array([1, 0], dtype=complex)
    v2 = np.array([1, 0, 0], dtype=complex)
    with pytest.raises(ValueError, match='Mismatched dimensions'):
        _numpy_arrays_to_state_vectors_or_density_matrices(v1, v2, qid_shape=None, validate=True, atol=1e-07)

def test_qsc_r2_numpy_arrays_2d_2d_same_shape_no_qid_shape_raises_s6_15():
    """Two 2-D arrays of same shape but no qid_shape → ambiguous error."""
    rho1 = _random_density_matrix(2, seed=400)
    rho2 = _random_density_matrix(2, seed=401)
    with pytest.raises(ValueError, match='ambiguous'):
        _numpy_arrays_to_state_vectors_or_density_matrices(rho1, rho2, qid_shape=None, validate=True, atol=1e-07)

def test_qsc_r2_numpy_arrays_2d_2d_shape_matches_qid_shape_s6_16():
    """
    Two 2-D arrays with shape == qid_shape → both reshaped to 1-D (line 179-182).
    """
    v1 = np.array([1, 0, 0, 0], dtype=complex).reshape(2, 2)
    v2 = np.array([0, 1, 0, 0], dtype=complex).reshape(2, 2)
    s1, s2 = _numpy_arrays_to_state_vectors_or_density_matrices(v1, v2, qid_shape=(2, 2), validate=True, atol=1e-07)
    assert s1.ndim == 1
    assert s2.ndim == 1
    np.testing.assert_allclose(s1, v1.reshape(-1), atol=1e-12)
    np.testing.assert_allclose(s2, v2.reshape(-1), atol=1e-12)

def test_qsc_r2_fidelity_svdm_both_vectors_s6_17():
    """Both 1-D: |<v1|v2>|^2."""
    v1 = np.array([1 / np.sqrt(2), 1j / np.sqrt(2)], dtype=complex)
    v2 = np.array([1 / np.sqrt(2), -1j / np.sqrt(2)], dtype=complex)
    result = _fidelity_state_vectors_or_density_matrices(v1, v2)
    expected = float(np.abs(np.vdot(v1, v2)) ** 2)
    np.testing.assert_allclose(result, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r2_fidelity_svdm_vector_and_density_s6_18():
    """1-D and 2-D: <v|rho|v>."""
    v = np.array([0.6, 0.8 * np.exp(1j * 0.3)], dtype=complex)
    rho = _random_density_matrix(2, seed=600)
    result = _fidelity_state_vectors_or_density_matrices(v, rho)
    expected = float(np.real(np.conjugate(v) @ rho @ v))
    np.testing.assert_allclose(result, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_fidelity_svdm_density_and_vector_s6_19():
    """2-D and 1-D: <v|rho|v> (reversed order)."""
    v = np.array([0.6, 0.8 * np.exp(1j * 0.3)], dtype=complex)
    rho = _random_density_matrix(2, seed=601)
    result = _fidelity_state_vectors_or_density_matrices(rho, v)
    expected = float(np.real(np.conjugate(v) @ rho @ v))
    np.testing.assert_allclose(result, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_fidelity_svdm_both_density_s6_20():
    """Both 2-D: (Tr|sqrt(rho1) sqrt(rho2)|)^2."""
    rho1 = _random_density_matrix(2, seed=700)
    rho2 = _random_density_matrix(2, seed=701)
    result = _fidelity_state_vectors_or_density_matrices(rho1, rho2)
    s1 = sp_linalg.sqrtm(rho1)
    s2 = sp_linalg.sqrtm(rho2)
    sv = sp_linalg.svdvals(s1 @ s2)
    expected = float(np.sum(sv) ** 2)
    np.testing.assert_allclose(result, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_sqrt_psd_correctness_s6_21():
    """sqrt(rho)^2 should equal rho for a valid density matrix."""
    rho = _random_density_matrix(3, seed=800)
    sqrt_rho = _sqrt_positive_semidefinite_matrix(rho)
    reconstructed = sqrt_rho @ sqrt_rho
    np.testing.assert_allclose(reconstructed, rho, rtol=1e-06, atol=1e-07)

def test_qsc_r2_sqrt_psd_is_hermitian_s6_22():
    """The matrix square root of a Hermitian PSD matrix must be Hermitian."""
    rho = _random_density_matrix(2, seed=801)
    sqrt_rho = _sqrt_positive_semidefinite_matrix(rho)
    np.testing.assert_allclose(sqrt_rho, sqrt_rho.conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_r2_validate_int_state_valid_s6_23():
    """Valid integer states should not raise."""
    _validate_int_state(0, (2, 2))
    _validate_int_state(3, (2, 2))
    _validate_int_state(7, (2, 2, 2))

def test_qsc_r2_validate_int_state_none_qid_shape_s6_24():
    """Non-negative state with qid_shape=None should not raise."""
    _validate_int_state(100, None)

def test_qsc_r2_validate_int_state_negative_s6_25():
    """Negative state raises ValueError."""
    with pytest.raises(ValueError, match='must be non-negative'):
        _validate_int_state(-5, (2, 2))

def test_qsc_r2_validate_int_state_exceeds_dim_s6_26():
    """State >= product of qid_shape raises ValueError."""
    with pytest.raises(ValueError, match='maximum computational basis state'):
        _validate_int_state(4, (2, 2))

def test_qsc_r2_fidelity_complex_ndarray_wrong_qid_shape_s6_27():
    """Complex ndarrays with wrong qid_shape should raise."""
    v = np.array([1, 0], dtype=complex)
    with pytest.raises(ValueError, match='Invalid state dimension'):
        fidelity(v, v, qid_shape=(4,))

def test_qsc_r2_fidelity_complex_ndarray_no_validate_s6_28():
    """validate=False should skip validation for complex ndarrays."""
    v1 = np.array([1, 0], dtype=complex)
    v2 = np.array([0, 1], dtype=complex)
    result = fidelity(v1, v2, validate=False)
    np.testing.assert_allclose(result, 0.0, atol=1e-12)

def test_qsc_r2_fidelity_complex_ndarray_2d_same_shape_with_qid_s6_29():
    """
    Two 2-D complex arrays with same shape and explicit qid_shape
    that matches → reshaped to 1-D state vectors.
    """
    v1 = np.array([1, 0, 0, 0], dtype=complex).reshape(2, 2)
    v2 = np.array([0, 1, 0, 0], dtype=complex).reshape(2, 2)
    result = fidelity(v1, v2, qid_shape=(2, 2))
    np.testing.assert_allclose(result, 0.0, atol=1e-12)

def test_qsc_r2_fidelity_int_no_validate_s6_30():
    """Integer states with validate=False skip validation."""
    result = fidelity(-1, 0, validate=False)
    assert result == 0.0

def test_qsc_r2_fidelity_complex_ndarray_validate_false_mismatched_s6_31():
    """
    Complex ndarrays with validate=False and mismatched dims.
    The _numpy_arrays_to_state_vectors_or_density_matrices with validate=False
    skips dimension checking.
    """
    v1 = np.array([1, 0], dtype=complex)
    v2 = np.array([0, 1], dtype=complex)
    result = fidelity(v1, v2, validate=False)
    np.testing.assert_allclose(result, 0.0, atol=1e-12)

def test_qsc_r2_fidelity_complex_density_matrices_with_qid_shape_s6_32():
    """Two complex density matrices with explicit qid_shape."""
    rho1 = _random_density_matrix(4, seed=1100)
    rho2 = _random_density_matrix(4, seed=1101)
    result = fidelity(rho1, rho2, qid_shape=(2, 2))
    s1 = sp_linalg.sqrtm(rho1)
    s2 = sp_linalg.sqrtm(rho2)
    sv = sp_linalg.svdvals(s1 @ s2)
    expected = float(np.sum(sv) ** 2)
    np.testing.assert_allclose(result, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_fidelity_complex_ndarray_2d_same_shape_no_qid_raises_s6_33():
    """Two 2-D complex arrays of same shape without qid_shape → ambiguous error."""
    rho1 = _random_density_matrix(2, seed=1200)
    rho2 = _random_density_matrix(2, seed=1201)
    with pytest.raises(ValueError, match='ambiguous'):
        fidelity(rho1, rho2)

# === Segment 7 ===
import numpy as np
import pytest
import cirq
from scipy import linalg as sp_linalg
from cirq.qis.measures import fidelity, von_neumann_entropy, entanglement_fidelity, _sqrt_positive_semidefinite_matrix, _validate_int_state, _validate_product_state, _fidelity_state_vectors_or_density_matrices, _numpy_arrays_to_state_vectors_or_density_matrices

def _random_density_matrix_s7(d, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    return rho / np.trace(rho).real

def test_qsc_r2_fidelity_complex_ndarray_density_matrices_s7_1():
    """Two complex density matrices exercise the 2-D ndarray sub-branch."""
    rho1 = _random_density_matrix_s7(2, seed=10)
    rho2 = _random_density_matrix_s7(2, seed=20)
    result = fidelity(rho1, rho2, qid_shape=(2,))
    s1 = sp_linalg.sqrtm(rho1)
    s2 = sp_linalg.sqrtm(rho2)
    sv = sp_linalg.svdvals(s1 @ s2)
    expected = float(np.sum(sv) ** 2)
    np.testing.assert_allclose(result, expected, rtol=1e-06, atol=1e-07)
