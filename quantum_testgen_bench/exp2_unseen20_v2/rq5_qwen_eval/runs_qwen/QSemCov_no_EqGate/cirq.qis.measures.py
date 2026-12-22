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

def test_qsc_r1_fidelity_sv_dm_complex_phase_l240_s4_1():
    """
    [AIC-COLLAPSED L240] Exercise np.conjugate(state1) @ state2 @ state1
    with a complex statevector (nonzero imaginary parts) and a complex
    density matrix so that conjugation is NOT identity.
    """
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi /= np.linalg.norm(psi)
    rng = np.random.default_rng(42)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    assert rho.shape == (2, 2)
    assert np.allclose(rho, rho.conj().T, atol=1e-10)
    assert np.isclose(np.trace(rho).real, 1.0, atol=1e-10)
    result = _fidelity_state_vectors_or_density_matrices(psi, rho)
    expected = np.real(psi.conj() @ rho @ psi)
    np.testing.assert_allclose(result, expected, rtol=1e-10, atol=1e-12)
    no_conj = np.real(psi @ rho @ psi)
    assert not np.isclose(result, no_conj, atol=1e-06) or np.allclose(psi.imag, 0)

def test_qsc_r1_fidelity_dm_sv_complex_phase_l243_s4_2():
    """
    [AIC-COLLAPSED L243] Exercise np.conjugate(state2) @ state1 @ state2
    with a complex density matrix (state1=2D) and complex statevector (state2=1D)
    so that conjugation is NOT identity.
    """
    rng = np.random.default_rng(123)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    psi = np.array([0.7 * np.exp(1j * 0.3), 0.7 * np.exp(-1j * 0.8)], dtype=complex)
    psi /= np.linalg.norm(psi)
    result = _fidelity_state_vectors_or_density_matrices(rho, psi)
    expected = np.real(psi.conj() @ rho @ psi)
    np.testing.assert_allclose(result, expected, rtol=1e-10, atol=1e-12)
    no_conj = np.real(psi @ rho @ psi)
    assert not np.isclose(result, no_conj, atol=1e-06) or np.allclose(psi.imag, 0)

def test_qsc_r1_fidelity_sv_dm_asymmetric_complex_s4_3():
    """
    [AIC-COLLAPSED L240] Use an asymmetric complex statevector and density matrix
    where conjugation produces a measurably different result than identity.
    """
    psi = np.array([1.0 / np.sqrt(3), np.sqrt(2.0 / 3) * np.exp(1j * np.pi / 4)], dtype=complex)
    psi /= np.linalg.norm(psi)
    rho = np.array([[0.6, 0.1 + 0.2j], [0.1 - 0.2j, 0.4]], dtype=complex)
    rho = rho / np.trace(rho).real
    result = _fidelity_state_vectors_or_density_matrices(psi, rho)
    expected = np.real(psi.conj() @ rho @ psi)
    np.testing.assert_allclose(result, expected, rtol=1e-10, atol=1e-12)
    assert 0.0 <= result <= 1.0 + 1e-10

def test_qsc_r1_fidelity_dm_sv_asymmetric_complex_s4_4():
    """
    [AIC-COLLAPSED L243] Use an asymmetric complex density matrix and statevector
    where conjugation produces a measurably different result.
    """
    rho = np.array([[0.3, 0.2j], [-0.2j, 0.7]], dtype=complex)
    rho = rho / np.trace(rho).real
    psi = np.array([np.exp(1j * 0.5) / np.sqrt(2), np.exp(1j * 1.2) / np.sqrt(2)], dtype=complex)
    psi /= np.linalg.norm(psi)
    result = _fidelity_state_vectors_or_density_matrices(rho, psi)
    expected = np.real(psi.conj() @ rho @ psi)
    np.testing.assert_allclose(result, expected, rtol=1e-10, atol=1e-12)
    assert 0.0 <= result <= 1.0 + 1e-10

def test_qsc_r1_fidelity_complex_statevectors_s4_5():
    """Test fidelity between two complex statevectors with nontrivial phases."""
    psi1 = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi1 /= np.linalg.norm(psi1)
    psi2 = np.array([0.8 * np.exp(-1j * 0.2), 0.6 * np.exp(1j * 0.7)], dtype=complex)
    psi2 /= np.linalg.norm(psi2)
    result = _fidelity_state_vectors_or_density_matrices(psi1, psi2)
    expected = np.abs(np.vdot(psi1, psi2)) ** 2
    np.testing.assert_allclose(result, expected, rtol=1e-10, atol=1e-12)
    assert 0.0 <= result <= 1.0 + 1e-10

def test_qsc_r1_fidelity_density_matrices_complex_s4_6():
    """Test fidelity between two complex density matrices."""
    rng = np.random.default_rng(7)
    A1 = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho1 = A1 @ A1.conj().T / np.trace(A1 @ A1.conj().T)
    A2 = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho2 = A2 @ A2.conj().T / np.trace(A2 @ A2.conj().T)
    result = _fidelity_state_vectors_or_density_matrices(rho1, rho2)
    from scipy.linalg import sqrtm, svdvals
    rho1_sqrt = sqrtm(rho1)
    rho2_sqrt = sqrtm(rho2)
    expected = np.sum(svdvals(rho1_sqrt @ rho2_sqrt)) ** 2
    np.testing.assert_allclose(result, expected, rtol=1e-06, atol=1e-07)
    assert 0.0 <= result <= 1.0 + 1e-10

def test_qsc_r1_fidelity_public_api_complex_statevector_s4_7():
    """Test the public fidelity() function with complex statevector inputs."""
    psi1 = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi1 /= np.linalg.norm(psi1)
    psi2 = np.array([0.8 * np.exp(-1j * 0.2), 0.6 * np.exp(1j * 0.7)], dtype=complex)
    psi2 /= np.linalg.norm(psi2)
    result = fidelity(psi1, psi2)
    expected = np.abs(np.vdot(psi1, psi2)) ** 2
    np.testing.assert_allclose(result, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_fidelity_public_api_complex_density_matrix_s4_8():
    """Test the public fidelity() function with complex density matrix inputs."""
    rng = np.random.default_rng(99)
    A1 = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho1 = A1 @ A1.conj().T / np.trace(A1 @ A1.conj().T)
    A2 = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho2 = A2 @ A2.conj().T / np.trace(A2 @ A2.conj().T)
    result = fidelity(rho1, rho2, qid_shape=(2,))
    from scipy.linalg import sqrtm, svdvals
    rho1_sqrt = sqrtm(rho1)
    rho2_sqrt = sqrtm(rho2)
    expected = np.sum(svdvals(rho1_sqrt @ rho2_sqrt)) ** 2
    np.testing.assert_allclose(result, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_fidelity_int_states_s4_9():
    """Test fidelity with integer state specifications."""
    assert fidelity(0, 0) == 1.0
    assert fidelity(0, 1) == 0.0
    assert fidelity(3, 3) == 1.0
    assert fidelity(2, 5) == 0.0

def test_qsc_r1_fidelity_int_state_validation_s4_10():
    """Test that invalid integer states raise ValueError."""
    with pytest.raises(ValueError, match='must be non-negative'):
        fidelity(-1, 0)
    with pytest.raises(ValueError, match='Invalid state for given qid shape'):
        fidelity(4, 0, qid_shape=(2, 2))

def test_qsc_r1_fidelity_sv_and_dm_s4_11():
    """Test fidelity between a statevector and a density matrix via public API."""
    psi = np.array([1.0 / np.sqrt(2), 1j / np.sqrt(2)], dtype=complex)
    psi /= np.linalg.norm(psi)
    rho = np.outer(psi, psi.conj())
    result = fidelity(psi, rho)
    expected = np.real(psi.conj() @ rho @ psi)
    np.testing.assert_allclose(result, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(result, 1.0, atol=1e-07)

def test_qsc_r1_fidelity_dm_and_sv_s4_12():
    """Test fidelity between a density matrix and a statevector via public API."""
    psi = np.array([1.0 / np.sqrt(2), 1j / np.sqrt(2)], dtype=complex)
    psi /= np.linalg.norm(psi)
    rho = np.outer(psi, psi.conj())
    result = fidelity(rho, psi)
    expected = np.real(psi.conj() @ rho @ psi)
    np.testing.assert_allclose(result, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(result, 1.0, atol=1e-07)

def test_qsc_r1_numpy_arrays_validation_mismatched_dims_s4_13():
    """Test that mismatched dimensions raise ValueError."""
    s1 = np.array([1.0, 0.0], dtype=complex)
    s2 = np.array([1.0, 0.0, 0.0], dtype=complex)
    with pytest.raises(ValueError, match='Mismatched dimensions'):
        _numpy_arrays_to_state_vectors_or_density_matrices(s1, s2, None, True, 1e-07)

def test_qsc_r1_numpy_arrays_validation_qid_shape_mismatch_s4_14():
    """Test that wrong dimension for qid_shape raises ValueError."""
    s1 = np.array([1.0, 0.0], dtype=complex)
    s2 = np.array([0.0, 1.0], dtype=complex)
    with pytest.raises(ValueError, match='Invalid state dimension for given qid shape'):
        _numpy_arrays_to_state_vectors_or_density_matrices(s1, s2, (2, 2), True, 1e-07)

def test_qsc_r1_numpy_arrays_reshape_2d_to_1d_s4_15():
    """Test that 2D arrays with matching prod are reshaped to 1D."""
    psi = np.array([1.0 / np.sqrt(2), 1j / np.sqrt(2)], dtype=complex)
    psi_2d = psi.reshape(2, 1)
    s1, s2 = _numpy_arrays_to_state_vectors_or_density_matrices(psi_2d, psi, None, False, 1e-07)
    assert s1.ndim == 1
    assert s2.ndim == 1
    np.testing.assert_allclose(s1, psi, atol=1e-10)

def test_qsc_r1_validate_int_state_valid_s4_16():
    """Test _validate_int_state with valid inputs."""
    _validate_int_state(0, (2, 2))
    _validate_int_state(3, (2, 2))
    _validate_int_state(5, None)

def test_qsc_r1_validate_int_state_negative_s4_17():
    """Test _validate_int_state raises on negative state."""
    with pytest.raises(ValueError, match='must be non-negative'):
        _validate_int_state(-1, (2, 2))

def test_qsc_r1_validate_int_state_exceeds_dim_s4_18():
    """Test _validate_int_state raises when state >= dim."""
    with pytest.raises(ValueError, match='Invalid state for given qid shape'):
        _validate_int_state(4, (2, 2))

def test_qsc_r1_validate_product_state_valid_s4_19():
    """Test _validate_product_state with matching qid_shape."""
    q0, q1 = cirq.LineQubit.range(2)
    ps = cirq.ProductState({q0: cirq.Z, q1: cirq.Z})
    _validate_product_state(ps, (2, 2))
    _validate_product_state(ps, None)

def test_qsc_r1_validate_product_state_mismatch_s4_20():
    """Test _validate_product_state raises on shape mismatch."""
    q0, q1 = cirq.LineQubit.range(2)
    ps = cirq.ProductState({q0: cirq.Z, q1: cirq.Z})
    with pytest.raises(ValueError, match='Invalid state for given qid shape'):
        _validate_product_state(ps, (3, 3))

def test_qsc_r1_sqrt_positive_semidefinite_complex_s4_21():
    """Test _sqrt_positive_semidefinite_matrix with a complex PSD matrix."""
    rng = np.random.default_rng(42)
    A = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    mat = A @ A.conj().T
    mat = mat / np.linalg.norm(mat, ord=2)
    sqrt_mat = _sqrt_positive_semidefinite_matrix(mat)
    reconstructed = sqrt_mat @ sqrt_mat
    np.testing.assert_allclose(reconstructed, mat, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(sqrt_mat, sqrt_mat.conj().T, rtol=1e-10, atol=1e-12)

def test_qsc_r1_sqrt_positive_semidefinite_identity_s4_22():
    """Test _sqrt_positive_semidefinite_matrix on identity gives identity."""
    I = np.eye(3, dtype=complex)
    sqrt_I = _sqrt_positive_semidefinite_matrix(I)
    np.testing.assert_allclose(sqrt_I, I, rtol=1e-10, atol=1e-12)

def test_qsc_r1_von_neumann_entropy_pure_state_s4_23():
    """Test von Neumann entropy of a pure state is 0."""
    psi = np.array([1.0 / np.sqrt(2), 1j / np.sqrt(2)], dtype=complex)
    psi /= np.linalg.norm(psi)
    result = von_neumann_entropy(psi)
    np.testing.assert_allclose(result, 0.0, atol=1e-10)

def test_qsc_r1_von_neumann_entropy_mixed_state_s4_24():
    """Test von Neumann entropy of a known mixed state."""
    rho = np.eye(2, dtype=complex) / 2.0
    result = von_neumann_entropy(rho)
    np.testing.assert_allclose(result, 1.0, rtol=1e-10, atol=1e-10)

def test_qsc_r1_von_neumann_entropy_complex_density_matrix_s4_25():
    """Test von Neumann entropy of a complex density matrix."""
    rng = np.random.default_rng(55)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    result = von_neumann_entropy(rho)
    eigenvalues = np.linalg.eigvalsh(rho)
    eigenvalues = np.abs(eigenvalues)
    eigenvalues = eigenvalues[eigenvalues > 1e-15]
    expected = -np.sum(eigenvalues * np.log2(eigenvalues))
    np.testing.assert_allclose(result, expected, rtol=1e-06, atol=1e-07)
    assert result >= 0.0

def test_qsc_r1_von_neumann_entropy_maximally_mixed_3qubit_s4_26():
    """Test von Neumann entropy of maximally mixed 3-qubit state = 3 bits."""
    rho = np.eye(8, dtype=complex) / 8.0
    result = von_neumann_entropy(rho)
    np.testing.assert_allclose(result, 3.0, rtol=1e-10, atol=1e-10)

def test_qsc_r1_entanglement_fidelity_identity_s4_27():
    """Test entanglement fidelity of identity channel = 1."""
    result = entanglement_fidelity(cirq.IdentityGate(1))
    np.testing.assert_allclose(result, 1.0, rtol=1e-10, atol=1e-10)

def test_qsc_r1_fidelity_state_vectors_orthogonal_s4_28():
    """Test fidelity between orthogonal complex statevectors is 0."""
    psi1 = np.array([1.0, 0.0], dtype=complex)
    psi2 = np.array([0.0, 1.0], dtype=complex)
    result = _fidelity_state_vectors_or_density_matrices(psi1, psi2)
    np.testing.assert_allclose(result, 0.0, atol=1e-12)

def test_qsc_r1_fidelity_state_vectors_identical_complex_s4_29():
    """Test fidelity of a complex statevector with itself is 1."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi /= np.linalg.norm(psi)
    result = _fidelity_state_vectors_or_density_matrices(psi, psi)
    np.testing.assert_allclose(result, 1.0, rtol=1e-10, atol=1e-12)

def test_qsc_r1_fidelity_density_matrix_with_itself_s4_30():
    """Test fidelity of a complex density matrix with itself is 1."""
    rng = np.random.default_rng(77)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    result = _fidelity_state_vectors_or_density_matrices(rho, rho)
    np.testing.assert_allclose(result, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_fidelity_symmetry_sv_dm_s4_31():
    """Test that F(psi, rho) == F(rho, psi) for complex inputs."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi /= np.linalg.norm(psi)
    rng = np.random.default_rng(88)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    f1 = _fidelity_state_vectors_or_density_matrices(psi, rho)
    f2 = _fidelity_state_vectors_or_density_matrices(rho, psi)
    np.testing.assert_allclose(f1, f2, rtol=1e-10, atol=1e-12)

def test_qsc_r1_fidelity_3qubit_complex_statevectors_s4_32():
    """Test fidelity between 3-qubit complex statevectors."""
    rng = np.random.default_rng(42)
    v1 = rng.normal(size=8) + 1j * rng.normal(size=8)
    v1 = v1 / np.linalg.norm(v1)
    v2 = rng.normal(size=8) + 1j * rng.normal(size=8)
    v2 = v2 / np.linalg.norm(v2)
    result = _fidelity_state_vectors_or_density_matrices(v1, v2)
    expected = np.abs(np.vdot(v1, v2)) ** 2
    np.testing.assert_allclose(result, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_numpy_arrays_density_matrix_ambiguous_qid_shape_s4_33():
    """Test that 2D density matrices without qid_shape raise ValueError."""
    rho = np.eye(2, dtype=complex) / 2.0
    with pytest.raises(ValueError, match='ambiguous'):
        _numpy_arrays_to_state_vectors_or_density_matrices(rho, rho, None, True, 1e-07)

def test_qsc_r1_numpy_arrays_density_matrix_with_qid_shape_s4_34():
    """Test that 2D density matrices with qid_shape work correctly."""
    rho = np.eye(2, dtype=complex) / 2.0
    s1, s2 = _numpy_arrays_to_state_vectors_or_density_matrices(rho, rho, (2,), True, 1e-07)
    assert s1.ndim == 2
    assert s2.ndim == 2

def test_qsc_r1_von_neumann_entropy_statevector_input_s4_35():
    """Test von Neumann entropy with a statevector (should be 0)."""
    psi = np.array([1.0, 0.0, 0.0, 0.0], dtype=complex)
    result = von_neumann_entropy(psi)
    np.testing.assert_allclose(result, 0.0, atol=1e-10)

def test_qsc_r1_von_neumann_entropy_partial_mixed_s4_36():
    """Test von Neumann entropy of a partially mixed state."""
    rho = np.array([[0.75, 0.0], [0.0, 0.25]], dtype=complex)
    result = von_neumann_entropy(rho)
    expected = -0.75 * np.log2(0.75) - 0.25 * np.log2(0.25)
    np.testing.assert_allclose(result, expected, rtol=1e-10, atol=1e-10)

def test_qsc_r1_fidelity_public_api_cirq_states_s4_37():
    """Test fidelity with cirq state objects."""
    q0, q1 = cirq.LineQubit.range(2)
    bell = cirq.Circuit([cirq.H(q0), cirq.CNOT(q0, q1)])
    sv1 = cirq.Simulator().simulate(bell).final_state_vector
    sv2 = cirq.Simulator().simulate(bell).final_state_vector
    result = fidelity(sv1, sv2)
    np.testing.assert_allclose(result, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_fidelity_public_api_orthogonal_cirq_states_s4_38():
    """Test fidelity between orthogonal cirq states."""
    q0 = cirq.LineQubit(0)
    sv0 = np.array([1.0, 0.0], dtype=complex)
    sv1 = np.array([0.0, 1.0], dtype=complex)
    result = fidelity(sv0, sv1)
    np.testing.assert_allclose(result, 0.0, atol=1e-10)

def test_qsc_r1_fidelity_complex_phase_sensitivity_s4_39():
    """
    Test that fidelity is sensitive to complex phases.
    Two states differing only by phase should have fidelity < 1.
    """
    psi1 = np.array([1.0 / np.sqrt(2), 1.0 / np.sqrt(2)], dtype=complex)
    psi2 = np.array([1.0 / np.sqrt(2), 1j / np.sqrt(2)], dtype=complex)
    result = fidelity(psi1, psi2)
    expected = 0.5
    np.testing.assert_allclose(result, expected, rtol=1e-10, atol=1e-10)

def test_qsc_r1_fidelity_global_phase_invariance_s4_40():
    """Test that fidelity is invariant under global phase."""
    psi1 = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi1 /= np.linalg.norm(psi1)
    psi2 = psi1 * np.exp(1j * 1.23)
    psi2 /= np.linalg.norm(psi2)
    result = fidelity(psi1, psi2)
    np.testing.assert_allclose(result, 1.0, rtol=1e-10, atol=1e-10)

def test_qsc_r1_sqrt_positive_semidefinite_diagonal_s4_41():
    """Test _sqrt_positive_semidefinite_matrix on a diagonal matrix."""
    mat = np.array([[4.0, 0.0], [0.0, 9.0]], dtype=complex)
    sqrt_mat = _sqrt_positive_semidefinite_matrix(mat)
    expected = np.array([[2.0, 0.0], [0.0, 3.0]], dtype=complex)
    np.testing.assert_allclose(sqrt_mat, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r1_fidelity_density_matrix_pure_vs_mixed_s4_42():
    """Test fidelity between a pure state and a mixed state."""
    psi = np.array([1.0, 0.0], dtype=complex)
    rho = np.array([[0.5, 0.0], [0.0, 0.5]], dtype=complex)
    result = _fidelity_state_vectors_or_density_matrices(psi, rho)
    np.testing.assert_allclose(result, 0.5, rtol=1e-10, atol=1e-12)

def test_qsc_r1_fidelity_mixed_vs_pure_s4_43():
    """Test fidelity between a mixed state and a pure state (reversed)."""
    psi = np.array([1.0, 0.0], dtype=complex)
    rho = np.array([[0.5, 0.0], [0.0, 0.5]], dtype=complex)
    result = _fidelity_state_vectors_or_density_matrices(rho, psi)
    np.testing.assert_allclose(result, 0.5, rtol=1e-10, atol=1e-12)

def test_qsc_r1_numpy_arrays_2d_non_square_reshape_s4_44():
    """Test that non-square 2D arrays get reshaped to 1D."""
    psi = np.array([[1.0 / np.sqrt(2), 1j / np.sqrt(2)]], dtype=complex)
    psi_1d = psi.reshape(-1)
    s1, s2 = _numpy_arrays_to_state_vectors_or_density_matrices(psi, psi_1d, None, False, 1e-07)
    assert s1.ndim == 1
    assert s2.ndim == 1

def test_qsc_r1_fidelity_3d_array_raises_s4_45():
    """Test that 3D arrays raise an error in _fidelity_state_vectors_or_density_matrices."""
    arr1 = np.zeros((2, 2, 2), dtype=complex)
    arr2 = np.zeros((2, 2), dtype=complex)
    with pytest.raises(ValueError, match='must be one- or two-dimensional'):
        _fidelity_state_vectors_or_density_matrices(arr1, arr2)

# === Segment 5 ===
import numpy as np
import pytest
import cirq
from cirq.qis.measures import fidelity, von_neumann_entropy, entanglement_fidelity, _sqrt_positive_semidefinite_matrix, _validate_int_state, _validate_product_state, _fidelity_state_vectors_or_density_matrices, _numpy_arrays_to_state_vectors_or_density_matrices

def test_qsc_r2_fidelity_complex_ndarray_pure_states_s5_1():
    """fidelity of two complex statevectors via the ndarray branch (lines 129-138)."""
    rng = np.random.default_rng(42)
    d = 4
    v1 = rng.normal(size=d) + 1j * rng.normal(size=d)
    v1 /= np.linalg.norm(v1)
    v2 = rng.normal(size=d) + 1j * rng.normal(size=d)
    v2 /= np.linalg.norm(v2)
    result = fidelity(v1, v2)
    expected = float(np.abs(np.vdot(v1, v2)) ** 2)
    np.testing.assert_allclose(result, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r2_fidelity_complex_ndarray_identical_s5_2():
    """fidelity of a complex statevector with itself must be 1."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    result = fidelity(psi, psi)
    np.testing.assert_allclose(result, 1.0, rtol=1e-10, atol=1e-12)

def test_qsc_r2_fidelity_complex_ndarray_orthogonal_s5_3():
    """fidelity of orthogonal complex statevectors must be 0."""
    v1 = np.array([1, 0], dtype=complex)
    v2 = np.array([0, 1], dtype=complex)
    result = fidelity(v1, v2)
    np.testing.assert_allclose(result, 0.0, atol=1e-12)

def test_qsc_r2_fidelity_complex_ndarray_mixed_pure_and_mixed_s5_4():
    """fidelity of a complex statevector and a complex density matrix."""
    psi = np.array([1 / np.sqrt(2), 1j / np.sqrt(2)], dtype=complex)
    rho = np.outer(psi, psi.conj())
    result = fidelity(psi, rho)
    np.testing.assert_allclose(result, 1.0, rtol=1e-10, atol=1e-12)

def test_qsc_r2_fidelity_infer_qid_shape_failure_s5_5():
    """fidelity with states that cannot have qid_shape inferred raises ValueError (line 145)."""
    with pytest.raises(ValueError, match='Failed to infer the qid shape'):
        fidelity([1, 2, 3], [4, 5, 6], qid_shape=None)

def test_qsc_r2_numpy_arrays_dm_and_vector_same_total_elements_s5_6():
    """
    When state1 is a 2D density matrix and state2 is a 1D vector with the same
    total number of elements, state1 is reshaped to 1D (line 197).
    """
    rng = np.random.default_rng(42)
    d = 2
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho /= np.trace(rho)
    vec = rng.normal(size=d * d) + 1j * rng.normal(size=d * d)
    vec /= np.linalg.norm(vec)
    s1, s2 = _numpy_arrays_to_state_vectors_or_density_matrices(rho, vec, qid_shape=None, validate=False, atol=1e-07)
    assert s1.ndim == 1
    assert s1.shape == (d * d,)
    assert s2.ndim == 1
    assert s2.shape == (d * d,)

def test_qsc_r2_numpy_arrays_vector_and_dm_same_total_elements_s5_7():
    """
    When state1 is a 1D vector and state2 is a 2D density matrix with the same
    total number of elements, state2 is reshaped to 1D (line 204).
    """
    rng = np.random.default_rng(42)
    d = 2
    vec = rng.normal(size=d * d) + 1j * rng.normal(size=d * d)
    vec /= np.linalg.norm(vec)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho /= np.trace(rho)
    s1, s2 = _numpy_arrays_to_state_vectors_or_density_matrices(vec, rho, qid_shape=None, validate=False, atol=1e-07)
    assert s1.ndim == 1
    assert s2.ndim == 1
    assert s1.shape == (d * d,)
    assert s2.shape == (d * d,)

def test_qsc_r2_numpy_arrays_dm_and_vector_consistency_s5_8():
    """
    Verify that the reshaping path produces the same fidelity as the
    direct _fidelity_state_vectors_or_density_matrices call.
    """
    rng = np.random.default_rng(42)
    d = 2
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho /= np.trace(rho)
    vec = rng.normal(size=d * d) + 1j * rng.normal(size=d * d)
    vec /= np.linalg.norm(vec)
    s1, s2 = _numpy_arrays_to_state_vectors_or_density_matrices(rho, vec, qid_shape=None, validate=False, atol=1e-07)
    fid = _fidelity_state_vectors_or_density_matrices(s1, s2)
    expected = float(np.abs(np.vdot(s1, s2)) ** 2)
    np.testing.assert_allclose(fid, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r2_fidelity_int_states_with_qid_shape_s5_9():
    """fidelity of integer states with qid_shape validation."""
    assert fidelity(0, 0, qid_shape=(2, 2)) == 1.0
    assert fidelity(0, 1, qid_shape=(2, 2)) == 0.0
    assert fidelity(3, 3, qid_shape=(2, 2)) == 1.0

def test_qsc_r2_fidelity_int_state_exceeds_qid_shape_s5_10():
    """fidelity raises ValueError when integer state exceeds qid_shape dimension."""
    with pytest.raises(ValueError, match='Invalid state for given qid shape'):
        fidelity(4, 0, qid_shape=(2, 2))

def test_qsc_r2_numpy_arrays_mismatched_dims_s5_11():
    """Mismatched dimensions raise ValueError."""
    v1 = np.array([1, 0], dtype=complex)
    v2 = np.array([1, 0, 0], dtype=complex)
    with pytest.raises(ValueError, match='Mismatched dimensions'):
        _numpy_arrays_to_state_vectors_or_density_matrices(v1, v2, qid_shape=None, validate=True, atol=1e-07)

def test_qsc_r2_numpy_arrays_3d_reshaped_to_1d_s5_12():
    """A 3D array is reshaped to 1D."""
    rng = np.random.default_rng(42)
    v = rng.normal(size=8) + 1j * rng.normal(size=8)
    v /= np.linalg.norm(v)
    v_3d = v.reshape(2, 2, 2)
    s1, s2 = _numpy_arrays_to_state_vectors_or_density_matrices(v_3d, v, qid_shape=None, validate=False, atol=1e-07)
    assert s1.ndim == 1
    assert s1.shape == (8,)
    np.testing.assert_allclose(s1, v, rtol=1e-12, atol=1e-14)

def test_qsc_r2_numpy_arrays_non_square_2d_reshaped_s5_13():
    """A non-square 2D array is reshaped to 1D."""
    rng = np.random.default_rng(42)
    v = rng.normal(size=6) + 1j * rng.normal(size=6)
    v /= np.linalg.norm(v)
    v_2d = v.reshape(2, 3)
    s1, s2 = _numpy_arrays_to_state_vectors_or_density_matrices(v_2d, v, qid_shape=None, validate=False, atol=1e-07)
    assert s1.ndim == 1
    assert s1.shape == (6,)

def test_qsc_r2_numpy_arrays_both_2d_different_shapes_s5_14():
    """
    Two 2D arrays with different shapes: the smaller one is reshaped to 1D.
    """
    rng = np.random.default_rng(42)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho_small = A @ A.conj().T
    rho_small /= np.trace(rho_small)
    B = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    rho_large = B @ B.conj().T
    rho_large /= np.trace(rho_large)
    s1, s2 = _numpy_arrays_to_state_vectors_or_density_matrices(rho_small, rho_large, qid_shape=None, validate=False, atol=1e-07)
    assert s1.ndim == 1
    assert s1.shape == (4,)
    assert s2.ndim == 2
    assert s2.shape == (4, 4)

def test_qsc_r2_numpy_arrays_both_2d_state1_larger_s5_15():
    """
    Two 2D arrays where state1 is larger: state2 is reshaped to 1D (line 190).
    """
    rng = np.random.default_rng(42)
    B = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    rho_large = B @ B.conj().T
    rho_large /= np.trace(rho_large)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho_small = A @ A.conj().T
    rho_small /= np.trace(rho_small)
    s1, s2 = _numpy_arrays_to_state_vectors_or_density_matrices(rho_large, rho_small, qid_shape=None, validate=False, atol=1e-07)
    assert s1.ndim == 2
    assert s1.shape == (4, 4)
    assert s2.ndim == 1
    assert s2.shape == (4,)

def test_qsc_r2_numpy_arrays_both_2d_same_shape_with_qid_shape_s5_16():
    """
    Two 2D arrays with same shape and qid_shape matching: both reshaped to 1D.
    """
    rng = np.random.default_rng(42)
    d = 4
    v1 = rng.normal(size=d) + 1j * rng.normal(size=d)
    v1 /= np.linalg.norm(v1)
    v2 = rng.normal(size=d) + 1j * rng.normal(size=d)
    v2 /= np.linalg.norm(v2)
    s1_2d = v1.reshape(2, 2)
    s2_2d = v2.reshape(2, 2)
    result_s1, result_s2 = _numpy_arrays_to_state_vectors_or_density_matrices(s1_2d, s2_2d, qid_shape=(2, 2), validate=False, atol=1e-07)
    assert result_s1.ndim == 1
    assert result_s2.ndim == 1
    np.testing.assert_allclose(result_s1, v1, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(result_s2, v2, rtol=1e-12, atol=1e-14)

def test_qsc_r2_numpy_arrays_both_2d_same_shape_no_qid_shape_raises_s5_17():
    """
    Two 2D arrays with same shape but no qid_shape raises ValueError (line 174).
    """
    rng = np.random.default_rng(42)
    d = 4
    v1 = rng.normal(size=d) + 1j * rng.normal(size=d)
    v1 /= np.linalg.norm(v1)
    v2 = rng.normal(size=d) + 1j * rng.normal(size=d)
    v2 /= np.linalg.norm(v2)
    s1_2d = v1.reshape(2, 2)
    s2_2d = v2.reshape(2, 2)
    with pytest.raises(ValueError, match='qid shape of the given states is ambiguous'):
        _numpy_arrays_to_state_vectors_or_density_matrices(s1_2d, s2_2d, qid_shape=None, validate=True, atol=1e-07)

def test_qsc_r2_fidelity_sv_dm_branch_s5_18():
    """state1=1D, state2=2D: fidelity = <psi|rho|psi>."""
    psi = np.array([1 / np.sqrt(2), 1j / np.sqrt(2)], dtype=complex)
    rho = np.outer(psi, psi.conj())
    result = _fidelity_state_vectors_or_density_matrices(psi, rho)
    np.testing.assert_allclose(result, 1.0, rtol=1e-10, atol=1e-12)

def test_qsc_r2_fidelity_dm_sv_branch_s5_19():
    """state1=2D, state2=1D: fidelity = <psi|rho|psi>."""
    psi = np.array([1 / np.sqrt(2), 1j / np.sqrt(2)], dtype=complex)
    rho = np.outer(psi, psi.conj())
    result = _fidelity_state_vectors_or_density_matrices(rho, psi)
    np.testing.assert_allclose(result, 1.0, rtol=1e-10, atol=1e-12)

def test_qsc_r2_fidelity_dm_dm_branch_s5_20():
    """state1=2D, state2=2D: fidelity = (Tr sqrt(sqrt(rho1) sqrt(rho2)))^2."""
    rng = np.random.default_rng(42)
    d = 2
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho1 = A @ A.conj().T
    rho1 /= np.trace(rho1)
    B = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho2 = B @ B.conj().T
    rho2 /= np.trace(rho2)
    result = _fidelity_state_vectors_or_density_matrices(rho1, rho2)
    from scipy.linalg import sqrtm, svdvals
    s1 = sqrtm(rho1)
    s2 = sqrtm(rho2)
    expected = float(np.sum(svdvals(s1 @ s2)) ** 2)
    np.testing.assert_allclose(result, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_fidelity_sv_sv_branch_s5_21():
    """state1=1D, state2=1D: fidelity = |<psi1|psi2>|^2."""
    v1 = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    v2 = np.array([0.8, 0.6 * np.exp(-1j * np.pi / 4)], dtype=complex)
    result = _fidelity_state_vectors_or_density_matrices(v1, v2)
    expected = float(np.abs(np.vdot(v1, v2)) ** 2)
    np.testing.assert_allclose(result, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r2_fidelity_complex_ndarray_with_qid_shape_s5_22():
    """fidelity of complex statevectors with explicit qid_shape."""
    psi = np.array([1 / np.sqrt(2), 1j / np.sqrt(2)], dtype=complex)
    result = fidelity(psi, psi, qid_shape=(2,))
    np.testing.assert_allclose(result, 1.0, rtol=1e-10, atol=1e-12)

def test_qsc_r2_fidelity_complex_ndarray_wrong_qid_shape_raises_s5_23():
    """fidelity raises ValueError when complex ndarray dimension doesn't match qid_shape."""
    psi = np.array([1, 0], dtype=complex)
    with pytest.raises(ValueError, match='Invalid state dimension for given qid shape'):
        fidelity(psi, psi, qid_shape=(3,))

def test_qsc_r2_fidelity_complex_density_matrix_validation_s5_24():
    """fidelity of complex density matrices with validation."""
    rng = np.random.default_rng(42)
    d = 2
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho /= np.trace(rho)
    result = fidelity(rho, rho, qid_shape=(2,))
    np.testing.assert_allclose(result, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_fidelity_real_ndarray_falls_through_s5_25():
    """Real-valued ndarray falls through to the quantum_state path (not line 129)."""
    psi = np.array([1.0, 0.0])
    result = fidelity(psi, psi)
    np.testing.assert_allclose(result, 1.0, rtol=1e-10, atol=1e-12)

def test_qsc_r2_fidelity_mixed_int_and_array_s5_26():
    """Mixing int and ndarray: falls through to quantum_state path."""
    psi = np.array([1.0, 0.0])
    result = fidelity(0, psi)
    np.testing.assert_allclose(result, 1.0, rtol=1e-10, atol=1e-12)

def test_qsc_r2_numpy_arrays_qid_shape_dimension_mismatch_s5_27():
    """Validation raises ValueError when dimension doesn't match qid_shape."""
    v1 = np.array([1, 0], dtype=complex)
    v2 = np.array([0, 1], dtype=complex)
    with pytest.raises(ValueError, match='Invalid state dimension for given qid shape'):
        _numpy_arrays_to_state_vectors_or_density_matrices(v1, v2, qid_shape=(3,), validate=True, atol=1e-07)

def test_qsc_r2_fidelity_complex_ndarray_no_validate_s5_28():
    """fidelity of complex ndarrays with validate=False."""
    v1 = np.array([1, 0], dtype=complex)
    v2 = np.array([0, 1], dtype=complex)
    result = fidelity(v1, v2, validate=False)
    np.testing.assert_allclose(result, 0.0, atol=1e-12)

def test_qsc_r2_numpy_arrays_both_2d_same_shape_qid_shape_mismatch_s5_29():
    """
    Two 2D arrays with same shape but qid_shape doesn't match the shape.
    The arrays are NOT reshaped to 1D (line 179 condition fails), so they
    remain 2D and go to validation.
    """
    rng = np.random.default_rng(42)
    d = 2
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho1 = A @ A.conj().T
    rho1 /= np.trace(rho1)
    B = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho2 = B @ B.conj().T
    rho2 /= np.trace(rho2)
    with pytest.raises(ValueError, match='Invalid state dimension for given qid shape'):
        _numpy_arrays_to_state_vectors_or_density_matrices(rho1, rho2, qid_shape=(3,), validate=True, atol=1e-07)

def test_qsc_r2_fidelity_complex_density_matrices_validate_s5_30():
    """Full validation path for complex density matrices."""
    rng = np.random.default_rng(42)
    d = 2
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho1 = A @ A.conj().T
    rho1 /= np.trace(rho1)
    B = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho2 = B @ B.conj().T
    rho2 /= np.trace(rho2)
    result = fidelity(rho1, rho2, qid_shape=(2,), validate=True)
    assert 0.0 <= result <= 1.0
    from scipy.linalg import sqrtm, svdvals
    s1 = sqrtm(rho1)
    s2 = sqrtm(rho2)
    expected = float(np.sum(svdvals(s1 @ s2)) ** 2)
    np.testing.assert_allclose(result, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_fidelity_complex_sv_vs_dm_validate_s5_31():
    """Full validation path for complex statevector vs density matrix."""
    psi = np.array([1 / np.sqrt(2), 1j / np.sqrt(2)], dtype=complex)
    rho = np.outer(psi, psi.conj())
    result = fidelity(psi, rho, qid_shape=(2,), validate=True)
    np.testing.assert_allclose(result, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_numpy_arrays_both_2d_qid_match_validated_s5_32():
    """
    Two 2D arrays with same shape matching qid_shape: both reshaped to 1D
    and validated as statevectors.
    """
    rng = np.random.default_rng(42)
    d = 4
    v1 = rng.normal(size=d) + 1j * rng.normal(size=d)
    v1 /= np.linalg.norm(v1)
    v2 = rng.normal(size=d) + 1j * rng.normal(size=d)
    v2 /= np.linalg.norm(v2)
    s1_2d = v1.reshape(2, 2)
    s2_2d = v2.reshape(2, 2)
    result_s1, result_s2 = _numpy_arrays_to_state_vectors_or_density_matrices(s1_2d, s2_2d, qid_shape=(2, 2), validate=True, atol=1e-07)
    assert result_s1.ndim == 1
    assert result_s2.ndim == 1
    np.testing.assert_allclose(result_s1, v1, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(result_s2, v2, rtol=1e-12, atol=1e-14)

def test_qsc_r2_fidelity_complex_entangled_s5_33():
    """fidelity of 2-qubit entangled complex statevectors."""
    psi = np.array([1, 0, 0, np.exp(1j * np.pi / 3)], dtype=complex)
    psi /= np.linalg.norm(psi)
    phi = np.array([0, 1 / np.sqrt(2), 1 / np.sqrt(2), 0], dtype=complex)
    result = fidelity(psi, phi)
    expected = float(np.abs(np.vdot(psi, phi)) ** 2)
    np.testing.assert_allclose(result, expected, rtol=1e-10, atol=1e-12)

def test_qsc_r2_numpy_arrays_1d_1d_validate_ok_s5_34():
    """Two 1D complex arrays with matching dims pass validation."""
    v1 = np.array([1, 0], dtype=complex)
    v2 = np.array([0, 1], dtype=complex)
    s1, s2 = _numpy_arrays_to_state_vectors_or_density_matrices(v1, v2, qid_shape=(2,), validate=True, atol=1e-07)
    assert s1.ndim == 1
    assert s2.ndim == 1
    np.testing.assert_allclose(s1, v1, rtol=1e-12)
    np.testing.assert_allclose(s2, v2, rtol=1e-12)

def test_qsc_r2_fidelity_complex_3d_array_s5_35():
    """A 3D complex array is reshaped to 1D before fidelity computation."""
    rng = np.random.default_rng(42)
    v = rng.normal(size=4) + 1j * rng.normal(size=4)
    v /= np.linalg.norm(v)
    v_3d = v.reshape(2, 2, 1)
    result = fidelity(v_3d, v, validate=False)
    np.testing.assert_allclose(result, 1.0, rtol=1e-10, atol=1e-12)

def test_qsc_r2_fidelity_complex_non_square_2d_s5_36():
    """A non-square 2D complex array is reshaped to 1D."""
    rng = np.random.default_rng(42)
    v = rng.normal(size=6) + 1j * rng.normal(size=6)
    v /= np.linalg.norm(v)
    v_2d = v.reshape(2, 3)
    result = fidelity(v_2d, v, validate=False)
    np.testing.assert_allclose(result, 1.0, rtol=1e-10, atol=1e-12)

# === Segment 6 ===
import numpy as np
import pytest
import cirq
from cirq.qis.measures import fidelity, von_neumann_entropy, entanglement_fidelity, _sqrt_positive_semidefinite_matrix, _validate_int_state, _validate_product_state, _fidelity_state_vectors_or_density_matrices, _numpy_arrays_to_state_vectors_or_density_matrices

def test_qsc_r2_fidelity_complex_ndarray_density_matrices_s6_1():
    """fidelity of two complex density matrices via the ndarray branch."""
    rng = np.random.default_rng(42)
    d = 2
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho1 = A @ A.conj().T
    rho1 /= np.trace(rho1)
    B = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho2 = B @ B.conj().T
    rho2 /= np.trace(rho2)
    dm1 = cirq.density_matrix(rho1)
    dm2 = cirq.density_matrix(rho2)
    result = fidelity(dm1, dm2)
    from scipy.linalg import sqrtm, svdvals
    s1 = sqrtm(rho1)
    s2 = sqrtm(rho2)
    expected = float(np.sum(svdvals(s1 @ s2)) ** 2)
    np.testing.assert_allclose(result, expected, rtol=1e-06, atol=1e-07)
