# === Segment 0 ===
"""Deterministic unit tests for ``cirq.qis.measures``.

All public symbols are imported from the real installed package
``cirq.qis.measures`` -- never from ``target_source_readonly``.
"""
import numpy as np
import pytest
import cirq
from cirq.qis import measures
from cirq.qis.measures import entanglement_fidelity, fidelity, von_neumann_entropy

def _ket0():
    return np.array([1.0, 0.0], dtype=np.complex128)

def _ket1():
    return np.array([0.0, 1.0], dtype=np.complex128)

def _plus():
    return np.array([1.0, 1.0], dtype=np.complex128) / np.sqrt(2)

def _dm(state_vector):
    v = np.asarray(state_vector, dtype=np.complex128).reshape(-1, 1)
    return v @ v.conj().T

@pytest.fixture
def q0():
    return cirq.LineQubit(0)

@pytest.fixture
def q1():
    return cirq.LineQubit(1)

def test_module_exports_callables_s0_1():
    assert callable(measures.fidelity)
    assert callable(measures.von_neumann_entropy)
    assert callable(measures.entanglement_fidelity)

def test_private_helpers_present_s0_2():
    for name in ('_sqrt_positive_semidefinite_matrix', '_validate_int_state', '_validate_product_state', '_numpy_arrays_to_state_vectors_or_density_matrices', '_fidelity_state_vectors_or_density_matrices'):
        assert hasattr(measures, name)

def test_sqrt_psd_identity_s0_3():
    out = measures._sqrt_positive_semidefinite_matrix(np.eye(3))
    np.testing.assert_allclose(out, np.eye(3), atol=1e-09)

def test_sqrt_psd_diagonal_s0_4():
    mat = np.diag([4.0, 9.0, 16.0])
    out = measures._sqrt_positive_semidefinite_matrix(mat)
    np.testing.assert_allclose(out, np.diag([2.0, 3.0, 4.0]), atol=1e-09)

def test_sqrt_psd_squares_back_to_original_s0_5():
    rng = np.random.default_rng(1234)
    a = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
    mat = a @ a.conj().T
    root = measures._sqrt_positive_semidefinite_matrix(mat)
    np.testing.assert_allclose(root @ root, mat, atol=1e-08)

def test_sqrt_psd_hermitian_output_s0_6():
    mat = np.array([[2.0, 1j], [-1j, 2.0]])
    root = measures._sqrt_positive_semidefinite_matrix(mat)
    np.testing.assert_allclose(root, root.conj().T, atol=1e-09)

def test_validate_int_state_ok_s0_7():
    measures._validate_int_state(0, None)
    measures._validate_int_state(3, (2, 2))
    measures._validate_int_state(0, (2, 2))

def test_validate_int_state_negative_raises_s0_8():
    with pytest.raises(ValueError, match='must be non-negative'):
        measures._validate_int_state(-1, None)

def test_validate_int_state_out_of_range_raises_s0_9():
    with pytest.raises(ValueError, match='maximum computational basis state'):
        measures._validate_int_state(4, (2, 2))

def test_fidelity_two_ints_equal_s0_10():
    assert fidelity(2, 2) == 1.0

def test_fidelity_two_ints_different_s0_11():
    assert fidelity(0, 1) == 0.0

def test_fidelity_two_ints_returns_float_s0_12():
    assert isinstance(fidelity(1, 1), float)

def test_fidelity_two_ints_clamps_with_qid_shape_s0_13():
    assert fidelity(3, 3, qid_shape=(2, 2)) == 1.0

def test_fidelity_two_ints_negative_raises_s0_14():
    with pytest.raises(ValueError, match='must be non-negative'):
        fidelity(-1, 0)

def test_fidelity_two_ints_out_of_range_with_shape_raises_s0_15():
    with pytest.raises(ValueError, match='maximum computational basis state'):
        fidelity(0, 4, qid_shape=(2, 2))

def test_fidelity_two_ints_validate_false_skips_range_check_s0_16():
    assert fidelity(5, 5, validate=False) == 1.0
    assert fidelity(-1, 0, validate=False) == 0.0

def test_product_state_identical_s0_17(q0, q1):
    ps = cirq.ProductState({q0: cirq.KET_ZERO, q1: cirq.KET_ONE})
    assert fidelity(ps, ps) == pytest.approx(1.0)

def test_product_state_orthogonal_s0_18(q0, q1):
    a = cirq.ProductState({q0: cirq.KET_ZERO, q1: cirq.KET_ONE})
    b = cirq.ProductState({q0: cirq.KET_ZERO, q1: cirq.KET_ZERO})
    assert fidelity(a, b) == pytest.approx(0.0)

def test_product_state_partial_overlap_s0_19(q0, q1):
    a = cirq.ProductState({q0: cirq.KET_ZERO, q1: cirq.KET_ZERO})
    b = cirq.ProductState({q0: cirq.KET_PLUS, q1: cirq.KET_ZERO})
    assert fidelity(a, b) == pytest.approx(0.5)
    assert fidelity(b, a) == pytest.approx(0.5)

def test_product_state_symmetric_s0_20(q0, q1):
    a = cirq.ProductState({q0: cirq.KET_PLUS, q1: cirq.KET_MINUS})
    b = cirq.ProductState({q0: cirq.KET_ZERO, q1: cirq.KET_ONE})
    assert fidelity(a, b) == pytest.approx(fidelity(b, a))

def test_product_state_mismatched_lengths_raises_s0_21(q0, q1):
    a = cirq.ProductState({q0: cirq.KET_ZERO, q1: cirq.KET_ZERO})
    b = cirq.ProductState({q0: cirq.KET_ZERO})
    with pytest.raises(ValueError, match='Mismatched number of qubits'):
        fidelity(a, b)

def test_product_state_qid_shape_mismatch_raises_s0_22(q0, q1):
    a = cirq.ProductState({q0: cirq.KET_ZERO, q1: cirq.KET_ZERO})
    with pytest.raises(ValueError, match='Invalid state for given qid shape'):
        fidelity(a, a, qid_shape=(2, 2, 2))

def test_product_state_validate_false_skips_shape_s0_23(q0, q1):
    a = cirq.ProductState({q0: cirq.KET_ZERO, q1: cirq.KET_ZERO})
    assert fidelity(a, a, qid_shape=(3, 3), validate=False) == pytest.approx(1.0)

def test_fidelity_state_vector_same_s0_24():
    assert fidelity(_ket0(), _ket0()) == pytest.approx(1.0)

def test_fidelity_state_vector_orthogonal_s0_25():
    assert fidelity(_ket0(), _ket1()) == pytest.approx(0.0)

def test_fidelity_state_vector_plus_s0_26():
    assert fidelity(_ket0(), _plus()) == pytest.approx(0.5)

def test_fidelity_global_phase_invariant_s0_27():
    a = _ket0()
    b = np.exp(1j * 0.7) * _ket0()
    assert fidelity(a, b) == pytest.approx(1.0)

def test_fidelity_state_vector_and_density_matrix_s0_28():
    sv = _plus()
    dm = _dm(sv)
    assert fidelity(sv, dm) == pytest.approx(1.0)
    assert fidelity(dm, sv) == pytest.approx(1.0)

def test_fidelity_two_density_matrices_with_shape_s0_29():
    dm = _dm(_plus())
    assert fidelity(dm, dm, qid_shape=(2,)) == pytest.approx(1.0)

def test_fidelity_density_matrices_orthogonal_with_shape_s0_30():
    rho = np.diag([0.6, 0.4]).astype(np.complex128)
    sigma = np.diag([0.4, 0.6]).astype(np.complex128)
    expected = (np.sqrt(0.6 * 0.4) + np.sqrt(0.4 * 0.6)) ** 2
    assert fidelity(rho, sigma, qid_shape=(2,)) == pytest.approx(expected)

def test_fidelity_ambiguous_square_arrays_raises_s0_31():
    t = np.zeros((2, 2), dtype=np.complex128)
    t[0, 0] = 1.0
    with pytest.raises(ValueError, match='ambiguous'):
        fidelity(t, t)

def test_fidelity_state_tensor_with_qid_shape_s0_32():
    t = np.zeros((2, 2), dtype=np.complex128)
    t[0, 0] = 1.0
    assert fidelity(t, t, qid_shape=(2, 2)) == pytest.approx(1.0)

def test_fidelity_dimension_mismatch_raises_s0_33():
    with pytest.raises(ValueError, match='Mismatched dimensions'):
        fidelity(_ket0(), np.array([1.0, 0.0, 0.0], dtype=np.complex128))

def test_fidelity_qid_shape_dimension_mismatch_raises_s0_34():
    with pytest.raises(ValueError, match='Invalid state dimension for given qid shape'):
        fidelity(_ket0(), _ket0(), qid_shape=(3,))

def test_fidelity_validate_false_skips_checks_s0_35():
    out = fidelity(np.array([2.0, 0.0], dtype=np.complex128), np.array([3.0, 0.0], dtype=np.complex128), validate=False)
    assert out == pytest.approx((2.0 * 3.0) ** 2)

def test_fidelity_non_complex_arrays_use_general_path_s0_36():
    assert fidelity(np.array([1.0, 0.0]), np.array([1.0, 0.0])) == pytest.approx(1.0)

def test_fidelity_quantum_state_objects_s0_37():
    a = cirq.quantum_state(_ket0(), qid_shape=(2,))
    b = cirq.quantum_state(_ket1(), qid_shape=(2,))
    assert fidelity(a, a) == pytest.approx(1.0)
    assert fidelity(a, b) == pytest.approx(0.0)

def test_fidelity_infers_qid_shape_for_non_arrays_s0_38():
    a = cirq.quantum_state(_ket0(), qid_shape=(2,))
    assert fidelity(a, _ket0()) == pytest.approx(1.0)

def test_fidelity_helper_vector_vector_s0_39():
    out = measures._fidelity_state_vectors_or_density_matrices(_ket0(), _plus())
    assert out == pytest.approx(0.5)

def test_fidelity_helper_vector_matrix_s0_40():
    out = measures._fidelity_state_vectors_or_density_matrices(_plus(), _dm(_plus()))
    assert out == pytest.approx(1.0)

def test_fidelity_helper_matrix_vector_s0_41():
    out = measures._fidelity_state_vectors_or_density_matrices(_dm(_plus()), _plus())
    assert out == pytest.approx(1.0)

def test_fidelity_helper_matrix_matrix_s0_42():
    out = measures._fidelity_state_vectors_or_density_matrices(_dm(_plus()), _dm(_plus()))
    assert out == pytest.approx(1.0)

def test_fidelity_helper_returns_float_like_s0_43():
    out = measures._fidelity_state_vectors_or_density_matrices(_ket0(), _ket1())
    assert float(out) == pytest.approx(0.0)

def test_numpy_arrays_helper_identity_s0_44():
    a = _ket0()
    b = _ket1()
    out_a, out_b = measures._numpy_arrays_to_state_vectors_or_density_matrices(a, b, qid_shape=None, validate=True, atol=1e-07)
    np.testing.assert_allclose(out_a, a)
    np.testing.assert_allclose(out_b, b)

def test_numpy_arrays_helper_state_tensor_reshaped_s0_45():
    t = np.zeros((2, 2), dtype=np.complex128)
    t[0, 0] = 1.0
    out_a, out_b = measures._numpy_arrays_to_state_vectors_or_density_matrices(t, t, qid_shape=(2, 2), validate=True, atol=1e-07)
    assert out_a.ndim == 1
    assert out_b.ndim == 1
    assert out_a.shape == (4,)

def test_numpy_arrays_helper_mismatch_raises_s0_46():
    with pytest.raises(ValueError, match='Mismatched dimensions'):
        measures._numpy_arrays_to_state_vectors_or_density_matrices(_ket0(), np.array([1.0, 0.0, 0.0], dtype=np.complex128), None, True, 1e-07)

def test_vne_pure_density_matrix_is_zero_s0_47():
    assert von_neumann_entropy(_dm(_ket0())) == pytest.approx(0.0)

def test_vne_maximally_mixed_is_one_bit_s0_48():
    rho = np.eye(2, dtype=np.complex128) / 2
    assert von_neumann_entropy(rho) == pytest.approx(1.0)

def test_vne_two_qubit_maximally_mixed_is_two_bits_s0_49():
    rho = np.eye(4, dtype=np.complex128) / 4
    assert von_neumann_entropy(rho, qid_shape=(2, 2)) == pytest.approx(2.0)

def test_vne_bell_state_full_system_is_pure_s0_50():
    bell = _dm(np.array([1.0, 0.0, 0.0, 1.0], dtype=np.complex128) / np.sqrt(2))
    assert von_neumann_entropy(bell, qid_shape=(2, 2)) == pytest.approx(0.0)

def test_vne_classical_mixture_of_two_product_states_is_one_bit_s0_51():
    a = np.outer([1, 0, 0, 0], [1, 0, 0, 0])
    b = np.outer([0, 0, 0, 1], [0, 0, 0, 1])
    dm = (0.5 * (a + b)).astype(np.complex128)
    assert von_neumann_entropy(dm, qid_shape=(2, 2)) == pytest.approx(1.0)

def test_vne_pure_state_vector_is_zero_s0_52():
    assert von_neumann_entropy(_ket0()) == pytest.approx(0.0)

def test_vne_quantum_state_density_matrix_s0_53():
    qs = cirq.quantum_state(np.eye(2, dtype=np.complex128) / 2, qid_shape=(2,))
    assert von_neumann_entropy(qs) == pytest.approx(1.0)

def test_vne_returns_nonnegative_s0_54():
    rho = np.array([[0.75, 0.0], [0.0, 0.25]], dtype=np.complex128)
    assert von_neumann_entropy(rho) >= 0.0

def test_vne_invalid_density_matrix_raises_s0_55():
    bad = np.array([[0.5, 0.0], [0.0, 0.9]], dtype=np.complex128)
    with pytest.raises(ValueError):
        von_neumann_entropy(bad)

def test_vne_validate_false_skips_checks_s0_56():
    rho = np.array([[0.5, 0.0], [0.0, 0.5]], dtype=np.complex128)
    assert von_neumann_entropy(rho, validate=False) == pytest.approx(1.0)

def test_vne_pure_state_vector_validate_false_s0_57():
    assert von_neumann_entropy(_ket0(), validate=False) == pytest.approx(0.0)

def test_entanglement_fidelity_identity_s0_58(q0):
    assert entanglement_fidelity(cirq.I(q0)) == pytest.approx(1.0)

def test_entanglement_fidelity_two_qubit_identity_s0_59(q0, q1):
    assert entanglement_fidelity(cirq.IdentityGate(2).on(q0, q1)) == pytest.approx(1.0)

def test_entanglement_fidelity_bit_flip_s0_60(q0):
    assert entanglement_fidelity(cirq.bit_flip(1.0)(q0)) == pytest.approx(0.0)

def test_entanglement_fidelity_depolarizing_is_closed_form_s0_61(q0):
    for p in (0.0, 0.3, 0.5, 1.0):
        assert entanglement_fidelity(cirq.depolarize(p)(q0)) == pytest.approx(1 - p)

def test_entanglement_fidelity_is_a_float_s0_62(q0):
    assert isinstance(entanglement_fidelity(cirq.I(q0)), float)

def test_entanglement_fidelity_bounded_s0_63(q0):
    for p in (0.0, 0.25, 0.5, 0.75, 1.0):
        fe = entanglement_fidelity(cirq.bit_flip(p)(q0))
        assert 0.0 <= fe <= 1.0

def test_fidelity_of_pure_state_equals_fidelity_with_dm_s0_64():
    sv = _plus()
    assert fidelity(sv, sv) == pytest.approx(fidelity(_dm(sv), sv, qid_shape=(2,)))

def test_fidelity_self_is_one_for_random_pure_state_s0_65():
    rng = np.random.default_rng(7)
    v = rng.standard_normal(4) + 1j * rng.standard_normal(4)
    v = v / np.linalg.norm(v)
    assert fidelity(v, v) == pytest.approx(1.0)

def test_fidelity_symmetric_for_density_matrices_s0_66():
    rho = _dm(_plus())
    sigma = np.eye(2, dtype=np.complex128) / 2
    assert fidelity(rho, sigma, qid_shape=(2,)) == pytest.approx(fidelity(sigma, rho, qid_shape=(2,)))

def test_fidelity_state_tensor_vs_density_matrix_s0_67():
    t = np.zeros((2, 2), dtype=np.complex128)
    t[0, 0] = 1.0
    dm4 = np.zeros((4, 4), dtype=np.complex128)
    dm4[0, 0] = 1.0
    assert fidelity(t, dm4) == pytest.approx(1.0)
    assert fidelity(dm4, t) == pytest.approx(1.0)

def test_fidelity_state_tensor_vs_state_vector_s0_68():
    t = np.zeros((2, 2), dtype=np.complex128)
    t[0, 0] = 1.0
    v = np.zeros(4, dtype=np.complex128)
    v[0] = 1.0
    assert fidelity(t, v) == pytest.approx(1.0)
    assert fidelity(v, t) == pytest.approx(1.0)

def test_fidelity_density_matrix_wrappers_s0_69():
    rho = cirq.density_matrix(np.diag([0.6, 0.4]).astype(np.complex128))
    sigma = cirq.density_matrix(np.diag([0.4, 0.6]).astype(np.complex128))
    assert isinstance(rho, cirq.QuantumState)
    expected = (np.sqrt(0.6 * 0.4) + np.sqrt(0.4 * 0.6)) ** 2
    assert fidelity(rho, sigma) == pytest.approx(expected)

def test_fidelity_complex_ndarray_branch_returns_float_s0_70():
    out = fidelity(_ket0(), _plus())
    assert isinstance(out, float)

def test_numpy_arrays_helper_no_validate_mismatch_s0_71():
    a, b = measures._numpy_arrays_to_state_vectors_or_density_matrices(_ket0(), np.array([1.0, 0.0, 0.0], dtype=np.complex128), None, False, 1e-07)
    assert a.shape == (2,)
    assert b.shape == (3,)

def test_numpy_arrays_helper_qid_shape_dim_mismatch_raises_s0_72():
    with pytest.raises(ValueError, match='Invalid state dimension for given qid shape'):
        measures._numpy_arrays_to_state_vectors_or_density_matrices(_ket0(), _ket0(), (3,), True, 1e-07)

def test_vne_qid_shape_dimension_mismatch_raises_s0_73():
    rho = np.eye(2, dtype=np.complex128) / 2
    with pytest.raises(ValueError):
        von_neumann_entropy(rho, qid_shape=(2, 2))

def test_vne_matches_explicit_formula_s0_74():
    p = 0.25
    rho = np.diag([p, 1 - p]).astype(np.complex128)
    expected = -(p * np.log2(p) + (1 - p) * np.log2(1 - p))
    assert von_neumann_entropy(rho) == pytest.approx(expected)

def test_vne_state_vector_with_qid_shape_s0_75():
    bell = np.array([1.0, 0.0, 0.0, 1.0], dtype=np.complex128) / np.sqrt(2)
    assert von_neumann_entropy(bell, qid_shape=(2, 2)) == pytest.approx(0.0)

def test_entanglement_fidelity_identity_channel_object_s0_76(q0):
    channel = cirq.KrausChannel.from_channel(cirq.I(q0))
    assert entanglement_fidelity(channel) == pytest.approx(1.0)

def test_entanglement_fidelity_zero_channel_s0_77(q0):
    assert entanglement_fidelity(cirq.depolarize(1.0)(q0)) == pytest.approx(0.0)

def test_entanglement_fidelity_amplitude_damping_s0_78(q0):
    gamma = 0.2
    expected = (1 + np.sqrt(1 - gamma)) ** 2 / 4
    fe = entanglement_fidelity(cirq.amplitude_damp(gamma)(q0))
    assert fe == pytest.approx(expected)

def test_fidelity_infer_qid_shape_failure_raises_s0_79():
    with pytest.raises(ValueError, match='Failed to infer the qid shape'):
        fidelity([1, 0], [1, 0])

def test_fidelity_pure_vs_maximally_mixed_is_half_s0_80():
    sv = _ket0()
    mixed = np.eye(2, dtype=np.complex128) / 2
    assert fidelity(sv, mixed) == pytest.approx(0.5)
    rho = np.diag([0.9, 0.1]).astype(np.complex128)
    expected = (np.sqrt(0.9 * 0.5) + np.sqrt(0.1 * 0.5)) ** 2
    assert fidelity(rho, mixed, qid_shape=(2,)) == pytest.approx(expected)

def test_fidelity_is_bounded_unit_interval_s0_81():
    rng = np.random.default_rng(2024)
    for _ in range(10):
        a = rng.standard_normal(4) + 1j * rng.standard_normal(4)
        b = rng.standard_normal(4) + 1j * rng.standard_normal(4)
        a = a / np.linalg.norm(a)
        b = b / np.linalg.norm(b)
        f = fidelity(a, b)
        assert 0.0 - 1e-09 <= f <= 1.0 + 1e-09

def test_fidelity_self_random_mixed_state_is_one_s0_82():
    rng = np.random.default_rng(99)
    m = rng.standard_normal((3, 3)) + 1j * rng.standard_normal((3, 3))
    rho = m @ m.conj().T
    rho = rho / np.trace(rho)
    assert fidelity(rho, rho, qid_shape=(3,)) == pytest.approx(1.0)

def test_fidelity_matches_inner_product_squared_for_pure_states_s0_83():
    rng = np.random.default_rng(5)
    a = rng.standard_normal(3) + 1j * rng.standard_normal(3)
    b = rng.standard_normal(3) + 1j * rng.standard_normal(3)
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    expected = np.abs(np.vdot(a, b)) ** 2
    assert fidelity(a, b) == pytest.approx(expected)

def test_vne_of_pure_density_matrix_from_many_qubits_s0_84():
    v = np.zeros(8, dtype=np.complex128)
    v[0] = 1.0
    assert von_neumann_entropy(_dm(v)) == pytest.approx(0.0)

def test_vne_maximally_mixed_three_level_is_log2_3_s0_85():
    rho = np.eye(3, dtype=np.complex128) / 3
    assert von_neumann_entropy(rho, qid_shape=(3,)) == pytest.approx(np.log2(3))

def test_entanglement_fidelity_two_qubit_unitary_s0_86(q0, q1):
    gate = cirq.MatrixGate(np.eye(4))
    op = gate.on(q0, q1)
    assert entanglement_fidelity(op) == pytest.approx(1.0)

def test_entanglement_fidelity_swap_gate_two_qubits_s0_87(q0, q1):
    op = cirq.SWAP(q0, q1)
    expected = np.abs(np.trace(cirq.unitary(op))) ** 2 / 16
    assert entanglement_fidelity(op) == pytest.approx(expected)

# === Segment 1 ===
import numpy as np
import pytest
import cirq
from cirq.qis import measures
from cirq.qis.measures import entanglement_fidelity, fidelity, von_neumann_entropy

def test_qsc_r1_fidelity_state_vs_density_complex_phase_L240_s1_1():
    """L240: np.real(np.conjugate(state1) @ state2 @ state1).

    Use a complex-phase statevector and a complex non-diagonal density matrix
    so that np.conjugate(state1) is NOT equal to state1 (conjugation is not
    identity).  Assert the exact quantitative value against the first-principles
    reference <psi|rho|psi>.
    """
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    assert not np.allclose(np.conjugate(psi), psi)
    rng = np.random.default_rng(42)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    assert not np.allclose(rho, rho.real)
    expected = float(np.real(np.conjugate(psi) @ rho @ psi))
    raw = np.conjugate(psi) @ rho @ psi
    assert abs(np.imag(raw)) < 1e-10
    got = fidelity(psi, rho)
    np.testing.assert_allclose(got, expected, rtol=1e-06, atol=1e-07)
    wrong = float(np.real(psi @ rho @ psi))
    assert not np.isclose(expected, wrong, atol=1e-06)

def test_qsc_r1_fidelity_density_vs_state_complex_phase_L243_s1_2():
    """L243: np.real(np.conjugate(state2) @ state1 @ state2).

    Mirror of L240: state1 is a density matrix, state2 is a complex-phase
    statevector.  Assert exact quantitative value and that conjugation is
    non-trivial.
    """
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    assert not np.allclose(np.conjugate(psi), psi)
    rng = np.random.default_rng(7)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    assert not np.allclose(rho, rho.real)
    expected = float(np.real(np.conjugate(psi) @ rho @ psi))
    got = fidelity(rho, psi)
    np.testing.assert_allclose(got, expected, rtol=1e-06, atol=1e-07)
    got_rev = fidelity(psi, rho)
    np.testing.assert_allclose(got, got_rev, rtol=1e-06, atol=1e-07)
    wrong = float(np.real(psi @ rho @ psi))
    assert not np.isclose(expected, wrong, atol=1e-06)

def test_qsc_r1_fidelity_state_vs_density_d3_complex_s1_3():
    """Higher-dimensional (d=3) complex state vs density matrix for L240/L243."""
    rng = np.random.default_rng(123)
    v = rng.normal(size=3) + 1j * rng.normal(size=3)
    psi = v / np.linalg.norm(v)
    assert not np.allclose(np.conjugate(psi), psi)
    A = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    expected = float(np.real(np.conjugate(psi) @ rho @ psi))
    np.testing.assert_allclose(fidelity(psi, rho), expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(fidelity(rho, psi), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_fidelity_statevector_statevector_complex_s1_4():
    """Fidelity between two complex statevectors: |<psi|phi>|^2."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    phi = np.array([0.8 * np.exp(1j * np.pi / 5), 0.6], dtype=complex)
    expected = float(np.abs(np.vdot(psi, phi)) ** 2)
    got = fidelity(psi, phi)
    np.testing.assert_allclose(got, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(fidelity(psi, psi), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_fidelity_int_states_s1_5():
    """Fidelity between integer computational basis states."""
    assert fidelity(0, 0) == 1.0
    assert fidelity(0, 1) == 0.0
    assert fidelity(2, 2, qid_shape=(3,)) == 1.0
    assert fidelity(0, 2, qid_shape=(3,)) == 0.0

def test_qsc_r1_fidelity_int_state_validation_s1_6():
    """Invalid integer states raise ValueError."""
    with pytest.raises(ValueError, match='non-negative'):
        fidelity(-1, 0)
    with pytest.raises(ValueError, match='maximum computational basis state'):
        fidelity(4, 0, qid_shape=(2, 2))

def test_qsc_r1_fidelity_product_state_mismatched_qubits_s1_7():
    """Mismatched number of qubits in ProductStates raises ValueError."""
    q0, q1 = cirq.LineQubit.range(2)
    s = np.array([1.0, 0.0], dtype=complex)
    ps1 = cirq.ProductState({q0: s})
    ps2 = cirq.ProductState({q0: s, q1: s})
    with pytest.raises(ValueError, match='Mismatched number of qubits'):
        fidelity(ps1, ps2)

def test_qsc_r1_fidelity_product_state_qid_shape_validation_s1_8():
    """ProductState with non-qubit qid_shape raises ValueError."""
    q0 = cirq.LineQubit(0)
    s = np.array([1.0, 0.0], dtype=complex)
    ps = cirq.ProductState({q0: s})
    with pytest.raises(ValueError, match='Invalid state for given qid shape'):
        fidelity(ps, ps, qid_shape=(3,))

def test_qsc_r1_fidelity_numpy_ambiguous_qid_shape_s1_9():
    """Two square complex arrays of same shape without qid_shape is ambiguous."""
    rng = np.random.default_rng(3)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    with pytest.raises(ValueError, match='ambiguous'):
        fidelity(rho, rho)

def test_qsc_r1_fidelity_numpy_mismatched_dimensions_s1_10():
    """Mismatched dimensions in numpy arrays raise ValueError."""
    psi2 = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi3 = np.array([1.0, 0.0, 0.0], dtype=complex)
    with pytest.raises(ValueError, match='Mismatched dimensions'):
        fidelity(psi2, psi3)

def test_qsc_r1_fidelity_numpy_invalid_qid_shape_dimension_s1_11():
    """Array dimension inconsistent with qid_shape raises ValueError."""
    psi2 = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    with pytest.raises(ValueError, match='Invalid state dimension'):
        fidelity(psi2, psi2, qid_shape=(3,))

def test_qsc_r1_fidelity_numpy_reshape_ndim_gt2_s1_12():
    """Arrays with ndim > 2 are reshaped to statevectors."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi_reshaped = psi.reshape(1, 2, 1)
    expected = float(np.abs(np.vdot(psi, psi)) ** 2)
    np.testing.assert_allclose(fidelity(psi_reshaped, psi), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_fidelity_numpy_state_vs_density_reshape_s1_13():
    """Statevector (ndim<2) vs density matrix (ndim==2) with matching prod."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    rng = np.random.default_rng(5)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    expected = float(np.real(np.conjugate(psi) @ rho @ psi))
    np.testing.assert_allclose(fidelity(psi, rho), expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(fidelity(rho, psi), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_fidelity_numpy_density_vs_state_different_shapes_s1_14():
    """Density matrix (2x2) vs statevector (4,) with qid_shape=(2,2)."""
    rng = np.random.default_rng(9)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    v = rng.normal(size=4) + 1j * rng.normal(size=4)
    psi = v / np.linalg.norm(v)
    expected = float(np.real(np.conjugate(psi) @ rho @ psi))
    np.testing.assert_allclose(fidelity(rho, psi, qid_shape=(2, 2)), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_fidelity_infer_qid_shape_failure_s1_15():
    """Failure to infer qid shape raises ValueError."""

    class Dummy:
        pass
    with pytest.raises(ValueError, match='Failed to infer the qid shape'):
        fidelity(Dummy(), Dummy())

def test_qsc_r1_von_neumann_entropy_complex_density_matrix_s1_16():
    """Entropy of a complex non-diagonal density matrix matches eigvalsh oracle."""
    rng = np.random.default_rng(31)
    A = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    assert not np.allclose(rho, rho.real)
    eigs = np.linalg.eigvalsh(rho)
    eigs = np.abs(eigs)
    eigs = eigs[eigs > 1e-12]
    expected = float(-np.sum(eigs * np.log2(eigs)))
    got = von_neumann_entropy(rho)
    np.testing.assert_allclose(got, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_von_neumann_entropy_pure_state_is_zero_s1_17():
    """Pure statevector has zero von Neumann entropy."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    np.testing.assert_allclose(von_neumann_entropy(psi), 0.0, atol=1e-07)

def test_qsc_r1_von_neumann_entropy_maximally_mixed_s1_18():
    """Maximally mixed d=4 density matrix has entropy log2(4)=2."""
    rho = np.eye(4, dtype=complex) / 4
    np.testing.assert_allclose(von_neumann_entropy(rho), 2.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_von_neumann_entropy_validation_s1_19():
    """Invalid density matrix raises ValueError when validate=True."""
    bad = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex)
    bad = np.array([[0.5, 0.5j], [0.5j, 0.5]], dtype=complex)
    with pytest.raises(ValueError):
        von_neumann_entropy(bad, validate=True)

def test_qsc_r1_entanglement_fidelity_identity_channel_s1_20():
    """Entanglement fidelity of identity channel on 1 qubit is 1."""
    q = cirq.LineQubit(0)
    op = cirq.I(q)
    np.testing.assert_allclose(entanglement_fidelity(op), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_entanglement_fidelity_depolarizing_channel_s1_21():
    """Entanglement fidelity of depolarizing channel with p=0.5 on 1 qubit."""
    q = cirq.LineQubit(0)
    p = 0.5
    ks = [np.sqrt(1 - p) * np.eye(2, dtype=complex), np.sqrt(p / 3) * cirq.unitary(cirq.X), np.sqrt(p / 3) * cirq.unitary(cirq.Y), np.sqrt(p / 3) * cirq.unitary(cirq.Z)]
    op = cirq.KrausChannel(ks).on(q)
    expected = sum((abs(np.trace(k)) ** 2 for k in ks)) / 4
    np.testing.assert_allclose(entanglement_fidelity(op), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_entanglement_fidelity_complex_kraus_s1_22():
    """Entanglement fidelity with complex non-Hermitian Kraus operators."""
    rng = np.random.default_rng(43)
    ks = []
    for _ in range(2):
        K = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
        ks.append(K)
    total = sum((K.conj().T @ K for K in ks))
    from scipy import linalg as sla
    inv_sqrt = sla.sqrtm(np.linalg.inv(total))
    ks = [K @ inv_sqrt for K in ks]
    check = sum((K.conj().T @ K for K in ks))
    np.testing.assert_allclose(check, np.eye(2), rtol=1e-06, atol=1e-07)
    q = cirq.LineQubit(0)
    op = cirq.KrausChannel(ks).on(q)
    expected = sum((abs(np.trace(k)) ** 2 for k in ks)) / 4
    np.testing.assert_allclose(entanglement_fidelity(op), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_entanglement_fidelity_two_qubit_channel_s1_23():
    """Entanglement fidelity of a 2-qubit channel divides by 4^2=16."""
    q0, q1 = cirq.LineQubit.range(2)
    op = cirq.IdentityGate(2).on(q0, q1)
    np.testing.assert_allclose(entanglement_fidelity(op), 1.0, rtol=1e-06, atol=1e-07)
    K = np.eye(4, dtype=complex) / 2
    op2 = cirq.KrausChannel([K]).on(q0, q1)
    expected = abs(np.trace(K)) ** 2 / 16
    np.testing.assert_allclose(entanglement_fidelity(op2), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_sqrt_psd_matrix_complex_s1_24():
    """_sqrt_positive_semidefinite_matrix returns correct square root."""
    rng = np.random.default_rng(51)
    A = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    sqrt_rho = measures._sqrt_positive_semidefinite_matrix(rho)
    np.testing.assert_allclose(sqrt_rho @ sqrt_rho, rho, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sqrt_rho, sqrt_rho.conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_r1_von_neumann_entropy_unitary_invariance_s1_25():
    """von Neumann entropy is invariant under unitary conjugation."""
    rng = np.random.default_rng(67)
    A = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    Z = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    V = Q * ph
    s_orig = von_neumann_entropy(rho)
    s_rot = von_neumann_entropy(V @ rho @ V.conj().T)
    np.testing.assert_allclose(s_orig, s_rot, rtol=1e-06, atol=1e-07)

# === Segment 2 ===
import numpy as np
import pytest
import cirq
from cirq.qis import measures
from cirq.qis.measures import entanglement_fidelity, fidelity, von_neumann_entropy

def test_qsc_r1_fidelity_density_density_complex_s2_1():
    """Fidelity between two complex mixed density matrices (Uhlmann)."""
    rng = np.random.default_rng(11)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho1 = A @ A.conj().T / np.trace(A @ A.conj().T)
    B = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho2 = B @ B.conj().T / np.trace(B @ B.conj().T)
    from scipy import linalg as sla
    r1s = sla.sqrtm(rho1)
    r2s = sla.sqrtm(rho2)
    expected = float(np.sum(sla.svdvals(r1s @ r2s)) ** 2)
    dm1 = cirq.density_matrix(rho1)
    dm2 = cirq.density_matrix(rho2)
    got = fidelity(dm1, dm2)
    np.testing.assert_allclose(got, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(got, fidelity(dm2, dm1), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(fidelity(dm1, dm1), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_fidelity_quantum_state_objects_s2_2():
    """Fidelity between QuantumState wrappers (statevector and density matrix)."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    rng = np.random.default_rng(21)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    qs_psi = cirq.quantum_state(psi, qid_shape=(2,))
    qs_rho = cirq.quantum_state(rho, qid_shape=(2,))
    expected = float(np.real(np.conjugate(psi) @ rho @ psi))
    np.testing.assert_allclose(fidelity(qs_psi, qs_rho), expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(fidelity(qs_rho, qs_psi), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_von_neumann_entropy_quantum_state_wrapper_s2_3():
    """QuantumState density matrix wrapper is unwrapped correctly."""
    rng = np.random.default_rng(37)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    qs = cirq.quantum_state(rho, qid_shape=(2,))
    eigs = np.abs(np.linalg.eigvalsh(rho))
    eigs = eigs[eigs > 1e-12]
    expected = float(-np.sum(eigs * np.log2(eigs)))
    np.testing.assert_allclose(von_neumann_entropy(qs), expected, rtol=1e-06, atol=1e-07)

# === Segment 3 ===
import numpy as np
import pytest
import cirq
from cirq.qis import measures
from cirq.qis.measures import entanglement_fidelity, fidelity, von_neumann_entropy

def _rand_density(d: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    return rho / np.trace(rho)

def _rand_state(d: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    return v / np.linalg.norm(v)

def _rand_unitary(d: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def test_qsc_r2_fidelity_complex_ndarray_statevector_vs_density_s3_1():
    psi = _rand_state(2, 7)
    rho = _rand_density(2, 11)
    expected = float(np.real(np.conjugate(psi) @ rho @ psi))
    got = fidelity(psi, rho)
    assert isinstance(got, float)
    np.testing.assert_allclose(got, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(fidelity(rho, psi), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_fidelity_complex_ndarray_statevector_vs_statevector_s3_2():
    psi = _rand_state(3, 13)
    phi = _rand_state(3, 17)
    expected = float(np.abs(np.vdot(psi, phi)) ** 2)
    got = fidelity(psi, phi)
    np.testing.assert_allclose(got, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(fidelity(psi, psi), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_fidelity_complex_ndarray_with_qid_shape_s3_3():
    rho = _rand_density(2, 29)
    sigma = _rand_density(2, 31)
    got = fidelity(rho, sigma, qid_shape=(2,))
    rho_sqrt = measures._sqrt_positive_semidefinite_matrix(rho)
    sigma_sqrt = measures._sqrt_positive_semidefinite_matrix(sigma)
    expected = float(np.sum(np.linalg.svd(sigma_sqrt @ rho_sqrt, compute_uv=False)) ** 2)
    np.testing.assert_allclose(got, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_numpy_arrays_reshape_state2_ndim_gt_2_s3_4():
    psi = _rand_state(4, 37)
    phi = _rand_state(4, 41).reshape(2, 2)
    s1, s2 = measures._numpy_arrays_to_state_vectors_or_density_matrices(psi, phi, qid_shape=None, validate=True, atol=1e-07)
    assert s1.ndim == 1 and s2.ndim == 1
    assert s1.shape == (4,) and s2.shape == (4,)
    np.testing.assert_allclose(s1, psi, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(s2, phi.reshape(-1), rtol=1e-06, atol=1e-07)

def test_qsc_r2_numpy_arrays_reshape_state2_non_square_2d_s3_5():
    psi = _rand_state(6, 43)
    phi = _rand_state(6, 47).reshape(2, 3)
    s1, s2 = measures._numpy_arrays_to_state_vectors_or_density_matrices(psi, phi, qid_shape=None, validate=True, atol=1e-07)
    assert s1.ndim == 1 and s2.ndim == 1
    assert s1.shape == (6,) and s2.shape == (6,)
    np.testing.assert_allclose(s2, phi.reshape(-1), rtol=1e-06, atol=1e-07)

def test_qsc_r2_numpy_arrays_2d_2d_different_shapes_s3_6():
    rho2 = _rand_density(2, 71)
    rho3 = _rand_density(3, 73)
    s1, s2 = measures._numpy_arrays_to_state_vectors_or_density_matrices(rho2, rho3, qid_shape=None, validate=False, atol=1e-07)
    assert s1.ndim == 1 and s2.ndim == 2
    assert s1.shape == (4,) and s2.shape == (3, 3)

def test_qsc_r2_numpy_arrays_ambiguous_2d_2d_raises_s3_7():
    rho = _rand_density(2, 89)
    sigma = _rand_density(2, 97)
    with pytest.raises(ValueError, match='ambiguous'):
        measures._numpy_arrays_to_state_vectors_or_density_matrices(rho, sigma, qid_shape=None, validate=True, atol=1e-07)

def test_qsc_r2_numpy_arrays_mismatched_dimensions_raises_s3_8():
    psi = _rand_state(2, 101)
    phi = _rand_state(3, 103)
    with pytest.raises(ValueError, match='Mismatched dimensions'):
        measures._numpy_arrays_to_state_vectors_or_density_matrices(psi, phi, qid_shape=None, validate=True, atol=1e-07)

def test_qsc_r2_numpy_arrays_invalid_qid_shape_dimension_raises_s3_9():
    psi = _rand_state(2, 107)
    phi = _rand_state(2, 109)
    with pytest.raises(ValueError, match='Invalid state dimension'):
        measures._numpy_arrays_to_state_vectors_or_density_matrices(psi, phi, qid_shape=(3,), validate=True, atol=1e-07)

def test_qsc_r2_fidelity_state_vectors_or_density_matrices_invalid_ndim_s3_10():
    a = np.zeros((2, 2, 2), dtype=complex)
    b = np.zeros((2, 2, 2), dtype=complex)
    with pytest.raises(ValueError, match='one- or two-dimensional'):
        measures._fidelity_state_vectors_or_density_matrices(a, b)

def test_qsc_r2_fidelity_int_states_s3_11():
    assert fidelity(0, 0) == 1.0
    assert fidelity(0, 1) == 0.0
    assert fidelity(3, 3, qid_shape=(2, 2)) == 1.0
    with pytest.raises(ValueError, match='non-negative'):
        fidelity(-1, 0)
    with pytest.raises(ValueError, match='Invalid state for given qid shape'):
        fidelity(4, 0, qid_shape=(2, 2))

def test_qsc_r2_fidelity_product_states_s3_12():
    q0, q1 = cirq.LineQubit.range(2)
    s1 = cirq.KET_PLUS(q0) * cirq.KET_ZERO(q1)
    s2 = cirq.KET_PLUS(q0) * cirq.KET_ONE(q1)
    np.testing.assert_allclose(fidelity(s1, s2), 0.0, atol=1e-07)
    np.testing.assert_allclose(fidelity(s1, s1), 1.0, atol=1e-07)
    s3 = cirq.KET_ZERO(q0)
    with pytest.raises(ValueError, match='Mismatched number of qubits'):
        fidelity(s1, s3)

def test_qsc_r2_fidelity_product_state_invalid_qid_shape_s3_13():
    q0 = cirq.LineQubit(0)
    s = cirq.KET_ZERO(q0)
    with pytest.raises(ValueError, match='Invalid state for given qid shape'):
        fidelity(s, s, qid_shape=(3,))

def test_qsc_r2_fidelity_unitary_invariance_s3_14():
    psi = _rand_state(3, 131)
    phi = _rand_state(3, 137)
    U = _rand_unitary(3, 139)
    f0 = fidelity(psi, phi)
    f1 = fidelity(U @ psi, U @ phi)
    np.testing.assert_allclose(f0, f1, rtol=1e-06, atol=1e-07)

def test_qsc_r2_von_neumann_entropy_pure_and_mixed_s3_15():
    psi = _rand_state(3, 149)
    np.testing.assert_allclose(von_neumann_entropy(psi), 0.0, atol=1e-07)
    rho_mm = np.eye(2, dtype=complex) / 2
    np.testing.assert_allclose(von_neumann_entropy(rho_mm), 1.0, rtol=1e-06, atol=1e-07)
    rho = _rand_density(3, 151)
    eigs = np.linalg.eigvalsh(rho)
    expected = float(-np.sum(eigs * np.log2(np.clip(eigs, 1e-15, None))))
    np.testing.assert_allclose(von_neumann_entropy(rho), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_von_neumann_entropy_unitary_invariance_s3_16():
    rho = _rand_density(3, 157)
    U = _rand_unitary(3, 163)
    rho2 = U @ rho @ U.conj().T
    np.testing.assert_allclose(von_neumann_entropy(rho), von_neumann_entropy(rho2), rtol=1e-06, atol=1e-07)

def test_qsc_r2_entanglement_fidelity_identity_and_unitary_s3_17():
    q = cirq.LineQubit(0)
    np.testing.assert_allclose(entanglement_fidelity(cirq.I(q)), 1.0, rtol=1e-06, atol=1e-07)
    U = _rand_unitary(2, 167)
    expected = float(np.abs(np.trace(U)) ** 2 / 4)
    np.testing.assert_allclose(entanglement_fidelity(cirq.MatrixGate(U).on(q)), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_sqrt_psd_matrix_properties_s3_18():
    rho = _rand_density(3, 173)
    sq = measures._sqrt_positive_semidefinite_matrix(rho)
    np.testing.assert_allclose(sq @ sq, rho, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sq, sq.conj().T, rtol=1e-06, atol=1e-07)

# === Segment 4 ===
import numpy as np
import pytest
import cirq
from cirq.qis import measures
from cirq.qis.measures import entanglement_fidelity, fidelity, von_neumann_entropy

def _rand_density_s4(d: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    return rho / np.trace(rho)

def _rand_state_s4(d: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d) + 1j * rng.normal(size=d)
    return v / np.linalg.norm(v)

def _rand_unitary_s4(d: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def test_qsc_r2_fidelity_complex_ndarray_density_vs_density_s4_1():
    rho = _rand_density_s4(2, 19)
    sigma = _rand_density_s4(2, 23)
    rho_sqrt = measures._sqrt_positive_semidefinite_matrix(rho)
    sigma_sqrt = measures._sqrt_positive_semidefinite_matrix(sigma)
    expected = float(np.sum(np.linalg.svd(sigma_sqrt @ rho_sqrt, compute_uv=False)) ** 2)
    got = fidelity(rho, sigma, qid_shape=(2,))
    np.testing.assert_allclose(got, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(fidelity(sigma, rho, qid_shape=(2,)), expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(fidelity(rho, rho, qid_shape=(2,)), 1.0, rtol=1e-06, atol=1e-07)
