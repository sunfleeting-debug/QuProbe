# Copyright 2019 The Cirq Developers
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Deterministic unit tests for ``cirq.qis.measures``.

All public symbols are imported from the real installed package
``cirq.qis.measures`` -- never from ``target_source_readonly``.
"""

import numpy as np
import pytest

import cirq
from cirq.qis import measures
from cirq.qis.measures import (
    entanglement_fidelity,
    fidelity,
    von_neumann_entropy,
)


# ---------------------------------------------------------------------------
# Small helpers / fixtures
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# Module surface
# ---------------------------------------------------------------------------


def test_module_exports_callables():
    assert callable(measures.fidelity)
    assert callable(measures.von_neumann_entropy)
    assert callable(measures.entanglement_fidelity)


def test_private_helpers_present():
    for name in (
        '_sqrt_positive_semidefinite_matrix',
        '_validate_int_state',
        '_validate_product_state',
        '_numpy_arrays_to_state_vectors_or_density_matrices',
        '_fidelity_state_vectors_or_density_matrices',
    ):
        assert hasattr(measures, name)


# ---------------------------------------------------------------------------
# _sqrt_positive_semidefinite_matrix
# ---------------------------------------------------------------------------


def test_sqrt_psd_identity():
    out = measures._sqrt_positive_semidefinite_matrix(np.eye(3))
    np.testing.assert_allclose(out, np.eye(3), atol=1e-9)


def test_sqrt_psd_diagonal():
    mat = np.diag([4.0, 9.0, 16.0])
    out = measures._sqrt_positive_semidefinite_matrix(mat)
    np.testing.assert_allclose(out, np.diag([2.0, 3.0, 4.0]), atol=1e-9)


def test_sqrt_psd_squares_back_to_original():
    rng = np.random.default_rng(1234)
    a = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
    mat = a @ a.conj().T  # positive semidefinite
    root = measures._sqrt_positive_semidefinite_matrix(mat)
    np.testing.assert_allclose(root @ root, mat, atol=1e-8)


def test_sqrt_psd_hermitian_output():
    mat = np.array([[2.0, 1.0j], [-1.0j, 2.0]])
    root = measures._sqrt_positive_semidefinite_matrix(mat)
    np.testing.assert_allclose(root, root.conj().T, atol=1e-9)


# ---------------------------------------------------------------------------
# _validate_int_state
# ---------------------------------------------------------------------------


def test_validate_int_state_ok():
    measures._validate_int_state(0, None)
    measures._validate_int_state(3, (2, 2))
    measures._validate_int_state(0, (2, 2))


def test_validate_int_state_negative_raises():
    with pytest.raises(ValueError, match='must be non-negative'):
        measures._validate_int_state(-1, None)


def test_validate_int_state_out_of_range_raises():
    with pytest.raises(ValueError, match='maximum computational basis state'):
        measures._validate_int_state(4, (2, 2))


# ---------------------------------------------------------------------------
# fidelity: two ints
# ---------------------------------------------------------------------------


def test_fidelity_two_ints_equal():
    assert fidelity(2, 2) == 1.0


def test_fidelity_two_ints_different():
    assert fidelity(0, 1) == 0.0


def test_fidelity_two_ints_returns_float():
    assert isinstance(fidelity(1, 1), float)


def test_fidelity_two_ints_clamps_with_qid_shape():
    assert fidelity(3, 3, qid_shape=(2, 2)) == 1.0


def test_fidelity_two_ints_negative_raises():
    with pytest.raises(ValueError, match='must be non-negative'):
        fidelity(-1, 0)


def test_fidelity_two_ints_out_of_range_with_shape_raises():
    with pytest.raises(ValueError, match='maximum computational basis state'):
        fidelity(0, 4, qid_shape=(2, 2))


def test_fidelity_two_ints_validate_false_skips_range_check():
    assert fidelity(5, 5, validate=False) == 1.0
    assert fidelity(-1, 0, validate=False) == 0.0


# ---------------------------------------------------------------------------
# fidelity: two ProductStates
# ---------------------------------------------------------------------------


def test_product_state_identical(q0, q1):
    ps = cirq.ProductState({q0: cirq.KET_ZERO, q1: cirq.KET_ONE})
    assert fidelity(ps, ps) == pytest.approx(1.0)


def test_product_state_orthogonal(q0, q1):
    a = cirq.ProductState({q0: cirq.KET_ZERO, q1: cirq.KET_ONE})
    b = cirq.ProductState({q0: cirq.KET_ZERO, q1: cirq.KET_ZERO})
    assert fidelity(a, b) == pytest.approx(0.0)


def test_product_state_partial_overlap(q0, q1):
    a = cirq.ProductState({q0: cirq.KET_ZERO, q1: cirq.KET_ZERO})
    b = cirq.ProductState({q0: cirq.KET_PLUS, q1: cirq.KET_ZERO})
    assert fidelity(a, b) == pytest.approx(0.5)
    assert fidelity(b, a) == pytest.approx(0.5)


def test_product_state_symmetric(q0, q1):
    a = cirq.ProductState({q0: cirq.KET_PLUS, q1: cirq.KET_MINUS})
    b = cirq.ProductState({q0: cirq.KET_ZERO, q1: cirq.KET_ONE})
    assert fidelity(a, b) == pytest.approx(fidelity(b, a))


def test_product_state_mismatched_lengths_raises(q0, q1):
    a = cirq.ProductState({q0: cirq.KET_ZERO, q1: cirq.KET_ZERO})
    b = cirq.ProductState({q0: cirq.KET_ZERO})
    with pytest.raises(ValueError, match='Mismatched number of qubits'):
        fidelity(a, b)


def test_product_state_qid_shape_mismatch_raises(q0, q1):
    a = cirq.ProductState({q0: cirq.KET_ZERO, q1: cirq.KET_ZERO})
    with pytest.raises(ValueError, match='Invalid state for given qid shape'):
        fidelity(a, a, qid_shape=(2, 2, 2))


def test_product_state_validate_false_skips_shape(q0, q1):
    a = cirq.ProductState({q0: cirq.KET_ZERO, q1: cirq.KET_ZERO})
    assert fidelity(a, a, qid_shape=(3, 3), validate=False) == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# fidelity: numpy arrays
# ---------------------------------------------------------------------------


def test_fidelity_state_vector_same():
    assert fidelity(_ket0(), _ket0()) == pytest.approx(1.0)


def test_fidelity_state_vector_orthogonal():
    assert fidelity(_ket0(), _ket1()) == pytest.approx(0.0)


def test_fidelity_state_vector_plus():
    assert fidelity(_ket0(), _plus()) == pytest.approx(0.5)


def test_fidelity_global_phase_invariant():
    a = _ket0()
    b = np.exp(1j * 0.7) * _ket0()
    assert fidelity(a, b) == pytest.approx(1.0)


def test_fidelity_state_vector_and_density_matrix():
    sv = _plus()
    dm = _dm(sv)
    assert fidelity(sv, dm) == pytest.approx(1.0)
    assert fidelity(dm, sv) == pytest.approx(1.0)


def test_fidelity_two_density_matrices_with_shape():
    dm = _dm(_plus())
    assert fidelity(dm, dm, qid_shape=(2,)) == pytest.approx(1.0)


def test_fidelity_density_matrices_orthogonal_with_shape():
    # Pure states have singular density matrices; use full-rank commuting
    # mixed states to avoid linalg.sqrtm's singular-matrix warning while still
    # exercising the density-matrix/density-matrix branch.
    rho = np.diag([0.6, 0.4]).astype(np.complex128)
    sigma = np.diag([0.4, 0.6]).astype(np.complex128)
    expected = (np.sqrt(0.6 * 0.4) + np.sqrt(0.4 * 0.6)) ** 2
    assert fidelity(rho, sigma, qid_shape=(2,)) == pytest.approx(expected)


def test_fidelity_ambiguous_square_arrays_raises():
    t = np.zeros((2, 2), dtype=np.complex128)
    t[0, 0] = 1.0
    with pytest.raises(ValueError, match='ambiguous'):
        fidelity(t, t)


def test_fidelity_state_tensor_with_qid_shape():
    t = np.zeros((2, 2), dtype=np.complex128)
    t[0, 0] = 1.0
    assert fidelity(t, t, qid_shape=(2, 2)) == pytest.approx(1.0)


def test_fidelity_dimension_mismatch_raises():
    with pytest.raises(ValueError, match='Mismatched dimensions'):
        fidelity(_ket0(), np.array([1.0, 0.0, 0.0], dtype=np.complex128))


def test_fidelity_qid_shape_dimension_mismatch_raises():
    with pytest.raises(ValueError, match='Invalid state dimension for given qid shape'):
        fidelity(_ket0(), _ket0(), qid_shape=(3,))


def test_fidelity_validate_false_skips_checks():
    # Non-normalized inputs are allowed when validation is disabled.
    out = fidelity(
        np.array([2.0, 0.0], dtype=np.complex128),
        np.array([3.0, 0.0], dtype=np.complex128),
        validate=False,
    )
    assert out == pytest.approx((2.0 * 3.0) ** 2)


def test_fidelity_non_complex_arrays_use_general_path():
    # Real-valued arrays are not caught by the complex-ndarray branch; the
    # general QuantumState machinery handles them.
    assert fidelity(np.array([1.0, 0.0]), np.array([1.0, 0.0])) == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# fidelity: general machinery / QuantumState
# ---------------------------------------------------------------------------


def test_fidelity_quantum_state_objects():
    a = cirq.quantum_state(_ket0(), qid_shape=(2,))
    b = cirq.quantum_state(_ket1(), qid_shape=(2,))
    assert fidelity(a, a) == pytest.approx(1.0)
    assert fidelity(a, b) == pytest.approx(0.0)


def test_fidelity_infers_qid_shape_for_non_arrays():
    # Not numpy arrays -> general branch; qid_shape inferred.
    a = cirq.quantum_state(_ket0(), qid_shape=(2,))
    assert fidelity(a, _ket0()) == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# _fidelity_state_vectors_or_density_matrices directly
# ---------------------------------------------------------------------------


def test_fidelity_helper_vector_vector():
    out = measures._fidelity_state_vectors_or_density_matrices(_ket0(), _plus())
    assert out == pytest.approx(0.5)


def test_fidelity_helper_vector_matrix():
    out = measures._fidelity_state_vectors_or_density_matrices(_plus(), _dm(_plus()))
    assert out == pytest.approx(1.0)


def test_fidelity_helper_matrix_vector():
    out = measures._fidelity_state_vectors_or_density_matrices(_dm(_plus()), _plus())
    assert out == pytest.approx(1.0)


def test_fidelity_helper_matrix_matrix():
    out = measures._fidelity_state_vectors_or_density_matrices(_dm(_plus()), _dm(_plus()))
    assert out == pytest.approx(1.0)


def test_fidelity_helper_returns_float_like():
    out = measures._fidelity_state_vectors_or_density_matrices(_ket0(), _ket1())
    assert float(out) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# _numpy_arrays_to_state_vectors_or_density_matrices
# ---------------------------------------------------------------------------


def test_numpy_arrays_helper_identity():
    a = _ket0()
    b = _ket1()
    out_a, out_b = measures._numpy_arrays_to_state_vectors_or_density_matrices(
        a, b, qid_shape=None, validate=True, atol=1e-7
    )
    np.testing.assert_allclose(out_a, a)
    np.testing.assert_allclose(out_b, b)


def test_numpy_arrays_helper_state_tensor_reshaped():
    t = np.zeros((2, 2), dtype=np.complex128)
    t[0, 0] = 1.0
    out_a, out_b = measures._numpy_arrays_to_state_vectors_or_density_matrices(
        t, t, qid_shape=(2, 2), validate=True, atol=1e-7
    )
    assert out_a.ndim == 1
    assert out_b.ndim == 1
    assert out_a.shape == (4,)


def test_numpy_arrays_helper_mismatch_raises():
    with pytest.raises(ValueError, match='Mismatched dimensions'):
        measures._numpy_arrays_to_state_vectors_or_density_matrices(
            _ket0(), np.array([1.0, 0.0, 0.0], dtype=np.complex128), None, True, 1e-7
        )


# ---------------------------------------------------------------------------
# von_neumann_entropy
# ---------------------------------------------------------------------------


def test_vne_pure_density_matrix_is_zero():
    assert von_neumann_entropy(_dm(_ket0())) == pytest.approx(0.0)


def test_vne_maximally_mixed_is_one_bit():
    rho = np.eye(2, dtype=np.complex128) / 2
    assert von_neumann_entropy(rho) == pytest.approx(1.0)


def test_vne_two_qubit_maximally_mixed_is_two_bits():
    rho = np.eye(4, dtype=np.complex128) / 4
    assert von_neumann_entropy(rho, qid_shape=(2, 2)) == pytest.approx(2.0)


def test_vne_bell_state_full_system_is_pure():
    # |phi+> = (|00> + |11>) / sqrt(2) is a *pure* two-qubit state: entropy 0.
    bell = _dm(np.array([1.0, 0.0, 0.0, 1.0], dtype=np.complex128) / np.sqrt(2))
    assert von_neumann_entropy(bell, qid_shape=(2, 2)) == pytest.approx(0.0)


def test_vne_classical_mixture_of_two_product_states_is_one_bit():
    a = np.outer([1, 0, 0, 0], [1, 0, 0, 0])
    b = np.outer([0, 0, 0, 1], [0, 0, 0, 1])
    dm = (0.5 * (a + b)).astype(np.complex128)
    assert von_neumann_entropy(dm, qid_shape=(2, 2)) == pytest.approx(1.0)


def test_vne_pure_state_vector_is_zero():
    assert von_neumann_entropy(_ket0()) == pytest.approx(0.0)


def test_vne_quantum_state_density_matrix():
    qs = cirq.quantum_state(np.eye(2, dtype=np.complex128) / 2, qid_shape=(2,))
    assert von_neumann_entropy(qs) == pytest.approx(1.0)


def test_vne_returns_nonnegative():
    rho = np.array([[0.75, 0.0], [0.0, 0.25]], dtype=np.complex128)
    assert von_neumann_entropy(rho) >= 0.0


def test_vne_invalid_density_matrix_raises():
    bad = np.array([[0.5, 0.0], [0.0, 0.9]], dtype=np.complex128)
    with pytest.raises(ValueError):
        von_neumann_entropy(bad)


def test_vne_validate_false_skips_checks():
    # Not trace-normalized, but validation disabled -> relies on raw eigs.
    rho = np.array([[0.5, 0.0], [0.0, 0.5]], dtype=np.complex128)
    assert von_neumann_entropy(rho, validate=False) == pytest.approx(1.0)


def test_vne_pure_state_vector_validate_false():
    assert von_neumann_entropy(_ket0(), validate=False) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# entanglement_fidelity
# ---------------------------------------------------------------------------


def test_entanglement_fidelity_identity(q0):
    assert entanglement_fidelity(cirq.I(q0)) == pytest.approx(1.0)


def test_entanglement_fidelity_two_qubit_identity(q0, q1):
    assert entanglement_fidelity(cirq.IdentityGate(2).on(q0, q1)) == pytest.approx(1.0)


def test_entanglement_fidelity_bit_flip(q0):
    # Bit-flip channel has a single Kraus operator X with trace 0.
    assert entanglement_fidelity(cirq.bit_flip(1.0)(q0)) == pytest.approx(0.0)


def test_entanglement_fidelity_depolarizing_is_closed_form(q0):
    # Depolarizing channel: (1 - p) rho + p I / 2.  Entanglement fidelity is
    # (1 - p) * |tr(I)|^2 / 4 = 1 - p (the non-identity Kraus ops are traceless).
    for p in (0.0, 0.3, 0.5, 1.0):
        assert entanglement_fidelity(cirq.depolarize(p)(q0)) == pytest.approx(1 - p)


def test_entanglement_fidelity_is_a_float(q0):
    assert isinstance(entanglement_fidelity(cirq.I(q0)), float)


def test_entanglement_fidelity_bounded(q0):
    for p in (0.0, 0.25, 0.5, 0.75, 1.0):
        fe = entanglement_fidelity(cirq.bit_flip(p)(q0))
        assert 0.0 <= fe <= 1.0


# ---------------------------------------------------------------------------
# Cross-function invariants
# ---------------------------------------------------------------------------


def test_fidelity_of_pure_state_equals_fidelity_with_dm():
    sv = _plus()
    assert fidelity(sv, sv) == pytest.approx(fidelity(_dm(sv), sv, qid_shape=(2,)))


def test_fidelity_self_is_one_for_random_pure_state():
    rng = np.random.default_rng(7)
    v = rng.standard_normal(4) + 1j * rng.standard_normal(4)
    v = v / np.linalg.norm(v)
    assert fidelity(v, v) == pytest.approx(1.0)


def test_fidelity_symmetric_for_density_matrices():
    rho = _dm(_plus())
    sigma = np.eye(2, dtype=np.complex128) / 2
    assert fidelity(rho, sigma, qid_shape=(2,)) == pytest.approx(
        fidelity(sigma, rho, qid_shape=(2,))
    )


# ---------------------------------------------------------------------------
# fidelity: remaining conversion branches (refinement)
# ---------------------------------------------------------------------------


def test_fidelity_state_tensor_vs_density_matrix():
    t = np.zeros((2, 2), dtype=np.complex128)
    t[0, 0] = 1.0
    dm4 = np.zeros((4, 4), dtype=np.complex128)
    dm4[0, 0] = 1.0
    # (2, 2) tensor vs (4, 4) density matrix: tensor is reshaped.
    assert fidelity(t, dm4) == pytest.approx(1.0)
    assert fidelity(dm4, t) == pytest.approx(1.0)


def test_fidelity_state_tensor_vs_state_vector():
    t = np.zeros((2, 2), dtype=np.complex128)
    t[0, 0] = 1.0
    v = np.zeros(4, dtype=np.complex128)
    v[0] = 1.0
    assert fidelity(t, v) == pytest.approx(1.0)
    assert fidelity(v, t) == pytest.approx(1.0)


def test_fidelity_density_matrix_wrappers():
    rho = cirq.density_matrix(np.diag([0.6, 0.4]).astype(np.complex128))
    sigma = cirq.density_matrix(np.diag([0.4, 0.6]).astype(np.complex128))
    assert isinstance(rho, cirq.QuantumState)
    expected = (np.sqrt(0.6 * 0.4) + np.sqrt(0.4 * 0.6)) ** 2
    assert fidelity(rho, sigma) == pytest.approx(expected)


def test_fidelity_complex_ndarray_branch_returns_float():
    out = fidelity(_ket0(), _plus())
    assert isinstance(out, float)


def test_numpy_arrays_helper_no_validate_mismatch():
    # With validate disabled the dimension mismatch is not checked.
    a, b = measures._numpy_arrays_to_state_vectors_or_density_matrices(
        _ket0(), np.array([1.0, 0.0, 0.0], dtype=np.complex128), None, False, 1e-7
    )
    assert a.shape == (2,)
    assert b.shape == (3,)


def test_numpy_arrays_helper_qid_shape_dim_mismatch_raises():
    with pytest.raises(ValueError, match='Invalid state dimension for given qid shape'):
        measures._numpy_arrays_to_state_vectors_or_density_matrices(
            _ket0(), _ket0(), (3,), True, 1e-7
        )


# ---------------------------------------------------------------------------
# von_neumann_entropy: more edge cases (refinement)
# ---------------------------------------------------------------------------


def test_vne_qid_shape_dimension_mismatch_raises():
    rho = np.eye(2, dtype=np.complex128) / 2
    with pytest.raises(ValueError):
        von_neumann_entropy(rho, qid_shape=(2, 2))


def test_vne_matches_explicit_formula():
    # Binary entropy of the eigenvalue p.
    p = 0.25
    rho = np.diag([p, 1 - p]).astype(np.complex128)
    expected = -(p * np.log2(p) + (1 - p) * np.log2(1 - p))
    assert von_neumann_entropy(rho) == pytest.approx(expected)


def test_vne_state_vector_with_qid_shape():
    bell = np.array([1.0, 0.0, 0.0, 1.0], dtype=np.complex128) / np.sqrt(2)
    assert von_neumann_entropy(bell, qid_shape=(2, 2)) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# entanglement_fidelity: more edge cases (refinement)
# ---------------------------------------------------------------------------


def test_entanglement_fidelity_identity_channel_object(q0):
    channel = cirq.KrausChannel.from_channel(cirq.I(q0))
    assert entanglement_fidelity(channel) == pytest.approx(1.0)


def test_entanglement_fidelity_zero_channel(q0):
    # The fully depolarizing channel has entanglement fidelity 0.
    assert entanglement_fidelity(cirq.depolarize(1.0)(q0)) == pytest.approx(0.0)


def test_entanglement_fidelity_amplitude_damping(q0):
    gamma = 0.2
    # Single Kraus K0 = [[1, 0], [0, sqrt(1 - gamma)]] has trace 1 + sqrt(1-g).
    expected = (1 + np.sqrt(1 - gamma)) ** 2 / 4
    fe = entanglement_fidelity(cirq.amplitude_damp(gamma)(q0))
    assert fe == pytest.approx(expected)


# ---------------------------------------------------------------------------
# Property / invariant tests (final refinement)
# ---------------------------------------------------------------------------


def test_fidelity_infer_qid_shape_failure_raises():
    with pytest.raises(ValueError, match='Failed to infer the qid shape'):
        fidelity([1, 0], [1, 0])


def test_fidelity_pure_vs_maximally_mixed_is_half():
    sv = _ket0()
    mixed = np.eye(2, dtype=np.complex128) / 2
    assert fidelity(sv, mixed) == pytest.approx(0.5)
    # Full-rank mixed state vs maximally mixed (commuting) state.
    rho = np.diag([0.9, 0.1]).astype(np.complex128)
    expected = (np.sqrt(0.9 * 0.5) + np.sqrt(0.1 * 0.5)) ** 2
    assert fidelity(rho, mixed, qid_shape=(2,)) == pytest.approx(expected)


def test_fidelity_is_bounded_unit_interval():
    rng = np.random.default_rng(2024)
    for _ in range(10):
        a = rng.standard_normal(4) + 1j * rng.standard_normal(4)
        b = rng.standard_normal(4) + 1j * rng.standard_normal(4)
        a = a / np.linalg.norm(a)
        b = b / np.linalg.norm(b)
        f = fidelity(a, b)
        assert 0.0 - 1e-9 <= f <= 1.0 + 1e-9


def test_fidelity_self_random_mixed_state_is_one():
    rng = np.random.default_rng(99)
    m = rng.standard_normal((3, 3)) + 1j * rng.standard_normal((3, 3))
    rho = m @ m.conj().T
    rho = rho / np.trace(rho)
    assert fidelity(rho, rho, qid_shape=(3,)) == pytest.approx(1.0)


def test_fidelity_matches_inner_product_squared_for_pure_states():
    rng = np.random.default_rng(5)
    a = rng.standard_normal(3) + 1j * rng.standard_normal(3)
    b = rng.standard_normal(3) + 1j * rng.standard_normal(3)
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    expected = np.abs(np.vdot(a, b)) ** 2
    assert fidelity(a, b) == pytest.approx(expected)


def test_vne_of_pure_density_matrix_from_many_qubits():
    v = np.zeros(8, dtype=np.complex128)
    v[0] = 1.0
    assert von_neumann_entropy(_dm(v)) == pytest.approx(0.0)


def test_vne_maximally_mixed_three_level_is_log2_3():
    rho = np.eye(3, dtype=np.complex128) / 3
    assert von_neumann_entropy(rho, qid_shape=(3,)) == pytest.approx(np.log2(3))


def test_entanglement_fidelity_two_qubit_unitary(q0, q1):
    gate = cirq.MatrixGate(np.eye(4))
    op = gate.on(q0, q1)
    assert entanglement_fidelity(op) == pytest.approx(1.0)


def test_entanglement_fidelity_swap_gate_two_qubits(q0, q1):
    # SWAP is unitary; its single Kraus operator has trace tr(SWAP) = 4 (2 fixed
    # points for a 2-qubit SWAP: |00> and |11> -> eigenvalue 1; |01>,|10> -> 1).
    op = cirq.SWAP(q0, q1)
    # For qubits num_qubits=2, so denominator is 4**2 = 16.
    expected = (np.abs(np.trace(cirq.unitary(op))) ** 2) / 16
    assert entanglement_fidelity(op) == pytest.approx(expected)
