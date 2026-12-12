# Copyright 2024 The Cirq Developers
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

"""Deterministic pytest suite for ``cirq.qis.measures``."""

import numpy as np
import pytest

import cirq
import cirq.qis.measures as measures

# Fixed seed for any randomness (kept deterministic).
RNG = np.random.default_rng(1234)


# ---------------------------------------------------------------------------
# Helper builders
# ---------------------------------------------------------------------------

def _rand_pure_state(dim, rng):
    v = rng.normal(size=dim) + 1j * rng.normal(size=dim)
    return v / np.linalg.norm(v)


def _rand_density_matrix(dim, rng):
    m = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    rho = m @ m.conj().T
    return rho / np.trace(rho)


# ---------------------------------------------------------------------------
# _validate_int_state / _validate_product_state
# ---------------------------------------------------------------------------

def test_validate_int_state_accepts_valid():
    assert measures._validate_int_state(0, None) is None
    assert measures._validate_int_state(5, None) is None
    assert measures._validate_int_state(3, (2, 2)) is None


def test_validate_int_state_negative_raises():
    with pytest.raises(ValueError, match='must be non-negative'):
        measures._validate_int_state(-1, None)


def test_validate_int_state_out_of_range_raises():
    with pytest.raises(ValueError, match='maximum computational basis state'):
        measures._validate_int_state(4, (2, 2))


def test_validate_product_state_ok():
    ps = cirq.ProductState({0: cirq.KET_PLUS, 1: cirq.KET_PLUS})
    assert measures._validate_product_state(ps, None) is None
    assert measures._validate_product_state(ps, (2, 2)) is None


def test_validate_product_state_mismatch_raises():
    ps = cirq.ProductState({0: cirq.KET_PLUS})
    with pytest.raises(ValueError, match='Specified shape'):
        measures._validate_product_state(ps, (3,))


# ---------------------------------------------------------------------------
# fidelity: int / int branch
# ---------------------------------------------------------------------------

def test_fidelity_ints_equal():
    assert measures.fidelity(0, 0) == 1.0
    assert isinstance(measures.fidelity(0, 0), float)


def test_fidelity_ints_unequal():
    assert measures.fidelity(0, 1) == 0.0


def test_fidelity_ints_with_qid_shape():
    assert measures.fidelity(3, 3, qid_shape=(2, 2)) == 1.0


@pytest.mark.parametrize('s1,s2', [(-1, 0), (0, -5)])
def test_fidelity_ints_negative_raises(s1, s2):
    with pytest.raises(ValueError, match='non-negative'):
        measures.fidelity(s1, s2)


def test_fidelity_ints_out_of_range_raises():
    with pytest.raises(ValueError, match='maximum computational basis state'):
        measures.fidelity(4, 4, qid_shape=(2, 2))


def test_fidelity_ints_skip_validation():
    # validate=False bypasses the range check.
    assert measures.fidelity(10, 10, qid_shape=(2,), validate=False) == 1.0


# ---------------------------------------------------------------------------
# fidelity: ProductState / ProductState branch
# ---------------------------------------------------------------------------

def test_fidelity_product_states_equal():
    ps = cirq.ProductState({0: cirq.KET_PLUS, 1: cirq.KET_PLUS})
    assert measures.fidelity(ps, ps) == pytest.approx(1.0)


def test_fidelity_product_states_orthogonal():
    ps0 = cirq.ProductState({0: cirq.KET_ZERO, 1: cirq.KET_ZERO})
    ps1 = cirq.ProductState({0: cirq.KET_ONE, 1: cirq.KET_ONE})
    assert measures.fidelity(ps0, ps1) == pytest.approx(0.0)


def test_fidelity_product_states_partial():
    ps_a = cirq.ProductState({0: cirq.KET_PLUS, 1: cirq.KET_ZERO})
    ps_b = cirq.ProductState({0: cirq.KET_ZERO, 1: cirq.KET_ZERO})
    # Per-qubit overlaps multiply: (1/sqrt2) * 1, then squared -> 1/2.
    assert measures.fidelity(ps_a, ps_b) == pytest.approx(0.5)


def test_fidelity_product_states_disjoint_support():
    ps_a = cirq.ProductState({0: cirq.KET_ZERO, 1: cirq.KET_ZERO})
    ps_b = cirq.ProductState({0: cirq.KET_ZERO, 1: cirq.KET_ONE})
    # One qubit is orthogonal -> total overlap zero.
    assert measures.fidelity(ps_a, ps_b) == pytest.approx(0.0)


def test_fidelity_product_states_length_mismatch_raises():
    ps2 = cirq.ProductState({0: cirq.KET_PLUS, 1: cirq.KET_PLUS})
    ps1 = cirq.ProductState({0: cirq.KET_PLUS})
    with pytest.raises(ValueError, match='Mismatched number of qubits'):
        measures.fidelity(ps1, ps2)


def test_fidelity_product_states_shape_mismatch_raises():
    ps = cirq.ProductState({0: cirq.KET_PLUS})
    with pytest.raises(ValueError, match='Specified shape'):
        measures.fidelity(ps, ps, qid_shape=(3,))


# ---------------------------------------------------------------------------
# fidelity: numpy array branch
# ---------------------------------------------------------------------------

def test_fidelity_state_vectors_same():
    a = np.array([1, 0], dtype=complex)
    assert measures.fidelity(a, a) == pytest.approx(1.0)


def test_fidelity_state_vectors_orthogonal():
    a = np.array([1, 0], dtype=complex)
    b = np.array([0, 1], dtype=complex)
    assert measures.fidelity(a, b) == pytest.approx(0.0)


def test_fidelity_state_vectors_superposition():
    a = np.array([1, 0], dtype=complex)
    b = np.array([1, 1], dtype=complex) / np.sqrt(2)
    assert measures.fidelity(a, b) == pytest.approx(0.5)


def test_fidelity_density_matrices_maximally_mixed():
    rho = np.eye(4, dtype=complex) / 4
    assert measures.fidelity(rho, rho, qid_shape=(2, 2)) == pytest.approx(1.0)


def test_fidelity_density_matrices_orthogonal():
    rho = np.diag([1.0, 0.0]).astype(complex)
    sigma = np.diag([0.0, 1.0]).astype(complex)
    assert measures.fidelity(rho, sigma, qid_shape=(2,)) == pytest.approx(0.0)


def test_fidelity_vector_vs_density_matrix():
    v = np.array([1, 0], dtype=complex)
    rho = np.diag([1.0, 0.0]).astype(complex)
    # dim 2 vector and 2x2 density matrix -> both index 1D vs 2D with same dim
    assert measures.fidelity(v, rho) == pytest.approx(1.0)
    assert measures.fidelity(rho, v) == pytest.approx(1.0)


def test_fidelity_vector_vs_density_matrix_mixed():
    v = np.array([1, 1], dtype=complex) / np.sqrt(2)
    rho = np.diag([1.0, 0.0]).astype(complex)
    assert measures.fidelity(v, rho) == pytest.approx(0.5)


def test_fidelity_ambiguous_shape_raises():
    m = np.eye(2, dtype=complex) / 2
    with pytest.raises(ValueError, match='ambiguous'):
        measures.fidelity(m, m)


def test_fidelity_state_tensor_via_qid_shape():
    t = np.eye(2, dtype=complex) / np.sqrt(2)
    # qid_shape (2,2) means 2x2 is a state tensor that reshapes to a vector.
    assert measures.fidelity(t, t, qid_shape=(2, 2)) == pytest.approx(1.0)


def test_fidelity_state_tensor_vs_density_matrix():
    tensor = np.zeros((2, 2), dtype=complex)
    tensor[0, 0] = 1
    dm = np.zeros((4, 4), dtype=complex)
    dm[0, 0] = 1
    # 2x2 (tensor) vs 4x4 (density matrix)
    assert measures.fidelity(tensor, dm) == pytest.approx(1.0)
    assert measures.fidelity(dm, tensor) == pytest.approx(1.0)


def test_fidelity_ndim_greater_than_two_reshaped():
    t = np.zeros((2, 2, 2), dtype=complex)
    t[0, 0, 0] = 1
    assert measures.fidelity(t, t.copy(), qid_shape=(2, 2, 2)) == pytest.approx(1.0)


def test_fidelity_mismatched_dimensions_raises():
    a = np.array([1, 0, 0], dtype=complex)
    b = np.array([1, 0], dtype=complex)
    with pytest.raises(ValueError, match='Mismatched dimensions'):
        measures.fidelity(a, b)


def test_fidelity_invalid_dimension_for_qid_shape_raises():
    a = np.array([1, 0], dtype=complex)
    with pytest.raises(ValueError, match='Invalid state dimension'):
        measures.fidelity(a, a, qid_shape=(2, 2))


def test_fidelity_invalid_state_vector_raises():
    a = np.array([1, 1], dtype=complex)
    with pytest.raises(ValueError):
        measures.fidelity(a, a)


def test_fidelity_skip_validation_on_invalid_state():
    a = np.array([1, 1], dtype=complex)
    # with validate False, no normalization check occurs.
    assert measures.fidelity(a, a, validate=False) == pytest.approx(4.0)


def test_fidelity_non_complex_arrays_use_quantum_state_machinery():
    a = [1, 0]
    b = [1, 0]
    assert measures.fidelity(a, b, qid_shape=(2,)) == pytest.approx(1.0)


def test_fidelity_infer_qid_shape_failure_raises():
    with pytest.raises(ValueError, match='Failed to infer the qid shape'):
        measures.fidelity([1, 0], [1, 0])


def test_fidelity_state_tensor_2d_vs_vector():
    t = np.zeros((2, 2), dtype=complex)
    t[0, 0] = 1
    v = np.array([1, 0, 0, 0], dtype=complex)
    # 2x2 state tensor (product of dims == 4) matched with a length-4 vector.
    assert measures.fidelity(t, v) == pytest.approx(1.0)
    assert measures.fidelity(v, t) == pytest.approx(1.0)


def test_fidelity_density_matrix_dim_mismatch_for_qid_shape():
    a = np.zeros((4, 4), dtype=complex)
    a[0, 0] = 1
    with pytest.raises(ValueError, match='Invalid state dimension'):
        measures.fidelity(a, a, qid_shape=(2,))


def test_fidelity_quantum_state_objects():
    qs1 = cirq.quantum_state([1, 0], qid_shape=(2,))
    qs2 = cirq.quantum_state([0, 1], qid_shape=(2,))
    assert measures.fidelity(qs1, qs2) == pytest.approx(0.0)
    assert measures.fidelity(qs1, qs1) == pytest.approx(1.0)


def test_fidelity_symmetric_and_in_range():
    for _ in range(5):
        v1 = _rand_pure_state(4, RNG)
        v2 = _rand_pure_state(4, RNG)
        f12 = measures.fidelity(v1, v2, qid_shape=(2, 2))
        f21 = measures.fidelity(v2, v1, qid_shape=(2, 2))
        assert f12 == pytest.approx(f21)
        assert 0.0 - 1e-9 <= f12 <= 1.0 + 1e-9


# ---------------------------------------------------------------------------
# _numpy_arrays_to_state_vectors_or_density_matrices
# ---------------------------------------------------------------------------

def test_numpy_arrays_conversion_state_vectors():
    a = np.array([1, 0], dtype=complex)
    b = np.array([0, 1], dtype=complex)
    out1, out2 = measures._numpy_arrays_to_state_vectors_or_density_matrices(
        a, b, qid_shape=None, validate=True, atol=1e-7
    )
    assert out1.ndim == 1 and out2.ndim == 1


def test_numpy_arrays_conversion_dimension_mismatch():
    a = np.array([1, 0, 0], dtype=complex)
    b = np.array([1, 0], dtype=complex)
    with pytest.raises(ValueError, match='Mismatched dimensions'):
        measures._numpy_arrays_to_state_vectors_or_density_matrices(
            a, b, qid_shape=None, validate=True, atol=1e-7
        )


# ---------------------------------------------------------------------------
# _fidelity_state_vectors_or_density_matrices
# ---------------------------------------------------------------------------

def test_fidelity_helper_vec_vec():
    a = np.array([1, 0], dtype=complex)
    b = np.array([1, 0], dtype=complex)
    assert measures._fidelity_state_vectors_or_density_matrices(a, b) == pytest.approx(1.0)


def test_fidelity_helper_vec_dm():
    a = np.array([1, 0], dtype=complex)
    dm = np.diag([1.0, 0.0]).astype(complex)
    assert measures._fidelity_state_vectors_or_density_matrices(a, dm) == pytest.approx(1.0)


def test_fidelity_helper_dm_vec():
    a = np.array([1, 0], dtype=complex)
    dm = np.diag([1.0, 0.0]).astype(complex)
    assert measures._fidelity_state_vectors_or_density_matrices(dm, a) == pytest.approx(1.0)


def test_fidelity_helper_dm_dm():
    dm = np.diag([1.0, 0.0]).astype(complex)
    assert measures._fidelity_state_vectors_or_density_matrices(dm, dm) == pytest.approx(1.0)


def test_fidelity_helper_dm_dm_mixed():
    rho = np.eye(2, dtype=complex) / 2
    sigma = np.diag([1.0, 0.0]).astype(complex)
    # F(id/2, |0><0|) = |<0| id/2 |0>| = 1/2
    assert measures._fidelity_state_vectors_or_density_matrices(rho, sigma) == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# _sqrt_positive_semidefinite_matrix
# ---------------------------------------------------------------------------

def test_sqrt_psd_identity():
    out = measures._sqrt_positive_semidefinite_matrix(np.eye(2, dtype=complex))
    assert np.allclose(out, np.eye(2, dtype=complex))


def test_sqrt_psd_squares_back():
    rho = _rand_density_matrix(3, RNG)
    root = measures._sqrt_positive_semidefinite_matrix(rho)
    assert np.allclose(root @ root, rho, atol=1e-8)


def test_sqrt_psd_is_hermitian():
    rho = _rand_density_matrix(4, RNG)
    root = measures._sqrt_positive_semidefinite_matrix(rho)
    assert np.allclose(root, root.conj().T, atol=1e-8)


# ---------------------------------------------------------------------------
# von_neumann_entropy
# ---------------------------------------------------------------------------

def test_vne_pure_state_vector_is_zero():
    v = np.array([1, 0], dtype=complex)
    assert measures.von_neumann_entropy(v, qid_shape=(2,)) == pytest.approx(0.0)


def test_vne_maximally_mixed_qubit_is_one():
    rho = np.eye(2, dtype=complex) / 2
    assert measures.von_neumann_entropy(rho) == pytest.approx(1.0)


def test_vne_maximally_mixed_qudit():
    d = 4
    rho = np.eye(d, dtype=complex) / d
    assert measures.von_neumann_entropy(rho) == pytest.approx(np.log2(d))


def test_vne_bell_state_via_density_matrix():
    bell = np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2)
    rho = np.outer(bell, bell.conj())
    assert measures.von_neumann_entropy(rho, qid_shape=(2, 2)) == pytest.approx(0.0)


def test_vne_product_state_zero():
    v = np.array([1, 0, 0, 0], dtype=complex)
    assert measures.von_neumann_entropy(v, qid_shape=(2, 2)) == pytest.approx(0.0)


def test_vne_invalid_state_raises():
    v = np.array([1, 1], dtype=complex)
    with pytest.raises(ValueError):
        measures.von_neumann_entropy(v, qid_shape=(2,))


def test_vne_quantum_state_density_matrix():
    rho = np.eye(2, dtype=complex) / 2
    qs = cirq.quantum_state(rho, qid_shape=(2,))
    assert measures.von_neumann_entropy(qs) == pytest.approx(1.0)


def test_vne_validate_false_skips_checks():
    # This density matrix has trace 0.5 and would fail validation, but with
    # validation disabled the entropy is computed from the (normalized)
    # eigenvalue spectrum: [0.5, 0] -> [1, 0] -> entropy 0.
    rho = np.diag([0.5, 0.0]).astype(complex)
    val = measures.von_neumann_entropy(rho, validate=False)
    assert val == pytest.approx(0.0)


def test_vne_validate_true_rejects_bad_trace():
    rho = np.diag([0.5, 0.0]).astype(complex)
    with pytest.raises(ValueError):
        measures.von_neumann_entropy(rho, qid_shape=(2,))


def test_vne_state_vector_machinery_returns_zero():
    # General (non-ndarray) path delegates to quantum_state then returns 0.0
    v = [1, 0]
    assert measures.von_neumann_entropy(v, qid_shape=(2,)) == pytest.approx(0.0)


def test_vne_is_non_negative():
    for _ in range(5):
        rho = _rand_density_matrix(4, RNG)
        assert measures.von_neumann_entropy(rho, qid_shape=(2, 2)) >= -1e-9


# ---------------------------------------------------------------------------
# entanglement_fidelity
# ---------------------------------------------------------------------------

def test_entanglement_fidelity_identity():
    assert measures.entanglement_fidelity(cirq.I) == pytest.approx(1.0)


def test_entanglement_fidelity_pauli_x():
    assert measures.entanglement_fidelity(cirq.X) == pytest.approx(0.0)


def test_entanglement_fidelity_pauli_z():
    assert measures.entanglement_fidelity(cirq.Z) == pytest.approx(0.0)


def test_entanglement_fidelity_depolarize_zero():
    assert measures.entanglement_fidelity(cirq.depolarize(0.0)) == pytest.approx(1.0)


def test_entanglement_fidelity_depolarize_one():
    assert measures.entanglement_fidelity(cirq.depolarize(1.0)) == pytest.approx(0.0)


def test_entanglement_fidelity_depolarize_monotonic():
    vals = [
        measures.entanglement_fidelity(cirq.depolarize(p))
        for p in (0.0, 0.25, 0.5, 0.75, 1.0)
    ]
    assert all(vals[i] >= vals[i + 1] - 1e-9 for i in range(len(vals) - 1))


def test_entanglement_fidelity_returns_float():
    val = measures.entanglement_fidelity(cirq.Y)
    assert isinstance(val, float)


def test_entanglement_fidelity_custom_kraus_channel():
    class Channel(cirq.SupportsKraus):
        def _kraus_(self):
            return (np.array([[1, 0], [0, 0]], dtype=complex),)

    # trace of kraus = 1 -> f = 1, num_qubits defaults? use a gate-like object
    class GateChannel(cirq.Gate):
        def _num_qubits_(self):
            return 1

        def _kraus_(self):
            return (np.array([[1, 0], [0, 0]], dtype=complex),)

    assert measures.entanglement_fidelity(GateChannel()) == pytest.approx(0.25)
