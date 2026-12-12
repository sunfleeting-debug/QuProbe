# Copyright 2026
# Generated pytest suite for cirq.qis.measures.
"""Deterministic unit tests for :mod:`cirq.qis.measures`."""

import numpy as np
import pytest

import cirq
from cirq.qis import measures
from cirq.qis.measures import (
    entanglement_fidelity,
    fidelity,
    von_neumann_entropy,
    _fidelity_state_vectors_or_density_matrices,
    _numpy_arrays_to_state_vectors_or_density_matrices,
    _sqrt_positive_semidefinite_matrix,
    _validate_int_state,
    _validate_product_state,
)

Q0, Q1 = cirq.LineQubit.range(2)
ZERO = np.array([1, 0], dtype=complex)
ONE = np.array([0, 1], dtype=complex)
PLUS = np.array([1, 1], dtype=complex) / np.sqrt(2)
I2 = np.eye(2, dtype=complex)


# ---------------------------------------------------------------------------
# Integer-state fidelity
# ---------------------------------------------------------------------------
class TestFidelityInts:
    def test_equal_ints(self):
        assert fidelity(0, 0) == 1.0
        assert fidelity(3, 3) == 1.0
        assert isinstance(fidelity(1, 1), float)

    def test_unequal_ints(self):
        assert fidelity(0, 1) == 0.0
        assert fidelity(5, 2) == 0.0

    def test_qid_shape_valid(self):
        shape = (2, 2)
        assert fidelity(3, 3, qid_shape=shape) == 1.0
        assert fidelity(0, 3, qid_shape=shape) == 0.0

    def test_negative_int_raises(self):
        with pytest.raises(ValueError, match='non-negative'):
            fidelity(-1, 0)
        with pytest.raises(ValueError, match='non-negative'):
            fidelity(0, -2)

    def test_out_of_range_raises(self):
        with pytest.raises(ValueError, match='Invalid state for given qid shape'):
            fidelity(4, 4, qid_shape=(2, 2))
        with pytest.raises(ValueError, match='Invalid state for given qid shape'):
            fidelity(2, 2, qid_shape=(2,))

    def test_validate_false_skips_checks(self):
        # Out-of-range / negative ints are accepted when validation is disabled.
        assert fidelity(-5, -5, validate=False) == 1.0
        assert fidelity(100, 100, validate=False) == 1.0
        assert fidelity(-5, 100, validate=False) == 0.0


# ---------------------------------------------------------------------------
# ProductState fidelity
# ---------------------------------------------------------------------------
def _product(s0=cirq.KET_ZERO, s1=cirq.KET_ZERO, qubits=(Q0, Q1)):
    return cirq.ProductState({qubits[0]: s0, qubits[1]: s1})


class TestFidelityProductStates:
    def test_identical_product_states(self):
        ps = _product(cirq.KET_PLUS, cirq.KET_ZERO)
        assert fidelity(ps, ps) == pytest.approx(1.0)

    def test_orthogonal_product_states(self):
        ps1 = _product(cirq.KET_ZERO, cirq.KET_ZERO)
        ps2 = _product(cirq.KET_ONE, cirq.KET_ONE)
        assert fidelity(ps1, ps2) == pytest.approx(0.0)

    def test_known_overlap(self):
        # |+,0> vs |0,0>: overlap magnitude^2 = 1/2.
        ps1 = _product(cirq.KET_PLUS, cirq.KET_ZERO)
        ps2 = _product(cirq.KET_ZERO, cirq.KET_ZERO)
        assert fidelity(ps1, ps2) == pytest.approx(0.5)

    def test_mismatched_qubit_count_raises(self):
        ps1 = _product()
        ps2 = cirq.ProductState({Q0: cirq.KET_ZERO})
        with pytest.raises(ValueError, match='Mismatched number of qubits'):
            fidelity(ps1, ps2)

    def test_qid_shape_validation(self):
        ps = _product()
        with pytest.raises(ValueError, match='Invalid state for given qid shape'):
            fidelity(ps, ps, qid_shape=(3,))

    def test_qid_shape_matching_passes(self):
        ps = _product()
        assert fidelity(ps, ps, qid_shape=(2, 2)) == pytest.approx(1.0)

    def test_validate_false_skips_shape_check(self):
        ps = _product()
        assert fidelity(ps, ps, qid_shape=(3,), validate=False) == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# NumPy array fidelity
# ---------------------------------------------------------------------------
class TestFidelityNumpyArrays:
    def test_state_vector_same(self):
        assert fidelity(ZERO, ZERO) == pytest.approx(1.0)

    def test_state_vector_orthogonal(self):
        assert fidelity(ZERO, ONE) == pytest.approx(0.0)

    def test_state_vector_superposition(self):
        assert fidelity(ZERO, PLUS) == pytest.approx(0.5)

    def test_state_vector_phase_invariance(self):
        phased = ZERO * np.exp(1j * 0.7)
        assert fidelity(ZERO, phased) == pytest.approx(1.0)

    def test_vector_vs_density_matrix(self):
        rho = np.outer(PLUS, PLUS.conj())
        assert fidelity(PLUS, rho) == pytest.approx(1.0)
        assert fidelity(rho, PLUS) == pytest.approx(1.0)

    def test_vector_vs_orthogonal_density_matrix(self):
        rho = np.outer(ONE, ONE.conj())
        assert fidelity(ZERO, rho) == pytest.approx(0.0)

    def test_density_matrix_same(self):
        rho = np.array([[0.7, 0.1], [0.1, 0.3]], dtype=complex)
        assert fidelity(rho, rho, qid_shape=(2,)) == pytest.approx(1.0)

    def test_density_matrix_orthogonal(self):
        rho0 = np.outer(ZERO, ZERO.conj())
        rho1 = np.outer(ONE, ONE.conj())
        assert fidelity(rho0, rho1, qid_shape=(2,)) == pytest.approx(0.0)

    def test_mixed_density_matrices_known_value(self):
        # rho = diag(0.5, 0.5), sigma = |0><0| -> fidelity 0.5.
        rho = I2 / 2
        sigma = np.outer(ZERO, ZERO.conj())
        assert fidelity(rho, sigma, qid_shape=(2,)) == pytest.approx(0.5)

    def test_state_tensor_reshaped(self):
        # 2x2 tensor of a product state vs its flattened vector.
        tensor = np.outer(ZERO, ZERO)
        vec = tensor.reshape(-1)
        assert fidelity(tensor, vec) == pytest.approx(1.0)
        assert fidelity(tensor, tensor, qid_shape=(2, 2)) == pytest.approx(1.0)

    def test_state_tensor_vs_density_matrix(self):
        # 2x2 state tensor (dim 4) vs 4x4 density matrix.
        tensor = np.array([[1, 0], [0, 0]], dtype=complex)  # (2,2) tensor for 2 qubits
        rho = np.zeros((4, 4), dtype=complex)
        rho[0, 0] = 1.0
        assert fidelity(tensor, rho, qid_shape=(2, 2)) == pytest.approx(1.0)

    def test_ambiguous_square_shapes_raise(self):
        with pytest.raises(ValueError, match='ambiguous'):
            fidelity(I2, I2)
        with pytest.raises(ValueError, match='ambiguous'):
            fidelity(I2 / 2, np.diag([0.9, 0.1]).astype(complex))

    def test_square_states_with_qid_shape_treated_as_tensors(self):
        tensor = np.array([[1, 0], [0, 0]], dtype=complex)
        assert fidelity(tensor, tensor, qid_shape=(2, 2)) == pytest.approx(1.0)

    def test_mismatched_dimensions_raise(self):
        with pytest.raises(ValueError, match='Mismatched dimensions'):
            fidelity(ZERO, np.array([1, 0, 0], dtype=complex))
        with pytest.raises(ValueError, match='Mismatched dimensions'):
            fidelity(ZERO, np.eye(4, dtype=complex), qid_shape=(2,))

    def test_invalid_dimension_for_qid_shape_raises(self):
        with pytest.raises(ValueError, match='Invalid state dimension'):
            fidelity(ZERO, ZERO, qid_shape=(3,))
        with pytest.raises(ValueError, match='Invalid state dimension'):
            fidelity(np.eye(4, dtype=complex), np.eye(4, dtype=complex), qid_shape=(2,))

    def test_invalid_quantum_state_raises(self):
        bad = np.array([0.5, 0.5], dtype=complex)  # not normalized
        with pytest.raises(ValueError):
            fidelity(bad, bad)

    def test_validate_false_allows_unnormalized(self):
        # Unnormalized vectors: fidelity is still |<a|b>|^2.
        v = np.array([2.0, 0.0], dtype=complex)
        assert fidelity(v, v, validate=False) == pytest.approx(16.0)

    def test_returns_float(self):
        assert isinstance(fidelity(ZERO, ZERO), float)
        assert isinstance(fidelity(I2 / 2, I2 / 2, qid_shape=(2,)), float)


# ---------------------------------------------------------------------------
# General / QuantumState path
# ---------------------------------------------------------------------------
class TestFidelityGeneral:
    def test_ket_overlap(self):
        assert fidelity(cirq.KET_ZERO, cirq.KET_PLUS) == pytest.approx(0.5)

    def test_ket_orthogonal(self):
        assert fidelity(cirq.KET_ZERO, cirq.KET_ONE) == pytest.approx(0.0)

    def test_ket_identical(self):
        assert fidelity(cirq.KET_ONE, cirq.KET_ONE) == pytest.approx(1.0)

    def test_uninferable_qid_shape_raises(self):
        with pytest.raises(ValueError, match='Failed to infer the qid shape'):
            fidelity(cirq.KET_ZERO, "not-a-state")

    def test_explicit_qid_shape_with_general_state(self):
        assert fidelity(cirq.KET_ZERO, cirq.KET_ZERO, qid_shape=(2,)) == pytest.approx(1.0)

    def test_density_matrix_quantum_state(self):
        rho = cirq.quantum_state(I2 / 2, qid_shape=(2,))
        assert fidelity(rho, rho) == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------
class TestPrivateHelpers:
    def test_validate_int_state_ok(self):
        assert _validate_int_state(0, None) is None
        assert _validate_int_state(3, (2, 2)) is None

    def test_validate_int_state_negative(self):
        with pytest.raises(ValueError, match='non-negative'):
            _validate_int_state(-1, None)

    def test_validate_int_state_too_large(self):
        with pytest.raises(ValueError, match='maximum computational basis state'):
            _validate_int_state(4, (2, 2))

    def test_validate_product_state_ok(self):
        assert _validate_product_state(_product(), None) is None
        assert _validate_product_state(_product(), (2, 2)) is None

    def test_validate_product_state_mismatch(self):
        with pytest.raises(ValueError, match='Specified shape'):
            _validate_product_state(_product(), (2,))

    def test_sqrt_psd_matrix(self):
        mat = np.array([[4.0, 0.0], [0.0, 9.0]], dtype=complex)
        root = _sqrt_positive_semidefinite_matrix(mat)
        assert np.allclose(root @ root, mat)
        assert np.allclose(root, np.diag([2.0, 3.0]))

    def test_sqrt_psd_matrix_nontrivial(self):
        mat = np.array([[2.0, 1.0], [1.0, 2.0]], dtype=complex)
        root = _sqrt_positive_semidefinite_matrix(mat)
        assert np.allclose(root @ root, mat)

    def test_fidelity_dispatch_all_ndim_combos(self):
        rho = np.outer(ZERO, ZERO.conj())
        assert _fidelity_state_vectors_or_density_matrices(ZERO, ZERO) == pytest.approx(1.0)
        assert _fidelity_state_vectors_or_density_matrices(ZERO, rho) == pytest.approx(1.0)
        assert _fidelity_state_vectors_or_density_matrices(rho, ZERO) == pytest.approx(1.0)
        assert _fidelity_state_vectors_or_density_matrices(rho, rho) == pytest.approx(1.0)

    def test_convert_vectors(self):
        a, b = _numpy_arrays_to_state_vectors_or_density_matrices(
            ZERO, ZERO, qid_shape=None, validate=True, atol=1e-7
        )
        assert a.shape == (2,) and b.shape == (2,)

    def test_convert_tensor_to_vector(self):
        tensor = np.array([[1, 0], [0, 0]], dtype=complex)
        a, _ = _numpy_arrays_to_state_vectors_or_density_matrices(
            tensor, ZERO, qid_shape=None, validate=False, atol=1e-7
        )
        assert a.shape == (4,)

    def test_convert_no_validate_keeps_density_matrix(self):
        rho = I2 / 2
        a, b = _numpy_arrays_to_state_vectors_or_density_matrices(
            rho, rho, qid_shape=None, validate=False, atol=1e-7
        )
        assert a.shape == (2, 2) and b.shape == (2, 2)


# ---------------------------------------------------------------------------
# von Neumann entropy
# ---------------------------------------------------------------------------
class TestVonNeumannEntropy:
    def test_pure_state_vector(self):
        assert von_neumann_entropy(ZERO) == pytest.approx(0.0)
        assert von_neumann_entropy(PLUS) == pytest.approx(0.0)

    def test_pure_density_matrix(self):
        rho = np.outer(PLUS, PLUS.conj())
        assert von_neumann_entropy(rho) == pytest.approx(0.0)

    def test_maximally_mixed_qubit(self):
        assert von_neumann_entropy(I2 / 2) == pytest.approx(1.0)

    def test_maximally_mixed_two_qubits(self):
        assert von_neumann_entropy(np.eye(4, dtype=complex) / 4) == pytest.approx(2.0)

    def test_diagonal_entropy_known(self):
        rho = np.diag([0.5, 0.25, 0.25]).astype(complex)
        expected = -(0.5 * np.log2(0.5) + 2 * 0.25 * np.log2(0.25))
        assert von_neumann_entropy(rho) == pytest.approx(expected)

    def test_qid_shape_density_matrix(self):
        assert von_neumann_entropy(I2 / 2, qid_shape=(2,)) == pytest.approx(1.0)

    def test_quantum_state_density_matrix_path(self):
        qs = cirq.quantum_state(I2 / 2, qid_shape=(2,))
        assert von_neumann_entropy(qs) == pytest.approx(1.0)

    def test_quantum_state_pure_vector_path(self):
        qs = cirq.quantum_state(ZERO, qid_shape=(2,))
        assert von_neumann_entropy(qs) == pytest.approx(0.0)

    def test_product_state_entropy_zero(self):
        assert von_neumann_entropy(_product()) == pytest.approx(0.0)

    def test_entanglement_entropy_of_bell_state(self):
        bell = np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2)
        # Reduced density matrix of the Bell state is maximally mixed.
        red = np.array([[0.5, 0], [0, 0.5]], dtype=complex)
        assert von_neumann_entropy(red) == pytest.approx(1.0)
        # The pure global state itself has zero entropy.
        assert von_neumann_entropy(bell, qid_shape=(2, 2)) == pytest.approx(0.0)

    def test_invalid_density_matrix_raises(self):
        bad = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=complex)
        with pytest.raises(ValueError):
            von_neumann_entropy(bad)

    def test_invalid_dimension_for_qid_shape_raises(self):
        with pytest.raises(ValueError):
            von_neumann_entropy(np.eye(4, dtype=complex) / 4, qid_shape=(2,))

    def test_validate_false_skips_density_validation(self):
        bad = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=complex)
        result = von_neumann_entropy(bad, validate=False)
        assert isinstance(result, float)

    def test_validate_false_pure_state(self):
        assert von_neumann_entropy(ZERO, validate=False) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Entanglement fidelity
# ---------------------------------------------------------------------------
class TestEntanglementFidelity:
    def test_identity_channel(self):
        assert entanglement_fidelity(cirq.I(Q0)) == pytest.approx(1.0)

    def test_unitary_channel(self):
        assert entanglement_fidelity(cirq.X(Q0)) == pytest.approx(1.0)

    def test_single_kraus_identity(self):
        assert entanglement_fidelity(cirq.KrausChannel([I2])) == pytest.approx(1.0)

    def test_depolarizing_channel(self):
        # Only the identity Kraus operator is traceless-free, giving (1 - p).
        assert entanglement_fidelity(cirq.DepolarizingChannel(0.1, 1)) == pytest.approx(0.9)
        assert entanglement_fidelity(cirq.DepolarizingChannel(0.25, 1)) == pytest.approx(0.75)

    def test_depolarizing_two_qubits(self):
        assert entanglement_fidelity(cirq.DepolarizingChannel(0.1, 2)) == pytest.approx(0.9)

    def test_amplitude_damping_known_value(self):
        p = 0.2
        expected = (1 + np.sqrt(1 - p)) ** 2 / 4
        assert entanglement_fidelity(cirq.amplitude_damp(p).on(Q0)) == pytest.approx(expected)

    def test_projective_measurement_channel(self):
        # Two orthogonal projectors, each with unit trace -> (1^2 + 1^2)/4 = 0.5.
        k0 = np.array([[1, 0], [0, 0]], dtype=complex)
        k1 = np.array([[0, 0], [0, 1]], dtype=complex)
        assert entanglement_fidelity(cirq.KrausChannel([k0, k1])) == pytest.approx(0.5)

    def test_returns_float(self):
        assert isinstance(entanglement_fidelity(cirq.I(Q0)), float)

    def test_scaling_kraus_operator(self):
        # K = 0.5 * I (not trace preserving): |tr|^2 = 1 -> /4 = 0.25.
        assert entanglement_fidelity(cirq.KrausChannel([0.5 * I2])) == pytest.approx(0.25)
