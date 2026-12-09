"""Comprehensive, deterministic pytest suite for ``cirq.qis.states``.

The implementation under test is the *installed* ``cirq`` package.  The read-only
copy in ``target_source_readonly.py`` is only used as documentation of the
intended behaviour and is never imported.
"""

import itertools

import numpy as np
import pytest

import cirq
from cirq.qis import states as qstates
from cirq.qis.states import (
    DEFAULT_COMPLEX_DTYPE,
    QuantumState,
    bloch_vector_from_state_vector,
    density_matrix,
    density_matrix_from_state_vector,
    dirac_notation,
    eye_tensor,
    infer_qid_shape,
    one_hot,
    quantum_state,
    to_valid_density_matrix,
    to_valid_state_vector,
    validate_density_matrix,
    validate_indices,
    validate_normalized_state_vector,
    validate_qid_shape,
)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _kets(*bits):
    """Build a ``cirq.ProductState`` from a sequence of 0/1 bits."""
    qubits = cirq.LineQubit.range(len(bits))
    table = {0: cirq.KET_ZERO, 1: cirq.KET_ONE}
    return cirq.ProductState({q: table[b] for q, b in zip(qubits, bits)})


def _bell_vector():
    return np.array([1, 0, 0, 1], dtype=np.complex64) / np.sqrt(2)


# ---------------------------------------------------------------------------
# module level constants / wiring
# ---------------------------------------------------------------------------
class TestModuleSurface:
    def test_default_complex_dtype(self):
        assert DEFAULT_COMPLEX_DTYPE is np.complex64

    def test_module_is_installed_package(self):
        assert qstates.__name__ == "cirq.qis.states"

    def test_reexported_from_cirq(self):
        assert cirq.QuantumState is QuantumState
        assert cirq.quantum_state is quantum_state
        assert cirq.dirac_notation is dirac_notation
        assert cirq.qis.infer_qid_shape is infer_qid_shape


# ---------------------------------------------------------------------------
# QuantumState
# ---------------------------------------------------------------------------
class TestQuantumStateVector:
    def test_state_vector_properties(self):
        data = np.array([1, 0], dtype=np.complex64)
        qs = QuantumState(data, (2,))
        assert qs.data is data
        assert qs.qid_shape == (2,)
        assert qs.dtype == np.complex64
        assert not qs._is_density_matrix()
        assert qs.state_vector().shape == (2,)
        assert np.array_equal(qs.state_vector(), data)
        assert qs.state_tensor().shape == (2,)
        np.testing.assert_allclose(qs.density_matrix(), np.diag([1, 0]))

    def test_infers_qid_shape(self):
        qs = QuantumState(np.array([1, 0, 0, 1], dtype=np.complex64) / np.sqrt(2))
        assert qs.qid_shape == (2, 2)

    def test_qudit_state_tensor(self):
        data = np.array([[1, 0, 0], [0, 0, 0], [0, 0, 0]], dtype=np.complex64)
        qs = QuantumState(data, (3, 3))
        assert qs.state_tensor().shape == (3, 3)
        assert qs.state_vector().shape == (9,)
        np.testing.assert_allclose(qs.state_vector()[0], 1)

    def test_state_vector_or_density_matrix_vector(self):
        qs = QuantumState(np.array([1, 0], dtype=np.complex64), (2,))
        np.testing.assert_allclose(qs.state_vector_or_density_matrix(), [1, 0])

    def test_validate_false_allows_invalid(self):
        qs = QuantumState(np.array([2, 0], dtype=np.complex64), (2,), validate=False)
        assert np.allclose(qs.data, [2, 0])
        with pytest.raises(ValueError, match="not normalized"):
            qs.validate()

    def test_validate_dtype_mismatch(self):
        qs = QuantumState(np.array([1, 0], dtype=np.complex128), (2,), validate=False)
        with pytest.raises(ValueError, match="invalid dtype"):
            qs.validate(dtype=np.complex64)

    def test_validate_bad_shape(self):
        qs = QuantumState(np.zeros(3, dtype=np.complex64), (2,), validate=False)
        with pytest.raises(ValueError, match="Invalid quantum state"):
            qs.validate()


class TestQuantumStateDensityMatrix:
    def test_density_matrix_branch(self):
        rho = np.array([[1, 0], [0, 0]], dtype=np.complex64)
        qs = QuantumState(rho, (2,))
        assert qs._is_density_matrix()
        assert qs.state_vector() is None
        assert qs.state_tensor() is None
        assert qs.density_matrix() is rho
        assert qs.state_vector_or_density_matrix() is rho

    def test_density_matrix_from_vector(self):
        v = np.array([1, 1], dtype=np.complex64) / np.sqrt(2)
        qs = QuantumState(v, (2,))
        np.testing.assert_allclose(qs.density_matrix(), np.full((2, 2), 0.5))

    def test_ambiguous_inference_for_matrix(self):
        with pytest.raises(ValueError, match="ambiguous"):
            QuantumState(np.eye(2, dtype=np.complex64) / 2)

    def test_validate_density_matrix_dtype(self):
        rho = np.array([[1, 0], [0, 0]], dtype=np.complex128)
        qs = QuantumState(rho, (2,), validate=False)
        with pytest.raises(ValueError, match="Incorrect dtype"):
            qs.validate(dtype=np.complex64)

    def test_validate_invalid_density_matrix(self):
        rho = np.array([[1, 0], [0, 1]], dtype=np.complex64)
        with pytest.raises(ValueError, match="trace 1"):
            QuantumState(rho, (2,))

    def test_dtype_property(self):
        rho = np.array([[1, 0], [0, 0]], dtype=np.complex128)
        assert QuantumState(rho, (2,), validate=False).dtype == np.complex128

# ---------------------------------------------------------------------------
# quantum_state factory
# ---------------------------------------------------------------------------
class TestQuantumStateFactory:
    def test_from_int_basis_state(self):
        qs = quantum_state(1, (2,))
        np.testing.assert_allclose(qs.state_vector(), [0, 1])
        assert qs.dtype == DEFAULT_COMPLEX_DTYPE

    def test_from_int_requires_qid_shape(self):
        with pytest.raises(ValueError, match="ambiguous"):
            quantum_state(1)

    def test_from_int_out_of_range(self):
        with pytest.raises(ValueError, match="out of range"):
            quantum_state(2, (2,))

    def test_from_int_qudit(self):
        qs = quantum_state(8, (3, 3))
        assert qs.state_vector().shape == (9,)
        np.testing.assert_allclose(qs.state_vector()[8], 1)

    def test_from_complex_list(self):
        qs = quantum_state([1 + 0j, 0j])
        assert qs.qid_shape == (2,)
        assert qs.dtype == np.complex128

    def test_per_qudit_values(self):
        qs = quantum_state([1, 0], (2, 2))
        assert qs.data.shape == (2, 2)
        assert qs.data[1, 0] == 1

    def test_len_equals_product_is_ambiguous(self):
        with pytest.raises(ValueError, match="ambiguous whether"):
            quantum_state([0], (1,))

    def test_tensor_requires_shape(self):
        tensor = np.zeros((3, 3), dtype=np.complex64)
        tensor[0, 0] = 1
        with pytest.raises(ValueError, match="ambiguous"):
            quantum_state(tensor)

    def test_tensor_with_shape(self):
        tensor = np.zeros((3, 3), dtype=np.complex64)
        tensor[0, 0] = 1
        qs = quantum_state(tensor, (3, 3))
        assert qs.qid_shape == (3, 3)
        assert qs.data.shape == (3, 3)

    def test_array_no_copy_is_identity(self):
        data = np.array([1, 0], dtype=np.complex64)
        qs = quantum_state(data, (2,))
        assert qs.data is data

    def test_array_copy(self):
        data = np.array([1, 0], dtype=np.complex64)
        qs = quantum_state(data, (2,), copy=True)
        assert qs.data is not data

    def test_array_dtype_conversion(self):
        data = np.array([1, 0], dtype=np.complex128)
        qs = quantum_state(data, (2,), dtype=np.complex64)
        assert qs.dtype == np.complex64

    def test_validate_false(self):
        qs = quantum_state([2 + 0j, 0j], validate=False)
        np.testing.assert_allclose(qs.data, [2, 0])

    def test_invalid_shape_raises(self):
        with pytest.raises(ValueError, match="Invalid quantum state"):
            quantum_state(np.ones(4, dtype=np.complex64) / 2, (2,))

    def test_from_product_state(self):
        qs = quantum_state(_kets(0, 1))
        assert qs.qid_shape == (2, 2)
        assert qs.dtype == DEFAULT_COMPLEX_DTYPE
        np.testing.assert_allclose(qs.state_vector(), [0, 1, 0, 0])

    def test_product_state_shape_mismatch(self):
        with pytest.raises(ValueError, match="must be the same"):
            quantum_state(_kets(0, 1), (2,))

    def test_product_state_dtype(self):
        qs = quantum_state(_kets(0), dtype=np.complex128)
        assert qs.dtype == np.complex128

    def test_quantum_state_passthrough_identity(self):
        qs = quantum_state(np.array([1, 0], dtype=np.complex64), (2,))
        assert quantum_state(qs) is qs

    def test_quantum_state_passthrough_shape_mismatch(self):
        qs = quantum_state(np.array([1, 0], dtype=np.complex64), (2,))
        with pytest.raises(ValueError, match="must be the same"):
            quantum_state(qs, (3,))

    def test_quantum_state_passthrough_copy(self):
        qs = quantum_state(np.array([1, 0], dtype=np.complex64), (2,))
        new = quantum_state(qs, copy=True)
        assert new is not qs
        assert new.data is not qs.data
        np.testing.assert_allclose(new.data, qs.data)

    def test_quantum_state_passthrough_dtype(self):
        qs = quantum_state(np.array([1, 0], dtype=np.complex64), (2,))
        new = quantum_state(qs, dtype=np.complex128)
        assert new is not qs
        assert new.dtype == np.complex128

    def test_quantum_state_passthrough_revalidates(self):
        qs = QuantumState(np.array([2, 0], dtype=np.complex64), (2,), validate=False)
        with pytest.raises(ValueError, match="not normalized"):
            quantum_state(qs, validate=True)


# ---------------------------------------------------------------------------
# density_matrix factory
# ---------------------------------------------------------------------------
class TestDensityMatrixFactory:
    def test_basic_with_shape(self):
        rho = np.diag([1.0, 0.0]).astype(np.complex64)
        qs = density_matrix(rho, (2,))
        assert qs._is_density_matrix()
        assert qs.qid_shape == (2,)

    def test_infers_qubits(self):
        rho = np.eye(4, dtype=np.complex64) / 4
        assert density_matrix(rho).qid_shape == (2, 2)

    def test_infers_single_qudit(self):
        rho = np.diag([1.0, 0.0, 0.0]).astype(np.complex64)
        assert density_matrix(rho).qid_shape == (3,)

    def test_non_square_raises(self):
        with pytest.raises(ValueError, match="square"):
            density_matrix(np.ones((2, 3), dtype=np.complex64))

    def test_non_2d_raises(self):
        with pytest.raises(ValueError, match="square"):
            density_matrix(np.ones(4, dtype=np.complex64))

    def test_no_copy_is_identity(self):
        rho = np.diag([1.0, 0.0]).astype(np.complex64)
        assert density_matrix(rho, (2,)).data is rho

    def test_copy(self):
        rho = np.diag([1.0, 0.0]).astype(np.complex64)
        assert density_matrix(rho, (2,), copy=True).data is not rho

    def test_validation_raises(self):
        rho = np.array([[1, 0], [0, 1]], dtype=np.complex64)
        with pytest.raises(ValueError, match="trace 1"):
            density_matrix(rho, (2,))

    def test_validate_false(self):
        rho = np.array([[1, 0], [0, 1]], dtype=np.complex64)
        assert np.allclose(density_matrix(rho, (2,), validate=False).data, rho)


# ---------------------------------------------------------------------------
# infer_qid_shape and _QidShapeSet internals
# ---------------------------------------------------------------------------
class TestInferQidShape:
    def test_no_states(self):
        with pytest.raises(ValueError, match="No states"):
            infer_qid_shape()

    def test_all_ints_use_max(self):
        assert infer_qid_shape(3) == (4,)
        assert infer_qid_shape(0) == (1,)
        assert infer_qid_shape(1, 5) == (6,)

    def test_flat_vector(self):
        assert infer_qid_shape(np.ones(4)) == (2, 2)
        assert infer_qid_shape(np.ones(3)) == (3,)

    def test_tensor(self):
        assert infer_qid_shape(np.ones((2, 2, 2))) == (2, 2, 2)

    def test_matrix_is_ambiguous(self):
        with pytest.raises(ValueError, match="ambiguous"):
            infer_qid_shape(np.eye(2))

    def test_mixed_int_and_vector(self):
        assert infer_qid_shape(3, np.ones(4)) == (2, 2)

    def test_int_too_high(self):
        with pytest.raises(ValueError, match="too high"):
            infer_qid_shape(5, np.ones(4))

    def test_per_qudit_values_ambiguous(self):
        with pytest.raises(ValueError, match="ambiguous"):
            infer_qid_shape([0, 1])

    def test_quantum_state_input(self):
        qs = quantum_state(np.ones(4, dtype=np.complex64) / 2, (2, 2))
        assert infer_qid_shape(qs) == (2, 2)

    def test_product_state_input(self):
        assert infer_qid_shape(_kets(0, 1)) == (2, 2)


class TestQidShapeSet:
    def test_explicit(self):
        assert qstates._QidShapeSet(explicit_qid_shapes={(2, 2)}).infer_qid_shape() == (2, 2)

    def test_empty_returns_none(self):
        assert qstates._QidShapeSet().infer_qid_shape() is None

    def test_unfactorized(self):
        assert qstates._QidShapeSet(unfactorized_total_dimension=4).infer_qid_shape() == (2, 2)

    def test_min_dims_ambiguous(self):
        with pytest.raises(ValueError, match="ambiguous"):
            qstates._QidShapeSet(min_qudit_dimensions=(1, 2)).infer_qid_shape()

    def test_explicit_and_unfactorized_ambiguous(self):
        s = qstates._QidShapeSet(explicit_qid_shapes={(2, 2)}, unfactorized_total_dimension=2)
        with pytest.raises(ValueError, match="ambiguous"):
            s.infer_qid_shape()

    def test_multiple_explicit_ambiguous(self):
        s = qstates._QidShapeSet(explicit_qid_shapes={(2, 2), (4,)})
        with pytest.raises(ValueError, match="ambiguous"):
            s.infer_qid_shape()

    def test_intersection_explicit(self):
        a = qstates._QidShapeSet(explicit_qid_shapes={(2, 2), (3, 3)})
        b = qstates._QidShapeSet(explicit_qid_shapes={(2, 2), (4,)})
        assert a.intersection_subset(b).infer_qid_shape() == (2, 2)

    def test_intersection_min_dims(self):
        a = qstates._QidShapeSet(min_qudit_dimensions=(1, 2))
        b = qstates._QidShapeSet(min_qudit_dimensions=(2, 1))
        assert a.intersection_subset(b).min_qudit_dimensions == (2, 2)

    def test_intersection_min_dims_len_mismatch(self):
        a = qstates._QidShapeSet(min_qudit_dimensions=(1, 2))
        b = qstates._QidShapeSet(min_qudit_dimensions=(2, 3, 4))
        assert a.intersection_subset(b).min_qudit_dimensions is None

    def test_intersection_explicit_with_unfactorized(self):
        a = qstates._QidShapeSet(explicit_qid_shapes={(2, 2)})
        b = qstates._QidShapeSet(unfactorized_total_dimension=4)
        assert a.intersection_subset(b).explicit_qid_shapes == {(2, 2)}

    def test_intersection_keeps_shared_unfactorized(self):
        a = qstates._QidShapeSet(unfactorized_total_dimension=4)
        b = qstates._QidShapeSet(unfactorized_total_dimension=4)
        assert a.intersection_subset(b).unfactorized_total_dimension == 4


class TestModulePrivateHelpers:
    def test_infer_qid_shape_from_dimension(self):
        assert qstates._infer_qid_shape_from_dimension(1) == ()
        assert qstates._infer_qid_shape_from_dimension(2) == (2,)
        assert qstates._infer_qid_shape_from_dimension(5) == (5,)
        assert qstates._infer_qid_shape_from_dimension(8) == (2, 2, 2)

    def test_intersection_explicit_with_unfactorized(self):
        f = qstates._intersection_explicit_with_unfactorized_qid_shapes
        assert f({(2, 2), (4,)}, 4) == {(2, 2), (4,)}
        assert f({(2, 2)}, 6) == set()

    def test_intersection_explicit_with_min_dims(self):
        f = qstates._intersection_explicit_with_min_qudit_dims_qid_shapes
        assert f({(2, 2), (2, 3), (3, 3)}, (2, 3)) == {(2, 3), (3, 3)}

    def test_intersection_min_dims(self):
        f = qstates._intersection_min_qudit_dims_qid_shapes
        assert f((1, 2), (2, 1)) == (2, 2)
        assert f((1, 2), (2, 3, 4)) is None

    def test_potential_qid_shapes_vector(self):
        s = qstates._potential_qid_shapes(np.array([1.0, 0.0, 0.0, 1.0]))
        assert s.unfactorized_total_dimension == 4
        assert s.min_qudit_dimensions is None

    def test_potential_qid_shapes_int_vector_min_dims(self):
        s = qstates._potential_qid_shapes(np.array([1, 0, 0, 1]))
        assert s.unfactorized_total_dimension == 4
        assert tuple(int(x) for x in s.min_qudit_dimensions) == (2, 1, 1, 2)

    def test_potential_qid_shapes_int_vector(self):
        s = qstates._potential_qid_shapes(np.array([0, 1]))
        assert s.min_qudit_dimensions == (1, 2)

    def test_potential_qid_shapes_tensor(self):
        s = qstates._potential_qid_shapes(np.ones((2, 2, 2)))
        assert s.explicit_qid_shapes == {(2, 2, 2)}

    def test_potential_qid_shapes_matrix(self):
        s = qstates._potential_qid_shapes(np.eye(2))
        assert s.explicit_qid_shapes == {(2, 2)}
        assert s.unfactorized_total_dimension == 2

    def test_potential_qid_shapes_sequence(self):
        s = qstates._potential_qid_shapes([1 + 0j, 0j])
        assert s.unfactorized_total_dimension == 2


class TestQuditValuesToStateTensor:
    def test_valid(self):
        out = qstates._qudit_values_to_state_tensor(
            state_vector=np.array([1, 0]), qid_shape=(2, 2), dtype=None
        )
        assert out.shape == (2, 2)
        assert out[1, 0] == 1
        assert out.dtype == np.complex64

    def test_dtype_override(self):
        out = qstates._qudit_values_to_state_tensor(
            state_vector=np.array([0, 1]), qid_shape=(2, 2), dtype=np.complex128
        )
        assert out.dtype == np.complex128

    def test_out_of_bounds(self):
        with pytest.raises(ValueError, match="out of bounds"):
            qstates._qudit_values_to_state_tensor(
                state_vector=np.array([2, 0]), qid_shape=(2, 2), dtype=None
            )


# ---------------------------------------------------------------------------
# bloch / density matrices from state vectors
# ---------------------------------------------------------------------------
class TestBlochVector:
    def test_zero(self):
        v = bloch_vector_from_state_vector(np.array([1, 0], dtype=np.complex64), 0)
        np.testing.assert_allclose(v, [0, 0, 1])

    def test_one(self):
        v = bloch_vector_from_state_vector(np.array([0, 1], dtype=np.complex64), 0)
        np.testing.assert_allclose(v, [0, 0, -1])

    def test_plus(self):
        v = bloch_vector_from_state_vector(
            np.array([1, 1], dtype=np.complex64) / np.sqrt(2), 0
        )
        np.testing.assert_allclose(v, [1, 0, 0])

    def test_plus_i(self):
        v = bloch_vector_from_state_vector(
            np.array([1, 1j], dtype=np.complex64) / np.sqrt(2), 0
        )
        np.testing.assert_allclose(v, [0, 1, 0])

    def test_dtype_is_float32(self):
        v = bloch_vector_from_state_vector(np.array([1, 0], dtype=np.complex64), 0)
        assert v.dtype == np.float32

    def test_second_qubit(self):
        state = np.zeros(4, dtype=np.complex64)
        state[1] = 1  # |01>
        v = bloch_vector_from_state_vector(state, 1)
        np.testing.assert_allclose(v, [0, 0, -1])

    def test_index_out_of_range(self):
        with pytest.raises(IndexError):
            bloch_vector_from_state_vector(np.array([1, 0], dtype=np.complex64), 1)


class TestDensityMatrixFromStateVector:
    def test_no_indices_is_outer_product(self):
        v = np.array([1, 1], dtype=np.complex64) / np.sqrt(2)
        np.testing.assert_allclose(density_matrix_from_state_vector(v), np.full((2, 2), 0.5))

    def test_partial_trace_product_state(self):
        state = np.zeros(4, dtype=np.complex64)
        state[0] = state[1] = 1 / np.sqrt(2)  # |0>|+>
        rho = density_matrix_from_state_vector(state, [0])
        np.testing.assert_allclose(rho, np.diag([1.0, 0.0]))

    def test_partial_trace_bell_gives_maximally_mixed(self):
        rho = density_matrix_from_state_vector(_bell_vector(), [0])
        np.testing.assert_allclose(rho, np.eye(2) / 2)

    def test_full_bell_density_matrix(self):
        rho = density_matrix_from_state_vector(_bell_vector(), [0, 1])
        expected = np.outer(_bell_vector(), np.conj(_bell_vector()))
        np.testing.assert_allclose(rho, expected)

    def test_index_order_swaps_qudits(self):
        v = np.array([1, 0, 1j, 0], dtype=np.complex64) / np.sqrt(2)
        rho01 = density_matrix_from_state_vector(v, [0, 1])
        rho10 = density_matrix_from_state_vector(v, [1, 0])
        swapped = rho01.reshape(2, 2, 2, 2).transpose(1, 0, 3, 2).reshape(4, 4)
        np.testing.assert_allclose(rho10, swapped)
        assert not np.allclose(rho10, rho01)

    def test_qudit_shape(self):
        v = np.zeros(9, dtype=np.complex64)
        v[0] = 1
        rho = density_matrix_from_state_vector(v, [0, 1], qid_shape=(3, 3))
        assert rho.shape == (9, 9)

    def test_negative_index(self):
        with pytest.raises(IndexError, match="Negative"):
            density_matrix_from_state_vector(_bell_vector(), [-1])

    def test_out_of_range_index(self):
        with pytest.raises(IndexError):
            density_matrix_from_state_vector(_bell_vector(), [2])

    def test_bad_size(self):
        with pytest.raises(ValueError):
            density_matrix_from_state_vector(np.ones(3), [0])


# ---------------------------------------------------------------------------
# dirac notation
# ---------------------------------------------------------------------------
class TestDiracNotation:
    def test_basis_state(self):
        assert dirac_notation(np.array([1, 0], dtype=np.complex64)) == "|0⟩"

    def test_superposition(self):
        v = np.array([1, 1], dtype=np.complex64) / np.sqrt(2)
        assert dirac_notation(v) == "0.71|0⟩ + 0.71|1⟩"

    def test_negative_coefficient(self):
        v = np.array([1, -1], dtype=np.complex64) / np.sqrt(2)
        assert dirac_notation(v) == "0.71|0⟩ - 0.71|1⟩"

    def test_imaginary_only(self):
        assert dirac_notation(np.array([1j, 0], dtype=np.complex64)) == "1j|0⟩"

    def test_zero_vector(self):
        assert dirac_notation(np.zeros(2, dtype=np.complex64)) == "0"

    def test_complex_coefficients(self):
        v = np.array([0.5 + 0.5j, -0.5 - 0.5j])
        assert dirac_notation(v) == "(0.5+0.5j)|0⟩ + (-0.5-0.5j)|1⟩"

    def test_decimals(self):
        v = np.array([1, 1], dtype=np.complex64) / np.sqrt(2)
        assert dirac_notation(v, decimals=3) == "0.707|0⟩ + 0.707|1⟩"

    def test_multiqubit(self):
        v = np.zeros(4, dtype=np.complex64)
        v[3] = 1
        assert dirac_notation(v) == "|11⟩"

    def test_qudit_digit_separator(self):
        v = np.zeros(20, dtype=np.complex64)
        v[8] = 1
        assert dirac_notation(v, qid_shape=(10, 2)) == "|4,0⟩"

    def test_size_mismatch(self):
        with pytest.raises(ValueError, match="incorrect size"):
            dirac_notation(np.array([1, 0], dtype=np.complex64), qid_shape=(2, 2))


# ---------------------------------------------------------------------------
# to_valid_state_vector
# ---------------------------------------------------------------------------
class TestToValidStateVector:
    def test_int_basis_state(self):
        np.testing.assert_allclose(to_valid_state_vector(0, 1), [1, 0])
        np.testing.assert_allclose(to_valid_state_vector(1, 1), [0, 1])

    def test_int_infers_single_qudit(self):
        np.testing.assert_allclose(to_valid_state_vector(3), [0, 0, 0, 1])

    def test_array(self):
        out = to_valid_state_vector(np.array([1, 0], dtype=np.complex64), 1)
        np.testing.assert_allclose(out, [1, 0])

    def test_returns_new_array(self):
        v = np.array([1, 0], dtype=np.complex64)
        assert to_valid_state_vector(v, 1) is not v

    def test_qid_shape(self):
        out = to_valid_state_vector([1 + 0j, 0j, 0j], qid_shape=(3,))
        np.testing.assert_allclose(out, [1, 0, 0])

    def test_product_state(self):
        out = to_valid_state_vector(_kets(0, 1))
        np.testing.assert_allclose(out, [0, 1, 0, 0])

    def test_infer_failure(self):
        with pytest.raises(ValueError, match="Failed to infer the qid shape"):
            to_valid_state_vector([0, 1])

    def test_num_qubits_len_mismatch(self):
        with pytest.raises(ValueError, match="num_qubits != len"):
            to_valid_state_vector(np.ones(4, dtype=np.complex64) / 2, 1, qid_shape=(2, 2))

    def test_dtype_conversion(self):
        out = to_valid_state_vector(np.array([1, 0], dtype=np.complex128), 1, dtype=np.complex64)
        assert out.dtype == np.complex64

    def test_not_normalized(self):
        with pytest.raises(ValueError, match="not normalized"):
            to_valid_state_vector(np.array([1, 1], dtype=np.complex64), 1)

    def test_int_out_of_range(self):
        with pytest.raises(ValueError, match="out of range"):
            to_valid_state_vector(2, 1)


# ---------------------------------------------------------------------------
# validators
# ---------------------------------------------------------------------------
class TestValidateNormalizedStateVector:
    def test_valid(self):
        validate_normalized_state_vector(np.array([1, 0], dtype=np.complex64), qid_shape=(2,))

    def test_bad_dtype(self):
        with pytest.raises(ValueError, match="invalid dtype"):
            validate_normalized_state_vector(
                np.array([1, 0], dtype=np.complex128), qid_shape=(2,), dtype=np.complex64
            )

    def test_bad_size(self):
        with pytest.raises(ValueError, match="incorrect size"):
            validate_normalized_state_vector(np.array([1, 0], dtype=np.complex64), qid_shape=(2, 2))

    def test_not_normalized(self):
        with pytest.raises(ValueError, match="not normalized"):
            validate_normalized_state_vector(np.array([1, 1], dtype=np.complex64), qid_shape=(2,))

    def test_atol(self):
        validate_normalized_state_vector(
            np.array([1, 1e-3], dtype=np.complex64), qid_shape=(2,), atol=1e-2
        )


class TestValidateQidShape:
    def test_infer_qubits(self):
        assert validate_qid_shape(np.ones(4), None) == (2, 2)

    def test_explicit(self):
        assert validate_qid_shape(np.ones(6), (2, 3)) == (2, 3)

    def test_bad_size(self):
        with pytest.raises(ValueError):
            validate_qid_shape(np.ones(3), None)

    def test_explicit_mismatch(self):
        with pytest.raises(ValueError):
            validate_qid_shape(np.ones(6), (2, 2))


class TestValidateIndices:
    def test_ok(self):
        validate_indices(3, [0, 1, 2])

    def test_negative(self):
        with pytest.raises(IndexError, match="Negative"):
            validate_indices(3, [-1])

    def test_out_of_range(self):
        with pytest.raises(IndexError, match="Out of range"):
            validate_indices(3, [3])


class TestValidateDensityMatrix:
    def test_valid(self):
        validate_density_matrix(np.diag([1.0, 0.0]).astype(np.complex64), qid_shape=(2,))

    def test_bad_dtype(self):
        with pytest.raises(ValueError, match="Incorrect dtype"):
            validate_density_matrix(np.diag([1.0, 0.0]), qid_shape=(2,), dtype=np.complex64)

    def test_bad_shape(self):
        with pytest.raises(ValueError, match="Incorrect shape"):
            validate_density_matrix(np.diag([1.0, 0.0]).astype(np.complex64), qid_shape=(2, 2))

    def test_not_hermitian(self):
        rho = np.array([[1, 1], [0, 0]], dtype=np.complex64)
        with pytest.raises(ValueError, match="not Hermitian"):
            validate_density_matrix(rho, qid_shape=(2,))

    def test_bad_trace(self):
        with pytest.raises(ValueError, match="trace 1"):
            validate_density_matrix(np.diag([1.0, 1.0]).astype(np.complex64), qid_shape=(2,))

    def test_not_psd(self):
        rho = np.diag([1.5, -0.5]).astype(np.complex64)
        with pytest.raises(ValueError, match="positive semidefinite"):
            validate_density_matrix(rho, qid_shape=(2,))


# ---------------------------------------------------------------------------
# to_valid_density_matrix
# ---------------------------------------------------------------------------
class TestToValidDensityMatrix:
    def test_matrix(self):
        rho = np.diag([1.0, 0.0]).astype(np.complex64)
        np.testing.assert_allclose(to_valid_density_matrix(rho, 1), rho)

    def test_state_vector(self):
        out = to_valid_density_matrix(np.array([1, 0], dtype=np.complex64), 1)
        np.testing.assert_allclose(out, np.diag([1.0, 0.0]))

    def test_computational_basis_int(self):
        out = to_valid_density_matrix(0, 2)
        assert out.shape == (4, 4)
        assert out[0, 0] == 1

    def test_state_tensor_is_reshaped(self):
        v = _bell_vector()
        tensor = np.outer(v, np.conj(v)).reshape(2, 2, 2, 2)
        out = to_valid_density_matrix(tensor, qid_shape=(2, 2))
        assert out.shape == (4, 4)
        np.testing.assert_allclose(out, np.outer(v, np.conj(v)))

    def test_requires_shape(self):
        with pytest.raises(ValueError, match="num_qubits or qid_shape"):
            to_valid_density_matrix(np.diag([1.0, 0.0]).astype(np.complex64))

    def test_shape_disagreement(self):
        with pytest.raises(ValueError, match="num_qubits != len"):
            to_valid_density_matrix(
                np.diag([1.0, 0.0]).astype(np.complex64), 1, qid_shape=(2, 2)
            )


class TestQidShapeFromArgs:
    def test_num_qubits(self):
        assert qstates._qid_shape_from_args(3, None) == (2, 2, 2)

    def test_qid_shape(self):
        assert qstates._qid_shape_from_args(None, (2, 3)) == (2, 3)

    def test_agreeing(self):
        assert qstates._qid_shape_from_args(2, (2, 2)) == (2, 2)

    def test_both_none(self):
        with pytest.raises(ValueError, match="num_qubits or qid_shape"):
            qstates._qid_shape_from_args(None, None)

    def test_disagreement(self):
        with pytest.raises(ValueError, match="num_qubits != len"):
            qstates._qid_shape_from_args(1, (2, 2))


# ---------------------------------------------------------------------------
# one_hot / eye_tensor
# ---------------------------------------------------------------------------
class TestOneHot:
    def test_default_index_int_shape(self):
        np.testing.assert_array_equal(one_hot(shape=4, dtype=int), [1, 0, 0, 0])

    def test_default_index_tuple_shape(self):
        out = one_hot(shape=(2, 3), dtype=float)
        assert out.shape == (2, 3)
        assert out[0, 0] == 1
        assert out.sum() == 1

    def test_explicit_index(self):
        np.testing.assert_array_equal(one_hot(index=2, shape=(3,), dtype=int), [0, 0, 1])

    def test_tuple_index(self):
        out = one_hot(index=(1, 2), shape=(2, 3), dtype=int)
        assert out[1, 2] == 1
        assert out.sum() == 1

    def test_custom_value(self):
        np.testing.assert_allclose(one_hot(index=1, shape=(3,), value=5, dtype=float), [0, 5, 0])

    def test_dtype(self):
        assert one_hot(shape=(2,), dtype=np.complex64).dtype == np.complex64


class TestEyeTensor:
    def test_shape(self):
        assert eye_tensor((2, 2, 2), dtype=np.complex64).shape == (2, 2, 2, 2, 2, 2)

    def test_identity_content(self):
        t = eye_tensor((2, 2), dtype=int)
        assert t.shape == (2, 2, 2, 2)
        assert t.sum() == 4
        for i in range(4):
            idx = np.unravel_index(i, (2, 2))
            assert t[idx + idx] == 1

    def test_dtype(self):
        assert eye_tensor((2,), dtype=np.complex128).dtype == np.complex128


# ---------------------------------------------------------------------------
# refinement pass: extra edge cases and stronger invariants
# ---------------------------------------------------------------------------
class TestRefinementQuantumState:
    def test_state_tensor_values(self):
        qs = quantum_state([0, 1], (2, 2))
        tensor = qs.state_tensor()
        assert tensor.shape == (2, 2)
        assert tensor[0, 1] == 1
        assert tensor.sum() == 1

    def test_state_vector_or_density_matrix_tensor(self):
        qs = quantum_state([1, 0], (2, 2))
        flat = qs.state_vector_or_density_matrix()
        assert flat.shape == (4,)
        assert flat[2] == 1

    def test_qudit_density_matrix(self):
        rho = np.diag([0.0, 1.0, 0.0]).astype(np.complex64)
        qs = QuantumState(rho, (3,))
        assert qs.qid_shape == (3,)
        assert qs._is_density_matrix()
        np.testing.assert_allclose(qs.density_matrix(), rho)

    def test_tensor_validate_branch(self):
        tensor = np.zeros((2, 2), dtype=np.complex64)
        tensor[1, 1] = 1
        qs = QuantumState(tensor, (2, 2), validate=False)
        qs.validate()
        assert qs.state_tensor()[1, 1] == 1

    def test_incompatible_shape_message(self):
        with pytest.raises(ValueError, match="not compatible"):
            QuantumState(np.zeros((2, 3), dtype=np.complex64), (2,))

    def test_dtype_property_state_vector(self):
        data = np.array([1, 0], dtype=np.complex64)
        assert QuantumState(data, (2,)).dtype == np.complex64


class TestRefinementFactory:
    def test_atol_is_forwarded(self):
        v = np.array([1, 0.1], dtype=np.complex64)
        with pytest.raises(ValueError, match="not normalized"):
            quantum_state(v, (2,))
        assert quantum_state(v, (2,), atol=1e-1).qid_shape == (2,)

    def test_int_basis_dtype_override(self):
        qs = quantum_state(1, (2,), dtype=np.complex128)
        assert qs.dtype == np.complex128
        np.testing.assert_allclose(qs.state_vector(), [0, 1])

    def test_product_state_with_matching_shape(self):
        qs = quantum_state(_kets(0, 1), (2, 2))
        np.testing.assert_allclose(qs.state_vector(), [0, 1, 0, 0])

    def test_bool_per_qudit_values(self):
        qs = quantum_state([True, False], (2, 2))
        assert qs.state_tensor()[1, 0] == 1

    def test_returns_quantum_state_instance(self):
        assert isinstance(quantum_state(0, (2,)), QuantumState)

    def test_infer_qid_shape_of_density_matrix_state(self):
        rho = np.eye(2, dtype=np.complex64) / 2
        assert infer_qid_shape(density_matrix(rho, (2,))) == (2,)


class TestRefinementConversions:
    def test_to_valid_state_vector_accepts_list_qid_shape(self):
        out = to_valid_state_vector([1 + 0j, 0j, 0j, 0j], qid_shape=[2, 2])
        assert out.shape == (4,)
        np.testing.assert_allclose(out, [1, 0, 0, 0])

    def test_to_valid_density_matrix_returns_same_object(self):
        rho = np.diag([1.0, 0.0]).astype(np.complex64)
        assert to_valid_density_matrix(rho, 1) is rho

    def test_to_valid_density_matrix_full_qid_shape(self):
        rho = np.diag([1.0, 0.0, 0.0, 0.0]).astype(np.complex64)
        out = to_valid_density_matrix(rho, qid_shape=(2, 2))
        assert out.shape == (4, 4)
        np.testing.assert_allclose(out, rho)

    def test_to_valid_density_matrix_wrong_size_matrix_falls_back(self):
        with pytest.raises(ValueError, match="not normalized"):
            to_valid_density_matrix(np.eye(2, dtype=np.complex64) / 2, 2)


class TestRefinementDirac:
    def test_explicit_qid_shape(self):
        v = np.zeros(4, dtype=np.complex64)
        v[2] = 1
        assert dirac_notation(v, qid_shape=(2, 2)) == "|10⟩"

    def test_single_qudit(self):
        assert dirac_notation(np.array([0, 1, 0], dtype=np.complex64), qid_shape=(3,)) == "|1⟩"

    def test_tiny_imaginary_treated_as_real(self):
        assert dirac_notation(np.array([1 + 1e-9j, 0], dtype=np.complex64)) == "|0⟩"


class TestRefinementValidators:
    def test_validate_normalized_state_vector_qudit(self):
        v = one_hot(shape=(12,), dtype=np.complex64)
        validate_normalized_state_vector(v, qid_shape=(3, 4))

    def test_validate_qid_shape_returns_tuple(self):
        assert isinstance(validate_qid_shape(np.ones(4), None), tuple)

    def test_validate_density_matrix_qudit(self):
        validate_density_matrix(np.diag([1.0, 0.0, 0.0]).astype(np.complex64), qid_shape=(3,))

    def test_validate_density_matrix_within_atol(self):
        rho = np.array([[1, 1e-9], [0, 0]], dtype=np.complex64)
        validate_density_matrix(rho, qid_shape=(2,))


class TestRefinementBloch:
    def test_three_qubit_indices(self):
        state = np.zeros(8, dtype=np.complex64)
        state[1] = 1  # |001>
        np.testing.assert_allclose(bloch_vector_from_state_vector(state, 0), [0, 0, 1])
        np.testing.assert_allclose(bloch_vector_from_state_vector(state, 2), [0, 0, -1])


class TestRefinementDensityFromVector:
    def test_indices_accept_tuple(self):
        rho_a = density_matrix_from_state_vector(_bell_vector(), (0,))
        rho_b = density_matrix_from_state_vector(_bell_vector(), [0])
        np.testing.assert_allclose(rho_a, rho_b)

    def test_indices_accept_generator(self):
        rho = density_matrix_from_state_vector(_bell_vector(), iter([0]))
        np.testing.assert_allclose(rho, np.eye(2) / 2)


class TestRefinementOneHot:
    def test_returns_ndarray(self):
        assert isinstance(one_hot(shape=3, dtype=int), np.ndarray)

    def test_default_value_is_one(self):
        assert one_hot(index=0, shape=(3,), dtype=int)[0] == 1


# ---------------------------------------------------------------------------
# final refinement pass
# ---------------------------------------------------------------------------
class TestFinalEdges:
    def test_quantum_state_atol_constructor(self):
        data = np.array([1, 0.1], dtype=np.complex64)
        with pytest.raises(ValueError, match="not normalized"):
            QuantumState(data, (2,))
        assert QuantumState(data, (2,), atol=1e-1).qid_shape == (2,)

    def test_quantum_state_infers_single_qudit(self):
        assert QuantumState(np.array([1, 0, 0], dtype=np.complex64)).qid_shape == (3,)

    def test_density_matrix_qudit_shape(self):
        rho = np.eye(6, dtype=np.complex64) / 6
        qs = density_matrix(rho, qid_shape=(2, 3))
        assert qs.qid_shape == (2, 3)

    def test_dirac_negative_one(self):
        assert dirac_notation(np.array([-1, 0], dtype=np.complex64)) == "-1|0⟩"

    def test_dirac_mixed_complex(self):
        assert dirac_notation(np.array([1 + 1j, 0], dtype=np.complex64)) == "(1+1j)|0⟩"

    def test_one_hot_default_index_3d(self):
        out = one_hot(shape=(2, 2, 2), dtype=int)
        assert out[0, 0, 0] == 1
        assert out.sum() == 1

    def test_eye_tensor_single_qudit(self):
        t = eye_tensor((3,), dtype=int)
        assert t.shape == (3, 3)
        assert t.sum() == 3

    def test_bloch_with_qudit_shape(self):
        v = one_hot(shape=(2, 3), dtype=np.complex64)
        np.testing.assert_allclose(bloch_vector_from_state_vector(v, 0, qid_shape=(2, 3)), [0, 0, 1])

    def test_density_matrix_from_state_vector_index_infers_shape(self):
        state = np.zeros(8, dtype=np.complex64)
        state[0] = 1
        rho = density_matrix_from_state_vector(state, [0])
        np.testing.assert_allclose(rho, np.diag([1.0, 0.0]))

    def test_to_valid_state_vector_num_qubits_and_shape(self):
        data = np.ones(4, dtype=np.complex64) / 2
        out = to_valid_state_vector(data, 2, qid_shape=(2, 2))
        assert out.shape == (4,)

    def test_to_valid_density_matrix_from_qudit_vector(self):
        v = one_hot(shape=(6,), dtype=np.complex64)
        out = to_valid_density_matrix(v, qid_shape=(2, 3))
        assert out.shape == (6, 6)
        assert out[0, 0] == 1

    def test_validate_indices_empty(self):
        validate_indices(0, [])

    def test_validate_qid_shape_power_of_two_mismatch(self):
        with pytest.raises(ValueError):
            validate_qid_shape(np.ones(4), (3, 3))
