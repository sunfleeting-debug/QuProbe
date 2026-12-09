"""Deterministic pytest suite for ``cirq.linalg.decompositions``.

All symbols are imported from the *installed* package ``cirq.linalg.decompositions``
(never from ``target_source_readonly``).
"""

from __future__ import annotations

import math
import warnings

import matplotlib

matplotlib.use("Agg")  # Must precede pyplot use; keeps tests headless.

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

import cirq  # noqa: E402
import cirq.testing  # noqa: E402
from cirq.linalg import decompositions as d  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _rng(seed: int = 1234) -> np.random.RandomState:
    return np.random.RandomState(seed)


def _random_su2(seed: int) -> np.ndarray:
    """A deterministic random SU(2) matrix (unit determinant)."""
    u = cirq.testing.random_unitary(2, random_state=_rng(seed))
    return u / np.sqrt(np.linalg.det(u))


def _random_unitary(n: int, seed: int) -> np.ndarray:
    return cirq.testing.random_unitary(n, random_state=_rng(seed))


def _assert_is_unitary(mat: np.ndarray, atol: float = 1e-8) -> None:
    n = mat.shape[0]
    np.testing.assert_allclose(mat.conj().T @ mat, np.eye(n), atol=atol)


# ---------------------------------------------------------------------------
# Module level constants
# ---------------------------------------------------------------------------

class TestModuleConstants:
    def test_magic_shape(self):
        assert d.MAGIC.shape == (4, 4)

    def test_magic_is_unitary(self):
        _assert_is_unitary(d.MAGIC)

    def test_magic_is_symmetric(self):
        np.testing.assert_allclose(d.MAGIC, d.MAGIC.T)

    def test_magic_conj_t_is_dagger(self):
        np.testing.assert_allclose(d.MAGIC_CONJ_T, np.conj(d.MAGIC.T))
        np.testing.assert_allclose(d.MAGIC_CONJ_T @ d.MAGIC, np.eye(4), atol=1e-12)

    def test_yy_definition(self):
        expected = np.array(
            [[0, 0, 0, -1], [0, 0, 1, 0], [0, 1, 0, 0], [-1, 0, 0, 0]], dtype=float
        )
        np.testing.assert_array_equal(d.YY, expected)
        assert np.allclose(d.YY.imag, 0)

    def test_yy_is_antisymmetric_and_involutory(self):
        np.testing.assert_allclose(d.YY, -d.YY.T)
        np.testing.assert_allclose(d.YY @ d.YY, np.eye(4), atol=1e-12)

    def test_yy_equals_kron_iy_real(self):
        y = np.array([[0, -1j], [1j, 0]])
        np.testing.assert_allclose(d.YY, np.kron(np.eye(2), y).real, atol=1e-12)

    def test_kak_magic_matches_magic(self):
        np.testing.assert_array_equal(d.KAK_MAGIC, d.MAGIC)
        np.testing.assert_allclose(d.KAK_MAGIC_DAG, np.conj(d.KAK_MAGIC.T))
        np.testing.assert_allclose(d.KAK_MAGIC_DAG @ d.KAK_MAGIC, np.eye(4), atol=1e-12)

    def test_kak_gamma_values(self):
        assert d.KAK_GAMMA.shape == (4, 4)
        expected = (
            np.array([[1, 1, 1, 1], [1, 1, -1, -1], [-1, 1, -1, 1], [1, -1, -1, 1]]) * 0.25
        )
        np.testing.assert_array_equal(d.KAK_GAMMA, expected)

    def test_kak_gamma_is_involution(self):
        np.testing.assert_allclose(d.KAK_GAMMA @ d.KAK_GAMMA, np.eye(4), atol=1e-12)


# ---------------------------------------------------------------------------
# Private matrix helpers
# ---------------------------------------------------------------------------

class TestPrivateMatrixHelpers:
    @pytest.mark.parametrize("angle", [0.0, 0.3, math.pi / 2, math.pi, -1.2, 7.5])
    def test_phase_matrix(self, angle):
        out = d._phase_matrix(angle)
        np.testing.assert_allclose(out, np.diag([1, np.exp(1j * angle)]))
        _assert_is_unitary(out)

    def test_phase_matrix_is_diagonal(self):
        out = d._phase_matrix(0.7)
        np.testing.assert_array_equal(out, np.diag(np.diag(out)))

    @pytest.mark.parametrize("angle", [0.0, 0.3, math.pi / 2, math.pi, -1.2, 4.0])
    def test_rotation_matrix(self, angle):
        out = d._rotation_matrix(angle)
        c, s = math.cos(angle), math.sin(angle)
        np.testing.assert_allclose(out, np.array([[c, -s], [s, c]]))
        assert out.dtype == float
        np.testing.assert_allclose(out @ out.T, np.eye(2), atol=1e-12)

    def test_rotation_matrix_is_special_orthogonal(self):
        out = d._rotation_matrix(0.9)
        np.testing.assert_allclose(np.linalg.det(out), 1.0, atol=1e-12)

# ---------------------------------------------------------------------------
# deconstruct_single_qubit_matrix_into_angles
# ---------------------------------------------------------------------------

class TestDeconstructSingleQubitMatrixIntoAngles:
    @pytest.mark.parametrize(
        "gate",
        [cirq.I, cirq.X, cirq.Y, cirq.Z, cirq.H, cirq.S, cirq.T,
         cirq.X ** 0.3, cirq.Y ** 0.123, cirq.Z ** 0.77, cirq.H ** 0.25],
    )
    def test_reconstructs_zyz(self, gate):
        mat = cirq.unitary(gate)
        phi0, phi1, phi2 = d.deconstruct_single_qubit_matrix_into_angles(mat)
        rebuilt = (
            cirq.unitary(cirq.Z ** (phi2 / np.pi))
            @ cirq.unitary(cirq.Y ** (phi1 / np.pi))
            @ cirq.unitary(cirq.Z ** (phi0 / np.pi))
        )
        np.testing.assert_allclose(rebuilt, mat, atol=1e-8)

    def test_returns_three_floats(self):
        result = d.deconstruct_single_qubit_matrix_into_angles(cirq.unitary(cirq.X))
        assert len(result) == 3
        assert all(isinstance(v, float) for v in result)

    def test_identity_returns_zeros(self):
        assert d.deconstruct_single_qubit_matrix_into_angles(np.eye(2)) == (0.0, 0.0, 0.0)

    def test_middle_angle_zero_for_z_rotations(self):
        _, phi1, _ = d.deconstruct_single_qubit_matrix_into_angles(cirq.unitary(cirq.Z ** 0.25))
        assert abs(phi1) < 1e-8

    def test_middle_angle_pi_over_two_for_hadamard(self):
        _, phi1, _ = d.deconstruct_single_qubit_matrix_into_angles(cirq.unitary(cirq.H))
        assert abs(abs(phi1) - math.pi / 2) < 1e-8

    def test_random_unitaries(self):
        for seed in range(5):
            mat = _random_unitary(2, seed)
            phi0, phi1, phi2 = d.deconstruct_single_qubit_matrix_into_angles(mat)
            rebuilt = (
                cirq.unitary(cirq.Z ** (phi2 / np.pi))
                @ cirq.unitary(cirq.Y ** (phi1 / np.pi))
                @ cirq.unitary(cirq.Z ** (phi0 / np.pi))
            )
            np.testing.assert_allclose(rebuilt, mat, atol=1e-7)


# ---------------------------------------------------------------------------
# unitary_eig
# ---------------------------------------------------------------------------

class TestUnitaryEig:
    @pytest.mark.parametrize("gate", [cirq.X, cirq.Y, cirq.Z, cirq.H, cirq.S, cirq.X ** 0.3])
    def test_eigen_reconstruction(self, gate):
        mat = cirq.unitary(gate)
        vals, vecs = d.unitary_eig(mat)
        np.testing.assert_allclose(vecs @ np.diag(vals) @ vecs.conj().T, mat, atol=1e-8)

    def test_eigenvectors_orthonormal(self):
        _, vecs = d.unitary_eig(cirq.unitary(cirq.X))
        _assert_is_unitary(vecs)

    def test_shapes(self):
        vals, vecs = d.unitary_eig(cirq.unitary(cirq.Y))
        assert vals.shape == (2,)
        assert vecs.shape == (2, 2)

    def test_hermitian_matrix_has_real_eigenvalues(self):
        vals, _ = d.unitary_eig(cirq.unitary(cirq.H))
        np.testing.assert_allclose(vals.imag, 0, atol=1e-8)

    def test_random_unitary(self):
        mat = _random_unitary(4, 3)
        vals, vecs = d.unitary_eig(mat)
        _assert_is_unitary(vecs)
        np.testing.assert_allclose(vecs @ np.diag(vals) @ vecs.conj().T, mat, atol=1e-8)

    def test_non_normal_raises(self):
        with pytest.raises(ValueError):
            d.unitary_eig(np.array([[0.0, 1.0], [0.0, 0.0]]))

    def test_non_normal_allowed_without_precondition(self):
        vals, vecs = d.unitary_eig(np.array([[0.0, 1.0], [0.0, 0.0]]), check_preconditions=False)
        assert vals.shape == (2,)
        assert vecs.shape == (2, 2)

    def test_atol_forwarded(self):
        mat = np.array([[0.0, 1e-3], [0.0, 0.0]])
        with pytest.raises(ValueError):
            d.unitary_eig(mat)
        vals, _ = d.unitary_eig(mat, atol=1e-4)
        assert vals.shape == (2,)


# ---------------------------------------------------------------------------
# map_eigenvalues
# ---------------------------------------------------------------------------

class TestMapEigenvalues:
    def test_squaring_matches_matmul(self):
        mat = cirq.unitary(cirq.X ** 0.3)
        np.testing.assert_allclose(d.map_eigenvalues(mat, lambda x: x * x), mat @ mat, atol=1e-8)

    def test_identity_function_returns_same(self):
        mat = cirq.unitary(cirq.H)
        np.testing.assert_allclose(d.map_eigenvalues(mat, lambda x: x), mat, atol=1e-8)

    def test_exponential_map_on_eigenvalues(self):
        mat = cirq.unitary(cirq.Z)
        out = d.map_eigenvalues(mat, np.exp)
        np.testing.assert_allclose(
            np.sort(d.unitary_eig(out)[0]), np.sort(np.exp(d.unitary_eig(mat)[0])), atol=1e-8
        )

    def test_preserves_shape(self):
        mat = _random_unitary(4, 7)
        assert d.map_eigenvalues(mat, lambda x: x).shape == mat.shape

    def test_hermitian_result_for_real_function(self):
        out = d.map_eigenvalues(cirq.unitary(cirq.X), lambda x: np.abs(x))
        np.testing.assert_allclose(out, out.conj().T, atol=1e-8)

    def test_non_normal_raises(self):
        with pytest.raises(ValueError):
            d.map_eigenvalues(np.array([[0.0, 1.0], [0.0, 0.0]]), lambda x: x)

    def test_atol_keyword_accepted(self):
        mat = cirq.unitary(cirq.X)
        np.testing.assert_allclose(d.map_eigenvalues(mat, lambda x: x, atol=1e-6), mat, atol=1e-8)

# ---------------------------------------------------------------------------
# kron_factor_4x4_to_2x2s
# ---------------------------------------------------------------------------

class TestKronFactor4x4To2x2s:
    @pytest.mark.parametrize(
        "gate_a,gate_b",
        [(cirq.X, cirq.Y), (cirq.H, cirq.Z), (cirq.S, cirq.T),
         (cirq.X ** 0.3, cirq.Y ** 0.7)],
    )
    def test_factors_product(self, gate_a, gate_b):
        prod = np.kron(cirq.unitary(gate_a), cirq.unitary(gate_b))
        g, f1, f2 = d.kron_factor_4x4_to_2x2s(prod)
        np.testing.assert_allclose(g * np.kron(f1, f2), prod, atol=1e-8)

    def test_factors_have_unit_determinant(self):
        prod = np.kron(cirq.unitary(cirq.X ** 0.2), cirq.unitary(cirq.Z ** 0.4))
        _, f1, f2 = d.kron_factor_4x4_to_2x2s(prod)
        np.testing.assert_allclose(np.linalg.det(f1), 1.0, atol=1e-8)
        np.testing.assert_allclose(np.linalg.det(f2), 1.0, atol=1e-8)

    def test_identity_input(self):
        g, f1, f2 = d.kron_factor_4x4_to_2x2s(np.eye(4))
        np.testing.assert_allclose(g * np.kron(f1, f2), np.eye(4), atol=1e-8)

    def test_cz_factors(self):
        cz = np.diag([1.0, 1.0, 1.0, -1.0]).astype(complex)
        g, f1, f2 = d.kron_factor_4x4_to_2x2s(cz)
        np.testing.assert_allclose(g * np.kron(f1, f2), cz, atol=1e-8)

    def test_non_product_raises(self):
        with pytest.raises(ValueError):
            d.kron_factor_4x4_to_2x2s(_random_unitary(4, 11))

    def test_tolerance_kwargs(self):
        prod = np.kron(cirq.unitary(cirq.X ** 0.2), cirq.unitary(cirq.Y ** 0.35))
        g, f1, f2 = d.kron_factor_4x4_to_2x2s(prod, rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(g * np.kron(f1, f2), prod, atol=1e-9)


# ---------------------------------------------------------------------------
# so4_to_magic_su2s
# ---------------------------------------------------------------------------

class TestSo4ToMagicSu2s:
    @staticmethod
    def _so4_from_su2(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return (d.MAGIC_CONJ_T @ np.kron(a, b) @ d.MAGIC).real

    def test_roundtrip(self):
        a = cirq.unitary(cirq.rx(0.3))
        b = cirq.unitary(cirq.ry(0.7))
        a2, b2 = d.so4_to_magic_su2s(self._so4_from_su2(a, b))
        np.testing.assert_allclose(a2, a, atol=1e-8)
        np.testing.assert_allclose(b2, b, atol=1e-8)

    def test_outputs_are_su2(self):
        a = cirq.unitary(cirq.rz(0.4))
        b = cirq.unitary(cirq.rx(-1.1))
        a2, b2 = d.so4_to_magic_su2s(self._so4_from_su2(a, b))
        _assert_is_unitary(a2)
        _assert_is_unitary(b2)
        np.testing.assert_allclose(np.linalg.det(a2), 1.0, atol=1e-8)
        np.testing.assert_allclose(np.linalg.det(b2), 1.0, atol=1e-8)

    def test_identity_gives_identity_pair(self):
        a2, b2 = d.so4_to_magic_su2s(self._so4_from_su2(np.eye(2), np.eye(2)))
        np.testing.assert_allclose(a2, b2, atol=1e-8)

    def test_bad_shape_raises(self):
        with pytest.raises(ValueError):
            d.so4_to_magic_su2s(np.eye(3))

    def test_not_special_orthogonal_raises(self):
        with pytest.raises(ValueError):
            d.so4_to_magic_su2s(np.eye(4) * 2)

    def test_check_preconditions_disabled(self):
        a = cirq.unitary(cirq.rx(0.2))
        b = cirq.unitary(cirq.ry(0.5))
        a2, b2 = d.so4_to_magic_su2s(self._so4_from_su2(a, b), check_preconditions=False)
        np.testing.assert_allclose(a2, a, atol=1e-8)
        np.testing.assert_allclose(b2, b, atol=1e-8)

    def test_tolerance_kwargs(self):
        a = cirq.unitary(cirq.rx(0.2))
        b = cirq.unitary(cirq.ry(0.5))
        a2, b2 = d.so4_to_magic_su2s(self._so4_from_su2(a, b), rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(a2, a, atol=1e-8)


# ---------------------------------------------------------------------------
# AxisAngleDecomposition
# ---------------------------------------------------------------------------

class TestAxisAngleDecomposition:
    def test_construction_normalizes_types(self):
        obj = d.AxisAngleDecomposition(angle=1, axis=(0.0, 0.0, 1.0), global_phase=1)
        assert isinstance(obj.angle, float)
        assert isinstance(obj.global_phase, complex)
        assert isinstance(obj.axis, tuple)
        assert all(isinstance(v, float) for v in obj.axis)

    def test_unnormalized_axis_raises(self):
        with pytest.raises(ValueError):
            d.AxisAngleDecomposition(angle=0.5, axis=(0.0, 0.0, 2.0), global_phase=1)

    def test_zero_axis_raises(self):
        with pytest.raises(ValueError):
            d.AxisAngleDecomposition(angle=0.5, axis=(0.0, 0.0, 0.0), global_phase=1)

    @pytest.mark.parametrize(
        "angle,axis",
        [(0.5, (1.0, 0.0, 0.0)), (math.pi, (0.0, 1.0, 0.0)), (-0.4, (0.0, 0.0, 1.0)),
         (2.0, (1 / math.sqrt(2), 0.0, 1 / math.sqrt(2)))],
    )
    def test_unitary_matches_formula(self, angle, axis):
        obj = d.AxisAngleDecomposition(angle=angle, axis=axis, global_phase=1.0)
        x, y, z = axis
        xm = np.array([[0, 1], [1, 0]])
        ym = np.array([[0, -1j], [1j, 0]])
        zm = np.diag([1, -1])
        c = math.cos(-angle / 2)
        s = math.sin(-angle / 2)
        expected = c * np.eye(2) + 1j * s * (x * xm + y * ym + z * zm)
        np.testing.assert_allclose(cirq.unitary(obj), expected, atol=1e-8)
        np.testing.assert_allclose(cirq.unitary(obj), obj._unitary_(), atol=1e-12)

    def test_global_phase_scales_unitary(self):
        obj = d.AxisAngleDecomposition(angle=0.5, axis=(0, 0, 1), global_phase=np.exp(0.3j))
        base = d.AxisAngleDecomposition(angle=0.5, axis=(0, 0, 1), global_phase=1.0)
        np.testing.assert_allclose(cirq.unitary(obj), np.exp(0.3j) * cirq.unitary(base), atol=1e-8)

    def test_canonicalize_axis_sign(self):
        obj = d.AxisAngleDecomposition(angle=1.0, axis=(-1.0, 0.0, 0.0), global_phase=1.0)
        canon = obj.canonicalize()
        assert canon.axis[0] > 0
        np.testing.assert_allclose(cirq.unitary(canon), cirq.unitary(obj), atol=1e-8)

    @pytest.mark.parametrize("angle", [0.0, 0.5, math.pi, -math.pi / 2, 10.0, -10.0, 3 * math.pi])
    def test_canonicalize_angle_range(self, angle):
        obj = d.AxisAngleDecomposition(angle=angle, axis=(0, 0, 1), global_phase=1)
        canon = obj.canonicalize()
        assert -math.pi - 1e-9 < canon.angle <= math.pi + 1e-9
        np.testing.assert_allclose(cirq.unitary(canon), cirq.unitary(obj), atol=1e-8)

    def test_canonicalize_is_idempotent(self):
        obj = d.AxisAngleDecomposition(angle=7.0, axis=(0.0, 1.0, 0.0), global_phase=np.exp(0.5j))
        once = obj.canonicalize()
        assert once == once.canonicalize()
        np.testing.assert_allclose(cirq.unitary(once), cirq.unitary(obj), atol=1e-8)

    def test_equality_axis_flip_with_angle(self):
        c = d.AxisAngleDecomposition(angle=-0.5, axis=(0, 0, -1), global_phase=1.0)
        b = d.AxisAngleDecomposition(angle=0.5, axis=(0.0, 0.0, -1.0), global_phase=1.0)
        a = d.AxisAngleDecomposition(angle=0.5, axis=(0, 0, 1), global_phase=1.0)
        assert b == c
        assert a != b

    def test_periodic_angle_equality(self):
        a = d.AxisAngleDecomposition(angle=0.5, axis=(0, 0, 1), global_phase=1.0)
        b = d.AxisAngleDecomposition(angle=0.5 + 2 * math.pi, axis=(0, 0, 1), global_phase=1.0)
        assert a == b

    def test_inequality_different_phase(self):
        a = d.AxisAngleDecomposition(angle=0.5, axis=(0, 0, 1), global_phase=1.0)
        b = d.AxisAngleDecomposition(angle=0.5, axis=(0, 0, 1), global_phase=-1.0)
        assert a != b

    def test_repr(self):
        obj = d.AxisAngleDecomposition(angle=0.5, axis=(0, 0, 1), global_phase=1.0)
        r = repr(obj)
        assert r.startswith("cirq.AxisAngleDecomposition(")
        assert "angle=" in r and "axis=" in r and "global_phase=" in r

    def test_str_contains_pi_and_axis(self):
        obj = d.AxisAngleDecomposition(angle=0.5, axis=(0, 0, 1), global_phase=1.0)
        assert "π" in str(obj) and "Z" in str(obj)


# ---------------------------------------------------------------------------
# axis_angle
# ---------------------------------------------------------------------------

class TestAxisAngle:
    @pytest.mark.parametrize(
        "gate",
        [cirq.X, cirq.Y, cirq.Z, cirq.H, cirq.S, cirq.T, cirq.X ** 0.3, cirq.Y ** 0.7],
    )
    def test_roundtrip_unitary(self, gate):
        obj = d.axis_angle(cirq.unitary(gate))
        np.testing.assert_allclose(cirq.unitary(obj), cirq.unitary(gate), atol=1e-8)

    def test_identity_singularity_returns_x_axis(self):
        obj = d.axis_angle(np.eye(2))
        assert obj.angle == 0
        assert obj.axis == (1, 0, 0)

    def test_returns_axis_angle_decomposition(self):
        assert isinstance(d.axis_angle(cirq.unitary(cirq.X)), d.AxisAngleDecomposition)

    def test_axis_is_normalized(self):
        obj = d.axis_angle(cirq.unitary(cirq.H))
        np.testing.assert_allclose(np.linalg.norm(obj.axis), 1.0, atol=1e-9)

    def test_invalid_shape_asserts(self):
        with pytest.raises(AssertionError):
            d.axis_angle(np.eye(3))

    def test_non_unitary_asserts(self):
        with pytest.raises(AssertionError):
            d.axis_angle(np.array([[2.0, 0.0], [0.0, 1.0]]))

    def test_pauli_x(self):
        obj = d.axis_angle(cirq.unitary(cirq.X))
        np.testing.assert_allclose(abs(obj.angle), math.pi, atol=1e-8)
        np.testing.assert_allclose(abs(obj.axis[0]), 1.0, atol=1e-8)

    def test_pauli_z(self):
        obj = d.axis_angle(cirq.unitary(cirq.Z))
        np.testing.assert_allclose(abs(obj.angle), math.pi, atol=1e-8)
        np.testing.assert_allclose(abs(obj.axis[2]), 1.0, atol=1e-8)

    def test_global_phase_ignored(self):
        mat = cirq.unitary(cirq.X ** 0.3)
        obj1 = d.axis_angle(mat)
        obj2 = d.axis_angle(np.exp(0.7j) * mat)
        np.testing.assert_allclose(cirq.unitary(obj1), cirq.unitary(obj2), atol=1e-8)

    def test_random_su2(self):
        for seed in range(4):
            mat = _random_su2(seed)
            obj = d.axis_angle(mat)
            np.testing.assert_allclose(cirq.unitary(obj), mat, atol=1e-8)

# ---------------------------------------------------------------------------
# KakDecomposition
# ---------------------------------------------------------------------------

class TestKakDecomposition:
    def test_default_construction(self):
        k = d.KakDecomposition(interaction_coefficients=(0.1, 0.2, 0.3))
        assert k.global_phase == complex(1)
        np.testing.assert_allclose(k.single_qubit_operations_before[0], np.eye(2))
        np.testing.assert_allclose(k.single_qubit_operations_after[1], np.eye(2))

    def test_has_unitary(self):
        k = d.KakDecomposition(interaction_coefficients=(0.1, 0.2, 0.3))
        assert k._has_unitary_() is True
        assert cirq.has_unitary(k)

    def test_unitary_matches_formula_for_identity_ops(self):
        x, y, z = 0.1, 0.2, 0.3
        k = d.KakDecomposition(interaction_coefficients=(x, y, z))
        xm = np.array([[0, 1], [1, 0]])
        ym = np.array([[0, -1j], [1j, 0]])
        zm = np.diag([1, -1])
        expected = d.map_eigenvalues(np.kron(zm, zm), lambda v: np.exp(1j * v * z))
        expected = d.map_eigenvalues(np.kron(ym, ym), lambda v: np.exp(1j * v * y)) @ expected
        expected = d.map_eigenvalues(np.kron(xm, xm), lambda v: np.exp(1j * v * x)) @ expected
        np.testing.assert_allclose(cirq.unitary(k), expected, atol=1e-8)

    def test_zero_interaction_is_identity(self):
        np.testing.assert_allclose(
            cirq.unitary(d.KakDecomposition(interaction_coefficients=(0, 0, 0))),
            np.eye(4), atol=1e-8,
        )

    def test_global_phase_scales(self):
        k1 = d.KakDecomposition(interaction_coefficients=(0.1, 0.2, 0.3))
        k2 = d.KakDecomposition(interaction_coefficients=(0.1, 0.2, 0.3), global_phase=np.exp(0.4j))
        np.testing.assert_allclose(cirq.unitary(k2), np.exp(0.4j) * cirq.unitary(k1), atol=1e-8)

    def test_equality_and_hash(self):
        k1 = d.KakDecomposition(interaction_coefficients=(0.1, 0.2, 0.3))
        k2 = d.KakDecomposition(interaction_coefficients=(0.1, 0.2, 0.3))
        k3 = d.KakDecomposition(interaction_coefficients=(0.1, 0.2, 0.4))
        assert k1 == k2
        assert k1 != k3
        assert hash(k1) == hash(k2)

    def test_equality_with_custom_ops(self):
        a = cirq.unitary(cirq.X)
        k1 = d.KakDecomposition(
            interaction_coefficients=(0.1, 0.2, 0.3),
            single_qubit_operations_before=(a, np.eye(2)),
        )
        k2 = d.KakDecomposition(
            interaction_coefficients=(0.1, 0.2, 0.3),
            single_qubit_operations_before=(a, np.eye(2)),
        )
        assert k1 == k2

    def test_repr(self):
        r = repr(d.KakDecomposition(interaction_coefficients=(0.1, 0.2, 0.3)))
        assert r.startswith("cirq.KakDecomposition(")
        assert "interaction_coefficients=" in r

    def test_str_structure(self):
        s = str(d.KakDecomposition(interaction_coefficients=(0.1, 0.2, 0.3)))
        assert s.startswith("KAK {")
        assert "before:" in s and "after:" in s

    @pytest.mark.parametrize(
        "gate", [cirq.CZ, cirq.CNOT, cirq.ISWAP, cirq.SWAP, cirq.SWAP ** 0.5]
    )
    def test_decompose_roundtrip(self, gate):
        k = d.kak_decomposition(cirq.unitary(gate))
        circuit = cirq.Circuit(k._decompose_(cirq.LineQubit.range(2)))
        np.testing.assert_allclose(cirq.unitary(circuit), cirq.unitary(k), atol=1e-8)
        np.testing.assert_allclose(cirq.unitary(k), cirq.unitary(gate), atol=1e-8)


# ---------------------------------------------------------------------------
# kak_canonicalize_vector
# ---------------------------------------------------------------------------

class TestKakCanonicalizeVector:
    @pytest.mark.parametrize(
        "xyz",
        [(0.1, 0.2, 0.3), (0.5, -0.3, 0.2), (-0.7, 0.1, 0.05), (0.0, 0.0, 0.0),
         (math.pi / 4, 0.0, -math.pi / 4), (1.0, 0.5, -0.25)],
    )
    def test_output_invariants(self, xyz):
        x, y, z = d.kak_canonicalize_vector(*xyz).interaction_coefficients
        assert abs(z) <= y + 1e-9
        assert y <= x + 1e-9
        assert x <= math.pi / 4 + 1e-9
        if abs(x - math.pi / 4) < 1e-9:
            assert z >= -1e-9

    @pytest.mark.parametrize(
        "xyz", [(0.1, 0.2, 0.3), (0.5, -0.3, 0.2), (-0.7, 0.1, 0.05), (1.0, 0.5, -0.25)]
    )
    def test_unitary_is_preserved(self, xyz):
        k = d.kak_canonicalize_vector(*xyz)
        np.testing.assert_allclose(
            cirq.unitary(k), cirq.unitary(d.KakDecomposition(interaction_coefficients=xyz)),
            atol=1e-8,
        )

    def test_returns_kak_decomposition(self):
        assert isinstance(d.kak_canonicalize_vector(0.1, 0.2, 0.3), d.KakDecomposition)

    def test_identity_stays_identity(self):
        k = d.kak_canonicalize_vector(0.0, 0.0, 0.0)
        np.testing.assert_allclose(cirq.unitary(k), np.eye(4), atol=1e-8)

    def test_ordering_descending(self):
        x, y, z = d.kak_canonicalize_vector(0.05, 0.3, 0.2).interaction_coefficients
        assert x >= y - 1e-9 >= abs(z) - 1e-9

    def test_shift_brings_into_range(self):
        assert d.kak_canonicalize_vector(0.9, 0.0, 0.0).interaction_coefficients[0] <= math.pi / 4 + 1e-9

    def test_atol_kwarg(self):
        x = d.kak_canonicalize_vector(math.pi / 4 - 1e-10, 0.0, -0.2, atol=1e-8).interaction_coefficients[0]
        assert x <= math.pi / 4 + 1e-9

    def test_canonicalize_twice_stable(self):
        k = d.kak_canonicalize_vector(0.5, -0.3, 0.2)
        k2 = d.kak_canonicalize_vector(*k.interaction_coefficients)
        np.testing.assert_allclose(k.interaction_coefficients, k2.interaction_coefficients, atol=1e-9)


# ---------------------------------------------------------------------------
# kak_decomposition
# ---------------------------------------------------------------------------

class TestKakDecompositionFunction:
    @pytest.mark.parametrize(
        "gate", [cirq.CZ, cirq.CNOT, cirq.ISWAP, cirq.SWAP, cirq.SWAP ** 0.5, cirq.XX, cirq.YY, cirq.ZZ]
    )
    def test_reconstructs_gate(self, gate):
        k = d.kak_decomposition(cirq.unitary(gate))
        np.testing.assert_allclose(cirq.unitary(k), cirq.unitary(gate), atol=1e-8)

    def test_output_is_canonical(self):
        x, y, z = d.kak_decomposition(cirq.unitary(cirq.SWAP ** 0.3)).interaction_coefficients
        assert abs(z) <= y + 1e-9 <= x + 1e-9
        assert x <= math.pi / 4 + 1e-9

    def test_passthrough_kak_decomposition(self):
        k = d.KakDecomposition(interaction_coefficients=(0.1, 0.2, 0.3))
        assert d.kak_decomposition(k) is k

    def test_accepts_gate_object(self):
        np.testing.assert_allclose(
            cirq.unitary(d.kak_decomposition(cirq.CZ)), cirq.unitary(cirq.CZ), atol=1e-8
        )

    def test_accepts_operation(self):
        q = cirq.LineQubit.range(2)
        np.testing.assert_allclose(
            cirq.unitary(d.kak_decomposition(cirq.CZ(*q))), cirq.unitary(cirq.CZ), atol=1e-8
        )

    def test_accepts_circuit(self):
        q = cirq.LineQubit.range(2)
        np.testing.assert_allclose(
            cirq.unitary(d.kak_decomposition(cirq.Circuit(cirq.CNOT(*q)))),
            cirq.unitary(cirq.CNOT), atol=1e-8,
        )

    def test_bad_shape_raises(self):
        with pytest.raises(ValueError):
            d.kak_decomposition(np.eye(3))

    def test_non_unitary_raises(self):
        with pytest.raises(ValueError):
            d.kak_decomposition(np.zeros((4, 4)))

    def test_check_preconditions_disabled(self):
        np.testing.assert_allclose(
            cirq.unitary(d.kak_decomposition(cirq.unitary(cirq.CZ), check_preconditions=False)),
            cirq.unitary(cirq.CZ), atol=1e-8,
        )

    def test_random_unitary(self):
        mat = _random_unitary(4, 42)
        np.testing.assert_allclose(cirq.unitary(d.kak_decomposition(mat)), mat, atol=1e-7)

    def test_global_phase_variations(self):
        base = cirq.unitary(cirq.ISWAP)
        for phase in (1, -1, 1j, np.exp(0.6j)):
            np.testing.assert_allclose(cirq.unitary(d.kak_decomposition(phase * base)), phase * base, atol=1e-7)


# ---------------------------------------------------------------------------
# kak_vector
# ---------------------------------------------------------------------------

class TestKakVector:
    def test_identity(self):
        np.testing.assert_allclose(d.kak_vector(np.eye(4)), (0, 0, 0), atol=1e-9)

    def test_cz(self):
        np.testing.assert_allclose(d.kak_vector(cirq.unitary(cirq.CZ)) * 4 / np.pi, (1, 0, 0), atol=1e-6)

    def test_iswap(self):
        np.testing.assert_allclose(d.kak_vector(cirq.unitary(cirq.ISWAP)) * 4 / np.pi, (1, 1, 0), atol=1e-6)

    def test_swap(self):
        np.testing.assert_allclose(d.kak_vector(cirq.unitary(cirq.SWAP)) * 4 / np.pi, (1, 1, 1), atol=1e-6)

    def test_output_shape_single(self):
        assert d.kak_vector(np.eye(4)).shape == (3,)

    def test_output_shape_batch(self):
        unitaries = np.array([cirq.unitary(cirq.CZ), cirq.unitary(cirq.ISWAP)])
        assert d.kak_vector(unitaries).shape == (2, 3)

    def test_empty_input(self):
        assert d.kak_vector(np.zeros((0, 4, 4))).shape == (0, 3)

    def test_invariants(self):
        for seed in range(5):
            x, y, z = d.kak_vector(_random_unitary(4, seed + 100))
            assert abs(z) <= y + 1e-8 <= x + 1e-8
            assert x <= math.pi / 4 + 1e-8
            if abs(x - math.pi / 4) < 1e-8:
                assert z >= -1e-8

    def test_batch_matches_single(self):
        unitaries = np.array([cirq.unitary(cirq.CZ), cirq.unitary(cirq.SWAP ** 0.5)])
        batch = d.kak_vector(unitaries)
        for i, u in enumerate(unitaries):
            np.testing.assert_allclose(batch[i], d.kak_vector(u), atol=1e-9)

    def test_global_phase_invariant(self):
        base = cirq.unitary(cirq.ISWAP)
        np.testing.assert_allclose(d.kak_vector(base), d.kak_vector(np.exp(0.9j) * base), atol=1e-6)

    def test_bad_shape_raises(self):
        with pytest.raises(ValueError):
            d.kak_vector(np.eye(2))

    def test_bad_shape_3d_raises(self):
        with pytest.raises(ValueError):
            d.kak_vector(np.zeros((2, 3, 3)))

    def test_negative_atol_raises(self):
        with pytest.raises(ValueError):
            d.kak_vector(np.eye(4), atol=-1.0)

    def test_non_unitary_raises(self):
        with pytest.raises(ValueError):
            d.kak_vector(np.zeros((4, 4)))

    def test_non_unitary_allowed_when_skipping(self):
        assert d.kak_vector(np.zeros((4, 4)), check_preconditions=False).shape == (3,)

    def test_consistent_with_canonicalizer(self):
        v = d.kak_vector(cirq.unitary(cirq.SWAP ** 0.4))
        np.testing.assert_allclose(v, d._canonicalize_kak_vector(v.reshape(1, 3), 1e-8)[0], atol=1e-9)


# ---------------------------------------------------------------------------
# _canonicalize_kak_vector
# ---------------------------------------------------------------------------

class TestCanonicalizeKakVector:
    def test_vectorized_shape(self):
        out = d._canonicalize_kak_vector(np.array([[0.5, -0.3, 0.2], [0.1, 0.2, 0.3]]), 1e-8)
        assert out.shape == (2, 3)

    def test_single_shape(self):
        assert d._canonicalize_kak_vector(np.array([[0.5, -0.3, 0.2]]), 1e-8).shape == (1, 3)

    @pytest.mark.parametrize("vec", [[0.5, -0.3, 0.2], [0.1, 0.2, 0.3], [-0.2, 0.4, 0.1], [0.6, 0.6, 0.6]])
    def test_invariants(self, vec):
        x, y, z = d._canonicalize_kak_vector(np.array([vec]), 1e-8)[0]
        assert abs(z) <= y + 1e-8
        assert y <= x + 1e-8
        assert x <= math.pi / 4 + 1e-8
        if abs(x - math.pi / 4) < 1e-6:
            assert z >= -1e-8

    def test_mod_reduces_magnitude(self):
        out = d._canonicalize_kak_vector(np.array([[3.0, 3.0, 3.0]]), 1e-8)[0]
        assert np.all(np.abs(out) <= math.pi / 4 + 1e-8)

    def test_positive_z_when_x_is_pi_over_four(self):
        out = d._canonicalize_kak_vector(np.array([[math.pi / 4, 0.0, -0.3]]), 1e-8)[0]
        assert out[2] >= -1e-8

    def test_does_not_mutate_input(self):
        k = np.array([[0.5, -0.3, 0.2]])
        original = k.copy()
        d._canonicalize_kak_vector(k, 1e-8)
        np.testing.assert_array_equal(k, original)


# ---------------------------------------------------------------------------
# num_cnots_required
# ---------------------------------------------------------------------------

class TestNumCnotsRequired:
    def test_identity_needs_zero(self):
        assert d.num_cnots_required(np.eye(4)) == 0

    def test_cz_needs_one(self):
        assert d.num_cnots_required(cirq.unitary(cirq.CZ)) == 1

    def test_cnot_needs_one(self):
        assert d.num_cnots_required(cirq.unitary(cirq.CNOT)) == 1

    def test_iswap_needs_two(self):
        assert d.num_cnots_required(cirq.unitary(cirq.ISWAP)) == 2

    def test_swap_needs_three(self):
        assert d.num_cnots_required(cirq.unitary(cirq.SWAP)) == 3

    def test_random_unitary_needs_three(self):
        assert d.num_cnots_required(_random_unitary(4, 5)) == 3

    def test_bad_shape_raises(self):
        with pytest.raises(ValueError):
            d.num_cnots_required(np.eye(3))

    def test_single_qubit_raises(self):
        with pytest.raises(ValueError):
            d.num_cnots_required(np.eye(2))

    def test_atol_kwarg(self):
        assert d.num_cnots_required(np.eye(4), atol=1e-6) == 0

    def test_result_is_int(self):
        assert isinstance(d.num_cnots_required(np.eye(4)), int)

    def test_global_phase_invariance(self):
        for phase in (1, -1, 1j):
            assert d.num_cnots_required(phase * cirq.unitary(cirq.CZ)) == 1


# ---------------------------------------------------------------------------
# _gamma
# ---------------------------------------------------------------------------

class TestGamma:
    def test_definition(self):
        u = d.transformations.to_special(cirq.unitary(cirq.CZ))
        np.testing.assert_allclose(d._gamma(u), u @ d.YY @ u.T @ d.YY, atol=1e-12)

    def test_shape(self):
        u = d.transformations.to_special(cirq.unitary(cirq.CNOT))
        assert d._gamma(u).shape == (4, 4)

    def test_special_unitary_has_real_trace(self):
        u = d.transformations.to_special(cirq.unitary(cirq.CZ))
        assert np.isclose(np.trace(d._gamma(u)).imag, 0, atol=1e-8)


# ---------------------------------------------------------------------------
# extract_right_diag
# ---------------------------------------------------------------------------

class TestExtractRightDiag:
    def test_returns_diagonal(self):
        out = d.extract_right_diag(cirq.unitary(cirq.SWAP))
        np.testing.assert_allclose(out, np.diag(np.diag(out)), atol=1e-12)

    def test_structure(self):
        diag = np.diag(d.extract_right_diag(cirq.unitary(cirq.SWAP)))
        np.testing.assert_allclose(diag[0], 1, atol=1e-8)
        np.testing.assert_allclose(diag[3], 1, atol=1e-8)
        np.testing.assert_allclose(diag[1], diag[2], atol=1e-8)

    def test_shape(self):
        assert d.extract_right_diag(cirq.unitary(cirq.CNOT)).shape == (4, 4)

    def test_unit_magnitude_entries(self):
        assert np.allclose(np.abs(np.diag(d.extract_right_diag(cirq.unitary(cirq.SWAP)))), 1, atol=1e-8)

    def test_identity_stays_identity(self):
        np.testing.assert_allclose(d.extract_right_diag(np.eye(4)), np.eye(4), atol=1e-8)


# ---------------------------------------------------------------------------
# scatter_plot_normalized_kak_interaction_coefficients
# ---------------------------------------------------------------------------

class TestScatterPlot:
    @pytest.fixture(autouse=True)
    def _close_figures(self):
        yield
        plt.close("all")

    @staticmethod
    def _new_ax():
        return plt.figure().add_subplot(111, projection="3d")

    def test_returns_supplied_ax(self):
        ax = self._new_ax()
        out = d.scatter_plot_normalized_kak_interaction_coefficients([cirq.unitary(cirq.CZ)], ax=ax)
        assert out is ax

    def test_accepts_gate_objects(self):
        ax = self._new_ax()
        out = d.scatter_plot_normalized_kak_interaction_coefficients(
            [cirq.CZ, cirq.ISWAP], ax=ax, include_frame=False
        )
        assert out is ax

    def test_accepts_circuits(self):
        q = cirq.LineQubit.range(2)
        ax = self._new_ax()
        out = d.scatter_plot_normalized_kak_interaction_coefficients(
            [cirq.Circuit(cirq.CZ(*q))], ax=ax
        )
        assert out is ax

    def test_accepts_kak_decomposition(self):
        k = d.kak_decomposition(cirq.unitary(cirq.SWAP))
        ax = self._new_ax()
        assert d.scatter_plot_normalized_kak_interaction_coefficients([k], ax=ax) is ax

    def test_numpy_array_input(self):
        ax = self._new_ax()
        unitaries = np.array([cirq.unitary(cirq.CZ), cirq.unitary(cirq.ISWAP)])
        assert d.scatter_plot_normalized_kak_interaction_coefficients(unitaries, ax=ax) is ax

    def test_empty_input(self):
        ax = self._new_ax()
        assert d.scatter_plot_normalized_kak_interaction_coefficients([], ax=ax, include_frame=False) is ax

    def test_include_frame_true(self):
        ax = self._new_ax()
        assert d.scatter_plot_normalized_kak_interaction_coefficients(
            [cirq.unitary(cirq.CZ)], ax=ax, include_frame=True
        ) is ax

    def test_creates_axes_when_none(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = d.scatter_plot_normalized_kak_interaction_coefficients(
                [cirq.unitary(cirq.CZ)], include_frame=False
            )
        assert type(out).__name__ == "Axes3D"

    def test_kwargs_forwarded(self):
        ax = self._new_ax()
        assert d.scatter_plot_normalized_kak_interaction_coefficients(
            [cirq.unitary(cirq.CZ)], ax=ax, include_frame=False, c="red", s=3, label="x"
        ) is ax
