"""Comprehensive, deterministic pytest suite for cirq.linalg.decompositions.

All symbols are imported from the real installed package
``cirq.linalg.decompositions`` (never from ``target_source_readonly``).
"""

import cmath
import math
import warnings

import numpy as np
import pytest

import matplotlib

matplotlib.use("Agg")  # headless, deterministic plotting
import matplotlib.pyplot as plt  # noqa: E402

import cirq  # noqa: E402
from cirq import protocols  # noqa: E402
from cirq.linalg import decompositions as D  # noqa: E402


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def random_unitary(n, seed=0):
    """Deterministic Haar-ish unitary via QR of a complex Gaussian matrix."""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    q, r = np.linalg.qr(z)
    d = np.diag(r)
    return q * (d / np.abs(d))


def assert_global_phase_equal(a, b, atol=1e-7):
    """assert a == e^{i phi} * b for some phase phi."""
    a = np.asarray(a, dtype=complex)
    b = np.asarray(b, dtype=complex)
    assert a.shape == b.shape, (a.shape, b.shape)
    inner = np.vdot(b, a)  # sum(conj(b) * a)
    if abs(inner) < 1e-12:
        assert np.allclose(a, 0, atol=atol)
        assert np.allclose(b, 0, atol=atol)
        return
    g = inner / abs(inner)
    assert np.allclose(a, g * b, atol=atol), (a, g * b)


def assert_canonical_vector(vec, atol=1e-7):
    """Assert the Weyl-chamber invariant 0 <= |z| <= y <= x <= pi/4."""
    x, y, z = np.asarray(vec, dtype=float)
    assert abs(z) <= y + atol, (x, y, z)
    assert y <= x + atol, (x, y, z)
    assert x <= np.pi / 4 + atol, (x, y, z)
    if abs(x - np.pi / 4) < 1e-9:
        assert z >= -atol, (x, y, z)


X2 = np.array([[0, 1], [1, 0]], dtype=complex)
Y2 = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z2 = np.array([[1, 0], [0, -1]], dtype=complex)
H2 = cirq.unitary(cirq.H)

XX4 = np.kron(X2, X2)
YY4 = np.kron(Y2, Y2)
ZZ4 = np.kron(Z2, Z2)


def interaction_unitary(x, y, z):
    """exp(i(x XX + y YY + z ZZ)) using the closed-form Pauli exponentials."""
    E = np.eye(4, dtype=complex)
    for coeff, P in ((x, XX4), (y, YY4), (z, ZZ4)):
        E = E @ (math.cos(coeff) * np.eye(4) + 1j * math.sin(coeff) * P)
    return E


def make_ax():
    fig = plt.figure()
    return fig.add_subplot(1, 1, 1, projection="3d")


# --------------------------------------------------------------------------
# module constants
# --------------------------------------------------------------------------
def test_magic_basis_constants():
    assert np.allclose(D.MAGIC, D.KAK_MAGIC)
    assert np.allclose(D.MAGIC_CONJ_T, D.KAK_MAGIC_DAG)
    assert np.allclose(D.MAGIC_CONJ_T, np.conjugate(D.MAGIC.T))
    assert np.allclose(D.MAGIC @ D.MAGIC_CONJ_T, np.eye(4))  # unitary scaling
    assert D.KAK_GAMMA.shape == (4, 4)


def test_yy_is_involution():
    # Y otimes Y is a signed permutation that squares to identity.
    assert np.allclose(D.YY, D.YY.T)
    assert np.allclose(D.YY @ D.YY, np.eye(4))


# --------------------------------------------------------------------------
# private building blocks
# --------------------------------------------------------------------------
def test_phase_matrix_values():
    for angle in (0.0, 0.5, 1.3, -2.0):
        m = D._phase_matrix(angle)
        assert m.shape == (2, 2)
        assert np.allclose(m, np.diag([1, np.exp(1j * angle)]))
        assert np.allclose(m @ np.conjugate(m.T), np.eye(2))


def test_rotation_matrix_values():
    for angle in (0.0, 0.7, -1.1, 2.4):
        m = D._rotation_matrix(angle)
        c, s = math.cos(angle), math.sin(angle)
        assert np.allclose(m, [[c, -s], [s, c]])
        assert np.allclose(m @ m.T, np.eye(2), atol=1e-12)
        assert abs(np.linalg.det(m) - 1) < 1e-12


def test_gamma_identity_and_definition():
    assert np.allclose(D._gamma(np.eye(4)), np.eye(4))
    u = random_unitary(4, seed=5)
    # gamma(u) = u @ YY @ u.T @ YY
    assert np.allclose(D._gamma(u), u @ D.YY @ u.T @ D.YY)


# --------------------------------------------------------------------------
# deconstruct_single_qubit_matrix_into_angles
# --------------------------------------------------------------------------
def reconstruct_from_angles(mat, angles):
    phi0, phi1, phi2 = angles
    return (
        D._phase_matrix(phi2)
        @ D._rotation_matrix(phi1 / 2)
        @ D._phase_matrix(phi0)
    )


def test_deconstruct_returns_triple_of_floats():
    angles = D.deconstruct_single_qubit_matrix_into_angles(np.eye(2))
    assert isinstance(angles, tuple) and len(angles) == 3
    assert all(isinstance(a, float) for a in angles)


def test_deconstruct_identity_and_paulis():
    assert np.allclose(D.deconstruct_single_qubit_matrix_into_angles(np.eye(2)), (0, 0, 0))
    # Z**t decomposes into a single Z phase of pi*t.
    for t in (0.0, 0.1, 0.25, 0.5, 0.9):
        angles = D.deconstruct_single_qubit_matrix_into_angles(cirq.unitary(cirq.Z**t))
        assert np.allclose(angles, (math.pi * t, 0, 0), atol=1e-9)


@pytest.mark.parametrize("mat", [np.eye(2), X2, Y2, Z2, H2])
def test_deconstruct_reconstructs_known_unitaries(mat):
    angles = D.deconstruct_single_qubit_matrix_into_angles(mat)
    assert_global_phase_equal(reconstruct_from_angles(mat, angles), mat)


@pytest.mark.parametrize("seed", range(6))
def test_deconstruct_reconstructs_random_unitaries(seed):
    mat = random_unitary(2, seed=seed)
    angles = D.deconstruct_single_qubit_matrix_into_angles(mat)
    assert_global_phase_equal(reconstruct_from_angles(mat, angles), mat)


# --------------------------------------------------------------------------
# unitary_eig
# --------------------------------------------------------------------------
def test_unitary_eig_hermitian():
    rng = np.random.default_rng(11)
    a = rng.standard_normal((5, 5)) + 1j * rng.standard_normal((5, 5))
    hermitian = a + a.conj().T
    vals, vecs = D.unitary_eig(hermitian)
    assert vals.shape == (5,)
    # eigenvalues are real and match the symmetric solver
    assert np.allclose(np.sort(vals.real), np.sort(np.linalg.eigvalsh(hermitian)))
    assert np.allclose(vals.imag, 0, atol=1e-9)
    # vecs is unitary and diagonalizes the matrix
    assert np.allclose(vecs @ vecs.conj().T, np.eye(5), atol=1e-8)
    assert np.allclose(vecs @ np.diag(vals) @ vecs.conj().T, hermitian, atol=1e-8)


def test_unitary_eig_unitary_matrix():
    u = random_unitary(3, seed=7)
    vals, vecs = D.unitary_eig(u)
    assert np.allclose(np.abs(vals), 1, atol=1e-9)
    assert np.allclose(vecs @ vecs.conj().T, np.eye(3), atol=1e-8)
    assert np.allclose(vecs @ np.diag(vals) @ vecs.conj().T, u, atol=1e-8)


def test_unitary_eig_columns_are_eigenvectors():
    a = random_unitary(4, seed=3) + random_unitary(4, seed=4) * 1j
    a = a + a.conj().T
    vals, vecs = D.unitary_eig(a)
    for k in range(4):
        v = vecs[:, k]
        assert np.allclose(a @ v, vals[k] * v, atol=1e-7)


def test_unitary_eig_rejects_non_normal():
    bad = np.array([[1, 1], [0, 1]], dtype=complex)
    with pytest.raises(ValueError, match="normal matrix"):
        D.unitary_eig(bad)
    # skipping the precondition makes it return *something* without raising
    vals, vecs = D.unitary_eig(bad, check_preconditions=False)
    assert vals.shape == (2,) and vecs.shape == (2, 2)


# --------------------------------------------------------------------------
# map_eigenvalues
# --------------------------------------------------------------------------
def test_map_eigenvalues_constant_function():
    a = random_unitary(3, seed=8)
    out = D.map_eigenvalues(a, lambda v: 2.5 + 0j)
    assert np.allclose(out, 2.5 * np.eye(3), atol=1e-8)


def test_map_eigenvalues_identity_and_zero():
    a = random_unitary(4, seed=9) + random_unitary(4, seed=10) * 1j
    a = a @ a.conj().T
    assert np.allclose(D.map_eigenvalues(a, lambda v: 1 + 0j), np.eye(4), atol=1e-7)
    assert np.allclose(D.map_eigenvalues(a, lambda v: 0j), np.zeros((4, 4)), atol=1e-7)


@pytest.mark.parametrize("seed", range(4))
def test_map_eigenvalues_squaring_matches_matrix_square(seed):
    a = random_unitary(4, seed=seed)
    out = D.map_eigenvalues(a, lambda v: v * v)
    assert np.allclose(out, a @ a, atol=1e-7)


def test_map_eigenvalues_affine():
    a = random_unitary(3, seed=13)
    out = D.map_eigenvalues(a, lambda v: 3 * v + 1)
    assert np.allclose(out, 3 * a + np.eye(3), atol=1e-7)


def test_map_eigenvalues_exponential_is_unitary():
    rng = np.random.default_rng(21)
    g = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
    hermitian = g + g.conj().T
    out = D.map_eigenvalues(hermitian, lambda v: cmath.exp(1j * v))
    assert np.allclose(out @ out.conj().T, np.eye(4), atol=1e-8)


def test_map_eigenvalues_rejects_non_normal():
    with pytest.raises(ValueError):
        D.map_eigenvalues(np.array([[1, 1], [0, 1]], dtype=complex), cmath.exp)


# --------------------------------------------------------------------------
# kron_factor_4x4_to_2x2s
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    "a,b",
    [
        (random_unitary(2, seed=1), random_unitary(2, seed=2)),
        (X2, Y2),
        (H2, Z2),
        (np.eye(2), X2),
    ],
)
def test_kron_factor_recovers_product(a, b):
    a = a / np.sqrt(np.linalg.det(a))
    b = b / np.sqrt(np.linalg.det(b))
    mat = np.kron(a, b)
    g, f1, f2 = D.kron_factor_4x4_to_2x2s(mat)
    assert abs(abs(g) - 1) < 1e-8
    assert abs(np.linalg.det(f1) - 1) < 1e-8
    assert abs(np.linalg.det(f2) - 1) < 1e-8
    assert np.allclose(g * np.kron(f1, f2), mat, atol=1e-8)


def test_kron_factor_global_sign():
    a = random_unitary(2, seed=31)
    a = a / np.sqrt(np.linalg.det(a))
    b = random_unitary(2, seed=32)
    b = b / np.sqrt(np.linalg.det(b))
    mat = -np.kron(a, b)  # negation is a genuine global phase
    g, f1, f2 = D.kron_factor_4x4_to_2x2s(mat)
    assert np.allclose(g * np.kron(f1, f2), mat, atol=1e-8)
    assert np.real(g) >= 0


def test_kron_factor_zeros_raises():
    with np.errstate(all="ignore"):
        with pytest.raises(ValueError, match="kronecker product"):
            D.kron_factor_4x4_to_2x2s(np.zeros((4, 4), dtype=complex))


@pytest.mark.parametrize("seed", range(4))
def test_kron_factor_rejects_non_product(seed):
    # random 4x4 unitaries are generically not kronecker products
    mat = random_unitary(4, seed=100 + seed)
    with pytest.raises(ValueError, match="kronecker product"):
        D.kron_factor_4x4_to_2x2s(mat)


# --------------------------------------------------------------------------
# so4_to_magic_su2s
# --------------------------------------------------------------------------
def _so4_from_su2s(a, b):
    return np.real(D.MAGIC_CONJ_T @ np.kron(a, b) @ D.MAGIC)


@pytest.mark.parametrize("seed", range(3))
def test_so4_to_magic_su2s_roundtrip(seed):
    a = random_unitary(2, seed=seed)
    a = a / np.sqrt(np.linalg.det(a))
    b = random_unitary(2, seed=seed + 50)
    b = b / np.sqrt(np.linalg.det(b))
    so4 = _so4_from_su2s(a, b)
    assert np.allclose(so4 @ so4.T, np.eye(4), atol=1e-8)
    assert abs(np.linalg.det(so4) - 1) < 1e-8
    ra, rb = D.so4_to_magic_su2s(so4)
    assert abs(np.linalg.det(ra) - 1) < 1e-8
    assert abs(np.linalg.det(rb) - 1) < 1e-8
    assert np.allclose(
        D.MAGIC_CONJ_T @ np.kron(ra, rb) @ D.MAGIC, so4, atol=1e-6
    )


def test_so4_to_magic_su2s_identity():
    a, b = D.so4_to_magic_su2s(np.eye(4))
    # identity factors into two special-unitaries (possibly the same up to sign)
    assert np.allclose(D.MAGIC_CONJ_T @ np.kron(a, b) @ D.MAGIC, np.eye(4), atol=1e-6)


def test_so4_to_magic_su2s_precondition_errors():
    with pytest.raises(ValueError, match="special orthogonal"):
        D.so4_to_magic_su2s(np.eye(4) + 0.2)
    with pytest.raises(ValueError, match="special orthogonal"):
        D.so4_to_magic_su2s(np.eye(3))
    # disabling the check skips validation
    a, b = D.so4_to_magic_su2s(np.eye(4) * 1.5, check_preconditions=False)
    assert a.shape == (2, 2) and b.shape == (2, 2)


# --------------------------------------------------------------------------
# AxisAngleDecomposition
# --------------------------------------------------------------------------
def test_axis_angle_decomposition_constructor_normalizes_inputs():
    d = D.AxisAngleDecomposition(angle=1, axis=(0.0, 0.0, 1.0), global_phase=1)
    assert isinstance(d.angle, float) and d.angle == 1.0
    assert isinstance(d.axis, tuple) and d.axis == (0.0, 0.0, 1.0)
    assert d.global_phase == complex(1)


def test_axis_angle_decomposition_rejects_unnormalized_axis():
    with pytest.raises(ValueError, match="normalized"):
        D.AxisAngleDecomposition(angle=1.0, axis=(1.0, 1.0, 0.0), global_phase=1)


def test_axis_angle_decomposition_unitary_matches():
    for u in (X2, Y2, Z2, H2, random_unitary(2, seed=17)):
        d = D.axis_angle(u)
        assert_global_phase_equal(d._unitary_(), u, atol=1e-7)


@pytest.mark.parametrize(
    "angle,axis,phase",
    [
        (5.0, (1.0, 0.0, 0.0), 1),
        (-5.0, (1.0, 0.0, 0.0), 1),
        (20.0, (1.0, 0.0, 0.0), 1j),
        (2.0, (-1.0, 0.0, 0.0), 1),
        (7.0, (-1.0, -1.0, 0.0), 1),
    ],
)
def test_axis_angle_canonicalize_invariants(angle, axis, phase):
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    d = D.AxisAngleDecomposition(angle=angle, axis=tuple(axis), global_phase=phase)
    c = d.canonicalize()
    assert sum(c.axis) >= -1e-9  # prefers positive-pointing axes
    assert -math.pi - 1e-9 < c.angle <= math.pi + 1e-9
    # canonical form preserves the same unitary up to global phase
    assert_global_phase_equal(c._unitary_(), d._unitary_(), atol=1e-7)


def test_axis_angle_canonicalize_flips_negative_axis():
    d = D.AxisAngleDecomposition(angle=1.0, axis=(-1.0, 0.0, 0.0), global_phase=1)
    c = d.canonicalize()
    assert c.axis == (1.0, 0.0, 0.0)
    assert np.isclose(c.angle, -1.0)


def test_axis_angle_equality_and_str_repr():
    d1 = D.axis_angle(cirq.unitary(cirq.X))
    d2 = D.axis_angle(cirq.unitary(cirq.X))
    d3 = D.axis_angle(cirq.unitary(cirq.H))
    assert d1 == d2
    assert d1 != d3
    assert "π around" in str(d1)
    assert repr(d1).startswith("cirq.AxisAngleDecomposition(")
    assert "angle=" in repr(d1)


def test_axis_angle_str_negative_coefficients():
    axis = np.array([0.5, -0.5, math.sqrt(0.5)])
    d = D.AxisAngleDecomposition(angle=1.0, axis=tuple(axis), global_phase=1)
    s = str(d)
    assert "X" in s and "Y" in s and "Z" in s
    assert "+-" not in s  # the "+-" is collapsed to "-"


# --------------------------------------------------------------------------
# axis_angle
# --------------------------------------------------------------------------
def test_axis_angle_identity():
    d = D.axis_angle(cirq.unitary(cirq.I))
    assert np.isclose(d.angle, 0.0)
    assert np.allclose(np.linalg.norm(d.axis), 1.0)
    assert_global_phase_equal(d._unitary_(), cirq.unitary(cirq.I))


def test_axis_angle_pauli_x():
    d = D.axis_angle(cirq.unitary(cirq.X))
    assert np.allclose(d.axis, (1, 0, 0), atol=1e-8)
    assert np.isclose(abs(d.angle), math.pi)


def test_axis_angle_half_turn_z():
    d = D.axis_angle(cirq.unitary(cirq.Z**0.5))
    assert np.isclose(abs(d.axis[2]), 1.0, atol=1e-8)
    assert np.isclose(abs(d.angle), math.pi / 2, atol=1e-8)
    assert_global_phase_equal(d._unitary_(), cirq.unitary(cirq.Z**0.5))


@pytest.mark.parametrize("seed", range(5))
def test_axis_angle_random_roundtrip(seed):
    u = random_unitary(2, seed=seed + 200)
    d = D.axis_angle(u)
    assert isinstance(d, D.AxisAngleDecomposition)
    assert sum(d.axis) >= -1e-9
    assert -math.pi - 1e-9 <= d.angle <= math.pi + 1e-9
    assert_global_phase_equal(d._unitary_(), u)


def test_axis_angle_shape_and_unitarity_assertions():
    with pytest.raises(AssertionError):
        D.axis_angle(np.eye(3))
    with pytest.raises(AssertionError):
        D.axis_angle(2 * np.eye(2))


# --------------------------------------------------------------------------
# KakDecomposition
# --------------------------------------------------------------------------
def test_kak_decomposition_defaults():
    kd = D.KakDecomposition(interaction_coefficients=(0.1, 0.2, 0.3))
    assert kd.global_phase == complex(1)
    assert kd.single_qubit_operations_before[0].dtype == np.complex64
    assert kd.single_qubit_operations_after[0].dtype == np.complex64
    assert np.allclose(kd.single_qubit_operations_before[0], np.eye(2))
    assert kd.interaction_coefficients == (0.1, 0.2, 0.3)


def test_kak_decomposition_unitary_has_unitary():
    kd = D.kak_decomposition(cirq.CZ)
    assert kd._has_unitary_() is True
    u = kd._unitary_()
    assert u.shape == (4, 4)
    assert np.allclose(u @ u.conj().T, np.eye(4), atol=1e-8)
    assert_global_phase_equal(u, cirq.unitary(cirq.CZ))


def test_kak_decomposition_pure_interaction_unitary():
    x = 0.31
    kd = D.KakDecomposition(interaction_coefficients=(x, 0.0, 0.0))
    expected = math.cos(x) * np.eye(4) + 1j * math.sin(x) * XX4
    assert_global_phase_equal(kd._unitary_(), expected)


def test_kak_decomposition_equality():
    kd1 = D.kak_decomposition(cirq.CZ)
    kd2 = D.kak_decomposition(cirq.CZ)
    kd3 = D.kak_decomposition(cirq.ISWAP)
    assert kd1 == kd2
    assert kd1 != kd3
    assert len(kd1._value_equality_values_()) == 4


def test_kak_decomposition_str_and_repr():
    kd = D.kak_decomposition(cirq.CZ)
    s = str(kd)
    assert s.startswith("KAK {")
    assert "xyz*(4/π):" in s
    r = repr(kd)
    assert r.startswith("cirq.KakDecomposition(")
    assert "interaction_coefficients=" in r


def test_kak_decomposition_decompose():
    kd = D.kak_decomposition(cirq.CZ)
    q = cirq.LineQubit.range(2)
    ops_list = kd._decompose_(q)
    assert isinstance(ops_list, list)
    assert len(ops_list) == 8
    # the composed operations must reproduce the same unitary
    c = cirq.Circuit(ops_list)
    assert_global_phase_equal(cirq.unitary(c), cirq.unitary(cirq.CZ), atol=1e-7)


# --------------------------------------------------------------------------
# kak_decomposition
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    "unitary_object,expected",
    [
        (np.eye(4), (0.0, 0.0, 0.0)),
        (cirq.CZ, (1.0, 0.0, 0.0)),
        (cirq.CNOT, (1.0, 0.0, 0.0)),
        (cirq.ISWAP, (1.0, 1.0, 0.0)),
        (cirq.SWAP, (1.0, 1.0, 1.0)),
    ],
)
def test_kak_decomposition_known_coefficients(unitary_object, expected):
    kd = D.kak_decomposition(unitary_object)
    coeffs = np.array(kd.interaction_coefficients) * 4 / np.pi
    assert np.allclose(coeffs, expected, atol=1e-7)


@pytest.mark.parametrize("seed", range(5))
def test_kak_decomposition_roundtrip(seed):
    u = random_unitary(4, seed=seed + 300)
    kd = D.kak_decomposition(u)
    assert_global_phase_equal(kd._unitary_(), u, atol=1e-6)


def test_kak_decomposition_passthrough():
    kd = D.kak_decomposition(cirq.CZ)
    assert D.kak_decomposition(kd) is kd


def test_kak_decomposition_accepts_supports_unitary():
    kd = D.kak_decomposition(cirq.Circuit(cirq.CZ(*cirq.LineQubit.range(2))))
    assert np.allclose(np.array(kd.interaction_coefficients) * 4 / np.pi, (1, 0, 0), atol=1e-7)


def test_kak_decomposition_precondition_errors():
    with pytest.raises(ValueError, match="4x4 unitary"):
        D.kak_decomposition(np.eye(2))
    with pytest.raises(ValueError, match="4x4 unitary"):
        D.kak_decomposition(np.zeros((4, 4), dtype=complex))


def test_kak_decomposition_canonical_invariant():
    for seed in range(4):
        kd = D.kak_decomposition(random_unitary(4, seed=seed + 400))
        assert_canonical_vector(kd.interaction_coefficients)


# --------------------------------------------------------------------------
# kak_vector
# --------------------------------------------------------------------------
def test_kak_vector_identity_and_gates():
    assert np.allclose(D.kak_vector(np.eye(4)), (0, 0, 0))
    assert np.allclose(D.kak_vector(cirq.unitary(cirq.CZ)) * 4 / np.pi, (1, 0, 0), atol=1e-7)
    assert np.allclose(D.kak_vector(cirq.unitary(cirq.ISWAP)) * 4 / np.pi, (1, 1, 0), atol=1e-7)
    assert np.allclose(D.kak_vector(cirq.unitary(cirq.SWAP)) * 4 / np.pi, (1, 1, 1), atol=1e-7)


def test_kak_vector_batch_shape():
    unitaries = [cirq.unitary(cirq.CZ), cirq.unitary(cirq.ISWAP), cirq.unitary(cirq.SWAP)]
    out = D.kak_vector(unitaries)
    assert out.shape == (3, 3)
    assert np.allclose(out[0] * 4 / np.pi, (1, 0, 0), atol=1e-7)
    assert np.allclose(out[1] * 4 / np.pi, (1, 1, 0), atol=1e-7)
    assert np.allclose(out[2] * 4 / np.pi, (1, 1, 1), atol=1e-7)


def test_kak_vector_higher_dimensional_broadcast():
    base = np.stack([cirq.unitary(cirq.CZ), cirq.unitary(cirq.SWAP)])
    stacked = np.stack([base, base])  # shape (2, 2, 4, 4)
    out = D.kak_vector(stacked)
    assert out.shape == (2, 2, 3)
    assert np.allclose(out[0, 0] * 4 / np.pi, (1, 0, 0), atol=1e-7)
    assert np.allclose(out[1, 1] * 4 / np.pi, (1, 1, 1), atol=1e-7)


def test_kak_vector_empty():
    out = D.kak_vector(np.zeros((0, 4, 4)))
    assert out.shape == (0, 3)


def test_kak_vector_matches_kak_decomposition():
    for seed in range(3):
        u = random_unitary(4, seed=seed + 500)
        vec = D.kak_vector(u)
        kd = D.kak_decomposition(u)
        assert np.allclose(vec, kd.interaction_coefficients, atol=1e-7)


def test_kak_vector_canonical_invariant():
    out = D.kak_vector(np.stack([random_unitary(4, seed=s) for s in range(6)]))
    for vec in out:
        assert_canonical_vector(vec)


def test_kak_vector_errors():
    with pytest.raises(ValueError, match="shape"):
        D.kak_vector(np.eye(3))
    with pytest.raises(ValueError, match="positive"):
        D.kak_vector(np.eye(4), atol=-1.0)
    with pytest.raises(ValueError, match="unitary"):
        D.kak_vector(np.zeros((4, 4)))
    # preconditions can be disabled
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with np.errstate(all="ignore"):
            out = D.kak_vector(np.zeros((4, 4)), check_preconditions=False)
    assert out.shape == (3,)


# --------------------------------------------------------------------------
# _canonicalize_kak_vector
# --------------------------------------------------------------------------
def test_canonicalize_kak_vector_shapes():
    assert D._canonicalize_kak_vector(np.array([0.1, 0.2, -0.3]), 1e-9).shape == (3,)
    batch = np.array([[0.1, 0.2, -0.3], [1.0, -0.9, 0.5]])
    assert D._canonicalize_kak_vector(batch.copy(), 1e-9).shape == (2, 3)


@pytest.mark.parametrize(
    "vec",
    [
        [0.1, 0.2, -0.3],
        [1.0, -0.9, 0.5],
        [0.0, 0.0, 0.0],
        [math.pi / 4, math.pi / 4, -math.pi / 4],
        [-1.0, -1.0, -1.0],
    ],
)
def test_canonicalize_kak_vector_invariants(vec):
    out = D._canonicalize_kak_vector(np.array(vec, dtype=float), 1e-9)
    assert_canonical_vector(out, atol=1e-8)


def test_canonicalize_kak_vector_is_idempotent():
    vec = np.array([0.3, 0.2, -0.1])
    once = D._canonicalize_kak_vector(vec.copy(), 1e-9)
    twice = D._canonicalize_kak_vector(once.copy(), 1e-9)
    assert np.allclose(once, twice, atol=1e-9)


# --------------------------------------------------------------------------
# num_cnots_required
# --------------------------------------------------------------------------
@pytest.mark.parametrize(
    "unitary_object,expected",
    [
        (np.eye(4), 0),
        (np.kron(H2, X2), 0),  # a local (product) operation
        (cirq.CZ, 1),
        (cirq.CNOT, 1),
        (cirq.ISWAP, 2),
        (cirq.SWAP, 3),
    ],
)
def test_num_cnots_required_known(unitary_object, expected):
    u = unitary_object if isinstance(unitary_object, np.ndarray) else cirq.unitary(unitary_object)
    assert D.num_cnots_required(u) == expected


@pytest.mark.parametrize("seed", range(4))
def test_num_cnots_required_generic_is_three(seed):
    u = random_unitary(4, seed=seed + 600)
    assert D.num_cnots_required(u) == 3


def test_num_cnots_required_shape_error():
    with pytest.raises(ValueError, match=r"shape \(4,4\)"):
        D.num_cnots_required(np.eye(3))
    with pytest.raises(ValueError):
        D.num_cnots_required(np.eye(8))


# --------------------------------------------------------------------------
# extract_right_diag
# --------------------------------------------------------------------------
def test_extract_right_diag_structure():
    u = random_unitary(4, seed=700)
    d = D.extract_right_diag(u)
    assert d.shape == (4, 4)
    # diagonal with the special [1, f, f, 1] pattern, and |f| == 1
    diag = np.diag(d)
    assert np.allclose(d - np.diag(diag), 0, atol=1e-10)
    assert np.isclose(diag[0], 1) and np.isclose(diag[3], 1)
    assert np.isclose(diag[1], diag[2])
    assert np.isclose(abs(diag[1]), 1)


@pytest.mark.parametrize("seed", range(4))
def test_extract_right_diag_reduces_cnot_count(seed):
    u = random_unitary(4, seed=seed + 800)
    assert D.num_cnots_required(u) == 3
    d = D.extract_right_diag(u)
    assert D.num_cnots_required(u @ d) == 2


# --------------------------------------------------------------------------
# scatter_plot_normalized_kak_interaction_coefficients
# --------------------------------------------------------------------------
def test_scatter_plot_returns_axes3d():
    ax = make_ax()
    out = D.scatter_plot_normalized_kak_interaction_coefficients(
        [cirq.CZ, protocols.unitary(cirq.ISWAP), D.kak_decomposition(cirq.SWAP)],
        include_frame=True,
        ax=ax,
    )
    assert out is ax
    assert len(ax.collections) >= 1  # a scatter artist exists
    plt.close("all")


def test_scatter_plot_single_array_and_no_frame():
    ax = make_ax()
    out = D.scatter_plot_normalized_kak_interaction_coefficients(
        protocols.unitary(cirq.CZ), include_frame=False, ax=ax
    )
    assert out is ax
    plt.close("all")


def test_scatter_plot_empty_interactions():
    ax = make_ax()
    out = D.scatter_plot_normalized_kak_interaction_coefficients([], include_frame=False, ax=ax)
    assert out is ax
    plt.close("all")


def test_scatter_plot_forwarded_kwargs():
    ax = make_ax()
    D.scatter_plot_normalized_kak_interaction_coefficients(
        [cirq.CZ], include_frame=False, ax=ax, c="red", label="cz"
    )
    assert len(ax.collections) >= 1
    plt.close("all")


# --------------------------------------------------------------------------
# kak_canonicalize_vector (public API)
# --------------------------------------------------------------------------
def _exp_pauli(coeff, pauli4):
    return math.cos(coeff) * np.eye(4) + 1j * math.sin(coeff) * pauli4


def test_kak_canonicalize_vector_identity():
    kd = D.kak_canonicalize_vector(0.0, 0.0, 0.0)
    assert isinstance(kd, D.KakDecomposition)
    assert np.allclose(kd.interaction_coefficients, (0, 0, 0))
    assert np.isclose(abs(kd.global_phase), 1)
    assert_global_phase_equal(kd._unitary_(), np.eye(4))


@pytest.mark.parametrize(
    "vec",
    [
        (1.0, -0.7, 2.0),
        (0.3, 0.1, -0.2),
        (math.pi / 4, 0.0, -0.2),
        (-1.0, -1.0, -1.0),
        (0.5, 0.5, 0.5),
        (0.0, 0.0, 0.0),
    ],
)
def test_kak_canonicalize_vector_invariants_and_unitary(vec):
    x, y, z = vec
    kd = D.kak_canonicalize_vector(x, y, z)
    assert_canonical_vector(kd.interaction_coefficients)
    assert np.isclose(abs(kd.global_phase), 1, atol=1e-8)
    # local factors are special unitaries
    for op in kd.single_qubit_operations_before + kd.single_qubit_operations_after:
        assert np.allclose(op @ op.conj().T, np.eye(2), atol=1e-8)
        assert np.isclose(abs(np.linalg.det(op)), 1, atol=1e-8)
    # the implied output unitary equals exp(i(x XX + y YY + z ZZ)) up to phase
    expected = _exp_pauli(x, XX4) @ _exp_pauli(y, YY4) @ _exp_pauli(z, ZZ4)
    assert_global_phase_equal(kd._unitary_(), expected, atol=1e-7)


# --------------------------------------------------------------------------
# KakDecomposition unitary matches the documented formula
# --------------------------------------------------------------------------
def test_kak_decomposition_unitary_formula():
    x, y, z = 0.1, 0.2, 0.3
    g = 1j
    before = (X2, Y2)  # (b1, b0)
    after = (H2, Z2)  # (a1, a0)
    kd = D.KakDecomposition(
        global_phase=g,
        single_qubit_operations_before=before,
        interaction_coefficients=(x, y, z),
        single_qubit_operations_after=after,
    )
    expected = (
        g
        * np.kron(*after)
        @ _exp_pauli(z, ZZ4)
        @ _exp_pauli(y, YY4)
        @ _exp_pauli(x, XX4)
        @ np.kron(*before)
    )
    assert_global_phase_equal(kd._unitary_(), expected, atol=1e-9)


# --------------------------------------------------------------------------
# atol plumbing
# --------------------------------------------------------------------------
def test_unitary_eig_accepts_atol():
    vals, vecs = D.unitary_eig(np.eye(2), atol=1e-6)
    assert vals.shape == (2,)
    assert np.allclose(vecs @ vecs.conj().T, np.eye(2))
    # a very tight tolerance still accepts an exact normal matrix
    vals, _ = D.unitary_eig(np.eye(3), check_preconditions=True, atol=0.0)
    assert np.allclose(vals, 1)


def test_map_eigenvalues_accepts_atol():
    out = D.map_eigenvalues(np.eye(3), lambda v: v * 2, atol=1e-6)
    assert np.allclose(out, 2 * np.eye(3))


# --------------------------------------------------------------------------
# periodicity / equality behavior
# --------------------------------------------------------------------------
def test_axis_angle_equality_canonical_relations():
    base = D.AxisAngleDecomposition(angle=0.4, axis=(0.0, 0.0, 1.0), global_phase=1)
    # equality is exact on the (canonicalized) value tuple
    assert base == D.AxisAngleDecomposition(angle=0.4, axis=(0.0, 0.0, 1.0), global_phase=1)
    assert base != D.AxisAngleDecomposition(angle=0.4, axis=(0.0, 0.0, 1.0), global_phase=-1)

    # A 2*pi shift in angle flips the sign of the global phase: it is a
    # *different* operator when the phase is held fixed, but the *same*
    # operator once the phase is negated as well.
    phase_flipped = D.AxisAngleDecomposition(
        angle=0.4 + 2 * math.pi, axis=(0.0, 0.0, 1.0), global_phase=-1
    )
    assert_global_phase_equal(base._unitary_(), phase_flipped._unitary_())

    # Flipping both the axis and the angle describes the same rotation.
    flipped = D.AxisAngleDecomposition(angle=-0.4, axis=(0.0, 0.0, -1.0), global_phase=1)
    assert_global_phase_equal(base._unitary_(), flipped._unitary_())


def test_kak_decomposition_skip_preconditions():
    # disabling the check bypasses the unitarity precondition
    kd = D.kak_decomposition(np.eye(4) * 2.0, check_preconditions=False)
    assert isinstance(kd, D.KakDecomposition)
    assert_canonical_vector(kd.interaction_coefficients)
