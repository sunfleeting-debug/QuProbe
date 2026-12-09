import math
import numpy as np
import pytest

from cirq.linalg.decompositions import (
    AxisAngleDecomposition,
    KakDecomposition,
    axis_angle,
    deconstruct_single_qubit_matrix_into_angles,
    extract_right_diag,
    kak_canonicalize_vector,
    kak_decomposition,
    kak_vector,
    kron_factor_4x4_to_2x2s,
    map_eigenvalues,
    num_cnots_required,
    so4_to_magic_su2s,
    unitary_eig,
    MAGIC,
    MAGIC_CONJ_T,
    YY,
    KAK_MAGIC,
    KAK_MAGIC_DAG,
    KAK_GAMMA,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _random_unitary(n, seed):
    rng = np.random.RandomState(seed)
    m = rng.randn(n, n) + 1j * rng.randn(n, n)
    q, r = np.linalg.qr(m)
    d = np.diagonal(r)
    return q * (d / np.abs(d))


def _random_special_orthogonal(n, seed):
    rng = np.random.RandomState(seed)
    m = rng.randn(n, n)
    q, r = np.linalg.qr(m)
    q = q @ np.diag(np.sign(np.diagonal(r)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    return q


def _assert_unitary_equal_up_to_phase(a, b, atol=1e-6):
    """Assert a == phase * b for some unit-modulus phase."""
    idx = np.unravel_index(np.argmax(np.abs(b)), b.shape)
    if abs(b[idx]) < 1e-12:
        assert np.allclose(a, b, atol=atol)
        return
    phase = a[idx] / b[idx]
    assert np.isclose(abs(phase), 1, atol=1e-6)
    assert np.allclose(a, phase * b, atol=atol)


def _phase_matrix(angle):
    return np.diag([1, np.exp(1j * angle)])


def _rotation_matrix(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s], [s, c]])


# ---------------------------------------------------------------------------
# deconstruct_single_qubit_matrix_into_angles
# ---------------------------------------------------------------------------

def test_deconstruct_single_qubit_identity():
    z, y, x = deconstruct_single_qubit_matrix_into_angles(np.eye(2))
    assert np.isclose(z, 0, atol=1e-8)
    assert np.isclose(y, 0, atol=1e-8)
    assert np.isclose(x, 0, atol=1e-8)


def test_deconstruct_single_qubit_roundtrip():
    for seed in range(5):
        u = _random_unitary(2, seed)
        z, y, x = deconstruct_single_qubit_matrix_into_angles(u)
        # From source: U = phase * P(x) @ R(y/2) @ P(z)
        # where P(θ) = diag(1, exp(iθ)) and R(θ) = [[cos θ, -sin θ], [sin θ, cos θ]]
        recon = _phase_matrix(x) @ _rotation_matrix(y / 2) @ _phase_matrix(z)
        _assert_unitary_equal_up_to_phase(u, recon, atol=1e-6)


# ---------------------------------------------------------------------------
# unitary_eig
# ---------------------------------------------------------------------------

def test_unitary_eig_identity():
    vals, vecs = unitary_eig(np.eye(2))
    assert np.allclose(np.sort(vals.real), [1, 1])
    assert np.allclose(vecs @ vecs.conj().T, np.eye(2), atol=1e-8)


def test_unitary_eig_diagonal():
    d = np.diag([1, -1, 1j, -1j])
    vals, vecs = unitary_eig(d)
    assert np.allclose(np.sort_complex(vals), np.sort_complex([1, -1, 1j, -1j]))
    assert np.allclose(vecs @ vecs.conj().T, np.eye(4), atol=1e-8)


def test_unitary_eig_non_normal_raises():
    m = np.array([[1.0, 1.0], [0.0, 1.0]])
    with pytest.raises(ValueError, match='normal'):
        unitary_eig(m)


def test_unitary_eig_no_check():
    m = np.array([[1.0, 1.0], [0.0, 1.0]])
    vals, vecs = unitary_eig(m, check_preconditions=False)
    assert vals.shape == (2,)
    assert vecs.shape == (2, 2)


# ---------------------------------------------------------------------------
# map_eigenvalues
# ---------------------------------------------------------------------------

def test_map_eigenvalues_identity():
    out = map_eigenvalues(np.eye(2), lambda x: x * 2)
    assert np.allclose(out, 2 * np.eye(2))


def test_map_eigenvalues_diagonal():
    d = np.diag([1, 2, 3])
    out = map_eigenvalues(d, lambda x: x + 1)
    assert np.allclose(out, np.diag([2, 3, 4]))


def test_map_eigenvalues_hermitian():
    m = np.array([[2.0, 1.0], [1.0, 2.0]])
    out = map_eigenvalues(m, lambda x: x ** 2)
    assert np.allclose(out, m @ m, atol=1e-8)


# ---------------------------------------------------------------------------
# kron_factor_4x4_to_2x2s
# ---------------------------------------------------------------------------

def test_kron_factor_identity():
    g, a, b = kron_factor_4x4_to_2x2s(np.eye(4))
    assert np.allclose(g * np.kron(a, b), np.eye(4), atol=1e-6)


def test_kron_factor_known():
    a = np.array([[1, 0], [0, 1j]])
    b = np.array([[0, 1], [1, 0]])
    m = np.kron(a, b)
    g, a2, b2 = kron_factor_4x4_to_2x2s(m)
    assert np.allclose(g * np.kron(a2, b2), m, atol=1e-6)


def test_kron_factor_invalid_raises():
    m = np.eye(4)
    m[0, 0] = 2.0
    with pytest.raises(ValueError, match='Invalid 4x4 kronecker product'):
        kron_factor_4x4_to_2x2s(m)


# ---------------------------------------------------------------------------
# so4_to_magic_su2s
# ---------------------------------------------------------------------------

def test_so4_to_magic_su2s_identity():
    a, b = so4_to_magic_su2s(np.eye(4))
    assert np.allclose(MAGIC_CONJ_T @ np.kron(a, b) @ MAGIC, np.eye(4), atol=1e-6)


def test_so4_to_magic_su2s_random():
    for seed in range(3):
        so = _random_special_orthogonal(4, seed)
        a, b = so4_to_magic_su2s(so)
        recon = MAGIC_CONJ_T @ np.kron(a, b) @ MAGIC
        assert np.allclose(recon, so, atol=1e-6)


def test_so4_to_magic_su2s_bad_shape_raises():
    with pytest.raises(ValueError, match='4x4 special orthogonal'):
        so4_to_magic_su2s(np.eye(3))


def test_so4_to_magic_su2s_not_so_raises():
    with pytest.raises(ValueError, match='4x4 special orthogonal'):
        so4_to_magic_su2s(np.eye(4) * 2)


# ---------------------------------------------------------------------------
# AxisAngleDecomposition
# ---------------------------------------------------------------------------

def test_axis_angle_decomposition_construction():
    d = AxisAngleDecomposition(angle=0.5, axis=(1, 0, 0), global_phase=1.0)
    assert d.angle == 0.5
    assert d.axis == (1, 0, 0)
    assert d.global_phase == 1.0


def test_axis_angle_decomposition_unnormalized_axis_raises():
    with pytest.raises(ValueError, match='normalized'):
        AxisAngleDecomposition(angle=0.5, axis=(1, 1, 0), global_phase=1.0)


def test_axis_angle_decomposition_unitary_identity():
    d = AxisAngleDecomposition(angle=0.0, axis=(1, 0, 0), global_phase=1.0)
    assert np.allclose(d._unitary_(), np.eye(2), atol=1e-8)


def test_axis_angle_decomposition_unitary_pauli_x():
    d = AxisAngleDecomposition(angle=np.pi, axis=(1, 0, 0), global_phase=1.0)
    expected = np.array([[0, -1j], [-1j, 0]])
    assert np.allclose(d._unitary_(), expected, atol=1e-8)


def test_axis_angle_decomposition_canonicalize():
    d = AxisAngleDecomposition(angle=3 * np.pi, axis=(1, 0, 0), global_phase=1.0)
    c = d.canonicalize()
    assert -np.pi <= c.angle <= np.pi


def test_axis_angle_decomposition_equality():
    d1 = AxisAngleDecomposition(angle=0.5, axis=(1, 0, 0), global_phase=1.0)
    d2 = AxisAngleDecomposition(angle=0.5, axis=(1, 0, 0), global_phase=1.0)
    assert d1 == d2


def test_axis_angle_decomposition_repr():
    d = AxisAngleDecomposition(angle=0.5, axis=(1, 0, 0), global_phase=1.0)
    r = repr(d)
    assert 'AxisAngleDecomposition' in r


def test_axis_angle_decomposition_str():
    d = AxisAngleDecomposition(angle=np.pi, axis=(1, 0, 0), global_phase=1.0)
    s = str(d)
    assert 'π' in s


# ---------------------------------------------------------------------------
# axis_angle
# ---------------------------------------------------------------------------

def test_axis_angle_identity():
    d = axis_angle(np.eye(2))
    assert np.isclose(d.angle, 0, atol=1e-8)


def test_axis_angle_roundtrip():
    for seed in range(5):
        u = _random_unitary(2, seed)
        d = axis_angle(u)
        recon = d._unitary_()
        _assert_unitary_equal_up_to_phase(u, recon, atol=1e-6)


def test_axis_angle_pauli_x():
    x = np.array([[0, 1], [1, 0]])
    d = axis_angle(x)
    assert np.isclose(abs(d.angle), np.pi, atol=1e-6)


# ---------------------------------------------------------------------------
# KakDecomposition
# ---------------------------------------------------------------------------

def test_kak_decomposition_defaults():
    k = KakDecomposition(interaction_coefficients=(0.1, 0.2, 0.3))
    assert k.global_phase == 1
    assert k.interaction_coefficients == (0.1, 0.2, 0.3)
    assert np.allclose(k.single_qubit_operations_before[0], np.eye(2))
    assert np.allclose(k.single_qubit_operations_after[0], np.eye(2))


def test_kak_decomposition_unitary_identity():
    k = KakDecomposition(interaction_coefficients=(0, 0, 0))
    assert np.allclose(k._unitary_(), np.eye(4), atol=1e-8)


def test_kak_decomposition_has_unitary():
    k = KakDecomposition(interaction_coefficients=(0, 0, 0))
    assert k._has_unitary_()


def test_kak_decomposition_equality():
    k1 = KakDecomposition(interaction_coefficients=(0.1, 0.2, 0.3))
    k2 = KakDecomposition(interaction_coefficients=(0.1, 0.2, 0.3))
    assert k1 == k2


def test_kak_decomposition_repr():
    k = KakDecomposition(interaction_coefficients=(0.1, 0.2, 0.3))
    r = repr(k)
    assert 'KakDecomposition' in r


def test_kak_decomposition_str():
    k = KakDecomposition(interaction_coefficients=(0.1, 0.2, 0.3))
    s = str(k)
    assert 'KAK' in s


# ---------------------------------------------------------------------------
# kak_canonicalize_vector
# ---------------------------------------------------------------------------

def test_kak_canonicalize_vector_identity():
    k = kak_canonicalize_vector(0, 0, 0)
    assert np.allclose(k.interaction_coefficients, (0, 0, 0), atol=1e-8)


def test_kak_canonicalize_vector_ordering():
    k = kak_canonicalize_vector(0.1, 0.2, 0.3)
    x, y, z = k.interaction_coefficients
    assert abs(x) >= abs(y) >= abs(z) - 1e-8


def test_kak_canonicalize_vector_range():
    k = kak_canonicalize_vector(0.1, 0.2, 0.3)
    for c in k.interaction_coefficients:
        assert -np.pi / 4 - 1e-8 <= c <= np.pi / 4 + 1e-8


def test_kak_canonicalize_vector_unitary_preserved():
    k = kak_canonicalize_vector(0.1, 0.2, 0.3)
    u = k._unitary_()
    assert np.allclose(u @ u.conj().T, np.eye(4), atol=1e-6)


# ---------------------------------------------------------------------------
# kak_decomposition
# ---------------------------------------------------------------------------

def test_kak_decomposition_identity():
    k = kak_decomposition(np.eye(4))
    assert np.allclose(k.interaction_coefficients, (0, 0, 0), atol=1e-6)


def test_kak_decomposition_roundtrip():
    for seed in range(3):
        u = _random_unitary(4, seed)
        k = kak_decomposition(u)
        recon = k._unitary_()
        _assert_unitary_equal_up_to_phase(u, recon, atol=1e-5)


def test_kak_decomposition_passthrough():
    k = KakDecomposition(interaction_coefficients=(0.1, 0.2, 0.3))
    assert kak_decomposition(k) is k


def test_kak_decomposition_bad_shape_raises():
    with pytest.raises(ValueError, match='4x4 unitary'):
        kak_decomposition(np.eye(3))


def test_kak_decomposition_not_unitary_raises():
    with pytest.raises(ValueError, match='4x4 unitary'):
        kak_decomposition(np.eye(4) * 2)


# ---------------------------------------------------------------------------
# kak_vector
# ---------------------------------------------------------------------------

def test_kak_vector_identity():
    v = kak_vector(np.eye(4))
    assert np.allclose(v, (0, 0, 0), atol=1e-6)


def test_kak_vector_empty():
    v = kak_vector(np.zeros((0, 4, 4)))
    assert v.shape == (0, 3)


def test_kak_vector_batch():
    us = np.array([np.eye(4), np.eye(4)])
    v = kak_vector(us)
    assert v.shape == (2, 3)
    assert np.allclose(v, 0, atol=1e-6)


def test_kak_vector_bad_shape_raises():
    with pytest.raises(ValueError, match='shape'):
        kak_vector(np.eye(3))


def test_kak_vector_negative_atol_raises():
    with pytest.raises(ValueError, match='atol'):
        kak_vector(np.eye(4), atol=-1)


def test_kak_vector_not_unitary_raises():
    with pytest.raises(ValueError, match='unitary'):
        kak_vector(np.eye(4) * 2)


def test_kak_vector_canonical_range():
    for seed in range(3):
        u = _random_unitary(4, seed)
        v = kak_vector(u)
        assert v.shape == (3,)
        for c in v:
            assert -np.pi / 4 - 1e-6 <= c <= np.pi / 4 + 1e-6


# ---------------------------------------------------------------------------
# num_cnots_required
# ---------------------------------------------------------------------------

def test_num_cnots_required_identity():
    assert num_cnots_required(np.eye(4)) == 0


def test_num_cnots_required_bad_shape_raises():
    with pytest.raises(ValueError, match='shape'):
        num_cnots_required(np.eye(3))


def test_num_cnots_required_returns_int():
    u = _random_unitary(4, 0)
    n = num_cnots_required(u)
    assert isinstance(n, int)
    assert 0 <= n <= 3


# ---------------------------------------------------------------------------
# extract_right_diag
# ---------------------------------------------------------------------------

def test_extract_right_diag_identity():
    d = extract_right_diag(np.eye(4))
    assert d.shape == (4, 4)
    assert np.allclose(np.diag(d), [1, 1, 1, 1], atol=1e-6)


def test_extract_right_diag_is_diagonal():
    u = _random_unitary(4, 0)
    d = extract_right_diag(u)
    assert np.allclose(d, np.diag(np.diag(d)), atol=1e-8)


def test_extract_right_diag_unitary():
    u = _random_unitary(4, 0)
    d = extract_right_diag(u)
    assert np.allclose(d @ d.conj().T, np.eye(4), atol=1e-6)


# ---------------------------------------------------------------------------
# Module constants
# ---------------------------------------------------------------------------

def test_magic_is_unitary():
    assert np.allclose(MAGIC @ MAGIC_CONJ_T, np.eye(4), atol=1e-8)


def test_kak_magic_is_unitary():
    assert np.allclose(KAK_MAGIC @ KAK_MAGIC_DAG, np.eye(4), atol=1e-8)


def test_yy_shape():
    assert YY.shape == (4, 4)


def test_kak_gamma_shape():
    assert KAK_GAMMA.shape == (4, 4)