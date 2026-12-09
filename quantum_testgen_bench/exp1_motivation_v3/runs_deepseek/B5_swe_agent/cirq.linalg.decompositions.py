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

"""Deterministic unit tests for cirq.linalg.decompositions."""

import math

import numpy as np
import pytest

import cirq
from cirq.linalg import decompositions as dec


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _random_unitary(n, seed):
    rng = np.random.default_rng(seed)
    m = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    q, r = np.linalg.qr(m)
    d = np.diagonal(r)
    return q * (d / np.abs(d))


def _random_su2(seed):
    u = _random_unitary(2, seed)
    return u / np.sqrt(np.linalg.det(u))


# ---------------------------------------------------------------------------
# _phase_matrix / _rotation_matrix
# ---------------------------------------------------------------------------

def test_phase_matrix():
    m = dec._phase_matrix(0.5)
    np.testing.assert_allclose(m, np.diag([1, np.exp(0.5j)]))
    np.testing.assert_allclose(dec._phase_matrix(0), np.eye(2))


def test_rotation_matrix():
    m = dec._rotation_matrix(0.3)
    np.testing.assert_allclose(m, [[np.cos(0.3), -np.sin(0.3)], [np.sin(0.3), np.cos(0.3)]])
    np.testing.assert_allclose(dec._rotation_matrix(0), np.eye(2))


# ---------------------------------------------------------------------------
# deconstruct_single_qubit_matrix_into_angles
# ---------------------------------------------------------------------------

def test_deconstruct_single_qubit_identity():
    a, b, c = dec.deconstruct_single_qubit_matrix_into_angles(np.eye(2))
    np.testing.assert_allclose([a, b, c], [0, 0, 0], atol=1e-8)


@pytest.mark.parametrize("seed", range(5))
def test_deconstruct_single_qubit_roundtrip(seed):
    u = _random_unitary(2, seed)
    z0, y, z1 = dec.deconstruct_single_qubit_matrix_into_angles(u)
    zmat = np.diag([1, -1])
    ymat = np.array([[0, -1j], [1j, 0]])
    # U = Z^(z1/pi) Y^(y/pi) Z^(z0/pi)
    def zpow(t):
        return np.cos(t / 2) * np.eye(2) - 1j * np.sin(t / 2) * zmat

    def ypow(t):
        return np.cos(t / 2) * np.eye(2) - 1j * np.sin(t / 2) * ymat

    recon = zpow(z1) @ ypow(y) @ zpow(z0)
    # equal up to global phase
    ratio = recon[0, 0] / u[0, 0]
    np.testing.assert_allclose(recon, ratio * u, atol=1e-8)


# ---------------------------------------------------------------------------
# unitary_eig
# ---------------------------------------------------------------------------

def test_unitary_eig_identity():
    vals, v = dec.unitary_eig(np.eye(4))
    np.testing.assert_allclose(sorted(np.real(vals)), [1, 1, 1, 1], atol=1e-8)
    np.testing.assert_allclose(v @ v.conj().T, np.eye(4), atol=1e-8)


@pytest.mark.parametrize("seed", range(4))
def test_unitary_eig_hermitian(seed):
    rng = np.random.default_rng(seed)
    m = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
    m = m + m.conj().T
    vals, v = dec.unitary_eig(m)
    np.testing.assert_allclose(v @ np.diag(vals) @ v.conj().T, m, atol=1e-8)
    np.testing.assert_allclose(v @ v.conj().T, np.eye(4), atol=1e-8)


def test_unitary_eig_not_normal_raises():
    m = np.array([[1, 1], [0, 1]], dtype=complex)
    with pytest.raises(ValueError, match="normal"):
        dec.unitary_eig(m)


def test_unitary_eig_no_check():
    m = np.array([[1, 1], [0, 1]], dtype=complex)
    vals, v = dec.unitary_eig(m, check_preconditions=False)
    assert vals.shape == (2,)


# ---------------------------------------------------------------------------
# map_eigenvalues
# ---------------------------------------------------------------------------

def test_map_eigenvalues_identity():
    out = dec.map_eigenvalues(np.eye(2), lambda x: x)
    np.testing.assert_allclose(out, np.eye(2), atol=1e-8)


def test_map_eigenvalues_square():
    m = np.diag([2.0, 3.0])
    out = dec.map_eigenvalues(m, lambda x: x * x)
    np.testing.assert_allclose(out, np.diag([4.0, 9.0]), atol=1e-8)


def test_map_eigenvalues_exp_of_hermitian():
    m = np.array([[0, 1], [1, 0]], dtype=complex)
    out = dec.map_eigenvalues(m, lambda x: np.exp(1j * x))
    np.testing.assert_allclose(out, np.array([[np.cos(1), 1j * np.sin(1)],
                                              [1j * np.sin(1), np.cos(1)]]), atol=1e-8)


# ---------------------------------------------------------------------------
# kron_factor_4x4_to_2x2s
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("seed", range(4))
def test_kron_factor_roundtrip(seed):
    a = _random_su2(seed)
    b = _random_su2(seed + 100)
    g = np.exp(1j * 0.7)
    mat = g * np.kron(a, b)
    g2, a2, b2 = dec.kron_factor_4x4_to_2x2s(mat)
    np.testing.assert_allclose(g2 * np.kron(a2, b2), mat, atol=1e-8)
    np.testing.assert_allclose(np.linalg.det(a2), 1, atol=1e-8)
    np.testing.assert_allclose(np.linalg.det(b2), 1, atol=1e-8)


def test_kron_factor_invalid_raises():
    u = np.eye(4, dtype=complex)
    u[0, 0] = 1j
    with pytest.raises(ValueError, match="kronecker"):
        dec.kron_factor_4x4_to_2x2s(u)


# ---------------------------------------------------------------------------
# so4_to_magic_su2s
# ---------------------------------------------------------------------------

def test_so4_to_magic_su2s_identity():
    a, b = dec.so4_to_magic_su2s(np.eye(4))
    np.testing.assert_allclose(a, np.eye(2), atol=1e-8)
    np.testing.assert_allclose(b, np.eye(2), atol=1e-8)


def test_so4_to_magic_su2s_bad_shape():
    with pytest.raises(ValueError, match="special orthogonal"):
        dec.so4_to_magic_su2s(np.eye(3))


def test_so4_to_magic_su2s_not_so4():
    with pytest.raises(ValueError, match="special orthogonal"):
        dec.so4_to_magic_su2s(np.eye(4) * 2)


def test_so4_to_magic_su2s_no_check():
    a, b = dec.so4_to_magic_su2s(np.eye(4), check_preconditions=False)
    np.testing.assert_allclose(a, np.eye(2), atol=1e-8)


# ---------------------------------------------------------------------------
# AxisAngleDecomposition
# ---------------------------------------------------------------------------

def test_axis_angle_decomposition_init():
    d = dec.AxisAngleDecomposition(angle=0.5, axis=(1, 0, 0), global_phase=1j)
    assert d.angle == 0.5
    assert d.axis == (1.0, 0.0, 0.0)
    assert d.global_phase == 1j


def test_axis_angle_decomposition_unnormalized_raises():
    with pytest.raises(ValueError, match="normalized"):
        dec.AxisAngleDecomposition(angle=0.5, axis=(1, 1, 0), global_phase=1)


def test_axis_angle_decomposition_unitary():
    d = dec.AxisAngleDecomposition(angle=np.pi / 2, axis=(0, 0, 1), global_phase=1)
    expected = np.diag([np.exp(-1j * np.pi / 4), np.exp(1j * np.pi / 4)])
    np.testing.assert_allclose(d._unitary_(), expected, atol=1e-8)


def test_axis_angle_decomposition_canonicalize_axis_sign():
    d = dec.AxisAngleDecomposition(angle=0.5, axis=(-1, 0, 0), global_phase=1)
    c = d.canonicalize()
    assert c.axis[0] > 0
    np.testing.assert_allclose(c._unitary_(), d._unitary_(), atol=1e-8)


def test_axis_angle_decomposition_canonicalize_angle_wrap():
    d = dec.AxisAngleDecomposition(angle=3 * np.pi, axis=(1, 0, 0), global_phase=1)
    c = d.canonicalize()
    assert -np.pi < c.angle <= np.pi + 1e-8
    np.testing.assert_allclose(c._unitary_(), d._unitary_(), atol=1e-8)


def test_axis_angle_decomposition_equality():
    d1 = dec.AxisAngleDecomposition(angle=0.5, axis=(1, 0, 0), global_phase=1)
    d2 = dec.AxisAngleDecomposition(angle=0.5, axis=(1, 0, 0), global_phase=1)
    assert d1 == d2
    d3 = dec.AxisAngleDecomposition(angle=0.6, axis=(1, 0, 0), global_phase=1)
    assert d1 != d3


def test_axis_angle_decomposition_str_repr():
    d = dec.AxisAngleDecomposition(angle=np.pi, axis=(1, 0, 0), global_phase=1)
    s = str(d)
    assert "π" in s
    r = repr(d)
    assert r.startswith("cirq.AxisAngleDecomposition(")


# ---------------------------------------------------------------------------
# axis_angle
# ---------------------------------------------------------------------------

def test_axis_angle_identity():
    d = dec.axis_angle(np.eye(2))
    assert d.angle == 0
    assert d.axis == (1, 0, 0)


@pytest.mark.parametrize("seed", range(5))
def test_axis_angle_roundtrip(seed):
    u = _random_unitary(2, seed)
    d = dec.axis_angle(u)
    np.testing.assert_allclose(d._unitary_(), u, atol=1e-8)


def test_axis_angle_x_gate():
    d = dec.axis_angle(cirq.unitary(cirq.X))
    np.testing.assert_allclose(abs(d.angle), np.pi, atol=1e-8)


# ---------------------------------------------------------------------------
# KakDecomposition
# ---------------------------------------------------------------------------

def test_kak_decomposition_defaults():
    k = dec.KakDecomposition(interaction_coefficients=(0.1, 0.2, 0.3))
    np.testing.assert_allclose(k.single_qubit_operations_before[0], np.eye(2))
    np.testing.assert_allclose(k.single_qubit_operations_after[1], np.eye(2))
    assert k.global_phase == 1


def test_kak_decomposition_unitary_identity():
    k = dec.KakDecomposition(interaction_coefficients=(0, 0, 0))
    np.testing.assert_allclose(k._unitary_(), np.eye(4), atol=1e-8)


def test_kak_decomposition_has_unitary():
    k = dec.KakDecomposition(interaction_coefficients=(0.1, 0.2, 0.3))
    assert k._has_unitary_()
    np.testing.assert_allclose(cirq.unitary(k), k._unitary_(), atol=1e-8)


def test_kak_decomposition_equality():
    k1 = dec.KakDecomposition(interaction_coefficients=(0.1, 0.2, 0.3))
    k2 = dec.KakDecomposition(interaction_coefficients=(0.1, 0.2, 0.3))
    assert k1 == k2
    k3 = dec.KakDecomposition(interaction_coefficients=(0.1, 0.2, 0.4))
    assert k1 != k3


def test_kak_decomposition_str_repr():
    k = dec.KakDecomposition(interaction_coefficients=(0.1, 0.2, 0.3))
    assert "KAK" in str(k)
    assert repr(k).startswith("cirq.KakDecomposition(")


def test_kak_decomposition_decompose():
    k = dec.KakDecomposition(interaction_coefficients=(0.1, 0.2, 0.3))
    a, b = cirq.LineQubit.range(2)
    ops = k._decompose_((a, b))
    assert len(ops) == 8


# ---------------------------------------------------------------------------
# kak_canonicalize_vector
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("vec", [
    (0.1, 0.2, 0.3),
    (0.5, 0.1, -0.2),
    (-0.3, 0.4, 0.1),
    (np.pi / 4, 0.1, -0.05),
    (0.0, 0.0, 0.0),
])
def test_kak_canonicalize_vector_invariants(vec):
    k = dec.kak_canonicalize_vector(*vec)
    x, y, z = k.interaction_coefficients
    assert 0 <= abs(z) <= y + 1e-8
    assert y <= x + 1e-8
    assert x <= np.pi / 4 + 1e-8
    if abs(x - np.pi / 4) < 1e-8:
        assert z >= -1e-8


@pytest.mark.parametrize("vec", [
    (0.1, 0.2, 0.3),
    (0.5, 0.1, -0.2),
    (-0.3, 0.4, 0.1),
])
def test_kak_canonicalize_vector_preserves_unitary(vec):
    k = dec.kak_canonicalize_vector(*vec)
    x, y, z = vec
    xm = np.array([[0, 1], [1, 0]])
    ym = np.array([[0, -1j], [1j, 0]])
    zm = np.diag([1, -1])
    orig = dec.map_eigenvalues(np.kron(xm, xm), lambda v: np.exp(1j * v * x))
    orig = orig @ dec.map_eigenvalues(np.kron(ym, ym), lambda v: np.exp(1j * v * y))
    orig = orig @ dec.map_eigenvalues(np.kron(zm, zm), lambda v: np.exp(1j * v * z))
    np.testing.assert_allclose(k._unitary_(), orig, atol=1e-8)


# ---------------------------------------------------------------------------
# kak_decomposition
# ---------------------------------------------------------------------------

def test_kak_decomposition_identity():
    k = dec.kak_decomposition(np.eye(4))
    np.testing.assert_allclose(k.interaction_coefficients, (0, 0, 0), atol=1e-8)
    np.testing.assert_allclose(k._unitary_(), np.eye(4), atol=1e-8)


def test_kak_decomposition_passthrough():
    k = dec.KakDecomposition(interaction_coefficients=(0.1, 0.2, 0.3))
    assert dec.kak_decomposition(k) is k


def test_kak_decomposition_bad_shape():
    with pytest.raises(ValueError, match="4x4 unitary"):
        dec.kak_decomposition(np.eye(3))


def test_kak_decomposition_not_unitary():
    with pytest.raises(ValueError, match="4x4 unitary"):
        dec.kak_decomposition(np.eye(4) * 2)


@pytest.mark.parametrize("seed", range(4))
def test_kak_decomposition_roundtrip(seed):
    u = _random_unitary(4, seed)
    k = dec.kak_decomposition(u)
    np.testing.assert_allclose(k._unitary_(), u, atol=1e-6)
    x, y, z = k.interaction_coefficients
    assert 0 <= abs(z) <= y + 1e-8
    assert y <= x + 1e-8
    assert x <= np.pi / 4 + 1e-8


def test_kak_decomposition_cz():
    k = dec.kak_decomposition(cirq.unitary(cirq.CZ))
    np.testing.assert_allclose(k.interaction_coefficients, (np.pi / 4, 0, 0), atol=1e-8)


def test_kak_decomposition_swap():
    k = dec.kak_decomposition(cirq.unitary(cirq.SWAP))
    np.testing.assert_allclose(k.interaction_coefficients, (np.pi / 4, np.pi / 4, np.pi / 4),
                               atol=1e-8)


# ---------------------------------------------------------------------------
# kak_vector
# ---------------------------------------------------------------------------

def test_kak_vector_identity():
    np.testing.assert_allclose(dec.kak_vector(np.eye(4)), [0, 0, 0], atol=1e-8)


def test_kak_vector_empty():
    out = dec.kak_vector(np.zeros((0, 4, 4)))
    assert out.shape == (0, 3)


def test_kak_vector_bad_shape():
    with pytest.raises(ValueError, match="shape"):
        dec.kak_vector(np.eye(3))


def test_kak_vector_negative_atol():
    with pytest.raises(ValueError, match="atol"):
        dec.kak_vector(np.eye(4), atol=-1)


def test_kak_vector_not_unitary():
    with pytest.raises(ValueError, match="unitary"):
        dec.kak_vector(np.eye(4) * 2)


def test_kak_vector_batch():
    unitaries = [cirq.unitary(cirq.CZ), cirq.unitary(cirq.ISWAP)]
    out = dec.kak_vector(unitaries) * 4 / np.pi
    np.testing.assert_allclose(out, [[1, 0, 0], [1, 1, 0]], atol=1e-8)


def test_kak_vector_no_check():
    out = dec.kak_vector(np.eye(4), check_preconditions=False)
    np.testing.assert_allclose(out, [0, 0, 0], atol=1e-8)


# ---------------------------------------------------------------------------
# _canonicalize_kak_vector
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("vec", [
    [0.1, 0.2, 0.3],
    [0.5, 0.1, -0.2],
    [-0.3, 0.4, 0.1],
    [np.pi / 4, 0.1, -0.05],
])
def test_canonicalize_kak_vector_invariants(vec):
    out = dec._canonicalize_kak_vector(np.array(vec), 1e-8)
    x, y, z = out
    assert 0 <= abs(z) <= y + 1e-8
    assert y <= x + 1e-8
    assert x <= np.pi / 4 + 1e-8


# ---------------------------------------------------------------------------
# num_cnots_required
# ---------------------------------------------------------------------------

def test_num_cnots_identity():
    assert dec.num_cnots_required(np.eye(4)) == 0


def test_num_cnots_bad_shape():
    with pytest.raises(ValueError, match="4,4"):
        dec.num_cnots_required(np.eye(3))


def test_num_cnots_cz():
    assert dec.num_cnots_required(cirq.unitary(cirq.CZ)) == 1


def test_num_cnots_swap():
    assert dec.num_cnots_required(cirq.unitary(cirq.SWAP)) == 3


def test_num_cnots_random():
    u = _random_unitary(4, 42)
    n = dec.num_cnots_required(u)
    assert n in (0, 1, 2, 3)


# ---------------------------------------------------------------------------
# _gamma / extract_right_diag
# ---------------------------------------------------------------------------

def test_gamma_identity():
    np.testing.assert_allclose(dec._gamma(np.eye(4)), np.eye(4), atol=1e-8)


def test_extract_right_diag_diagonal():
    u = cirq.unitary(cirq.CZ)
    d = dec.extract_right_diag(u)
    np.testing.assert_allclose(d, np.diag(np.diagonal(d)), atol=1e-8)
    assert d.shape == (4, 4)


# ---------------------------------------------------------------------------
# scatter_plot_normalized_kak_interaction_coefficients
# ---------------------------------------------------------------------------

def test_scatter_plot_returns_axes():
    import matplotlib
    matplotlib.use("Agg")
    ax = dec.scatter_plot_normalized_kak_interaction_coefficients(
        [cirq.unitary(cirq.CZ), cirq.unitary(cirq.ISWAP)], include_frame=True
    )
    assert ax is not None


def test_scatter_plot_no_frame():
    import matplotlib
    matplotlib.use("Agg")
    ax = dec.scatter_plot_normalized_kak_interaction_coefficients(
        [cirq.unitary(cirq.CZ)], include_frame=False
    )
    assert ax is not None


def test_scatter_plot_single_matrix():
    import matplotlib
    matplotlib.use("Agg")
    ax = dec.scatter_plot_normalized_kak_interaction_coefficients(cirq.unitary(cirq.CZ))
    assert ax is not None


# ---------------------------------------------------------------------------
# Additional edge cases and stronger invariants
# ---------------------------------------------------------------------------

def test_axis_angle_decomposition_canonicalize_atol_assert():
    d = dec.AxisAngleDecomposition(angle=0.5, axis=(1, 0, 0), global_phase=1)
    with pytest.raises(AssertionError):
        d.canonicalize(atol=-1)


def test_axis_angle_decomposition_canonicalize_2pi():
    d = dec.AxisAngleDecomposition(angle=2 * np.pi, axis=(1, 0, 0), global_phase=1)
    c = d.canonicalize()
    np.testing.assert_allclose(c.angle, 0, atol=1e-8)
    np.testing.assert_allclose(c._unitary_(), d._unitary_(), atol=1e-8)


def test_axis_angle_decomposition_canonicalize_idempotent():
    d = dec.AxisAngleDecomposition(angle=5.0, axis=(-0.6, 0.8, 0), global_phase=1j)
    c1 = d.canonicalize()
    c2 = c1.canonicalize()
    assert c1 == c2


def test_axis_angle_decomposition_str_negative_axis():
    d = dec.AxisAngleDecomposition(angle=0.5, axis=(0.6, -0.8, 0), global_phase=1)
    s = str(d)
    assert "-" in s
    assert "X" in s and "Y" in s


def test_axis_angle_decomposition_str_axis_terms():
    d = dec.AxisAngleDecomposition(angle=0.5, axis=(1, 0, 0), global_phase=1)
    assert "X" in str(d)
    assert "Y" not in str(d)


def test_axis_angle_decomposition_value_equality_periodic():
    # angle differing by 4*pi (two full turns) preserves global phase -> equal
    d1 = dec.AxisAngleDecomposition(angle=0.5, axis=(1, 0, 0), global_phase=1)
    d2 = dec.AxisAngleDecomposition(angle=0.5 + 4 * np.pi, axis=(1, 0, 0), global_phase=1)
    assert d1 == d2


def test_axis_angle_decomposition_2pi_flips_phase():
    # A single 2*pi turn flips the global phase, so the decompositions differ.
    d1 = dec.AxisAngleDecomposition(angle=0.5, axis=(1, 0, 0), global_phase=1)
    d2 = dec.AxisAngleDecomposition(angle=0.5 + 2 * np.pi, axis=(1, 0, 0), global_phase=1)
    assert d1 != d2
    # They differ only by a global phase of -1.
    np.testing.assert_allclose(d1._unitary_(), -d2._unitary_(), atol=1e-8)


def test_axis_angle_roundtrip_global_phase():
    u = _random_unitary(2, 11)
    d = dec.axis_angle(u)
    np.testing.assert_allclose(d._unitary_(), u, atol=1e-8)
    assert abs(d.global_phase) == pytest.approx(1, abs=1e-8)


def test_axis_angle_axis_normalized():
    u = _random_unitary(2, 12)
    d = dec.axis_angle(u)
    assert np.linalg.norm(d.axis) == pytest.approx(1, abs=1e-8)


def test_kak_decomposition_unitary_roundtrip_random():
    rng = np.random.default_rng(99)
    for _ in range(3):
        m = rng.standard_normal((2, 2)) + 1j * rng.standard_normal((2, 2))
        q, r = np.linalg.qr(m)
        a = q * (np.diag(r) / np.abs(np.diag(r)))
        m = rng.standard_normal((2, 2)) + 1j * rng.standard_normal((2, 2))
        q, r = np.linalg.qr(m)
        b = q * (np.diag(r) / np.abs(np.diag(r)))
        k = dec.KakDecomposition(
            global_phase=np.exp(1j * 0.3),
            single_qubit_operations_before=(a, b),
            interaction_coefficients=(0.1, 0.2, 0.3),
            single_qubit_operations_after=(b, a),
        )
        u = k._unitary_()
        np.testing.assert_allclose(u @ u.conj().T, np.eye(4), atol=1e-8)


def test_kak_decomposition_decompose_ops():
    k = dec.KakDecomposition(interaction_coefficients=(0.1, 0.2, 0.3))
    a, b = cirq.LineQubit.range(2)
    ops = k._decompose_((a, b))
    assert isinstance(ops[0], cirq.Operation)
    # first op is global phase
    assert isinstance(ops[0].gate, cirq.GlobalPhaseGate)


def test_kak_decomposition_repr_eval():
    k = dec.KakDecomposition(interaction_coefficients=(0.1, 0.2, 0.3))
    r = repr(k)
    assert "interaction_coefficients" in r
    assert "global_phase" in r


def test_kak_canonicalize_vector_global_phase_magnitude():
    k = dec.kak_canonicalize_vector(0.1, 0.2, 0.3)
    assert abs(k.global_phase) == pytest.approx(1, abs=1e-8)


def test_kak_canonicalize_vector_identity():
    k = dec.kak_canonicalize_vector(0, 0, 0)
    np.testing.assert_allclose(k.interaction_coefficients, (0, 0, 0), atol=1e-8)
    np.testing.assert_allclose(k._unitary_(), np.eye(4), atol=1e-8)


def test_kak_canonicalize_vector_large_values():
    k = dec.kak_canonicalize_vector(10.0, -7.0, 3.0)
    x, y, z = k.interaction_coefficients
    assert 0 <= abs(z) <= y + 1e-8
    assert y <= x + 1e-8
    assert x <= np.pi / 4 + 1e-8


def test_kak_vector_swap_pathological():
    # SWAP is the pathological case handled specially
    out = dec.kak_vector(cirq.unitary(cirq.SWAP)) * 4 / np.pi
    np.testing.assert_allclose(out, [1, 1, 1], atol=1e-8)


def test_kak_vector_3d_batch():
    u = np.stack([cirq.unitary(cirq.CZ)] * 3)
    out = dec.kak_vector(u)
    assert out.shape == (3, 3)
    np.testing.assert_allclose(out * 4 / np.pi, [[1, 0, 0]] * 3, atol=1e-8)


def test_kak_vector_returns_float():
    out = dec.kak_vector(np.eye(4))
    assert out.dtype == np.float64


def test_kak_vector_canonical_invariants_random():
    rng = np.random.default_rng(5)
    for _ in range(5):
        m = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
        q, r = np.linalg.qr(m)
        u = q * (np.diag(r) / np.abs(np.diag(r)))
        x, y, z = dec.kak_vector(u)
        assert 0 <= abs(z) <= y + 1e-8
        assert y <= x + 1e-8
        assert x <= np.pi / 4 + 1e-8


def test_canonicalize_kak_vector_batch():
    k = np.array([[0.1, 0.2, 0.3], [0.5, 0.1, -0.2]])
    out = dec._canonicalize_kak_vector(k, 1e-8)
    assert out.shape == (2, 3)
    for row in out:
        x, y, z = row
        assert 0 <= abs(z) <= y + 1e-8
        assert y <= x + 1e-8


def test_num_cnots_local():
    u = np.kron(cirq.unitary(cirq.X), cirq.unitary(cirq.Y))
    assert dec.num_cnots_required(u) == 0


def test_num_cnots_cnot():
    assert dec.num_cnots_required(cirq.unitary(cirq.CNOT)) == 1


def test_num_cnots_iswap():
    assert dec.num_cnots_required(cirq.unitary(cirq.ISWAP)) == 2


def test_num_cnots_three():
    rng = np.random.default_rng(3)
    m = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
    q, r = np.linalg.qr(m)
    u = q * (np.diag(r) / np.abs(np.diag(r)))
    assert dec.num_cnots_required(u) == 3


def test_gamma_su4_property():
    u = _random_su2(1)
    u4 = np.kron(u, u)
    g = dec._gamma(u4)
    np.testing.assert_allclose(g @ g.conj().T, np.eye(4), atol=1e-8)


def test_extract_right_diag_first_last_one():
    rng = np.random.default_rng(3)
    m = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
    q, r = np.linalg.qr(m)
    u = q * (np.diag(r) / np.abs(np.diag(r)))
    d = dec.extract_right_diag(u)
    np.testing.assert_allclose(d[0, 0], 1, atol=1e-8)
    np.testing.assert_allclose(d[3, 3], 1, atol=1e-8)
    assert abs(d[1, 1]) == pytest.approx(1, abs=1e-8)


def test_scatter_plot_with_ax_reuse():
    import matplotlib
    matplotlib.use("Agg")
    ax = dec.scatter_plot_normalized_kak_interaction_coefficients(
        [cirq.unitary(cirq.CZ)], include_frame=True
    )
    ax2 = dec.scatter_plot_normalized_kak_interaction_coefficients(
        [cirq.unitary(cirq.ISWAP)], include_frame=False, ax=ax
    )
    assert ax2 is ax


def test_scatter_plot_kak_decomposition_input():
    import matplotlib
    matplotlib.use("Agg")
    k = dec.KakDecomposition(interaction_coefficients=(0.1, 0.2, 0.3))
    ax = dec.scatter_plot_normalized_kak_interaction_coefficients([k])
    assert ax is not None


def test_scatter_plot_empty():
    import matplotlib
    matplotlib.use("Agg")
    ax = dec.scatter_plot_normalized_kak_interaction_coefficients([])
    assert ax is not None


def test_map_eigenvalues_atol_param():
    out = dec.map_eigenvalues(np.eye(2), lambda x: x + 1, atol=1e-6)
    np.testing.assert_allclose(out, 2 * np.eye(2), atol=1e-8)


def test_unitary_eig_atol_param():
    vals, v = dec.unitary_eig(np.eye(2), atol=1e-6)
    np.testing.assert_allclose(vals, [1, 1], atol=1e-8)


def test_kak_decomposition_no_check_preconditions():
    u = _random_unitary(4, 21)
    k = dec.kak_decomposition(u, check_preconditions=False)
    np.testing.assert_allclose(k._unitary_(), u, atol=1e-6)


def test_kak_decomposition_from_gate():
    k = dec.kak_decomposition(cirq.CZ)
    np.testing.assert_allclose(k.interaction_coefficients, (np.pi / 4, 0, 0), atol=1e-8)


def test_kak_decomposition_from_operation():
    a, b = cirq.LineQubit.range(2)
    k = dec.kak_decomposition(cirq.CZ(a, b))
    np.testing.assert_allclose(k.interaction_coefficients, (np.pi / 4, 0, 0), atol=1e-8)


# ---------------------------------------------------------------------------
# Module-level constants and so4 roundtrip
# ---------------------------------------------------------------------------

def test_magic_constants():
    np.testing.assert_allclose(dec.MAGIC @ dec.MAGIC_CONJ_T, np.eye(4), atol=1e-8)
    np.testing.assert_allclose(dec.MAGIC, dec.KAK_MAGIC, atol=1e-8)
    np.testing.assert_allclose(dec.KAK_MAGIC_DAG, dec.KAK_MAGIC.conj().T, atol=1e-8)
    assert dec.YY.shape == (4, 4)


def test_so4_to_magic_su2s_roundtrip():
    rng = np.random.default_rng(1)
    m = rng.standard_normal((4, 4))
    q, _ = np.linalg.qr(m)
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    a, b = dec.so4_to_magic_su2s(q)
    recon = dec.MAGIC_CONJ_T @ np.kron(a, b) @ dec.MAGIC
    np.testing.assert_allclose(recon, q, atol=1e-6)
    np.testing.assert_allclose(np.linalg.det(a), 1, atol=1e-8)
    np.testing.assert_allclose(np.linalg.det(b), 1, atol=1e-8)


def test_kak_decomposition_global_phase_magnitude():
    u = _random_unitary(4, 33)
    k = dec.kak_decomposition(u)
    assert abs(k.global_phase) == pytest.approx(1, abs=1e-8)


def test_kak_decomposition_single_qubit_ops_unitary():
    u = _random_unitary(4, 34)
    k = dec.kak_decomposition(u)
    for op in k.single_qubit_operations_before + k.single_qubit_operations_after:
        np.testing.assert_allclose(op @ op.conj().T, np.eye(2), atol=1e-8)
