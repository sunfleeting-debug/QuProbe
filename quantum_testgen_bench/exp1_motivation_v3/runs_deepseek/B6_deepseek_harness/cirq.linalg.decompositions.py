"""Deterministic pytest suite for :mod:`cirq.linalg.decompositions`.

The tests below exercise the public helpers, the two value-equality classes
(``AxisAngleDecomposition`` and ``KakDecomposition``) and the KAK machinery,
including error paths and behavioural invariants.  Everything imports from the
installed ``cirq`` package rather than the read-only reference copy.
"""

import math

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

import cirq  # noqa: E402
from cirq.linalg import decompositions as dec  # noqa: E402


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.diag([1, -1]).astype(complex)

SEEDS = [0, 1, 2, 3, 4]


def random_unitary(n: int, seed: int) -> np.ndarray:
    return cirq.testing.random_unitary(n, random_state=seed)


def random_special_unitary(n: int, seed: int) -> np.ndarray:
    return cirq.testing.random_special_unitary(n, random_state=seed)


def phase_matrix(angle: float) -> np.ndarray:
    """P(angle) = diag(1, exp(i*angle)) == cirq.Z**(angle/pi)."""
    return np.diag([1.0, np.exp(1j * angle)])


def y_rotation(angle: float) -> np.ndarray:
    """exp(i*angle*Y/2) == cirq.Y**(angle/pi)."""
    c, s = np.cos(angle / 2), np.sin(angle / 2)
    return np.array([[c, -s], [s, c]], dtype=complex)


def interaction_unitary(x: float, y: float, z: float) -> np.ndarray:
    """exp(i*(x*XX + y*YY + z*ZZ))."""

    def exp_term(m: np.ndarray, c: float) -> np.ndarray:
        return dec.map_eigenvalues(np.kron(m, m), lambda v: np.exp(1j * v * c))

    return exp_term(Z, z) @ exp_term(Y, y) @ exp_term(X, x)


def assert_same_up_to_global_phase(actual, expected, atol: float = 1e-8) -> None:
    actual = np.asarray(actual)
    expected = np.asarray(expected)
    idx = np.unravel_index(int(np.argmax(np.abs(expected))), expected.shape)
    phase = actual[idx] / expected[idx]
    assert abs(abs(phase) - 1) < 1e-6, f"not a unit phase: {phase}"
    np.testing.assert_allclose(actual, phase * expected, atol=atol)


def canonical_constraints_satisfied(k: dec.KakDecomposition, tol: float = 1e-9) -> bool:
    x, y, z = k.interaction_coefficients
    return (
        0 <= abs(z) + tol
        and abs(z) <= y + tol
        and y <= x + tol
        and x <= np.pi / 4 + tol
        and (abs(x - np.pi / 4) > 1e-8 or z >= -tol)
    )


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


# --------------------------------------------------------------------------- #
# Module level constants
# --------------------------------------------------------------------------- #


def test_magic_constants_are_consistent():
    assert dec.MAGIC.shape == (4, 4)
    assert dec.MAGIC_CONJ_T.shape == (4, 4)
    np.testing.assert_allclose(dec.MAGIC_CONJ_T, np.conj(dec.MAGIC.T))
    np.testing.assert_allclose(dec.MAGIC @ dec.MAGIC_CONJ_T, np.eye(4), atol=1e-8)
    np.testing.assert_allclose(dec.MAGIC_CONJ_T @ dec.MAGIC, np.eye(4), atol=1e-8)


def test_kak_constants_are_consistent():
    np.testing.assert_allclose(dec.KAK_MAGIC, dec.MAGIC)
    np.testing.assert_allclose(dec.KAK_MAGIC_DAG, np.conj(dec.KAK_MAGIC.T))
    assert dec.KAK_GAMMA.shape == (4, 4)
    np.testing.assert_allclose(dec.KAK_GAMMA.imag, np.zeros((4, 4)))
    np.testing.assert_allclose(
        dec.KAK_GAMMA,
        np.array([[1, 1, 1, 1], [1, 1, -1, -1], [-1, 1, -1, 1], [1, -1, -1, 1]]) * 0.25,
    )
    # The four rows are orthogonal and each has squared norm 1/4.
    np.testing.assert_allclose(dec.KAK_GAMMA @ dec.KAK_GAMMA.T, np.eye(4) / 4, atol=1e-12)


def test_yy_is_y_tensor_y():
    np.testing.assert_allclose(dec.YY, np.kron(Y, Y))
    np.testing.assert_allclose(dec.YY @ dec.YY, np.eye(4), atol=1e-12)


# --------------------------------------------------------------------------- #
# deconstruct_single_qubit_matrix_into_angles
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("seed", SEEDS)
def test_deconstruct_single_qubit_round_trip(seed):
    u = random_unitary(2, seed)
    p0, p1, p2 = dec.deconstruct_single_qubit_matrix_into_angles(u)
    reconstructed = phase_matrix(p2) @ y_rotation(p1) @ phase_matrix(p0)
    assert_same_up_to_global_phase(reconstructed, u, atol=1e-8)


@pytest.mark.parametrize(
    "gate",
    [cirq.X, cirq.Y, cirq.Z, cirq.H, cirq.S, cirq.T, cirq.X**0.25, cirq.Y**0.5, cirq.Z**0.75],
)
def test_deconstruct_single_qubit_known_gates(gate):
    u = cirq.unitary(gate)
    p0, p1, p2 = dec.deconstruct_single_qubit_matrix_into_angles(u)
    assert all(math.isfinite(a) for a in (p0, p1, p2))
    reconstructed = phase_matrix(p2) @ y_rotation(p1) @ phase_matrix(p0)
    assert_same_up_to_global_phase(reconstructed, u, atol=1e-8)


def test_deconstruct_single_qubit_identity():
    p0, p1, p2 = dec.deconstruct_single_qubit_matrix_into_angles(np.eye(2))
    reconstructed = phase_matrix(p2) @ y_rotation(p1) @ phase_matrix(p0)
    np.testing.assert_allclose(reconstructed, np.eye(2), atol=1e-8)
    assert p0 == pytest.approx(0.0, abs=1e-8)
    assert p1 == pytest.approx(0.0, abs=1e-8)
    assert p2 == pytest.approx(0.0, abs=1e-8)


def test_deconstruct_single_qubit_returns_tuple_of_floats():
    result = dec.deconstruct_single_qubit_matrix_into_angles(cirq.unitary(cirq.H))
    assert isinstance(result, tuple)
    assert len(result) == 3
    assert all(isinstance(a, float) for a in result)


# --------------------------------------------------------------------------- #
# unitary_eig
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("seed", SEEDS)
def test_unitary_eig_reconstructs_unitary(seed):
    u = random_unitary(4, seed)
    vals, vecs = dec.unitary_eig(u)
    assert vals.shape == (4,)
    assert vecs.shape == (4, 4)
    np.testing.assert_allclose(vecs @ vecs.conj().T, np.eye(4), atol=1e-8)
    np.testing.assert_allclose(vecs @ np.diag(vals) @ vecs.conj().T, u, atol=1e-8)


def test_unitary_eig_hermitian_matches_eigh():
    u = random_unitary(4, 5)
    h = (u + u.conj().T) / 2
    vals, vecs = dec.unitary_eig(h)
    np.testing.assert_allclose(np.sort(vals.real), np.sort(np.linalg.eigvalsh(h)), atol=1e-8)
    np.testing.assert_allclose(vecs @ np.diag(vals) @ vecs.conj().T, h, atol=1e-8)


def test_unitary_eig_accepts_scaled_identity():
    vals, vecs = dec.unitary_eig(3 * np.eye(3))
    np.testing.assert_allclose(np.sort(vals.real), [3, 3, 3], atol=1e-8)
    np.testing.assert_allclose(vecs @ vecs.conj().T, np.eye(3), atol=1e-8)


def test_unitary_eig_rejects_non_normal_matrix():
    non_normal = np.array([[0, 1], [0, 0]], dtype=complex)
    with pytest.raises(ValueError, match="normal"):
        dec.unitary_eig(non_normal)


def test_unitary_eig_skips_precondition_check():
    non_normal = np.array([[0, 1], [0, 0]], dtype=complex)
    vals, vecs = dec.unitary_eig(non_normal, check_preconditions=False)
    assert vals.shape == (2,)
    assert vecs.shape == (2, 2)


def test_unitary_eig_atol_controls_precondition():
    # A matrix that is normal only to within ~1e-5.
    almost_normal = np.array([[1.0, 1e-5], [0.0, 2.0]], dtype=complex)
    with pytest.raises(ValueError):
        dec.unitary_eig(almost_normal, atol=1e-8)
    vals, vecs = dec.unitary_eig(almost_normal, atol=1e-3)
    assert vals.shape == (2,)
    assert vecs.shape == (2, 2)


# --------------------------------------------------------------------------- #
# map_eigenvalues
# --------------------------------------------------------------------------- #


def test_map_eigenvalues_identity_function():
    u = random_unitary(4, 11)
    np.testing.assert_allclose(dec.map_eigenvalues(u, lambda v: v), u, atol=1e-8)


def test_map_eigenvalues_squaring():
    u = random_unitary(4, 12)
    np.testing.assert_allclose(dec.map_eigenvalues(u, lambda v: v * v), u @ u, atol=1e-6)


def test_map_eigenvalues_exponential_of_hermitian():
    u = random_unitary(4, 13)
    h = (u + u.conj().T) / 2
    w, vecs = np.linalg.eigh(h)
    expected = vecs @ np.diag(np.exp(w)) @ vecs.conj().T
    np.testing.assert_allclose(dec.map_eigenvalues(h, np.exp), expected, atol=1e-6)


def test_map_eigenvalues_constant_function():
    u = random_unitary(4, 14)
    out = dec.map_eigenvalues(u, lambda v: 2.0 + 0j)
    np.testing.assert_allclose(out, 2.0 * np.eye(4), atol=1e-8)


def test_map_eigenvalues_preserves_shape_for_3x3():
    h = np.diag([1.0, 2.0, 3.0])
    out = dec.map_eigenvalues(h, lambda v: v + 1)
    np.testing.assert_allclose(np.diag(out), [2, 3, 4], atol=1e-8)


# --------------------------------------------------------------------------- #
# kron_factor_4x4_to_2x2s
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("seed", SEEDS)
def test_kron_factor_round_trip(seed):
    a = random_special_unitary(2, seed)
    b = random_special_unitary(2, seed + 50)
    g = np.exp(1j * 0.37)
    matrix = g * np.kron(a, b)

    g2, f1, f2 = dec.kron_factor_4x4_to_2x2s(matrix)

    assert abs(abs(g2) - 1) < 1e-8
    assert g2.real >= 0
    np.testing.assert_allclose(np.linalg.det(f1), 1, atol=1e-8)
    np.testing.assert_allclose(np.linalg.det(f2), 1, atol=1e-8)
    np.testing.assert_allclose(matrix, g2 * np.kron(f1, f2), atol=1e-8)


def test_kron_factor_makes_global_phase_nonnegative():
    a = random_special_unitary(2, 101)
    b = random_special_unitary(2, 102)
    g = np.exp(1j * 2.5)
    assert g.real < 0
    matrix = g * np.kron(a, b)

    g2, f1, f2 = dec.kron_factor_4x4_to_2x2s(matrix)

    assert g2.real >= 0
    np.testing.assert_allclose(matrix, g2 * np.kron(f1, f2), atol=1e-8)


def test_kron_factor_identity():
    g, f1, f2 = dec.kron_factor_4x4_to_2x2s(np.eye(4))
    assert g == pytest.approx(1, abs=1e-8)
    np.testing.assert_allclose(f1, np.eye(2), atol=1e-8)
    np.testing.assert_allclose(f2, np.eye(2), atol=1e-8)


@pytest.mark.parametrize(
    "matrix", [cirq.unitary(cirq.CNOT), cirq.unitary(cirq.SWAP), cirq.unitary(cirq.ISWAP)]
)
def test_kron_factor_rejects_non_product_unitaries(matrix):
    with pytest.raises(ValueError, match="kronecker"):
        dec.kron_factor_4x4_to_2x2s(matrix)


def test_kron_factor_rejects_random_unitary():
    with pytest.raises(ValueError, match="kronecker"):
        dec.kron_factor_4x4_to_2x2s(random_unitary(4, 103))


# --------------------------------------------------------------------------- #
# so4_to_magic_su2s
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("seed", SEEDS)
def test_so4_to_magic_su2s_round_trip(seed):
    a = random_special_unitary(2, seed + 200)
    b = random_special_unitary(2, seed + 210)
    mat = np.real(dec.MAGIC_CONJ_T @ np.kron(a, b) @ dec.MAGIC)
    assert cirq.is_special_orthogonal(mat)

    su_a, su_b = dec.so4_to_magic_su2s(mat)

    for m in (su_a, su_b):
        np.testing.assert_allclose(m @ m.conj().T, np.eye(2), atol=1e-8)
        assert np.linalg.det(m) == pytest.approx(1, abs=1e-8)
    reconstructed = np.real(dec.MAGIC_CONJ_T @ np.kron(su_a, su_b) @ dec.MAGIC)
    np.testing.assert_allclose(reconstructed, mat, atol=1e-8)


def test_so4_to_magic_su2s_identity():
    a, b = dec.so4_to_magic_su2s(np.eye(4))
    reconstructed = np.real(dec.MAGIC_CONJ_T @ np.kron(a, b) @ dec.MAGIC)
    np.testing.assert_allclose(reconstructed, np.eye(4), atol=1e-8)


def test_so4_to_magic_su2s_rejects_wrong_shape():
    with pytest.raises(ValueError, match="special orthogonal"):
        dec.so4_to_magic_su2s(np.eye(3))


def test_so4_to_magic_su2s_rejects_non_special_orthogonal():
    # CNOT is real and orthogonal but has determinant -1.
    with pytest.raises(ValueError, match="special orthogonal"):
        dec.so4_to_magic_su2s(cirq.unitary(cirq.CNOT))


def test_so4_to_magic_su2s_skips_precondition_check():
    a, b = dec.so4_to_magic_su2s(np.eye(4), check_preconditions=False)
    np.testing.assert_allclose(np.kron(a, b), np.eye(4), atol=1e-8)


def test_so4_to_magic_su2s_respects_custom_tolerance():
    mat = np.eye(4)
    mat[0, 0] += 1e-4
    with pytest.raises(ValueError, match="special orthogonal"):
        dec.so4_to_magic_su2s(mat, atol=1e-8)
    # A loose tolerance lets a slightly-off matrix through the precondition.
    a, b = dec.so4_to_magic_su2s(mat, atol=1e-2)
    assert a.shape == (2, 2)
    assert b.shape == (2, 2)


# --------------------------------------------------------------------------- #
# AxisAngleDecomposition
# --------------------------------------------------------------------------- #


def test_axis_angle_decomposition_attributes():
    aa = dec.AxisAngleDecomposition(angle=1.0, axis=(0, 0, 1), global_phase=1j)
    assert aa.angle == 1.0
    assert aa.axis == (0.0, 0.0, 1.0)
    assert aa.global_phase == 1j


def test_axis_angle_decomposition_requires_normalized_axis():
    with pytest.raises(ValueError, match="normalized"):
        dec.AxisAngleDecomposition(angle=1.0, axis=(1, 1, 0), global_phase=1)
    with pytest.raises(ValueError, match="normalized"):
        dec.AxisAngleDecomposition(angle=1.0, axis=(0, 0, 0), global_phase=1)


def test_axis_angle_decomposition_unitary_matches_formula():
    aa = dec.AxisAngleDecomposition(angle=2.3, axis=(0, 0, 1), global_phase=np.exp(1j * 0.2))
    x, y, z = aa.axis
    c = math.cos(-aa.angle / 2)
    s = math.sin(-aa.angle / 2)
    expected = (c * I2 + 1j * s * (x * X + y * Y + z * Z)) * aa.global_phase
    np.testing.assert_allclose(aa._unitary_(), expected, atol=1e-12)


@pytest.mark.parametrize(
    "axis",
    [(1, 0, 0), (-1, 0, 0), (0, -1, 0), (0, 0, -1), (1 / np.sqrt(3),) * 3, (-1 / np.sqrt(3),) * 3],
)
@pytest.mark.parametrize(
    "angle", [0.0, 0.3, -0.3, np.pi, -np.pi, 2 * np.pi, -2 * np.pi, 3 * np.pi, 7.3, -7.3]
)
def test_axis_angle_canonicalize_invariants(angle, axis):
    aa = dec.AxisAngleDecomposition(angle=angle, axis=axis, global_phase=np.exp(1j * 0.7))
    canon = aa.canonicalize()

    x, y, z = canon.axis
    assert x + y + z >= -1e-9
    assert -np.pi - 1e-9 <= canon.angle <= np.pi + 1e-9
    assert abs(np.linalg.norm(canon.axis) - 1) < 1e-8
    np.testing.assert_allclose(canon._unitary_(), aa._unitary_(), atol=1e-6)


def test_axis_angle_canonicalize_is_idempotent():
    aa = dec.AxisAngleDecomposition(
        angle=7.3, axis=(-1 / np.sqrt(3),) * 3, global_phase=1j
    ).canonicalize()
    again = aa.canonicalize()
    assert again.angle == pytest.approx(aa.angle, abs=1e-8)
    np.testing.assert_allclose(again.axis, aa.axis, atol=1e-8)


def test_axis_angle_canonicalize_flips_negative_axis():
    aa = dec.AxisAngleDecomposition(angle=0.4, axis=(-1, 0, 0), global_phase=1)
    canon = aa.canonicalize()
    np.testing.assert_allclose(canon.axis, (1, 0, 0), atol=1e-12)
    assert canon.angle == pytest.approx(-0.4, abs=1e-12)


def test_axis_angle_canonicalize_preserves_global_phase_for_positive_axis():
    aa = dec.AxisAngleDecomposition(angle=0.4, axis=(0, 0, 1), global_phase=1j)
    canon = aa.canonicalize()
    assert canon.global_phase == pytest.approx(1j)


def test_axis_angle_canonicalize_atol_validation():
    aa = dec.AxisAngleDecomposition(angle=0.4, axis=(1, 0, 0), global_phase=1)
    with pytest.raises(AssertionError):
        aa.canonicalize(atol=-1.0)
    with pytest.raises(AssertionError):
        aa.canonicalize(atol=np.pi)


def test_axis_angle_value_equality():
    a = dec.AxisAngleDecomposition(angle=0.3, axis=(1, 0, 0), global_phase=1)
    b = dec.AxisAngleDecomposition(angle=0.3, axis=(1, 0, 0), global_phase=1)
    assert a == b
    assert hash(a) == hash(b)

    # Same rotation with both the axis and angle negated.
    c = dec.AxisAngleDecomposition(angle=-0.3, axis=(-1, 0, 0), global_phase=1)
    assert a == c

    different_axis = dec.AxisAngleDecomposition(angle=0.3, axis=(0, 1, 0), global_phase=1)
    assert a != different_axis
    different_angle = dec.AxisAngleDecomposition(angle=0.4, axis=(1, 0, 0), global_phase=1)
    assert a != different_angle
    different_phase = dec.AxisAngleDecomposition(angle=0.3, axis=(1, 0, 0), global_phase=-1)
    assert a != different_phase


def test_axis_angle_str():
    assert str(dec.AxisAngleDecomposition(angle=np.pi, axis=(1, 0, 0), global_phase=1)) == (
        "1*π around X"
    )
    assert str(dec.AxisAngleDecomposition(angle=np.pi / 2, axis=(1, 0, 0), global_phase=1)) == (
        "0.5*π around X"
    )
    assert "around X" in str(
        dec.AxisAngleDecomposition(angle=np.pi / 3, axis=(1, 0, 0), global_phase=1)
    )
    multi_axis = str(dec.AxisAngleDecomposition(angle=0.3, axis=(0, 1, 0), global_phase=1))
    assert "Y" in multi_axis


def test_axis_angle_repr_round_trip():
    aa = dec.AxisAngleDecomposition(angle=0.7, axis=(0, 1, 0), global_phase=np.exp(1j * 0.3))
    text = repr(aa)
    assert text.startswith("cirq.AxisAngleDecomposition(")
    assert eval(text, {"cirq": cirq}) == aa


# --------------------------------------------------------------------------- #
# axis_angle
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("seed", SEEDS)
def test_axis_angle_round_trip(seed):
    u = random_unitary(2, seed + 300)
    aa = dec.axis_angle(u)
    np.testing.assert_allclose(aa._unitary_(), u, atol=1e-7)
    assert abs(np.linalg.norm(aa.axis) - 1) < 1e-8
    assert -np.pi - 1e-8 <= aa.angle <= np.pi + 1e-8


def test_axis_angle_identity_singularity():
    aa = dec.axis_angle(np.eye(2))
    assert aa.angle == 0
    assert aa.axis == (1, 0, 0)
    assert aa.global_phase == pytest.approx(1)


def test_axis_angle_known_x_rotation():
    aa = dec.axis_angle(cirq.unitary(cirq.X**0.5))
    assert aa.angle == pytest.approx(np.pi / 2, abs=1e-8)
    np.testing.assert_allclose(aa.axis, (1, 0, 0), atol=1e-8)
    assert abs(aa.global_phase) == pytest.approx(1, abs=1e-8)


def test_axis_angle_pure_phase():
    aa = dec.axis_angle(cirq.unitary(cirq.Z**0.5))
    assert aa.angle == pytest.approx(np.pi / 2, abs=1e-8)
    np.testing.assert_allclose(aa.axis, (0, 0, 1), atol=1e-8)


def test_axis_angle_shape_assertion():
    with pytest.raises(AssertionError):
        dec.axis_angle(np.eye(3))


def test_axis_angle_non_unitary_assertion():
    with pytest.raises(AssertionError):
        dec.axis_angle(np.array([[1, 1], [0, 1]], dtype=complex))


# --------------------------------------------------------------------------- #
# KakDecomposition
# --------------------------------------------------------------------------- #


def test_kak_decomposition_defaults():
    k = dec.KakDecomposition(interaction_coefficients=(0.1, 0.2, 0.3))
    assert k.interaction_coefficients == (0.1, 0.2, 0.3)
    assert k.global_phase == complex(1)
    for m in (*k.single_qubit_operations_before, *k.single_qubit_operations_after):
        np.testing.assert_allclose(m, np.eye(2, dtype=np.complex64))
    assert k._has_unitary_() is True
    assert k._unitary_().shape == (4, 4)
    np.testing.assert_allclose(k._unitary_() @ k._unitary_().conj().T, np.eye(4), atol=1e-6)


def test_kak_decomposition_identity_unitary():
    k = dec.KakDecomposition(interaction_coefficients=(0, 0, 0))
    np.testing.assert_allclose(k._unitary_(), np.eye(4), atol=1e-8)


def test_kak_decomposition_unitary_formula():
    b0 = random_unitary(2, 400)
    b1 = random_unitary(2, 401)
    a0 = random_unitary(2, 402)
    a1 = random_unitary(2, 403)
    g = np.exp(1j * 0.4)
    k = dec.KakDecomposition(
        global_phase=g,
        single_qubit_operations_before=(b0, b1),
        interaction_coefficients=(0.1, 0.2, 0.3),
        single_qubit_operations_after=(a0, a1),
    )
    expected = g * np.kron(a0, a1) @ interaction_unitary(0.1, 0.2, 0.3) @ np.kron(b0, b1)
    np.testing.assert_allclose(k._unitary_(), expected, atol=1e-6)


def test_kak_decomposition_value_equality():
    k1 = dec.KakDecomposition(interaction_coefficients=(0.1, 0.2, 0.3))
    k2 = dec.KakDecomposition(interaction_coefficients=(0.1, 0.2, 0.3))
    assert k1 == k2
    assert hash(k1) == hash(k2)

    assert k1 != dec.KakDecomposition(interaction_coefficients=(0.1, 0.2, 0.31))
    assert k1 != dec.KakDecomposition(global_phase=-1, interaction_coefficients=(0.1, 0.2, 0.3))

    k3 = dec.KakDecomposition(
        interaction_coefficients=(0.1, 0.2, 0.3),
        single_qubit_operations_before=(np.array([[0, 1], [1, 0]]), np.eye(2)),
    )
    assert k1 != k3


def test_kak_decomposition_str():
    k = dec.KakDecomposition(interaction_coefficients=(np.pi / 16, 0, 0))
    text = str(k)
    assert text.startswith("KAK {")
    assert "xyz*(4/π)" in text
    assert "before:" in text
    assert "after:" in text


def test_kak_decomposition_repr_round_trip():
    k = dec.KakDecomposition(
        global_phase=np.exp(1j * 0.3),
        single_qubit_operations_before=(cirq.unitary(cirq.H), np.eye(2)),
        interaction_coefficients=(0.1, 0.2, 0.3),
        single_qubit_operations_after=(cirq.unitary(cirq.X), np.eye(2)),
    )
    text = repr(k)
    assert text.startswith("cirq.KakDecomposition(")
    restored = eval(text, {"cirq": cirq, "np": np})
    assert restored == k


def test_kak_decomposition_decompose_matches_unitary():
    u = cirq.unitary(cirq.CZ)
    k = dec.kak_decomposition(u)
    qubits = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(k._decompose_(qubits))
    np.testing.assert_allclose(cirq.unitary(circuit), u, atol=1e-6)
    assert circuit.all_qubits() == frozenset(qubits)


# --------------------------------------------------------------------------- #
# kak_canonicalize_vector
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "xyz",
    [
        (0.0, 0.0, 0.0),
        (np.pi / 4, 0, 0),
        (0.3, 0.5, 0.1),
        (1.2, -0.7, 0.3),
        (-0.4, 0.2, -0.6),
        (-np.pi / 2, np.pi / 2, -np.pi / 2),
        (0.9, 0.9, 0.9),
        (np.pi / 4, np.pi / 4, -np.pi / 4),
    ],
)
def test_kak_canonicalize_vector_constraints_and_unitary(xyz):
    x, y, z = xyz
    k = dec.kak_canonicalize_vector(x, y, z)
    assert canonical_constraints_satisfied(k)
    np.testing.assert_allclose(k._unitary_(), interaction_unitary(x, y, z), atol=1e-6)


@pytest.mark.parametrize("seed", range(10))
def test_kak_canonicalize_vector_random_inputs(seed):
    rng = np.random.default_rng(seed)
    x, y, z = rng.uniform(-3, 3, size=3)
    k = dec.kak_canonicalize_vector(x, y, z)
    assert canonical_constraints_satisfied(k)
    np.testing.assert_allclose(k._unitary_(), interaction_unitary(x, y, z), atol=1e-6)


def test_kak_canonicalize_vector_sorts_by_magnitude():
    k = dec.kak_canonicalize_vector(0.3, 0.5, 0.1)
    x, y, z = k.interaction_coefficients
    assert x == pytest.approx(0.5, abs=1e-9)
    assert y == pytest.approx(0.3, abs=1e-9)
    assert z == pytest.approx(0.1, abs=1e-9)


def test_kak_canonicalize_vector_returns_kak_decomposition():
    k = dec.kak_canonicalize_vector(0.1, 0.2, 0.3)
    assert isinstance(k, dec.KakDecomposition)


# --------------------------------------------------------------------------- #
# kak_decomposition
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "gate", [cirq.CZ, cirq.CNOT, cirq.ISWAP, cirq.SWAP, cirq.XX, cirq.YY, cirq.ZZ]
)
def test_kak_decomposition_known_gates(gate):
    u = cirq.unitary(gate)
    k = dec.kak_decomposition(u)
    assert isinstance(k, dec.KakDecomposition)
    np.testing.assert_allclose(k._unitary_(), u, atol=1e-6)
    assert canonical_constraints_satisfied(k, tol=1e-8)


@pytest.mark.parametrize("seed", SEEDS)
def test_kak_decomposition_random_unitaries(seed):
    u = random_unitary(4, seed + 500)
    k = dec.kak_decomposition(u)
    np.testing.assert_allclose(k._unitary_(), u, atol=1e-6)
    assert canonical_constraints_satisfied(k, tol=1e-8)


def test_kak_decomposition_identity():
    k = dec.kak_decomposition(np.eye(4))
    np.testing.assert_allclose(k.interaction_coefficients, (0, 0, 0), atol=1e-8)
    np.testing.assert_allclose(k._unitary_(), np.eye(4), atol=1e-6)


def test_kak_decomposition_passthrough():
    k = dec.KakDecomposition(interaction_coefficients=(0.1, 0.2, 0.3))
    assert dec.kak_decomposition(k) is k


def test_kak_decomposition_accepts_supports_unitary():
    u = random_unitary(4, 555)
    k = dec.kak_decomposition(cirq.MatrixGate(u))
    np.testing.assert_allclose(k._unitary_(), u, atol=1e-6)


def test_kak_decomposition_global_phase_only_affects_global_phase():
    u = cirq.unitary(cirq.CZ)
    phase = np.exp(1j * 0.9)
    k1 = dec.kak_decomposition(u)
    k2 = dec.kak_decomposition(phase * u)
    np.testing.assert_allclose(
        k2.interaction_coefficients, k1.interaction_coefficients, atol=1e-8
    )
    np.testing.assert_allclose(k2._unitary_(), phase * u, atol=1e-6)


def test_kak_decomposition_rejects_wrong_shape():
    with pytest.raises(ValueError, match="4x4 unitary"):
        dec.kak_decomposition(np.eye(3))


def test_kak_decomposition_rejects_non_unitary():
    matrix = np.eye(4, dtype=complex)
    matrix[0, 0] = 2.0
    with pytest.raises(ValueError, match="4x4 unitary"):
        dec.kak_decomposition(matrix)


def test_kak_decomposition_skips_precondition_check():
    u = random_unitary(4, 560)
    k = dec.kak_decomposition(u, check_preconditions=False)
    np.testing.assert_allclose(k._unitary_(), u, atol=1e-6)


# --------------------------------------------------------------------------- #
# kak_vector
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "gate,expected",
    [
        (cirq.CZ, [np.pi / 4, 0, 0]),
        (cirq.CNOT, [np.pi / 4, 0, 0]),
        (cirq.ISWAP, [np.pi / 4, np.pi / 4, 0]),
        (cirq.SWAP, [np.pi / 4, np.pi / 4, np.pi / 4]),
    ],
)
def test_kak_vector_known_gates(gate, expected):
    vector = dec.kak_vector(cirq.unitary(gate))
    assert vector.shape == (3,)
    np.testing.assert_allclose(vector, expected, atol=1e-8)


def test_kak_vector_identity_is_zero():
    np.testing.assert_allclose(dec.kak_vector(np.eye(4)), np.zeros(3), atol=1e-12)


def test_kak_vector_local_unitaries_are_zero():
    u = np.kron(cirq.unitary(cirq.H), cirq.unitary(cirq.T))
    np.testing.assert_allclose(dec.kak_vector(u), np.zeros(3), atol=1e-8)


def test_kak_vector_empty_input():
    out = dec.kak_vector([])
    assert out.shape == (0, 3)
    assert out.dtype == np.float64


def test_kak_vector_batch_shape_and_values():
    unitaries = np.array([np.eye(4), cirq.unitary(cirq.CZ), cirq.unitary(cirq.ISWAP)])
    out = dec.kak_vector(unitaries)
    assert out.shape == (3, 3)
    np.testing.assert_allclose(out[0], np.zeros(3), atol=1e-8)
    np.testing.assert_allclose(out[1], [np.pi / 4, 0, 0], atol=1e-8)
    np.testing.assert_allclose(out[2], [np.pi / 4, np.pi / 4, 0], atol=1e-8)


def test_kak_vector_higher_dimensional_broadcast():
    stack = np.tile(np.eye(4), (2, 3, 1, 1))
    out = dec.kak_vector(stack)
    assert out.shape == (2, 3, 3)
    np.testing.assert_allclose(out, np.zeros((2, 3, 3)), atol=1e-12)


def test_kak_vector_rejects_bad_shape():
    with pytest.raises(ValueError, match="shape"):
        dec.kak_vector(np.eye(3))
    with pytest.raises(ValueError, match="shape"):
        dec.kak_vector(np.ones((4, 3)))
    # A 0-d input is not a valid matrix stack either.
    with pytest.raises((TypeError, ValueError)):
        dec.kak_vector(np.array(1.0))


def test_kak_vector_rejects_negative_atol():
    with pytest.raises(ValueError, match="atol"):
        dec.kak_vector(np.eye(4), atol=-1e-8)


def test_kak_vector_rejects_non_unitary():
    matrix = np.eye(4, dtype=complex)
    matrix[0, 0] = 2.0
    with pytest.raises(ValueError, match="unitary"):
        dec.kak_vector(matrix)


def test_kak_vector_skips_precondition_check():
    matrix = np.eye(4, dtype=complex)
    matrix[0, 0] = 2.0
    out = dec.kak_vector(matrix, check_preconditions=False)
    assert out.shape == (3,)


def test_kak_vector_output_is_canonical():
    for seed in SEEDS:
        vector = dec.kak_vector(random_unitary(4, seed + 600))
        x, y, z = vector
        assert 0 <= abs(z) <= y + 1e-9 <= x + 1e-9 <= np.pi / 4 + 1e-9


def test_kak_vector_allows_loose_precondition_tolerance():
    almost = np.eye(4) * (1 + 1e-6)
    with pytest.raises(ValueError):
        dec.kak_vector(almost, atol=1e-8)
    out = dec.kak_vector(almost, atol=1e-4)
    np.testing.assert_allclose(out, np.zeros(3), atol=1e-6)


# --------------------------------------------------------------------------- #
# _canonicalize_kak_vector
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "vector",
    [
        [0.0, 0.0, 0.0],
        [0.1, 0.2, 0.3],
        [-0.3, 0.2, 0.1],
        [np.pi / 4, 0.0, -0.1],
        [1.2, -0.7, 0.3],
        [-1.2, 0.7, -0.3],
        [np.pi / 4, np.pi / 4, -np.pi / 4],
    ],
)
def test_canonicalize_kak_vector_constraints(vector):
    out = dec._canonicalize_kak_vector(np.array(vector, dtype=float), 1e-8)
    assert out.shape == (3,)
    x, y, z = out
    assert 0 <= abs(z) + 1e-9
    assert abs(z) <= y + 1e-9
    assert y <= x + 1e-9
    assert x <= np.pi / 4 + 1e-9
    assert (abs(x - np.pi / 4) > 1e-8) or z >= -1e-9


def test_canonicalize_kak_vector_is_vectorized():
    vectors = np.array([[0.1, 0.2, 0.3], [-0.3, 0.2, 0.1], [np.pi / 4, 0.0, -0.1]])
    out = dec._canonicalize_kak_vector(vectors, 1e-8)
    assert out.shape == (3, 3)
    for row in out:
        assert 0 <= abs(row[2]) + 1e-9
        assert abs(row[2]) <= row[1] + 1e-9 <= row[0] + 1e-9 <= np.pi / 4 + 1e-9


def test_canonicalize_kak_vector_matches_kak_vector_for_canonical_input():
    for seed in SEEDS:
        vector = dec.kak_vector(random_unitary(4, seed + 700))
        np.testing.assert_allclose(dec._canonicalize_kak_vector(vector, 1e-8), vector, atol=1e-8)


# --------------------------------------------------------------------------- #
# num_cnots_required
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "unitary,expected",
    [
        (np.eye(4), 0),
        (np.kron(cirq.unitary(cirq.X), cirq.unitary(cirq.Y)), 0),
        (cirq.unitary(cirq.CZ), 1),
        (cirq.unitary(cirq.CNOT), 1),
        (cirq.unitary(cirq.ISWAP), 2),
        (cirq.unitary(cirq.SWAP), 3),
    ],
)
def test_num_cnots_required_known_unitaries(unitary, expected):
    result = dec.num_cnots_required(unitary)
    assert result == expected
    assert isinstance(result, (int, np.integer))


@pytest.mark.parametrize("seed", SEEDS)
def test_num_cnots_required_random_is_three(seed):
    assert dec.num_cnots_required(random_unitary(4, seed + 800)) == 3


def test_num_cnots_required_shape_error():
    with pytest.raises(ValueError, match="4,4"):
        dec.num_cnots_required(np.eye(3))


def test_num_cnots_required_atol():
    unitary = cirq.unitary(cirq.CZ)
    assert dec.num_cnots_required(unitary, atol=1e-8) == 1


# --------------------------------------------------------------------------- #
# _gamma
# --------------------------------------------------------------------------- #


def test_gamma_definition():
    u = random_unitary(4, 900)
    expected = u @ dec.YY @ u.T @ dec.YY
    np.testing.assert_allclose(dec._gamma(u), expected, atol=1e-12)


def test_gamma_of_identity():
    np.testing.assert_allclose(dec._gamma(np.eye(4)), np.eye(4), atol=1e-12)


def test_gamma_of_special_unitary():
    u = random_special_unitary(4, 901)
    g = dec._gamma(u)
    assert g.shape == (4, 4)
    np.testing.assert_allclose(g, u @ dec.YY @ u.T @ dec.YY, atol=1e-12)


# --------------------------------------------------------------------------- #
# extract_right_diag
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_extract_right_diag_structure_and_reduces_cnots(seed):
    u = random_unitary(4, seed + 1000)
    assert dec.num_cnots_required(u) == 3

    d = dec.extract_right_diag(u)

    assert d.shape == (4, 4)
    np.testing.assert_allclose(d, np.diag(np.diag(d)), atol=1e-12)
    diagonal = np.diag(d)
    assert diagonal[0] == pytest.approx(1, abs=1e-8)
    assert diagonal[3] == pytest.approx(1, abs=1e-8)
    assert diagonal[1] == pytest.approx(diagonal[2], abs=1e-8)
    assert abs(diagonal[1]) == pytest.approx(1, abs=1e-8)

    reduced = u @ d
    assert dec.num_cnots_required(reduced) <= 2
    np.testing.assert_allclose(reduced @ reduced.conj().T, np.eye(4), atol=1e-8)


def test_extract_right_diag_identity():
    d = dec.extract_right_diag(np.eye(4))
    np.testing.assert_allclose(d, np.eye(4), atol=1e-8)


# --------------------------------------------------------------------------- #
# scatter_plot_normalized_kak_interaction_coefficients
# --------------------------------------------------------------------------- #


def test_scatter_requires_no_explicit_axis():
    ax = dec.scatter_plot_normalized_kak_interaction_coefficients([cirq.unitary(cirq.CZ)])
    assert ax.name == "3d"
    assert len(ax.collections) == 1


def test_scatter_with_explicit_axis_returns_same_axis():
    fig = plt.figure()
    ax = fig.add_subplot(1, 1, 1, projection="3d")
    out = dec.scatter_plot_normalized_kak_interaction_coefficients(
        [cirq.unitary(cirq.CZ), cirq.unitary(cirq.ISWAP)],
        include_frame=False,
        ax=ax,
        c="blue",
        s=5,
    )
    assert out is ax
    assert len(ax.collections) == 1


def test_scatter_includes_frame():
    fig = plt.figure()
    ax = fig.add_subplot(1, 1, 1, projection="3d")
    dec.scatter_plot_normalized_kak_interaction_coefficients([cirq.unitary(cirq.CZ)], ax=ax)
    # One collection for the scatter points and one line for the frame.
    assert len(ax.collections) == 1
    assert len(ax.lines) == 1


def test_scatter_accepts_single_ndarray():
    fig = plt.figure()
    ax = fig.add_subplot(1, 1, 1, projection="3d")
    out = dec.scatter_plot_normalized_kak_interaction_coefficients(cirq.unitary(cirq.CZ), ax=ax)
    assert out is ax
    offsets = ax.collections[0]._offsets3d
    np.testing.assert_allclose([float(np.asarray(offsets[0])[0])], [1.0], atol=1e-6)


def test_scatter_accepts_gates_and_kak_decompositions():
    fig = plt.figure()
    ax = fig.add_subplot(1, 1, 1, projection="3d")
    kak = dec.kak_decomposition(cirq.unitary(cirq.SWAP))
    out = dec.scatter_plot_normalized_kak_interaction_coefficients([cirq.CZ, kak], ax=ax)
    assert out is ax
    assert len(ax.collections) == 1


def test_scatter_empty_input():
    fig = plt.figure()
    ax = fig.add_subplot(1, 1, 1, projection="3d")
    out = dec.scatter_plot_normalized_kak_interaction_coefficients(
        [], include_frame=False, ax=ax
    )
    assert out is ax


def test_scatter_sets_limits():
    fig = plt.figure()
    ax = fig.add_subplot(1, 1, 1, projection="3d")
    dec.scatter_plot_normalized_kak_interaction_coefficients([cirq.unitary(cirq.SWAP)], ax=ax)
    assert ax.get_xlim() == pytest.approx((0.0, 1.0))
    assert ax.get_ylim() == pytest.approx((-1.0, 1.0))
    assert ax.get_zlim() == pytest.approx((0.0, 1.0))


def test_scatter_point_coordinates_match_kak_vector():
    fig = plt.figure()
    ax = fig.add_subplot(1, 1, 1, projection="3d")
    dec.scatter_plot_normalized_kak_interaction_coefficients(
        [cirq.unitary(cirq.SWAP)], include_frame=False, ax=ax
    )
    xs, zs, ys = ax.collections[0]._offsets3d
    # The plotting convention swaps the y and z axes.
    np.testing.assert_allclose(
        [float(np.asarray(xs)[0]), float(np.asarray(zs)[0]), float(np.asarray(ys)[0])],
        [1.0, 1.0, 1.0],
        atol=1e-6,
    )


# --------------------------------------------------------------------------- #
# Additional edge cases and stronger invariants
# --------------------------------------------------------------------------- #


def test_axis_angle_str_mixed_sign_axis():
    aa = dec.AxisAngleDecomposition(
        angle=np.pi / 2, axis=(1 / np.sqrt(2), -1 / np.sqrt(2), 0), global_phase=1
    )
    assert str(aa) == "0.5*π around 0.707*X-0.707*Y"


def test_axis_angle_str_negative_unit_component():
    aa = dec.AxisAngleDecomposition(angle=np.pi / 2, axis=(-1, 0, 0), global_phase=1)
    assert str(aa) == "0.5*π around -1*X"


def test_kak_decomposition_rejects_2x2():
    with pytest.raises(ValueError, match="4x4 unitary"):
        dec.kak_decomposition(np.eye(2))


@pytest.mark.parametrize("seed", SEEDS)
def test_kak_decompose_circuit_matches_unitary(seed):
    u = random_unitary(4, seed + 1100)
    k = dec.kak_decomposition(u)
    qubits = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(k._decompose_(qubits))
    np.testing.assert_allclose(cirq.unitary(circuit), u, atol=1e-6)


def test_kron_factor_global_phase_equals_input_phase():
    a = random_special_unitary(2, 1200)
    b = random_special_unitary(2, 1201)
    g = np.exp(1j * 0.6)
    g2, _, _ = dec.kron_factor_4x4_to_2x2s(g * np.kron(a, b))
    assert g2 == pytest.approx(g)


def test_so4_reconstruction_is_real():
    a = random_special_unitary(2, 1300)
    b = random_special_unitary(2, 1301)
    mat = np.real(dec.MAGIC_CONJ_T @ np.kron(a, b) @ dec.MAGIC)
    su_a, su_b = dec.so4_to_magic_su2s(mat)
    reconstruction = dec.MAGIC_CONJ_T @ np.kron(su_a, su_b) @ dec.MAGIC
    np.testing.assert_allclose(reconstruction.imag, np.zeros((4, 4)), atol=1e-8)
    np.testing.assert_allclose(reconstruction.real, mat, atol=1e-8)


def test_kak_vector_global_phase_invariant():
    u = random_unitary(4, 1400)
    np.testing.assert_allclose(
        dec.kak_vector(np.exp(1j * 1.1) * u), dec.kak_vector(u), atol=1e-8
    )


def test_kak_vector_forces_nonnegative_z_at_max_x():
    u = interaction_unitary(np.pi / 4, 0.2, -0.3)
    x, y, z = dec.kak_vector(u)
    assert x == pytest.approx(np.pi / 4, abs=1e-8)
    assert z >= -1e-9


def test_kak_vector_empty_multidimensional():
    out = dec.kak_vector(np.zeros((0, 4, 4), dtype=complex))
    assert out.shape == (0, 3)


def test_canonicalize_kak_vector_mod_pi_over_2():
    v = np.array([0.13, -0.22, 0.07])
    np.testing.assert_allclose(
        dec._canonicalize_kak_vector(v, 1e-8),
        dec._canonicalize_kak_vector(v + np.pi / 2, 1e-8),
        atol=1e-8,
    )


def test_map_eigenvalues_on_degenerate_spectrum():
    h = np.diag([1.0, 1.0, 3.0])
    out = dec.map_eigenvalues(h, np.exp)
    np.testing.assert_allclose(out, np.diag([np.e, np.e, np.exp(3)]), atol=1e-6)


def test_extract_right_diag_returns_unitary_diagonal():
    u = random_unitary(4, 1500)
    d = dec.extract_right_diag(u)
    diagonal = np.diag(d)
    np.testing.assert_allclose(np.abs(diagonal), np.ones(4), atol=1e-8)


def test_num_cnots_required_tolerance_affects_judgement():
    unitary = cirq.unitary(cirq.CZ)
    assert dec.num_cnots_required(unitary, atol=1e-8) == 1
    # An excessively loose tolerance collapses everything to "zero CNOTs".
    assert dec.num_cnots_required(unitary, atol=100.0) == 0

