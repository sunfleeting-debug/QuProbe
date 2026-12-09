import math

import numpy as np
import pytest

import cirq
from cirq.linalg import decompositions as dec


def _zpow(a):
    return cirq.unitary(cirq.rz(a))


def _ypow(a):
    return cirq.unitary(cirq.ry(a))


def _expm(m):
    from scipy.linalg import expm
    return expm(m)


def _xxyyzz_unitary(x, y, z):
    mats = [cirq.unitary(cirq.X), cirq.unitary(cirq.Y), cirq.unitary(cirq.Z)]
    out = np.zeros((4, 4), dtype=complex)
    for c, m in zip([x, y, z], mats):
        out = out + c * np.kron(m, m)
    return _expm(1j * out)


def test_magic_constants():
    assert dec.MAGIC.shape == (4, 4)
    assert dec.MAGIC_CONJ_T.shape == (4, 4)
    assert np.allclose(dec.MAGIC_CONJ_T, np.conj(dec.MAGIC.T))
    assert np.allclose(dec.MAGIC @ dec.MAGIC_CONJ_T, np.eye(4))
    assert np.allclose(dec.KAK_MAGIC, dec.MAGIC)
    assert np.allclose(dec.KAK_MAGIC_DAG, np.conj(dec.KAK_MAGIC.T))
    assert dec.KAK_GAMMA.shape == (4, 4)
    assert dec.YY.shape == (4, 4)
    assert np.allclose(dec.YY, np.kron(cirq.unitary(cirq.Y), cirq.unitary(cirq.Y)))


def test_phase_matrix():
    assert np.allclose(dec._phase_matrix(np.pi / 2), np.diag([1, 1j]))
    assert np.allclose(dec._phase_matrix(0), np.eye(2))


def test_rotation_matrix():
    assert np.allclose(dec._rotation_matrix(0), np.eye(2))
    assert np.allclose(dec._rotation_matrix(np.pi / 2), [[0, -1], [1, 0]], atol=1e-8)
    assert np.isclose(np.linalg.det(dec._rotation_matrix(0.7)), 1)


@pytest.mark.parametrize('u', [
    np.eye(2),
    cirq.unitary(cirq.X),
    cirq.unitary(cirq.Y),
    cirq.unitary(cirq.Z),
    cirq.unitary(cirq.H),
    cirq.unitary(cirq.S),
    cirq.unitary(cirq.T),
    cirq.unitary(cirq.rx(0.3)),
    cirq.unitary(cirq.ry(1.2)),
    cirq.unitary(cirq.rz(-2.1)),
    cirq.unitary(cirq.PhasedXPowGate(phase_exponent=0.2, exponent=0.3)),
])
def test_deconstruct_single_qubit_matrix_into_angles(u):
    angles = dec.deconstruct_single_qubit_matrix_into_angles(u)
    assert len(angles) == 3
    assert all(math.isfinite(a) for a in angles)
    recon = _zpow(angles[2]) @ _ypow(angles[1]) @ _zpow(angles[0])
    assert cirq.allclose_up_to_global_phase(u, recon, atol=1e-8)


@pytest.mark.parametrize('m', [
    cirq.unitary(cirq.X),
    cirq.unitary(cirq.H),
    cirq.unitary(cirq.CZ),
    np.diag([1, 1j, -1, -1j]).astype(complex),
])
def test_unitary_eig(m):
    vals, vecs = dec.unitary_eig(m)
    assert vals.shape == (m.shape[0],)
    assert vecs.shape == m.shape
    assert np.allclose(vecs @ vecs.conj().T, np.eye(m.shape[0]), atol=1e-8)
    assert np.allclose(vecs @ np.diag(vals) @ vecs.conj().T, m, atol=1e-8)


def test_unitary_eig_not_normal_raises():
    m = np.array([[0, 1], [0, 0]], dtype=complex)
    with pytest.raises(ValueError, match='normal'):
        dec.unitary_eig(m)


def test_unitary_eig_no_check():
    m = np.array([[0, 1], [0, 0]], dtype=complex)
    vals, _ = dec.unitary_eig(m, check_preconditions=False)
    assert vals.shape == (2,)


def test_map_eigenvalues_identity():
    assert np.allclose(dec.map_eigenvalues(np.eye(2), lambda v: v), np.eye(2))


def test_map_eigenvalues_square():
    assert np.allclose(dec.map_eigenvalues(cirq.unitary(cirq.X), lambda v: v * v),
                       np.eye(2), atol=1e-8)


def test_map_eigenvalues_exp():
    theta = 0.7
    out = dec.map_eigenvalues(cirq.unitary(cirq.Z), lambda v: np.exp(1j * theta * v))
    assert np.allclose(out, cirq.unitary(cirq.rz(2 * theta)), atol=1e-8)


def test_kron_factor_roundtrip():
    k = np.kron(cirq.unitary(cirq.H), cirq.unitary(cirq.T))
    g, f1, f2 = dec.kron_factor_4x4_to_2x2s(k)
    assert np.allclose(np.linalg.det(f1), 1, atol=1e-8)
    assert np.allclose(np.linalg.det(f2), 1, atol=1e-8)
    assert np.allclose(g * np.kron(f1, f2), k, atol=1e-8)


def test_kron_factor_with_scalar():
    k = (1j * 0.5) * np.kron(cirq.unitary(cirq.X), cirq.unitary(cirq.Z))
    g, f1, f2 = dec.kron_factor_4x4_to_2x2s(k)
    assert np.allclose(g * np.kron(f1, f2), k, atol=1e-8)


def test_kron_factor_invalid_raises():
    with pytest.raises(ValueError, match='kronecker'):
        dec.kron_factor_4x4_to_2x2s(cirq.unitary(cirq.CNOT))


def test_so4_to_magic_su2s():
    so4 = dec.MAGIC_CONJ_T @ np.kron(cirq.unitary(cirq.T), cirq.unitary(cirq.H)) @ dec.MAGIC
    out_a, out_b = dec.so4_to_magic_su2s(so4)
    recon = dec.MAGIC_CONJ_T @ np.kron(out_a, out_b) @ dec.MAGIC
    assert np.allclose(recon, so4, atol=1e-8)


def test_so4_to_magic_su2s_bad_shape_raises():
    with pytest.raises(ValueError, match='special orthogonal'):
        dec.so4_to_magic_su2s(np.eye(2))


def test_so4_to_magic_su2s_not_so_raises():
    with pytest.raises(ValueError, match='special orthogonal'):
        dec.so4_to_magic_su2s(np.eye(4) * 2)


def test_so4_to_magic_su2s_no_check():
    dec.so4_to_magic_su2s(np.eye(4), check_preconditions=False)


def test_axis_angle_decomposition_init():
    d = dec.AxisAngleDecomposition(angle=0.5, axis=(0, 0, 1), global_phase=1)
    assert d.angle == 0.5
    assert d.axis == (0, 0, 1)
    assert d.global_phase == 1


def test_axis_angle_decomposition_init_types():
    d = dec.AxisAngleDecomposition(angle=1, axis=(1, 0, 0), global_phase=1j)
    assert isinstance(d.angle, float)
    assert isinstance(d.axis, tuple)
    assert isinstance(d.global_phase, complex)


def test_axis_angle_decomposition_bad_axis_raises():
    with pytest.raises(ValueError, match='normalized'):
        dec.AxisAngleDecomposition(angle=1, axis=(1, 1, 0), global_phase=1)


def test_axis_angle_decomposition_unitary():
    d = dec.AxisAngleDecomposition(angle=0.5, axis=(0, 0, 1), global_phase=1)
    assert np.allclose(cirq.unitary(d), cirq.unitary(cirq.rz(0.5)), atol=1e-8)


def test_axis_angle_decomposition_unitary_direct():
    d = dec.AxisAngleDecomposition(angle=0.5, axis=(0, 0, 1), global_phase=1)
    assert np.allclose(d._unitary_(), cirq.unitary(cirq.rz(0.5)), atol=1e-8)


def test_axis_angle_decomposition_eq():
    a = dec.AxisAngleDecomposition(angle=0.5, axis=(0, 0, 1), global_phase=1)
    b = dec.AxisAngleDecomposition(angle=0.5, axis=(0, 0, 1), global_phase=1)
    assert a == b
    assert a != dec.AxisAngleDecomposition(angle=0.6, axis=(0, 0, 1), global_phase=1)


def test_axis_angle_decomposition_canonicalize_axis():
    d = dec.AxisAngleDecomposition(angle=0.5, axis=(-1, 0, 0), global_phase=1)
    c = d.canonicalize()
    assert c.axis[0] >= 0
    assert np.allclose(c._unitary_(), d._unitary_(), atol=1e-8)


def test_axis_angle_decomposition_canonicalize_angle():
    d = dec.AxisAngleDecomposition(angle=4 * np.pi, axis=(1, 0, 0), global_phase=1)
    c = d.canonicalize()
    assert -np.pi < c.angle <= np.pi + 1e-8
    assert np.allclose(c._unitary_(), d._unitary_(), atol=1e-8)


def test_axis_angle_decomposition_canonicalize_wrap():
    d = dec.AxisAngleDecomposition(angle=3 * np.pi, axis=(1, 0, 0), global_phase=1)
    c = d.canonicalize()
    assert -np.pi <= c.angle <= np.pi + 1e-8
    assert np.allclose(c._unitary_(), d._unitary_(), atol=1e-8)


def test_axis_angle_decomposition_str():
    d = dec.AxisAngleDecomposition(angle=np.pi, axis=(0, 0, 1), global_phase=1)
    assert 'Z' in str(d)
    d2 = dec.AxisAngleDecomposition(angle=0.5, axis=(1 / np.sqrt(3),) * 3, global_phase=1)
    assert 'X' in str(d2)


def test_axis_angle_decomposition_repr():
    d = dec.AxisAngleDecomposition(angle=0.5, axis=(0, 0, 1), global_phase=1)
    r = repr(d)
    assert 'AxisAngleDecomposition' in r
    assert eval(r, {'cirq': cirq, 'np': np}) == d


@pytest.mark.parametrize('u', [
    cirq.unitary(cirq.X),
    cirq.unitary(cirq.Y),
    cirq.unitary(cirq.Z),
    cirq.unitary(cirq.H),
    cirq.unitary(cirq.rx(0.4)),
    cirq.unitary(cirq.ry(1.1)),
    cirq.unitary(cirq.rz(2.3)),
])
def test_axis_angle(u):
    d = dec.axis_angle(u)
    assert np.allclose(cirq.unitary(d), u, atol=1e-8)


def test_axis_angle_identity():
    d = dec.axis_angle(np.eye(2))
    assert d.angle == 0
    assert d.axis == (1, 0, 0)


def test_axis_angle_not_unitary_raises():
    with pytest.raises(AssertionError):
        dec.axis_angle(np.array([[1, 1], [0, 1]], dtype=complex))


def test_axis_angle_bad_shape_raises():
    with pytest.raises(AssertionError):
        dec.axis_angle(np.eye(4))


def test_kak_decomposition_init_defaults():
    k = dec.KakDecomposition(interaction_coefficients=(0.1, 0.2, 0.3))
    assert k.global_phase == complex(1)
    assert len(k.single_qubit_operations_before) == 2
    assert len(k.single_qubit_operations_after) == 2
    assert np.allclose(k.single_qubit_operations_before[0], np.eye(2))


def test_kak_decomposition_has_unitary():
    k = dec.KakDecomposition(interaction_coefficients=(0.1, 0.2, 0.3))
    assert cirq.has_unitary(k)
    assert cirq.unitary(k).shape == (4, 4)


def test_kak_decomposition_identity():
    k = dec.KakDecomposition(interaction_coefficients=(0, 0, 0))
    assert np.allclose(cirq.unitary(k), np.eye(4), atol=1e-8)


def test_kak_decomposition_eq():
    a = dec.KakDecomposition(interaction_coefficients=(0.1, 0.2, 0.3))
    b = dec.KakDecomposition(interaction_coefficients=(0.1, 0.2, 0.3))
    assert a == b
    assert a != dec.KakDecomposition(interaction_coefficients=(0.1, 0.2, 0.4))


def test_kak_decomposition_str():
    s = str(dec.KakDecomposition(interaction_coefficients=(0.1, 0.2, 0.3)))
    assert 'KAK' in s and 'xyz' in s


def test_kak_decomposition_repr():
    r = repr(dec.KakDecomposition(interaction_coefficients=(0.1, 0.2, 0.3)))
    assert 'KakDecomposition' in r


def test_kak_decomposition_decompose():
    a = dec.KakDecomposition(interaction_coefficients=(0.1, 0.2, 0.3))
    q0, q1 = cirq.LineQubit.range(2)
    ops = a._decompose_((q0, q1))
    assert len(ops) > 0
    assert np.allclose(cirq.unitary(cirq.Circuit(ops)), cirq.unitary(a), atol=1e-8)


@pytest.mark.parametrize('vec', [
    (0, 0, 0),
    (0.1, 0.2, 0.3),
    (-0.1, 0.2, 0.3),
    (0.7, -0.2, 0.1),
    (np.pi / 4, np.pi / 4, np.pi / 4),
    (0.7, 0.5, -0.1),
    (2, -1, 0.5),
    (np.pi / 4, 0, -0.1),
])
def test_kak_canonicalize_vector(vec):
    x, y, z = vec
    k = dec.kak_canonicalize_vector(x, y, z)
    x2, y2, z2 = k.interaction_coefficients
    assert 0 <= abs(z2) <= y2 + 1e-8 <= x2 + 1e-8 <= np.pi / 4 + 1e-8
    if np.isclose(x2, np.pi / 4):
        assert z2 >= -1e-8
    assert cirq.allclose_up_to_global_phase(
        cirq.unitary(k), _xxyyzz_unitary(x, y, z), atol=1e-8)


def test_kak_vector_identity():
    assert np.allclose(dec.kak_vector(np.eye(4)), [0, 0, 0], atol=1e-8)


def test_kak_vector_example():
    v = dec.kak_vector([cirq.unitary(cirq.CZ), cirq.unitary(cirq.ISWAP)]) * 4 / np.pi
    assert np.allclose(v, [[1, 0, 0], [1, 1, 0]], atol=1e-8)


def test_kak_vector_empty():
    assert dec.kak_vector(np.zeros((0, 4, 4))).shape == (0, 3)


def test_kak_vector_bad_shape_raises():
    with pytest.raises(ValueError, match='shape'):
        dec.kak_vector(np.eye(2))


def test_kak_vector_negative_atol_raises():
    with pytest.raises(ValueError, match='atol'):
        dec.kak_vector(np.eye(4), atol=-1)


def test_kak_vector_non_unitary_raises():
    with pytest.raises(ValueError, match='unitary'):
        dec.kak_vector(np.eye(4) * 2)


def test_kak_vector_no_check():
    assert np.allclose(dec.kak_vector(np.eye(4), check_preconditions=False), 0, atol=1e-8)


def test_kak_vector_canonical_range():
    rng = np.random.default_rng(0)
    unitaries = [cirq.testing.random_special_unitary(4, random_state=rng) for _ in range(5)]
    v = dec.kak_vector(unitaries)
    assert v.shape == (5, 3)
    assert np.all(np.abs(v[:, 2]) <= v[:, 1] + 1e-8)
    assert np.all(v[:, 1] <= v[:, 0] + 1e-8)
    assert np.all(v[:, 0] <= np.pi / 4 + 1e-8)


def test_canonicalize_kak_vector():
    out = dec._canonicalize_kak_vector(np.array([0.1, -0.2, 0.3]), atol=1e-9)
    assert 0 <= abs(out[2]) <= out[1] + 1e-8 <= out[0] + 1e-8


def test_canonicalize_kak_vector_vectorized():
    v = np.array([[0.1, -0.2, 0.3], [-0.4, 0.5, 0.6]])
    out = dec._canonicalize_kak_vector(v, atol=1e-9)
    assert out.shape == (2, 3)


@pytest.mark.parametrize('gate', [
    cirq.CZ, cirq.CNOT, cirq.ISWAP, cirq.SWAP, cirq.XX, cirq.YY, cirq.ZZ])
def test_kak_decomposition_roundtrip(gate):
    u = cirq.unitary(gate)
    assert np.allclose(cirq.unitary(dec.kak_decomposition(u)), u, atol=1e-8)


def test_kak_decomposition_identity_passthrough():
    k = dec.KakDecomposition(interaction_coefficients=(0.1, 0.2, 0.3))
    assert dec.kak_decomposition(k) is k


def test_kak_decomposition_accepts_gate_object():
    k = dec.kak_decomposition(cirq.CZ)
    assert np.allclose(cirq.unitary(k), cirq.unitary(cirq.CZ), atol=1e-8)


def test_kak_decomposition_canonical_form():
    x, y, z = dec.kak_decomposition(cirq.unitary(cirq.CZ)).interaction_coefficients
    assert 0 <= abs(z) <= y + 1e-8 <= x + 1e-8 <= np.pi / 4 + 1e-8


def test_kak_decomposition_bad_shape_raises():
    with pytest.raises(ValueError, match='4x4'):
        dec.kak_decomposition(np.eye(2))


def test_kak_decomposition_not_unitary_raises():
    with pytest.raises(ValueError, match='unitary'):
        dec.kak_decomposition(np.eye(4) * 2)


def test_kak_decomposition_no_check():
    k = dec.kak_decomposition(np.eye(4), check_preconditions=False)
    assert np.allclose(k.interaction_coefficients, 0, atol=1e-8)


def test_kak_decomposition_random_roundtrip():
    rng = np.random.default_rng(123)
    for _ in range(3):
        u = cirq.testing.random_unitary(4, random_state=rng)
        k = dec.kak_decomposition(u)
        assert cirq.allclose_up_to_global_phase(cirq.unitary(k), u, atol=1e-6)


@pytest.mark.parametrize('u,n', [
    (cirq.unitary(cirq.I), 0),
    (np.eye(4), 0),
    (cirq.unitary(cirq.CNOT), 1),
    (cirq.unitary(cirq.CZ), 1),
    (cirq.unitary(cirq.SWAP), 3),
    (cirq.unitary(cirq.ISWAP), 2),
    (cirq.unitary(cirq.XX), 2),
    (cirq.unitary(cirq.YY), 2),
    (cirq.unitary(cirq.ZZ), 2),
])
def test_num_cnots_required(u, n):
    assert dec.num_cnots_required(u) == n


def test_num_cnots_required_bad_shape_raises():
    with pytest.raises(ValueError, match='shape'):
        dec.num_cnots_required(np.eye(2))


def test_gamma():
    u = cirq.unitary(cirq.CNOT)
    assert np.allclose(dec._gamma(u), u @ dec.YY @ u.T @ dec.YY)


def test_extract_right_diag():
    d = dec.extract_right_diag(cirq.unitary(cirq.SWAP))
    assert d.shape == (4, 4)
    assert np.allclose(d, np.diag(np.diag(d)))
    assert np.isclose(abs(d[0, 0]), 1)


def test_scatter_plot():
    import matplotlib
    matplotlib.use('Agg')
    ax = dec.scatter_plot_normalized_kak_interaction_coefficients(
        [cirq.unitary(cirq.CZ), cirq.unitary(cirq.ISWAP)], include_frame=True)
    assert ax is not None


def test_scatter_plot_no_frame_and_ax():
    import matplotlib
    import matplotlib.pyplot as plt
    matplotlib.use('Agg')
    fig = plt.figure()
    ax = fig.add_subplot(1, 1, 1, projection='3d')
    out = dec.scatter_plot_normalized_kak_interaction_coefficients(
        [cirq.unitary(cirq.CZ)], include_frame=False, ax=ax)
    assert out is ax
    plt.close(fig)


def test_scatter_plot_ndarray():
    import matplotlib
    matplotlib.use('Agg')
    ax = dec.scatter_plot_normalized_kak_interaction_coefficients(cirq.unitary(cirq.CZ))
    assert ax is not None
