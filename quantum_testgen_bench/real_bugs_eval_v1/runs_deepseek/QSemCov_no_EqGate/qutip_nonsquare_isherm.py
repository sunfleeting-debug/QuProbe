# === Segment 0 ===
import numpy as np
import pytest
from qutip.core.operators import qdiags, jmat, spin_Jx, spin_Jy, spin_Jz, spin_Jm, spin_Jp, spin_J_set, sigmap, sigmam, sigmax, sigmay, sigmaz, destroy, create, fdestroy, fcreate, qeye, identity, position, momentum, num, squeeze, squeezing, displace, commutator, qutrit_ops, phase, qzero, charge, tunneling, qft, qzero_like, qeye_like, swap
from qutip.core.qobj import Qobj

def test_qdiags_off_diagonal_not_herm_s0_1():
    d = np.array([1.0, 2.0])
    q = qdiags(d, 1)
    assert q.shape == (3, 3)
    assert q.isherm is False
    assert q.isunitary is False
    assert np.isclose(q.full()[0, 1], 1.0)
    assert np.isclose(q.full()[1, 2], 2.0)

def test_qdiags_multiple_offsets_s0_2():
    d = [np.array([1.0, 1.0]), np.array([2.0, 2.0])]
    q = qdiags(d, [1, -1])
    assert q.shape == (3, 3)
    assert np.isclose(q.full()[0, 1], 1.0)
    assert np.isclose(q.full()[1, 0], 2.0)

def test_jmat_returns_tuple_when_which_none_s0_3():
    res = jmat(1.0)
    assert isinstance(res, tuple)
    assert len(res) == 3
    for op in res:
        assert op.shape == (3, 3)

def test_jmat_invalid_j_raises_s0_4():
    with pytest.raises(ValueError):
        jmat(0.3, 'x')
    with pytest.raises(ValueError):
        jmat(-1, 'x')

def test_jmat_invalid_which_raises_s0_5():
    with pytest.raises(ValueError):
        jmat(1.0, 'q')

def test_jmat_spin1_algebra_s0_6():
    jx = jmat(1.0, 'x')
    jy = jmat(1.0, 'y')
    jz = jmat(1.0, 'z')
    comm = jx @ jy - jy @ jx
    assert np.allclose(comm.full(), (1j * jz).full())
    J2 = jx @ jx + jy @ jy + jz @ jz
    assert np.allclose(J2.full(), 2.0 * np.eye(3))

def test_jmat_plus_minus_adjoint_s0_7():
    jp = jmat(1.0, '+')
    jm = jmat(1.0, '-')
    assert np.allclose(jp.full(), jm.dag().full())
    assert jp.isherm is False

def test_jmat_half_integer_s0_8():
    jx = jmat(0.5, 'x')
    assert jx.shape == (2, 2)
    assert np.allclose(jx.full(), 0.5 * np.array([[0, 1], [1, 0]]))

def test_spin_helpers_match_jmat_s0_9():
    assert np.allclose(spin_Jx(1.0).full(), jmat(1.0, 'x').full())
    assert np.allclose(spin_Jy(1.0).full(), jmat(1.0, 'y').full())
    assert np.allclose(spin_Jz(1.0).full(), jmat(1.0, 'z').full())
    assert np.allclose(spin_Jp(1.0).full(), jmat(1.0, '+').full())
    assert np.allclose(spin_Jm(1.0).full(), jmat(1.0, '-').full())

def test_spin_J_set_s0_10():
    s = spin_J_set(1.0)
    assert isinstance(s, tuple) and len(s) == 3
    assert np.allclose(s[0].full(), jmat(1.0, 'x').full())

def test_pauli_matrices_s0_11():
    sx = sigmax()
    sy = sigmay()
    sz = sigmaz()
    assert np.allclose(sx.full(), np.array([[0, 1], [1, 0]]))
    assert np.allclose(sy.full(), np.array([[0, -1j], [1j, 0]]))
    assert np.allclose(sz.full(), np.array([[1, 0], [0, -1]]))
    assert sx.isunitary and sy.isunitary and sz.isunitary

def test_pauli_anticommutation_s0_12():
    sx, sy, sz = (sigmax(), sigmay(), sigmaz())
    for a, b in [(sx, sy), (sy, sz), (sz, sx)]:
        anti = a @ b + b @ a
        assert np.allclose(anti.full(), 0)

def test_sigmap_sigmam_s0_13():
    sp = sigmap()
    sm = sigmam()
    assert np.allclose(sp.full(), np.array([[0, 1], [0, 0]]))
    assert np.allclose(sm.full(), np.array([[0, 0], [1, 0]]))
    assert np.allclose((sp @ sm).full(), np.diag([1, 0]))

def test_destroy_values_s0_14():
    a = destroy(3)
    expected = np.array([[0, np.sqrt(1), 0], [0, 0, np.sqrt(2)], [0, 0, 0]], dtype=complex)
    assert np.allclose(a.full(), expected)

def test_destroy_offset_s0_15():
    a = destroy(3, offset=1)
    assert np.isclose(a.full()[0, 1], np.sqrt(2))
    assert np.isclose(a.full()[1, 2], np.sqrt(3))

def test_destroy_non_integer_raises_s0_16():
    with pytest.raises(ValueError):
        destroy(2.5)

def test_fdestroy_fcreate_anticommute_s0_17():
    n = 2
    f0 = fdestroy(n, 0)
    f0d = fcreate(n, 0)
    anti = f0 @ f0d + f0d @ f0
    assert np.allclose(anti.full(), np.eye(2 ** n))

def test_fdestroy_different_sites_anticommute_s0_18():
    n = 2
    f0 = fdestroy(n, 0)
    f1 = fdestroy(n, 1)
    anti = f0 @ f1 + f1 @ f0
    assert np.allclose(anti.full(), 0)

def test_fdestroy_invalid_site_s0_19():
    with pytest.raises(ValueError):
        fdestroy(2, -1)
    with pytest.raises(ValueError):
        fdestroy(2, 5)
    with pytest.raises(ValueError):
        fdestroy(0, 0)

def test_qzero_shape_and_values_s0_20():
    z = qzero(3)
    assert z.shape == (3, 3)
    assert np.allclose(z.full(), 0)
    assert z.isherm is True

def test_qzero_rectangular_s0_21():
    z = qzero(2, 3)
    assert z.shape == (2, 3)
    assert z.isherm is False

def test_qzero_like_s0_22():
    a = destroy(3)
    z = qzero_like(a)
    assert z.shape == a.shape
    assert np.allclose(z.full(), 0)

def test_qeye_like_s0_23():
    a = destroy(3)
    e = qeye_like(a)
    assert np.allclose(e.full(), np.eye(3))

def test_qeye_like_non_square_raises_s0_24():
    z = qzero(2, 3)
    with pytest.raises(ValueError):
        qeye_like(z)

def test_position_hermitian_s0_25():
    x = position(4)
    assert x.isherm is True
    assert np.allclose(x.full(), x.dag().full())

def test_momentum_hermitian_s0_26():
    p = momentum(4)
    assert p.isherm is True
    assert np.allclose(p.full(), p.dag().full())

def test_num_diagonal_s0_27():
    n = num(4)
    assert np.allclose(n.full(), np.diag([0, 1, 2, 3]))

def test_num_offset_s0_28():
    n = num(3, offset=2)
    assert np.allclose(n.full(), np.diag([2, 3, 4]))

def test_squeeze_unitary_s0_29():
    s = squeeze(4, 0.3)
    assert s.isunitary is True
    assert np.allclose((s @ s.dag()).full(), np.eye(4), atol=1e-08)

def test_squeeze_zero_is_identity_s0_30():
    s = squeeze(4, 0.0)
    assert np.allclose(s.full(), np.eye(4), atol=1e-08)

def test_displace_unitary_s0_31():
    d = displace(4, 0.5)
    assert d.isunitary is True
    assert np.allclose((d @ d.dag()).full(), np.eye(4), atol=1e-08)

def test_displace_zero_is_identity_s0_32():
    d = displace(4, 0.0)
    assert np.allclose(d.full(), np.eye(4), atol=1e-08)

def test_commutator_anti_s0_33():
    a = destroy(3)
    ad = create(3)
    c = commutator(a, ad, 'anti')
    assert np.allclose(c.full(), (a @ ad + ad @ a).full())

def test_commutator_invalid_kind_s0_34():
    a = destroy(3)
    with pytest.raises(TypeError):
        commutator(a, a, 'bogus')

def test_qutrit_ops_count_and_properties_s0_35():
    ops = qutrit_ops()
    assert len(ops) == 6
    for op in ops[:3]:
        assert op.isherm is True
    for op in ops[3:]:
        assert op.isherm is False

def test_qutrit_ops_completeness_s0_36():
    ops = qutrit_ops()
    total = sum((op.full() for op in ops[:3]))
    assert np.allclose(total, np.eye(3))

def test_phase_hermitian_s0_37():
    p = phase(4)
    assert p.isherm is True
    assert np.allclose(p.full(), p.dag().full())

def test_charge_diagonal_s0_38():
    c = charge(2)
    assert np.allclose(c.full(), np.diag([-2, -1, 0, 1, 2]))

def test_charge_frac_s0_39():
    c = charge(1, frac=0.5)
    assert np.allclose(c.full(), np.diag([-0.5, 0, 0.5]))

def test_charge_nmin_s0_40():
    c = charge(2, Nmin=0)
    assert np.allclose(c.full(), np.diag([0, 1, 2]))

def test_tunneling_hermitian_s0_41():
    t = tunneling(4, 1)
    assert t.isherm is True
    assert np.allclose(t.full(), t.dag().full())

def test_tunneling_values_s0_42():
    t = tunneling(3, 1)
    expected = np.zeros((3, 3))
    expected[0, 1] = 1
    expected[1, 0] = 1
    expected[1, 2] = 1
    expected[2, 1] = 1
    assert np.allclose(t.full(), expected)

def test_qft_unitary_s0_43():
    f = qft(4)
    assert f.isunitary is True
    assert np.allclose((f @ f.dag()).full(), np.eye(4), atol=1e-08)

def test_qft_values_s0_44():
    f = qft(2)
    expected = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
    assert np.allclose(f.full(), expected)

def test_swap_identity_trivial_s0_45():
    s = swap(1, 1)
    assert np.allclose(s.full(), np.eye(1))

def test_swap_unitary_s0_46():
    s = swap(2, 3)
    assert s.isunitary is True
    assert np.allclose((s @ s.dag()).full(), np.eye(6), atol=1e-08)

def test_swap_permutes_s0_47():
    s = swap(2, 2)
    v = np.zeros(4)
    v[1] = 1.0
    out = s.full() @ v
    expected = np.zeros(4)
    expected[2] = 1.0
    assert np.allclose(out, expected)

# === Segment 1 ===
import numpy as np
import pytest
from qutip.core.operators import qdiags, jmat, spin_Jx, spin_Jy, spin_Jz, spin_Jm, spin_Jp, spin_J_set, sigmap, sigmam, sigmax, sigmay, sigmaz, destroy, create, fdestroy, fcreate, qeye, identity, position, momentum, num, squeeze, squeezing, displace, commutator, qutrit_ops, phase, qzero, charge, tunneling, qft, qzero_like, qeye_like, swap
from qutip.core.qobj import Qobj

def test_qdiags_main_diagonal_real_s1_1():
    d = np.array([1.0, 2.0, 3.0])
    q = qdiags(d, 0)
    assert q.shape == (3, 3)
    assert np.allclose(q.full(), np.diag(d))
    assert bool(q.isherm) is True

def test_qdiags_unitary_detection_s1_2():
    d = np.array([1.0, -1.0, 1j])
    q = qdiags(d, 0)
    assert bool(q.isunitary) is True
    assert bool(q.isherm) is False

def test_qeye_identity_s1_3():
    e = qeye(3)
    assert np.allclose(e.full(), np.eye(3))
    assert bool(e.isherm) and bool(e.isunitary)
    assert identity(3) == qeye(3)

# === Segment 2 ===
import numpy as np
import pytest
from qutip.core.operators import qdiags, jmat, spin_Jx, spin_Jy, spin_Jz, spin_Jm, spin_Jp, spin_J_set, sigmap, sigmam, sigmax, sigmay, sigmaz, destroy, create, fdestroy, fcreate, qeye, identity, position, momentum, num, squeeze, squeezing, displace, commutator, qutrit_ops, phase, qzero, charge, tunneling, qft, qzero_like, qeye_like, swap
from qutip.core.qobj import Qobj

def test_destroy_create_commutator_s2_1():
    N = 4
    a = destroy(N)
    ad = create(N)
    comm = a @ ad - ad @ a
    expected = np.eye(N)
    expected[-1, -1] = -(N - 1)
    assert np.allclose(comm.full(), expected)

def test_position_momentum_commutator_s2_2():
    N = 4
    x = position(N)
    p = momentum(N)
    comm = x @ p - p @ x
    expected = 1j * np.eye(N)
    expected[-1, -1] = 1j * -(N - 1)
    assert np.allclose(comm.full(), expected)

# === Segment 3 ===
import numpy as np
import pytest
from qutip.core.operators import qdiags, jmat, spin_Jx, spin_Jy, spin_Jz, spin_Jm, spin_Jp, spin_J_set, sigmap, sigmam, sigmax, sigmay, sigmaz, destroy, create, fdestroy, fcreate, qeye, identity, position, momentum, num, squeeze, squeezing, displace, commutator, qutrit_ops, phase, qzero, charge, tunneling, qft, qzero_like, qeye_like, swap
from qutip.core.qobj import Qobj

def test_qsc_r1_squeeze_conj_non_degenerate_s3_1():
    """L994: squeeze with complex z must use np.conj(z) nontrivially.

    squeeze(N, z) = exp(0.5*conj(z)*a^2 - 0.5*z*(a^dag)^2).
    For complex z, conj(z) != z, so the operator is NOT equal to the
    operator built with z replaced by conj(z) (unless z real).
    """
    N = 4
    z = 0.3 + 0.7j
    S = squeeze(N, z)
    from scipy.linalg import expm
    a = destroy(N).full()
    adag = a.conj().T
    G = 0.5 * np.conj(z) * (a @ a) - 0.5 * z * (adag @ adag)
    S_ref = expm(G)
    np.testing.assert_allclose(S.full(), S_ref, rtol=1e-06, atol=1e-07)
    S_conj = squeeze(N, np.conj(z))
    assert not np.allclose(S.full(), S_conj.full(), atol=1e-06)
    np.testing.assert_allclose(S.full() @ S.full().conj().T, np.eye(N), rtol=1e-06, atol=1e-07)

def test_qsc_r1_displace_conj_non_degenerate_s3_2():
    """L1074: displace with complex alpha must use np.conj(alpha)."""
    N = 4
    alpha = 0.4 + 0.9j
    D = displace(N, alpha)
    from scipy.linalg import expm
    a = destroy(N).full()
    adag = a.conj().T
    G = alpha * adag - np.conj(alpha) * a
    D_ref = expm(G)
    np.testing.assert_allclose(D.full(), D_ref, rtol=1e-06, atol=1e-07)
    D_conj = displace(N, np.conj(alpha))
    assert not np.allclose(D.full(), D_conj.full(), atol=1e-06)
    np.testing.assert_allclose(D.full() @ D.full().conj().T, np.eye(N), rtol=1e-06, atol=1e-07)

def test_qsc_r1_jmat_half_integer_and_relations_s3_3():
    Jx = jmat(1.5, 'x')
    Jy = jmat(1.5, 'y')
    Jz = jmat(1.5, 'z')
    Jp = jmat(1.5, '+')
    Jm = jmat(1.5, '-')
    np.testing.assert_allclose(Jp.full(), Jx.full() + 1j * Jy.full(), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(Jm.full(), Jx.full() - 1j * Jy.full(), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose((Jx @ Jy - Jy @ Jx).full(), 1j * Jz.full(), rtol=1e-12, atol=1e-12)
    J2 = (Jx @ Jx + Jy @ Jy + Jz @ Jz).full()
    np.testing.assert_allclose(J2, 1.5 * 2.5 * np.eye(4), rtol=1e-12, atol=1e-12)
    with pytest.raises(ValueError):
        jmat(0.3, 'x')
    with pytest.raises(ValueError):
        jmat(1.0, 'q')

def test_qsc_r1_spin_operators_consistency_s3_4():
    for j in (0.5, 1.0, 1.5):
        Jx, Jy, Jz = spin_J_set(j)
        np.testing.assert_allclose(spin_Jx(j).full(), Jx.full(), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(spin_Jy(j).full(), Jy.full(), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(spin_Jz(j).full(), Jz.full(), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(spin_Jp(j).full(), (Jx + 1j * Jy).full(), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(spin_Jm(j).full(), (Jx - 1j * Jy).full(), rtol=1e-12, atol=1e-12)

def test_qsc_r1_pauli_exact_matrices_s3_5():
    np.testing.assert_allclose(sigmax().full(), np.array([[0, 1], [1, 0]], dtype=complex), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(sigmay().full(), np.array([[0, -1j], [1j, 0]], dtype=complex), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(sigmaz().full(), np.array([[1, 0], [0, -1]], dtype=complex), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(sigmap().full(), np.array([[0, 1], [0, 0]], dtype=complex), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(sigmam().full(), np.array([[0, 0], [1, 0]], dtype=complex), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(sigmap().full(), 0.5 * (sigmax().full() + 1j * sigmay().full()), rtol=1e-12, atol=1e-12)

def test_qsc_r1_destroy_create_adjoint_s3_6():
    N = 5
    a = destroy(N)
    ad = create(N)
    np.testing.assert_allclose(ad.full(), a.full().conj().T, rtol=1e-12, atol=1e-12)
    for n in range(1, N):
        v = np.zeros(N, dtype=complex)
        v[n] = 1.0
        out = a.full() @ v
        expected = np.zeros(N, dtype=complex)
        expected[n - 1] = np.sqrt(n)
        np.testing.assert_allclose(out, expected, rtol=1e-12, atol=1e-12)
    a2 = destroy(N, offset=2)
    np.testing.assert_allclose(a2.full()[0, 1], np.sqrt(3.0), rtol=1e-12, atol=1e-12)
    with pytest.raises(ValueError):
        destroy(2.5)

def test_qsc_r1_fdestroy_fcreate_anticommutation_s3_7():
    n = 3
    for i in range(n):
        c = fcreate(n, i)
        d = fdestroy(n, i)
        anti = (c @ d + d @ c).full()
        np.testing.assert_allclose(anti, np.eye(2 ** n), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose((c @ c).full(), np.zeros((2 ** n, 2 ** n)), rtol=1e-12, atol=1e-12)
    c0 = fcreate(n, 0)
    d1 = fdestroy(n, 1)
    np.testing.assert_allclose((c0 @ d1 + d1 @ c0).full(), np.zeros((2 ** n, 2 ** n)), rtol=1e-12, atol=1e-12)
    with pytest.raises(ValueError):
        fdestroy(2, -1)
    with pytest.raises(ValueError):
        fcreate(2, 5)

def test_qsc_r1_qzero_qeye_like_s3_8():
    z = qzero([2, 3])
    assert z.shape == (6, 6)
    np.testing.assert_allclose(z.full(), np.zeros((6, 6)), rtol=1e-12, atol=1e-12)
    z2 = qzero(3, 2)
    assert z2.shape == (3, 2)
    np.testing.assert_allclose(z2.full(), np.zeros((3, 2)), rtol=1e-12, atol=1e-12)
    e = qeye(3)
    np.testing.assert_allclose(e.full(), np.eye(3), rtol=1e-12, atol=1e-12)
    assert e.isherm is True
    assert e.isunitary is True
    ref = Qobj(np.ones((3, 3)), dims=[[3], [3]])
    zl = qzero_like(ref)
    np.testing.assert_allclose(zl.full(), np.zeros((3, 3)), rtol=1e-12, atol=1e-12)
    el = qeye_like(ref)
    np.testing.assert_allclose(el.full(), np.eye(3), rtol=1e-12, atol=1e-12)
    bad = Qobj(np.ones((2, 3)), dims=[[2], [3]])
    with pytest.raises(ValueError):
        qeye_like(bad)

def test_qsc_r1_num_operator_s3_9():
    N = 4
    n = num(N)
    np.testing.assert_allclose(np.diag(n.full()), np.arange(N, dtype=complex), rtol=1e-12, atol=1e-12)
    n2 = num(N, offset=2)
    np.testing.assert_allclose(np.diag(n2.full()), np.arange(2, 2 + N, dtype=complex), rtol=1e-12, atol=1e-12)

def test_qsc_r1_commutator_normal_anti_s3_10():
    A = sigmax()
    B = sigmay()
    C = commutator(A, B, 'normal')
    np.testing.assert_allclose(C.full(), (A @ B - B @ A).full(), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(C.full(), 2j * sigmaz().full(), rtol=1e-12, atol=1e-12)
    D = commutator(A, B, 'anti')
    np.testing.assert_allclose(D.full(), (A @ B + B @ A).full(), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(D.full(), np.zeros((2, 2), dtype=complex), rtol=1e-12, atol=1e-12)
    with pytest.raises(TypeError):
        commutator(A, B, 'bogus')

def test_qsc_r1_qutrit_ops_s3_11():
    ops = qutrit_ops()
    assert len(ops) == 6
    for i in range(3):
        P = ops[i].full()
        expected = np.zeros((3, 3), dtype=complex)
        expected[i, i] = 1.0
        np.testing.assert_allclose(P, expected, rtol=1e-12, atol=1e-12)
    for i in range(3):
        M = ops[3 + i].full()
        expected = np.zeros((3, 3), dtype=complex)
        expected[i, (i + 1) % 3] = 1.0
        np.testing.assert_allclose(M, expected, rtol=1e-12, atol=1e-12)

def test_qsc_r1_phase_operator_s3_12():
    N = 4
    phi0 = 0.3
    P = phase(N, phi0)
    np.testing.assert_allclose(P.full(), P.full().conj().T, rtol=1e-12, atol=1e-12)
    phim = phi0 + 2 * np.pi * np.arange(N) / N
    n = np.arange(N)[:, np.newaxis]
    states = np.array([np.sqrt(kk) / np.sqrt(N) * np.exp(1j * n * kk) for kk in phim])
    ref = np.sum([np.outer(st, st.conj()) for st in states], axis=0)
    np.testing.assert_allclose(P.full(), ref, rtol=1e-12, atol=1e-12)

def test_qsc_r1_charge_operator_s3_13():
    Nmax = 3
    C = charge(Nmax)
    diag = np.arange(-Nmax, Nmax + 1, dtype=float)
    np.testing.assert_allclose(np.diag(C.full()), diag, rtol=1e-12, atol=1e-12)
    C2 = charge(Nmax, Nmin=0, frac=2.0)
    diag2 = 2.0 * np.arange(0, Nmax + 1, dtype=float)
    np.testing.assert_allclose(np.diag(C2.full()), diag2, rtol=1e-12, atol=1e-12)

def test_qsc_r1_tunneling_operator_s3_14():
    N = 5
    m = 1
    T = tunneling(N, m)
    M = T.full()
    for i in range(N - m):
        np.testing.assert_allclose(M[i, i + m], 1.0, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(M[i + m, i], 1.0, rtol=1e-12, atol=1e-12)
    assert T.isherm is True
    T2 = tunneling(N, 2)
    M2 = T2.full()
    for i in range(N - 2):
        np.testing.assert_allclose(M2[i, i + 2], 1.0, rtol=1e-12, atol=1e-12)

def test_qsc_r1_qft_unitary_and_exact_s3_15():
    N = 4
    F = qft(N)
    M = F.full()
    np.testing.assert_allclose(M @ M.conj().T, np.eye(N), rtol=1e-12, atol=1e-12)
    for j in range(N):
        for k in range(N):
            expected = np.exp(2j * np.pi * j * k / N) / np.sqrt(N)
            np.testing.assert_allclose(M[j, k], expected, rtol=1e-12, atol=1e-12)

def test_qsc_r1_swap_operator_s3_16():
    N, M = (2, 3)
    S = swap(N, M)
    n, m = (1, 2)
    idx_in = n * M + m
    v = np.zeros(N * M, dtype=complex)
    v[idx_in] = 1.0
    out = S.full() @ v
    idx_out = m * N + n
    expected = np.zeros(N * M, dtype=complex)
    expected[idx_out] = 1.0
    np.testing.assert_allclose(out, expected, rtol=1e-12, atol=1e-12)
    S1 = swap(1, 1)
    np.testing.assert_allclose(S1.full(), np.eye(1), rtol=1e-12, atol=1e-12)

def test_qsc_r1_squeeze_real_z_isherm_s3_17():
    S = squeeze(2, 0.5)
    assert S.isherm is True
    S0 = squeeze(4, 0.0)
    np.testing.assert_allclose(S0.full(), np.eye(4), rtol=1e-12, atol=1e-12)

def test_qsc_r1_displace_zero_alpha_s3_18():
    D = displace(4, 0.0)
    np.testing.assert_allclose(D.full(), np.eye(4), rtol=1e-12, atol=1e-12)
    assert D.isherm is True

def test_qsc_r1_squeeze_displace_composition_s3_19():
    """D(alpha) S(z) D(alpha)^dag should be a valid unitary."""
    N = 4
    z = 0.2 + 0.4j
    alpha = 0.3 - 0.5j
    S = squeeze(N, z)
    D = displace(N, alpha)
    U = D @ S @ D.dag()
    np.testing.assert_allclose(U.full() @ U.full().conj().T, np.eye(N), rtol=1e-06, atol=1e-07)

def test_qsc_r1_qdiags_multiple_offsets_s3_20():
    d1 = np.array([1.0, 2.0])
    d2 = np.array([3.0, 4.0])
    Q = qdiags([d1, d2], [1, -1], shape=(3, 3))
    M = Q.full()
    np.testing.assert_allclose(M[0, 1], 1.0, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(M[1, 2], 2.0, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(M[1, 0], 3.0, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(M[2, 1], 4.0, rtol=1e-12, atol=1e-12)

def test_qsc_r1_jmat_none_returns_tuple_s3_21():
    result = jmat(1.0)
    assert isinstance(result, tuple)
    assert len(result) == 3
    Jx, Jy, Jz = result
    np.testing.assert_allclose(Jx.full(), jmat(1.0, 'x').full(), rtol=1e-12, atol=1e-12)

# === Segment 4 ===
import numpy as np
import pytest
from qutip.core.operators import qdiags, jmat, spin_Jx, spin_Jy, spin_Jz, spin_Jm, spin_Jp, spin_J_set, sigmap, sigmam, sigmax, sigmay, sigmaz, destroy, create, fdestroy, fcreate, qeye, identity, position, momentum, num, squeeze, squeezing, displace, commutator, qutrit_ops, phase, qzero, charge, tunneling, qft, qzero_like, qeye_like, swap
from qutip.core.qobj import Qobj

def test_qsc_r1_identity_alias_s4_1():
    e = identity(3)
    q = qeye(3)
    np.testing.assert_allclose(e.full(), q.full(), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(e.full(), np.eye(3), rtol=1e-12, atol=1e-12)

def test_qsc_r1_squeezing_identity_when_z_zero_s4_2():
    a1 = destroy(3)
    a2 = destroy(3)
    S = squeezing(a1, a2, 0.0)
    Sfull = S.full()
    if Sfull.shape == (9, 9):
        np.testing.assert_allclose(Sfull, np.eye(9), rtol=1e-12, atol=1e-12)
    else:
        np.testing.assert_allclose(Sfull, np.eye(Sfull.shape[0]), rtol=1e-12, atol=1e-12)

# === Segment 5 ===
import numpy as np
import pytest
from qutip.core.operators import qdiags, jmat, spin_Jx, spin_Jy, spin_Jz, spin_Jm, spin_Jp, spin_J_set, sigmap, sigmam, sigmax, sigmay, sigmaz, destroy, create, fdestroy, fcreate, qeye, identity, position, momentum, num, squeeze, squeezing, displace, commutator, qutrit_ops, phase, qzero, charge, tunneling, qft, qzero_like, qeye_like, swap
from qutip.core.qobj import Qobj

def test_qsc_r2_squeezing_complex_z_non_degenerate_s5_1():
    """L1026: b = 0.5*(conj(z)*(a1@a2) - z*(a1.dag()@a2.dag())).

    Use a complex z with nontrivial imaginary part so np.conj is NOT identity.
    Verify against explicit first-principles construction.
    """
    a1 = destroy(3)
    a2 = destroy(3)
    z = 0.37 + 0.73j
    res = squeezing(a1, a2, z)
    b_ref = 0.5 * (np.conj(z) * (a1 @ a2) - z * (a1.dag() @ a2.dag()))
    expected = b_ref.expm()
    np.testing.assert_allclose(res.full(), expected.full(), rtol=1e-06, atol=1e-07)
    z_conj = np.conj(z)
    res_conj = squeezing(a1, a2, z_conj)
    b_ref2 = 0.5 * (np.conj(z_conj) * (a1 @ a2) - z_conj * (a1.dag() @ a2.dag()))
    expected2 = b_ref2.expm()
    np.testing.assert_allclose(res_conj.full(), expected2.full(), rtol=1e-06, atol=1e-07)
    assert not np.allclose(res.full(), res_conj.full(), atol=1e-06)

def test_qsc_r2_squeezing_imaginary_part_matters_s5_2():
    """If np.conj collapsed to identity, real and imaginary parts of z would
    produce identical results.  Verify they do not."""
    a1 = destroy(3)
    a2 = destroy(3)
    z_real = 0.5 + 0j
    z_imag = 0.5j
    r_real = squeezing(a1, a2, z_real)
    r_imag = squeezing(a1, a2, z_imag)
    b_real = 0.5 * (np.conj(z_real) * (a1 @ a2) - z_real * (a1.dag() @ a2.dag()))
    b_imag = 0.5 * (np.conj(z_imag) * (a1 @ a2) - z_imag * (a1.dag() @ a2.dag()))
    np.testing.assert_allclose(r_real.full(), b_real.expm().full(), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(r_imag.full(), b_imag.expm().full(), rtol=1e-06, atol=1e-07)
    assert not np.allclose(r_real.full(), r_imag.full(), atol=1e-06)

def test_qsc_r2_create_non_integer_raises_s5_3():
    """L541: create must raise ValueError for non-integer N."""
    with pytest.raises(ValueError, match='Hilbert space dimension must be integer'):
        create(2.5)
    with pytest.raises(ValueError, match='Hilbert space dimension must be integer'):
        create(3.0)

def test_qsc_r2_f_op_unknown_action_raises_s5_4():
    """L693: _f_op must raise TypeError for unknown action."""
    from qutip.core.operators import _f_op
    with pytest.raises(TypeError, match='Unknown operator'):
        _f_op(2, 0, 'annihilation')
    with pytest.raises(TypeError, match='Unknown operator'):
        _f_op(2, 0, 'foo')

def test_qsc_r2_jmat_consistency_and_commutators_s5_5():
    """jmat x/y/z must satisfy [Jx,Jy]=i Jz and Jp/Jm relations."""
    j = 1.5
    Jx = jmat(j, 'x')
    Jy = jmat(j, 'y')
    Jz = jmat(j, 'z')
    Jp = jmat(j, '+')
    Jm = jmat(j, '-')
    comm = Jx @ Jy - Jy @ Jx
    np.testing.assert_allclose(comm.full(), (1j * Jz).full(), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(Jp.full(), (Jx + 1j * Jy).full(), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(Jm.full(), (Jx - 1j * Jy).full(), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(Jp.full(), Jm.dag().full(), rtol=1e-06, atol=1e-07)
    J2 = Jx @ Jx + Jy @ Jy + Jz @ Jz
    d = int(2 * j + 1)
    np.testing.assert_allclose(J2.full(), j * (j + 1) * np.eye(d), rtol=1e-06, atol=1e-07)

def test_qsc_r2_jmat_invalid_j_raises_s5_6():
    with pytest.raises(ValueError, match='j must be a non-negative integer or half-integer'):
        jmat(0.3, 'x')
    with pytest.raises(ValueError, match='j must be a non-negative integer or half-integer'):
        jmat(-1, 'x')

def test_qsc_r2_jmat_invalid_which_raises_s5_7():
    with pytest.raises(ValueError, match='Invalid spin operator'):
        jmat(1, 'w')

def test_qsc_r2_spin_J_set_matches_individual_s5_8():
    j = 1
    Jx, Jy, Jz = spin_J_set(j)
    np.testing.assert_allclose(Jx.full(), spin_Jx(j).full(), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(Jy.full(), spin_Jy(j).full(), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(Jz.full(), spin_Jz(j).full(), rtol=1e-06, atol=1e-07)

def test_qsc_r2_pauli_algebra_s5_9():
    """Pauli matrices satisfy sigma_i^2 = I and anticommutation."""
    sx = sigmax()
    sy = sigmay()
    sz = sigmaz()
    I2 = qeye(2)
    for s in (sx, sy, sz):
        np.testing.assert_allclose((s @ s).full(), I2.full(), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose((sx @ sy + sy @ sx).full(), np.zeros((2, 2)), atol=1e-07)
    np.testing.assert_allclose((sy @ sz + sz @ sy).full(), np.zeros((2, 2)), atol=1e-07)
    np.testing.assert_allclose((sz @ sx + sx @ sz).full(), np.zeros((2, 2)), atol=1e-07)
    np.testing.assert_allclose((sx @ sy - sy @ sx).full(), (2j * sz).full(), rtol=1e-06, atol=1e-07)
    sp = sigmap()
    sm = sigmam()
    np.testing.assert_allclose(sp.full(), ((sx + 1j * sy) / 2).full(), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sm.full(), ((sx - 1j * sy) / 2).full(), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sp.full(), sm.dag().full(), rtol=1e-06, atol=1e-07)

def test_qsc_r2_destroy_non_integer_raises_s5_10():
    with pytest.raises(ValueError, match='Hilbert space dimension must be integer'):
        destroy(2.5)

def test_qsc_r2_num_operator_s5_11():
    N = 4
    n = num(N)
    a = destroy(N)
    np.testing.assert_allclose(n.full(), (a.dag() @ a).full(), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.diag(n.full()), np.arange(N), rtol=1e-06, atol=1e-07)

def test_qsc_r2_squeeze_unitary_and_complex_z_s5_12():
    """squeeze with complex z must be unitary and match explicit expm."""
    N = 4
    z = 0.3 + 0.4j
    S = squeeze(N, z)
    np.testing.assert_allclose((S @ S.dag()).full(), np.eye(N), rtol=1e-06, atol=1e-07)
    a = destroy(N)
    asq = a ** 2
    op = 0.5 * np.conj(z) * asq - 0.5 * z * asq.dag()
    expected = op.expm()
    np.testing.assert_allclose(S.full(), expected.full(), rtol=1e-06, atol=1e-07)

def test_qsc_r2_displace_unitary_and_complex_alpha_s5_13():
    N = 4
    alpha = 0.2 + 0.5j
    D = displace(N, alpha)
    np.testing.assert_allclose((D @ D.dag()).full(), np.eye(N), rtol=1e-06, atol=1e-07)
    a = destroy(N)
    expected = (alpha * a.dag() - np.conj(alpha) * a).expm()
    np.testing.assert_allclose(D.full(), expected.full(), rtol=1e-06, atol=1e-07)

def test_qsc_r2_commutator_normal_anti_s5_14():
    A = sigmax()
    B = sigmay()
    normal = commutator(A, B, 'normal')
    anti = commutator(A, B, 'anti')
    np.testing.assert_allclose(normal.full(), (A @ B - B @ A).full(), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(anti.full(), (A @ B + B @ A).full(), rtol=1e-06, atol=1e-07)
    with pytest.raises(TypeError, match='Unknown commutator kind'):
        commutator(A, B, 'weird')

def test_qsc_r2_qutrit_ops_structure_s5_15():
    ops = qutrit_ops()
    assert len(ops) == 6
    for i in range(3):
        P = ops[i]
        np.testing.assert_allclose((P @ P).full(), P.full(), rtol=1e-06, atol=1e-07)
        assert P.isherm
    for i in range(3):
        op = ops[3 + i]
        expected = np.zeros((3, 3), dtype=complex)
        expected[i, (i + 1) % 3] = 1.0
        np.testing.assert_allclose(op.full(), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_phase_operator_hermitian_s5_16():
    N = 4
    phi0 = 0.3
    P = phase(N, phi0)
    assert P.isherm
    np.testing.assert_allclose(P.full(), P.dag().full(), rtol=1e-06, atol=1e-07)

def test_qsc_r2_charge_operator_s5_17():
    Nmax = 3
    c = charge(Nmax)
    diag = np.diag(c.full())
    np.testing.assert_allclose(diag, np.arange(-Nmax, Nmax + 1), rtol=1e-06, atol=1e-07)
    c2 = charge(Nmax, Nmin=0, frac=2.0)
    diag2 = np.diag(c2.full())
    np.testing.assert_allclose(diag2, 2.0 * np.arange(0, Nmax + 1), rtol=1e-06, atol=1e-07)

def test_qsc_r2_tunneling_operator_s5_18():
    N = 4
    m = 1
    T = tunneling(N, m)
    assert T.isherm
    arr = T.full()
    for i in range(N - m):
        assert arr[i, i + m] == 1
        assert arr[i + m, i] == 1

def test_qsc_r2_qft_unitary_and_known_values_s5_19():
    N = 4
    F = qft(N)
    np.testing.assert_allclose((F @ F.dag()).full(), np.eye(N), rtol=1e-06, atol=1e-07)
    arr = np.arange(N)
    L, M = np.meshgrid(arr, arr)
    expected = np.exp(2j * np.pi / N * (L * M)) / np.sqrt(N)
    np.testing.assert_allclose(F.full(), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_swap_trivial_s5_20():
    S = swap(1, 1)
    np.testing.assert_allclose(S.full(), np.eye(1), rtol=1e-06, atol=1e-07)

def test_qsc_r2_qzero_and_qzero_like_s5_21():
    z = qzero(3)
    np.testing.assert_allclose(z.full(), np.zeros((3, 3)), atol=1e-07)
    z2 = qzero(2, 3)
    assert z2.shape == (2, 3)
    np.testing.assert_allclose(z2.full(), np.zeros((2, 3)), atol=1e-07)
    ref = sigmax()
    zl = qzero_like(ref)
    assert zl.shape == ref.shape
    np.testing.assert_allclose(zl.full(), np.zeros((2, 2)), atol=1e-07)

def test_qsc_r2_qeye_and_qeye_like_s5_22():
    I3 = qeye(3)
    np.testing.assert_allclose(I3.full(), np.eye(3), rtol=1e-06, atol=1e-07)
    assert I3.isherm and I3.isunitary
    ref = sigmax()
    Il = qeye_like(ref)
    np.testing.assert_allclose(Il.full(), np.eye(2), rtol=1e-06, atol=1e-07)
    nonsq = Qobj(np.zeros((2, 3)), dims=[[2], [3]])
    with pytest.raises(ValueError, match='non square matrix'):
        qeye_like(nonsq)

def test_qsc_r2_qdiags_offsets_s5_23():
    d = np.array([1.0, 2.0, 3.0])
    D = qdiags(d, 0)
    np.testing.assert_allclose(D.full(), np.diag(d), rtol=1e-06, atol=1e-07)
    D2 = qdiags(np.array([1.0, 2.0]), 1, shape=(3, 3))
    expected = np.zeros((3, 3), dtype=complex)
    expected[0, 1] = 1.0
    expected[1, 2] = 2.0
    np.testing.assert_allclose(D2.full(), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_fdestroy_fcreate_anticommutation_s5_24():
    """{f_i, f_j^dag} = delta_ij I for fermionic operators."""
    n_sites = 2
    f0 = fdestroy(n_sites, 0)
    f1 = fdestroy(n_sites, 1)
    f0d = fcreate(n_sites, 0)
    f1d = fcreate(n_sites, 1)
    d = 2 ** n_sites
    I = np.eye(d)
    np.testing.assert_allclose((f0 @ f0d + f0d @ f0).full(), I, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose((f1 @ f1d + f1d @ f1).full(), I, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose((f0 @ f1d + f1d @ f0).full(), np.zeros((d, d)), atol=1e-07)
    np.testing.assert_allclose((f0 @ f1 + f1 @ f0).full(), np.zeros((d, d)), atol=1e-07)

def test_qsc_r2_f_op_site_out_of_range_s5_25():
    with pytest.raises(ValueError, match='cannot be'):
        fdestroy(2, -1)
    with pytest.raises(ValueError, match='not in'):
        fdestroy(2, 5)
    with pytest.raises(ValueError, match='cannot be equal to or less than 0'):
        fdestroy(0, 0)

def test_qsc_r2_squeeze_identity_at_zero_s5_26():
    N = 3
    S = squeeze(N, 0.0)
    np.testing.assert_allclose(S.full(), np.eye(N), rtol=1e-06, atol=1e-07)

def test_qsc_r2_displace_identity_at_zero_s5_27():
    N = 3
    D = displace(N, 0.0)
    np.testing.assert_allclose(D.full(), np.eye(N), rtol=1e-06, atol=1e-07)

# === Segment 6 ===
import numpy as np
import pytest
from qutip.core.operators import qdiags, jmat, spin_Jx, spin_Jy, spin_Jz, spin_Jm, spin_Jp, spin_J_set, sigmap, sigmam, sigmax, sigmay, sigmaz, destroy, create, fdestroy, fcreate, qeye, identity, position, momentum, num, squeeze, squeezing, displace, commutator, qutrit_ops, phase, qzero, charge, tunneling, qft, qzero_like, qeye_like, swap
from qutip.core.qobj import Qobj

def test_qsc_r2_position_momentum_commutator_s6_1():
    """[x, p] = i I in the untruncated limit; truncated form is i(I - N|N-1><N-1|)."""
    N = 4
    x = position(N)
    p = momentum(N)
    a = destroy(N)
    np.testing.assert_allclose(x.full(), ((a + a.dag()) / np.sqrt(2)).full(), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(p.full(), (-1j * (a - a.dag()) / np.sqrt(2)).full(), rtol=1e-06, atol=1e-07)
    comm = x @ p - p @ x
    expected = 1j * np.eye(N)
    expected[N - 1, N - 1] = -1j * (N - 1)
    np.testing.assert_allclose(comm.full(), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_squeezing_identity_at_zero_s6_2():
    """squeeze with z=0 should be identity."""
    N = 3
    a = destroy(N)
    S = squeeze(N, 0.0)
    np.testing.assert_allclose(S.full(), np.eye(N), rtol=1e-06, atol=1e-07)
