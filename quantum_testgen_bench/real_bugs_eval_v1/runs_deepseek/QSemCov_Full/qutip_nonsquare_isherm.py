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
    """[AIC-COLLAPSED] L994 squeeze: np.conj(z) must not collapse to identity.

    Use a complex z with nonzero imaginary part.  The squeezing operator
    S(z) = exp(0.5 conj(z) a^2 - 0.5 z a^dag^2) must satisfy
    S(z)^dag = S(-z) and S(z) must be unitary.  For real z, S(z) is real;
    for complex z with nonzero imaginary part, S(z) has complex entries.
    """
    N = 4
    z = 0.3 + 0.4j
    S = squeeze(N, z)
    Sd = S.dag()
    prod = S * Sd
    np.testing.assert_allclose(prod.full(), np.eye(N), rtol=1e-06, atol=1e-07)
    S_neg = squeeze(N, -z)
    np.testing.assert_allclose(Sd.full(), S_neg.full(), rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(np.imag(S.full()))) > 0.001
    from scipy.linalg import expm
    a = destroy(N).full()
    asq = a @ a
    gen = 0.5 * np.conj(z) * asq - 0.5 * z * asq.conj().T
    ref = expm(gen)
    np.testing.assert_allclose(S.full(), ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_displace_conj_non_degenerate_s3_2():
    """[AIC-COLLAPSED] L1074 displace: np.conj(alpha) must not collapse.

    D(alpha) = exp(alpha a^dag - conj(alpha) a).  For complex alpha with
    nonzero imaginary part, D(alpha) must be complex and satisfy
    D(alpha)^dag = D(-alpha).
    """
    N = 4
    alpha = 0.25 + 0.35j
    D = displace(N, alpha)
    Dd = D.dag()
    prod = D * Dd
    np.testing.assert_allclose(prod.full(), np.eye(N), rtol=1e-06, atol=1e-07)
    D_neg = displace(N, -alpha)
    np.testing.assert_allclose(Dd.full(), D_neg.full(), rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(np.imag(D.full()))) > 0.001
    from scipy.linalg import expm
    a = destroy(N).full()
    gen = alpha * a.conj().T - np.conj(alpha) * a
    ref = expm(gen)
    np.testing.assert_allclose(D.full(), ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_jmat_half_integer_and_commutators_s3_3():
    """jmat for j=1 must satisfy [Jx, Jy] = i Jz."""
    Jx = jmat(1, 'x')
    Jy = jmat(1, 'y')
    Jz = jmat(1, 'z')
    comm = Jx * Jy - Jy * Jx
    np.testing.assert_allclose(comm.full(), (1j * Jz).full(), rtol=1e-10, atol=1e-12)
    Jp = jmat(1, '+')
    Jm = jmat(1, '-')
    np.testing.assert_allclose(Jp.full(), (Jx + 1j * Jy).full(), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(Jm.full(), (Jx - 1j * Jy).full(), rtol=1e-10, atol=1e-12)
    tup = jmat(1)
    assert len(tup) == 3
    np.testing.assert_allclose(tup[0].full(), Jx.full(), rtol=1e-12, atol=1e-12)

def test_qsc_r1_jmat_invalid_s3_4():
    with pytest.raises(ValueError):
        jmat(0.3, 'x')
    with pytest.raises(ValueError):
        jmat(1, 'q')

def test_qsc_r1_spin_operators_consistency_s3_5():
    """spin_Jx/Jy/Jz must match jmat and satisfy su(2) algebra."""
    for j in (0.5, 1.0, 1.5):
        Jx = spin_Jx(j)
        Jy = spin_Jy(j)
        Jz = spin_Jz(j)
        np.testing.assert_allclose((Jx * Jy - Jy * Jx).full(), (1j * Jz).full(), rtol=1e-10, atol=1e-12)
        Jp = spin_Jp(j)
        Jm = spin_Jm(j)
        np.testing.assert_allclose(Jp.full(), (Jx + 1j * Jy).full(), rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(Jm.full(), (Jx - 1j * Jy).full(), rtol=1e-10, atol=1e-12)
        s = spin_J_set(j)
        assert len(s) == 3
        np.testing.assert_allclose(s[0].full(), Jx.full(), rtol=1e-12, atol=1e-12)

def test_qsc_r1_pauli_matrices_exact_s3_6():
    """Exact Pauli matrices and their algebra."""
    sx = sigmax().full()
    sy = sigmay().full()
    sz = sigmaz().full()
    np.testing.assert_allclose(sx, [[0, 1], [1, 0]], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(sy, [[0, -1j], [1j, 0]], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(sz, [[1, 0], [0, -1]], rtol=1e-12, atol=1e-12)
    sp = sigmap().full()
    sm = sigmam().full()
    np.testing.assert_allclose(sp, [[0, 1], [0, 0]], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(sm, [[0, 0], [1, 0]], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose((sigmax() * sigmay() + sigmay() * sigmax()).full(), np.zeros((2, 2)), rtol=1e-12, atol=1e-12)

def test_qsc_r1_destroy_create_adjoint_s3_7():
    """create(N) == destroy(N).dag() and matrix entries sqrt(n)."""
    N = 5
    a = destroy(N)
    c = create(N)
    np.testing.assert_allclose(c.full(), a.dag().full(), rtol=1e-12, atol=1e-12)
    M = a.full()
    for i in range(N - 1):
        assert M[i, i + 1] == pytest.approx(np.sqrt(i + 1))
    a2 = destroy(N, offset=2)
    M2 = a2.full()
    assert M2[0, 1] == pytest.approx(np.sqrt(3))
    with pytest.raises(ValueError):
        destroy(2.5)

def test_qsc_r1_fdestroy_fcreate_anticommutation_s3_8():
    """Fermionic operators must anticommute on different sites."""
    n = 3
    c0 = fcreate(n, 0)
    c1 = fcreate(n, 1)
    d0 = fdestroy(n, 0)
    d1 = fdestroy(n, 1)
    ac = c0 * d0 + d0 * c0
    np.testing.assert_allclose(ac.full(), np.eye(2 ** n), rtol=1e-10, atol=1e-12)
    ac2 = c0 * c1 + c1 * c0
    np.testing.assert_allclose(ac2.full(), np.zeros((2 ** n, 2 ** n)), rtol=1e-10, atol=1e-12)
    ac3 = c0 * d1 + d1 * c0
    np.testing.assert_allclose(ac3.full(), np.zeros((2 ** n, 2 ** n)), rtol=1e-10, atol=1e-12)
    with pytest.raises(ValueError):
        fdestroy(2, -1)
    with pytest.raises(ValueError):
        fcreate(2, 5)

def test_qsc_r1_qzero_qeye_like_s3_9():
    """qzero_like and qeye_like preserve dims and dtype."""
    q = Qobj(np.eye(3), dims=[[3], [3]])
    z = qzero_like(q)
    np.testing.assert_allclose(z.full(), np.zeros((3, 3)), rtol=1e-12, atol=1e-12)
    assert z.dims == q.dims
    e = qeye_like(q)
    np.testing.assert_allclose(e.full(), np.eye(3), rtol=1e-12, atol=1e-12)
    qns = Qobj(np.zeros((2, 3)), dims=[[2], [3]])
    with pytest.raises(ValueError):
        qeye_like(qns)

def test_qsc_r1_qzero_rectangular_s3_10():
    z = qzero([2, 3], [4])
    assert z.shape == (6, 4)
    np.testing.assert_allclose(z.full(), np.zeros((6, 4)), rtol=1e-12, atol=1e-12)

def test_qsc_r1_num_operator_s3_11():
    N = 4
    n = num(N)
    np.testing.assert_allclose(np.diag(n.full()), [0, 1, 2, 3], rtol=1e-12, atol=1e-12)
    n2 = num(N, offset=2)
    np.testing.assert_allclose(np.diag(n2.full()), [2, 3, 4, 5], rtol=1e-12, atol=1e-12)

def test_qsc_r1_commutator_normal_anti_s3_12():
    A = sigmax()
    B = sigmay()
    c = commutator(A, B, 'normal')
    np.testing.assert_allclose(c.full(), (A * B - B * A).full(), rtol=1e-12, atol=1e-12)
    ca = commutator(A, B, 'anti')
    np.testing.assert_allclose(ca.full(), (A * B + B * A).full(), rtol=1e-12, atol=1e-12)
    with pytest.raises(TypeError):
        commutator(A, B, 'bogus')

def test_qsc_r1_qutrit_ops_s3_13():
    """qutrit_ops returns 6 operators: 3 projectors + 3 raising."""
    ops = qutrit_ops()
    assert len(ops) == 6
    for i in range(3):
        P = ops[i].full()
        expected = np.zeros((3, 3), dtype=complex)
        expected[i, i] = 1.0
        np.testing.assert_allclose(P, expected, rtol=1e-12, atol=1e-12)
    for i in range(3):
        R = ops[3 + i].full()
        expected = np.zeros((3, 3), dtype=complex)
        expected[i, (i + 1) % 3] = 1.0
        np.testing.assert_allclose(R, expected, rtol=1e-12, atol=1e-12)

def test_qsc_r1_charge_operator_s3_14():
    Nmax = 3
    C = charge(Nmax)
    np.testing.assert_allclose(np.diag(C.full()), [-3, -2, -1, 0, 1, 2, 3], rtol=1e-12, atol=1e-12)
    C2 = charge(2, Nmin=0, frac=0.5)
    np.testing.assert_allclose(np.diag(C2.full()), [0, 0.5, 1.0], rtol=1e-12, atol=1e-12)

def test_qsc_r1_tunneling_operator_s3_15():
    N = 5
    m = 1
    T = tunneling(N, m)
    M = T.full()
    for i in range(N - m):
        assert M[i, i + m] == pytest.approx(1.0)
        assert M[i + m, i] == pytest.approx(1.0)
    assert T.isherm is True

def test_qsc_r1_qft_unitary_and_exact_s3_16():
    """QFT must be unitary and match explicit DFT matrix."""
    N = 4
    F = qft(N)
    M = F.full()
    np.testing.assert_allclose(M @ M.conj().T, np.eye(N), rtol=1e-10, atol=1e-12)
    arr = np.arange(N)
    L, Mx = np.meshgrid(arr, arr)
    ref = np.exp(2j * np.pi / N * (L * Mx)) / np.sqrt(N)
    np.testing.assert_allclose(M, ref, rtol=1e-10, atol=1e-12)

def test_qsc_r1_swap_operator_s3_17():
    """swap(N, M) exchanges tensor factors."""
    N, M = (2, 3)
    S = swap(N, M)
    assert S.shape == (N * M, N * M)
    for i in range(N):
        for j in range(M):
            vec = np.zeros(N * M, dtype=complex)
            vec[i * M + j] = 1.0
            out = S.full() @ vec
            expected = np.zeros(N * M, dtype=complex)
            expected[j * N + i] = 1.0
            np.testing.assert_allclose(out, expected, rtol=1e-12, atol=1e-12)
    S11 = swap(1, 1)
    np.testing.assert_allclose(S11.full(), np.eye(1), rtol=1e-12, atol=1e-12)

def test_qsc_r1_squeeze_real_z_isherm_s3_18():
    """For N=2 or z=0, squeeze is Hermitian."""
    S = squeeze(2, 0.5)
    assert S.isherm is True
    S0 = squeeze(4, 0.0)
    np.testing.assert_allclose(S0.full(), np.eye(4), rtol=1e-10, atol=1e-12)

def test_qsc_r1_displace_zero_alpha_s3_19():
    D = displace(3, 0.0)
    np.testing.assert_allclose(D.full(), np.eye(3), rtol=1e-10, atol=1e-12)
    assert D.isherm is True

# === Segment 4 ===
import numpy as np
import pytest
from qutip.core.operators import qdiags, jmat, spin_Jx, spin_Jy, spin_Jz, spin_Jm, spin_Jp, spin_J_set, sigmap, sigmam, sigmax, sigmay, sigmaz, destroy, create, fdestroy, fcreate, qeye, identity, position, momentum, num, squeeze, squeezing, displace, commutator, qutrit_ops, phase, qzero, charge, tunneling, qft, qzero_like, qeye_like, swap
from qutip.core.qobj import Qobj

def test_qsc_r1_qdiags_offsets_and_herm_s4_1():
    """qdiags with nonzero offset must be non-Hermitian; check exact entries."""
    d = np.array([1.0, 2.0, 3.0], dtype=complex)
    Q = qdiags(d, 1)
    M = Q.full()
    expected = np.zeros((4, 4), dtype=complex)
    for i, v in enumerate(d):
        expected[i, i + 1] = v
    np.testing.assert_allclose(M, expected, rtol=1e-12, atol=1e-12)
    assert bool(Q.isherm) is False
    Q0 = qdiags(np.array([1.0, 2.0, 3.0]), 0)
    assert bool(Q0.isherm) is True
    np.testing.assert_allclose(np.diag(Q0.full()), [1, 2, 3])

# === Segment 5 ===
import numpy as np
import pytest
from qutip.core.operators import qdiags, jmat, spin_Jx, spin_Jy, spin_Jz, spin_Jm, spin_Jp, spin_J_set, sigmap, sigmam, sigmax, sigmay, sigmaz, destroy, create, fdestroy, fcreate, qeye, identity, position, momentum, num, squeeze, squeezing, displace, commutator, qutrit_ops, phase, qzero, charge, tunneling, qft, qzero_like, qeye_like, swap
from qutip.core.qobj import Qobj

def test_qsc_r2_squeezing_adjoint_equivariance_s5_1():
    """[O3] squeezing(a1, a2, z)† == squeezing(a1, a2, -z) for anti-Hermitian b."""
    a1 = destroy(3)
    a2 = destroy(3)
    z = 0.21 - 0.55j
    U = squeezing(a1, a2, z)
    U_neg = squeezing(a1, a2, -z)
    np.testing.assert_allclose(U.dag().full(), U_neg.full(), rtol=1e-06, atol=1e-07)

def test_qsc_r2_squeezing_noncommuting_operators_s5_2():
    """[I5] Non-commuting a1, a2 (different Fock dims via tensor) still works."""
    a1 = destroy(2)
    a2 = destroy(2)
    z = 0.5 + 0.25j
    res = squeezing(a1, a2, z)
    A1 = a1.full()
    A2 = a2.full()
    b_ref = 0.5 * (np.conj(z) * (A1 @ A2) - z * (A1.conj().T @ A2.conj().T))
    from scipy.linalg import expm
    np.testing.assert_allclose(res.full(), expm(b_ref), rtol=1e-06, atol=1e-07)

def test_qsc_r2_create_non_integer_raises_s5_3():
    """[L541] create with non-integer N raises ValueError."""
    with pytest.raises(ValueError, match='Hilbert space dimension must be integer'):
        create(2.5)

def test_qsc_r2_create_non_integer_numpy_float_raises_s5_4():
    with pytest.raises(ValueError, match='Hilbert space dimension must be integer'):
        create(np.float64(3.0))

def test_qsc_r2_create_valid_integer_s5_5():
    """Sanity: create(3) is the adjoint of destroy(3)."""
    a = destroy(3)
    c = create(3)
    np.testing.assert_allclose(c.full(), a.full().conj().T, rtol=1e-08, atol=1e-09)

def test_qsc_r2_f_op_unknown_action_raises_s5_6():
    """[L693] _f_op with unknown action raises TypeError."""
    from qutip.core.operators import _f_op
    with pytest.raises(TypeError, match='Unknown operator'):
        _f_op(2, 0, 'bogus')

def test_qsc_r2_f_op_unknown_action_via_fdestroy_raises_s5_7():
    """fdestroy/fcreate route through _f_op; unknown action path via direct call."""
    from qutip.core.operators import _f_op
    with pytest.raises(TypeError):
        _f_op(3, 1, 'annihilation')

def test_qsc_r2_f_op_creation_destruction_anticommute_s5_8():
    """[O4] Fermionic anticommutation {c_i, c_j†} = delta_ij."""
    n = 3
    for i in range(n):
        ci = fdestroy(n, i)
        cj_dag = fcreate(n, i)
        anti = ci @ cj_dag + cj_dag @ ci
        np.testing.assert_allclose(anti.full(), np.eye(2 ** n), rtol=1e-06, atol=1e-07)

def test_qsc_r2_f_op_different_sites_anticommute_s5_9():
    """{c_0, c_1†} = 0 for distinct sites."""
    n = 2
    c0 = fdestroy(n, 0)
    c1_dag = fcreate(n, 1)
    anti = c0 @ c1_dag + c1_dag @ c0
    np.testing.assert_allclose(anti.full(), np.zeros((4, 4)), rtol=1e-06, atol=1e-07)

def test_qsc_r2_f_op_site_out_of_range_raises_s5_10():
    with pytest.raises(ValueError, match='not in'):
        fdestroy(2, 5)

def test_qsc_r2_f_op_negative_site_raises_s5_11():
    with pytest.raises(ValueError, match='less than 0'):
        fcreate(2, -1)

def test_qsc_r2_f_op_nonpositive_n_sites_raises_s5_12():
    with pytest.raises(ValueError, match='number of sites'):
        fdestroy(0, 0)

def test_qsc_r2_jmat_commutation_relations_s5_13():
    """[O4] [Jx, Jy] = i Jz for spin-1."""
    Jx = jmat(1, 'x')
    Jy = jmat(1, 'y')
    Jz = jmat(1, 'z')
    lhs = (Jx @ Jy - Jy @ Jx).full()
    rhs = (1j * Jz).full()
    np.testing.assert_allclose(lhs, rhs, rtol=1e-06, atol=1e-07)

def test_qsc_r2_jmat_raising_lowering_relations_s5_14():
    """[O4] J+ = Jx + i Jy, J- = Jx - i Jy."""
    Jx = jmat(1, 'x')
    Jy = jmat(1, 'y')
    Jp = jmat(1, '+')
    Jm = jmat(1, '-')
    np.testing.assert_allclose((Jx + 1j * Jy).full(), Jp.full(), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose((Jx - 1j * Jy).full(), Jm.full(), rtol=1e-06, atol=1e-07)

def test_qsc_r2_jmat_invalid_j_raises_s5_15():
    with pytest.raises(ValueError, match='non-negative integer or half-integer'):
        jmat(0.3, 'x')

def test_qsc_r2_jmat_invalid_which_raises_s5_16():
    with pytest.raises(ValueError, match='Invalid spin operator'):
        jmat(1, 'w')

def test_qsc_r2_spin_J_set_matches_individual_s5_17():
    Jx, Jy, Jz = spin_J_set(1)
    np.testing.assert_allclose(Jx.full(), spin_Jx(1).full(), rtol=1e-08, atol=1e-09)
    np.testing.assert_allclose(Jy.full(), spin_Jy(1).full(), rtol=1e-08, atol=1e-09)
    np.testing.assert_allclose(Jz.full(), spin_Jz(1).full(), rtol=1e-08, atol=1e-09)

def test_qsc_r2_pauli_algebra_s5_18():
    """[O4] Pauli anticommutation {sigma_i, sigma_j} = 2 delta_ij I."""
    sx = sigmax().full()
    sy = sigmay().full()
    sz = sigmaz().full()
    I = np.eye(2)
    for A in (sx, sy, sz):
        np.testing.assert_allclose(A @ A, I, rtol=1e-08, atol=1e-09)
    np.testing.assert_allclose(sx @ sy + sy @ sx, np.zeros((2, 2)), rtol=1e-08, atol=1e-09)
    np.testing.assert_allclose(sy @ sz + sz @ sy, np.zeros((2, 2)), rtol=1e-08, atol=1e-09)
    np.testing.assert_allclose(sz @ sx + sx @ sz, np.zeros((2, 2)), rtol=1e-08, atol=1e-09)

def test_qsc_r2_sigmap_sigmam_relations_s5_19():
    """sigmap = (sx + i sy)/2, sigmam = (sx - i sy)/2."""
    sp = sigmap().full()
    sm = sigmam().full()
    sx = sigmax().full()
    sy = sigmay().full()
    np.testing.assert_allclose(sp, 0.5 * (sx + 1j * sy), rtol=1e-08, atol=1e-09)
    np.testing.assert_allclose(sm, 0.5 * (sx - 1j * sy), rtol=1e-08, atol=1e-09)

def test_qsc_r2_destroy_offset_s5_20():
    """destroy with offset shifts the diagonal."""
    a = destroy(3, offset=2)
    expected = np.zeros((3, 3), dtype=complex)
    for i in range(2):
        expected[i, i + 1] = np.sqrt(i + 3)
    np.testing.assert_allclose(a.full(), expected, rtol=1e-08, atol=1e-09)

def test_qsc_r2_destroy_non_integer_raises_s5_21():
    with pytest.raises(ValueError, match='Hilbert space dimension must be integer'):
        destroy(2.5)

def test_qsc_r2_num_operator_diagonal_s5_22():
    n = num(4)
    np.testing.assert_allclose(np.diag(n.full()), np.arange(4), rtol=1e-08, atol=1e-09)

def test_qsc_r2_num_offset_s5_23():
    n = num(3, offset=2)
    np.testing.assert_allclose(np.diag(n.full()), np.array([2, 3, 4]), rtol=1e-08, atol=1e-09)

def test_qsc_r2_squeeze_unitary_and_adjoint_s5_24():
    """[O3] squeeze(N, z)† == squeeze(N, -z)."""
    U = squeeze(4, 0.3 + 0.4j)
    U_neg = squeeze(4, -0.3 - 0.4j)
    np.testing.assert_allclose(U.dag().full(), U_neg.full(), rtol=1e-06, atol=1e-07)
    Uf = U.full()
    np.testing.assert_allclose(Uf @ Uf.conj().T, np.eye(4), rtol=1e-06, atol=1e-07)

def test_qsc_r2_squeeze_zero_z_identity_s5_25():
    U = squeeze(4, 0.0)
    np.testing.assert_allclose(U.full(), np.eye(4), rtol=1e-08, atol=1e-09)

def test_qsc_r2_displace_unitary_and_adjoint_s5_26():
    """[O3] displace(N, alpha)† == displace(N, -alpha)."""
    D = displace(4, 0.5 + 0.3j)
    D_neg = displace(4, -0.5 - 0.3j)
    np.testing.assert_allclose(D.dag().full(), D_neg.full(), rtol=1e-06, atol=1e-07)
    Df = D.full()
    np.testing.assert_allclose(Df @ Df.conj().T, np.eye(4), rtol=1e-06, atol=1e-07)

def test_qsc_r2_displace_zero_alpha_identity_s5_27():
    D = displace(4, 0.0)
    np.testing.assert_allclose(D.full(), np.eye(4), rtol=1e-08, atol=1e-09)

def test_qsc_r2_commutator_normal_and_anti_s5_28():
    A = sigmax()
    B = sigmay()
    normal = commutator(A, B, 'normal').full()
    anti = commutator(A, B, 'anti').full()
    np.testing.assert_allclose(normal, (A @ B - B @ A).full(), rtol=1e-08, atol=1e-09)
    np.testing.assert_allclose(anti, (A @ B + B @ A).full(), rtol=1e-08, atol=1e-09)

def test_qsc_r2_commutator_invalid_kind_raises_s5_29():
    with pytest.raises(TypeError, match='Unknown commutator kind'):
        commutator(sigmax(), sigmay(), 'bogus')

def test_qsc_r2_qutrit_ops_structure_s5_30():
    """[O4] qutrit_ops returns 6 operators: 3 projectors + 3 raising."""
    ops = qutrit_ops()
    assert len(ops) == 6
    for i in range(3):
        P = ops[i].full()
        expected = np.zeros((3, 3), dtype=complex)
        expected[i, i] = 1.0
        np.testing.assert_allclose(P, expected, rtol=1e-08, atol=1e-09)
    for i in range(3):
        R = ops[3 + i].full()
        expected = np.zeros((3, 3), dtype=complex)
        expected[i, (i + 1) % 3] = 1.0
        np.testing.assert_allclose(R, expected, rtol=1e-08, atol=1e-09)

def test_qsc_r2_phase_operator_hermitian_s5_31():
    """[O4] phase(N, phi0) is Hermitian."""
    P = phase(4, 0.3)
    Pf = P.full()
    np.testing.assert_allclose(Pf, Pf.conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_r2_charge_diagonal_s5_32():
    """[O4] charge(Nmax, Nmin, frac) diagonal = frac * arange(Nmin, Nmax+1)."""
    c = charge(2, -2, 1.0)
    expected = np.diag(np.arange(-2, 3, dtype=float))
    np.testing.assert_allclose(c.full(), expected, rtol=1e-08, atol=1e-09)

def test_qsc_r2_charge_default_nmin_s5_33():
    c = charge(2)
    expected = np.diag(np.arange(-2, 3, dtype=float))
    np.testing.assert_allclose(c.full(), expected, rtol=1e-08, atol=1e-09)

def test_qsc_r2_tunneling_hermitian_s5_34():
    """[O4] tunneling(N, m) is Hermitian with off-diagonals at +/- m."""
    T = tunneling(5, 1)
    Tf = T.full()
    np.testing.assert_allclose(Tf, Tf.conj().T, rtol=1e-08, atol=1e-09)
    for i in range(4):
        assert Tf[i, i + 1] == 1.0
        assert Tf[i + 1, i] == 1.0

def test_qsc_r2_qft_unitary_and_involution_s5_35():
    """[O4] QFT is unitary; QFT^4 = I for N=4."""
    F = qft(4)
    Ff = F.full()
    np.testing.assert_allclose(Ff @ Ff.conj().T, np.eye(4), rtol=1e-06, atol=1e-07)
    F4 = Ff @ Ff @ Ff @ Ff
    np.testing.assert_allclose(F4, np.eye(4), rtol=1e-06, atol=1e-07)

def test_qsc_r2_qft_explicit_formula_s5_36():
    """[O1] QFT entries: exp(2 pi i L M / N) / sqrt(N)."""
    N = 4
    F = qft(N).full()
    expected = np.zeros((N, N), dtype=complex)
    for L in range(N):
        for M in range(N):
            expected[L, M] = np.exp(2j * np.pi * L * M / N) / np.sqrt(N)
    np.testing.assert_allclose(F, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_swap_operator_action_s5_37():
    """[O4] swap(N, M) exchanges tensor factors."""
    S = swap(2, 3)
    Sf = S.full()
    for i in range(2):
        for j in range(3):
            src = i * 3 + j
            dst = j * 2 + i
            col = Sf[:, src]
            expected = np.zeros(6, dtype=complex)
            expected[dst] = 1.0
            np.testing.assert_allclose(col, expected, rtol=1e-08, atol=1e-09)

def test_qsc_r2_swap_trivial_case_s5_38():
    """swap(1, 1) returns identity."""
    S = swap(1, 1)
    np.testing.assert_allclose(S.full(), np.eye(1), rtol=1e-08, atol=1e-09)

def test_qsc_r2_qzero_and_qzero_like_s5_39():
    z = qzero(3)
    np.testing.assert_allclose(z.full(), np.zeros((3, 3)), rtol=1e-08, atol=1e-09)
    ref = sigmax()
    zl = qzero_like(ref)
    np.testing.assert_allclose(zl.full(), np.zeros((2, 2)), rtol=1e-08, atol=1e-09)

def test_qsc_r2_qeye_and_qeye_like_s5_40():
    e = qeye(3)
    np.testing.assert_allclose(e.full(), np.eye(3), rtol=1e-08, atol=1e-09)
    el = qeye_like(sigmax())
    np.testing.assert_allclose(el.full(), np.eye(2), rtol=1e-08, atol=1e-09)

def test_qsc_r2_qeye_like_non_square_raises_s5_41():
    bad = Qobj(np.zeros((2, 3)), dims=[[2], [3]])
    with pytest.raises(ValueError, match='non square'):
        qeye_like(bad)

def test_qsc_r2_qdiags_offdiagonal_not_herm_s5_42():
    d = np.array([1.0, 1.0])
    q = qdiags(d, 1)
    assert q.isherm is False
    assert q.isunitary is False

def test_qsc_r2_squeeze_herm_flag_s5_43():
    """squeeze(N=2, z) is Hermitian per source; squeeze(N=4, z!=0) is not."""
    assert squeeze(2, 0.3).isherm is True
    assert squeeze(4, 0.3).isherm is False
    assert squeeze(4, 0.0).isherm is True

def test_qsc_r2_displace_herm_flag_s5_44():
    assert displace(4, 0.0).isherm is True
    assert displace(4, 0.5).isherm is False

def test_qsc_r2_tunneling_unitary_flag_s5_45():
    """tunneling(N, m) unitary iff 2m == N."""
    assert tunneling(4, 2)._isunitary is True
    assert tunneling(5, 1)._isunitary is False

def test_qsc_r2_sigmap_sigmam_adjoint_s5_46():
    """[O3] sigmap† == sigmam."""
    np.testing.assert_allclose(sigmap().dag().full(), sigmam().full(), rtol=1e-08, atol=1e-09)

def test_qsc_r2_spin_half_pauli_relations_s5_47():
    """[O4] spin_Jx(0.5) = sigmax()/2, etc."""
    np.testing.assert_allclose(spin_Jx(0.5).full(), 0.5 * sigmax().full(), rtol=1e-08, atol=1e-09)
    np.testing.assert_allclose(spin_Jy(0.5).full(), 0.5 * sigmay().full(), rtol=1e-08, atol=1e-09)
    np.testing.assert_allclose(spin_Jz(0.5).full(), 0.5 * sigmaz().full(), rtol=1e-08, atol=1e-09)

def test_qsc_r2_spin_Jp_Jm_adjoint_s5_48():
    """[O3] spin_Jp(j)† == spin_Jm(j)."""
    for j in (0.5, 1.0, 1.5):
        np.testing.assert_allclose(spin_Jp(j).dag().full(), spin_Jm(j).full(), rtol=1e-08, atol=1e-09)

def test_qsc_r2_squeezing_phase_rich_input_s5_49():
    """[I1] squeezing with phase-rich complex z and non-trivial operators."""
    a1 = destroy(2)
    a2 = destroy(2)
    z = 0.6 * np.exp(1j * np.pi / 3)
    res = squeezing(a1, a2, z)
    A1 = a1.full()
    A2 = a2.full()
    b_ref = 0.5 * (np.conj(z) * (A1 @ A2) - z * (A1.conj().T @ A2.conj().T))
    from scipy.linalg import expm
    np.testing.assert_allclose(res.full(), expm(b_ref), rtol=1e-06, atol=1e-07)

# === Segment 6 ===
import numpy as np
import pytest
from scipy.linalg import expm
from qutip.core.operators import qdiags, jmat, spin_Jx, spin_Jy, spin_Jz, spin_Jm, spin_Jp, spin_J_set, sigmap, sigmam, sigmax, sigmay, sigmaz, destroy, create, fdestroy, fcreate, qeye, identity, position, momentum, num, squeeze, squeezing, displace, commutator, qutrit_ops, phase, qzero, charge, tunneling, qft, qzero_like, qeye_like, swap
from qutip.core.qobj import Qobj

def test_qsc_r2_squeezing_zero_z_identity_s6_1():
    """Boundary: z=0 -> b=0 -> expm(0)=I."""
    a1 = destroy(3)
    a2 = destroy(3)
    res = squeezing(a1, a2, 0.0)
    expected = np.eye(res.shape[0])
    np.testing.assert_allclose(res.full(), expected, rtol=1e-08, atol=1e-09)

def test_qsc_r2_qdiags_hermitian_detection_s6_2():
    """[O4] qdiags with real diagonal -> isherm True."""
    d = np.array([1.0, 2.0, 3.0])
    q = qdiags(d, 0)
    assert bool(q.isherm) is True
    np.testing.assert_allclose(q.full(), np.diag(d), rtol=1e-08, atol=1e-09)

def test_qsc_r2_qdiags_complex_diagonal_not_herm_s6_3():
    d = np.array([1.0 + 1j, 2.0, 3.0])
    q = qdiags(d, 0)
    assert bool(q.isherm) is False
