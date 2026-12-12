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

def test_fceg_r1_jmat_commutation_and_ladder_s3_1():
    j = 1.5
    Jx = jmat(j, 'x')
    Jy = jmat(j, 'y')
    Jz = jmat(j, 'z')
    Jp = jmat(j, '+')
    Jm = jmat(j, '-')
    comm = Jx @ Jy - Jy @ Jx
    np.testing.assert_allclose(comm.full(), (1j * Jz).full(), rtol=1e-09, atol=1e-10)
    np.testing.assert_allclose(Jp.full(), (Jx + 1j * Jy).full(), rtol=1e-09, atol=1e-10)
    np.testing.assert_allclose(Jm.full(), (Jx - 1j * Jy).full(), rtol=1e-09, atol=1e-10)
    np.testing.assert_allclose(Jp.dag().full(), Jm.full(), rtol=1e-09, atol=1e-10)
    J2 = Jx @ Jx + Jy @ Jy + Jz @ Jz
    d = int(2 * j + 1)
    np.testing.assert_allclose(J2.full(), j * (j + 1) * np.eye(d), rtol=1e-09, atol=1e-10)

def test_fceg_r1_spin_set_consistency_s3_2():
    j = 1.0
    Jx, Jy, Jz = spin_J_set(j)
    np.testing.assert_allclose(Jx.full(), spin_Jx(j).full(), rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(Jy.full(), spin_Jy(j).full(), rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(Jz.full(), spin_Jz(j).full(), rtol=1e-12, atol=1e-13)
    assert np.allclose(np.imag(Jx.full()), 0, atol=1e-12)
    assert np.allclose(np.imag(Jz.full()), 0, atol=1e-12)
    assert np.max(np.abs(np.imag(Jy.full()))) > 0.1

def test_fceg_r1_qft_unitary_and_involution_s3_3():
    N = 4
    F = qft(N)
    Fm = F.full()
    np.testing.assert_allclose(Fm @ Fm.conj().T, np.eye(N), rtol=1e-10, atol=1e-11)
    F4 = Fm @ Fm @ Fm @ Fm
    np.testing.assert_allclose(F4, np.eye(N), rtol=1e-10, atol=1e-11)
    arr = np.arange(N)
    L, M = np.meshgrid(arr, arr)
    expected = np.exp(2j * np.pi / N * (L * M)) / np.sqrt(N)
    np.testing.assert_allclose(Fm, expected, rtol=1e-10, atol=1e-11)

def test_fceg_r1_swap_and_qeye_like_s3_4():
    N, M = (2, 3)
    S = swap(N, M)
    for i in range(N):
        for j in range(M):
            vec = np.zeros(N * M, dtype=complex)
            vec[i * M + j] = 1.0
            out = S.full() @ vec
            expected = np.zeros(N * M, dtype=complex)
            expected[j * N + i] = 1.0
            np.testing.assert_allclose(out, expected, rtol=1e-12, atol=1e-13)
    ref = Qobj(np.eye(3), dims=[[3], [3]])
    eye = qeye_like(ref)
    np.testing.assert_allclose(eye.full(), np.eye(3), rtol=1e-12, atol=1e-13)
    assert eye.dims == ref.dims
    z = qzero_like(ref)
    np.testing.assert_allclose(z.full(), np.zeros((3, 3)), rtol=1e-12, atol=1e-13)

def test_fceg_r1_invalid_preconditions_s3_5():
    with pytest.raises(ValueError):
        jmat(0.3, 'x')
    with pytest.raises(ValueError):
        destroy(2.5)
    with pytest.raises(ValueError):
        fdestroy(2, -1)
    with pytest.raises(ValueError):
        fcreate(2, -1)
    with pytest.raises(ValueError):
        qeye_like(Qobj(np.zeros((2, 3)), dims=[[2], [3]]))
    with pytest.raises(TypeError):
        commutator(sigmax(), sigmay(), kind='bogus')

# === Segment 4 ===
import numpy as np
import pytest
from qutip.core.operators import qdiags, jmat, spin_Jx, spin_Jy, spin_Jz, spin_Jm, spin_Jp, spin_J_set, sigmap, sigmam, sigmax, sigmay, sigmaz, destroy, create, fdestroy, fcreate, qeye, identity, position, momentum, num, squeeze, squeezing, displace, commutator, qutrit_ops, phase, qzero, charge, tunneling, qft, qzero_like, qeye_like, swap
from qutip.core.qobj import Qobj

def test_fceg_r1_pauli_algebra_s4_1():
    sx = sigmax().full()
    sy = sigmay().full()
    sz = sigmaz().full()
    I2 = np.eye(2, dtype=complex)
    np.testing.assert_allclose(sx @ sx, I2, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(sy @ sy, I2, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(sz @ sz, I2, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(sx @ sy, 1j * sz, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(sy @ sz, 1j * sx, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(sz @ sx, 1j * sy, rtol=1e-12, atol=1e-13)
    sp = sigmap().full()
    sm = sigmam().full()
    np.testing.assert_allclose(sp, (sx + 1j * sy) / 2, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(sm, (sx - 1j * sy) / 2, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(sp @ sm, np.diag([1, 0]).astype(complex), rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(sm @ sp, np.diag([0, 1]).astype(complex), rtol=1e-12, atol=1e-13)

def test_fceg_r1_qdiags_offsets_and_herm_s4_2():
    d = np.array([1.0, 2.0, 3.0], dtype=complex)
    Q = qdiags(d, 1)
    expected = np.zeros((4, 4), dtype=complex)
    for i, v in enumerate(d):
        expected[i, i + 1] = v
    np.testing.assert_allclose(Q.full(), expected, rtol=1e-12, atol=1e-13)
    assert bool(Q.isherm) is False
    Q0 = qdiags(np.array([1.0, 2.0, 3.0]), 0)
    assert bool(Q0.isherm) is True
    np.testing.assert_allclose(Q0.full(), np.diag([1.0, 2.0, 3.0]), rtol=1e-12, atol=1e-13)

# === Segment 5 ===
import numpy as np
import pytest
from qutip.core.operators import qdiags, jmat, spin_Jx, spin_Jy, spin_Jz, spin_Jm, spin_Jp, spin_J_set, sigmap, sigmam, sigmax, sigmay, sigmaz, destroy, create, fdestroy, fcreate, qeye, identity, position, momentum, num, squeeze, squeezing, displace, commutator, qutrit_ops, phase, qzero, charge, tunneling, qft, qzero_like, qeye_like, swap
from qutip.core.qobj import Qobj

def test_fceg_r2_jmat_differential_against_explicit_construction_s5_1():
    for j in (0.5, 1.0, 1.5):
        N = int(2 * j + 1)
        m = np.arange(j, -j - 1, -1, dtype=complex)
        jp = np.zeros((N, N), dtype=complex)
        for k in range(N - 1):
            jp[k, k + 1] = np.sqrt(j * (j + 1) - m[k + 1] * (m[k + 1] + 1))
        jm = jp.conj().T
        jx_ref = 0.5 * (jp + jm)
        jy_ref = -0.5j * (jp - jm)
        jz_ref = np.diag(m)
        np.testing.assert_allclose(jmat(j, 'x').full(), jx_ref, atol=1e-12)
        np.testing.assert_allclose(jmat(j, 'y').full(), jy_ref, atol=1e-12)
        np.testing.assert_allclose(jmat(j, 'z').full(), jz_ref, atol=1e-12)
        np.testing.assert_allclose(jmat(j, '+').full(), jp, atol=1e-12)
        np.testing.assert_allclose(jmat(j, '-').full(), jm, atol=1e-12)

def test_fceg_r2_spin_commutator_algebra_s5_2():
    for j in (0.5, 1.0, 1.5, 2.0):
        Jx, Jy, Jz = (spin_Jx(j), spin_Jy(j), spin_Jz(j))
        lhs = (Jx @ Jy - Jy @ Jx).full()
        rhs = (1j * Jz).full()
        np.testing.assert_allclose(lhs, rhs, atol=1e-12)
        np.testing.assert_allclose(spin_Jp(j).full(), (Jx + 1j * Jy).full(), atol=1e-12)
        np.testing.assert_allclose(spin_Jm(j).full(), (Jx - 1j * Jy).full(), atol=1e-12)

def test_fceg_r2_spin_J_set_matches_individual_s5_3():
    for j in (0.5, 1.0, 1.5):
        Jx, Jy, Jz = spin_J_set(j)
        np.testing.assert_allclose(Jx.full(), spin_Jx(j).full(), atol=1e-12)
        np.testing.assert_allclose(Jy.full(), spin_Jy(j).full(), atol=1e-12)
        np.testing.assert_allclose(Jz.full(), spin_Jz(j).full(), atol=1e-12)

def test_fceg_r2_qft_unitarity_and_inverse_s5_4():
    for N in (2, 3, 4):
        F = qft(N)
        Fd = F.full()
        np.testing.assert_allclose(Fd @ Fd.conj().T, np.eye(N), atol=1e-12)
        np.testing.assert_allclose(Fd.conj().T @ Fd, np.eye(N), atol=1e-12)
    F4 = qft(4).full()
    np.testing.assert_allclose(F4 @ F4 @ F4 @ F4, np.eye(4), atol=1e-12)

def test_fceg_r2_swap_and_qeye_like_contracts_s5_5():
    S = swap(2, 3)
    assert S.shape == (6, 6)
    Sd = S.full()
    np.testing.assert_allclose(Sd @ Sd.conj().T, np.eye(6), atol=1e-12)
    np.testing.assert_allclose(swap(1, 1).full(), qeye([1, 1]).full(), atol=1e-12)
    nonsq = Qobj(np.zeros((2, 3)), dims=[[2], [3]])
    with pytest.raises(ValueError):
        qeye_like(nonsq)
    z = qzero_like(nonsq)
    assert z.shape == (2, 3)
    np.testing.assert_allclose(z.full(), np.zeros((2, 3)), atol=1e-12)

def test_fceg_r2_documented_exceptions_s5_6():
    with pytest.raises(ValueError):
        jmat(0.3, 'x')
    with pytest.raises(ValueError):
        jmat(-0.5, 'x')
    with pytest.raises(ValueError):
        destroy(2.5)
    with pytest.raises(ValueError):
        create(2.5)
    with pytest.raises(ValueError):
        fdestroy(2, -1)
    with pytest.raises(ValueError):
        fcreate(2, -1)
    with pytest.raises(ValueError):
        fdestroy(2, 5)
    with pytest.raises(TypeError):
        commutator(sigmax(), sigmay(), kind='bogus')

# === Segment 6 ===
import numpy as np
import pytest
from qutip.core.operators import qdiags, jmat, spin_Jx, spin_Jy, spin_Jz, spin_Jm, spin_Jp, spin_J_set, sigmap, sigmam, sigmax, sigmay, sigmaz, destroy, create, fdestroy, fcreate, qeye, identity, position, momentum, num, squeeze, squeezing, displace, commutator, qutrit_ops, phase, qzero, charge, tunneling, qft, qzero_like, qeye_like, swap
from qutip.core.qobj import Qobj

def test_fceg_r2_pauli_anticommutation_and_products_s6_1():
    I2 = np.eye(2, dtype=complex)
    sx, sy, sz = (sigmax().full(), sigmay().full(), sigmaz().full())
    np.testing.assert_allclose(sx @ sx, I2, atol=1e-12)
    np.testing.assert_allclose(sy @ sy, I2, atol=1e-12)
    np.testing.assert_allclose(sz @ sz, I2, atol=1e-12)
    np.testing.assert_allclose(sx @ sy + sy @ sx, np.zeros((2, 2)), atol=1e-12)
    np.testing.assert_allclose(sx @ sy, 1j * sz, atol=1e-12)
    np.testing.assert_allclose(sy @ sz, 1j * sx, atol=1e-12)
    np.testing.assert_allclose(sz @ sx, 1j * sy, atol=1e-12)
    sp, sm = (sigmap().full(), sigmam().full())
    np.testing.assert_allclose(sp, 0.5 * (sx + 1j * sy), atol=1e-12)
    np.testing.assert_allclose(sm, 0.5 * (sx - 1j * sy), atol=1e-12)
    np.testing.assert_allclose(sp @ sm, np.diag([1, 0]).astype(complex), atol=1e-12)

def test_fceg_r2_qdiags_offsets_and_hermiticity_s6_2():
    d = np.array([1.0, 2.0, 3.0])
    op0 = qdiags(d, 0)
    np.testing.assert_allclose(op0.full(), np.diag(d), atol=1e-12)
    assert bool(op0.isherm) is True
    op1 = qdiags(np.array([1.0, 2.0]), 1, shape=(3, 3))
    expected = np.zeros((3, 3), dtype=complex)
    expected[0, 1] = 1.0
    expected[1, 2] = 2.0
    np.testing.assert_allclose(op1.full(), expected, atol=1e-12)
    assert bool(op1.isherm) is False
    opc = qdiags(np.array([1j, 2j, 3j]), 0)
    assert bool(opc.isherm) is False
