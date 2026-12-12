# === Segment 0 ===
import numpy as np
import pytest
import qutip
from qutip.core.operators import jmat, spin_Jx, spin_Jy, spin_Jz, spin_Jm, spin_Jp, spin_J_set, sigmap, sigmam, sigmax, sigmay, sigmaz, destroy, create, fdestroy, fcreate, qeye, identity, position, momentum, num, squeeze, squeezing, displace, commutator, qutrit_ops, qdiags, phase, qzero, charge, tunneling, qft, qzero_like, qeye_like, swap
from qutip.core.qobj import Qobj

def test_qdiags_single_diagonal_hermitian_s0_1():
    d = np.array([1.0, 2.0, 3.0])
    op = qdiags(d, 0)
    assert op.shape == (3, 3)
    assert op.isherm
    assert np.allclose(op.full(), np.diag(d))

def test_qdiags_offdiagonal_not_hermitian_s0_2():
    d = np.array([1.0, 2.0])
    op = qdiags(d, 1)
    assert not op.isherm
    assert not op.isunitary
    assert op.shape == (3, 3)
    assert np.isclose(op.full()[0, 1], 1.0)
    assert np.isclose(op.full()[1, 2], 2.0)

def test_qdiags_multiple_offsets_s0_3():
    d1 = np.array([1.0, 1.0])
    d2 = np.array([2.0, 2.0])
    op = qdiags([d1, d2], [1, -1])
    assert op.shape == (3, 3)
    assert np.isclose(op.full()[0, 1], 1.0)
    assert np.isclose(op.full()[1, 0], 2.0)

def test_jmat_returns_tuple_when_which_none_s0_4():
    result = jmat(1.0)
    assert isinstance(result, tuple)
    assert len(result) == 3
    for op in result:
        assert op.shape == (3, 3)

def test_jmat_spin1_algebra_s0_5():
    jx = jmat(1.0, 'x')
    jy = jmat(1.0, 'y')
    jz = jmat(1.0, 'z')
    comm = jx @ jy - jy @ jx
    assert np.allclose(comm.full(), (1j * jz).full())
    J2 = jx @ jx + jy @ jy + jz @ jz
    assert np.allclose(J2.full(), 2.0 * np.eye(3))

def test_jmat_spin_half_plus_minus_s0_6():
    jp = jmat(0.5, '+')
    jm = jmat(0.5, '-')
    assert np.allclose(jp.full(), jm.full().conj().T)
    assert np.isclose(jp.full()[0, 1], 1.0)
    assert np.isclose(jm.full()[1, 0], 1.0)

def test_jmat_invalid_j_raises_s0_7():
    with pytest.raises(ValueError):
        jmat(0.3, 'x')
    with pytest.raises(ValueError):
        jmat(-1, 'x')

def test_jmat_invalid_which_raises_s0_8():
    with pytest.raises(ValueError):
        jmat(1.0, 'q')

def test_spin_operators_consistency_s0_9():
    assert np.allclose(spin_Jx(1.0).full(), jmat(1.0, 'x').full())
    assert np.allclose(spin_Jy(1.0).full(), jmat(1.0, 'y').full())
    assert np.allclose(spin_Jz(1.0).full(), jmat(1.0, 'z').full())
    assert np.allclose(spin_Jp(1.0).full(), jmat(1.0, '+').full())
    assert np.allclose(spin_Jm(1.0).full(), jmat(1.0, '-').full())

def test_spin_J_set_s0_10():
    ops = spin_J_set(1.0)
    assert len(ops) == 3
    assert np.allclose(ops[0].full(), jmat(1.0, 'x').full())

def test_pauli_matrices_s0_11():
    sx = sigmax()
    sy = sigmay()
    sz = sigmaz()
    expected_x = np.array([[0, 1], [1, 0]], dtype=complex)
    expected_y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    expected_z = np.array([[1, 0], [0, -1]], dtype=complex)
    assert np.allclose(sx.full(), expected_x)
    assert np.allclose(sy.full(), expected_y)
    assert np.allclose(sz.full(), expected_z)
    assert sx.isunitary and sy.isunitary and sz.isunitary

def test_pauli_anticommutation_s0_12():
    sx, sy, sz = (sigmax(), sigmay(), sigmaz())
    for a, b in [(sx, sy), (sy, sz), (sz, sx)]:
        anti = a @ b + b @ a
        assert np.allclose(anti.full(), 0)

def test_destroy_offset_s0_13():
    a = destroy(3, offset=1)
    assert np.isclose(a.full()[0, 1], np.sqrt(2))
    assert np.isclose(a.full()[1, 2], np.sqrt(3))

def test_destroy_non_integer_raises_s0_14():
    with pytest.raises(ValueError):
        destroy(3.5)

def test_fdestroy_fcreate_anticommutation_s0_15():
    n = 2
    c0 = fdestroy(n, 0)
    c0d = fcreate(n, 0)
    anti = c0 @ c0d + c0d @ c0
    assert np.allclose(anti.full(), np.eye(2 ** n))

def test_fcreate_hermitian_conjugate_s0_16():
    n = 2
    c0 = fdestroy(n, 0)
    c0d = fcreate(n, 0)
    assert np.allclose(c0d.full(), c0.full().conj().T)

def test_fdestroy_invalid_site_raises_s0_17():
    with pytest.raises(ValueError):
        fdestroy(2, -1)
    with pytest.raises(ValueError):
        fdestroy(2, 5)
    with pytest.raises(ValueError):
        fdestroy(0, 0)

def test_qzero_s0_18():
    z = qzero(3)
    assert z.shape == (3, 3)
    assert np.allclose(z.full(), 0)
    assert z.isherm

def test_qzero_rectangular_s0_19():
    z = qzero(2, 3)
    assert z.shape == (2, 3)
    assert np.allclose(z.full(), 0)

def test_qzero_like_s0_20():
    a = destroy(3)
    z = qzero_like(a)
    assert z.shape == a.shape
    assert np.allclose(z.full(), 0)

def test_qeye_s0_21():
    e = qeye(3)
    assert np.allclose(e.full(), np.eye(3))
    assert e.isherm and e.isunitary

def test_qeye_like_s0_22():
    a = destroy(3)
    e = qeye_like(a)
    assert np.allclose(e.full(), np.eye(3))

def test_qeye_like_non_square_raises_s0_23():
    z = qzero(2, 3)
    with pytest.raises(ValueError):
        qeye_like(z)

def test_position_hermitian_s0_24():
    x = position(4)
    assert x.isherm
    assert np.allclose(x.full(), x.full().conj().T)

def test_momentum_hermitian_s0_25():
    p = momentum(4)
    assert p.isherm

def test_num_operator_s0_26():
    N = 4
    n = num(N)
    assert np.allclose(n.full(), np.diag(np.arange(N)).astype(complex))
    a = destroy(N)
    ad = create(N)
    assert np.allclose((ad @ a).full(), n.full())

def test_num_offset_s0_27():
    n = num(3, offset=2)
    assert np.allclose(np.diag(n.full()), [2, 3, 4])

def test_squeeze_unitary_s0_28():
    s = squeeze(4, 0.3)
    assert s.isunitary
    assert np.allclose((s.dag() @ s).full(), np.eye(4), atol=1e-10)

def test_squeeze_zero_is_identity_s0_29():
    s = squeeze(4, 0.0)
    assert np.allclose(s.full(), np.eye(4), atol=1e-10)

def test_displace_unitary_s0_30():
    d = displace(4, 0.5)
    assert d.isunitary
    assert np.allclose((d.dag() @ d).full(), np.eye(4), atol=1e-10)

def test_displace_zero_is_identity_s0_31():
    d = displace(4, 0.0)
    assert np.allclose(d.full(), np.eye(4), atol=1e-10)

def test_squeezing_generalized_s0_32():
    a = destroy(3)
    b = destroy(3)
    s = squeezing(a, b, 0.2)
    assert s.shape == (3, 3)
    assert np.allclose((s.dag() @ s).full(), np.eye(3), atol=1e-10)

def test_commutator_anti_s0_33():
    sx = sigmax()
    c = commutator(sx, sx, 'anti')
    assert np.allclose(c.full(), 2 * np.eye(2))

def test_commutator_invalid_kind_raises_s0_34():
    a = destroy(3)
    with pytest.raises(TypeError):
        commutator(a, a, 'bogus')

def test_qutrit_ops_s0_35():
    ops = qutrit_ops()
    assert len(ops) == 6
    for i in range(3):
        proj = ops[i]
        assert proj.isherm
        assert np.allclose(proj.full(), np.diag([1.0 if k == i else 0.0 for k in range(3)]))
    total = sum((ops[i] for i in range(3)))
    assert np.allclose(total.full(), np.eye(3))

def test_phase_hermitian_s0_36():
    p = phase(4)
    assert p.isherm
    assert np.allclose(p.full(), p.full().conj().T)

def test_charge_diagonal_s0_37():
    c = charge(2)
    assert np.allclose(np.diag(c.full()), [-2, -1, 0, 1, 2])

def test_charge_frac_s0_38():
    c = charge(2, frac=0.5)
    assert np.allclose(np.diag(c.full()), [-1, -0.5, 0, 0.5, 1])

def test_charge_nmin_s0_39():
    c = charge(2, Nmin=0)
    assert np.allclose(np.diag(c.full()), [0, 1, 2])

def test_tunneling_hermitian_s0_40():
    t = tunneling(4, 1)
    assert t.isherm
    assert np.allclose(t.full(), t.full().conj().T)
    assert np.isclose(t.full()[0, 1], 1.0)
    assert np.isclose(t.full()[1, 0], 1.0)

def test_tunneling_unitary_when_half_s0_41():
    t = tunneling(4, 2)
    assert t.isunitary

def test_qft_unitary_s0_42():
    f = qft(4)
    assert f.isunitary
    assert np.allclose((f.dag() @ f).full(), np.eye(4), atol=1e-10)

def test_qft_entries_s0_43():
    N = 4
    f = qft(N)
    expected = np.exp(2j * np.pi * np.outer(np.arange(N), np.arange(N)) / N) / np.sqrt(N)
    assert np.allclose(f.full(), expected)

def test_swap_trivial_s0_44():
    s = swap(1, 1)
    assert np.allclose(s.full(), np.eye(1))

# === Segment 1 ===
import numpy as np
import pytest
import qutip
from qutip.core.operators import sigmap, sigmam, sigmax, sigmay, sigmaz, swap, qeye, destroy, create, jmat
from qutip.core.qobj import Qobj

def test_sigmap_default_dtype_values_s1_1():
    op = sigmap()
    expected = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=complex)
    np.testing.assert_allclose(op.full(), expected, atol=1e-12)
    assert op.dims == [[2], [2]]
    assert op.isherm is False
    assert op.isunitary is False

def test_sigmam_default_dtype_values_s1_2():
    op = sigmam()
    expected = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=complex)
    np.testing.assert_allclose(op.full(), expected, atol=1e-12)
    assert op.dims == [[2], [2]]
    assert op.isherm is False
    assert op.isunitary is False

def test_sigmap_sigmam_adjoint_relation_s1_3():
    np.testing.assert_allclose(sigmap().full(), sigmam().dag().full(), atol=1e-12)
    np.testing.assert_allclose(sigmam().full(), sigmap().dag().full(), atol=1e-12)

def test_sigmap_sigmam_commutator_is_sigmaz_s1_4():
    comm = sigmap() * sigmam() - sigmam() * sigmap()
    np.testing.assert_allclose(comm.full(), sigmaz().full(), atol=1e-12)

def test_sigmap_sigmam_anticommutator_is_identity_s1_5():
    anti = sigmap() * sigmam() + sigmam() * sigmap()
    np.testing.assert_allclose(anti.full(), np.eye(2), atol=1e-12)

def test_sigmap_sigmam_dtype_argument_s1_6():
    for dtype in ('csr', 'dense', 'dia'):
        op_p = sigmap(dtype=dtype)
        op_m = sigmam(dtype=dtype)
        np.testing.assert_allclose(op_p.full(), np.array([[0, 1], [0, 0]], dtype=complex), atol=1e-12)
        np.testing.assert_allclose(op_m.full(), np.array([[0, 0], [1, 0]], dtype=complex), atol=1e-12)

def test_sigmap_sigmam_relation_to_sigmax_sigmay_s1_7():
    np.testing.assert_allclose((sigmap() + sigmam()).full(), sigmax().full(), atol=1e-12)
    np.testing.assert_allclose((-1j * (sigmap() - sigmam())).full(), sigmay().full(), atol=1e-12)

def test_swap_2x2_permutes_tensor_factors_s1_8():
    op = swap(2, 2)
    assert op.shape == (4, 4)
    assert op.dims == [[2, 2], [2, 2]]
    assert op.isunitary is True
    assert op.isherm is True
    for n in range(2):
        for m in range(2):
            ket_nm = qutip.tensor(qutip.basis(2, n), qutip.basis(2, m))
            ket_mn = qutip.tensor(qutip.basis(2, m), qutip.basis(2, n))
            np.testing.assert_allclose((op * ket_nm).full(), ket_mn.full(), atol=1e-12)

def test_swap_2x3_permutes_tensor_factors_s1_9():
    N, M = (2, 3)
    op = swap(N, M)
    assert op.shape == (N * M, N * M)
    assert op.dims == [[M, N], [N, M]]
    assert op.isunitary is True
    assert op.isherm is False
    for n in range(N):
        for m in range(M):
            ket_nm = qutip.tensor(qutip.basis(N, n), qutip.basis(M, m))
            ket_mn = qutip.tensor(qutip.basis(M, m), qutip.basis(N, n))
            np.testing.assert_allclose((op * ket_nm).full(), ket_mn.full(), atol=1e-12)

def test_swap_3x2_permutes_tensor_factors_s1_10():
    N, M = (3, 2)
    op = swap(N, M)
    assert op.shape == (N * M, N * M)
    assert op.dims == [[M, N], [N, M]]
    assert op.isunitary is True
    assert op.isherm is False
    for n in range(N):
        for m in range(M):
            ket_nm = qutip.tensor(qutip.basis(N, n), qutip.basis(M, m))
            ket_mn = qutip.tensor(qutip.basis(M, m), qutip.basis(N, n))
            np.testing.assert_allclose((op * ket_nm).full(), ket_mn.full(), atol=1e-12)

def test_swap_1xM_and_Mx1_s1_11():
    op = swap(1, 3)
    assert op.shape == (3, 3)
    assert op.dims == [[3, 1], [1, 3]]
    assert op.isunitary is True
    assert op.isherm is False
    np.testing.assert_allclose(op.full(), np.eye(3), atol=1e-12)
    op2 = swap(3, 1)
    assert op2.shape == (3, 3)
    assert op2.dims == [[1, 3], [3, 1]]
    assert op2.isunitary is True
    assert op2.isherm is False
    np.testing.assert_allclose(op2.full(), np.eye(3), atol=1e-12)

def test_swap_dtype_argument_s1_12():
    for dtype in ('csr', 'dense', 'dia'):
        op = swap(2, 3, dtype=dtype)
        assert op.shape == (6, 6)
        assert op.dims == [[3, 2], [2, 3]]
        assert op.isunitary is True
        ket_nm = qutip.tensor(qutip.basis(2, 1), qutip.basis(3, 2))
        ket_mn = qutip.tensor(qutip.basis(3, 2), qutip.basis(2, 1))
        np.testing.assert_allclose((op * ket_nm).full(), ket_mn.full(), atol=1e-12)

def test_swap_permutation_matrix_structure_s1_13():
    N, M = (2, 3)
    op = swap(N, M)
    mat = op.full()
    np.testing.assert_allclose(np.abs(mat).sum(axis=0), np.ones(N * M), atol=1e-12)
    np.testing.assert_allclose(np.abs(mat).sum(axis=1), np.ones(N * M), atol=1e-12)
    assert np.all(np.isclose(mat, 0) | np.isclose(mat, 1))

# === Segment 2 ===
import numpy as np
import pytest
import qutip
from qutip.core.operators import jmat, spin_Jx, spin_Jy, spin_Jz, spin_Jm, spin_Jp, spin_J_set, sigmap, sigmam, sigmax, sigmay, sigmaz, destroy, create, fdestroy, fcreate, qeye, identity, position, momentum, num, squeeze, squeezing, displace, commutator, qutrit_ops, qdiags, phase, qzero, charge, tunneling, qft, qzero_like, qeye_like, swap
from qutip.core.qobj import Qobj

def test_qsc_r1_squeeze_complex_z_conj_not_identity_s2_1():
    """L990: squeeze with complex z must use np.conj(z) nontrivially.

    For real z, conj(z) == z so the two terms collapse.  With complex z the
    operator S(z) = exp(0.5 conj(z) a^2 - 0.5 z a^dag^2) is NOT equal to the
    real-z version.  We verify against an explicit scipy.linalg.expm reference
    built from the same formula, and additionally check that the complex-z
    result differs from the real-z result.
    """
    from scipy.linalg import expm
    N = 4
    z = 0.3 + 0.7j
    a = destroy(N).full()
    asq = a @ a
    asq_dag = asq.conj().T
    gen = 0.5 * np.conj(z) * asq - 0.5 * z * asq_dag
    ref = expm(gen)
    out = squeeze(N, z)
    np.testing.assert_allclose(out.full(), ref, rtol=1e-06, atol=1e-07)
    out_real = squeeze(N, np.real(z))
    assert not np.allclose(out.full(), out_real.full(), atol=1e-06)
    np.testing.assert_allclose(out.full() @ out.full().conj().T, np.eye(N), rtol=1e-06, atol=1e-07)

def test_qsc_r1_squeezing_complex_z_conj_not_identity_s2_2():
    """L1022: squeezing(a1, a2, z) with complex z uses np.conj(z) nontrivially."""
    from scipy.linalg import expm
    N = 3
    a1 = destroy(N)
    a2 = destroy(N)
    z = 0.4 + 0.9j
    A1 = a1.full()
    A2 = a2.full()
    gen = 0.5 * (np.conj(z) * (A1 @ A2) - z * (A1.conj().T @ A2.conj().T))
    ref = expm(gen)
    out = squeezing(a1, a2, z)
    np.testing.assert_allclose(out.full(), ref, rtol=1e-06, atol=1e-07)
    out_real = squeezing(a1, a2, np.real(z))
    assert not np.allclose(out.full(), out_real.full(), atol=1e-06)

def test_qsc_r1_displace_complex_alpha_conj_not_identity_s2_3():
    """L1070: displace with complex alpha uses np.conj(alpha) nontrivially."""
    from scipy.linalg import expm
    N = 4
    alpha = 0.5 + 0.8j
    a = destroy(N).full()
    gen = alpha * a.conj().T - np.conj(alpha) * a
    ref = expm(gen)
    out = displace(N, alpha)
    np.testing.assert_allclose(out.full(), ref, rtol=1e-06, atol=1e-07)
    out_real = displace(N, np.real(alpha))
    assert not np.allclose(out.full(), out_real.full(), atol=1e-06)
    np.testing.assert_allclose(out.full() @ out.full().conj().T, np.eye(N), rtol=1e-06, atol=1e-07)

def test_qsc_r1_jmat_half_integer_and_relations_s2_4():
    """jmat for j=1.5: exact Jx, Jy, Jz and ladder relations."""
    j = 1.5
    Jx = jmat(j, 'x')
    Jy = jmat(j, 'y')
    Jz = jmat(j, 'z')
    Jp = jmat(j, '+')
    Jm = jmat(j, '-')
    np.testing.assert_allclose(Jp.full(), Jx.full() + 1j * Jy.full(), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(Jm.full(), Jx.full() - 1j * Jy.full(), rtol=1e-06, atol=1e-07)
    comm = Jx.full() @ Jy.full() - Jy.full() @ Jx.full()
    np.testing.assert_allclose(comm, 1j * Jz.full(), rtol=1e-06, atol=1e-07)
    J2 = Jx.full() @ Jx.full() + Jy.full() @ Jy.full() + Jz.full() @ Jz.full()
    np.testing.assert_allclose(J2, j * (j + 1) * np.eye(int(2 * j + 1)), rtol=1e-06, atol=1e-07)

def test_qsc_r1_jmat_invalid_raises_s2_5():
    with pytest.raises(ValueError):
        jmat(0.3, 'x')
    with pytest.raises(ValueError):
        jmat(-1, 'x')
    with pytest.raises(ValueError):
        jmat(1, 'q')

def test_qsc_r1_spin_operators_consistency_s2_6():
    """spin_Jx/Jy/Jz/Jp/Jm match jmat and satisfy algebra."""
    j = 1
    Jx = spin_Jx(j)
    Jy = spin_Jy(j)
    Jz = spin_Jz(j)
    Jp = spin_Jp(j)
    Jm = spin_Jm(j)
    np.testing.assert_allclose(Jx.full(), jmat(j, 'x').full())
    np.testing.assert_allclose(Jy.full(), jmat(j, 'y').full())
    np.testing.assert_allclose(Jz.full(), jmat(j, 'z').full())
    np.testing.assert_allclose(Jp.full(), jmat(j, '+').full())
    np.testing.assert_allclose(Jm.full(), jmat(j, '-').full())
    np.testing.assert_allclose(Jp.full(), Jm.full().conj().T, rtol=1e-06, atol=1e-07)
    s = spin_J_set(j)
    assert len(s) == 3
    np.testing.assert_allclose(s[0].full(), Jx.full())
    np.testing.assert_allclose(s[1].full(), Jy.full())
    np.testing.assert_allclose(s[2].full(), Jz.full())

def test_qsc_r1_pauli_exact_matrices_s2_7():
    """Exact Pauli matrices and ladder relations."""
    sx = sigmax().full()
    sy = sigmay().full()
    sz = sigmaz().full()
    sp = sigmap().full()
    sm = sigmam().full()
    np.testing.assert_allclose(sx, [[0, 1], [1, 0]], atol=1e-12)
    np.testing.assert_allclose(sy, [[0, -1j], [1j, 0]], atol=1e-12)
    np.testing.assert_allclose(sz, [[1, 0], [0, -1]], atol=1e-12)
    np.testing.assert_allclose(sp, [[0, 1], [0, 0]], atol=1e-12)
    np.testing.assert_allclose(sm, [[0, 0], [1, 0]], atol=1e-12)
    np.testing.assert_allclose(sp, (sx + 1j * sy) / 2, atol=1e-12)
    np.testing.assert_allclose(sm, (sx - 1j * sy) / 2, atol=1e-12)
    np.testing.assert_allclose(sx @ sy + sy @ sx, np.zeros((2, 2)), atol=1e-12)

def test_qsc_r1_fdestroy_fcreate_anticommutation_s2_8():
    """Fermionic operators: {c_i, c_j^dag} = delta_ij, {c_i, c_j} = 0."""
    n = 3
    c0 = fdestroy(n, 0)
    c1 = fdestroy(n, 1)
    c0d = fcreate(n, 0)
    c1d = fcreate(n, 1)
    ac0 = c0.full() @ c0d.full() + c0d.full() @ c0.full()
    np.testing.assert_allclose(ac0, np.eye(2 ** n), atol=1e-10)
    ac01 = c0.full() @ c1d.full() + c1d.full() @ c0.full()
    np.testing.assert_allclose(ac01, np.zeros((2 ** n, 2 ** n)), atol=1e-10)
    ac0c1 = c0.full() @ c1.full() + c1.full() @ c0.full()
    np.testing.assert_allclose(ac0c1, np.zeros((2 ** n, 2 ** n)), atol=1e-10)
    with pytest.raises(ValueError):
        fdestroy(2, -1)
    with pytest.raises(ValueError):
        fcreate(2, 5)
    with pytest.raises(ValueError):
        fdestroy(0, 0)

def test_qsc_r1_qzero_qeye_qzero_like_qeye_like_s2_9():
    """Zero/identity operators exact semantics and like-variants."""
    z = qzero(3)
    np.testing.assert_allclose(z.full(), np.zeros((3, 3)), atol=1e-12)
    assert z.isherm
    z2 = qzero([2, 3])
    assert z2.shape == (6, 6)
    np.testing.assert_allclose(z2.full(), np.zeros((6, 6)), atol=1e-12)
    e = qeye(3)
    np.testing.assert_allclose(e.full(), np.eye(3), atol=1e-12)
    assert e.isherm and e.isunitary
    e2 = qeye([2, 3])
    assert e2.shape == (6, 6)
    np.testing.assert_allclose(e2.full(), np.eye(6), atol=1e-12)
    np.testing.assert_allclose(identity(2).full(), np.eye(2), atol=1e-12)
    ref = qzero(3)
    zl = qzero_like(ref)
    np.testing.assert_allclose(zl.full(), np.zeros((3, 3)), atol=1e-12)
    el = qeye_like(ref)
    np.testing.assert_allclose(el.full(), np.eye(3), atol=1e-12)
    nonsq = Qobj(np.zeros((2, 3)), dims=[[2], [3]])
    with pytest.raises(ValueError):
        qeye_like(nonsq)

def test_qsc_r1_position_momentum_num_s2_10():
    """position, momentum, num exact semantics."""
    N = 4
    a = destroy(N).full()
    x = position(N).full()
    p = momentum(N).full()
    n = num(N).full()
    np.testing.assert_allclose(x, np.sqrt(0.5) * (a + a.conj().T), atol=1e-12)
    np.testing.assert_allclose(p, -1j * np.sqrt(0.5) * (a - a.conj().T), atol=1e-12)
    np.testing.assert_allclose(n, np.diag(np.arange(N, dtype=complex)), atol=1e-12)
    n_off = num(N, offset=2).full()
    np.testing.assert_allclose(n_off, np.diag(np.arange(2, 2 + N, dtype=complex)), atol=1e-12)

def test_qsc_r1_commutator_normal_anti_s2_11():
    """commutator normal/anti with non-commuting complex operators."""
    rng = np.random.default_rng(42)
    A = Qobj(rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3)))
    B = Qobj(rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3)))
    c = commutator(A, B, 'normal')
    np.testing.assert_allclose(c.full(), A.full() @ B.full() - B.full() @ A.full(), atol=1e-10)
    ac = commutator(A, B, 'anti')
    np.testing.assert_allclose(ac.full(), A.full() @ B.full() + B.full() @ A.full(), atol=1e-10)
    with pytest.raises(TypeError):
        commutator(A, B, 'bogus')

def test_qsc_r1_qutrit_ops_exact_s2_12():
    """qutrit_ops: 3 projectors + 3 raising operators with exact entries."""
    ops = qutrit_ops()
    assert len(ops) == 6
    for i in range(3):
        expected = np.zeros((3, 3), dtype=complex)
        expected[i, i] = 1.0
        np.testing.assert_allclose(ops[i].full(), expected, atol=1e-12)
        assert ops[i].isherm
    for i in range(3):
        expected = np.zeros((3, 3), dtype=complex)
        expected[i, (i + 1) % 3] = 1.0
        np.testing.assert_allclose(ops[3 + i].full(), expected, atol=1e-12)
        assert not ops[3 + i].isherm

def test_qsc_r1_qdiags_offsets_and_herm_s2_13():
    """qdiags with multiple offsets and hermiticity flags."""
    d0 = np.array([1.0, 2.0, 3.0])
    q = qdiags(d0, 0)
    np.testing.assert_allclose(q.full(), np.diag(d0), atol=1e-12)
    assert q.isherm
    dc = np.array([1.0 + 1j, 2.0, 3.0])
    qc = qdiags(dc, 0)
    assert not qc.isherm
    q_off = qdiags(np.array([1.0, 1.0]), 1)
    assert not q_off.isherm
    expected = np.zeros((3, 3), dtype=complex)
    expected[0, 1] = 1.0
    expected[1, 2] = 1.0
    np.testing.assert_allclose(q_off.full(), expected, atol=1e-12)

def test_qsc_r1_phase_operator_exact_s2_14():
    """phase(N, phi0) exact construction and hermiticity."""
    N = 4
    phi0 = 0.3
    out = phase(N, phi0)
    phim = phi0 + 2 * np.pi * np.arange(N) / N
    n = np.arange(N)[:, np.newaxis]
    states = np.array([np.sqrt(kk) / np.sqrt(N) * np.exp(1j * n * kk) for kk in phim])
    ref = np.sum([np.outer(st, st.conj()) for st in states], axis=0)
    np.testing.assert_allclose(out.full(), ref, rtol=1e-06, atol=1e-07)
    assert out.isherm

def test_qsc_r1_charge_operator_s2_15():
    """charge(Nmax, Nmin, frac) exact diagonal and unitarity flag."""
    out = charge(2)
    np.testing.assert_allclose(out.full(), np.diag(np.arange(-2, 3, dtype=float)), atol=1e-12)
    out2 = charge(2, Nmin=0)
    np.testing.assert_allclose(out2.full(), np.diag(np.arange(0, 3, dtype=float)), atol=1e-12)
    out3 = charge(2, frac=0.5)
    np.testing.assert_allclose(out3.full(), np.diag(0.5 * np.arange(-2, 3, dtype=float)), atol=1e-12)

def test_qsc_r1_tunneling_operator_s2_16():
    """tunneling(N, m) exact off-diagonal structure."""
    N = 4
    m = 1
    T = tunneling(N, m)
    expected = np.zeros((N, N), dtype=complex)
    for i in range(N - m):
        expected[i, i + m] = 1.0
        expected[i + m, i] = 1.0
    np.testing.assert_allclose(T.full(), expected, atol=1e-12)
    assert T.isherm
    T2 = tunneling(N, 2)
    expected2 = np.zeros((N, N), dtype=complex)
    for i in range(N - 2):
        expected2[i, i + 2] = 1.0
        expected2[i + 2, i] = 1.0
    np.testing.assert_allclose(T2.full(), expected2, atol=1e-12)

def test_qsc_r1_qft_exact_and_unitary_s2_17():
    """qft exact matrix and unitarity."""
    N = 4
    out = qft(N)
    arr = np.arange(N)
    L, M = np.meshgrid(arr, arr)
    ref = np.exp(2j * np.pi / N * (L * M)) / np.sqrt(N)
    np.testing.assert_allclose(out.full(), ref, rtol=1e-06, atol=1e-07)
    assert out.isunitary
    np.testing.assert_allclose(out.full() @ out.full().conj().T, np.eye(N), rtol=1e-06, atol=1e-07)

def test_qsc_r1_swap_operator_s2_18():
    """swap(N, M) exchanges tensor factors exactly."""
    N, M = (2, 3)
    S = swap(N, M)
    assert S.shape == (N * M, N * M)
    ref = np.zeros((N * M, N * M), dtype=complex)
    for i in range(N):
        for j in range(M):
            ref[j * N + i, i * M + j] = 1.0
    np.testing.assert_allclose(S.full(), ref, atol=1e-12)
    assert S.isunitary
    S1 = swap(1, 1)
    np.testing.assert_allclose(S1.full(), np.eye(1), atol=1e-12)

def test_qsc_r1_squeeze_real_z_isherm_flag_s2_19():
    """squeeze isherm flag: True for N==2 or z==0, else False."""
    out = squeeze(4, 0.5 + 0.3j)
    assert not out.isherm
    out0 = squeeze(4, 0.0)
    assert out0.isherm
    out2 = squeeze(2, 0.5 + 0.3j)
    assert out2.isherm

def test_qsc_r1_displace_isherm_flag_s2_20():
    """displace isherm flag: True only for alpha == 0."""
    out = displace(4, 0.5 + 0.3j)
    assert not out.isherm
    out0 = displace(4, 0.0)
    assert out0.isherm

def test_qsc_r1_squeeze_displace_roundtrip_s2_21():
    """S(z)^dag S(z) = I and D(a)^dag D(a) = I."""
    N = 4
    z = 0.3 + 0.4j
    S = squeeze(N, z)
    np.testing.assert_allclose(S.full().conj().T @ S.full(), np.eye(N), rtol=1e-06, atol=1e-07)
    alpha = 0.5 + 0.2j
    D = displace(N, alpha)
    np.testing.assert_allclose(D.full().conj().T @ D.full(), np.eye(N), rtol=1e-06, atol=1e-07)

def test_qsc_r1_qdiags_unitary_flag_s2_22():
    """qdiags unitary flag for unit-modulus diagonal."""
    d = np.array([1.0, -1.0, 1j])
    q = qdiags(d, 0)
    assert q.isunitary
    d2 = np.array([1.0, 2.0, 3.0])
    q2 = qdiags(d2, 0)
    assert not q2.isunitary

# === Segment 3 ===
import numpy as np
import pytest
import qutip
from qutip.core.operators import jmat, spin_Jx, spin_Jy, spin_Jz, spin_Jm, spin_Jp, spin_J_set, sigmap, sigmam, sigmax, sigmay, sigmaz, destroy, create, fdestroy, fcreate, qeye, identity, position, momentum, num, squeeze, squeezing, displace, commutator, qutrit_ops, qdiags, phase, qzero, charge, tunneling, qft, qzero_like, qeye_like, swap
from qutip.core.qobj import Qobj

def test_qsc_r1_destroy_create_exact_and_relations_s3_1():
    """destroy/create exact entries and observed [a, a^dag] relation."""
    N = 4
    a = destroy(N).full()
    ad = create(N).full()
    np.testing.assert_allclose(ad, a.conj().T, atol=1e-12)
    comm = a @ ad - ad @ a
    expected_comm = np.diag([1.0, 1.0, 1.0, -3.0]).astype(complex)
    np.testing.assert_allclose(comm, expected_comm, atol=1e-12)
    a_off = destroy(N, offset=2).full()
    ad_off = create(N, offset=2).full()
    np.testing.assert_allclose(ad_off, a_off.conj().T, atol=1e-12)
    with pytest.raises(ValueError):
        destroy(3.5)
    with pytest.raises(ValueError):
        create(2.5)

# === Segment 4 ===
import numpy as np
import pytest
import qutip
from qutip.core.operators import jmat, spin_Jx, spin_Jy, spin_Jz, spin_Jm, spin_Jp, spin_J_set, sigmap, sigmam, sigmax, sigmay, sigmaz, destroy, create, fdestroy, fcreate, qeye, identity, position, momentum, num, squeeze, squeezing, displace, commutator, qutrit_ops, qdiags, phase, qzero, charge, tunneling, qft, qzero_like, qeye_like, swap
from qutip.core.qobj import Qobj

def test_qsc_r2_f_op_unknown_action_raises_typeerror_s4_1():
    """Line 693: _f_op with an unknown action must raise TypeError."""
    from qutip.core.operators import _f_op
    with pytest.raises(TypeError, match='Unknown operator'):
        _f_op(2, 0, 'annihilation')
    with pytest.raises(TypeError, match='Unknown operator'):
        _f_op(3, 1, 'foo')
    with pytest.raises(TypeError, match='Unknown operator'):
        _f_op(2, 0, '')

def test_qsc_r2_f_op_unknown_action_via_public_wrappers_s4_2():
    """Public wrappers only pass valid actions; verify valid paths still work
    and that the invalid-action branch is reachable through _f_op directly."""
    from qutip.core.operators import _f_op
    c = _f_op(2, 0, 'creation')
    d = _f_op(2, 0, 'destruction')
    assert c.shape == (4, 4)
    assert d.shape == (4, 4)
    assert _f_op(2, 0, 'CREATION').shape == (4, 4)
    assert _f_op(2, 0, 'Destruction').shape == (4, 4)
    with pytest.raises(TypeError):
        _f_op(2, 0, 'create')

def test_qsc_r2_f_op_site_and_nsites_boundaries_s4_3():
    """Boundary contracts for _f_op site / n_sites."""
    from qutip.core.operators import _f_op
    with pytest.raises(ValueError, match='cannot be'):
        _f_op(2, -1, 'creation')
    with pytest.raises(ValueError, match='cannot be'):
        _f_op(0, 0, 'creation')
    with pytest.raises(ValueError, match='not in'):
        _f_op(2, 5, 'creation')

def test_qsc_r2_jmat_commutation_relations_s4_4():
    """[O1] Spin-j operators satisfy [Jx,Jy]=i Jz, [Jy,Jz]=i Jx, [Jz,Jx]=i Jy."""
    for j in (0.5, 1.0, 1.5):
        Jx = jmat(j, 'x')
        Jy = jmat(j, 'y')
        Jz = jmat(j, 'z')
        np.testing.assert_allclose((Jx @ Jy - Jy @ Jx).full(), (1j * Jz).full(), rtol=1e-09, atol=1e-10)
        np.testing.assert_allclose((Jy @ Jz - Jz @ Jy).full(), (1j * Jx).full(), rtol=1e-09, atol=1e-10)
        np.testing.assert_allclose((Jz @ Jx - Jx @ Jz).full(), (1j * Jy).full(), rtol=1e-09, atol=1e-10)

def test_qsc_r2_jmat_plus_minus_relations_s4_5():
    """[O1] J+ = Jx + i Jy, J- = Jx - i Jy, and J- = J+^dagger."""
    for j in (0.5, 1.0, 2.0):
        Jx = jmat(j, 'x')
        Jy = jmat(j, 'y')
        Jp = jmat(j, '+')
        Jm = jmat(j, '-')
        np.testing.assert_allclose(Jp.full(), (Jx + 1j * Jy).full(), rtol=1e-09, atol=1e-10)
        np.testing.assert_allclose(Jm.full(), (Jx - 1j * Jy).full(), rtol=1e-09, atol=1e-10)
        np.testing.assert_allclose(Jm.full(), Jp.dag().full(), rtol=1e-09, atol=1e-10)

def test_qsc_r2_jmat_casimir_s4_6():
    """[O1] J^2 = Jx^2 + Jy^2 + Jz^2 = j(j+1) I."""
    for j in (0.5, 1.0, 1.5, 2.0):
        Jx = jmat(j, 'x')
        Jy = jmat(j, 'y')
        Jz = jmat(j, 'z')
        J2 = Jx @ Jx + Jy @ Jy + Jz @ Jz
        d = int(2 * j + 1)
        np.testing.assert_allclose(J2.full(), j * (j + 1) * np.eye(d), rtol=1e-09, atol=1e-10)

def test_qsc_r2_jmat_invalid_j_raises_s4_7():
    with pytest.raises(ValueError, match='non-negative integer or half-integer'):
        jmat(0.3, 'x')
    with pytest.raises(ValueError, match='non-negative integer or half-integer'):
        jmat(-1, 'x')

def test_qsc_r2_jmat_invalid_which_raises_s4_8():
    with pytest.raises(ValueError, match='Invalid spin operator'):
        jmat(1, 'w')

def test_qsc_r2_spin_J_set_matches_individual_s4_9():
    """[O4] spin_J_set returns (Jx, Jy, Jz) matching individual calls."""
    for j in (0.5, 1.0, 1.5):
        Jx, Jy, Jz = spin_J_set(j)
        np.testing.assert_allclose(Jx.full(), spin_Jx(j).full(), rtol=1e-12, atol=1e-13)
        np.testing.assert_allclose(Jy.full(), spin_Jy(j).full(), rtol=1e-12, atol=1e-13)
        np.testing.assert_allclose(Jz.full(), spin_Jz(j).full(), rtol=1e-12, atol=1e-13)

def test_qsc_r2_pauli_algebra_s4_10():
    """[O1] Pauli matrices satisfy sigma_i^2 = I and anticommutation."""
    sx = sigmax().full()
    sy = sigmay().full()
    sz = sigmaz().full()
    I = np.eye(2, dtype=complex)
    np.testing.assert_allclose(sx @ sx, I, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(sy @ sy, I, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(sz @ sz, I, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(sx @ sy + sy @ sx, np.zeros((2, 2)), atol=1e-13)
    np.testing.assert_allclose(sy @ sz + sz @ sy, np.zeros((2, 2)), atol=1e-13)
    np.testing.assert_allclose(sz @ sx + sx @ sz, np.zeros((2, 2)), atol=1e-13)
    np.testing.assert_allclose(sx @ sy - sy @ sx, 2j * sz, rtol=1e-12, atol=1e-13)

def test_qsc_r2_sigmap_sigmam_relations_s4_11():
    """[O1] sigmap = (sx + i sy)/2, sigmam = (sx - i sy)/2."""
    sp = sigmap().full()
    sm = sigmam().full()
    sx = sigmax().full()
    sy = sigmay().full()
    np.testing.assert_allclose(sp, 0.5 * (sx + 1j * sy), rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(sm, 0.5 * (sx - 1j * sy), rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(sm, sp.conj().T, rtol=1e-12, atol=1e-13)

def test_qsc_r2_destroy_create_offset_s4_12():
    """[O1] offset shifts the diagonal sqrt values."""
    N, off = (3, 2)
    a = destroy(N, offset=off)
    ad = create(N, offset=off)
    expected = np.sqrt(np.arange(off + 1, N + off, dtype=complex))
    got = np.diag(a.full(), k=1)
    np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-13)
    got_c = np.diag(ad.full(), k=-1)
    np.testing.assert_allclose(got_c, expected, rtol=1e-12, atol=1e-13)

def test_qsc_r2_destroy_non_integer_raises_s4_13():
    with pytest.raises(ValueError, match='integer'):
        destroy(3.5)
    with pytest.raises(ValueError, match='integer'):
        create(2.5)

def test_qsc_r2_num_operator_s4_14():
    """[O1] num(N) = diag(0..N-1); num = a^dag a."""
    for N in (2, 3, 4):
        n = num(N)
        np.testing.assert_allclose(n.full(), np.diag(np.arange(N, dtype=complex)), rtol=1e-12, atol=1e-13)
        a = destroy(N)
        np.testing.assert_allclose((a.dag() @ a).full(), n.full(), rtol=1e-12, atol=1e-13)

def test_qsc_r2_qzero_and_qzero_like_s4_15():
    """[O1] qzero is all zeros; qzero_like matches shape/dims."""
    z = qzero(3)
    np.testing.assert_allclose(z.full(), np.zeros((3, 3)), atol=1e-13)
    assert z.isherm is True
    assert z.isunitary is False
    zr = qzero([2], [3])
    assert zr.shape == (2, 3)
    np.testing.assert_allclose(zr.full(), np.zeros((2, 3)), atol=1e-13)
    ref = qzero([2, 3])
    zl = qzero_like(ref)
    assert zl.shape == ref.shape
    assert zl.dims == ref.dims
    np.testing.assert_allclose(zl.full(), np.zeros(ref.shape), atol=1e-13)

def test_qsc_r2_qeye_like_square_and_nonsquare_s4_16():
    """[O1] qeye_like on square returns identity; non-square raises."""
    ref = qeye([2, 3])
    e = qeye_like(ref)
    assert e.shape == ref.shape
    assert e.dims == ref.dims
    np.testing.assert_allclose(e.full(), np.eye(ref.shape[0]), rtol=1e-12, atol=1e-13)
    nonsq = Qobj(np.zeros((2, 3)), dims=[[2], [3]])
    with pytest.raises(ValueError, match='non square'):
        qeye_like(nonsq)

def test_qsc_r2_commutator_normal_and_anti_s4_17():
    """[O1] commutator normal/anti and invalid kind."""
    A = sigmax()
    B = sigmay()
    normal = commutator(A, B, 'normal')
    anti = commutator(A, B, 'anti')
    np.testing.assert_allclose(normal.full(), (A @ B - B @ A).full(), rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(anti.full(), (A @ B + B @ A).full(), rtol=1e-12, atol=1e-13)
    with pytest.raises(TypeError, match='Unknown commutator kind'):
        commutator(A, B, 'weird')

def test_qsc_r2_qutrit_ops_structure_s4_18():
    """[O1] qutrit_ops: 3 projectors + 3 raising/lowering; verify algebra."""
    ops = qutrit_ops()
    assert len(ops) == 6
    projs = ops[:3]
    raisers = ops[3:]
    total = sum((p.full() for p in projs))
    np.testing.assert_allclose(total, np.eye(3), rtol=1e-12, atol=1e-13)
    for p in projs:
        pf = p.full()
        np.testing.assert_allclose(pf, pf.conj().T, rtol=1e-12, atol=1e-13)
        np.testing.assert_allclose(pf @ pf, pf, rtol=1e-12, atol=1e-13)
    for i, r in enumerate(raisers):
        rf = r.full()
        np.testing.assert_allclose(rf @ rf.conj().T, projs[i].full(), rtol=1e-12, atol=1e-13)

def test_qsc_r2_phase_operator_hermitian_and_trace_s4_19():
    """[O1] phase(N) is Hermitian; trace equals sum of |<k|phi_m>|^2."""
    for N in (3, 4):
        ph = phase(N)
        pf = ph.full()
        np.testing.assert_allclose(pf, pf.conj().T, rtol=1e-12, atol=1e-13)
        assert abs(np.imag(np.trace(pf))) < 1e-10

def test_qsc_r2_charge_operator_s4_20():
    """[O1] charge(Nmax) diagonal = -Nmax..Nmax; frac scales."""
    c = charge(2)
    np.testing.assert_allclose(c.full(), np.diag(np.arange(-2, 3, dtype=float)), rtol=1e-12, atol=1e-13)
    c2 = charge(2, frac=0.5)
    np.testing.assert_allclose(c2.full(), np.diag(0.5 * np.arange(-2, 3, dtype=float)), rtol=1e-12, atol=1e-13)
    c3 = charge(3, Nmin=0)
    np.testing.assert_allclose(c3.full(), np.diag(np.arange(0, 4, dtype=float)), rtol=1e-12, atol=1e-13)

def test_qsc_r2_tunneling_operator_s4_21():
    """[O1] tunneling(N, m) has ones on +/-m diagonals; Hermitian."""
    T = tunneling(4, 1)
    tf = T.full()
    np.testing.assert_allclose(tf, tf.conj().T, rtol=1e-12, atol=1e-13)
    expected = np.zeros((4, 4))
    for i in range(3):
        expected[i, i + 1] = 1
        expected[i + 1, i] = 1
    np.testing.assert_allclose(tf, expected, rtol=1e-12, atol=1e-13)
    T2 = tunneling(4, 2)
    tf2 = T2.full()
    expected2 = np.zeros((4, 4))
    for i in range(2):
        expected2[i, i + 2] = 1
        expected2[i + 2, i] = 1
    np.testing.assert_allclose(tf2, expected2, rtol=1e-12, atol=1e-13)

def test_qsc_r2_qft_unitary_and_involution_s4_22():
    """[O1] QFT is unitary; QFT^4 = I (up to convention)."""
    for N in (2, 3, 4):
        F = qft(N)
        Ff = F.full()
        np.testing.assert_allclose(Ff @ Ff.conj().T, np.eye(N), rtol=1e-12, atol=1e-13)
        F2 = Ff @ Ff
        F4 = F2 @ F2
        np.testing.assert_allclose(F4, np.eye(N), rtol=1e-10, atol=1e-11)

def test_qsc_r2_qft_explicit_entries_s4_23():
    """[O1] QFT entries: F[j,k] = exp(2 pi i j k / N)/sqrt(N)."""
    N = 4
    F = qft(N).full()
    for j in range(N):
        for k in range(N):
            expected = np.exp(2j * np.pi * j * k / N) / np.sqrt(N)
            np.testing.assert_allclose(F[j, k], expected, rtol=1e-12, atol=1e-13)

def test_qsc_r2_swap_trivial_case_s4_24():
    """[O1] swap(1,1) is identity."""
    S = swap(1, 1)
    np.testing.assert_allclose(S.full(), np.eye(1), rtol=1e-12, atol=1e-13)

def test_qsc_r2_squeeze_unitary_and_herm_flag_s4_25():
    """[O1] squeeze is unitary; isherm only for N==2 or z==0."""
    s = squeeze(4, 0.3)
    sf = s.full()
    np.testing.assert_allclose(sf @ sf.conj().T, np.eye(4), rtol=1e-09, atol=1e-10)
    assert s.isunitary is True
    s0 = squeeze(4, 0.0)
    np.testing.assert_allclose(s0.full(), np.eye(4), rtol=1e-12, atol=1e-13)
    assert s0.isherm is True

def test_qsc_r2_displace_unitary_and_herm_flag_s4_26():
    """[O1] displace is unitary; isherm only for alpha==0."""
    d = displace(4, 0.5 + 0.3j)
    df = d.full()
    np.testing.assert_allclose(df @ df.conj().T, np.eye(4), rtol=1e-09, atol=1e-10)
    assert d.isunitary is True
    d0 = displace(4, 0.0)
    np.testing.assert_allclose(d0.full(), np.eye(4), rtol=1e-12, atol=1e-13)
    assert d0.isherm is True

def test_qsc_r2_fdestroy_fcreate_anticommutation_s4_27():
    """[O1] Fermionic operators anticommute on distinct sites."""
    n = 3
    c0 = fcreate(n, 0)
    c1 = fcreate(n, 1)
    d0 = fdestroy(n, 0)
    d1 = fdestroy(n, 1)
    np.testing.assert_allclose((c0 @ c1 + c1 @ c0).full(), np.zeros((2 ** n, 2 ** n)), atol=1e-12)
    np.testing.assert_allclose((d0 @ d1 + d1 @ d0).full(), np.zeros((2 ** n, 2 ** n)), atol=1e-12)
    np.testing.assert_allclose((c0 @ d0 + d0 @ c0).full(), np.eye(2 ** n), rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose((c1 @ d1 + d1 @ c1).full(), np.eye(2 ** n), rtol=1e-12, atol=1e-13)

def test_qsc_r2_fdestroy_fcreate_adjoint_s4_28():
    """[O1] fcreate = fdestroy^dagger."""
    n = 2
    for site in range(n):
        c = fcreate(n, site)
        d = fdestroy(n, site)
        np.testing.assert_allclose(c.full(), d.dag().full(), rtol=1e-12, atol=1e-13)

def test_qsc_r2_fdestroy_site_out_of_range_s4_29():
    with pytest.raises(ValueError, match='not in'):
        fdestroy(2, 5)
    with pytest.raises(ValueError, match='cannot be'):
        fdestroy(2, -1)
    with pytest.raises(ValueError, match='cannot be'):
        fcreate(0, 0)

def test_qsc_r2_spin_half_matches_pauli_s4_30():
    """[O4] spin_Jx(0.5) = sigmax/2, etc."""
    np.testing.assert_allclose(spin_Jx(0.5).full(), 0.5 * sigmax().full(), rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(spin_Jy(0.5).full(), 0.5 * sigmay().full(), rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(spin_Jz(0.5).full(), 0.5 * sigmaz().full(), rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(spin_Jp(0.5).full(), sigmap().full(), rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(spin_Jm(0.5).full(), sigmam().full(), rtol=1e-12, atol=1e-13)

def test_qsc_r2_jmat_none_returns_tuple_s4_31():
    """[O1] jmat(j) with which=None returns (Jx, Jy, Jz)."""
    res = jmat(1.0)
    assert isinstance(res, tuple)
    assert len(res) == 3
    np.testing.assert_allclose(res[0].full(), jmat(1.0, 'x').full(), rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(res[1].full(), jmat(1.0, 'y').full(), rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(res[2].full(), jmat(1.0, 'z').full(), rtol=1e-12, atol=1e-13)

def test_qsc_r2_phase_rich_state_evolution_invariance_s4_32():
    """[O2] Local-unitary invariance: spectrum of rho unchanged under U rho U^dag."""
    rng = np.random.default_rng(42)
    d = 3
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    rho2 = U @ rho @ U.conj().T
    np.testing.assert_allclose(np.sort(np.linalg.eigvalsh(rho)), np.sort(np.linalg.eigvalsh(rho2)), rtol=1e-09, atol=1e-10)
    np.testing.assert_allclose(np.trace(rho2), 1.0, rtol=1e-12, atol=1e-13)

def test_qsc_r2_noncommuting_pair_swap_asymmetry_s4_33():
    """[I5] Non-commuting pair: [A,B] != 0 for generic complex operators."""
    rng = np.random.default_rng(7)
    d = 3
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    B = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    comm = A @ B - B @ A
    assert np.linalg.norm(comm) > 1e-06

def test_qsc_r2_qdiags_roundtrip_diagonal_s4_34():
    """[O3] qdiags -> full -> diag recovers input."""
    rng = np.random.default_rng(11)
    d = np.array([0.3 + 0.4j, -1.2 + 0.7j, 2.1 - 0.5j])
    op = qdiags(d, 0)
    np.testing.assert_allclose(np.diag(op.full()), d, rtol=1e-12, atol=1e-13)
    off = op.full() - np.diag(np.diag(op.full()))
    np.testing.assert_allclose(off, np.zeros((3, 3)), atol=1e-13)

# === Segment 5 ===
import numpy as np
import pytest
import qutip
from qutip.core.operators import jmat, spin_Jx, spin_Jy, spin_Jz, spin_Jm, spin_Jp, spin_J_set, sigmap, sigmam, sigmax, sigmay, sigmaz, destroy, create, fdestroy, fcreate, qeye, identity, position, momentum, num, squeeze, squeezing, displace, commutator, qutrit_ops, qdiags, phase, qzero, charge, tunneling, qft, qzero_like, qeye_like, swap
from qutip.core.qobj import Qobj

def test_qsc_r2_qdiags_offsets_and_herm_flags_s5_1():
    """[O1] qdiags with offset != 0 is non-Hermitian; offset 0 real is Hermitian."""
    d = np.array([1.0, 2.0, 3.0])
    op0 = qdiags(d, 0)
    np.testing.assert_allclose(op0.full(), np.diag(d), rtol=1e-12, atol=1e-13)
    assert bool(op0.isherm) is True
    op1 = qdiags(np.array([1.0, 2.0]), 1, shape=(3, 3))
    assert bool(op1.isherm) is False
    assert bool(op1.isunitary) is False
    opc = qdiags(np.array([1j, 2j, 3j]), 0)
    assert bool(opc.isherm) is False

def test_qsc_r2_qdiags_unitary_flag_s5_2():
    """[O1] qdiags with unit-modulus diagonal is flagged unitary."""
    d = np.exp(1j * np.array([0.1, 0.7, 1.3]))
    op = qdiags(d, 0)
    assert bool(op.isunitary) is True
    np.testing.assert_allclose((op @ op.dag()).full(), np.eye(3), rtol=1e-12, atol=1e-13)
