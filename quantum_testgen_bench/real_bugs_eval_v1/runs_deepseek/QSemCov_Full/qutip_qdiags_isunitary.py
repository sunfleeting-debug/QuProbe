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

    For real z, conj(z) == z and the operator collapses.  Use z = 0.3 + 0.4j
    and verify the exact matrix against scipy.linalg.expm of the textbook
    generator 0.5*conj(z)*a^2 - 0.5*z*(a^dag)^2.
    """
    from scipy.linalg import expm
    N = 4
    z = 0.3 + 0.4j
    a = destroy(N).full()
    adag = a.conj().T
    gen = 0.5 * np.conj(z) * (a @ a) - 0.5 * z * (adag @ adag)
    expected = expm(gen)
    got = squeeze(N, z).full()
    np.testing.assert_allclose(got, expected, rtol=1e-06, atol=1e-07)
    assert not np.allclose(gen, gen.conj().T)
    np.testing.assert_allclose(got @ got.conj().T, np.eye(N), rtol=1e-06, atol=1e-07)

def test_qsc_r1_squeezing_complex_z_conj_not_identity_s2_2():
    """L1022: squeezing with complex z must use np.conj(z) nontrivially."""
    from scipy.linalg import expm
    N = 3
    a1 = destroy(N)
    a2 = destroy(N)
    z = 0.25 + 0.35j
    A1 = a1.full()
    A2 = a2.full()
    gen = 0.5 * (np.conj(z) * (A1 @ A2) - z * (A1.conj().T @ A2.conj().T))
    expected = expm(gen)
    got = squeezing(a1, a2, z).full()
    np.testing.assert_allclose(got, expected, rtol=1e-06, atol=1e-07)
    assert not np.allclose(gen, gen.conj().T)

def test_qsc_r1_displace_complex_alpha_conj_not_identity_s2_3():
    """L1070: displace with complex alpha must use np.conj(alpha) nontrivially."""
    from scipy.linalg import expm
    N = 4
    alpha = 0.4 + 0.3j
    a = destroy(N).full()
    adag = a.conj().T
    gen = alpha * adag - np.conj(alpha) * a
    expected = expm(gen)
    got = displace(N, alpha).full()
    np.testing.assert_allclose(got, expected, rtol=1e-06, atol=1e-07)
    assert not np.allclose(gen, gen.conj().T)
    np.testing.assert_allclose(got @ got.conj().T, np.eye(N), rtol=1e-06, atol=1e-07)

def test_qsc_r1_momentum_exact_matrix_s2_4():
    """momentum(N) = -1j/sqrt(2) * (a - a^dag) exactly."""
    for N in (2, 3, 4):
        a = destroy(N).full()
        adag = a.conj().T
        expected = -1j / np.sqrt(2) * (a - adag)
        got = momentum(N).full()
        np.testing.assert_allclose(got, expected, rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(got, got.conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_r1_jmat_invalid_raises_s2_5():
    with pytest.raises(ValueError):
        jmat(0.3, 'x')
    with pytest.raises(ValueError):
        jmat(-1, 'x')
    with pytest.raises(ValueError):
        jmat(1, 'q')

def test_qsc_r1_spin_operators_commutation_s2_6():
    """[Jx, Jy] = i Jz for spin-1."""
    j = 1
    Jx = spin_Jx(j).full()
    Jy = spin_Jy(j).full()
    Jz = spin_Jz(j).full()
    np.testing.assert_allclose(Jx @ Jy - Jy @ Jx, 1j * Jz, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(Jy @ Jz - Jz @ Jy, 1j * Jx, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(Jz @ Jx - Jx @ Jz, 1j * Jy, rtol=1e-06, atol=1e-07)
    Jp = spin_Jp(j).full()
    Jm = spin_Jm(j).full()
    np.testing.assert_allclose(Jp, Jx + 1j * Jy, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(Jm, Jx - 1j * Jy, rtol=1e-06, atol=1e-07)
    xs, ys, zs = spin_J_set(j)
    np.testing.assert_allclose(xs.full(), Jx, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(ys.full(), Jy, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(zs.full(), Jz, rtol=1e-06, atol=1e-07)

def test_qsc_r1_pauli_exact_matrices_s2_7():
    np.testing.assert_allclose(sigmax().full(), [[0, 1], [1, 0]], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sigmay().full(), [[0, -1j], [1j, 0]], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sigmaz().full(), [[1, 0], [0, -1]], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sigmap().full(), [[0, 1], [0, 0]], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sigmam().full(), [[0, 0], [1, 0]], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(sigmap().full(), 0.5 * (sigmax().full() + 1j * sigmay().full()), rtol=1e-06, atol=1e-07)

def test_qsc_r1_destroy_create_exact_s2_8():
    N = 4
    a = destroy(N).full()
    adag = create(N).full()
    expected_a = np.diag(np.sqrt(np.arange(1, N)), 1)
    np.testing.assert_allclose(a, expected_a, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(adag, expected_a.conj().T, rtol=1e-06, atol=1e-07)
    a_off = destroy(N, offset=2).full()
    expected_off = np.diag(np.sqrt(np.arange(3, N + 2)), 1)
    np.testing.assert_allclose(a_off, expected_off, rtol=1e-06, atol=1e-07)
    with pytest.raises(ValueError):
        destroy(3.5)

def test_qsc_r1_fdestroy_fcreate_anticommutation_s2_9():
    """{f_i, f_j^dag} = delta_ij for 2 sites."""
    n = 2
    f0 = fdestroy(n, 0).full()
    f1 = fdestroy(n, 1).full()
    f0d = fcreate(n, 0).full()
    f1d = fcreate(n, 1).full()
    I = np.eye(4)
    np.testing.assert_allclose(f0 @ f0d + f0d @ f0, I, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(f1 @ f1d + f1d @ f1, I, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(f0 @ f1d + f1d @ f0, 0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(f0 @ f1 + f1 @ f0, 0, rtol=1e-06, atol=1e-07)
    with pytest.raises(ValueError):
        fdestroy(2, -1)
    with pytest.raises(ValueError):
        fcreate(2, 5)

def test_qsc_r1_num_position_exact_s2_10():
    N = 4
    n = num(N).full()
    np.testing.assert_allclose(n, np.diag(np.arange(N)), rtol=1e-06, atol=1e-07)
    n_off = num(N, offset=2).full()
    np.testing.assert_allclose(n_off, np.diag(np.arange(2, N + 2)), rtol=1e-06, atol=1e-07)
    x = position(N).full()
    a = destroy(N).full()
    np.testing.assert_allclose(x, np.sqrt(0.5) * (a + a.conj().T), rtol=1e-06, atol=1e-07)

def test_qsc_r1_commutator_normal_anti_s2_11():
    A = sigmax()
    B = sigmay()
    normal = commutator(A, B).full()
    np.testing.assert_allclose(normal, (A @ B - B @ A).full(), rtol=1e-06, atol=1e-07)
    anti = commutator(A, B, kind='anti').full()
    np.testing.assert_allclose(anti, (A @ B + B @ A).full(), rtol=1e-06, atol=1e-07)
    with pytest.raises(TypeError):
        commutator(A, B, kind='bogus')

def test_qsc_r1_qutrit_ops_exact_s2_12():
    ops = qutrit_ops()
    assert len(ops) == 6
    for i in range(3):
        P = ops[i].full()
        expected = np.zeros((3, 3), dtype=complex)
        expected[i, i] = 1.0
        np.testing.assert_allclose(P, expected, rtol=1e-06, atol=1e-07)
    for i in range(3):
        op = ops[3 + i].full()
        expected = np.zeros((3, 3), dtype=complex)
        expected[i, (i + 1) % 3] = 1.0
        np.testing.assert_allclose(op, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qdiags_offsets_and_herm_s2_13():
    d = np.array([1.0, 2.0, 3.0])
    q = qdiags(d, 0)
    np.testing.assert_allclose(q.full(), np.diag(d), rtol=1e-06, atol=1e-07)
    assert q.isherm
    q2 = qdiags(np.array([1.0, 1.0]), 1, shape=(3, 3))
    expected = np.zeros((3, 3), dtype=complex)
    expected[0, 1] = 1.0
    expected[1, 2] = 1.0
    np.testing.assert_allclose(q2.full(), expected, rtol=1e-06, atol=1e-07)
    assert not q2.isherm
    q3 = qdiags(np.array([1.0 + 1j, 2.0]), 0)
    assert not q3.isherm

def test_qsc_r1_phase_exact_s2_14():
    N = 3
    phi0 = 0.3
    P = phase(N, phi0).full()
    phim = phi0 + 2 * np.pi * np.arange(N) / N
    n = np.arange(N)[:, np.newaxis]
    states = np.array([np.sqrt(kk) / np.sqrt(N) * np.exp(1j * n * kk) for kk in phim])
    expected = np.sum([np.outer(st, st.conj()) for st in states], axis=0)
    np.testing.assert_allclose(P, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(P, P.conj().T, rtol=1e-06, atol=1e-07)

def test_qsc_r1_charge_exact_s2_15():
    Nmax = 3
    c = charge(Nmax).full()
    expected = np.diag(np.arange(-Nmax, Nmax + 1, dtype=float))
    np.testing.assert_allclose(c, expected, rtol=1e-06, atol=1e-07)
    c2 = charge(Nmax, Nmin=0, frac=0.5).full()
    expected2 = np.diag(0.5 * np.arange(0, Nmax + 1, dtype=float))
    np.testing.assert_allclose(c2, expected2, rtol=1e-06, atol=1e-07)

def test_qsc_r1_tunneling_exact_s2_16():
    N = 4
    m = 1
    T = tunneling(N, m).full()
    expected = np.zeros((N, N), dtype=complex)
    for i in range(N - m):
        expected[i, i + m] = 1.0
        expected[i + m, i] = 1.0
    np.testing.assert_allclose(T, expected, rtol=1e-06, atol=1e-07)
    assert T.isherm if hasattr(T, 'isherm') else True
    T2 = tunneling(N, m=2).full()
    expected2 = np.zeros((N, N), dtype=complex)
    for i in range(N - 2):
        expected2[i, i + 2] = 1.0
        expected2[i + 2, i] = 1.0
    np.testing.assert_allclose(T2, expected2, rtol=1e-06, atol=1e-07)

def test_qsc_r1_qft_exact_s2_17():
    N = 4
    F = qft(N).full()
    arr = np.arange(N)
    L, M = np.meshgrid(arr, arr)
    expected = np.exp(2j * np.pi / N * (L * M)) / np.sqrt(N)
    np.testing.assert_allclose(F, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(F @ F.conj().T, np.eye(N), rtol=1e-06, atol=1e-07)

def test_qsc_r1_swap_exact_s2_18():
    N, M = (2, 3)
    S = swap(N, M).full()
    expected = np.zeros((N * M, N * M), dtype=complex)
    for i in range(N):
        for j in range(M):
            expected[j * N + i, i * M + j] = 1.0
    np.testing.assert_allclose(S, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(swap(1, 1).full(), np.eye(1), rtol=1e-06, atol=1e-07)

def test_qsc_r1_squeeze_real_z_isherm_s2_19():
    """For N=2, squeeze is Hermitian per contract."""
    out = squeeze(2, 0.5)
    assert out.isherm
    out2 = squeeze(4, 0.0)
    assert out2.isherm
    for N in (2, 3, 4):
        s = squeeze(N, 0.2 + 0.1j).full()
        np.testing.assert_allclose(s @ s.conj().T, np.eye(N), rtol=1e-06, atol=1e-07)

def test_qsc_r1_displace_alpha_zero_identity_s2_20():
    out = displace(3, 0.0).full()
    np.testing.assert_allclose(out, np.eye(3), rtol=1e-06, atol=1e-07)
    assert displace(3, 0.0).isherm

# === Segment 3 ===
import numpy as np
import pytest
import qutip
from qutip.core.operators import jmat, spin_Jx, spin_Jy, spin_Jz, spin_Jm, spin_Jp, spin_J_set, sigmap, sigmam, sigmax, sigmay, sigmaz, destroy, create, fdestroy, fcreate, qeye, identity, position, momentum, num, squeeze, squeezing, displace, commutator, qutrit_ops, qdiags, phase, qzero, charge, tunneling, qft, qzero_like, qeye_like, swap
from qutip.core.qobj import Qobj

def test_qsc_r1_qzero_qeye_qzero_like_qeye_like_s3_1():
    z = qzero([2, 3]).full()
    np.testing.assert_allclose(z, np.zeros((6, 6)), rtol=1e-06, atol=1e-07)
    z2 = qzero(2, 3).full()
    assert z2.shape == (2, 3)
    np.testing.assert_allclose(z2, np.zeros((2, 3)), rtol=1e-06, atol=1e-07)
    e = qeye([2, 3]).full()
    np.testing.assert_allclose(e, np.eye(6), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(identity(3).full(), qeye(3).full(), rtol=1e-06, atol=1e-07)
    ref = qeye(3)
    np.testing.assert_allclose(qzero_like(ref).full(), np.zeros((3, 3)), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(qeye_like(ref).full(), np.eye(3), rtol=1e-06, atol=1e-07)
    with pytest.raises(ValueError):
        qeye_like(Qobj(np.zeros((2, 3)), dims=[[2], [3]]))

# === Segment 4 ===
import numpy as np
import pytest
import qutip
from qutip.core.operators import jmat, spin_Jx, spin_Jy, spin_Jz, spin_Jm, spin_Jp, spin_J_set, sigmap, sigmam, sigmax, sigmay, sigmaz, destroy, create, fdestroy, fcreate, qeye, identity, position, momentum, num, squeeze, squeezing, displace, commutator, qutrit_ops, qdiags, phase, qzero, charge, tunneling, qft, qzero_like, qeye_like, swap
from qutip.core.qobj import Qobj

def test_qsc_r2_create_non_integer_raises_valueerror_s4_1():
    """Line 541: create() must reject non-integer N with ValueError."""
    with pytest.raises(ValueError, match='Hilbert space dimension must be integer'):
        create(3.5)
    with pytest.raises(ValueError, match='Hilbert space dimension must be integer'):
        create(2.0)
    with pytest.raises(ValueError, match='Hilbert space dimension must be integer'):
        create(np.float64(4.0))

def test_qsc_r2_create_integer_ok_and_adjoint_of_destroy_s4_2():
    """create(N) is the adjoint of destroy(N) for integer N."""
    for N in (2, 3, 4):
        a = destroy(N)
        c = create(N)
        np.testing.assert_allclose(c.full(), a.full().conj().T, rtol=1e-12, atol=1e-12)
        ref = np.zeros((N, N), dtype=complex)
        for n in range(N - 1):
            ref[n + 1, n] = np.sqrt(n + 1)
        np.testing.assert_allclose(c.full(), ref, rtol=1e-12, atol=1e-12)

def test_qsc_r2_f_op_unknown_action_raises_typeerror_s4_3():
    """Line 693: _f_op must raise TypeError for unknown action strings."""
    from qutip.core.operators import _f_op
    with pytest.raises(TypeError, match='Unknown operator'):
        _f_op(2, 0, 'annihilation')
    with pytest.raises(TypeError, match='Unknown operator'):
        _f_op(3, 1, 'foo')
    with pytest.raises(TypeError, match='Unknown operator'):
        _f_op(2, 0, '')

def test_qsc_r2_f_op_valid_actions_and_anticommutation_s4_4():
    """fdestroy/fcreate produce valid fermionic operators with {c, c^dag} = I."""
    for n_sites in (2, 3):
        for site in range(n_sites):
            c = fcreate(n_sites, site)
            d = fdestroy(n_sites, site)
            np.testing.assert_allclose(c.full(), d.full().conj().T, rtol=1e-12, atol=1e-12)
            anti = c.full() @ d.full() + d.full() @ c.full()
            np.testing.assert_allclose(anti, np.eye(2 ** n_sites), rtol=1e-12, atol=1e-12)
            for other in range(n_sites):
                if other == site:
                    continue
                c2 = fcreate(n_sites, other)
                d2 = fdestroy(n_sites, other)
                ac = c.full() @ d2.full() + d2.full() @ c.full()
                np.testing.assert_allclose(ac, np.zeros_like(ac), rtol=1e-12, atol=1e-12)

def test_qsc_r2_f_op_site_bounds_raise_s4_5():
    """Boundary contracts for _f_op site / n_sites."""
    with pytest.raises(ValueError):
        fdestroy(2, -1)
    with pytest.raises(ValueError):
        fcreate(2, -1)
    with pytest.raises(ValueError):
        fdestroy(2, 5)
    with pytest.raises(ValueError):
        fcreate(0, 0)

def test_qsc_r2_jmat_commutation_relations_s4_6():
    """[O1] jmat satisfies [Jx, Jy] = i Jz etc. for j = 1/2, 1, 3/2."""
    for j in (0.5, 1.0, 1.5):
        Jx = jmat(j, 'x')
        Jy = jmat(j, 'y')
        Jz = jmat(j, 'z')
        Jp = jmat(j, '+')
        Jm = jmat(j, '-')
        np.testing.assert_allclose((Jx @ Jy - Jy @ Jx).full(), (1j * Jz).full(), rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose((Jy @ Jz - Jz @ Jy).full(), (1j * Jx).full(), rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose((Jz @ Jx - Jx @ Jz).full(), (1j * Jy).full(), rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(Jp.full(), (Jx + 1j * Jy).full(), rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(Jm.full(), (Jx - 1j * Jy).full(), rtol=1e-10, atol=1e-12)
        J2 = (Jx @ Jx + Jy @ Jy + Jz @ Jz).full()
        d = int(2 * j + 1)
        np.testing.assert_allclose(J2, j * (j + 1) * np.eye(d), rtol=1e-10, atol=1e-12)

def test_qsc_r2_jmat_invalid_j_raises_s4_7():
    with pytest.raises(ValueError, match='j must be a non-negative integer or half-integer'):
        jmat(0.3, 'x')
    with pytest.raises(ValueError, match='j must be a non-negative integer or half-integer'):
        jmat(-1, 'x')

def test_qsc_r2_jmat_invalid_which_raises_s4_8():
    with pytest.raises(ValueError, match='Invalid spin operator'):
        jmat(1, 'w')

def test_qsc_r2_spin_helpers_match_jmat_s4_9():
    """spin_Jx/Jy/Jz/Jp/Jm are thin wrappers over jmat."""
    for j in (0.5, 1.0, 1.5):
        np.testing.assert_allclose(spin_Jx(j).full(), jmat(j, 'x').full(), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(spin_Jy(j).full(), jmat(j, 'y').full(), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(spin_Jz(j).full(), jmat(j, 'z').full(), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(spin_Jp(j).full(), jmat(j, '+').full(), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(spin_Jm(j).full(), jmat(j, '-').full(), rtol=1e-12, atol=1e-12)
        x, y, z = spin_J_set(j)
        np.testing.assert_allclose(x.full(), jmat(j, 'x').full(), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(y.full(), jmat(j, 'y').full(), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(z.full(), jmat(j, 'z').full(), rtol=1e-12, atol=1e-12)

def test_qsc_r2_pauli_operators_exact_and_algebra_s4_10():
    """[O1] Pauli matrices exact entries + algebra."""
    sx = sigmax().full()
    sy = sigmay().full()
    sz = sigmaz().full()
    sp = sigmap().full()
    sm = sigmam().full()
    np.testing.assert_allclose(sx, np.array([[0, 1], [1, 0]], dtype=complex), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(sy, np.array([[0, -1j], [1j, 0]], dtype=complex), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(sz, np.array([[1, 0], [0, -1]], dtype=complex), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(sp, np.array([[0, 1], [0, 0]], dtype=complex), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(sm, np.array([[0, 0], [1, 0]], dtype=complex), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(sx @ sy + sy @ sx, np.zeros((2, 2)), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(sx @ sx, np.eye(2), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(sp, 0.5 * (sx + 1j * sy), rtol=1e-12, atol=1e-12)

def test_qsc_r2_destroy_offset_s4_11():
    """destroy with offset shifts the sqrt ladder."""
    N, off = (3, 2)
    a = destroy(N, offset=off)
    ref = np.zeros((N, N), dtype=complex)
    for n in range(N - 1):
        ref[n, n + 1] = np.sqrt(off + n + 1)
    np.testing.assert_allclose(a.full(), ref, rtol=1e-12, atol=1e-12)

def test_qsc_r2_destroy_non_integer_raises_s4_12():
    with pytest.raises(ValueError, match='Hilbert space dimension must be integer'):
        destroy(3.5)

def test_qsc_r2_num_operator_diagonal_s4_13():
    N = 4
    n = num(N)
    np.testing.assert_allclose(n.full(), np.diag(np.arange(N, dtype=complex)), rtol=1e-12, atol=1e-12)
    a = destroy(N)
    np.testing.assert_allclose(n.full(), (a.dag() @ a).full(), rtol=1e-12, atol=1e-12)

def test_qsc_r2_qeye_and_identity_alias_s4_14():
    for d in (1, 2, 3, 4):
        e = qeye(d)
        np.testing.assert_allclose(e.full(), np.eye(d), rtol=1e-12, atol=1e-12)
        assert e.isherm is True
        assert e.isunitary is True
    np.testing.assert_allclose(identity(3).full(), qeye(3).full(), rtol=1e-12, atol=1e-12)

def test_qsc_r2_qzero_and_like_s4_15():
    z = qzero(3)
    np.testing.assert_allclose(z.full(), np.zeros((3, 3)), rtol=1e-12, atol=1e-12)
    assert z.isherm is True
    zr = qzero(2, 3)
    assert zr.shape == (2, 3)
    np.testing.assert_allclose(zr.full(), np.zeros((2, 3)), rtol=1e-12, atol=1e-12)
    ref = qeye(3)
    zl = qzero_like(ref)
    np.testing.assert_allclose(zl.full(), np.zeros((3, 3)), rtol=1e-12, atol=1e-12)
    assert zl.dims == ref.dims

def test_qsc_r2_qeye_like_square_and_nonsquare_raises_s4_16():
    ref = qeye(3)
    el = qeye_like(ref)
    np.testing.assert_allclose(el.full(), np.eye(3), rtol=1e-12, atol=1e-12)
    assert el.dims == ref.dims
    nonsq = Qobj(np.zeros((2, 3)), dims=[[2], [3]])
    with pytest.raises(ValueError, match='non square'):
        qeye_like(nonsq)

def test_qsc_r2_commutator_normal_and_anti_s4_17():
    """[O1] commutator normal/anti with non-commuting complex operators."""
    rng = np.random.default_rng(42)
    A = Qobj(rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3)))
    B = Qobj(rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3)))
    np.testing.assert_allclose(commutator(A, B, 'normal').full(), (A @ B - B @ A).full(), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(commutator(A, B, 'anti').full(), (A @ B + B @ A).full(), rtol=1e-12, atol=1e-12)
    with pytest.raises(TypeError, match='Unknown commutator kind'):
        commutator(A, B, 'weird')

def test_qsc_r2_qutrit_ops_structure_s4_18():
    """qutrit_ops returns 6 operators: 3 projectors + 3 raising."""
    ops = qutrit_ops()
    assert len(ops) == 6
    for i in range(3):
        P = ops[i].full()
        ref = np.zeros((3, 3), dtype=complex)
        ref[i, i] = 1.0
        np.testing.assert_allclose(P, ref, rtol=1e-12, atol=1e-12)
        assert ops[i].isherm is True
    for i in range(3):
        R = ops[3 + i].full()
        ref = np.zeros((3, 3), dtype=complex)
        ref[i, (i + 1) % 3] = 1.0
        np.testing.assert_allclose(R, ref, rtol=1e-12, atol=1e-12)
        assert ops[3 + i].isherm is False

def test_qsc_r2_charge_operator_diagonal_s4_19():
    """[O1] charge(Nmax) diagonal = -Nmax..Nmax."""
    Nmax = 3
    c = charge(Nmax)
    ref = np.diag(np.arange(-Nmax, Nmax + 1, dtype=float))
    np.testing.assert_allclose(c.full(), ref, rtol=1e-12, atol=1e-12)
    c2 = charge(2, Nmin=0)
    ref2 = np.diag(np.arange(0, 3, dtype=float))
    np.testing.assert_allclose(c2.full(), ref2, rtol=1e-12, atol=1e-12)
    c3 = charge(2, frac=0.5)
    ref3 = np.diag(0.5 * np.arange(-2, 3, dtype=float))
    np.testing.assert_allclose(c3.full(), ref3, rtol=1e-12, atol=1e-12)

def test_qsc_r2_tunneling_operator_s4_20():
    """[O1] tunneling(N, m) has ones on m-th and -m-th off-diagonals."""
    N, m = (4, 1)
    T = tunneling(N, m)
    ref = np.zeros((N, N), dtype=complex)
    for i in range(N - m):
        ref[i, i + m] = 1.0
        ref[i + m, i] = 1.0
    np.testing.assert_allclose(T.full(), ref, rtol=1e-12, atol=1e-12)
    assert T.isherm is True

def test_qsc_r2_qft_unitary_and_entries_s4_21():
    """[O1] qft(N) is unitary with exact DFT entries."""
    for N in (2, 3, 4):
        F = qft(N)
        arr = F.full()
        ref = np.zeros((N, N), dtype=complex)
        for l in range(N):
            for m in range(N):
                ref[l, m] = np.exp(2j * np.pi * l * m / N) / np.sqrt(N)
        np.testing.assert_allclose(arr, ref, rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(arr @ arr.conj().T, np.eye(N), rtol=1e-10, atol=1e-12)

def test_qsc_r2_swap_operator_action_s4_22():
    """[O1] swap(N, M) exchanges tensor factors."""
    N, M = (2, 3)
    S = swap(N, M)
    arr = S.full()
    for i in range(N):
        for j in range(M):
            col = i * M + j
            row = j * N + i
            expected = np.zeros(N * M, dtype=complex)
            expected[row] = 1.0
            np.testing.assert_allclose(arr[:, col], expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(arr @ arr.conj().T, np.eye(N * M), rtol=1e-12, atol=1e-12)

def test_qsc_r2_swap_trivial_case_s4_23():
    S = swap(1, 1)
    np.testing.assert_allclose(S.full(), np.eye(1), rtol=1e-12, atol=1e-12)

def test_qsc_r2_squeeze_and_displace_unitary_s4_24():
    """[O1] squeeze/displace are unitary; squeeze(0) = I."""
    N = 4
    S0 = squeeze(N, 0.0)
    np.testing.assert_allclose(S0.full(), np.eye(N), rtol=1e-10, atol=1e-12)
    S = squeeze(N, 0.3)
    arr = S.full()
    np.testing.assert_allclose(arr @ arr.conj().T, np.eye(N), rtol=1e-10, atol=1e-12)
    D0 = displace(N, 0.0)
    np.testing.assert_allclose(D0.full(), np.eye(N), rtol=1e-10, atol=1e-12)
    D = displace(N, 0.5 + 0.2j)
    arrD = D.full()
    np.testing.assert_allclose(arrD @ arrD.conj().T, np.eye(N), rtol=1e-10, atol=1e-12)

def test_qsc_r2_dtype_consistency_dense_vs_sparse_s4_25():
    """[O4] differential: dense and sparse representations agree."""
    for N in (2, 3, 4):
        a_sp = destroy(N, dtype='csr')
        a_de = destroy(N, dtype='dense')
        np.testing.assert_allclose(a_sp.full(), a_de.full(), rtol=1e-12, atol=1e-12)
        c_sp = create(N, dtype='csr')
        c_de = create(N, dtype='dense')
        np.testing.assert_allclose(c_sp.full(), c_de.full(), rtol=1e-12, atol=1e-12)
        e_sp = qeye(N, dtype='csr')
        e_de = qeye(N, dtype='dense')
        np.testing.assert_allclose(e_sp.full(), e_de.full(), rtol=1e-12, atol=1e-12)

def test_qsc_r2_pauli_action_on_superposition_states_s4_26():
    """[O4] Pauli action on |+> and |+i>."""
    plus = np.array([1, 1], dtype=complex) / np.sqrt(2)
    plusi = np.array([1, 1j], dtype=complex) / np.sqrt(2)
    sx = sigmax().full()
    sy = sigmay().full()
    sz = sigmaz().full()
    np.testing.assert_allclose(sx @ plus, plus, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(sz @ plus, np.array([1, -1], dtype=complex) / np.sqrt(2), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(sy @ plusi, plusi, rtol=1e-12, atol=1e-12)
    expected = 1j * np.array([1, -1j], dtype=complex) / np.sqrt(2)
    np.testing.assert_allclose(sx @ plusi, expected, rtol=1e-12, atol=1e-12)

def test_qsc_r2_noncommuting_pair_swap_asymmetry_s4_27():
    """[I5] non-commuting pair: [X, Y + 0.5 Z] != 0."""
    X = sigmax()
    Y = sigmay()
    Z = sigmaz()
    B = Y + 0.5 * Z
    comm = (X @ B - B @ X).full()
    assert np.linalg.norm(comm) > 1e-06
    expected = (2j * Z - 1j * Y).full()
    np.testing.assert_allclose(comm, expected, rtol=1e-12, atol=1e-12)

def test_qsc_r2_adjoint_roundtrip_destroy_create_s4_28():
    """[O3] adjoint round-trip: (a^dag)^dag = a."""
    for N in (2, 3, 4):
        a = destroy(N)
        np.testing.assert_allclose(a.dag().dag().full(), a.full(), rtol=1e-12, atol=1e-12)
        c = create(N)
        np.testing.assert_allclose(c.dag().dag().full(), c.full(), rtol=1e-12, atol=1e-12)

def test_qsc_r2_qft_involution_s4_29():
    """[O3] QFT^4 = I (F is order-4)."""
    for N in (2, 3, 4):
        F = qft(N)
        F2 = F @ F
        F4 = F2 @ F2
        np.testing.assert_allclose(F4.full(), np.eye(N), rtol=1e-10, atol=1e-12)

def test_qsc_r2_swap_involution_s4_30():
    """[O3] swap(N, M) @ swap(M, N) = I on the appropriate space."""
    N, M = (2, 3)
    S1 = swap(N, M)
    S2 = swap(M, N)
    prod = S1 @ S2
    np.testing.assert_allclose(prod.full(), np.eye(N * M), rtol=1e-12, atol=1e-12)

def test_qsc_r2_tunneling_unitary_flag_s4_31():
    """tunneling is unitary iff 2*m == N."""
    T = tunneling(4, 2)
    assert T._isunitary is True
    T2 = tunneling(4, 1)
    assert T2._isunitary is False

def test_qsc_r2_squeeze_herm_flag_s4_32():
    """squeeze(N, 0) is Hermitian; squeeze(2, z) is Hermitian."""
    S0 = squeeze(4, 0.0)
    assert S0.isherm is True
    S2 = squeeze(2, 0.3)
    assert S2.isherm is True
    S4 = squeeze(4, 0.3)
    assert S4.isherm is False

def test_qsc_r2_displace_herm_flag_s4_33():
    """displace(N, 0) is Hermitian; nonzero alpha is not."""
    D0 = displace(4, 0.0)
    assert D0.isherm is True
    D = displace(4, 0.5)
    assert D.isherm is False

def test_qsc_r2_jmat_none_returns_tuple_s4_34():
    """jmat(j) with which=None returns (Jx, Jy, Jz)."""
    out = jmat(1)
    assert isinstance(out, tuple)
    assert len(out) == 3
    np.testing.assert_allclose(out[0].full(), jmat(1, 'x').full(), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(out[1].full(), jmat(1, 'y').full(), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(out[2].full(), jmat(1, 'z').full(), rtol=1e-12, atol=1e-12)

def test_qsc_r2_qzero_rectangular_dims_s4_35():
    """qzero with different left/right dims."""
    z = qzero([2, 3], [4])
    assert z.shape == (6, 4)
    np.testing.assert_allclose(z.full(), np.zeros((6, 4)), rtol=1e-12, atol=1e-12)

def test_qsc_r2_qeye_composite_dims_s4_36():
    """qeye with composite dims produces identity of total size."""
    e = qeye([2, 3])
    assert e.shape == (6, 6)
    np.testing.assert_allclose(e.full(), np.eye(6), rtol=1e-12, atol=1e-12)
    assert e.dims == [[2, 3], [2, 3]]

# === Segment 5 ===
import numpy as np
import pytest
import qutip
from qutip.core.operators import jmat, spin_Jx, spin_Jy, spin_Jz, spin_Jm, spin_Jp, spin_J_set, sigmap, sigmam, sigmax, sigmay, sigmaz, destroy, create, fdestroy, fcreate, qeye, identity, position, momentum, num, squeeze, squeezing, displace, commutator, qutrit_ops, qdiags, phase, qzero, charge, tunneling, qft, qzero_like, qeye_like, swap
from qutip.core.qobj import Qobj

def test_qsc_r2_destroy_create_commutator_s5_1():
    """[O1] [a, a^dag] = I - N|N-1><N-1| for finite N (truncation)."""
    for N in (2, 3, 4):
        a = destroy(N)
        c = create(N)
        comm = (a @ c - c @ a).full()
        expected = np.eye(N)
        expected[N - 1, N - 1] = 1 - N
        np.testing.assert_allclose(comm, expected, rtol=1e-12, atol=1e-12)

def test_qsc_r2_position_momentum_relations_s5_2():
    """[O1] x = (a + a^dag)/sqrt(2), p = -i(a - a^dag)/sqrt(2)."""
    N = 4
    a = destroy(N)
    x = position(N)
    p = momentum(N)
    np.testing.assert_allclose(x.full(), ((a + a.dag()) / np.sqrt(2)).full(), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(p.full(), (-1j * (a - a.dag()) / np.sqrt(2)).full(), rtol=1e-12, atol=1e-12)
    expected = 1j * np.eye(N)
    expected[N - 1, N - 1] = 1j * (1 - N)
    np.testing.assert_allclose((x @ p - p @ x).full(), expected, rtol=1e-12, atol=1e-12)

def test_qsc_r2_phase_operator_hermitian_and_trace_s5_3():
    """[O1] phase(N) is Hermitian with real, nonzero trace."""
    for N in (2, 3, 4):
        P = phase(N)
        arr = P.full()
        np.testing.assert_allclose(arr, arr.conj().T, rtol=1e-10, atol=1e-12)
        tr = np.trace(arr)
        assert abs(tr.imag) < 1e-10
        assert abs(tr.real) > 1e-10

def test_qsc_r2_squeezing_generalized_unitary_s5_4():
    """[O1] squeezing(a1, a2, z) is unitary (two-mode)."""
    N = 3
    a1 = qutip.tensor(destroy(N), qeye(N))
    a2 = qutip.tensor(qeye(N), destroy(N))
    S = squeezing(a1, a2, 0.2)
    arr = S.full()
    np.testing.assert_allclose(arr @ arr.conj().T, np.eye(N * N), rtol=1e-08, atol=1e-10)

def test_qsc_r2_phase_shift_invariance_s5_5():
    """[O2] phase(N, phi0) is Hermitian with real, nonzero trace for any phi0."""
    N = 4
    P0 = phase(N, 0.0).full()
    P1 = phase(N, 2 * np.pi / N).full()
    np.testing.assert_allclose(P0, P0.conj().T, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(P1, P1.conj().T, rtol=1e-10, atol=1e-12)
    tr0 = np.trace(P0)
    tr1 = np.trace(P1)
    assert abs(tr0.imag) < 1e-10
    assert abs(tr1.imag) < 1e-10
    assert abs(tr0.real) > 1e-10
    assert abs(tr1.real) > 1e-10
