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

def test_fceg_r1_jmat_commutator_algebra_s2_1():
    j = 1.5
    Jx = jmat(j, 'x')
    Jy = jmat(j, 'y')
    Jz = jmat(j, 'z')
    Jp = jmat(j, '+')
    Jm = jmat(j, '-')
    np.testing.assert_allclose((Jx @ Jy - Jy @ Jx).full(), (1j * Jz).full(), rtol=1e-09, atol=1e-10)
    np.testing.assert_allclose(Jp.full(), (Jx + 1j * Jy).full(), atol=1e-10)
    np.testing.assert_allclose(Jm.full(), (Jx - 1j * Jy).full(), atol=1e-10)
    np.testing.assert_allclose(Jp.dag().full(), Jm.full(), atol=1e-10)
    J2 = Jx @ Jx + Jy @ Jy + Jz @ Jz
    d = int(2 * j + 1)
    np.testing.assert_allclose(J2.full(), j * (j + 1) * np.eye(d), atol=1e-09)

def test_fceg_r1_spin_operators_hermiticity_and_spectrum_s2_2():
    j = 2
    Jx = spin_Jx(j)
    Jy = spin_Jy(j)
    Jz = spin_Jz(j)
    assert Jx.isherm and Jy.isherm and Jz.isherm
    evals = np.sort(np.linalg.eigvalsh(Jz.full()))
    np.testing.assert_allclose(evals, np.array([-2, -1, 0, 1, 2]), atol=1e-09)
    np.testing.assert_allclose(np.sort(np.linalg.eigvalsh(Jx.full())), evals, atol=1e-09)
    np.testing.assert_allclose(np.sort(np.linalg.eigvalsh(Jy.full())), evals, atol=1e-09)
    Jx2, Jy2, Jz2 = spin_J_set(j)
    np.testing.assert_allclose(Jx2.full(), Jx.full(), atol=1e-12)
    np.testing.assert_allclose(Jy2.full(), Jy.full(), atol=1e-12)
    np.testing.assert_allclose(Jz2.full(), Jz.full(), atol=1e-12)

def test_fceg_r1_qft_unitary_and_involution_s2_3():
    N = 4
    F = qft(N)
    Ff = F.full()
    np.testing.assert_allclose(Ff @ Ff.conj().T, np.eye(N), atol=1e-12)
    F4 = Ff @ Ff @ Ff @ Ff
    np.testing.assert_allclose(F4, np.eye(N), atol=1e-12)
    for j in range(N):
        for k in range(N):
            expected = np.exp(2j * np.pi * j * k / N) / np.sqrt(N)
            np.testing.assert_allclose(Ff[j, k], expected, atol=1e-12)

def test_fceg_r1_invalid_inputs_raise_s2_4():
    with pytest.raises(ValueError):
        jmat(0.3, 'x')
    with pytest.raises(ValueError):
        destroy(3.5)
    with pytest.raises(ValueError):
        fdestroy(2, -1)
    with pytest.raises(ValueError):
        fcreate(2, -1)
    with pytest.raises(ValueError):
        qeye_like(Qobj(np.zeros((2, 3)), dims=[[2], [3]]))
    with pytest.raises(TypeError):
        commutator(sigmax(), sigmay(), kind='bogus')

# === Segment 3 ===
import numpy as np
import pytest
import qutip
from qutip.core.operators import jmat, spin_Jx, spin_Jy, spin_Jz, spin_Jm, spin_Jp, spin_J_set, sigmap, sigmam, sigmax, sigmay, sigmaz, destroy, create, fdestroy, fcreate, qeye, identity, position, momentum, num, squeeze, squeezing, displace, commutator, qutrit_ops, qdiags, phase, qzero, charge, tunneling, qft, qzero_like, qeye_like, swap
from qutip.core.qobj import Qobj

def test_fceg_r1_pauli_anticommutation_and_products_s3_1():
    sx = sigmax().full()
    sy = sigmay().full()
    sz = sigmaz().full()
    I2 = np.eye(2, dtype=complex)
    np.testing.assert_allclose(sx @ sx, I2, atol=1e-12)
    np.testing.assert_allclose(sy @ sy, I2, atol=1e-12)
    np.testing.assert_allclose(sz @ sz, I2, atol=1e-12)
    np.testing.assert_allclose(sx @ sy, 1j * sz, atol=1e-12)
    np.testing.assert_allclose(sy @ sz, 1j * sx, atol=1e-12)
    np.testing.assert_allclose(sz @ sx, 1j * sy, atol=1e-12)
    sp = sigmap().full()
    sm = sigmam().full()
    np.testing.assert_allclose(sp, np.array([[0, 1], [0, 0]], dtype=complex), atol=1e-12)
    np.testing.assert_allclose(sm, np.array([[0, 0], [1, 0]], dtype=complex), atol=1e-12)
    np.testing.assert_allclose(sp @ sm, np.diag([1, 0]).astype(complex), atol=1e-12)
    np.testing.assert_allclose(sm @ sp, np.diag([0, 1]).astype(complex), atol=1e-12)

# === Segment 4 ===
import numpy as np
import pytest
import qutip
from qutip.core.operators import jmat, spin_Jx, spin_Jy, spin_Jz, spin_Jm, spin_Jp, spin_J_set, sigmap, sigmam, sigmax, sigmay, sigmaz, destroy, create, fdestroy, fcreate, qeye, identity, position, momentum, num, squeeze, squeezing, displace, commutator, qutrit_ops, qdiags, phase, qzero, charge, tunneling, qft, qzero_like, qeye_like, swap
from qutip.core.qobj import Qobj

def test_fceg_r2_jmat_differential_against_explicit_construction_s4_1():
    for j in (0.5, 1.0, 1.5):
        N = int(2 * j + 1)
        m = np.arange(j, -j - 1, -1, dtype=complex)
        Jp = np.zeros((N, N), dtype=complex)
        for k in range(N - 1):
            Jp[k, k + 1] = np.sqrt(j * (j + 1) - m[k + 1] * (m[k + 1] + 1))
        Jm = Jp.conj().T
        Jx_ref = 0.5 * (Jp + Jm)
        Jy_ref = -0.5j * (Jp - Jm)
        Jz_ref = np.diag(m)
        np.testing.assert_allclose(jmat(j, 'x').full(), Jx_ref, rtol=1e-09, atol=1e-12)
        np.testing.assert_allclose(jmat(j, 'y').full(), Jy_ref, rtol=1e-09, atol=1e-12)
        np.testing.assert_allclose(jmat(j, 'z').full(), Jz_ref, rtol=1e-09, atol=1e-12)
        np.testing.assert_allclose(jmat(j, '+').full(), Jp, rtol=1e-09, atol=1e-12)
        np.testing.assert_allclose(jmat(j, '-').full(), Jm, rtol=1e-09, atol=1e-12)

def test_fceg_r2_spin_commutator_algebra_s4_2():
    for j in (0.5, 1.0, 1.5, 2.0):
        Jx, Jy, Jz = (spin_Jx(j), spin_Jy(j), spin_Jz(j))
        comm = Jx @ Jy - Jy @ Jx
        np.testing.assert_allclose(comm.full(), (1j * Jz).full(), rtol=1e-09, atol=1e-12)
        np.testing.assert_allclose((Jx + 1j * Jy).full(), spin_Jp(j).full(), rtol=1e-09, atol=1e-12)
        np.testing.assert_allclose((Jx - 1j * Jy).full(), spin_Jm(j).full(), rtol=1e-09, atol=1e-12)

def test_fceg_r2_pauli_anticommutation_and_products_s4_3():
    sx, sy, sz = (sigmax(), sigmay(), sigmaz())
    I2 = qeye(2)
    for s in (sx, sy, sz):
        np.testing.assert_allclose((s @ s).full(), I2.full(), rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose((sx @ sy + sy @ sx).full(), np.zeros((2, 2)), rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose((sx @ sy).full(), (1j * sz).full(), rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(sigmap().full(), ((sx + 1j * sy) / 2).full(), rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(sigmam().full(), ((sx - 1j * sy) / 2).full(), rtol=1e-09, atol=1e-12)

def test_fceg_r2_squeeze_displace_unitary_and_roundtrip_s4_4():
    N = 4
    alpha = 0.3 + 0.4j
    D = displace(N, alpha)
    np.testing.assert_allclose((D.dag() @ D).full(), qeye(N).full(), rtol=1e-07, atol=1e-09)
    np.testing.assert_allclose(D.dag().full(), displace(N, -alpha).full(), rtol=1e-07, atol=1e-09)
    z = 0.2 + 0.1j
    S = squeeze(N, z)
    np.testing.assert_allclose((S.dag() @ S).full(), qeye(N).full(), rtol=1e-07, atol=1e-09)
    np.testing.assert_allclose(S.dag().full(), squeeze(N, -z).full(), rtol=1e-07, atol=1e-09)

def test_fceg_r2_qft_unitary_and_involution_s4_5():
    for d in (2, 3, 4):
        F = qft(d)
        np.testing.assert_allclose((F.dag() @ F).full(), qeye(d).full(), rtol=1e-09, atol=1e-12)
        F4 = F @ F @ F @ F
        np.testing.assert_allclose(F4.full(), qeye(d).full(), rtol=1e-09, atol=1e-12)

def test_fceg_r2_documented_exceptions_s4_6():
    with pytest.raises(ValueError):
        jmat(0.3, 'x')
    with pytest.raises(ValueError):
        jmat(-0.5, 'x')
    with pytest.raises(ValueError):
        jmat(1.0, 'w')
    with pytest.raises(ValueError):
        destroy(3.5)
    with pytest.raises(ValueError):
        create(2.5)
    with pytest.raises(ValueError):
        fdestroy(2, -1)
    with pytest.raises(ValueError):
        fcreate(2, -1)
    with pytest.raises(ValueError):
        fdestroy(0, 0)
    with pytest.raises(ValueError):
        fdestroy(2, 5)
    with pytest.raises(TypeError):
        commutator(sigmax(), sigmay(), kind='bogus')
    with pytest.raises(ValueError):
        qeye_like(Qobj(np.zeros((2, 3))))
