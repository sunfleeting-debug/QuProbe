# === Segment 0 ===
import numpy as np
import pytest
from qutip.core import operators as ops
from qutip.core.qobj import Qobj

def test_qdiags_single_diagonal_s0_1_s0_1():
    q = ops.qdiags([1, 2, 3])
    assert isinstance(q, Qobj)
    assert q.shape == (3, 3)
    assert np.allclose(q.full(), np.diag([1, 2, 3]))

def test_qdiags_offdiagonal_s0_2_s0_2():
    q = ops.qdiags([1, 2], offsets=1, shape=(3, 3))
    expected = np.zeros((3, 3))
    expected[0, 1] = 1
    expected[1, 2] = 2
    assert np.allclose(q.full(), expected)

def test_qdiags_multiple_offsets_s0_3_s0_3():
    q = ops.qdiags([[1, 2, 3], [4, 5]], offsets=[0, 1], shape=(3, 3))
    expected = np.diag([1, 2, 3]) + np.diag([4, 5], 1)
    assert np.allclose(q.full(), expected)

def test_qdiags_hermitian_flag_s0_4_s0_4():
    q = ops.qdiags([1, 2, 3])
    assert bool(q.isherm) is True

def test_qdiags_non_hermitian_flag_s0_5_s0_5():
    q = ops.qdiags([1j, 2j, 3j])
    assert bool(q.isherm) is False

def test_jmat_returns_tuple_when_which_none_s0_6_s0_6():
    result = ops.jmat(1.0)
    assert isinstance(result, tuple)
    assert len(result) == 3
    for op in result:
        assert isinstance(op, Qobj)

def test_jmat_spin_half_s0_7_s0_7():
    jx = ops.jmat(0.5, 'x')
    jy = ops.jmat(0.5, 'y')
    jz = ops.jmat(0.5, 'z')
    assert jx.shape == (2, 2)
    assert jy.shape == (2, 2)
    assert jz.shape == (2, 2)
    assert np.allclose(np.sort(np.linalg.eigvalsh(jz.full())), [-0.5, 0.5])

def test_jmat_commutation_relation_s0_8_s0_8():
    jx = ops.jmat(1.0, 'x')
    jy = ops.jmat(1.0, 'y')
    jz = ops.jmat(1.0, 'z')
    comm = jx @ jy - jy @ jx
    assert np.allclose(comm.full(), (1j * jz).full())

def test_jmat_plus_minus_adjoint_s0_9_s0_9():
    jp = ops.jmat(1.0, '+')
    jm = ops.jmat(1.0, '-')
    assert np.allclose(jp.full(), jm.dag().full())

def test_jmat_invalid_j_raises_s0_10_s0_10():
    with pytest.raises(ValueError):
        ops.jmat(-1.0, 'x')
    with pytest.raises(ValueError):
        ops.jmat(0.3, 'x')

def test_jmat_invalid_which_raises_s0_11_s0_11():
    with pytest.raises(ValueError):
        ops.jmat(1.0, 'w')

def test_spin_Jx_Jy_Jz_s0_12_s0_12():
    jx = ops.spin_Jx(1.0)
    jy = ops.spin_Jy(1.0)
    jz = ops.spin_Jz(1.0)
    assert jx.shape == (3, 3)
    assert jy.shape == (3, 3)
    assert jz.shape == (3, 3)

def test_spin_Jp_Jm_s0_13_s0_13():
    jp = ops.spin_Jp(1.0)
    jm = ops.spin_Jm(1.0)
    assert np.allclose(jp.full(), jm.dag().full())

def test_spin_J_set_s0_14_s0_14():
    result = ops.spin_J_set(1.0)
    assert isinstance(result, tuple)
    assert len(result) == 3

def test_sigmax_sigmay_sigmaz_s0_15_s0_15():
    sx = ops.sigmax()
    sy = ops.sigmay()
    sz = ops.sigmaz()
    assert np.allclose(sx.full(), [[0, 1], [1, 0]])
    assert np.allclose(sy.full(), [[0, -1j], [1j, 0]])
    assert np.allclose(sz.full(), [[1, 0], [0, -1]])

def test_sigmap_sigmam_s0_16_s0_16():
    sp = ops.sigmap()
    sm = ops.sigmam()
    assert np.allclose(sp.full(), [[0, 1], [0, 0]])
    assert np.allclose(sm.full(), [[0, 0], [1, 0]])

def test_pauli_anticommutation_s0_17_s0_17():
    sx = ops.sigmax()
    sy = ops.sigmay()
    sz = ops.sigmaz()
    assert np.allclose((sx @ sy + sy @ sx).full(), 0)
    assert np.allclose((sx @ sz + sz @ sx).full(), 0)
    assert np.allclose((sy @ sz + sz @ sy).full(), 0)

def test_destroy_create_shapes_s0_18_s0_18():
    a = ops.destroy(5)
    ad = ops.create(5)
    assert a.shape == (5, 5)
    assert ad.shape == (5, 5)

def test_destroy_create_adjoint_s0_19_s0_19():
    a = ops.destroy(5)
    ad = ops.create(5)
    assert np.allclose(a.full(), ad.dag().full())

def test_destroy_entries_s0_20_s0_20():
    a = ops.destroy(4)
    expected = np.zeros((4, 4), dtype=complex)
    for n in range(1, 4):
        expected[n - 1, n] = np.sqrt(n)
    assert np.allclose(a.full(), expected)

def test_destroy_offset_s0_21_s0_21():
    a = ops.destroy(3, offset=2)
    expected = np.zeros((3, 3), dtype=complex)
    for n in range(1, 3):
        expected[n - 1, n] = np.sqrt(n + 2)
    assert np.allclose(a.full(), expected)

def test_destroy_non_integer_raises_s0_22_s0_22():
    with pytest.raises(ValueError):
        ops.destroy(3.5)

def test_create_non_integer_raises_s0_23_s0_23():
    with pytest.raises(ValueError):
        ops.create(3.5)

def test_fdestroy_fcreate_shapes_s0_24_s0_24():
    fd = ops.fdestroy(3, 0)
    fc = ops.fcreate(3, 0)
    assert fd.shape == (8, 8)
    assert fc.shape == (8, 8)

def test_fdestroy_fcreate_adjoint_s0_25_s0_25():
    fd = ops.fdestroy(3, 1)
    fc = ops.fcreate(3, 1)
    assert np.allclose(fd.full(), fc.dag().full())

def test_fdestroy_invalid_site_raises_s0_26_s0_26():
    with pytest.raises(ValueError):
        ops.fdestroy(3, -1)
    with pytest.raises(ValueError):
        ops.fdestroy(3, 3)
    with pytest.raises(ValueError):
        ops.fdestroy(0, 0)

def test_qzero_square_s0_27_s0_27():
    z = ops.qzero(3)
    assert z.shape == (3, 3)
    assert np.allclose(z.full(), 0)

def test_qzero_rectangular_s0_28_s0_28():
    z = ops.qzero(3, 4)
    assert z.shape == (3, 4)
    assert np.allclose(z.full(), 0)

def test_qzero_like_s0_29_s0_29():
    a = ops.destroy(4)
    z = ops.qzero_like(a)
    assert z.shape == a.shape
    assert np.allclose(z.full(), 0)

def test_qeye_s0_30_s0_30():
    e = ops.qeye(4)
    assert e.shape == (4, 4)
    assert np.allclose(e.full(), np.eye(4))
    assert bool(e.isherm) is True
    assert bool(e.isunitary) is True

def test_identity_alias_s0_31_s0_31():
    assert ops.identity is ops.qeye

def test_qeye_like_s0_32_s0_32():
    a = ops.destroy(4)
    e = ops.qeye_like(a)
    assert e.shape == a.shape
    assert np.allclose(e.full(), np.eye(4))

def test_qeye_like_non_square_raises_s0_33_s0_33():
    z = ops.qzero(3, 4)
    with pytest.raises(ValueError):
        ops.qeye_like(z)

def test_position_momentum_hermitian_s0_34_s0_34():
    x = ops.position(5)
    p = ops.momentum(5)
    assert bool(x.isherm) is True
    assert bool(p.isherm) is True
    assert x.shape == (5, 5)
    assert p.shape == (5, 5)

def test_position_momentum_commutator_s0_35_s0_35():
    N = 6
    x = ops.position(N)
    p = ops.momentum(N)
    comm = x @ p - p @ x
    expected = 1j * np.eye(N)
    expected[-1, -1] = 1j * (1 - N)
    assert np.allclose(comm.full(), expected)

def test_num_s0_36_s0_36():
    n = ops.num(5)
    assert n.shape == (5, 5)
    assert np.allclose(n.full(), np.diag([0, 1, 2, 3, 4]))

def test_num_offset_s0_37_s0_37():
    n = ops.num(3, offset=2)
    assert np.allclose(n.full(), np.diag([2, 3, 4]))

def test_squeeze_unitary_s0_38_s0_38():
    s = ops.squeeze(5, 0.5)
    assert s.shape == (5, 5)
    assert bool(s.isunitary) is True

def test_squeeze_zero_is_identity_s0_39_s0_39():
    s = ops.squeeze(5, 0.0)
    assert np.allclose(s.full(), np.eye(5))

def test_squeezing_generalized_s0_40_s0_40():
    a1 = ops.destroy(3)
    a2 = ops.destroy(3)
    s = ops.squeezing(a1, a2, 0.3)
    assert isinstance(s, Qobj)
    assert s.shape == (3, 3)

def test_displace_unitary_s0_41_s0_41():
    d = ops.displace(5, 0.5)
    assert d.shape == (5, 5)
    assert bool(d.isunitary) is True

def test_displace_zero_is_identity_s0_42_s0_42():
    d = ops.displace(5, 0.0)
    assert np.allclose(d.full(), np.eye(5))

def test_commutator_normal_s0_43_s0_43():
    sx = ops.sigmax()
    sy = ops.sigmay()
    c = ops.commutator(sx, sy)
    assert np.allclose(c.full(), (2j * ops.sigmaz()).full())

def test_commutator_anti_s0_44_s0_44():
    sx = ops.sigmax()
    sy = ops.sigmay()
    c = ops.commutator(sx, sy, kind='anti')
    assert np.allclose(c.full(), 0)

def test_commutator_invalid_kind_raises_s0_45_s0_45():
    sx = ops.sigmax()
    with pytest.raises(TypeError):
        ops.commutator(sx, sx, kind='bogus')

def test_qutrit_ops_s0_46_s0_46():
    result = ops.qutrit_ops()
    assert isinstance(result, list)
    assert len(result) == 6
    for op in result:
        assert isinstance(op, Qobj)
        assert op.shape == (3, 3)

def test_phase_s0_47_s0_47():
    p = ops.phase(4)
    assert p.shape == (4, 4)
    assert bool(p.isherm) is True

def test_charge_default_s0_48_s0_48():
    c = ops.charge(2)
    assert c.shape == (5, 5)
    assert np.allclose(np.diag(c.full()), [-2, -1, 0, 1, 2])

def test_charge_with_nmin_s0_49_s0_49():
    c = ops.charge(2, Nmin=0)
    assert c.shape == (3, 3)
    assert np.allclose(np.diag(c.full()), [0, 1, 2])

def test_charge_frac_s0_50_s0_50():
    c = ops.charge(1, frac=0.5)
    assert np.allclose(np.diag(c.full()), [-0.5, 0, 0.5])

def test_tunneling_s0_51_s0_51():
    t = ops.tunneling(4, m=1)
    assert t.shape == (4, 4)
    assert bool(t.isherm) is True
    expected = np.zeros((4, 4))
    for i in range(3):
        expected[i, i + 1] = 1
        expected[i + 1, i] = 1
    assert np.allclose(t.full(), expected)

def test_qft_unitary_s0_52_s0_52():
    f = ops.qft(4)
    assert f.shape == (4, 4)
    assert bool(f.isunitary) is True
    assert np.allclose((f @ f.dag()).full(), np.eye(4))

def test_qft_entries_s0_53_s0_53():
    f = ops.qft(2)
    expected = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    assert np.allclose(f.full(), expected)

def test_swap_s0_54_s0_54():
    s = ops.swap(2, 3)
    assert s.shape == (6, 6)
    assert bool(s.isunitary) is True

def test_swap_1_1_s0_55_s0_55():
    s = ops.swap(1, 1)
    assert s.shape == (1, 1)
    assert np.allclose(s.full(), [[1]])

def test_swap_hermitian_when_equal_s0_56_s0_56():
    s = ops.swap(2, 2)
    assert bool(s.isherm) is True
import numpy as np
import pytest
from qutip.core import operators as ops
from qutip.core.qobj import Qobj

def test_qdiags_single_nonzero_offset_flags_s1_1_s0_57():
    q = ops.qdiags([1, 2, 3], offsets=1)
    assert q.isherm is False
    assert q.isunitary is False

def test_qdiags_zero_offset_hermitian_and_unitary_detection_s1_2_s0_58():
    q = ops.qdiags([1, 1, 1], offsets=0)
    assert bool(q.isherm) is True
    assert bool(q.isunitary) is True
    q2 = ops.qdiags([1j, 1j, 1j], offsets=0)
    assert bool(q2.isherm) is False
    assert bool(q2.isunitary) is True

def test_qdiags_offsets_scalar_converted_to_list_s1_3_s0_59():
    q = ops.qdiags([1, 2, 3], offsets=0)
    assert q.shape == (3, 3)

@pytest.mark.parametrize('j', [-1, -0.5, 0.3, 1.25])
def test_jmat_invalid_j_raises_s1_4_s0_60(j):
    with pytest.raises(ValueError, match='non-negative integer or half-integer'):
        ops.jmat(j, 'x')

def test_jmat_invalid_which_raises_s1_5_s0_61():
    with pytest.raises(ValueError, match='Invalid spin operator'):
        ops.jmat(1, 'q')

def test_jmat_none_returns_tuple_of_three_s1_6_s0_62():
    result = ops.jmat(1)
    assert isinstance(result, tuple)
    assert len(result) == 3
    for op in result:
        assert isinstance(op, Qobj)

def test_jmat_plus_minus_adjoint_relationship_s1_7_s0_63():
    jp = ops.jmat(1.5, '+')
    jm = ops.jmat(1.5, '-')
    assert jp.isherm is False
    assert jm.isherm is False
    assert jp.isunitary is False
    assert jm.isunitary is False
    np.testing.assert_allclose(jp.full(), jm.full().conj().T, atol=1e-12)

def test_jmat_z_diagonal_values_s1_8_s0_64():
    jz = ops.jmat(1, 'z')
    np.testing.assert_allclose(np.diag(jz.full()), [1, 0, -1], atol=1e-12)
    assert jz.isherm is True

def test_jmat_half_integer_dims_s1_9_s0_65():
    jx = ops.jmat(0.5, 'x')
    assert jx.dims == [[2], [2]]

def test_spin_J_set_returns_three_s1_10_s0_66():
    s = ops.spin_J_set(1)
    assert isinstance(s, tuple)
    assert len(s) == 3

def test_spin_Jm_Jp_are_adjoints_s1_11_s0_67():
    jm = ops.spin_Jm(2)
    jp = ops.spin_Jp(2)
    np.testing.assert_allclose(jm.full(), jp.full().conj().T, atol=1e-12)

def test_sigmap_sigmam_adjoint_s1_12_s0_68():
    sp = ops.sigmap()
    sm = ops.sigmam()
    np.testing.assert_allclose(sp.full(), sm.full().conj().T, atol=1e-12)

def test_sigmax_sigmay_sigmaz_unitary_s1_13_s0_69():
    for fn in (ops.sigmax, ops.sigmay, ops.sigmaz):
        s = fn()
        assert s.isunitary is True
        assert s.isherm is True

def test_sigma_anticommutation_s1_14_s0_70():
    sx, sy, sz = (ops.sigmax(), ops.sigmay(), ops.sigmaz())
    zero = np.zeros((2, 2), dtype=complex)
    np.testing.assert_allclose((sx @ sy + sy @ sx).full(), zero, atol=1e-12)
    np.testing.assert_allclose((sy @ sz + sz @ sy).full(), zero, atol=1e-12)
    np.testing.assert_allclose((sz @ sx + sx @ sz).full(), zero, atol=1e-12)

@pytest.mark.parametrize('N', [2.5, '5', None])
def test_destroy_non_integer_N_raises_s1_15_s0_71(N):
    with pytest.raises(ValueError, match='Hilbert space dimension must be integer'):
        ops.destroy(N)

@pytest.mark.parametrize('N', [2.5, '5', None])
def test_create_non_integer_N_raises_s1_16_s0_72(N):
    with pytest.raises(ValueError, match='Hilbert space dimension must be integer'):
        ops.create(N)

def test_destroy_create_offset_s1_17_s0_73():
    a = ops.destroy(4, offset=2)
    ad = ops.create(4, offset=2)
    np.testing.assert_allclose(a.full(), ad.full().conj().T, atol=1e-12)
    assert np.isclose(a.full()[0, 1], np.sqrt(3))

def test_fdestroy_negative_site_raises_s1_18_s0_74():
    with pytest.raises(ValueError, match='cannot be'):
        ops.fdestroy(3, -1)

def test_fdestroy_zero_sites_raises_s1_19_s0_75():
    with pytest.raises(ValueError, match='cannot be equal to or less than 0'):
        ops.fdestroy(0, 0)

def test_fdestroy_site_out_of_range_raises_s1_20_s0_76():
    with pytest.raises(ValueError, match='not in'):
        ops.fdestroy(3, 3)

def test_f_op_unknown_action_raises_s1_21_s0_77():
    with pytest.raises(TypeError, match='Unknown operator'):
        ops._f_op(3, 0, 'bogus')

def test_fcreate_fdestroy_flags_s1_22_s0_78():
    fc = ops.fcreate(3, 1)
    fd = ops.fdestroy(3, 1)
    assert fc.isherm is False
    assert fd.isherm is False
    assert fc.isunitary is False
    assert fd.isunitary is False

def test_qzero_rectangular_isherm_false_s1_23_s0_79():
    z = ops.qzero([2], [3])
    assert z.shape == (2, 3)
    assert z.isherm is False
    assert z.isunitary is False

def test_qzero_square_isherm_true_s1_24_s0_80():
    z = ops.qzero([3])
    assert z.isherm is True
    assert z.isunitary is False

def test_qzero_like_preserves_dims_and_dtype_s1_25_s0_81():
    ref = ops.qeye([2, 3])
    z = ops.qzero_like(ref)
    assert z.dims == ref.dims
    assert z.dtype == ref.dtype
    assert z.isherm is True
    assert z.isunitary is False

def test_qzero_like_nonsquare_isherm_false_s1_26_s0_82():
    ref = ops.qzero([2], [3])
    z = ops.qzero_like(ref)
    assert z.isherm is False

def test_qeye_flags_s1_27_s0_83():
    e = ops.qeye([2, 3])
    assert e.isherm is True
    assert e.isunitary is True
    assert e.shape == (6, 6)

def test_identity_alias_is_qeye_s1_28_s0_84():
    assert ops.identity is ops.qeye

def test_qeye_like_nonsquare_raises_s1_29_s0_85():
    ref = ops.qzero([2], [3])
    with pytest.raises(ValueError, match='non square matrix'):
        ops.qeye_like(ref)

def test_qeye_like_square_s1_30_s0_86():
    ref = ops.qzero([2, 3])
    e = ops.qeye_like(ref)
    assert e.isherm is True
    assert e.isunitary is True
    assert e.dims == ref.dims

def test_position_momentum_hermitian_s1_31_s0_87():
    x = ops.position(5)
    p = ops.momentum(5)
    assert x.isherm is True
    assert p.isherm is True
    assert x.isunitary is False
    assert p.isunitary is False

def test_num_offset_s1_32_s0_88():
    n = ops.num(4, offset=2)
    np.testing.assert_allclose(np.diag(n.full()), [2, 3, 4, 5], atol=1e-12)

def test_squeeze_zero_z_isherm_true_s1_33_s0_89():
    s = ops.squeeze(4, 0.0)
    assert s.isherm is True
    assert s.isunitary is True

def test_squeeze_N2_isherm_true_s1_34_s0_90():
    s = ops.squeeze(2, 0.5)
    assert s.isherm is True

def test_squeeze_general_isherm_false_s1_35_s0_91():
    s = ops.squeeze(4, 0.5)
    assert s.isherm is False
    assert s.isunitary is True

def test_displace_zero_alpha_isherm_true_s1_36_s0_92():
    d = ops.displace(4, 0.0)
    assert d.isherm is True
    assert d.isunitary is True

def test_displace_nonzero_alpha_isherm_false_s1_37_s0_93():
    d = ops.displace(4, 0.5)
    assert d.isherm is False
    assert d.isunitary is True

def test_squeezing_returns_qobj_s1_38_s0_94():
    a1 = ops.destroy(3)
    a2 = ops.destroy(3)
    s = ops.squeezing(a1, a2, 0.1)
    assert isinstance(s, Qobj)

def test_commutator_anti_s1_39_s0_95():
    sx = ops.sigmax()
    sy = ops.sigmay()
    anti = ops.commutator(sx, sy, kind='anti')
    np.testing.assert_allclose(anti.full(), np.zeros((2, 2)), atol=1e-12)

def test_commutator_invalid_kind_raises_s1_40_s0_96():
    sx = ops.sigmax()
    with pytest.raises(TypeError, match='Unknown commutator kind'):
        ops.commutator(sx, sx, kind='weird')

def test_qutrit_ops_length_and_flags_s1_41_s0_97():
    out = ops.qutrit_ops()
    assert len(out) == 6
    for op in out[:3]:
        assert op.isherm is True
        assert op.isunitary is False
    for op in out[3:]:
        assert op.isherm is False
        assert op.isunitary is False

def test_phase_flags_and_shape_s1_42_s0_98():
    p = ops.phase(4)
    assert p.shape == (4, 4)
    assert p.isherm is True
    assert p.isunitary is False

def test_phase_phi0_shift_s1_43_s0_99():
    p0 = ops.phase(4, phi0=0.0)
    p1 = ops.phase(4, phi0=0.5)
    assert not np.allclose(p0.full(), p1.full())

def test_charge_default_Nmin_s1_44_s0_100():
    c = ops.charge(2)
    np.testing.assert_allclose(np.diag(c.full()), [-2, -1, 0, 1, 2], atol=1e-12)

def test_charge_not_unitary_large_s1_45_s0_101():
    c = ops.charge(3)
    assert c.isunitary is False

def test_charge_frac_s1_46_s0_102():
    c = ops.charge(1, frac=0.5)
    np.testing.assert_allclose(np.diag(c.full()), [-0.5, 0.0, 0.5], atol=1e-12)

def test_tunneling_flags_s1_47_s0_103():
    t = ops.tunneling(4, m=1)
    assert t.isherm is True
    assert t.isunitary is False

def test_tunneling_unitary_when_2m_equals_N_s1_48_s0_104():
    t = ops.tunneling(4, m=2)
    assert t.isunitary is True

def test_qft_unitary_and_flags_s1_49_s0_105():
    f = ops.qft(4)
    assert f.isherm is False
    assert f.isunitary is True
    np.testing.assert_allclose((f @ f.dag()).full(), np.eye(4), atol=1e-12)

def test_swap_1_1_returns_eye_s1_50_s0_106():
    s = ops.swap(1, 1)
    assert s.isherm is True
    assert s.isunitary is True
    np.testing.assert_allclose(s.full(), np.eye(1), atol=1e-12)

def test_swap_flags_square_s1_51_s0_107():
    s = ops.swap(2, 2)
    assert s.isherm is True
    assert s.isunitary is True
    assert s.dims == [[2, 2], [2, 2]]

def test_swap_flags_nonsquare_s1_52_s0_108():
    s = ops.swap(2, 3)
    assert s.isherm is False
    assert s.isunitary is True
    assert s.dims == [[3, 2], [2, 3]]

# === Segment 1 ===
import numpy as np
import pytest
from qutip import Qobj
from qutip.core import operators as ops

def test_displace_complex_alpha_matches_definition_s1_1():
    alpha = 0.3 + 0.4j
    N = 6
    d = ops.displace(N, alpha)
    a = ops.destroy(N)
    expected = (alpha * a.dag() - np.conj(alpha) * a).expm()
    np.testing.assert_allclose(d.full(), expected.full(), atol=1e-12)

def test_displace_complex_alpha_unitary_and_adjoint_relation_s1_2():
    alpha = 0.25 - 0.5j
    N = 5
    d = ops.displace(N, alpha)
    d_dag = ops.displace(N, -alpha)
    np.testing.assert_allclose(d.dag().full(), d_dag.full(), atol=1e-12)
    np.testing.assert_allclose((d @ d.dag()).full(), np.eye(N), atol=1e-12)
