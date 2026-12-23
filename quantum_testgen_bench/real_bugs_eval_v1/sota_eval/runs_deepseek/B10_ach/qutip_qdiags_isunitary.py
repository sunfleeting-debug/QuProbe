# === Segment 0 ===
import numpy as np
import pytest
from qutip.core import operators as ops
from qutip.core.qobj import Qobj

def test_qdiags_single_diagonal_s0_1_s0_1_s0_1():
    q = ops.qdiags([1, 2, 3])
    assert isinstance(q, Qobj)
    assert q.shape == (3, 3)
    assert np.allclose(q.full(), np.diag([1, 2, 3]))

def test_qdiags_offset_s0_2_s0_2_s0_2():
    q = ops.qdiags([1, 2], offsets=1, shape=(3, 3))
    expected = np.zeros((3, 3))
    expected[0, 1] = 1
    expected[1, 2] = 2
    assert np.allclose(q.full(), expected)

def test_qdiags_multiple_diagonals_s0_3_s0_3_s0_3():
    q = ops.qdiags([[1, 2, 3], [4, 5]], offsets=[0, 1])
    expected = np.diag([1, 2, 3]) + np.diag([4, 5], 1)
    assert np.allclose(q.full(), expected)

def test_qdiags_hermitian_flag_s0_4_s0_4_s0_4():
    q = ops.qdiags([1, 2, 3])
    assert bool(q.isherm) is True

def test_qdiags_non_hermitian_flag_s0_5_s0_5_s0_5():
    q = ops.qdiags([1j, 2j, 3j])
    assert bool(q.isherm) is False

def test_qdiags_unitary_flag_s0_6_s0_6_s0_6():
    q = ops.qdiags([1, -1, 1j])
    assert bool(q.isunitary) is True

def test_jmat_returns_tuple_when_which_none_s0_7_s0_7_s0_7():
    result = ops.jmat(1.0)
    assert isinstance(result, tuple)
    assert len(result) == 3
    for op in result:
        assert isinstance(op, Qobj)

def test_jmat_spin_half_s0_8_s0_8_s0_8():
    jx = ops.jmat(0.5, 'x')
    jy = ops.jmat(0.5, 'y')
    jz = ops.jmat(0.5, 'z')
    assert jx.shape == (2, 2)
    assert np.allclose(jx.full(), 0.5 * np.array([[0, 1], [1, 0]]))
    assert np.allclose(jy.full(), 0.5 * np.array([[0, -1j], [1j, 0]]))
    assert np.allclose(jz.full(), 0.5 * np.array([[1, 0], [0, -1]]))

def test_jmat_spin_one_s0_9_s0_9_s0_9():
    jz = ops.jmat(1.0, 'z')
    assert jz.shape == (3, 3)
    assert np.allclose(np.diag(jz.full()), [1, 0, -1])

def test_jmat_plus_minus_adjoint_s0_10_s0_10_s0_10():
    jp = ops.jmat(1.0, '+')
    jm = ops.jmat(1.0, '-')
    assert np.allclose(jp.full().conj().T, jm.full())

def test_jmat_commutation_relation_s0_11_s0_11_s0_11():
    jx = ops.jmat(1.0, 'x')
    jy = ops.jmat(1.0, 'y')
    jz = ops.jmat(1.0, 'z')
    comm = jx @ jy - jy @ jx
    assert np.allclose(comm.full(), (1j * jz).full())

def test_jmat_invalid_j_raises_s0_12_s0_12_s0_12():
    with pytest.raises(ValueError):
        ops.jmat(-1.0, 'x')
    with pytest.raises(ValueError):
        ops.jmat(0.3, 'x')

def test_jmat_invalid_which_raises_s0_13_s0_13_s0_13():
    with pytest.raises(ValueError):
        ops.jmat(1.0, 'w')

def test_spin_Jx_Jy_Jz_s0_14_s0_14_s0_14():
    jx = ops.spin_Jx(1.0)
    jy = ops.spin_Jy(1.0)
    jz = ops.spin_Jz(1.0)
    assert np.allclose(jx.full(), ops.jmat(1.0, 'x').full())
    assert np.allclose(jy.full(), ops.jmat(1.0, 'y').full())
    assert np.allclose(jz.full(), ops.jmat(1.0, 'z').full())

def test_spin_Jp_Jm_s0_15_s0_15_s0_15():
    jp = ops.spin_Jp(1.0)
    jm = ops.spin_Jm(1.0)
    assert np.allclose(jp.full(), ops.jmat(1.0, '+').full())
    assert np.allclose(jm.full(), ops.jmat(1.0, '-').full())

def test_spin_J_set_s0_16_s0_16_s0_16():
    result = ops.spin_J_set(1.0)
    assert isinstance(result, tuple)
    assert len(result) == 3

def test_sigmax_s0_17_s0_17_s0_17():
    sx = ops.sigmax()
    assert np.allclose(sx.full(), np.array([[0, 1], [1, 0]]))

def test_sigmay_s0_18_s0_18_s0_18():
    sy = ops.sigmay()
    assert np.allclose(sy.full(), np.array([[0, -1j], [1j, 0]]))

def test_sigmaz_s0_19_s0_19_s0_19():
    sz = ops.sigmaz()
    assert np.allclose(sz.full(), np.array([[1, 0], [0, -1]]))

def test_sigmap_sigmam_s0_20_s0_20_s0_20():
    sp = ops.sigmap()
    sm = ops.sigmam()
    assert np.allclose(sp.full(), np.array([[0, 1], [0, 0]]))
    assert np.allclose(sm.full(), np.array([[0, 0], [1, 0]]))

def test_pauli_anticommutation_s0_21_s0_21_s0_21():
    sx = ops.sigmax()
    sy = ops.sigmay()
    sz = ops.sigmaz()
    assert np.allclose((sx @ sy + sy @ sx).full(), np.zeros((2, 2)))
    assert np.allclose((sx @ sz + sz @ sx).full(), np.zeros((2, 2)))
    assert np.allclose((sy @ sz + sz @ sy).full(), np.zeros((2, 2)))

def test_destroy_s0_22_s0_22_s0_22():
    a = ops.destroy(4)
    expected = np.zeros((4, 4))
    for i in range(1, 4):
        expected[i - 1, i] = np.sqrt(i)
    assert np.allclose(a.full(), expected)

def test_create_s0_23_s0_23_s0_23():
    a = ops.create(4)
    expected = np.zeros((4, 4))
    for i in range(1, 4):
        expected[i, i - 1] = np.sqrt(i)
    assert np.allclose(a.full(), expected)

def test_create_is_destroy_adjoint_s0_24_s0_24_s0_24():
    a = ops.destroy(5)
    ad = ops.create(5)
    assert np.allclose(ad.full(), a.full().conj().T)

def test_destroy_offset_s0_25_s0_25_s0_25():
    a = ops.destroy(3, offset=2)
    expected = np.zeros((3, 3))
    for i in range(2):
        expected[i, i + 1] = np.sqrt(i + 3)
    assert np.allclose(a.full(), expected)

def test_destroy_non_integer_raises_s0_26_s0_26_s0_26():
    with pytest.raises(ValueError):
        ops.destroy(3.5)

def test_create_non_integer_raises_s0_27_s0_27_s0_27():
    with pytest.raises(ValueError):
        ops.create(3.5)

def test_fdestroy_shape_s0_28_s0_28_s0_28():
    op = ops.fdestroy(3, 0)
    assert op.shape == (8, 8)

def test_fcreate_shape_s0_29_s0_29_s0_29():
    op = ops.fcreate(3, 0)
    assert op.shape == (8, 8)

def test_fcreate_is_fdestroy_adjoint_s0_30_s0_30_s0_30():
    fd = ops.fdestroy(3, 1)
    fc = ops.fcreate(3, 1)
    assert np.allclose(fc.full(), fd.full().conj().T)

def test_f_op_invalid_site_raises_s0_31_s0_31_s0_31():
    with pytest.raises(ValueError):
        ops.fdestroy(3, -1)
    with pytest.raises(ValueError):
        ops.fdestroy(3, 3)

def test_f_op_invalid_n_sites_raises_s0_32_s0_32_s0_32():
    with pytest.raises(ValueError):
        ops.fdestroy(0, 0)

def test_qzero_s0_33_s0_33_s0_33():
    z = ops.qzero(3)
    assert z.shape == (3, 3)
    assert np.allclose(z.full(), np.zeros((3, 3)))

def test_qzero_rectangular_s0_34_s0_34_s0_34():
    z = ops.qzero(3, 4)
    assert z.shape == (3, 4)
    assert np.allclose(z.full(), np.zeros((3, 4)))

def test_qzero_like_s0_35_s0_35_s0_35():
    q = ops.qeye(3)
    z = ops.qzero_like(q)
    assert z.shape == q.shape
    assert np.allclose(z.full(), np.zeros((3, 3)))

def test_qeye_s0_36_s0_36_s0_36():
    e = ops.qeye(3)
    assert e.shape == (3, 3)
    assert np.allclose(e.full(), np.eye(3))
    assert bool(e.isherm) is True
    assert bool(e.isunitary) is True

def test_identity_alias_s0_37_s0_37_s0_37():
    assert ops.identity is ops.qeye

def test_qeye_like_s0_38_s0_38_s0_38():
    q = ops.qzero(3)
    e = ops.qeye_like(q)
    assert e.shape == q.shape
    assert np.allclose(e.full(), np.eye(3))

def test_qeye_like_non_square_raises_s0_39_s0_39_s0_39():
    q = ops.qzero(3, 4)
    with pytest.raises(ValueError):
        ops.qeye_like(q)

def test_position_s0_40_s0_40_s0_40():
    x = ops.position(4)
    a = ops.destroy(4)
    expected = np.sqrt(0.5) * (a + a.dag())
    assert np.allclose(x.full(), expected.full())
    assert bool(x.isherm) is True

def test_momentum_s0_41_s0_41_s0_41():
    p = ops.momentum(4)
    a = ops.destroy(4)
    expected = -1j * np.sqrt(0.5) * (a - a.dag())
    assert np.allclose(p.full(), expected.full())
    assert bool(p.isherm) is True

def test_num_s0_42_s0_42_s0_42():
    n = ops.num(4)
    assert np.allclose(np.diag(n.full()), [0, 1, 2, 3])

def test_num_offset_s0_43_s0_43_s0_43():
    n = ops.num(3, offset=2)
    assert np.allclose(np.diag(n.full()), [2, 3, 4])

def test_squeeze_zero_is_identity_s0_44_s0_44_s0_44():
    s = ops.squeeze(4, 0.0)
    assert np.allclose(s.full(), np.eye(4))

def test_squeeze_unitary_s0_45_s0_45_s0_45():
    s = ops.squeeze(4, 0.5)
    assert np.allclose((s.dag() @ s).full(), np.eye(4))

def test_displace_zero_is_identity_s0_46_s0_46_s0_46():
    d = ops.displace(4, 0.0)
    assert np.allclose(d.full(), np.eye(4))

def test_displace_unitary_s0_47_s0_47_s0_47():
    d = ops.displace(4, 0.5)
    assert np.allclose((d.dag() @ d).full(), np.eye(4))

def test_commutator_normal_s0_48_s0_48_s0_48():
    a = ops.sigmax()
    b = ops.sigmay()
    c = ops.commutator(a, b)
    assert np.allclose(c.full(), (a @ b - b @ a).full())

def test_commutator_anti_s0_49_s0_49_s0_49():
    a = ops.sigmax()
    b = ops.sigmay()
    c = ops.commutator(a, b, kind='anti')
    assert np.allclose(c.full(), (a @ b + b @ a).full())

def test_commutator_invalid_kind_raises_s0_50_s0_50_s0_50():
    a = ops.sigmax()
    b = ops.sigmay()
    with pytest.raises(TypeError):
        ops.commutator(a, b, kind='bogus')

def test_qutrit_ops_length_s0_51_s0_51_s0_51():
    result = ops.qutrit_ops()
    assert len(result) == 6

def test_qutrit_ops_shapes_s0_52_s0_52_s0_52():
    result = ops.qutrit_ops()
    for op in result:
        assert op.shape == (3, 3)

def test_qutrit_ops_projectors_hermitian_s0_53_s0_53_s0_53():
    result = ops.qutrit_ops()
    for op in result[:3]:
        assert bool(op.isherm) is True

def test_phase_shape_s0_54_s0_54_s0_54():
    p = ops.phase(4)
    assert p.shape == (4, 4)

def test_phase_hermitian_s0_55_s0_55_s0_55():
    p = ops.phase(4)
    assert bool(p.isherm) is True

def test_charge_default_s0_56_s0_56_s0_56():
    c = ops.charge(2)
    assert c.shape == (5, 5)
    assert np.allclose(np.diag(c.full()), [-2, -1, 0, 1, 2])

def test_charge_with_nmin_s0_57_s0_57_s0_57():
    c = ops.charge(2, Nmin=0)
    assert c.shape == (3, 3)
    assert np.allclose(np.diag(c.full()), [0, 1, 2])

def test_charge_frac_s0_58_s0_58_s0_58():
    c = ops.charge(1, frac=0.5)
    assert np.allclose(np.diag(c.full()), [-0.5, 0, 0.5])

def test_tunneling_s0_59_s0_59_s0_59():
    t = ops.tunneling(4, m=1)
    assert t.shape == (4, 4)
    assert bool(t.isherm) is True
    expected = np.zeros((4, 4))
    for i in range(3):
        expected[i, i + 1] = 1
        expected[i + 1, i] = 1
    assert np.allclose(t.full(), expected)

def test_tunneling_m2_s0_60_s0_60_s0_60():
    t = ops.tunneling(4, m=2)
    expected = np.zeros((4, 4))
    expected[0, 2] = 1
    expected[1, 3] = 1
    expected[2, 0] = 1
    expected[3, 1] = 1
    assert np.allclose(t.full(), expected)

def test_qft_shape_s0_61_s0_61_s0_61():
    f = ops.qft(4)
    assert f.shape == (4, 4)

def test_qft_unitary_s0_62_s0_62_s0_62():
    f = ops.qft(4)
    assert np.allclose((f.dag() @ f).full(), np.eye(4))

def test_qft_is_involution_up_to_swap_s0_63_s0_63_s0_63():
    f = ops.qft(4)
    f2 = f @ f
    expected = np.zeros((4, 4))
    for i in range(4):
        expected[i, -i % 4] = 1
    assert np.allclose(f2.full(), expected)

def test_swap_shape_s0_64_s0_64_s0_64():
    s = ops.swap(2, 3)
    assert s.shape == (6, 6)

def test_swap_unitary_s0_65_s0_65_s0_65():
    s = ops.swap(2, 3)
    assert np.allclose((s.dag() @ s).full(), np.eye(6))

def test_swap_1_1_is_identity_s0_66_s0_66_s0_66():
    s = ops.swap(1, 1)
    assert np.allclose(s.full(), np.eye(1))

def test_swap_hermitian_when_equal_s0_67_s0_67_s0_67():
    s = ops.swap(2, 2)
    assert bool(s.isherm) is True
import numpy as np
import pytest
from qutip.core import operators as ops
from qutip.core.qobj import Qobj

def test_qdiags_single_nonzero_offset_flags_s1_1_s0_68_s0_68():
    q = ops.qdiags([1, 2, 3], offsets=1)
    assert q.isherm is False
    assert q.isunitary is False

def test_qdiags_zero_offset_hermitian_and_unitary_flags_s1_2_s0_69_s0_69():
    q = ops.qdiags([1, -1, 1], offsets=0)
    assert bool(q.isherm) is True
    assert bool(q.isunitary) is True

def test_qdiags_zero_offset_non_unitary_s1_3_s0_70_s0_70():
    q = ops.qdiags([1, 2, 3], offsets=0)
    assert bool(q.isherm) is True
    assert bool(q.isunitary) is False

def test_qdiags_offsets_scalar_converted_to_list_s1_4_s0_71_s0_71():
    q = ops.qdiags([1, 2, 3], offsets=0)
    assert q.shape == (3, 3)

def test_qdiags_complex_diagonal_not_hermitian_s1_5_s0_72_s0_72():
    q = ops.qdiags([1j, 2j, 3j], offsets=0)
    assert bool(q.isherm) is False

def test_jmat_negative_j_raises_s1_6_s0_73_s0_73():
    with pytest.raises(ValueError, match='non-negative'):
        ops.jmat(-1, 'x')

def test_jmat_non_integer_half_integer_raises_s1_7_s0_74_s0_74():
    with pytest.raises(ValueError, match='non-negative'):
        ops.jmat(0.3, 'x')

def test_jmat_invalid_which_raises_s1_8_s0_75_s0_75():
    with pytest.raises(ValueError, match='Invalid spin operator'):
        ops.jmat(1, 'w')

def test_jmat_none_returns_tuple_of_three_s1_9_s0_76_s0_76():
    result = ops.jmat(1)
    assert isinstance(result, tuple)
    assert len(result) == 3
    for op in result:
        assert isinstance(op, Qobj)

def test_jmat_plus_minus_flags_s1_10_s0_77_s0_77():
    jp = ops.jmat(1, '+')
    jm = ops.jmat(1, '-')
    assert jp.isherm is False
    assert jp.isunitary is False
    assert jm.isherm is False
    assert jm.isunitary is False

def test_jmat_xyz_flags_s1_11_s0_78_s0_78():
    for which in ('x', 'y', 'z'):
        op = ops.jmat(1, which)
        assert op.isherm is True
        assert op.isunitary is False

def test_jmat_half_integer_dims_s1_12_s0_79_s0_79():
    op = ops.jmat(0.5, 'z')
    assert op.dims == [[2], [2]]

def test_jmat_zero_j_s1_13_s0_80_s0_80():
    op = ops.jmat(0, 'z')
    assert op.shape == (1, 1)

def test_spin_J_set_returns_three_s1_14_s0_81_s0_81():
    result = ops.spin_J_set(1)
    assert len(result) == 3

def test_spin_Jm_Jp_are_adjoints_s1_15_s0_82_s0_82():
    jm = ops.spin_Jm(1)
    jp = ops.spin_Jp(1)
    assert jm == jp.dag()

def test_spin_Jx_invalid_j_raises_s1_16_s0_83_s0_83():
    with pytest.raises(ValueError):
        ops.spin_Jx(-0.5)

def test_sigmax_sigmay_sigmaz_unitary_s1_17_s0_84_s0_84():
    for fn in (ops.sigmax, ops.sigmay, ops.sigmaz):
        op = fn()
        assert op.isunitary is True
        assert op.isherm is True

def test_sigmap_sigmam_not_hermitian_s1_18_s0_85_s0_85():
    assert ops.sigmap().isherm is False
    assert ops.sigmam().isherm is False

def test_sigmap_sigmam_adjoint_relation_s1_19_s0_86_s0_86():
    assert ops.sigmap() == ops.sigmam().dag()

def test_destroy_non_integer_N_raises_s1_20_s0_87_s0_87():
    with pytest.raises(ValueError, match='integer'):
        ops.destroy(3.5)

def test_create_non_integer_N_raises_s1_21_s0_88_s0_88():
    with pytest.raises(ValueError, match='integer'):
        ops.create(2.5)

def test_destroy_create_adjoint_relation_s1_22_s0_89_s0_89():
    a = ops.destroy(5)
    assert a.dag() == ops.create(5)

def test_destroy_with_offset_s1_23_s0_90_s0_90():
    a = ops.destroy(4, offset=2)
    assert a.shape == (4, 4)

def test_create_with_offset_s1_24_s0_91_s0_91():
    a = ops.create(4, offset=2)
    assert a.shape == (4, 4)

def test_fdestroy_negative_site_raises_s1_25_s0_92_s0_92():
    with pytest.raises(ValueError, match='less than 0'):
        ops.fdestroy(3, -1)

def test_fdestroy_zero_sites_raises_s1_26_s0_93_s0_93():
    with pytest.raises(ValueError, match='equal to or less than 0'):
        ops.fdestroy(0, 0)

def test_fdestroy_site_out_of_range_raises_s1_27_s0_94_s0_94():
    with pytest.raises(ValueError, match='not in'):
        ops.fdestroy(3, 3)

def test_fcreate_site_out_of_range_raises_s1_28_s0_95_s0_95():
    with pytest.raises(ValueError, match='not in'):
        ops.fcreate(2, 5)

def test_f_op_unknown_action_raises_s1_29_s0_96_s0_96():
    with pytest.raises(TypeError, match='Unknown operator'):
        ops._f_op(2, 0, 'bogus')

def test_fdestroy_flags_s1_30_s0_97_s0_97():
    op = ops.fdestroy(2, 0)
    assert op.isherm is False
    assert op.isunitary is False

def test_fcreate_flags_s1_31_s0_98_s0_98():
    op = ops.fcreate(2, 1)
    assert op.isherm is False
    assert op.isunitary is False

def test_qzero_square_flags_s1_32_s0_99_s0_99():
    z = ops.qzero(3)
    assert z.isherm is True
    assert z.isunitary is False
    assert z.shape == (3, 3)

def test_qzero_rectangular_s1_33_s0_100_s0_100():
    z = ops.qzero(2, 3)
    assert z.shape == (2, 3)

def test_qzero_like_preserves_dims_s1_34_s0_101_s0_101():
    ref = ops.qeye(3)
    z = ops.qzero_like(ref)
    assert z.dims == ref.dims
    assert z.isherm is True
    assert z.isunitary is False

def test_qeye_flags_s1_35_s0_102_s0_102():
    e = ops.qeye(4)
    assert e.isherm is True
    assert e.isunitary is True

def test_identity_alias_s1_36_s0_103_s0_103():
    assert ops.identity is ops.qeye

def test_qeye_like_non_square_raises_s1_37_s0_104_s0_104():
    ref = ops.qzero(2, 3)
    with pytest.raises(ValueError, match='non square'):
        ops.qeye_like(ref)

def test_qeye_like_square_s1_38_s0_105_s0_105():
    ref = ops.qeye(3)
    e = ops.qeye_like(ref)
    assert e.isherm is True
    assert e.isunitary is True
    assert e.dims == ref.dims

def test_position_flags_s1_39_s0_106_s0_106():
    x = ops.position(4)
    assert x.isherm is True
    assert x.isunitary is False

def test_momentum_flags_s1_40_s0_107_s0_107():
    p = ops.momentum(4)
    assert p.isherm is True
    assert p.isunitary is False

def test_position_momentum_commutator_s1_41_s0_108_s0_108():
    N = 5
    x = ops.position(N)
    p = ops.momentum(N)
    comm = ops.commutator(x, p)
    assert comm.shape == (N, N)

def test_num_diagonal_values_s1_42_s0_109_s0_109():
    n = ops.num(4)
    assert np.allclose(np.diag(n.full()), [0, 1, 2, 3])

def test_num_with_offset_s1_43_s0_110_s0_110():
    n = ops.num(3, offset=2)
    assert np.allclose(np.diag(n.full()), [2, 3, 4])

def test_squeeze_zero_z_hermitian_s1_44_s0_111_s0_111():
    s = ops.squeeze(4, 0.0)
    assert s.isherm is True
    assert s.isunitary is True

def test_squeeze_N2_hermitian_s1_45_s0_112_s0_112():
    s = ops.squeeze(2, 0.5)
    assert s.isherm is True

def test_squeeze_general_not_hermitian_s1_46_s0_113_s0_113():
    s = ops.squeeze(4, 0.5)
    assert s.isherm is False
    assert s.isunitary is True

def test_displace_zero_alpha_hermitian_s1_47_s0_114_s0_114():
    d = ops.displace(4, 0.0)
    assert d.isherm is True
    assert d.isunitary is True

def test_displace_nonzero_not_hermitian_s1_48_s0_115_s0_115():
    d = ops.displace(4, 0.5)
    assert d.isherm is False
    assert d.isunitary is True

def test_squeezing_returns_qobj_s1_49_s0_116_s0_116():
    a1 = ops.destroy(3)
    a2 = ops.destroy(3)
    s = ops.squeezing(a1, a2, 0.1)
    assert isinstance(s, Qobj)

def test_commutator_normal_s1_50_s0_117_s0_117():
    a = ops.destroy(3)
    b = ops.create(3)
    c = ops.commutator(a, b, kind='normal')
    assert c == a @ b - b @ a

def test_commutator_anti_s1_51_s0_118_s0_118():
    a = ops.destroy(3)
    b = ops.create(3)
    c = ops.commutator(a, b, kind='anti')
    assert c == a @ b + b @ a

def test_commutator_invalid_kind_raises_s1_52_s0_119_s0_119():
    a = ops.destroy(3)
    b = ops.create(3)
    with pytest.raises(TypeError, match='Unknown commutator kind'):
        ops.commutator(a, b, kind='bogus')

def test_qutrit_ops_returns_six_s1_53_s0_120_s0_120():
    result = ops.qutrit_ops()
    assert len(result) == 6

def test_qutrit_ops_first_three_hermitian_s1_54_s0_121_s0_121():
    result = ops.qutrit_ops()
    for op in result[:3]:
        assert op.isherm is True
        assert op.isunitary is False

def test_qutrit_ops_last_three_not_hermitian_s1_55_s0_122_s0_122():
    result = ops.qutrit_ops()
    for op in result[3:]:
        assert op.isherm is False
        assert op.isunitary is False

def test_phase_flags_s1_56_s0_123_s0_123():
    p = ops.phase(4)
    assert p.isherm is True
    assert p.isunitary is False

def test_phase_with_phi0_s1_57_s0_124_s0_124():
    p = ops.phase(4, phi0=0.5)
    assert p.shape == (4, 4)

def test_charge_default_Nmin_s1_58_s0_125_s0_125():
    c = ops.charge(2)
    assert c.shape == (5, 5)

def test_charge_frac_s1_59_s0_126_s0_126():
    c = ops.charge(1, frac=2)
    assert c.shape == (3, 3)

def test_tunneling_flags_s1_60_s0_127_s0_127():
    t = ops.tunneling(4, m=1)
    assert t.isherm is True
    assert t.isunitary is False

def test_tunneling_unitary_when_2m_equals_N_s1_61_s0_128_s0_128():
    t = ops.tunneling(4, m=2)
    assert t.isunitary is True

def test_tunneling_default_m_s1_62_s0_129_s0_129():
    t = ops.tunneling(3)
    assert t.shape == (3, 3)

def test_qft_flags_s1_63_s0_130_s0_130():
    q = ops.qft(4)
    assert q.isherm is False
    assert q.isunitary is True

def test_qft_unitary_property_s1_64_s0_131_s0_131():
    q = ops.qft(4)
    assert (q @ q.dag()).isunitary is True

def test_swap_1_1_returns_identity_s1_65_s0_132_s0_132():
    s = ops.swap(1, 1)
    assert s == ops.qeye([1, 1])

def test_swap_flags_square_s1_66_s0_133_s0_133():
    s = ops.swap(2, 2)
    assert s.isherm is True
    assert s.isunitary is True

def test_swap_flags_non_square_s1_67_s0_134_s0_134():
    s = ops.swap(2, 3)
    assert s.isherm is False
    assert s.isunitary is True

def test_swap_dims_s1_68_s0_135_s0_135():
    s = ops.swap(2, 3)
    assert s.dims == [[3, 2], [2, 3]]
import numpy as np
import pytest
from qutip import Qobj
from qutip.core import operators as ops

def test_squeeze_complex_z_matches_expected_operator_s1_1_s0_136():
    N = 4
    z = 0.3 + 0.4j
    s = ops.squeeze(N, z)
    a = ops.destroy(N)
    asq = a ** 2
    expected_op = 0.5 * np.conj(z) * asq - 0.5 * z * asq.dag()
    expected = expected_op.expm()
    assert np.allclose(s.full(), expected.full(), atol=1e-10)

def test_squeeze_complex_z_not_equal_to_mutant_form_s1_2_s0_137():
    N = 4
    z = 0.3 + 0.4j
    s = ops.squeeze(N, z)
    a = ops.destroy(N)
    asq = a ** 2
    mutant_op = 0.5 * z * asq - 0.5 * np.conj(z) * asq.dag()
    mutant = mutant_op.expm()
    assert not np.allclose(s.full(), mutant.full(), atol=1e-10)

# === Segment 1 ===
import numpy as np
from qutip.core import operators as ops

def test_displace_complex_alpha_matches_definition_s1_1():
    N = 5
    alpha = 0.3 + 0.4j
    d = ops.displace(N, alpha)
    a = ops.destroy(N)
    expected = (alpha * a.dag() - np.conj(alpha) * a).expm()
    assert np.allclose(d.full(), expected.full(), atol=1e-10)

def test_displace_complex_alpha_not_equal_to_mutant_form_s1_2():
    N = 5
    alpha = 0.3 + 0.4j
    d = ops.displace(N, alpha)
    a = ops.destroy(N)
    mutant = (alpha * a.dag() - alpha * a).expm()
    assert not np.allclose(d.full(), mutant.full(), atol=1e-10)
