# === Segment 0 ===
import numpy as np
import pytest
from qutip.core import Qobj, qeye, sigmax, sigmay, sigmaz, basis, tensor
from qutip.core.superop_reps import kraus_to_choi, kraus_to_super, to_superpauli, superpauli_to_super, to_choi, to_chi, to_super, to_kraus, to_stinespring, isqubitdims

def _identity_kraus(dim=2):
    return [qeye(dim)]

def _amplitude_damping_kraus(gamma=0.3):
    k0 = Qobj([[1, 0], [0, np.sqrt(1 - gamma)]])
    k1 = Qobj([[0, np.sqrt(gamma)], [0, 0]])
    return [k0, k1]

def _depolarizing_kraus(p=0.2):
    return [np.sqrt(1 - 3 * p / 4) * qeye(2), np.sqrt(p / 4) * sigmax(), np.sqrt(p / 4) * sigmay(), np.sqrt(p / 4) * sigmaz()]

def test_isqubitdims_single_qubit_s0_1_s0_1_s0_1_s0_1_s0_1_s0_1_s0_1_s0_1():
    assert isqubitdims([[2], [2]]) is True

def test_isqubitdims_two_qubits_s0_2_s0_2_s0_2_s0_2_s0_2_s0_2_s0_2_s0_2():
    assert isqubitdims([[2, 2], [2, 2]]) is True

def test_isqubitdims_non_power_of_two_s0_3_s0_3_s0_3_s0_3_s0_3_s0_3_s0_3_s0_3():
    assert isqubitdims([[3], [3]]) is False

def test_isqubitdims_mixed_s0_4_s0_4_s0_4_s0_4_s0_4_s0_4_s0_4_s0_4():
    assert isqubitdims([[2, 4], [2, 4]]) is True
    assert isqubitdims([[2, 3], [2, 3]]) is False

def test_kraus_to_choi_identity_s0_5_s0_5_s0_5_s0_5_s0_5_s0_5_s0_5_s0_5():
    kraus = _identity_kraus()
    choi = kraus_to_choi(kraus)
    assert choi.type == 'super'
    assert choi.superrep == 'choi'
    assert choi.shape == (4, 4)
    vec = np.array([1, 0, 0, 1], dtype=complex)
    expected = np.outer(vec, vec.conj())
    assert np.allclose(choi.full(), expected)

def test_kraus_to_choi_amplitude_damping_trace_s0_6_s0_6_s0_6_s0_6_s0_6_s0_6_s0_6_s0_6():
    kraus = _amplitude_damping_kraus(0.3)
    choi = kraus_to_choi(kraus)
    assert choi.superrep == 'choi'
    expected_trace = sum((np.trace(k.full().conj().T @ k.full()) for k in kraus))
    assert np.isclose(np.trace(choi.full()), expected_trace)

def test_kraus_to_choi_hermitian_s0_7_s0_7_s0_7_s0_7_s0_7_s0_7_s0_7_s0_7():
    kraus = _amplitude_damping_kraus(0.3)
    choi = kraus_to_choi(kraus)
    assert np.allclose(choi.full(), choi.full().conj().T)

def test_kraus_to_super_identity_s0_8_s0_8_s0_8_s0_8_s0_8_s0_8_s0_8_s0_8():
    kraus = _identity_kraus()
    sup = kraus_to_super(kraus)
    assert sup.type == 'super'
    assert sup.superrep == 'super'
    assert sup.shape == (4, 4)
    assert np.allclose(sup.full(), np.eye(4))

def test_kraus_to_super_sparse_matches_dense_s0_9_s0_9_s0_9_s0_9_s0_9_s0_9_s0_9_s0_9():
    kraus = _amplitude_damping_kraus(0.3)
    sup_dense = kraus_to_super(kraus, sparse=False)
    sup_sparse = kraus_to_super(kraus, sparse=True)
    assert np.allclose(sup_dense.full(), sup_sparse.full(), atol=1e-08)

def test_kraus_to_super_amplitude_damping_s0_10_s0_10_s0_10_s0_10_s0_10_s0_10_s0_10_s0_10():
    kraus = _amplitude_damping_kraus(0.3)
    sup = kraus_to_super(kraus)
    assert sup.superrep == 'super'
    rho = Qobj([[1, 0], [0, 0]])
    out = sup(rho)
    expected = Qobj([[1, 0], [0, 0]])
    assert np.allclose(out.full(), expected.full(), atol=1e-08)

def test_to_choi_from_choi_returns_same_s0_11_s0_11_s0_11_s0_11_s0_11_s0_11_s0_11_s0_11():
    choi = kraus_to_choi(_identity_kraus())
    out = to_choi(choi)
    assert out is choi

def test_to_choi_from_super_s0_12_s0_12_s0_12_s0_12_s0_12_s0_12_s0_12_s0_12():
    sup = kraus_to_super(_identity_kraus())
    choi = to_choi(sup)
    assert choi.superrep == 'choi'
    assert choi.shape == (4, 4)

def test_to_choi_from_oper_s0_13_s0_13_s0_13_s0_13_s0_13_s0_13_s0_13_s0_13():
    u = sigmax()
    choi = to_choi(u)
    assert choi.superrep == 'choi'
    assert choi.shape == (4, 4)

def test_to_choi_roundtrip_super_s0_14_s0_14_s0_14_s0_14_s0_14_s0_14_s0_14_s0_14():
    kraus = _amplitude_damping_kraus(0.3)
    sup = kraus_to_super(kraus)
    choi = to_choi(sup)
    sup2 = to_super(choi)
    assert np.allclose(sup.full(), sup2.full(), atol=1e-08)

def test_to_choi_unsupported_type_s0_15_s0_15_s0_15_s0_15_s0_15_s0_15_s0_15_s0_15():
    ket = basis(2, 0)
    with pytest.raises(TypeError):
        to_choi(ket)

def test_to_super_from_super_returns_same_s0_16_s0_16_s0_16_s0_16_s0_16_s0_16_s0_16_s0_16():
    sup = kraus_to_super(_identity_kraus())
    out = to_super(sup)
    assert out is sup

def test_to_super_from_choi_s0_17_s0_17_s0_17_s0_17_s0_17_s0_17_s0_17_s0_17():
    choi = kraus_to_choi(_identity_kraus())
    sup = to_super(choi)
    assert sup.superrep == 'super'
    assert np.allclose(sup.full(), np.eye(4), atol=1e-08)

def test_to_super_from_oper_s0_18_s0_18_s0_18_s0_18_s0_18_s0_18_s0_18_s0_18():
    u = sigmax()
    sup = to_super(u)
    assert sup.superrep == 'super'
    rho = Qobj([[0.3, 0.1], [0.1, 0.7]])
    out = sup(rho)
    expected = u * rho * u.dag()
    assert np.allclose(out.full(), expected.full(), atol=1e-08)

def test_to_super_unsupported_type_s0_19_s0_19_s0_19_s0_19_s0_19_s0_19_s0_19_s0_19():
    ket = basis(2, 0)
    with pytest.raises(TypeError):
        to_super(ket)

def test_to_chi_from_chi_returns_same_s0_20_s0_20_s0_20_s0_20_s0_20_s0_20_s0_20_s0_20():
    choi = kraus_to_choi(_identity_kraus())
    chi = to_chi(choi)
    out = to_chi(chi)
    assert out is chi

def test_to_chi_from_choi_s0_21_s0_21_s0_21_s0_21_s0_21_s0_21_s0_21_s0_21():
    choi = kraus_to_choi(_identity_kraus())
    chi = to_chi(choi)
    assert chi.superrep == 'chi'
    assert chi.shape == (4, 4)

def test_to_chi_from_super_s0_22_s0_22_s0_22_s0_22_s0_22_s0_22_s0_22_s0_22():
    sup = kraus_to_super(_identity_kraus())
    chi = to_chi(sup)
    assert chi.superrep == 'chi'

def test_to_chi_from_oper_s0_23_s0_23_s0_23_s0_23_s0_23_s0_23_s0_23_s0_23():
    chi = to_chi(sigmax())
    assert chi.superrep == 'chi'

def test_to_chi_roundtrip_s0_24_s0_24_s0_24_s0_24_s0_24_s0_24_s0_24_s0_24():
    kraus = _amplitude_damping_kraus(0.3)
    choi = kraus_to_choi(kraus)
    chi = to_chi(choi)
    choi2 = to_choi(chi)
    assert np.allclose(choi.full(), choi2.full(), atol=1e-08)

def test_to_chi_unsupported_type_s0_25_s0_25_s0_25_s0_25_s0_25_s0_25_s0_25_s0_25():
    ket = basis(2, 0)
    with pytest.raises(TypeError):
        to_chi(ket)

def test_to_kraus_from_oper_s0_26_s0_26_s0_26_s0_26_s0_26_s0_26_s0_26_s0_26():
    u = sigmax()
    kraus = to_kraus(u)
    assert len(kraus) == 1
    assert np.allclose(kraus[0].full(), u.full())

def test_to_kraus_from_choi_identity_s0_27_s0_27_s0_27_s0_27_s0_27_s0_27_s0_27_s0_27():
    choi = kraus_to_choi(_identity_kraus())
    kraus = to_kraus(choi)
    assert len(kraus) == 1
    k = kraus[0].full()
    assert np.allclose(k @ k.conj().T, np.eye(2), atol=1e-08)
    assert np.allclose(np.abs(k), np.eye(2), atol=1e-08)

def test_to_kraus_from_super_s0_28_s0_28_s0_28_s0_28_s0_28_s0_28_s0_28_s0_28():
    sup = kraus_to_super(_amplitude_damping_kraus(0.3))
    kraus = to_kraus(sup)
    assert len(kraus) == 2
    choi_reconstructed = kraus_to_choi(kraus)
    choi_original = to_choi(sup)
    assert np.allclose(choi_reconstructed.full(), choi_original.full(), atol=1e-08)

def test_to_kraus_unsupported_type_s0_29_s0_29_s0_29_s0_29_s0_29_s0_29_s0_29_s0_29():
    ket = basis(2, 0)
    with pytest.raises(TypeError):
        to_kraus(ket)

def test_to_stinespring_identity_s0_30_s0_30_s0_30_s0_30_s0_30_s0_30_s0_30_s0_30():
    choi = kraus_to_choi(_identity_kraus())
    A, B = to_stinespring(choi)
    assert isinstance(A, Qobj)
    assert isinstance(B, Qobj)
    assert A.shape[0] >= A.shape[1]
    assert B.shape[0] >= B.shape[1]

def test_to_stinespring_amplitude_damping_s0_31_s0_31_s0_31_s0_31_s0_31_s0_31_s0_31_s0_31():
    sup = kraus_to_super(_amplitude_damping_kraus(0.3))
    A, B = to_stinespring(sup)
    assert isinstance(A, Qobj)
    assert isinstance(B, Qobj)

def test_to_stinespring_from_oper_s0_32_s0_32_s0_32_s0_32_s0_32_s0_32_s0_32_s0_32():
    A, B = to_stinespring(sigmax())
    assert isinstance(A, Qobj)
    assert isinstance(B, Qobj)

def test_to_superpauli_identity_s0_33_s0_33_s0_33_s0_33_s0_33_s0_33_s0_33_s0_33():
    sup = kraus_to_super(_identity_kraus())
    ptm = to_superpauli(sup)
    assert ptm.superrep == 'pauli'
    assert ptm.shape == (4, 4)
    assert np.allclose(ptm.full(), np.eye(4), atol=1e-08)

def test_to_superpauli_roundtrip_s0_34_s0_34_s0_34_s0_34_s0_34_s0_34_s0_34_s0_34():
    sup = kraus_to_super(_amplitude_damping_kraus(0.3))
    ptm = to_superpauli(sup)
    sup2 = superpauli_to_super(ptm)
    assert sup2.superrep == 'super'
    assert np.allclose(sup.full(), sup2.full(), atol=1e-08)

def test_to_superpauli_non_qubit_raises_s0_35_s0_35_s0_35_s0_35_s0_35_s0_35_s0_35_s0_35():
    sup = kraus_to_super([qeye(3)])
    with pytest.raises(ValueError):
        to_superpauli(sup)

def test_superpauli_to_super_wrong_type_s0_36_s0_36_s0_36_s0_36_s0_36_s0_36_s0_36_s0_36():
    with pytest.raises(TypeError):
        superpauli_to_super(np.eye(4))

def test_superpauli_to_super_wrong_superrep_s0_37_s0_37_s0_37_s0_37_s0_37_s0_37_s0_37_s0_37():
    sup = kraus_to_super(_identity_kraus())
    with pytest.raises(ValueError):
        superpauli_to_super(sup)

def test_to_superpauli_two_qubits_s0_38_s0_38_s0_38_s0_38_s0_38_s0_38_s0_38_s0_38():
    sup = kraus_to_super([tensor(qeye(2), qeye(2))])
    ptm = to_superpauli(sup)
    assert ptm.superrep == 'pauli'
    assert ptm.shape == (16, 16)
    assert np.allclose(ptm.full(), np.eye(16), atol=1e-08)

def test_to_superpauli_depolarizing_s0_39_s0_39_s0_39_s0_39_s0_39_s0_39_s0_39_s0_39():
    sup = kraus_to_super(_depolarizing_kraus(0.2))
    ptm = to_superpauli(sup)
    assert ptm.superrep == 'pauli'
    assert np.isclose(ptm.full()[0, 0], 1.0, atol=1e-08)
    off_diag = ptm.full() - np.diag(np.diag(ptm.full()))
    assert np.allclose(off_diag, 0, atol=1e-08)
import numpy as np
import pytest
from qutip.core import data as _data
from qutip.core.dimensions import Dimensions, SuperSpace, Space, Compound, Field
from qutip.core.qobj import Qobj
from qutip.core.operators import identity, sigmax, sigmay, sigmaz
from qutip.core.states import basis
from qutip.core.superoperator import sprepost
from qutip.core import superop_reps as sr

def _depolarizing_choi(p=0.3):
    """Single-qubit depolarizing channel Choi matrix."""
    I = identity(2)
    X, Y, Z = (sigmax(), sigmay(), sigmaz())
    kraus = [np.sqrt(1 - p) * I, np.sqrt(p / 3) * X, np.sqrt(p / 3) * Y, np.sqrt(p / 3) * Z]
    return sr.kraus_to_choi(kraus)

def test_int_log_two_and_is_power_of_two_edge_cases_s1_1_s0_40_s0_40_s0_40_s0_40_s0_40_s0_40_s0_40():
    assert sr._int_log_two(1) == 0
    assert sr._int_log_two(2) == 1
    assert sr._int_log_two(8) == 3
    assert sr._is_power_of_two(1)
    assert sr._is_power_of_two(16)
    assert not sr._is_power_of_two(3)
    assert not sr._is_power_of_two(0)
    assert not sr._is_power_of_two(2.0)

def test_nq_raises_for_non_power_of_two_s1_2_s0_41_s0_41_s0_41_s0_41_s0_41_s0_41_s0_41():
    dims = [[[3], [3]], [[3], [3]]]
    with pytest.raises(ValueError, match='not an integer power of 2'):
        sr._nq(dims)

def test_to_superpauli_raises_for_non_qubit_dims_s1_3_s0_42_s0_42_s0_42_s0_42_s0_42_s0_42_s0_42():
    op = Qobj(np.eye(9), dims=[[[3], [3]], [[3], [3]]], superrep='super')
    with pytest.raises(ValueError, match='Pauli basis is only defined for qubits'):
        sr.to_superpauli(op)

def test_superpauli_roundtrip_single_qubit_s1_4_s0_43_s0_43_s0_43_s0_43_s0_43_s0_43_s0_43():
    choi = _depolarizing_choi(0.25)
    superop = sr.to_super(choi)
    ptm = sr.to_superpauli(superop)
    assert ptm.superrep == 'pauli'
    back = sr.superpauli_to_super(ptm)
    assert back.superrep == 'super'
    np.testing.assert_allclose(back.full(), superop.full(), atol=1e-10)

def test_superpauli_to_super_type_error_s1_5_s0_44_s0_44_s0_44_s0_44_s0_44_s0_44_s0_44():
    with pytest.raises(TypeError, match='must be a Qobj'):
        sr.superpauli_to_super(np.eye(4))

def test_superpauli_to_super_wrong_superrep_s1_6_s0_45_s0_45_s0_45_s0_45_s0_45_s0_45_s0_45():
    op = Qobj(np.eye(4), dims=[[[2], [2]], [[2], [2]]], superrep='super')
    with pytest.raises(ValueError, match='Pauli Transfer Matrix'):
        sr.superpauli_to_super(op)

def test_superpauli_to_super_non_qubit_dims_s1_7_s0_46_s0_46_s0_46_s0_46_s0_46_s0_46_s0_46():
    op = Qobj(np.eye(9), dims=[[[3], [3]], [[3], [3]]], superrep='pauli')
    with pytest.raises(ValueError, match='qubit systems'):
        sr.superpauli_to_super(op)

def test_kraus_to_choi_and_super_consistency_s1_8_s0_47_s0_47_s0_47_s0_47_s0_47_s0_47_s0_47():
    kraus = [identity(2), 0.5 * sigmax()]
    choi = sr.kraus_to_choi(kraus)
    assert choi.superrep == 'choi'
    superop = sr.kraus_to_super(kraus, sparse=False)
    superop_sparse = sr.kraus_to_super(kraus, sparse=True)
    np.testing.assert_allclose(superop.full(), superop_sparse.full(), atol=1e-10)
    np.testing.assert_allclose(sr.to_super(choi).full(), superop.full(), atol=1e-10)

def test_super_tofrom_choi_errors_s1_9_s0_48_s0_48_s0_48_s0_48_s0_48_s0_48_s0_48():
    op = Qobj(np.eye(2))
    with pytest.raises(ValueError, match='needs to be a superoperator'):
        sr._super_tofrom_choi(op)
    chi = Qobj(np.eye(4), dims=[[[2], [2]], [[2], [2]]], superrep='chi')
    with pytest.raises(ValueError, match='not in super or choi format'):
        sr._super_tofrom_choi(chi)

def test_to_choi_identity_and_oper_s1_10_s0_49_s0_49_s0_49_s0_49_s0_49_s0_49_s0_49():
    choi = _depolarizing_choi(0.1)
    assert sr.to_choi(choi) is choi
    superop = sr.to_super(choi)
    np.testing.assert_allclose(sr.to_choi(superop).full(), choi.full(), atol=1e-10)
    chi = sr.to_chi(choi)
    np.testing.assert_allclose(sr.to_choi(chi).full(), choi.full(), atol=1e-10)
    U = sigmax()
    choi_u = sr.to_choi(U)
    assert choi_u.superrep == 'choi'

def test_to_choi_unsupported_type_s1_11_s0_50_s0_50_s0_50_s0_50_s0_50_s0_50_s0_50():
    ket = basis(2, 0)
    with pytest.raises(TypeError, match='not supported'):
        sr.to_choi(ket)

def test_to_choi_unknown_superrep_s1_12_s0_51_s0_51_s0_51_s0_51_s0_51_s0_51_s0_51():
    op = Qobj(np.eye(4), dims=[[[2], [2]], [[2], [2]]], superrep='pauli')
    with pytest.raises(TypeError):
        sr.to_choi(op)

def test_to_chi_identity_and_oper_s1_13_s0_52_s0_52_s0_52_s0_52_s0_52_s0_52_s0_52():
    choi = _depolarizing_choi(0.2)
    chi = sr.to_chi(choi)
    assert chi.superrep == 'chi'
    assert sr.to_chi(chi) is chi
    superop = sr.to_super(choi)
    np.testing.assert_allclose(sr.to_chi(superop).full(), chi.full(), atol=1e-10)
    chi_u = sr.to_chi(sigmax())
    assert chi_u.superrep == 'chi'

def test_to_chi_unsupported_type_s1_14_s0_53_s0_53_s0_53_s0_53_s0_53_s0_53_s0_53():
    ket = basis(2, 0)
    with pytest.raises(TypeError, match='not supported'):
        sr.to_chi(ket)

def test_to_chi_unknown_superrep_s1_15_s0_54_s0_54_s0_54_s0_54_s0_54_s0_54_s0_54():
    op = Qobj(np.eye(4), dims=[[[2], [2]], [[2], [2]]], superrep='pauli')
    with pytest.raises(TypeError):
        sr.to_chi(op)

def test_to_super_identity_and_oper_s1_16_s0_55_s0_55_s0_55_s0_55_s0_55_s0_55_s0_55():
    choi = _depolarizing_choi(0.15)
    superop = sr.to_super(choi)
    assert superop.superrep == 'super'
    assert sr.to_super(superop) is superop
    chi = sr.to_chi(choi)
    np.testing.assert_allclose(sr.to_super(chi).full(), superop.full(), atol=1e-10)
    super_u = sr.to_super(sigmax())
    assert super_u.superrep == 'super'

def test_to_super_unknown_superrep_s1_17_s0_56_s0_56_s0_56_s0_56_s0_56_s0_56_s0_56():
    op = Qobj(np.eye(4), dims=[[[2], [2]], [[2], [2]]], superrep='pauli')
    with pytest.raises(ValueError, match='Unrecognized superrep'):
        sr.to_super(op)

def test_to_super_unsupported_type_s1_18_s0_57_s0_57_s0_57_s0_57_s0_57_s0_57_s0_57():
    ket = basis(2, 0)
    with pytest.raises(TypeError, match='not supported'):
        sr.to_super(ket)

def test_to_kraus_from_oper_returns_single_s1_19_s0_58_s0_58_s0_58_s0_58_s0_58_s0_58_s0_58():
    U = sigmax()
    kraus = sr.to_kraus(U)
    assert len(kraus) == 1
    np.testing.assert_allclose(kraus[0].full(), U.full())

def test_to_kraus_from_super_and_choi_s1_20_s0_59_s0_59_s0_59_s0_59_s0_59_s0_59_s0_59():
    choi = _depolarizing_choi(0.3)
    kraus_choi = sr.to_kraus(choi)
    superop = sr.to_super(choi)
    kraus_super = sr.to_kraus(superop)
    assert len(kraus_choi) == len(kraus_super)
    choi_rebuilt = sr.kraus_to_choi(kraus_choi)
    np.testing.assert_allclose(choi_rebuilt.full(), choi.full(), atol=1e-08)

def test_to_kraus_tol_filters_small_eigenvalues_s1_21_s0_60_s0_60_s0_60_s0_60_s0_60_s0_60_s0_60():
    choi = _depolarizing_choi(0.0)
    kraus = sr.to_kraus(choi, tol=10000000000.0)
    assert len(kraus) == 0

def test_to_kraus_unsupported_type_s1_22_s0_61_s0_61_s0_61_s0_61_s0_61_s0_61_s0_61():
    ket = basis(2, 0)
    with pytest.raises(TypeError, match='not supported'):
        sr.to_kraus(ket)

def test_to_stinespring_roundtrip_s1_23_s0_62_s0_62_s0_62_s0_62_s0_62_s0_62_s0_62():
    choi = _depolarizing_choi(0.2)
    A, B = sr.to_stinespring(choi)
    assert isinstance(A, Qobj)
    assert isinstance(B, Qobj)
    lhs = A * A.dag()
    rhs = B * B.dag()
    np.testing.assert_allclose(lhs.full(), rhs.full(), atol=1e-08)

def test_to_stinespring_threshold_filters_s1_24_s0_63_s0_63_s0_63_s0_63_s0_63_s0_63_s0_63():
    choi = _depolarizing_choi(0.0)
    A2, B2 = sr.to_stinespring(choi, threshold=1e-10)
    assert isinstance(A2, Qobj)

def test_generalized_kraus_errors_s1_25_s0_64_s0_64_s0_64_s0_64_s0_64_s0_64_s0_64():
    op = Qobj(np.eye(2))
    with pytest.raises(ValueError, match='Expected a Choi matrix'):
        sr._generalized_kraus(op)
    superop = Qobj(np.eye(4), dims=[[[2], [2]], [[2], [2]]], superrep='super')
    with pytest.raises(ValueError, match='Expected a Choi matrix'):
        sr._generalized_kraus(superop)

def test_choi_to_chi_and_back_roundtrip_s1_26_s0_65_s0_65_s0_65_s0_65_s0_65_s0_65_s0_65():
    choi = _depolarizing_choi(0.35)
    chi = sr._choi_to_chi(choi)
    assert chi.superrep == 'chi'
    back = sr._chi_to_choi(chi)
    assert back.superrep == 'choi'
    np.testing.assert_allclose(back.full(), choi.full(), atol=1e-10)

def test_choi_to_chi_non_qubit_raises_s1_27_s0_66_s0_66_s0_66_s0_66_s0_66_s0_66_s0_66():
    choi = Qobj(np.eye(9), dims=[[[3], [3]], [[3], [3]]], superrep='choi')
    with pytest.raises(ValueError, match='not an integer power of 2'):
        sr._choi_to_chi(choi)

def test_choi_to_kraus_tol_behavior_s1_28_s0_67_s0_67_s0_67_s0_67_s0_67_s0_67_s0_67():
    choi = _depolarizing_choi(0.0)
    kraus = sr._choi_to_kraus(choi, tol=1e-09)
    assert len(kraus) >= 1
    kraus_empty = sr._choi_to_kraus(choi, tol=10000000000.0)
    assert len(kraus_empty) == 0

def test_superpauli_basis_shape_and_dims_s1_29_s0_68_s0_68_s0_68_s0_68_s0_68_s0_68_s0_68():
    B = sr._superpauli_basis(1)
    assert B.shape == (4, 4)
    assert B.superrep == 'super'
    B2 = sr._superpauli_basis(2)
    assert B2.shape == (16, 16)

def test_to_superpauli_two_qubit_roundtrip_s1_30_s0_69_s0_69_s0_69_s0_69_s0_69_s0_69_s0_69():
    I4 = identity(4)
    superop = sr.to_super(I4)
    ptm = sr.to_superpauli(superop)
    assert ptm.superrep == 'pauli'
    back = sr.superpauli_to_super(ptm)
    np.testing.assert_allclose(back.full(), superop.full(), atol=1e-10)
import numpy as np
import pytest
from qutip import Qobj, sigmax, sigmay, sigmaz, basis, identity
import qutip.core.superop_reps as sr

def test_to_super_oper_conjugation_order_s1_1_s0_70_s0_70_s0_70_s0_70_s0_70_s0_70():
    A = Qobj(np.array([[1.0, 2.0], [3.0, 4.0]], dtype=complex))
    rho = Qobj(np.array([[0.5, 0.1 + 0.2j], [0.1 - 0.2j, 0.5]], dtype=complex))
    superop = sr.to_super(A)
    assert superop.superrep == 'super'
    expected = A * rho * A.dag()
    rho_vec = rho.full().reshape(-1, order='F')
    out_vec = superop.full() @ rho_vec
    out = Qobj(out_vec.reshape(rho.shape, order='F'))
    np.testing.assert_allclose(out.full(), expected.full(), atol=1e-10)
    wrong = A.dag() * rho * A
    assert not np.allclose(out.full(), wrong.full(), atol=1e-10)
import numpy as np
import pytest
from qutip import Qobj
import qutip.core.superop_reps as sr

def test_to_choi_oper_conjugation_order_s1_1_s0_71_s0_71_s0_71_s0_71_s0_71():
    A = Qobj(np.array([[1.0, 2.0], [3.0, 4.0]], dtype=complex))
    choi = sr.to_choi(A)
    assert choi.superrep == 'choi'
    expected = sr.to_choi(sr.sprepost(A, A.dag()))
    np.testing.assert_allclose(choi.full(), expected.full(), atol=1e-10)
    wrong = sr.to_choi(sr.sprepost(A.dag(), A))
    assert not np.allclose(choi.full(), wrong.full(), atol=1e-10)
import numpy as np
import pytest
from qutip import Qobj
import qutip.core.superop_reps as sr

def test_to_chi_oper_conjugation_order_s1_1_s1_1_s0_72_s0_72_s0_72_s0_72():
    A = Qobj(np.array([[1.0, 2.0], [3.0, 4.0]], dtype=complex))
    chi = sr.to_chi(A)
    assert chi.superrep == 'chi'
    expected = sr.to_chi(sr.sprepost(A, A.dag()))
    np.testing.assert_allclose(chi.full(), expected.full(), atol=1e-10)
    wrong = sr.to_chi(sr.sprepost(A.dag(), A))
    assert not np.allclose(chi.full(), wrong.full(), atol=1e-10)
import numpy as np
import pytest
from qutip import Qobj, sigmax, sigmay, sigmaz, identity
import qutip.core.superop_reps as sr

def test_superpauli_to_super_conjugation_order_s1_1_s0_72_s1_1_s0_73_s0_73_s0_73():
    A = Qobj(np.array([[1.0, 2.0], [3.0, 4.0]], dtype=complex))
    superop = sr.to_super(A)
    ptm = sr.to_superpauli(superop)
    assert ptm.superrep == 'pauli'
    back = sr.superpauli_to_super(ptm)
    assert back.superrep == 'super'
    np.testing.assert_allclose(back.full(), superop.full(), atol=1e-10)
    nq = 1
    B = sr._superpauli_basis(nq) * 2 ** (-0.5 * nq)
    B.dims = ptm.dims
    wrong = B.dag() @ ptm @ B
    assert not np.allclose(back.full(), wrong.full(), atol=1e-10)
import numpy as np
from qutip import Qobj
import qutip.core.superop_reps as sr

def test_to_kraus_oper_returns_original_not_adjoint_s1_1_s0_74_s0_74():
    A = Qobj(np.array([[1.0, 2.0], [3.0, 4.0]], dtype=complex))
    kraus = sr.to_kraus(A)
    assert len(kraus) == 1
    np.testing.assert_allclose(kraus[0].full(), A.full(), atol=1e-10)
    assert not np.allclose(kraus[0].full(), A.dag().full(), atol=1e-10)
import numpy as np
from qutip import Qobj
import qutip.core.superop_reps as sr

def test_to_stinespring_threshold_not_scaled_s1_1_s0_75():
    threshold = 1e-10
    small = 5e-10
    choi = Qobj(np.diag([1.0, small, 0.0, 0.0]).astype(complex))
    choi.dims = [[[2], [2]], [[2], [2]]]
    choi.superrep = 'choi'
    A_orig, B_orig = sr._choi_to_stinespring(choi, threshold)
    A_mut, B_mut = sr._choi_to_stinespring(choi, threshold * 10)
    assert A_orig.shape != A_mut.shape or B_orig.shape != B_mut.shape
    superop = sr.to_super(choi)
    A_pub, B_pub = sr.to_stinespring(superop, threshold)
    np.testing.assert_allclose(A_pub.full(), A_orig.full(), atol=1e-12)
    np.testing.assert_allclose(B_pub.full(), B_orig.full(), atol=1e-12)

# === Segment 1 ===
import numpy as np
from qutip import Qobj
import qutip.core.superop_reps as sr

def test_generalized_kraus_threshold_boundary_excludes_equal_singular_value_s1_1():
    threshold = 1e-10
    diag = np.array([1.0, threshold, 0.0, 0.0], dtype=complex)
    choi = Qobj(np.diag(diag))
    choi.dims = [[[2], [2]], [[2], [2]]]
    choi.superrep = 'choi'
    kU, kV = sr._generalized_kraus(choi, threshold=threshold)
    assert len(kU) == 1, f'Expected 1 Kraus operator, got {len(kU)}'
    assert len(kV) == 1, f'Expected 1 Kraus operator, got {len(kV)}'
