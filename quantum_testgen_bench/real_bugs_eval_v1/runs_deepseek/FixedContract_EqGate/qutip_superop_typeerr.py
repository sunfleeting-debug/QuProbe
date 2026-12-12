# === Segment 0 ===
import numpy as np
import pytest
import qutip
from qutip.core.superop_reps import kraus_to_choi, kraus_to_super, to_superpauli, superpauli_to_super, to_choi, to_chi, to_super, to_kraus, to_stinespring, isqubitdims
from qutip.core.qobj import Qobj
from qutip.core.operators import sigmax, sigmay, sigmaz, identity
from qutip.core.states import basis

def _random_unitary(dim, rng):
    """Random unitary via QR of a complex Gaussian matrix."""
    z = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    q, r = np.linalg.qr(z)
    d = np.diagonal(r)
    ph = d / np.abs(d)
    return q * ph

def _amplitude_damping_kraus(gamma):
    k0 = Qobj(np.array([[1, 0], [0, np.sqrt(1 - gamma)]]))
    k1 = Qobj(np.array([[0, np.sqrt(gamma)], [0, 0]]))
    return [k0, k1]

def _assert_qobj_close(a, b, atol=1e-09):
    assert a.dims == b.dims
    assert np.allclose(a.full(), b.full(), atol=atol)

def test_isqubitdims_powers_of_two_s0_1():
    assert isqubitdims([[2], [2]])
    assert isqubitdims([[4], [4]])
    assert isqubitdims([[2, 2], [2, 2]])
    assert isqubitdims([[8], [8]])

def test_isqubitdims_non_powers_of_two_s0_2():
    assert not isqubitdims([[3], [3]])
    assert not isqubitdims([[2, 3], [2, 3]])
    assert not isqubitdims([[6], [6]])

def test_isqubitdims_accepts_dimensions_object_s0_3():
    dims = qutip.core.dimensions.Dimensions([[2], [2]])
    assert isqubitdims(dims)

def test_kraus_to_choi_identity_channel_s0_4():
    k = [Qobj(np.eye(2))]
    choi = kraus_to_choi(k)
    assert choi.type == 'super'
    assert choi.superrep == 'choi'
    expected = np.zeros((4, 4), dtype=complex)
    for i in range(2):
        for j in range(2):
            expected[i * 2 + i, j * 2 + j] = 1.0
    assert np.allclose(choi.full(), expected, atol=1e-12)

def test_kraus_to_choi_trace_preserving_s0_5():
    gamma = 0.3
    kraus = _amplitude_damping_kraus(gamma)
    choi = kraus_to_choi(kraus)
    pt = choi.ptrace(0)
    assert np.allclose(pt.full(), np.eye(2), atol=1e-12)

def test_kraus_to_choi_hermitian_s0_6():
    kraus = _amplitude_damping_kraus(0.5)
    choi = kraus_to_choi(kraus)
    assert np.allclose(choi.full(), choi.full().conj().T, atol=1e-12)

def test_kraus_to_super_matches_choi_conversion_s0_7():
    kraus = _amplitude_damping_kraus(0.4)
    sup = kraus_to_super(kraus)
    choi = kraus_to_choi(kraus)
    assert sup.superrep == 'super'
    assert np.allclose(sup.full(), to_super(choi).full(), atol=1e-10)

def test_kraus_to_super_sparse_matches_dense_s0_8():
    kraus = _amplitude_damping_kraus(0.25)
    sup_dense = kraus_to_super(kraus, sparse=False)
    sup_sparse = kraus_to_super(kraus, sparse=True)
    assert np.allclose(sup_dense.full(), sup_sparse.full(), atol=1e-10)

def test_kraus_to_super_identity_s0_9():
    sup = kraus_to_super([Qobj(np.eye(2))])
    assert np.allclose(sup.full(), np.eye(4), atol=1e-12)

def test_to_choi_from_super_roundtrip_s0_10():
    kraus = _amplitude_damping_kraus(0.2)
    sup = kraus_to_super(kraus)
    choi = to_choi(sup)
    assert choi.superrep == 'choi'
    back = to_super(choi)
    assert np.allclose(back.full(), sup.full(), atol=1e-10)

def test_to_choi_from_oper_unitary_s0_11():
    u = Qobj(_random_unitary(2, np.random.default_rng(42)))
    choi = to_choi(u)
    assert choi.superrep == 'choi'
    uvec = u.full().reshape(-1, order='F')
    expected = np.outer(uvec, uvec.conj())
    assert np.allclose(choi.full(), expected, atol=1e-10)

def test_to_choi_identity_on_choi_s0_12():
    kraus = _amplitude_damping_kraus(0.1)
    choi = kraus_to_choi(kraus)
    assert to_choi(choi) is choi

def test_to_super_identity_on_super_s0_13():
    sup = kraus_to_super(_amplitude_damping_kraus(0.1))
    assert to_super(sup) is sup

def test_to_chi_identity_on_chi_s0_14():
    sup = kraus_to_super(_amplitude_damping_kraus(0.1))
    chi = to_chi(sup)
    assert chi.superrep == 'chi'
    assert to_chi(chi) is chi

def test_to_chi_roundtrip_via_choi_s0_15():
    kraus = _amplitude_damping_kraus(0.3)
    sup = kraus_to_super(kraus)
    chi = to_chi(sup)
    back = to_choi(chi)
    assert np.allclose(back.full(), to_choi(sup).full(), atol=1e-10)

def test_to_chi_from_oper_s0_16():
    u = Qobj(_random_unitary(2, np.random.default_rng(7)))
    chi = to_chi(u)
    assert chi.superrep == 'chi'
    assert np.allclose(chi.full(), chi.full().conj().T, atol=1e-10)

def test_to_choi_invalid_type_raises_s0_17():
    ket = basis(2, 0)
    with pytest.raises(TypeError):
        to_choi(ket)

def test_to_super_invalid_type_raises_s0_18():
    ket = basis(2, 0)
    with pytest.raises(TypeError):
        to_super(ket)

def test_to_chi_invalid_type_raises_s0_19():
    ket = basis(2, 0)
    with pytest.raises(TypeError):
        to_chi(ket)

def test_to_kraus_identity_channel_s0_20():
    sup = kraus_to_super([Qobj(np.eye(2))])
    kraus = to_kraus(sup)
    sup2 = kraus_to_super(kraus)
    assert np.allclose(sup.full(), sup2.full(), atol=1e-09)

def test_to_kraus_amplitude_damping_s0_21():
    gamma = 0.4
    kraus = _amplitude_damping_kraus(gamma)
    sup = kraus_to_super(kraus)
    recovered = to_kraus(sup)
    sup2 = kraus_to_super(recovered)
    assert np.allclose(sup.full(), sup2.full(), atol=1e-09)

def test_to_kraus_from_oper_returns_single_s0_22():
    u = Qobj(_random_unitary(2, np.random.default_rng(3)))
    kraus = to_kraus(u)
    assert len(kraus) == 1
    assert np.allclose(kraus[0].full(), u.full(), atol=1e-12)

def test_to_kraus_invalid_type_raises_s0_23():
    ket = basis(2, 0)
    with pytest.raises(TypeError):
        to_kraus(ket)

def test_to_kraus_tol_filters_small_s0_24():
    k0 = Qobj(np.eye(2))
    k1 = Qobj(1e-06 * np.array([[0, 1], [0, 0]]))
    sup = kraus_to_super([k0, k1])
    kraus = to_kraus(sup, tol=0.001)
    assert len(kraus) == 1

def test_to_superpauli_identity_channel_s0_25():
    sup = kraus_to_super([Qobj(np.eye(2))])
    ptm = to_superpauli(sup)
    assert ptm.superrep == 'pauli'
    assert np.allclose(ptm.full(), np.eye(4), atol=1e-10)

def test_to_superpauli_roundtrip_s0_26():
    u = Qobj(_random_unitary(2, np.random.default_rng(5)))
    sup = to_super(u)
    ptm = to_superpauli(sup)
    back = superpauli_to_super(ptm)
    assert back.superrep == 'super'
    assert np.allclose(back.full(), sup.full(), atol=1e-10)

def test_to_superpauli_pauli_x_channel_s0_27():
    sup = to_super(sigmax())
    ptm = to_superpauli(sup)
    expected = np.diag([1.0, 1.0, -1.0, -1.0])
    assert np.allclose(ptm.full(), expected, atol=1e-10)

def test_to_superpauli_non_qubit_raises_s0_28():
    sup = kraus_to_super([Qobj(np.eye(3))])
    with pytest.raises(ValueError):
        to_superpauli(sup)

def test_superpauli_to_super_type_error_s0_29():
    with pytest.raises(TypeError):
        superpauli_to_super(np.eye(4))

def test_superpauli_to_super_wrong_rep_raises_s0_30():
    sup = kraus_to_super([Qobj(np.eye(2))])
    with pytest.raises(ValueError):
        superpauli_to_super(sup)

def test_two_qubit_choi_super_roundtrip_s0_31():
    rng = np.random.default_rng(123)
    u = Qobj(_random_unitary(4, rng), dims=[[2, 2], [2, 2]])
    sup = to_super(u)
    choi = to_choi(sup)
    back = to_super(choi)
    assert np.allclose(back.full(), sup.full(), atol=1e-09)

def test_two_qubit_pauli_roundtrip_s0_32():
    rng = np.random.default_rng(321)
    u = Qobj(_random_unitary(4, rng), dims=[[2, 2], [2, 2]])
    sup = to_super(u)
    ptm = to_superpauli(sup)
    back = superpauli_to_super(ptm)
    assert np.allclose(back.full(), sup.full(), atol=1e-09)

def test_two_qubit_kraus_roundtrip_s0_33():
    rng = np.random.default_rng(99)
    u = Qobj(_random_unitary(4, rng), dims=[[2, 2], [2, 2]])
    sup = to_super(u)
    kraus = to_kraus(sup)
    sup2 = kraus_to_super(kraus)
    assert np.allclose(sup.full(), sup2.full(), atol=1e-09)

def test_chi_hermitian_for_unitary_s0_34():
    u = Qobj(_random_unitary(2, np.random.default_rng(17)))
    chi = to_chi(u)
    arr = chi.full()
    assert np.allclose(arr, arr.conj().T, atol=1e-10)

# === Segment 1 ===
import numpy as np
import pytest
import qutip
from qutip.core.superop_reps import kraus_to_choi, kraus_to_super, to_superpauli, superpauli_to_super, to_choi, to_chi, to_super, to_kraus, to_stinespring, isqubitdims
from qutip.core.qobj import Qobj
from qutip.core.operators import sigmax, sigmay, sigmaz, identity
from qutip.core.states import basis

def _amplitude_damping_kraus_s1(gamma):
    k0 = Qobj(np.array([[1, 0], [0, np.sqrt(1 - gamma)]]))
    k1 = Qobj(np.array([[0, np.sqrt(gamma)], [0, 0]]))
    return [k0, k1]

def _assert_qobj_close_s1(a, b, atol=1e-09):
    assert a.dims == b.dims
    assert np.allclose(a.full(), b.full(), atol=atol)

def test_to_super_from_chi_roundtrip_s1_1():
    kraus = _amplitude_damping_kraus_s1(0.3)
    choi = kraus_to_choi(kraus)
    chi = to_chi(choi)
    assert chi.superrep == 'chi'
    sup = to_super(chi)
    assert sup.superrep == 'super'
    sup_direct = kraus_to_super(kraus)
    _assert_qobj_close_s1(sup, sup_direct, atol=1e-08)

def test_to_super_from_chi_identity_channel_s1_2():
    ident = identity(2)
    chi = to_chi(ident)
    assert chi.superrep == 'chi'
    sup = to_super(chi)
    assert sup.superrep == 'super'
    expected = qutip.sprepost(ident, ident)
    _assert_qobj_close_s1(sup, expected, atol=1e-08)

def test_to_super_unrecognized_superrep_raises_s1_3():
    sup = kraus_to_super(_amplitude_damping_kraus_s1(0.2))
    sup.superrep = 'bogus'
    with pytest.raises(ValueError):
        to_super(sup)

def test_to_super_from_oper_matches_sprepost_s1_4():
    A = sigmax()
    sup = to_super(A)
    assert sup.superrep == 'super'
    expected = qutip.sprepost(A, A.dag())
    _assert_qobj_close_s1(sup, expected, atol=1e-10)

def test_to_super_from_ket_raises_typeerror_s1_5():
    ket = basis(2, 0)
    with pytest.raises(TypeError):
        to_super(ket)

def test_superpauli_to_super_non_qubit_dims_raises_s1_6():
    data = np.eye(9, dtype=complex)
    q = Qobj(data, dims=[[[3], [3]], [[3], [3]]])
    q.superrep = 'pauli'
    with pytest.raises(ValueError):
        superpauli_to_super(q)

def test_superpauli_to_super_not_qobj_raises_s1_7():
    with pytest.raises(TypeError):
        superpauli_to_super(np.eye(4))

def test_superpauli_to_super_wrong_superrep_raises_s1_8():
    q = kraus_to_super(_amplitude_damping_kraus_s1(0.1))
    with pytest.raises(ValueError):
        superpauli_to_super(q)

def test_superpauli_to_super_roundtrip_identity_s1_9():
    ident = identity(2)
    sup = qutip.sprepost(ident, ident)
    pauli = to_superpauli(sup)
    assert pauli.superrep == 'pauli'
    back = superpauli_to_super(pauli)
    assert back.superrep == 'super'
    _assert_qobj_close_s1(back, sup, atol=1e-08)

def test_to_chi_from_choi_matches_direct_s1_10():
    kraus = _amplitude_damping_kraus_s1(0.25)
    choi = kraus_to_choi(kraus)
    assert choi.superrep == 'choi'
    chi_from_choi = to_chi(choi)
    assert chi_from_choi.superrep == 'chi'
    sup = kraus_to_super(kraus)
    chi_from_super = to_chi(sup)
    _assert_qobj_close_s1(chi_from_choi, chi_from_super, atol=1e-08)

def test_to_chi_from_chi_returns_same_s1_11():
    kraus = _amplitude_damping_kraus_s1(0.15)
    chi = to_chi(kraus_to_choi(kraus))
    chi2 = to_chi(chi)
    _assert_qobj_close_s1(chi, chi2, atol=1e-10)

def test_to_chi_unrecognized_superrep_raises_s1_12():
    sup = kraus_to_super(_amplitude_damping_kraus_s1(0.2))
    sup.superrep = 'bogus'
    with pytest.raises(TypeError):
        to_chi(sup)

def test_to_chi_from_oper_matches_sprepost_s1_13():
    A = sigmay()
    chi = to_chi(A)
    assert chi.superrep == 'chi'
    expected = to_chi(qutip.sprepost(A, A.dag()))
    _assert_qobj_close_s1(chi, expected, atol=1e-08)

def test_to_chi_from_ket_raises_typeerror_s1_14():
    ket = basis(2, 1)
    with pytest.raises(TypeError):
        to_chi(ket)

def test_isqubitdims_various_s1_15():
    assert isqubitdims([[2], [2]]) is True
    assert isqubitdims([[2, 2], [2, 2]]) is True
    assert isqubitdims([[3], [3]]) is False
    assert isqubitdims([2, 2]) is True

def test_kraus_to_choi_identity_channel_s1_16():
    ident = identity(2)
    choi = kraus_to_choi([ident])
    assert choi.superrep == 'choi'
    assert np.isclose(choi.tr(), 2.0, atol=1e-10)

def test_to_kraus_amplitude_damping_s1_17():
    kraus = _amplitude_damping_kraus_s1(0.3)
    sup = kraus_to_super(kraus)
    recovered = to_kraus(sup)
    choi_rec = kraus_to_choi(recovered)
    choi_orig = kraus_to_choi(kraus)
    _assert_qobj_close_s1(choi_rec, choi_orig, atol=1e-07)

def test_to_stinespring_amplitude_damping_s1_18():
    kraus = _amplitude_damping_kraus_s1(0.3)
    sup = kraus_to_super(kraus)
    A, B = to_stinespring(sup)
    prod = A.dag() * A
    assert np.allclose(prod.full(), np.eye(prod.shape[0]), atol=1e-07)

def test_to_superpauli_roundtrip_random_channel_s1_19():
    rng = np.random.default_rng(42)
    z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    q, r = np.linalg.qr(z)
    d = np.diagonal(r)
    ph = d / np.abs(d)
    U = Qobj(q * ph)
    sup = qutip.sprepost(U, U.dag())
    pauli = to_superpauli(sup)
    assert pauli.superrep == 'pauli'
    back = superpauli_to_super(pauli)
    _assert_qobj_close_s1(back, sup, atol=1e-08)

# === Segment 2 ===
import numpy as np
import pytest
import qutip
from qutip.core.superop_reps import kraus_to_choi, kraus_to_super, to_superpauli, superpauli_to_super, to_choi, to_chi, to_super, to_kraus, to_stinespring, isqubitdims
from qutip.core.qobj import Qobj
from qutip.core.operators import sigmax, sigmay, sigmaz, identity
from qutip.core.states import basis
from qutip.core.dimensions import Dimensions

def _assert_qobj_close_s2(a, b, atol=1e-09):
    assert a.dims == b.dims
    assert np.allclose(a.full(), b.full(), atol=atol)

def _amplitude_damping_kraus_s2(gamma):
    k0 = Qobj(np.array([[1, 0], [0, np.sqrt(1 - gamma)]]))
    k1 = Qobj(np.array([[0, np.sqrt(gamma)], [0, 0]]))
    return [k0, k1]

def test_isqubitdims_pure_dims_true_s2_1():
    assert isqubitdims([[2], [2]]) is True
    assert isqubitdims([[2, 2], [2, 2]]) is True
    assert isqubitdims([[4], [4]]) is True

def test_isqubitdims_non_power_of_two_false_s2_2():
    assert isqubitdims([[3], [3]]) is False
    assert isqubitdims([[2, 3], [2, 3]]) is False

def test_isqubitdims_dimensions_object_pure_s2_3():
    dims = Dimensions([[2], [2]])
    assert dims._pure_dims is True
    assert isqubitdims(dims) is True

def test_superpauli_to_super_roundtrip_s2_4():
    rng = np.random.default_rng(42)
    z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    q, r = np.linalg.qr(z)
    d = np.diagonal(r)
    ph = d / np.abs(d)
    u = Qobj(q * ph)
    sup = to_super(qutip.sprepost(u, u.dag()))
    ptm = to_superpauli(sup)
    assert ptm.superrep == 'pauli'
    back = superpauli_to_super(ptm)
    assert back.superrep == 'super'
    _assert_qobj_close_s2(back, sup, atol=1e-09)

def test_superpauli_to_super_not_qobj_raises_s2_5():
    with pytest.raises(TypeError):
        superpauli_to_super(np.eye(4))

def test_superpauli_to_super_wrong_superrep_raises_s2_6():
    sup = to_super(qutip.sprepost(sigmax(), sigmax()))
    assert sup.superrep == 'super'
    with pytest.raises(ValueError):
        superpauli_to_super(sup)

def test_superpauli_to_super_non_qubit_dims_raises_s2_7():
    data = np.eye(9, dtype=complex)
    q = Qobj(data, dims=[[[3], [3]], [[3], [3]]], superrep='pauli')
    assert q.shape == (9, 9)
    with pytest.raises(ValueError):
        superpauli_to_super(q)

def test_to_choi_unknown_superrep_raises_s2_8():
    data = np.eye(4, dtype=complex)
    q = Qobj(data, dims=[[[2], [2]], [[2], [2]]], superrep='super')
    q.superrep = 'bogus'
    assert q.type == 'super'
    with pytest.raises(TypeError):
        to_choi(q)

def test_to_choi_oper_input_s2_9():
    a = Qobj(np.array([[1, 1j], [0, 1]], dtype=complex))
    choi_a = to_choi(a)
    assert choi_a.superrep == 'choi'
    sup = qutip.sprepost(a, a.dag())
    choi_sup = to_choi(sup)
    _assert_qobj_close_s2(choi_a, choi_sup, atol=1e-09)

def test_to_choi_choi_identity_s2_10():
    sup = to_super(qutip.sprepost(sigmax(), sigmax()))
    choi = to_choi(sup)
    assert choi.superrep == 'choi'
    again = to_choi(choi)
    _assert_qobj_close_s2(again, choi, atol=1e-12)

def test_to_choi_chi_input_s2_11():
    sup = to_super(qutip.sprepost(sigmay(), sigmay()))
    chi = to_chi(sup)
    assert chi.superrep == 'chi'
    choi_from_chi = to_choi(chi)
    choi_from_sup = to_choi(sup)
    _assert_qobj_close_s2(choi_from_chi, choi_from_sup, atol=1e-09)

def test_to_choi_unsupported_type_raises_s2_12():
    ket = basis(2, 0)
    assert ket.type == 'ket'
    with pytest.raises(TypeError):
        to_choi(ket)

def test_kraus_to_choi_trace_invariant_s2_13():
    kraus = _amplitude_damping_kraus_s2(0.3)
    choi = kraus_to_choi(kraus)
    assert choi.superrep == 'choi'
    assert np.isclose(choi.tr(), 2.0, atol=1e-09)

def test_kraus_to_super_matches_to_super_s2_14():
    kraus = _amplitude_damping_kraus_s2(0.4)
    sup1 = kraus_to_super(kraus)
    sup2 = to_super(kraus_to_choi(kraus))
    _assert_qobj_close_s2(sup1, sup2, atol=1e-09)

def test_to_kraus_roundtrip_amplitude_damping_s2_15():
    kraus = _amplitude_damping_kraus_s2(0.25)
    choi = kraus_to_choi(kraus)
    recovered = to_kraus(choi)
    choi2 = kraus_to_choi(recovered)
    _assert_qobj_close_s2(choi, choi2, atol=1e-08)

def test_to_stinespring_shapes_s2_16():
    kraus = _amplitude_damping_kraus_s2(0.5)
    choi = kraus_to_choi(kraus)
    a, b = to_stinespring(choi)
    assert a.type == 'oper'
    assert b.type == 'oper'
    prod = a.dag() * a
    assert np.allclose(prod.full(), np.eye(prod.shape[0]), atol=1e-08)

def test_to_superpauli_roundtrip_identity_s2_17():
    sup = to_super(qutip.sprepost(identity(2), identity(2)))
    ptm = to_superpauli(sup)
    assert ptm.superrep == 'pauli'
    back = superpauli_to_super(ptm)
    _assert_qobj_close_s2(back, sup, atol=1e-09)

def test_to_chi_roundtrip_s2_18():
    sup = to_super(qutip.sprepost(sigmaz(), sigmaz()))
    chi = to_chi(sup)
    assert chi.superrep == 'chi'
    _assert_qobj_close_s2(to_choi(chi), to_choi(sup), atol=1e-09)

# === Segment 3 ===
import numpy as np
import pytest
import qutip
from qutip.core.superop_reps import kraus_to_choi, kraus_to_super, to_superpauli, superpauli_to_super, to_choi, to_chi, to_super, to_kraus, to_stinespring, isqubitdims, _super_tofrom_choi, _superpauli_basis, _int_log_two, _is_power_of_two
from qutip.core.qobj import Qobj
from qutip.core.operators import sigmax, sigmay, sigmaz, identity
from qutip.core.states import basis
from qutip.core.dimensions import Dimensions

def _assert_qobj_close_s3(a, b, atol=1e-09):
    assert a.dims == b.dims
    assert np.allclose(a.full(), b.full(), atol=atol)

def _amplitude_damping_kraus_s3(gamma):
    k0 = Qobj(np.array([[1, 0], [0, np.sqrt(1 - gamma)]]))
    k1 = Qobj(np.array([[0, np.sqrt(gamma)], [0, 0]]))
    return [k0, k1]

def test_isqubitdims_pure_dims_true_s3_1():
    assert isqubitdims([[2], [2]]) is True
    assert isqubitdims([[2, 2], [2, 2]]) is True
    assert isqubitdims([[4], [4]]) is True

def test_isqubitdims_non_power_of_two_false_s3_2():
    assert isqubitdims([[3], [3]]) is False
    assert isqubitdims([[2, 3], [2, 3]]) is False

def test_isqubitdims_dimensions_object_pure_dims_s3_3():
    dims = Dimensions([[2], [2]])
    assert isqubitdims(dims) is True

def test_superpauli_to_super_roundtrip_identity_s3_4():
    sup = to_super(identity(2))
    ptm = to_superpauli(sup)
    assert ptm.superrep == 'pauli'
    back = superpauli_to_super(ptm)
    assert back.superrep == 'super'
    _assert_qobj_close_s3(back, sup, atol=1e-09)

def test_superpauli_to_super_roundtrip_sigmax_s3_5():
    sup = to_super(sigmax())
    ptm = to_superpauli(sup)
    back = superpauli_to_super(ptm)
    _assert_qobj_close_s3(back, sup, atol=1e-09)

def test_superpauli_to_super_roundtrip_random_channel_s3_6():
    rng = np.random.default_rng(42)
    kraus = _amplitude_damping_kraus_s3(0.3)
    sup = kraus_to_super(kraus)
    ptm = to_superpauli(sup)
    back = superpauli_to_super(ptm)
    _assert_qobj_close_s3(back, sup, atol=1e-09)

def test_superpauli_to_super_type_error_s3_7():
    with pytest.raises(TypeError):
        superpauli_to_super(np.eye(4))

def test_superpauli_to_super_wrong_superrep_s3_8():
    sup = to_super(identity(2))
    with pytest.raises(ValueError):
        superpauli_to_super(sup)

def test_superpauli_to_super_non_qubit_dims_raises_s3_9():
    data = np.eye(9, dtype=complex)
    q = Qobj(data, dims=[[[3], [3]], [[3], [3]]])
    q.superrep = 'pauli'
    with pytest.raises(ValueError):
        superpauli_to_super(q)

def test_super_tofrom_choi_not_super_raises_s3_10():
    op = sigmax()
    assert not op.issuper
    with pytest.raises(ValueError):
        _super_tofrom_choi(op)

def test_super_tofrom_choi_bad_superrep_raises_s3_11():
    sup = to_super(identity(2))
    sup.superrep = 'pauli'
    with pytest.raises(ValueError):
        _super_tofrom_choi(sup)

def test_super_tofrom_choi_roundtrip_super_s3_12():
    sup = to_super(sigmax())
    choi = _super_tofrom_choi(sup)
    assert choi.superrep == 'choi'
    back = _super_tofrom_choi(choi)
    assert back.superrep == 'super'
    _assert_qobj_close_s3(back, sup, atol=1e-09)

def test_super_tofrom_choi_roundtrip_choi_s3_13():
    choi = to_choi(sigmax())
    assert choi.superrep == 'choi'
    sup = _super_tofrom_choi(choi)
    assert sup.superrep == 'super'
    back = _super_tofrom_choi(sup)
    _assert_qobj_close_s3(back, choi, atol=1e-09)

def test_super_tofrom_choi_matches_to_choi_s3_14():
    sup = kraus_to_super(_amplitude_damping_kraus_s3(0.4))
    choi_direct = to_choi(sup)
    choi_via = _super_tofrom_choi(sup)
    _assert_qobj_close_s3(choi_direct, choi_via, atol=1e-09)

def test_super_tofrom_choi_matches_to_super_s3_15():
    choi = to_choi(sigmax())
    sup_direct = to_super(choi)
    sup_via = _super_tofrom_choi(choi)
    _assert_qobj_close_s3(sup_direct, sup_via, atol=1e-09)

def test_super_tofrom_choi_composite_dims_s3_16():
    sup = to_super(qutip.tensor(sigmax(), sigmaz()))
    choi = _super_tofrom_choi(sup)
    assert choi.superrep == 'choi'
    back = _super_tofrom_choi(choi)
    _assert_qobj_close_s3(back, sup, atol=1e-09)

def test_int_log_two_and_power_of_two_s3_17():
    assert _int_log_two(2) == 1
    assert _int_log_two(4) == 2
    assert _int_log_two(8) == 3
    assert _is_power_of_two(2) is True
    assert _is_power_of_two(4) is True
    assert _is_power_of_two(3) is False

def test_superpauli_basis_shape_and_dims_s3_18():
    B = _superpauli_basis(1)
    assert B.shape == (4, 4)
    assert B.dims == [[[2], [2]], [[2], [2]]]

def test_to_superpauli_roundtrip_choi_s3_19():
    choi = to_choi(sigmax())
    ptm = to_superpauli(choi)
    assert ptm.superrep == 'pauli'
    back = superpauli_to_super(ptm)
    assert back.superrep == 'super'
    _assert_qobj_close_s3(back, to_super(choi), atol=1e-09)

# === Segment 4 ===
import numpy as np
import pytest
import qutip
from qutip.core.superop_reps import kraus_to_choi, kraus_to_super, to_superpauli, superpauli_to_super, to_choi, to_chi, to_super, to_kraus, to_stinespring, isqubitdims
from qutip.core.qobj import Qobj
from qutip.core.operators import sigmax, sigmay, sigmaz, identity
from qutip.core.states import basis

def _rand_unitary(d, seed):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _rand_rho(d, seed):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    return rho / np.trace(rho)

def test_fceg_r1_kraus_to_choi_matches_explicit_outer_s4_1():
    U = _rand_unitary(2, 42)
    K = Qobj(U, dims=[[2], [2]])
    choi = kraus_to_choi([K])
    v = U.reshape(-1, order='F')
    ref = np.outer(v, v.conj())
    np.testing.assert_allclose(choi.full(), ref, rtol=1e-06, atol=1e-07)

def test_fceg_r1_kraus_to_super_action_matches_unitary_conjugation_s4_2():
    U = _rand_unitary(2, 7)
    K = Qobj(U, dims=[[2], [2]])
    S = kraus_to_super([K])
    rho = Qobj(_rand_rho(2, 11), dims=[[2], [2]])
    rho_vec = rho.full().reshape(-1, order='F')
    out_vec = S.full() @ rho_vec
    out = out_vec.reshape(2, 2, order='F')
    ref = U @ rho.full() @ U.conj().T
    np.testing.assert_allclose(out, ref, rtol=1e-06, atol=1e-07)

def test_fceg_r1_to_choi_oper_matches_sprepost_s4_3():
    U = _rand_unitary(2, 3)
    q = Qobj(U, dims=[[2], [2]])
    choi = to_choi(q)
    ref = qutip.sprepost(q, q.dag())
    back = to_super(choi)
    np.testing.assert_allclose(back.full(), ref.full(), rtol=1e-06, atol=1e-07)

def test_fceg_r1_choi_super_roundtrip_complex_s4_4():
    U = _rand_unitary(2, 5)
    q = Qobj(U, dims=[[2], [2]])
    S = to_super(q)
    C = to_choi(S)
    S2 = to_super(C)
    np.testing.assert_allclose(S2.full(), S.full(), rtol=1e-06, atol=1e-07)

def test_fceg_r1_chi_choi_roundtrip_complex_s4_5():
    U = _rand_unitary(2, 13)
    q = Qobj(U, dims=[[2], [2]])
    C = to_choi(q)
    chi = to_chi(C)
    C2 = to_choi(chi)
    np.testing.assert_allclose(C2.full(), C.full(), rtol=1e-06, atol=1e-07)

def test_fceg_r1_pauli_roundtrip_complex_s4_6():
    U = _rand_unitary(2, 17)
    q = Qobj(U, dims=[[2], [2]])
    S = to_super(q)
    P = to_superpauli(S)
    S2 = superpauli_to_super(P)
    np.testing.assert_allclose(S2.full(), S.full(), rtol=1e-06, atol=1e-07)

def test_fceg_r1_to_kraus_choi_action_matches_s4_7():
    U = _rand_unitary(2, 23)
    q = Qobj(U, dims=[[2], [2]])
    C = to_choi(q)
    ks = to_kraus(C)
    rho = _rand_rho(2, 29)
    out = sum((K.full() @ rho @ K.full().conj().T for K in ks))
    ref = U @ rho @ U.conj().T
    np.testing.assert_allclose(out, ref, rtol=1e-06, atol=1e-07)

def test_fceg_r1_stinespring_reconstructs_choi_s4_8():
    U = _rand_unitary(2, 31)
    q = Qobj(U, dims=[[2], [2]])
    C = to_choi(q)
    A, B = to_stinespring(C)
    Af = A.full()
    Bf = B.full()
    dK = Af.shape[1] // 2
    d = 2
    rec = np.zeros((d * d, d * d), dtype=complex)
    for k in range(dK):
        Ak = Af[k * d:(k + 1) * d, :]
        Bk = Bf[k * d:(k + 1) * d, :]
        va = Ak.reshape(-1, order='F')
        vb = Bk.reshape(-1, order='F')
        rec += np.outer(va, vb.conj())
    np.testing.assert_allclose(rec, C.full(), rtol=1e-06, atol=1e-07)

def test_fceg_r1_isqubitdims_and_errors_s4_9():
    assert isqubitdims([[2], [2]]) is True
    assert isqubitdims([[4], [4]]) is True
    assert isqubitdims([[3], [3]]) is False
    S = to_super(Qobj(_rand_unitary(2, 37), dims=[[2], [2]]))
    with pytest.raises(ValueError):
        superpauli_to_super(S)
    with pytest.raises(TypeError):
        superpauli_to_super(np.eye(4))

# === Segment 5 ===
import numpy as np
import pytest
import qutip
from qutip.core.superop_reps import kraus_to_choi, kraus_to_super, to_superpauli, superpauli_to_super, to_choi, to_chi, to_super, to_kraus, to_stinespring, isqubitdims, _superpauli_basis, _int_log_two, _is_power_of_two, _nq, _super_tofrom_choi, _choi_to_chi, _chi_to_choi, _choi_to_kraus, _generalized_kraus, _choi_to_stinespring
from qutip.core.qobj import Qobj
from qutip.core.operators import sigmax, sigmay, sigmaz, identity
from qutip.core.states import basis

def _rand_unitary_s5(d, seed):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _rand_choi(d, seed):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d * d, d * d)) + 1j * rng.normal(size=(d * d, d * d))
    M = A @ A.conj().T
    M = M / np.trace(M) * d
    return Qobj(M, dims=[[[d], [d]], [[d], [d]]], superrep='choi')

def test_fceg_r2_choi_super_roundtrip_complex_s5_1():
    """_super_tofrom_choi is an involution on complex superoperators."""
    U = _rand_unitary_s5(2, 11)
    S = qutip.sprepost(Qobj(U), Qobj(U).dag())
    S.superrep = 'super'
    C = _super_tofrom_choi(S)
    assert C.superrep == 'choi'
    S2 = _super_tofrom_choi(C)
    assert S2.superrep == 'super'
    np.testing.assert_allclose(S2.full(), S.full(), rtol=1e-09, atol=1e-10)

def test_fceg_r2_chi_choi_roundtrip_complex_s5_2():
    """_chi_to_choi(_choi_to_chi(C)) == C for a complex Choi matrix."""
    C = _rand_choi(2, 12)
    chi = _choi_to_chi(C)
    assert chi.superrep == 'chi'
    C2 = _chi_to_choi(chi)
    assert C2.superrep == 'choi'
    np.testing.assert_allclose(C2.full(), C.full(), rtol=1e-08, atol=1e-09)

def test_fceg_r2_to_chi_to_choi_consistency_s5_3():
    """to_chi then to_choi recovers the original Choi for a complex channel."""
    C = _rand_choi(2, 13)
    chi = to_chi(C)
    C2 = to_choi(chi)
    np.testing.assert_allclose(C2.full(), C.full(), rtol=1e-08, atol=1e-09)

def test_fceg_r2_kraus_to_choi_vs_super_differential_s5_4():
    """kraus_to_super and to_super(kraus_to_choi) agree on complex Kraus ops."""
    rng = np.random.default_rng(21)
    ks = []
    for _ in range(2):
        A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
        ks.append(Qobj(A))
    C = kraus_to_choi(ks)
    S_direct = kraus_to_super(ks)
    S_via_choi = to_super(C)
    np.testing.assert_allclose(S_direct.full(), S_via_choi.full(), rtol=1e-09, atol=1e-10)
    S_sparse = kraus_to_super(ks, sparse=True)
    np.testing.assert_allclose(S_sparse.full(), S_direct.full(), rtol=1e-09, atol=1e-10)

def test_fceg_r2_superpauli_roundtrip_complex_s5_5():
    """to_superpauli then superpauli_to_super recovers the superoperator."""
    U = _rand_unitary_s5(2, 31)
    S = qutip.sprepost(Qobj(U), Qobj(U).dag())
    S.superrep = 'super'
    P = to_superpauli(S)
    assert P.superrep == 'pauli'
    S2 = superpauli_to_super(P)
    assert S2.superrep == 'super'
    np.testing.assert_allclose(S2.full(), S.full(), rtol=1e-08, atol=1e-09)

def test_fceg_r2_superpauli_basis_orthogonality_s5_6():
    """_superpauli_basis(nq) columns are orthonormal up to 2^nq scaling."""
    for nq in (1, 2):
        B = _superpauli_basis(nq)
        M = B.full()
        d = M.shape[0]
        G = M.conj().T @ M
        np.testing.assert_allclose(G, 2 ** nq * np.eye(d), rtol=1e-09, atol=1e-10)

def test_fceg_r2_choi_to_kraus_tol_boundary_s5_7():
    """_choi_to_kraus drops eigenvalues below tol."""
    rng = np.random.default_rng(51)
    A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    M = A @ A.conj().T
    M = M / np.trace(M) * 2
    w, V = np.linalg.eigh(M)
    w[0] = 1e-12
    M2 = V @ np.diag(w) @ V.conj().T
    C = Qobj(M2, dims=[[[2], [2]], [[2], [2]]], superrep='choi')
    ks_loose = _choi_to_kraus(C, tol=1e-09)
    ks_tight = _choi_to_kraus(C, tol=1e-15)
    assert len(ks_loose) == 3
    assert len(ks_tight) == 4

def test_fceg_r2_generalized_kraus_requires_choi_s5_8():
    """_generalized_kraus raises ValueError on non-Choi input."""
    S = qutip.sprepost(identity(2), identity(2))
    S.superrep = 'super'
    with pytest.raises(ValueError):
        _generalized_kraus(S)

def test_fceg_r2_asymmetric_two_qubit_choi_roundtrip_s5_9():
    """Round-trip on an asymmetric 2-qubit channel preserves the Choi matrix."""
    U = qutip.tensor(identity(2), identity(2)).full().astype(complex)
    U[3, 3] = np.exp(1j * 0.37)
    Uq = Qobj(U, dims=[[2, 2], [2, 2]])
    S = qutip.sprepost(Uq, Uq.dag())
    S.superrep = 'super'
    C = to_choi(S)
    S2 = to_super(C)
    np.testing.assert_allclose(S2.full(), S.full(), rtol=1e-09, atol=1e-10)
    chi = to_chi(C)
    C2 = to_choi(chi)
    np.testing.assert_allclose(C2.full(), C.full(), rtol=1e-08, atol=1e-09)

def test_fceg_r2_superpauli_to_super_type_errors_s5_10():
    """superpauli_to_super raises TypeError on non-Qobj and ValueError on wrong rep."""
    with pytest.raises(TypeError):
        superpauli_to_super(np.eye(4))
    S = qutip.sprepost(identity(2), identity(2))
    S.superrep = 'super'
    with pytest.raises(ValueError):
        superpauli_to_super(S)

def test_fceg_r2_to_superpauli_non_qubit_raises_s5_11():
    """to_superpauli raises ValueError for non-qubit dimensions."""
    S = qutip.sprepost(qutip.Qobj(np.eye(3)), qutip.Qobj(np.eye(3)))
    S.superrep = 'super'
    with pytest.raises(ValueError):
        to_superpauli(S)

def test_fceg_r2_to_kraus_type_error_s5_12():
    """to_kraus raises TypeError on unsupported Qobj type."""
    ket = basis(2, 0)
    with pytest.raises(TypeError):
        to_kraus(ket)

def test_fceg_r2_to_choi_unsupported_superrep_s5_13():
    """to_choi raises TypeError on unrecognized superrep."""
    S = qutip.sprepost(identity(2), identity(2))
    S.superrep = 'super'
    S2 = S.copy()
    S2.superrep = 'bogus'
    with pytest.raises(TypeError):
        to_choi(S2)

def test_fceg_r2_power_of_two_boundaries_s5_14():
    """_is_power_of_two and _int_log_two on boundary values."""
    assert _is_power_of_two(1) is True
    assert _is_power_of_two(2) is True
    assert _is_power_of_two(3) is False
    assert _is_power_of_two(4) is True
    assert _is_power_of_two(0) is False
    assert _int_log_two(1) == 0
    assert _int_log_two(2) == 1
    assert _int_log_two(8) == 3

def test_fceg_r2_nq_non_power_of_two_raises_s5_15():
    """_nq raises ValueError when dimension is not a power of 2."""
    with pytest.raises(ValueError):
        _nq([[3], [3]])

def test_fceg_r2_isqubitdims_mixed_s5_16():
    """isqubitdims accepts powers of two and rejects others."""
    assert isqubitdims([[2], [2]]) is True
    assert isqubitdims([[2, 2], [2, 2]]) is True
    assert isqubitdims([[3], [3]]) is False
    assert isqubitdims([[2, 3], [2, 3]]) is False
