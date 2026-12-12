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
from qutip.core.superop_reps import kraus_to_choi, kraus_to_super, to_superpauli, superpauli_to_super, to_choi, to_chi, to_super, to_kraus, to_stinespring, isqubitdims, _generalized_kraus, _superpauli_basis, _int_log_two, _is_power_of_two, _nq, _choi_to_kraus, _choi_to_chi, _chi_to_choi, _super_tofrom_choi, _choi_to_stinespring, _svd_u_to_kraus
from qutip.core.qobj import Qobj
from qutip.core.operators import sigmax, sigmay, sigmaz, identity
from qutip.core.states import basis

def test_qsc_r1_generalized_kraus_V_conj_nonidentity_s4_1():
    """[AIC-COLLAPSED] L370: V.conj().T must not collapse to identity.

    Build a Choi matrix whose SVD right-singular vectors V are genuinely
    complex (non-real, non-symmetric), so V.conj().T != V.  Verify the
    returned kV Kraus operators reconstruct the Choi matrix exactly.
    """
    rng = np.random.default_rng(42)
    d = 2
    A = rng.normal(size=(d * d, d * d)) + 1j * rng.normal(size=(d * d, d * d))
    choi_arr = A @ A.conj().T
    choi = Qobj(choi_arr, dims=[[[d], [d]], [[d], [d]]], superrep='choi')
    kU, kV = _generalized_kraus(choi, threshold=1e-10)
    assert len(kU) == len(kV)
    assert len(kU) >= 1
    recon = np.zeros((d * d, d * d), dtype=complex)
    for K in kU:
        v = K.full().reshape(-1, order='F')
        recon += np.outer(v, v.conj())
    np.testing.assert_allclose(recon, choi_arr, rtol=1e-06, atol=1e-07)
    recon_v = np.zeros((d * d, d * d), dtype=complex)
    for K in kV:
        v = K.full().reshape(-1, order='F')
        recon_v += np.outer(v, v.conj())
    np.testing.assert_allclose(recon_v, choi_arr, rtol=1e-06, atol=1e-07)
    total_imag = sum((np.max(np.abs(np.imag(K.full()))) for K in kV))
    assert total_imag > 1e-06

def test_qsc_r1_generalized_kraus_requires_choi_s4_2():
    """_generalized_kraus raises ValueError on non-Choi superoperators."""
    sup = to_super(sigmax())
    with pytest.raises(ValueError):
        _generalized_kraus(sup)

def test_qsc_r1_superpauli_basis_nq1_exact_s4_3():
    """_superpauli_basis(1) must equal the exact Pauli transfer basis."""
    B = _superpauli_basis(1)
    BdagB = B.dag() @ B
    expected = 2 * np.eye(4, dtype=complex)
    np.testing.assert_allclose(BdagB.full(), expected, rtol=1e-06, atol=1e-07)
    col0 = B.full()[:, 0]
    vecI = np.eye(2).reshape(-1, order='F')
    np.testing.assert_allclose(col0, vecI, rtol=1e-06, atol=1e-07)

def test_qsc_r1_superpauli_basis_nq2_exact_s4_4():
    """_superpauli_basis(2) must be unitary up to 2^nq scaling."""
    B = _superpauli_basis(2)
    BdagB = B.dag() @ B
    expected = 4 * np.eye(16, dtype=complex)
    np.testing.assert_allclose(BdagB.full(), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_int_log_two_and_power_of_two_s4_5():
    assert _int_log_two(1) == 0
    assert _int_log_two(2) == 1
    assert _int_log_two(4) == 2
    assert _int_log_two(8) == 3
    assert _is_power_of_two(1) is True
    assert _is_power_of_two(2) is True
    assert _is_power_of_two(4) is True
    assert _is_power_of_two(3) is False
    assert _is_power_of_two(6) is False
    assert _is_power_of_two(2.0) is False

def test_qsc_r1_nq_raises_on_non_power_of_two_s4_6():
    with pytest.raises(ValueError):
        _nq([[3], [3]])

def test_qsc_r1_nq_returns_correct_qubit_count_s4_7():
    assert _nq([[2], [2]]) == 1
    assert _nq([[4], [4]]) == 2
    assert _nq([[[2], [2]], [[2], [2]]]) == 1

def test_qsc_r1_isqubitdims_various_s4_8():
    assert isqubitdims([[2], [2]]) is True
    assert isqubitdims([[4], [4]]) is True
    assert isqubitdims([[2, 2], [2, 2]]) is True
    assert isqubitdims([[3], [3]]) is False
    assert isqubitdims([[2, 3], [2, 3]]) is False

def test_qsc_r1_to_superpauli_roundtrip_complex_s4_9():
    """to_superpauli then superpauli_to_super must recover the original."""
    rng = np.random.default_rng(7)
    d = 2
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    U, _ = np.linalg.qr(A)
    sup = to_super(Qobj(U, dims=[[d], [d]]))
    ptm = to_superpauli(sup)
    assert ptm.superrep == 'pauli'
    back = superpauli_to_super(ptm)
    assert back.superrep == 'super'
    np.testing.assert_allclose(back.full(), sup.full(), rtol=1e-06, atol=1e-07)

def test_qsc_r1_superpauli_to_super_type_errors_s4_10():
    with pytest.raises(TypeError):
        superpauli_to_super(np.eye(4))
    sup = to_super(sigmax())
    with pytest.raises(ValueError):
        superpauli_to_super(sup)

def test_qsc_r1_choi_chi_roundtrip_complex_s4_11():
    rng = np.random.default_rng(11)
    d = 2
    A = rng.normal(size=(d * d, d * d)) + 1j * rng.normal(size=(d * d, d * d))
    choi_arr = A @ A.conj().T
    choi = Qobj(choi_arr, dims=[[[d], [d]], [[d], [d]]], superrep='choi')
    chi = _choi_to_chi(choi)
    assert chi.superrep == 'chi'
    back = _chi_to_choi(chi)
    assert back.superrep == 'choi'
    np.testing.assert_allclose(back.full(), choi_arr, rtol=1e-06, atol=1e-07)

def test_qsc_r1_super_tofrom_choi_roundtrip_s4_12():
    rng = np.random.default_rng(13)
    d = 2
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    U, _ = np.linalg.qr(A)
    sup = to_super(Qobj(U, dims=[[d], [d]]))
    choi = _super_tofrom_choi(sup)
    assert choi.superrep == 'choi'
    back = _super_tofrom_choi(choi)
    assert back.superrep == 'super'
    np.testing.assert_allclose(back.full(), sup.full(), rtol=1e-06, atol=1e-07)

def test_qsc_r1_super_tofrom_choi_errors_s4_13():
    with pytest.raises(ValueError):
        _super_tofrom_choi(sigmax())
    bad = Qobj(np.eye(4), dims=[[[2], [2]], [[2], [2]]], superrep='pauli')
    with pytest.raises(ValueError):
        _super_tofrom_choi(bad)

def test_qsc_r1_choi_to_kraus_reconstruction_s4_14():
    rng = np.random.default_rng(19)
    d = 2
    A = rng.normal(size=(d * d, d * d)) + 1j * rng.normal(size=(d * d, d * d))
    choi_arr = A @ A.conj().T
    choi = Qobj(choi_arr, dims=[[[d], [d]], [[d], [d]]], superrep='choi')
    ks = _choi_to_kraus(choi, tol=1e-09)
    recon = np.zeros((d * d, d * d), dtype=complex)
    for k in ks:
        v = k.full().reshape(-1, order='F')
        recon += np.outer(v, v.conj())
    np.testing.assert_allclose(recon, choi_arr, rtol=1e-06, atol=1e-07)

def test_qsc_r1_kraus_to_choi_exact_s4_15():
    rng = np.random.default_rng(29)
    d = 2
    K1 = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    K2 = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    ks = [Qobj(K1, dims=[[d], [d]]), Qobj(K2, dims=[[d], [d]])]
    choi = kraus_to_choi(ks)
    expected = np.zeros((d * d, d * d), dtype=complex)
    for K in (K1, K2):
        v = K.reshape(-1, order='F')
        expected += np.outer(v, v.conj())
    np.testing.assert_allclose(choi.full(), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_kraus_to_super_matches_choi_path_s4_16():
    rng = np.random.default_rng(31)
    d = 2
    K1 = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    K2 = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    ks = [Qobj(K1, dims=[[d], [d]]), Qobj(K2, dims=[[d], [d]])]
    sup_dense = kraus_to_super(ks, sparse=False)
    sup_sparse = kraus_to_super(ks, sparse=True)
    np.testing.assert_allclose(sup_dense.full(), sup_sparse.full(), rtol=1e-06, atol=1e-07)

def test_qsc_r1_to_choi_from_oper_unitary_s4_17():
    rng = np.random.default_rng(37)
    d = 2
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    U, _ = np.linalg.qr(A)
    u = Qobj(U, dims=[[d], [d]])
    choi = to_choi(u)
    assert choi.superrep == 'choi'
    v = U.reshape(-1, order='F')
    expected = np.outer(v, v.conj())
    np.testing.assert_allclose(choi.full(), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_to_choi_identity_on_choi_s4_43():
    choi = kraus_to_choi([Qobj(np.eye(2), dims=[[2], [2]])])
    assert to_choi(choi) is choi

def test_qsc_r1_to_choi_errors_s4_19():
    with pytest.raises(TypeError):
        to_choi(basis(2, 0))

def test_qsc_r1_to_chi_from_oper_s4_20():
    rng = np.random.default_rng(41)
    d = 2
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    U, _ = np.linalg.qr(A)
    u = Qobj(U, dims=[[d], [d]])
    chi = to_chi(u)
    assert chi.superrep == 'chi'
    choi = to_choi(chi)
    v = U.reshape(-1, order='F')
    expected = np.outer(v, v.conj())
    np.testing.assert_allclose(choi.full(), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_to_chi_errors_s4_21():
    with pytest.raises(TypeError):
        to_chi(basis(2, 0))

def test_qsc_r1_to_super_from_oper_s4_22():
    rng = np.random.default_rng(43)
    d = 2
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    U, _ = np.linalg.qr(A)
    u = Qobj(U, dims=[[d], [d]])
    sup = to_super(u)
    assert sup.superrep == 'super'
    rho = np.array([[0.6, 0.2 + 0.1j], [0.2 - 0.1j, 0.4]])
    vec_rho = rho.reshape(-1, order='F')
    out = sup.full() @ vec_rho
    expected = (U @ rho @ U.conj().T).reshape(-1, order='F')
    np.testing.assert_allclose(out, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_to_super_errors_s4_23():
    with pytest.raises(TypeError):
        to_super(basis(2, 0))

def test_qsc_r1_to_kraus_from_oper_s4_24():
    rng = np.random.default_rng(47)
    d = 2
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    U, _ = np.linalg.qr(A)
    u = Qobj(U, dims=[[d], [d]])
    ks = to_kraus(u)
    assert len(ks) == 1
    np.testing.assert_allclose(ks[0].full(), U, rtol=1e-06, atol=1e-07)

def test_qsc_r1_to_kraus_from_choi_s4_25():
    rng = np.random.default_rng(53)
    d = 2
    A = rng.normal(size=(d * d, d * d)) + 1j * rng.normal(size=(d * d, d * d))
    choi_arr = A @ A.conj().T
    choi = Qobj(choi_arr, dims=[[[d], [d]], [[d], [d]]], superrep='choi')
    ks = to_kraus(choi)
    recon = np.zeros((d * d, d * d), dtype=complex)
    for k in ks:
        v = k.full().reshape(-1, order='F')
        recon += np.outer(v, v.conj())
    np.testing.assert_allclose(recon, choi_arr, rtol=1e-06, atol=1e-07)

def test_qsc_r1_to_kraus_errors_s4_26():
    with pytest.raises(TypeError):
        to_kraus(basis(2, 0))

def test_qsc_r1_to_stinespring_from_oper_s4_27():
    rng = np.random.default_rng(59)
    d = 2
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    U, _ = np.linalg.qr(A)
    u = Qobj(U, dims=[[d], [d]])
    Aop, Bop = to_stinespring(u)
    AdA = Aop.dag() @ Aop
    np.testing.assert_allclose(AdA.full(), np.eye(AdA.shape[0]), rtol=1e-06, atol=1e-07)

def test_qsc_r1_full_representation_roundtrip_s4_28():
    rng = np.random.default_rng(61)
    d = 2
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    U, _ = np.linalg.qr(A)
    u = Qobj(U, dims=[[d], [d]])
    sup = to_super(u)
    choi = to_choi(sup)
    chi = to_chi(choi)
    sup2 = to_super(chi)
    np.testing.assert_allclose(sup2.full(), sup.full(), rtol=1e-06, atol=1e-07)
    ptm = to_superpauli(sup)
    sup3 = superpauli_to_super(ptm)
    np.testing.assert_allclose(sup3.full(), sup.full(), rtol=1e-06, atol=1e-07)

def test_qsc_r1_two_qubit_asymmetric_channel_s4_29():
    rng = np.random.default_rng(67)
    d = 4
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    U, _ = np.linalg.qr(A)
    u = Qobj(U, dims=[[2, 2], [2, 2]])
    sup = to_super(u)
    choi = to_choi(sup)
    v = U.reshape(-1, order='F')
    expected = np.outer(v, v.conj())
    np.testing.assert_allclose(choi.full(), expected, rtol=1e-06, atol=1e-07)
    sup2 = to_super(choi)
    np.testing.assert_allclose(sup2.full(), sup.full(), rtol=1e-06, atol=1e-07)

def test_qsc_r1_amplitude_damping_choi_s4_30():
    gamma = 0.3
    K0 = Qobj(np.array([[1, 0], [0, np.sqrt(1 - gamma)]]), dims=[[2], [2]])
    K1 = Qobj(np.array([[0, np.sqrt(gamma)], [0, 0]]), dims=[[2], [2]])
    choi = kraus_to_choi([K0, K1])
    assert abs(choi.tr() - 2.0) < 1e-09
    assert choi.isherm
    evals = np.linalg.eigvalsh(choi.full())
    assert np.all(evals > -1e-09)
    sup = to_super(choi)
    choi2 = to_choi(sup)
    np.testing.assert_allclose(choi2.full(), choi.full(), rtol=1e-06, atol=1e-07)

def test_qsc_r1_to_superpauli_identity_channel_s4_31():
    """PTM of identity channel is the identity matrix."""
    sup = to_super(identity(2))
    ptm = to_superpauli(sup)
    np.testing.assert_allclose(ptm.full(), np.eye(4), rtol=1e-06, atol=1e-07)

def test_qsc_r1_to_superpauli_depolarizing_s4_32():
    """PTM of depolarizing channel with p: diag(1, 1-4p/3, ...)."""
    p = 0.1
    ks = [Qobj(np.sqrt(1 - p) * np.eye(2), dims=[[2], [2]]), Qobj(np.sqrt(p / 3) * sigmax().full(), dims=[[2], [2]]), Qobj(np.sqrt(p / 3) * sigmay().full(), dims=[[2], [2]]), Qobj(np.sqrt(p / 3) * sigmaz().full(), dims=[[2], [2]])]
    sup = kraus_to_super(ks)
    ptm = to_superpauli(sup)
    expected = np.diag([1.0, 1 - 4 * p / 3, 1 - 4 * p / 3, 1 - 4 * p / 3])
    np.testing.assert_allclose(ptm.full(), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_stinespring_amplitude_damping_s4_33():
    gamma = 0.4
    K0 = Qobj(np.array([[1, 0], [0, np.sqrt(1 - gamma)]]), dims=[[2], [2]])
    K1 = Qobj(np.array([[0, np.sqrt(gamma)], [0, 0]]), dims=[[2], [2]])
    choi = kraus_to_choi([K0, K1])
    Aop, Bop = to_stinespring(choi)
    AdA = Aop.dag() @ Aop
    np.testing.assert_allclose(AdA.full(), np.eye(AdA.shape[0]), rtol=1e-06, atol=1e-07)
    BdB = Bop.dag() @ Bop
    np.testing.assert_allclose(BdB.full(), np.eye(BdB.shape[0]), rtol=1e-06, atol=1e-07)

def test_qsc_r1_kraus_to_choi_single_unitary_s4_34():
    rng = np.random.default_rng(71)
    d = 2
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    U, _ = np.linalg.qr(A)
    k = Qobj(U, dims=[[d], [d]])
    choi = kraus_to_choi([k])
    v = U.reshape(-1, order='F')
    expected = np.outer(v, v.conj())
    np.testing.assert_allclose(choi.full(), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_to_choi_from_chi_s4_35():
    rng = np.random.default_rng(73)
    d = 2
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    U, _ = np.linalg.qr(A)
    u = Qobj(U, dims=[[d], [d]])
    chi = to_chi(u)
    choi = to_choi(chi)
    v = U.reshape(-1, order='F')
    expected = np.outer(v, v.conj())
    np.testing.assert_allclose(choi.full(), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_to_super_from_chi_s4_36():
    rng = np.random.default_rng(79)
    d = 2
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    U, _ = np.linalg.qr(A)
    u = Qobj(U, dims=[[d], [d]])
    chi = to_chi(u)
    sup = to_super(chi)
    sup_direct = to_super(u)
    np.testing.assert_allclose(sup.full(), sup_direct.full(), rtol=1e-06, atol=1e-07)

def test_qsc_r1_to_kraus_from_super_s4_37():
    rng = np.random.default_rng(83)
    d = 2
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    U, _ = np.linalg.qr(A)
    u = Qobj(U, dims=[[d], [d]])
    sup = to_super(u)
    ks = to_kraus(sup)
    recon = np.zeros((d * d, d * d), dtype=complex)
    for k in ks:
        v = k.full().reshape(-1, order='F')
        recon += np.outer(v, v.conj())
    v = U.reshape(-1, order='F')
    expected = np.outer(v, v.conj())
    np.testing.assert_allclose(recon, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_to_stinespring_from_super_s4_38():
    rng = np.random.default_rng(89)
    d = 2
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    U, _ = np.linalg.qr(A)
    u = Qobj(U, dims=[[d], [d]])
    sup = to_super(u)
    Aop, Bop = to_stinespring(sup)
    AdA = Aop.dag() @ Aop
    np.testing.assert_allclose(AdA.full(), np.eye(AdA.shape[0]), rtol=1e-06, atol=1e-07)

def test_qsc_r1_to_choi_from_super_s4_39():
    rng = np.random.default_rng(97)
    d = 2
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    U, _ = np.linalg.qr(A)
    u = Qobj(U, dims=[[d], [d]])
    sup = to_super(u)
    choi = to_choi(sup)
    v = U.reshape(-1, order='F')
    expected = np.outer(v, v.conj())
    np.testing.assert_allclose(choi.full(), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_to_chi_from_super_s4_40():
    rng = np.random.default_rng(101)
    d = 2
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    U, _ = np.linalg.qr(A)
    u = Qobj(U, dims=[[d], [d]])
    sup = to_super(u)
    chi = to_chi(sup)
    chi_direct = to_chi(u)
    np.testing.assert_allclose(chi.full(), chi_direct.full(), rtol=1e-06, atol=1e-07)

def test_qsc_r1_to_chi_identity_on_chi_s4_41():
    chi = to_chi(identity(2))
    assert to_chi(chi) is chi

def test_qsc_r1_to_super_identity_on_super_s4_42():
    sup = to_super(identity(2))
    assert to_super(sup) is sup

def test_qsc_r1_to_choi_identity_on_choi_s4_43():
    choi = to_choi(identity(2))
    assert to_choi(choi) is choi

def test_qsc_r1_to_superpauli_two_qubit_s4_44():
    rng = np.random.default_rng(103)
    d = 4
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    U, _ = np.linalg.qr(A)
    u = Qobj(U, dims=[[2, 2], [2, 2]])
    sup = to_super(u)
    ptm = to_superpauli(sup)
    assert ptm.shape == (16, 16)
    back = superpauli_to_super(ptm)
    np.testing.assert_allclose(back.full(), sup.full(), rtol=1e-06, atol=1e-07)

def test_qsc_r1_superpauli_to_super_non_qubit_dims_s4_45():
    ptm = Qobj(np.eye(9), dims=[[[3], [3]], [[3], [3]]], superrep='pauli')
    with pytest.raises(ValueError):
        superpauli_to_super(ptm)

def test_qsc_r1_choi_to_kraus_tol_filtering_s4_46():
    d = 2
    v1 = np.array([1.0, 0, 0, 0], dtype=complex)
    v2 = np.array([0, 1e-12, 0, 0], dtype=complex)
    choi_arr = np.outer(v1, v1.conj()) + np.outer(v2, v2.conj())
    choi = Qobj(choi_arr, dims=[[[d], [d]], [[d], [d]]], superrep='choi')
    ks = _choi_to_kraus(choi, tol=1e-09)
    assert len(ks) == 1

def test_qsc_r1_generalized_kraus_threshold_s4_47():
    d = 2
    v1 = np.array([1.0, 0, 0, 0], dtype=complex)
    v2 = np.array([0, 1e-12, 0, 0], dtype=complex)
    choi_arr = np.outer(v1, v1.conj()) + np.outer(v2, v2.conj())
    choi = Qobj(choi_arr, dims=[[[d], [d]], [[d], [d]]], superrep='choi')
    kU, kV = _generalized_kraus(choi, threshold=1e-09)
    assert len(kU) == 1
    assert len(kV) == 1

def test_qsc_r1_kraus_to_super_sparse_dense_2qubit_s4_48():
    rng = np.random.default_rng(107)
    d = 4
    K1 = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    K2 = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    ks = [Qobj(K1, dims=[[2, 2], [2, 2]]), Qobj(K2, dims=[[2, 2], [2, 2]])]
    sup_dense = kraus_to_super(ks, sparse=False)
    sup_sparse = kraus_to_super(ks, sparse=True)
    np.testing.assert_allclose(sup_dense.full(), sup_sparse.full(), rtol=1e-06, atol=1e-07)

def test_qsc_r1_to_choi_from_general_oper_s4_49():
    rng = np.random.default_rng(109)
    d = 2
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    op = Qobj(A, dims=[[d], [d]])
    choi = to_choi(op)
    v = A.reshape(-1, order='F')
    expected = np.outer(v, v.conj())
    np.testing.assert_allclose(choi.full(), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_to_super_from_general_oper_s4_50():
    rng = np.random.default_rng(113)
    d = 2
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    op = Qobj(A, dims=[[d], [d]])
    sup = to_super(op)
    rho = np.array([[0.5, 0.1 + 0.2j], [0.1 - 0.2j, 0.5]])
    vec_rho = rho.reshape(-1, order='F')
    out = sup.full() @ vec_rho
    expected = (A @ rho @ A.conj().T).reshape(-1, order='F')
    np.testing.assert_allclose(out, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_to_chi_from_general_oper_s4_51():
    rng = np.random.default_rng(127)
    d = 2
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    op = Qobj(A, dims=[[d], [d]])
    chi = to_chi(op)
    choi = to_choi(chi)
    v = A.reshape(-1, order='F')
    expected = np.outer(v, v.conj())
    np.testing.assert_allclose(choi.full(), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_to_kraus_from_general_oper_s4_52():
    rng = np.random.default_rng(131)
    d = 2
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    op = Qobj(A, dims=[[d], [d]])
    ks = to_kraus(op)
    assert len(ks) == 1
    np.testing.assert_allclose(ks[0].full(), A, rtol=1e-06, atol=1e-07)

def test_qsc_r1_superpauli_basis_nq1_entries_s4_53():
    B = _superpauli_basis(1)
    Bf = B.full()
    np.testing.assert_allclose(Bf[:, 0], np.array([1, 0, 0, 1], dtype=complex), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(Bf[:, 1], np.array([0, 1, 1, 0], dtype=complex), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(Bf[:, 2], np.array([0, -1j, 1j, 0], dtype=complex), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(Bf[:, 3], np.array([1, 0, 0, -1], dtype=complex), rtol=1e-06, atol=1e-07)

def test_qsc_r1_super_tofrom_choi_identity_s4_54():
    sup = to_super(identity(2))
    choi = _super_tofrom_choi(sup)
    expected = to_choi(identity(2)).full()
    np.testing.assert_allclose(choi.full(), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_to_superpauli_x_unitary_s4_55():
    sup = to_super(sigmax())
    ptm = to_superpauli(sup)
    expected = np.diag([1.0, 1.0, -1.0, -1.0])
    np.testing.assert_allclose(ptm.full(), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_to_superpauli_z_unitary_s4_56():
    sup = to_super(sigmaz())
    ptm = to_superpauli(sup)
    expected = np.diag([1.0, -1.0, -1.0, 1.0])
    np.testing.assert_allclose(ptm.full(), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_to_superpauli_y_unitary_s4_57():
    sup = to_super(sigmay())
    ptm = to_superpauli(sup)
    expected = np.diag([1.0, -1.0, 1.0, -1.0])
    np.testing.assert_allclose(ptm.full(), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_to_superpauli_hadamard_s4_58():
    H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
    sup = to_super(Qobj(H, dims=[[2], [2]]))
    ptm = to_superpauli(sup)
    expected = np.array([[1, 0, 0, 0], [0, 0, 0, 1], [0, 0, -1, 0], [0, 1, 0, 0]], dtype=complex)
    np.testing.assert_allclose(ptm.full(), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_to_superpauli_cnot_s4_59():
    CNOT = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)
    sup = to_super(Qobj(CNOT, dims=[[2, 2], [2, 2]]))
    ptm = to_superpauli(sup)
    assert np.max(np.abs(np.imag(ptm.full()))) < 1e-09
    back = superpauli_to_super(ptm)
    np.testing.assert_allclose(back.full(), sup.full(), rtol=1e-06, atol=1e-07)

def test_qsc_r1_to_choi_from_chi_x_s4_60():
    sup = to_super(sigmax())
    chi = to_chi(sup)
    choi = to_choi(chi)
    expected = to_choi(sup).full()
    np.testing.assert_allclose(choi.full(), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_to_super_from_chi_x_s4_61():
    sup = to_super(sigmax())
    chi = to_chi(sup)
    sup2 = to_super(chi)
    np.testing.assert_allclose(sup2.full(), sup.full(), rtol=1e-06, atol=1e-07)

def test_qsc_r1_to_kraus_from_chi_x_s4_62():
    sup = to_super(sigmax())
    chi = to_chi(sup)
    ks = to_kraus(chi)
    recon = np.zeros((4, 4), dtype=complex)
    for k in ks:
        v = k.full().reshape(-1, order='F')
        recon += np.outer(v, v.conj())
    expected = to_choi(sup).full()
    np.testing.assert_allclose(recon, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_to_stinespring_from_chi_x_s4_63():
    sup = to_super(sigmax())
    chi = to_chi(sup)
    Aop, Bop = to_stinespring(chi)
    AdA = Aop.dag() @ Aop
    np.testing.assert_allclose(AdA.full(), np.eye(AdA.shape[0]), rtol=1e-06, atol=1e-07)

def test_qsc_r1_to_superpauli_identity_2qubit_s4_64():
    sup = to_super(identity(4))
    ptm = to_superpauli(sup)
    np.testing.assert_allclose(ptm.full(), np.eye(16), rtol=1e-06, atol=1e-07)

def test_qsc_r1_to_choi_identity_2qubit_s4_65():
    sup = to_super(identity(4))
    choi = to_choi(sup)
    v = np.eye(4).reshape(-1, order='F')
    expected = np.outer(v, v.conj())
    np.testing.assert_allclose(choi.full(), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_to_kraus_identity_2qubit_s4_66():
    sup = to_super(identity(4))
    ks = to_kraus(sup)
    recon = np.zeros((16, 16), dtype=complex)
    for k in ks:
        v = k.full().reshape(-1, order='F')
        recon += np.outer(v, v.conj())
    v = np.eye(4).reshape(-1, order='F')
    expected = np.outer(v, v.conj())
    np.testing.assert_allclose(recon, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_to_stinespring_identity_2qubit_s4_67():
    sup = to_super(identity(4))
    Aop, Bop = to_stinespring(sup)
    AdA = Aop.dag() @ Aop
    np.testing.assert_allclose(AdA.full(), np.eye(AdA.shape[0]), rtol=1e-06, atol=1e-07)

def test_qsc_r1_kraus_to_choi_three_kraus_s4_68():
    rng = np.random.default_rng(149)
    d = 2
    ks = []
    for _ in range(3):
        K = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
        ks.append(Qobj(K, dims=[[d], [d]]))
    choi = kraus_to_choi(ks)
    expected = np.zeros((d * d, d * d), dtype=complex)
    for k in ks:
        v = k.full().reshape(-1, order='F')
        expected += np.outer(v, v.conj())
    np.testing.assert_allclose(choi.full(), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_kraus_to_super_three_kraus_s4_69():
    rng = np.random.default_rng(151)
    d = 2
    ks = []
    for _ in range(3):
        K = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
        ks.append(Qobj(K, dims=[[d], [d]]))
    sup = kraus_to_super(ks)
    choi = kraus_to_choi(ks)
    sup2 = to_super(choi)
    np.testing.assert_allclose(sup.full(), sup2.full(), rtol=1e-06, atol=1e-07)

def test_qsc_r1_to_choi_from_chi_rep_s4_70():
    sup = to_super(sigmay())
    chi = to_chi(sup)
    choi = to_choi(chi)
    expected = to_choi(sup).full()
    np.testing.assert_allclose(choi.full(), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_to_super_from_chi_rep_s4_71():
    sup = to_super(sigmay())
    chi = to_chi(sup)
    sup2 = to_super(chi)
    np.testing.assert_allclose(sup2.full(), sup.full(), rtol=1e-06, atol=1e-07)

def test_qsc_r1_to_chi_from_choi_rep_s4_72():
    sup = to_super(sigmay())
    choi = to_choi(sup)
    chi = to_chi(choi)
    expected = to_chi(sup).full()
    np.testing.assert_allclose(chi.full(), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_to_super_from_choi_rep_s4_73():
    sup = to_super(sigmay())
    choi = to_choi(sup)
    sup2 = to_super(choi)
    np.testing.assert_allclose(sup2.full(), sup.full(), rtol=1e-06, atol=1e-07)

def test_qsc_r1_to_kraus_from_super_rep_s4_74():
    sup = to_super(sigmay())
    ks = to_kraus(sup)
    recon = np.zeros((4, 4), dtype=complex)
    for k in ks:
        v = k.full().reshape(-1, order='F')
        recon += np.outer(v, v.conj())
    expected = to_choi(sup).full()
    np.testing.assert_allclose(recon, expected, rtol=1e-06, atol=1e-07)

# === Segment 5 ===
import numpy as np
import pytest
import qutip
from qutip.core.superop_reps import kraus_to_choi, kraus_to_super, to_superpauli, superpauli_to_super, to_choi, to_chi, to_super, to_kraus, to_stinespring, isqubitdims, _generalized_kraus, _superpauli_basis, _int_log_two, _is_power_of_two, _nq, _choi_to_kraus, _choi_to_chi, _chi_to_choi, _super_tofrom_choi, _choi_to_stinespring, _svd_u_to_kraus
from qutip.core.qobj import Qobj
from qutip.core.operators import sigmax, sigmay, sigmaz, identity
from qutip.core.states import basis

def test_qsc_r1_to_superpauli_requires_qubit_dims_s5_1():
    q = Qobj(np.eye(3), dims=[[3], [3]])
    with pytest.raises(ValueError):
        to_superpauli(q)

def test_qsc_r1_superpauli_to_super_non_square_s5_2():
    bad = Qobj(np.zeros((4, 3)), dims=[[4], [3]])
    with pytest.raises(ValueError):
        superpauli_to_super(bad)

def test_qsc_r1_svd_u_to_kraus_exact_s5_3():
    rng = np.random.default_rng(17)
    d, dK = (2, 2)
    U = rng.normal(size=(d * d, dK)) + 1j * rng.normal(size=(d * d, dK))
    S = np.array([0.5, 0.5])
    ks = _svd_u_to_kraus(U, S, d, dK, d, d)
    assert len(ks) == dK
    for k in ks:
        assert k.shape == (d, d)
    recon = np.zeros((d * d, d * d), dtype=complex)
    for k in ks:
        v = k.full().reshape(-1, order='F')
        recon += np.outer(v, v.conj())
    expected = U * S ** 2 @ U.conj().T
    np.testing.assert_allclose(recon, expected, rtol=1e-06, atol=1e-07)

# === Segment 6 ===
import numpy as np
import pytest
import qutip
from qutip.core.superop_reps import kraus_to_choi, kraus_to_super, to_superpauli, superpauli_to_super, to_choi, to_chi, to_super, to_kraus, to_stinespring, isqubitdims
from qutip.core.qobj import Qobj
from qutip.core.operators import sigmax, sigmay, sigmaz, identity
from qutip.core.states import basis
from qutip.core.dimensions import Dimensions, Space, SuperSpace, Compound, Field

def _complex_unitary(d, seed):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def test_qsc_r2_isqubitdims_pure_dims_returns_true_s6_1():
    dims = Dimensions(Space(2), Space(2))
    assert dims._pure_dims is True
    assert isqubitdims(dims) is True

def test_qsc_r2_isqubitdims_list_forms_s6_2():
    assert isqubitdims([[2], [2]]) is True
    assert isqubitdims([[2, 2], [2, 2]]) is True
    assert isqubitdims([[3], [3]]) is False

def test_qsc_r2_superpauli_to_super_type_error_s6_3():
    with pytest.raises(TypeError, match='Qobj'):
        superpauli_to_super(np.eye(4))

def test_qsc_r2_superpauli_roundtrip_complex_unitary_s6_4():
    U = _complex_unitary(2, 42)
    Uq = Qobj(U, dims=[[2], [2]])
    S = to_super(Uq)
    P = to_superpauli(S)
    assert P.superrep == 'pauli'
    S2 = superpauli_to_super(P)
    assert S2.superrep == 'super'
    np.testing.assert_allclose(S2.full(), S.full(), rtol=1e-06, atol=1e-07)

def test_qsc_r2_superpauli_roundtrip_2qubit_s6_5():
    U = _complex_unitary(4, 7)
    Uq = Qobj(U, dims=[[2, 2], [2, 2]])
    S = to_super(Uq)
    P = to_superpauli(S)
    S2 = superpauli_to_super(P)
    np.testing.assert_allclose(S2.full(), S.full(), rtol=1e-06, atol=1e-07)

def test_qsc_r2_superpauli_ptm_identity_is_identity_s6_6():
    S = to_super(identity(2))
    P = to_superpauli(S)
    np.testing.assert_allclose(P.full(), np.eye(4), rtol=1e-06, atol=1e-07)

def test_qsc_r2_superpauli_ptm_pauli_rotation_s6_7():
    S = to_super(sigmax())
    P = to_superpauli(S)
    expected = np.diag([1.0, 1.0, -1.0, -1.0])
    np.testing.assert_allclose(P.full(), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_choi_super_roundtrip_complex_channel_s6_8():
    rng = np.random.default_rng(11)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    K1 = Qobj(A, dims=[[2], [2]])
    B = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    K2 = Qobj(B, dims=[[2], [2]])
    choi = kraus_to_choi([K1, K2])
    sup = to_super(choi)
    choi2 = to_choi(sup)
    np.testing.assert_allclose(choi2.full(), choi.full(), rtol=1e-06, atol=1e-07)

def test_qsc_r2_kraus_to_choi_explicit_formula_s6_9():
    rng = np.random.default_rng(3)
    Ks = [Qobj(rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)), dims=[[2], [2]]) for _ in range(3)]
    choi = kraus_to_choi(Ks)
    expected = np.zeros((4, 4), dtype=complex)
    for K in Ks:
        v = K.full().reshape(4, order='F')
        expected += np.outer(v, v.conj())
    np.testing.assert_allclose(choi.full(), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_kraus_to_super_matches_choi_path_s6_10():
    rng = np.random.default_rng(5)
    Ks = [Qobj(rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)), dims=[[2], [2]]) for _ in range(2)]
    sup_dense = kraus_to_super(Ks, sparse=False)
    sup_sparse = kraus_to_super(Ks, sparse=True)
    np.testing.assert_allclose(sup_dense.full(), sup_sparse.full(), rtol=1e-06, atol=1e-07)

def test_qsc_r2_chi_roundtrip_complex_channel_s6_11():
    rng = np.random.default_rng(13)
    Ks = [Qobj(rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)), dims=[[2], [2]]) for _ in range(2)]
    choi = kraus_to_choi(Ks)
    chi = to_chi(choi)
    assert chi.superrep == 'chi'
    choi2 = to_choi(chi)
    np.testing.assert_allclose(choi2.full(), choi.full(), rtol=1e-06, atol=1e-07)

def test_qsc_r2_to_chi_from_super_matches_from_choi_s6_12():
    rng = np.random.default_rng(17)
    Ks = [Qobj(rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)), dims=[[2], [2]]) for _ in range(2)]
    choi = kraus_to_choi(Ks)
    sup = to_super(choi)
    chi_from_super = to_chi(sup)
    chi_from_choi = to_chi(choi)
    np.testing.assert_allclose(chi_from_super.full(), chi_from_choi.full(), rtol=1e-06, atol=1e-07)

def test_qsc_r2_to_kraus_roundtrip_complex_channel_s6_13():
    rng = np.random.default_rng(23)
    Ks = [Qobj(rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)), dims=[[2], [2]]) for _ in range(2)]
    choi = kraus_to_choi(Ks)
    recovered = to_kraus(choi)
    choi2 = kraus_to_choi(recovered)
    np.testing.assert_allclose(choi2.full(), choi.full(), rtol=1e-06, atol=1e-07)

def test_qsc_r2_to_kraus_unitary_returns_single_s6_14():
    U = Qobj(_complex_unitary(2, 29), dims=[[2], [2]])
    ks = to_kraus(U)
    assert len(ks) == 1
    np.testing.assert_allclose(ks[0].full(), U.full(), rtol=1e-06, atol=1e-07)

def test_qsc_r2_to_choi_oper_matches_sprepost_s6_15():
    U = Qobj(_complex_unitary(2, 37), dims=[[2], [2]])
    choi = to_choi(U)
    v = U.full().reshape(4, order='F')
    expected = np.outer(v, v.conj())
    np.testing.assert_allclose(choi.full(), expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_to_super_oper_matches_sprepost_s6_16():
    U = Qobj(_complex_unitary(2, 41), dims=[[2], [2]])
    sup = to_super(U)
    rng = np.random.default_rng(43)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = A @ A.conj().T
    rho /= np.trace(rho)
    vec_rho = rho.reshape(4, order='F')
    out = sup.full() @ vec_rho
    expected = (U.full() @ rho @ U.full().conj().T).reshape(4, order='F')
    np.testing.assert_allclose(out, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r2_to_choi_unsupported_type_raises_s6_17():
    ket = basis(2, 0)
    with pytest.raises(TypeError):
        to_choi(ket)

def test_qsc_r2_to_super_unsupported_type_raises_s6_18():
    ket = basis(2, 0)
    with pytest.raises(TypeError):
        to_super(ket)

def test_qsc_r2_to_kraus_unsupported_type_raises_s6_19():
    ket = basis(2, 0)
    with pytest.raises(TypeError):
        to_kraus(ket)

def test_qsc_r2_to_chi_unsupported_type_raises_s6_20():
    ket = basis(2, 0)
    with pytest.raises(TypeError):
        to_chi(ket)

def test_qsc_r2_isqubitdims_2qubit_s6_21():
    assert isqubitdims([[2, 2], [2, 2]]) is True
    assert isqubitdims([[4], [4]]) is True
    assert isqubitdims([[2, 4], [2, 4]]) is True
    assert isqubitdims([[2, 3], [2, 3]]) is False

# === Segment 7 ===
import numpy as np
import pytest
import qutip
from qutip.core.superop_reps import kraus_to_choi, kraus_to_super, to_superpauli, superpauli_to_super, to_choi, to_chi, to_super, to_kraus, to_stinespring, isqubitdims
from qutip.core.qobj import Qobj
from qutip.core.operators import sigmax, sigmay, sigmaz, identity
from qutip.core.states import basis
from qutip.core.dimensions import Dimensions, Space, SuperSpace, Field

def test_qsc_r2_superpauli_to_super_wrong_superrep_raises_s7_1():
    q = Qobj(np.eye(4), dims=[[[2], [2]], [[2], [2]]], superrep='super')
    with pytest.raises(ValueError, match='Pauli Transfer Matrix'):
        superpauli_to_super(q)

def test_qsc_r2_superpauli_nonqubit_raises_s7_2():
    q = Qobj(np.eye(9), dims=[[[3], [3]], [[3], [3]]], superrep='super')
    with pytest.raises(ValueError, match='qubit'):
        to_superpauli(q)
