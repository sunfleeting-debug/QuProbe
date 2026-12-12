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
from qutip.core.superop_reps import kraus_to_choi, kraus_to_super, to_superpauli, superpauli_to_super, to_choi, to_chi, to_super, to_kraus, to_stinespring, isqubitdims, _generalized_kraus, _superpauli_basis, _choi_to_chi, _chi_to_choi, _super_tofrom_choi, _choi_to_kraus, _svd_u_to_kraus, _nq, _int_log_two, _is_power_of_two
from qutip.core.qobj import Qobj
from qutip.core.operators import sigmax, sigmay, sigmaz, identity
from qutip.core.states import basis

def _rand_complex_unitary(d, seed):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _rand_density(d, seed):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    return rho / np.trace(rho)

def _rand_general(d, seed):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))

def test_qsc_r1_generalized_kraus_V_conj_nonidentity_s4_1():
    """[AIC-COLLAPSED] L370: V.conj().T must not collapse to identity.

    Build a Choi matrix whose SVD right-singular vectors V are genuinely
    complex (non-real, non-symmetric).  Verify the returned kV Kraus
    operators reconstruct the Choi matrix exactly, which would fail if
    V.conj() collapsed to identity.
    """
    rng = np.random.default_rng(7)
    K1 = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    K2 = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    K1 = K1 / np.linalg.norm(K1)
    K2 = K2 / np.linalg.norm(K2)
    kraus = [Qobj(K1), Qobj(K2)]
    choi = kraus_to_choi(kraus)
    assert choi.full().imag.max() > 1e-06
    kU, kV = _generalized_kraus(choi, threshold=1e-12)
    assert len(kU) == len(kV) >= 1
    d = 2
    recon = np.zeros((d * d, d * d), dtype=complex)
    for K in kU:
        v = K.full().reshape(-1, order='F')
        recon += np.outer(v, v.conj())
    np.testing.assert_allclose(recon, choi.full(), rtol=1e-06, atol=1e-08)
    recon_v = np.zeros((d * d, d * d), dtype=complex)
    for K in kV:
        v = K.full().reshape(-1, order='F')
        recon_v += np.outer(v, v.conj())
    np.testing.assert_allclose(recon_v, choi.full(), rtol=1e-06, atol=1e-08)
    total_imag = sum((np.abs(K.full().imag).sum() for K in kV))
    assert total_imag > 1e-06

def test_qsc_r1_generalized_kraus_V_conj_exact_svd_s4_2():
    """[AIC-COLLAPSED] L370: verify V.conj().T matches explicit SVD.

    Compare _generalized_kraus output against a direct scipy SVD
    reconstruction on a complex non-symmetric Choi matrix.
    """
    import scipy.linalg
    rng = np.random.default_rng(11)
    Ks = [Qobj(rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))) for _ in range(3)]
    choi = kraus_to_choi(Ks)
    choi_arr = choi.full()
    U, S, Vh = scipy.linalg.svd(choi_arr)
    nz = S > 1e-12
    dK = int(nz.sum())
    U_nz = U[:, nz]
    S_sqrt = np.sqrt(S[nz])
    V_nz = Vh.conj().T[:, nz]
    d = 2
    recon = np.zeros((d * d, d * d), dtype=complex)
    for k in range(dK):
        col = U_nz[:, k] * S_sqrt[k]
        recon += np.outer(col, col.conj())
    np.testing.assert_allclose(recon, choi_arr, rtol=1e-06, atol=1e-08)
    kU, kV = _generalized_kraus(choi, threshold=1e-12)
    recon2 = np.zeros((d * d, d * d), dtype=complex)
    for K in kU:
        v = K.full().reshape(-1, order='F')
        recon2 += np.outer(v, v.conj())
    np.testing.assert_allclose(recon2, choi_arr, rtol=1e-06, atol=1e-08)

def test_qsc_r1_superpauli_basis_nq2_exact_s4_3():
    """[TDS-UNEXERCISED-KEYS] _superpauli_basis(2) must produce the exact
    16x16 Pauli-transfer basis with correct normalization and structure.
    """
    B = _superpauli_basis(2)
    assert B.shape == (16, 16)
    arr = B.full()
    prod = arr @ arr.conj().T
    np.testing.assert_allclose(prod, np.eye(16) * 4, rtol=1e-06, atol=1e-08)
    I2 = np.eye(2)
    expected_first = np.kron(I2, I2).reshape(-1, order='F')
    np.testing.assert_allclose(arr[:, 0], expected_first, rtol=1e-06, atol=1e-08)

def test_qsc_r1_superpauli_basis_nq1_exact_s4_4():
    """[TDS-UNEXERCISED-KEYS] _superpauli_basis(1) exact structure."""
    B = _superpauli_basis(1)
    arr = B.full()
    assert arr.shape == (4, 4)
    np.testing.assert_allclose(arr @ arr.conj().T, 2 * np.eye(4), rtol=1e-06, atol=1e-08)
    np.testing.assert_allclose(arr[:, 0], np.eye(2).reshape(-1, order='F'), rtol=1e-06, atol=1e-08)

def test_qsc_r1_choi_to_chi_chi_to_choi_roundtrip_s4_5():
    """[SHALLOW-ORACLE-API] _choi_to_chi and _chi_to_choi must be exact
    inverses on a complex non-symmetric Choi matrix.
    """
    rng = np.random.default_rng(23)
    Ks = [Qobj(rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))) for _ in range(2)]
    choi = kraus_to_choi(Ks)
    chi = _choi_to_chi(choi)
    assert chi.superrep == 'chi'
    assert np.abs(chi.full().imag).max() > 1e-06
    choi2 = _chi_to_choi(chi)
    assert choi2.superrep == 'choi'
    np.testing.assert_allclose(choi2.full(), choi.full(), rtol=1e-06, atol=1e-08)

def test_qsc_r1_to_chi_complex_unitary_s4_6():
    """[SHALLOW-ORACLE-API] to_chi of a complex non-Clifford unitary
    must have nonzero imaginary chi entries.
    """
    theta = 0.37
    U = Qobj(np.array([[np.cos(theta), -np.sin(theta) * np.exp(1j * 0.73)], [np.sin(theta) * np.exp(-1j * 0.73), np.cos(theta)]]))
    chi = to_chi(U)
    arr = chi.full()
    assert np.abs(arr.imag).max() > 1e-06
    np.testing.assert_allclose(arr, arr.conj().T, rtol=1e-06, atol=1e-08)

def test_qsc_r1_super_tofrom_choi_exact_s4_7():
    """[SHALLOW-ORACLE-API] _super_tofrom_choi must be an involution on
    a complex non-symmetric superoperator.
    """
    rng = np.random.default_rng(31)
    Ks = [Qobj(rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))) for _ in range(2)]
    S = kraus_to_super(Ks)
    assert S.superrep == 'super'
    C = _super_tofrom_choi(S)
    assert C.superrep == 'choi'
    S2 = _super_tofrom_choi(C)
    assert S2.superrep == 'super'
    np.testing.assert_allclose(S2.full(), S.full(), rtol=1e-06, atol=1e-08)

def test_qsc_r1_super_tofrom_choi_exact_entries_s4_8():
    """[SHALLOW-ORACLE-API] Verify exact Choi entries for a known channel.

    For the amplitude-damping-like channel with Kraus K0 = [[1,0],[0,sqrt(1-p)]],
    K1 = [[0,sqrt(p)],[0,0]], the Choi matrix has known structure.
    """
    p = 0.3
    K0 = Qobj(np.array([[1, 0], [0, np.sqrt(1 - p)]]))
    K1 = Qobj(np.array([[0, np.sqrt(p)], [0, 0]]))
    S = kraus_to_super([K0, K1])
    C = _super_tofrom_choi(S)
    expected = np.zeros((4, 4), dtype=complex)
    for K in [K0, K1]:
        v = K.full().reshape(-1, order='F')
        expected += np.outer(v, v.conj())
    np.testing.assert_allclose(C.full(), expected, rtol=1e-06, atol=1e-08)

def test_qsc_r1_choi_to_kraus_exact_reconstruction_s4_9():
    """[SHALLOW-ORACLE-API] _choi_to_kraus must reconstruct the Choi matrix
    exactly from the returned Kraus operators.
    """
    rng = np.random.default_rng(41)
    Ks = [Qobj(rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))) for _ in range(3)]
    choi = kraus_to_choi(Ks)
    kraus = _choi_to_kraus(choi, tol=1e-12)
    assert len(kraus) >= 1
    recon = np.zeros((4, 4), dtype=complex)
    for K in kraus:
        v = K.full().reshape(-1, order='F')
        recon += np.outer(v, v.conj())
    np.testing.assert_allclose(recon, choi.full(), rtol=1e-06, atol=1e-08)

def test_qsc_r1_int_log_two_and_power_of_two_s4_10():
    """_int_log_two and _is_power_of_two exact values."""
    assert _int_log_two(1) == 0
    assert _int_log_two(2) == 1
    assert _int_log_two(4) == 2
    assert _int_log_two(8) == 3
    assert _is_power_of_two(1) is True
    assert _is_power_of_two(2) is True
    assert _is_power_of_two(4) is True
    assert _is_power_of_two(3) is False
    assert _is_power_of_two(6) is False

def test_qsc_r1_nq_exact_s4_11():
    """_nq exact values and error on non-power-of-2."""
    dims = [[[2], [2]], [[2], [2]]]
    assert _nq(dims) == 1
    dims2 = [[[2, 2], [2, 2]], [[2, 2], [2, 2]]]
    assert _nq(dims2) == 2
    with pytest.raises(ValueError):
        _nq([[[3], [3]], [[3], [3]]])

def test_qsc_r1_isqubitdims_exact_s4_12():
    """isqubitdims exact values."""
    assert isqubitdims([[2], [2]]) is True
    assert isqubitdims([[2, 2], [2, 2]]) is True
    assert isqubitdims([[3], [3]]) is False
    assert isqubitdims([[2, 3], [2, 3]]) is False

def test_qsc_r1_kraus_to_choi_exact_s4_13():
    """kraus_to_choi exact entries for a complex channel."""
    rng = np.random.default_rng(71)
    Ks = [Qobj(rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))) for _ in range(2)]
    choi = kraus_to_choi(Ks)
    expected = np.zeros((4, 4), dtype=complex)
    for K in Ks:
        v = K.full().reshape(-1, order='F')
        expected += np.outer(v, v.conj())
    np.testing.assert_allclose(choi.full(), expected, rtol=1e-06, atol=1e-08)

def test_qsc_r1_kraus_to_super_exact_s4_14():
    """kraus_to_super exact entries for a complex channel."""
    rng = np.random.default_rng(81)
    Ks = [Qobj(rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))) for _ in range(2)]
    S = kraus_to_super(Ks)
    rho = _rand_density(2, 91)
    rho_q = Qobj(rho)
    vec_rho = rho.reshape(-1, order='F')
    out = S.full() @ vec_rho
    expected = sum((K.full() @ rho @ K.full().conj().T for K in Ks))
    np.testing.assert_allclose(out, expected.reshape(-1, order='F'), rtol=1e-06, atol=1e-08)

def test_qsc_r1_to_choi_from_oper_s4_15():
    """to_choi of a unitary operator gives the correct Choi matrix."""
    U = Qobj(_rand_complex_unitary(2, 101))
    choi = to_choi(U)
    assert choi.superrep == 'choi'
    v = U.full().reshape(-1, order='F')
    expected = np.outer(v, v.conj())
    np.testing.assert_allclose(choi.full(), expected, rtol=1e-06, atol=1e-08)

def test_qsc_r1_to_super_from_oper_s4_16():
    """to_super of a unitary operator gives sprepost(U, U^dag)."""
    U = Qobj(_rand_complex_unitary(2, 111))
    S = to_super(U)
    assert S.superrep == 'super'
    rho = _rand_density(2, 121)
    out = S.full() @ rho.reshape(-1, order='F')
    expected = U.full() @ rho @ U.full().conj().T
    np.testing.assert_allclose(out, expected.reshape(-1, order='F'), rtol=1e-06, atol=1e-08)

def test_qsc_r1_to_kraus_from_oper_s4_17():
    """to_kraus of a unitary operator returns [U]."""
    U = Qobj(_rand_complex_unitary(2, 131))
    kraus = to_kraus(U)
    assert len(kraus) == 1
    np.testing.assert_allclose(kraus[0].full(), U.full(), rtol=1e-06, atol=1e-08)

def test_qsc_r1_to_kraus_from_choi_s4_18():
    """to_kraus of a Choi matrix reconstructs the channel."""
    rng = np.random.default_rng(141)
    Ks = [Qobj(rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))) for _ in range(2)]
    choi = kraus_to_choi(Ks)
    kraus = to_kraus(choi, tol=1e-12)
    recon = np.zeros((4, 4), dtype=complex)
    for K in kraus:
        v = K.full().reshape(-1, order='F')
        recon += np.outer(v, v.conj())
    np.testing.assert_allclose(recon, choi.full(), rtol=1e-06, atol=1e-08)

def test_qsc_r1_to_choi_chi_roundtrip_s4_19():
    """to_choi and to_chi round-trip on a complex channel."""
    rng = np.random.default_rng(151)
    Ks = [Qobj(rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))) for _ in range(2)]
    choi = kraus_to_choi(Ks)
    chi = to_chi(choi)
    assert chi.superrep == 'chi'
    choi2 = to_choi(chi)
    assert choi2.superrep == 'choi'
    np.testing.assert_allclose(choi2.full(), choi.full(), rtol=1e-06, atol=1e-08)

def test_qsc_r1_to_super_chi_roundtrip_s4_20():
    """to_super and to_chi round-trip on a complex channel."""
    rng = np.random.default_rng(161)
    Ks = [Qobj(rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))) for _ in range(2)]
    S = kraus_to_super(Ks)
    chi = to_chi(S)
    S2 = to_super(chi)
    np.testing.assert_allclose(S2.full(), S.full(), rtol=1e-06, atol=1e-08)

def test_qsc_r1_to_choi_errors_s4_21():
    """to_choi raises TypeError for unsupported types."""
    with pytest.raises(TypeError):
        to_choi(Qobj(basis(2, 0)))

def test_qsc_r1_to_chi_errors_s4_22():
    """to_chi raises TypeError for unsupported types."""
    with pytest.raises(TypeError):
        to_chi(Qobj(basis(2, 0)))

def test_qsc_r1_to_super_errors_s4_23():
    """to_super raises TypeError for unsupported types."""
    with pytest.raises(TypeError):
        to_super(Qobj(basis(2, 0)))

def test_qsc_r1_to_kraus_errors_s4_24():
    """to_kraus raises TypeError for unsupported types."""
    with pytest.raises(TypeError):
        to_kraus(Qobj(basis(2, 0)))

def test_qsc_r1_superpauli_to_super_errors_s4_25():
    """superpauli_to_super raises on non-pauli superrep."""
    S = to_super(Qobj(np.eye(2)))
    with pytest.raises(ValueError):
        superpauli_to_super(S)
    with pytest.raises(TypeError):
        superpauli_to_super(np.eye(4))

def test_qsc_r1_to_superpauli_errors_s4_26():
    """to_superpauli raises on non-qubit dims."""
    S = to_super(Qobj(np.eye(3)))
    with pytest.raises(ValueError):
        to_superpauli(S)

def test_qsc_r1_generalized_kraus_errors_s4_27():
    """_generalized_kraus raises on non-Choi input."""
    S = to_super(Qobj(np.eye(2)))
    with pytest.raises(ValueError):
        _generalized_kraus(S)

def test_qsc_r1_super_tofrom_choi_errors_s4_28():
    """_super_tofrom_choi raises on non-super input."""
    with pytest.raises(ValueError):
        _super_tofrom_choi(Qobj(np.eye(2)))

def test_qsc_r1_to_superpauli_2qubit_s4_29():
    """to_superpauli on a 2-qubit complex unitary."""
    U1 = _rand_complex_unitary(2, 171)
    U2 = _rand_complex_unitary(2, 181)
    U = Qobj(np.kron(U1, U2))
    S = to_super(U)
    ptm = to_superpauli(S)
    assert ptm.shape == (16, 16)
    S2 = superpauli_to_super(ptm)
    np.testing.assert_allclose(S2.full(), S.full(), rtol=1e-06, atol=1e-08)

def test_qsc_r1_to_chi_2qubit_s4_30():
    """to_chi on a 2-qubit complex unitary."""
    U1 = _rand_complex_unitary(2, 191)
    U2 = _rand_complex_unitary(2, 201)
    U = Qobj(np.kron(U1, U2))
    chi = to_chi(U)
    assert chi.shape == (16, 16)
    arr = chi.full()
    np.testing.assert_allclose(arr, arr.conj().T, rtol=1e-06, atol=1e-08)

def test_qsc_r1_kraus_to_super_sparse_s4_31():
    """kraus_to_super with sparse=True matches dense."""
    rng = np.random.default_rng(211)
    Ks = [Qobj(rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))) for _ in range(2)]
    S_dense = kraus_to_super(Ks, sparse=False)
    S_sparse = kraus_to_super(Ks, sparse=True)
    np.testing.assert_allclose(S_sparse.full(), S_dense.full(), rtol=1e-06, atol=1e-08)

def test_qsc_r1_choi_to_chi_2qubit_s4_32():
    """_choi_to_chi and _chi_to_choi round-trip on 2-qubit channel."""
    rng = np.random.default_rng(231)
    Ks = [Qobj(rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))) for _ in range(2)]
    choi = kraus_to_choi(Ks)
    chi = _choi_to_chi(choi)
    choi2 = _chi_to_choi(chi)
    np.testing.assert_allclose(choi2.full(), choi.full(), rtol=1e-06, atol=1e-08)

def test_qsc_r1_superpauli_basis_orthonormality_nq2_s4_33():
    """_superpauli_basis(2) orthonormality and exact first column."""
    B = _superpauli_basis(2)
    arr = B.full()
    np.testing.assert_allclose(arr @ arr.conj().T, 4 * np.eye(16), rtol=1e-06, atol=1e-08)
    I4 = np.eye(4)
    np.testing.assert_allclose(arr[:, 0], I4.reshape(-1, order='F'), rtol=1e-06, atol=1e-08)

def test_qsc_r1_to_superpauli_identity_s4_34():
    """to_superpauli of identity channel gives identity PTM."""
    U = Qobj(np.eye(2))
    S = to_super(U)
    ptm = to_superpauli(S)
    np.testing.assert_allclose(ptm.full(), np.eye(4), rtol=1e-06, atol=1e-08)

def test_qsc_r1_to_superpauli_pauli_x_s4_35():
    """to_superpauli of X gate gives the correct PTM."""
    U = Qobj(sigmax().full())
    S = to_super(U)
    ptm = to_superpauli(S)
    expected = np.diag([1, 1, -1, -1]).astype(complex)
    np.testing.assert_allclose(ptm.full(), expected, rtol=1e-06, atol=1e-08)

def test_qsc_r1_to_superpauli_pauli_z_s4_36():
    """to_superpauli of Z gate gives the correct PTM."""
    U = Qobj(sigmaz().full())
    S = to_super(U)
    ptm = to_superpauli(S)
    expected = np.diag([1, -1, -1, 1]).astype(complex)
    np.testing.assert_allclose(ptm.full(), expected, rtol=1e-06, atol=1e-08)

def test_qsc_r1_to_superpauli_pauli_y_s4_37():
    """to_superpauli of Y gate gives the correct PTM."""
    U = Qobj(sigmay().full())
    S = to_super(U)
    ptm = to_superpauli(S)
    expected = np.diag([1, -1, 1, -1]).astype(complex)
    np.testing.assert_allclose(ptm.full(), expected, rtol=1e-06, atol=1e-08)

def test_qsc_r1_choi_to_kraus_tol_s4_38():
    """_choi_to_kraus respects the tolerance parameter."""
    rng = np.random.default_rng(241)
    Ks = [Qobj(rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))) for _ in range(2)]
    choi = kraus_to_choi(Ks)
    kraus = _choi_to_kraus(choi, tol=10000000000.0)
    assert len(kraus) == 0

def test_qsc_r1_to_choi_from_super_s4_39():
    """to_choi of a super operator matches _super_tofrom_choi."""
    rng = np.random.default_rng(251)
    Ks = [Qobj(rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))) for _ in range(2)]
    S = kraus_to_super(Ks)
    choi = to_choi(S)
    expected = _super_tofrom_choi(S)
    np.testing.assert_allclose(choi.full(), expected.full(), rtol=1e-06, atol=1e-08)

def test_qsc_r1_to_super_from_choi_s4_40():
    """to_super of a Choi matrix matches _super_tofrom_choi."""
    rng = np.random.default_rng(261)
    Ks = [Qobj(rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))) for _ in range(2)]
    choi = kraus_to_choi(Ks)
    S = to_super(choi)
    expected = _super_tofrom_choi(choi)
    np.testing.assert_allclose(S.full(), expected.full(), rtol=1e-06, atol=1e-08)

def test_qsc_r1_generalized_kraus_threshold_s4_41():
    """_generalized_kraus respects the threshold parameter."""
    rng = np.random.default_rng(271)
    Ks = [Qobj(rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))) for _ in range(2)]
    choi = kraus_to_choi(Ks)
    kU, kV = _generalized_kraus(choi, threshold=10000000000.0)
    assert len(kU) == 0
    assert len(kV) == 0

def test_qsc_r1_superpauli_to_super_identity_s4_42():
    """superpauli_to_super of identity PTM gives identity superoperator."""
    ptm = Qobj(np.eye(4), superrep='pauli', dims=[[[2], [2]], [[2], [2]]])
    S = superpauli_to_super(ptm)
    assert S.superrep == 'super'
    np.testing.assert_allclose(S.full(), np.eye(4), rtol=1e-06, atol=1e-08)

def test_qsc_r1_to_superpauli_roundtrip_2qubit_s4_43():
    """to_superpauli / superpauli_to_super round-trip on 2-qubit channel."""
    rng = np.random.default_rng(281)
    Ks = [Qobj(rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))) for _ in range(2)]
    S = kraus_to_super(Ks)
    ptm = to_superpauli(S)
    S2 = superpauli_to_super(ptm)
    np.testing.assert_allclose(S2.full(), S.full(), rtol=1e-06, atol=1e-08)

def test_qsc_r1_to_kraus_from_super_s4_44():
    """to_kraus of a super operator reconstructs the channel."""
    rng = np.random.default_rng(291)
    Ks = [Qobj(rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))) for _ in range(2)]
    S = kraus_to_super(Ks)
    kraus = to_kraus(S, tol=1e-12)
    recon = np.zeros((4, 4), dtype=complex)
    for K in kraus:
        v = K.full().reshape(-1, order='F')
        recon += np.outer(v, v.conj())
    np.testing.assert_allclose(recon, kraus_to_choi(Ks).full(), rtol=1e-06, atol=1e-08)

def test_qsc_r1_to_kraus_from_chi_s4_45():
    """to_kraus of a chi matrix reconstructs the channel."""
    rng = np.random.default_rng(301)
    Ks = [Qobj(rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))) for _ in range(2)]
    chi = to_chi(kraus_to_choi(Ks))
    kraus = to_kraus(chi, tol=1e-12)
    recon = np.zeros((4, 4), dtype=complex)
    for K in kraus:
        v = K.full().reshape(-1, order='F')
        recon += np.outer(v, v.conj())
    np.testing.assert_allclose(recon, kraus_to_choi(Ks).full(), rtol=1e-06, atol=1e-08)

def test_qsc_r1_kraus_to_choi_single_kraus_s4_46():
    """kraus_to_choi with a single complex Kraus operator."""
    K = Qobj(_rand_general(2, 341))
    choi = kraus_to_choi([K])
    v = K.full().reshape(-1, order='F')
    expected = np.outer(v, v.conj())
    np.testing.assert_allclose(choi.full(), expected, rtol=1e-06, atol=1e-08)

def test_qsc_r1_kraus_to_super_single_kraus_s4_47():
    """kraus_to_super with a single complex Kraus operator."""
    K = Qobj(_rand_general(2, 351))
    S = kraus_to_super([K])
    rho = _rand_density(2, 361)
    out = S.full() @ rho.reshape(-1, order='F')
    expected = K.full() @ rho @ K.full().conj().T
    np.testing.assert_allclose(out, expected.reshape(-1, order='F'), rtol=1e-06, atol=1e-08)

def test_qsc_r1_to_superpauli_2qubit_identity_s4_48():
    """to_superpauli of 2-qubit identity gives 16x16 identity PTM."""
    U = Qobj(np.eye(4))
    S = to_super(U)
    ptm = to_superpauli(S)
    np.testing.assert_allclose(ptm.full(), np.eye(16), rtol=1e-06, atol=1e-08)

def test_qsc_r1_superpauli_basis_nq2_columns_s4_49():
    """_superpauli_basis(2) columns are vec of Pauli strings."""
    B = _superpauli_basis(2)
    arr = B.full()
    I4 = np.eye(4)
    np.testing.assert_allclose(arr[:, 0], I4.reshape(-1, order='F'), rtol=1e-06, atol=1e-08)
    IX = np.kron(np.eye(2), sigmax().full())
    np.testing.assert_allclose(arr[:, 1], IX.reshape(-1, order='F'), rtol=1e-06, atol=1e-08)

def test_qsc_r1_to_choi_from_oper_2qubit_s4_50():
    """to_choi of a 2-qubit unitary operator."""
    U1 = _rand_complex_unitary(2, 371)
    U2 = _rand_complex_unitary(2, 381)
    U = Qobj(np.kron(U1, U2))
    choi = to_choi(U)
    v = U.full().reshape(-1, order='F')
    expected = np.outer(v, v.conj())
    np.testing.assert_allclose(choi.full(), expected, rtol=1e-06, atol=1e-08)

def test_qsc_r1_to_super_from_oper_2qubit_s4_51():
    """to_super of a 2-qubit unitary operator."""
    U1 = _rand_complex_unitary(2, 391)
    U2 = _rand_complex_unitary(2, 401)
    U = Qobj(np.kron(U1, U2))
    S = to_super(U)
    rho = _rand_density(4, 411)
    out = S.full() @ rho.reshape(-1, order='F')
    expected = U.full() @ rho @ U.full().conj().T
    np.testing.assert_allclose(out, expected.reshape(-1, order='F'), rtol=1e-06, atol=1e-08)

def test_qsc_r1_to_kraus_from_oper_2qubit_s4_52():
    """to_kraus of a 2-qubit unitary operator returns [U]."""
    U1 = _rand_complex_unitary(2, 421)
    U2 = _rand_complex_unitary(2, 431)
    U = Qobj(np.kron(U1, U2))
    kraus = to_kraus(U)
    assert len(kraus) == 1
    np.testing.assert_allclose(kraus[0].full(), U.full(), rtol=1e-06, atol=1e-08)

def test_qsc_r1_choi_to_kraus_2qubit_s4_53():
    """_choi_to_kraus on a 2-qubit channel."""
    rng = np.random.default_rng(461)
    Ks = [Qobj(rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))) for _ in range(2)]
    choi = kraus_to_choi(Ks)
    kraus = _choi_to_kraus(choi, tol=1e-12)
    recon = np.zeros((16, 16), dtype=complex)
    for K in kraus:
        v = K.full().reshape(-1, order='F')
        recon += np.outer(v, v.conj())
    np.testing.assert_allclose(recon, choi.full(), rtol=1e-06, atol=1e-08)

def test_qsc_r1_super_tofrom_choi_2qubit_s4_54():
    """_super_tofrom_choi on a 2-qubit channel."""
    rng = np.random.default_rng(471)
    Ks = [Qobj(rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))) for _ in range(2)]
    S = kraus_to_super(Ks)
    C = _super_tofrom_choi(S)
    S2 = _super_tofrom_choi(C)
    np.testing.assert_allclose(S2.full(), S.full(), rtol=1e-06, atol=1e-08)

def test_qsc_r1_to_choi_chi_2qubit_roundtrip_s4_55():
    """to_choi / to_chi round-trip on 2-qubit channel."""
    rng = np.random.default_rng(481)
    Ks = [Qobj(rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))) for _ in range(2)]
    choi = kraus_to_choi(Ks)
    chi = to_chi(choi)
    choi2 = to_choi(chi)
    np.testing.assert_allclose(choi2.full(), choi.full(), rtol=1e-06, atol=1e-08)

def test_qsc_r1_to_super_chi_2qubit_roundtrip_s4_56():
    """to_super / to_chi round-trip on 2-qubit channel."""
    rng = np.random.default_rng(491)
    Ks = [Qobj(rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))) for _ in range(2)]
    S = kraus_to_super(Ks)
    chi = to_chi(S)
    S2 = to_super(chi)
    np.testing.assert_allclose(S2.full(), S.full(), rtol=1e-06, atol=1e-08)

def test_qsc_r1_to_kraus_from_super_2qubit_s4_57():
    """to_kraus of a 2-qubit super operator."""
    rng = np.random.default_rng(501)
    Ks = [Qobj(rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))) for _ in range(2)]
    S = kraus_to_super(Ks)
    kraus = to_kraus(S, tol=1e-12)
    recon = np.zeros((16, 16), dtype=complex)
    for K in kraus:
        v = K.full().reshape(-1, order='F')
        recon += np.outer(v, v.conj())
    np.testing.assert_allclose(recon, kraus_to_choi(Ks).full(), rtol=1e-06, atol=1e-08)

def test_qsc_r1_to_kraus_from_chi_2qubit_s4_58():
    """to_kraus of a 2-qubit chi matrix."""
    rng = np.random.default_rng(511)
    Ks = [Qobj(rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))) for _ in range(2)]
    chi = to_chi(kraus_to_choi(Ks))
    kraus = to_kraus(chi, tol=1e-12)
    recon = np.zeros((16, 16), dtype=complex)
    for K in kraus:
        v = K.full().reshape(-1, order='F')
        recon += np.outer(v, v.conj())
    np.testing.assert_allclose(recon, kraus_to_choi(Ks).full(), rtol=1e-06, atol=1e-08)

def test_qsc_r1_superpauli_basis_nq2_orthonormality_s4_59():
    """_superpauli_basis(2) orthonormality."""
    B = _superpauli_basis(2)
    arr = B.full()
    np.testing.assert_allclose(arr @ arr.conj().T, 4 * np.eye(16), rtol=1e-06, atol=1e-08)

def test_qsc_r1_to_superpauli_2qubit_cnot_s4_60():
    """to_superpauli of CNOT gate."""
    CNOT = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)
    U = Qobj(CNOT)
    S = to_super(U)
    ptm = to_superpauli(S)
    S2 = superpauli_to_super(ptm)
    np.testing.assert_allclose(S2.full(), S.full(), rtol=1e-06, atol=1e-08)

def test_qsc_r1_to_chi_2qubit_cnot_s4_61():
    """to_chi of CNOT gate."""
    CNOT = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)
    U = Qobj(CNOT)
    chi = to_chi(U)
    arr = chi.full()
    np.testing.assert_allclose(arr, arr.conj().T, rtol=1e-06, atol=1e-08)

def test_qsc_r1_to_choi_2qubit_cnot_s4_62():
    """to_choi of CNOT gate."""
    CNOT = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)
    U = Qobj(CNOT)
    choi = to_choi(U)
    v = U.full().reshape(-1, order='F')
    expected = np.outer(v, v.conj())
    np.testing.assert_allclose(choi.full(), expected, rtol=1e-06, atol=1e-08)

def test_qsc_r1_to_super_2qubit_cnot_s4_63():
    """to_super of CNOT gate."""
    CNOT = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)
    U = Qobj(CNOT)
    S = to_super(U)
    rho = _rand_density(4, 541)
    out = S.full() @ rho.reshape(-1, order='F')
    expected = U.full() @ rho @ U.full().conj().T
    np.testing.assert_allclose(out, expected.reshape(-1, order='F'), rtol=1e-06, atol=1e-08)

def test_qsc_r1_to_kraus_2qubit_cnot_s4_64():
    """to_kraus of CNOT gate returns [U]."""
    CNOT = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)
    U = Qobj(CNOT)
    kraus = to_kraus(U)
    assert len(kraus) == 1
    np.testing.assert_allclose(kraus[0].full(), U.full(), rtol=1e-06, atol=1e-08)

def test_qsc_r1_to_superpauli_2qubit_swap_s4_65():
    """to_superpauli of SWAP gate."""
    SWAP = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)
    U = Qobj(SWAP)
    S = to_super(U)
    ptm = to_superpauli(S)
    S2 = superpauli_to_super(ptm)
    np.testing.assert_allclose(S2.full(), S.full(), rtol=1e-06, atol=1e-08)

def test_qsc_r1_to_chi_2qubit_swap_s4_66():
    """to_chi of SWAP gate."""
    SWAP = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)
    U = Qobj(SWAP)
    chi = to_chi(U)
    arr = chi.full()
    np.testing.assert_allclose(arr, arr.conj().T, rtol=1e-06, atol=1e-08)

def test_qsc_r1_to_choi_2qubit_swap_s4_67():
    """to_choi of SWAP gate."""
    SWAP = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)
    U = Qobj(SWAP)
    choi = to_choi(U)
    v = U.full().reshape(-1, order='F')
    expected = np.outer(v, v.conj())
    np.testing.assert_allclose(choi.full(), expected, rtol=1e-06, atol=1e-08)

def test_qsc_r1_to_super_2qubit_swap_s4_68():
    """to_super of SWAP gate."""
    SWAP = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)
    U = Qobj(SWAP)
    S = to_super(U)
    rho = _rand_density(4, 551)
    out = S.full() @ rho.reshape(-1, order='F')
    expected = U.full() @ rho @ U.full().conj().T
    np.testing.assert_allclose(out, expected.reshape(-1, order='F'), rtol=1e-06, atol=1e-08)

def test_qsc_r1_to_kraus_2qubit_swap_s4_69():
    """to_kraus of SWAP gate returns [U]."""
    SWAP = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)
    U = Qobj(SWAP)
    kraus = to_kraus(U)
    assert len(kraus) == 1
    np.testing.assert_allclose(kraus[0].full(), U.full(), rtol=1e-06, atol=1e-08)

# === Segment 5 ===
import numpy as np
import pytest
import qutip
from qutip.core.superop_reps import kraus_to_choi, kraus_to_super, to_superpauli, superpauli_to_super, to_choi, to_chi, to_super, to_kraus, to_stinespring, isqubitdims
from qutip.core.qobj import Qobj
from qutip.core.operators import sigmax, sigmay, sigmaz, identity
from qutip.core.states import basis
from qutip.core.dimensions import Dimensions, Space, SuperSpace, Compound, Field

def test_qsc_r2_isqubitdims_pure_dims_powers_of_two_s5_1():
    d = Dimensions(Space(2), Space(4))
    assert d._pure_dims
    assert isqubitdims(d) is True
    d2 = Dimensions(Space(3), Space(2))
    assert d2._pure_dims
    assert isqubitdims(d2) is False

def test_qsc_r2_isqubitdims_list_forms_s5_2():
    assert isqubitdims([[2], [2]]) is True
    assert isqubitdims([[2, 2], [2, 2]]) is True
    assert isqubitdims([[3], [3]]) is False
    assert isqubitdims([[2], [3]]) is False

def test_qsc_r2_superpauli_to_super_type_and_rep_errors_s5_3():
    with pytest.raises(TypeError):
        superpauli_to_super(np.eye(4))
    q = to_super(sigmax())
    assert q.superrep == 'super'
    with pytest.raises(ValueError):
        superpauli_to_super(q)

def test_qsc_r2_pauli_roundtrip_identity_channel_s5_4():
    S = to_super(identity(2))
    P = to_superpauli(S)
    assert P.superrep == 'pauli'
    np.testing.assert_allclose(P.full(), np.eye(4), rtol=1e-09, atol=1e-09)
    S2 = superpauli_to_super(P)
    assert S2.superrep == 'super'
    np.testing.assert_allclose(S2.full(), S.full(), rtol=1e-09, atol=1e-09)

def test_qsc_r2_pauli_roundtrip_generic_unitary_s5_5():
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    Uq = Qobj(U, dims=[[2], [2]])
    S = to_super(Uq)
    P = to_superpauli(S)
    S2 = superpauli_to_super(P)
    np.testing.assert_allclose(S2.full(), S.full(), rtol=1e-08, atol=1e-09)

def test_qsc_r2_pauli_ptm_orthogonality_trace_s5_6():
    rng = np.random.default_rng(7)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    P = to_superpauli(to_super(Qobj(U, dims=[[2], [2]])))
    M = P.full()
    np.testing.assert_allclose(M.conj().T @ M, np.eye(4), rtol=1e-08, atol=1e-09)

def test_qsc_r2_pauli_2qubit_roundtrip_s5_7():
    S = to_super(identity([2, 2]))
    P = to_superpauli(S)
    assert P.shape == (16, 16)
    S2 = superpauli_to_super(P)
    np.testing.assert_allclose(S2.full(), S.full(), rtol=1e-08, atol=1e-09)

def test_qsc_r2_to_superpauli_nonqubit_raises_s5_8():
    q = Qobj(np.eye(9), dims=[[[3], [3]], [[3], [3]]], superrep='super')
    with pytest.raises(ValueError):
        to_superpauli(q)

def test_qsc_r2_choi_super_roundtrip_s5_9():
    rng = np.random.default_rng(11)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    rho_q = Qobj(rho, dims=[[2], [2]])
    S = to_super(rho_q)
    C = to_choi(S)
    S2 = to_super(C)
    np.testing.assert_allclose(S2.full(), S.full(), rtol=1e-08, atol=1e-09)

def test_qsc_r2_kraus_to_choi_matches_action_s5_10():
    K0 = Qobj(np.array([[1, 0], [0, np.sqrt(0.7)]]), dims=[[2], [2]])
    K1 = Qobj(np.array([[0, np.sqrt(0.3)], [0, 0]]), dims=[[2], [2]])
    C = kraus_to_choi([K0, K1])
    v0 = K0.full().reshape(-1, order='F')
    v1 = K1.full().reshape(-1, order='F')
    expected = np.outer(v0, v0.conj()) + np.outer(v1, v1.conj())
    np.testing.assert_allclose(C.full(), expected, rtol=1e-09, atol=1e-10)

def test_qsc_r2_kraus_to_super_matches_choi_path_s5_11():
    K0 = Qobj(np.array([[1, 0], [0, np.sqrt(0.7)]]), dims=[[2], [2]])
    K1 = Qobj(np.array([[0, np.sqrt(0.3)], [0, 0]]), dims=[[2], [2]])
    S_dense = kraus_to_super([K0, K1], sparse=False)
    S_sparse = kraus_to_super([K0, K1], sparse=True)
    np.testing.assert_allclose(S_dense.full(), S_sparse.full(), rtol=1e-08, atol=1e-09)

def test_qsc_r2_to_kraus_roundtrip_channel_action_s5_12():
    K0 = Qobj(np.array([[1, 0], [0, np.sqrt(0.6)]]), dims=[[2], [2]])
    K1 = Qobj(np.array([[0, np.sqrt(0.4)], [0, 0]]), dims=[[2], [2]])
    C = kraus_to_choi([K0, K1])
    ks = to_kraus(C)
    rng = np.random.default_rng(3)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    rho_q = Qobj(rho, dims=[[2], [2]])
    out_ref = sum((K.full() @ rho @ K.full().conj().T for K in [K0, K1]))
    out_got = sum((K.full() @ rho @ K.full().conj().T for K in ks))
    np.testing.assert_allclose(out_got, out_ref, rtol=1e-07, atol=1e-08)

def test_qsc_r2_to_kraus_unitary_returns_single_s5_13():
    U = sigmax()
    ks = to_kraus(U)
    assert len(ks) == 1
    np.testing.assert_allclose(ks[0].full(), U.full(), rtol=1e-09, atol=1e-10)

def test_qsc_r2_to_kraus_bad_type_raises_s5_14():
    ket = basis(2, 0)
    with pytest.raises(TypeError):
        to_kraus(ket)

def test_qsc_r2_chi_roundtrip_via_choi_s5_15():
    rng = np.random.default_rng(5)
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    S = to_super(Qobj(rho, dims=[[2], [2]]))
    chi = to_chi(S)
    assert chi.superrep == 'chi'
    C = to_choi(chi)
    S2 = to_super(C)
    np.testing.assert_allclose(S2.full(), S.full(), rtol=1e-07, atol=1e-08)

def test_qsc_r2_to_chi_bad_type_raises_s5_16():
    ket = basis(2, 0)
    with pytest.raises(TypeError):
        to_chi(ket)

def test_qsc_r2_to_choi_bad_type_raises_s5_17():
    ket = basis(2, 0)
    with pytest.raises(TypeError):
        to_choi(ket)

def test_qsc_r2_to_super_bad_type_raises_s5_18():
    ket = basis(2, 0)
    with pytest.raises(TypeError):
        to_super(ket)

def test_qsc_r2_to_choi_oper_matches_sprepost_s5_19():
    rng = np.random.default_rng(13)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    Uq = Qobj(U, dims=[[2], [2]])
    C = to_choi(Uq)
    S = to_super(Uq)
    C2 = to_choi(S)
    np.testing.assert_allclose(C.full(), C2.full(), rtol=1e-08, atol=1e-09)

def test_qsc_r2_stinespring_unitary_channel_s5_20():
    U = sigmay()
    A, B = to_stinespring(U)
    Af = A.full()
    Bf = B.full()
    dK = A.shape[0] // 2
    rng = np.random.default_rng(19)
    M = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = M @ M.conj().T
    rho = rho / np.trace(rho)
    out = np.zeros((2, 2), dtype=complex)
    for k in range(dK):
        Ak = Af[2 * k:2 * k + 2, :]
        Bk = Bf[2 * k:2 * k + 2, :]
        out += Ak @ rho @ Bk.conj().T
    ref = U.full() @ rho @ U.full().conj().T
    np.testing.assert_allclose(out, ref, rtol=1e-07, atol=1e-08)

def test_qsc_r2_super_tofrom_choi_requires_super_s5_21():
    from qutip.core.superop_reps import _super_tofrom_choi
    with pytest.raises(ValueError):
        _super_tofrom_choi(sigmax())

def test_qsc_r2_super_tofrom_choi_bad_rep_s5_22():
    from qutip.core.superop_reps import _super_tofrom_choi
    q = Qobj(np.eye(4), dims=[[[2], [2]], [[2], [2]]], superrep='super')
    q.superrep = 'chi'
    with pytest.raises(ValueError):
        _super_tofrom_choi(q)

def test_qsc_r2_generalized_kraus_requires_choi_s5_23():
    from qutip.core.superop_reps import _generalized_kraus
    S = to_super(identity(2))
    with pytest.raises(ValueError):
        _generalized_kraus(S)

def test_qsc_r2_nq_non_power_of_two_raises_s5_24():
    from qutip.core.superop_reps import _nq
    with pytest.raises(ValueError):
        _nq([[3], [3]])

def test_qsc_r2_int_log_two_and_power_of_two_s5_25():
    from qutip.core.superop_reps import _int_log_two, _is_power_of_two
    assert _int_log_two(2) == 1
    assert _int_log_two(4) == 2
    assert _int_log_two(8) == 3
    assert _is_power_of_two(2) is True
    assert _is_power_of_two(4) is True
    assert _is_power_of_two(3) is False
    assert _is_power_of_two(2.0) is False

def test_qsc_r2_superpauli_basis_orthogonality_s5_26():
    from qutip.core.superop_reps import _superpauli_basis
    B = _superpauli_basis(1)
    M = B.full()
    np.testing.assert_allclose(M.conj().T @ M, 2 * np.eye(4), rtol=1e-09, atol=1e-10)

def test_qsc_r2_superpauli_basis_2qubit_shape_s5_27():
    from qutip.core.superop_reps import _superpauli_basis
    B = _superpauli_basis(2)
    assert B.shape == (16, 16)
    M = B.full()
    np.testing.assert_allclose(M.conj().T @ M, 4 * np.eye(16), rtol=1e-08, atol=1e-09)

def test_qsc_r2_choi_unitary_exact_s5_28():
    U = sigmax()
    C = to_choi(U)
    v = U.full().reshape(-1, order='F')
    expected = np.outer(v, v.conj())
    np.testing.assert_allclose(C.full(), expected, rtol=1e-09, atol=1e-10)

def test_qsc_r2_channel_action_on_plus_states_s5_29():
    K0 = Qobj(np.array([[1, 0], [0, np.sqrt(0.7)]]), dims=[[2], [2]])
    K1 = Qobj(np.array([[0, np.sqrt(0.3)], [0, 0]]), dims=[[2], [2]])
    S = kraus_to_super([K0, K1])
    plus = np.array([1, 1]) / np.sqrt(2)
    rho_plus = np.outer(plus, plus.conj())
    vec = rho_plus.reshape(-1, order='F')
    out_vec = S.full() @ vec
    out = out_vec.reshape(2, 2, order='F')
    ref = sum((K.full() @ rho_plus @ K.full().conj().T for K in [K0, K1]))
    np.testing.assert_allclose(out, ref, rtol=1e-08, atol=1e-09)
    plusi = np.array([1, 1j]) / np.sqrt(2)
    rho_plusi = np.outer(plusi, plusi.conj())
    vec2 = rho_plusi.reshape(-1, order='F')
    out2 = (S.full() @ vec2).reshape(2, 2, order='F')
    ref2 = sum((K.full() @ rho_plusi @ K.full().conj().T for K in [K0, K1]))
    np.testing.assert_allclose(out2, ref2, rtol=1e-08, atol=1e-09)

def test_qsc_r2_2qubit_asymmetric_channel_roundtrip_s5_30():
    U = np.eye(4, dtype=complex)
    U[2, 2] = 0
    U[3, 3] = 0
    U[2, 3] = 1
    U[3, 2] = 1
    U[2, 2] = np.exp(1j * 0.37)
    U[3, 3] = np.exp(1j * 0.73)
    Uq = Qobj(U, dims=[[2, 2], [2, 2]])
    S = to_super(Uq)
    C = to_choi(S)
    S2 = to_super(C)
    np.testing.assert_allclose(S2.full(), S.full(), rtol=1e-08, atol=1e-09)
    P = to_superpauli(S)
    S3 = superpauli_to_super(P)
    np.testing.assert_allclose(S3.full(), S.full(), rtol=1e-07, atol=1e-08)

def test_qsc_r2_to_super_from_chi_s5_31():
    S = to_super(identity(2))
    chi = to_chi(S)
    S2 = to_super(chi)
    np.testing.assert_allclose(S2.full(), S.full(), rtol=1e-08, atol=1e-09)

def test_qsc_r2_to_choi_from_chi_s5_32():
    S = to_super(sigmax())
    chi = to_chi(S)
    C = to_choi(chi)
    C2 = to_choi(S)
    np.testing.assert_allclose(C.full(), C2.full(), rtol=1e-08, atol=1e-09)

def test_qsc_r2_to_chi_of_oper_s5_33():
    U = sigmaz()
    chi = to_chi(U)
    assert chi.superrep == 'chi'
    S = to_super(chi)
    S_ref = to_super(U)
    np.testing.assert_allclose(S.full(), S_ref.full(), rtol=1e-08, atol=1e-09)

# === Segment 6 ===
import numpy as np
import pytest
import qutip
from qutip.core.superop_reps import kraus_to_choi, kraus_to_super, to_superpauli, superpauli_to_super, to_choi, to_chi, to_super, to_kraus, to_stinespring, isqubitdims
from qutip.core.qobj import Qobj
from qutip.core.operators import sigmax, sigmay, sigmaz, identity
from qutip.core.states import basis
from qutip.core.dimensions import Dimensions, Space, SuperSpace, Compound, Field

def test_qsc_r2_choi_phase_rich_unitary_s6_1():
    rng = np.random.default_rng(23)
    Z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    Uq = Qobj(U, dims=[[2], [2]])
    C = to_choi(Uq)
    M = C.full()
    tr = np.trace(M)
    assert abs(tr - 2.0) < 1e-08
    Mn = M / tr
    np.testing.assert_allclose(Mn @ Mn, Mn, rtol=1e-08, atol=1e-09)
