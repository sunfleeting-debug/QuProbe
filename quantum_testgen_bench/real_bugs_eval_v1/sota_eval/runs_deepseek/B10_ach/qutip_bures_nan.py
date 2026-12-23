# === Segment 0 ===
import numpy as np
import pytest
from qutip.core import Qobj, qeye, sigmax, sigmay, sigmaz, basis, ket2dm
from qutip.core import metrics
from qutip.core.superop_reps import kraus_to_choi

def _ket(alpha, beta):
    return (alpha * basis(2, 0) + beta * basis(2, 1)).unit()

def _rand_dm(dim, seed=0):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho, dims=[[dim], [dim]])

def _rand_unitary(dim, seed=0):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    Q, R = np.linalg.qr(A)
    d = np.diag(R)
    ph = d / np.abs(d)
    Q = Q * ph
    return Qobj(Q, dims=[[dim], [dim]])

def _rand_super_bcsz(dim, seed=0):
    rng = np.random.default_rng(seed)
    n_kraus = dim * dim
    kraus = []
    for _ in range(n_kraus):
        A = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
        kraus.append(A)
    S = sum((K.conj().T @ K for K in kraus))
    w, v = np.linalg.eigh(S)
    S_inv_sqrt = v @ np.diag(1.0 / np.sqrt(w)) @ v.conj().T
    kraus = [K @ S_inv_sqrt for K in kraus]
    kraus_q = [Qobj(K, dims=[[dim], [dim]]) for K in kraus]
    return kraus_to_choi(kraus_q)

def test_fidelity_same_state_is_one_s0_1_s0_1():
    psi = _ket(1, 0)
    assert metrics.fidelity(psi, psi) == pytest.approx(1.0, abs=1e-10)

def test_fidelity_orthogonal_kets_is_zero_s0_2_s0_2():
    a = basis(2, 0)
    b = basis(2, 1)
    assert metrics.fidelity(a, b) == pytest.approx(0.0, abs=1e-10)

def test_fidelity_ket_ket_matches_overlap_s0_3_s0_3():
    a = _ket(1, 1)
    b = _ket(1, -1)
    expected = abs(a.overlap(b))
    assert metrics.fidelity(a, b) == pytest.approx(expected, abs=1e-10)

def test_fidelity_ket_dm_symmetry_s0_4_s0_4():
    psi = _ket(1, 1)
    rho = ket2dm(psi)
    assert metrics.fidelity(psi, rho) == pytest.approx(metrics.fidelity(rho, psi), abs=1e-10)

def test_fidelity_dm_dm_identical_s0_5_s0_5():
    rho = _rand_dm(3, seed=1)
    assert metrics.fidelity(rho, rho) == pytest.approx(1.0, abs=1e-08)

def test_fidelity_dm_dm_range_s0_6_s0_6():
    rho = _rand_dm(3, seed=2)
    sigma = _rand_dm(3, seed=3)
    f = metrics.fidelity(rho, sigma)
    assert 0.0 - 1e-10 <= f <= 1.0 + 1e-10

def test_fidelity_dimension_mismatch_raises_s0_7_s0_7():
    rho = _rand_dm(2, seed=4)
    sigma = _rand_dm(3, seed=5)
    with pytest.raises(TypeError):
        metrics.fidelity(rho, sigma)

def test_tracedist_identical_is_zero_s0_8_s0_8():
    rho = _rand_dm(3, seed=6)
    assert metrics.tracedist(rho, rho) == pytest.approx(0.0, abs=1e-08)

def test_tracedist_orthogonal_pure_states_is_one_s0_9_s0_9():
    a = basis(2, 0)
    b = basis(2, 1)
    assert metrics.tracedist(a, b) == pytest.approx(1.0, abs=1e-10)

def test_tracedist_symmetric_s0_10_s0_10():
    rho = _rand_dm(2, seed=7)
    sigma = _rand_dm(2, seed=8)
    assert metrics.tracedist(rho, sigma) == pytest.approx(metrics.tracedist(sigma, rho), abs=1e-08)

def test_tracedist_dimension_mismatch_raises_s0_11_s0_11():
    with pytest.raises(TypeError):
        metrics.tracedist(_rand_dm(2, seed=9), _rand_dm(3, seed=10))

def test_hilbert_dist_identical_is_zero_s0_12_s0_12():
    rho = _rand_dm(3, seed=11)
    assert metrics.hilbert_dist(rho, rho) == pytest.approx(0.0, abs=1e-08)

def test_hilbert_dist_orthogonal_pure_states_s0_13_s0_13():
    a = basis(2, 0)
    b = basis(2, 1)
    assert metrics.hilbert_dist(a, b) == pytest.approx(2.0, abs=1e-10)

def test_hilbert_dist_dimension_mismatch_raises_s0_14_s0_14():
    with pytest.raises(TypeError):
        metrics.hilbert_dist(_rand_dm(2, seed=12), _rand_dm(3, seed=13))

def test_bures_dist_identical_is_zero_s0_15_s0_15():
    rho = _rand_dm(3, seed=14)
    assert metrics.bures_dist(rho, rho) == pytest.approx(0.0, abs=1e-08)

def test_bures_dist_orthogonal_pure_states_s0_16_s0_16():
    a = basis(2, 0)
    b = basis(2, 1)
    assert metrics.bures_dist(a, b) == pytest.approx(np.sqrt(2.0), abs=1e-10)

def test_bures_dist_relation_to_fidelity_s0_17_s0_17():
    rho = _rand_dm(2, seed=15)
    sigma = _rand_dm(2, seed=16)
    f = metrics.fidelity(rho, sigma)
    expected = np.sqrt(2 * max(0, 1 - f))
    assert metrics.bures_dist(rho, sigma) == pytest.approx(expected, abs=1e-08)

def test_bures_dist_dimension_mismatch_raises_s0_18_s0_18():
    with pytest.raises(TypeError):
        metrics.bures_dist(_rand_dm(2, seed=17), _rand_dm(3, seed=18))

def test_bures_angle_orthogonal_pure_states_s0_19_s0_19():
    a = basis(2, 0)
    b = basis(2, 1)
    assert metrics.bures_angle(a, b) == pytest.approx(np.pi / 2, abs=1e-10)

def test_bures_angle_dimension_mismatch_raises_s0_20_s0_20():
    with pytest.raises(TypeError):
        metrics.bures_angle(_rand_dm(2, seed=20), _rand_dm(3, seed=21))

def test_hellinger_dist_identical_is_zero_s0_21_s0_21():
    rho = _rand_dm(3, seed=22)
    assert metrics.hellinger_dist(rho, rho) == pytest.approx(0.0, abs=1e-08)

def test_hellinger_dist_orthogonal_pure_states_s0_22_s0_22():
    a = basis(2, 0)
    b = basis(2, 1)
    assert metrics.hellinger_dist(a, b) == pytest.approx(np.sqrt(2.0), abs=1e-10)

def test_hellinger_dist_dimension_mismatch_raises_s0_23_s0_23():
    with pytest.raises(TypeError):
        metrics.hellinger_dist(_rand_dm(2, seed=23), _rand_dm(3, seed=24))

def test_process_fidelity_identity_unitary_is_one_s0_24_s0_24():
    U = qeye(2)
    assert metrics.process_fidelity(U) == pytest.approx(1.0, abs=1e-10)

def test_process_fidelity_identity_kraus_list_is_one_s0_25_s0_25():
    kraus = [qeye(2)]
    assert metrics.process_fidelity(kraus) == pytest.approx(1.0, abs=1e-10)

def test_process_fidelity_unitary_to_itself_is_one_s0_26_s0_26():
    U = _rand_unitary(2, seed=25)
    assert metrics.process_fidelity(U, U) == pytest.approx(1.0, abs=1e-08)

def test_process_fidelity_orthogonal_unitaries_s0_27_s0_27():
    U = sigmaz()
    V = sigmax()
    assert metrics.process_fidelity(U, V) == pytest.approx(0.0, abs=1e-10)

def test_process_fidelity_kraus_to_unitary_target_s0_28_s0_28():
    U = _rand_unitary(2, seed=27)
    assert metrics.process_fidelity([U], U) == pytest.approx(1.0, abs=1e-08)

def test_process_fidelity_dimension_mismatch_raises_s0_29_s0_29():
    U = qeye(2)
    V = qeye(3)
    with pytest.raises(TypeError):
        metrics.process_fidelity(U, V)

def test_average_gate_fidelity_identity_is_one_s0_30_s0_30():
    U = qeye(2)
    assert metrics.average_gate_fidelity(U) == pytest.approx(1.0, abs=1e-10)

def test_average_gate_fidelity_relation_to_process_fidelity_s0_31_s0_31():
    U = _rand_unitary(2, seed=28)
    V = _rand_unitary(2, seed=29)
    d = 2
    pf = metrics.process_fidelity(U, V)
    expected = (d * pf + 1) / (d + 1)
    assert metrics.average_gate_fidelity(U, V) == pytest.approx(expected, abs=1e-08)

def test_unitarity_identity_is_one_s0_32_s0_32():
    U = qeye(2)
    assert metrics.unitarity(U) == pytest.approx(1.0, abs=1e-10)

def test_unitarity_unitary_is_one_s0_33_s0_33():
    U = _rand_unitary(2, seed=30)
    assert metrics.unitarity(U) == pytest.approx(1.0, abs=1e-08)

def test_unitarity_depolarizing_channel_less_than_one_s0_34_s0_34():
    p = 0.5
    kraus = [np.sqrt(1 - 3 * p / 4) * qeye(2), np.sqrt(p / 4) * sigmax(), np.sqrt(p / 4) * sigmay(), np.sqrt(p / 4) * sigmaz()]
    choi = kraus_to_choi(kraus)
    u = metrics.unitarity(choi)
    assert 0.0 <= u <= 1.0 + 1e-08

def test_dnorm_identity_is_one_s0_35_s0_35():
    U = qeye(2)
    assert metrics.dnorm(U) == pytest.approx(1.0, abs=1e-06)

def test_dnorm_difference_of_identical_unitaries_is_zero_s0_36_s0_36():
    U = _rand_unitary(2, seed=31)
    assert metrics.dnorm(U, U) == pytest.approx(0.0, abs=1e-06)

def test_dnorm_difference_of_orthogonal_unitaries_s0_37_s0_37():
    U = sigmaz()
    V = sigmax()
    assert metrics.dnorm(U, V) == pytest.approx(2.0, abs=1e-06)

def test_dnorm_dimension_mismatch_raises_s0_38_s0_38():
    with pytest.raises(TypeError):
        metrics.dnorm(qeye(2), qeye(3))

def test_dnorm_cptp_channel_is_one_s0_39_s0_39():
    S = _rand_super_bcsz(2, seed=32)
    assert metrics.dnorm(S) == pytest.approx(1.0, abs=1e-06)

def test_find_poly_distance_origin_in_hull_s0_40_s0_40():
    eigs = np.array([1.0, -1.0])
    assert metrics._find_poly_distance(eigs) == pytest.approx(0.0, abs=1e-10)

def test_find_poly_distance_single_phase_s0_41_s0_41():
    eigs = np.array([1.0, 1.0])
    assert metrics._find_poly_distance(eigs) == pytest.approx(1.0, abs=1e-10)
import numpy as np
import pytest
from qutip.core import metrics
from qutip.core.states import basis, ket2dm
from qutip.core.operators import qeye, sigmax, sigmay, sigmaz
from qutip.core.superop_reps import to_choi, to_super, to_superpauli, kraus_to_choi
from qutip.core.qobj import Qobj
from qutip.core.dimensions import Dimensions

def test_fidelity_ket_ket_orthogonal_s1_1_s0_42():
    a = basis(2, 0)
    b = basis(2, 1)
    assert metrics.fidelity(a, b) == pytest.approx(0.0, abs=1e-12)

def test_fidelity_ket_ket_identical_s1_2_s0_43():
    a = basis(2, 0)
    assert metrics.fidelity(a, a) == pytest.approx(1.0, abs=1e-12)

def test_fidelity_bra_ket_symmetry_s1_3_s0_44():
    a = basis(2, 0)
    b = basis(2, 1)
    assert metrics.fidelity(a.dag(), b) == pytest.approx(metrics.fidelity(b, a.dag()), abs=1e-12)

def test_fidelity_ket_dm_swapped_s1_4_s0_45():
    ket = basis(2, 0)
    dm = ket2dm(basis(2, 1))
    assert metrics.fidelity(ket, dm) == pytest.approx(metrics.fidelity(dm, ket), abs=1e-12)

def test_fidelity_dm_dm_identical_s1_5_s0_46():
    dm = ket2dm(basis(2, 0))
    assert metrics.fidelity(dm, dm) == pytest.approx(1.0, abs=1e-12)

def test_fidelity_dm_dm_orthogonal_s1_6_s0_47():
    a = ket2dm(basis(2, 0))
    b = ket2dm(basis(2, 1))
    assert metrics.fidelity(a, b) == pytest.approx(0.0, abs=1e-12)

def test_fidelity_dimension_mismatch_raises_s1_7_s0_48():
    a = ket2dm(basis(2, 0))
    b = ket2dm(basis(3, 0))
    with pytest.raises(TypeError):
        metrics.fidelity(a, b)

def test_fidelity_ket_dimension_mismatch_raises_s1_8_s0_49():
    a = basis(2, 0)
    b = ket2dm(basis(3, 0))
    with pytest.raises(TypeError):
        metrics.fidelity(a, b)

def test_tracedist_identical_is_zero_s1_9_s0_50():
    dm = ket2dm(basis(2, 0))
    assert metrics.tracedist(dm, dm) == pytest.approx(0.0, abs=1e-12)

def test_tracedist_orthogonal_is_one_s1_10_s0_51():
    a = ket2dm(basis(2, 0))
    b = ket2dm(basis(2, 1))
    assert metrics.tracedist(a, b) == pytest.approx(1.0, abs=1e-12)

def test_tracedist_ket_inputs_s1_11_s0_52():
    a = basis(2, 0)
    b = basis(2, 1)
    assert metrics.tracedist(a, b) == pytest.approx(1.0, abs=1e-12)

def test_tracedist_sparse_flag_s1_12_s0_53():
    a = ket2dm(basis(2, 0))
    b = ket2dm(basis(2, 1))
    dense = metrics.tracedist(a, b, sparse=False)
    sparse = metrics.tracedist(a, b, sparse=True)
    assert dense == pytest.approx(sparse, abs=1e-10)

def test_tracedist_tol_flag_s1_13_s0_54():
    a = ket2dm(basis(2, 0))
    b = ket2dm(basis(2, 1))
    assert metrics.tracedist(a, b, tol=1e-08) == pytest.approx(1.0, abs=1e-08)

def test_tracedist_dimension_mismatch_raises_s1_14_s0_55():
    a = ket2dm(basis(2, 0))
    b = ket2dm(basis(3, 0))
    with pytest.raises(TypeError):
        metrics.tracedist(a, b)

def test_hilbert_dist_identical_is_zero_s1_15_s0_56():
    dm = ket2dm(basis(2, 0))
    assert metrics.hilbert_dist(dm, dm) == pytest.approx(0.0, abs=1e-12)

def test_hilbert_dist_orthogonal_is_two_s1_16_s0_57():
    a = ket2dm(basis(2, 0))
    b = ket2dm(basis(2, 1))
    assert metrics.hilbert_dist(a, b) == pytest.approx(2.0, abs=1e-12)

def test_hilbert_dist_ket_inputs_s1_17_s0_58():
    a = basis(2, 0)
    b = basis(2, 1)
    assert metrics.hilbert_dist(a, b) == pytest.approx(2.0, abs=1e-12)

def test_hilbert_dist_dimension_mismatch_raises_s1_18_s0_59():
    a = ket2dm(basis(2, 0))
    b = ket2dm(basis(3, 0))
    with pytest.raises(TypeError):
        metrics.hilbert_dist(a, b)

def test_bures_dist_identical_is_zero_s1_19_s0_60():
    dm = ket2dm(basis(2, 0))
    assert metrics.bures_dist(dm, dm) == pytest.approx(0.0, abs=1e-12)

def test_bures_dist_orthogonal_is_sqrt2_s1_20_s0_61():
    a = ket2dm(basis(2, 0))
    b = ket2dm(basis(2, 1))
    assert metrics.bures_dist(a, b) == pytest.approx(np.sqrt(2), abs=1e-12)

def test_bures_dist_ket_inputs_s1_21_s0_62():
    a = basis(2, 0)
    b = basis(2, 1)
    assert metrics.bures_dist(a, b) == pytest.approx(np.sqrt(2), abs=1e-12)

def test_bures_dist_dimension_mismatch_raises_s1_22_s0_63():
    a = ket2dm(basis(2, 0))
    b = ket2dm(basis(3, 0))
    with pytest.raises(TypeError):
        metrics.bures_dist(a, b)

def test_bures_angle_identical_is_zero_s1_23_s0_64():
    dm = ket2dm(basis(2, 0))
    assert metrics.bures_angle(dm, dm) == pytest.approx(0.0, abs=1e-12)

def test_bures_angle_orthogonal_is_pi_over_two_s1_24_s0_65():
    a = ket2dm(basis(2, 0))
    b = ket2dm(basis(2, 1))
    assert metrics.bures_angle(a, b) == pytest.approx(np.pi / 2, abs=1e-12)

def test_bures_angle_ket_inputs_s1_25_s0_66():
    a = basis(2, 0)
    b = basis(2, 1)
    assert metrics.bures_angle(a, b) == pytest.approx(np.pi / 2, abs=1e-12)

def test_bures_angle_dimension_mismatch_raises_s1_26_s0_67():
    a = ket2dm(basis(2, 0))
    b = ket2dm(basis(3, 0))
    with pytest.raises(TypeError):
        metrics.bures_angle(a, b)

def test_hellinger_dist_identical_is_zero_s1_27_s0_68():
    dm = ket2dm(basis(2, 0))
    assert metrics.hellinger_dist(dm, dm) == pytest.approx(0.0, abs=1e-12)

def test_hellinger_dist_orthogonal_is_sqrt2_s1_28_s0_69():
    a = ket2dm(basis(2, 0))
    b = ket2dm(basis(2, 1))
    assert metrics.hellinger_dist(a, b) == pytest.approx(np.sqrt(2), abs=1e-12)

def test_hellinger_dist_ket_inputs_s1_29_s0_70():
    a = basis(2, 0)
    b = basis(2, 1)
    assert metrics.hellinger_dist(a, b) == pytest.approx(np.sqrt(2), abs=1e-12)

def test_hellinger_dist_sparse_flag_s1_30_s0_71():
    a = ket2dm(basis(2, 0))
    b = ket2dm(basis(2, 1))
    dense = metrics.hellinger_dist(a, b, sparse=False)
    sparse = metrics.hellinger_dist(a, b, sparse=True)
    assert dense == pytest.approx(sparse, abs=1e-10)

def test_hellinger_dist_tol_flag_s1_31_s0_72():
    a = ket2dm(basis(2, 0))
    b = ket2dm(basis(2, 1))
    assert metrics.hellinger_dist(a, b, tol=1e-08) == pytest.approx(np.sqrt(2), abs=1e-08)

def test_hellinger_dist_dimension_mismatch_raises_s1_32_s0_73():
    a = ket2dm(basis(2, 0))
    b = ket2dm(basis(3, 0))
    with pytest.raises(TypeError):
        metrics.hellinger_dist(a, b)

def test_process_fidelity_identity_unitary_s1_33_s0_74():
    u = qeye(2)
    assert metrics.process_fidelity(u) == pytest.approx(1.0, abs=1e-12)

def test_process_fidelity_identity_super_s1_34_s0_75():
    s = to_super(qeye(2))
    assert metrics.process_fidelity(s) == pytest.approx(1.0, abs=1e-12)

def test_process_fidelity_identity_choi_s1_35_s0_76():
    c = to_choi(qeye(2))
    assert metrics.process_fidelity(c) == pytest.approx(1.0, abs=1e-12)

def test_process_fidelity_identity_kraus_list_s1_36_s0_77():
    klist = [qeye(2)]
    assert metrics.process_fidelity(klist) == pytest.approx(1.0, abs=1e-12)

def test_process_fidelity_non_dim_preserving_raises_s1_37_s0_78():
    k = Qobj(np.zeros((3, 2)), dims=[[3], [2]])
    with pytest.raises(TypeError):
        metrics.process_fidelity(k)

def test_process_fidelity_invalid_channel_raises_s1_38_s0_79():
    ket = basis(2, 0)
    with pytest.raises(TypeError):
        metrics.process_fidelity(ket)

def test_process_fidelity_target_dimension_mismatch_raises_s1_39_s0_80():
    u = qeye(2)
    v = qeye(3)
    with pytest.raises(TypeError):
        metrics.process_fidelity(u, v)

def test_process_fidelity_target_unitary_s1_40_s0_81():
    u = sigmax()
    assert metrics.process_fidelity(u, u) == pytest.approx(1.0, abs=1e-12)

def test_process_fidelity_target_unitary_orthogonal_s1_41_s0_82():
    u = sigmax()
    v = sigmay()
    assert metrics.process_fidelity(u, v) == pytest.approx(0.0, abs=1e-12)

def test_process_fidelity_oper_target_super_reversed_s1_42_s0_83():
    u = sigmax()
    s = to_super(sigmax())
    assert metrics.process_fidelity(u, s) == pytest.approx(1.0, abs=1e-12)

def test_process_fidelity_non_dim_preserving_with_target_raises_s1_43_s0_84():
    k = Qobj(np.zeros((3, 2)), dims=[[3], [2]])
    with pytest.raises(NotImplementedError):
        metrics.process_fidelity(k, qeye(2))

def test_average_gate_fidelity_identity_s1_44_s0_85():
    u = qeye(2)
    assert metrics.average_gate_fidelity(u) == pytest.approx(1.0, abs=1e-12)

def test_average_gate_fidelity_identity_super_s1_45_s0_86():
    s = to_super(qeye(2))
    assert metrics.average_gate_fidelity(s) == pytest.approx(1.0, abs=1e-12)

def test_average_gate_fidelity_target_unitary_s1_46_s0_87():
    u = sigmax()
    assert metrics.average_gate_fidelity(u, u) == pytest.approx(1.0, abs=1e-12)

def test_average_gate_fidelity_invalid_target_raises_s1_47_s0_88():
    u = qeye(2)
    s = to_super(qeye(2))
    with pytest.raises(TypeError):
        metrics.average_gate_fidelity(u, s)

def test_unitarity_identity_unitary_s1_48_s0_89():
    u = qeye(2)
    assert metrics.unitarity(u) == pytest.approx(1.0, abs=1e-12)

def test_unitarity_identity_super_s1_49_s0_90():
    s = to_super(qeye(2))
    assert metrics.unitarity(s) == pytest.approx(1.0, abs=1e-12)

def test_dnorm_identity_unitary_s1_50_s0_91():
    u = qeye(2)
    assert metrics.dnorm(u) == pytest.approx(1.0, abs=1e-06)

def test_dnorm_difference_of_unitaries_s1_51_s0_92():
    u = sigmax()
    v = sigmay()
    assert metrics.dnorm(u, v) == pytest.approx(2.0, abs=1e-06)

def test_dnorm_same_unitary_difference_zero_s1_52_s0_93():
    u = sigmax()
    assert metrics.dnorm(u, u) == pytest.approx(0.0, abs=1e-06)

def test_dnorm_dimension_mismatch_raises_s1_53_s0_94():
    u = qeye(2)
    v = qeye(3)
    with pytest.raises(TypeError):
        metrics.dnorm(u, v)

def test_dnorm_cptp_channel_returns_one_s1_54_s0_95():
    s = to_super(qeye(2))
    assert metrics.dnorm(s) == pytest.approx(1.0, abs=1e-06)

def test_dnorm_sparse_false_flag_s1_55_s0_96():
    u = qeye(2)
    assert metrics.dnorm(u, sparse=False) == pytest.approx(1.0, abs=1e-06)

def test_find_poly_distance_all_positive_phase_s1_56_s0_97():
    eigs = np.array([np.exp(1j * 0.1), np.exp(1j * 0.5)])
    d = metrics._find_poly_distance(eigs)
    expected = np.cos((0.5 - 0.1) / 2)
    assert d == pytest.approx(expected, abs=1e-12)

def test_find_poly_distance_all_negative_phase_s1_57_s0_98():
    eigs = np.array([np.exp(-1j * 0.1), np.exp(-1j * 0.5)])
    d = metrics._find_poly_distance(eigs)
    expected = np.cos((0.5 - 0.1) / 2)
    assert d == pytest.approx(expected, abs=1e-12)

def test_find_poly_distance_hull_contains_origin_s1_58_s0_99():
    eigs = np.array([np.exp(1j * 0.1), np.exp(-1j * 0.1), np.exp(1j * 2.0), np.exp(-1j * 2.0)])
    d = metrics._find_poly_distance(eigs)
    assert d == pytest.approx(0.0, abs=1e-12)

def test_find_poly_distance_hull_right_of_y_axis_s1_59_s0_100():
    eigs = np.array([np.exp(1j * 0.2), np.exp(-1j * 0.2)])
    d = metrics._find_poly_distance(eigs)
    expected = np.cos(0.4 / 2)
    assert d == pytest.approx(expected, abs=1e-12)

def test_find_poly_distance_hull_left_of_y_axis_s1_60_s0_101():
    eigs = np.array([np.exp(1j * 2.5), np.exp(-1j * 2.5)])
    d = metrics._find_poly_distance(eigs)
    expected = np.cos((2 * np.pi - 5.0) / 2)
    assert d == pytest.approx(expected, abs=1e-12)

def test_hilbert_space_dims_oper_s1_61_s0_102():
    u = qeye(2)
    dims = metrics._hilbert_space_dims(u)
    assert dims == u._dims

def test_hilbert_space_dims_kraus_list_s1_62_s0_103():
    klist = [qeye(2)]
    dims = metrics._hilbert_space_dims(klist)
    assert dims == qeye(2)._dims

def test_hilbert_space_dims_invalid_raises_s1_63_s0_104():
    ket = basis(2, 0)
    with pytest.raises(TypeError):
        metrics._hilbert_space_dims(ket)

def test_process_fidelity_to_id_oper_s1_64_s0_105():
    u = qeye(2)
    assert metrics._process_fidelity_to_id(u) == pytest.approx(1.0, abs=1e-12)

def test_process_fidelity_to_id_kraus_list_s1_65_s0_106():
    klist = [qeye(2)]
    assert metrics._process_fidelity_to_id(klist) == pytest.approx(1.0, abs=1e-12)

def test_process_fidelity_to_id_super_s1_66_s0_107():
    s = to_super(qeye(2))
    assert metrics._process_fidelity_to_id(s) == pytest.approx(1.0, abs=1e-12)

def test_process_fidelity_to_id_non_dim_preserving_raises_s1_67_s0_108():
    k = Qobj(np.zeros((3, 2)), dims=[[3], [2]])
    with pytest.raises(TypeError):
        metrics._process_fidelity_to_id(k)

def test_kraus_or_qobj_to_choi_kraus_list_s1_68_s0_109():
    klist = [qeye(2)]
    choi = metrics._kraus_or_qobj_to_choi(klist)
    assert choi.type == 'super'
    assert choi.superrep == 'choi'

def test_kraus_or_qobj_to_choi_oper_s1_69_s0_110():
    u = qeye(2)
    choi = metrics._kraus_or_qobj_to_choi(u)
    assert choi.type == 'super'
    assert choi.superrep == 'choi'

def test_fidelity_tracedist_consistency_pure_states_s1_70_s0_111():
    a = basis(2, 0)
    b = (basis(2, 0) + basis(2, 1)).unit()
    f = metrics.fidelity(a, b)
    td = metrics.tracedist(a, b)
    assert td == pytest.approx(np.sqrt(1 - f ** 2), abs=1e-10)

def test_bures_dist_fidelity_relation_s1_71_s0_112():
    a = ket2dm(basis(2, 0))
    b = ket2dm((basis(2, 0) + basis(2, 1)).unit())
    f = metrics.fidelity(a, b)
    bd = metrics.bures_dist(a, b)
    assert bd == pytest.approx(np.sqrt(2 * (1 - f)), abs=1e-10)

def test_bures_angle_fidelity_relation_s1_72_s0_113():
    a = ket2dm(basis(2, 0))
    b = ket2dm((basis(2, 0) + basis(2, 1)).unit())
    f = metrics.fidelity(a, b)
    ba = metrics.bures_angle(a, b)
    assert ba == pytest.approx(np.arccos(f), abs=1e-10)

def test_average_gate_fidelity_relation_to_process_fidelity_s1_73_s0_114():
    u = sigmax()
    pf = metrics.process_fidelity(u)
    agf = metrics.average_gate_fidelity(u)
    d = 2
    assert agf == pytest.approx((d * pf + 1) / (d + 1), abs=1e-12)

# === Segment 1 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, qeye, sigmax, to_super, to_choi, basis, ket2dm
from qutip.core import metrics

def test_process_fidelity_superoperator_vs_superoperator_squared_s1_1():
    k0 = Qobj(np.array([[1.0, 0.0], [0.0, np.sqrt(0.5)]]))
    k1 = Qobj(np.array([[0.0, np.sqrt(0.5)], [0.0, 0.0]]))
    kraus = [k0, k1]
    target = to_choi(qeye(2))
    fid = metrics.process_fidelity(kraus, target)
    oper_choi = metrics._kraus_or_qobj_to_choi(kraus)
    target_choi = metrics._kraus_or_qobj_to_choi(target)
    d = 2
    expected = (metrics.fidelity(oper_choi, target_choi) / d) ** 2
    base = metrics.fidelity(oper_choi, target_choi) / d
    assert 0.0 < base < 1.0
    assert fid == pytest.approx(expected, abs=1e-12)
    assert fid != pytest.approx(base, abs=1e-06)
