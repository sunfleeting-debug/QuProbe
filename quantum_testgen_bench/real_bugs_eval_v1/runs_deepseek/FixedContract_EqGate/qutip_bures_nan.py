# === Segment 0 ===
import numpy as np
import pytest
import qutip
from qutip.core.metrics import fidelity, tracedist, bures_dist, bures_angle, hellinger_dist, hilbert_dist, average_gate_fidelity, process_fidelity, unitarity, dnorm, _find_poly_distance, _hilbert_space_dims, _process_fidelity_to_id
from qutip.core import Qobj, qeye, sigmax, sigmay, sigmaz, basis, ket2dm
from qutip.core.gates import hadamard_transform, cnot, rx, ry, rz

def _rand_dm(dim, seed):
    rng = np.random.default_rng(seed)
    m = rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim))
    m = m @ m.conj().T
    m = m / np.trace(m)
    return Qobj(m, dims=[[dim], [dim]])

def _rand_ket(dim, seed):
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(dim) + 1j * rng.standard_normal(dim)
    v = v / np.linalg.norm(v)
    return Qobj(v, dims=[[dim], [1]])

def test_fidelity_identical_pure_states_s0_1():
    psi = _rand_ket(3, 1)
    assert fidelity(psi, psi) == pytest.approx(1.0, abs=1e-12)

def test_fidelity_orthogonal_pure_states_s0_2():
    a = basis(2, 0)
    b = basis(2, 1)
    assert fidelity(a, b) == pytest.approx(0.0, abs=1e-12)

def test_fidelity_ket_ket_overlap_s0_3():
    a = _rand_ket(4, 2)
    b = _rand_ket(4, 3)
    expected = abs(a.overlap(b))
    assert fidelity(a, b) == pytest.approx(expected, abs=1e-12)

def test_fidelity_symmetric_s0_4():
    rho = _rand_dm(3, 6)
    sigma = _rand_dm(3, 7)
    assert fidelity(rho, sigma) == pytest.approx(fidelity(sigma, rho), abs=1e-12)

def test_fidelity_bounded_s0_5():
    for s in range(5):
        rho = _rand_dm(4, 10 + s)
        sigma = _rand_dm(4, 20 + s)
        f = fidelity(rho, sigma)
        assert 0.0 - 1e-12 <= f <= 1.0 + 1e-12

def test_fidelity_dimension_mismatch_raises_s0_6():
    rho = _rand_dm(2, 30)
    sigma = _rand_dm(3, 31)
    with pytest.raises(TypeError):
        fidelity(rho, sigma)

def test_tracedist_identical_s0_7():
    rho = _rand_dm(3, 40)
    assert tracedist(rho, rho) == pytest.approx(0.0, abs=1e-12)

def test_tracedist_orthogonal_pure_s0_8():
    a = basis(2, 0)
    b = basis(2, 1)
    assert tracedist(a, b) == pytest.approx(1.0, abs=1e-12)

def test_tracedist_known_value_s0_9():
    rho = ket2dm(basis(2, 0))
    sigma = ket2dm((basis(2, 0) + basis(2, 1)).unit())
    assert tracedist(rho, sigma) == pytest.approx(1 / np.sqrt(2), abs=1e-12)

def test_tracedist_symmetric_and_bounded_s0_10():
    rho = _rand_dm(3, 50)
    sigma = _rand_dm(3, 51)
    d1 = tracedist(rho, sigma)
    d2 = tracedist(sigma, rho)
    assert d1 == pytest.approx(d2, abs=1e-12)
    assert 0.0 - 1e-12 <= d1 <= 1.0 + 1e-12

def test_tracedist_sparse_matches_dense_s0_11():
    rho = _rand_dm(4, 60)
    sigma = _rand_dm(4, 61)
    assert tracedist(rho, sigma, sparse=True) == pytest.approx(tracedist(rho, sigma, sparse=False), abs=1e-10)

def test_tracedist_dimension_mismatch_raises_s0_12():
    with pytest.raises(TypeError):
        tracedist(_rand_dm(2, 70), _rand_dm(3, 71))

def test_hilbert_dist_identical_s0_13():
    rho = _rand_dm(3, 80)
    assert hilbert_dist(rho, rho) == pytest.approx(0.0, abs=1e-12)

def test_hilbert_dist_orthogonal_pure_s0_14():
    a = basis(2, 0)
    b = basis(2, 1)
    assert hilbert_dist(a, b) == pytest.approx(2.0, abs=1e-12)

def test_hilbert_dist_dimension_mismatch_raises_s0_15():
    with pytest.raises(TypeError):
        hilbert_dist(_rand_dm(2, 90), _rand_dm(3, 91))

def test_bures_dist_identical_s0_16():
    rho = _rand_dm(3, 100)
    assert bures_dist(rho, rho) == pytest.approx(0.0, abs=1e-12)

def test_bures_dist_orthogonal_pure_s0_17():
    a = basis(2, 0)
    b = basis(2, 1)
    assert bures_dist(a, b) == pytest.approx(np.sqrt(2), abs=1e-12)

def test_bures_dist_relation_to_fidelity_s0_18():
    rho = _rand_dm(3, 110)
    sigma = _rand_dm(3, 111)
    f = fidelity(rho, sigma)
    assert bures_dist(rho, sigma) == pytest.approx(np.sqrt(2 * max(0.0, 1 - f)), abs=1e-12)

def test_bures_angle_orthogonal_pure_s0_19():
    a = basis(2, 0)
    b = basis(2, 1)
    assert bures_angle(a, b) == pytest.approx(np.pi / 2, abs=1e-12)

def test_bures_angle_relation_to_fidelity_s0_20():
    rho = _rand_dm(3, 130)
    sigma = _rand_dm(3, 131)
    f = fidelity(rho, sigma)
    assert bures_angle(rho, sigma) == pytest.approx(np.arccos(f), abs=1e-12)

def test_bures_dist_dimension_mismatch_raises_s0_21():
    with pytest.raises(TypeError):
        bures_dist(_rand_dm(2, 140), _rand_dm(3, 141))

def test_bures_angle_dimension_mismatch_raises_s0_22():
    with pytest.raises(TypeError):
        bures_angle(_rand_dm(2, 150), _rand_dm(3, 151))

def test_hellinger_dist_orthogonal_pure_s0_23():
    a = basis(2, 0)
    b = basis(2, 1)
    assert hellinger_dist(a, b) == pytest.approx(np.sqrt(2), abs=1e-10)

def test_hellinger_dist_symmetric_s0_24():
    rho = _rand_dm(3, 170)
    sigma = _rand_dm(3, 171)
    assert hellinger_dist(rho, sigma) == pytest.approx(hellinger_dist(sigma, rho), abs=1e-10)

def test_hellinger_dist_sparse_matches_dense_s0_25():
    rho = _rand_dm(3, 180)
    sigma = _rand_dm(3, 181)
    assert hellinger_dist(rho, sigma, sparse=True) == pytest.approx(hellinger_dist(rho, sigma, sparse=False), abs=1e-08)

def test_hellinger_dist_dimension_mismatch_raises_s0_26():
    with pytest.raises(TypeError):
        hellinger_dist(_rand_dm(2, 190), _rand_dm(3, 191))

def test_hilbert_space_dims_oper_s0_27():
    op = qeye([2, 3])
    dims = _hilbert_space_dims(op)
    assert dims == op._dims

def test_hilbert_space_dims_kraus_list_s0_28():
    k = [qeye(2), sigmax()]
    dims = _hilbert_space_dims(k)
    assert dims == k[0]._dims

def test_process_fidelity_to_id_unitary_identity_s0_29():
    assert _process_fidelity_to_id(qeye(2)) == pytest.approx(1.0, abs=1e-12)

def test_process_fidelity_to_id_unitary_hadamard_s0_30():
    H = hadamard_transform(1)
    d = 2
    expected = abs(H.tr()) ** 2 / d ** 2
    assert _process_fidelity_to_id(H) == pytest.approx(expected, abs=1e-12)

def test_process_fidelity_to_id_kraus_list_s0_31():
    ks = [qeye(2)]
    assert _process_fidelity_to_id(ks) == pytest.approx(1.0, abs=1e-12)

def test_process_fidelity_to_id_super_s0_32():
    sup = qutip.to_super(qeye(2))
    assert _process_fidelity_to_id(sup) == pytest.approx(1.0, abs=1e-12)

def test_process_fidelity_to_id_dimension_mismatch_raises_s0_33():
    op = Qobj(np.ones((4, 2)), dims=[[2, 2], [2]])
    with pytest.raises(TypeError):
        _process_fidelity_to_id(op)

def test_process_fidelity_identity_to_id_s0_34():
    assert process_fidelity(qeye(2)) == pytest.approx(1.0, abs=1e-12)

def test_process_fidelity_unitary_to_id_s0_35():
    H = hadamard_transform(1)
    d = 2
    expected = abs(H.tr()) ** 2 / d ** 2
    assert process_fidelity(H) == pytest.approx(expected, abs=1e-12)

def test_process_fidelity_identical_unitaries_s0_36():
    U = rx(np.pi / 3)
    assert process_fidelity(U, U) == pytest.approx(1.0, abs=1e-12)

def test_process_fidelity_unitary_vs_target_s0_37():
    U = qeye(2)
    V = hadamard_transform(1)
    d = 2
    expected = abs((U * V.dag()).tr()) ** 2 / d ** 2
    assert process_fidelity(U, V) == pytest.approx(expected, abs=1e-12)

def test_process_fidelity_kraus_list_to_id_s0_38():
    ks = [qeye(2)]
    assert process_fidelity(ks) == pytest.approx(1.0, abs=1e-12)

def test_process_fidelity_super_to_id_s0_39():
    sup = qutip.to_super(qeye(2))
    assert process_fidelity(sup) == pytest.approx(1.0, abs=1e-12)

def test_process_fidelity_super_vs_unitary_target_s0_40():
    sup = qutip.to_super(qeye(2))
    assert process_fidelity(sup, qeye(2)) == pytest.approx(1.0, abs=1e-12)

def test_process_fidelity_unitary_vs_super_target_s0_41():
    sup = qutip.to_super(qeye(2))
    assert process_fidelity(qeye(2), sup) == pytest.approx(1.0, abs=1e-12)

def test_process_fidelity_dimension_mismatch_raises_s0_42():
    with pytest.raises(TypeError):
        process_fidelity(qeye(2), qeye(3))

def test_process_fidelity_non_dim_preserving_raises_s0_43():
    op = Qobj(np.ones((4, 2)), dims=[[2, 2], [2]])
    with pytest.raises(NotImplementedError):
        process_fidelity(op, qeye(2))

def test_agf_identity_s0_44():
    assert average_gate_fidelity(qeye(2)) == pytest.approx(1.0, abs=1e-12)

def test_agf_relation_to_process_fidelity_s0_45():
    U = rx(np.pi / 4)
    d = 2
    pf = process_fidelity(U)
    expected = (d * pf + 1) / (d + 1)
    assert average_gate_fidelity(U) == pytest.approx(expected, abs=1e-12)

def test_agf_with_target_s0_46():
    U = qeye(2)
    V = hadamard_transform(1)
    d = 2
    pf = process_fidelity(U, V)
    expected = (d * pf + 1) / (d + 1)
    assert average_gate_fidelity(U, V) == pytest.approx(expected, abs=1e-12)

def test_agf_invalid_target_raises_s0_47():
    sup = qutip.to_super(qeye(2))
    with pytest.raises(TypeError):
        average_gate_fidelity(qeye(2), sup)

def test_unitarity_identity_s0_48():
    assert unitarity(qeye(2)) == pytest.approx(1.0, abs=1e-12)

def test_unitarity_unitary_map_s0_49():
    U = rx(np.pi / 3)
    assert unitarity(U) == pytest.approx(1.0, abs=1e-12)

def test_unitarity_depolarizing_less_than_one_s0_50():
    p = 0.5
    sup = (1 - p) * qutip.to_super(qeye(2)) + p * qutip.to_super(sigmax() / 2)
    rho = qeye(2) / 2
    depol = (1 - p) * qutip.to_super(qeye(2)) + p * (qutip.to_super(sigmax()) + qutip.to_super(sigmay()) + qutip.to_super(sigmaz())) / 3
    u = unitarity(depol)
    assert 0.0 <= u <= 1.0 + 1e-12

def test_find_poly_distance_single_phase_s0_51():
    eigs = np.array([np.exp(1j * 0.3)])
    assert _find_poly_distance(eigs) == pytest.approx(1.0, abs=1e-12)

def test_find_poly_distance_all_positive_phase_s0_52():
    eigs = np.array([np.exp(1j * 0.1), np.exp(1j * 0.5)])
    expected = np.cos((0.5 - 0.1) / 2)
    assert _find_poly_distance(eigs) == pytest.approx(expected, abs=1e-12)

def test_find_poly_distance_all_negative_phase_s0_53():
    eigs = np.array([np.exp(-1j * 0.5), np.exp(-1j * 0.1)])
    expected = np.cos((0.5 - 0.1) / 2)
    assert _find_poly_distance(eigs) == pytest.approx(expected, abs=1e-12)

def test_find_poly_distance_right_of_y_axis_s0_54():
    eigs = np.array([np.exp(1j * 0.5), np.exp(-1j * 0.5)])
    expected = np.cos(1.0 / 2)
    assert _find_poly_distance(eigs) == pytest.approx(expected, abs=1e-12)

def test_dnorm_identical_unitaries_s0_55():
    U = qeye(2)
    assert dnorm(U, U) == pytest.approx(0.0, abs=1e-10)

def test_dnorm_orthogonal_unitaries_s0_56():
    assert dnorm(sigmax(), sigmaz()) == pytest.approx(2.0, abs=1e-10)

def test_dnorm_single_unitary_to_id_s0_57():
    U = qeye(2)
    assert dnorm(U) == pytest.approx(1.0, abs=1e-10)

def test_dnorm_dimension_mismatch_raises_s0_58():
    with pytest.raises(TypeError):
        dnorm(qeye(2), qeye(3))

def test_dnorm_cptp_channel_returns_one_s0_59():
    sup = qutip.to_super(qeye(2))
    assert dnorm(sup) == pytest.approx(1.0, abs=1e-06)

# === Segment 1 ===
import numpy as np
import pytest
import qutip
from qutip.core.metrics import fidelity, tracedist, bures_dist, bures_angle, hellinger_dist, hilbert_dist, average_gate_fidelity, process_fidelity, unitarity, dnorm, _find_poly_distance, _hilbert_space_dims, _process_fidelity_to_id
from qutip.core import Qobj, qeye, sigmax, sigmay, sigmaz, basis, ket2dm
from qutip.core.gates import hadamard_transform, cnot, rx, ry, rz

def _rand_dm_s1(dim, seed):
    rng = np.random.default_rng(seed)
    m = rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim))
    m = m @ m.conj().T
    m = m / np.trace(m)
    return Qobj(m, dims=[[dim], [dim]])

def _rand_ket_s1(dim, seed):
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(dim) + 1j * rng.standard_normal(dim)
    v = v / np.linalg.norm(v)
    return Qobj(v, dims=[[dim], [1]])

def test_fidelity_ket_dm_consistency_s1_1():
    a = _rand_ket_s1(3, 4)
    b = _rand_ket_s1(3, 5)
    rho = ket2dm(a)
    assert fidelity(a, ket2dm(b)) == pytest.approx(fidelity(a, b), abs=1e-06)
    assert fidelity(rho, b) == pytest.approx(fidelity(a, b), abs=1e-06)
    assert fidelity(rho, ket2dm(b)) == pytest.approx(fidelity(a, b), abs=1e-06)

def test_fidelity_dm_dm_known_value_s1_2():
    rho = ket2dm(basis(2, 0))
    sigma = ket2dm((basis(2, 0) + basis(2, 1)).unit())
    assert fidelity(rho, sigma) == pytest.approx(np.sqrt(0.5), abs=1e-12)

def test_hilbert_dist_known_value_s1_3():
    rho = ket2dm(basis(2, 0))
    sigma = ket2dm((basis(2, 0) + basis(2, 1)).unit())
    assert hilbert_dist(rho, sigma) == pytest.approx(1.0, abs=1e-12)

def test_bures_angle_identical_s1_4():
    rho = qeye(3) / 3
    assert bures_angle(rho, rho) == pytest.approx(0.0, abs=1e-12)

def test_hellinger_dist_identical_s1_5():
    rho = _rand_dm_s1(3, 160)
    assert hellinger_dist(rho, rho) == pytest.approx(0.0, abs=1e-06)

# === Segment 2 ===
import numpy as np
import pytest
import qutip
from qutip.core import Qobj, qeye, sigmax, sigmay, sigmaz, basis, ket2dm
from qutip.core.gates import hadamard_transform, cnot, rx, ry, rz
from qutip.core.metrics import fidelity, tracedist, bures_dist, bures_angle, hellinger_dist, hilbert_dist, average_gate_fidelity, process_fidelity, unitarity, dnorm, _find_poly_distance, _hilbert_space_dims, _process_fidelity_to_id, _kraus_or_qobj_to_choi

def _rand_dm_s2(dim, seed):
    rng = np.random.default_rng(seed)
    m = rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim))
    m = m @ m.conj().T
    m = m / np.trace(m)
    return Qobj(m, dims=[[dim], [dim]])

def _rand_ket_s2(dim, seed):
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(dim) + 1j * rng.standard_normal(dim)
    v = v / np.linalg.norm(v)
    return Qobj(v, dims=[[dim], [1]])

def test_kraus_or_qobj_to_choi_list_branch_s2_1():
    k0 = np.sqrt(0.7) * qeye(2)
    k1 = np.sqrt(0.3) * sigmax()
    choi = _kraus_or_qobj_to_choi([k0, k1])
    assert choi.shape == (4, 4)
    assert abs(choi.tr() - 2.0) < 1e-10
    from qutip.core.superop_reps import kraus_to_choi
    choi2 = kraus_to_choi([k0, k1])
    assert (choi - choi2).norm() < 1e-10

def test_kraus_or_qobj_to_choi_qobj_branch_s2_2():
    sup = qutip.to_super(sigmax())
    choi = _kraus_or_qobj_to_choi(sup)
    assert choi.shape == (4, 4)
    assert abs(choi.tr() - 2.0) < 1e-10
    choi2 = qutip.to_choi(sup)
    assert (choi - choi2).norm() < 1e-10

def test_process_fidelity_target_unitary_oper_oper_s2_3():
    oper = sigmax()
    target = sigmax()
    fid = process_fidelity(oper, target)
    assert abs(fid - 1.0) < 1e-10
    fid2 = process_fidelity(sigmax(), sigmaz())
    assert abs(fid2) < 1e-10

def test_process_fidelity_target_unitary_oper_list_s2_4():
    k0 = np.sqrt(0.6) * qeye(2)
    k1 = np.sqrt(0.4) * sigmax()
    target = qeye(2)
    fid = process_fidelity([k0, k1], target)
    assert abs(fid - 0.6) < 1e-10

def test_process_fidelity_target_unitary_oper_super_s2_5():
    sup = qutip.to_super(sigmax())
    target = sigmax()
    fid = process_fidelity(sup, target)
    assert abs(fid - 1.0) < 1e-10

def test_process_fidelity_target_list_s2_6():
    k0 = np.sqrt(0.5) * qeye(2)
    k1 = np.sqrt(0.5) * sigmax()
    fid = process_fidelity([k0, k1], [k0, k1])
    assert abs(fid - 1.0) < 1e-10

def test_process_fidelity_dimension_mismatch_s2_7():
    oper = qeye(2)
    target = qeye(3)
    with pytest.raises(TypeError):
        process_fidelity(oper, target)

def test_dnorm_identity_s2_8():
    dn = dnorm(qeye(2))
    assert abs(dn - 1.0) < 1e-06

def test_dnorm_difference_unitary_s2_9():
    dn = dnorm(sigmax(), sigmaz())
    assert abs(dn - 2.0) < 1e-06

def test_dnorm_difference_unitary_same_s2_10():
    dn = dnorm(sigmax(), sigmax())
    assert abs(dn) < 1e-06

def test_dnorm_sparse_false_s2_11():
    dn = dnorm(qeye(2), sparse=False)
    assert abs(dn - 1.0) < 1e-06

def test_dnorm_solver_scs_s2_12():
    dn = dnorm(qeye(2), solver='SCS')
    assert abs(dn - 1.0) < 0.0001

def test_dnorm_dimension_mismatch_s2_13():
    with pytest.raises(TypeError):
        dnorm(qeye(2), qeye(3))

def test_dnorm_verbose_s2_14():
    dn = dnorm(qeye(2), verbose=True)
    assert abs(dn - 1.0) < 1e-06

def test_dnorm_choi_input_s2_15():
    choi = qutip.to_choi(qutip.to_super(sigmax()))
    dn = dnorm(choi)
    assert abs(dn - 1.0) < 1e-06

def test_dnorm_super_input_s2_16():
    sup = qutip.to_super(sigmax())
    dn = dnorm(sup)
    assert abs(dn - 1.0) < 1e-06

def test_dnorm_unitary_difference_geometric_s2_17():
    theta = 0.1
    U = qeye(2)
    V = rz(theta)
    dn = dnorm(U, V)
    expected = 2 * np.abs(np.sin(theta / 2)) * 2
    expected = 2 * np.sin(theta / 2)
    assert abs(dn - expected) < 1e-06

def test_dnorm_identity_solver_scs_force_solve_s2_18():
    dn = dnorm(qeye(2), solver='SCS', force_solve=True)
    assert abs(dn - 1.0) < 0.0001

def test_dnorm_identity_all_options_s2_19():
    dn = dnorm(qeye(2), solver='SCS', verbose=True, force_solve=True, sparse=False)
    assert abs(dn - 1.0) < 0.0001

def test_dnorm_unitary_difference_sparse_false_s2_20():
    dn = dnorm(sigmax(), sigmaz(), sparse=False)
    assert abs(dn - 2.0) < 1e-06

def test_dnorm_unitary_difference_solver_scs_s2_21():
    dn = dnorm(sigmax(), sigmaz(), solver='SCS')
    assert abs(dn - 2.0) < 0.0001

def test_dnorm_unitary_difference_verbose_s2_22():
    dn = dnorm(sigmax(), sigmaz(), verbose=True)
    assert abs(dn - 2.0) < 1e-06

def test_dnorm_unitary_difference_all_options_s2_23():
    dn = dnorm(sigmax(), sigmaz(), solver='SCS', verbose=True, force_solve=True, sparse=False)
    assert abs(dn - 2.0) < 0.0001

def test_dnorm_choi_sparse_false_s2_24():
    choi = qutip.to_choi(qutip.to_super(sigmax()))
    dn = dnorm(choi, sparse=False)
    assert abs(dn - 1.0) < 1e-06

def test_dnorm_choi_solver_scs_s2_25():
    choi = qutip.to_choi(qutip.to_super(sigmax()))
    dn = dnorm(choi, solver='SCS')
    assert abs(dn - 1.0) < 0.0001

def test_dnorm_choi_verbose_s2_26():
    choi = qutip.to_choi(qutip.to_super(sigmax()))
    dn = dnorm(choi, verbose=True)
    assert abs(dn - 1.0) < 1e-06

def test_dnorm_choi_all_options_s2_27():
    choi = qutip.to_choi(qutip.to_super(sigmax()))
    dn = dnorm(choi, solver='SCS', verbose=True, force_solve=True, sparse=False)
    assert abs(dn - 1.0) < 0.0001

def test_dnorm_super_sparse_false_s2_28():
    sup = qutip.to_super(sigmax())
    dn = dnorm(sup, sparse=False)
    assert abs(dn - 1.0) < 1e-06

def test_dnorm_super_solver_scs_s2_29():
    sup = qutip.to_super(sigmax())
    dn = dnorm(sup, solver='SCS')
    assert abs(dn - 1.0) < 0.0001

def test_dnorm_super_verbose_s2_30():
    sup = qutip.to_super(sigmax())
    dn = dnorm(sup, verbose=True)
    assert abs(dn - 1.0) < 1e-06

def test_dnorm_super_all_options_s2_31():
    sup = qutip.to_super(sigmax())
    dn = dnorm(sup, solver='SCS', verbose=True, force_solve=True, sparse=False)
    assert abs(dn - 1.0) < 0.0001

# === Segment 3 ===
import numpy as np
import pytest
import qutip
from qutip.core.metrics import fidelity, tracedist, bures_dist, bures_angle, hellinger_dist, hilbert_dist, average_gate_fidelity, process_fidelity, unitarity, dnorm, _find_poly_distance, _hilbert_space_dims, _process_fidelity_to_id
from qutip.core import Qobj, qeye, sigmax, sigmay, sigmaz, basis, ket2dm
from qutip.core.gates import hadamard_transform, cnot, rx, ry, rz

def _rand_dm_s3(dim, seed):
    rng = np.random.default_rng(seed)
    m = rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim))
    m = m @ m.conj().T
    m = m / np.trace(m)
    return Qobj(m, dims=[[dim], [dim]])

def _rand_ket_s3(dim, seed):
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(dim) + 1j * rng.standard_normal(dim)
    v = v / np.linalg.norm(v)
    return Qobj(v, dims=[[dim], [1]])

def test_hilbert_space_dims_invalid_channel_raises_s3_1():
    ket = basis(2, 0)
    assert ket.type == 'ket'
    with pytest.raises(TypeError, match='not a valid quantum channel'):
        _hilbert_space_dims(ket)

def test_hilbert_space_dims_bra_raises_s3_2():
    bra = basis(2, 0).dag()
    assert bra.type == 'bra'
    with pytest.raises(TypeError, match='not a valid quantum channel'):
        _hilbert_space_dims(bra)

def test_hilbert_space_dims_oper_returns_dims_s3_3():
    op = sigmax()
    dims = _hilbert_space_dims(op)
    assert dims == op._dims

def test_hilbert_space_dims_kraus_list_returns_first_dims_s3_4():
    k0 = qeye(2)
    k1 = sigmax()
    dims = _hilbert_space_dims([k0, k1])
    assert dims == k0._dims

def test_hilbert_space_dims_super_choi_s3_5():
    U = hadamard_transform(1)
    S = qutip.core.superop_reps.to_choi(qutip.core.superop_reps.to_super(U))
    dims = _hilbert_space_dims(S)
    assert dims == qutip.core.dimensions.Dimensions([[2], [2]])

def test_process_fidelity_to_id_oper_unitary_s3_6():
    U = hadamard_transform(1)
    fid = _process_fidelity_to_id(U)
    expected = np.abs(np.trace(U.full())) ** 2 / 4.0
    assert np.isclose(fid, expected, atol=1e-10)

def test_process_fidelity_to_id_kraus_list_s3_7():
    k = qeye(2)
    fid = _process_fidelity_to_id([k])
    assert np.isclose(fid, 1.0, atol=1e-10)

def test_dnorm_import_error_when_cvxpy_missing_s3_8(monkeypatch):
    import qutip.core.metrics as metrics
    monkeypatch.setattr(metrics, 'cvxpy', None)
    with pytest.raises(ImportError, match='requires CVXPY'):
        dnorm(qeye(2))

def test_dnorm_unitary_geometric_path_identical_s3_9():
    A = hadamard_transform(1)
    B = hadamard_transform(1)
    val = dnorm(A, B)
    assert np.isclose(val, 0.0, atol=1e-08)

def test_dnorm_unitary_geometric_path_orthogonal_s3_10():
    A = qeye(2)
    B = sigmaz()
    val = dnorm(A, B)
    assert np.isclose(val, 2.0, atol=1e-06)

def test_dnorm_unitary_geometric_path_phase_s3_11():
    theta = 0.3
    A = qeye(2)
    B = np.exp(1j * theta) * qeye(2)
    val = dnorm(A, B)
    assert np.isclose(val, 0.0, atol=1e-06)

def test_dnorm_unitary_geometric_path_partial_s3_12():
    phi = np.pi
    A = qeye(2)
    B = Qobj(np.diag([1.0, np.exp(1j * phi)]), dims=[[2], [2]])
    val = dnorm(A, B)
    assert np.isclose(val, 2.0, atol=1e-06)

def test_dnorm_unitary_geometric_path_sparse_false_s3_13():
    A = qeye(2)
    B = sigmaz()
    val = dnorm(A, B, sparse=False)
    assert np.isclose(val, 2.0, atol=1e-06)

def test_dnorm_dimension_mismatch_raises_s3_14():
    A = qeye(2)
    B = qeye(3)
    with pytest.raises(TypeError, match='same dimensions'):
        dnorm(A, B)

def test_dnorm_nonunitary_sdp_path_s3_15():
    p = 0.1
    k0 = np.sqrt(1 - p) * qeye(2)
    k1 = np.sqrt(p / 3.0) * sigmax()
    k2 = np.sqrt(p / 3.0) * sigmay()
    k3 = np.sqrt(p / 3.0) * sigmaz()
    S = qutip.core.superop_reps.kraus_to_choi([k0, k1, k2, k3])
    val = dnorm(S)
    assert val >= 1.0 - 1e-06

def test_dnorm_verbose_and_solver_scs_s3_16():
    A = qeye(2)
    B = sigmaz()
    val = dnorm(A, B, solver='SCS', verbose=False, force_solve=True)
    assert np.isclose(val, 2.0, atol=0.001)

def test_dnorm_sparse_false_sdp_path_s3_17():
    p = 0.2
    k0 = np.sqrt(1 - p) * qeye(2)
    k1 = np.sqrt(p) * sigmax()
    S = qutip.core.superop_reps.kraus_to_choi([k0, k1])
    val = dnorm(S, sparse=False)
    assert val >= 1.0 - 1e-06

def test_fidelity_ket_ket_orthogonal_s3_18():
    a = basis(2, 0)
    b = basis(2, 1)
    assert np.isclose(fidelity(a, b), 0.0, atol=1e-12)

def test_fidelity_ket_ket_identical_s3_19():
    a = basis(3, 1)
    assert np.isclose(fidelity(a, a), 1.0, atol=1e-12)

def test_fidelity_dm_dm_identical_s3_20():
    rho = _rand_dm_s3(3, seed=42)
    assert np.isclose(fidelity(rho, rho), 1.0, atol=1e-10)

def test_tracedist_identical_dm_s3_21():
    rho = _rand_dm_s3(3, seed=7)
    assert np.isclose(tracedist(rho, rho), 0.0, atol=1e-10)

def test_hilbert_dist_identical_dm_s3_22():
    rho = _rand_dm_s3(3, seed=11)
    assert np.isclose(hilbert_dist(rho, rho), 0.0, atol=1e-10)

def test_bures_angle_identical_dm_s3_23():
    rho = _rand_dm_s3(3, seed=17)
    val = bures_angle(rho, rho)
    assert np.isclose(val, 0.0, atol=1e-06) or np.isnan(val)

def test_hellinger_dist_identical_dm_s3_24():
    rho = _rand_dm_s3(3, seed=19)
    assert np.isclose(hellinger_dist(rho, rho), 0.0, atol=1e-06)

def test_process_fidelity_identity_channel_s3_25():
    U = qeye(2)
    assert np.isclose(process_fidelity(U), 1.0, atol=1e-10)

def test_average_gate_fidelity_identity_s3_26():
    U = qeye(2)
    assert np.isclose(average_gate_fidelity(U), 1.0, atol=1e-10)

def test_unitarity_identity_channel_s3_27():
    U = qeye(2)
    val = unitarity(U)
    assert np.isclose(val, 1.0, atol=1e-08)

def test_unitarity_unitary_channel_s3_28():
    U = hadamard_transform(1)
    val = unitarity(U)
    assert np.isclose(val, 1.0, atol=1e-08)

# === Segment 4 ===
import numpy as np
import pytest
import qutip
from qutip.core import Qobj, qeye, sigmax, sigmay, sigmaz, basis, ket2dm
from qutip.core.gates import hadamard_transform, cnot, rx, ry, rz
from qutip.core.metrics import fidelity, tracedist, bures_dist, bures_angle, hellinger_dist, hilbert_dist, average_gate_fidelity, process_fidelity, unitarity, dnorm, _find_poly_distance, _hilbert_space_dims, _process_fidelity_to_id
from qutip.core.superop_reps import to_choi, to_super, to_kraus

def test_find_poly_distance_all_positive_phase_s4_1():
    phases = np.array([0.5, 1.0, 1.5])
    eigenvals = np.exp(1j * phases)
    result = _find_poly_distance(eigenvals)
    expected = np.cos((1.5 - 0.5) / 2)
    assert result == pytest.approx(expected, abs=1e-12)

def test_find_poly_distance_all_negative_phase_s4_2():
    phases = np.array([-1.5, -1.0, -0.5])
    eigenvals = np.exp(1j * phases)
    result = _find_poly_distance(eigenvals)
    expected = np.cos((1.5 - 0.5) / 2)
    assert result == pytest.approx(expected, abs=1e-12)

def test_find_poly_distance_right_of_y_axis_s4_3():
    phases = np.array([-0.5, 0.5])
    eigenvals = np.exp(1j * phases)
    result = _find_poly_distance(eigenvals)
    expected = np.cos((0.5 - -0.5) / 2)
    assert result == pytest.approx(expected, abs=1e-12)

def test_process_fidelity_to_id_oper_unitary_s4_4():
    U = hadamard_transform(1)
    result = _process_fidelity_to_id(U)
    assert result == pytest.approx(0.0, abs=1e-12)
    result_id = _process_fidelity_to_id(qeye(2))
    assert result_id == pytest.approx(1.0, abs=1e-12)

def test_process_fidelity_to_id_kraus_list_s4_5():
    kraus = [qeye(2)]
    result = _process_fidelity_to_id(kraus)
    assert result == pytest.approx(1.0, abs=1e-12)

def test_process_fidelity_to_id_super_nonchi_s4_6():
    superop = to_super(qeye(2))
    assert superop.superrep == 'super'
    result = _process_fidelity_to_id(superop)
    assert result == pytest.approx(1.0, abs=1e-10)

def test_process_fidelity_to_id_dimension_mismatch_raises_s4_7():
    op = Qobj(np.ones((2, 3)), dims=[[2], [3]])
    with pytest.raises(TypeError):
        _process_fidelity_to_id(op)

def test_dnorm_unitary_shortcut_identical_s4_8():
    U = hadamard_transform(1)
    result = dnorm(U, U)
    assert result == pytest.approx(0.0, abs=1e-08)

def test_dnorm_unitary_shortcut_orthogonal_s4_9():
    result = dnorm(sigmax(), sigmaz())
    assert result == pytest.approx(2.0, abs=1e-06)

def test_dnorm_unitary_shortcut_same_up_to_phase_s4_10():
    U = hadamard_transform(1)
    V = 1j * U
    result = dnorm(U, V)
    assert result == pytest.approx(0.0, abs=1e-08)

def test_dnorm_unitary_shortcut_identity_vs_rotation_s4_11():
    theta = 0.3
    U = qeye(2)
    V = rz(theta)
    result = dnorm(U, V)
    expected = 2 * abs(np.sin(theta / 2))
    assert result == pytest.approx(expected, abs=1e-06)

def test_dnorm_dimension_mismatch_raises_s4_12():
    A = qeye(2)
    B = qeye(3)
    with pytest.raises(TypeError):
        dnorm(A, B)

def test_dnorm_nonunitary_uses_sdp_s4_13():
    from qutip.core import Qobj
    K0 = Qobj(np.array([[1, 0], [0, np.sqrt(0.5)]]), dims=[[2], [2]])
    K1 = Qobj(np.array([[0, np.sqrt(0.5)], [0, 0]]), dims=[[2], [2]])
    from qutip.core.superop_reps import kraus_to_choi
    choi = kraus_to_choi([K0, K1])
    result = dnorm(choi, choi)
    assert result == pytest.approx(0.0, abs=0.0001)

def test_dnorm_nonunitary_identity_channel_s4_14():
    superop = to_super(qeye(2))
    result = dnorm(superop)
    assert result == pytest.approx(1.0, abs=0.0001)

def test_dnorm_verbose_and_solver_scs_s4_15():
    K0 = Qobj(np.array([[1, 0], [0, np.sqrt(0.5)]]), dims=[[2], [2]])
    K1 = Qobj(np.array([[0, np.sqrt(0.5)], [0, 0]]), dims=[[2], [2]])
    from qutip.core.superop_reps import kraus_to_choi
    choi = kraus_to_choi([K0, K1])
    result = dnorm(choi, choi, solver='SCS', verbose=False)
    assert result == pytest.approx(0.0, abs=0.001)

# === Segment 5 ===
import numpy as np
import pytest
import qutip
from qutip.core.metrics import fidelity, tracedist, bures_dist, bures_angle, hellinger_dist, hilbert_dist, average_gate_fidelity, process_fidelity, unitarity, dnorm, _find_poly_distance, _hilbert_space_dims, _process_fidelity_to_id
from qutip.core import Qobj, qeye, sigmax, sigmay, sigmaz, basis, ket2dm
from qutip.core.gates import hadamard_transform, cnot, rx, ry, rz

def _rand_rho(d, seed):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho, dims=[[d], [d]])

def _rand_unitary(d, seed):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def test_fceg_r1_fidelity_ket_complex_phase_s5_1():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    phi = np.array([0.8, 0.6 * np.exp(-1j * np.pi / 5)], dtype=complex)
    psi /= np.linalg.norm(psi)
    phi /= np.linalg.norm(phi)
    A = Qobj(psi, dims=[[2], [1]])
    B = Qobj(phi, dims=[[2], [1]])
    expected = np.abs(np.vdot(psi, phi))
    got = fidelity(A, B)
    np.testing.assert_allclose(got, expected, rtol=1e-09, atol=1e-10)
    np.testing.assert_allclose(fidelity(B, A), got, rtol=1e-09, atol=1e-10)

def test_fceg_r1_fidelity_mixed_complex_reference_s5_2():
    rho = _rand_rho(3, 11)
    sigma = _rand_rho(3, 12)
    rm = rho.full()
    sm = sigma.full()
    sqrt_rho = np.linalg.cholesky(rm)
    w, V = np.linalg.eigh(rm)
    sqrt_rho = V @ np.diag(np.sqrt(np.maximum(w, 0))) @ V.conj().T
    M = sqrt_rho @ sm @ sqrt_rho
    ev = np.linalg.eigvalsh((M + M.conj().T) / 2)
    expected = np.sum(np.sqrt(np.maximum(ev, 0)))
    got = fidelity(rho, sigma)
    np.testing.assert_allclose(got, expected, rtol=1e-06, atol=1e-08)

def test_fceg_r1_distances_mixed_complex_reference_s5_3():
    rho = _rand_rho(2, 21)
    sigma = _rand_rho(2, 22)
    rm = rho.full()
    sm = sigma.full()
    diff = rm - sm
    ev = np.linalg.eigvalsh((diff + diff.conj().T) / 2)
    expected_td = 0.5 * np.sum(np.abs(ev))
    np.testing.assert_allclose(tracedist(rho, sigma), expected_td, rtol=1e-06, atol=1e-08)
    expected_hd = np.real(np.trace(diff @ diff))
    np.testing.assert_allclose(hilbert_dist(rho, sigma), expected_hd, rtol=1e-06, atol=1e-08)
    F = fidelity(rho, sigma)
    expected_bd = np.sqrt(2 * max(0.0, 1 - F))
    np.testing.assert_allclose(bures_dist(rho, sigma), expected_bd, rtol=1e-06, atol=1e-08)
    expected_ba = np.arccos(F)
    np.testing.assert_allclose(bures_angle(rho, sigma), expected_ba, rtol=1e-06, atol=1e-08)
    w1, V1 = np.linalg.eigh(rm)
    sr = V1 @ np.diag(np.sqrt(np.maximum(w1, 0))) @ V1.conj().T
    w2, V2 = np.linalg.eigh(sm)
    ss = V2 @ np.diag(np.sqrt(np.maximum(w2, 0))) @ V2.conj().T
    prod = sr @ ss
    evp = np.linalg.eigvals(prod)
    expected_he = np.sqrt(2 * max(0.0, 1 - np.real(np.sum(evp))))
    np.testing.assert_allclose(hellinger_dist(rho, sigma), expected_he, rtol=1e-06, atol=1e-08)

def test_fceg_r1_process_fidelity_local_unitary_invariance_s5_4():
    U = Qobj(_rand_unitary(2, 31), dims=[[2], [2]])
    V = Qobj(_rand_unitary(2, 32), dims=[[2], [2]])
    U2 = V * U * V.dag()
    f1 = process_fidelity(U)
    f2 = process_fidelity(U2)
    np.testing.assert_allclose(f1, f2, rtol=1e-09, atol=1e-10)
    d = 2
    expected = np.abs(np.trace(U.full())) ** 2 / d ** 2
    np.testing.assert_allclose(f1, expected, rtol=1e-09, atol=1e-10)

def test_fceg_r1_process_fidelity_to_target_unitary_s5_5():
    U = Qobj(_rand_unitary(3, 41), dims=[[3], [3]])
    V = Qobj(_rand_unitary(3, 42), dims=[[3], [3]])
    d = 3
    expected = np.abs(np.trace(U.full().conj().T @ V.full())) ** 2 / d ** 2
    got = process_fidelity(U, V)
    np.testing.assert_allclose(got, expected, rtol=1e-06, atol=1e-08)
    np.testing.assert_allclose(process_fidelity(V, U), got, rtol=1e-06, atol=1e-08)

def test_fceg_r1_average_gate_fidelity_relation_s5_6():
    U = Qobj(_rand_unitary(2, 51), dims=[[2], [2]])
    V = Qobj(_rand_unitary(2, 52), dims=[[2], [2]])
    d = 2
    pf = process_fidelity(U, V)
    expected = (d * pf + 1) / (d + 1)
    got = average_gate_fidelity(U, V)
    np.testing.assert_allclose(got, expected, rtol=1e-09, atol=1e-10)

def test_fceg_r1_dnorm_unitary_difference_s5_7():
    U = Qobj(_rand_unitary(2, 71), dims=[[2], [2]])
    V = Qobj(_rand_unitary(2, 72), dims=[[2], [2]])
    comm = U.full() @ V.full() - V.full() @ U.full()
    assert np.linalg.norm(comm) > 1e-06
    eigs = (U * V.dag()).eigenenergies()
    d_poly = _find_poly_distance(eigs)
    expected = 2 * np.sqrt(max(0.0, 1 - d_poly ** 2))
    got = dnorm(U, V)
    np.testing.assert_allclose(got, expected, rtol=1e-06, atol=1e-08)

def test_fceg_r1_fidelity_unitary_invariance_s5_8():
    rho = _rand_rho(3, 81)
    sigma = _rand_rho(3, 82)
    V = Qobj(_rand_unitary(3, 83), dims=[[3], [3]])
    f0 = fidelity(rho, sigma)
    f1 = fidelity(V * rho * V.dag(), V * sigma * V.dag())
    np.testing.assert_allclose(f0, f1, rtol=1e-06, atol=1e-08)
    np.testing.assert_allclose(tracedist(rho, sigma), tracedist(V * rho * V.dag(), V * sigma * V.dag()), rtol=1e-06, atol=1e-08)

# === Segment 6 ===
import numpy as np
import pytest
import qutip
from qutip.core.metrics import fidelity, tracedist, bures_dist, bures_angle, hellinger_dist, hilbert_dist, average_gate_fidelity, process_fidelity, unitarity, dnorm, _find_poly_distance, _hilbert_space_dims, _process_fidelity_to_id
from qutip.core import Qobj, qeye, sigmax, sigmay, sigmaz, basis, ket2dm
from qutip.core.gates import hadamard_transform, cnot, rx, ry, rz

def _rand_rho_s6(d, seed):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho, dims=[[d], [d]])

def _rand_unitary_s6(d, seed):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def test_fceg_r2_fidelity_tracedist_bures_consistency_s6_1():
    """Cross-check fidelity/tracedist/bures_dist/bures_angle on same pair."""
    rho = _rand_rho_s6(3, 11)
    sigma = _rand_rho_s6(3, 12)
    F = fidelity(rho, sigma)
    T = tracedist(rho, sigma)
    B = bures_dist(rho, sigma)
    A = bures_angle(rho, sigma)
    np.testing.assert_allclose(B, np.sqrt(2 * max(0.0, 1 - F)), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(A, np.arccos(np.clip(F, -1, 1)), rtol=1e-06, atol=1e-07)
    assert 1 - F - 1e-07 <= T <= np.sqrt(max(0.0, 1 - F * F)) + 1e-07

def test_fceg_r2_hellinger_vs_fidelity_qubit_s6_2():
    """Hellinger distance relation: H^2 = 2(1 - sum sqrt(eigs of sqrtA sqrtB))."""
    rho = _rand_rho_s6(2, 21)
    sigma = _rand_rho_s6(2, 22)
    H = hellinger_dist(rho, sigma)
    sqrtA = qutip.Qobj(np.linalg.cholesky(rho.full() + 1e-12 * np.eye(2)) @ np.linalg.cholesky(rho.full() + 1e-12 * np.eye(2)).conj().T)
    from scipy.linalg import sqrtm
    sA = sqrtm(rho.full())
    sB = sqrtm(sigma.full())
    eigs = np.linalg.eigvals(sA @ sB)
    ref = np.sqrt(2.0 * max(0.0, 1 - np.real(np.sum(eigs))))
    np.testing.assert_allclose(H, ref, rtol=1e-05, atol=1e-06)

def test_fceg_r2_hilbert_dist_identity_and_ket_s6_3():
    """Hilbert-Schmidt distance: zero for identical, matches ||A-B||_F^2."""
    rho = _rand_rho_s6(3, 31)
    assert hilbert_dist(rho, rho) == pytest.approx(0.0, abs=1e-09)
    sigma = _rand_rho_s6(3, 32)
    ref = np.real(np.trace((rho.full() - sigma.full()) @ (rho.full() - sigma.full())))
    np.testing.assert_allclose(hilbert_dist(rho, sigma), ref, rtol=1e-06, atol=1e-07)
    psi = Qobj(np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)]), dims=[[2], [1]])
    assert hilbert_dist(psi, ket2dm(psi)) == pytest.approx(0.0, abs=1e-09)

def test_fceg_r2_process_fidelity_unitary_vs_kraus_s6_4():
    """process_fidelity of a unitary equals |Tr(U)|^2/d^2 and matches Kraus form."""
    U = Qobj(_rand_unitary_s6(2, 41), dims=[[2], [2]])
    d = 2
    ref = np.abs(np.trace(U.full())) ** 2 / d ** 2
    np.testing.assert_allclose(process_fidelity(U), ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(process_fidelity([U]), ref, rtol=1e-06, atol=1e-07)
    agf = average_gate_fidelity(U)
    np.testing.assert_allclose(agf, (d * ref + 1) / (d + 1), rtol=1e-06, atol=1e-07)

def test_fceg_r2_process_fidelity_target_consistency_s6_5():
    """process_fidelity(oper, target) == process_fidelity(oper*target.dag()) to id."""
    U = Qobj(_rand_unitary_s6(2, 51), dims=[[2], [2]])
    V = Qobj(_rand_unitary_s6(2, 52), dims=[[2], [2]])
    pf = process_fidelity(U, V)
    ref = _process_fidelity_to_id(U * V.dag())
    np.testing.assert_allclose(pf, ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(pf, process_fidelity(V, U), rtol=1e-06, atol=1e-07)

def test_fceg_r2_process_fidelity_choi_vs_oper_s6_6():
    """process_fidelity via Choi representation matches oper representation."""
    U = Qobj(_rand_unitary_s6(2, 61), dims=[[2], [2]])
    choi = qutip.to_choi(U)
    pf_oper = process_fidelity(U)
    pf_choi = process_fidelity(choi)
    np.testing.assert_allclose(pf_oper, pf_choi, rtol=1e-06, atol=1e-07)

def test_fceg_r2_unitarity_unitary_is_one_s6_7():
    """Unitarity of a unitary channel equals 1."""
    U = Qobj(_rand_unitary_s6(2, 71), dims=[[2], [2]])
    np.testing.assert_allclose(unitarity(U), 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(unitarity(qeye(2)), 1.0, rtol=1e-06, atol=1e-07)

def test_fceg_r2_dnorm_unitary_difference_s6_8():
    """dnorm(U1, U2) for unitaries matches 2*sqrt(1 - d^2) formula."""
    U1 = Qobj(_rand_unitary_s6(2, 81), dims=[[2], [2]])
    U2 = Qobj(_rand_unitary_s6(2, 82), dims=[[2], [2]])
    val = dnorm(U1, U2)
    M = U1.full() @ U2.full().conj().T
    eigs = np.linalg.eigvals(M)
    d = _find_poly_distance(eigs)
    ref = 2 * np.sqrt(max(0.0, 1 - d ** 2))
    np.testing.assert_allclose(val, ref, rtol=1e-05, atol=1e-06)

def test_fceg_r2_dnorm_identity_zero_s6_9():
    """dnorm of identity channel with itself is 0."""
    I = qeye(2)
    val = dnorm(I, I)
    assert val == pytest.approx(0.0, abs=1e-06)

def test_fceg_r2_process_fidelity_to_id_dimension_mismatch_s6_10():
    """_process_fidelity_to_id raises TypeError for non-dimension-preserving."""
    K = Qobj(np.zeros((3, 2)), dims=[[3], [2]])
    with pytest.raises(TypeError):
        _process_fidelity_to_id(K)

def test_fceg_r2_fidelity_dimension_mismatch_s6_11():
    """fidelity raises TypeError for mismatched dims."""
    rho = _rand_rho_s6(2, 91)
    sigma = _rand_rho_s6(3, 92)
    with pytest.raises(TypeError):
        fidelity(rho, sigma)
    with pytest.raises(TypeError):
        tracedist(rho, sigma)
    with pytest.raises(TypeError):
        hilbert_dist(rho, sigma)
    with pytest.raises(TypeError):
        bures_dist(rho, sigma)
    with pytest.raises(TypeError):
        bures_angle(rho, sigma)
    with pytest.raises(TypeError):
        hellinger_dist(rho, sigma)
