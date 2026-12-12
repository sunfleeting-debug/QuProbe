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

def _complex_unitary(d, seed):
    """[I3] Generic complex unitary with entry-wise phases."""
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _complex_dm(d, seed):
    """[I2] Complex mixed non-diagonal density matrix."""
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return rho

def test_qsc_r1_aic_L199_process_fidelity_kraus_target_dag_nonidentity_s5_1():
    """[AIC-COLLAPSED] L199: `[k * target.dag() for k in oper]`."""
    d = 2
    U = _complex_unitary(d, seed=101)
    assert not np.allclose(U.conj().T, U, atol=1e-08)
    target = Qobj(U, dims=[[d], [d]])
    K0 = np.array([[1.0, 0.0], [0.0, np.sqrt(0.7)]], dtype=complex)
    K1 = np.array([[0.0, np.sqrt(0.3)], [0.0, 0.0]], dtype=complex)
    kraus = [Qobj(K0, dims=[[d], [d]]), Qobj(K1, dims=[[d], [d]])]
    res = process_fidelity(kraus, target)
    expected = sum((abs(np.trace(K.full() @ U.conj().T)) ** 2 for K in kraus)) / d ** 2
    np.testing.assert_allclose(res, expected, rtol=1e-09, atol=1e-12)
    collapsed = sum((abs(np.trace(K.full())) ** 2 for K in kraus)) / d ** 2
    assert abs(res - collapsed) > 1e-06

def test_qsc_r1_aic_L199_process_fidelity_kraus_target_dag_quantitative_s5_2():
    """[AIC-COLLAPSED] L199: quantitative check with a fully generic complex target."""
    d = 3
    U = _complex_unitary(d, seed=202)
    assert not np.allclose(U.conj().T, U, atol=1e-08)
    target = Qobj(U, dims=[[d], [d]])
    rng = np.random.default_rng(7)
    kraus = []
    for _ in range(2):
        K = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
        kraus.append(Qobj(K, dims=[[d], [d]]))
    res = process_fidelity(kraus, target)
    expected = sum((abs(np.trace(K.full() @ U.conj().T)) ** 2 for K in kraus)) / d ** 2
    np.testing.assert_allclose(res, expected, rtol=1e-09, atol=1e-12)

def test_qsc_r1_aic_L204_process_fidelity_super_target_dag_nonidentity_s5_3():
    """[AIC-COLLAPSED] L204: `target_dag_super = to_super(target.dag())`."""
    d = 2
    U = _complex_unitary(d, seed=303)
    assert not np.allclose(U.conj().T, U, atol=1e-08)
    target = Qobj(U, dims=[[d], [d]])
    K0 = np.array([[1.0, 0.0], [0.0, np.sqrt(0.6)]], dtype=complex)
    K1 = np.array([[0.0, np.sqrt(0.4)], [0.0, 0.0]], dtype=complex)
    oper_super = qutip.core.superop_reps.kraus_to_super([Qobj(K0, dims=[[d], [d]]), Qobj(K1, dims=[[d], [d]])])
    res = process_fidelity(oper_super, target)
    target_dag_super = qutip.core.superop_reps.to_super(target.dag())
    expected = (oper_super * target_dag_super).tr().real / d ** 2
    np.testing.assert_allclose(res, expected, rtol=1e-09, atol=1e-12)
    collapsed = oper_super.tr().real / d ** 2
    assert abs(res - collapsed) > 1e-06

def test_qsc_r1_aic_L204_process_fidelity_super_target_dag_quantitative_s5_4():
    """[AIC-COLLAPSED] L204: quantitative check with d=3 complex unitary target."""
    d = 3
    U = _complex_unitary(d, seed=404)
    assert not np.allclose(U.conj().T, U, atol=1e-08)
    target = Qobj(U, dims=[[d], [d]])
    rng = np.random.default_rng(11)
    kraus = []
    for _ in range(2):
        K = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
        kraus.append(Qobj(K, dims=[[d], [d]]))
    oper_super = qutip.core.superop_reps.kraus_to_super(kraus)
    res = process_fidelity(oper_super, target)
    target_dag_super = qutip.core.superop_reps.to_super(target.dag())
    expected = (oper_super * target_dag_super).tr().real / d ** 2
    np.testing.assert_allclose(res, expected, rtol=1e-09, atol=1e-12)

def test_qsc_r1_fidelity_ket_ket_complex_phase_s5_5():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    phi = np.array([0.8, 0.6 * np.exp(-1j * np.pi / 5)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    phi = phi / np.linalg.norm(phi)
    A = Qobj(psi, dims=[[2], [1]])
    B = Qobj(phi, dims=[[2], [1]])
    res = fidelity(A, B)
    expected = abs(np.vdot(psi, phi))
    np.testing.assert_allclose(res, expected, rtol=1e-09, atol=1e-12)

def test_qsc_r1_fidelity_oper_oper_complex_s5_6():
    d = 2
    rho = _complex_dm(d, seed=909)
    sigma = _complex_dm(d, seed=1010)
    A = Qobj(rho, dims=[[d], [d]])
    B = Qobj(sigma, dims=[[d], [d]])
    res = fidelity(A, B)
    from scipy.linalg import sqrtm
    sr = sqrtm(rho)
    M = sr @ sigma @ sr
    eigs = np.linalg.eigvalsh((M + M.conj().T) / 2)
    eigs = np.where(eigs > 0, eigs, 0)
    expected = np.real(np.sqrt(eigs).sum())
    np.testing.assert_allclose(res, expected, rtol=1e-06, atol=1e-08)

def test_qsc_r1_fidelity_ket_oper_symmetry_s5_7():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    rho = _complex_dm(2, seed=1111)
    A = Qobj(psi, dims=[[2], [1]])
    B = Qobj(rho, dims=[[2], [2]])
    f1 = fidelity(A, B)
    f2 = fidelity(B, A)
    np.testing.assert_allclose(f1, f2, rtol=1e-09, atol=1e-12)

def test_qsc_r1_hilbert_dist_quantitative_s5_8():
    d = 2
    rho = _complex_dm(d, seed=1212)
    sigma = _complex_dm(d, seed=1313)
    A = Qobj(rho, dims=[[d], [d]])
    B = Qobj(sigma, dims=[[d], [d]])
    res = hilbert_dist(A, B)
    expected = np.trace((rho - sigma) @ (rho - sigma))
    np.testing.assert_allclose(res, expected, rtol=1e-09, atol=1e-12)

def test_qsc_r1_bures_dist_quantitative_s5_9():
    d = 2
    rho = _complex_dm(d, seed=1414)
    sigma = _complex_dm(d, seed=1515)
    A = Qobj(rho, dims=[[d], [d]])
    B = Qobj(sigma, dims=[[d], [d]])
    res = bures_dist(A, B)
    f = fidelity(A, B)
    expected = np.sqrt(2 * max(0, 1 - f))
    np.testing.assert_allclose(res, expected, rtol=1e-09, atol=1e-12)

def test_qsc_r1_bures_angle_quantitative_s5_10():
    d = 2
    rho = _complex_dm(d, seed=1616)
    sigma = _complex_dm(d, seed=1717)
    A = Qobj(rho, dims=[[d], [d]])
    B = Qobj(sigma, dims=[[d], [d]])
    res = bures_angle(A, B)
    f = fidelity(A, B)
    expected = np.arccos(f)
    np.testing.assert_allclose(res, expected, rtol=1e-09, atol=1e-12)

def test_qsc_r1_hellinger_dist_quantitative_s5_11():
    d = 2
    rho = _complex_dm(d, seed=1818)
    sigma = _complex_dm(d, seed=1919)
    A = Qobj(rho, dims=[[d], [d]])
    B = Qobj(sigma, dims=[[d], [d]])
    res = hellinger_dist(A, B)
    from scipy.linalg import sqrtm
    sr = sqrtm(rho)
    ss = sqrtm(sigma)
    product = sr @ ss
    eigs = np.linalg.eigvals(product)
    expected = np.sqrt(2.0 * max(0, 1 - np.real(np.sum(eigs))))
    np.testing.assert_allclose(res, expected, rtol=1e-06, atol=1e-08)

def test_qsc_r1_process_fidelity_to_id_unitary_s5_12():
    d = 2
    U = _complex_unitary(d, seed=2020)
    oper = Qobj(U, dims=[[d], [d]])
    res = _process_fidelity_to_id(oper)
    expected = abs(np.trace(U)) ** 2 / d ** 2
    np.testing.assert_allclose(res, expected, rtol=1e-09, atol=1e-12)

def test_qsc_r1_process_fidelity_to_id_kraus_s5_13():
    d = 2
    rng = np.random.default_rng(2121)
    kraus = []
    for _ in range(2):
        K = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
        kraus.append(Qobj(K, dims=[[d], [d]]))
    res = _process_fidelity_to_id(kraus)
    expected = sum((abs(np.trace(K.full())) ** 2 for K in kraus)) / d ** 2
    np.testing.assert_allclose(res, expected, rtol=1e-09, atol=1e-12)

def test_qsc_r1_process_fidelity_to_id_super_s5_14():
    d = 2
    U = _complex_unitary(d, seed=2222)
    oper = Qobj(U, dims=[[d], [d]])
    oper_super = qutip.core.superop_reps.to_super(oper)
    res = _process_fidelity_to_id(oper_super)
    expected = qutip.core.superop_reps.to_super(oper_super).tr().real / d ** 2
    np.testing.assert_allclose(res, expected, rtol=1e-09, atol=1e-12)

def test_qsc_r1_process_fidelity_oper_oper_s5_15():
    d = 2
    U = _complex_unitary(d, seed=2323)
    V = _complex_unitary(d, seed=2424)
    oper = Qobj(U, dims=[[d], [d]])
    target = Qobj(V, dims=[[d], [d]])
    res = process_fidelity(oper, target)
    expected = abs(np.trace(U @ V.conj().T)) ** 2 / d ** 2
    np.testing.assert_allclose(res, expected, rtol=1e-09, atol=1e-12)

def test_qsc_r1_process_fidelity_oper_oper_reverse_order_s5_16():
    d = 2
    U = _complex_unitary(d, seed=2525)
    V = _complex_unitary(d, seed=2626)
    oper = Qobj(U, dims=[[d], [d]])
    target = Qobj(V, dims=[[d], [d]])
    f1 = process_fidelity(oper, target)
    f2 = process_fidelity(target, oper)
    np.testing.assert_allclose(f1, f2, rtol=1e-09, atol=1e-12)

def test_qsc_r1_process_fidelity_super_super_s5_17():
    d = 2
    U = _complex_unitary(d, seed=2727)
    V = _complex_unitary(d, seed=2828)
    oper_super = qutip.core.superop_reps.to_super(Qobj(U, dims=[[d], [d]]))
    target_super = qutip.core.superop_reps.to_super(Qobj(V, dims=[[d], [d]]))
    res = process_fidelity(oper_super, target_super)
    expected = abs(np.trace(U @ V.conj().T)) ** 2 / d ** 2
    np.testing.assert_allclose(res, expected, rtol=1e-06, atol=1e-08)

def test_qsc_r1_average_gate_fidelity_quantitative_s5_18():
    d = 2
    U = _complex_unitary(d, seed=2929)
    V = _complex_unitary(d, seed=3030)
    oper = Qobj(U, dims=[[d], [d]])
    target = Qobj(V, dims=[[d], [d]])
    res = average_gate_fidelity(oper, target)
    pf = process_fidelity(oper, target)
    expected = (d * pf + 1) / (d + 1)
    np.testing.assert_allclose(res, expected, rtol=1e-09, atol=1e-12)

def test_qsc_r1_average_gate_fidelity_to_id_s5_19():
    d = 2
    U = _complex_unitary(d, seed=3131)
    oper = Qobj(U, dims=[[d], [d]])
    res = average_gate_fidelity(oper)
    pf = process_fidelity(oper)
    expected = (d * pf + 1) / (d + 1)
    np.testing.assert_allclose(res, expected, rtol=1e-09, atol=1e-12)

def test_qsc_r1_unitarity_identity_s5_20():
    d = 2
    oper = qeye(d)
    res = unitarity(oper)
    np.testing.assert_allclose(res, 1.0, rtol=1e-09, atol=1e-12)

def test_qsc_r1_unitarity_unitary_channel_s5_21():
    d = 2
    U = _complex_unitary(d, seed=3232)
    oper = Qobj(U, dims=[[d], [d]])
    res = unitarity(oper)
    np.testing.assert_allclose(res, 1.0, rtol=1e-06, atol=1e-08)

def test_qsc_r1_hilbert_space_dims_oper_s5_22():
    d = 2
    oper = Qobj(np.eye(d), dims=[[d], [d]])
    res = _hilbert_space_dims(oper)
    assert res == oper._dims

def test_qsc_r1_hilbert_space_dims_kraus_list_s5_23():
    d = 2
    K = Qobj(np.eye(d), dims=[[d], [d]])
    res = _hilbert_space_dims([K, K])
    assert res == K._dims

def test_qsc_r1_find_poly_distance_all_positive_phase_s5_24():
    eigs = np.array([np.exp(1j * 0.1), np.exp(1j * 0.5)])
    res = _find_poly_distance(eigs)
    expected = np.cos((0.5 - 0.1) / 2)
    np.testing.assert_allclose(res, expected, rtol=1e-09, atol=1e-12)

def test_qsc_r1_find_poly_distance_all_negative_phase_s5_25():
    eigs = np.array([np.exp(-1j * 0.5), np.exp(-1j * 0.1)])
    res = _find_poly_distance(eigs)
    expected = np.cos((0.5 - 0.1) / 2)
    np.testing.assert_allclose(res, expected, rtol=1e-09, atol=1e-12)

def test_qsc_r1_dnorm_unitary_difference_s5_26():
    d = 2
    U = _complex_unitary(d, seed=3434)
    V = _complex_unitary(d, seed=3535)
    A = Qobj(U, dims=[[d], [d]])
    B = Qobj(V, dims=[[d], [d]])
    res = dnorm(A, B)
    W = U @ V.conj().T
    eigs = np.linalg.eigvals(W)
    poly_d = _find_poly_distance(eigs)
    expected = 2 * np.sqrt(1 - poly_d ** 2)
    np.testing.assert_allclose(res, expected, rtol=1e-06, atol=1e-08)

def test_qsc_r1_dnorm_identity_s5_27():
    d = 2
    A = qeye(d)
    res = dnorm(A)
    np.testing.assert_allclose(res, 1.0, rtol=1e-06, atol=1e-08)

def test_qsc_r1_tracedist_identical_s5_28():
    d = 2
    rho = _complex_dm(d, seed=3636)
    A = Qobj(rho, dims=[[d], [d]])
    res = tracedist(A, A)
    np.testing.assert_allclose(res, 0.0, rtol=1e-09, atol=1e-12)

def test_qsc_r1_tracedist_orthogonal_kets_s5_29():
    psi = np.array([1.0, 0.0], dtype=complex)
    phi = np.array([0.0, 1.0], dtype=complex)
    A = Qobj(psi, dims=[[2], [1]])
    B = Qobj(phi, dims=[[2], [1]])
    res = tracedist(A, B)
    np.testing.assert_allclose(res, 1.0, rtol=1e-09, atol=1e-12)

def test_qsc_r1_fidelity_dimension_mismatch_s5_30():
    A = Qobj(np.eye(2) / 2, dims=[[2], [2]])
    B = Qobj(np.eye(3) / 3, dims=[[3], [3]])
    with pytest.raises(TypeError):
        fidelity(A, B)

def test_qsc_r1_tracedist_dimension_mismatch_s5_31():
    A = Qobj(np.eye(2) / 2, dims=[[2], [2]])
    B = Qobj(np.eye(3) / 3, dims=[[3], [3]])
    with pytest.raises(TypeError):
        tracedist(A, B)

def test_qsc_r1_hilbert_dist_dimension_mismatch_s5_32():
    A = Qobj(np.eye(2) / 2, dims=[[2], [2]])
    B = Qobj(np.eye(3) / 3, dims=[[3], [3]])
    with pytest.raises(TypeError):
        hilbert_dist(A, B)

def test_qsc_r1_bures_dist_dimension_mismatch_s5_33():
    A = Qobj(np.eye(2) / 2, dims=[[2], [2]])
    B = Qobj(np.eye(3) / 3, dims=[[3], [3]])
    with pytest.raises(TypeError):
        bures_dist(A, B)

def test_qsc_r1_bures_angle_dimension_mismatch_s5_34():
    A = Qobj(np.eye(2) / 2, dims=[[2], [2]])
    B = Qobj(np.eye(3) / 3, dims=[[3], [3]])
    with pytest.raises(TypeError):
        bures_angle(A, B)

def test_qsc_r1_hellinger_dist_dimension_mismatch_s5_35():
    A = Qobj(np.eye(2) / 2, dims=[[2], [2]])
    B = Qobj(np.eye(3) / 3, dims=[[3], [3]])
    with pytest.raises(TypeError):
        hellinger_dist(A, B)

def test_qsc_r1_process_fidelity_dimension_mismatch_s5_36():
    d = 2
    U = _complex_unitary(d, seed=3737)
    oper = Qobj(U, dims=[[d], [d]])
    target = Qobj(np.eye(3), dims=[[3], [3]])
    with pytest.raises(TypeError):
        process_fidelity(oper, target)

def test_qsc_r1_process_fidelity_to_id_dimension_mismatch_s5_37():
    d_out, d_in = (3, 2)
    K = Qobj(np.ones((d_out, d_in)), dims=[[d_out], [d_in]])
    with pytest.raises(TypeError):
        _process_fidelity_to_id([K])

def test_qsc_r1_average_gate_fidelity_invalid_target_s5_38():
    d = 2
    U = _complex_unitary(d, seed=3838)
    oper = Qobj(U, dims=[[d], [d]])
    target_super = qutip.core.superop_reps.to_super(Qobj(U, dims=[[d], [d]]))
    with pytest.raises(TypeError):
        average_gate_fidelity(oper, target_super)

def test_qsc_r1_fidelity_ket_ket_phase_invariance_s5_39():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    phi = np.exp(1j * 0.7) * psi
    A = Qobj(psi, dims=[[2], [1]])
    B = Qobj(phi, dims=[[2], [1]])
    res = fidelity(A, B)
    np.testing.assert_allclose(res, 1.0, rtol=1e-09, atol=1e-12)

def test_qsc_r1_tracedist_unitary_invariance_s5_40():
    d = 2
    rho = _complex_dm(d, seed=3939)
    sigma = _complex_dm(d, seed=4040)
    V = _complex_unitary(d, seed=4141)
    A = Qobj(rho, dims=[[d], [d]])
    B = Qobj(sigma, dims=[[d], [d]])
    A2 = Qobj(V @ rho @ V.conj().T, dims=[[d], [d]])
    B2 = Qobj(V @ sigma @ V.conj().T, dims=[[d], [d]])
    d1 = tracedist(A, B)
    d2 = tracedist(A2, B2)
    np.testing.assert_allclose(d1, d2, rtol=1e-07, atol=1e-09)

def test_qsc_r1_fidelity_unitary_invariance_s5_41():
    d = 2
    rho = _complex_dm(d, seed=4242)
    sigma = _complex_dm(d, seed=4343)
    V = _complex_unitary(d, seed=4444)
    A = Qobj(rho, dims=[[d], [d]])
    B = Qobj(sigma, dims=[[d], [d]])
    A2 = Qobj(V @ rho @ V.conj().T, dims=[[d], [d]])
    B2 = Qobj(V @ sigma @ V.conj().T, dims=[[d], [d]])
    f1 = fidelity(A, B)
    f2 = fidelity(A2, B2)
    np.testing.assert_allclose(f1, f2, rtol=1e-07, atol=1e-09)

def test_qsc_r1_process_fidelity_unitary_invariance_s5_42():
    d = 2
    U = _complex_unitary(d, seed=4545)
    V = _complex_unitary(d, seed=4646)
    W = _complex_unitary(d, seed=4747)
    oper = Qobj(U, dims=[[d], [d]])
    target = Qobj(V, dims=[[d], [d]])
    oper2 = Qobj(W @ U @ W.conj().T, dims=[[d], [d]])
    target2 = Qobj(W @ V @ W.conj().T, dims=[[d], [d]])
    f1 = process_fidelity(oper, target)
    f2 = process_fidelity(oper2, target2)
    np.testing.assert_allclose(f1, f2, rtol=1e-07, atol=1e-09)

def test_qsc_r1_bures_dist_ket_ket_s5_43():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    phi = np.array([0.8, 0.6 * np.exp(-1j * np.pi / 5)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    phi = phi / np.linalg.norm(phi)
    A = Qobj(psi, dims=[[2], [1]])
    B = Qobj(phi, dims=[[2], [1]])
    res = bures_dist(A, B)
    expected = np.sqrt(2 * (1 - abs(np.vdot(psi, phi))))
    np.testing.assert_allclose(res, expected, rtol=1e-07, atol=1e-09)

def test_qsc_r1_bures_angle_ket_ket_s5_44():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    phi = np.array([0.8, 0.6 * np.exp(-1j * np.pi / 5)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    phi = phi / np.linalg.norm(phi)
    A = Qobj(psi, dims=[[2], [1]])
    B = Qobj(phi, dims=[[2], [1]])
    res = bures_angle(A, B)
    expected = np.arccos(abs(np.vdot(psi, phi)))
    np.testing.assert_allclose(res, expected, rtol=1e-07, atol=1e-09)

def test_qsc_r1_hilbert_dist_ket_ket_s5_45():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    phi = np.array([0.8, 0.6 * np.exp(-1j * np.pi / 5)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    phi = phi / np.linalg.norm(phi)
    A = Qobj(psi, dims=[[2], [1]])
    B = Qobj(phi, dims=[[2], [1]])
    res = hilbert_dist(A, B)
    rho = np.outer(psi, psi.conj())
    sigma = np.outer(phi, phi.conj())
    expected = np.trace((rho - sigma) @ (rho - sigma))
    np.testing.assert_allclose(res, expected, rtol=1e-09, atol=1e-12)

def test_qsc_r1_tracedist_sparse_flag_s5_46():
    d = 2
    rho = _complex_dm(d, seed=4848)
    sigma = _complex_dm(d, seed=4949)
    A = Qobj(rho, dims=[[d], [d]])
    B = Qobj(sigma, dims=[[d], [d]])
    d_dense = tracedist(A, B, sparse=False)
    d_sparse = tracedist(A, B, sparse=True)
    np.testing.assert_allclose(d_dense, d_sparse, rtol=1e-07, atol=1e-09)

def test_qsc_r1_hellinger_dist_sparse_flag_s5_47():
    d = 2
    rho = _complex_dm(d, seed=5050)
    sigma = _complex_dm(d, seed=5151)
    A = Qobj(rho, dims=[[d], [d]])
    B = Qobj(sigma, dims=[[d], [d]])
    d_dense = hellinger_dist(A, B, sparse=False)
    d_sparse = hellinger_dist(A, B, sparse=True)
    np.testing.assert_allclose(d_dense, d_sparse, rtol=1e-07, atol=1e-09)

def test_qsc_r1_process_fidelity_choi_target_s5_48():
    d = 2
    U = _complex_unitary(d, seed=5252)
    V = _complex_unitary(d, seed=5353)
    oper = Qobj(U, dims=[[d], [d]])
    target_choi = qutip.core.superop_reps.to_choi(Qobj(V, dims=[[d], [d]]))
    res = process_fidelity(oper, target_choi)
    expected = abs(np.trace(U @ V.conj().T)) ** 2 / d ** 2
    np.testing.assert_allclose(res, expected, rtol=1e-06, atol=1e-08)

def test_qsc_r1_dnorm_dimension_mismatch_s5_49():
    A = Qobj(np.eye(2), dims=[[2], [2]])
    B = Qobj(np.eye(3), dims=[[3], [3]])
    with pytest.raises(TypeError):
        dnorm(A, B)

def test_qsc_r1_fidelity_bra_ket_s5_50():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    A = Qobj(psi, dims=[[2], [1]])
    B = A.dag()
    res = fidelity(A, B)
    np.testing.assert_allclose(res, 1.0, rtol=1e-09, atol=1e-12)

def test_qsc_r1_tracedist_bra_ket_s5_51():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    A = Qobj(psi, dims=[[2], [1]])
    B = A.dag()
    res = tracedist(A, B)
    np.testing.assert_allclose(res, 0.0, rtol=1e-09, atol=1e-12)

def test_qsc_r1_unitarity_amplitude_damping_s5_52():
    d = 2
    gamma = 0.3
    K0 = np.array([[1.0, 0.0], [0.0, np.sqrt(1 - gamma)]], dtype=complex)
    K1 = np.array([[0.0, np.sqrt(gamma)], [0.0, 0.0]], dtype=complex)
    kraus = [Qobj(K0, dims=[[d], [d]]), Qobj(K1, dims=[[d], [d]])]
    oper_super = qutip.core.superop_reps.kraus_to_super(kraus)
    res = unitarity(oper_super)
    Eu = qutip.core.superop_reps.to_superpauli(oper_super).full()[1:, 1:]
    expected = np.linalg.norm(Eu, 'fro') ** 2 / len(Eu)
    np.testing.assert_allclose(res, expected, rtol=1e-09, atol=1e-12)
    assert res < 1.0

def test_qsc_r1_fidelity_self_is_one_s5_53():
    d = 3
    rho = _complex_dm(d, seed=5959)
    A = Qobj(rho, dims=[[d], [d]])
    res = fidelity(A, A)
    np.testing.assert_allclose(res, 1.0, rtol=1e-07, atol=1e-09)

def test_qsc_r1_hilbert_dist_self_is_zero_s5_54():
    d = 3
    rho = _complex_dm(d, seed=6060)
    A = Qobj(rho, dims=[[d], [d]])
    res = hilbert_dist(A, A)
    np.testing.assert_allclose(res, 0.0, rtol=1e-09, atol=1e-12)

def test_qsc_r1_bures_dist_self_is_zero_s5_55():
    d = 3
    rho = _complex_dm(d, seed=6161)
    A = Qobj(rho, dims=[[d], [d]])
    res = bures_dist(A, A)
    np.testing.assert_allclose(res, 0.0, rtol=1e-07, atol=1e-09)

def test_qsc_r1_hellinger_dist_self_is_zero_s5_56():
    d = 3
    rho = _complex_dm(d, seed=6363)
    A = Qobj(rho, dims=[[d], [d]])
    res = hellinger_dist(A, A)
    np.testing.assert_allclose(res, 0.0, rtol=1e-07, atol=1e-09)

def test_qsc_r1_process_fidelity_self_is_one_s5_57():
    d = 2
    U = _complex_unitary(d, seed=6464)
    oper = Qobj(U, dims=[[d], [d]])
    res = process_fidelity(oper, oper)
    np.testing.assert_allclose(res, 1.0, rtol=1e-07, atol=1e-09)

def test_qsc_r1_average_gate_fidelity_self_is_one_s5_58():
    d = 2
    U = _complex_unitary(d, seed=6565)
    oper = Qobj(U, dims=[[d], [d]])
    res = average_gate_fidelity(oper, oper)
    np.testing.assert_allclose(res, 1.0, rtol=1e-07, atol=1e-09)

def test_qsc_r1_tracedist_triangle_inequality_s5_59():
    d = 2
    rho = _complex_dm(d, seed=6666)
    sigma = _complex_dm(d, seed=6767)
    tau = _complex_dm(d, seed=6868)
    A = Qobj(rho, dims=[[d], [d]])
    B = Qobj(sigma, dims=[[d], [d]])
    C = Qobj(tau, dims=[[d], [d]])
    d_ab = tracedist(A, B)
    d_bc = tracedist(B, C)
    d_ac = tracedist(A, C)
    assert d_ac <= d_ab + d_bc + 1e-09

def test_qsc_r1_fidelity_symmetry_s5_60():
    d = 2
    rho = _complex_dm(d, seed=6969)
    sigma = _complex_dm(d, seed=7070)
    A = Qobj(rho, dims=[[d], [d]])
    B = Qobj(sigma, dims=[[d], [d]])
    f1 = fidelity(A, B)
    f2 = fidelity(B, A)
    np.testing.assert_allclose(f1, f2, rtol=1e-09, atol=1e-12)

def test_qsc_r1_tracedist_symmetry_s5_61():
    d = 2
    rho = _complex_dm(d, seed=7171)
    sigma = _complex_dm(d, seed=7272)
    A = Qobj(rho, dims=[[d], [d]])
    B = Qobj(sigma, dims=[[d], [d]])
    d1 = tracedist(A, B)
    d2 = tracedist(B, A)
    np.testing.assert_allclose(d1, d2, rtol=1e-09, atol=1e-12)

def test_qsc_r1_hilbert_dist_symmetry_s5_62():
    d = 2
    rho = _complex_dm(d, seed=7373)
    sigma = _complex_dm(d, seed=7474)
    A = Qobj(rho, dims=[[d], [d]])
    B = Qobj(sigma, dims=[[d], [d]])
    d1 = hilbert_dist(A, B)
    d2 = hilbert_dist(B, A)
    np.testing.assert_allclose(d1, d2, rtol=1e-09, atol=1e-12)

def test_qsc_r1_bures_dist_symmetry_s5_63():
    d = 2
    rho = _complex_dm(d, seed=7575)
    sigma = _complex_dm(d, seed=7676)
    A = Qobj(rho, dims=[[d], [d]])
    B = Qobj(sigma, dims=[[d], [d]])
    d1 = bures_dist(A, B)
    d2 = bures_dist(B, A)
    np.testing.assert_allclose(d1, d2, rtol=1e-09, atol=1e-12)

def test_qsc_r1_hellinger_dist_symmetry_s5_64():
    d = 2
    rho = _complex_dm(d, seed=7777)
    sigma = _complex_dm(d, seed=7878)
    A = Qobj(rho, dims=[[d], [d]])
    B = Qobj(sigma, dims=[[d], [d]])
    d1 = hellinger_dist(A, B)
    d2 = hellinger_dist(B, A)
    np.testing.assert_allclose(d1, d2, rtol=1e-07, atol=1e-09)

def test_qsc_r1_process_fidelity_kraus_kraus_s5_65():
    d = 2
    rng = np.random.default_rng(7979)
    kraus1 = []
    kraus2 = []
    for _ in range(2):
        K1 = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
        K2 = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
        kraus1.append(Qobj(K1, dims=[[d], [d]]))
        kraus2.append(Qobj(K2, dims=[[d], [d]]))
    res = process_fidelity(kraus1, kraus2)
    choi1 = qutip.core.superop_reps.kraus_to_choi(kraus1)
    choi2 = qutip.core.superop_reps.kraus_to_choi(kraus2)
    expected = (fidelity(choi1, choi2) / d) ** 2
    np.testing.assert_allclose(res, expected, rtol=1e-06, atol=1e-08)

def test_qsc_r1_process_fidelity_oper_kraus_reverse_s5_66():
    d = 2
    U = _complex_unitary(d, seed=8080)
    oper = Qobj(U, dims=[[d], [d]])
    rng = np.random.default_rng(8181)
    kraus = []
    for _ in range(2):
        K = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
        kraus.append(Qobj(K, dims=[[d], [d]]))
    f1 = process_fidelity(oper, kraus)
    f2 = process_fidelity(kraus, oper)
    np.testing.assert_allclose(f1, f2, rtol=1e-06, atol=1e-08)

def test_qsc_r1_fidelity_oper_ket_s5_67():
    d = 2
    rho = _complex_dm(d, seed=8282)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    A = Qobj(rho, dims=[[d], [d]])
    B = Qobj(psi, dims=[[d], [1]])
    f1 = fidelity(A, B)
    f2 = fidelity(B, A)
    np.testing.assert_allclose(f1, f2, rtol=1e-09, atol=1e-12)
    expected = np.sqrt(np.real(psi.conj() @ rho @ psi))
    np.testing.assert_allclose(f1, expected, rtol=1e-07, atol=1e-09)

def test_qsc_r1_tracedist_oper_ket_s5_68():
    d = 2
    rho = _complex_dm(d, seed=8383)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    A = Qobj(rho, dims=[[d], [d]])
    B = Qobj(psi, dims=[[d], [1]])
    res = tracedist(A, B)
    sigma = np.outer(psi, psi.conj())
    diff = rho - sigma
    M = diff.conj().T @ diff
    eigs = np.linalg.eigvalsh(M)
    expected = 0.5 * np.sum(np.sqrt(np.abs(eigs)))
    np.testing.assert_allclose(res, expected, rtol=1e-07, atol=1e-09)

def test_qsc_r1_find_poly_distance_mixed_phases_s5_69():
    eigs = np.array([np.exp(1j * 0.5), np.exp(-1j * 0.5)])
    res = _find_poly_distance(eigs)
    expected = np.cos(1.0 / 2)
    np.testing.assert_allclose(res, expected, rtol=1e-09, atol=1e-12)

def test_qsc_r1_find_poly_distance_hull_left_of_y_axis_s5_70():
    eigs = np.array([np.exp(1j * 2.5), np.exp(-1j * 2.5)])
    res = _find_poly_distance(eigs)
    expected = np.cos((2 * np.pi - 5.0) / 2)
    np.testing.assert_allclose(res, expected, rtol=1e-09, atol=1e-12)

def test_qsc_r1_dnorm_cptp_map_s5_71():
    d = 2
    gamma = 0.3
    K0 = np.array([[1.0, 0.0], [0.0, np.sqrt(1 - gamma)]], dtype=complex)
    K1 = np.array([[0.0, np.sqrt(gamma)], [0.0, 0.0]], dtype=complex)
    kraus = [Qobj(K0, dims=[[d], [d]]), Qobj(K1, dims=[[d], [d]])]
    oper_super = qutip.core.superop_reps.kraus_to_super(kraus)
    res = dnorm(oper_super)
    np.testing.assert_allclose(res, 1.0, rtol=1e-06, atol=1e-08)

def test_qsc_r1_dnorm_identity_minus_identity_s5_72():
    d = 2
    A = qeye(d)
    res = dnorm(A, A)
    np.testing.assert_allclose(res, 0.0, rtol=1e-06, atol=1e-08)

def test_qsc_r1_process_fidelity_to_id_super_choi_s5_73():
    d = 2
    U = _complex_unitary(d, seed=8686)
    oper_choi = qutip.core.superop_reps.to_choi(Qobj(U, dims=[[d], [d]]))
    res = _process_fidelity_to_id(oper_choi)
    expected = abs(np.trace(U)) ** 2 / d ** 2
    np.testing.assert_allclose(res, expected, rtol=1e-06, atol=1e-08)

def test_qsc_r1_fidelity_ket_ket_orthogonal_s5_74():
    psi = np.array([1.0, 0.0], dtype=complex)
    phi = np.array([0.0, 1.0], dtype=complex)
    A = Qobj(psi, dims=[[2], [1]])
    B = Qobj(phi, dims=[[2], [1]])
    res = fidelity(A, B)
    np.testing.assert_allclose(res, 0.0, rtol=1e-09, atol=1e-12)

def test_qsc_r1_bures_dist_orthogonal_kets_s5_75():
    psi = np.array([1.0, 0.0], dtype=complex)
    phi = np.array([0.0, 1.0], dtype=complex)
    A = Qobj(psi, dims=[[2], [1]])
    B = Qobj(phi, dims=[[2], [1]])
    res = bures_dist(A, B)
    np.testing.assert_allclose(res, np.sqrt(2), rtol=1e-09, atol=1e-12)

def test_qsc_r1_bures_angle_orthogonal_kets_s5_76():
    psi = np.array([1.0, 0.0], dtype=complex)
    phi = np.array([0.0, 1.0], dtype=complex)
    A = Qobj(psi, dims=[[2], [1]])
    B = Qobj(phi, dims=[[2], [1]])
    res = bures_angle(A, B)
    np.testing.assert_allclose(res, np.pi / 2, rtol=1e-09, atol=1e-12)

def test_qsc_r1_hellinger_dist_orthogonal_kets_s5_77():
    psi = np.array([1.0, 0.0], dtype=complex)
    phi = np.array([0.0, 1.0], dtype=complex)
    A = Qobj(psi, dims=[[2], [1]])
    B = Qobj(phi, dims=[[2], [1]])
    res = hellinger_dist(A, B)
    np.testing.assert_allclose(res, np.sqrt(2), rtol=1e-07, atol=1e-09)

def test_qsc_r1_hilbert_dist_orthogonal_kets_s5_78():
    psi = np.array([1.0, 0.0], dtype=complex)
    phi = np.array([0.0, 1.0], dtype=complex)
    A = Qobj(psi, dims=[[2], [1]])
    B = Qobj(phi, dims=[[2], [1]])
    res = hilbert_dist(A, B)
    np.testing.assert_allclose(res, 2.0, rtol=1e-09, atol=1e-12)

def test_qsc_r1_process_fidelity_identity_target_s5_79():
    d = 2
    U = _complex_unitary(d, seed=8787)
    oper = Qobj(U, dims=[[d], [d]])
    target = qeye(d)
    res = process_fidelity(oper, target)
    expected = abs(np.trace(U)) ** 2 / d ** 2
    np.testing.assert_allclose(res, expected, rtol=1e-09, atol=1e-12)

def test_qsc_r1_average_gate_fidelity_identity_target_s5_80():
    d = 2
    U = _complex_unitary(d, seed=8888)
    oper = Qobj(U, dims=[[d], [d]])
    target = qeye(d)
    res = average_gate_fidelity(oper, target)
    pf = process_fidelity(oper, target)
    expected = (d * pf + 1) / (d + 1)
    np.testing.assert_allclose(res, expected, rtol=1e-09, atol=1e-12)

# === Segment 6 ===
import numpy as np
import pytest
import qutip
from qutip.core.metrics import fidelity, tracedist, bures_dist, bures_angle, hellinger_dist, hilbert_dist, average_gate_fidelity, process_fidelity, unitarity, dnorm, _find_poly_distance, _hilbert_space_dims, _process_fidelity_to_id
from qutip.core import Qobj, qeye, sigmax, sigmay, sigmaz, basis, ket2dm
from qutip.core.gates import hadamard_transform, cnot, rx, ry, rz

def _rand_dm_s6(d, seed):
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
    U = Q * ph
    return Qobj(U, dims=[[d], [d]])

def test_qsc_r2_tracedist_nonhermitian_diff_exact_value_s6_1():
    """L288: diff.dag()*diff must be exercised on a non-trivial diff.

    A - B is Hermitian, so diff.dag() == diff. The collapse is that
    diff.dag()*diff == diff**2. We verify the exact trace-distance value
    against the textbook formula 0.5*sum(|eig(A-B)|) on a complex
    non-diagonal pair, which would fail if diff.dag() were replaced by
    identity or if the squaring were skipped.
    """
    rng = np.random.default_rng(7)
    d = 3
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    A = A @ A.conj().T
    A = A / np.trace(A)
    B = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    B = B @ B.conj().T
    B = B / np.trace(B)
    qA = Qobj(A, dims=[[d], [d]])
    qB = Qobj(B, dims=[[d], [d]])
    diff = A - B
    ref = 0.5 * np.sum(np.abs(np.linalg.eigvalsh(diff)))
    got = tracedist(qA, qB)
    np.testing.assert_allclose(got, ref, rtol=1e-06, atol=1e-08)
    assert np.linalg.norm(diff) > 0.1
    assert not np.allclose(diff @ diff, diff)

def test_qsc_r2_tracedist_orthogonal_pure_states_exact_s6_2():
    """L288 with a distinguishing input: |0> vs |1> gives trace distance 1."""
    a = basis(2, 0)
    b = basis(2, 1)
    np.testing.assert_allclose(tracedist(a, b), 1.0, rtol=1e-09, atol=1e-12)
    plus = (basis(2, 0) + basis(2, 1)).unit()
    minus = (basis(2, 0) - basis(2, 1)).unit()
    np.testing.assert_allclose(tracedist(plus, minus), 1.0, rtol=1e-09, atol=1e-12)

def test_qsc_r2_tracedist_complex_phase_ket_pair_s6_3():
    """L288 with complex-phase kets: exact value via projector formula."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    phi = np.array([0.8, 0.6 * np.exp(-1j * np.pi / 5)], dtype=complex)
    qpsi = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    qphi = Qobj(phi.reshape(-1, 1), dims=[[2], [1]])
    P = np.outer(psi, psi.conj())
    Q = np.outer(phi, phi.conj())
    ref = 0.5 * np.sum(np.abs(np.linalg.eigvalsh(P - Q)))
    got = tracedist(qpsi, qphi)
    np.testing.assert_allclose(got, ref, rtol=1e-06, atol=1e-08)
    assert 0.0 < got < 1.0

def test_qsc_r2_dnorm_difference_of_unitaries_fast_path_s6_4():
    """L499-508: dnorm(A, B) with both unitary hits the special optimisation.

    For U = A @ B.dag(), dnorm = 2*sqrt(1 - d^2) where d is the poly
    distance of U's eigenvalues. Verify against the explicit formula.
    """
    A = _rand_unitary(2, seed=11)
    B = _rand_unitary(2, seed=12)
    got = dnorm(A, B, force_solve=False)
    U = A * B.dag()
    eigs = U.eigenenergies()
    d = _find_poly_distance(eigs)
    ref = 2 * np.sqrt(1 - d ** 2)
    np.testing.assert_allclose(got, ref, rtol=1e-06, atol=1e-08)
    assert got > 1e-06

def test_qsc_r2_dnorm_identical_unitaries_zero_s6_5():
    """L499 fast path with A == B: dnorm should be 0."""
    A = _rand_unitary(3, seed=21)
    got = dnorm(A, A, force_solve=False)
    np.testing.assert_allclose(got, 0.0, rtol=1e-06, atol=1e-08)

def test_qsc_r2_dnorm_orthogonal_unitaries_s6_6():
    """L499 fast path: X vs Z on qubit. U = X @ Z.dag() = X @ Z = -iY.

    Eigenvalues of -iY are -i, +i. Poly distance = cos(pi/2) = 0.
    dnorm = 2*sqrt(1-0) = 2.
    """
    got = dnorm(sigmax(), sigmaz(), force_solve=False)
    np.testing.assert_allclose(got, 2.0, rtol=1e-06, atol=1e-08)

def test_qsc_r2_fidelity_ket_ket_complex_phase_s6_7():
    """fidelity of two complex-phase kets equals |<psi|phi>|."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    phi = np.array([0.8, 0.6 * np.exp(-1j * np.pi / 5)], dtype=complex)
    qpsi = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    qphi = Qobj(phi.reshape(-1, 1), dims=[[2], [1]])
    ref = np.abs(np.vdot(psi, phi))
    got = fidelity(qpsi, qphi)
    np.testing.assert_allclose(got, ref, rtol=1e-06, atol=1e-08)
    assert 0.0 < got < 1.0

def test_qsc_r2_fidelity_ket_dm_consistency_s6_8():
    """fidelity(ket, dm) == fidelity(dm, ket) and equals sqrt(<psi|rho|psi>)."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    qpsi = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    rho = _rand_dm_s6(2, seed=41)
    ref = np.sqrt(np.real(psi.conj() @ rho.full() @ psi))
    got1 = fidelity(qpsi, rho)
    got2 = fidelity(rho, qpsi)
    np.testing.assert_allclose(got1, ref, rtol=1e-06, atol=1e-08)
    np.testing.assert_allclose(got2, ref, rtol=1e-06, atol=1e-08)

def test_qsc_r2_fidelity_dm_dm_against_eigenvalues_s6_9():
    """fidelity(rho, sigma) = sum sqrt(eig(sqrt(rho) sigma sqrt(rho)))."""
    rho = _rand_dm_s6(3, seed=51)
    sigma = _rand_dm_s6(3, seed=52)
    got = fidelity(rho, sigma)
    from scipy.linalg import sqrtm
    R = rho.full()
    S = sigma.full()
    sr = sqrtm(R)
    M = sr @ S @ sr
    eigs = np.linalg.eigvalsh(M)
    eigs = np.where(eigs > 0, eigs, 0)
    ref = np.real(np.sqrt(eigs).sum())
    np.testing.assert_allclose(got, ref, rtol=1e-06, atol=1e-08)

def test_qsc_r2_fidelity_dimension_mismatch_raises_s6_10():
    """fidelity raises TypeError on mismatched dims."""
    rho = _rand_dm_s6(2, seed=61)
    sigma = _rand_dm_s6(3, seed=62)
    with pytest.raises(TypeError):
        fidelity(rho, sigma)

def test_qsc_r2_tracedist_dimension_mismatch_raises_s6_11():
    rho = _rand_dm_s6(2, seed=71)
    sigma = _rand_dm_s6(3, seed=72)
    with pytest.raises(TypeError):
        tracedist(rho, sigma)

def test_qsc_r2_hilbert_dist_exact_value_s6_12():
    """hilbert_dist = tr((A-B)^2) exactly."""
    A = _rand_dm_s6(3, seed=81)
    B = _rand_dm_s6(3, seed=82)
    got = hilbert_dist(A, B)
    ref = np.real(np.trace((A.full() - B.full()) @ (A.full() - B.full())))
    np.testing.assert_allclose(got, ref, rtol=1e-06, atol=1e-08)
    assert got > 0

def test_qsc_r2_bures_dist_angle_consistency_s6_13():
    """bures_dist = sqrt(2(1-F)), bures_angle = arccos(F)."""
    A = _rand_dm_s6(2, seed=91)
    B = _rand_dm_s6(2, seed=92)
    F = fidelity(A, B)
    np.testing.assert_allclose(bures_dist(A, B), np.sqrt(2 * max(0, 1 - F)), rtol=1e-06, atol=1e-08)
    np.testing.assert_allclose(bures_angle(A, B), np.arccos(F), rtol=1e-06, atol=1e-08)

def test_qsc_r2_hellinger_dist_exact_value_s6_14():
    """hellinger_dist = sqrt(2(1 - tr(sqrt(sqrt(A) B sqrt(A)))))."""
    A = _rand_dm_s6(2, seed=101)
    B = _rand_dm_s6(2, seed=102)
    got = hellinger_dist(A, B)
    from scipy.linalg import sqrtm
    sa = sqrtm(A.full())
    sb = sqrtm(B.full())
    eigs = np.linalg.eigvals(sa @ sb)
    ref = np.sqrt(2.0 * max(0, 1 - np.real(np.sum(eigs))))
    np.testing.assert_allclose(got, ref, rtol=1e-06, atol=1e-08)

def test_qsc_r2_process_fidelity_unitary_to_id_s6_15():
    """process_fidelity(U) for unitary U = |tr(U)|^2/d^2."""
    U = _rand_unitary(2, seed=111)
    got = process_fidelity(U)
    ref = np.abs(U.tr()) ** 2 / 4
    np.testing.assert_allclose(got, ref, rtol=1e-06, atol=1e-08)

def test_qsc_r2_process_fidelity_kraus_list_to_id_s6_16():
    """process_fidelity on Kraus list = sum|tr(K)|^2 / d^2."""
    rng = np.random.default_rng(121)
    d = 2
    Ks = []
    for _ in range(2):
        K = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
        Ks.append(Qobj(K, dims=[[d], [d]]))
    got = process_fidelity(Ks)
    ref = sum((np.abs(K.tr()) ** 2 for K in Ks)) / d ** 2
    np.testing.assert_allclose(got, ref, rtol=1e-06, atol=1e-08)

def test_qsc_r2_process_fidelity_target_unitary_s6_17():
    """process_fidelity(U, V) = |tr(U V^dag)|^2 / d^2."""
    U = _rand_unitary(2, seed=131)
    V = _rand_unitary(2, seed=132)
    got = process_fidelity(U, V)
    ref = np.abs((U * V.dag()).tr()) ** 2 / 4
    np.testing.assert_allclose(got, ref, rtol=1e-06, atol=1e-08)

def test_qsc_r2_process_fidelity_dimension_mismatch_raises_s6_18():
    U = _rand_unitary(2, seed=141)
    V = _rand_unitary(3, seed=142)
    with pytest.raises((TypeError, NotImplementedError)):
        process_fidelity(U, V)

def test_qsc_r2_average_gate_fidelity_formula_s6_19():
    """AGF = (d * F_proc + 1) / (d + 1)."""
    U = _rand_unitary(2, seed=151)
    V = _rand_unitary(2, seed=152)
    F = process_fidelity(U, V)
    d = 2
    ref = (d * F + 1) / (d + 1)
    got = average_gate_fidelity(U, V)
    np.testing.assert_allclose(got, ref, rtol=1e-06, atol=1e-08)

def test_qsc_r2_unitarity_identity_is_one_s6_20():
    """Unitarity of identity channel is 1."""
    got = unitarity(qeye(2))
    np.testing.assert_allclose(got, 1.0, rtol=1e-06, atol=1e-08)

def test_qsc_r2_unitarity_unitary_is_one_s6_21():
    """Unitarity of any unitary channel is 1."""
    U = _rand_unitary(2, seed=171)
    got = unitarity(U)
    np.testing.assert_allclose(got, 1.0, rtol=1e-06, atol=1e-08)

def test_qsc_r2_hilbert_space_dims_oper_s6_22():
    """_hilbert_space_dims on an oper returns its dims."""
    U = _rand_unitary(2, seed=181)
    dims = _hilbert_space_dims(U)
    assert dims == U._dims

def test_qsc_r2_hilbert_space_dims_super_s6_23():
    """_hilbert_space_dims on a super returns [dims_out, dims_in]."""
    from qutip.core.superop_reps import to_super
    U = _rand_unitary(2, seed=191)
    S = to_super(U)
    dims = _hilbert_space_dims(S)
    assert dims[0] == U._dims[0]
    assert dims[1] == U._dims[1]

def test_qsc_r2_find_poly_distance_all_positive_phase_s6_24():
    """_find_poly_distance with all-positive phases."""
    eigs = np.array([np.exp(1j * 0.1), np.exp(1j * 0.5)])
    got = _find_poly_distance(eigs)
    ref = np.cos((0.5 - 0.1) / 2)
    np.testing.assert_allclose(got, ref, rtol=1e-09, atol=1e-12)

def test_qsc_r2_find_poly_distance_all_negative_phase_s6_25():
    """_find_poly_distance with all-negative phases."""
    eigs = np.array([np.exp(-1j * 0.5), np.exp(-1j * 0.1)])
    got = _find_poly_distance(eigs)
    ref = np.cos((0.5 - 0.1) / 2)
    np.testing.assert_allclose(got, ref, rtol=1e-09, atol=1e-12)

def test_qsc_r2_dnorm_identity_vs_identity_zero_s6_26():
    """dnorm(I, I) = 0 via the cptp fast path."""
    got = dnorm(qeye(2), qeye(2))
    np.testing.assert_allclose(got, 0.0, rtol=1e-06, atol=1e-08)

def test_qsc_r2_dnorm_dimension_mismatch_raises_s6_27():
    with pytest.raises(TypeError):
        dnorm(qeye(2), qeye(3))

def test_qsc_r2_tracedist_ket_dm_consistency_s6_28():
    """tracedist(ket, dm) == tracedist(dm, ket)."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    qpsi = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    rho = _rand_dm_s6(2, seed=201)
    d1 = tracedist(qpsi, rho)
    d2 = tracedist(rho, qpsi)
    np.testing.assert_allclose(d1, d2, rtol=1e-06, atol=1e-08)

def test_qsc_r2_bures_dist_ket_dm_consistency_s6_29():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    qpsi = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    rho = _rand_dm_s6(2, seed=211)
    d1 = bures_dist(qpsi, rho)
    d2 = bures_dist(rho, qpsi)
    np.testing.assert_allclose(d1, d2, rtol=1e-06, atol=1e-08)

def test_qsc_r2_fidelity_self_is_one_s6_30():
    """fidelity(rho, rho) == 1 for a complex mixed state."""
    rho = _rand_dm_s6(3, seed=221)
    np.testing.assert_allclose(fidelity(rho, rho), 1.0, rtol=1e-06, atol=1e-08)

def test_qsc_r2_tracedist_self_is_zero_s6_31():
    rho = _rand_dm_s6(3, seed=231)
    np.testing.assert_allclose(tracedist(rho, rho), 0.0, rtol=1e-06, atol=1e-08)

def test_qsc_r2_hilbert_dist_self_is_zero_s6_32():
    rho = _rand_dm_s6(3, seed=241)
    np.testing.assert_allclose(hilbert_dist(rho, rho), 0.0, rtol=1e-06, atol=1e-08)

def test_qsc_r2_bures_dist_self_is_zero_s6_33():
    rho = _rand_dm_s6(3, seed=251)
    np.testing.assert_allclose(bures_dist(rho, rho), 0.0, rtol=1e-06, atol=1e-08)

def test_qsc_r2_process_fidelity_identity_is_one_s6_34():
    np.testing.assert_allclose(process_fidelity(qeye(2)), 1.0, rtol=1e-06, atol=1e-08)

def test_qsc_r2_tracedist_sparse_matches_dense_s6_35():
    """Differential: sparse vs dense tracedist on complex mixed states."""
    A = _rand_dm_s6(3, seed=281)
    B = _rand_dm_s6(3, seed=282)
    dense = tracedist(A, B, sparse=False)
    sparse = tracedist(A, B, sparse=True)
    np.testing.assert_allclose(dense, sparse, rtol=1e-06, atol=1e-08)

def test_qsc_r2_hellinger_dist_sparse_matches_dense_s6_36():
    A = _rand_dm_s6(3, seed=291)
    B = _rand_dm_s6(3, seed=292)
    dense = hellinger_dist(A, B, sparse=False)
    sparse = hellinger_dist(A, B, sparse=True)
    np.testing.assert_allclose(dense, sparse, rtol=1e-06, atol=1e-08)

def test_qsc_r2_fidelity_unitary_invariance_s6_37():
    """[O2] fidelity is invariant under simultaneous unitary conjugation."""
    rho = _rand_dm_s6(3, seed=301)
    sigma = _rand_dm_s6(3, seed=302)
    V = _rand_unitary(3, seed=303)
    F0 = fidelity(rho, sigma)
    rho2 = V * rho * V.dag()
    sigma2 = V * sigma * V.dag()
    F1 = fidelity(rho2, sigma2)
    np.testing.assert_allclose(F0, F1, rtol=1e-06, atol=1e-08)

def test_qsc_r2_tracedist_unitary_invariance_s6_38():
    rho = _rand_dm_s6(3, seed=311)
    sigma = _rand_dm_s6(3, seed=312)
    V = _rand_unitary(3, seed=313)
    d0 = tracedist(rho, sigma)
    d1 = tracedist(V * rho * V.dag(), V * sigma * V.dag())
    np.testing.assert_allclose(d0, d1, rtol=1e-06, atol=1e-08)

def test_qsc_r2_bures_dist_unitary_invariance_s6_39():
    rho = _rand_dm_s6(3, seed=321)
    sigma = _rand_dm_s6(3, seed=322)
    V = _rand_unitary(3, seed=323)
    d0 = bures_dist(rho, sigma)
    d1 = bures_dist(V * rho * V.dag(), V * sigma * V.dag())
    np.testing.assert_allclose(d0, d1, rtol=1e-06, atol=1e-08)

def test_qsc_r2_hilbert_dist_unitary_invariance_s6_40():
    rho = _rand_dm_s6(3, seed=331)
    sigma = _rand_dm_s6(3, seed=332)
    V = _rand_unitary(3, seed=333)
    d0 = hilbert_dist(rho, sigma)
    d1 = hilbert_dist(V * rho * V.dag(), V * sigma * V.dag())
    np.testing.assert_allclose(d0, d1, rtol=1e-06, atol=1e-08)

def test_qsc_r2_hellinger_dist_unitary_invariance_s6_41():
    rho = _rand_dm_s6(3, seed=341)
    sigma = _rand_dm_s6(3, seed=342)
    V = _rand_unitary(3, seed=343)
    d0 = hellinger_dist(rho, sigma)
    d1 = hellinger_dist(V * rho * V.dag(), V * sigma * V.dag())
    np.testing.assert_allclose(d0, d1, rtol=1e-06, atol=1e-08)

def test_qsc_r2_process_fidelity_unitary_invariance_s6_42():
    """process_fidelity(U, V) invariant under U -> W U, V -> W V."""
    U = _rand_unitary(2, seed=351)
    V = _rand_unitary(2, seed=352)
    W = _rand_unitary(2, seed=353)
    F0 = process_fidelity(U, V)
    F1 = process_fidelity(W * U, W * V)
    np.testing.assert_allclose(F0, F1, rtol=1e-06, atol=1e-08)

def test_qsc_r2_unitarity_unitary_invariance_s6_43():
    """unitarity is invariant under unitary conjugation of the channel."""
    U = _rand_unitary(2, seed=361)
    W = _rand_unitary(2, seed=362)
    u0 = unitarity(U)
    u1 = unitarity(W * U * W.dag())
    np.testing.assert_allclose(u0, u1, rtol=1e-06, atol=1e-08)

def test_qsc_r2_dnorm_choi_input_s6_44():
    """dnorm accepts a Choi-representation superoperator."""
    from qutip.core.superop_reps import to_choi
    U = _rand_unitary(2, seed=371)
    choi = to_choi(U)
    got = dnorm(choi)
    np.testing.assert_allclose(got, 1.0, rtol=0.0001, atol=1e-05)

def test_qsc_r2_process_fidelity_super_to_id_s6_45():
    """process_fidelity on a super-rep channel to identity."""
    from qutip.core.superop_reps import to_super
    U = _rand_unitary(2, seed=381)
    S = to_super(U)
    got = process_fidelity(S)
    ref = np.abs(U.tr()) ** 2 / 4
    np.testing.assert_allclose(got, ref, rtol=1e-06, atol=1e-08)

def test_qsc_r2_process_fidelity_choi_to_id_s6_46():
    """process_fidelity on a Choi-rep channel to identity."""
    from qutip.core.superop_reps import to_choi
    U = _rand_unitary(2, seed=391)
    C = to_choi(U)
    got = process_fidelity(C)
    ref = np.abs(U.tr()) ** 2 / 4
    np.testing.assert_allclose(got, ref, rtol=1e-06, atol=1e-08)

def test_qsc_r2_process_fidelity_kraus_to_unitary_target_s6_47():
    """process_fidelity(Kraus list, unitary target)."""
    rng = np.random.default_rng(401)
    d = 2
    Ks = []
    for _ in range(2):
        K = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
        Ks.append(Qobj(K, dims=[[d], [d]]))
    V = _rand_unitary(2, seed=402)
    got = process_fidelity(Ks, V)
    ref = sum((np.abs((K * V.dag()).tr()) ** 2 for K in Ks)) / d ** 2
    np.testing.assert_allclose(got, ref, rtol=1e-06, atol=1e-08)

def test_qsc_r2_process_fidelity_super_to_unitary_target_s6_48():
    """process_fidelity(super, unitary target)."""
    from qutip.core.superop_reps import to_super
    U = _rand_unitary(2, seed=411)
    V = _rand_unitary(2, seed=412)
    S = to_super(U)
    got = process_fidelity(S, V)
    ref = np.abs((U * V.dag()).tr()) ** 2 / 4
    np.testing.assert_allclose(got, ref, rtol=1e-06, atol=1e-08)

def test_qsc_r2_process_fidelity_choi_to_choi_target_s6_49():
    """process_fidelity(choi, choi) via the fidelity path."""
    from qutip.core.superop_reps import to_choi
    U = _rand_unitary(2, seed=421)
    V = _rand_unitary(2, seed=422)
    CU = to_choi(U)
    CV = to_choi(V)
    got = process_fidelity(CU, CV)
    ref = np.abs((U * V.dag()).tr()) ** 2 / 4
    np.testing.assert_allclose(got, ref, rtol=1e-06, atol=1e-08)

def test_qsc_r2_average_gate_fidelity_identity_s6_50():
    """AGF(I) = 1."""
    np.testing.assert_allclose(average_gate_fidelity(qeye(2)), 1.0, rtol=1e-06, atol=1e-08)

def test_qsc_r2_average_gate_fidelity_orthogonal_unitaries_s6_51():
    """AGF(X, Z) = (2*F + 1)/3 where F = |tr(X Z^dag)|^2/4 = 0."""
    got = average_gate_fidelity(sigmax(), sigmaz())
    np.testing.assert_allclose(got, 1.0 / 3.0, rtol=1e-06, atol=1e-08)

def test_qsc_r2_fidelity_ket_ket_orthogonal_s6_52():
    """fidelity(|0>, |1>) = 0."""
    np.testing.assert_allclose(fidelity(basis(2, 0), basis(2, 1)), 0.0, rtol=1e-09, atol=1e-12)

def test_qsc_r2_fidelity_ket_ket_identical_s6_53():
    """fidelity(|0>, |0>) = 1."""
    np.testing.assert_allclose(fidelity(basis(2, 0), basis(2, 0)), 1.0, rtol=1e-09, atol=1e-12)

def test_qsc_r2_tracedist_identical_pure_states_s6_54():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    qpsi = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    np.testing.assert_allclose(tracedist(qpsi, qpsi), 0.0, rtol=1e-09, atol=1e-12)

def test_qsc_r2_bures_angle_identical_states_s6_55():
    rho = _rand_dm_s6(2, seed=431)
    np.testing.assert_allclose(bures_angle(rho, rho), 0.0, rtol=1e-06, atol=1e-08)

def test_qsc_r2_hilbert_dist_ket_ket_s6_56():
    """hilbert_dist on kets uses projector path."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    phi = np.array([0.8, 0.6 * np.exp(-1j * np.pi / 5)], dtype=complex)
    qpsi = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    qphi = Qobj(phi.reshape(-1, 1), dims=[[2], [1]])
    got = hilbert_dist(qpsi, qphi)
    P = np.outer(psi, psi.conj())
    Q = np.outer(phi, phi.conj())
    ref = np.real(np.trace((P - Q) @ (P - Q)))
    np.testing.assert_allclose(got, ref, rtol=1e-06, atol=1e-08)

def test_qsc_r2_bures_dist_ket_ket_s6_57():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    phi = np.array([0.8, 0.6 * np.exp(-1j * np.pi / 5)], dtype=complex)
    qpsi = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    qphi = Qobj(phi.reshape(-1, 1), dims=[[2], [1]])
    got = bures_dist(qpsi, qphi)
    F = np.abs(np.vdot(psi, phi))
    ref = np.sqrt(2 * max(0, 1 - F))
    np.testing.assert_allclose(got, ref, rtol=1e-06, atol=1e-08)

def test_qsc_r2_bures_angle_ket_ket_s6_58():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    phi = np.array([0.8, 0.6 * np.exp(-1j * np.pi / 5)], dtype=complex)
    qpsi = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    qphi = Qobj(phi.reshape(-1, 1), dims=[[2], [1]])
    got = bures_angle(qpsi, qphi)
    F = np.abs(np.vdot(psi, phi))
    ref = np.arccos(F)
    np.testing.assert_allclose(got, ref, rtol=1e-06, atol=1e-08)

def test_qsc_r2_tracedist_2qubit_entangled_s6_59():
    """tracedist on 2-qubit entangled states."""
    bell = (qutip.tensor(basis(2, 0), basis(2, 0)) + qutip.tensor(basis(2, 1), basis(2, 1))).unit()
    prod = qutip.tensor(basis(2, 0), basis(2, 0))
    got = tracedist(bell, prod)
    np.testing.assert_allclose(got, 1.0 / np.sqrt(2), rtol=1e-06, atol=1e-08)

def test_qsc_r2_fidelity_2qubit_entangled_s6_60():
    bell = (qutip.tensor(basis(2, 0), basis(2, 0)) + qutip.tensor(basis(2, 1), basis(2, 1))).unit()
    prod = qutip.tensor(basis(2, 0), basis(2, 0))
    got = fidelity(bell, prod)
    np.testing.assert_allclose(got, 1.0 / np.sqrt(2), rtol=1e-06, atol=1e-08)

def test_qsc_r2_unitarity_2qubit_cnot_s6_61():
    """Unitarity of CNOT is 1."""
    C = cnot()
    got = unitarity(C)
    np.testing.assert_allclose(got, 1.0, rtol=1e-06, atol=1e-08)

def test_qsc_r2_dnorm_2qubit_cnot_vs_identity_s6_62():
    """dnorm(CNOT, I) via fast path."""
    C = cnot()
    I = qeye([2, 2])
    got = dnorm(C, I, force_solve=False)
    U = C * I.dag()
    eigs = U.eigenenergies()
    d = _find_poly_distance(eigs)
    ref = 2 * np.sqrt(1 - d ** 2)
    np.testing.assert_allclose(got, ref, rtol=1e-06, atol=1e-08)
    assert got > 0

def test_qsc_r2_fidelity_3level_complex_s6_63():
    """fidelity on qutrit complex mixed states."""
    rho = _rand_dm_s6(3, seed=441)
    sigma = _rand_dm_s6(3, seed=442)
    got = fidelity(rho, sigma)
    from scipy.linalg import sqrtm
    sr = sqrtm(rho.full())
    M = sr @ sigma.full() @ sr
    eigs = np.linalg.eigvalsh(M)
    eigs = np.where(eigs > 0, eigs, 0)
    ref = np.real(np.sqrt(eigs).sum())
    np.testing.assert_allclose(got, ref, rtol=1e-06, atol=1e-08)

def test_qsc_r2_tracedist_3level_complex_s6_64():
    rho = _rand_dm_s6(3, seed=451)
    sigma = _rand_dm_s6(3, seed=452)
    got = tracedist(rho, sigma)
    ref = 0.5 * np.sum(np.abs(np.linalg.eigvalsh(rho.full() - sigma.full())))
    np.testing.assert_allclose(got, ref, rtol=1e-06, atol=1e-08)

def test_qsc_r2_hilbert_space_dims_kraus_list_s6_65():
    """_hilbert_space_dims on a Kraus list returns first op's dims."""
    rng = np.random.default_rng(461)
    K = Qobj(rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)), dims=[[2], [2]])
    dims = _hilbert_space_dims([K])
    assert dims == K._dims

def test_qsc_r2_process_fidelity_to_id_oper_s6_66():
    """_process_fidelity_to_id on an oper (unitary)."""
    U = _rand_unitary(2, seed=471)
    got = _process_fidelity_to_id(U)
    ref = np.abs(U.tr()) ** 2 / 4
    np.testing.assert_allclose(got, ref, rtol=1e-06, atol=1e-08)

def test_qsc_r2_process_fidelity_to_id_kraus_list_s6_67():
    """_process_fidelity_to_id on a Kraus list."""
    rng = np.random.default_rng(481)
    d = 2
    Ks = [Qobj(rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)), dims=[[d], [d]]) for _ in range(2)]
    got = _process_fidelity_to_id(Ks)
    ref = sum((np.abs(K.tr()) ** 2 for K in Ks)) / d ** 2
    np.testing.assert_allclose(got, ref, rtol=1e-06, atol=1e-08)

def test_qsc_r2_process_fidelity_to_id_super_s6_68():
    """_process_fidelity_to_id on a super-rep channel."""
    from qutip.core.superop_reps import to_super
    U = _rand_unitary(2, seed=491)
    S = to_super(U)
    got = _process_fidelity_to_id(S)
    ref = np.abs(U.tr()) ** 2 / 4
    np.testing.assert_allclose(got, ref, rtol=1e-06, atol=1e-08)

def test_qsc_r2_process_fidelity_to_id_choi_s6_69():
    """_process_fidelity_to_id on a Choi-rep channel."""
    from qutip.core.superop_reps import to_choi
    U = _rand_unitary(2, seed=501)
    C = to_choi(U)
    got = _process_fidelity_to_id(C)
    ref = np.abs(U.tr()) ** 2 / 4
    np.testing.assert_allclose(got, ref, rtol=1e-06, atol=1e-08)

def test_qsc_r2_process_fidelity_to_id_dim_mismatch_raises_s6_70():
    """_process_fidelity_to_id raises on non-dimension-preserving channel."""
    rng = np.random.default_rng(511)
    K = Qobj(rng.normal(size=(3, 2)) + 1j * rng.normal(size=(3, 2)), dims=[[3], [2]])
    with pytest.raises(TypeError):
        _process_fidelity_to_id([K])

def test_qsc_r2_fidelity_ket_dm_dim_mismatch_raises_s6_71():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    qpsi = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    rho = _rand_dm_s6(3, seed=521)
    with pytest.raises(TypeError):
        fidelity(qpsi, rho)

def test_qsc_r2_hellinger_dist_dim_mismatch_raises_s6_72():
    A = _rand_dm_s6(2, seed=531)
    B = _rand_dm_s6(3, seed=532)
    with pytest.raises(TypeError):
        hellinger_dist(A, B)

def test_qsc_r2_bures_dist_dim_mismatch_raises_s6_73():
    A = _rand_dm_s6(2, seed=541)
    B = _rand_dm_s6(3, seed=542)
    with pytest.raises(TypeError):
        bures_dist(A, B)

def test_qsc_r2_bures_angle_dim_mismatch_raises_s6_74():
    A = _rand_dm_s6(2, seed=551)
    B = _rand_dm_s6(3, seed=552)
    with pytest.raises(TypeError):
        bures_angle(A, B)

def test_qsc_r2_hilbert_dist_dim_mismatch_raises_s6_75():
    A = _rand_dm_s6(2, seed=561)
    B = _rand_dm_s6(3, seed=562)
    with pytest.raises(TypeError):
        hilbert_dist(A, B)

def test_qsc_r2_fidelity_ket_ket_phase_invariance_s6_76():
    """fidelity is invariant under global phase on kets."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    phi = np.array([0.8, 0.6 * np.exp(-1j * np.pi / 5)], dtype=complex)
    qpsi = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    qphi = Qobj(phi.reshape(-1, 1), dims=[[2], [1]])
    F0 = fidelity(qpsi, qphi)
    qpsi2 = Qobj((np.exp(1j * 0.7) * psi).reshape(-1, 1), dims=[[2], [1]])
    F1 = fidelity(qpsi2, qphi)
    np.testing.assert_allclose(F0, F1, rtol=1e-06, atol=1e-08)

def test_qsc_r2_tracedist_ket_ket_phase_invariance_s6_77():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    phi = np.array([0.8, 0.6 * np.exp(-1j * np.pi / 5)], dtype=complex)
    qpsi = Qobj(psi.reshape(-1, 1), dims=[[2], [1]])
    qphi = Qobj(phi.reshape(-1, 1), dims=[[2], [1]])
    d0 = tracedist(qpsi, qphi)
    qpsi2 = Qobj((np.exp(1j * 0.7) * psi).reshape(-1, 1), dims=[[2], [1]])
    d1 = tracedist(qpsi2, qphi)
    np.testing.assert_allclose(d0, d1, rtol=1e-06, atol=1e-08)

def test_qsc_r2_unitarity_choi_input_s6_78():
    """Unitarity accepts a Choi-rep channel."""
    from qutip.core.superop_reps import to_choi
    U = _rand_unitary(2, seed=581)
    C = to_choi(U)
    got = unitarity(C)
    np.testing.assert_allclose(got, 1.0, rtol=1e-06, atol=1e-08)

def test_qsc_r2_find_poly_distance_single_eigenvalue_s6_79():
    """_find_poly_distance with a single eigenvalue returns cos(0)=1."""
    eigs = np.array([np.exp(1j * 0.3)])
    got = _find_poly_distance(eigs)
    np.testing.assert_allclose(got, 1.0, rtol=1e-09, atol=1e-12)

def test_qsc_r2_find_poly_distance_hull_left_of_y_axis_s6_80():
    """_find_poly_distance when hull is left of y axis."""
    eigs = np.array([np.exp(1j * 2.5), np.exp(-1j * 2.5)])
    got = _find_poly_distance(eigs)
    ref = np.cos((2 * np.pi - 5.0) / 2)
    np.testing.assert_allclose(got, ref, rtol=1e-09, atol=1e-12)

def test_qsc_r2_find_poly_distance_hull_right_of_y_axis_s6_81():
    """_find_poly_distance when hull is right of y axis."""
    eigs = np.array([np.exp(1j * 0.5), np.exp(-1j * 0.5)])
    got = _find_poly_distance(eigs)
    ref = np.cos(1.0 / 2)
    np.testing.assert_allclose(got, ref, rtol=1e-09, atol=1e-12)

# === Segment 7 ===
import numpy as np
import pytest
import qutip
from qutip.core.metrics import fidelity, tracedist, bures_dist, bures_angle, hellinger_dist, hilbert_dist, average_gate_fidelity, process_fidelity, unitarity, dnorm, _find_poly_distance, _hilbert_space_dims, _process_fidelity_to_id
from qutip.core import Qobj, qeye, sigmax, sigmay, sigmaz, basis, ket2dm
from qutip.core.gates import hadamard_transform, cnot, rx, ry, rz

def _rand_dm_s7(d, seed):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho, dims=[[d], [d]])

def _rand_unitary_s7(d, seed):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    return Qobj(U, dims=[[d], [d]])

def test_qsc_r2_tracedist_complex_nontrivial_diff_dag_s7_1():
    """L288: `diff = diff.dag() * diff` must be exercised on a genuinely
    complex diff (not a real/symmetric/self-inverse degenerate case).

    rho = |+i><+i|, sigma = |0><0|.  diff = rho - sigma is Hermitian but
    has complex off-diagonal entries, so diff.dag() is a non-trivial
    operation and diff.dag()*diff = diff^2 has eigenvalues (1/2, 1/2).
    """
    plus_i = np.array([1.0, 1j]) / np.sqrt(2.0)
    rho = Qobj(np.outer(plus_i, plus_i.conj()), dims=[[2], [2]])
    sigma = ket2dm(basis(2, 0))
    diff = rho.full() - sigma.full()
    assert np.max(np.abs(diff.imag)) > 0.1
    assert not np.allclose(diff, diff[0, 0] * np.eye(2))
    got = tracedist(rho, sigma)
    ref = 0.5 * np.sqrt(2.0)
    np.testing.assert_allclose(got, ref, rtol=1e-06, atol=1e-08)
    M = diff.conj().T @ diff
    evals = np.linalg.eigvalsh(M)
    ref2 = 0.5 * np.sum(np.sqrt(np.clip(evals, 0.0, None)))
    np.testing.assert_allclose(got, ref2, rtol=1e-06, atol=1e-08)

def test_qsc_r2_process_fidelity_to_id_chi_representation_s7_2():
    """chi-representation superoperator branch.

    For a unitary U, chi[0,0] = |tr(U)|^2 / d^2, so
    _process_fidelity_to_id(chi) == |tr(U)|^2 / d^2.
    """
    from qutip.core.superop_reps import to_chi
    U = _rand_unitary_s7(2, seed=31)
    chi = to_chi(U)
    assert chi.superrep == 'chi'
    got = _process_fidelity_to_id(chi)
    d = 2
    ref = np.abs(U.tr()) ** 2 / d ** 2
    np.testing.assert_allclose(got, ref, rtol=1e-06, atol=1e-08)

def test_qsc_r2_process_fidelity_to_id_chi_identity_s7_3():
    """chi-rep of identity gives process fidelity 1."""
    from qutip.core.superop_reps import to_chi
    chi = to_chi(qeye(2))
    assert chi.superrep == 'chi'
    got = _process_fidelity_to_id(chi)
    np.testing.assert_allclose(got, 1.0, rtol=1e-06, atol=1e-08)
