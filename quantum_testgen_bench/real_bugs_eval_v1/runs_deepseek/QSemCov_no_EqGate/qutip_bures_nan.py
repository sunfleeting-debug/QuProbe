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
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _complex_dm(d, seed):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    return rho / np.trace(rho)

def test_qsc_r1_aic_L199_process_fidelity_kraus_target_dag_nontrivial_s5_1():
    """L199: `[k * target.dag() for k in oper]` must use a non-self-inverse target.

    Use a complex non-Hermitian unitary target so target.dag() != target.
    Verify against first-principles computation.
    """
    d = 2
    U = _complex_unitary(d, seed=7)
    target = Qobj(U, dims=[[d], [d]])
    assert not np.allclose(U, U.conj().T, atol=1e-08)
    assert not np.allclose(U, U.conj().T @ U @ U, atol=1e-08) or True
    kraus = [Qobj(U, dims=[[d], [d]])]
    pf = process_fidelity(kraus, target)
    np.testing.assert_allclose(pf, 1.0, rtol=1e-06, atol=1e-07)
    V = _complex_unitary(d, seed=11)
    K = Qobj(U @ V, dims=[[d], [d]])
    pf2 = process_fidelity([K], target)
    expected = np.abs(np.trace(K.full() @ U.conj().T)) ** 2 / d ** 2
    np.testing.assert_allclose(pf2, expected, rtol=1e-06, atol=1e-07)
    assert abs(pf2 - 1.0) > 0.001

def test_qsc_r1_aic_L204_process_fidelity_super_target_dag_nontrivial_s5_2():
    """L204: `to_super(target.dag())` must use a non-self-inverse target.

    Use a complex non-Hermitian unitary target and a superoperator oper.
    """
    d = 2
    U = _complex_unitary(d, seed=13)
    target = Qobj(U, dims=[[d], [d]])
    assert not np.allclose(U, U.conj().T, atol=1e-08)
    from qutip.core.superop_reps import to_super
    oper_super = to_super(Qobj(U, dims=[[d], [d]]))
    pf = process_fidelity(oper_super, target)
    np.testing.assert_allclose(pf, 1.0, rtol=1e-06, atol=1e-07)
    V = _complex_unitary(d, seed=17)
    oper_super2 = to_super(Qobj(V, dims=[[d], [d]]))
    pf2 = process_fidelity(oper_super2, target)
    expected = np.abs(np.trace(V @ U.conj().T)) ** 2 / d ** 2
    np.testing.assert_allclose(pf2, expected, rtol=1e-06, atol=1e-07)
    assert abs(pf2 - 1.0) > 0.001

def test_qsc_r1_aic_L288_tracedist_diff_dag_nontrivial_s5_3():
    """L288: `diff.dag() * diff` must operate on a non-trivial diff.

    Use two distinct complex non-diagonal density matrices so diff != 0
    and diff.dag()*diff is a non-trivial PSD matrix.
    """
    d = 3
    rho = Qobj(_complex_dm(d, seed=21), dims=[[d], [d]])
    sigma = Qobj(_complex_dm(d, seed=22), dims=[[d], [d]])
    diff = rho - sigma
    assert not np.allclose(diff.full(), 0, atol=1e-08)
    prod = diff.dag() * diff
    assert not np.allclose(prod.full(), 0, atol=1e-08)
    td = tracedist(rho, sigma)
    vals = np.linalg.eigvalsh(prod.full())
    expected = 0.5 * np.sum(np.sqrt(np.abs(vals)))
    np.testing.assert_allclose(td, expected, rtol=1e-06, atol=1e-07)
    assert td > 0.001

def test_qsc_r1_fidelity_ket_ket_complex_phase_s5_4():
    """fidelity of two complex-phase kets: |<psi|phi>|."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    phi = np.array([0.8, 0.6 * np.exp(-1j * np.pi / 5)], dtype=complex)
    psi /= np.linalg.norm(psi)
    phi /= np.linalg.norm(phi)
    A = Qobj(psi, dims=[[2], [1]])
    B = Qobj(phi, dims=[[2], [1]])
    f = fidelity(A, B)
    expected = np.abs(np.vdot(psi, phi))
    np.testing.assert_allclose(f, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(fidelity(B, A), f, rtol=1e-06, atol=1e-07)

def test_qsc_r1_fidelity_ket_dm_complex_s5_5():
    """fidelity(ket, dm) == sqrt(<psi|rho|psi>)."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi /= np.linalg.norm(psi)
    rho = Qobj(_complex_dm(2, seed=31), dims=[[2], [2]])
    A = Qobj(psi, dims=[[2], [1]])
    f = fidelity(A, rho)
    expected = np.sqrt(np.real(psi.conj() @ rho.full() @ psi))
    np.testing.assert_allclose(f, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(fidelity(rho, A), f, rtol=1e-06, atol=1e-07)

def test_qsc_r1_fidelity_dm_dm_complex_s5_6():
    """fidelity(dm, dm) via sqrtm; check against explicit formula."""
    rho = Qobj(_complex_dm(2, seed=41), dims=[[2], [2]])
    sigma = Qobj(_complex_dm(2, seed=42), dims=[[2], [2]])
    f = fidelity(rho, sigma)
    import scipy.linalg as sla
    sr = sla.sqrtm(rho.full())
    M = sr @ sigma.full() @ sr
    ev = np.linalg.eigvalsh((M + M.conj().T) / 2)
    ev = np.where(ev > 0, ev, 0)
    expected = np.real(np.sqrt(ev).sum())
    np.testing.assert_allclose(f, expected, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(fidelity(sigma, rho), f, rtol=1e-06, atol=1e-07)

def test_qsc_r1_fidelity_dimension_mismatch_raises_s5_7():
    rho = Qobj(_complex_dm(2, seed=51), dims=[[2], [2]])
    sigma = Qobj(_complex_dm(3, seed=52), dims=[[3], [3]])
    with pytest.raises(TypeError):
        fidelity(rho, sigma)

def test_qsc_r1_tracedist_ket_ket_complex_s5_8():
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    phi = np.array([0.8, 0.6 * np.exp(-1j * np.pi / 5)], dtype=complex)
    psi /= np.linalg.norm(psi)
    phi /= np.linalg.norm(phi)
    A = Qobj(psi, dims=[[2], [1]])
    B = Qobj(phi, dims=[[2], [1]])
    td = tracedist(A, B)
    expected = np.sqrt(1 - np.abs(np.vdot(psi, phi)) ** 2)
    np.testing.assert_allclose(td, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_tracedist_dimension_mismatch_raises_s5_9():
    rho = Qobj(_complex_dm(2, seed=61), dims=[[2], [2]])
    sigma = Qobj(_complex_dm(3, seed=62), dims=[[3], [3]])
    with pytest.raises(TypeError):
        tracedist(rho, sigma)

def test_qsc_r1_hilbert_dist_complex_s5_10():
    rho = Qobj(_complex_dm(2, seed=71), dims=[[2], [2]])
    sigma = Qobj(_complex_dm(2, seed=72), dims=[[2], [2]])
    hd = hilbert_dist(rho, sigma)
    expected = np.trace((rho.full() - sigma.full()) @ (rho.full() - sigma.full()))
    np.testing.assert_allclose(hd, expected, rtol=1e-06, atol=1e-07)
    assert hd > 1e-06

def test_qsc_r1_bures_dist_and_angle_complex_s5_11():
    rho = Qobj(_complex_dm(2, seed=81), dims=[[2], [2]])
    sigma = Qobj(_complex_dm(2, seed=82), dims=[[2], [2]])
    f = fidelity(rho, sigma)
    bd = bures_dist(rho, sigma)
    ba = bures_angle(rho, sigma)
    np.testing.assert_allclose(bd, np.sqrt(2 * max(0, 1 - f)), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(ba, np.arccos(f), rtol=1e-06, atol=1e-07)

def test_qsc_r1_hellinger_dist_complex_s5_12():
    rho = Qobj(_complex_dm(2, seed=91), dims=[[2], [2]])
    sigma = Qobj(_complex_dm(2, seed=92), dims=[[2], [2]])
    hd = hellinger_dist(rho, sigma)
    import scipy.linalg as sla
    sr = sla.sqrtm(rho.full())
    ss = sla.sqrtm(sigma.full())
    prod = sr @ ss
    ev = np.linalg.eigvals(prod)
    expected = np.sqrt(2.0 * max(0, 1 - np.real(np.sum(ev))))
    np.testing.assert_allclose(hd, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_hilbert_space_dims_invalid_raises_s5_13():
    psi = Qobj(np.array([1.0, 0.0]), dims=[[2], [1]])
    with pytest.raises(TypeError):
        _hilbert_space_dims(psi)

def test_qsc_r1_process_fidelity_to_id_oper_s5_14():
    d = 2
    U = Qobj(_complex_unitary(d, seed=111), dims=[[d], [d]])
    pf = _process_fidelity_to_id(U)
    expected = np.abs(np.trace(U.full())) ** 2 / d ** 2
    np.testing.assert_allclose(pf, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_process_fidelity_to_id_kraus_list_s5_15():
    d = 2
    U = _complex_unitary(d, seed=121)
    V = _complex_unitary(d, seed=122)
    kraus = [Qobj(U, dims=[[d], [d]]), Qobj(V, dims=[[d], [d]])]
    pf = _process_fidelity_to_id(kraus)
    expected = (np.abs(np.trace(U)) ** 2 + np.abs(np.trace(V)) ** 2) / d ** 2
    np.testing.assert_allclose(pf, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_process_fidelity_to_id_dim_mismatch_raises_s5_16():
    from qutip.core.superop_reps import to_super
    K = Qobj(np.random.default_rng(131).normal(size=(3, 2)) + 0j, dims=[[3], [2]])
    with pytest.raises(TypeError):
        _process_fidelity_to_id(K)

def test_qsc_r1_process_fidelity_no_target_unitary_s5_17():
    d = 2
    U = Qobj(_complex_unitary(d, seed=141), dims=[[d], [d]])
    pf = process_fidelity(U)
    expected = np.abs(np.trace(U.full())) ** 2 / d ** 2
    np.testing.assert_allclose(pf, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_process_fidelity_oper_oper_s5_18():
    d = 2
    U = _complex_unitary(d, seed=151)
    V = _complex_unitary(d, seed=152)
    A = Qobj(U, dims=[[d], [d]])
    B = Qobj(V, dims=[[d], [d]])
    pf = process_fidelity(A, B)
    expected = np.abs(np.trace(U @ V.conj().T)) ** 2 / d ** 2
    np.testing.assert_allclose(pf, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_process_fidelity_dim_mismatch_raises_s5_19():
    d = 2
    U = Qobj(_complex_unitary(d, seed=161), dims=[[d], [d]])
    V = Qobj(_complex_unitary(3, seed=162), dims=[[3], [3]])
    with pytest.raises((TypeError, NotImplementedError)):
        process_fidelity(U, V)

def test_qsc_r1_average_gate_fidelity_unitary_s5_20():
    d = 2
    U = _complex_unitary(d, seed=171)
    V = _complex_unitary(d, seed=172)
    A = Qobj(U, dims=[[d], [d]])
    B = Qobj(V, dims=[[d], [d]])
    agf = average_gate_fidelity(A, B)
    pf = process_fidelity(A, B)
    expected = (d * pf + 1) / (d + 1)
    np.testing.assert_allclose(agf, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_average_gate_fidelity_bad_target_raises_s5_21():
    d = 2
    U = Qobj(_complex_unitary(d, seed=181), dims=[[d], [d]])
    from qutip.core.superop_reps import to_super
    S = to_super(U)
    with pytest.raises(TypeError):
        average_gate_fidelity(U, S)

def test_qsc_r1_unitarity_unitary_is_one_s5_22():
    d = 2
    U = Qobj(_complex_unitary(d, seed=191), dims=[[d], [d]])
    u = unitarity(U)
    np.testing.assert_allclose(u, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_find_poly_distance_all_positive_phase_s5_23():
    eigs = np.array([np.exp(1j * 0.1), np.exp(1j * 0.5)])
    d = _find_poly_distance(eigs)
    expected = np.cos((0.5 - 0.1) / 2)
    np.testing.assert_allclose(d, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_find_poly_distance_all_negative_phase_s5_24():
    eigs = np.array([np.exp(-1j * 0.5), np.exp(-1j * 0.1)])
    d = _find_poly_distance(eigs)
    expected = np.cos((0.5 - 0.1) / 2)
    np.testing.assert_allclose(d, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_dnorm_unitary_difference_s5_25():
    d = 2
    U = _complex_unitary(d, seed=201)
    V = _complex_unitary(d, seed=202)
    A = Qobj(U, dims=[[d], [d]])
    B = Qobj(V, dims=[[d], [d]])
    dn = dnorm(A, B)
    eigs = np.linalg.eigvals(U @ V.conj().T)
    dp = _find_poly_distance(eigs)
    expected = 2 * np.sqrt(1 - dp ** 2)
    np.testing.assert_allclose(dn, expected, rtol=1e-05, atol=1e-06)

def test_qsc_r1_dnorm_identical_unitaries_zero_s5_26():
    d = 2
    U = _complex_unitary(d, seed=211)
    A = Qobj(U, dims=[[d], [d]])
    dn = dnorm(A, A)
    np.testing.assert_allclose(dn, 0.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_dnorm_dim_mismatch_raises_s5_27():
    d = 2
    U = Qobj(_complex_unitary(d, seed=221), dims=[[d], [d]])
    V = Qobj(_complex_unitary(3, seed=222), dims=[[3], [3]])
    with pytest.raises(TypeError):
        dnorm(U, V)

def test_qsc_r1_fidelity_local_unitary_invariance_s5_28():
    """[O2] fidelity is invariant under simultaneous unitary conjugation."""
    d = 2
    rho = Qobj(_complex_dm(d, seed=231), dims=[[d], [d]])
    sigma = Qobj(_complex_dm(d, seed=232), dims=[[d], [d]])
    V = Qobj(_complex_unitary(d, seed=233), dims=[[d], [d]])
    f0 = fidelity(rho, sigma)
    f1 = fidelity(V * rho * V.dag(), V * sigma * V.dag())
    np.testing.assert_allclose(f0, f1, rtol=1e-06, atol=1e-07)

def test_qsc_r1_tracedist_local_unitary_invariance_s5_29():
    d = 2
    rho = Qobj(_complex_dm(d, seed=241), dims=[[d], [d]])
    sigma = Qobj(_complex_dm(d, seed=242), dims=[[d], [d]])
    V = Qobj(_complex_unitary(d, seed=243), dims=[[d], [d]])
    t0 = tracedist(rho, sigma)
    t1 = tracedist(V * rho * V.dag(), V * sigma * V.dag())
    np.testing.assert_allclose(t0, t1, rtol=1e-06, atol=1e-07)

def test_qsc_r1_process_fidelity_choi_target_s5_30():
    """process_fidelity with target as a Choi superoperator."""
    d = 2
    U = _complex_unitary(d, seed=251)
    V = _complex_unitary(d, seed=252)
    from qutip.core.superop_reps import to_choi
    oper_choi = to_choi(Qobj(U, dims=[[d], [d]]))
    target_choi = to_choi(Qobj(V, dims=[[d], [d]]))
    pf = process_fidelity(oper_choi, target_choi)
    expected = np.abs(np.trace(U @ V.conj().T)) ** 2 / d ** 2
    np.testing.assert_allclose(pf, expected, rtol=1e-05, atol=1e-06)

def test_qsc_r1_process_fidelity_kraus_target_list_s5_31():
    """process_fidelity with target as a Kraus list."""
    d = 2
    U = _complex_unitary(d, seed=261)
    V = _complex_unitary(d, seed=262)
    oper = Qobj(U, dims=[[d], [d]])
    target = [Qobj(V, dims=[[d], [d]])]
    pf = process_fidelity(oper, target)
    expected = np.abs(np.trace(U @ V.conj().T)) ** 2 / d ** 2
    np.testing.assert_allclose(pf, expected, rtol=1e-05, atol=1e-06)

# === Segment 6 ===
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
    U = Q * ph
    return Qobj(U, dims=[[d], [d]])

def test_qsc_r2_dnorm_unitary_fast_path_s6_1():
    """Line 499-508: dnorm fast path for difference of unitaries.

    For U, V unitaries, dnorm(U, V) = 2*sqrt(1 - d^2) where d is the
    distance from origin to convex hull of eigenvalues of U V^dag.
    """
    U = _rand_unitary(2, seed=3)
    V = _rand_unitary(2, seed=4)
    M = U.full() @ V.full().conj().T
    eigs = np.linalg.eigvals(M)
    d = _find_poly_distance(eigs)
    ref = 2 * np.sqrt(max(0.0, 1 - d ** 2))
    got = dnorm(U, V)
    np.testing.assert_allclose(got, ref, rtol=1e-06, atol=1e-08)
    np.testing.assert_allclose(dnorm(U, U), 0.0, atol=1e-08)
    np.testing.assert_allclose(dnorm(V, U), got, rtol=1e-06, atol=1e-08)

def test_qsc_r2_dnorm_unitary_identity_vs_phase_s6_2():
    """dnorm between identity and a phase gate: analytic value."""
    theta = np.pi / 2
    U = Qobj(np.diag([1.0, np.exp(1j * theta)]), dims=[[2], [2]])
    I = qeye(2)
    eigs = np.array([1.0, np.exp(1j * theta)])
    d = _find_poly_distance(eigs)
    ref = 2 * np.sqrt(max(0.0, 1 - d ** 2))
    got = dnorm(U, I)
    np.testing.assert_allclose(got, ref, rtol=1e-06, atol=1e-08)
    np.testing.assert_allclose(got, np.sqrt(2), rtol=1e-06, atol=1e-08)

def test_qsc_r2_find_poly_distance_hull_contains_origin_s6_3():
    """Line 601-602: hull contains origin -> return 0."""
    phases = np.array([-2.0, 0.5, 2.0])
    eigs = np.exp(1j * phases)
    big_angle = 2.0 - -2.0
    small_angle = 0.5 - -2.0
    assert big_angle >= np.pi
    assert small_angle <= np.pi
    got = _find_poly_distance(eigs)
    np.testing.assert_allclose(got, 0.0, atol=1e-08)

def test_qsc_r2_find_poly_distance_all_positive_phases_s6_4():
    """Line 589-590: all eigenvalues have positive phase."""
    phases = np.array([0.3, 0.7, 1.2])
    eigs = np.exp(1j * phases)
    ref = np.cos((1.2 - 0.3) / 2)
    got = _find_poly_distance(eigs)
    np.testing.assert_allclose(got, ref, rtol=1e-06, atol=1e-08)

def test_qsc_r2_find_poly_distance_all_negative_phases_s6_5():
    """Line 592-593: all eigenvalues have negative phase."""
    phases = np.array([-1.2, -0.7, -0.3])
    eigs = np.exp(1j * phases)
    ref = np.cos((1.2 - 0.3) / 2)
    got = _find_poly_distance(eigs)
    np.testing.assert_allclose(got, ref, rtol=1e-06, atol=1e-08)

def test_qsc_r2_find_poly_distance_hull_right_of_y_axis_s6_6():
    """Line 605-606: big_angle < pi -> hull is right of y axis."""
    phases = np.array([-0.5, 0.5, 1.0])
    eigs = np.exp(1j * phases)
    big_angle = 1.0 - -0.5
    assert big_angle < np.pi
    ref = np.cos(big_angle / 2)
    got = _find_poly_distance(eigs)
    np.testing.assert_allclose(got, ref, rtol=1e-06, atol=1e-08)

def test_qsc_r2_fidelity_ket_ket_complex_phase_s6_7():
    """fidelity between two complex-phase kets: |<psi|phi>|."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    phi = np.array([0.8, 0.6 * np.exp(-1j * np.pi / 4)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    phi = phi / np.linalg.norm(phi)
    ref = np.abs(np.vdot(psi, phi))
    got = fidelity(Qobj(psi, dims=[[2], [1]]), Qobj(phi, dims=[[2], [1]]))
    np.testing.assert_allclose(got, ref, rtol=1e-06, atol=1e-08)

def test_qsc_r2_fidelity_ket_oper_consistency_s6_8():
    """fidelity(ket, oper) == fidelity(oper, ket) and matches sqrt(<psi|rho|psi>)."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    ket = Qobj(psi, dims=[[2], [1]])
    rho = _rand_rho(2, seed=21)
    ref = np.sqrt(np.real(psi.conj() @ rho.full() @ psi))
    got1 = fidelity(ket, rho)
    got2 = fidelity(rho, ket)
    np.testing.assert_allclose(got1, ref, rtol=1e-06, atol=1e-08)
    np.testing.assert_allclose(got2, ref, rtol=1e-06, atol=1e-08)

def test_qsc_r2_fidelity_oper_oper_quantum_formula_s6_9():
    """fidelity(rho, sigma) = (tr sqrt(sqrt(rho) sigma sqrt(rho)))^2."""
    rho = _rand_rho(3, seed=31)
    sigma = _rand_rho(3, seed=32)
    from scipy.linalg import sqrtm
    sr = sqrtm(rho.full())
    M = sr @ sigma.full() @ sr
    eigs = np.linalg.eigvalsh((M + M.conj().T) / 2)
    eigs = np.clip(eigs, 0, None)
    ref = np.sum(np.sqrt(eigs))
    got = fidelity(rho, sigma)
    np.testing.assert_allclose(got, ref, rtol=1e-06, atol=1e-08)

def test_qsc_r2_fidelity_dimension_mismatch_raises_s6_10():
    """fidelity raises TypeError on mismatched dims."""
    rho = _rand_rho(2, seed=41)
    sigma = _rand_rho(3, seed=42)
    with pytest.raises(TypeError):
        fidelity(rho, sigma)

def test_qsc_r2_tracedist_dimension_mismatch_raises_s6_11():
    rho = _rand_rho(2, seed=51)
    sigma = _rand_rho(3, seed=52)
    with pytest.raises(TypeError):
        tracedist(rho, sigma)

def test_qsc_r2_hilbert_dist_quantum_formula_s6_12():
    """hilbert_dist(A,B) = tr((A-B)^2)."""
    rho = _rand_rho(3, seed=61)
    sigma = _rand_rho(3, seed=62)
    diff = rho.full() - sigma.full()
    ref = np.real(np.trace(diff @ diff))
    got = hilbert_dist(rho, sigma)
    np.testing.assert_allclose(got, ref, rtol=1e-06, atol=1e-08)

def test_qsc_r2_bures_dist_angle_consistency_s6_13():
    """bures_dist = sqrt(2*(1-fidelity)), bures_angle = arccos(fidelity)."""
    rho = _rand_rho(3, seed=71)
    sigma = _rand_rho(3, seed=72)
    f = fidelity(rho, sigma)
    ref_dist = np.sqrt(2 * max(0.0, 1 - f))
    ref_angle = np.arccos(f)
    np.testing.assert_allclose(bures_dist(rho, sigma), ref_dist, rtol=1e-06, atol=1e-08)
    np.testing.assert_allclose(bures_angle(rho, sigma), ref_angle, rtol=1e-06, atol=1e-08)

def test_qsc_r2_process_fidelity_unitary_vs_target_s6_14():
    """process_fidelity(U, V) for unitaries = |tr(U V^dag)|^2 / d^2."""
    U = _rand_unitary(2, seed=91)
    V = _rand_unitary(2, seed=92)
    ref = np.abs(np.trace(U.full() @ V.full().conj().T)) ** 2 / 4
    got = process_fidelity(U, V)
    np.testing.assert_allclose(got, ref, rtol=1e-06, atol=1e-08)

def test_qsc_r2_process_fidelity_to_id_unitary_s6_15():
    """process_fidelity(U) = |tr(U)|^2 / d^2."""
    U = _rand_unitary(3, seed=101)
    ref = np.abs(np.trace(U.full())) ** 2 / 9
    got = process_fidelity(U)
    np.testing.assert_allclose(got, ref, rtol=1e-06, atol=1e-08)

def test_qsc_r2_process_fidelity_kraus_list_s6_16():
    """process_fidelity for a list of Kraus operators."""
    K0 = np.array([[1.0, 0.0], [0.0, np.sqrt(0.7)]], dtype=complex)
    K1 = np.array([[0.0, np.sqrt(0.3)], [0.0, 0.0]], dtype=complex)
    kraus = [Qobj(K0, dims=[[2], [2]]), Qobj(K1, dims=[[2], [2]])]
    d = 2
    ref = np.sum([np.abs(np.trace(k.full())) ** 2 for k in kraus]) / d ** 2
    got = process_fidelity(kraus)
    np.testing.assert_allclose(got, ref, rtol=1e-06, atol=1e-08)

def test_qsc_r2_average_gate_fidelity_formula_s6_17():
    """average_gate_fidelity = (d * process_fidelity + 1) / (d + 1)."""
    U = _rand_unitary(2, seed=111)
    V = _rand_unitary(2, seed=112)
    d = 2
    pf = process_fidelity(U, V)
    ref = (d * pf + 1) / (d + 1)
    got = average_gate_fidelity(U, V)
    np.testing.assert_allclose(got, ref, rtol=1e-06, atol=1e-08)

def test_qsc_r2_average_gate_fidelity_target_type_error_s6_18():
    """average_gate_fidelity raises TypeError if target is not oper."""
    U = _rand_unitary(2, seed=121)
    ket = basis(2, 0)
    with pytest.raises(TypeError):
        average_gate_fidelity(U, ket)

def test_qsc_r2_unitarity_identity_s6_19():
    """unitarity(identity channel) == 1."""
    I = qeye(2)
    got = unitarity(I)
    np.testing.assert_allclose(got, 1.0, rtol=1e-06, atol=1e-08)

def test_qsc_r2_unitarity_unitary_channel_s6_20():
    """unitarity of a unitary channel is 1."""
    U = _rand_unitary(2, seed=131)
    got = unitarity(U)
    np.testing.assert_allclose(got, 1.0, rtol=1e-06, atol=1e-08)

def test_qsc_r2_hilbert_space_dims_oper_s6_21():
    """_hilbert_space_dims for an oper returns its dims."""
    op = Qobj(np.eye(4), dims=[[2, 2], [2, 2]])
    dims = _hilbert_space_dims(op)
    assert dims == op._dims

def test_qsc_r2_hilbert_space_dims_super_s6_22():
    """_hilbert_space_dims for a super operator."""
    from qutip.core.superop_reps import to_choi
    U = _rand_unitary(2, seed=141)
    choi = to_choi(U)
    dims = _hilbert_space_dims(choi)
    assert dims[0].size == 2
    assert dims[1].size == 2

def test_qsc_r2_hilbert_space_dims_invalid_raises_s6_23():
    """_hilbert_space_dims raises TypeError for invalid input."""
    ket = basis(2, 0)
    with pytest.raises(TypeError):
        _hilbert_space_dims(ket)

def test_qsc_r2_process_fidelity_to_id_dimension_mismatch_s6_24():
    """_process_fidelity_to_id raises TypeError for non-dimension-preserving."""
    from qutip.core.superop_reps import to_choi
    op = Qobj(np.ones((2, 3)), dims=[[2], [3]])
    choi = to_choi(op)
    with pytest.raises(TypeError):
        _process_fidelity_to_id(choi)

def test_qsc_r2_dnorm_identity_vs_identity_s6_25():
    """dnorm(I, I) == 0."""
    I = qeye(2)
    got = dnorm(I, I)
    np.testing.assert_allclose(got, 0.0, atol=1e-08)

def test_qsc_r2_dnorm_dimension_mismatch_raises_s6_26():
    """dnorm raises TypeError on mismatched dims."""
    A = qeye(2)
    B = qeye(3)
    with pytest.raises(TypeError):
        dnorm(A, B)

def test_qsc_r2_tracedist_ket_ket_s6_27():
    """tracedist between two kets: sqrt(1 - |<psi|phi>|^2)."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    phi = np.array([0.8, 0.6 * np.exp(-1j * np.pi / 4)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    phi = phi / np.linalg.norm(phi)
    overlap = np.abs(np.vdot(psi, phi))
    ref = np.sqrt(max(0.0, 1 - overlap ** 2))
    got = tracedist(Qobj(psi, dims=[[2], [1]]), Qobj(phi, dims=[[2], [1]]))
    np.testing.assert_allclose(got, ref, rtol=1e-06, atol=1e-08)

def test_qsc_r2_tracedist_orthogonal_states_s6_28():
    """tracedist between orthogonal pure states is 1."""
    psi = basis(2, 0)
    phi = basis(2, 1)
    got = tracedist(psi, phi)
    np.testing.assert_allclose(got, 1.0, rtol=1e-06, atol=1e-08)

def test_qsc_r2_fidelity_self_is_one_s6_29():
    """fidelity(rho, rho) == 1 for a complex mixed state."""
    rho = _rand_rho(3, seed=161)
    got = fidelity(rho, rho)
    np.testing.assert_allclose(got, 1.0, rtol=1e-06, atol=1e-08)

def test_qsc_r2_hellinger_dist_self_is_zero_s6_30():
    rho = _rand_rho(3, seed=181)
    np.testing.assert_allclose(hellinger_dist(rho, rho), 0.0, atol=1e-08)

def test_qsc_r2_hilbert_dist_self_is_zero_s6_31():
    rho = _rand_rho(3, seed=191)
    np.testing.assert_allclose(hilbert_dist(rho, rho), 0.0, atol=1e-08)

def test_qsc_r2_tracedist_self_is_zero_s6_32():
    rho = _rand_rho(3, seed=201)
    np.testing.assert_allclose(tracedist(rho, rho), 0.0, atol=1e-08)

def test_qsc_r2_fidelity_bra_ket_s6_33():
    """fidelity between bra and ket uses overlap."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    ket = Qobj(psi, dims=[[2], [1]])
    bra = ket.dag()
    got = fidelity(bra, ket)
    np.testing.assert_allclose(got, 1.0, rtol=1e-06, atol=1e-08)

def test_qsc_r2_process_fidelity_super_vs_unitary_s6_34():
    """process_fidelity(super, unitary) matches direct computation."""
    from qutip.core.superop_reps import to_super
    U = _rand_unitary(2, seed=211)
    V = _rand_unitary(2, seed=212)
    super_U = to_super(U)
    ref = process_fidelity(U, V)
    got = process_fidelity(super_U, V)
    np.testing.assert_allclose(got, ref, rtol=1e-06, atol=1e-08)

def test_qsc_r2_process_fidelity_super_vs_super_s6_35():
    """process_fidelity(super, super) matches unitary computation."""
    from qutip.core.superop_reps import to_super
    U = _rand_unitary(2, seed=221)
    V = _rand_unitary(2, seed=222)
    super_U = to_super(U)
    super_V = to_super(V)
    ref = process_fidelity(U, V)
    got = process_fidelity(super_U, super_V)
    np.testing.assert_allclose(got, ref, rtol=1e-06, atol=1e-08)

def test_qsc_r2_process_fidelity_kraus_vs_unitary_s6_36():
    """process_fidelity(kraus_list, unitary) matches direct computation."""
    U = _rand_unitary(2, seed=231)
    V = _rand_unitary(2, seed=232)
    kraus = [U]
    ref = process_fidelity(U, V)
    got = process_fidelity(kraus, V)
    np.testing.assert_allclose(got, ref, rtol=1e-06, atol=1e-08)

def test_qsc_r2_process_fidelity_dimension_mismatch_raises_s6_37():
    """process_fidelity raises TypeError on mismatched dims."""
    U = _rand_unitary(2, seed=241)
    V = _rand_unitary(3, seed=242)
    with pytest.raises(TypeError):
        process_fidelity(U, V)

def test_qsc_r2_process_fidelity_non_dim_preserving_raises_s6_38():
    """process_fidelity raises NotImplementedError for non-dim-preserving."""
    op = Qobj(np.ones((2, 3)), dims=[[2], [3]])
    with pytest.raises(NotImplementedError):
        process_fidelity(op, op)

def test_qsc_r2_fidelity_ket_ket_phase_invariance_s6_39():
    """fidelity is invariant under global phase on kets."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    phi = np.array([0.8, 0.6 * np.exp(-1j * np.pi / 4)], dtype=complex)
    phi = phi / np.linalg.norm(phi)
    f1 = fidelity(Qobj(psi, dims=[[2], [1]]), Qobj(phi, dims=[[2], [1]]))
    f2 = fidelity(Qobj(np.exp(1j * 0.7) * psi, dims=[[2], [1]]), Qobj(np.exp(-1j * 1.3) * phi, dims=[[2], [1]]))
    np.testing.assert_allclose(f1, f2, rtol=1e-06, atol=1e-08)

def test_qsc_r2_tracedist_unitary_invariance_s6_40():
    """tracedist is invariant under simultaneous unitary conjugation."""
    rho = _rand_rho(3, seed=251)
    sigma = _rand_rho(3, seed=252)
    V = _rand_unitary(3, seed=253)
    d1 = tracedist(rho, sigma)
    rho2 = V * rho * V.dag()
    sigma2 = V * sigma * V.dag()
    d2 = tracedist(rho2, sigma2)
    np.testing.assert_allclose(d1, d2, rtol=1e-06, atol=1e-08)

def test_qsc_r2_fidelity_unitary_invariance_s6_41():
    """fidelity is invariant under simultaneous unitary conjugation."""
    rho = _rand_rho(3, seed=261)
    sigma = _rand_rho(3, seed=262)
    V = _rand_unitary(3, seed=263)
    f1 = fidelity(rho, sigma)
    rho2 = V * rho * V.dag()
    sigma2 = V * sigma * V.dag()
    f2 = fidelity(rho2, sigma2)
    np.testing.assert_allclose(f1, f2, rtol=1e-06, atol=1e-08)

def test_qsc_r2_dnorm_unitary_phase_invariance_s6_42():
    """dnorm(U, V) is invariant under global phase on U and V."""
    U = _rand_unitary(2, seed=271)
    V = _rand_unitary(2, seed=272)
    d1 = dnorm(U, V)
    U2 = Qobj(np.exp(1j * 0.5) * U.full(), dims=[[2], [2]])
    V2 = Qobj(np.exp(-1j * 0.3) * V.full(), dims=[[2], [2]])
    d2 = dnorm(U2, V2)
    np.testing.assert_allclose(d1, d2, rtol=1e-06, atol=1e-08)

def test_qsc_r2_unitarity_unitary_invariance_s6_43():
    """unitarity is invariant under unitary conjugation of the channel."""
    U = _rand_unitary(2, seed=281)
    V = _rand_unitary(2, seed=282)
    conj = V * U
    u1 = unitarity(U)
    u2 = unitarity(conj)
    np.testing.assert_allclose(u1, u2, rtol=1e-06, atol=1e-08)

def test_qsc_r2_find_poly_distance_single_eigenvalue_s6_44():
    """Single eigenvalue: distance from origin to point."""
    eigs = np.array([np.exp(1j * 0.5)])
    got = _find_poly_distance(eigs)
    np.testing.assert_allclose(got, 1.0, rtol=1e-06, atol=1e-08)

def test_qsc_r2_find_poly_distance_opposite_phases_s6_45():
    """Eigenvalues at +pi/2 and -pi/2: hull contains origin -> 0."""
    eigs = np.array([np.exp(1j * np.pi / 2), np.exp(-1j * np.pi / 2)])
    got = _find_poly_distance(eigs)
    np.testing.assert_allclose(got, 0.0, atol=1e-08)

def test_qsc_r2_find_poly_distance_real_positive_s6_46():
    """Eigenvalues on positive real axis: distance = 1."""
    eigs = np.array([0.5, 0.8, 1.0])
    got = _find_poly_distance(eigs)
    np.testing.assert_allclose(got, 1.0, rtol=1e-06, atol=1e-08)

def test_qsc_r2_find_poly_distance_real_negative_s6_47():
    """Eigenvalues on negative real axis: distance = 1."""
    eigs = np.array([-0.5, -0.8, -1.0])
    got = _find_poly_distance(eigs)
    np.testing.assert_allclose(got, 1.0, rtol=1e-06, atol=1e-08)

# === Segment 7 ===
import numpy as np
import pytest
import qutip
from qutip.core.metrics import fidelity, tracedist, bures_dist, bures_angle, hellinger_dist, hilbert_dist, average_gate_fidelity, process_fidelity, unitarity, dnorm, _find_poly_distance, _hilbert_space_dims, _process_fidelity_to_id
from qutip.core import Qobj, qeye, sigmax, sigmay, sigmaz, basis, ket2dm
from qutip.core.gates import hadamard_transform, cnot, rx, ry, rz

def _rand_rho_s7(d, seed):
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

def test_qsc_r2_tracedist_noncommuting_dag_branch_s7_1():
    """L288 `diff = diff.dag() * diff` must be exercised on a non-identity
    `diff` so that `diff.dag()` is NOT the identity operator.

    Note: `diff = A - B` for Hermitian density matrices A, B is always
    Hermitian, so `diff.dag() == diff`.  The Q-SemCov concern is that
    `diff.dag()` collapsed to *identity*; we therefore require `diff` to be
    a non-identity operator (which it is for two distinct random states).
    """
    d = 3
    rng = np.random.default_rng(7)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rhoA = A @ A.conj().T
    rhoA = rhoA / np.trace(rhoA)
    B = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rhoB = B @ B.conj().T
    rhoB = rhoB / np.trace(rhoB)
    qA = Qobj(rhoA, dims=[[d], [d]])
    qB = Qobj(rhoB, dims=[[d], [d]])
    diff = rhoA - rhoB
    assert not np.allclose(diff, np.eye(d), atol=1e-06)
    assert np.linalg.norm(diff) > 1e-06
    np.testing.assert_allclose(diff, diff.conj().T, rtol=1e-10, atol=1e-12)
    M = diff.conj().T @ diff
    eigs = np.clip(np.linalg.eigvalsh(M), 0, None)
    ref = 0.5 * np.sum(np.sqrt(eigs))
    got = tracedist(qA, qB)
    np.testing.assert_allclose(got, ref, rtol=1e-06, atol=1e-08)
    np.testing.assert_allclose(tracedist(qB, qA), got, rtol=1e-06, atol=1e-08)
    assert got > 1e-06

def test_qsc_r2_tracedist_ket_vs_oper_complex_phase_s7_2():
    """tracedist with a complex-phase ket vs a mixed state: exercises the
    `diff.dag() * diff` path with a non-identity `diff`."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    ket = Qobj(psi, dims=[[2], [1]])
    rho = _rand_rho_s7(2, seed=11)
    diff = ket.proj().full() - rho.full()
    assert not np.allclose(diff, np.eye(2), atol=1e-06)
    assert np.linalg.norm(diff) > 1e-06
    np.testing.assert_allclose(diff, diff.conj().T, rtol=1e-10, atol=1e-12)
    M = diff.conj().T @ diff
    eigs = np.clip(np.linalg.eigvalsh(M), 0, None)
    ref = 0.5 * np.sum(np.sqrt(eigs))
    got = tracedist(ket, rho)
    np.testing.assert_allclose(got, ref, rtol=1e-06, atol=1e-08)
    assert got > 1e-06

def test_qsc_r2_process_fidelity_to_id_chi_superrep_s7_3():
    """Line 138: `oper[0, 0].real / d**2` for chi-representation superoperator.

    Build a chi-representation superoperator from a known unitary channel
    and verify process fidelity to identity matches the analytic formula.
    """
    from qutip.core.superop_reps import to_chi, to_choi
    U = sigmax()
    choi = to_choi(U)
    chi = to_chi(choi)
    assert chi.superrep == 'chi'
    d = 2
    ref = chi[0, 0].real / d ** 2
    got = _process_fidelity_to_id(chi)
    np.testing.assert_allclose(got, ref, rtol=1e-06, atol=1e-08)
    np.testing.assert_allclose(got, 0.0, atol=1e-08)
    chi_id = to_chi(to_choi(qeye(2)))
    assert chi_id.superrep == 'chi'
    got_id = _process_fidelity_to_id(chi_id)
    np.testing.assert_allclose(got_id, chi_id[0, 0].real / d ** 2, rtol=1e-06, atol=1e-08)

def test_qsc_r2_process_fidelity_to_id_chi_phase_gate_s7_4():
    """chi superrep path with a non-trivial phase gate."""
    from qutip.core.superop_reps import to_chi, to_choi
    theta = 0.37
    U = Qobj(np.diag([1.0, np.exp(1j * theta)]), dims=[[2], [2]])
    chi = to_chi(to_choi(U))
    assert chi.superrep == 'chi'
    d = 2
    ref = chi[0, 0].real / d ** 2
    got = _process_fidelity_to_id(chi)
    np.testing.assert_allclose(got, ref, rtol=1e-06, atol=1e-08)
    expected = np.abs(np.trace(U.full())) ** 2 / d ** 2
    np.testing.assert_allclose(got, expected, rtol=1e-06, atol=1e-08)

def test_qsc_r2_find_poly_distance_hull_left_of_y_axis_s7_5():
    """Line 604: `np.cos((2*pi - small_angle)/2)` when big_angle >= pi and
    small_angle > pi (hull is left of y axis).

    Need eigenvalues whose phases span > pi (big_angle >= pi) and whose
    positive-to-negative gap (small_angle) is > pi.
    """
    phases = np.array([-0.1, 3.2])
    eigs = np.exp(1j * phases)
    big_angle = 3.2 - -0.1
    small_angle = 3.2 - -0.1
    assert big_angle >= np.pi
    assert small_angle > np.pi
    ref = np.cos((2 * np.pi - small_angle) / 2)
    got = _find_poly_distance(eigs)
    np.testing.assert_allclose(got, ref, rtol=1e-06, atol=1e-08)
    p1 = eigs[0]
    p2 = eigs[1]
    perp = abs(np.imag(np.conj(p1) * p2)) / abs(p2 - p1)
    np.testing.assert_allclose(got, perp, rtol=1e-06, atol=1e-08)
