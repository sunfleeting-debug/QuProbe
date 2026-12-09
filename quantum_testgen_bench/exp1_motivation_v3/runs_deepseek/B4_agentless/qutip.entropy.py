# === Segment 0 ===
import numpy as np
import pytest
import qutip
from qutip import entropy_vn, entropy_linear, concurrence, negativity, entropy_mutual, entropy_relative, entropy_conditional, entangling_power, sigmay, tensor, ket2dm, basis, qeye, rand_ket, rand_dm, Qobj, destroy, create, sigmax, sigmaz, swap
from qutip.entropy import participation_ratio

def _bell():
    return (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()

def _maximally_mixed(d):
    return qeye(d) / d

def _rand_2qubit_dm(seed=0):
    """Random 2-qubit density matrix with dims [[2,2],[2,2]]."""
    rho = rand_dm(4, seed=seed)
    return Qobj(rho.full(), dims=[[2, 2], [2, 2]])

def _non_pure_dims_qobj(rho):
    """Return a Qobj with non-pure dims (nested list) to trigger _require_pure_dims."""
    return Qobj(rho.full(), dims=[[2, [2]], [[2], 2]])

def test_entropy_vn_pure_state_zero_s0_1():
    psi = _bell()
    assert entropy_vn(psi) == pytest.approx(0.0, abs=1e-12)

def test_entropy_vn_ket_and_dm_agree_s0_2():
    psi = _bell()
    assert entropy_vn(psi) == pytest.approx(entropy_vn(ket2dm(psi)), abs=1e-12)

def test_entropy_vn_bra_branch_s0_3():
    psi = _bell()
    bra = psi.dag()
    assert entropy_vn(bra) == pytest.approx(0.0, abs=1e-12)

def test_entropy_vn_maximally_mixed_s0_4():
    d = 4
    rho = _maximally_mixed(d)
    assert entropy_vn(rho) == pytest.approx(np.log(d), abs=1e-12)

def test_entropy_vn_base2_s0_5():
    d = 4
    rho = _maximally_mixed(d)
    assert entropy_vn(rho, base=2) == pytest.approx(np.log2(d), abs=1e-12)

def test_entropy_vn_invalid_base_s0_6():
    rho = _maximally_mixed(3)
    with pytest.raises(ValueError):
        entropy_vn(rho, base=10)

def test_entropy_vn_sparse_path_s0_7():
    rho = _maximally_mixed(4)
    assert entropy_vn(rho, sparse=True) == pytest.approx(np.log(4), abs=1e-12)

def test_entropy_vn_unitary_invariance_s0_8():
    rho = rand_dm(4, seed=1234)
    U = qutip.rand_unitary(4, seed=99)
    rho2 = U * rho * U.dag()
    assert entropy_vn(rho) == pytest.approx(entropy_vn(rho2), abs=1e-10)

def test_entropy_vn_round_trip_ket_dm_s0_9():
    psi = rand_ket(4, seed=7)
    assert entropy_vn(psi) == pytest.approx(entropy_vn(ket2dm(psi)), abs=1e-12)

def test_entropy_linear_pure_zero_s0_10():
    psi = _bell()
    assert entropy_linear(psi) == pytest.approx(0.0, abs=1e-12)

def test_entropy_linear_maximally_mixed_s0_11():
    d = 4
    rho = _maximally_mixed(d)
    assert entropy_linear(rho) == pytest.approx(1.0 - 1.0 / d, abs=1e-12)

def test_entropy_linear_bra_branch_s0_12():
    psi = _bell()
    assert entropy_linear(psi.dag()) == pytest.approx(0.0, abs=1e-12)

def test_entropy_linear_range_s0_13():
    rho = rand_dm(3, seed=42)
    val = entropy_linear(rho)
    assert 0.0 - 1e-12 <= val <= 1.0 - 1.0 / 3 + 1e-12

def test_concurrence_bell_s0_14():
    psi = _bell()
    assert concurrence(psi) == pytest.approx(1.0, abs=1e-10)

def test_concurrence_product_state_s0_15():
    psi = tensor(basis(2, 0), basis(2, 0))
    assert concurrence(psi) == pytest.approx(0.0, abs=1e-10)

def test_concurrence_bra_branch_s0_16():
    psi = _bell()
    assert concurrence(psi.dag()) == pytest.approx(1.0, abs=1e-10)

def test_concurrence_dm_branch_s0_17():
    rho = ket2dm(_bell())
    assert concurrence(rho) == pytest.approx(1.0, abs=1e-10)

def test_concurrence_invalid_ket_dims_s0_18():
    psi = tensor(basis(2, 0), basis(2, 0), basis(2, 0))
    with pytest.raises(Exception):
        concurrence(psi)

def test_concurrence_invalid_bra_dims_s0_19():
    psi = tensor(basis(2, 0), basis(2, 0), basis(2, 0))
    with pytest.raises(Exception):
        concurrence(psi.dag())

def test_concurrence_invalid_oper_dims_s0_20():
    rho = rand_dm(8, seed=3)
    with pytest.raises(Exception):
        concurrence(rho)

def test_concurrence_range_s0_21():
    rho = _rand_2qubit_dm(seed=11)
    val = concurrence(rho)
    assert -1e-12 <= val <= 1.0 + 1e-12

def test_negativity_bell_s0_22():
    psi = _bell()
    assert negativity(psi, 0) == pytest.approx(0.5, abs=1e-10)

def test_negativity_product_state_s0_23():
    psi = tensor(basis(2, 0), basis(2, 0))
    assert negativity(psi, 0) == pytest.approx(0.0, abs=1e-10)

def test_negativity_methods_agree_s0_24():
    rho = _rand_2qubit_dm(seed=5)
    n1 = negativity(rho, 0, method='tracenorm')
    n2 = negativity(rho, 0, method='eigenvalues')
    assert n1 == pytest.approx(n2, abs=1e-10)

def test_negativity_invalid_method_s0_25():
    rho = _rand_2qubit_dm(seed=5)
    with pytest.raises(ValueError):
        negativity(rho, 0, method='bogus')

def test_negativity_logarithmic_s0_26():
    psi = _bell()
    n = negativity(psi, 0)
    logn = negativity(psi, 0, logarithmic=True)
    assert logn == pytest.approx(np.log2(2 * n + 1), abs=1e-10)

def test_negativity_bra_branch_s0_27():
    psi = _bell()
    assert negativity(psi.dag(), 0) == pytest.approx(0.5, abs=1e-10)

def test_entropy_mutual_bell_s0_28():
    psi = _bell()
    rho = ket2dm(psi)
    val = entropy_mutual(rho, 0, 1)
    assert val == pytest.approx(2 * np.log(2), abs=1e-10)

def test_entropy_mutual_product_zero_s0_29():
    psi = tensor(basis(2, 0), basis(2, 0))
    rho = ket2dm(psi)
    assert entropy_mutual(rho, 0, 1) == pytest.approx(0.0, abs=1e-10)

def test_entropy_mutual_list_selection_s0_30():
    psi = _bell()
    rho = ket2dm(psi)
    assert entropy_mutual(rho, [0], [1]) == pytest.approx(2 * np.log(2), abs=1e-10)

def test_entropy_mutual_base2_s0_31():
    psi = _bell()
    rho = ket2dm(psi)
    assert entropy_mutual(rho, 0, 1, base=2) == pytest.approx(2.0, abs=1e-10)

def test_entropy_mutual_requires_oper_s0_32():
    psi = _bell()
    with pytest.raises(TypeError):
        entropy_mutual(psi, 0, 1)

def test_entropy_mutual_wrong_selection_s0_33():
    psi = _bell()
    rho = ket2dm(psi)
    with pytest.raises(TypeError):
        entropy_mutual(rho, 0, [0, 1])

def test_entropy_relative_self_zero_s0_34():
    rho = rand_dm(3, seed=8)
    assert entropy_relative(rho, rho) == pytest.approx(0.0, abs=1e-10)

def test_entropy_relative_ket_inputs_s0_35():
    psi = rand_ket(3, seed=9)
    phi = rand_ket(3, seed=10)
    val = entropy_relative(psi, phi)
    assert val >= -1e-12

def test_entropy_relative_inf_branch_s0_36():
    rho = ket2dm(basis(2, 0))
    sigma = ket2dm(basis(2, 1))
    val = entropy_relative(rho, sigma)
    assert np.isinf(val)

def test_entropy_relative_base2_s0_37():
    rho = rand_dm(3, seed=8)
    val = entropy_relative(rho, rho, base=2)
    assert val == pytest.approx(0.0, abs=1e-10)

def test_entropy_relative_invalid_base_s0_38():
    rho = rand_dm(3, seed=8)
    with pytest.raises(ValueError):
        entropy_relative(rho, rho, base=10)

def test_entropy_relative_dims_mismatch_s0_39():
    rho = rand_dm(3, seed=8)
    sigma = rand_dm(4, seed=9)
    with pytest.raises(ValueError):
        entropy_relative(rho, sigma)

def test_entropy_relative_non_negative_s0_40():
    rho = rand_dm(3, seed=8)
    sigma = rand_dm(3, seed=9)
    val = entropy_relative(rho, sigma)
    assert val >= -1e-12

def test_entropy_conditional_bell_s0_41():
    psi = _bell()
    rho = ket2dm(psi)
    val = entropy_conditional(rho, 1)
    assert val == pytest.approx(-np.log(2), abs=1e-10)

def test_entropy_conditional_product_s0_42():
    psi = tensor(basis(2, 0), basis(2, 0))
    rho = ket2dm(psi)
    assert entropy_conditional(rho, 1) == pytest.approx(0.0, abs=1e-10)

def test_entropy_conditional_list_selection_s0_43():
    psi = _bell()
    rho = ket2dm(psi)
    assert entropy_conditional(rho, [1]) == pytest.approx(-np.log(2), abs=1e-10)

def test_entropy_conditional_requires_oper_s0_44():
    psi = _bell()
    with pytest.raises(TypeError):
        entropy_conditional(psi, 1)

def test_participation_ratio_ket_s0_45():
    psi = rand_ket(4, seed=1)
    assert participation_ratio(psi) == pytest.approx(1.0)

def test_participation_ratio_bra_s0_46():
    psi = rand_ket(4, seed=1)
    assert participation_ratio(psi.dag()) == pytest.approx(1.0)

def test_participation_ratio_pure_dm_s0_47():
    psi = rand_ket(4, seed=1)
    assert participation_ratio(ket2dm(psi)) == pytest.approx(1.0, abs=1e-10)

def test_participation_ratio_maximally_mixed_s0_48():
    d = 4
    rho = _maximally_mixed(d)
    assert participation_ratio(rho) == pytest.approx(d, abs=1e-10)

def test_participation_ratio_ge_one_s0_49():
    rho = rand_dm(5, seed=2)
    assert participation_ratio(rho) >= 1.0 - 1e-12

def test_entangling_power_identity_zero_s0_50():
    U = qeye([2, 2])
    assert entangling_power(U) == pytest.approx(0.0, abs=1e-10)

def test_entangling_power_not_oper_s0_51():
    psi = rand_ket(4, seed=1)
    with pytest.raises(Exception):
        entangling_power(psi)

def test_entangling_power_wrong_dims_s0_52():
    U = qeye(3)
    with pytest.raises(Exception):
        entangling_power(U)

def test_entropy_relative_vs_vn_pure_s0_53():
    d = 3
    rho = rand_dm(d, seed=15)
    sigma = _maximally_mixed(d)
    lhs = entropy_relative(rho, sigma)
    rhs = np.log(d) - entropy_vn(rho)
    assert lhs == pytest.approx(rhs, abs=1e-10)

def test_entropy_mutual_consistency_s0_54():
    rho = _rand_2qubit_dm(seed=21)
    selA, selB = ([0], [1])
    lhs = entropy_mutual(rho, selA, selB)
    rhoA = qutip.ptrace(rho, selA)
    rhoB = qutip.ptrace(rho, selB)
    rhs = entropy_vn(rhoA) + entropy_vn(rhoB) - entropy_vn(rho)
    assert lhs == pytest.approx(rhs, abs=1e-10)

def test_entropy_conditional_consistency_s0_55():
    rho = _rand_2qubit_dm(seed=22)
    selB = [1]
    lhs = entropy_conditional(rho, selB)
    rhs = entropy_vn(rho) - entropy_vn(qutip.ptrace(rho, selB))
    assert lhs == pytest.approx(rhs, abs=1e-10)

def test_negativity_vs_concurrence_bell_s0_56():
    psi = _bell()
    rho = ket2dm(psi)
    assert concurrence(rho) == pytest.approx(2 * negativity(rho, 0), abs=1e-10)

def test_entropy_vn_log_consistency_base_s0_57():
    rho = rand_dm(3, seed=30)
    s_e = entropy_vn(rho, base=np.e)
    s_2 = entropy_vn(rho, base=2)
    assert s_e == pytest.approx(s_2 * np.log(2), abs=1e-10)

# === Segment 1 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, ket2dm, tensor, sigmay, basis, sigmax, sigmaz, qeye, rand_ket, rand_dm, rand_unitary, ptrace
from qutip.entropy import entropy_vn, entropy_linear, concurrence, negativity, entropy_mutual, entropy_relative, entropy_conditional, participation_ratio, entangling_power

def _bell_s1():
    return (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()

def _max_mixed_qubit():
    return qeye(2) / 2

def _max_mixed_two():
    return qeye(4) / 4

def _rand_dm_with_dims(N, dims, seed=None):
    """Create a random density matrix with explicit dims."""
    rho = rand_dm(N, seed=seed)
    return Qobj(rho.full(), dims=dims)

def test_entropy_vn_pure_state_is_zero_s1_1():
    psi = _bell_s1()
    assert abs(entropy_vn(psi)) < 1e-12

def test_entropy_vn_ket_and_dm_agree_s1_2():
    psi = rand_ket(4, seed=1)
    assert abs(entropy_vn(psi) - entropy_vn(ket2dm(psi))) < 1e-12

def test_entropy_vn_bra_branch_s1_3():
    psi = rand_ket(3, seed=2)
    bra = psi.dag()
    assert abs(entropy_vn(bra) - entropy_vn(ket2dm(psi))) < 1e-12

def test_entropy_vn_maximally_mixed_s1_4():
    rho = qeye(4) / 4
    assert abs(entropy_vn(rho) - np.log(4)) < 1e-12

def test_entropy_vn_base2_s1_5():
    rho = qeye(4) / 4
    assert abs(entropy_vn(rho, base=2) - 2.0) < 1e-12

def test_entropy_vn_invalid_base_raises_s1_6():
    rho = qeye(2) / 2
    with pytest.raises(ValueError):
        entropy_vn(rho, base=10)
    with pytest.raises(ValueError):
        entropy_vn(rho, base=3)

def test_entropy_vn_sparse_path_s1_7():
    rho = rand_dm(4, seed=3)
    dense = entropy_vn(rho, sparse=False)
    sparse = entropy_vn(rho, sparse=True)
    assert abs(dense - sparse) < 1e-10

def test_entropy_vn_unitary_invariance_s1_8():
    rho = rand_dm(3, seed=4)
    U = rand_unitary(3, seed=5)
    rho2 = U * rho * U.dag()
    assert abs(entropy_vn(rho) - entropy_vn(rho2)) < 1e-10

def test_entropy_vn_nonnegative_s1_9():
    rho = rand_dm(5, seed=6)
    assert entropy_vn(rho) >= -1e-12

def test_entropy_linear_pure_state_zero_s1_10():
    psi = rand_ket(3, seed=7)
    assert abs(entropy_linear(psi)) < 1e-12

def test_entropy_linear_ket_bra_agree_s1_11():
    psi = rand_ket(3, seed=8)
    assert abs(entropy_linear(psi) - entropy_linear(psi.dag())) < 1e-12

def test_entropy_linear_max_mixed_qubit_s1_12():
    rho = qeye(2) / 2
    assert abs(entropy_linear(rho) - 0.5) < 1e-12

def test_entropy_linear_range_s1_13():
    rho = rand_dm(4, seed=9)
    val = entropy_linear(rho)
    assert -1e-12 <= val <= 0.75 + 1e-12

def test_concurrence_bell_state_s1_14():
    psi = _bell_s1()
    assert abs(concurrence(psi) - 1.0) < 1e-10

def test_concurrence_product_state_zero_s1_15():
    psi = tensor(basis(2, 0), basis(2, 0))
    assert abs(concurrence(psi)) < 1e-10

def test_concurrence_bra_branch_s1_16():
    psi = _bell_s1()
    assert abs(concurrence(psi.dag()) - 1.0) < 1e-10

def test_concurrence_oper_branch_s1_17():
    rho = ket2dm(_bell_s1())
    assert abs(concurrence(rho) - 1.0) < 1e-10

def test_concurrence_range_s1_18():
    rho = _rand_dm_with_dims(4, [[2, 2], [2, 2]], seed=10)
    val = concurrence(rho)
    assert -1e-12 <= val <= 1.0 + 1e-12

def test_concurrence_bad_ket_dims_raises_s1_19():
    psi = rand_ket(3, seed=11)
    with pytest.raises(Exception):
        concurrence(psi)

def test_concurrence_bad_bra_dims_raises_s1_20():
    psi = rand_ket(3, seed=12)
    with pytest.raises(Exception):
        concurrence(psi.dag())

def test_concurrence_bad_oper_dims_raises_s1_21():
    rho = rand_dm(3, seed=13)
    with pytest.raises(Exception):
        concurrence(rho)

def test_negativity_bell_state_s1_22():
    psi = _bell_s1()
    assert abs(negativity(psi, 0) - 0.5) < 1e-10

def test_negativity_product_state_zero_s1_23():
    psi = tensor(basis(2, 0), basis(2, 0))
    assert abs(negativity(psi, 0)) < 1e-10

def test_negativity_ket_bra_agree_s1_24():
    psi = _bell_s1()
    assert abs(negativity(psi, 0) - negativity(psi.dag(), 0)) < 1e-10

def test_negativity_eigenvalues_method_s1_25():
    psi = _bell_s1()
    a = negativity(psi, 0, method='tracenorm')
    b = negativity(psi, 0, method='eigenvalues')
    assert abs(a - b) < 1e-10

def test_negativity_logarithmic_s1_26():
    psi = _bell_s1()
    N = negativity(psi, 0)
    logN = negativity(psi, 0, logarithmic=True)
    assert abs(logN - np.log2(2 * N + 1)) < 1e-10

def test_negativity_invalid_method_raises_s1_27():
    psi = _bell_s1()
    with pytest.raises(ValueError):
        negativity(psi, 0, method='not-a-method')

def test_negativity_nonnegative_s1_28():
    rho = _rand_dm_with_dims(4, [[2, 2], [2, 2]], seed=16)
    assert negativity(rho, 0) >= -1e-12

def test_entropy_mutual_bad_selection_count_raises_s1_29():
    psi = _bell_s1()
    with pytest.raises(TypeError):
        entropy_mutual(psi, [0], [0, 1])

def test_entropy_mutual_non_oper_raises_s1_30():
    psi = _bell_s1()
    with pytest.raises(TypeError):
        entropy_mutual(psi, 0, 1)

def test_entropy_mutual_non_pure_dims_raises_s1_31():
    rho = _rand_dm_with_dims(4, [[4], [4]], seed=17)
    with pytest.raises(Exception):
        entropy_mutual(rho, 0, 0)

def test_entropy_relative_identical_states_zero_s1_32():
    rho = rand_dm(3, seed=18)
    assert abs(entropy_relative(rho, rho)) < 1e-10

def test_entropy_relative_ket_inputs_s1_33():
    psi = rand_ket(3, seed=19)
    phi = rand_ket(3, seed=20)
    val = entropy_relative(psi, phi)
    assert val >= -1e-12

def test_entropy_relative_base2_s1_34():
    rho = rand_dm(3, seed=21)
    sigma = rand_dm(3, seed=22)
    a = entropy_relative(rho, sigma, base=np.e)
    b = entropy_relative(rho, sigma, base=2)
    assert abs(a / np.log(2) - b) < 1e-08

def test_entropy_relative_invalid_base_raises_s1_35():
    rho = rand_dm(3, seed=23)
    sigma = rand_dm(3, seed=24)
    with pytest.raises(ValueError):
        entropy_relative(rho, sigma, base=10)

def test_entropy_relative_dims_mismatch_raises_s1_36():
    rho = rand_dm(3, seed=25)
    sigma = rand_dm(4, seed=26)
    with pytest.raises(ValueError):
        entropy_relative(rho, sigma)

def test_entropy_relative_non_oper_raises_s1_37():
    psi = rand_ket(3, seed=27)
    bra = psi.dag()
    rho = rand_dm(3, seed=28)
    with pytest.raises(TypeError):
        entropy_relative(bra, rho)

def test_entropy_relative_inf_branch_s1_38():
    rho = ket2dm(basis(2, 1))
    sigma = ket2dm(basis(2, 0))
    val = entropy_relative(rho, sigma)
    assert np.isinf(val)

def test_entropy_relative_nonnegative_s1_39():
    rho = rand_dm(3, seed=29)
    sigma = rand_dm(3, seed=30)
    assert entropy_relative(rho, sigma) >= -1e-10

def test_entropy_conditional_non_oper_raises_s1_40():
    psi = _bell_s1()
    with pytest.raises(TypeError):
        entropy_conditional(psi, 0)

def test_participation_ratio_ket_is_one_s1_41():
    psi = rand_ket(4, seed=32)
    assert abs(participation_ratio(psi) - 1.0) < 1e-12

def test_participation_ratio_bra_is_one_s1_42():
    psi = rand_ket(4, seed=33)
    assert abs(participation_ratio(psi.dag()) - 1.0) < 1e-12

def test_participation_ratio_max_mixed_s1_43():
    rho = qeye(4) / 4
    assert abs(participation_ratio(rho) - 4.0) < 1e-12

def test_participation_ratio_ge_one_s1_44():
    rho = rand_dm(5, seed=34)
    assert participation_ratio(rho) >= 1.0 - 1e-12

def test_entangling_power_identity_zero_s1_45():
    U = qeye([2, 2])
    val = entangling_power(U)
    assert abs(val) < 1e-10

def test_entangling_power_cnot_s1_46():
    from qutip.core.gates import cnot
    U = cnot()
    val = entangling_power(U)
    assert -1e-12 <= val <= 5.0 / 9 + 1e-12

def test_entangling_power_ket_raises_s1_47():
    psi = _bell_s1()
    with pytest.raises(Exception):
        entangling_power(psi)

def test_entangling_power_bad_dims_raises_s1_48():
    U = qeye(3)
    with pytest.raises(Exception):
        entangling_power(U)

def test_entangling_power_range_s1_49():
    U = rand_unitary(4, seed=35)
    U = Qobj(U, dims=[[2, 2], [2, 2]])
    val = entangling_power(U)
    assert -1e-12 <= val <= 5.0 / 9 + 1e-12
