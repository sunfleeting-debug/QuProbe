# === Segment 0 ===
import numpy as np
import pytest
import qutip
from qutip import entropy_vn, entropy_linear, entropy_mutual, negativity, concurrence, entropy_conditional, entangling_power, entropy_relative, sigmay, tensor, ket2dm, basis, qeye, sigmax, sigmaz, rand_ket, rand_dm, destroy, thermal_dm

def _bell(state='00'):
    """Construct a Bell state as a 2-qubit ket."""
    if state == '00':
        return (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()
    if state == '01':
        return (tensor(basis(2, 0), basis(2, 1)) + tensor(basis(2, 1), basis(2, 0))).unit()
    if state == '10':
        return (tensor(basis(2, 0), basis(2, 0)) - tensor(basis(2, 1), basis(2, 1))).unit()
    if state == '11':
        return (tensor(basis(2, 0), basis(2, 1)) - tensor(basis(2, 1), basis(2, 0))).unit()
    raise ValueError('Unknown Bell state')

def test_entropy_vn_pure_state_is_zero_s0_1():
    psi = basis(2, 0)
    assert entropy_vn(psi) == pytest.approx(0.0, abs=1e-12)

def test_entropy_vn_maximally_mixed_qubit_s0_2():
    rho = qeye(2) / 2
    assert entropy_vn(rho) == pytest.approx(np.log(2), abs=1e-12)
    assert entropy_vn(rho, base=2) == pytest.approx(1.0, abs=1e-12)

def test_entropy_vn_accepts_ket_and_dm_equivalently_s0_3():
    psi = (basis(2, 0) + basis(2, 1)).unit()
    s_ket = entropy_vn(psi)
    s_dm = entropy_vn(ket2dm(psi))
    assert s_ket == pytest.approx(s_dm, abs=1e-12)

def test_entropy_vn_sparse_matches_dense_s0_4():
    rho = rand_dm(4, density=0.5)
    dense = entropy_vn(rho, sparse=False)
    sparse = entropy_vn(rho, sparse=True)
    assert dense == pytest.approx(sparse, abs=1e-10)

def test_entropy_vn_invalid_base_raises_s0_5():
    rho = qeye(2) / 2
    with pytest.raises(ValueError):
        entropy_vn(rho, base=10)

def test_entropy_vn_returns_real_scalar_s0_6():
    rho = rand_dm(3)
    val = entropy_vn(rho)
    assert np.isreal(val)
    assert np.isscalar(val) or np.ndim(val) == 0

def test_entropy_linear_pure_state_is_zero_s0_7():
    psi = basis(2, 0)
    assert entropy_linear(psi) == pytest.approx(0.0, abs=1e-12)

def test_entropy_linear_maximally_mixed_qubit_s0_8():
    rho = qeye(2) / 2
    assert entropy_linear(rho) == pytest.approx(0.5, abs=1e-12)

def test_entropy_linear_ket_and_dm_agree_s0_9():
    psi = (basis(2, 0) + 1j * basis(2, 1)).unit()
    assert entropy_linear(psi) == pytest.approx(entropy_linear(ket2dm(psi)), abs=1e-12)

def test_entropy_linear_in_range_s0_10():
    rho = rand_dm(4)
    val = entropy_linear(rho)
    assert 0.0 - 1e-12 <= val <= 1.0 + 1e-12

def test_concurrence_bell_state_is_one_s0_11():
    psi = _bell('00')
    assert concurrence(psi) == pytest.approx(1.0, abs=1e-10)

def test_concurrence_product_state_is_zero_s0_12():
    psi = tensor(basis(2, 0), basis(2, 0))
    assert concurrence(psi) == pytest.approx(0.0, abs=1e-10)

def test_concurrence_ket_and_dm_agree_s0_13():
    psi = _bell('11')
    assert concurrence(psi) == pytest.approx(concurrence(ket2dm(psi)), abs=1e-10)

def test_concurrence_bra_input_s0_14():
    psi = _bell('01')
    bra = psi.dag()
    assert concurrence(bra) == pytest.approx(1.0, abs=1e-10)

def test_concurrence_wrong_dims_raises_s0_15():
    psi = basis(3, 0)
    with pytest.raises(Exception):
        concurrence(psi)

def test_concurrence_mixed_state_in_range_s0_16():
    rho = rand_dm(4, dims=[[2, 2], [2, 2]])
    val = concurrence(rho)
    assert 0.0 - 1e-10 <= val <= 1.0 + 1e-10

def test_negativity_bell_state_s0_17():
    psi = _bell('00')
    assert negativity(psi, 0) == pytest.approx(0.5, abs=1e-10)

def test_negativity_product_state_is_zero_s0_18():
    psi = tensor(basis(2, 0), basis(2, 0))
    assert negativity(psi, 0) == pytest.approx(0.0, abs=1e-10)

def test_negativity_eigenvalues_method_matches_tracenorm_s0_19():
    psi = _bell('10')
    n_tn = negativity(psi, 0, method='tracenorm')
    n_ev = negativity(psi, 0, method='eigenvalues')
    assert n_tn == pytest.approx(n_ev, abs=1e-10)

def test_negativity_logarithmic_s0_20():
    psi = _bell('00')
    n = negativity(psi, 0)
    n_log = negativity(psi, 0, logarithmic=True)
    assert n_log == pytest.approx(np.log2(2 * n + 1), abs=1e-10)

def test_negativity_invalid_method_raises_s0_21():
    psi = _bell('00')
    with pytest.raises(ValueError):
        negativity(psi, 0, method='bogus')

def test_negativity_accepts_dm_s0_22():
    psi = _bell('01')
    rho = ket2dm(psi)
    assert negativity(rho, 0) == pytest.approx(0.5, abs=1e-10)

def test_entropy_mutual_bell_state_s0_23():
    psi = _bell('00')
    val = entropy_mutual(psi, 0, 1)
    assert val == pytest.approx(2 * np.log(2), abs=1e-10)

def test_entropy_mutual_product_state_is_zero_s0_24():
    psi = tensor(basis(2, 0), basis(2, 0))
    val = entropy_mutual(psi, 0, 1)
    assert val == pytest.approx(0.0, abs=1e-10)

def test_entropy_mutual_base2_s0_25():
    psi = _bell('11')
    val = entropy_mutual(psi, 0, 1, base=2)
    assert val == pytest.approx(2.0, abs=1e-10)

def test_entropy_mutual_accepts_int_selection_s0_26():
    psi = _bell('00')
    val = entropy_mutual(psi, 0, 1)
    assert np.isfinite(val)

def test_entropy_mutual_ket_raises_type_error_s0_27():
    psi = _bell('00')
    with pytest.raises(TypeError):
        entropy_mutual(psi, 0, 1)

def test_entropy_mutual_wrong_selection_count_raises_s0_28():
    rho = rand_dm(4, dims=[[2, 2], [2, 2]])
    with pytest.raises(TypeError):
        entropy_mutual(rho, 0, 0)

def test_entropy_relative_identical_states_is_zero_s0_29():
    rho = rand_dm(2)
    val = entropy_relative(rho, rho)
    assert val == pytest.approx(0.0, abs=1e-10)

def test_entropy_relative_known_value_s0_30():
    rho = ket2dm(basis(2, 0))
    sigma = qeye(2) / 2
    val = entropy_relative(rho, sigma)
    assert val == pytest.approx(np.log(2), abs=1e-10)

def test_entropy_relative_base2_s0_31():
    rho = ket2dm(basis(2, 0))
    sigma = qeye(2) / 2
    val = entropy_relative(rho, sigma, base=2)
    assert val == pytest.approx(1.0, abs=1e-10)

def test_entropy_relative_accepts_kets_s0_32():
    psi = basis(2, 0)
    sigma = qeye(2) / 2
    val = entropy_relative(psi, sigma)
    assert val == pytest.approx(np.log(2), abs=1e-10)

def test_entropy_relative_invalid_base_raises_s0_33():
    rho = rand_dm(2)
    with pytest.raises(ValueError):
        entropy_relative(rho, rho, base=10)

def test_entropy_relative_mismatched_dims_raises_s0_34():
    rho = rand_dm(2)
    sigma = rand_dm(3)
    with pytest.raises(ValueError):
        entropy_relative(rho, sigma)

def test_entropy_relative_non_dm_raises_s0_35():
    rho = rand_dm(2)
    with pytest.raises(TypeError):
        entropy_relative(rho, qeye(2))

def test_entropy_conditional_bell_state_s0_36():
    psi = _bell('00')
    val = entropy_conditional(psi, 1)
    assert val == pytest.approx(-np.log(2), abs=1e-10)

def test_entropy_conditional_product_state_is_zero_s0_37():
    psi = tensor(basis(2, 0), basis(2, 0))
    val = entropy_conditional(psi, 1)
    assert val == pytest.approx(0.0, abs=1e-10)

def test_entropy_conditional_base2_s0_38():
    psi = _bell('11')
    val = entropy_conditional(psi, 1, base=2)
    assert val == pytest.approx(-1.0, abs=1e-10)

def test_entropy_conditional_ket_raises_type_error_s0_39():
    psi = _bell('00')
    with pytest.raises(TypeError):
        entropy_conditional(psi, 1)

def test_entropy_conditional_accepts_int_selection_s0_40():
    rho = rand_dm(4, dims=[[2, 2], [2, 2]])
    val = entropy_conditional(rho, 1)
    assert np.isfinite(val)

def test_entangling_power_identity_is_zero_s0_41():
    U = qeye([2, 2])
    val = entangling_power(U)
    assert val == pytest.approx(0.0, abs=1e-10)

def test_entangling_power_cnot_s0_42():
    U = qutip.core.gates.cnot()
    val = entangling_power(U)
    assert val == pytest.approx(2.0 / 9.0, abs=1e-10)

def test_entangling_power_swap_s0_43():
    U = qutip.core.gates.swap()
    val = entangling_power(U)
    assert val == pytest.approx(2.0 / 9.0, abs=1e-10)

def test_entangling_power_non_operator_raises_s0_44():
    psi = _bell('00')
    with pytest.raises(Exception):
        entangling_power(psi)

def test_entangling_power_wrong_dims_raises_s0_45():
    U = qeye(3)
    with pytest.raises(Exception):
        entangling_power(U)

def test_entangling_power_in_range_s0_46():
    U = qutip.core.gates.cnot() * qutip.core.gates.snot()
    val = entangling_power(U)
    assert 0.0 - 1e-10 <= val <= 2.0 / 9.0 + 1e-10

# === Segment 1 ===
import pytest
import numpy as np
import qutip
from qutip import entropy_vn, entropy_linear, entropy_mutual, negativity, concurrence, entropy_conditional, entangling_power, entropy_relative, basis, ket2dm, tensor, sigmay, sigmax, qeye, rand_ket, rand_dm, destroy, create, Qobj, spin_Jx, spin_Jy, spin_Jz, jmat
from qutip.core.dimensions import Dimensions

def test_entropy_vn_invalid_base_raises_s1_1():
    rho = ket2dm(basis(2, 0))
    with pytest.raises(ValueError):
        entropy_vn(rho, base=10)

def test_entropy_vn_base_2_pure_state_zero_s1_2():
    rho = ket2dm(basis(2, 0))
    assert entropy_vn(rho, base=2) == pytest.approx(0.0, abs=1e-12)

def test_entropy_vn_maximally_mixed_base_2_s1_3():
    rho = qeye(2) / 2
    assert entropy_vn(rho, base=2) == pytest.approx(1.0, abs=1e-12)

def test_entropy_vn_ket_input_equals_dm_s1_4():
    k = basis(3, 1)
    assert entropy_vn(k) == pytest.approx(entropy_vn(ket2dm(k)), abs=1e-12)

def test_entropy_vn_bra_input_s1_5():
    b = basis(3, 1).dag()
    assert entropy_vn(b) == pytest.approx(0.0, abs=1e-12)

def test_entropy_vn_sparse_flag_consistency_s1_6():
    rho = rand_dm(4, seed=42)
    dense = entropy_vn(rho, sparse=False)
    sparse = entropy_vn(rho, sparse=True)
    assert dense == pytest.approx(sparse, abs=1e-10)

def test_entropy_vn_zero_eigenvalue_threshold_s1_7():
    rho = ket2dm(basis(2, 0))
    val = entropy_vn(rho)
    assert np.isfinite(val)

def test_entropy_linear_pure_state_zero_s1_8():
    rho = ket2dm(basis(2, 0))
    assert entropy_linear(rho) == pytest.approx(0.0, abs=1e-12)

def test_entropy_linear_maximally_mixed_s1_9():
    rho = qeye(2) / 2
    assert entropy_linear(rho) == pytest.approx(0.5, abs=1e-12)

def test_entropy_linear_ket_input_s1_10():
    k = basis(2, 1)
    assert entropy_linear(k) == pytest.approx(0.0, abs=1e-12)

def test_entropy_linear_bra_input_s1_11():
    b = basis(2, 1).dag()
    assert entropy_linear(b) == pytest.approx(0.0, abs=1e-12)

def test_concurrence_bell_state_s1_12():
    psi = (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()
    assert concurrence(psi) == pytest.approx(1.0, abs=1e-10)

def test_concurrence_product_state_zero_s1_13():
    psi = tensor(basis(2, 0), basis(2, 1))
    assert concurrence(psi) == pytest.approx(0.0, abs=1e-10)

def test_concurrence_ket_wrong_dims_raises_s1_14():
    k = basis(3, 0)
    with pytest.raises(Exception):
        concurrence(k)

def test_concurrence_bra_wrong_dims_raises_s1_15():
    b = basis(3, 0).dag()
    with pytest.raises(Exception):
        concurrence(b)

def test_concurrence_oper_wrong_dims_raises_s1_16():
    rho = rand_dm(3, seed=1)
    with pytest.raises(Exception):
        concurrence(rho)

def test_concurrence_bra_bell_s1_17():
    psi = (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()
    bra = psi.dag()
    assert concurrence(bra) == pytest.approx(1.0, abs=1e-10)

def test_concurrence_dm_bell_s1_18():
    psi = (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()
    rho = ket2dm(psi)
    assert concurrence(rho) == pytest.approx(1.0, abs=1e-10)

def test_negativity_unknown_method_raises_s1_19():
    rho = rand_dm([2, 2], seed=2)
    with pytest.raises(ValueError):
        negativity(rho, 0, method='bogus')

def test_negativity_bell_state_tracenorm_s1_20():
    psi = (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()
    rho = ket2dm(psi)
    assert negativity(rho, 0) == pytest.approx(0.5, abs=1e-10)

def test_negativity_bell_state_eigenvalues_s1_21():
    psi = (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()
    rho = ket2dm(psi)
    assert negativity(rho, 0, method='eigenvalues') == pytest.approx(0.5, abs=1e-10)

def test_negativity_logarithmic_bell_s1_22():
    psi = (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()
    rho = ket2dm(psi)
    assert negativity(rho, 0, logarithmic=True) == pytest.approx(1.0, abs=1e-10)

def test_negativity_product_state_zero_s1_23():
    psi = tensor(basis(2, 0), basis(2, 1))
    rho = ket2dm(psi)
    assert negativity(rho, 0) == pytest.approx(0.0, abs=1e-10)

def test_negativity_ket_input_s1_24():
    psi = (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()
    assert negativity(psi, 0) == pytest.approx(0.5, abs=1e-10)

def test_negativity_bra_input_s1_25():
    psi = (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()
    bra = psi.dag()
    assert negativity(bra, 0) == pytest.approx(0.5, abs=1e-10)

def test_entropy_mutual_non_oper_raises_s1_26():
    k = tensor(basis(2, 0), basis(2, 0))
    with pytest.raises(TypeError):
        entropy_mutual(k, 0, 1)

def test_entropy_mutual_wrong_selection_count_raises_s1_27():
    rho = rand_dm([2, 2, 2], seed=3)
    with pytest.raises(TypeError):
        entropy_mutual(rho, [0], [1])

def test_entropy_mutual_int_selection_s1_28():
    psi = (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()
    rho = ket2dm(psi)
    assert entropy_mutual(rho, 0, 1) == pytest.approx(2.0 * np.log(2), abs=1e-10)

def test_entropy_mutual_list_selection_s1_29():
    psi = (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()
    rho = ket2dm(psi)
    assert entropy_mutual(rho, [0], [1]) == pytest.approx(2.0 * np.log(2), abs=1e-10)

def test_entropy_mutual_base_2_s1_30():
    psi = (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()
    rho = ket2dm(psi)
    assert entropy_mutual(rho, 0, 1, base=2) == pytest.approx(2.0, abs=1e-10)

def test_entropy_mutual_product_state_zero_s1_31():
    psi = tensor(basis(2, 0), basis(2, 1))
    rho = ket2dm(psi)
    assert entropy_mutual(rho, 0, 1) == pytest.approx(0.0, abs=1e-10)

def test_entropy_relative_invalid_base_raises_s1_32():
    rho = ket2dm(basis(2, 0))
    sigma = ket2dm(basis(2, 1))
    with pytest.raises(ValueError):
        entropy_relative(rho, sigma, base=10)

def test_entropy_relative_non_oper_raises_s1_33():
    rho = basis(2, 0)
    sigma = ket2dm(basis(2, 1))
    with pytest.raises(TypeError):
        entropy_relative(rho, sigma)

def test_entropy_relative_mismatched_dims_raises_s1_34():
    rho = ket2dm(basis(2, 0))
    sigma = ket2dm(basis(3, 0))
    with pytest.raises(ValueError):
        entropy_relative(rho, sigma)

def test_entropy_relative_identical_states_zero_s1_35():
    rho = rand_dm(3, seed=5)
    assert entropy_relative(rho, rho) == pytest.approx(0.0, abs=1e-10)

def test_entropy_relative_ket_inputs_s1_36():
    rho = basis(2, 0)
    sigma = basis(2, 1)
    val = entropy_relative(rho, sigma)
    assert np.isinf(val) or val > 1000000.0

def test_entropy_relative_base_2_s1_37():
    rho = ket2dm(basis(2, 0))
    sigma = qeye(2) / 2
    assert entropy_relative(rho, sigma, base=2) == pytest.approx(1.0, abs=1e-10)

def test_entropy_relative_non_negative_s1_38():
    rho = rand_dm(3, seed=7)
    sigma = rand_dm(3, seed=8)
    val = entropy_relative(rho, sigma)
    assert val >= -1e-10

def test_entropy_conditional_non_oper_raises_s1_39():
    k = tensor(basis(2, 0), basis(2, 0))
    with pytest.raises(TypeError):
        entropy_conditional(k, 0)

def test_entropy_conditional_int_selection_s1_40():
    psi = (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()
    rho = ket2dm(psi)
    assert entropy_conditional(rho, 0) == pytest.approx(-np.log(2), abs=1e-10)

def test_entropy_conditional_list_selection_s1_41():
    psi = (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()
    rho = ket2dm(psi)
    assert entropy_conditional(rho, [0]) == pytest.approx(-np.log(2), abs=1e-10)

def test_entropy_conditional_base_2_s1_42():
    psi = (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()
    rho = ket2dm(psi)
    assert entropy_conditional(rho, 0, base=2) == pytest.approx(-1.0, abs=1e-10)

def test_entropy_conditional_product_state_zero_s1_43():
    psi = tensor(basis(2, 0), basis(2, 1))
    rho = ket2dm(psi)
    assert entropy_conditional(rho, 0) == pytest.approx(0.0, abs=1e-10)

def test_entangling_power_non_oper_raises_s1_44():
    k = tensor(basis(2, 0), basis(2, 0))
    with pytest.raises(Exception):
        entangling_power(k)

def test_entangling_power_wrong_dims_raises_s1_45():
    U = qeye(3)
    with pytest.raises(Exception):
        entangling_power(U)

def test_entangling_power_identity_zero_s1_46():
    U = qeye([2, 2])
    assert entangling_power(U) == pytest.approx(0.0, abs=1e-10)

def test_entangling_power_cnot_s1_47():
    from qutip.core.gates import cnot
    U = cnot()
    val = entangling_power(U)
    assert val == pytest.approx(2.0 / 9.0, abs=1e-10)

def test_entangling_power_swap_s1_48():
    from qutip.core.gates import swap
    U = swap()
    val = entangling_power(U)
    assert val == pytest.approx(2.0 / 9.0, abs=1e-10)

# === Segment 2 ===
import numpy as np
import pytest
import qutip
from qutip import entropy_vn, basis, ket2dm

def test_entropy_vn_ket_branch_s2_1():
    psi = basis(2, 0)
    assert psi.type == 'ket'
    val = entropy_vn(psi)
    assert val == pytest.approx(0.0, abs=1e-12)

def test_entropy_vn_bra_branch_s2_2():
    bra = basis(2, 0).dag()
    assert bra.type == 'bra'
    val = entropy_vn(bra)
    assert val == pytest.approx(0.0, abs=1e-12)

def test_entropy_vn_ket_superposition_s2_3():
    psi = (basis(2, 0) + basis(2, 1)).unit()
    assert psi.type == 'ket'
    s_ket = entropy_vn(psi)
    s_dm = entropy_vn(ket2dm(psi))
    assert s_ket == pytest.approx(s_dm, abs=1e-12)

# === Segment 3 ===
import numpy as np
import pytest
import qutip
from qutip import entropy_vn, entropy_linear, entropy_mutual, negativity, concurrence, entropy_conditional, entangling_power, entropy_relative, sigmay, tensor, ket2dm, basis, qeye, sigmax, sigmaz, rand_ket, rand_dm, destroy, thermal_dm

def test_entropy_vn_raises_typeerror_for_non_density_matrix_s3_1():
    op = tensor(sigmax(), qeye(2))
    bad = qutip.Qobj(np.ones((2, 3)))
    with pytest.raises(TypeError):
        entropy_vn(bad)

# === Segment 4 ===
import numpy as np
import pytest
import qutip
from qutip import entropy_relative, Qobj

def test_entropy_relative_non_real_eigenvalues_raises_s4_1():
    theta = 0.5
    sigma = Qobj(np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]], dtype=complex))
    rho = Qobj(np.array([[1, 0], [0, 0]], dtype=complex))
    with pytest.raises(ValueError, match='non-real eigenvalues'):
        entropy_relative(rho, sigma)

# === Segment 5 ===
import numpy as np
import pytest
import qutip
from qutip import entropy_vn, qeye

def test_entropy_vn_base_2_maximally_mixed_returns_one_s5_1():
    rho = qeye(2) / 2
    result = entropy_vn(rho, base=2)
    assert result == 1.0
    assert isinstance(result, float)

def test_entropy_vn_base_2_maximally_mixed_4dim_returns_two_s5_2():
    rho = qeye(4) / 4
    result = entropy_vn(rho, base=2)
    assert result == pytest.approx(2.0, abs=1e-12)

def test_entropy_vn_base_2_bell_state_returns_zero_s5_3():
    psi = (qutip.tensor(qutip.basis(2, 0), qutip.basis(2, 0)) + qutip.tensor(qutip.basis(2, 1), qutip.basis(2, 1))).unit()
    rho = qutip.ket2dm(psi)
    result = entropy_vn(rho, base=2)
    assert result == pytest.approx(0.0, abs=1e-12)

# === Segment 6 ===
import numpy as np
import pytest
import qutip
from qutip import entropy_linear, qeye, rand_dm, ket2dm, basis, tensor

def test_entropy_linear_pure_state_is_one_s6_1():
    psi = basis(2, 0)
    val = entropy_linear(psi)
    assert val == pytest.approx(1.0, abs=1e-12)

def test_entropy_linear_maximally_mixed_qubit_s6_2():
    rho = qeye(2) / 2
    val = entropy_linear(rho)
    assert val == pytest.approx(2.0, abs=1e-12)

def test_entropy_linear_accepts_ket_and_dm_equivalently_s6_3():
    psi = (basis(2, 0) + basis(2, 1)).unit()
    v_ket = entropy_linear(psi)
    v_dm = entropy_linear(ket2dm(psi))
    assert v_ket == pytest.approx(v_dm, abs=1e-12)

def test_entropy_linear_returns_real_scalar_s6_4():
    rho = rand_dm(3)
    val = entropy_linear(rho)
    assert np.isreal(val)
    assert np.isscalar(val) or np.ndim(val) == 0

def test_entropy_linear_bell_state_s6_5():
    psi = (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()
    val = entropy_linear(psi)
    assert val == pytest.approx(1.0, abs=1e-12)
