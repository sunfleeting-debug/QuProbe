# === Segment 0 ===
import numpy as np
import pytest
from qutip import Qobj, basis, ket2dm, sigmay, sigmax, sigmaz, tensor, qeye, entropy_vn, entropy_linear, entropy_mutual, negativity, concurrence, entropy_conditional, entangling_power, entropy_relative

def test_entropy_vn_pure_state_is_zero_s0_1_s0_1_s0_1_s0_1():
    psi = basis(2, 0)
    assert entropy_vn(psi) == pytest.approx(0.0, abs=1e-12)

def test_entropy_vn_maximally_mixed_qubit_s0_2_s0_2_s0_2_s0_2():
    rho = qeye(2) / 2
    assert entropy_vn(rho) == pytest.approx(np.log(2), abs=1e-12)
    assert entropy_vn(rho, base=2) == pytest.approx(1.0, abs=1e-12)

def test_entropy_vn_accepts_ket_and_dm_equivalently_s0_3_s0_3_s0_3_s0_3():
    psi = (basis(2, 0) + basis(2, 1)).unit()
    assert entropy_vn(psi) == pytest.approx(entropy_vn(ket2dm(psi)), abs=1e-12)

def test_entropy_vn_invalid_base_raises_s0_4_s0_4_s0_4_s0_4():
    with pytest.raises(ValueError):
        entropy_vn(qeye(2) / 2, base=10)

def test_entropy_vn_sparse_matches_dense_s0_5_s0_5_s0_5_s0_5():
    rho = qeye(2) / 2
    assert entropy_vn(rho, sparse=True) == pytest.approx(entropy_vn(rho, sparse=False), abs=1e-12)

def test_entropy_linear_pure_state_is_zero_s0_6_s0_6_s0_6_s0_6():
    assert entropy_linear(basis(2, 0)) == pytest.approx(0.0, abs=1e-12)

def test_entropy_linear_maximally_mixed_qubit_s0_7_s0_7_s0_7_s0_7():
    rho = qeye(2) / 2
    assert entropy_linear(rho) == pytest.approx(0.5, abs=1e-12)

def test_entropy_linear_ket_and_dm_agree_s0_8_s0_8_s0_8_s0_8():
    psi = (basis(2, 0) + basis(2, 1)).unit()
    assert entropy_linear(psi) == pytest.approx(entropy_linear(ket2dm(psi)), abs=1e-12)

def test_concurrence_product_state_is_zero_s0_9_s0_9_s0_9_s0_9():
    psi = tensor(basis(2, 0), basis(2, 0))
    assert concurrence(psi) == pytest.approx(0.0, abs=1e-12)

def test_concurrence_bell_state_is_one_s0_10_s0_10_s0_10_s0_10():
    psi = (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()
    assert concurrence(psi) == pytest.approx(1.0, abs=1e-12)

def test_concurrence_density_matrix_bell_s0_11_s0_11_s0_11_s0_11():
    psi = (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()
    rho = ket2dm(psi)
    assert concurrence(rho) == pytest.approx(1.0, abs=1e-12)

def test_concurrence_wrong_dims_raises_s0_12_s0_12_s0_12_s0_12():
    psi = tensor(basis(3, 0), basis(2, 0))
    with pytest.raises(Exception):
        concurrence(psi)

def test_negativity_product_state_is_zero_s0_13_s0_13_s0_13_s0_13():
    psi = tensor(basis(2, 0), basis(2, 0))
    assert negativity(psi, 0) == pytest.approx(0.0, abs=1e-12)

def test_negativity_bell_state_s0_14_s0_14_s0_14_s0_14():
    psi = (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()
    assert negativity(psi, 0) == pytest.approx(0.5, abs=1e-12)

def test_negativity_logarithmic_s0_15_s0_15_s0_15_s0_15():
    psi = (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()
    assert negativity(psi, 0, logarithmic=True) == pytest.approx(np.log2(2.0), abs=1e-12)

def test_negativity_eigenvalues_method_matches_tracenorm_s0_16_s0_16_s0_16_s0_16():
    psi = (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()
    n1 = negativity(psi, 0, method='tracenorm')
    n2 = negativity(psi, 0, method='eigenvalues')
    assert n1 == pytest.approx(n2, abs=1e-12)

def test_negativity_unknown_method_raises_s0_17_s0_17_s0_17_s0_17():
    psi = tensor(basis(2, 0), basis(2, 0))
    with pytest.raises(ValueError):
        negativity(psi, 0, method='bogus')

def test_entropy_mutual_product_state_is_zero_s0_18_s0_18_s0_18_s0_18():
    rho = ket2dm(tensor(basis(2, 0), basis(2, 0)))
    assert entropy_mutual(rho, 0, 1) == pytest.approx(0.0, abs=1e-12)

def test_entropy_mutual_bell_state_s0_19_s0_19_s0_19_s0_19():
    psi = (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()
    rho = ket2dm(psi)
    assert entropy_mutual(rho, 0, 1) == pytest.approx(2 * np.log(2), abs=1e-12)

def test_entropy_mutual_accepts_int_selections_s0_20_s0_20_s0_20_s0_20():
    psi = (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()
    rho = ket2dm(psi)
    assert entropy_mutual(rho, 0, 1) == pytest.approx(entropy_mutual(rho, [0], [1]), abs=1e-12)

def test_entropy_mutual_wrong_selection_count_raises_s0_21_s0_21_s0_21_s0_21():
    rho = ket2dm(tensor(basis(2, 0), basis(2, 0)))
    with pytest.raises(TypeError):
        entropy_mutual(rho, [0], [])

def test_entropy_mutual_ket_input_raises_s0_22_s0_22_s0_22_s0_22():
    psi = tensor(basis(2, 0), basis(2, 0))
    with pytest.raises(TypeError):
        entropy_mutual(psi, 0, 1)

def test_entropy_conditional_product_state_is_zero_s0_23_s0_23_s0_23_s0_23():
    rho = ket2dm(tensor(basis(2, 0), basis(2, 0)))
    assert entropy_conditional(rho, 1) == pytest.approx(0.0, abs=1e-12)

def test_entropy_conditional_bell_state_is_negative_s0_24_s0_24_s0_24_s0_24():
    psi = (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()
    rho = ket2dm(psi)
    assert entropy_conditional(rho, 1) == pytest.approx(-np.log(2), abs=1e-12)

def test_entropy_conditional_requires_oper_s0_25_s0_25_s0_25_s0_25():
    psi = tensor(basis(2, 0), basis(2, 0))
    with pytest.raises(TypeError):
        entropy_conditional(psi, 1)

def test_entropy_relative_identical_states_is_zero_s0_26_s0_26_s0_26_s0_26():
    rho = qeye(2) / 2
    assert entropy_relative(rho, rho) == pytest.approx(0.0, abs=1e-12)

def test_entropy_relative_pure_vs_mixed_s0_27_s0_27_s0_27_s0_27():
    psi = basis(2, 0)
    rho = ket2dm(psi)
    sigma = qeye(2) / 2
    expected = np.log(2)
    assert entropy_relative(rho, sigma) == pytest.approx(expected, abs=1e-12)

def test_entropy_relative_base2_s0_28_s0_28_s0_28_s0_28():
    rho = ket2dm(basis(2, 0))
    sigma = qeye(2) / 2
    assert entropy_relative(rho, sigma, base=2) == pytest.approx(1.0, abs=1e-12)

def test_entropy_relative_invalid_base_raises_s0_29_s0_29_s0_29_s0_29():
    rho = qeye(2) / 2
    with pytest.raises(ValueError):
        entropy_relative(rho, rho, base=10)

def test_entropy_relative_mismatched_dims_raises_s0_30_s0_30_s0_30_s0_30():
    rho = qeye(2) / 2
    sigma = qeye(3) / 3
    with pytest.raises(ValueError):
        entropy_relative(rho, sigma)

def test_entropy_relative_non_dm_raises_s0_31_s0_31_s0_31_s0_31():
    rho = qeye(2) / 2
    with pytest.raises(TypeError):
        entropy_relative(rho, basis(2, 0).dag())

def test_entangling_power_identity_is_zero_s0_32_s0_32_s0_32_s0_32():
    U = qeye([2, 2])
    assert entangling_power(U) == pytest.approx(0.0, abs=1e-12)

def test_entangling_power_cnot_is_positive_s0_33_s0_33_s0_33_s0_33():
    from qutip import sigmax
    P0 = ket2dm(basis(2, 0))
    P1 = ket2dm(basis(2, 1))
    U = tensor(P0, qeye(2)) + tensor(P1, sigmax())
    val = entangling_power(U)
    assert val > 0
    assert val <= 1.0

def test_entangling_power_requires_operator_s0_34_s0_34_s0_34_s0_34():
    psi = tensor(basis(2, 0), basis(2, 0))
    with pytest.raises(Exception):
        entangling_power(psi)

def test_entangling_power_wrong_dims_raises_s0_35_s0_35_s0_35_s0_35():
    U = qeye(3)
    with pytest.raises(Exception):
        entangling_power(U)
import numpy as np
import pytest
from qutip import Qobj, basis, ket2dm, tensor, sigmay, sigmax, qeye, rand_ket, rand_dm, entropy_vn, entropy_linear, entropy_mutual, negativity, concurrence, entropy_conditional, entangling_power, entropy_relative

def test_entropy_vn_ket_input_s1_1_s0_36_s0_36_s0_36():
    psi = basis(2, 0)
    assert entropy_vn(psi) == pytest.approx(0.0, abs=1e-12)

def test_entropy_vn_bra_input_s1_2_s0_37_s0_37_s0_37():
    psi = basis(2, 0).dag()
    assert entropy_vn(psi) == pytest.approx(0.0, abs=1e-12)

def test_entropy_vn_base_2_maximally_mixed_s1_3_s0_38_s0_38_s0_38():
    rho = qeye(2) / 2
    assert entropy_vn(rho, base=2) == pytest.approx(1.0, abs=1e-12)

def test_entropy_vn_base_e_maximally_mixed_s1_4_s0_39_s0_39_s0_39():
    rho = qeye(2) / 2
    assert entropy_vn(rho, base=np.e) == pytest.approx(np.log(2), abs=1e-12)

def test_entropy_vn_invalid_base_raises_s1_5_s0_40_s0_40_s0_40():
    rho = qeye(2) / 2
    with pytest.raises(ValueError, match='Base must be 2 or e'):
        entropy_vn(rho, base=10)

def test_entropy_vn_sparse_flag_s1_6_s0_41_s0_41_s0_41():
    rho = qeye(3) / 3
    dense = entropy_vn(rho, sparse=False)
    sparse = entropy_vn(rho, sparse=True)
    assert dense == pytest.approx(sparse, abs=1e-12)

def test_entropy_vn_pure_state_zero_s1_7_s0_42_s0_42_s0_42():
    psi = rand_ket(4)
    assert entropy_vn(psi) == pytest.approx(0.0, abs=1e-10)

def test_entropy_linear_pure_state_s1_8_s0_43_s0_43_s0_43():
    psi = basis(2, 0)
    assert entropy_linear(psi) == pytest.approx(0.0, abs=1e-12)

def test_entropy_linear_maximally_mixed_s1_9_s0_44_s0_44_s0_44():
    rho = qeye(2) / 2
    assert entropy_linear(rho) == pytest.approx(0.5, abs=1e-12)

def test_entropy_linear_bra_input_s1_10_s0_45_s0_45_s0_45():
    psi = basis(2, 1).dag()
    assert entropy_linear(psi) == pytest.approx(0.0, abs=1e-12)

def test_concurrence_bell_state_s1_11_s0_46_s0_46_s0_46():
    psi = (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()
    assert concurrence(psi) == pytest.approx(1.0, abs=1e-10)

def test_concurrence_product_state_s1_12_s0_47_s0_47_s0_47():
    psi = tensor(basis(2, 0), basis(2, 1))
    assert concurrence(psi) == pytest.approx(0.0, abs=1e-10)

def test_concurrence_bra_input_s1_13_s0_48_s0_48_s0_48():
    psi = (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()
    bra = psi.dag()
    assert concurrence(bra) == pytest.approx(1.0, abs=1e-10)

def test_concurrence_bad_ket_dims_raises_s1_14_s0_49_s0_49_s0_49():
    psi = basis(3, 0)
    with pytest.raises(Exception, match='two qubits'):
        concurrence(psi)

def test_concurrence_bad_oper_dims_raises_s1_15_s0_50_s0_50_s0_50():
    rho = qeye(3) / 3
    with pytest.raises(Exception, match='two qubits'):
        concurrence(rho)

def test_concurrence_dm_input_s1_16_s0_51_s0_51_s0_51():
    psi = (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()
    rho = ket2dm(psi)
    assert concurrence(rho) == pytest.approx(1.0, abs=1e-10)

def test_negativity_bell_state_tracenorm_s1_17_s0_52_s0_52_s0_52():
    psi = (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()
    assert negativity(psi, 0) == pytest.approx(0.5, abs=1e-10)

def test_negativity_bell_state_eigenvalues_s1_18_s0_53_s0_53_s0_53():
    psi = (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()
    assert negativity(psi, 0, method='eigenvalues') == pytest.approx(0.5, abs=1e-10)

def test_negativity_logarithmic_s1_19_s0_54_s0_54_s0_54():
    psi = (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()
    val = negativity(psi, 0, logarithmic=True)
    assert val == pytest.approx(np.log2(2), abs=1e-10)

def test_negativity_product_state_zero_s1_20_s0_55_s0_55_s0_55():
    psi = tensor(basis(2, 0), basis(2, 1))
    assert negativity(psi, 0) == pytest.approx(0.0, abs=1e-10)

def test_negativity_unknown_method_raises_s1_21_s0_56_s0_56_s0_56():
    psi = (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()
    with pytest.raises(ValueError, match='Unknown method'):
        negativity(psi, 0, method='bogus')

def test_negativity_bra_input_s1_22_s0_57_s0_57_s0_57():
    psi = (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()
    bra = psi.dag()
    assert negativity(bra, 0) == pytest.approx(0.5, abs=1e-10)

def test_entropy_mutual_bell_state_s1_23_s0_58_s0_58_s0_58():
    psi = (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()
    rho = ket2dm(psi)
    val = entropy_mutual(rho, 0, 1)
    assert val == pytest.approx(2 * np.log(2), abs=1e-10)

def test_entropy_mutual_int_selections_s1_24_s0_59_s0_59_s0_59():
    psi = (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()
    rho = ket2dm(psi)
    val = entropy_mutual(rho, 0, 1, base=2)
    assert val == pytest.approx(2.0, abs=1e-10)

def test_entropy_mutual_ket_raises_typeerror_s1_25_s0_60_s0_60_s0_60():
    psi = tensor(basis(2, 0), basis(2, 0))
    with pytest.raises(TypeError, match='density matrix'):
        entropy_mutual(psi, 0, 1)

def test_entropy_mutual_wrong_selection_count_raises_s1_26_s0_61_s0_61_s0_61():
    psi = (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()
    rho = ket2dm(psi)
    with pytest.raises(TypeError, match='Number of selected components'):
        entropy_mutual(rho, 0, [0, 1])

def test_entropy_relative_identical_states_s1_27_s0_62_s0_62_s0_62():
    rho = qeye(2) / 2
    assert entropy_relative(rho, rho) == pytest.approx(0.0, abs=1e-10)

def test_entropy_relative_ket_inputs_s1_28_s0_63_s0_63_s0_63():
    psi = basis(2, 0)
    phi = basis(2, 0)
    assert entropy_relative(psi, phi) == pytest.approx(0.0, abs=1e-10)

def test_entropy_relative_base_2_s1_29_s0_64_s0_64_s0_64():
    rho = basis(2, 0) * basis(2, 0).dag()
    sigma = qeye(2) / 2
    val = entropy_relative(rho, sigma, base=2)
    assert val == pytest.approx(1.0, abs=1e-10)

def test_entropy_relative_invalid_base_raises_s1_30_s0_65_s0_65_s0_65():
    rho = qeye(2) / 2
    with pytest.raises(ValueError, match='Base must be 2 or e'):
        entropy_relative(rho, rho, base=10)

def test_entropy_relative_mismatched_dims_raises_s1_31_s0_66_s0_66_s0_66():
    rho = qeye(2) / 2
    sigma = qeye(3) / 3
    with pytest.raises(ValueError, match='same shape and dims'):
        entropy_relative(rho, sigma)

def test_entropy_relative_non_dm_raises_s1_32_s0_67_s0_67_s0_67():
    rho = qeye(2) / 2
    bra = basis(2, 0).dag()
    with pytest.raises(TypeError, match='density matrices'):
        entropy_relative(rho, bra)

def test_entropy_relative_infinite_when_sigma_singular_s1_33_s0_68_s0_68_s0_68():
    rho = basis(2, 0) * basis(2, 0).dag()
    sigma = basis(2, 1) * basis(2, 1).dag()
    val = entropy_relative(rho, sigma)
    assert np.isinf(val)

def test_entropy_conditional_bell_state_s1_34_s0_69_s0_69_s0_69():
    psi = (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()
    rho = ket2dm(psi)
    val = entropy_conditional(rho, 1)
    assert val == pytest.approx(-np.log(2), abs=1e-10)

def test_entropy_conditional_int_selection_s1_35_s0_70_s0_70_s0_70():
    psi = (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()
    rho = ket2dm(psi)
    val = entropy_conditional(rho, 1, base=2)
    assert val == pytest.approx(-1.0, abs=1e-10)

def test_entropy_conditional_ket_raises_s1_36_s0_71_s0_71_s0_71():
    psi = tensor(basis(2, 0), basis(2, 0))
    with pytest.raises(TypeError, match='density matrix'):
        entropy_conditional(psi, 1)

def test_entangling_power_identity_zero_s1_37_s0_72_s0_72_s0_72():
    U = qeye([2, 2])
    assert entangling_power(U) == pytest.approx(0.0, abs=1e-10)

def test_entangling_power_cnot_s1_38_s0_73_s0_73_s0_73():
    from qutip.core.gates import cnot
    U = cnot()
    val = entangling_power(U)
    assert val == pytest.approx(2.0 / 9.0, abs=1e-10)

def test_entangling_power_non_operator_raises_s1_39_s0_74_s0_74_s0_74():
    psi = tensor(basis(2, 0), basis(2, 0))
    with pytest.raises(Exception, match='operator'):
        entangling_power(psi)

def test_entangling_power_wrong_dims_raises_s1_40_s0_75_s0_75_s0_75():
    U = qeye(3)
    with pytest.raises(Exception, match='two-qubit gate'):
        entangling_power(U)
import numpy as np
import pytest
from qutip import basis, tensor, ket2dm, qeye
from qutip.entropy import concurrence

def test_concurrence_partial_entanglement_s1_41_s1_1_s0_76_s0_76():
    p = 0.5
    bell = (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()
    rho = p * ket2dm(bell) + (1 - p) * qeye([2, 2]) / 4
    val = concurrence(rho)
    assert val == pytest.approx(0.25, abs=1e-10)

def test_concurrence_werner_p_high_s1_42_s1_2_s0_77_s0_77():
    p = 0.8
    bell = (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()
    rho = p * ket2dm(bell) + (1 - p) * qeye([2, 2]) / 4
    val = concurrence(rho)
    assert val == pytest.approx(0.7, abs=1e-10)
import numpy as np
import pytest
from qutip import basis, tensor, ket2dm, qeye
from qutip.entropy import entropy_mutual

def test_entropy_mutual_bell_state_s1_43_s2_1_s1_1_s0_78():
    p = 0.5
    bell = (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()
    rho = p * ket2dm(bell) + (1 - p) * qeye([2, 2]) / 4
    val = entropy_mutual(rho, 0, 1)
    from qutip.entropy import entropy_vn
    from qutip import ptrace
    rhoA = ptrace(rho, 0)
    rhoB = ptrace(rho, 1)
    expected = entropy_vn(rhoA) + entropy_vn(rhoB) - entropy_vn(rho)
    assert val == pytest.approx(expected, abs=1e-10)
    mutant_val = entropy_vn(rhoA) + entropy_vn(rhoB) + entropy_vn(rho)
    assert val < mutant_val - 1e-06

def test_entropy_mutual_product_state_s1_44_s2_2_s1_2_s0_79():
    psi = tensor(basis(2, 0), basis(2, 0))
    rho = ket2dm(psi)
    val = entropy_mutual(rho, 0, 1)
    assert val == pytest.approx(0.0, abs=1e-10)

# === Segment 1 ===
import numpy as np
import pytest
from qutip import Qobj
from qutip.entropy import entropy_vn

class _TrickyEigenvalues(np.ndarray):
    """ndarray subclass where __le__ and __lt__ differ for a specific element."""

    def __new__(cls, input_array):
        obj = np.asarray(input_array).view(cls)
        return obj

    def __lt__(self, other):
        result = np.asarray(super().__lt__(other)).copy()
        result[1] = False
        return result

    def __le__(self, other):
        result = np.asarray(super().__le__(other)).copy()
        result[1] = True
        return result

def test_entropy_vn_comparison_operator_boundary_s1_1(monkeypatch):
    rho = Qobj(np.diag([0.5, 0.5]))
    tricky = _TrickyEigenvalues(np.array([0.5, 0.5]))

    def fake_eigenenergies(sparse=False):
        return tricky
    monkeypatch.setattr(rho, 'eigenenergies', fake_eigenenergies)
    val = entropy_vn(rho, base=np.e)
    expected = np.log(2)
    assert val == pytest.approx(expected, abs=1e-10)
