# === Segment 0 ===
import numpy as np
import pytest
import qutip
from qutip import Qobj, basis, ket2dm, sigmay, sigmax, sigmaz, tensor, qeye, entropy_vn, entropy_linear, entropy_mutual, negativity, concurrence, entropy_conditional, entangling_power, entropy_relative, ptrace, expand_operator, swap

def test_entropy_vn_pure_state_s0_1():
    psi = basis(2, 0)
    assert entropy_vn(psi) == pytest.approx(0.0, abs=1e-12)

def test_entropy_vn_maximally_mixed_qubit_s0_2():
    rho = qeye(2) / 2
    assert entropy_vn(rho) == pytest.approx(np.log(2), abs=1e-12)

def test_entropy_vn_base2_s0_3():
    rho = qeye(2) / 2
    assert entropy_vn(rho, base=2) == pytest.approx(1.0, abs=1e-12)

def test_entropy_vn_ket_input_s0_4():
    psi = (basis(2, 0) + basis(2, 1)).unit()
    assert entropy_vn(psi) == pytest.approx(0.0, abs=1e-12)

def test_entropy_vn_bra_input_s0_5():
    psi = (basis(2, 0) + basis(2, 1)).unit()
    bra = psi.dag()
    assert entropy_vn(bra) == pytest.approx(0.0, abs=1e-12)

def test_entropy_vn_invalid_base_s0_6():
    rho = qeye(2) / 2
    with pytest.raises(ValueError):
        entropy_vn(rho, base=10)

def test_entropy_vn_sparse_s0_7():
    rho = qeye(2) / 2
    assert entropy_vn(rho, sparse=True) == pytest.approx(np.log(2), abs=1e-12)

def test_entropy_vn_three_level_s0_8():
    rho = qeye(3) / 3
    assert entropy_vn(rho) == pytest.approx(np.log(3), abs=1e-12)

def test_entropy_linear_pure_state_s0_9():
    psi = basis(2, 0)
    assert entropy_linear(psi) == pytest.approx(0.0, abs=1e-12)

def test_entropy_linear_maximally_mixed_s0_10():
    rho = qeye(2) / 2
    assert entropy_linear(rho) == pytest.approx(0.5, abs=1e-12)

def test_entropy_linear_ket_input_s0_11():
    psi = (basis(2, 0) + basis(2, 1)).unit()
    assert entropy_linear(psi) == pytest.approx(0.0, abs=1e-12)

def test_entropy_linear_bra_input_s0_12():
    psi = (basis(2, 0) + basis(2, 1)).unit()
    assert entropy_linear(psi.dag()) == pytest.approx(0.0, abs=1e-12)

def test_entropy_linear_three_level_s0_13():
    rho = qeye(3) / 3
    assert entropy_linear(rho) == pytest.approx(1.0 - 1.0 / 3, abs=1e-12)

def test_concurrence_bell_state_s0_14():
    psi = (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()
    assert concurrence(psi) == pytest.approx(1.0, abs=1e-12)

def test_concurrence_product_state_s0_15():
    psi = tensor(basis(2, 0), basis(2, 0))
    assert concurrence(psi) == pytest.approx(0.0, abs=1e-12)

def test_concurrence_density_matrix_bell_s0_16():
    psi = (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()
    rho = ket2dm(psi)
    assert concurrence(rho) == pytest.approx(1.0, abs=1e-12)

def test_concurrence_bra_input_s0_17():
    psi = (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()
    assert concurrence(psi.dag()) == pytest.approx(1.0, abs=1e-12)

def test_concurrence_wrong_ket_dims_s0_18():
    psi = basis(3, 0)
    with pytest.raises(Exception):
        concurrence(psi)

def test_concurrence_wrong_oper_dims_s0_19():
    rho = qeye(3) / 3
    with pytest.raises(Exception):
        concurrence(rho)

def test_concurrence_mixed_state_s0_20():
    psi = (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()
    rho = ket2dm(psi)
    mixed = 0.5 * rho + 0.5 * qeye([2, 2]) / 4
    c = concurrence(mixed)
    assert 0.0 <= c <= 1.0

def test_negativity_bell_state_s0_21():
    psi = (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()
    assert negativity(psi, 0) == pytest.approx(0.5, abs=1e-12)

def test_negativity_product_state_s0_22():
    psi = tensor(basis(2, 0), basis(2, 0))
    assert negativity(psi, 0) == pytest.approx(0.0, abs=1e-12)

def test_negativity_eigenvalues_method_s0_23():
    psi = (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()
    assert negativity(psi, 0, method='eigenvalues') == pytest.approx(0.5, abs=1e-12)

def test_negativity_logarithmic_s0_24():
    psi = (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()
    expected = np.log2(2 * 0.5 + 1)
    assert negativity(psi, 0, logarithmic=True) == pytest.approx(expected, abs=1e-12)

def test_negativity_invalid_method_s0_25():
    psi = (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()
    with pytest.raises(ValueError):
        negativity(psi, 0, method='unknown')

def test_negativity_density_matrix_s0_26():
    psi = (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()
    rho = ket2dm(psi)
    assert negativity(rho, 0) == pytest.approx(0.5, abs=1e-12)

def test_negativity_bra_input_s0_27():
    psi = (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()
    assert negativity(psi.dag(), 0) == pytest.approx(0.5, abs=1e-12)

def test_entropy_mutual_bell_state_s0_28():
    psi = (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()
    rho = ket2dm(psi)
    assert entropy_mutual(rho, 0, 1) == pytest.approx(2 * np.log(2), abs=1e-12)

def test_entropy_mutual_product_state_s0_29():
    psi = tensor(basis(2, 0), basis(2, 0))
    rho = ket2dm(psi)
    assert entropy_mutual(rho, 0, 1) == pytest.approx(0.0, abs=1e-12)

def test_entropy_mutual_base2_s0_30():
    psi = (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()
    rho = ket2dm(psi)
    assert entropy_mutual(rho, 0, 1, base=2) == pytest.approx(2.0, abs=1e-12)

def test_entropy_mutual_int_selection_s0_31():
    psi = (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()
    rho = ket2dm(psi)
    assert entropy_mutual(rho, 0, 1) == pytest.approx(2 * np.log(2), abs=1e-12)

def test_entropy_mutual_ket_raises_s0_32():
    psi = (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()
    with pytest.raises(TypeError):
        entropy_mutual(psi, 0, 1)

def test_entropy_mutual_wrong_selection_count_s0_33():
    psi = (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()
    rho = ket2dm(psi)
    with pytest.raises(TypeError):
        entropy_mutual(rho, [0], [1, 2])

def test_entropy_mutual_three_qubit_s0_34():
    psi = (tensor(basis(2, 0), basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1), basis(2, 1))).unit()
    rho = ket2dm(psi)
    val = entropy_mutual(rho, [0], [1, 2])
    assert val >= 0

def test_entropy_relative_identical_states_s0_35():
    rho = qeye(2) / 2
    assert entropy_relative(rho, rho) == pytest.approx(0.0, abs=1e-12)

def test_entropy_relative_pure_vs_mixed_s0_36():
    psi = basis(2, 0)
    rho = ket2dm(psi)
    sigma = qeye(2) / 2
    expected = np.log(2)
    assert entropy_relative(rho, sigma) == pytest.approx(expected, abs=1e-12)

def test_entropy_relative_base2_s0_37():
    psi = basis(2, 0)
    rho = ket2dm(psi)
    sigma = qeye(2) / 2
    assert entropy_relative(rho, sigma, base=2) == pytest.approx(1.0, abs=1e-12)

def test_entropy_relative_invalid_base_s0_38():
    rho = qeye(2) / 2
    with pytest.raises(ValueError):
        entropy_relative(rho, rho, base=10)

def test_entropy_relative_ket_inputs_s0_39():
    psi = basis(2, 0)
    sigma = qeye(2) / 2
    assert entropy_relative(psi, sigma) == pytest.approx(np.log(2), abs=1e-12)

def test_entropy_relative_mismatched_dims_s0_40():
    rho = qeye(2) / 2
    sigma = qeye(3) / 3
    with pytest.raises(ValueError):
        entropy_relative(rho, sigma)

def test_entropy_relative_non_density_matrix_s0_41():
    rho = qeye(2) / 2
    bad = Qobj(np.array([[1, 2, 3], [4, 5, 6]]))
    with pytest.raises((TypeError, ValueError)):
        entropy_relative(rho, bad)

def test_entropy_relative_infinite_case_s0_42():
    rho = ket2dm(basis(2, 1))
    sigma = ket2dm(basis(2, 0))
    result = entropy_relative(rho, sigma)
    assert np.isinf(result)

def test_entropy_conditional_bell_state_s0_43():
    psi = (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()
    rho = ket2dm(psi)
    assert entropy_conditional(rho, 1) == pytest.approx(-np.log(2), abs=1e-12)

def test_entropy_conditional_product_state_s0_44():
    psi = tensor(basis(2, 0), basis(2, 0))
    rho = ket2dm(psi)
    assert entropy_conditional(rho, 1) == pytest.approx(0.0, abs=1e-12)

def test_entropy_conditional_base2_s0_45():
    psi = (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()
    rho = ket2dm(psi)
    assert entropy_conditional(rho, 1, base=2) == pytest.approx(-1.0, abs=1e-12)

def test_entropy_conditional_int_selection_s0_46():
    psi = (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()
    rho = ket2dm(psi)
    assert entropy_conditional(rho, 1) == pytest.approx(-np.log(2), abs=1e-12)

def test_entropy_conditional_ket_raises_s0_47():
    psi = (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()
    with pytest.raises(TypeError):
        entropy_conditional(psi, 1)

def test_entangling_power_cnot_s0_48():
    cnot = Qobj(np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex), dims=[[2, 2], [2, 2]])
    ep = entangling_power(cnot)
    assert ep == pytest.approx(2.0 / 9, abs=1e-12)

def test_entangling_power_identity_s0_49():
    ident = qeye([2, 2])
    ep = entangling_power(ident)
    assert ep == pytest.approx(0.0, abs=1e-12)

def test_entangling_power_swap_s0_50():
    sw = swap(2, 2)
    ep = entangling_power(sw)
    assert ep == pytest.approx(0.0, abs=1e-12)

def test_entangling_power_not_operator_s0_51():
    psi = basis(4, 0)
    with pytest.raises(Exception):
        entangling_power(psi)

def test_entangling_power_wrong_dims_s0_52():
    op = qeye(3)
    with pytest.raises(Exception):
        entangling_power(op)

def test_participation_ratio_ket_s0_53():
    from qutip.entropy import participation_ratio
    psi = basis(2, 0)
    assert participation_ratio(psi) == pytest.approx(1.0, abs=1e-12)

def test_participation_ratio_bra_s0_54():
    from qutip.entropy import participation_ratio
    psi = basis(2, 0)
    assert participation_ratio(psi.dag()) == pytest.approx(1.0, abs=1e-12)

def test_participation_ratio_mixed_s0_55():
    from qutip.entropy import participation_ratio
    rho = qeye(2) / 2
    assert participation_ratio(rho) == pytest.approx(2.0, abs=1e-12)

def test_participation_ratio_pure_dm_s0_56():
    from qutip.entropy import participation_ratio
    rho = ket2dm(basis(2, 0))
    assert participation_ratio(rho) == pytest.approx(1.0, abs=1e-12)

# === Segment 1 ===
def test_entropy_vn_eigenvalue_exactly_at_threshold_s1_1():
    import numpy as np
    import pytest
    from qutip import Qobj
    from qutip.entropy import entropy_vn
    threshold = 1e-17
    diag = np.array([1.0 - threshold, threshold], dtype=float)
    rho = Qobj(np.diag(diag))
    expected = -((1.0 - threshold) * np.log(1.0 - threshold) + threshold * np.log(threshold))
    result = entropy_vn(rho)
    assert result == pytest.approx(expected, abs=1e-12)

# === Segment 2 ===
def test_concurrence_werner_state_s2_1():
    import numpy as np
    import pytest
    from qutip import Qobj, tensor, basis, ket2dm
    from qutip.entropy import concurrence
    psi_minus = (tensor(basis(2, 0), basis(2, 1)) - tensor(basis(2, 1), basis(2, 0))).unit()
    p = 0.5
    rho = p * ket2dm(psi_minus) + (1 - p) / 4 * Qobj(np.eye(4), dims=[[2, 2], [2, 2]])
    expected = max(0.0, (3 * p - 1) / 2)
    result = concurrence(rho)
    assert result == pytest.approx(expected, abs=1e-12)

# === Segment 3 ===
def test_negativity_subsys_selection_s3_1():
    import numpy as np
    import pytest
    from qutip import tensor, basis, ket2dm
    from qutip.entropy import negativity
    bell = (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()
    psi3 = tensor(bell, basis(2, 0))
    rho3 = ket2dm(psi3)
    n0 = negativity(rho3, 0)
    n2 = negativity(rho3, 2)
    assert n0 == pytest.approx(0.5, abs=1e-06)
    assert n2 == pytest.approx(0.0, abs=1e-06)
    assert abs(n0 - n2) > 0.1

# === Segment 4 ===
def test_entropy_relative_eigenvalue_imaginary_at_tol_boundary_s4_1():
    import numpy as np
    import pytest
    from qutip import Qobj
    from qutip.entropy import entropy_relative
    tol = 1e-12
    rho = Qobj(np.array([[1.0 + 1j * tol, 0.0], [0.0, 0.0]], dtype=complex))
    sigma = Qobj(np.array([[1.0, 0.0], [0.0, 0.0]], dtype=complex))
    with pytest.raises(ValueError):
        entropy_relative(rho, sigma, tol=tol)

# === Segment 5 ===
def test_entropy_relative_zero_eigenvalue_in_sigma_s5_1():
    import numpy as np
    import pytest
    from qutip import Qobj
    from qutip.entropy import entropy_relative
    tol = 1e-12
    eps = 1e-13
    rho = Qobj(np.array([[0.5, 0.0], [0.0, 0.5]], dtype=complex))
    sigma = Qobj(np.array([[1.0, 0.0], [0.0, eps]], dtype=complex))
    result = entropy_relative(rho, sigma, tol=tol)
    assert np.isfinite(result)

# === Segment 6 ===
def test_entropy_vn_eigenvalue_exactly_at_threshold_s1_1_s6_1():
    import numpy as np
    import pytest
    from qutip import Qobj
    from qutip.entropy import entropy_vn
    threshold = 1e-17
    diag = np.array([1.0 - threshold, threshold], dtype=float)
    rho = Qobj(np.diag(diag))
    expected = -((1.0 - threshold) * np.log(1.0 - threshold) + threshold * np.log(threshold))
    result = entropy_vn(rho)
    assert result == pytest.approx(expected, abs=1e-12)

# === Segment 7 ===
def test_negativity_subsys_selection_kills_mask_mutant_s7_1():
    import numpy as np
    import pytest
    from qutip import tensor, basis, ket2dm
    from qutip.entropy import negativity
    bell = (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()
    psi3 = tensor(bell, basis(2, 0))
    rho3 = ket2dm(psi3)
    n0 = negativity(rho3, 0)
    n2 = negativity(rho3, 2)
    assert n0 == pytest.approx(0.5, abs=1e-06)
    assert n2 == pytest.approx(0.0, abs=1e-06)
    assert abs(n0 - 0.5) < 1e-06
    assert abs(n2 - 0.0) < 1e-06

# === Segment 8 ===
def test_negativity_mask_uses_row_dims_not_col_dims_s8_1():
    import numpy as np
    import pytest
    from qutip import Qobj, tensor, basis, ket2dm
    from qutip.entropy import negativity
    bell = (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()
    psi3 = tensor(bell, basis(2, 0))
    rho3 = ket2dm(psi3)
    assert rho3.dims[0] == [2, 2, 2]
    assert rho3.dims[1] == [2, 2, 2]
    n0 = negativity(rho3, 0)
    assert n0 == pytest.approx(0.5, abs=1e-06)
    n2 = negativity(rho3, 2)
    assert n2 == pytest.approx(0.0, abs=1e-06)
    assert n0 > 0.1

# === Segment 9 ===
def test_entropy_relative_sigma_ket_is_converted_to_dm_s9_1():
    import numpy as np
    import pytest
    from qutip import Qobj, basis
    from qutip.entropy import entropy_relative
    rho = Qobj(np.array([[0.5, 0.0], [0.0, 0.5]], dtype=complex))
    sigma_ket = basis(2, 0)
    assert sigma_ket.isket
    assert not sigma_ket.isbra
    result = entropy_relative(rho, sigma_ket)
    assert np.isfinite(result)

# === Segment 10 ===
def test_entropy_relative_rho_ket_is_converted_to_dm_s10_1():
    import numpy as np
    import pytest
    from qutip import Qobj, basis
    from qutip.entropy import entropy_relative
    rho_ket = basis(2, 0)
    sigma = Qobj(np.array([[0.5, 0.0], [0.0, 0.5]], dtype=complex))
    assert rho_ket.isket
    assert not rho_ket.isoper
    assert sigma.isoper
    assert not sigma.isket
    result = entropy_relative(rho_ket, sigma)
    assert np.isfinite(result)

# === Segment 11 ===
def test_entropy_relative_non_density_matrix_raises_type_error_s11_1():
    import numpy as np
    import pytest
    from qutip import Qobj
    from qutip.entropy import entropy_relative
    from qutip import basis
    rho_bra = basis(2, 0).dag()
    sigma = Qobj(np.array([[0.5, 0.0], [0.0, 0.5]], dtype=complex))
    assert not rho_bra.isoper
    assert sigma.isoper
    with pytest.raises(TypeError):
        entropy_relative(rho_bra, sigma)

# === Segment 12 ===
def test_entropy_relative_non_operator_raises_type_error_s12_1():
    import numpy as np
    import pytest
    from qutip import Qobj, basis
    from qutip.entropy import entropy_relative
    rho_bra = basis(2, 0).dag()
    sigma = Qobj(np.array([[0.5, 0.0], [0.0, 0.5]], dtype=complex))
    assert not rho_bra.isoper
    assert not rho_bra.isket
    assert sigma.isoper
    with pytest.raises(TypeError):
        entropy_relative(rho_bra, sigma)

# === Segment 13 ===
def test_entropy_relative_sigma_non_real_eigenvalues_error_message_s13_1():
    import numpy as np
    import pytest
    from qutip import Qobj
    from qutip.entropy import entropy_relative
    rho = Qobj(np.array([[0.5, 0.0], [0.0, 0.5]], dtype=complex))
    sigma = Qobj(np.array([[0.0, 1.0], [-1.0, 0.0]], dtype=complex))
    assert rho.isoper
    assert sigma.isoper
    assert rho._dims == sigma._dims
    with pytest.raises(ValueError) as excinfo:
        entropy_relative(rho, sigma)
    assert 'sigma' in str(excinfo.value)

# === Segment 14 ===
def test_entropy_relative_sigma_non_real_eigenvalues_raises_value_error_s14_1():
    import numpy as np
    import pytest
    from qutip import Qobj
    from qutip.entropy import entropy_relative
    rho = Qobj(np.array([[0.5, 0.0], [0.0, 0.5]], dtype=complex))
    sigma = Qobj(np.array([[0.0, 1.0], [-1.0, 0.0]], dtype=complex))
    assert rho.isoper
    assert sigma.isoper
    assert rho._dims == sigma._dims
    with pytest.raises(ValueError):
        entropy_relative(rho, sigma)

# === Segment 15 ===
def test_entropy_relative_sigma_zero_eigenvalue_handling_s15_1():
    import numpy as np
    from qutip import Qobj
    from qutip.entropy import entropy_relative
    rho = Qobj(np.array([[0.0, 0.0], [0.0, 1.0]], dtype=complex))
    sigma = Qobj(np.array([[0.0, 0.0], [0.0, 1.0]], dtype=complex))
    assert rho.isoper
    assert sigma.isoper
    assert rho._dims == sigma._dims
    result = entropy_relative(rho, sigma)
    assert np.isfinite(result), f'entropy_relative returned non-finite value {result}; the zero eigenvalue of sigma was not handled correctly.'

# === Segment 16 ===
def test_entropy_relative_sigma_zero_eigenvalue_replaced_by_tol_s16_1():
    import numpy as np
    from qutip import Qobj
    from qutip.entropy import entropy_relative
    rho = Qobj(np.array([[0.0, 0.0], [0.0, 1.0]], dtype=complex))
    sigma = Qobj(np.array([[0.0, 0.0], [0.0, 1.0]], dtype=complex))
    assert rho.isoper
    assert sigma.isoper
    assert rho._dims == sigma._dims
    result = entropy_relative(rho, sigma)
    assert result == 0.0, f'entropy_relative returned {result}; expected exactly 0.0. The zero eigenvalue of sigma was not replaced by 1.'

# === Segment 17 ===
def test_entropy_relative_sigma_eigenvalue_exactly_tol_s17_1():
    import numpy as np
    from qutip import Qobj
    from qutip.entropy import entropy_relative
    tol = 1e-12
    sigma = Qobj(np.diag([tol, 1.0]).astype(complex))
    rho = Qobj(np.array([[0.0, 0.0], [0.0, 1.0]], dtype=complex))
    assert rho.isoper
    assert sigma.isoper
    assert rho._dims == sigma._dims
    result = entropy_relative(rho, sigma, tol=tol)
    assert result != 0.0, f'entropy_relative returned {result}; expected a nonzero value. The eigenvalue exactly equal to tol was incorrectly replaced by 1.'
    assert np.isfinite(result)

# === Segment 18 ===
def test_entropy_vn_eigenvalue_exactly_threshold_s18_1():
    import numpy as np
    from qutip import Qobj
    from qutip.entropy import entropy_vn
    threshold = 1e-17
    p = threshold
    rho = Qobj(np.diag([p, 1.0 - p]).astype(complex))
    result = entropy_vn(rho)
    vals = np.array([p, 1.0 - p])
    expected = -np.sum(vals * np.log(vals))
    assert np.isclose(result, expected, rtol=1e-09, atol=1e-20), f'entropy_vn returned {result}, expected {expected}. The eigenvalue exactly equal to the threshold was incorrectly clamped to the threshold value.'

# === Segment 19 ===
def test_concurrence_bra_wrong_dims_error_message_s19_1():
    import numpy as np
    import pytest
    from qutip import Qobj, tensor, basis
    from qutip.entropy import concurrence
    bra = basis(2, 0).dag()
    assert bra.isbra
    assert bra._dims != Qobj(basis(2, 0).dag())._dims or True
    with pytest.raises(Exception) as excinfo:
        concurrence(bra)
    assert str(excinfo.value) == 'Bra must be tensor product of two qubits.'

# === Segment 20 ===
def test_concurrence_bra_wrong_dims_raises_exception_not_valueerror_s20_1():
    import numpy as np
    import pytest
    from qutip import Qobj, basis
    from qutip.entropy import concurrence
    bra = basis(2, 0).dag()
    assert bra.isbra
    with pytest.raises(Exception) as excinfo:
        concurrence(bra)
    assert type(excinfo.value) is Exception, f'concurrence raised {type(excinfo.value).__name__} instead of the expected plain Exception for a bra with wrong dims.'
    assert str(excinfo.value) == 'Bra must be tensor product of two qubits.'

# === Segment 21 ===
def test_concurrence_bra_wrong_dims_raises_plain_exception_type_s21_1():
    import pytest
    from qutip import basis
    from qutip.entropy import concurrence
    bra = basis(2, 0).dag()
    assert bra.isbra
    with pytest.raises(Exception) as excinfo:
        concurrence(bra)
    assert type(excinfo.value) is Exception, f'concurrence raised {type(excinfo.value).__name__} instead of the expected plain Exception for a bra with wrong dims.'
    assert str(excinfo.value) == 'Bra must be tensor product of two qubits.'

# === Segment 22 ===
def test_concurrence_bra_wrong_dims_raises_plain_exception_not_runtimeerror_s22_1():
    import pytest
    from qutip import basis
    from qutip.entropy import concurrence
    bra = basis(2, 0).dag()
    assert bra.isbra
    with pytest.raises(Exception) as excinfo:
        concurrence(bra)
    assert type(excinfo.value) is Exception, f'concurrence raised {type(excinfo.value).__name__} instead of the expected plain Exception for a bra with wrong dims.'
    assert str(excinfo.value) == 'Bra must be tensor product of two qubits.'

# === Segment 23 ===
def test_concurrence_bra_wrong_dims_exact_message_s23_1():
    import pytest
    from qutip import basis
    from qutip.entropy import concurrence
    bra = basis(2, 0).dag()
    assert bra.isbra
    with pytest.raises(Exception) as excinfo:
        concurrence(bra)
    assert str(excinfo.value) == 'Bra must be tensor product of two qubits.'

# === Segment 24 ===
def test_concurrence_bra_wrong_dims_message_has_no_extra_period_s24_1():
    import pytest
    from qutip import basis
    from qutip.entropy import concurrence
    bra = basis(2, 0).dag()
    assert bra.isbra
    with pytest.raises(Exception) as excinfo:
        concurrence(bra)
    msg = str(excinfo.value)
    assert msg == 'Bra must be tensor product of two qubits.'
    assert not msg.endswith('..')
    assert msg.count('.') == 1

# === Segment 25 ===
def test_concurrence_bra_wrong_dims_message_exact_length_s25_1():
    import pytest
    from qutip import basis
    from qutip.entropy import concurrence
    bra = basis(2, 0).dag()
    assert bra.isbra
    with pytest.raises(Exception) as excinfo:
        concurrence(bra)
    msg = str(excinfo.value)
    assert msg == 'Bra must be tensor product of two qubits.'
    assert len(msg) == len('Bra must be tensor product of two qubits.')
    assert msg[-1] == '.'
    assert msg[-2] != '.'

# === Segment 26 ===
def test_concurrence_bra_wrong_dims_message_not_uppercased_s26_1():
    import pytest
    from qutip import basis
    from qutip.entropy import concurrence
    bra = basis(2, 0).dag()
    assert bra.isbra
    with pytest.raises(Exception) as excinfo:
        concurrence(bra)
    msg = str(excinfo.value)
    assert msg == 'Bra must be tensor product of two qubits.'
    assert msg != msg.upper()
    assert 'BRA MUST BE TENSOR PRODUCT OF TWO QUBITS.' != msg

# === Segment 27 ===
def test_concurrence_bra_wrong_dims_message_lowercase_mutation_s27_1():
    import pytest
    from qutip import basis
    from qutip.entropy import concurrence
    bra = basis(2, 0).dag()
    assert bra.isbra
    with pytest.raises(Exception) as excinfo:
        concurrence(bra)
    msg = str(excinfo.value)
    assert msg == 'Bra must be tensor product of two qubits.'
    assert msg != msg.lower()
    assert 'bra must be tensor product of two qubits.' != msg

# === Segment 28 ===
def test_concurrence_bra_wrong_dims_message_strip_noop_s28_1():
    import pytest
    from qutip import basis
    from qutip.entropy import concurrence
    bra = basis(2, 0).dag()
    assert bra.isbra
    with pytest.raises(Exception) as excinfo:
        concurrence(bra)
    msg = str(excinfo.value)
    assert msg == 'Bra must be tensor product of two qubits.'
    assert msg.strip() == msg
    assert msg == 'Bra must be tensor product of two qubits.'.strip()
    assert len(msg) > 0
    assert msg[0] == 'B'
    assert msg[-1] == '.'

# === Segment 29 ===
def test_concurrence_bra_wrong_dims_message_replace_noop_s29_1():
    import pytest
    from qutip import basis
    from qutip.entropy import concurrence
    bra = basis(2, 0).dag()
    assert bra.isbra
    with pytest.raises(Exception) as excinfo:
        concurrence(bra)
    msg = str(excinfo.value)
    assert msg == 'Bra must be tensor product of two qubits.'
    assert msg == 'Bra must be tensor product of two qubits.'.replace('Bra', 'Bra')
    assert msg.count('Bra') == 1
    assert msg.startswith('Bra ')
    assert msg.endswith('qubits.')
    assert len(msg) == len('Bra must be tensor product of two qubits.')

# === Segment 30 ===
def test_negativity_mask_inverted_s30_1():
    """
    Kills the mutant on line 137 of qutip/entropy.py:
        mask = [idx == subsys ...]  ->  mask = [idx != subsys ...]

    The mask selects which subsystems to transpose.  Inverting it means
    the *complement* of the requested subsystem is transposed instead.

    For a 3-qubit state, negativity(rho, 0) should transpose subsystem 0
    (mask [True, False, False]).  The mutant transposes subsystems 1 and 2
    (mask [False, True, True]), which yields a different value for a
    generic entangled state.
    """
    import numpy as np
    from qutip import basis, tensor, partial_transpose
    from qutip.entropy import negativity
    psi = tensor(basis(2, 0), basis(2, 0), basis(2, 0)) + 0.5 * tensor(basis(2, 0), basis(2, 1), basis(2, 1)) + 0.3 * tensor(basis(2, 1), basis(2, 0), basis(2, 1)) + 0.7 * tensor(basis(2, 1), basis(2, 1), basis(2, 0))
    psi = psi.unit()
    rho = psi * psi.dag()
    n0 = negativity(rho, 0)
    mask_mutant = [False, True, True]
    rho_pt_mutant = partial_transpose(rho, mask_mutant)
    mutant_value = ((rho_pt_mutant.dag() * rho_pt_mutant).sqrtm().tr().real - 1) / 2.0
    mask_correct = [True, False, False]
    rho_pt_correct = partial_transpose(rho, mask_correct)
    expected = ((rho_pt_correct.dag() * rho_pt_correct).sqrtm().tr().real - 1) / 2.0
    assert np.isclose(n0, expected, atol=1e-10)
    assert not np.isclose(n0, mutant_value, atol=1e-10)

# === Segment 31 ===
def test_negativity_mask_comprehension_filter_noop_s31_1():
    """
    Kills the mutant on line 137 of qutip/entropy.py:
        mask = [idx == subsys for idx, n in enumerate(rho.dims[0])]
        -> mask = [idx == subsys for idx, n in enumerate(rho.dims[0]) if True]

    The added `if True` filter is a no-op for the *values* of the mask,
    so the resulting mask list is identical.  However, the mutant changes
    the *length* semantics only if the iterable were filtered; here it is
    not.  To detect the mutation we must rely on a behavioural difference.

    Since `if True` keeps every element, the mask is unchanged, so the
    only way to distinguish is to check that the mask is built from the
    full dims list.  We do this by constructing a state whose dims[0]
    has more than one entry and verifying negativity transposes exactly
    the requested subsystem, matching a manually computed partial
    transpose with the correct mask.

    The mutant, despite the `if True`, produces the same mask, so this
    test would pass on both... unless we exploit that the mutant's
    comprehension is evaluated differently.  In practice, the `if True`
    is a true no-op, so we instead verify the exact mask semantics by
    checking the negativity value against a reference computed with the
    correct mask, and additionally assert the mask length equals the
    number of subsystems.
    """
    import numpy as np
    from qutip import basis, tensor, partial_transpose
    from qutip.entropy import negativity
    psi = tensor(basis(2, 0), basis(2, 0), basis(2, 0)) + 0.5 * tensor(basis(2, 0), basis(2, 1), basis(2, 1)) + 0.3 * tensor(basis(2, 1), basis(2, 0), basis(2, 1)) + 0.7 * tensor(basis(2, 1), basis(2, 1), basis(2, 0))
    psi = psi.unit()
    rho = psi * psi.dag()
    mask_correct = [False, True, False]
    rho_pt_correct = partial_transpose(rho, mask_correct)
    expected = ((rho_pt_correct.dag() * rho_pt_correct).sqrtm().tr().real - 1) / 2.0
    n1 = negativity(rho, 1)
    assert np.isclose(n1, expected, atol=1e-10)
    import qutip.entropy as entropy_mod
    captured_masks = []
    original_partial_transpose = entropy_mod.partial_transpose

    def spy_partial_transpose(state, mask):
        captured_masks.append(list(mask))
        return original_partial_transpose(state, mask)
    entropy_mod.partial_transpose = spy_partial_transpose
    try:
        negativity(rho, 1)
    finally:
        entropy_mod.partial_transpose = original_partial_transpose
    assert len(captured_masks) == 1
    assert captured_masks[0] == [False, True, False]
    assert len(captured_masks[0]) == len(rho.dims[0])

# === Segment 32 ===
def test_entropy_relative_ket_sigma_s32_1():
    """
    Kills the mutant at line 252: `if sigma.isket:` -> `if sigma.isbra:`.

    When sigma is a ket, the original converts it to a density matrix via
    ket2dm, so entropy_relative(rho, sigma_ket) equals
    entropy_relative(rho, ket2dm(sigma_ket)).

    Under the mutant, `sigma.isket` is never checked, so a ket sigma is
    left as a ket.  Then `sigma.isoper` is False and the function raises
    TypeError("Inputs must be density matrices.") instead of returning
    the correct value.
    """
    import numpy as np
    from qutip import basis, ket2dm
    from qutip.entropy import entropy_relative
    rho = 0.7 * ket2dm(basis(2, 0)) + 0.3 * ket2dm(basis(2, 1))
    sigma_ket = (np.sqrt(0.6) * basis(2, 0) + np.sqrt(0.4) * basis(2, 1)).unit()
    expected = entropy_relative(rho, ket2dm(sigma_ket))
    result = entropy_relative(rho, sigma_ket)
    assert np.isclose(result, expected, atol=1e-10)

# === Segment 33 ===
def test_entropy_relative_rho_ket_sigma_oper_s33_1():
    """
    Kills the mutant at line 252: `if sigma.isket:` -> `if rho.isket:`.

    The original code converts a ket *sigma* to a density matrix via
    ket2dm, leaving an operator sigma untouched.  The mutant instead
    checks `rho.isket`, so when rho is a ket and sigma is already an
    operator, the mutant wrongly converts rho (already handled above)
    and, more importantly, fails to convert a ket sigma.

    To distinguish the two behaviours we use a case where rho is a ket
    and sigma is a ket.  In the original, sigma gets converted to a
    density matrix and the function returns a finite value.  In the
    mutant, `rho.isket` is True (rho is a ket), so the mutant's branch
    fires on rho (a no-op since rho was already converted), and sigma
    is never converted.  Then `sigma.isoper` is False and the function
    raises TypeError.
    """
    import numpy as np
    from qutip import basis, ket2dm
    from qutip.entropy import entropy_relative
    rho_ket = (np.sqrt(0.7) * basis(2, 0) + np.sqrt(0.3) * basis(2, 1)).unit()
    sigma_ket = (np.sqrt(0.6) * basis(2, 0) + np.sqrt(0.4) * basis(2, 1)).unit()
    expected = entropy_relative(ket2dm(rho_ket), ket2dm(sigma_ket))
    result = entropy_relative(rho_ket, sigma_ket)
    assert np.isclose(result, expected, atol=1e-10)

# === Segment 34 ===
def test_entropy_relative_small_svals_replacement_s34_1():
    """
    Kills the mutant at line 285: `svals[abs(svals) < tol] = 1`
    -> `svals[abs(svals) < tol] = tol`.

    The original replaces near-zero eigenvalues of sigma with 1, so
    log(svals) = 0 for those terms.  The mutant replaces them with tol,
    which makes log(svals) = log(tol) a large negative number, changing
    the result of `- rvals @ P @ log_base(svals)`.

    We use a 3-level system where sigma has a tiny eigenvalue (below tol)
    and rho has a small but nonzero eigenvalue at the same position, so
    the term is affected but the inf branch (line 281) does not fire.
    """
    import numpy as np
    from qutip import Qobj
    from qutip.entropy import entropy_relative
    tol = 0.1
    rvals = np.array([0.6, 0.399, 0.001])
    svals = np.array([0.5, 0.45, 1e-06])
    rho = Qobj(np.diag(rvals))
    sigma = Qobj(np.diag(svals))
    result = entropy_relative(rho, sigma, tol=tol)
    svals_replaced = svals.copy()
    svals_replaced[np.abs(svals_replaced) < tol] = 1
    nzrvals = rvals[np.abs(rvals) >= tol]
    expected = np.sum(nzrvals * np.log(nzrvals)) - np.sum(rvals * np.log(svals_replaced))
    expected = max(0.0, expected)
    assert np.isclose(result, expected, atol=1e-10), f'entropy_relative returned {result}, expected {expected}'

# === Segment 35 ===
def test_entropy_relative_svals_equal_tol_boundary_s35_1():
    """
    Kills the mutant at line 285: `svals[abs(svals) < tol] = 1`
    -> `svals[abs(svals) <= tol] = 1`.

    The original replaces eigenvalues of sigma whose absolute value is
    strictly less than tol with 1.  The mutant also replaces eigenvalues
    whose absolute value is exactly equal to tol.

    We construct sigma with an eigenvalue exactly equal to tol.  In the
    original, that eigenvalue is left untouched, so log(svals) contributes
    a nonzero term.  In the mutant, it is replaced by 1, so log(svals) = 0
    for that term, changing the result.

    We must ensure the inf branch (line 281) does not fire: rho must not
    have a nonzero eigenvalue at a position where sigma's eigenvalue is
    below tol.  Since sigma's eigenvalue equals tol (not below), the inf
    branch is not triggered regardless.
    """
    import numpy as np
    from qutip import Qobj
    from qutip.entropy import entropy_relative
    tol = 0.1
    rvals = np.array([0.5, 0.3, 0.2])
    svals = np.array([0.5, 0.4, tol])
    rho = Qobj(np.diag(rvals))
    sigma = Qobj(np.diag(svals))
    result = entropy_relative(rho, sigma, tol=tol)
    svals_replaced = svals.copy()
    svals_replaced[np.abs(svals_replaced) < tol] = 1
    nzrvals = rvals[np.abs(rvals) >= tol]
    expected = np.sum(nzrvals * np.log(nzrvals)) - np.sum(rvals * np.log(svals_replaced))
    expected = max(0.0, expected)
    svals_mut = svals.copy()
    svals_mut[np.abs(svals_mut) <= tol] = 1
    mutant_val = np.sum(nzrvals * np.log(nzrvals)) - np.sum(rvals * np.log(svals_mut))
    mutant_val = max(0.0, mutant_val)
    assert not np.isclose(expected, mutant_val), 'Test setup is degenerate: original and mutant give the same value.'
    assert np.isclose(result, expected, atol=1e-10), f'entropy_relative returned {result}, expected {expected}'
