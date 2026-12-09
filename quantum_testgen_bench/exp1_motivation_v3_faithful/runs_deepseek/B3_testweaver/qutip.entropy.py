# === Segment 0 ===
import numpy as np
import pytest
import qutip
from qutip.entropy import entropy_relative

def test_entropy_relative_basic_s0_1():
    rho = qutip.ket2dm(qutip.ket('00'))
    sigma = rho + qutip.ket2dm(qutip.ket('01'))
    sigma = sigma.unit()
    assert entropy_relative(rho, sigma, base=2) == pytest.approx(1.0)
    assert entropy_relative(rho, sigma) == pytest.approx(np.log(2))

def test_entropy_relative_identical_s0_2():
    rho = qutip.ket2dm(qutip.ket('0'))
    assert entropy_relative(rho, rho) == pytest.approx(0.0, abs=1e-12)
    assert entropy_relative(rho, rho, base=2) == pytest.approx(0.0, abs=1e-12)

def test_entropy_relative_ket_inputs_s0_3():
    ket0 = qutip.ket('0')
    ket1 = qutip.ket('1')
    rho = qutip.ket2dm(ket0)
    sigma = (qutip.ket2dm(ket0) + qutip.ket2dm(ket1)).unit()
    assert entropy_relative(ket0, sigma) == pytest.approx(np.log(2))
    assert entropy_relative(rho, ket1) == pytest.approx(np.inf)

def test_entropy_relative_infinite_s0_4():
    rho = qutip.ket2dm(qutip.ket('1'))
    sigma = qutip.ket2dm(qutip.ket('0'))
    assert entropy_relative(rho, sigma) == np.inf

def test_entropy_relative_non_negative_s0_5():
    rho = qutip.ket2dm(qutip.ket('0'))
    sigma = (qutip.ket2dm(qutip.ket('0')) + qutip.ket2dm(qutip.ket('1'))).unit()
    val = entropy_relative(rho, sigma)
    assert val >= 0

def test_entropy_relative_invalid_base_s0_6():
    rho = qutip.ket2dm(qutip.ket('0'))
    sigma = qutip.ket2dm(qutip.ket('0'))
    with pytest.raises(ValueError):
        entropy_relative(rho, sigma, base=10)

def test_entropy_relative_type_error_s0_7():
    rho = qutip.ket2dm(qutip.ket('0'))
    bra = qutip.bra('0')
    with pytest.raises(TypeError):
        entropy_relative(rho, bra)

def test_entropy_relative_dims_mismatch_s0_8():
    rho = qutip.ket2dm(qutip.ket('0'))
    sigma = qutip.ket2dm(qutip.ket('00'))
    with pytest.raises(ValueError):
        entropy_relative(rho, sigma)

def test_entropy_relative_sparse_flag_s0_9():
    rho = qutip.ket2dm(qutip.ket('00'))
    sigma = (qutip.ket2dm(qutip.ket('00')) + qutip.ket2dm(qutip.ket('01'))).unit()
    val_dense = entropy_relative(rho, sigma, sparse=False)
    val_sparse = entropy_relative(rho, sigma, sparse=True)
    assert val_dense == pytest.approx(val_sparse)

# === Segment 1 ===
import pytest
import numpy as np
from qutip import tensor, sigmay, ket2dm, basis, Qobj
from qutip.entropy import concurrence

def test_concurrence_bell_state_ket_s1_1():
    psi = (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()
    c = concurrence(psi)
    assert np.isclose(c, 1.0, atol=1e-08)

def test_concurrence_product_state_ket_s1_2():
    psi = tensor(basis(2, 0), basis(2, 0))
    c = concurrence(psi)
    assert np.isclose(c, 0.0, atol=1e-08)

def test_concurrence_bell_state_dm_s1_3():
    psi = (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()
    rho = ket2dm(psi)
    c = concurrence(rho)
    assert np.isclose(c, 1.0, atol=1e-08)

def test_concurrence_product_state_dm_s1_4():
    psi = tensor(basis(2, 0), basis(2, 1))
    rho = ket2dm(psi)
    c = concurrence(rho)
    assert np.isclose(c, 0.0, atol=1e-08)

def test_concurrence_bra_s1_5():
    psi = (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()
    bra = psi.dag()
    c = concurrence(bra)
    assert np.isclose(c, 1.0, atol=1e-08)

def test_concurrence_maximally_mixed_s1_6():
    rho = tensor(ket2dm(basis(2, 0)), ket2dm(basis(2, 0))) * 0.25
    rho = rho + tensor(ket2dm(basis(2, 0)), ket2dm(basis(2, 1))) * 0.25
    rho = rho + tensor(ket2dm(basis(2, 1)), ket2dm(basis(2, 0))) * 0.25
    rho = rho + tensor(ket2dm(basis(2, 1)), ket2dm(basis(2, 1))) * 0.25
    c = concurrence(rho)
    assert np.isclose(c, 0.0, atol=1e-08)

def test_concurrence_partial_entanglement_s1_7():
    theta = np.pi / 12
    psi = (np.cos(theta) * tensor(basis(2, 0), basis(2, 0)) + np.sin(theta) * tensor(basis(2, 1), basis(2, 1))).unit()
    c = concurrence(psi)
    assert np.isclose(c, 0.5, atol=1e-08)

def test_concurrence_invalid_ket_dimensions_s1_8():
    psi = basis(2, 0)
    with pytest.raises(Exception, match='Ket must be tensor product of two qubits'):
        concurrence(psi)

def test_concurrence_invalid_bra_dimensions_s1_9():
    psi = basis(2, 0)
    bra = psi.dag()
    with pytest.raises(Exception, match='Bra must be tensor product of two qubits'):
        concurrence(bra)

def test_concurrence_invalid_oper_dimensions_s1_10():
    rho = ket2dm(basis(2, 0))
    with pytest.raises(Exception, match='Density matrix must be tensor product of two qubits'):
        concurrence(rho)

def test_concurrence_three_qubit_ket_s1_11():
    psi = tensor(basis(2, 0), basis(2, 0), basis(2, 0))
    with pytest.raises(Exception, match='Ket must be tensor product of two qubits'):
        concurrence(psi)

def test_concurrence_returns_float_s1_12():
    psi = (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()
    c = concurrence(psi)
    assert isinstance(c, (float, np.floating))

# === Segment 2 ===
import numpy as np
import pytest
import qutip
from qutip.entropy import negativity

def _bell_state():
    return (qutip.tensor(qutip.basis(2, 0), qutip.basis(2, 0)) + qutip.tensor(qutip.basis(2, 1), qutip.basis(2, 1))).unit()

def _product_state():
    return qutip.tensor(qutip.basis(2, 0), qutip.basis(2, 0))

def test_negativity_bell_state_tracenorm_s2_1():
    rho = _bell_state()
    N = negativity(rho, 0)
    assert np.isclose(N, 0.5, atol=1e-08)

def test_negativity_bell_state_eigenvalues_s2_2():
    rho = _bell_state()
    N = negativity(rho, 0, method='eigenvalues')
    assert np.isclose(N, 0.5, atol=1e-08)

def test_negativity_product_state_s2_3():
    rho = _product_state()
    N = negativity(rho, 0)
    assert np.isclose(N, 0.0, atol=1e-08)

def test_negativity_logarithmic_s2_4():
    rho = _bell_state()
    N = negativity(rho, 0, logarithmic=True)
    assert np.isclose(N, np.log2(2 * 0.5 + 1), atol=1e-08)

def test_negativity_ket_input_s2_5():
    ket = _bell_state()
    N = negativity(ket, 0)
    assert np.isclose(N, 0.5, atol=1e-08)

def test_negativity_unknown_method_raises_s2_6():
    rho = _bell_state()
    with pytest.raises(ValueError):
        negativity(rho, 0, method='not_a_method')

def test_negativity_subsystem_index_s2_7():
    ghz = (qutip.tensor(qutip.basis(2, 0), qutip.basis(2, 0), qutip.basis(2, 0)) + qutip.tensor(qutip.basis(2, 1), qutip.basis(2, 1), qutip.basis(2, 1))).unit()
    N0 = negativity(ghz, 0)
    N1 = negativity(ghz, 1)
    N2 = negativity(ghz, 2)
    assert np.isclose(N0, 0.5, atol=1e-08)
    assert np.isclose(N1, 0.5, atol=1e-08)
    assert np.isclose(N2, 0.5, atol=1e-08)

# === Segment 3 ===
import pytest
import numpy as np
import qutip
from qutip.entropy import entropy_mutual, entropy_vn
from qutip import ptrace, tensor, basis, sigmax, sigmay, sigmaz, qeye, ket2dm

def _maximally_mixed(n):
    return qeye(n) / n

def test_entropy_mutual_product_state_s3_1():
    psi = tensor(basis(2, 0), basis(2, 0))
    rho = ket2dm(psi)
    mi = entropy_mutual(rho, 0, 1)
    assert np.isclose(mi, 0.0, atol=1e-12)

def test_entropy_mutual_bell_state_s3_2():
    psi = (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()
    rho = ket2dm(psi)
    mi = entropy_mutual(rho, 0, 1)
    assert np.isclose(mi, 2 * np.log(2), atol=1e-10)

def test_entropy_mutual_bell_state_base2_s3_3():
    psi = (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()
    rho = ket2dm(psi)
    mi = entropy_mutual(rho, 0, 1, base=2)
    assert np.isclose(mi, 2.0, atol=1e-10)

def test_entropy_mutual_int_selections_s3_4():
    psi = (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()
    rho = ket2dm(psi)
    mi_int = entropy_mutual(rho, 0, 1)
    mi_list = entropy_mutual(rho, [0], [1])
    assert np.isclose(mi_int, mi_list, atol=1e-12)

def test_entropy_mutual_three_qubit_ghz_s3_5():
    psi = (tensor(basis(2, 0), basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1), basis(2, 1))).unit()
    rho = ket2dm(psi)
    mi = entropy_mutual(rho, [0], [1, 2])
    assert np.isclose(mi, 2 * np.log(2), atol=1e-10)

def test_entropy_mutual_symmetry_s3_6():
    psi = (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()
    rho = ket2dm(psi)
    mi_ab = entropy_mutual(rho, [0], [1])
    mi_ba = entropy_mutual(rho, [1], [0])
    assert np.isclose(mi_ab, mi_ba, atol=1e-12)

def test_entropy_mutual_sparse_s3_7():
    psi = (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()
    rho = ket2dm(psi)
    mi_dense = entropy_mutual(rho, 0, 1, sparse=False)
    mi_sparse = entropy_mutual(rho, 0, 1, sparse=True)
    assert np.isclose(mi_dense, mi_sparse, atol=1e-10)

def test_entropy_mutual_non_oper_raises_s3_8():
    psi = tensor(basis(2, 0), basis(2, 0))
    with pytest.raises(TypeError):
        entropy_mutual(psi, 0, 1)

def test_entropy_mutual_wrong_number_selections_raises_s3_9():
    psi = (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()
    rho = ket2dm(psi)
    with pytest.raises(TypeError):
        entropy_mutual(rho, [0], [0, 1])

def test_entropy_mutual_mixed_state_s3_10():
    rho = 0.5 * ket2dm(tensor(basis(2, 0), basis(2, 0))) + 0.5 * ket2dm(tensor(basis(2, 1), basis(2, 1)))
    mi = entropy_mutual(rho, 0, 1)
    assert np.isclose(mi, np.log(2), atol=1e-10)

# === Segment 4 ===
import numpy as np
import pytest
from qutip.entropy import entropy_vn
from qutip import ket2dm, fock_dm, basis, Qobj, sigmax, sigmay, sigmaz, tensor, qeye

def test_entropy_vn_pure_state_s4_1():
    psi = basis(2, 0)
    rho = ket2dm(psi)
    assert entropy_vn(rho) == pytest.approx(0.0, abs=1e-12)
    assert entropy_vn(rho, base=2) == pytest.approx(0.0, abs=1e-12)

def test_entropy_vn_maximally_mixed_qubit_s4_2():
    rho = 0.5 * fock_dm(2, 0) + 0.5 * fock_dm(2, 1)
    assert entropy_vn(rho) == pytest.approx(np.log(2), abs=1e-12)
    assert entropy_vn(rho, base=2) == pytest.approx(1.0, abs=1e-12)

def test_entropy_vn_ket_input_s4_3():
    psi = basis(2, 0)
    assert entropy_vn(psi) == pytest.approx(0.0, abs=1e-12)

def test_entropy_vn_bra_input_s4_4():
    psi = basis(2, 0)
    bra = psi.dag()
    assert entropy_vn(bra) == pytest.approx(0.0, abs=1e-12)

def test_entropy_vn_sparse_s4_5():
    rho = 0.5 * fock_dm(2, 0) + 0.5 * fock_dm(2, 1)
    assert entropy_vn(rho, sparse=True) == pytest.approx(np.log(2), abs=1e-12)
    assert entropy_vn(rho, base=2, sparse=True) == pytest.approx(1.0, abs=1e-12)

def test_entropy_vn_invalid_base_s4_6():
    rho = 0.5 * fock_dm(2, 0) + 0.5 * fock_dm(2, 1)
    with pytest.raises(ValueError, match='Base must be 2 or e.'):
        entropy_vn(rho, base=10)

def test_entropy_vn_three_level_mixed_s4_7():
    p = [0.5, 0.25, 0.25]
    rho = sum((pi * fock_dm(3, i) for i, pi in enumerate(p)))
    expected_nats = -sum((pi * np.log(pi) for pi in p))
    expected_bits = -sum((pi * np.log2(pi) for pi in p))
    assert entropy_vn(rho) == pytest.approx(expected_nats, abs=1e-12)
    assert entropy_vn(rho, base=2) == pytest.approx(expected_bits, abs=1e-12)

def test_entropy_vn_bell_state_s4_8():
    bell = (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()
    rho = ket2dm(bell)
    assert entropy_vn(rho) == pytest.approx(0.0, abs=1e-12)

def test_entropy_vn_reduced_state_s4_9():
    bell = (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()
    rho = ket2dm(bell)
    reduced = rho.ptrace(0)
    assert entropy_vn(reduced) == pytest.approx(np.log(2), abs=1e-12)
    assert entropy_vn(reduced, base=2) == pytest.approx(1.0, abs=1e-12)

def test_entropy_vn_thermal_state_s4_10():
    p0, p1 = (0.7, 0.3)
    rho = p0 * fock_dm(2, 0) + p1 * fock_dm(2, 1)
    expected = -p0 * np.log(p0) - p1 * np.log(p1)
    assert entropy_vn(rho) == pytest.approx(expected, abs=1e-12)

def test_entropy_vn_zero_eigenvalue_handling_s4_11():
    rho = fock_dm(3, 0)
    assert entropy_vn(rho) == pytest.approx(0.0, abs=1e-12)
    assert entropy_vn(rho, base=2) == pytest.approx(0.0, abs=1e-12)

def test_entropy_vn_returns_float_s4_12():
    rho = 0.5 * fock_dm(2, 0) + 0.5 * fock_dm(2, 1)
    result = entropy_vn(rho)
    assert isinstance(result, float)
    result2 = entropy_vn(rho, base=2)
    assert isinstance(result2, float)

# === Segment 5 ===
import pytest
import numpy as np
from qutip import Qobj, ket2dm, fock_dm, basis, sigmax, sigmay, sigmaz, identity, tensor
from qutip.entropy import entropy_linear

def test_entropy_linear_pure_state_s5_1():
    psi = basis(2, 0)
    rho = ket2dm(psi)
    assert np.isclose(entropy_linear(rho), 0.0, atol=1e-12)

def test_entropy_linear_ket_input_s5_2():
    psi = basis(2, 0)
    assert np.isclose(entropy_linear(psi), 0.0, atol=1e-12)

def test_entropy_linear_bra_input_s5_3():
    psi = basis(2, 0)
    bra = psi.dag()
    assert np.isclose(entropy_linear(bra), 0.0, atol=1e-12)

def test_entropy_linear_maximally_mixed_qubit_s5_4():
    rho = 0.5 * identity(2)
    assert np.isclose(entropy_linear(rho), 0.5, atol=1e-12)

def test_entropy_linear_mixed_state_example_s5_5():
    rho = 0.5 * fock_dm(2, 0) + 0.5 * fock_dm(2, 1)
    assert np.isclose(entropy_linear(rho), 0.5, atol=1e-12)

def test_entropy_linear_partial_mixture_s5_6():
    rho = 0.75 * fock_dm(2, 0) + 0.25 * fock_dm(2, 1)
    assert np.isclose(entropy_linear(rho), 0.375, atol=1e-12)

def test_entropy_linear_returns_float_s5_7():
    rho = 0.5 * identity(2)
    result = entropy_linear(rho)
    assert isinstance(result, float)

def test_entropy_linear_returns_real_for_complex_dm_s5_8():
    psi = (basis(2, 0) + 1j * basis(2, 1)).unit()
    rho = ket2dm(psi)
    result = entropy_linear(rho)
    assert np.isclose(result, 0.0, atol=1e-12)
    assert np.isreal(result)

def test_entropy_linear_qutrit_mixed_s5_9():
    rho = 1.0 / 3.0 * (fock_dm(3, 0) + fock_dm(3, 1) + fock_dm(3, 2))
    assert np.isclose(entropy_linear(rho), 2.0 / 3.0, atol=1e-12)

def test_entropy_linear_bell_state_s5_10():
    psi = (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()
    rho = ket2dm(psi)
    assert np.isclose(entropy_linear(rho), 0.0, atol=1e-12)

def test_entropy_linear_thermal_like_state_s5_11():
    rho = 0.9 * fock_dm(2, 0) + 0.1 * fock_dm(2, 1)
    assert np.isclose(entropy_linear(rho), 0.18, atol=1e-12)

def test_entropy_linear_offdiagonal_state_s5_12():
    rho = 0.5 * identity(2) + 0.25 * sigmax()
    assert np.isclose(entropy_linear(rho), 0.375, atol=1e-12)

# === Segment 6 ===
import pytest
import numpy as np
from qutip.entropy import entropy_conditional
from qutip import basis, ket2dm, tensor

def test_entropy_conditional_reaches_int_selB_check_s6_1():
    """
    Test that entropy_conditional reaches the isinstance(selB, int) check
    at line 320 by providing a valid density matrix with pure dims.

    Preconditions to reach line 320:
      1. rho must have a _dims attribute whose _require_pure_dims does not raise
      2. rho.type must equal 'oper' (density matrix), otherwise TypeError is raised
      3. selB is passed as an int so the isinstance check is evaluated
    """
    psi = tensor(basis(2, 0), basis(2, 0))
    rho = ket2dm(psi)
    assert rho.type == 'oper', "rho must be a density matrix (type 'oper')"
    assert rho._dims is not None, 'rho must expose a _dims attribute'
    rho._dims._require_pure_dims('conditional entropy')
    result = entropy_conditional(rho, 0)
    assert np.isclose(result, 0.0, atol=1e-10)
    bell = (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()
    bell_dm = ket2dm(bell)
    result_bell_0 = entropy_conditional(bell_dm, 0)
    assert np.isclose(result_bell_0, -np.log(2), atol=1e-10)
    result_bell_1 = entropy_conditional(bell_dm, 1)
    assert np.isclose(result_bell_1, -np.log(2), atol=1e-10)

# === Segment 7 ===
import pytest
import qutip
from qutip.entropy import participation_ratio

def test_participation_ratio_ket_bra_oper_s7_1():
    """
    Test participation_ratio with ket, bra, and operator Qobj inputs.
    This ensures line 347 (`if rho.type == 'ket' or rho.type == 'bra':`)
    is executed for ket and bra types, and the condition is evaluated for oper.
    """
    ket = qutip.Qobj([[1], [0]])
    assert ket.type == 'ket'
    pr_ket = participation_ratio(ket)
    assert pr_ket == pytest.approx(1.0)
    bra = qutip.Qobj([[1, 0]])
    assert bra.type == 'bra'
    pr_bra = participation_ratio(bra)
    assert pr_bra == pytest.approx(1.0)
    oper = qutip.Qobj([[1, 0], [0, 0]])
    assert oper.type == 'oper'
    pr_oper = participation_ratio(oper)
    assert pr_oper == pytest.approx(1.0)
    mixed = qutip.Qobj([[0.5, 0], [0, 0.5]])
    assert mixed.type == 'oper'
    pr_mixed = participation_ratio(mixed)
    assert pr_mixed == pytest.approx(2.0)

# === Segment 8 ===
import pytest
import numpy as np
from qutip import Qobj
from qutip.entropy import entangling_power

def test_entangling_power_reaches_isoper_check_s8_1():
    """
    Test that entangling_power reaches the isoper check at line 373.

    The function entangling_power(U) expects a Qobj unitary operator.
    By passing a valid 4x4 unitary operator (identity on a two-qubit
    system) with proper dims, the function proceeds past any initial
    validation and reaches the `if not U.isoper:` check at line 373.
    Since the Qobj is a square operator, U.isoper is True, so the
    condition evaluates to False and execution continues normally.
    """
    U = Qobj(np.eye(4), dims=[[2, 2], [2, 2]])
    assert U.isoper is True
    result = entangling_power(U)
    assert result == pytest.approx(0, abs=1e-12)

def test_entangling_power_with_cnot_reaches_isoper_check_s8_2():
    """
    Additional test using a non-trivial unitary (CNOT) to ensure the
    isoper check at line 373 is reached and the function completes.
    """
    cnot = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)
    U = Qobj(cnot, dims=[[2, 2], [2, 2]])
    assert U.isoper is True
    result = entangling_power(U)
    assert result > 0

# === Segment 9 ===
import pytest
import numpy as np
from qutip import Qobj
from qutip.entropy import entropy_relative

def test_entropy_relative_non_real_eigenvalues_s9_1():
    """
    Test that entropy_relative raises ValueError when rho has non-real eigenvalues.

    A non-Hermitian operator with purely imaginary eigenvalues is used to
    trigger the check at line 270-271 of qutip.entropy.entropy_relative.
    """
    rho = Qobj([[0, 1], [-1, 0]])
    sigma = Qobj([[1, 0], [0, 1]])
    assert rho.isoper
    assert not rho.isket
    assert not rho.isherm
    assert rho._dims == sigma._dims
    with pytest.raises(ValueError, match='Input rho has non-real eigenvalues.'):
        entropy_relative(rho, sigma)

# === Segment 10 ===
import numpy as np
import pytest
from qutip import Qobj, sigmaz
from qutip.entropy import entropy_relative

def test_entropy_relative_raises_on_nonreal_sigma_eigenvalues_s10_1():
    """
    entropy_relative should raise ValueError when sigma has non-real
    eigenvalues (line 276 of qutip/entropy.py).

    Strategy:
      - rho must be a valid density matrix with real eigenvalues so that
        the earlier check on rho (line 270-271) does not fire.
      - sigma must be an operator (isoper True) with matching dims, but
        non-Hermitian so that the general eigensolver returns complex
        eigenvalues whose imaginary parts exceed tol.
    """
    rho = sigmaz()
    assert rho.isoper and rho.isherm
    sigma = Qobj([[0, 1], [-1, 0]])
    assert sigma.isoper
    assert not sigma.isherm
    assert rho._dims == sigma._dims
    evals = np.linalg.eigvals(sigma.full())
    assert np.any(np.abs(np.imag(evals)) >= 1e-12)
    with pytest.raises(ValueError, match='Input sigma has non-real eigenvalues.'):
        entropy_relative(rho, sigma)

# === Segment 11 ===
import pytest
from qutip import basis, Qobj
from qutip.entropy import entropy_conditional

def test_entropy_conditional_raises_type_error_for_non_oper_s11_1():
    """
    Test that entropy_conditional raises TypeError when given a Qobj
    whose type is not 'oper' (e.g., a ket vector).
    
    This test specifically targets line 319:
        raise TypeError("Input must be density matrix.")
    """
    ket = basis(2, 0)
    assert ket.type == 'ket'
    assert ket.type != 'oper'
    with pytest.raises(TypeError, match='Input must be density matrix.'):
        entropy_conditional(ket, 0)

def test_entropy_conditional_raises_type_error_for_bra_s11_2():
    """
    Additional coverage: a bra vector also has type != 'oper' and should
    trigger the same TypeError at line 319.
    """
    bra = basis(2, 0).dag()
    assert bra.type == 'bra'
    assert bra.type != 'oper'
    with pytest.raises(TypeError, match='Input must be density matrix.'):
        entropy_conditional(bra, 0)

# === Segment 12 ===
import pytest
import numpy as np
from qutip import Qobj
from qutip.entropy import entangling_power

def test_entangling_power_raises_for_non_operator_s12_1():
    """
    Test that entangling_power raises Exception("U must be an operator.")
    when passed a Qobj that is not an operator (isoper is False).

    A ket (column vector) Qobj has isoper == False, so the condition
    `if not U.isoper:` at line 373 evaluates to True, executing the
    raise statement at line 374.
    """
    ket = Qobj(np.array([1, 0, 0, 0], dtype=complex), dims=[[2, 2], [1, 1]])
    assert ket.isoper is False
    with pytest.raises(Exception, match='U must be an operator.'):
        entangling_power(ket)

# === Segment 13 ===
import pytest
import numpy as np
from qutip import Qobj
from qutip.entropy import entangling_power

def test_entangling_power_raises_for_non_two_qubit_gate_s13_1():
    """
    Test that entangling_power raises the "U must be a two-qubit gate."
    exception (line 377) when given a valid operator whose dims are not
    [[2, 2], [2, 2]].

    Strategy:
      - Pass a 4x4 identity Qobj with default dims [[4], [4]].
      - U.isoper is True, so line 373's check passes.
      - U._dims != Dimensions([[2, 2], [2, 2]]) is True, so line 377
        executes and raises the exception.
    """
    U = Qobj(np.eye(4))
    assert U.isoper is True
    assert U.dims != [[2, 2], [2, 2]]
    with pytest.raises(Exception, match='U must be a two-qubit gate.'):
        entangling_power(U)
