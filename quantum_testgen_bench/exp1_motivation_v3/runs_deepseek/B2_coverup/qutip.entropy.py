# === Segment 0 ===
import numpy as np
import pytest
import qutip

def test_entropy_relative_ket_inputs_and_base2_s0_1():
    rho = qutip.ket2dm(qutip.ket('00'))
    sigma = rho + qutip.ket2dm(qutip.ket('01'))
    sigma = sigma.unit()
    val = qutip.entropy_relative(rho, sigma, base=2)
    assert np.isclose(val, 1.0)

def test_entropy_relative_ket_sigma_s0_2():
    rho = qutip.ket2dm(qutip.ket('00'))
    sigma = qutip.ket('00')
    val = qutip.entropy_relative(rho, sigma)
    assert np.isclose(val, 0.0)

def test_entropy_relative_non_oper_raises_s0_3():
    rho = qutip.bra('00')
    sigma = qutip.ket2dm(qutip.ket('00'))
    with pytest.raises(TypeError):
        qutip.entropy_relative(rho, sigma)

def test_entropy_relative_dims_mismatch_raises_s0_4():
    rho = qutip.ket2dm(qutip.ket('00'))
    sigma = qutip.ket2dm(qutip.ket('000'))
    with pytest.raises(ValueError):
        qutip.entropy_relative(rho, sigma)

def test_entropy_relative_bad_base_raises_s0_5():
    rho = qutip.ket2dm(qutip.ket('00'))
    sigma = qutip.ket2dm(qutip.ket('01'))
    with pytest.raises(ValueError):
        qutip.entropy_relative(rho, sigma, base=10)

def test_entropy_relative_nonreal_rho_eigenvalues_s0_6():
    rho = qutip.Qobj(np.array([[0.5, 0.5], [0.0, 0.5]]), dims=[[2], [2]])
    sigma = qutip.ket2dm(qutip.ket('00'))
    with pytest.raises(ValueError):
        qutip.entropy_relative(rho, sigma)

def test_entropy_relative_nonreal_sigma_eigenvalues_s0_7():
    rho = qutip.ket2dm(qutip.ket('00'))
    sigma = qutip.Qobj(np.array([[0.5, 0.5], [0.0, 0.5]]), dims=[[2], [2]])
    with pytest.raises(ValueError):
        qutip.entropy_relative(rho, sigma)

def test_entropy_relative_infinite_s0_8():
    rho = qutip.ket2dm(qutip.ket('1'))
    sigma = qutip.ket2dm(qutip.ket('0'))
    val = qutip.entropy_relative(rho, sigma)
    assert np.isinf(val)

def test_entropy_relative_zero_and_clamp_s0_9():
    rho = qutip.ket2dm(qutip.ket('00'))
    sigma = rho
    val = qutip.entropy_relative(rho, sigma)
    assert np.isclose(val, 0.0)
    assert val >= 0.0

def test_entropy_relative_sparse_s0_10():
    rho = qutip.ket2dm(qutip.ket('00'))
    sigma = rho + qutip.ket2dm(qutip.ket('01'))
    sigma = sigma.unit()
    val = qutip.entropy_relative(rho, sigma, sparse=True)
    assert np.isclose(val, np.log(2))

# === Segment 1 ===
import numpy as np
import pytest
import qutip

def test_entropy_relative_rho_ket_conversion_s1_1():
    rho = qutip.ket('00')
    sigma = qutip.ket2dm(qutip.ket('00'))
    val = qutip.entropy_relative(rho, sigma)
    assert np.isclose(val, 0.0)

def test_entropy_relative_nonreal_rho_eigenvalues_s1_2():
    rho = qutip.Qobj(np.array([[0.5, 0.5], [0.0, 0.5]], dtype=complex), dims=[[2], [2]])
    sigma = qutip.ket2dm(qutip.ket('00'))
    with pytest.raises(ValueError):
        qutip.entropy_relative(rho, sigma)

def test_entropy_relative_nonreal_sigma_eigenvalues_s1_3():
    rho = qutip.ket2dm(qutip.ket('00'))
    sigma = qutip.Qobj(np.array([[0.5, 0.5], [0.0, 0.5]], dtype=complex), dims=[[2], [2]])
    with pytest.raises(ValueError):
        qutip.entropy_relative(rho, sigma)

# === Segment 2 ===
import pytest
import numpy as np
import qutip
from qutip import concurrence, tensor, sigmay, ket2dm, basis, Qobj
from qutip.core.dimensions import Dimensions

def test_concurrence_ket_valid_s2_1():
    ket = tensor(basis(2, 0), basis(2, 0))
    result = concurrence(ket)
    assert np.isclose(result, 0.0)

def test_concurrence_ket_invalid_dims_s2_2():
    ket = basis(4, 0)
    with pytest.raises(Exception, match='Ket must be tensor product of two qubits.'):
        concurrence(ket)

def test_concurrence_bra_valid_s2_3():
    bra = tensor(basis(2, 0), basis(2, 0)).dag()
    result = concurrence(bra)
    assert np.isclose(result, 0.0)

def test_concurrence_bra_invalid_dims_s2_4():
    bra = basis(4, 0).dag()
    with pytest.raises(Exception, match='Bra must be tensor product of two qubits.'):
        concurrence(bra)

def test_concurrence_oper_valid_s2_5():
    rho = ket2dm(tensor(basis(2, 0), basis(2, 0)))
    result = concurrence(rho)
    assert np.isclose(result, 0.0)

def test_concurrence_oper_invalid_dims_s2_6():
    rho = ket2dm(basis(4, 0))
    with pytest.raises(Exception, match='Density matrix must be tensor product of two qubits.'):
        concurrence(rho)

def test_concurrence_bell_state_s2_7():
    bell = (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()
    result = concurrence(bell)
    assert np.isclose(result, 1.0)

def test_concurrence_mixed_state_s2_8():
    rho = 0.5 * ket2dm(tensor(basis(2, 0), basis(2, 0))) + 0.5 * ket2dm(tensor(basis(2, 1), basis(2, 1)))
    result = concurrence(rho)
    assert np.isclose(result, 0.0)

def test_concurrence_partial_entanglement_s2_9():
    a = np.sqrt(0.7)
    b = np.sqrt(0.3)
    psi = (a * tensor(basis(2, 0), basis(2, 0)) + b * tensor(basis(2, 1), basis(2, 1))).unit()
    result = concurrence(psi)
    assert np.isclose(result, 2 * a * b)

# === Segment 3 ===
import numpy as np
import pytest
import qutip

def test_negativity_tracenorm_ket_s3_1():
    psi = qutip.tensor(qutip.basis(2, 0), qutip.basis(2, 0))
    psi = (psi + qutip.tensor(qutip.basis(2, 1), qutip.basis(2, 1))).unit()
    N = qutip.negativity(psi, 0)
    assert np.isclose(N, 0.5, atol=1e-12)
    Nlog = qutip.negativity(psi, 0, logarithmic=True)
    assert np.isclose(Nlog, np.log2(2 * 0.5 + 1), atol=1e-12)

def test_negativity_tracenorm_bra_s3_2():
    psi = qutip.tensor(qutip.basis(2, 0), qutip.basis(2, 0))
    psi = (psi + qutip.tensor(qutip.basis(2, 1), qutip.basis(2, 1))).unit()
    bra = psi.dag()
    N = qutip.negativity(bra, 0)
    assert np.isclose(N, 0.5, atol=1e-12)

def test_negativity_tracenorm_dm_s3_3():
    psi = qutip.tensor(qutip.basis(2, 0), qutip.basis(2, 0))
    psi = (psi + qutip.tensor(qutip.basis(2, 1), qutip.basis(2, 1))).unit()
    rho = qutip.ket2dm(psi)
    N = qutip.negativity(rho, 0)
    assert np.isclose(N, 0.5, atol=1e-12)
    Nlog = qutip.negativity(rho, 0, logarithmic=True)
    assert np.isclose(Nlog, np.log2(2), atol=1e-12)

def test_negativity_eigenvalues_method_s3_4():
    psi = qutip.tensor(qutip.basis(2, 0), qutip.basis(2, 0))
    psi = (psi + qutip.tensor(qutip.basis(2, 1), qutip.basis(2, 1))).unit()
    rho = qutip.ket2dm(psi)
    N = qutip.negativity(rho, 0, method='eigenvalues')
    assert np.isclose(N, 0.5, atol=1e-12)
    Nlog = qutip.negativity(rho, 0, method='eigenvalues', logarithmic=True)
    assert np.isclose(Nlog, np.log2(2), atol=1e-12)

def test_negativity_unknown_method_raises_s3_5():
    psi = qutip.tensor(qutip.basis(2, 0), qutip.basis(2, 0))
    psi = (psi + qutip.tensor(qutip.basis(2, 1), qutip.basis(2, 1))).unit()
    rho = qutip.ket2dm(psi)
    with pytest.raises(ValueError):
        qutip.negativity(rho, 0, method='not_a_method')

def test_negativity_separable_state_s3_6():
    psi = qutip.tensor(qutip.basis(2, 0), qutip.basis(2, 1))
    rho = qutip.ket2dm(psi)
    N = qutip.negativity(rho, 0)
    assert np.isclose(N, 0.0, atol=1e-12)
    Nlog = qutip.negativity(rho, 0, logarithmic=True)
    assert np.isclose(Nlog, 0.0, atol=1e-12)

# === Segment 4 ===
import numpy as np
import pytest
import qutip

def test_entropy_vn_ket_and_bra_s4_1():
    ket = qutip.basis(2, 0)
    assert ket.type == 'ket'
    assert qutip.entropy_vn(ket) == pytest.approx(0.0, abs=1e-12)
    bra = ket.dag()
    assert bra.type == 'bra'
    assert qutip.entropy_vn(bra) == pytest.approx(0.0, abs=1e-12)

def test_entropy_vn_base_e_and_2_s4_2():
    rho = 0.5 * qutip.fock_dm(2, 0) + 0.5 * qutip.fock_dm(2, 1)
    assert qutip.entropy_vn(rho, base=2) == pytest.approx(1.0, abs=1e-12)
    assert qutip.entropy_vn(rho, base=np.e) == pytest.approx(np.log(2), abs=1e-12)
    assert qutip.entropy_vn(rho) == pytest.approx(np.log(2), abs=1e-12)

def test_entropy_vn_invalid_base_raises_s4_3():
    rho = qutip.fock_dm(2, 0)
    with pytest.raises(ValueError, match='Base must be 2 or e.'):
        qutip.entropy_vn(rho, base=10)

def test_entropy_vn_sparse_and_threshold_s4_4():
    rho = 0.5 * qutip.fock_dm(2, 0) + 0.5 * qutip.fock_dm(2, 1)
    assert qutip.entropy_vn(rho, base=2, sparse=True) == pytest.approx(1.0, abs=1e-12)
    pure = qutip.ket2dm(qutip.basis(2, 0))
    assert qutip.entropy_vn(pure) == pytest.approx(0.0, abs=1e-12)
    assert qutip.entropy_vn(pure, base=2) == pytest.approx(0.0, abs=1e-12)

def test_entropy_vn_return_real_float_s4_5():
    rho = qutip.fock_dm(3, 1)
    val = qutip.entropy_vn(rho)
    assert isinstance(val, float)
    assert val == pytest.approx(0.0, abs=1e-12)

# === Segment 5 ===
import pytest
import numpy as np
import qutip
from qutip import Qobj, sigmay, tensor, qeye, sigmax, sigmaz
from qutip.entropy import entangling_power
from qutip.core.dimensions import Dimensions

def _cnot():
    M = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)
    return Qobj(M, dims=[[2, 2], [2, 2]])

def _swap():
    M = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)
    return Qobj(M, dims=[[2, 2], [2, 2]])

def test_entangling_power_non_operator_raises_s5_1():
    ket = qutip.basis(4, 0)
    with pytest.raises(Exception, match='U must be an operator.'):
        entangling_power(ket)

def test_entangling_power_wrong_dimensions_raises_s5_2():
    op = qutip.qeye(3)
    with pytest.raises(Exception, match='U must be a two-qubit gate.'):
        entangling_power(op)

def test_entangling_power_identity_s5_3():
    U = qutip.qeye([2, 2])
    ep = entangling_power(U)
    assert isinstance(ep, float)
    assert abs(ep) < 1e-12

def test_entangling_power_cnot_s5_4():
    U = _cnot()
    ep = entangling_power(U)
    assert isinstance(ep, float)
    assert abs(ep - 2.0 / 9.0) < 1e-12

def test_entangling_power_swap_s5_5():
    U = _swap()
    ep = entangling_power(U)
    assert isinstance(ep, float)
    assert abs(ep) < 1e-12

def test_entangling_power_local_rotations_s5_6():
    U = tensor(qutip.sigmax(), qutip.sigmaz())
    ep = entangling_power(U)
    assert isinstance(ep, float)
    assert abs(ep) < 1e-12

def test_entangling_power_random_unitary_s5_7():
    rng = np.random.default_rng(42)
    M = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    Q, R = np.linalg.qr(M)
    D = np.diag(R)
    ph = D / np.abs(D)
    Q = Q * ph.conj()
    U = Qobj(Q, dims=[[2, 2], [2, 2]])
    ep = entangling_power(U)
    assert isinstance(ep, float)
    assert -1e-12 <= ep <= 2.0 / 9.0 + 1e-12

# === Segment 6 ===
import pytest
import qutip
from qutip import entropy_linear, ket2dm, fock_dm, basis, Qobj
import numpy as np

def test_entropy_linear_ket_s6_1():
    ket = basis(2, 0)
    assert ket.type == 'ket'
    result = entropy_linear(ket)
    assert np.isclose(result, 0.0)

def test_entropy_linear_bra_s6_2():
    bra = basis(2, 0).dag()
    assert bra.type == 'bra'
    result = entropy_linear(bra)
    assert np.isclose(result, 0.0)

def test_entropy_linear_operator_s6_3():
    rho = 0.5 * fock_dm(2, 0) + 0.5 * fock_dm(2, 1)
    assert rho.type == 'oper'
    result = entropy_linear(rho)
    assert np.isclose(result, 0.5)

def test_entropy_linear_ket_3d_s6_4():
    ket = basis(3, 1)
    result = entropy_linear(ket)
    assert np.isclose(result, 0.0)

def test_entropy_linear_bra_3d_s6_5():
    bra = basis(3, 2).dag()
    result = entropy_linear(bra)
    assert np.isclose(result, 0.0)

# === Segment 7 ===
import pytest
import qutip
from qutip.entropy import participation_ratio

def test_participation_ratio_ket_s7_1():
    ket = qutip.basis(3, 1)
    assert ket.type == 'ket'
    assert participation_ratio(ket) == 1.0

def test_participation_ratio_bra_s7_2():
    bra = qutip.basis(3, 1).dag()
    assert bra.type == 'bra'
    assert participation_ratio(bra) == 1.0

def test_participation_ratio_operator_s7_3():
    rho = qutip.ket2dm(qutip.basis(2, 0))
    assert rho.type == 'oper'
    assert participation_ratio(rho) == pytest.approx(1.0)
    rho_mixed = qutip.qeye(2) / 2
    assert participation_ratio(rho_mixed) == pytest.approx(2.0)
    rho_gen = qutip.Qobj([[0.7, 0.0], [0.0, 0.3]])
    expected = 1.0 / (0.7 ** 2 + 0.3 ** 2)
    assert participation_ratio(rho_gen) == pytest.approx(expected)

# === Segment 8 ===
import numpy as np
import pytest
import qutip
from qutip import entropy_mutual, tensor, basis, ket2dm, sigmay

def test_entropy_mutual_int_selections_s8_1():
    psi = (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()
    rho = ket2dm(psi)
    out = entropy_mutual(rho, 0, 1)
    assert np.isclose(out, 2 * np.log(2), atol=1e-10)

def test_entropy_mutual_list_selections_s8_2():
    psi = (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()
    rho = ket2dm(psi)
    out = entropy_mutual(rho, [0], [1])
    assert np.isclose(out, 2 * np.log(2), atol=1e-10)

def test_entropy_mutual_base2_s8_3():
    psi = (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()
    rho = ket2dm(psi)
    out = entropy_mutual(rho, 0, 1, base=2)
    assert np.isclose(out, 2.0, atol=1e-10)

def test_entropy_mutual_sparse_s8_4():
    psi = (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()
    rho = ket2dm(psi)
    out = entropy_mutual(rho, 0, 1, sparse=True)
    assert np.isclose(out, 2 * np.log(2), atol=1e-10)

def test_entropy_mutual_product_state_s8_5():
    psi = tensor(basis(2, 0), basis(2, 0))
    rho = ket2dm(psi)
    out = entropy_mutual(rho, 0, 1)
    assert np.isclose(out, 0.0, atol=1e-10)

def test_entropy_mutual_non_oper_raises_s8_6():
    psi = tensor(basis(2, 0), basis(2, 0))
    with pytest.raises(TypeError):
        entropy_mutual(psi, 0, 1)

def test_entropy_mutual_wrong_selection_count_raises_s8_7():
    psi = (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()
    rho = ket2dm(psi)
    with pytest.raises(TypeError):
        entropy_mutual(rho, [0], [0, 1])

def test_entropy_mutual_three_qubits_s8_8():
    psi = (tensor(basis(2, 0), basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1), basis(2, 1))).unit()
    rho = ket2dm(psi)
    out = entropy_mutual(rho, [0], [1, 2])
    assert np.isclose(out, 2 * np.log(2), atol=1e-10)
