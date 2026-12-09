# === Segment 0 ===
import numpy as np
import pytest
from qutip import concurrence, tensor, sigmay, ket2dm, basis, Qobj
from qutip.core.dimensions import Dimensions

def test_concurrence_ket_valid_s0_1():
    ket = (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()
    assert ket.isket
    assert ket._dims == Dimensions([[2, 2], [1, 1]])
    result = concurrence(ket)
    assert np.isclose(result, 1.0)

def test_concurrence_bra_valid_s0_2():
    ket = (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()
    bra = ket.dag()
    assert bra.isbra
    assert bra._dims == Dimensions([[1, 1], [2, 2]])
    result = concurrence(bra)
    assert np.isclose(result, 1.0)

def test_concurrence_oper_valid_s0_3():
    rho = ket2dm(tensor(basis(2, 0), basis(2, 0)))
    assert rho.isoper
    assert rho._dims == Dimensions([[2, 2], [2, 2]])
    result = concurrence(rho)
    assert np.isclose(result, 0.0)

def test_concurrence_oper_bell_s0_4():
    ket = (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()
    rho = ket2dm(ket)
    result = concurrence(rho)
    assert np.isclose(result, 1.0)

def test_concurrence_ket_wrong_dims_raises_s0_5():
    ket = basis(3, 0)
    assert ket.isket
    assert ket._dims != Dimensions([[2, 2], [1, 1]])
    with pytest.raises(Exception, match='Ket must be tensor product of two qubits.'):
        concurrence(ket)

def test_concurrence_bra_wrong_dims_raises_s0_6():
    bra = basis(3, 0).dag()
    assert bra.isbra
    assert bra._dims != Dimensions([[1, 1], [2, 2]])
    with pytest.raises(Exception, match='Bra must be tensor product of two qubits.'):
        concurrence(bra)

def test_concurrence_oper_wrong_dims_raises_s0_7():
    rho = ket2dm(basis(3, 0))
    assert rho.isoper
    assert rho._dims != Dimensions([[2, 2], [2, 2]])
    with pytest.raises(Exception, match='Density matrix must be tensor product of two qubits.'):
        concurrence(rho)

# === Segment 1 ===
import numpy as np
import pytest
import qutip
from qutip.entropy import negativity

def test_negativity_tracenorm_density_matrix_s1_1():
    bell = (qutip.tensor(qutip.basis(2, 0), qutip.basis(2, 0)) + qutip.tensor(qutip.basis(2, 1), qutip.basis(2, 1))).unit()
    rho = qutip.ket2dm(bell)
    N = negativity(rho, 0, method='tracenorm')
    assert np.isclose(N, 0.5)

def test_negativity_tracenorm_ket_branch_s1_2():
    bell = (qutip.tensor(qutip.basis(2, 0), qutip.basis(2, 0)) + qutip.tensor(qutip.basis(2, 1), qutip.basis(2, 1))).unit()
    assert bell.isket
    N = negativity(bell, 0, method='tracenorm')
    assert np.isclose(N, 0.5)

def test_negativity_tracenorm_bra_branch_s1_3():
    bell = (qutip.tensor(qutip.basis(2, 0), qutip.basis(2, 0)) + qutip.tensor(qutip.basis(2, 1), qutip.basis(2, 1))).unit()
    bra = bell.dag()
    assert bra.isbra
    N = negativity(bra, 0, method='tracenorm')
    assert np.isclose(N, 0.5)

def test_negativity_eigenvalues_method_s1_4():
    bell = (qutip.tensor(qutip.basis(2, 0), qutip.basis(2, 0)) + qutip.tensor(qutip.basis(2, 1), qutip.basis(2, 1))).unit()
    rho = qutip.ket2dm(bell)
    N = negativity(rho, 0, method='eigenvalues')
    assert np.isclose(N, 0.5)

def test_negativity_logarithmic_tracenorm_s1_5():
    bell = (qutip.tensor(qutip.basis(2, 0), qutip.basis(2, 0)) + qutip.tensor(qutip.basis(2, 1), qutip.basis(2, 1))).unit()
    rho = qutip.ket2dm(bell)
    N = negativity(rho, 0, method='tracenorm', logarithmic=True)
    assert np.isclose(N, np.log2(2 * 0.5 + 1))

def test_negativity_logarithmic_eigenvalues_s1_6():
    bell = (qutip.tensor(qutip.basis(2, 0), qutip.basis(2, 0)) + qutip.tensor(qutip.basis(2, 1), qutip.basis(2, 1))).unit()
    rho = qutip.ket2dm(bell)
    N = negativity(rho, 0, method='eigenvalues', logarithmic=True)
    assert np.isclose(N, np.log2(2 * 0.5 + 1))

def test_negativity_unknown_method_raises_s1_7():
    bell = (qutip.tensor(qutip.basis(2, 0), qutip.basis(2, 0)) + qutip.tensor(qutip.basis(2, 1), qutip.basis(2, 1))).unit()
    rho = qutip.ket2dm(bell)
    with pytest.raises(ValueError, match='Unknown method'):
        negativity(rho, 0, method='not-a-method')

# === Segment 2 ===
import numpy as np
import pytest
from qutip import ket2dm, entropy_vn

def test_entropy_vn_ket_s2_1():
    ket = np.array([[1], [0]])
    from qutip import Qobj
    psi = Qobj(ket, dims=[[2], [1]])
    assert psi.type == 'ket'
    result = entropy_vn(psi)
    assert np.isclose(result, 0.0)

def test_entropy_vn_bra_s2_2():
    from qutip import Qobj
    bra = Qobj(np.array([[1, 0]]), dims=[[1], [2]])
    assert bra.type == 'bra'
    result = entropy_vn(bra)
    assert np.isclose(result, 0.0)

def test_entropy_vn_base_2_s2_3():
    from qutip import Qobj
    rho = 0.5 * Qobj(np.array([[1, 0], [0, 0]]), dims=[[2], [2]]) + 0.5 * Qobj(np.array([[0, 0], [0, 1]]), dims=[[2], [2]])
    result = entropy_vn(rho, base=2)
    assert np.isclose(result, 1.0)

def test_entropy_vn_base_e_s2_4():
    from qutip import Qobj
    rho = 0.5 * Qobj(np.array([[1, 0], [0, 0]]), dims=[[2], [2]]) + 0.5 * Qobj(np.array([[0, 0], [0, 1]]), dims=[[2], [2]])
    result = entropy_vn(rho, base=np.e)
    assert np.isclose(result, np.log(2))

def test_entropy_vn_invalid_base_s2_5():
    from qutip import Qobj
    rho = Qobj(np.array([[1, 0], [0, 0]]), dims=[[2], [2]])
    with pytest.raises(ValueError, match='Base must be 2 or e.'):
        entropy_vn(rho, base=10)

def test_entropy_vn_sparse_s2_6():
    from qutip import Qobj
    rho = 0.5 * Qobj(np.array([[1, 0], [0, 0]]), dims=[[2], [2]]) + 0.5 * Qobj(np.array([[0, 0], [0, 1]]), dims=[[2], [2]])
    result = entropy_vn(rho, sparse=True)
    assert np.isclose(result, np.log(2))

# === Segment 3 ===
import pytest
import numpy as np
from qutip import Qobj, sigmax, sigmay, sigmaz, qeye, tensor
from qutip.entropy import entangling_power

def test_entangling_power_non_operator_raises_s3_1():
    ket = Qobj([[1], [0]], dims=[[2], [1]])
    with pytest.raises(Exception, match='U must be an operator.'):
        entangling_power(ket)

def test_entangling_power_wrong_dims_raises_s3_2():
    with pytest.raises(Exception, match='U must be a two-qubit gate.'):
        entangling_power(sigmax())

def test_entangling_power_identity_is_zero_s3_3():
    U = tensor(qeye(2), qeye(2))
    ep = entangling_power(U)
    assert np.isclose(ep, 0.0, atol=1e-12)

def test_entangling_power_cnot_is_maximal_s3_4():
    from qutip.core.gates import cnot
    U = cnot()
    ep = entangling_power(U)
    assert np.isclose(ep, 2.0 / 9.0, atol=1e-12)

def test_entangling_power_swap_is_zero_s3_5():
    from qutip.core.gates import swap
    U = swap()
    ep = entangling_power(U)
    assert np.isclose(ep, 0.0, atol=1e-12)

def test_entangling_power_local_gate_is_zero_s3_6():
    U = tensor(sigmax(), sigmaz())
    ep = entangling_power(U)
    assert np.isclose(ep, 0.0, atol=1e-12)

# === Segment 4 ===
import pytest
import qutip
from qutip.entropy import entropy_linear

def test_entropy_linear_ket_s4_1():
    ket = qutip.basis(2, 0)
    assert ket.type == 'ket'
    result = entropy_linear(ket)
    assert result == pytest.approx(0.0)

def test_entropy_linear_bra_s4_2():
    bra = qutip.basis(2, 0).dag()
    assert bra.type == 'bra'
    result = entropy_linear(bra)
    assert result == pytest.approx(0.0)

def test_entropy_linear_operator_s4_3():
    rho = 0.5 * qutip.fock_dm(2, 0) + 0.5 * qutip.fock_dm(2, 1)
    assert rho.type == 'oper'
    result = entropy_linear(rho)
    assert result == pytest.approx(0.5)

# === Segment 5 ===
import numpy as np
import pytest
import qutip
from qutip.entropy import entropy_vn

def test_participation_ratio_ket_branch_s5_1():
    """Cover lines 347-348: rho.type == 'ket' returns 1.0."""
    ket = qutip.basis(3, 0)
    assert ket.type == 'ket'
    result = qutip.entropy.participation_ratio(ket)
    assert result == 1.0

def test_participation_ratio_bra_branch_s5_2():
    """Cover lines 347-348: rho.type == 'bra' returns 1.0."""
    bra = qutip.basis(3, 0).dag()
    assert bra.type == 'bra'
    result = qutip.entropy.participation_ratio(bra)
    assert result == 1.0

def test_participation_ratio_oper_branch_s5_3():
    """Cover line 350: else branch computes 1.0 / (rho**2).tr()."""
    rho = qutip.ket2dm(qutip.basis(2, 0))
    assert rho.type == 'oper'
    result = qutip.entropy.participation_ratio(rho)
    assert np.isclose(result, 1.0)
    rho_mixed = 0.5 * qutip.ket2dm(qutip.basis(2, 0)) + 0.5 * qutip.ket2dm(qutip.basis(2, 1))
    result_mixed = qutip.entropy.participation_ratio(rho_mixed)
    assert np.isclose(result_mixed, 2.0)

# === Segment 6 ===
import numpy as np
import pytest
from qutip import Qobj, ket, ket2dm, entropy_relative

def test_entropy_relative_ket_inputs_s6_1():
    rho = ket('00')
    sigma = ket('00')
    result = entropy_relative(rho, sigma)
    assert np.isfinite(result)
    assert np.isclose(result, 0.0)

def test_entropy_relative_type_error_s6_2():
    rho = ket2dm(ket('00'))
    sigma = ket('00').dag()
    with pytest.raises(TypeError):
        entropy_relative(rho, sigma)

def test_entropy_relative_dims_mismatch_s6_3():
    rho = ket2dm(ket('00'))
    sigma = ket2dm(ket('000'))
    with pytest.raises(ValueError):
        entropy_relative(rho, sigma)

def test_entropy_relative_base_2_s6_4():
    rho = ket2dm(ket('00'))
    sigma = (rho + ket2dm(ket('01'))).unit()
    result = entropy_relative(rho, sigma, base=2)
    assert np.isclose(result, 1.0)

def test_entropy_relative_base_e_s6_5():
    rho = ket2dm(ket('00'))
    sigma = (rho + ket2dm(ket('01'))).unit()
    result = entropy_relative(rho, sigma, base=np.e)
    assert np.isclose(result, np.log(2))

def test_entropy_relative_invalid_base_s6_6():
    rho = ket2dm(ket('00'))
    sigma = (rho + ket2dm(ket('01'))).unit()
    with pytest.raises(ValueError):
        entropy_relative(rho, sigma, base=10)

def test_entropy_relative_infinite_s6_7():
    rho = ket2dm(ket('1'))
    sigma = ket2dm(ket('0'))
    result = entropy_relative(rho, sigma)
    assert result == np.inf

def test_entropy_relative_sparse_s6_8():
    rho = ket2dm(ket('00'))
    sigma = (rho + ket2dm(ket('01'))).unit()
    result = entropy_relative(rho, sigma, sparse=True)
    assert np.isclose(result, np.log(2))

def test_entropy_relative_identical_s6_9():
    rho = ket2dm(ket('00'))
    result = entropy_relative(rho, rho)
    assert np.isclose(result, 0.0)

# === Segment 7 ===
import numpy as np
import pytest
from qutip import Qobj, ket, ket2dm, entropy_relative

def test_entropy_relative_ket_inputs_s7_1():
    rho = ket('00')
    sigma = ket('00')
    result = entropy_relative(rho, sigma)
    assert np.isfinite(result)
    assert np.isclose(result, 0.0)

def test_entropy_relative_type_error_s7_2():
    rho = ket2dm(ket('00'))
    sigma = ket('00').dag()
    with pytest.raises(TypeError):
        entropy_relative(rho, sigma)

def test_entropy_relative_dims_mismatch_s7_3():
    rho = ket2dm(ket('00'))
    sigma = ket2dm(ket('000'))
    with pytest.raises(ValueError):
        entropy_relative(rho, sigma)

def test_entropy_relative_base_2_s7_4():
    rho = ket2dm(ket('00'))
    sigma = (rho + ket2dm(ket('01'))).unit()
    result = entropy_relative(rho, sigma, base=2)
    assert np.isclose(result, 1.0)

def test_entropy_relative_base_e_s7_5():
    rho = ket2dm(ket('00'))
    sigma = (rho + ket2dm(ket('01'))).unit()
    result = entropy_relative(rho, sigma, base=np.e)
    assert np.isclose(result, np.log(2))

def test_entropy_relative_invalid_base_s7_6():
    rho = ket2dm(ket('00'))
    sigma = (rho + ket2dm(ket('01'))).unit()
    with pytest.raises(ValueError):
        entropy_relative(rho, sigma, base=10)

def test_entropy_relative_infinite_s7_7():
    rho = ket2dm(ket('1'))
    sigma = ket2dm(ket('0'))
    result = entropy_relative(rho, sigma)
    assert result == np.inf

def test_entropy_relative_sparse_s7_8():
    rho = ket2dm(ket('00'))
    sigma = (rho + ket2dm(ket('01'))).unit()
    result = entropy_relative(rho, sigma, sparse=True)
    assert np.isclose(result, np.log(2))

def test_entropy_relative_identical_s7_9():
    rho = ket2dm(ket('00'))
    result = entropy_relative(rho, rho)
    assert np.isclose(result, 0.0)

def test_entropy_relative_nonreal_rho_eigenvalues_s7_10(monkeypatch):
    import qutip.entropy as entropy_mod
    from qutip.core import data as _data
    rho = ket2dm(ket('00'))
    sigma = (rho + ket2dm(ket('01'))).unit()
    real_eigs = _data.eigs

    def fake_eigs(data, isherm, vecs):
        vals, vcs = real_eigs(data, isherm, vecs)
        vals = np.asarray(vals, dtype=complex)
        vals = vals + 1j * 1.0
        return (vals, vcs)
    monkeypatch.setattr(entropy_mod._data, 'eigs', fake_eigs)
    with pytest.raises(ValueError):
        entropy_relative(rho, sigma)

def test_entropy_relative_nonreal_sigma_eigenvalues_s7_11(monkeypatch):
    import qutip.entropy as entropy_mod
    from qutip.core import data as _data
    rho = ket2dm(ket('00'))
    sigma = (rho + ket2dm(ket('01'))).unit()
    real_eigs = _data.eigs
    call_count = {'n': 0}

    def fake_eigs(data, isherm, vecs):
        vals, vcs = real_eigs(data, isherm, vecs)
        call_count['n'] += 1
        if call_count['n'] == 2:
            vals = np.asarray(vals, dtype=complex)
            vals = vals + 1j * 1.0
        return (vals, vcs)
    monkeypatch.setattr(entropy_mod._data, 'eigs', fake_eigs)
    with pytest.raises(ValueError):
        entropy_relative(rho, sigma)

# === Segment 8 ===
import numpy as np
import pytest
from qutip import Qobj, tensor, basis, sigmax, sigmay, sigmaz, qeye
from qutip.entropy import entropy_mutual, entropy_vn

def _bell_state():
    """Return a 2-qubit Bell state density matrix (pure, dims [[2,2],[2,2]])."""
    psi = (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 1), basis(2, 1))).unit()
    return psi * psi.dag()

def test_entropy_mutual_int_selections_s8_1():
    """Cover lines 179-195 with int selA/selB (branches 180-183 True)."""
    rho = _bell_state()
    out = entropy_mutual(rho, 0, 1)
    assert np.isclose(out, 2 * np.log(2))
    out_list = entropy_mutual(rho, [0], [1])
    assert np.isclose(out, out_list)

def test_entropy_mutual_list_selections_base2_sparse_s8_2():
    """Cover lines 190-195 with list selections, base=2 and sparse=True."""
    rho = _bell_state()
    out = entropy_mutual(rho, [0], [1], base=2, sparse=True)
    assert np.isclose(out, 2.0)

def test_entropy_mutual_not_oper_raises_s8_3():
    """Cover line 185: rho.type != 'oper' raises TypeError."""
    ket = tensor(basis(2, 0), basis(2, 0))
    assert ket.type == 'ket'
    with pytest.raises(TypeError, match='Input must be a density matrix.'):
        entropy_mutual(ket, 0, 1)

def test_entropy_mutual_wrong_component_count_raises_s8_4():
    """Cover line 187: mismatched number of selected components raises."""
    rho = _bell_state()
    with pytest.raises(TypeError, match='Number of selected components must match'):
        entropy_mutual(rho, [0], [])

def test_entropy_mutual_require_pure_dims_raises_s8_5():
    """Cover line 179: _require_pure_dims raises for non-pure dims."""
    rho = _bell_state()
    bad = Qobj(rho.full(), dims=[[[2], [2]], [[2], [2]]])
    with pytest.raises(Exception):
        entropy_mutual(bad, 0, 1)
