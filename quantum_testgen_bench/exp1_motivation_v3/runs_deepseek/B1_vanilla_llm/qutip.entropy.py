import pytest
import numpy as np
import qutip
from qutip.entropy import (
    entropy_vn,
    entropy_linear,
    entropy_mutual,
    negativity,
    concurrence,
    entropy_conditional,
    entangling_power,
    entropy_relative,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _bell_state():
    return (qutip.tensor(qutip.basis(2, 0), qutip.basis(2, 0)) +
            qutip.tensor(qutip.basis(2, 1), qutip.basis(2, 1))).unit()


def _max_mixed_2():
    return qutip.Qobj(np.eye(2) / 2, dims=[[2], [2]])


def _max_mixed_4():
    return qutip.Qobj(np.eye(4) / 4, dims=[[2, 2], [2, 2]])


# ---------------------------------------------------------------------------
# entropy_vn
# ---------------------------------------------------------------------------

def test_entropy_vn_pure_state_is_zero():
    psi = qutip.basis(2, 0)
    assert entropy_vn(psi) == pytest.approx(0.0, abs=1e-12)


def test_entropy_vn_max_mixed_qubit():
    rho = _max_mixed_2()
    assert entropy_vn(rho) == pytest.approx(np.log(2), abs=1e-12)
    assert entropy_vn(rho, base=2) == pytest.approx(1.0, abs=1e-12)


def test_entropy_vn_ket_and_dm_agree():
    psi = (qutip.basis(2, 0) + qutip.basis(2, 1)).unit()
    dm = qutip.ket2dm(psi)
    assert entropy_vn(psi) == pytest.approx(entropy_vn(dm), abs=1e-12)


def test_entropy_vn_bra_input():
    psi = qutip.basis(2, 0)
    bra = psi.dag()
    assert entropy_vn(bra) == pytest.approx(0.0, abs=1e-12)


def test_entropy_vn_invalid_base():
    rho = _max_mixed_2()
    with pytest.raises(ValueError):
        entropy_vn(rho, base=10)


def test_entropy_vn_sparse():
    rho = _max_mixed_2()
    assert entropy_vn(rho, sparse=True) == pytest.approx(np.log(2), abs=1e-12)


# ---------------------------------------------------------------------------
# entropy_linear
# ---------------------------------------------------------------------------

def test_entropy_linear_pure_state():
    psi = qutip.basis(2, 0)
    assert entropy_linear(psi) == pytest.approx(0.0, abs=1e-12)


def test_entropy_linear_max_mixed_qubit():
    rho = _max_mixed_2()
    # 1 - Tr(rho^2) = 1 - 1/2 = 1/2
    assert entropy_linear(rho) == pytest.approx(0.5, abs=1e-12)


def test_entropy_linear_ket_dm_agree():
    psi = (qutip.basis(2, 0) + qutip.basis(2, 1)).unit()
    dm = qutip.ket2dm(psi)
    assert entropy_linear(psi) == pytest.approx(entropy_linear(dm), abs=1e-12)


# ---------------------------------------------------------------------------
# concurrence
# ---------------------------------------------------------------------------

def test_concurrence_bell_state():
    psi = _bell_state()
    assert concurrence(psi) == pytest.approx(1.0, abs=1e-12)


def test_concurrence_product_state():
    psi = qutip.tensor(qutip.basis(2, 0), qutip.basis(2, 0))
    assert concurrence(psi) == pytest.approx(0.0, abs=1e-12)


def test_concurrence_dm_bell():
    psi = _bell_state()
    dm = qutip.ket2dm(psi)
    assert concurrence(dm) == pytest.approx(1.0, abs=1e-12)


def test_concurrence_bra_input():
    psi = _bell_state()
    bra = psi.dag()
    assert concurrence(bra) == pytest.approx(1.0, abs=1e-12)


def test_concurrence_bad_ket_dims():
    psi = qutip.basis(4, 0)
    with pytest.raises(Exception):
        concurrence(psi)


def test_concurrence_bad_oper_dims():
    rho = qutip.Qobj(np.eye(4) / 4, dims=[[4], [4]])
    with pytest.raises(Exception):
        concurrence(rho)


# ---------------------------------------------------------------------------
# negativity
# ---------------------------------------------------------------------------

def test_negativity_bell_state():
    psi = _bell_state()
    assert negativity(psi, 0) == pytest.approx(0.5, abs=1e-12)


def test_negativity_product_state():
    psi = qutip.tensor(qutip.basis(2, 0), qutip.basis(2, 0))
    assert negativity(psi, 0) == pytest.approx(0.0, abs=1e-12)


def test_negativity_eigenvalues_method():
    psi = _bell_state()
    assert negativity(psi, 0, method='eigenvalues') == pytest.approx(0.5, abs=1e-12)


def test_negativity_logarithmic():
    psi = _bell_state()
    # log2(2*0.5 + 1) = log2(2) = 1
    assert negativity(psi, 0, logarithmic=True) == pytest.approx(1.0, abs=1e-12)


def test_negativity_invalid_method():
    psi = _bell_state()
    with pytest.raises(ValueError):
        negativity(psi, 0, method='bogus')


def test_negativity_dm_input():
    psi = _bell_state()
    dm = qutip.ket2dm(psi)
    assert negativity(dm, 0) == pytest.approx(0.5, abs=1e-12)


# ---------------------------------------------------------------------------
# entropy_mutual
# ---------------------------------------------------------------------------

def test_entropy_mutual_bell_state():
    psi = _bell_state()
    dm = qutip.ket2dm(psi)
    # S(A) + S(B) - S(AB) = log2 + log2 - 0 = 2 log 2
    assert entropy_mutual(dm, 0, 1) == pytest.approx(2 * np.log(2), abs=1e-12)


def test_entropy_mutual_product_state():
    psi = qutip.tensor(qutip.basis(2, 0), qutip.basis(2, 0))
    dm = qutip.ket2dm(psi)
    assert entropy_mutual(dm, 0, 1) == pytest.approx(0.0, abs=1e-12)


def test_entropy_mutual_int_selection():
    psi = _bell_state()
    dm = qutip.ket2dm(psi)
    assert entropy_mutual(dm, 0, 1) == pytest.approx(
        entropy_mutual(dm, [0], [1]), abs=1e-12)


def test_entropy_mutual_ket_raises():
    psi = _bell_state()
    with pytest.raises(TypeError):
        entropy_mutual(psi, 0, 1)


def test_entropy_mutual_selection_mismatch():
    rho = _max_mixed_4()
    with pytest.raises(TypeError):
        entropy_mutual(rho, [0], [1, 0])  # 3 != 2


# ---------------------------------------------------------------------------
# entropy_relative
# ---------------------------------------------------------------------------

def test_entropy_relative_identical_states():
    rho = _max_mixed_2()
    assert entropy_relative(rho, rho) == pytest.approx(0.0, abs=1e-12)


def test_entropy_relative_pure_vs_mixed():
    psi = qutip.basis(2, 0)
    rho = qutip.ket2dm(psi)
    sigma = _max_mixed_2()
    # S(rho||sigma) = log 2
    assert entropy_relative(rho, sigma) == pytest.approx(np.log(2), abs=1e-12)


def test_entropy_relative_base2():
    psi = qutip.basis(2, 0)
    rho = qutip.ket2dm(psi)
    sigma = _max_mixed_2()
    assert entropy_relative(rho, sigma, base=2) == pytest.approx(1.0, abs=1e-12)


def test_entropy_relative_invalid_base():
    rho = _max_mixed_2()
    with pytest.raises(ValueError):
        entropy_relative(rho, rho, base=10)


def test_entropy_relative_ket_inputs():
    psi = qutip.basis(2, 0)
    sigma = _max_mixed_2()
    assert entropy_relative(psi, sigma) == pytest.approx(np.log(2), abs=1e-12)


def test_entropy_relative_dims_mismatch():
    rho = _max_mixed_2()
    sigma = _max_mixed_4()
    with pytest.raises(ValueError):
        entropy_relative(rho, sigma)


def test_entropy_relative_non_dm_raises():
    # A bra (dims [[1],[2]]) is neither ket nor oper, so it should raise.
    bra = qutip.basis(2, 0).dag()
    sigma = _max_mixed_2()
    with pytest.raises(TypeError):
        entropy_relative(bra, sigma)


# ---------------------------------------------------------------------------
# entropy_conditional
# ---------------------------------------------------------------------------

def test_entropy_conditional_bell_state():
    psi = _bell_state()
    dm = qutip.ket2dm(psi)
    # S(A|B) = S(AB) - S(B) = 0 - log 2 = -log 2
    assert entropy_conditional(dm, 1) == pytest.approx(-np.log(2), abs=1e-12)


def test_entropy_conditional_product_state():
    psi = qutip.tensor(qutip.basis(2, 0), qutip.basis(2, 0))
    dm = qutip.ket2dm(psi)
    assert entropy_conditional(dm, 1) == pytest.approx(0.0, abs=1e-12)


def test_entropy_conditional_int_selection():
    psi = _bell_state()
    dm = qutip.ket2dm(psi)
    assert entropy_conditional(dm, 1) == pytest.approx(
        entropy_conditional(dm, [1]), abs=1e-12)


def test_entropy_conditional_ket_raises():
    psi = _bell_state()
    with pytest.raises(TypeError):
        entropy_conditional(psi, 1)


# ---------------------------------------------------------------------------
# entangling_power
# ---------------------------------------------------------------------------

def test_entangling_power_swap():
    U = qutip.core.gates.swap()
    # Swap gate has entangling power 2/9
    assert entangling_power(U) == pytest.approx(2.0 / 9.0, abs=1e-12)


def test_entangling_power_identity():
    U = qutip.tensor(qutip.qeye(2), qutip.qeye(2))
    assert entangling_power(U) == pytest.approx(0.0, abs=1e-12)


def test_entangling_power_cnot():
    U = qutip.core.gates.cnot()
    # CNOT entangling power is 2/9
    assert entangling_power(U) == pytest.approx(2.0 / 9.0, abs=1e-12)


def test_entangling_power_bad_dims():
    U = qutip.qeye(3)
    with pytest.raises(Exception):
        entangling_power(U)


def test_entangling_power_non_operator():
    ket = qutip.basis(4, 0)
    with pytest.raises(Exception):
        entangling_power(ket)