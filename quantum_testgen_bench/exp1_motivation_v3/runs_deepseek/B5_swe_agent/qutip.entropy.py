"""Deterministic pytest unit tests for the installed ``qutip.entropy`` module."""

import numpy as np
import pytest

import qutip
from qutip import (
    basis,
    bell_state,
    identity,
    ket,
    ket2dm,
    tensor,
)
from qutip.core.gates import cnot, swap
from qutip.entropy import (
    concurrence,
    entangling_power,
    entropy_conditional,
    entropy_linear,
    entropy_mutual,
    entropy_relative,
    entropy_vn,
    negativity,
    participation_ratio,
)

# ---------------------------------------------------------------------------
# helpers / fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def maximally_mixed():
    return 0.5 * identity(2)


@pytest.fixture
def bell():
    return ket2dm(bell_state())


# ---------------------------------------------------------------------------
# entropy_vn
# ---------------------------------------------------------------------------


def test_entropy_vn_pure_state_is_zero():
    assert entropy_vn(ket2dm(basis(2, 0))) == pytest.approx(0.0, abs=1e-12)


def test_entropy_vn_ket_input_converted():
    assert entropy_vn(basis(2, 0)) == pytest.approx(0.0, abs=1e-12)


def test_entropy_vn_bra_input_converted():
    assert entropy_vn(basis(2, 0).dag()) == pytest.approx(0.0, abs=1e-12)


def test_entropy_vn_maximally_mixed_base2(maximally_mixed):
    assert entropy_vn(maximally_mixed, base=2) == pytest.approx(1.0, abs=1e-12)


def test_entropy_vn_maximally_mixed_base_e(maximally_mixed):
    assert entropy_vn(maximally_mixed) == pytest.approx(np.log(2), abs=1e-12)


def test_entropy_vn_base_e_explicit(maximally_mixed):
    assert entropy_vn(maximally_mixed, base=np.e) == pytest.approx(
        np.log(2), abs=1e-12
    )


def test_entropy_vn_docstring_example():
    rho = 0.5 * qutip.fock_dm(2, 0) + 0.5 * qutip.fock_dm(2, 1)
    assert entropy_vn(rho, 2) == pytest.approx(1.0, abs=1e-12)


def test_entropy_vn_sparse_matches_dense(maximally_mixed):
    dense = entropy_vn(maximally_mixed, base=2, sparse=False)
    sparse = entropy_vn(maximally_mixed, base=2, sparse=True)
    assert sparse == pytest.approx(dense, abs=1e-10)


def test_entropy_vn_invalid_base(maximally_mixed):
    with pytest.raises(ValueError, match="Base must be 2 or e."):
        entropy_vn(maximally_mixed, base=10)


def test_entropy_vn_returns_real_float(maximally_mixed):
    val = entropy_vn(maximally_mixed)
    assert isinstance(val, float)
    assert np.isreal(val)


def test_entropy_vn_three_level_mixed():
    rho = identity(3) / 3.0
    assert entropy_vn(rho, base=2) == pytest.approx(np.log2(3), abs=1e-12)


def test_entropy_vn_nonnegative_random_diagonal():
    rng = np.random.default_rng(1234)
    p = rng.random(5)
    p /= p.sum()
    rho = qutip.Qobj(np.diag(p))
    assert entropy_vn(rho, base=2) >= -1e-12


# ---------------------------------------------------------------------------
# entropy_linear
# ---------------------------------------------------------------------------


def test_entropy_linear_pure_state():
    assert entropy_linear(ket2dm(basis(2, 0))) == pytest.approx(0.0, abs=1e-12)


def test_entropy_linear_ket_input():
    assert entropy_linear(basis(2, 0)) == pytest.approx(0.0, abs=1e-12)


def test_entropy_linear_bra_input():
    assert entropy_linear(basis(2, 0).dag()) == pytest.approx(0.0, abs=1e-12)


def test_entropy_linear_maximally_mixed(maximally_mixed):
    assert entropy_linear(maximally_mixed) == pytest.approx(0.5, abs=1e-12)


def test_entropy_linear_docstring_example():
    rho = 0.5 * qutip.fock_dm(2, 0) + 0.5 * qutip.fock_dm(2, 1)
    assert entropy_linear(rho) == pytest.approx(0.5, abs=1e-12)


def test_entropy_linear_three_level():
    rho = identity(3) / 3.0
    assert entropy_linear(rho) == pytest.approx(2.0 / 3.0, abs=1e-12)


def test_entropy_linear_returns_real(maximally_mixed):
    val = entropy_linear(maximally_mixed)
    assert isinstance(val, float)
    assert np.isreal(val)


# ---------------------------------------------------------------------------
# concurrence
# ---------------------------------------------------------------------------


def test_concurrence_product_state_ket():
    assert concurrence(tensor(basis(2, 0), basis(2, 0))) == pytest.approx(
        0.0, abs=1e-12
    )


def test_concurrence_product_state_bra():
    bra = tensor(basis(2, 0), basis(2, 0)).dag()
    assert concurrence(bra) == pytest.approx(0.0, abs=1e-12)


def test_concurrence_bell_state_ket():
    assert concurrence(bell_state()) == pytest.approx(1.0, abs=1e-12)


def test_concurrence_bell_state_dm(bell):
    assert concurrence(bell) == pytest.approx(1.0, abs=1e-12)


def test_concurrence_maximally_mixed_two_qubit():
    rho = identity([2, 2]) / 4.0
    assert concurrence(rho) == pytest.approx(0.0, abs=1e-12)


def test_concurrence_ket_wrong_dims_raises():
    with pytest.raises(Exception, match="Ket must be tensor product of two qubits."):
        concurrence(ket([0, 0, 1, 1]))


def test_concurrence_bra_wrong_dims_raises():
    with pytest.raises(Exception, match="Bra must be tensor product of two qubits."):
        concurrence(ket([0, 0, 1, 1]).dag())


def test_concurrence_oper_wrong_dims_raises():
    with pytest.raises(
        Exception, match="Density matrix must be tensor product of two qubits."
    ):
        concurrence(ket2dm(basis(3, 0)))


def test_concurrence_bounded():
    for k in range(4):
        c = concurrence(tensor(basis(2, 0), basis(2, k % 2)))
        assert -1e-12 <= c <= 1.0 + 1e-12


# ---------------------------------------------------------------------------
# negativity
# ---------------------------------------------------------------------------


def test_negativity_bell_state(bell):
    assert negativity(bell, 0) == pytest.approx(0.5, abs=1e-10)


def test_negativity_bell_state_subsys1(bell):
    assert negativity(bell, 1) == pytest.approx(0.5, abs=1e-10)


def test_negativity_product_state():
    rho = ket2dm(tensor(basis(2, 0), basis(2, 0)))
    assert negativity(rho, 0) == pytest.approx(0.0, abs=1e-10)


def test_negativity_ket_input():
    assert negativity(bell_state(), 0) == pytest.approx(0.5, abs=1e-10)


def test_negativity_eigenvalues_method(bell):
    assert negativity(bell, 0, method="eigenvalues") == pytest.approx(
        0.5, abs=1e-10
    )


def test_negativity_methods_agree(bell):
    a = negativity(bell, 0, method="tracenorm")
    b = negativity(bell, 0, method="eigenvalues")
    assert a == pytest.approx(b, abs=1e-10)


def test_negativity_logarithmic(bell):
    assert negativity(bell, 0, logarithmic=True) == pytest.approx(1.0, abs=1e-10)


def test_negativity_logarithmic_product_state():
    rho = ket2dm(tensor(basis(2, 0), basis(2, 0)))
    assert negativity(rho, 0, logarithmic=True) == pytest.approx(0.0, abs=1e-10)


def test_negativity_unknown_method_raises(bell):
    with pytest.raises(ValueError, match="Unknown method"):
        negativity(bell, 0, method="bogus")


# ---------------------------------------------------------------------------
# entropy_mutual
# ---------------------------------------------------------------------------


def test_entropy_mutual_bell_state(bell):
    assert entropy_mutual(bell, 0, 1) == pytest.approx(2 * np.log(2), abs=1e-10)


def test_entropy_mutual_bell_state_base2(bell):
    assert entropy_mutual(bell, 0, 1, base=2) == pytest.approx(2.0, abs=1e-10)


def test_entropy_mutual_product_state():
    rho = ket2dm(tensor(basis(2, 0), basis(2, 0)))
    assert entropy_mutual(rho, 0, 1) == pytest.approx(0.0, abs=1e-10)


def test_entropy_mutual_list_selection(bell):
    a = entropy_mutual(bell, [0], [1])
    b = entropy_mutual(bell, 0, 1)
    assert a == pytest.approx(b, abs=1e-12)


def test_entropy_mutual_sparse(bell):
    dense = entropy_mutual(bell, 0, 1, sparse=False)
    sparse = entropy_mutual(bell, 0, 1, sparse=True)
    assert sparse == pytest.approx(dense, abs=1e-10)


def test_entropy_mutual_non_oper_raises():
    with pytest.raises(TypeError, match="Input must be a density matrix."):
        entropy_mutual(basis(2, 0), 0, 1)


def test_entropy_mutual_wrong_component_count_raises():
    rho = ket2dm(tensor(basis(2, 0), basis(2, 0), basis(2, 0)))
    with pytest.raises(TypeError, match="Number of selected components"):
        entropy_mutual(rho, 0, 1)


def test_entropy_mutual_symmetric(bell):
    a = entropy_mutual(bell, 0, 1)
    b = entropy_mutual(bell, 1, 0)
    assert a == pytest.approx(b, abs=1e-12)


# ---------------------------------------------------------------------------
# entropy_conditional
# ---------------------------------------------------------------------------


def test_entropy_conditional_bell_state(bell):
    assert entropy_conditional(bell, 0) == pytest.approx(-np.log(2), abs=1e-10)


def test_entropy_conditional_bell_state_base2(bell):
    assert entropy_conditional(bell, 0, base=2) == pytest.approx(-1.0, abs=1e-10)


def test_entropy_conditional_product_state():
    rho = ket2dm(tensor(basis(2, 0), basis(2, 0)))
    assert entropy_conditional(rho, 0) == pytest.approx(0.0, abs=1e-10)


def test_entropy_conditional_list_selection(bell):
    a = entropy_conditional(bell, [0])
    b = entropy_conditional(bell, 0)
    assert a == pytest.approx(b, abs=1e-12)


def test_entropy_conditional_non_oper_raises():
    with pytest.raises(TypeError, match="Input must be density matrix."):
        entropy_conditional(basis(2, 0), 0)


def test_entropy_conditional_relation(bell):
    s_ab = entropy_vn(bell)
    s_b = entropy_vn(qutip.ptrace(bell, [0]))
    assert entropy_conditional(bell, 0) == pytest.approx(s_ab - s_b, abs=1e-10)


# ---------------------------------------------------------------------------
# entropy_relative
# ---------------------------------------------------------------------------


def test_entropy_relative_identical_states_zero():
    rho = ket2dm(ket("00"))
    assert entropy_relative(rho, rho) == pytest.approx(0.0, abs=1e-10)


def test_entropy_relative_docstring_base2():
    rho = ket2dm(ket("00"))
    sigma = (rho + ket2dm(ket("01"))).unit()
    assert entropy_relative(rho, sigma, base=2) == pytest.approx(1.0, abs=1e-10)


def test_entropy_relative_docstring_base_e():
    rho = ket2dm(ket("00"))
    sigma = (rho + ket2dm(ket("01"))).unit()
    assert entropy_relative(rho, sigma) == pytest.approx(np.log(2), abs=1e-10)


def test_entropy_relative_ket_inputs():
    rho = ket("00")
    sigma = ket("00")
    assert entropy_relative(rho, sigma) == pytest.approx(0.0, abs=1e-10)


def test_entropy_relative_infinite_for_disjoint_support():
    rho = ket2dm(ket("00"))
    sigma = ket2dm(ket("11"))
    assert np.isinf(entropy_relative(rho, sigma))


def test_entropy_relative_nonnegative():
    rho = ket2dm(ket("00"))
    sigma = (ket2dm(ket("00")) + ket2dm(ket("01"))).unit()
    assert entropy_relative(rho, sigma) >= -1e-12


def test_entropy_relative_non_oper_raises():
    with pytest.raises(TypeError, match="Inputs must be density matrices."):
        entropy_relative(ket("00"), ket("00").dag())


def test_entropy_relative_dims_mismatch_raises():
    with pytest.raises(ValueError, match="Inputs must have the same shape and dims."):
        entropy_relative(ket2dm(ket("00")), ket2dm(ket("0")))


def test_entropy_relative_invalid_base_raises():
    rho = ket2dm(ket("00"))
    with pytest.raises(ValueError, match="Base must be 2 or e."):
        entropy_relative(rho, rho, base=10)


def test_entropy_relative_sparse_matches_dense():
    rho = ket2dm(ket("00"))
    sigma = (ket2dm(ket("00")) + ket2dm(ket("01"))).unit()
    dense = entropy_relative(rho, sigma, sparse=False)
    sparse = entropy_relative(rho, sigma, sparse=True)
    assert sparse == pytest.approx(dense, abs=1e-10)


# ---------------------------------------------------------------------------
# participation_ratio
# ---------------------------------------------------------------------------


def test_participation_ratio_pure_ket():
    assert participation_ratio(basis(2, 0)) == pytest.approx(1.0, abs=1e-12)


def test_participation_ratio_pure_bra():
    assert participation_ratio(basis(2, 0).dag()) == pytest.approx(1.0, abs=1e-12)


def test_participation_ratio_pure_dm():
    assert participation_ratio(ket2dm(basis(2, 0))) == pytest.approx(
        1.0, abs=1e-12
    )


def test_participation_ratio_maximally_mixed(maximally_mixed):
    assert participation_ratio(maximally_mixed) == pytest.approx(2.0, abs=1e-12)


def test_participation_ratio_three_level():
    rho = identity(3) / 3.0
    assert participation_ratio(rho) == pytest.approx(3.0, abs=1e-12)


# ---------------------------------------------------------------------------
# entangling_power
# ---------------------------------------------------------------------------


def test_entangling_power_identity_is_zero():
    assert entangling_power(identity([2, 2])) == pytest.approx(0.0, abs=1e-10)


def test_entangling_power_swap_is_zero():
    assert entangling_power(swap()) == pytest.approx(0.0, abs=1e-10)


def test_entangling_power_cnot():
    assert entangling_power(cnot()) == pytest.approx(2.0 / 9.0, abs=1e-10)


def test_entangling_power_bounded():
    for U in (identity([2, 2]), swap(), cnot()):
        ep = entangling_power(U)
        assert -1e-10 <= ep <= 2.0 / 9.0 + 1e-10


def test_entangling_power_non_oper_raises():
    with pytest.raises(Exception, match="U must be an operator."):
        entangling_power(basis(2, 0))


def test_entangling_power_wrong_dims_raises():
    with pytest.raises(Exception, match="U must be a two-qubit gate."):
        entangling_power(identity(3))


# ---------------------------------------------------------------------------
# module metadata
# ---------------------------------------------------------------------------


def test_all_exports_present():
    import qutip.entropy as entropy_mod

    expected = {
        "entropy_vn",
        "entropy_linear",
        "entropy_mutual",
        "negativity",
        "concurrence",
        "entropy_conditional",
        "entangling_power",
        "entropy_relative",
    }
    assert expected.issubset(set(entropy_mod.__all__))
    for name in expected:
        assert hasattr(entropy_mod, name)


# ---------------------------------------------------------------------------
# additional edge cases / invariants
# ---------------------------------------------------------------------------


def test_entropy_vn_zero_eigenvalue_threshold():
    # a pure state has zero eigenvalues; the threshold branch must not
    # produce nan/inf
    rho = qutip.Qobj(np.diag([1.0, 0.0, 0.0]))
    val = entropy_vn(rho, base=2)
    assert np.isfinite(val)
    assert val == pytest.approx(0.0, abs=1e-12)


def test_entropy_vn_orthogonal_mixture():
    rho = 0.5 * ket2dm(basis(2, 0)) + 0.5 * ket2dm(basis(2, 1))
    assert entropy_vn(rho, base=2) == pytest.approx(1.0, abs=1e-12)


def test_entropy_linear_orthogonal_mixture():
    rho = 0.5 * ket2dm(basis(2, 0)) + 0.5 * ket2dm(basis(2, 1))
    assert entropy_linear(rho) == pytest.approx(0.5, abs=1e-12)


def test_entropy_relative_mixed_states_value():
    rho = 0.5 * ket2dm(basis(2, 0)) + 0.5 * ket2dm(basis(2, 1))
    sigma = 0.7 * ket2dm(basis(2, 0)) + 0.3 * ket2dm(basis(2, 1))
    expected = 0.5 * np.log2(0.5 / 0.7) + 0.5 * np.log2(0.5 / 0.3)
    assert entropy_relative(rho, sigma, base=2) == pytest.approx(
        expected, abs=1e-10
    )


def test_entropy_relative_asymmetric():
    rho = 0.5 * ket2dm(basis(2, 0)) + 0.5 * ket2dm(basis(2, 1))
    sigma = 0.7 * ket2dm(basis(2, 0)) + 0.3 * ket2dm(basis(2, 1))
    a = entropy_relative(rho, sigma)
    b = entropy_relative(sigma, rho)
    assert a != pytest.approx(b, abs=1e-6)


def test_negativity_ghz_state():
    ghz = (
        tensor(basis(2, 0), basis(2, 0), basis(2, 0))
        + tensor(basis(2, 1), basis(2, 1), basis(2, 1))
    ).unit()
    rho = ket2dm(ghz)
    assert negativity(rho, 0) == pytest.approx(0.5, abs=1e-10)
    assert negativity(rho, 0, logarithmic=True) == pytest.approx(1.0, abs=1e-10)


def test_entropy_mutual_ghz_partition():
    ghz = (
        tensor(basis(2, 0), basis(2, 0), basis(2, 0))
        + tensor(basis(2, 1), basis(2, 1), basis(2, 1))
    ).unit()
    rho = ket2dm(ghz)
    # S(A:BC) = log(2) for a GHZ state
    assert entropy_mutual(rho, [0], [1, 2]) == pytest.approx(np.log(2), abs=1e-10)


def test_entropy_conditional_ghz():
    ghz = (
        tensor(basis(2, 0), basis(2, 0), basis(2, 0))
        + tensor(basis(2, 1), basis(2, 1), basis(2, 1))
    ).unit()
    rho = ket2dm(ghz)
    # S(AB|C) = S(ABC) - S(C) = 0 - log(2)
    assert entropy_conditional(rho, [0, 1]) == pytest.approx(-np.log(2), abs=1e-10)


def test_concurrence_werner_state_monotone():
    # concurrence of a Werner state decreases with mixing
    bell = ket2dm(bell_state())
    mixed = identity([2, 2]) / 4.0
    prev = None
    for p in (1.0, 0.75, 0.5, 0.25):
        rho = p * bell + (1 - p) * mixed
        c = concurrence(rho)
        assert c >= -1e-12
        if prev is not None:
            assert c <= prev + 1e-12
        prev = c


def test_entropy_vn_consistency_with_linear_pure():
    # for a pure state both entropies vanish
    psi = (basis(2, 0) + basis(2, 1)).unit()
    rho = ket2dm(psi)
    assert entropy_vn(rho) == pytest.approx(0.0, abs=1e-12)
    assert entropy_linear(rho) == pytest.approx(0.0, abs=1e-12)
