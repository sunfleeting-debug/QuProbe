"""Deterministic pytest suite for the installed ``qutip.entropy`` module.

Every symbol under test is imported from the *real installed* package
``qutip.entropy`` -- never from the read-only reference copy
``target_source_readonly.py``.

The suite exercises each public function for happy paths, analytic values,
branch coverage, error conditions and behavioural invariants.  It is
deterministic: all states are fixed, no random sampling is used.
"""

import math

import numpy as np
import pytest

from qutip import Qobj, basis, ket2dm, qeye, sigmay, tensor
from qutip.entropy import (
    __all__ as entropy_all,
)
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

TOL = 1e-10
LOG2 = math.log(2)


# ---------------------------------------------------------------------------
# Shared deterministic states
# ---------------------------------------------------------------------------
@pytest.fixture
def bell_ket():
    """Maximally entangled two-qubit state (|00> + |11>)/sqrt(2)."""
    return (tensor(basis(2, 0), basis(2, 0))
            + tensor(basis(2, 1), basis(2, 1))).unit()


@pytest.fixture
def bell_dm(bell_ket):
    return ket2dm(bell_ket)


@pytest.fixture
def product_ket():
    return tensor(basis(2, 0), basis(2, 1))


@pytest.fixture
def product_dm(product_ket):
    return ket2dm(product_ket)


@pytest.fixture
def max_mixed_qubit():
    return qeye(2) / 2


@pytest.fixture
def classical_mixture():
    """Separable (unentangled) two-qubit mixed state."""
    return (0.5 * ket2dm(tensor(basis(2, 0), basis(2, 0)))
            + 0.5 * ket2dm(tensor(basis(2, 1), basis(2, 1))))


@pytest.fixture
def ghz_ket():
    return (tensor(basis(2, 0), basis(2, 0), basis(2, 0))
            + tensor(basis(2, 1), basis(2, 1), basis(2, 1))).unit()


# ---------------------------------------------------------------------------
# module surface
# ---------------------------------------------------------------------------
def test_all_exports_are_callable():
    expected = {
        "entropy_vn", "entropy_linear", "entropy_mutual", "negativity",
        "concurrence", "entropy_conditional", "entangling_power",
        "entropy_relative",
    }
    assert set(entropy_all) == expected
    for name in entropy_all:
        assert callable(getattr(__import__("qutip.entropy", fromlist=[name]), name))


# ---------------------------------------------------------------------------
# entropy_vn
# ---------------------------------------------------------------------------
def test_entropy_vn_pure_state_is_zero(product_ket):
    assert entropy_vn(product_ket) == pytest.approx(0.0, abs=TOL)
    assert entropy_vn(ket2dm(product_ket)) == pytest.approx(0.0, abs=TOL)


def test_entropy_vn_bell_ket_is_zero(bell_ket):
    # A global pure state has zero von-Neumann entropy.
    assert entropy_vn(bell_ket, base=2) == pytest.approx(0.0, abs=TOL)


def test_entropy_vn_maximally_mixed_qubit(max_mixed_qubit):
    assert entropy_vn(max_mixed_qubit, base=2) == pytest.approx(1.0, abs=TOL)
    assert entropy_vn(max_mixed_qubit) == pytest.approx(LOG2, abs=TOL)
    # np.e passed explicitly must behave like the default.
    assert entropy_vn(max_mixed_qubit, base=np.e) == pytest.approx(LOG2, abs=TOL)


def test_entropy_vn_analytic_two_level_mixture():
    p = 0.7
    rho = p * ket2dm(basis(2, 0)) + (1 - p) * ket2dm(basis(2, 1))
    expected_e = -(p * math.log(p) + (1 - p) * math.log(1 - p))
    expected_2 = -(p * math.log2(p) + (1 - p) * math.log2(1 - p))
    assert entropy_vn(rho) == pytest.approx(expected_e, abs=TOL)
    assert entropy_vn(rho, base=2) == pytest.approx(expected_2, abs=TOL)


def test_entropy_vn_analytic_three_level_mixture():
    rho = 0.25 * ket2dm(basis(3, 0)) + 0.75 * ket2dm(basis(3, 1))
    expected = -(0.25 * math.log2(0.25) + 0.75 * math.log2(0.75))
    assert entropy_vn(rho, base=2) == pytest.approx(expected, abs=TOL)


def test_entropy_vn_sparse_matches_dense():
    rho = 0.3 * ket2dm(basis(3, 0)) + 0.7 * ket2dm(basis(3, 1))
    assert entropy_vn(rho, base=2, sparse=True) == pytest.approx(
        entropy_vn(rho, base=2), abs=TOL)


def test_entropy_vn_bra_input(bell_ket):
    assert entropy_vn(bell_ket.dag(), base=2) == pytest.approx(0.0, abs=TOL)


def test_entropy_vn_invalid_base(max_mixed_qubit):
    with pytest.raises(ValueError, match="Base must be 2 or e."):
        entropy_vn(max_mixed_qubit, base=10)


def test_entropy_vn_returns_real_nonnegative(max_mixed_qubit):
    val = entropy_vn(max_mixed_qubit)
    assert isinstance(val, float)
    assert np.isreal(val)
    assert val >= 0.0


def test_entropy_vn_zero_eigenvalue_is_clamped():
    # Rank-deficient states have zero eigenvalues; the thresholding branch
    # must keep the result finite and non-negative.
    rho = 0.5 * ket2dm(basis(3, 0)) + 0.5 * ket2dm(basis(3, 1))
    val = entropy_vn(rho, base=2)
    assert np.isfinite(val)
    assert val == pytest.approx(1.0, abs=TOL)


# ---------------------------------------------------------------------------
# entropy_linear
# ---------------------------------------------------------------------------
def test_entropy_linear_pure_is_zero(product_ket):
    assert entropy_linear(product_ket) == pytest.approx(0.0, abs=TOL)
    assert entropy_linear(ket2dm(product_ket)) == pytest.approx(0.0, abs=TOL)


def test_entropy_linear_maximally_mixed_qubit(max_mixed_qubit):
    assert entropy_linear(max_mixed_qubit) == pytest.approx(0.5, abs=TOL)


@pytest.mark.parametrize("dim", [2, 3, 4, 5])
def test_entropy_linear_maximally_mixed_dim(dim):
    rho = qeye(dim) / dim
    assert entropy_linear(rho) == pytest.approx(1.0 - 1.0 / dim, abs=TOL)


def test_entropy_linear_analytic_mixture():
    p = 0.25
    rho = p * ket2dm(basis(3, 0)) + (1 - p) * ket2dm(basis(3, 1))
    # rho^2 trace along the mixture = p^2 + (1-p)^2
    assert entropy_linear(rho) == pytest.approx(1 - (p ** 2 + (1 - p) ** 2), abs=TOL)


def test_entropy_linear_bra_input(product_ket):
    assert entropy_linear(product_ket.dag()) == pytest.approx(0.0, abs=TOL)


def test_entropy_linear_is_nonnegative_and_pure_lower_bound(max_mixed_qubit):
    val = entropy_linear(max_mixed_qubit)
    assert 0.0 <= val <= 1.0


# ---------------------------------------------------------------------------
# concurrence
# ---------------------------------------------------------------------------
def test_concurrence_bell(bell_ket, bell_dm):
    assert concurrence(bell_ket) == pytest.approx(1.0, abs=TOL)
    assert concurrence(bell_dm) == pytest.approx(1.0, abs=TOL)


def test_concurrence_product_zero(product_ket, product_dm):
    assert concurrence(product_ket) == pytest.approx(0.0, abs=TOL)
    assert concurrence(product_dm) == pytest.approx(0.0, abs=TOL)


def test_concurrence_singlet():
    ket = (tensor(basis(2, 0), basis(2, 1))
           - tensor(basis(2, 1), basis(2, 0))).unit()
    assert concurrence(ket) == pytest.approx(1.0, abs=TOL)


def test_concurrence_partially_entangled_formula():
    theta = 0.3
    ket = (math.cos(theta) * tensor(basis(2, 0), basis(2, 0))
           + math.sin(theta) * tensor(basis(2, 1), basis(2, 1))).unit()
    assert concurrence(ket) == pytest.approx(math.sin(2 * theta), abs=1e-8)


def test_concurrence_werner_state_formula(bell_dm):
    p = 0.8
    rho = p * bell_dm + (1 - p) * tensor(qeye(2), qeye(2)) / 4
    assert concurrence(rho) == pytest.approx((3 * p - 1) / 2, abs=TOL)


def test_concurrence_classical_mixture_zero(classical_mixture):
    assert concurrence(classical_mixture) == pytest.approx(0.0, abs=TOL)


def test_concurrence_is_clamped_nonnegative(bell_dm):
    # A highly mixed state yields a negative raw sum; result must clamp to 0.
    rho = 0.05 * bell_dm + 0.95 * tensor(qeye(2), qeye(2)) / 4
    assert concurrence(rho) == pytest.approx(0.0, abs=TOL)


def test_concurrence_bra_input(bell_ket):
    assert concurrence(bell_ket.dag()) == pytest.approx(1.0, abs=TOL)


def test_concurrence_scalar_real_in_unit_range(bell_dm):
    val = concurrence(bell_dm)
    assert np.isreal(val)
    assert 0.0 <= float(val) <= 1.0 + TOL


def test_concurrence_wrong_ket_dims():
    ket = tensor(basis(2, 0), basis(2, 1), basis(2, 0))
    with pytest.raises(Exception, match="tensor product of two qubits"):
        concurrence(ket)


def test_concurrence_wrong_bra_dims():
    bra = tensor(basis(2, 0), basis(2, 1), basis(2, 0)).dag()
    with pytest.raises(Exception, match="tensor product of two qubits"):
        concurrence(bra)


def test_concurrence_wrong_operator_dims():
    op = tensor(qeye(2), qeye(3))
    with pytest.raises(Exception, match="tensor product of two qubits"):
        concurrence(op)


# ---------------------------------------------------------------------------
# negativity
# ---------------------------------------------------------------------------
def test_negativity_bell(bell_ket, bell_dm):
    assert negativity(bell_ket, 0) == pytest.approx(0.5, abs=TOL)
    assert negativity(bell_dm, 0) == pytest.approx(0.5, abs=TOL)
    assert negativity(bell_dm, 1) == pytest.approx(0.5, abs=TOL)


def test_negativity_logarithmic(bell_dm):
    # log2(2*N + 1) with N = 1/2 -> 1.
    assert negativity(bell_dm, 0, logarithmic=True) == pytest.approx(1.0, abs=TOL)


def test_negativity_eigenvalue_method_matches_tracenorm(bell_dm, ghz_ket):
    assert negativity(bell_dm, 0, method="eigenvalues") == pytest.approx(0.5, abs=TOL)
    assert negativity(ghz_ket, 0, method="eigenvalues") == pytest.approx(
        negativity(ghz_ket, 0, method="tracenorm"), abs=1e-8)


def test_negativity_separable_zero(classical_mixture, product_dm):
    assert negativity(classical_mixture, 0) == pytest.approx(0.0, abs=TOL)
    assert negativity(product_dm, 0) == pytest.approx(0.0, abs=TOL)


def test_negativity_three_qubit_ghz(ghz_ket):
    assert negativity(ghz_ket, 0) == pytest.approx(0.5, abs=TOL)
    assert negativity(ghz_ket, 1) == pytest.approx(0.5, abs=TOL)
    assert negativity(ghz_ket, 2) == pytest.approx(0.5, abs=TOL)
    assert negativity(ghz_ket, 0, logarithmic=True) == pytest.approx(1.0, abs=TOL)


def test_negativity_bra_input(bell_ket):
    assert negativity(bell_ket.dag(), 0) == pytest.approx(0.5, abs=TOL)


def test_negativity_logarithmic_separable(product_dm):
    assert negativity(product_dm, 0, logarithmic=True) == pytest.approx(0.0, abs=TOL)


def test_negativity_unknown_method(bell_dm):
    with pytest.raises(ValueError, match="Unknown method"):
        negativity(bell_dm, 0, method="bogus")


def test_negativity_subsys_selects_correct_partition(ghz_ket):
    # Every single-qubit reduction of the GHZ state is maximally mixed,
    # so all three choices of subsystem give the same negativity.
    values = [float(negativity(ghz_ket, i)) for i in range(3)]
    assert values == pytest.approx([0.5, 0.5, 0.5], abs=TOL)


def test_negativity_is_nonnegative(bell_dm):
    assert negativity(bell_dm, 0) >= 0.0
    assert negativity(bell_dm, 0, logarithmic=True) >= 0.0


# ---------------------------------------------------------------------------
# entropy_mutual
# ---------------------------------------------------------------------------
def test_entropy_mutual_bell(bell_dm):
    assert entropy_mutual(bell_dm, 0, 1, base=2) == pytest.approx(2.0, abs=TOL)
    assert entropy_mutual(bell_dm, [0], [1]) == pytest.approx(2 * LOG2, abs=TOL)


def test_entropy_mutual_product_zero(product_dm):
    assert entropy_mutual(product_dm, 0, 1, base=2) == pytest.approx(0.0, abs=TOL)


def test_entropy_mutual_classical_correlations(classical_mixture):
    # Perfectly correlated classical mixture: 1 bit of mutual information.
    assert entropy_mutual(classical_mixture, 0, 1, base=2) == pytest.approx(1.0, abs=TOL)


def test_entropy_mutual_three_partite(ghz_ket):
    rho = ket2dm(ghz_ket)
    assert entropy_mutual(rho, [0], [1, 2], base=2) == pytest.approx(2.0, abs=TOL)
    assert entropy_mutual(rho, 0, [1, 2], base=2) == pytest.approx(2.0, abs=TOL)


def test_entropy_mutual_equals_entropy_minus_conditional(ghz_ket):
    from qutip import ptrace

    rho = ket2dm(ghz_ket)
    selA, selB = [0], [1, 2]
    mutual = entropy_mutual(rho, selA, selB, base=2)
    s_a = entropy_vn(ptrace(rho, selA), base=2)
    s_cond = entropy_conditional(rho, selB, base=2)
    assert mutual == pytest.approx(s_a - s_cond, abs=TOL)


def test_entropy_mutual_symmetric(bell_dm):
    assert entropy_mutual(bell_dm, 0, 1, base=2) == pytest.approx(
        entropy_mutual(bell_dm, 1, 0, base=2), abs=TOL)


def test_entropy_mutual_ket_raises(bell_ket):
    with pytest.raises(TypeError, match="Input must be a density matrix."):
        entropy_mutual(bell_ket, 0, 1)


def test_entropy_mutual_wrong_component_count(bell_dm):
    with pytest.raises(TypeError, match="Number of selected components"):
        entropy_mutual(bell_dm, 0, [])


def test_entropy_mutual_invalid_base(bell_dm):
    with pytest.raises(ValueError, match="Base must be 2 or e."):
        entropy_mutual(bell_dm, 0, 1, base=10)


# ---------------------------------------------------------------------------
# entropy_relative
# ---------------------------------------------------------------------------
def test_entropy_relative_identical_is_zero(max_mixed_qubit, product_dm):
    assert entropy_relative(max_mixed_qubit, max_mixed_qubit) == pytest.approx(0.0, abs=TOL)
    assert entropy_relative(product_dm, product_dm) == pytest.approx(0.0, abs=TOL)


def test_entropy_relative_documented_example():
    rho = ket2dm(basis(2, 0))
    sigma = (rho + ket2dm(basis(2, 1))).unit()
    assert entropy_relative(rho, sigma, base=2) == pytest.approx(1.0, abs=TOL)
    assert entropy_relative(rho, sigma) == pytest.approx(LOG2, abs=TOL)


def test_entropy_relative_infinite_when_supports_disjoint():
    rho = ket2dm(basis(2, 1))
    sigma = ket2dm(basis(2, 0))
    assert np.isinf(entropy_relative(rho, sigma))


def test_entropy_relative_infinite_qubit_case():
    # rho lives in the |1> subspace while sigma is |0><0|.
    rho = ket2dm(tensor(basis(2, 0), basis(2, 1)))
    sigma = ket2dm(tensor(basis(2, 0), basis(2, 0)))
    assert np.isinf(entropy_relative(rho, sigma))


def test_entropy_relative_ket_inputs(bell_ket):
    assert entropy_relative(bell_ket, bell_ket) == pytest.approx(0.0, abs=TOL)


def test_entropy_relative_nonnegative_mixture():
    p = 0.6
    rho = p * ket2dm(basis(2, 0)) + (1 - p) * ket2dm(basis(2, 1))
    sigma = qeye(2) / 2
    val = entropy_relative(rho, sigma)
    assert val >= 0.0
    expected = (p * math.log(2 * p) + (1 - p) * math.log(2 * (1 - p)))
    assert val == pytest.approx(expected)

def test_entropy_relative_asymmetry():
    rho = ket2dm(basis(2, 0))
    sigma = qeye(2) / 2
    assert entropy_relative(rho, sigma) != entropy_relative(sigma, rho)


def test_entropy_relative_type_error_on_bra(bell_ket, bell_dm):
    with pytest.raises(TypeError, match="Inputs must be density matrices."):
        entropy_relative(bell_ket.dag(), bell_dm)


def test_entropy_relative_dims_mismatch():
    with pytest.raises(ValueError, match="same shape and dims"):
        entropy_relative(qeye(2) / 2, qeye(3) / 3)


def test_entropy_relative_invalid_base(max_mixed_qubit):
    with pytest.raises(ValueError, match="Base must be 2 or e."):
        entropy_relative(max_mixed_qubit, max_mixed_qubit, base=10)


def test_entropy_relative_sparse_matches_dense():
    p = 0.6
    rho = p * ket2dm(basis(2, 0)) + (1 - p) * ket2dm(basis(2, 1))
    sigma = qeye(2) / 2
    assert entropy_relative(rho, sigma, sparse=True) == pytest.approx(
        entropy_relative(rho, sigma), abs=TOL)


def test_entropy_relative_nonreal_rho_raises():
    skew = Qobj([[0.0, -1.0], [1.0, 0.0]])  # eigenvalues +/- 1j
    with pytest.raises(ValueError, match="Input rho has non-real eigenvalues."):
        entropy_relative(skew, qeye(2) / 2)


def test_entropy_relative_nonreal_sigma_raises():
    skew = Qobj([[0.0, -1.0], [1.0, 0.0]])
    with pytest.raises(ValueError, match="Input sigma has non-real eigenvalues."):
        entropy_relative(qeye(2) / 2, skew)


def test_entropy_relative_base_two_scales_by_log2():
    rho = ket2dm(basis(2, 0))
    sigma = (rho + ket2dm(basis(2, 1))).unit()
    assert entropy_relative(rho, sigma, base=2) == pytest.approx(
        entropy_relative(rho, sigma) / LOG2, abs=TOL)


# ---------------------------------------------------------------------------
# entropy_conditional
# ---------------------------------------------------------------------------
def test_entropy_conditional_bell(bell_dm):
    # Maximally entangled: S(A|B) = -1 bit (negative conditional entropy).
    assert entropy_conditional(bell_dm, 1, base=2) == pytest.approx(-1.0, abs=TOL)
    assert entropy_conditional(bell_dm, [1], base=2) == pytest.approx(-1.0, abs=TOL)


def test_entropy_conditional_product_zero(product_dm):
    assert entropy_conditional(product_dm, 1, base=2) == pytest.approx(0.0, abs=TOL)


def test_entropy_conditional_ghz(ghz_ket):
    rho = ket2dm(ghz_ket)
    assert entropy_conditional(rho, [1, 2], base=2) == pytest.approx(-1.0, abs=TOL)


def test_entropy_conditional_base_e(bell_dm):
    assert entropy_conditional(bell_dm, 1) == pytest.approx(-LOG2, abs=TOL)


def test_entropy_conditional_type_error(bell_ket):
    with pytest.raises(TypeError, match="Input must be density matrix."):
        entropy_conditional(bell_ket, 1)


# ---------------------------------------------------------------------------
# participation_ratio
# ---------------------------------------------------------------------------
def test_participation_ratio_pure_is_one(product_ket):
    assert participation_ratio(product_ket) == pytest.approx(1.0, abs=TOL)
    assert participation_ratio(ket2dm(product_ket)) == pytest.approx(1.0, abs=TOL)


def test_participation_ratio_maximally_mixed(max_mixed_qubit):
    assert participation_ratio(max_mixed_qubit) == pytest.approx(2.0, abs=TOL)


@pytest.mark.parametrize("dim", [2, 3, 4])
def test_participation_ratio_mixed_dim(dim):
    assert participation_ratio(qeye(dim) / dim) == pytest.approx(float(dim), abs=TOL)


def test_participation_ratio_mixture_formula():
    p = 0.3
    rho = p * ket2dm(basis(2, 0)) + (1 - p) * ket2dm(basis(2, 1))
    assert participation_ratio(rho) == pytest.approx(
        1.0 / (p ** 2 + (1 - p) ** 2), abs=TOL)


def test_participation_ratio_bra_input(product_ket):
    assert participation_ratio(product_ket.dag()) == pytest.approx(1.0, abs=TOL)


# ---------------------------------------------------------------------------
# entangling_power
# ---------------------------------------------------------------------------
def test_entangling_power_cnot_maximal():
    from qutip.core.gates import cnot

    assert entangling_power(cnot()) == pytest.approx(2.0 / 9.0, abs=TOL)


def test_entangling_power_iswap_maximal():
    from qutip.core.gates import iswap

    assert entangling_power(iswap()) == pytest.approx(2.0 / 9.0, abs=TOL)


def test_entangling_power_csign_maximal():
    from qutip.core.gates import csign

    assert entangling_power(csign()) == pytest.approx(2.0 / 9.0, abs=TOL)


def test_entangling_power_sqrtiswap():
    from qutip.core.gates import sqrtiswap

    assert entangling_power(sqrtiswap()) == pytest.approx(1.0 / 6.0, abs=TOL)


def test_entangling_power_local_unitary_zero():
    assert entangling_power(tensor(qeye(2), sigmay())) == pytest.approx(0.0, abs=TOL)
    assert entangling_power(tensor(sigmay(), qeye(2))) == pytest.approx(0.0, abs=TOL)


def test_entangling_power_in_valid_range():
    from qutip.core.gates import cnot, iswap

    for gate in (cnot(), iswap()):
        val = float(entangling_power(gate))
        assert 0.0 - TOL <= val <= 2.0 / 9.0 + TOL


def test_entangling_power_non_operator_raises(bell_ket):
    with pytest.raises(Exception, match="U must be an operator."):
        entangling_power(bell_ket)


def test_entangling_power_wrong_dims_raises():
    with pytest.raises(Exception, match="two-qubit gate"):
        entangling_power(tensor(qeye(2), qeye(3)))


def test_entangling_power_identity_qubit_gate_zero():
    assert entangling_power(tensor(qeye(2), qeye(2))) == pytest.approx(0.0, abs=TOL)


# ---------------------------------------------------------------------------
# Additional invariants and edge cases (refinement pass)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("dim", [2, 3, 4, 5])
def test_entropy_vn_maximally_mixed_dim(dim):
    # S(I/d) = log2(d) for a d-level maximally mixed state.
    assert entropy_vn(qeye(dim) / dim, base=2) == pytest.approx(
        math.log2(dim), abs=TOL)


def test_entropy_mutual_multi_component_selection(ghz_ket):
    rho = ket2dm(ghz_ket)
    # S(AB:C) for GHZ = S(AB) + S(C) - S(ABC) = 1 + 1 - 0 = 2 bits.
    assert entropy_mutual(rho, [0, 1], [2], base=2) == pytest.approx(2.0, abs=TOL)


def test_entropy_relative_tol_controls_kernel_detection():
    # sigma has a 1e-9 eigenvalue; rho lives on that eigenvector.
    rho = ket2dm(basis(2, 1))
    sigma = (1 - 1e-9) * ket2dm(basis(2, 0)) + 1e-9 * ket2dm(basis(2, 1))
    # Default tol treats the tiny eigenvalue as support -> finite.
    finite = entropy_relative(rho, sigma)
    assert np.isfinite(finite)
    # A coarse tol treats it as a zero eigenvalue -> kernel overlap -> +inf.
    assert np.isinf(entropy_relative(rho, sigma, tol=1e-6))
    # A very fine tol still sees support -> same finite value.
    assert entropy_relative(rho, sigma, tol=1e-14) == pytest.approx(finite, abs=TOL)


def test_entropy_conditional_additive_for_product():
    # S(A|B) = S(A) when A and B are uncorrelated.
    rho = tensor(qeye(2) / 2, ket2dm(basis(2, 0)))
    assert entropy_conditional(rho, 1, base=2) == pytest.approx(1.0, abs=TOL)


def test_negativity_returns_real_scalar(bell_dm):
    val = negativity(bell_dm, 0)
    assert np.isreal(val)
    assert isinstance(float(val), float)


def test_entangling_power_non_qobj_raises():
    with pytest.raises(AttributeError):
        entangling_power(np.eye(4))


def test_concurrence_matches_eof_monotone_bound(bell_dm):
    # For a two-qubit state the concurrence lies in [0, 1].
    rho = 0.7 * bell_dm + 0.3 * tensor(qeye(2), qeye(2)) / 4
    val = float(concurrence(rho))
    assert 0.0 <= val <= 1.0 + TOL


def test_entropy_vn_increases_with_mixing():
    # Mixing a pure state with the maximally mixed state increases entropy.
    pure = ket2dm(basis(2, 0))
    s_pure = entropy_vn(pure, base=2)
    s_mixed = entropy_vn(0.5 * pure + 0.5 * qeye(2) / 2, base=2)
    assert s_pure < s_mixed <= 1.0 + TOL
