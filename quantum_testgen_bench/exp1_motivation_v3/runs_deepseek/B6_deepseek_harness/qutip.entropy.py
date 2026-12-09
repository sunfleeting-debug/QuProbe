"""Deterministic pytest unit tests for the installed ``qutip.entropy`` module.

The tests import from the real installed package (never from
``target_source_readonly``) and cover the public functions, their branches,
error conditions and behavioural invariants.
"""

import numpy as np
import pytest

import qutip
from qutip import Qobj, basis, bell_state, ket2dm, qeye, sigmay, tensor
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
# Helpers / deterministic states
# ---------------------------------------------------------------------------

TOL = 1e-9
I2 = qeye(2)
I4 = qeye([2, 2])            # identity on a 2x2 qubit register
BELL = bell_state("00")      # (|00> + |11>)/sqrt(2)
BELL_DM = ket2dm(BELL)
PRODUCT = tensor(basis(2, 0), basis(2, 0))
PRODUCT_DM = ket2dm(PRODUCT)
MAX_MIX = I2 / 2


def local_unitary(theta, phi):
    """A deterministic SU(2) element."""
    return Qobj(
        [
            [np.cos(theta), -np.exp(-1j * phi) * np.sin(theta)],
            [np.exp(1j * phi) * np.sin(theta), np.cos(theta)],
        ]
    )


def werner(p):
    """Werner state p|Phi+><Phi+| + (1-p) I/4 (two qubits)."""
    return p * BELL_DM + (1 - p) * I4 / 4


def classically_correlated():
    return 0.5 * ket2dm(tensor(basis(2, 0), basis(2, 0))) + 0.5 * ket2dm(
        tensor(basis(2, 1), basis(2, 1))
    )


def ghz3():
    return (
        tensor(basis(2, 0), basis(2, 0), basis(2, 0))
        + tensor(basis(2, 1), basis(2, 1), basis(2, 1))
    ).unit()


def diagonal_state(probs):
    """Density matrix diag(probs) with matching dims."""
    probs = np.asarray(probs, dtype=float)
    return Qobj(np.diag(probs), dims=[[len(probs)], [len(probs)]])


# ---------------------------------------------------------------------------
# Module surface
# ---------------------------------------------------------------------------


def test_public_all_exports():
    assert qutip.entropy.__all__ == [
        "entropy_vn",
        "entropy_linear",
        "entropy_mutual",
        "negativity",
        "concurrence",
        "entropy_conditional",
        "entangling_power",
        "entropy_relative",
    ]


@pytest.mark.parametrize(
    "name",
    [
        "entropy_vn",
        "entropy_linear",
        "entropy_mutual",
        "negativity",
        "concurrence",
        "entropy_conditional",
        "entangling_power",
        "entropy_relative",
        "participation_ratio",
    ],
)
def test_functions_are_callable(name):
    assert callable(getattr(qutip.entropy, name))


# ---------------------------------------------------------------------------
# entropy_vn
# ---------------------------------------------------------------------------


def test_entropy_vn_pure_state_is_zero():
    assert entropy_vn(PRODUCT) == pytest.approx(0.0, abs=TOL)
    assert entropy_vn(BELL_DM) == pytest.approx(0.0, abs=TOL)


def test_entropy_vn_maximally_mixed_qubit():
    assert entropy_vn(MAX_MIX) == pytest.approx(np.log(2), abs=TOL)
    assert entropy_vn(MAX_MIX, base=2) == pytest.approx(1.0, abs=TOL)


def test_entropy_vn_default_base_is_e():
    assert entropy_vn(MAX_MIX) == pytest.approx(entropy_vn(MAX_MIX, base=np.e), abs=TOL)


def test_entropy_vn_maximally_mixed_qutrit():
    assert entropy_vn(qeye(3) / 3) == pytest.approx(np.log(3), abs=TOL)
    assert entropy_vn(qeye(3) / 3, base=2) == pytest.approx(np.log2(3), abs=TOL)


def test_entropy_vn_ket_and_bra_match_density_matrix():
    assert entropy_vn(BELL, base=2) == pytest.approx(entropy_vn(BELL_DM, base=2), abs=TOL)
    assert entropy_vn(BELL.dag(), base=2) == pytest.approx(
        entropy_vn(BELL_DM, base=2), abs=TOL
    )


def test_entropy_vn_binary_entropy_formula():
    # For a diagonal qubit state the entropy is the classical binary entropy.
    for p in (0.1, 0.25, 0.5, 0.75, 0.9):
        rho = diagonal_state([p, 1 - p])
        expected = -p * np.log2(p) - (1 - p) * np.log2(1 - p)
        assert entropy_vn(rho, base=2) == pytest.approx(expected, abs=TOL)


def test_entropy_vn_sparse_matches_dense():
    rho = 0.3 * ket2dm(tensor(basis(2, 0), basis(2, 0))) + 0.7 * I4 / 4
    assert entropy_vn(rho, base=2, sparse=True) == pytest.approx(
        entropy_vn(rho, base=2, sparse=False), abs=TOL
    )


def test_entropy_vn_base_conversion():
    h_e = entropy_vn(MAX_MIX)
    h_2 = entropy_vn(MAX_MIX, base=2)
    assert h_e == pytest.approx(h_2 * np.log(2), abs=TOL)


def test_entropy_vn_range_and_monotonicity():
    values = [entropy_vn(diagonal_state([p, 1 - p]), base=2) for p in (0.0, 0.2, 0.5)]
    assert values[0] == pytest.approx(0.0, abs=TOL)
    assert values[0] <= values[1] <= values[2]
    # Entropy is bounded above by log(dim).
    for p in (0.0, 0.2, 0.5):
        assert 0.0 - TOL <= entropy_vn(diagonal_state([p, 1 - p])) <= np.log(2) + TOL


def test_entropy_vn_invalid_base_raises():
    with pytest.raises(ValueError, match="Base must be 2 or e"):
        entropy_vn(MAX_MIX, base=10)
    with pytest.raises(ValueError):
        entropy_vn(BELL, base=3)


def test_entropy_vn_unitary_invariance():
    u = tensor(local_unitary(0.3, 0.7), local_unitary(1.1, -0.4))
    rho = werner(0.6)
    assert entropy_vn(u * rho * u.dag()) == pytest.approx(entropy_vn(rho), abs=TOL)


# ---------------------------------------------------------------------------
# entropy_linear
# ---------------------------------------------------------------------------


def test_entropy_linear_pure_state_is_zero():
    assert entropy_linear(PRODUCT) == pytest.approx(0.0, abs=TOL)
    assert entropy_linear(BELL_DM) == pytest.approx(0.0, abs=TOL)
    assert entropy_linear(BELL) == pytest.approx(0.0, abs=TOL)


def test_entropy_linear_maximally_mixed_qubit():
    assert entropy_linear(MAX_MIX) == pytest.approx(0.5, abs=TOL)
    assert entropy_linear(qeye(3) / 3) == pytest.approx(2.0 / 3.0, abs=TOL)


def test_entropy_linear_ket_bra_oper_agree():
    expected = entropy_linear(BELL_DM)
    assert entropy_linear(BELL) == pytest.approx(expected, abs=TOL)
    assert entropy_linear(BELL.dag()) == pytest.approx(expected, abs=TOL)


def test_entropy_linear_equals_one_minus_purity():
    for p in (0.0, 0.25, 0.5, 0.75, 1.0):
        rho = werner(p)
        assert entropy_linear(rho) == pytest.approx(1.0 - (rho**2).tr().real, abs=TOL)


def test_entropy_linear_binary_formula():
    for p in (0.1, 0.5, 0.9):
        assert entropy_linear(diagonal_state([p, 1 - p])) == pytest.approx(
            2 * p * (1 - p), abs=TOL
        )


def test_entropy_linear_range():
    for p in (0.0, 0.3, 0.5):
        val = entropy_linear(diagonal_state([p, 1 - p]))
        assert -TOL <= val <= 1.0 + TOL


# ---------------------------------------------------------------------------
# concurrence
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("label", ["00", "01", "10", "11"])
def test_concurrence_bell_states_are_one(label):
    assert concurrence(ket2dm(bell_state(label))) == pytest.approx(1.0, abs=TOL)


@pytest.mark.parametrize(
    "state",
    [
        tensor(basis(2, 0), basis(2, 0)),
        tensor(basis(2, 0), basis(2, 1)),
        tensor(basis(2, 1), basis(2, 0)),
        tensor(basis(2, 1), basis(2, 1)),
        (tensor(basis(2, 0), basis(2, 0)) + tensor(basis(2, 0), basis(2, 1))).unit(),
    ],
)
def test_concurrence_product_states_are_zero(state):
    assert concurrence(state) == pytest.approx(0.0, abs=TOL)


def test_concurrence_accepts_ket_bra_and_density_matrix():
    assert concurrence(BELL) == pytest.approx(1.0, abs=TOL)
    assert concurrence(BELL.dag()) == pytest.approx(1.0, abs=TOL)
    assert concurrence(BELL_DM) == pytest.approx(1.0, abs=TOL)


def test_concurrence_maximally_mixed_is_zero():
    assert concurrence(I4 / 4) == pytest.approx(0.0, abs=TOL)


def test_concurrence_werner_formula():
    # Known result: C(p|Phi+> + (1-p)I/4) = max(0, (3p-1)/2).
    for p in (0.0, 0.25, 1.0 / 3.0, 0.5, 0.75, 1.0):
        assert concurrence(werner(p)) == pytest.approx(max(0.0, (3 * p - 1) / 2), abs=1e-8)


def test_concurrence_monotone_in_p():
    vals = [concurrence(werner(p)) for p in (0.0, 0.25, 0.5, 0.75, 1.0)]
    assert all(a <= b + TOL for a, b in zip(vals, vals[1:]))


def test_concurrence_range():
    for p in (0.0, 0.2, 0.5, 0.8, 1.0):
        val = concurrence(werner(p))
        assert -TOL <= val <= 1.0 + TOL


def test_concurrence_local_unitary_invariance():
    rho = werner(0.7)
    u = tensor(local_unitary(0.4, 0.2), local_unitary(-0.9, 1.3))
    assert concurrence(u * rho * u.dag()) == pytest.approx(concurrence(rho), abs=1e-8)


def test_concurrence_ket_wrong_dims_raises():
    with pytest.raises(Exception, match="Ket must be tensor product of two qubits"):
        concurrence(basis(3, 0))
    with pytest.raises(Exception, match="Ket must be tensor product"):
        concurrence(tensor(basis(2, 0), basis(3, 0)))


def test_concurrence_bra_wrong_dims_raises():
    with pytest.raises(Exception, match="Bra must be tensor product of two qubits"):
        concurrence(basis(3, 0).dag())


def test_concurrence_operator_wrong_dims_raises():
    with pytest.raises(
        Exception, match="Density matrix must be tensor product of two qubits"
    ):
        concurrence(qeye(3))
    with pytest.raises(Exception, match="Density matrix must be tensor product"):
        concurrence(qeye(4))


# ---------------------------------------------------------------------------
# negativity
# ---------------------------------------------------------------------------


def test_negativity_bell_state():
    assert negativity(BELL_DM, 0) == pytest.approx(0.5, abs=TOL)
    assert negativity(BELL_DM, 1) == pytest.approx(0.5, abs=TOL)


def test_negativity_product_state_is_zero():
    assert negativity(PRODUCT_DM, 0) == pytest.approx(0.0, abs=TOL)
    assert negativity(PRODUCT, 0) == pytest.approx(0.0, abs=TOL)


def test_negativity_accepts_ket_and_bra():
    assert negativity(BELL, 0) == pytest.approx(0.5, abs=TOL)
    assert negativity(BELL.dag(), 0) == pytest.approx(0.5, abs=TOL)


def test_negativity_methods_agree():
    for p in (0.0, 0.3, 0.5, 0.8, 1.0):
        rho = werner(p)
        assert negativity(rho, 0, method="tracenorm") == pytest.approx(
            negativity(rho, 0, method="eigenvalues"), abs=1e-8
        )


def test_negativity_logarithmic_relation():
    for p in (0.0, 0.5, 1.0):
        rho = werner(p)
        n = negativity(rho, 0)
        assert negativity(rho, 0, logarithmic=True) == pytest.approx(
            np.log2(2 * n + 1), abs=TOL
        )
    # Bell state: log2(2 * 0.5 + 1) = log2(2) = 1
    assert negativity(BELL_DM, 0, logarithmic=True) == pytest.approx(1.0, abs=TOL)


def test_negativity_werner_formula():
    # N(p|Phi+> + (1-p)I/4) = max(0, (3p-1)/4)
    for p in (0.0, 0.25, 0.5, 0.75, 1.0):
        assert negativity(werner(p), 0) == pytest.approx(max(0.0, (3 * p - 1) / 4), abs=1e-8)


def test_negativity_local_unitary_invariance():
    rho = werner(0.6)
    u = tensor(local_unitary(0.2, 1.0), local_unitary(0.8, -0.5))
    assert negativity(u * rho * u.dag(), 0) == pytest.approx(negativity(rho, 0), abs=1e-8)


def test_negativity_invalid_method_raises():
    with pytest.raises(ValueError, match="Unknown method"):
        negativity(BELL_DM, 0, method="nope")
    with pytest.raises(ValueError):
        negativity(PRODUCT_DM, 0, method=None)


def test_negativity_three_qubit_ghz():
    rho = ket2dm(ghz3())
    assert negativity(rho, 0) == pytest.approx(0.5, abs=1e-8)
    assert negativity(rho, 1) == pytest.approx(0.5, abs=1e-8)


# ---------------------------------------------------------------------------
# entropy_mutual
# ---------------------------------------------------------------------------


def test_entropy_mutual_bell_state():
    assert entropy_mutual(BELL_DM, 0, 1) == pytest.approx(2 * np.log(2), abs=TOL)
    assert entropy_mutual(BELL_DM, 0, 1, base=2) == pytest.approx(2.0, abs=TOL)


def test_entropy_mutual_product_state_is_zero():
    assert entropy_mutual(PRODUCT_DM, 0, 1) == pytest.approx(0.0, abs=TOL)
    assert entropy_mutual(ket2dm(PRODUCT), 0, 1, base=2) == pytest.approx(0.0, abs=TOL)


def test_entropy_mutual_classically_correlated():
    rho = classically_correlated()
    assert entropy_mutual(rho, 0, 1, base=2) == pytest.approx(1.0, abs=TOL)


def test_entropy_mutual_int_and_list_selection_agree():
    rho = werner(0.8)
    assert entropy_mutual(rho, 0, 1) == pytest.approx(entropy_mutual(rho, [0], [1]), abs=TOL)


def test_entropy_mutual_symmetric():
    rho = werner(0.7)
    assert entropy_mutual(rho, 0, 1, base=2) == pytest.approx(
        entropy_mutual(rho, 1, 0, base=2), abs=TOL
    )


def test_entropy_mutual_definition():
    rho = werner(0.6)
    rhoA = qutip.ptrace(rho, [0])
    rhoB = qutip.ptrace(rho, [1])
    expected = (
        entropy_vn(rhoA, base=2)
        + entropy_vn(rhoB, base=2)
        - entropy_vn(rho, base=2)
    )
    assert entropy_mutual(rho, 0, 1, base=2) == pytest.approx(expected, abs=TOL)


def test_entropy_mutual_non_negative():
    for p in (0.0, 0.25, 0.5, 0.75, 1.0):
        assert entropy_mutual(werner(p), 0, 1) >= -TOL


def test_entropy_mutual_sparse_matches_dense():
    rho = werner(0.4)
    assert entropy_mutual(rho, 0, 1, sparse=True) == pytest.approx(
        entropy_mutual(rho, 0, 1, sparse=False), abs=TOL
    )


def test_entropy_mutual_three_qubit_ghz():
    rho = ket2dm(ghz3())
    # S(A) = S(B) = 1 bit, S(AB) = 0 for GHZ, hence S(A:B) = 2 bits.
    assert entropy_mutual(rho, [0], [1, 2], base=2) == pytest.approx(2.0, abs=1e-8)
    # Symmetric in the partition.
    assert entropy_mutual(rho, [1, 2], [0], base=2) == pytest.approx(2.0, abs=1e-8)


def test_entropy_mutual_requires_operator():
    with pytest.raises(TypeError, match="Input must be a density matrix"):
        entropy_mutual(BELL, 0, 1)


def test_entropy_mutual_selection_length_mismatch_raises():
    with pytest.raises(TypeError, match="Number of selected components must match"):
        entropy_mutual(BELL_DM, [0], [])
    with pytest.raises(TypeError, match="Number of selected components must match"):
        entropy_mutual(BELL_DM, [0, 1], [1])
    with pytest.raises(TypeError):
        entropy_mutual(BELL_DM, [0], [1, 2])


# ---------------------------------------------------------------------------
# entropy_conditional
# ---------------------------------------------------------------------------


def test_entropy_conditional_bell_state_is_minus_log2():
    assert entropy_conditional(BELL_DM, 1, base=2) == pytest.approx(-1.0, abs=TOL)
    assert entropy_conditional(BELL_DM, 1) == pytest.approx(-np.log(2), abs=TOL)


def test_entropy_conditional_product_state_is_zero():
    assert entropy_conditional(PRODUCT_DM, 1, base=2) == pytest.approx(0.0, abs=TOL)


def test_entropy_conditional_classically_correlated_is_zero():
    rho = classically_correlated()
    assert entropy_conditional(rho, 1, base=2) == pytest.approx(0.0, abs=TOL)


def test_entropy_conditional_definition():
    rho = werner(0.6)
    b = qutip.ptrace(rho, [1])
    expected = entropy_vn(rho, base=2) - entropy_vn(b, base=2)
    assert entropy_conditional(rho, 1, base=2) == pytest.approx(expected, abs=TOL)
    assert entropy_conditional(rho, [1], base=2) == pytest.approx(expected, abs=TOL)


def test_entropy_conditional_can_be_negative_for_entangled():
    assert entropy_conditional(BELL_DM, 1) < 0
    assert entropy_conditional(classically_correlated(), 1) >= -TOL


def test_entropy_conditional_requires_operator():
    with pytest.raises(TypeError, match="Input must be density matrix"):
        entropy_conditional(BELL, 0)


def test_entropy_conditional_sparse_matches_dense():
    rho = werner(0.3)
    assert entropy_conditional(rho, 1, sparse=True) == pytest.approx(
        entropy_conditional(rho, 1, sparse=False), abs=TOL
    )


# ---------------------------------------------------------------------------
# entropy_relative
# ---------------------------------------------------------------------------


def test_entropy_relative_identical_is_zero():
    rho = werner(0.6)
    assert entropy_relative(rho, rho) == pytest.approx(0.0, abs=TOL)
    assert entropy_relative(rho, rho, base=2) == pytest.approx(0.0, abs=TOL)


def test_entropy_relative_documented_example():
    rho = ket2dm(basis(2, 0))
    sigma = (rho + ket2dm(basis(2, 1))).unit()
    assert entropy_relative(rho, sigma, base=2) == pytest.approx(1.0, abs=TOL)
    assert entropy_relative(rho, sigma) == pytest.approx(np.log(2), abs=TOL)


def test_entropy_relative_base_conversion():
    rho = ket2dm(basis(2, 0))
    sigma = I2 / 2
    s_e = entropy_relative(rho, sigma)
    s_2 = entropy_relative(rho, sigma, base=2)
    assert s_e == pytest.approx(s_2 * np.log(2), abs=TOL)


def test_entropy_relative_accepts_kets():
    rho = basis(2, 0)
    # ket inputs are converted to density matrices: S(|0> || I/2) = 1 bit.
    assert entropy_relative(rho, I2 / 2, base=2) == pytest.approx(1.0, abs=TOL)
    assert entropy_relative(ket2dm(rho), I2 / 2, base=2) == pytest.approx(1.0, abs=TOL)    # Kernel of sigma overlapping the support of rho still gives +inf.
    sigma = (basis(2, 0) + basis(2, 1)).unit()
    assert np.isinf(entropy_relative(rho, sigma, base=2))


def test_entropy_relative_non_negative():
    pairs = [
        (werner(0.8), werner(0.2)),
        (MAX_MIX, ket2dm(basis(2, 0))),
        (ket2dm(basis(2, 0)), MAX_MIX),
        (werner(0.0), werner(1.0)),
    ]
    for rho, sigma in pairs:
        assert entropy_relative(rho, sigma) >= -TOL


def test_entropy_relative_asymmetric():
    rho = ket2dm(basis(2, 0))
    sigma = MAX_MIX
    assert entropy_relative(rho, sigma) == pytest.approx(np.log(2), abs=TOL)
    assert entropy_relative(sigma, rho) == np.inf


def test_entropy_relative_infinite_on_disjoint_support():
    rho = ket2dm(basis(2, 0))
    sigma = ket2dm(basis(2, 1))
    assert np.isinf(entropy_relative(rho, sigma))
    assert np.isinf(entropy_relative(rho, sigma, base=2))


def test_entropy_relative_sparse_matches_dense():
    rho = werner(0.7)
    sigma = werner(0.3)
    assert entropy_relative(rho, sigma, sparse=True) == pytest.approx(
        entropy_relative(rho, sigma, sparse=False), abs=TOL
    )


def test_entropy_relative_with_bra_raises_type_error():
    with pytest.raises(TypeError, match="Inputs must be density matrices"):
        entropy_relative(basis(2, 0).dag(), MAX_MIX)


def test_entropy_relative_dims_mismatch_raises():
    with pytest.raises(ValueError, match="Inputs must have the same shape and dims"):
        entropy_relative(ket2dm(basis(2, 0)), qeye(3) / 3)


def test_entropy_relative_invalid_base_raises():
    with pytest.raises(ValueError, match="Base must be 2 or e"):
        entropy_relative(ket2dm(basis(2, 0)), MAX_MIX, base=5)


def test_entropy_relative_non_real_rho_eigenvalues_raises():
    bad = Qobj([[0, 1], [-1, 0]])
    with pytest.raises(ValueError, match="Input rho has non-real eigenvalues"):
        entropy_relative(bad, MAX_MIX)


def test_entropy_relative_non_real_sigma_eigenvalues_raises():
    bad = Qobj([[0, 1], [-1, 0]])
    with pytest.raises(ValueError, match="Input sigma has non-real eigenvalues"):
        entropy_relative(MAX_MIX, bad)


def test_entropy_relative_commuting_classical_value():
    rho = diagonal_state([0.5, 0.5])
    sigma = diagonal_state([0.25, 0.75])
    expected = 0.5 * np.log2(0.5 / 0.25) + 0.5 * np.log2(0.5 / 0.75)
    assert entropy_relative(rho, sigma, base=2) == pytest.approx(expected, abs=TOL)


# ---------------------------------------------------------------------------
# participation_ratio
# ---------------------------------------------------------------------------


def test_participation_ratio_pure_ket_and_dm():
    assert participation_ratio(basis(2, 0)) == pytest.approx(1.0, abs=TOL)
    assert participation_ratio(basis(2, 0).dag()) == pytest.approx(1.0, abs=TOL)
    assert participation_ratio(ket2dm(basis(2, 0))) == pytest.approx(1.0, abs=TOL)


def test_participation_ratio_maximally_mixed():
    assert participation_ratio(I2 / 2) == pytest.approx(2.0, abs=TOL)
    assert participation_ratio(qeye(4) / 4) == pytest.approx(4.0, abs=TOL)


def test_participation_ratio_definition():
    rho = werner(0.6)
    assert participation_ratio(rho) == pytest.approx(1.0 / (rho**2).tr().real, abs=TOL)


def test_participation_ratio_bounds():
    for p in (0.0, 0.25, 0.5, 0.75, 1.0):
        val = participation_ratio(werner(p))
        assert 1.0 - TOL <= val <= 4.0 + TOL


# ---------------------------------------------------------------------------
# entangling_power
# ---------------------------------------------------------------------------


def test_entangling_power_identity_and_swap_are_zero():
    assert entangling_power(tensor(I2, I2)) == pytest.approx(0.0, abs=1e-8)
    assert entangling_power(swap()) == pytest.approx(0.0, abs=1e-8)


def test_entangling_power_cnot_is_maximal():
    assert entangling_power(cnot()) == pytest.approx(2.0 / 9.0, abs=1e-8)


def test_entangling_power_local_invariance():
    u = tensor(local_unitary(0.3, 0.9), local_unitary(0.7, -0.2))
    v = tensor(local_unitary(-0.5, 0.1), local_unitary(1.2, 0.6))
    base = entangling_power(cnot())
    assert entangling_power(u * cnot() * v) == pytest.approx(base, abs=1e-8)


def test_entangling_power_swap_times_cnot():
    # SWAP is a local (non-entangling) operation, so the power is unchanged.
    assert entangling_power(swap() * cnot()) == pytest.approx(2.0 / 9.0, abs=1e-8)


def test_entangling_power_range():
    gates = [
        tensor(I2, I2),
        swap(),
        cnot(),
        cnot() * cnot(),
        tensor(local_unitary(0.4, 0.5), local_unitary(0.9, 1.0)),
    ]
    for gate in gates:
        assert -1e-8 <= entangling_power(gate) <= 2.0 / 9.0 + 1e-8


def test_entangling_power_requires_operator():
    with pytest.raises(Exception, match="U must be an operator"):
        entangling_power(tensor(basis(2, 0), basis(2, 0)))


def test_entangling_power_requires_two_qubit_gate():
    with pytest.raises(Exception, match="U must be a two-qubit gate"):
        entangling_power(qeye(4))
    with pytest.raises(Exception, match="U must be a two-qubit gate"):
        entangling_power(tensor(I2, I2, I2))


# ---------------------------------------------------------------------------
# Extra edge cases and invariants
# ---------------------------------------------------------------------------


def test_entropy_vn_docstring_example():
    from qutip import fock_dm

    rho = 0.5 * fock_dm(2, 0) + 0.5 * fock_dm(2, 1)
    assert entropy_vn(rho, 2) == pytest.approx(1.0, abs=TOL)


def test_entropy_linear_docstring_example():
    from qutip import fock_dm

    rho = 0.5 * fock_dm(2, 0) + 0.5 * fock_dm(2, 1)
    assert entropy_linear(rho) == pytest.approx(0.5, abs=TOL)


@pytest.mark.parametrize("dim", [2, 3, 4, 8])
def test_entropy_vn_maximally_mixed_dim(dim):
    assert entropy_vn(qeye(dim) / dim) == pytest.approx(np.log(dim), abs=TOL)
    assert entropy_vn(qeye(dim) / dim, base=2) == pytest.approx(
        np.log2(dim), abs=TOL
    )


def test_entropy_vn_accepts_float_base_2():
    assert entropy_vn(MAX_MIX, base=2.0) == pytest.approx(1.0, abs=TOL)


def test_entropy_vn_sparse_larger_system():
    rho = 0.5 * ket2dm(basis(8, 0)) + 0.5 * qeye(8) / 8
    assert entropy_vn(rho, base=2, sparse=True) == pytest.approx(
        entropy_vn(rho, base=2, sparse=False), abs=TOL
    )


def test_entropy_vn_werner_limits():
    assert entropy_vn(werner(1.0)) == pytest.approx(0.0, abs=TOL)
    assert entropy_vn(werner(0.0), base=2) == pytest.approx(2.0, abs=TOL)


def test_entropy_vn_returns_real_non_nan():
    for rho in (PRODUCT_DM, MAX_MIX, werner(0.37)):
        val = entropy_vn(rho, base=2)
        assert np.isreal(val)
        assert not np.isnan(val)


def test_entropy_linear_returns_real_non_nan():
    for rho in (PRODUCT_DM, MAX_MIX, werner(0.37)):
        val = entropy_linear(rho)
        assert np.isreal(val)
        assert not np.isnan(val)


def test_concurrence_global_phase_invariance():
    phase = np.exp(1j * 0.7)
    assert concurrence(phase * BELL) == pytest.approx(concurrence(BELL), abs=TOL)


def test_concurrence_returns_real_non_nan():
    for rho in (BELL_DM, PRODUCT_DM, werner(0.4)):
        val = concurrence(rho)
        assert np.isreal(val)
        assert not np.isnan(val)


def test_negativity_out_of_range_subsystem_is_zero():
    # A subsys index with no matching component gives an all-False mask.
    assert negativity(BELL_DM, 5) == pytest.approx(0.0, abs=1e-6)


def test_negativity_three_qubit_methods_agree():
    rho = ket2dm(ghz3())
    for sub in (0, 1, 2):
        assert negativity(rho, sub, method="tracenorm") == pytest.approx(
            negativity(rho, sub, method="eigenvalues"), abs=1e-8
        )


def test_negativity_returns_real_non_nan():
    for rho in (BELL_DM, PRODUCT_DM, werner(0.4)):
        val = negativity(rho, 0)
        assert np.isreal(val)
        assert not np.isnan(val)


def test_entropy_mutual_base_conversion():
    rho = werner(0.9)
    m_e = entropy_mutual(rho, 0, 1)
    m_2 = entropy_mutual(rho, 0, 1, base=2)
    assert m_e == pytest.approx(m_2 * np.log(2), abs=TOL)


def test_entropy_mutual_bra_raises_type_error():
    with pytest.raises(TypeError, match="Input must be a density matrix"):
        entropy_mutual(BELL.dag(), 0, 1)


def test_entropy_conditional_bra_raises_type_error():
    with pytest.raises(TypeError, match="Input must be density matrix"):
        entropy_conditional(BELL.dag(), 0)


def test_entropy_conditional_range_entanglement():
    # For pure bipartite states the conditional entropy is neither positive nor
    # negative in general; it saturates at -S(B) for maximally entangled states.
    for p in (0.0, 0.25, 0.5, 0.75, 1.0):
        rho = werner(p)
        val = entropy_conditional(rho, 1, base=2)
        b = qutip.ptrace(rho, [1])
        assert val == pytest.approx(entropy_vn(rho, base=2) - entropy_vn(b, base=2), abs=TOL)


def test_entropy_relative_tol_branch():
    rho = diagonal_state([0.5, 0.5])
    sigma = diagonal_state([1 - 1e-15, 1e-15])
    # The tiny eigenvalue is below the default tolerance, so it counts as a
    # kernel overlap and the result is +inf ...
    assert np.isinf(entropy_relative(rho, sigma))
    # ... but with a smaller tolerance the value is finite.
    val = entropy_relative(rho, sigma, tol=1e-20)
    assert np.isfinite(val)
    assert val >= -TOL


def test_entropy_relative_returns_real_non_nan():
    for rho, sigma in [(werner(0.8), werner(0.2)), (MAX_MIX, MAX_MIX)]:
        val = entropy_relative(rho, sigma)
        assert np.isreal(val)
        assert not np.isnan(val)


def test_participation_ratio_qutrit_mixed():
    assert participation_ratio(qeye(3) / 3) == pytest.approx(3.0, abs=TOL)
    assert participation_ratio(diagonal_state([0.5, 0.25, 0.25])) == pytest.approx(
        1.0 / (0.25 + 0.0625 + 0.0625), abs=TOL
    )


def test_entangling_power_dense_dtype():
    dense_id = Qobj(np.eye(4), dims=[[2, 2], [2, 2]])
    assert entangling_power(dense_id) == pytest.approx(0.0, abs=1e-8)
    cnot_matrix = np.array(
        [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex
    )
    dense_cnot = Qobj(cnot_matrix, dims=[[2, 2], [2, 2]])
    assert entangling_power(dense_cnot) == pytest.approx(2.0 / 9.0, abs=1e-8)


def test_entangling_power_tensor_of_locals_is_zero():
    u = tensor(local_unitary(0.3, 0.4), local_unitary(1.1, -0.8))
    assert entangling_power(u) == pytest.approx(0.0, abs=1e-8)


def test_entangling_power_returns_real():
    for gate in (tensor(I2, I2), swap(), cnot()):
        val = entangling_power(gate)
        assert np.isreal(val)
        assert not np.isnan(val)


# ---------------------------------------------------------------------------
# Known-value checks on partially entangled pure states
# ---------------------------------------------------------------------------


def partially_entangled(a=0.8, b=0.6):
    return (a * tensor(basis(2, 0), basis(2, 0)) + b * tensor(basis(2, 1), basis(2, 1))).unit()


def test_concurrence_partially_entangled_pure_state():
    # For a|00> + b|11> (real, normalised): C = 2|ab|.
    a, b = 0.8, 0.6
    assert concurrence(partially_entangled(a, b)) == pytest.approx(2 * a * b, abs=1e-8)


def test_negativity_is_half_concurrence_for_pure_two_qubit_states():
    state = partially_entangled(0.8, 0.6)
    assert negativity(state, 0) == pytest.approx(concurrence(state) / 2, abs=1e-8)


def test_entropy_vn_partially_entangled_matches_reduced_state():
    state = partially_entangled(0.8, 0.6)
    # The full state is pure, so its entropy is zero; the entanglement entropy
    # lives in the reductions, which must agree with each other.
    assert entropy_vn(state, base=2) == pytest.approx(0.0, abs=TOL)
    s_a = entropy_vn(qutip.ptrace(state, [0]), base=2)
    s_b = entropy_vn(qutip.ptrace(state, [1]), base=2)
    assert s_a == pytest.approx(s_b, abs=TOL)
    # Binary entropy of the Schmidt coefficients squared.
    p = 0.8**2
    assert s_a == pytest.approx(-p * np.log2(p) - (1 - p) * np.log2(1 - p), abs=TOL)


def test_all_entropies_agree_on_basis_conversion():
    rho = werner(0.7)
    ln2 = np.log(2)
    assert entropy_vn(rho) == pytest.approx(entropy_vn(rho, base=2) * ln2, abs=TOL)
    assert entropy_mutual(rho, 0, 1) == pytest.approx(
        entropy_mutual(rho, 0, 1, base=2) * ln2, abs=TOL
    )
    assert entropy_conditional(rho, 1) == pytest.approx(
        entropy_conditional(rho, 1, base=2) * ln2, abs=TOL
    )
    assert entropy_relative(rho, werner(0.3)) == pytest.approx(
        entropy_relative(rho, werner(0.3), base=2) * ln2, abs=TOL
    )


def test_entropy_mutual_mixed_int_list_selection():
    rho = ket2dm(ghz3())
    assert entropy_mutual(rho, 0, [1, 2], base=2) == pytest.approx(2.0, abs=1e-8)
    assert entropy_mutual(rho, [0], [1, 2], base=2) == pytest.approx(2.0, abs=1e-8)
    assert entropy_mutual(BELL_DM, 0, [1], base=2) == pytest.approx(2.0, abs=TOL)


def test_entropy_vn_approaches_zero_as_state_becomes_pure():
    values = [entropy_vn(werner(p), base=2) for p in (0.0, 0.5, 0.9, 1.0)]
    assert all(a >= b - TOL for a, b in zip(values, values[1:]))
    assert values[-1] == pytest.approx(0.0, abs=TOL)
    assert values[0] == pytest.approx(2.0, abs=TOL)


def test_entropy_linear_ket_superposition():
    state = (basis(2, 0) + basis(2, 1)).unit()
    assert entropy_linear(state) == pytest.approx(0.0, abs=TOL)
    assert entropy_linear(ket2dm(state)) == pytest.approx(0.0, abs=TOL)
