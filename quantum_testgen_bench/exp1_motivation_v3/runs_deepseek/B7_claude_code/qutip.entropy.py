"""Comprehensive deterministic pytest suite for the installed qutip.entropy module."""

import numpy as np
import pytest

import qutip
from qutip import basis, ket2dm, tensor, sigmay, qeye
from qutip.core.gates import cnot, swap, hadamard
from qutip.entropy import (
    entropy_vn,
    entropy_linear,
    concurrence,
    negativity,
    entropy_mutual,
    entropy_relative,
    entropy_conditional,
    participation_ratio,
    entangling_power,
)


@pytest.fixture
def bell_state():
    return (tensor(basis(2, 0), basis(2, 0))
            + tensor(basis(2, 1), basis(2, 1))).unit()


@pytest.fixture
def bell_dm(bell_state):
    return ket2dm(bell_state)


@pytest.fixture
def ghz_state():
    return (tensor(basis(2, 0), basis(2, 0), basis(2, 0))
            + tensor(basis(2, 1), basis(2, 1), basis(2, 1))).unit()


@pytest.fixture
def werner_state():
    def _werner(p):
        return (p * ket2dm((tensor(basis(2, 0), basis(2, 1))
                            - tensor(basis(2, 1), basis(2, 0))).unit())
                + (1 - p) * 0.25 * qeye(4))
    return _werner


def test_dunder_all_contents():
    import qutip.entropy as ent
    expected = {'entropy_vn', 'entropy_linear', 'entropy_mutual', 'negativity',
                'concurrence', 'entropy_conditional', 'entangling_power',
                'entropy_relative'}
    assert set(ent.__all__) == expected
    for name in expected:
        assert callable(getattr(ent, name))


def test_public_reexports_are_same_objects():
    assert qutip.entropy_vn is entropy_vn
    assert qutip.entropy_linear is entropy_linear
    assert qutip.concurrence is concurrence
    assert qutip.negativity is negativity


class TestEntropyVn:
    def test_pure_state_zero_entropy(self):
        psi = (basis(2, 0) + basis(2, 1)).unit()
        assert entropy_vn(psi) == pytest.approx(0.0, abs=1e-12)
        assert entropy_vn(ket2dm(psi)) == pytest.approx(0.0, abs=1e-12)

    def test_known_example_base2(self):
        rho = 0.5 * qutip.fock_dm(2, 0) + 0.5 * qutip.fock_dm(2, 1)
        assert entropy_vn(rho, 2) == pytest.approx(1.0, abs=1e-12)

    def test_base_e_matches_natural_log(self):
        rho = 0.5 * qutip.fock_dm(2, 0) + 0.5 * qutip.fock_dm(2, 1)
        assert entropy_vn(rho, np.e) == pytest.approx(np.log(2), abs=1e-12)
        assert entropy_vn(rho) == pytest.approx(np.log(2), abs=1e-12)

    def test_base_relation(self):
        rho = 0.3 * qutip.fock_dm(3, 0) + 0.7 * qutip.fock_dm(3, 2)
        assert (entropy_vn(rho, 2) * np.log(2)
                == pytest.approx(entropy_vn(rho, np.e), abs=1e-12))

    def test_bra_input(self):
        psi = (basis(2, 0) + basis(2, 1)).unit()
        assert entropy_vn(psi.dag(), 2) == pytest.approx(0.0, abs=1e-12)

    def test_ket_equals_dm(self):
        psi = (basis(3, 0) + basis(3, 1) + basis(3, 2)).unit()
        assert entropy_vn(psi) == pytest.approx(entropy_vn(ket2dm(psi)), abs=1e-12)

    def test_maximally_mixed(self):
        assert entropy_vn(0.25 * qeye(4), 2) == pytest.approx(2.0, abs=1e-12)

    def test_sparse_and_dense_agree(self):
        rho = qutip.rand_dm(4, seed=42)
        assert entropy_vn(rho, 2, sparse=False) == pytest.approx(
            entropy_vn(rho, 2, sparse=True), abs=1e-10)

    def test_invalid_base_raises(self):
        rho = 0.5 * qutip.fock_dm(2, 0) + 0.5 * qutip.fock_dm(2, 1)
        with pytest.raises(ValueError, match="Base must be 2 or e"):
            entropy_vn(rho, base=10)
        with pytest.raises(ValueError):
            entropy_vn(rho, base=1)

    def test_non_negative(self):
        rho = qutip.rand_dm(5, seed=7)
        assert entropy_vn(rho) >= -1e-12

    def test_returns_real_float(self):
        val = entropy_vn(qutip.rand_dm(3, seed=1))
        assert isinstance(float(val), float)
        assert np.isreal(val)


class TestEntropyLinear:
    def test_known_example(self):
        rho = 0.5 * qutip.fock_dm(2, 0) + 0.5 * qutip.fock_dm(2, 1)
        assert entropy_linear(rho) == pytest.approx(0.5, abs=1e-12)

    def test_pure_state_zero(self):
        psi = (basis(2, 0) + basis(2, 1)).unit()
        assert entropy_linear(psi) == pytest.approx(0.0, abs=1e-12)

    def test_ket_equals_dm(self):
        psi = tensor(basis(2, 0), basis(2, 1))
        assert entropy_linear(psi) == pytest.approx(
            entropy_linear(ket2dm(psi)), abs=1e-12)

    def test_bra_input(self):
        psi = (basis(2, 0) + 1j * basis(2, 1)).unit()
        assert entropy_linear(psi.dag()) == pytest.approx(0.0, abs=1e-12)

    def test_maximally_mixed_qubit(self):
        assert entropy_linear(0.5 * qeye(2)) == pytest.approx(0.5, abs=1e-12)

    def test_maximally_mixed_qutrit(self):
        assert entropy_linear(qeye(3) / 3) == pytest.approx(2.0 / 3.0, abs=1e-12)

    def test_relation_to_participation_ratio(self):
        rho = qutip.rand_dm(4, seed=5)
        assert entropy_linear(rho) == pytest.approx(
            1.0 - 1.0 / participation_ratio(rho), abs=1e-10)

    def test_in_range(self):
        for seed in range(5):
            val = entropy_linear(qutip.rand_dm(4, seed=seed))
            assert 0.0 - 1e-12 <= val <= 1.0 + 1e-12


class TestConcurrence:
    def test_bell_maximally_entangled(self, bell_state):
        assert concurrence(bell_state) == pytest.approx(1.0, abs=1e-10)

    def test_bell_dm(self, bell_dm):
        assert concurrence(bell_dm) == pytest.approx(1.0, abs=1e-10)

    def test_product_state_zero(self):
        psi = tensor(basis(2, 0), basis(2, 1))
        assert concurrence(psi) == pytest.approx(0.0, abs=1e-3)

    def test_bra_input(self, bell_state):
        assert concurrence(bell_state.dag()) == pytest.approx(1.0, abs=1e-10)

    def test_all_bell_states(self):
        for a in (0, 1):
            for b in (0, 1):
                psi = (tensor(basis(2, a), basis(2, b))
                       + (-1) ** (a * b)
                       * tensor(basis(2, 1 - a), basis(2, 1 - b))).unit()
                assert concurrence(psi) == pytest.approx(1.0, abs=1e-10)

    def test_werner_negative_for_separable(self, werner_state):
        assert concurrence(werner_state(0.0)) == pytest.approx(0.0, abs=1e-8)

    def test_ket_wrong_dims_raises(self):
        psi = tensor(basis(2, 0), basis(3, 0))
        with pytest.raises(Exception, match="two qubits"):
            concurrence(psi)

    def test_oper_wrong_dims_raises(self):
        with pytest.raises(Exception, match="two qubits"):
            concurrence(qeye(3))

    def test_bra_wrong_dims_raises(self):
        psi = tensor(basis(2, 0), basis(3, 0))
        with pytest.raises(Exception, match="two qubits"):
            concurrence(psi.dag())

    def test_zero_for_classical_mixture(self):
        rho = (0.5 * ket2dm(tensor(basis(2, 0), basis(2, 0)))
               + 0.5 * ket2dm(tensor(basis(2, 1), basis(2, 1))))
        assert concurrence(rho) == pytest.approx(0.0, abs=1e-4)

    def test_non_negative(self, werner_state):
        for p in np.linspace(0, 1, 6):
            assert concurrence(werner_state(float(p))) >= -1e-12


class TestNegativity:
    def test_bell_both_subsystems(self, bell_state):
        assert negativity(bell_state, 0) == pytest.approx(0.5, abs=1e-8)
        assert negativity(bell_state, 1) == pytest.approx(0.5, abs=1e-8)

    def test_bell_dm(self, bell_dm):
        assert negativity(bell_dm, 0) == pytest.approx(0.5, abs=1e-8)

    def test_ket_and_dm_agree(self, bell_state, bell_dm):
        assert negativity(bell_state, 0) == pytest.approx(
            negativity(bell_dm, 0), abs=1e-8)

    def test_logarithmic(self, bell_state):
        assert negativity(bell_state, 0, logarithmic=True) == pytest.approx(
            1.0, abs=1e-7)

    def test_eigenvalues_method(self, bell_state):
        assert negativity(
            bell_state, 0, method='eigenvalues') == pytest.approx(0.5, abs=1e-7)

    def test_two_methods_agree(self, bell_dm):
        a = negativity(bell_dm, 0, method='tracenorm')
        b = negativity(bell_dm, 0, method='eigenvalues')
        assert a == pytest.approx(b, abs=1e-7)

    def test_product_state_zero(self):
        psi = tensor(basis(2, 0), basis(2, 1))
        assert negativity(psi, 0) == pytest.approx(0.0, abs=1e-7)

    def test_ghz_three_qubits(self, ghz_state):
        assert negativity(ghz_state, 0) == pytest.approx(0.5, abs=1e-7)
        assert negativity(ghz_state, 2) == pytest.approx(0.5, abs=1e-7)

    def test_bra_input(self, bell_state):
        assert negativity(bell_state.dag(), 0) == pytest.approx(0.5, abs=1e-8)

    def test_log_is_monotone_in_N(self, bell_dm):
        N = negativity(bell_dm, 0)
        logN = negativity(bell_dm, 0, logarithmic=True)
        assert logN == pytest.approx(np.log2(2 * N + 1), abs=1e-10)

    def test_invalid_method_raises(self, bell_dm):
        with pytest.raises(ValueError, match="Unknown method"):
            negativity(bell_dm, 0, method='bogus')

    def test_non_negative(self, werner_state):
        for p in np.linspace(0, 1, 5):
            assert negativity(werner_state(float(p)), 0) >= -1e-10


class TestEntropyMutual:
    def test_bell_mutual_information(self, bell_dm):
        assert entropy_mutual(bell_dm, [0], [1]) == pytest.approx(
            2 * np.log(2), abs=1e-10)

    def test_base2(self, bell_dm):
        assert entropy_mutual(bell_dm, [0], [1], base=2) == pytest.approx(
            2.0, abs=1e-10)

    def test_product_state_zero(self):
        rho = ket2dm(tensor(basis(2, 0), basis(2, 1)))
        assert entropy_mutual(rho, [0], [1]) == pytest.approx(0.0, abs=1e-10)

    def test_int_selection_equivalent_to_list(self, bell_dm):
        assert entropy_mutual(bell_dm, 0, 1) == pytest.approx(
            entropy_mutual(bell_dm, [0], [1]), abs=1e-12)

    def test_symmetric(self, bell_dm):
        assert entropy_mutual(bell_dm, [0], [1]) == pytest.approx(
            entropy_mutual(bell_dm, [1], [0]), abs=1e-10)

    def test_sparse_flag(self):
        rho = qutip.rand_dm(4, seed=11)
        assert entropy_mutual(rho, [0], [1], sparse=False) == pytest.approx(
            entropy_mutual(rho, [0], [1], sparse=True), abs=1e-9)

    def test_non_oper_raises(self):
        psi = tensor(basis(2, 0), basis(2, 1))
        with pytest.raises(TypeError, match="density matrix"):
            entropy_mutual(psi, [0], [1])

    def test_wrong_number_components_raises(self, bell_dm):
        with pytest.raises(TypeError, match="must match"):
            entropy_mutual(bell_dm, [0], [])

    def test_base2_vs_e(self, bell_dm):
        assert entropy_mutual(bell_dm, [0], [1], base=2) * np.log(2) == \
            pytest.approx(entropy_mutual(bell_dm, [0], [1]), abs=1e-10)


class TestEntropyRelative:
    def test_identical_states_zero(self):
        rho = qutip.rand_dm(3, seed=3)
        assert entropy_relative(rho, rho) == pytest.approx(0.0, abs=1e-10)

    def test_doc_example_base2(self):
        rho = qutip.ket2dm(qutip.ket("00"))
        sigma = (rho + qutip.ket2dm(qutip.ket("01"))).unit()
        assert entropy_relative(rho, sigma, base=2) == pytest.approx(1.0, abs=1e-9)

    def test_doc_example_base_e(self):
        rho = qutip.ket2dm(qutip.ket("00"))
        sigma = (rho + qutip.ket2dm(qutip.ket("01"))).unit()
        assert entropy_relative(rho, sigma) == pytest.approx(np.log(2), abs=1e-9)

    def test_base_relation(self):
        rho = qutip.rand_dm(3, seed=9)
        sigma = qutip.rand_dm(3, seed=10)
        e = entropy_relative(rho, sigma)
        b2 = entropy_relative(rho, sigma, base=2)
        assert e == pytest.approx(b2 * np.log(2), abs=1e-9)

    def test_ket_inputs_converted(self):
        rho = qutip.ket("00")
        sigma = qutip.ket("01")
        val = entropy_relative(rho, sigma)
        assert np.isinf(val) or val > 1e6

    def test_ket_equals_dm(self):
        rho = qutip.ket("00")
        sigma = qutip.ket("01")
        assert entropy_relative(rho, sigma) == pytest.approx(
            entropy_relative(ket2dm(rho), ket2dm(sigma)), abs=1e-9)

    def test_non_positive_sigma_overlap_returns_inf(self):
        assert np.isinf(entropy_relative(ket2dm(basis(2, 1)), ket2dm(basis(2, 0))))

    def test_non_oper_raises(self):
        with pytest.raises(TypeError, match="density matrices"):
            entropy_relative(2 * qeye(2), qeye(2))

    def test_mismatched_dims_raises(self):
        with pytest.raises(ValueError, match="same shape"):
            entropy_relative(qeye(2), qeye(3))

    def test_invalid_base_raises(self):
        rho = qutip.rand_dm(2, seed=1)
        sigma = qutip.rand_dm(2, seed=2)
        with pytest.raises(ValueError, match="Base must be 2 or e"):
            entropy_relative(rho, sigma, base=10)

    def test_non_negative(self):
        for seed in range(4):
            rho = qutip.rand_dm(3, seed=seed)
            sigma = qutip.rand_dm(3, seed=seed + 100)
            assert entropy_relative(rho, sigma) >= -1e-12

    def test_tolerance_parameter(self):
        rho = qutip.rand_dm(3, seed=21)
        sigma = qutip.rand_dm(3, seed=22)
        assert entropy_relative(rho, sigma, tol=1e-12) == pytest.approx(
            entropy_relative(rho, sigma, tol=1e-6), abs=1e-6)

    def test_asymmetric(self):
        rho = qutip.rand_dm(2, seed=31)
        sigma = qutip.rand_dm(2, seed=32)
        assert not np.isclose(entropy_relative(rho, sigma),
                              entropy_relative(sigma, rho), atol=1e-3)
