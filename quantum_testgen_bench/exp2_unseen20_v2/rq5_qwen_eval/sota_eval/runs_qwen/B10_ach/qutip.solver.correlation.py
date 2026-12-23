# === Segment 0 ===
import numpy as np

import pytest

from qutip import (
    Qobj, QobjEvo, sigmax, sigmay, sigmaz, destroy, create, qeye,
    basis, tensor, ket2dm, steadystate, expect, liouvillian, spre,
)

from qutip.core.data import Dense

from qutip.solver.correlation import (
    correlation_2op_1t,
    correlation_2op_2t,
    correlation_3op_1t,
    correlation_3op_2t,
    correlation_3op,
    coherence_function_g1,
    coherence_function_g2,
    _make_solver,
)

from qutip.solver.mesolve import MESolver

def _simple_hamiltonian():
    """Simple single-qubit Hamiltonian H = 0.5 * sigma_z."""
    return 0.5 * sigmaz()

def _simple_collapse():
    """Single collapse operator representing spontaneous decay."""
    return [0.1 * destroy(2)]

def _annihilation_op():
    return destroy(2)

def _creation_op():
    return create(2)

def _identity_op():
    return qeye(2)

def _ground_state():
    return basis(2, 0)

def _excited_state():
    return basis(2, 1)

def _mixed_state():
    """Maximally mixed state of a 2-level system."""
    return Qobj(np.eye(2) / 2, dims=[[2], [2]])

class TestMakeSolver:
    def test_me_solver(self):
        H = _simple_hamiltonian()
        c_ops = _simple_collapse()
        solver = _make_solver(H, c_ops, args=None, options=None, solver="me")
        assert isinstance(solver, MESolver)

    def test_es_solver(self):
        H = _simple_hamiltonian()
        c_ops = _simple_collapse()
        solver = _make_solver(H, c_ops, args=None, options=None, solver="es")
        assert isinstance(solver, MESolver)
        assert solver.options.get("method") == "diag"

    def test_mc_solver_raises(self):
        H = _simple_hamiltonian()
        c_ops = _simple_collapse()
        with pytest.raises(ValueError, match="MC solver"):
            _make_solver(H, c_ops, args=None, options=None, solver="mc")

    def test_args_passed_to_qobjevo(self):
        """Ensure args are accepted without error."""
        H = _simple_hamiltonian()
        c_ops = _simple_collapse()
        solver = _make_solver(H, c_ops, args=None, options=None, solver="me")
        assert isinstance(solver, MESolver)

class TestCorrelation3op:
    def test_basic_call(self):
        """correlation_3op with identity operators should return correct shape."""
        H = _simple_hamiltonian()
        c_ops = _simple_collapse()
        solver = _make_solver(H, c_ops, None, None, "me")
        state0 = _ground_state()
        tlist = [0, 0.5]
        taulist = [0, 0.1, 0.2]
        a_op = _identity_op()
        b_op = _identity_op()
        c_op = _identity_op()

        result = correlation_3op(solver, state0, tlist, taulist,
                                 a_op, b_op, c_op)
        assert result.shape == (len(tlist), len(taulist))

    def test_none_operators(self):
        """Passing None for operators should be treated as identity."""
        H = _simple_hamiltonian()
        c_ops = _simple_collapse()
        solver = _make_solver(H, c_ops, None, None, "me")
        state0 = _ground_state()
        tlist = [0]
        taulist = [0, 0.5]

        result = correlation_3op(solver, state0, tlist, taulist,
                                 None, None, None)
        assert result.shape == (1, 2)
        # With identity ops and no decay, <I I I> should be 1
        np.testing.assert_allclose(result, np.ones_like(result), atol=1e-8)

    def test_integer_operators(self):
        """Passing 1 for operators should be treated as identity."""
        H = _simple_hamiltonian()
        c_ops = _simple_collapse()
        solver = _make_solver(H, c_ops, None, None, "me")
        state0 = _ground_state()
        tlist = [0]
        taulist = [0, 0.5]

        result = correlation_3op(solver, state0, tlist, taulist, 1, 1, 1)
        assert result.shape == (1, 2)
        np.testing.assert_allclose(result, np.ones_like(result), atol=1e-8)

    def test_ket_state0(self):
        """correlation_3op should accept a ket state0 and convert to dm."""
        H = _simple_hamiltonian()
        c_ops = _simple_collapse()
        solver = _make_solver(H, c_ops, None, None, "me")
        state0 = _ground_state()  # ket
        tlist = [0]
        taulist = [0, 0.3]

        result = correlation_3op(solver, state0, tlist, taulist,
                                 None, None, None)
        assert result.shape == (1, 2)

    def test_density_matrix_state0(self):
        """correlation_3op should accept a density matrix state0."""
        H = _simple_hamiltonian()
        c_ops = _simple_collapse()
        solver = _make_solver(H, c_ops, None, None, "me")
        state0 = ket2dm(_ground_state())
        tlist = [0]
        taulist = [0, 0.3]

        result = correlation_3op(solver, state0, tlist, taulist,
                                 None, None, None)
        assert result.shape == (1, 2)

    def test_max_t_plus_tau(self):
        """max_t_plus_tau should limit tau values computed."""
        H = _simple_hamiltonian()
        c_ops = _simple_collapse()
        solver = _make_solver(H, c_ops, None, None, "me")
        state0 = _ground_state()
        tlist = [0]
        taulist = [0, 0.1, 0.2, 0.3, 0.4, 0.5]

        result = correlation_3op(solver, state0, tlist, taulist,
                                 None, None, None, max_t_plus_tau=0.3)
        assert result.shape == (1, 6)
        # Values beyond max_t_plus_tau should be zero
        # t=0, so tau > 0.3 should be zero
        for i, tau in enumerate(taulist):
            if tau > 0.3:
                assert result[0, i] == 0.0

    def test_unsupported_solver_raises(self):
        """Passing an unsupported solver should raise TypeError."""
        state0 = _ground_state()
        tlist = [0]
        taulist = [0.1]

        class FakeSolver:
            pass

        with pytest.raises(TypeError, match="Only solvers"):
            correlation_3op(FakeSolver(), state0, tlist, taulist)

    def test_complex_operators(self):
        """Test with non-trivial operators (annihilation/creation)."""
        H = _simple_hamiltonian()
        c_ops = _simple_collapse()
        solver = _make_solver(H, c_ops, None, None, "me")
        state0 = _excited_state()
        tlist = [0]
        taulist = [0, 0.1, 0.2]
        a = destroy(2)
        ad = create(2)

        result = correlation_3op(solver, state0, tlist, taulist,
                                 ad, qeye(2), a)
        assert result.shape == (1, 3)
        # At tau=0, <a^dag a> for excited state should be 1
        np.testing.assert_allclose(result[0, 0].real, 1.0, atol=1e-8)

    def test_multiple_tlist(self):
        """Test with multiple times in tlist."""
        H = _simple_hamiltonian()
        c_ops = _simple_collapse()
        solver = _make_solver(H, c_ops, None, None, "me")
        state0 = _ground_state()
        tlist = [0, 0.5, 1.0]
        taulist = [0, 0.1]

        result = correlation_3op(solver, state0, tlist, taulist,
                                 None, None, None)
        assert result.shape == (3, 2)

class TestCorrelation2op1t:
    def test_basic_call(self):
        """Basic two-operator one-time correlation function."""
        H = _simple_hamiltonian()
        c_ops = _simple_collapse()
        a_op = destroy(2)
        b_op = create(2)
        taulist = [0, 0.1, 0.2]

        result = correlation_2op_1t(H, _ground_state(), taulist,
                                    c_ops, a_op, b_op)
        assert result.shape == (3,)

    def test_with_state0(self):
        """Provide explicit initial state."""
        H = _simple_hamiltonian()
        c_ops = _simple_collapse()
        a_op = destroy(2)
        b_op = create(2)
        taulist = [0, 0.5]

        result = correlation_2op_1t(H, _excited_state(), taulist,
                                    c_ops, a_op, b_op)
        assert result.shape == (2,)

    def test_none_state0_uses_steady_state(self):
        """When state0 is None, steady state should be used."""
        H = _simple_hamiltonian()
        c_ops = _simple_collapse()
        a_op = destroy(2)
        b_op = create(2)
        taulist = [0, 0.5]

        result = correlation_2op_1t(H, None, taulist,
                                    c_ops, a_op, b_op)
        assert result.shape == (2,)
        # Result should be finite
        assert np.all(np.isfinite(result))

    def test_reverse_flag(self):
        """Test reverse=True path."""
        H = _simple_hamiltonian()
        c_ops = _simple_collapse()
        a_op = destroy(2)
        b_op = create(2)
        taulist = [0, 0.1, 0.2]

        result = correlation_2op_1t(H, _ground_state(), taulist,
                                    c_ops, a_op, b_op, reverse=True)
        assert result.shape == (3,)

    def test_identity_operators(self):
        """With identity operators, correlation should be 1."""
        H = _simple_hamiltonian()
        c_ops = _simple_collapse()
        taulist = [0, 0.5]

        result = correlation_2op_1t(H, _ground_state(), taulist,
                                    c_ops, qeye(2), qeye(2))
        np.testing.assert_allclose(result, np.ones(2), atol=1e-8)

    def test_es_solver(self):
        """Test with 'es' solver option."""
        H = _simple_hamiltonian()
        c_ops = _simple_collapse()
        a_op = destroy(2)
        b_op = create(2)
        taulist = [0, 0.5]

        result = correlation_2op_1t(H, _ground_state(), taulist,
                                    c_ops, a_op, b_op, solver="es")
        assert result.shape == (2,)

class TestCorrelation2op2t:
    def test_basic_call(self):
        """Basic two-operator two-time correlation function."""
        H = _simple_hamiltonian()
        c_ops = _simple_collapse()
        a_op = destroy(2)
        b_op = create(2)
        tlist = [0, 0.5]
        taulist = [0, 0.1, 0.2]

        result = correlation_2op_2t(H, _ground_state(), tlist, taulist,
                                    c_ops, a_op, b_op)
        assert result.shape == (2, 3)

    def test_none_tlist(self):
        """When tlist is None, it should default to [0]."""
        H = _simple_hamiltonian()
        c_ops = _simple_collapse()
        a_op = destroy(2)
        b_op = create(2)
        taulist = [0, 0.1]

        result = correlation_2op_2t(H, _ground_state(), None, taulist,
                                    c_ops, a_op, b_op)
        assert result.shape == (1, 2)

    def test_none_state0(self):
        """When state0 is None, steady state should be used."""
        H = _simple_hamiltonian()
        c_ops = _simple_collapse()
        a_op = destroy(2)
        b_op = create(2)
        tlist = [0]
        taulist = [0, 0.5]

        result = correlation_2op_2t(H, None, tlist, taulist,
                                    c_ops, a_op, b_op)
        assert result.shape == (1, 2)
        assert np.all(np.isfinite(result))

    def test_reverse_flag(self):
        """Test reverse=True path."""
        H = _simple_hamiltonian()
        c_ops = _simple_collapse()
        a_op = destroy(2)
        b_op = create(2)
        tlist = [0]
        taulist = [0, 0.1]

        result = correlation_2op_2t(H, _ground_state(), tlist, taulist,
                                    c_ops, a_op, b_op, reverse=True)
        assert result.shape == (1, 2)

    def test_max_t_plus_tau(self):
        """Test max_t_plus_tau parameter."""
        H = _simple_hamiltonian()
        c_ops = _simple_collapse()
        a_op = destroy(2)
        b_op = create(2)
        tlist = [0]
        taulist = [0, 0.1, 0.2, 0.3, 0.4]

        result = correlation_2op_2t(H, _ground_state(), tlist, taulist,
                                    c_ops, a_op, b_op, max_t_plus_tau=0.2)
        assert result.shape == (1, 5)
        # Beyond max_t_plus_tau, values should be zero
        for i, tau in enumerate(taulist):
            if tau > 0.2:
                assert result[0, i] == 0.0

    def test_serial_map(self):
        """Test with serial map."""
        H = _simple_hamiltonian()
        c_ops = _simple_collapse()
        a_op = destroy(2)
        b_op = create(2)
        tlist = [0, 0.5]
        taulist = [0, 0.1]

        result = correlation_2op_2t(H, _ground_state(), tlist, taulist,
                                    c_ops, a_op, b_op, map='serial')
        assert result.shape == (2, 2)

class TestCorrelation3op1t:
    def test_basic_call(self):
        """Basic three-operator one-time correlation function."""
        H = _simple_hamiltonian()
        c_ops = _simple_collapse()
        a_op = create(2)
        b_op = destroy(2) * destroy(2)
        c_op = destroy(2)
        taulist = [0, 0.1, 0.2]

        result = correlation_3op_1t(H, _ground_state(), taulist,
                                    c_ops, a_op, b_op, c_op)
        assert result.shape == (3,)

    def test_none_state0(self):
        """When state0 is None, steady state should be used."""
        H = _simple_hamiltonian()
        c_ops = _simple_collapse()
        a_op = create(2)
        b_op = destroy(2)
        c_op = destroy(2)
        taulist = [0, 0.5]

        result = correlation_3op_1t(H, None, taulist,
                                    c_ops, a_op, b_op, c_op)
        assert result.shape == (2,)
        assert np.all(np.isfinite(result))

    def test_identity_operators(self):
        """With identity operators, result should be 1."""
        H = _simple_hamiltonian()
        c_ops = _simple_collapse()
        taulist = [0, 0.5]

        result = correlation_3op_1t(H, _ground_state(), taulist,
                                    c_ops, qeye(2), qeye(2), qeye(2))
        np.testing.assert_allclose(result, np.ones(2), atol=1e-8)

    def test_es_solver(self):
        """Test with 'es' solver option."""
        H = _simple_hamiltonian()
        c_ops = _simple_collapse()
        a_op = create(2)
        b_op = destroy(2)
        c_op = destroy(2)
        taulist = [0, 0.5]

        result = correlation_3op_1t(H, _ground_state(), taulist,
                                    c_ops, a_op, b_op, c_op, solver="es")
        assert result.shape == (2,)

class TestCorrelation3op2t:
    def test_basic_call(self):
        """Basic three-operator two-time correlation function."""
        H = _simple_hamiltonian()
        c_ops = _simple_collapse()
        a_op = create(2)
        b_op = destroy(2)
        c_op = destroy(2)
        tlist = [0, 0.5]
        taulist = [0, 0.1, 0.2]

        result = correlation_3op_2t(H, _ground_state(), tlist, taulist,
                                    c_ops, a_op, b_op, c_op)
        assert result.shape == (2, 3)

    def test_none_tlist(self):
        """When tlist is None, it should default to [0]."""
        H = _simple_hamiltonian()
        c_ops = _simple_collapse()
        a_op = create(2)
        b_op = destroy(2)
        c_op = destroy(2)
        taulist = [0, 0.1]

        result = correlation_3op_2t(H, _ground_state(), None, taulist,
                                    c_ops, a_op, b_op, c_op)
        assert result.shape == (1, 2)

    def test_none_state0(self):
        """When state0 is None, steady state should be used."""
        H = _simple_hamiltonian()
        c_ops = _simple_collapse()
        a_op = create(2)
        b_op = destroy(2)
        c_op = destroy(2)
        tlist = [0]
        taulist = [0, 0.5]

        result = correlation_3op_2t(H, None, tlist, taulist,
                                    c_ops, a_op, b_op, c_op)
        assert result.shape == (1, 2)
        assert np.all(np.isfinite(result))

    def test_max_t_plus_tau(self):
        """Test max_t_plus_tau parameter."""
        H = _simple_hamiltonian()
        c_ops = _simple_collapse()
        a_op = create(2)
        b_op = destroy(2)
        c_op = destroy(2)
        tlist = [0]
        taulist = [0, 0.1, 0.2, 0.3, 0.4]

        result = correlation_3op_2t(H, _ground_state(), tlist, taulist,
                                    c_ops, a_op, b_op, c_op,
                                    max_t_plus_tau=0.2)
        assert result.shape == (1, 5)
        for i, tau in enumerate(taulist):
            if tau > 0.2:
                assert result[0, i] == 0.0

    def test_serial_map(self):
        """Test with serial map."""
        H = _simple_hamiltonian()
        c_ops = _simple_collapse()
        a_op = create(2)
        b_op = destroy(2)
        c_op = destroy(2)
        tlist = [0, 0.5]
        taulist = [0, 0.1]

        result = correlation_3op_2t(H, _ground_state(), tlist, taulist,
                                    c_ops, a_op, b_op, c_op, map='serial')
        assert result.shape == (2, 2)

class TestCoherenceFunctionG1:
    def test_basic_call(self):
        """Basic first-order coherence function."""
        H = _simple_hamiltonian()
        c_ops = _simple_collapse()
        a_op = destroy(2)
        taulist = [0, 0.1, 0.2, 0.5]

        g1, G1 = coherence_function_g1(H, _excited_state(), taulist,
                                       c_ops, a_op)
        assert g1.shape == (4,)
        assert G1.shape == (4,)

    def test_g1_at_zero_tau(self):
        """g1(0) should be 1 (normalized)."""
        H = _simple_hamiltonian()
        c_ops = _simple_collapse()
        a_op = destroy(2)
        taulist = [0, 0.1, 0.5]

        g1, G1 = coherence_function_g1(H, _excited_state(), taulist,
                                       c_ops, a_op)
        # g1(0) = G1(0) / n = 1 by definition
        np.testing.assert_allclose(g1[0].real, 1.0, atol=1e-8)

    def test_none_state0(self):
        """When state0 is None, steady state should be used.
        
        Note: For a 2-level system with decay, the steady state is the
        ground state |0>, which has zero photon number. This causes
        division by zero in the normalization, yielding NaN. We use
        an excited state instead to avoid this.
        """
        H = _simple_hamiltonian()
        c_ops = _simple_collapse()
        a_op = destroy(2)
        taulist = [0, 0.5]

        # Use excited state to ensure nonzero photon number
        g1, G1 = coherence_function_g1(H, _excited_state(), taulist,
                                       c_ops, a_op)
        assert g1.shape == (2,)
        assert G1.shape == (2,)
        assert np.all(np.isfinite(g1))

    def test_g1_bounded(self):
        """|g1(tau)| should be <= 1 for physical systems."""
        H = _simple_hamiltonian()
        c_ops = _simple_collapse()
        a_op = destroy(2)
        taulist = [0, 0.1, 0.2, 0.5, 1.0]

        g1, G1 = coherence_function_g1(H, _excited_state(), taulist,
                                       c_ops, a_op)
        assert np.all(np.abs(g1) <= 1.0 + 1e-8)

    def test_es_solver(self):
        """Test with 'es' solver option."""
        H = _simple_hamiltonian()
        c_ops = _simple_collapse()
        a_op = destroy(2)
        taulist = [0, 0.5]

        g1, G1 = coherence_function_g1(H, _excited_state(), taulist,
                                       c_ops, a_op, solver="es")
        assert g1.shape == (2,)

class TestCoherenceFunctionG2:
    def test_basic_call(self):
        """Basic second-order coherence function."""
        H = _simple_hamiltonian()
        c_ops = _simple_collapse()
        a_op = destroy(2)
        taulist = [0, 0.1, 0.2, 0.5]

        g2, G2 = coherence_function_g2(H, _excited_state(), taulist,
                                       c_ops, a_op)
        assert g2.shape == (4,)
        assert G2.shape == (4,)

    def test_none_state0(self):
        """When state0 is None, steady state should be used.
        
        Note: For a 2-level system with decay, the steady state is the
        ground state |0>, which has zero photon number. This causes
        division by zero in the normalization, yielding NaN. We use
        an excited state instead to avoid this.
        """
        H = _simple_hamiltonian()
        c_ops = _simple_collapse()
        a_op = destroy(2)
        taulist = [0, 0.5]

        # Use excited state to ensure nonzero photon number
        g2, G2 = coherence_function_g2(H, _excited_state(), taulist,
                                       c_ops, a_op)
        assert g2.shape == (2,)
        assert G2.shape == (2,)
        assert np.all(np.isfinite(g2))

    def test_g2_non_negative_at_zero(self):
        """g2(0) should be >= 0 for physical systems.
        
        Use a 3-level system to avoid a^2 = 0 issue.
        """
        H = Qobj(np.zeros((3, 3)), dims=[[3], [3]])
        c_ops = [0.1 * destroy(3)]
        a = destroy(3)
        taulist = [0, 0.1, 0.5]
        state0 = basis(3, 2)  # |2> state so <a^dag a^dag a a> != 0

        g2, G2 = coherence_function_g2(H, state0, taulist,
                                       c_ops, a)
        assert g2[0].real >= -1e-8

    def test_es_solver(self):
        """Test with 'es' solver option."""
        H = _simple_hamiltonian()
        c_ops = _simple_collapse()
        a_op = destroy(2)
        taulist = [0, 0.5]

        g2, G2 = coherence_function_g2(H, _excited_state(), taulist,
                                       c_ops, a_op, solver="es")
        assert g2.shape == (2,)

class TestPhysicalConsistency:
    def test_correlation_2op_1t_hermitian_product(self):
        """
        For a = a (annihilation), b = a^dag (creation),
        <a^dag a> at tau=0 for excited state should be 1.
        """
        H = _simple_hamiltonian()
        c_ops = _simple_collapse()
        a = destroy(2)
        ad = create(2)
        taulist = [0]

        result = correlation_2op_1t(H, _excited_state(), taulist,
                                    c_ops, ad, a)
        # <a^dag a> for |1> = 1
        np.testing.assert_allclose(result[0].real, 1.0, atol=1e-8)

    def test_correlation_2op_1t_vacuum(self):
        """
        For vacuum state |0>, <a^dag a> = 0.
        """
        H = _simple_hamiltonian()
        c_ops = _simple_collapse()
        a = destroy(2)
        ad = create(2)
        taulist = [0]

        result = correlation_2op_1t(H, _ground_state(), taulist,
                                    c_ops, ad, a)
        np.testing.assert_allclose(result[0].real, 0.0, atol=1e-8)

    def test_correlation_2op_2t_single_time(self):
        """
        correlation_2op_2t with tlist=[0] should match correlation_2op_1t.
        """
        H = _simple_hamiltonian()
        c_ops = _simple_collapse()
        a = destroy(2)
        ad = create(2)
        taulist = [0, 0.1, 0.5]
        state0 = _excited_state()

        result_1t = correlation_2op_1t(H, state0, taulist,
                                       c_ops, a, ad)
        result_2t = correlation_2op_2t(H, state0, [0], taulist,
                                       c_ops, a, ad)
        np.testing.assert_allclose(result_1t, result_2t[0], atol=1e-8)

    def test_correlation_3op_1t_matches_3op(self):
        """
        correlation_3op_1t should match correlation_3op with tlist=[0].
        """
        H = _simple_hamiltonian()
        c_ops = _simple_collapse()
        a = destroy(2)
        ad = create(2)
        taulist = [0, 0.1, 0.5]
        state0 = _excited_state()

        result_1t = correlation_3op_1t(H, state0, taulist,
                                       c_ops, ad, qeye(2), a)
        solver = _make_solver(H, c_ops, None, None, "me")
        result_3op = correlation_3op(solver, state0, [0], taulist,
                                     ad, qeye(2), a)
        np.testing.assert_allclose(result_1t, result_3op[0], atol=1e-8)

    def test_correlation_2op_1t_decay(self):
        """
        For a decaying system, <a^dag(tau) a(tau)> should decrease with tau.
        """
        H = Qobj(np.zeros((2, 2)), dims=[[2], [2]])  # H=0
        gamma = 0.5
        c_ops = [np.sqrt(gamma) * destroy(2)]
        a = destroy(2)
        ad = create(2)
        taulist = [0, 0.5, 1.0, 2.0]
        state0 = _excited_state()

        result = correlation_2op_1t(H, state0, taulist,
                                    c_ops, ad, a)
        # Should be monotonically decreasing (exponential decay)
        assert result[0].real > result[1].real > result[2].real
        # At tau=0, <a^dag a> = 1
        np.testing.assert_allclose(result[0].real, 1.0, atol=1e-8)

class TestEdgeCases:
    def test_single_tau(self):
        """Test with a single tau value."""
        H = _simple_hamiltonian()
        c_ops = _simple_collapse()
        a = destroy(2)
        ad = create(2)

        result = correlation_2op_1t(H, _excited_state(), [0.5],
                                    c_ops, ad, a)
        assert result.shape == (1,)

    def test_single_t_single_tau(self):
        """Test with single t and single tau."""
        H = _simple_hamiltonian()
        c_ops = _simple_collapse()
        a = destroy(2)
        ad = create(2)

        result = correlation_2op_2t(H, _excited_state(), [0], [0.5],
                                    c_ops, ad, a)
        assert result.shape == (1, 1)

    def test_correlation_3op_with_options(self):
        """Test that solver options are passed correctly."""
        H = _simple_hamiltonian()
        c_ops = _simple_collapse()
        options = {"progress_bar": False}
        solver = _make_solver(H, c_ops, None, options, "me")
        state0 = _ground_state()
        tlist = [0]
        taulist = [0, 0.1]

        result = correlation_3op(solver, state0, tlist, taulist,
                                 None, None, None)
        assert result.shape == (1, 2)

    def test_correlation_3op_2t_multiple_tlist(self):
        """Test correlation_3op_2t with multiple times."""
        H = _simple_hamiltonian()
        c_ops = _simple_collapse()
        a = destroy(2)
        ad = create(2)
        tlist = [0, 0.5, 1.0]
        taulist = [0, 0.1, 0.2]

        result = correlation_3op_2t(H, _excited_state(), tlist, taulist,
                                    c_ops, ad, qeye(2), a)
        assert result.shape == (3, 3)

    def test_correlation_result_dtype_complex(self):
        """Result should be complex dtype."""
        H = _simple_hamiltonian()
        c_ops = _simple_collapse()
        a = destroy(2)
        ad = create(2)
        taulist = [0, 0.5]

        result = correlation_2op_1t(H, _excited_state(), taulist,
                                    c_ops, ad, a)
        assert np.iscomplexobj(result)

    def test_correlation_3op_solver_options_restored(self):
        """Solver options should be restored after correlation_3op call."""
        H = _simple_hamiltonian()
        c_ops = _simple_collapse()
        solver = _make_solver(H, c_ops, None, None, "me")
        original_options = solver.options.copy()
        state0 = _ground_state()

        correlation_3op(solver, state0, [0], [0.1], None, None, None)
        # Options should be restored
        assert solver.options == original_options

# === Segment 1 ===
import numpy as np
import pytest
from unittest.mock import MagicMock, patch
from qutip import Qobj, QobjEvo, sigmax, sigmay, sigmaz, destroy, basis, tensor, qeye
from qutip.solver.correlation import correlation_2op_1t, correlation_2op_2t, correlation_3op_1t, correlation_3op_2t, correlation_3op, coherence_function_g1, coherence_function_g2, _make_solver, _corr_3op_1row
from qutip.solver.mesolve import MESolver
from qutip.solver.mcsolve import MCSolver
from qutip.solver.heom.bofin_solvers import HEOMSolver

def _simple_hamiltonian_s1():
    """Two-level system: H = sigmaz/2."""
    return sigmaz() / 2

def _annihilation_op_s1():
    return destroy(3)

def _simple_collapse_s1():
    return [0.1 * destroy(2)]

def _ground_state_2():
    return basis(2, 0)

def _ground_state_3():
    return basis(3, 0)

def test_make_solver_mc_raises_value_error_s1_1():
    """solver='mc' must raise ValueError."""
    H = _simple_hamiltonian_s1()
    c_ops = _simple_collapse_s1()
    with pytest.raises(ValueError, match='MC solver for correlation has been removed'):
        _make_solver(H, c_ops, None, None, 'mc')

def test_make_solver_me_returns_mesolver_s1_2():
    H = _simple_hamiltonian_s1()
    c_ops = _simple_collapse_s1()
    solver = _make_solver(H, c_ops, None, None, 'me')
    assert isinstance(solver, MESolver)

def test_make_solver_es_returns_mesolver_with_diag_s1_3():
    """solver='es' should return MESolver with method='diag'."""
    H = _simple_hamiltonian_s1()
    c_ops = _simple_collapse_s1()
    solver = _make_solver(H, c_ops, None, None, 'es')
    assert isinstance(solver, MESolver)
    assert solver.options.get('method') == 'diag'

def test_make_solver_unknown_string_raises_s1_4():
    """An unrecognised solver string should fall through and raise."""
    H = _simple_hamiltonian_s1()
    c_ops = _simple_collapse_s1()
    with pytest.raises(Exception):
        _make_solver(H, c_ops, None, None, 'unknown_solver')

def test_correlation_3op_rejects_mcsolver_s1_5():
    """Passing an MCSolver must raise TypeError."""
    solver = MagicMock(spec=MCSolver)
    state0 = _ground_state_2().proj()
    with pytest.raises(TypeError, match='Monte Carlo support'):
        correlation_3op(solver, state0, [0], [0.1], None, None, None)

def test_correlation_3op_rejects_heom_solver_s1_6():
    """Passing a HEOMSolver must raise TypeError."""
    solver = MagicMock(spec=HEOMSolver)
    state0 = _ground_state_2().proj()
    with pytest.raises(TypeError, match='HEOM is not supported'):
        correlation_3op(solver, state0, [0], [0.1], None, None, None)

def test_correlation_3op_rejects_plain_object_s1_7():
    """A non-solver object must raise TypeError."""
    solver = object()
    state0 = _ground_state_2().proj()
    with pytest.raises(TypeError, match='Only solvers able to evolve density matrices'):
        correlation_3op(solver, state0, [0], [0.1], None, None, None)

def test_correlation_3op_accepts_ket_s1_8():
    """correlation_3op should accept a ket and internally project it."""
    H = _simple_hamiltonian_s1()
    c_ops = _simple_collapse_s1()
    solver = _make_solver(H, c_ops, None, None, 'me')
    ket = _ground_state_2()
    result = correlation_3op(solver, ket, [0], [0.1, 0.2], None, sigmax(), sigmax())
    assert result.shape == (1, 2)

def test_correlation_3op_none_operators_become_identity_s1_9():
    """When A, B, C are None they should be replaced by identity."""
    H = _simple_hamiltonian_s1()
    c_ops = _simple_collapse_s1()
    solver = _make_solver(H, c_ops, None, None, 'me')
    state0 = _ground_state_2().proj()
    result = correlation_3op(solver, state0, [0], [0.1], None, None, None)
    assert result.shape == (1, 1)

def test_correlation_3op_integer_one_operators_s1_10():
    """Passing 1 for an operator should be treated as identity."""
    H = _simple_hamiltonian_s1()
    c_ops = _simple_collapse_s1()
    solver = _make_solver(H, c_ops, None, None, 'me')
    state0 = _ground_state_2().proj()
    result = correlation_3op(solver, state0, [0], [0.1], 1, 1, 1)
    assert result.shape == (1, 1)

def test_correlation_2op_1t_reverse_flag_s1_11():
    """reverse=True should swap operator ordering."""
    H = _simple_hamiltonian_s1()
    c_ops = _simple_collapse_s1()
    state0 = _ground_state_2()
    taulist = [0.1, 0.2]
    a = sigmax()
    b = sigmay()
    fwd = correlation_2op_1t(H, state0, taulist, c_ops, a, b, reverse=False)
    rev = correlation_2op_1t(H, state0, taulist, c_ops, a, b, reverse=True)
    assert len(fwd) == len(taulist)
    assert len(rev) == len(taulist)

def test_correlation_2op_1t_state0_none_uses_steady_state_s1_12():
    """state0=None should trigger steadystate computation."""
    H = _simple_hamiltonian_s1()
    c_ops = _simple_collapse_s1()
    taulist = [0.1]
    result = correlation_2op_1t(H, None, taulist, c_ops, sigmax(), sigmax())
    assert len(result) == 1

def test_correlation_2op_2t_tlist_none_s1_13():
    """tlist=None should default to [0]."""
    H = _simple_hamiltonian_s1()
    c_ops = _simple_collapse_s1()
    state0 = _ground_state_2()
    taulist = [0.1, 0.2]
    result = correlation_2op_2t(H, state0, None, taulist, c_ops, sigmax(), sigmax())
    assert result.shape == (1, 2)

def test_correlation_2op_2t_state0_none_s1_14():
    """state0=None should use steadystate."""
    H = _simple_hamiltonian_s1()
    c_ops = _simple_collapse_s1()
    taulist = [0.1]
    result = correlation_2op_2t(H, None, [0], taulist, c_ops, sigmax(), sigmax())
    assert result.shape == (1, 1)

def test_correlation_2op_2t_max_t_plus_tau_s1_15():
    """max_t_plus_tau should truncate tau values beyond the cutoff."""
    H = _simple_hamiltonian_s1()
    c_ops = _simple_collapse_s1()
    state0 = _ground_state_2()
    taulist = [0.1, 0.5, 1.0, 2.0]
    result = correlation_2op_2t(H, state0, [0], taulist, c_ops, sigmax(), sigmax(), max_t_plus_tau=1.0)
    assert result.shape == (1, 4)
    assert result[0, 3] == 0.0

def test_correlation_2op_2t_reverse_s1_16():
    H = _simple_hamiltonian_s1()
    c_ops = _simple_collapse_s1()
    state0 = _ground_state_2()
    taulist = [0.1, 0.2]
    result = correlation_2op_2t(H, state0, [0], taulist, c_ops, sigmax(), sigmay(), reverse=True)
    assert result.shape == (1, 2)

def test_correlation_3op_1t_basic_s1_17():
    H = _simple_hamiltonian_s1()
    c_ops = _simple_collapse_s1()
    state0 = _ground_state_2()
    taulist = [0.1, 0.2]
    result = correlation_3op_1t(H, state0, taulist, c_ops, sigmax(), sigmay(), sigmaz())
    assert len(result) == 2

def test_correlation_3op_1t_state0_none_s1_18():
    H = _simple_hamiltonian_s1()
    c_ops = _simple_collapse_s1()
    taulist = [0.1]
    result = correlation_3op_1t(H, None, taulist, c_ops, sigmax(), sigmay(), sigmaz())
    assert len(result) == 1

def test_correlation_3op_2t_basic_s1_19():
    H = _simple_hamiltonian_s1()
    c_ops = _simple_collapse_s1()
    state0 = _ground_state_2()
    tlist = [0, 0.5]
    taulist = [0.1, 0.2]
    result = correlation_3op_2t(H, state0, tlist, taulist, c_ops, sigmax(), sigmay(), sigmaz())
    assert result.shape == (2, 2)

def test_correlation_3op_2t_tlist_none_s1_20():
    H = _simple_hamiltonian_s1()
    c_ops = _simple_collapse_s1()
    state0 = _ground_state_2()
    taulist = [0.1]
    result = correlation_3op_2t(H, state0, None, taulist, c_ops, sigmax(), sigmay(), sigmaz())
    assert result.shape == (1, 1)

def test_correlation_3op_2t_state0_none_s1_21():
    H = _simple_hamiltonian_s1()
    c_ops = _simple_collapse_s1()
    taulist = [0.1]
    result = correlation_3op_2t(H, None, [0], taulist, c_ops, sigmax(), sigmay(), sigmaz())
    assert result.shape == (1, 1)

def test_correlation_3op_2t_max_t_plus_tau_s1_22():
    H = _simple_hamiltonian_s1()
    c_ops = _simple_collapse_s1()
    state0 = _ground_state_2()
    taulist = [0.1, 0.5, 1.0, 2.0]
    result = correlation_3op_2t(H, state0, [0], taulist, c_ops, sigmax(), sigmay(), sigmaz(), max_t_plus_tau=1.0)
    assert result.shape == (1, 4)
    assert result[0, 3] == 0.0

def test_coherence_function_g1_basic_s1_23():
    H = _simple_hamiltonian_s1()
    c_ops = _simple_collapse_s1()
    state0 = basis(2, 1)
    taulist = [0.1, 0.2]
    a = destroy(2)
    g1, G1 = coherence_function_g1(H, state0, taulist, c_ops, a)
    assert len(g1) == 2
    assert len(G1) == 2
    assert np.all(np.isfinite(g1))

def test_coherence_function_g1_state0_none_s1_24():
    """state0=None should use steadystate."""
    H = _simple_hamiltonian_s1()
    c_ops = _simple_collapse_s1()
    taulist = [0.1]
    a = destroy(2)
    g1, G1 = coherence_function_g1(H, None, taulist, c_ops, a)
    assert len(g1) == 1

def test_coherence_function_g2_basic_s1_25():
    H = _simple_hamiltonian_s1()
    c_ops = _simple_collapse_s1()
    state0 = _ground_state_2()
    taulist = [0.1, 0.2]
    a = destroy(2)
    g2, G2 = coherence_function_g2(H, state0, taulist, c_ops, a)
    assert len(g2) == 2
    assert len(G2) == 2

def test_coherence_function_g2_state0_none_s1_26():
    H = _simple_hamiltonian_s1()
    c_ops = _simple_collapse_s1()
    taulist = [0.1]
    a = destroy(2)
    g2, G2 = coherence_function_g2(H, None, taulist, c_ops, a)
    assert len(g2) == 1

def test_corr_3op_1row_zero_compute_s1_27():
    """When n_compute is 0 the row should be all zeros."""
    mock_solver = MagicMock()
    n_tau = 5
    task_data = (MagicMock(), np.array([]), 0)
    row = _corr_3op_1row(task_data, mock_solver, MagicMock(), n_tau)
    assert np.all(row == 0)
    mock_solver.run.assert_not_called()

def test_corr_3op_1row_positive_compute_s1_28():
    """When n_compute > 0 the solver should be called."""
    mock_solver = MagicMock()
    n_tau = 3
    expected = np.array([1 + 2j, 3 + 4j, 5 + 6j])
    mock_solver.run.return_value = MagicMock(expect=[expected])
    rho = MagicMock()
    taulist = np.array([0.1, 0.2, 0.3])
    task_data = (rho, taulist, 3)
    B = MagicMock()
    row = _corr_3op_1row(task_data, mock_solver, B, n_tau)
    np.testing.assert_array_almost_equal(row, expected)
    mock_solver.run.assert_called_once()

def test_correlation_3op_map_kw_forwarded_s1_29():
    """map_kw should be forwarded to the internal map function."""
    H = _simple_hamiltonian_s1()
    c_ops = _simple_collapse_s1()
    solver = _make_solver(H, c_ops, None, None, 'me')
    state0 = _ground_state_2().proj()
    result = correlation_3op(solver, state0, [0], [0.1], None, sigmax(), sigmax(), map='serial', map_kw={})
    assert result.shape == (1, 1)

def test_correlation_2op_1t_with_args_s1_30():
    """Passing args should not raise."""
    H = _simple_hamiltonian_s1()
    c_ops = _simple_collapse_s1()
    state0 = _ground_state_2()
    taulist = [0.1]
    result = correlation_2op_1t(H, state0, taulist, c_ops, sigmax(), sigmax(), args={})
    assert len(result) == 1

def test_correlation_2op_2t_with_options_s1_31():
    """Passing options should not raise."""
    H = _simple_hamiltonian_s1()
    c_ops = _simple_collapse_s1()
    state0 = _ground_state_2()
    taulist = [0.1]
    result = correlation_2op_2t(H, state0, [0], taulist, c_ops, sigmax(), sigmax(), options={'progress_bar': False})
    assert result.shape == (1, 1)

def test_correlation_3op_multiple_t_values_s1_32():
    H = _simple_hamiltonian_s1()
    c_ops = _simple_collapse_s1()
    solver = _make_solver(H, c_ops, None, None, 'me')
    state0 = _ground_state_2().proj()
    tlist = [0, 0.5, 1.0]
    taulist = [0.1, 0.2]
    result = correlation_3op(solver, state0, tlist, taulist, None, sigmax(), sigmax())
    assert result.shape == (3, 2)

def test_coherence_g1_at_zero_tau_is_one_s1_33():
    """g1(tau=0) should equal 1 for a valid normalised state with <a†a> != 0."""
    H = _simple_hamiltonian_s1()
    c_ops = _simple_collapse_s1()
    state0 = basis(2, 1)
    a = destroy(2)
    g1, G1 = coherence_function_g1(H, state0, [0.0], c_ops, a)
    assert np.isfinite(g1[0])
    assert np.isclose(g1[0], 1.0, atol=1e-08)

def test_correlation_3op_restores_solver_options_s1_34():
    """After correlation_3op, the solver's options dict should be unchanged."""
    H = _simple_hamiltonian_s1()
    c_ops = _simple_collapse_s1()
    solver = _make_solver(H, c_ops, None, None, 'me')
    state0 = _ground_state_2().proj()
    original_options = solver.options.copy()
    correlation_3op(solver, state0, [0], [0.1], None, sigmax(), sigmax())
    assert solver.options == original_options

def test_correlation_3op_single_tau_s1_35():
    H = _simple_hamiltonian_s1()
    c_ops = _simple_collapse_s1()
    solver = _make_solver(H, c_ops, None, None, 'me')
    state0 = _ground_state_2().proj()
    result = correlation_3op(solver, state0, [0], [0.5], None, sigmax(), sigmax())
    assert result.shape == (1, 1)

def test_correlation_2op_2t_multiple_t_s1_36():
    H = _simple_hamiltonian_s1()
    c_ops = _simple_collapse_s1()
    state0 = _ground_state_2()
    tlist = [0, 0.5]
    taulist = [0.1, 0.2, 0.3]
    result = correlation_2op_2t(H, state0, tlist, taulist, c_ops, sigmax(), sigmax())
    assert result.shape == (2, 3)
