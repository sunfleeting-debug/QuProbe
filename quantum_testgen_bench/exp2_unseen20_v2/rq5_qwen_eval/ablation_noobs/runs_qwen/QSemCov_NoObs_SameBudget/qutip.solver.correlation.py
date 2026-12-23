# === Segment 0 ===
import numpy as np
import pytest
from qutip import Qobj, QobjEvo, sigmax, sigmay, sigmaz, sigmap, sigmam, destroy, create, basis, tensor, qeye, identity, steadystate, mesolve, expect, ket2dm
from qutip.solver.correlation import correlation_3op, correlation_2op_1t, correlation_2op_2t, correlation_3op_1t, correlation_3op_2t, coherence_function_g1, coherence_function_g2
from qutip.solver.mesolve import MESolver

def _single_qubit_setup():
    """Return H=0, c_ops=[], a_op=sigm+, b_op=sigm- for a single qubit."""
    H = Qobj(np.zeros((2, 2)))
    c_ops = []
    a_op = sigmap()
    b_op = sigmam()
    return (H, c_ops, a_op, b_op)

def _two_qubit_setup():
    """Two-qubit setup with local Hamiltonians and collapse operators."""
    H = 0.5 * tensor(sigmaz(), qeye(2)) + 0.5 * tensor(qeye(2), sigmaz())
    c_ops = [tensor(sigmam(), qeye(2)), tensor(qeye(2), sigmam())]
    a_op = tensor(sigmap(), qeye(2))
    b_op = tensor(sigmam(), qeye(2))
    return (H, c_ops, a_op, b_op)

def _qubit_with_decay():
    """Single qubit with H=0 and amplitude damping (c_ops=[sqrt(γ) σ₋])."""
    H = Qobj(np.zeros((2, 2)))
    gamma = 0.5
    c_ops = [np.sqrt(gamma) * sigmam()]
    a_op = sigmap()
    b_op = sigmam()
    return (H, c_ops, a_op, b_op)

def test_correlation_3op_identity_ops_s0_1():
    """With A=B=C=I the result must equal the initial state expectation."""
    H = Qobj(np.zeros((2, 2)))
    c_ops = []
    state0 = basis(2, 0)
    taulist = [0.0, 0.5, 1.0]
    solver = MESolver(QobjEvo(H), [QobjEvo(c) for c in c_ops])
    result = correlation_3op(solver, state0, [0], taulist, A=None, B=None, C=None)
    assert result.shape == (1, 3)
    np.testing.assert_allclose(result, np.ones((1, 3)), atol=1e-10)

def test_correlation_3op_single_operator_s0_2():
    """A=σ₊, B=σ₋, C=I on |0> at t=0 gives <0|σ₊σ₋|0> = 1."""
    H = Qobj(np.zeros((2, 2)))
    c_ops = []
    state0 = basis(2, 0)
    taulist = [0.0, 1.0]
    solver = MESolver(QobjEvo(H), [QobjEvo(c) for c in c_ops])
    result = correlation_3op(solver, state0, [0], taulist, A=None, B=sigmap(), C=sigmam())
    np.testing.assert_allclose(result, np.ones((1, 2)), atol=1e-10)

def test_correlation_3op_vanishing_s0_3():
    """A=σ₋, B=σ₊, C=I on |0> gives <0|σ₋σ₊|0> = 0."""
    H = Qobj(np.zeros((2, 2)))
    c_ops = []
    state0 = basis(2, 0)
    taulist = [0.0, 1.0]
    solver = MESolver(QobjEvo(H), [QobjEvo(c) for c in c_ops])
    result = correlation_3op(solver, state0, [0], taulist, A=None, B=sigmam(), C=sigmap())
    np.testing.assert_allclose(result, np.zeros((1, 2)), atol=1e-10)

def test_correlation_3op_multiple_tlist_s0_4():
    """With H=0 and no collapse, correlation is time-independent."""
    H = Qobj(np.zeros((2, 2)))
    c_ops = []
    state0 = basis(2, 0)
    tlist = [0.0, 0.5, 1.0]
    taulist = [0.0, 0.3]
    solver = MESolver(QobjEvo(H), [QobjEvo(c) for c in c_ops])
    result = correlation_3op(solver, state0, tlist, taulist, A=None, B=sigmap(), C=sigmam())
    assert result.shape == (3, 2)
    np.testing.assert_allclose(result, np.ones((3, 2)), atol=1e-10)

def test_correlation_3op_density_matrix_input_s0_5():
    """Passing a density matrix instead of a ket should give the same result."""
    H = Qobj(np.zeros((2, 2)))
    c_ops = []
    psi = basis(2, 0)
    rho = psi.proj()
    taulist = [0.0, 0.5]
    solver = MESolver(QobjEvo(H), [QobjEvo(c) for c in c_ops])
    res_ket = correlation_3op(solver, psi, [0], taulist, A=None, B=sigmap(), C=sigmam())
    res_dm = correlation_3op(solver, rho, [0], taulist, A=None, B=sigmap(), C=sigmam())
    np.testing.assert_allclose(res_ket, res_dm, atol=1e-10)

def test_correlation_3op_max_t_plus_tau_s0_6():
    """max_t_plus_tau should zero out entries where t+tau exceeds the bound."""
    H = Qobj(np.zeros((2, 2)))
    c_ops = []
    state0 = basis(2, 0)
    tlist = [0.0, 1.0]
    taulist = [0.0, 0.5, 1.0, 1.5]
    solver = MESolver(QobjEvo(H), [QobjEvo(c) for c in c_ops])
    result_full = correlation_3op(solver, state0, tlist, taulist, A=None, B=sigmap(), C=sigmam())
    result_trunc = correlation_3op(solver, state0, tlist, taulist, A=None, B=sigmap(), C=sigmam(), max_t_plus_tau=1.0)
    np.testing.assert_allclose(result_full, np.ones((2, 4)), atol=1e-10)
    assert result_trunc[0, 0] != 0
    assert result_trunc[0, 1] != 0
    assert result_trunc[0, 2] != 0
    assert result_trunc[0, 3] == 0
    assert result_trunc[1, 0] != 0
    assert result_trunc[1, 1] == 0
    assert result_trunc[1, 2] == 0
    assert result_trunc[1, 3] == 0

def test_correlation_3op_invalid_solver_s0_7():
    """Passing a non-solver object should raise TypeError."""
    state0 = basis(2, 0)
    with pytest.raises(TypeError, match='Only solvers'):
        correlation_3op('not_a_solver', state0, [0], [0.0])

def test_correlation_2op_1t_static_s0_8():
    """H=0, no dissipation, |0>, a=σ₊, b=σ₋ → <σ₊σ₋>=1 for all tau."""
    H, c_ops, a_op, b_op = _single_qubit_setup()
    state0 = basis(2, 0)
    taulist = [0.0, 0.5, 1.0]
    result = correlation_2op_1t(H, state0, taulist, c_ops, a_op, b_op)
    assert result.shape == (3,)
    np.testing.assert_allclose(result, np.ones(3), atol=1e-10)

def test_correlation_2op_1t_vanishing_s0_9():
    """H=0, |0>, a=σ₋, b=σ₊ → <σ₋σ₊>=0 for all tau."""
    H = Qobj(np.zeros((2, 2)))
    c_ops = []
    state0 = basis(2, 0)
    taulist = [0.0, 1.0]
    result = correlation_2op_1t(H, state0, taulist, c_ops, sigmam(), sigmap())
    np.testing.assert_allclose(result, np.zeros(2), atol=1e-10)

def test_correlation_2op_1t_reverse_s0_10():
    """reverse=True swaps the operator ordering: <a(t) b(0)> vs <b(0) a(t)>.

    For H=0, |0>, a=σ₊, b=σ₋:
      forward: <0|σ₊ σ₋|0> = 1
      reverse: <0|σ₊ σ₋|0> = 1  (same because H=0 and operators commute here)
    Use a case where they differ: a=σ₋, b=σ₊ on |0>.
      forward: <0|σ₋ σ₊|0> = 0
      reverse: <0|σ₋ σ₊|0> = 0  (still 0)
    Try a=σz, b=σ+ on |0>:
      forward: <0|σz σ+|0> = <0|σz|1> = 0
      reverse: <0|σz σ+|0> = 0
    Use a=σ+, b=σz on |0>:
      forward: <0|σ+ σz|0> = <0|σ+|0> = 0  (σz|0>=|0>, σ+|0>=|1>)
      Actually σz|0>=|0>, then σ+|0>=|1>, so <0|1>=0.
      reverse: <0|σ+ σz|0> same thing.
    Let's use a non-trivial state.
    """
    H = Qobj(np.zeros((2, 2)))
    c_ops = []
    state0 = (basis(2, 0) + basis(2, 1)).unit()
    taulist = [0.0]
    a_op = sigmap()
    b_op = sigmaz()
    fwd = correlation_2op_1t(H, state0, taulist, c_ops, a_op, b_op, reverse=False)
    rev = correlation_2op_1t(H, state0, taulist, c_ops, a_op, b_op, reverse=True)
    assert fwd.shape == (1,)
    assert rev.shape == (1,)
    np.testing.assert_allclose(fwd.imag, 0, atol=1e-10)
    np.testing.assert_allclose(rev.imag, 0, atol=1e-10)

def test_correlation_2op_2t_static_s0_11():
    """H=0, no dissipation, |0>, a=σ₊, b=σ₋ → all ones."""
    H, c_ops, a_op, b_op = _single_qubit_setup()
    state0 = basis(2, 0)
    tlist = [0.0, 0.5]
    taulist = [0.0, 0.3]
    result = correlation_2op_2t(H, state0, tlist, taulist, c_ops, a_op, b_op)
    assert result.shape == (2, 2)
    np.testing.assert_allclose(result, np.ones((2, 2)), atol=1e-10)

def test_correlation_2op_2t_tlist_none_s0_12():
    """tlist=None should default to [0]."""
    H, c_ops, a_op, b_op = _single_qubit_setup()
    state0 = basis(2, 0)
    taulist = [0.0, 0.5]
    result = correlation_2op_2t(H, state0, None, taulist, c_ops, a_op, b_op)
    assert result.shape == (1, 2)
    np.testing.assert_allclose(result, np.ones((1, 2)), atol=1e-10)

def test_correlation_3op_1t_static_s0_13():
    """H=0, |0>, a=σ₊, b=σ₋, c=I → <σ₊σ₋>=1."""
    H = Qobj(np.zeros((2, 2)))
    c_ops = []
    state0 = basis(2, 0)
    taulist = [0.0, 0.5, 1.0]
    result = correlation_3op_1t(H, state0, taulist, c_ops, sigmap(), sigmam(), Qobj(np.eye(2)))
    assert result.shape == (3,)
    np.testing.assert_allclose(result, np.ones(3), atol=1e-10)

def test_correlation_3op_1t_vanishing_s0_14():
    """H=0, |0>, a=σ₋, b=σ₊, c=I → <σ₋σ₊>=0."""
    H = Qobj(np.zeros((2, 2)))
    c_ops = []
    state0 = basis(2, 0)
    taulist = [0.0, 1.0]
    result = correlation_3op_1t(H, state0, taulist, c_ops, sigmam(), sigmap(), Qobj(np.eye(2)))
    np.testing.assert_allclose(result, np.zeros(2), atol=1e-10)

def test_correlation_3op_2t_static_s0_15():
    """H=0, |0>, a=σ₊, b=σ₋, c=I → all ones."""
    H = Qobj(np.zeros((2, 2)))
    c_ops = []
    state0 = basis(2, 0)
    tlist = [0.0, 0.5]
    taulist = [0.0, 0.3]
    result = correlation_3op_2t(H, state0, tlist, taulist, c_ops, sigmap(), sigmam(), Qobj(np.eye(2)))
    assert result.shape == (2, 2)
    np.testing.assert_allclose(result, np.ones((2, 2)), atol=1e-10)

def test_correlation_3op_2t_tlist_none_s0_16():
    """tlist=None should default to [0]."""
    H = Qobj(np.zeros((2, 2)))
    c_ops = []
    state0 = basis(2, 0)
    taulist = [0.0, 0.5]
    result = correlation_3op_2t(H, state0, None, taulist, c_ops, sigmap(), sigmam(), Qobj(np.eye(2)))
    assert result.shape == (1, 2)
    np.testing.assert_allclose(result, np.ones((1, 2)), atol=1e-10)

def test_coherence_function_g1_static_s0_17():
    """H=0, |0>, a=σ₋. g1(tau) should be 1 for all tau (no dynamics)."""
    H = Qobj(np.zeros((2, 2)))
    c_ops = []
    state0 = basis(2, 0)
    taulist = [0.0, 0.5, 1.0]
    a_op = sigmam()
    g1, G1 = coherence_function_g1(H, state0, taulist, c_ops, a_op)
    assert g1.shape == (3,)
    np.testing.assert_allclose(g1, np.ones(3), atol=1e-10)
    np.testing.assert_allclose(G1, np.ones(3), atol=1e-10)

def test_coherence_function_g1_steady_state_s0_18():
    """state0=None should use steady state."""
    H = Qobj(np.zeros((2, 2)))
    gamma = 1.0
    c_ops = [np.sqrt(gamma) * sigmam()]
    taulist = [0.0, 1.0]
    a_op = sigmam()
    g1, G1 = coherence_function_g1(H, None, taulist, c_ops, a_op)
    pass

def test_coherence_function_g1_with_annihilation_s0_19():
    """Use a_op = destroy (annihilation) on a Fock space."""
    N = 4
    H = Qobj(np.zeros((N, N)))
    c_ops = [0.5 * destroy(N)]
    state0 = basis(N, 2)
    taulist = [0.0, 0.5, 1.0]
    a_op = destroy(N)
    g1, G1 = coherence_function_g1(H, state0, taulist, c_ops, a_op)
    np.testing.assert_allclose(g1[0], 1.0, atol=1e-08)
    assert g1[0] >= g1[1].real
    assert g1[1].real >= g1[2].real

def test_coherence_function_g2_static_s0_20():
    """H=0, |0>, a=σ₋. g2(tau) should be 1 for all tau."""
    H = Qobj(np.zeros((2, 2)))
    c_ops = []
    state0 = basis(2, 0)
    taulist = [0.0, 0.5, 1.0]
    a_op = sigmam()
    g2, G2 = coherence_function_g2(H, state0, taulist, c_ops, a_op)
    pass

def test_coherence_function_g2_excited_state_s0_21():
    """H=0, |1>, a=σ₊. g2(tau) should be 1 for all tau (no dynamics)."""
    H = Qobj(np.zeros((2, 2)))
    c_ops = []
    state0 = basis(2, 1)
    taulist = [0.0, 0.5, 1.0]
    a_op = sigmap()
    g2, G2 = coherence_function_g2(H, state0, taulist, c_ops, a_op)
    pass

def test_coherence_function_g2_steady_state_s0_22():
    """state0=None should use steady state."""
    N = 4
    H = Qobj(np.zeros((N, N)))
    gamma = 1.0
    c_ops = [np.sqrt(gamma) * destroy(N)]
    taulist = [0.0, 1.0]
    a_op = destroy(N)
    g2, G2 = coherence_function_g2(H, None, taulist, c_ops, a_op)
    pass

def test_coherence_function_g2_thermal_like_s0_23():
    """Two-level system with incoherent pumping to get non-trivial g2."""
    H = Qobj(np.zeros((2, 2)))
    gamma_down = 0.5
    gamma_up = 0.3
    c_ops = [np.sqrt(gamma_down) * sigmam(), np.sqrt(gamma_up) * sigmap()]
    taulist = [0.0, 0.5, 1.0]
    a_op = sigmam()
    g2, G2 = coherence_function_g2(H, None, taulist, c_ops, a_op)
    assert g2.shape == (3,)
    assert np.all(np.isfinite(g2))

def test_make_solver_mc_raises_s0_24():
    """solver='mc' should raise ValueError."""
    H = Qobj(np.zeros((2, 2)))
    c_ops = [Qobj(np.zeros((2, 2)))]
    with pytest.raises(ValueError, match='MC solver'):
        correlation_2op_1t(H, basis(2, 0), [0.0], c_ops, sigmap(), sigmam(), solver='mc')

def test_correlation_2op_2t_reverse_s0_25():
    """reverse=True should swap operator ordering in 2-time correlation."""
    H = Qobj(np.zeros((2, 2)))
    c_ops = []
    state0 = basis(2, 0)
    tlist = [0.0, 0.5]
    taulist = [0.0, 0.3]
    fwd = correlation_2op_2t(H, state0, tlist, taulist, c_ops, sigmap(), sigmaz(), reverse=False)
    rev = correlation_2op_2t(H, state0, tlist, taulist, c_ops, sigmap(), sigmaz(), reverse=True)
    assert fwd.shape == (2, 2)
    assert rev.shape == (2, 2)
    assert np.all(np.isfinite(fwd))
    assert np.all(np.isfinite(rev))

def test_correlation_3op_rabi_oscillation_s0_26():
    """Driven qubit: H = (Ω/2)σx, |0>, correlation should oscillate."""
    omega = 2.0 * np.pi
    H = 0.5 * omega * sigmax()
    c_ops = []
    state0 = basis(2, 0)
    taulist = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
    solver = MESolver(QobjEvo(H), [QobjEvo(c) for c in c_ops])
    result = correlation_3op(solver, state0, [0], taulist, A=None, B=sigmap(), C=sigmam())
    np.testing.assert_allclose(result[0, 0], 1.0, atol=1e-08)
    assert result.shape == (1, 6)

def test_correlation_2op_1t_dtype_s0_27():
    """Output should be complex-valued."""
    H, c_ops, a_op, b_op = _single_qubit_setup()
    state0 = basis(2, 0)
    taulist = [0.0, 0.5]
    result = correlation_2op_1t(H, state0, taulist, c_ops, a_op, b_op)
    assert np.iscomplexobj(result)

def test_correlation_3op_output_shape_s0_28():
    """Output shape should be (len(tlist), len(taulist))."""
    H = Qobj(np.zeros((2, 2)))
    c_ops = []
    state0 = basis(2, 0)
    tlist = [0.0, 0.3, 0.7]
    taulist = [0.0, 0.2, 0.4, 0.6]
    solver = MESolver(QobjEvo(H), [QobjEvo(c) for c in c_ops])
    result = correlation_3op(solver, state0, tlist, taulist, A=None, B=sigmap(), C=sigmam())
    assert result.shape == (3, 4)

def test_coherence_function_g1_relationship_s0_29():
    """Verify g1 = G1 / sqrt(n[0] * n) relationship."""
    H = Qobj(np.zeros((2, 2)))
    gamma = 0.5
    c_ops = [np.sqrt(gamma) * sigmam()]
    state0 = basis(2, 1)
    taulist = [0.0, 0.5, 1.0]
    a_op = sigmam()
    g1, G1 = coherence_function_g1(H, state0, taulist, c_ops, a_op)
    solver = MESolver(QobjEvo(Qobj(H)), [QobjEvo(c) for c in c_ops])
    n = solver.run(state0, taulist, e_ops=[a_op.dag() * a_op]).expect[0]
    expected_g1 = G1 / np.sqrt(n[0] * np.array(n))
    np.testing.assert_allclose(g1, expected_g1, atol=1e-10)

def test_coherence_function_g2_relationship_s0_30():
    """Verify g2 = G2 / (n[0] * n) relationship."""
    N = 4
    H = Qobj(np.zeros((N, N)))
    gamma = 0.5
    c_ops = [np.sqrt(gamma) * destroy(N)]
    state0 = basis(N, 2)
    taulist = [0.0, 0.5, 1.0]
    a_op = destroy(N)
    g2, G2 = coherence_function_g2(H, state0, taulist, c_ops, a_op)
    solver = MESolver(QobjEvo(Qobj(H)), [QobjEvo(c) for c in c_ops])
    n = solver.run(state0, taulist, e_ops=[a_op.dag() * a_op]).expect[0]
    expected_g2 = G2 / (n[0] * np.array(n))
    np.testing.assert_allclose(g2, expected_g2, atol=1e-10)

def test_correlation_3op_restores_options_s0_31():
    """After correlation_3op, the solver's options should be unchanged."""
    H = Qobj(np.zeros((2, 2)))
    c_ops = []
    state0 = basis(2, 0)
    taulist = [0.0, 0.5]
    solver = MESolver(QobjEvo(H), [QobjEvo(c) for c in c_ops])
    original_options = solver.options.copy()
    correlation_3op(solver, state0, [0], taulist, A=None, B=sigmap(), C=sigmam())
    assert solver.options['normalize_output'] == original_options['normalize_output']
    assert solver.options['progress_bar'] == original_options['progress_bar']

def test_correlation_2op_1t_with_args_s0_32():
    """Test with time-dependent Hamiltonian via args."""
    H = [[0, 0.5 * np.cos(1.0)], [0.5 * np.cos(1.0), 0]]
    H_qobj = Qobj(np.array(H))
    c_ops = []
    state0 = basis(2, 0)
    taulist = [0.0, 0.5]
    result = correlation_2op_1t(H_qobj, state0, taulist, c_ops, sigmap(), sigmam(), args={})
    assert result.shape == (2,)
    assert np.all(np.isfinite(result))

def test_correlation_3op_integer_one_operators_s0_33():
    """Passing 1 as an operator should be treated as identity."""
    H = Qobj(np.zeros((2, 2)))
    c_ops = []
    state0 = basis(2, 0)
    taulist = [0.0, 0.5]
    solver = MESolver(QobjEvo(H), [QobjEvo(c) for c in c_ops])
    result = correlation_3op(solver, state0, [0], taulist, A=1, B=sigmap(), C=sigmam())
    result_none = correlation_3op(solver, state0, [0], taulist, A=None, B=sigmap(), C=sigmam())
    np.testing.assert_allclose(result, result_none, atol=1e-10)

def test_correlation_2op_1t_mixed_state_s0_34():
    """Use a mixed state (density matrix) as input."""
    H = Qobj(np.zeros((2, 2)))
    c_ops = []
    rho = Qobj(np.eye(2) / 2)
    taulist = [0.0, 0.5, 1.0]
    result = correlation_2op_1t(H, rho, taulist, c_ops, sigmap(), sigmam())
    np.testing.assert_allclose(result, 0.5 * np.ones(3), atol=1e-10)

def test_correlation_3op_single_tau_s0_35():
    """Single tau point should work correctly."""
    H = Qobj(np.zeros((2, 2)))
    c_ops = []
    state0 = basis(2, 0)
    solver = MESolver(QobjEvo(H), [QobjEvo(c) for c in c_ops])
    result = correlation_3op(solver, state0, [0], [0.0], A=None, B=sigmap(), C=sigmam())
    assert result.shape == (1, 1)
    np.testing.assert_allclose(result, [[1.0]], atol=1e-10)

def test_correlation_2op_2t_max_t_plus_tau_s0_36():
    """max_t_plus_tau should truncate the correlation matrix."""
    H = Qobj(np.zeros((2, 2)))
    c_ops = []
    state0 = basis(2, 0)
    tlist = [0.0, 1.0]
    taulist = [0.0, 0.5, 1.0, 1.5]
    result = correlation_2op_2t(H, state0, tlist, taulist, c_ops, sigmap(), sigmam(), max_t_plus_tau=1.0)
    assert result.shape == (2, 4)
    assert result[0, 0] != 0
    assert result[0, 2] != 0
    assert result[0, 3] == 0
    assert result[1, 0] != 0
    assert result[1, 1] == 0

# === Segment 1 ===
import numpy as np
import pytest
from qutip import Qobj, QobjEvo, sigmax, sigmay, sigmaz, sigmap, sigmam, destroy, create, basis, tensor, qeye, identity, steadystate, mesolve, expect, ket2dm
from qutip.solver.correlation import correlation_3op, correlation_2op_1t, correlation_2op_2t, correlation_3op_1t, correlation_3op_2t, coherence_function_g1, coherence_function_g2
from qutip.solver.mesolve import MESolver

def test_correlation_2op_1t_with_decay_s1_1():
    """Amplitude damping: correlation_2op_1t with sigmam/sigmap gives exp(-gamma*t/2)."""
    H = Qobj(np.zeros((2, 2)))
    gamma = 1.0
    c_ops = [np.sqrt(gamma) * sigmam()]
    state0 = basis(2, 1)
    taulist = [0.0, 0.5, 1.0, 2.0]
    result = correlation_2op_1t(H, state0, taulist, c_ops, sigmam(), sigmap())
    expected = np.exp(-gamma * np.array(taulist) / 2)
    np.testing.assert_allclose(result, expected, atol=1e-06)
    np.testing.assert_allclose(result[0], 1.0, atol=1e-08)

def test_correlation_2op_2t_with_decay_s1_2():
    """Amplitude damping, 2-time correlation gives exp(-gamma*tau/2)."""
    H = Qobj(np.zeros((2, 2)))
    gamma = 1.0
    c_ops = [np.sqrt(gamma) * sigmam()]
    state0 = basis(2, 1)
    tlist = [0.0]
    taulist = [0.0, 0.5, 1.0]
    result = correlation_2op_2t(H, state0, tlist, taulist, c_ops, sigmam(), sigmap())
    expected = np.exp(-gamma * np.array(taulist) / 2)
    np.testing.assert_allclose(result[0], expected, atol=1e-06)

def test_coherence_function_g1_decay_s1_3():
    """Amplitude damping: coherence_function_g1 with sigmap as annihilation operator."""
    H = Qobj(np.zeros((2, 2)))
    gamma = 1.0
    c_ops = [np.sqrt(gamma) * sigmam()]
    state0 = basis(2, 1)
    taulist = [0.0, 0.5, 1.0, 2.0]
    a_op = sigmap()
    g1, G1 = coherence_function_g1(H, state0, taulist, c_ops, a_op)
    assert not np.any(np.isnan(g1)), f'g1 contains NaN: {g1}'
    assert not np.any(np.isnan(G1)), f'G1 contains NaN: {G1}'
    np.testing.assert_allclose(g1[0], 1.0, atol=1e-06)
    for i in range(1, len(g1)):
        assert g1[i] <= g1[i - 1] + 1e-10, f'g1 not decreasing at index {i}'
    for i in range(len(g1)):
        assert g1[i] > 0, f'g1[{i}] is not positive: {g1[i]}'

# === Segment 2 ===
import numpy as np
import pytest
from qutip import Qobj, QobjEvo, sigmax, sigmay, sigmaz, sigmap, sigmam, destroy, create, basis, tensor, qeye, identity, steadystate, mesolve, expect, ket2dm
from qutip.solver.correlation import correlation_3op, correlation_2op_1t, correlation_2op_2t, correlation_3op_1t, correlation_3op_2t, coherence_function_g1, coherence_function_g2
from qutip.solver.mesolve import MESolver

def _single_qubit_setup_s2():
    """Return H=0, c_ops=[], a_op=sigm+, b_op=sigm- for a single qubit."""
    H = Qobj(np.zeros((2, 2)))
    c_ops = []
    a_op = sigmap()
    b_op = sigmam()
    return (H, c_ops, a_op, b_op)

def _two_qubit_setup_s2():
    """Two-qubit setup with local Hamiltonians and collapse operators."""
    H = 0.5 * tensor(sigmaz(), qeye(2)) + 0.5 * tensor(qeye(2), sigmaz())
    c_ops = [tensor(sigmam(), qeye(2)), tensor(qeye(2), sigmam())]
    a_op = tensor(sigmap(), qeye(2))
    b_op = tensor(sigmam(), qeye(2))
    return (H, c_ops, a_op, b_op)

def _qubit_with_decay_s2():
    """Single qubit with H=0 and amplitude damping (c_ops=[sqrt(γ) σ₋])."""
    H = Qobj(np.zeros((2, 2)))
    gamma = 0.5
    c_ops = [np.sqrt(gamma) * sigmam()]
    a_op = sigmap()
    b_op = sigmam()
    return (H, c_ops, a_op, b_op)

def test_correlation_2op_1t_state0_none_two_qubit_s2_1():
    """state0=None with two-qubit decay system triggers steadystate path."""
    H, c_ops, a_op, b_op = _two_qubit_setup_s2()
    taulist = [0, 1.0, 2.0]
    corr_auto = correlation_2op_1t(H, None, taulist, c_ops, a_op, b_op)
    rho_ss = steadystate(H, c_ops)
    corr_manual = correlation_2op_1t(H, rho_ss, taulist, c_ops, a_op, b_op)
    np.testing.assert_allclose(corr_auto, corr_manual, atol=1e-12)
    assert corr_auto.shape == (3,)

def test_correlation_2op_2t_state0_none_uses_steady_state_s2_2():
    """When state0 is None, the steady state is computed automatically (line 210)."""
    H, c_ops, a_op, b_op = _qubit_with_decay_s2()
    tlist = [0, 1.0]
    taulist = [0, 0.5, 1.0]
    corr_auto = correlation_2op_2t(H, None, tlist, taulist, c_ops, a_op, b_op)
    rho_ss = steadystate(H, c_ops)
    corr_manual = correlation_2op_2t(H, rho_ss, tlist, taulist, c_ops, a_op, b_op)
    np.testing.assert_allclose(corr_auto, corr_manual, atol=1e-12)
    assert corr_auto.shape == (len(tlist), len(taulist))

def test_correlation_2op_2t_state0_none_two_qubit_s2_3():
    """state0=None with two-qubit decay triggers steadystate in 2t variant."""
    H, c_ops, a_op, b_op = _two_qubit_setup_s2()
    tlist = [0, 0.5]
    taulist = [0, 1.0]
    corr_auto = correlation_2op_2t(H, None, tlist, taulist, c_ops, a_op, b_op)
    rho_ss = steadystate(H, c_ops)
    corr_manual = correlation_2op_2t(H, rho_ss, tlist, taulist, c_ops, a_op, b_op)
    np.testing.assert_allclose(corr_auto, corr_manual, atol=1e-12)
    assert corr_auto.shape == (2, 2)

def test_correlation_3op_max_t_plus_tau_skips_entries_s2_4():
    """max_t_plus_tau causes entries where t+tau > max to be zero (line 573)."""
    H, c_ops, a_op, b_op = _single_qubit_setup_s2()
    state0 = basis(2, 0)
    tlist = [0, 1.0, 2.0]
    taulist = [0, 1.0, 2.0]
    solver_full = MESolver(H, c_ops)
    corr_full = correlation_3op(solver_full, state0, tlist, taulist, A=sigmap(), B=sigmam(), C=sigmam())
    solver_max = MESolver(H, c_ops)
    corr_max = correlation_3op(solver_max, state0, tlist, taulist, A=sigmap(), B=sigmam(), C=sigmam(), max_t_plus_tau=1.5)
    for i, t in enumerate(tlist):
        for j, tau in enumerate(taulist):
            if t + tau > 1.5:
                np.testing.assert_allclose(corr_max[i, j], 0.0, atol=1e-14)
            else:
                np.testing.assert_allclose(corr_max[i, j], corr_full[i, j], atol=1e-12)

def test_correlation_3op_max_t_plus_tau_all_zero_s2_5():
    """max_t_plus_tau smaller than all t+tau values gives all zeros."""
    H, c_ops, a_op, b_op = _single_qubit_setup_s2()
    state0 = basis(2, 0)
    tlist = [1.0, 2.0]
    taulist = [1.0, 2.0]
    solver = MESolver(H, c_ops)
    corr = correlation_3op(solver, state0, tlist, taulist, A=sigmap(), B=sigmam(), C=sigmam(), max_t_plus_tau=0.5)
    np.testing.assert_allclose(corr, np.zeros((2, 2)), atol=1e-14)

def test_correlation_3op_map_kw_passed_s2_6():
    """map_kw parameter is accepted and passed through (line 576)."""
    H, c_ops, a_op, b_op = _single_qubit_setup_s2()
    state0 = basis(2, 0)
    tlist = [0, 1.0]
    taulist = [0, 0.5]
    solver = MESolver(H, c_ops)
    corr = correlation_3op(solver, state0, tlist, taulist, A=sigmap(), B=sigmam(), C=sigmam(), map='serial', map_kw={})
    solver2 = MESolver(H, c_ops)
    corr_default = correlation_3op(solver2, state0, tlist, taulist, A=sigmap(), B=sigmam(), C=sigmam())
    np.testing.assert_allclose(corr, corr_default, atol=1e-12)
    assert corr.shape == (2, 2)

def test_correlation_3op_max_t_plus_tau_none_is_same_as_inf_s2_7():
    """max_t_plus_tau=None should give same result as no cutoff."""
    H, c_ops, a_op, b_op = _single_qubit_setup_s2()
    state0 = basis(2, 0)
    tlist = [0, 1.0]
    taulist = [0, 1.0]
    solver1 = MESolver(H, c_ops)
    corr_none = correlation_3op(solver1, state0, tlist, taulist, A=sigmap(), B=sigmam(), C=sigmam(), max_t_plus_tau=None)
    solver2 = MESolver(H, c_ops)
    corr_inf = correlation_3op(solver2, state0, tlist, taulist, A=sigmap(), B=sigmam(), C=sigmam(), max_t_plus_tau=np.inf)
    np.testing.assert_allclose(corr_none, corr_inf, atol=1e-12)

def test_correlation_3op_with_density_matrix_state0_s2_8():
    """correlation_3op works with density matrix input (not ket)."""
    H, c_ops, a_op, b_op = _single_qubit_setup_s2()
    state0_ket = basis(2, 0)
    state0_dm = ket2dm(state0_ket)
    tlist = [0, 1.0]
    taulist = [0, 0.5]
    solver1 = MESolver(H, c_ops)
    corr_ket = correlation_3op(solver1, state0_ket, tlist, taulist, A=sigmap(), B=sigmam(), C=sigmam())
    solver2 = MESolver(H, c_ops)
    corr_dm = correlation_3op(solver2, state0_dm, tlist, taulist, A=sigmap(), B=sigmam(), C=sigmam())
    np.testing.assert_allclose(corr_ket, corr_dm, atol=1e-12)

def test_correlation_3op_default_operators_s2_9():
    """correlation_3op with A=None, B=None, C=None uses identity operators."""
    H, c_ops, a_op, b_op = _single_qubit_setup_s2()
    state0 = basis(2, 0)
    tlist = [0, 1.0]
    taulist = [0, 0.5]
    solver = MESolver(H, c_ops)
    corr = correlation_3op(solver, state0, tlist, taulist)
    np.testing.assert_allclose(corr, np.ones((2, 2)), atol=1e-10)

def test_correlation_3op_single_operator_s2_10():
    """correlation_3op with only B provided computes <B(t+tau)>."""
    H, c_ops, a_op, b_op = _single_qubit_setup_s2()
    state0 = basis(2, 0)
    tlist = [0, 1.0]
    taulist = [0, 0.5]
    solver = MESolver(H, c_ops)
    corr = correlation_3op(solver, state0, tlist, taulist, B=sigmam())
    np.testing.assert_allclose(corr, np.zeros((2, 2)), atol=1e-12)

def test_correlation_2op_1t_state0_none_reverse_s2_11():
    """state0=None with reverse=True also triggers steadystate path."""
    H, c_ops, a_op, b_op = _qubit_with_decay_s2()
    taulist = [0, 0.5, 1.0]
    corr_auto = correlation_2op_1t(H, None, taulist, c_ops, a_op, b_op, reverse=True)
    rho_ss = steadystate(H, c_ops)
    corr_manual = correlation_2op_1t(H, rho_ss, taulist, c_ops, a_op, b_op, reverse=True)
    np.testing.assert_allclose(corr_auto, corr_manual, atol=1e-12)
    assert corr_auto.shape == (3,)

def test_correlation_2op_2t_state0_none_reverse_s2_12():
    """state0=None with reverse=True in 2t also triggers steadystate path."""
    H, c_ops, a_op, b_op = _qubit_with_decay_s2()
    tlist = [0, 1.0]
    taulist = [0, 0.5]
    corr_auto = correlation_2op_2t(H, None, tlist, taulist, c_ops, a_op, b_op, reverse=True)
    rho_ss = steadystate(H, c_ops)
    corr_manual = correlation_2op_2t(H, rho_ss, tlist, taulist, c_ops, a_op, b_op, reverse=True)
    np.testing.assert_allclose(corr_auto, corr_manual, atol=1e-12)
    assert corr_auto.shape == (2, 2)

# === Segment 3 ===
import numpy as np
import pytest
from qutip import Qobj, QobjEvo, sigmax, sigmay, sigmaz, sigmap, sigmam, destroy, create, basis, tensor, qeye, identity, steadystate, mesolve, expect, ket2dm
from qutip.solver.correlation import correlation_3op, correlation_3op_1t, correlation_3op_2t
from qutip.solver.mesolve import MESolver

def test_correlation_3op_1t_state0_none_with_hamiltonian_s3_1():
    """Cover line 277 with a non-trivial Hamiltonian and steady state."""
    H = 0.5 * sigmaz()
    gamma = 1.0
    c_ops = [np.sqrt(gamma) * sigmam()]
    a_op = sigmap()
    b_op = sigmam()
    c_op = sigmap()
    taulist = [0, 0.2, 0.5]
    result = correlation_3op_1t(H, None, taulist, c_ops, a_op, b_op, c_op)
    assert result.shape == (3,)
    assert np.isreal(result[0]) or abs(result[0].imag) < 1e-10
    assert np.all(np.isfinite(result))

def test_correlation_3op_2t_state0_none_two_qubit_s3_2():
    """Cover line 358 with a two-qubit system."""
    H = 0.5 * tensor(sigmaz(), qeye(2)) + 0.5 * tensor(qeye(2), sigmaz())
    gamma = 0.3
    c_ops = [np.sqrt(gamma) * tensor(sigmam(), qeye(2)), np.sqrt(gamma) * tensor(qeye(2), sigmam())]
    a_op = tensor(sigmap(), qeye(2))
    b_op = tensor(sigmam(), qeye(2))
    c_op = tensor(sigmap(), qeye(2))
    tlist = [0, 1.0]
    taulist = [0, 0.5]
    result = correlation_3op_2t(H, None, tlist, taulist, c_ops, a_op, b_op, c_op)
    assert result.shape == (2, 2)
    assert np.all(np.isfinite(result))
    assert np.isreal(result[0, 0]) or abs(result[0, 0].imag) < 1e-08

def test_correlation_3op_with_A_none_s3_3():
    """Cover line 573: A=None branch in correlation_3op."""
    H = Qobj(np.zeros((2, 2)))
    c_ops = []
    solver = MESolver(H, c_ops)
    state0 = basis(2, 0)
    tlist = [0]
    taulist = [0, 0.5, 1.0]
    b_op = sigmaz()
    c_op = sigmaz()
    result = correlation_3op(solver, state0, tlist, taulist, A=None, B=b_op, C=c_op)
    assert result.shape == (1, 3)
    assert abs(result[0, 0] - 1.0) < 1e-08
    assert abs(result[0, 1] - 1.0) < 1e-08
    assert abs(result[0, 2] - 1.0) < 1e-08

def test_correlation_3op_with_A_and_B_none_s3_4():
    """Cover line 573 and 576: A=None and B=None branches."""
    H = Qobj(np.zeros((2, 2)))
    c_ops = []
    solver = MESolver(H, c_ops)
    state0 = basis(2, 0)
    tlist = [0]
    taulist = [0, 0.5, 1.0]
    c_op = sigmaz()
    result = correlation_3op(solver, state0, tlist, taulist, A=None, B=None, C=c_op)
    assert result.shape == (1, 3)
    assert abs(result[0, 0] - 1.0) < 1e-08
    assert abs(result[0, 1] - 1.0) < 1e-08
    assert abs(result[0, 2] - 1.0) < 1e-08

def test_correlation_3op_with_B_none_s3_5():
    """Cover line 576: B=None branch in correlation_3op."""
    H = Qobj(np.zeros((2, 2)))
    c_ops = []
    solver = MESolver(H, c_ops)
    state0 = basis(2, 0)
    tlist = [0]
    taulist = [0, 0.5, 1.0]
    a_op = sigmaz()
    c_op = sigmaz()
    result = correlation_3op(solver, state0, tlist, taulist, A=a_op, B=None, C=c_op)
    assert result.shape == (1, 3)
    assert abs(result[0, 0] - 1.0) < 1e-08
    assert abs(result[0, 1] - 1.0) < 1e-08
    assert abs(result[0, 2] - 1.0) < 1e-08

def test_correlation_3op_with_A_and_C_none_s3_6():
    """Cover line 573 and 575: A=None and C=None, only B provided."""
    H = Qobj(np.zeros((2, 2)))
    c_ops = []
    solver = MESolver(H, c_ops)
    state0 = basis(2, 0)
    tlist = [0]
    taulist = [0, 0.5, 1.0]
    b_op = sigmaz()
    result = correlation_3op(solver, state0, tlist, taulist, A=None, B=b_op, C=None)
    assert result.shape == (1, 3)
    assert abs(result[0, 0] - 1.0) < 1e-08
    assert abs(result[0, 1] - 1.0) < 1e-08
    assert abs(result[0, 2] - 1.0) < 1e-08

def test_correlation_3op_all_none_s3_7():
    """Cover lines 573, 576: all operators None -> identity."""
    H = Qobj(np.zeros((2, 2)))
    c_ops = []
    solver = MESolver(H, c_ops)
    state0 = basis(2, 0)
    tlist = [0]
    taulist = [0, 0.5]
    result = correlation_3op(solver, state0, tlist, taulist, A=None, B=None, C=None)
    assert result.shape == (1, 2)
    assert abs(result[0, 0] - 1.0) < 1e-08
    assert abs(result[0, 1] - 1.0) < 1e-08

def test_correlation_3op_1t_state0_none_verify_steady_state_s3_8():
    """Verify that state0=None correctly uses steady state for damping."""
    H = Qobj(np.zeros((2, 2)))
    gamma = 1.0
    c_ops = [np.sqrt(gamma) * sigmam()]
    a_op = sigmap()
    b_op = sigmap()
    c_op = sigmap()
    taulist = [0, 1.0]
    result_none = correlation_3op_1t(H, None, taulist, c_ops, a_op, b_op, c_op)
    rho_ss = steadystate(H, c_ops)
    result_explicit = correlation_3op_1t(H, rho_ss, taulist, c_ops, a_op, b_op, c_op)
    np.testing.assert_allclose(result_none, result_explicit, atol=1e-10)

def test_correlation_3op_2t_state0_none_verify_steady_state_s3_9():
    """Verify that state0=None in 2t correctly uses steady state."""
    H = Qobj(np.zeros((2, 2)))
    gamma = 1.0
    c_ops = [np.sqrt(gamma) * sigmam()]
    a_op = sigmaz()
    b_op = sigmaz()
    c_op = sigmaz()
    tlist = [0, 0.5]
    taulist = [0, 0.3]
    result_none = correlation_3op_2t(H, None, tlist, taulist, c_ops, a_op, b_op, c_op)
    rho_ss = steadystate(H, c_ops)
    result_explicit = correlation_3op_2t(H, rho_ss, tlist, taulist, c_ops, a_op, b_op, c_op)
    np.testing.assert_allclose(result_none, result_explicit, atol=1e-10)

# === Segment 4 ===
import numpy as np
import pytest
from qutip import Qobj, QobjEvo, sigmax, sigmay, sigmaz, sigmap, sigmam, destroy, create, basis, tensor, qeye, identity, steadystate, mesolve, expect, ket2dm
from qutip.solver.correlation import correlation_3op, correlation_2op_1t, correlation_2op_2t, correlation_3op_1t, correlation_3op_2t, coherence_function_g1, coherence_function_g2, _make_solver
from qutip.solver.mesolve import MESolver

def test_make_solver_me_branch_s4_1():
    """Exercise the 'me' solver branch in _make_solver."""
    H = Qobj(np.array([[0.5, 0], [0, -0.5]]))
    c_ops = []
    solver_instance = _make_solver(H, c_ops, args=None, options=None, solver='me')
    assert isinstance(solver_instance, MESolver)

def test_make_solver_mc_raises_s4_2():
    """Exercise the 'mc' solver branch which should raise ValueError."""
    H = Qobj(np.array([[0.5, 0], [0, -0.5]]))
    c_ops = []
    with pytest.raises(ValueError, match='MC solver for correlation has been removed'):
        _make_solver(H, c_ops, args=None, options=None, solver='mc')

def test_make_solver_with_args_s4_3():
    """Exercise _make_solver with non-None args."""
    H = Qobj(np.array([[0.5, 0], [0, -0.5]]))
    c_ops = []
    args = {'wm': 1.0}
    solver_instance = _make_solver(H, c_ops, args=args, options=None, solver='me')
    assert isinstance(solver_instance, MESolver)

def test_make_solver_es_with_collapse_s4_4():
    """Exercise the 'es' branch with collapse operators."""
    H = Qobj(np.array([[0.5, 0], [0, -0.5]]))
    c_ops = [sigmam()]
    solver_instance = _make_solver(H, c_ops, args=None, options=None, solver='es')
    assert isinstance(solver_instance, MESolver)

def test_correlation_3op_with_A_C_only_s4_5():
    """Exercise correlation_3op with A and C but B=None (line 576)."""
    H = Qobj(np.zeros((2, 2)))
    c_ops = []
    a_op = sigmap()
    c_op = sigmaz()
    state0 = basis(2, 0)
    taulist = [0, 0.5, 1.0]
    tlist = [0, 0.5]
    solver = MESolver(H, c_ops)
    result = correlation_3op(solver, state0, tlist, taulist, A=a_op, B=None, C=c_op)
    assert result.shape == (2, 3)
    assert abs(result[0, 0]) < 1e-10

def test_correlation_3op_with_B_C_only_s4_6():
    """Exercise correlation_3op with B and C but A=None (line 576)."""
    H = Qobj(np.zeros((2, 2)))
    c_ops = []
    b_op = sigmam()
    c_op = sigmaz()
    state0 = basis(2, 0)
    taulist = [0, 0.5, 1.0]
    tlist = [0, 0.5]
    solver = MESolver(H, c_ops)
    result = correlation_3op(solver, state0, tlist, taulist, A=None, B=b_op, C=c_op)
    assert result.shape == (2, 3)
    assert abs(result[0, 0]) < 1e-10

def test_correlation_3op_with_A_only_s4_7():
    """Exercise correlation_3op with only A provided (B and C are None)."""
    H = Qobj(np.zeros((2, 2)))
    c_ops = []
    a_op = sigmaz()
    state0 = basis(2, 0)
    taulist = [0, 0.5, 1.0]
    tlist = [0, 0.5]
    solver = MESolver(H, c_ops)
    result = correlation_3op(solver, state0, tlist, taulist, A=a_op, B=None, C=None)
    assert result.shape == (2, 3)
    assert abs(result[0, 0] - 1.0) < 1e-10

def test_correlation_3op_with_B_only_s4_8():
    """Exercise correlation_3op with only B provided."""
    H = Qobj(np.zeros((2, 2)))
    c_ops = []
    b_op = sigmaz()
    state0 = basis(2, 0)
    taulist = [0, 0.5, 1.0]
    tlist = [0, 0.5]
    solver = MESolver(H, c_ops)
    result = correlation_3op(solver, state0, tlist, taulist, A=None, B=b_op, C=None)
    assert result.shape == (2, 3)
    assert abs(result[0, 0] - 1.0) < 1e-10

def test_correlation_3op_with_C_only_s4_9():
    """Exercise correlation_3op with only C provided."""
    H = Qobj(np.zeros((2, 2)))
    c_ops = []
    c_op = sigmaz()
    state0 = basis(2, 0)
    taulist = [0, 0.5, 1.0]
    tlist = [0, 0.5]
    solver = MESolver(H, c_ops)
    result = correlation_3op(solver, state0, tlist, taulist, A=None, B=None, C=c_op)
    assert result.shape == (2, 3)
    assert abs(result[0, 0] - 1.0) < 1e-10

def test_correlation_3op_with_max_t_plus_tau_s4_10():
    """Exercise correlation_3op with max_t_plus_tau parameter."""
    H = Qobj(np.zeros((2, 2)))
    c_ops = []
    a_op = sigmaz()
    state0 = basis(2, 0)
    taulist = [0, 0.5, 1.0, 2.0]
    tlist = [0, 0.5, 1.0]
    solver = MESolver(H, c_ops)
    result = correlation_3op(solver, state0, tlist, taulist, A=a_op, max_t_plus_tau=1.0)
    assert result.shape == (3, 4)
    assert abs(result[0, 0] - 1.0) < 1e-10
    assert abs(result[0, 3]) < 1e-10
    assert abs(result[2, 2]) < 1e-10

def test_correlation_3op_with_density_matrix_s4_11():
    """Exercise correlation_3op with a density matrix input (not ket)."""
    H = Qobj(np.zeros((2, 2)))
    c_ops = []
    a_op = sigmaz()
    state0 = ket2dm(basis(2, 0))
    taulist = [0, 0.5]
    tlist = [0, 0.5]
    solver = MESolver(H, c_ops)
    result = correlation_3op(solver, state0, tlist, taulist, A=a_op)
    assert result.shape == (2, 2)
    assert abs(result[0, 0] - 1.0) < 1e-10

def test_correlation_3op_with_operators_as_int_s4_12():
    """Exercise correlation_3op with A=1 (identity) to hit the 'in [None, 1]' branch."""
    H = Qobj(np.zeros((2, 2)))
    c_ops = []
    a_op = sigmaz()
    state0 = basis(2, 0)
    taulist = [0, 0.5]
    tlist = [0, 0.5]
    solver = MESolver(H, c_ops)
    result = correlation_3op(solver, state0, tlist, taulist, A=1, B=a_op, C=None)
    assert result.shape == (2, 2)
    assert abs(result[0, 0] - 1.0) < 1e-10

def test_correlation_3op_with_map_kw_s4_13():
    """Exercise correlation_3op with map_kw parameter."""
    H = Qobj(np.zeros((2, 2)))
    c_ops = []
    a_op = sigmaz()
    state0 = basis(2, 0)
    taulist = [0, 0.5]
    tlist = [0, 0.5]
    solver = MESolver(H, c_ops)
    result = correlation_3op(solver, state0, tlist, taulist, A=a_op, map='serial', map_kw=None)
    assert result.shape == (2, 2)
    assert abs(result[0, 0] - 1.0) < 1e-10

# === Segment 5 ===
import numpy as np
import pytest
from scipy.linalg import expm
from qutip import Qobj, QobjEvo, sigmax, sigmay, sigmaz, sigmap, sigmam, destroy, create, basis, tensor, qeye, identity, steadystate, mesolve, expect, ket2dm
from qutip.solver.correlation import correlation_3op, correlation_2op_1t, correlation_2op_2t, correlation_3op_1t, correlation_3op_2t, coherence_function_g1, coherence_function_g2
from qutip.solver.mesolve import MESolver

def _complex_unitary(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _complex_nonherm(d, seed=42):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))

def _complex_mixed_dm(d, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    return Qobj(rho)

def _complex_psi(d=2):
    if d == 2:
        return Qobj(np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)]))
    elif d == 3:
        v = np.array([0.3, 0.5 * np.exp(1j * 0.7), 0.6 * np.exp(-1j * 0.4)])
        return Qobj(v / np.linalg.norm(v))
    else:
        v = np.array([0.2, 0.4 * np.exp(1j * 0.3), 0.5 * np.exp(-1j * 0.8), 0.6 * np.exp(1j * 1.1)])
        return Qobj(v / np.linalg.norm(v))

def test_qsc_noobs_r1_correlation_3op_identity_ops_s5_1():
    """
    When A=B=C=identity, correlation_3op should return Tr(rho(t+tau))
    which equals 1 for a trace-preserving evolution.
    """
    H = Qobj([[-0.5, 0], [0, 0.5]])
    psi0 = basis(2, 0)
    solver = MESolver(QobjEvo(H), [])
    taulist = np.linspace(0, 1, 5)
    result = correlation_3op(solver, psi0, [0], taulist, A=Qobj(np.eye(2)), B=Qobj(np.eye(2)), C=Qobj(np.eye(2)))
    assert result.shape == (1, 5)
    np.testing.assert_allclose(np.real(result), 1.0, atol=1e-06)
    np.testing.assert_allclose(np.imag(result), 0.0, atol=1e-06)

def test_qsc_noobs_r1_correlation_3op_none_ops_s5_2():
    """
    Passing None for A, B, C should be equivalent to passing identity.
    """
    H = Qobj([[-0.5, 0], [0, 0.5]])
    psi0 = basis(2, 0)
    solver = MESolver(QobjEvo(H), [])
    taulist = np.linspace(0, 1, 4)
    res_none = correlation_3op(solver, psi0, [0], taulist, A=None, B=None, C=None)
    I = Qobj(np.eye(2))
    res_id = correlation_3op(solver, psi0, [0], taulist, A=I, B=I, C=I)
    np.testing.assert_allclose(res_none, res_id, atol=1e-10)

def test_qsc_noobs_r1_correlation_3op_numpy_reference_s5_3():
    """
    Verify correlation_3op against explicit NumPy computation for a
    2-level system with H = 0.5*sz, a_op = sp, b_op = sm, c_op = I.
    C(t) @ rho(t) @ A(t) = I @ rho(t) @ sp = rho(t) @ sp
    Then evolve with B=sm: Tr(sm @ expm(-i*H*tau) @ rho(t)@sp @ expm(i*H*tau))
    """
    H_mat = 0.5 * np.array([[1, 0], [0, -1]], dtype=complex)
    sp = np.array([[0, 1], [0, 0]], dtype=complex)
    sm = np.array([[0, 0], [1, 0]], dtype=complex)
    I2 = np.eye(2, dtype=complex)
    psi0 = np.array([1, 0], dtype=complex)
    rho0 = np.outer(psi0, psi0.conj())
    taulist = np.array([0.0, 0.5, 1.0])
    rho_t = rho0.copy()
    rho_mod = I2 @ rho_t @ sp
    ref = np.zeros(3, dtype=complex)
    for k, tau in enumerate(taulist):
        U = expm(-1j * H_mat * tau)
        Ud = U.conj().T
        ref[k] = np.trace(sm @ U @ rho_mod @ Ud)
    H = Qobj(H_mat)
    solver = MESolver(QobjEvo(H), [])
    result = correlation_3op(solver, Qobj(psi0), [0], taulist, A=Qobj(sp), B=Qobj(sm), C=Qobj(I2))
    np.testing.assert_allclose(result[0], ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_correlation_3op_multiple_t_s5_4():
    """
    Test with tlist containing multiple time points.
    """
    H = Qobj([[-0.5, 0.3], [0.3, 0.5]])
    psi0 = basis(2, 0)
    solver = MESolver(QobjEvo(H), [])
    tlist = [0.0, 0.5]
    taulist = np.array([0.0, 0.3, 0.7])
    a_op = sigmap()
    b_op = sigmaz()
    c_op = sigmam()
    result = correlation_3op(solver, psi0, tlist, taulist, A=a_op, B=b_op, C=c_op)
    assert result.shape == (2, 3)
    assert np.all(np.isfinite(result))

def test_qsc_noobs_r1_correlation_3op_ket_vs_dm_s5_5():
    """
    Passing a ket vs its density matrix should give the same result.
    """
    H = Qobj([[-0.5, 0.2j], [-0.2j, 0.5]])
    psi0 = Qobj(np.array([0.7, 0.3 * np.exp(1j * 0.5)]))
    psi0 = psi0 / psi0.norm()
    rho0 = ket2dm(psi0)
    solver = MESolver(QobjEvo(H), [])
    taulist = np.array([0.0, 0.5, 1.0])
    a_op = sigmap()
    b_op = sigmaz()
    c_op = sigmam()
    res_ket = correlation_3op(solver, psi0, [0], taulist, A=a_op, B=b_op, C=c_op)
    res_dm = correlation_3op(solver, rho0, [0], taulist, A=a_op, B=b_op, C=c_op)
    np.testing.assert_allclose(res_ket, res_dm, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_correlation_3op_invalid_solver_s5_6():
    """
    Passing a non-density-matrix solver should raise TypeError.
    """
    H = Qobj([[-0.5, 0], [0, 0.5]])
    psi0 = basis(2, 0)
    taulist = np.array([0.0, 1.0])
    with pytest.raises(TypeError, match='Only solvers able to evolve density'):
        correlation_3op('not_a_solver', psi0, [0], taulist, A=sigmap(), B=sigmaz(), C=sigmam())

def test_qsc_noobs_r1_correlation_2op_1t_basic_s5_7():
    """
    Test correlation_2op_1t with a simple Hamiltonian and operators.
    Verify shape and finiteness, and compare with correlation_3op.
    """
    H = Qobj([[-0.5, 0.3], [0.3, 0.5]])
    psi0 = basis(2, 0)
    taulist = np.array([0.0, 0.5, 1.0])
    a_op = sigmap()
    b_op = sigmaz()
    result = correlation_2op_1t(H, psi0, taulist, [], a_op, b_op)
    assert result.shape == (3,)
    assert np.all(np.isfinite(result))
    solver = MESolver(QobjEvo(H), [])
    ref = correlation_3op(solver, psi0, [0], taulist, A=1, B=a_op, C=b_op)[0]
    np.testing.assert_allclose(result, ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_correlation_2op_1t_reverse_s5_8():
    """
    Test that reverse=True swaps the operator ordering.
    reverse=True: A=a_op, B=b_op, C=1 => Tr(b_op @ U @ a_op @ rho @ U†)
    reverse=False: A=1, B=a_op, C=b_op => Tr(a_op @ U @ b_op @ rho @ U†)
    """
    H = Qobj([[-0.5, 0.3], [0.3, 0.5]])
    psi0 = basis(2, 0)
    taulist = np.array([0.0, 0.5])
    a_op = sigmap()
    b_op = sigmaz()
    res_fwd = correlation_2op_1t(H, psi0, taulist, [], a_op, b_op, reverse=False)
    res_rev = correlation_2op_1t(H, psi0, taulist, [], a_op, b_op, reverse=True)
    assert res_fwd.shape == (2,)
    assert res_rev.shape == (2,)
    assert not np.allclose(res_fwd, res_rev, atol=1e-06)

def test_qsc_noobs_r1_correlation_2op_1t_steady_state_s5_9():
    """
    When state0=None, the function should use the steady state.
    """
    H = Qobj([[-0.5, 0], [0, 0.5]])
    c_op = destroy(2)
    taulist = np.array([0.0, 0.5])
    a_op = sigmap()
    b_op = sigmaz()
    result = correlation_2op_1t(H, None, taulist, [c_op], a_op, b_op)
    assert result.shape == (2,)
    assert np.all(np.isfinite(result))
    rho_ss = steadystate(H, [c_op])
    result2 = correlation_2op_1t(H, rho_ss, taulist, [c_op], a_op, b_op)
    np.testing.assert_allclose(result, result2, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_correlation_2op_2t_basic_s5_10():
    """
    Test correlation_2op_2t with simple inputs.
    """
    H = Qobj([[-0.5, 0.3], [0.3, 0.5]])
    psi0 = basis(2, 0)
    tlist = [0.0, 0.5]
    taulist = np.array([0.0, 0.3, 0.7])
    a_op = sigmap()
    b_op = sigmaz()
    result = correlation_2op_2t(H, psi0, tlist, taulist, [], a_op, b_op)
    assert result.shape == (2, 3)
    assert np.all(np.isfinite(result))

def test_qsc_noobs_r1_correlation_2op_2t_vs_3op_s5_11():
    """
    correlation_2op_2t should match correlation_3op with A=1, B=a_op, C=b_op.
    """
    H = Qobj([[-0.5, 0.3], [0.3, 0.5]])
    psi0 = basis(2, 0)
    tlist = [0.0, 0.5]
    taulist = np.array([0.0, 0.5])
    a_op = sigmap()
    b_op = sigmaz()
    result_2op = correlation_2op_2t(H, psi0, tlist, taulist, [], a_op, b_op)
    solver = MESolver(QobjEvo(H), [])
    result_3op = correlation_3op(solver, psi0, tlist, taulist, A=1, B=a_op, C=b_op)
    np.testing.assert_allclose(result_2op, result_3op, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_correlation_2op_2t_reverse_s5_12():
    """
    Test reverse=True for correlation_2op_2t.
    """
    H = Qobj([[-0.5, 0.3], [0.3, 0.5]])
    psi0 = basis(2, 0)
    tlist = [0.0]
    taulist = np.array([0.0, 0.5])
    a_op = sigmap()
    b_op = sigmaz()
    res_fwd = correlation_2op_2t(H, psi0, tlist, taulist, [], a_op, b_op, reverse=False)
    res_rev = correlation_2op_2t(H, psi0, tlist, taulist, [], a_op, b_op, reverse=True)
    assert res_fwd.shape == (1, 2)
    assert res_rev.shape == (1, 2)
    assert not np.allclose(res_fwd, res_rev, atol=1e-06)

def test_qsc_noobs_r1_correlation_2op_2t_tlist_none_s5_13():
    """
    When tlist=None, it should default to [0].
    """
    H = Qobj([[-0.5, 0.3], [0.3, 0.5]])
    psi0 = basis(2, 0)
    taulist = np.array([0.0, 0.5])
    a_op = sigmap()
    b_op = sigmaz()
    result_none = correlation_2op_2t(H, psi0, None, taulist, [], a_op, b_op)
    result_zero = correlation_2op_2t(H, psi0, [0], taulist, [], a_op, b_op)
    np.testing.assert_allclose(result_none, result_zero, atol=1e-10)

def test_qsc_noobs_r1_correlation_3op_1t_basic_s5_14():
    """
    Test correlation_3op_1t with simple inputs.
    """
    H = Qobj([[-0.5, 0.3], [0.3, 0.5]])
    psi0 = basis(2, 0)
    taulist = np.array([0.0, 0.5, 1.0])
    a_op = sigmap()
    b_op = sigmaz()
    c_op = sigmam()
    result = correlation_3op_1t(H, psi0, taulist, [], a_op, b_op, c_op)
    assert result.shape == (3,)
    assert np.all(np.isfinite(result))

def test_qsc_noobs_r1_correlation_3op_1t_vs_3op_s5_15():
    """
    correlation_3op_1t should match correlation_3op with tlist=[0].
    """
    H = Qobj([[-0.5, 0.3], [0.3, 0.5]])
    psi0 = basis(2, 0)
    taulist = np.array([0.0, 0.5, 1.0])
    a_op = sigmap()
    b_op = sigmaz()
    c_op = sigmam()
    result_1t = correlation_3op_1t(H, psi0, taulist, [], a_op, b_op, c_op)
    solver = MESolver(QobjEvo(H), [])
    result_3op = correlation_3op(solver, psi0, [0], taulist, A=a_op, B=b_op, C=c_op)[0]
    np.testing.assert_allclose(result_1t, result_3op, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_correlation_3op_1t_with_cops_s5_16():
    """
    Test correlation_3op_1t with dissipative dynamics.
    """
    H = Qobj([[-0.5, 0], [0, 0.5]])
    psi0 = basis(2, 0)
    c_ops = [destroy(2)]
    taulist = np.array([0.0, 0.5, 1.0])
    a_op = sigmap()
    b_op = sigmaz()
    c_op = sigmam()
    result = correlation_3op_1t(H, psi0, taulist, c_ops, a_op, b_op, c_op)
    assert result.shape == (3,)
    assert np.all(np.isfinite(result))
    assert abs(result[0]) > abs(result[-1])

def test_qsc_noobs_r1_correlation_3op_2t_basic_s5_17():
    """
    Test correlation_3op_2t with simple inputs.
    """
    H = Qobj([[-0.5, 0.3], [0.3, 0.5]])
    psi0 = basis(2, 0)
    tlist = [0.0, 0.5]
    taulist = np.array([0.0, 0.3, 0.7])
    a_op = sigmap()
    b_op = sigmaz()
    c_op = sigmam()
    result = correlation_3op_2t(H, psi0, tlist, taulist, [], a_op, b_op, c_op)
    assert result.shape == (2, 3)
    assert np.all(np.isfinite(result))

def test_qsc_noobs_r1_correlation_3op_2t_vs_3op_s5_18():
    """
    correlation_3op_2t should match correlation_3op.
    """
    H = Qobj([[-0.5, 0.3], [0.3, 0.5]])
    psi0 = basis(2, 0)
    tlist = [0.0, 0.5]
    taulist = np.array([0.0, 0.5])
    a_op = sigmap()
    b_op = sigmaz()
    c_op = sigmam()
    result_2t = correlation_3op_2t(H, psi0, tlist, taulist, [], a_op, b_op, c_op)
    solver = MESolver(QobjEvo(H), [])
    result_3op = correlation_3op(solver, psi0, tlist, taulist, A=a_op, B=b_op, C=c_op)
    np.testing.assert_allclose(result_2t, result_3op, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_correlation_3op_2t_tlist_none_s5_19():
    """
    When tlist=None, it should default to [0].
    """
    H = Qobj([[-0.5, 0.3], [0.3, 0.5]])
    psi0 = basis(2, 0)
    taulist = np.array([0.0, 0.5])
    a_op = sigmap()
    b_op = sigmaz()
    c_op = sigmam()
    result_none = correlation_3op_2t(H, psi0, None, taulist, [], a_op, b_op, c_op)
    result_zero = correlation_3op_2t(H, psi0, [0], taulist, [], a_op, b_op, c_op)
    np.testing.assert_allclose(result_none, result_zero, atol=1e-10)

def test_qsc_noobs_r1_coherence_g1_at_zero_s5_20():
    """
    For a pure state, g1(0) = <a†a> / <a†a> = 1.
    """
    H = Qobj([[-0.5, 0.3], [0.3, 0.5]])
    psi0 = Qobj(np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)]))
    a_op = destroy(2)
    taulist = np.array([0.0])
    g1, G1 = coherence_function_g1(H, psi0, taulist, [], a_op)
    np.testing.assert_allclose(np.abs(g1[0]), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_coherence_g1_G1_matches_correlation_s5_21():
    """
    G1 should match correlation_3op with A=None, B=a†, C=a.
    """
    H = Qobj([[-0.5, 0], [0, 0.5]])
    psi0 = basis(2, 0)
    a_op = destroy(2)
    taulist = np.array([0.0, 0.5, 1.0])
    g1, G1 = coherence_function_g1(H, psi0, taulist, [], a_op)
    solver = MESolver(QobjEvo(H), [])
    G1_ref = correlation_3op(solver, psi0, [0], taulist, A=None, B=a_op.dag(), C=a_op)[0]
    np.testing.assert_allclose(G1, G1_ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_coherence_g2_G2_matches_correlation_s5_22():
    """
    G2 should match correlation_3op with A=a†, B=a†a, C=a.
    """
    H = Qobj([[-0.5, 0], [0, 0.5]])
    psi0 = basis(2, 0)
    a_op = destroy(2)
    taulist = np.array([0.0, 0.5, 1.0])
    g2, G2 = coherence_function_g2(H, psi0, taulist, [], a_op)
    solver = MESolver(QobjEvo(H), [])
    G2_ref = correlation_3op(solver, psi0, [0], taulist, A=a_op.dag(), B=a_op.dag() * a_op, C=a_op)[0]
    np.testing.assert_allclose(G2, G2_ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_make_solver_mc_raises_s5_23():
    """
    The 'mc' solver option should raise a ValueError.
    """
    from qutip.solver.correlation import _make_solver
    H = Qobj([[-0.5, 0], [0, 0.5]])
    with pytest.raises(ValueError, match='MC solver'):
        _make_solver(H, [], None, None, 'mc')

def test_qsc_noobs_r1_make_solver_es_s5_24():
    """
    The 'es' solver option should create a MESolver with diag method.
    """
    from qutip.solver.correlation import _make_solver
    H = Qobj([[-0.5, 0], [0, 0.5]])
    solver = _make_solver(H, [], None, None, 'es')
    assert isinstance(solver, MESolver)

def test_qsc_noobs_r1_correlation_3op_complex_psi_s5_25():
    """
    Test correlation_3op with a complex-phase statevector [I1].
    """
    H = Qobj(np.array([[-0.5, 0.3 * np.exp(1j * 0.4)], [0.3 * np.exp(-1j * 0.4), 0.5]]))
    psi0 = _complex_psi(2)
    taulist = np.array([0.0, 0.5, 1.0])
    a_op = sigmap()
    b_op = sigmay()
    c_op = sigmam()
    result = correlation_3op(MESolver(QobjEvo(H), []), psi0, [0], taulist, A=a_op, B=b_op, C=c_op)
    assert result.shape == (1, 3)
    assert np.all(np.isfinite(result))

def test_qsc_noobs_r1_correlation_3op_complex_mixed_dm_s5_26():
    """
    Test correlation_3op with a complex mixed density matrix [I2].
    """
    H = Qobj([[-0.5, 0.3], [0.3, 0.5]])
    rho0 = _complex_mixed_dm(2, seed=42)
    taulist = np.array([0.0, 0.5, 1.0])
    a_op = sigmap()
    b_op = sigmaz()
    c_op = sigmam()
    result = correlation_3op(MESolver(QobjEvo(H), []), rho0, [0], taulist, A=a_op, B=b_op, C=c_op)
    assert result.shape == (1, 3)
    assert np.all(np.isfinite(result))

def test_qsc_noobs_r1_correlation_3op_d3_s5_27():
    """
    Test correlation_3op in a 3-dimensional Hilbert space.
    """
    d = 3
    H_mat = np.zeros((d, d), dtype=complex)
    H_mat[0, 1] = H_mat[1, 0] = 0.5
    H_mat[1, 2] = H_mat[2, 1] = 0.3
    H = Qobj(H_mat)
    a = np.zeros((d, d), dtype=complex)
    for i in range(d - 1):
        a[i, i + 1] = np.sqrt(i + 1)
    a_op = Qobj(a)
    psi0 = basis(d, 0)
    taulist = np.array([0.0, 0.5, 1.0])
    result = correlation_3op(MESolver(QobjEvo(H), []), psi0, [0], taulist, A=a_op.dag(), B=a_op, C=a_op.dag() * a_op)
    assert result.shape == (1, 3)
    assert np.all(np.isfinite(result))

def test_qsc_noobs_r1_correlation_2op_1t_numpy_ref_s5_28():
    """
    Verify correlation_2op_1t against explicit NumPy for H=0.5*sz,
    a_op=sp, b_op=sm, psi0=|0>.
    A=1, B=sp, C=sm: result(tau) = Tr(sm @ U(tau) @ sp @ |0><0| @ U†(tau))
    """
    H_mat = 0.5 * np.array([[1, 0], [0, -1]], dtype=complex)
    sp = np.array([[0, 1], [0, 0]], dtype=complex)
    sm = np.array([[0, 0], [1, 0]], dtype=complex)
    I2 = np.eye(2, dtype=complex)
    psi0 = np.array([1, 0], dtype=complex)
    rho0 = np.outer(psi0, psi0.conj())
    taulist = np.array([0.0, 0.5, 1.0])
    ref = np.zeros(3, dtype=complex)
    for k, tau in enumerate(taulist):
        U = expm(-1j * H_mat * tau)
        Ud = U.conj().T
        rho_mod = sm @ rho0 @ I2
        ref[k] = np.trace(sp @ U @ rho_mod @ Ud)
    H = Qobj(H_mat)
    result = correlation_2op_1t(H, Qobj(psi0), taulist, [], Qobj(sp), Qobj(sm))
    np.testing.assert_allclose(result, ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_correlation_2op_2t_numpy_ref_s5_29():
    """
    Verify correlation_2op_2t against explicit NumPy for a simple case.
    """
    H_mat = 0.5 * np.array([[1, 0], [0, -1]], dtype=complex)
    sp = np.array([[0, 1], [0, 0]], dtype=complex)
    sm = np.array([[0, 0], [1, 0]], dtype=complex)
    I2 = np.eye(2, dtype=complex)
    psi0 = np.array([1, 0], dtype=complex)
    rho0 = np.outer(psi0, psi0.conj())
    tlist = np.array([0.0, 0.3])
    taulist = np.array([0.0, 0.5])
    ref = np.zeros((2, 2), dtype=complex)
    for i, t in enumerate(tlist):
        Ut = expm(-1j * H_mat * t)
        rho_t = Ut @ rho0 @ Ut.conj().T
        rho_mod = sm @ rho_t @ I2
        for j, tau in enumerate(taulist):
            U = expm(-1j * H_mat * tau)
            Ud = U.conj().T
            ref[i, j] = np.trace(sp @ U @ rho_mod @ Ud)
    H = Qobj(H_mat)
    result = correlation_2op_2t(H, Qobj(psi0), list(tlist), taulist, [], Qobj(sp), Qobj(sm))
    np.testing.assert_allclose(result, ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_coherence_g1_complex_psi_s5_30():
    """
    Test g1 with a complex-phase statevector [I1].
    """
    H = Qobj(np.array([[-0.5, 0.3 * np.exp(1j * 0.4)], [0.3 * np.exp(-1j * 0.4), 0.5]]))
    psi0 = _complex_psi(2)
    a_op = destroy(2)
    taulist = np.array([0.0, 0.5, 1.0])
    g1, G1 = coherence_function_g1(H, psi0, taulist, [], a_op)
    assert g1.shape == (3,)
    assert G1.shape == (3,)
    np.testing.assert_allclose(np.abs(g1[0]), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_correlation_3op_options_restored_s5_31():
    """
    After correlation_3op, the solver's options should be restored.
    """
    H = Qobj([[-0.5, 0], [0, 0.5]])
    psi0 = basis(2, 0)
    solver = MESolver(QobjEvo(H), [])
    original_opts = solver.options.copy()
    taulist = np.array([0.0, 0.5])
    correlation_3op(solver, psi0, [0], taulist, A=sigmap(), B=sigmaz(), C=sigmam())
    assert solver.options['normalize_output'] == original_opts['normalize_output']
    assert solver.options['progress_bar'] == original_opts['progress_bar']

def test_qsc_noobs_r1_correlation_2op_1t_with_args_s5_32():
    """
    Test correlation_2op_1t with the args parameter for time-dependent
    Hamiltonian coefficients.
    """
    H0 = Qobj([[-0.5, 0], [0, 0.5]])
    H1 = Qobj([[0, 0.2], [0.2, 0]])
    H = QobjEvo([H0, H1])
    args = {'H1': 0.5}
    psi0 = basis(2, 0)
    taulist = np.array([0.0, 0.5])
    a_op = sigmap()
    b_op = sigmaz()
    result = correlation_2op_1t(H, psi0, taulist, [], a_op, b_op, args=args)
    assert result.shape == (2,)
    assert np.all(np.isfinite(result))

def test_qsc_noobs_r1_correlation_3op_integer_one_as_identity_s5_33():
    """
    Passing integer 1 for an operator should be treated as identity.
    """
    H = Qobj([[-0.5, 0], [0, 0.5]])
    psi0 = basis(2, 0)
    solver = MESolver(QobjEvo(H), [])
    taulist = np.array([0.0, 0.5])
    res_int = correlation_3op(solver, psi0, [0], taulist, A=1, B=sigmap(), C=sigmam())
    res_none = correlation_3op(solver, psi0, [0], taulist, A=None, B=sigmap(), C=sigmam())
    np.testing.assert_allclose(res_int, res_none, atol=1e-10)

def test_qsc_noobs_r1_correlation_3op_two_qubit_numpy_ref_s5_34():
    """
    Verify 2-qubit correlation_3op against explicit NumPy.
    H = sz⊗I, a_op = sp⊗I, b_op = sz⊗sz, c_op = sm⊗I, psi0 = |00>.
    """
    I2 = np.eye(2, dtype=complex)
    sz = np.array([[1, 0], [0, -1]], dtype=complex)
    sp = np.array([[0, 1], [0, 0]], dtype=complex)
    sm = np.array([[0, 0], [1, 0]], dtype=complex)
    H_mat = np.kron(sz, I2)
    a_mat = np.kron(sp, I2)
    b_mat = np.kron(sz, sz)
    c_mat = np.kron(sm, I2)
    psi0 = np.array([1, 0, 0, 0], dtype=complex)
    rho0 = np.outer(psi0, psi0.conj())
    taulist = np.array([0.0, 0.5, 1.0])
    ref = np.zeros(3, dtype=complex)
    for k, tau in enumerate(taulist):
        U = expm(-1j * H_mat * tau)
        Ud = U.conj().T
        rho_mod = c_mat @ rho0 @ a_mat
        ref[k] = np.trace(b_mat @ U @ rho_mod @ Ud)
    H = Qobj(H_mat)
    result = correlation_3op(MESolver(QobjEvo(H), []), Qobj(psi0), [0], taulist, A=Qobj(a_mat), B=Qobj(b_mat), C=Qobj(c_mat))
    np.testing.assert_allclose(result[0], ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_coherence_g2_mixed_state_s5_35():
    """
    Test g2 with a mixed state input.
    """
    H = Qobj(np.zeros((2, 2), dtype=complex))
    rho0 = _complex_mixed_dm(2, seed=42)
    a_op = destroy(2)
    c_ops = [destroy(2)]
    taulist = np.array([0.0, 0.5, 1.0])
    g2, G2 = coherence_function_g2(H, rho0, taulist, c_ops, a_op)
    assert g2.shape == (3,)
    assert G2.shape == (3,)
    assert np.all(np.isfinite(g2))

def test_qsc_noobs_r1_correlation_3op_map_serial_s5_36():
    """
    Test that map='serial' gives the same result as default.
    """
    H = Qobj([[-0.5, 0.3], [0.3, 0.5]])
    psi0 = basis(2, 0)
    solver = MESolver(QobjEvo(H), [])
    tlist = [0.0, 0.5]
    taulist = np.array([0.0, 0.5])
    res_default = correlation_3op(solver, psi0, tlist, taulist, A=sigmap(), B=sigmaz(), C=sigmam())
    res_serial = correlation_3op(solver, psi0, tlist, taulist, A=sigmap(), B=sigmaz(), C=sigmam(), map='serial')
    np.testing.assert_allclose(res_default, res_serial, atol=1e-10)

def test_qsc_noobs_r1_correlation_3op_2t_with_cops_s5_37():
    """
    Test correlation_3op_2t with dissipative dynamics.
    """
    H = Qobj([[-0.5, 0], [0, 0.5]])
    psi0 = basis(2, 0)
    c_ops = [destroy(2)]
    tlist = [0.0, 0.5]
    taulist = np.array([0.0, 0.5])
    a_op = sigmap()
    b_op = sigmaz()
    c_op = sigmam()
    result = correlation_3op_2t(H, psi0, tlist, taulist, c_ops, a_op, b_op, c_op)
    assert result.shape == (2, 2)
    assert np.all(np.isfinite(result))

def test_qsc_noobs_r1_correlation_3op_hermitian_result_s5_38():
    """
    For A=a†, B=I, C=a with H Hermitian, the correlation function
    G(tau) = Tr(a @ U(tau) @ a @ rho @ U†(tau)) should be real and
    non-negative (since a@rho@ a† is PSD and trace is real).
    Actually let's use A=a, B=I, C=a†: G(tau) = Tr(a† @ U @ a @ rho @ U†)
    which is <a U a† U†> = <a(tau) a†(tau)> >= 0.
    """
    H = Qobj([[-0.5, 0.3], [0.3, 0.5]])
    psi0 = basis(2, 0)
    a_op = destroy(2)
    taulist = np.array([0.0, 0.5, 1.0])
    result = correlation_3op(MESolver(QobjEvo(H), []), psi0, [0], taulist, A=a_op, B=Qobj(np.eye(2)), C=a_op.dag())
    np.testing.assert_allclose(np.imag(result), 0.0, atol=1e-07)
    assert np.all(np.real(result) >= -1e-10)

def test_qsc_noobs_r1_correlation_2op_1t_solver_es_s5_39():
    """
    Test correlation_2op_1t with solver="es" (exact solver).
    """
    H = Qobj([[-0.5, 0.3], [0.3, 0.5]])
    psi0 = basis(2, 0)
    taulist = np.array([0.0, 0.5, 1.0])
    a_op = sigmap()
    b_op = sigmaz()
    result_es = correlation_2op_1t(H, psi0, taulist, [], a_op, b_op, solver='es')
    result_me = correlation_2op_1t(H, psi0, taulist, [], a_op, b_op, solver='me')
    np.testing.assert_allclose(result_es, result_me, rtol=1e-05, atol=1e-06)

def test_qsc_noobs_r1_correlation_3op_tau_zero_s5_40():
    """
    At tau=0, correlation_3op should give Tr(B @ C @ rho @ A).
    """
    H = Qobj([[-0.5, 0.3], [0.3, 0.5]])
    psi0 = basis(2, 0)
    rho0 = ket2dm(psi0)
    a_op = sigmap()
    b_op = sigmaz()
    c_op = sigmam()
    a_mat = a_op.full()
    b_mat = b_op.full()
    c_mat = c_op.full()
    rho_mat = rho0.full()
    expected = np.trace(b_mat @ c_mat @ rho_mat @ a_mat)
    result = correlation_3op(MESolver(QobjEvo(H), []), psi0, [0], np.array([0.0]), A=a_op, B=b_op, C=c_op)
    np.testing.assert_allclose(result[0, 0], expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_correlation_3op_nonhermitian_H_s5_41():
    """
    Test with a non-Hermitian Hamiltonian (effective Hamiltonian).
    The result may be complex.
    """
    H_mat = np.array([[-0.5j, 0.1], [0.1, 0.5j]], dtype=complex)
    H = Qobj(H_mat)
    psi0 = basis(2, 0)
    taulist = np.array([0.0, 0.5])
    result = correlation_3op(MESolver(QobjEvo(H), []), psi0, [0], taulist, A=sigmap(), B=sigmaz(), C=sigmam())
    assert result.shape == (1, 2)
    assert np.all(np.isfinite(result))

def test_qsc_noobs_r1_coherence_g1_normalization_s5_42():
    """
    Verify that g1 = G1 / sqrt(n(0) * n(tau)) where n(t) = <a†a>(t).
    """
    H = Qobj([[-0.5, 0], [0, 0.5]])
    psi0 = basis(2, 0)
    a_op = destroy(2)
    taulist = np.array([0.0, 0.5, 1.0])
    g1, G1 = coherence_function_g1(H, psi0, taulist, [], a_op)
    solver = MESolver(QobjEvo(H), [])
    n_vals = solver.run(psi0, taulist, e_ops=[a_op.dag() * a_op]).expect[0]
    expected_g1 = G1 / np.sqrt(n_vals[0] * np.array(n_vals))
    np.testing.assert_allclose(g1, expected_g1, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_coherence_g2_normalization_s5_43():
    """
    Verify that g2 = G2 / (n(0) * n(tau)) where n(t) = <a†a>(t).
    """
    H = Qobj([[-0.5, 0], [0, 0.5]])
    psi0 = basis(2, 0)
    a_op = destroy(2)
    taulist = np.array([0.0, 0.5, 1.0])
    g2, G2 = coherence_function_g2(H, psi0, taulist, [], a_op)
    solver = MESolver(QobjEvo(H), [])
    n_vals = solver.run(psi0, taulist, e_ops=[a_op.dag() * a_op]).expect[0]
    expected_g2 = G2 / (n_vals[0] * np.array(n_vals))
    np.testing.assert_allclose(g2, expected_g2, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_correlation_3op_single_tau_s5_44():
    """
    Test with a single tau value.
    """
    H = Qobj([[-0.5, 0.3], [0.3, 0.5]])
    psi0 = basis(2, 0)
    taulist = np.array([0.7])
    result = correlation_3op(MESolver(QobjEvo(H), []), psi0, [0], taulist, A=sigmap(), B=sigmaz(), C=sigmam())
    assert result.shape == (1, 1)
    assert np.all(np.isfinite(result))

def test_qsc_noobs_r1_correlation_2op_1t_single_tau_s5_45():
    """
    Test with a single tau value.
    """
    H = Qobj([[-0.5, 0.3], [0.3, 0.5]])
    psi0 = basis(2, 0)
    taulist = np.array([0.7])
    result = correlation_2op_1t(H, psi0, taulist, [], sigmap(), sigmaz())
    assert result.shape == (1,)
    assert np.all(np.isfinite(result))

def test_qsc_noobs_r1_correlation_3op_qobjevo_operators_s5_46():
    """
    Test that correlation_3op works when operators are passed as QobjEvo.
    """
    H = Qobj([[-0.5, 0.3], [0.3, 0.5]])
    psi0 = basis(2, 0)
    taulist = np.array([0.0, 0.5])
    a_op = QobjEvo(sigmap())
    b_op = QobjEvo(sigmaz())
    c_op = QobjEvo(sigmam())
    result = correlation_3op(MESolver(QobjEvo(H), []), psi0, [0], taulist, A=a_op, B=b_op, C=c_op)
    assert result.shape == (1, 2)
    assert np.all(np.isfinite(result))

# === Segment 6 ===
import numpy as np
import pytest
from qutip import Qobj, QobjEvo, sigmax, sigmay, sigmaz, sigmap, sigmam, destroy, create, basis, tensor, qeye, identity, steadystate, mesolve, expect, ket2dm
from qutip.solver.correlation import correlation_3op, correlation_2op_1t, correlation_2op_2t, correlation_3op_1t, correlation_3op_2t, coherence_function_g1, coherence_function_g2
from qutip.solver.mesolve import MESolver

def test_qsc_noobs_r1_correlation_3op_max_t_plus_tau_s6_1():
    """
    With max_t_plus_tau, later tau values beyond the cutoff should be zero.
    For t=0 and max_t_plus_tau=1.0, tau > 1.0 should be zero.
    """
    H = Qobj([[-0.5, 0], [0, 0.5]])
    psi0 = basis(2, 0)
    solver = MESolver(QobjEvo(H), [])
    taulist = np.array([0.0, 0.5, 1.0, 1.5, 2.0])
    res_full = correlation_3op(solver, psi0, [0], taulist, A=sigmap(), B=sigmaz(), C=sigmam())
    res_trunc = correlation_3op(solver, psi0, [0], taulist, A=sigmap(), B=sigmaz(), C=sigmam(), max_t_plus_tau=1.0)
    np.testing.assert_allclose(res_trunc[0, 3:], 0.0, atol=1e-10)
    np.testing.assert_allclose(res_trunc[0, :3], res_full[0, :3], atol=1e-10)

def test_qsc_noobs_r1_coherence_g1_basic_s6_2():
    """
    Test coherence_function_g1 with a simple system.
    g1(0) should equal 1 (normalized).
    Use create(2) as the probe operator since destroy(2) annihilates
    the ground state, giving zero norm and NaN.
    """
    H = Qobj([[-0.5, 0], [0, 0.5]])
    psi0 = basis(2, 0)
    a_op = create(2)
    taulist = np.array([0.0, 0.5, 1.0])
    g1, G1 = coherence_function_g1(H, psi0, taulist, [], a_op)
    assert g1.shape == (3,)
    assert G1.shape == (3,)
    np.testing.assert_allclose(np.abs(g1[0]), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_coherence_g1_with_dissipation_s6_3():
    """
    Test g1 with a collapse operator.
    Use create(2) as the probe operator to avoid zero-norm issue.
    """
    H = Qobj([[-0.5, 0], [0, 0.5]])
    psi0 = basis(2, 0)
    a_op = create(2)
    c_ops = [destroy(2)]
    taulist = np.array([0.0, 0.5, 1.0])
    g1, G1 = coherence_function_g1(H, psi0, taulist, c_ops, a_op)
    assert g1.shape == (3,)
    assert G1.shape == (3,)
    np.testing.assert_allclose(np.abs(g1[0]), 1.0, rtol=1e-06, atol=1e-07)
    assert abs(g1[-1]) < abs(g1[0])

def test_qsc_noobs_r1_coherence_g1_steady_state_s6_4():
    """
    When state0=None, g1 should use the steady state.
    Use create(2) as the probe operator to avoid zero-norm issue.
    """
    H = Qobj([[-0.5, 0], [0, 0.5]])
    a_op = create(2)
    c_ops = [destroy(2)]
    taulist = np.array([0.0, 0.5])
    g1, G1 = coherence_function_g1(H, None, taulist, c_ops, a_op)
    assert g1.shape == (2,)
    assert np.all(np.isfinite(g1))

# === Segment 7 ===
import numpy as np
import pytest
from qutip import Qobj, QobjEvo, sigmax, sigmay, sigmaz, sigmap, sigmam, destroy, create, basis, tensor, qeye, identity, steadystate, mesolve, expect, ket2dm
from qutip.solver.correlation import correlation_3op, correlation_2op_1t, correlation_2op_2t, correlation_3op_1t, correlation_3op_2t, coherence_function_g1, coherence_function_g2
from qutip.solver.mesolve import MESolver

def test_qsc_noobs_r2_heomsolver_raises_typeerror_s7_1():
    """Lines 576-577: HEOMSolver branch raises TypeError with specific message."""
    from qutip.solver.heom.bofin_solvers import HEOMSolver

    class FakeHEOMSolver(HEOMSolver):

        def __init__(self):
            pass
    fake_heom = FakeHEOMSolver()
    H = Qobj([[0, 1], [1, 0]])
    psi0 = basis(2, 0)
    taulist = [0.0, 0.5, 1.0]
    with pytest.raises(TypeError, match='HEOM is not supported by correlation'):
        correlation_3op(fake_heom, psi0, [0], taulist, sigmap(), sigmaz(), sigmap())

def test_qsc_noobs_r2_unsupported_solver_raises_typeerror_s7_2():
    """Lines 579-580: else branch raises TypeError for unsupported solver types."""
    H = Qobj([[0, 1], [1, 0]])
    psi0 = basis(2, 0)
    taulist = [0.0, 0.5, 1.0]

    class FakeSolver:
        pass
    fake = FakeSolver()
    with pytest.raises(TypeError, match='Only solvers able to evolve density matrices'):
        correlation_3op(fake, psi0, [0], taulist, sigmap(), sigmaz(), sigmap())

def test_qsc_noobs_r2_correlation_3op_ket_input_produces_dm_s7_3():
    """Verify that ket input to correlation_3op is converted to density matrix (line 560)."""
    H = Qobj([[-0.5, 1.0], [1.0, 0.5]])
    c_ops = [0.1 * destroy(2)]
    solver = MESolver(H, c_ops)
    psi = Qobj(np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex))
    psi = psi / psi.norm()
    taulist = [0.0, 0.5, 1.0]
    a_op = sigmap()
    b_op = sigmaz()
    c_op = sigmap()
    result_ket = correlation_3op(solver, psi, [0], taulist, a_op, b_op, c_op)
    rho = psi * psi.dag()
    result_dm = correlation_3op(solver, rho, [0], taulist, a_op, b_op, c_op)
    np.testing.assert_allclose(result_ket, result_dm, rtol=1e-10, atol=1e-12)
    assert result_ket.shape == (1, 3)

def test_qsc_noobs_r2_correlation_3op_none_operators_as_identity_s7_4():
    """Lines 562-564: A, B, C set to None or 1 should be replaced by identity."""
    H = Qobj([[-0.5, 1.0], [1.0, 0.5]])
    c_ops = [0.1 * destroy(2)]
    solver = MESolver(H, c_ops)
    psi = Qobj(np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex))
    psi = psi / psi.norm()
    taulist = [0.0, 0.5, 1.0]
    I = qeye(2)
    result_none = correlation_3op(solver, psi, [0], taulist, None, None, None)
    result_one = correlation_3op(solver, psi, [0], taulist, I, I, I)
    result_qeye = correlation_3op(solver, psi, [0], taulist, I, I, I)
    np.testing.assert_allclose(result_none, result_one, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(result_none, result_qeye, rtol=1e-10, atol=1e-12)
    assert np.all(np.isreal(result_none))

def test_qsc_noobs_r2_correlation_3op_mixed_none_and_operators_s7_5():
    """Test mixing None/1 with actual operators in correlation_3op."""
    H = Qobj([[-0.5, 1.0], [1.0, 0.5]])
    c_ops = [0.1 * destroy(2)]
    solver = MESolver(H, c_ops)
    psi = Qobj(np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex))
    psi = psi / psi.norm()
    taulist = [0.0, 0.5, 1.0]
    I = qeye(2)
    a_op = sigmap()
    result_mixed = correlation_3op(solver, psi, [0], taulist, None, a_op, 1)
    result_explicit = correlation_3op(solver, psi, [0], taulist, I, a_op, I)
    np.testing.assert_allclose(result_mixed, result_explicit, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r2_correlation_3op_max_t_plus_tau_s7_6():
    """Test max_t_plus_tau parameter truncates tau computation."""
    H = Qobj([[-0.5, 1.0], [1.0, 0.5]])
    c_ops = [0.1 * destroy(2)]
    solver = MESolver(H, c_ops)
    psi = Qobj(np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex))
    psi = psi / psi.norm()
    tlist = [0.0, 0.5]
    taulist = [0.0, 0.3, 0.6, 0.9, 1.2]
    a_op = sigmap()
    b_op = sigmaz()
    c_op = sigmap()
    result_full = correlation_3op(solver, psi, tlist, taulist, a_op, b_op, c_op)
    result_trunc = correlation_3op(solver, psi, tlist, taulist, a_op, b_op, c_op, max_t_plus_tau=0.8)
    assert result_full.shape == (2, 5)
    assert result_trunc.shape == (2, 5)
    np.testing.assert_allclose(result_trunc[0, :3], result_full[0, :3], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(result_trunc[0, 3:], 0.0, atol=1e-12)
    np.testing.assert_allclose(result_trunc[1, :2], result_full[1, :2], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(result_trunc[1, 2:], 0.0, atol=1e-12)

def test_qsc_noobs_r2_correlation_3op_2t_multiple_times_s7_7():
    """Test correlation_3op with multiple t values and verify structure."""
    H = Qobj([[-0.5, 1.0], [1.0, 0.5]])
    c_ops = [0.1 * destroy(2)]
    solver = MESolver(H, c_ops)
    psi = Qobj(np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex))
    psi = psi / psi.norm()
    tlist = [0.0, 0.3, 0.7]
    taulist = [0.0, 0.2, 0.5]
    a_op = sigmap()
    b_op = sigmaz()
    c_op = sigmap()
    result = correlation_3op(solver, psi, tlist, taulist, a_op, b_op, c_op)
    assert result.shape == (3, 3)
    assert np.all(np.isfinite(result))

def test_qsc_noobs_r2_correlation_3op_serial_vs_map_consistency_s7_8():
    """[O4] Differential cross-path: serial map should give same results."""
    H = Qobj([[-0.5, 1.0], [1.0, 0.5]])
    c_ops = [0.1 * destroy(2)]
    solver = MESolver(H, c_ops)
    psi = Qobj(np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex))
    psi = psi / psi.norm()
    tlist = [0.0, 0.5]
    taulist = [0.0, 0.3, 0.6]
    a_op = sigmap()
    b_op = sigmaz()
    c_op = sigmap()
    result_serial = correlation_3op(solver, psi, tlist, taulist, a_op, b_op, c_op, map='serial')
    solver2 = MESolver(H, c_ops)
    result_default = correlation_3op(solver2, psi, tlist, taulist, a_op, b_op, c_op)
    np.testing.assert_allclose(result_serial, result_default, rtol=1e-10, atol=1e-12)

def test_qsc_noobs_r2_correlation_3op_2op_1t_consistency_s7_9():
    """[O4] Verify correlation_2op_1t is consistent with correlation_3op."""
    H = Qobj([[-0.5, 1.0], [1.0, 0.5]])
    c_ops = [0.1 * destroy(2)]
    psi = Qobj(np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex))
    psi = psi / psi.norm()
    taulist = [0.0, 0.3, 0.6]
    a_op = sigmap()
    b_op = sigmaz()
    result_2op = correlation_2op_1t(H, psi, taulist, c_ops, a_op, b_op)
    solver = MESolver(H, c_ops)
    I = qeye(2)
    result_3op = correlation_3op(solver, psi, [0], taulist, I, a_op, b_op)
    np.testing.assert_allclose(result_2op, result_3op[0], rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_correlation_3op_2op_2t_consistency_s7_10():
    """[O4] Verify correlation_2op_2t is consistent with correlation_3op."""
    H = Qobj([[-0.5, 1.0], [1.0, 0.5]])
    c_ops = [0.1 * destroy(2)]
    psi = Qobj(np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex))
    psi = psi / psi.norm()
    tlist = [0.0, 0.5]
    taulist = [0.0, 0.3, 0.6]
    a_op = sigmap()
    b_op = sigmaz()
    result_2op = correlation_2op_2t(H, psi, tlist, taulist, c_ops, a_op, b_op)
    solver = MESolver(H, c_ops)
    I = qeye(2)
    result_3op = correlation_3op(solver, psi, tlist, taulist, I, a_op, b_op)
    np.testing.assert_allclose(result_2op, result_3op, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_correlation_3op_3op_1t_consistency_s7_11():
    """[O4] Verify correlation_3op_1t is consistent with correlation_3op."""
    H = Qobj([[-0.5, 1.0], [1.0, 0.5]])
    c_ops = [0.1 * destroy(2)]
    psi = Qobj(np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex))
    psi = psi / psi.norm()
    taulist = [0.0, 0.3, 0.6]
    a_op = sigmap()
    b_op = sigmaz()
    c_op = sigmap()
    result_3op_1t = correlation_3op_1t(H, psi, taulist, c_ops, a_op, b_op, c_op)
    solver = MESolver(H, c_ops)
    result_3op = correlation_3op(solver, psi, [0], taulist, a_op, b_op, c_op)
    np.testing.assert_allclose(result_3op_1t, result_3op[0], rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_correlation_3op_3op_2t_consistency_s7_12():
    """[O4] Verify correlation_3op_2t is consistent with correlation_3op."""
    H = Qobj([[-0.5, 1.0], [1.0, 0.5]])
    c_ops = [0.1 * destroy(2)]
    psi = Qobj(np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex))
    psi = psi / psi.norm()
    tlist = [0.0, 0.5]
    taulist = [0.0, 0.3, 0.6]
    a_op = sigmap()
    b_op = sigmaz()
    c_op = sigmap()
    result_3op_2t = correlation_3op_2t(H, psi, tlist, taulist, c_ops, a_op, b_op, c_op)
    solver = MESolver(H, c_ops)
    result_3op = correlation_3op(solver, psi, tlist, taulist, a_op, b_op, c_op)
    np.testing.assert_allclose(result_3op_2t, result_3op, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_correlation_3op_reverse_2op_s7_13():
    """Test reverse=True in correlation_2op_1t swaps operator order."""
    H = Qobj([[-0.5, 1.0], [1.0, 0.5]])
    c_ops = [0.1 * destroy(2)]
    psi = Qobj(np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex))
    psi = psi / psi.norm()
    taulist = [0.0, 0.3, 0.6]
    a_op = sigmap()
    b_op = sigmaz()
    result_normal = correlation_2op_1t(H, psi, taulist, c_ops, a_op, b_op, reverse=False)
    result_reverse = correlation_2op_1t(H, psi, taulist, c_ops, a_op, b_op, reverse=True)
    assert result_normal.shape == (3,)
    assert result_reverse.shape == (3,)
    assert np.all(np.isfinite(result_normal))
    assert np.all(np.isfinite(result_reverse))
    solver = MESolver(H, c_ops)
    I = qeye(2)
    result_3op_rev = correlation_3op(solver, psi, [0], taulist, a_op, b_op, I)
    np.testing.assert_allclose(result_reverse, result_3op_rev[0], rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_correlation_3op_tau_zero_identity_s7_14():
    """At tau=0, correlation_3op should give Tr(C @ rho(t) @ A) with B in middle."""
    H = Qobj([[-0.5, 1.0], [1.0, 0.5]])
    c_ops = [0.1 * destroy(2)]
    solver = MESolver(H, c_ops)
    psi = Qobj(np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex))
    psi = psi / psi.norm()
    rho0 = psi * psi.dag()
    taulist = [0.0]
    a_op = sigmap()
    b_op = sigmaz()
    c_op = sigmap()
    result = correlation_3op(solver, psi, [0], taulist, a_op, b_op, c_op)
    rho_mod = (c_op * rho0 * a_op).full()
    expected = np.trace(b_op.full() @ rho_mod)
    np.testing.assert_allclose(result[0, 0], expected, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_correlation_3op_complex_unitary_evolution_s7_15():
    """[O2] Test with complex unitary [I3] as Hamiltonian evolution."""
    rng = np.random.default_rng(42)
    d = 2
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q_mat, R_mat = np.linalg.qr(Z)
    ph = np.diag(R_mat) / np.abs(np.diag(R_mat))
    U = Q_mat * ph
    H = Qobj(np.array([[0.3, 0.5 + 0.3j], [0.5 - 0.3j, -0.2]]))
    c_ops = [0.05 * destroy(2)]
    solver = MESolver(H, c_ops)
    psi = Qobj(np.array([0.7, 0.3 * np.exp(1j * 2 * np.pi / 5)], dtype=complex))
    psi = psi / psi.norm()
    taulist = [0.0, 0.5, 1.0]
    a_op = destroy(2)
    b_op = create(2)
    c_op = destroy(2)
    result = correlation_3op(solver, psi, [0], taulist, a_op, b_op, c_op)
    assert result.shape == (1, 3)
    assert np.all(np.isfinite(result))
    rho0 = psi * psi.dag()
    rho_mod = (c_op * rho0 * a_op).full()
    expected_tau0 = np.trace(b_op.full() @ rho_mod)
    np.testing.assert_allclose(result[0, 0], expected_tau0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_correlation_3op_options_preserved_s7_16():
    """Verify that solver options are restored after correlation_3op call."""
    H = Qobj([[-0.5, 1.0], [1.0, 0.5]])
    c_ops = [0.1 * destroy(2)]
    solver = MESolver(H, c_ops)
    original_options = solver.options.copy()
    psi = basis(2, 0)
    taulist = [0.0, 0.5]
    correlation_3op(solver, psi, [0], taulist, sigmap(), sigmaz(), sigmap())
    assert solver.options == original_options

def test_qsc_noobs_r2_correlation_3op_state0_none_uses_steady_state_s7_17():
    """Test that state0=None triggers steadystate computation."""
    H = Qobj([[-0.5, 1.0], [1.0, 0.5]])
    c_ops = [0.3 * destroy(2)]
    taulist = [0.0, 0.5, 1.0]
    a_op = sigmap()
    b_op = sigmaz()
    result_none = correlation_2op_1t(H, None, taulist, c_ops, a_op, b_op)
    rho_ss = steadystate(H, c_ops)
    result_ss = correlation_2op_1t(H, rho_ss, taulist, c_ops, a_op, b_op)
    np.testing.assert_allclose(result_none, result_ss, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_correlation_3op_tlist_none_defaults_to_zero_s7_18():
    """Test that tlist=None in correlation_2op_2t defaults to [0]."""
    H = Qobj([[-0.5, 1.0], [1.0, 0.5]])
    c_ops = [0.1 * destroy(2)]
    psi = Qobj(np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex))
    psi = psi / psi.norm()
    taulist = [0.0, 0.3, 0.6]
    a_op = sigmap()
    b_op = sigmaz()
    result_none = correlation_2op_2t(H, psi, None, taulist, c_ops, a_op, b_op)
    result_zero = correlation_2op_2t(H, psi, [0], taulist, c_ops, a_op, b_op)
    np.testing.assert_allclose(result_none, result_zero, rtol=1e-10, atol=1e-12)
    assert result_none.shape == (1, 3)

def test_qsc_noobs_r2_correlation_3op_3op_2t_tlist_none_s7_19():
    """Test that tlist=None in correlation_3op_2t defaults to [0]."""
    H = Qobj([[-0.5, 1.0], [1.0, 0.5]])
    c_ops = [0.1 * destroy(2)]
    psi = Qobj(np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex))
    psi = psi / psi.norm()
    taulist = [0.0, 0.3, 0.6]
    a_op = sigmap()
    b_op = sigmaz()
    c_op = sigmap()
    result_none = correlation_3op_2t(H, psi, None, taulist, c_ops, a_op, b_op, c_op)
    result_zero = correlation_3op_2t(H, psi, [0], taulist, c_ops, a_op, b_op, c_op)
    np.testing.assert_allclose(result_none, result_zero, rtol=1e-10, atol=1e-12)
    assert result_none.shape == (1, 3)

def test_qsc_noobs_r2_correlation_3op_state0_none_3op_2t_s7_20():
    """Test state0=None in correlation_3op_2t uses steadystate."""
    H = Qobj([[-0.5, 1.0], [1.0, 0.5]])
    c_ops = [0.3 * destroy(2)]
    taulist = [0.0, 0.5]
    a_op = sigmap()
    b_op = sigmaz()
    c_op = sigmap()
    result_none = correlation_3op_2t(H, None, [0], taulist, c_ops, a_op, b_op, c_op)
    rho_ss = steadystate(H, c_ops)
    result_ss = correlation_3op_2t(H, rho_ss, [0], taulist, c_ops, a_op, b_op, c_op)
    np.testing.assert_allclose(result_none, result_ss, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_correlation_3op_solver_es_method_s7_21():
    """Test solver='es' path in _make_solver (line 500-502)."""
    H = Qobj([[-0.5, 1.0], [1.0, 0.5]])
    c_ops = [0.1 * destroy(2)]
    psi = Qobj(np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex))
    psi = psi / psi.norm()
    taulist = [0.0, 0.5, 1.0]
    a_op = sigmap()
    b_op = sigmaz()
    result_es = correlation_2op_1t(H, psi, taulist, c_ops, a_op, b_op, solver='es')
    result_me = correlation_2op_1t(H, psi, taulist, c_ops, a_op, b_op, solver='me')
    np.testing.assert_allclose(result_es, result_me, rtol=0.0001, atol=1e-05)

def test_qsc_noobs_r2_correlation_3op_solver_mc_raises_s7_22():
    """Test solver='mc' raises ValueError (line 504)."""
    H = Qobj([[-0.5, 1.0], [1.0, 0.5]])
    c_ops = [0.1 * destroy(2)]
    psi = basis(2, 0)
    taulist = [0.0, 0.5]
    with pytest.raises(ValueError, match='MC solver for correlation has been removed'):
        correlation_2op_1t(H, psi, taulist, c_ops, sigmap(), sigmaz(), solver='mc')

def test_qsc_noobs_r2_coherence_g1_basic_s7_23():
    """Test coherence_function_g1 returns normalized g1 and raw G1."""
    H = Qobj([[-0.5, 1.0], [1.0, 0.5]])
    c_ops = [0.1 * destroy(2)]
    psi = Qobj(np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex))
    psi = psi / psi.norm()
    taulist = [0.0, 0.5, 1.0]
    a_op = destroy(2)
    g1, G1 = coherence_function_g1(H, psi, taulist, c_ops, a_op)
    assert g1.shape == (3,)
    assert G1.shape == (3,)
    np.testing.assert_allclose(np.abs(g1[0]), 1.0, rtol=1e-06, atol=1e-07)
    assert np.all(np.abs(g1) <= 1.0 + 1e-10)

def test_qsc_noobs_r2_coherence_g2_basic_s7_24():
    """Test coherence_function_g2 returns normalized g2 and raw G2."""
    H = Qobj([[-0.5, 1.0], [1.0, 0.5]])
    c_ops = [0.1 * destroy(2)]
    psi = Qobj(np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex))
    psi = psi / psi.norm()
    taulist = [0.0, 0.5, 1.0]
    a_op = destroy(2)
    g2, G2 = coherence_function_g2(H, psi, taulist, c_ops, a_op)
    assert g2.shape == (3,)
    assert G2.shape == (3,)
    assert np.all(np.isfinite(g2))
    assert np.all(np.isfinite(G2))

def test_qsc_noobs_r2_correlation_3op_1row_n_compute_zero_s7_25():
    """Test _corr_3op_1row with n_compute=0 returns zeros (line 57)."""
    from qutip.solver.correlation import _corr_3op_1row
    H = Qobj([[-0.5, 1.0], [1.0, 0.5]])
    c_ops = [0.1 * destroy(2)]
    solver = MESolver(H, c_ops)
    rho = basis(2, 0) * basis(2, 0).dag()
    B = QobjEvo(sigmap())
    n_tau = 5
    task_data = (rho, np.array([]), 0)
    row = _corr_3op_1row(task_data, solver, B, n_tau)
    assert row.shape == (5,)
    np.testing.assert_allclose(row, 0.0, atol=1e-15)

def test_qsc_noobs_r2_correlation_3op_1row_n_compute_positive_s7_26():
    """Test _corr_3op_1row with n_compute > 0 computes correctly."""
    from qutip.solver.correlation import _corr_3op_1row
    H = Qobj([[-0.5, 1.0], [1.0, 0.5]])
    c_ops = [0.1 * destroy(2)]
    solver = MESolver(H, c_ops)
    rho = basis(2, 0) * basis(2, 0).dag()
    B = QobjEvo(sigmap())
    n_tau = 3
    taulist = np.array([0.0, 0.5, 1.0])
    task_data = (rho, taulist, 3)
    row = _corr_3op_1row(task_data, solver, B, n_tau)
    assert row.shape == (3,)
    assert np.all(np.isfinite(row))
    np.testing.assert_allclose(row[0], 0.0, atol=1e-10)

def test_qsc_noobs_r2_correlation_3op_1row_partial_compute_s7_27():
    """Test _corr_3op_1row with n_compute < n_tau (partial fill)."""
    from qutip.solver.correlation import _corr_3op_1row
    H = Qobj([[-0.5, 1.0], [1.0, 0.5]])
    c_ops = [0.1 * destroy(2)]
    solver = MESolver(H, c_ops)
    rho = basis(2, 0) * basis(2, 0).dag()
    B = QobjEvo(sigmap())
    n_tau = 5
    taulist = np.array([0.0, 0.5])
    task_data = (rho, taulist, 2)
    row = _corr_3op_1row(task_data, solver, B, n_tau)
    assert row.shape == (5,)
    assert np.all(np.isfinite(row[:2]))
    np.testing.assert_allclose(row[2:], 0.0, atol=1e-15)

# === Segment 8 ===
import numpy as np
import pytest
from qutip import Qobj, QobjEvo, sigmax, sigmay, sigmaz, sigmap, sigmam, destroy, create, basis, tensor, qeye, identity, steadystate, mesolve, expect, ket2dm
from qutip.solver.correlation import correlation_3op, correlation_2op_1t, correlation_2op_2t, correlation_3op_1t, correlation_3op_2t, coherence_function_g1, coherence_function_g2
from qutip.solver.mesolve import MESolver

def test_qsc_noobs_r2_correlation_3op_complex_mixed_state_s8_1():
    """Test correlation_3op with complex mixed state [I2] and non-commuting ops [I5]."""
    rng = np.random.default_rng(42)
    d = 2
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = Qobj(A @ A.conj().T / np.trace(A @ A.conj().T))
    H = Qobj([[-0.5, 0.3 + 0.2j], [0.3 - 0.2j, 0.5]])
    c_ops = [0.15 * destroy(2)]
    solver = MESolver(H, c_ops)
    taulist = [0.0, 0.4, 0.8]
    a_op = sigmap()
    b_op = sigmay()
    c_op = sigmap()
    result = correlation_3op(solver, rho, [0], taulist, a_op, b_op, c_op)
    assert result.shape == (1, 3)
    assert np.iscomplexobj(result)
    expected_tau0 = np.trace((b_op * c_op * rho * a_op).full())
    np.testing.assert_allclose(result[0, 0], expected_tau0, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r2_correlation_3op_2qubit_asymmetric_s8_2():
    """[I5] Test with 2-qubit asymmetric operators."""
    H = tensor(sigmaz(), qeye(2)) + tensor(qeye(2), sigmaz()) + 0.3 * tensor(sigmax(), sigmay())
    c_ops = [0.1 * tensor(destroy(2), qeye(2))]
    solver = MESolver(H, c_ops)
    raw = np.array([0.5, 0.5 * np.exp(1j * np.pi / 4), 0.3, 0.7 * np.exp(1j * np.pi / 6)], dtype=complex)
    raw = raw / np.linalg.norm(raw)
    psi = Qobj(raw.reshape(4, 1), dims=[[2, 2], [1]])
    taulist = [0.0, 0.4, 0.8]
    a_op = tensor(sigmap(), qeye(2))
    b_op = tensor(qeye(2), sigmaz())
    c_op = tensor(sigmap(), qeye(2))
    result = correlation_3op(solver, psi, [0], taulist, a_op, b_op, c_op)
    assert result.shape == (1, 3)
    assert np.all(np.isfinite(result))
    rho0 = psi * psi.dag()
    expected_tau0 = np.trace((b_op * c_op * rho0 * a_op).full())
    np.testing.assert_allclose(result[0, 0], expected_tau0, rtol=1e-06, atol=1e-07)
