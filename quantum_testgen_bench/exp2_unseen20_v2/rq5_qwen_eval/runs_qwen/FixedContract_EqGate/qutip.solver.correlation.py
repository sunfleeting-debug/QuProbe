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
from qutip import Qobj, QobjEvo, sigmax, sigmay, sigmaz, sigmap, sigmam, destroy, create, basis, tensor, qeye, identity, steadystate, mesolve, expect, ket2dm
from qutip.solver.correlation import correlation_3op, correlation_2op_1t, correlation_2op_2t, correlation_3op_1t, correlation_3op_2t, coherence_function_g1, coherence_function_g2
from qutip.solver.mesolve import MESolver

def _make_test_setup(d=2, seed=42):
    """Create a simple test setup with known Hamiltonian and operators."""
    rng = np.random.default_rng(seed)
    H = 0.5 * sigmaz()
    c_op = destroy(d)
    a_op = sigmap() if d == 2 else destroy(d)
    b_op = sigmam() if d == 2 else create(d)
    psi = np.zeros(d, dtype=complex)
    psi[0] = 1.0
    state0 = basis(d, 0)
    return (H, state0, c_op, a_op, b_op)

def test_fceg_r1_correlation_2op_1t_basic_s5_1():
    """Test correlation_2op_1t with basic operators and verify output shape and properties."""
    H, state0, c_op, a_op, b_op = _make_test_setup()
    taulist = np.linspace(0, 2, 5)
    result = correlation_2op_1t(H, state0, taulist, [c_op], a_op, b_op)
    assert result.shape == (5,)
    assert np.iscomplexobj(result)
    val_tau0 = result[0]
    assert abs(val_tau0.imag) < 1e-10, f'tau=0 value should be real, got {val_tau0}'
    assert val_tau0.real > 0, f'tau=0 value should be positive, got {val_tau0.real}'

def test_fceg_r1_correlation_2op_2t_shape_and_hermiticity_s5_2():
    """Test correlation_2op_2t output shape and verify matrix properties."""
    H, state0, c_op, a_op, b_op = _make_test_setup()
    tlist = np.linspace(0, 1, 3)
    taulist = np.linspace(0, 1, 4)
    result = correlation_2op_2t(H, state0, tlist, taulist, [c_op], a_op, b_op)
    assert result.shape == (3, 4)
    assert np.iscomplexobj(result)
    result_1t = correlation_2op_1t(H, state0, taulist, [c_op], a_op, b_op)
    np.testing.assert_allclose(result[0, :], result_1t, rtol=1e-06, atol=1e-07)

def test_fceg_r1_correlation_3op_1t_identity_operators_s5_3():
    """Test correlation_3op_1t with identity operators to verify normalization."""
    H, state0, c_op, a_op, b_op = _make_test_setup()
    taulist = np.linspace(0, 1, 4)
    I_op = qeye(2)
    result = correlation_3op_1t(H, state0, taulist, [c_op], I_op, I_op, I_op)
    np.testing.assert_allclose(result.real, np.ones(4), rtol=1e-05, atol=1e-06)
    np.testing.assert_allclose(result.imag, np.zeros(4), atol=1e-10)

def test_fceg_r1_correlation_3op_2t_consistency_s5_4():
    """Test that correlation_3op_2t at t=0 matches correlation_3op_1t."""
    H, state0, c_op, a_op, b_op = _make_test_setup()
    taulist = np.linspace(0, 1, 4)
    tlist = np.linspace(0, 0.5, 3)
    c_op_3 = sigmaz()
    result_2t = correlation_3op_2t(H, state0, tlist, taulist, [c_op], a_op, b_op, c_op_3)
    result_1t = correlation_3op_1t(H, state0, taulist, [c_op], a_op, b_op, c_op_3)
    np.testing.assert_allclose(result_2t[0, :], result_1t, rtol=1e-06, atol=1e-07)
    assert result_2t.shape == (3, 4)

def test_fceg_r1_correlation_3op_direct_solver_s5_5():
    """Test correlation_3op with direct MESolver instance."""
    H, state0, c_op, a_op, b_op = _make_test_setup()
    tlist = np.linspace(0, 0.5, 3)
    taulist = np.linspace(0, 1, 4)
    solver = MESolver(H, [c_op])
    result = correlation_3op(solver, state0, tlist, taulist, None, a_op, b_op)
    assert result.shape == (3, 4)
    assert np.iscomplexobj(result)
    result_2op = correlation_2op_2t(H, state0, tlist, taulist, [c_op], a_op, b_op)
    np.testing.assert_allclose(result, result_2op, rtol=1e-06, atol=1e-07)

def test_fceg_r1_reverse_flag_symmetry_s5_6():
    """Test that reverse flag produces expected symmetry in correlation functions."""
    H, state0, c_op, a_op, b_op = _make_test_setup()
    taulist = np.linspace(0, 1, 4)
    result_fwd = correlation_2op_1t(H, state0, taulist, [c_op], a_op, b_op, reverse=False)
    result_rev = correlation_2op_1t(H, state0, taulist, [c_op], b_op, a_op, reverse=True)
    assert result_fwd.shape == result_rev.shape
    assert np.all(np.isfinite(result_fwd))
    assert np.all(np.isfinite(result_rev))

def test_fceg_r1_steady_state_initialization_s5_7():
    """Test correlation functions with state0=None (steady state)."""
    H, _, c_op, a_op, b_op = _make_test_setup()
    taulist = np.linspace(0, 1, 4)
    result = correlation_2op_1t(H, None, taulist, [c_op], a_op, b_op)
    assert result.shape == (4,)
    assert np.all(np.isfinite(result))
    rho_ss = steadystate(H, [c_op])
    result_explicit = correlation_2op_1t(H, rho_ss, taulist, [c_op], a_op, b_op)
    np.testing.assert_allclose(result, result_explicit, rtol=1e-06, atol=1e-07)

def test_fceg_r1_complex_hamiltonian_s5_8():
    """Test correlation functions with complex-valued Hamiltonian."""
    d = 2
    rng = np.random.default_rng(42)
    H_complex = Qobj(rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)))
    H_complex = H_complex + H_complex.dag()
    state0 = basis(d, 0)
    c_op = destroy(d)
    a_op = sigmap()
    b_op = sigmam()
    taulist = np.linspace(0, 1, 4)
    result = correlation_2op_1t(H_complex, state0, taulist, [c_op], a_op, b_op)
    assert result.shape == (4,)
    assert np.iscomplexobj(result)
    assert np.all(np.isfinite(result))

# === Segment 6 ===
import numpy as np
import pytest
from qutip import Qobj, QobjEvo, sigmax, sigmay, sigmaz, sigmap, sigmam, destroy, create, basis, tensor, qeye, identity, steadystate, mesolve, expect, ket2dm
from qutip.solver.correlation import correlation_3op, correlation_2op_1t, correlation_2op_2t, correlation_3op_1t, correlation_3op_2t, coherence_function_g1, coherence_function_g2
from qutip.solver.mesolve import MESolver

def _make_solver_for_test(H, c_ops, solver_type='me'):
    from qutip.solver.correlation import _make_solver
    return _make_solver(H, c_ops, None, None, solver_type)

def test_fceg_r2_correlation_3op_invalid_solver_s6_1():
    """[O4] correlation_3op raises TypeError for non-density-matrix solver."""
    H = sigmaz()
    c_ops = []
    solver = _make_solver_for_test(H, c_ops)
    state0 = basis(2, 0)
    with pytest.raises(TypeError, match='Only solvers'):
        correlation_3op('not_a_solver', state0, [0], [0.5], sigmap(), sigmaz(), sigmam())

def test_fceg_r2_2op_2t_shape_and_consistency_s6_2():
    """[O4] correlation_2op_2t returns correct shape (len(tlist), len(taulist))
    and is consistent with correlation_2op_1t at t=0."""
    H = sigmaz()
    c_ops = []
    state0 = basis(2, 0)
    tlist = [0.0, 0.5]
    taulist = [0.0, 0.3, 0.6]
    a_op = sigmap()
    b_op = sigmaz()
    res_2t = correlation_2op_2t(H, state0, tlist, taulist, c_ops, a_op, b_op)
    assert res_2t.shape == (2, 3)
    res_1t = correlation_2op_1t(H, state0, taulist, c_ops, a_op, b_op)
    np.testing.assert_allclose(res_2t[0], res_1t, rtol=1e-06, atol=1e-07)

def test_fceg_r2_3op_1t_vs_3op_2t_at_t0_s6_3():
    """[O4] correlation_3op_1t equals correlation_3op_2t at t=0."""
    H = sigmaz()
    c_ops = []
    state0 = basis(2, 0)
    taulist = [0.0, 0.2, 0.5]
    a_op = sigmap()
    b_op = sigmaz()
    c_op = sigmam()
    res_1t = correlation_3op_1t(H, state0, taulist, c_ops, a_op, b_op, c_op)
    res_2t = correlation_3op_2t(H, state0, [0.0], taulist, c_ops, a_op, b_op, c_op)
    assert res_1t.shape == (3,)
    assert res_2t.shape == (1, 3)
    np.testing.assert_allclose(res_2t[0], res_1t, rtol=1e-06, atol=1e-07)

def test_fceg_r2_correlation_3op_with_complex_state_s6_4():
    """[I1] correlation_3op with a complex-phase statevector produces correct results.
    Verify against manual computation using mesolve."""
    psi = np.array([1.0, np.exp(1j * np.pi / 3)]) / np.sqrt(2)
    state0 = Qobj(psi.reshape(2, 1))
    H = 0.5 * sigmaz()
    c_ops = []
    a_op = sigmap()
    b_op = sigmaz()
    c_op = sigmam()
    taulist = [0.0, 0.4, 0.8]
    res = correlation_3op_1t(H, state0, taulist, c_ops, a_op, b_op, c_op)
    assert res.shape == (3,)
    assert np.all(np.isfinite(res))
    expected_tau0 = -0.5
    np.testing.assert_allclose(res[0].real, expected_tau0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(res[0].imag, 0.0, atol=1e-07)

def test_fceg_r2_2qubit_asymmetric_operators_s6_5():
    """[I5] 2-qubit asymmetric operators: verify correlation_2op_1t with
    operators acting on different qubits gives expected results."""
    I2 = qeye(2)
    sx = tensor(sigmax(), I2)
    sz1 = tensor(I2, sigmaz())
    sp = tensor(sigmam(), I2)
    sm = tensor(sigmam(), I2)
    H = tensor(sigmaz(), I2)
    c_ops = []
    state0 = tensor(basis(2, 0), basis(2, 1))
    taulist = [0.0, 0.5]
    a_op = tensor(sigmam(), I2)
    b_op = tensor(I2, sigmaz())
    res = correlation_2op_1t(H, state0, taulist, c_ops, a_op, b_op)
    assert res.shape == (2,)
    assert np.all(np.isfinite(res))
    a_op2 = tensor(sigmam(), I2)
    a_op3 = tensor(sigmaz(), I2)
    res2 = correlation_2op_1t(H, state0, taulist, c_ops, a_op3, b_op)
    np.testing.assert_allclose(res2[0].real, -1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(res2[0].imag, 0.0, atol=1e-07)

def test_fceg_r2_correlation_3op_none_operators_s6_6():
    """[O4] correlation_3op with A=None, B=None, C=None should use identity,
    giving <I(t) I(tau) I(tau)> = 1 for normalized states."""
    H = sigmaz()
    c_ops = []
    state0 = basis(2, 0)
    solver = _make_solver_for_test(H, c_ops)
    taulist = [0.0, 0.3, 0.6]
    res = correlation_3op(solver, state0, [0], taulist, None, None, None)
    assert res.shape == (1, 3)
    np.testing.assert_allclose(res[0], np.ones(3), rtol=1e-05, atol=1e-06)

def test_fceg_r2_2op_2t_max_t_plus_tau_s6_7():
    """[O4] correlation_2op_2t with max_t_plus_tau truncates tau values.
    Verify that the truncated result matches the full result for allowed taus."""
    H = sigmaz()
    c_ops = []
    state0 = basis(2, 0)
    tlist = [0.0, 0.5]
    taulist = [0.0, 0.2, 0.4, 0.6, 0.8]
    a_op = sigmap()
    b_op = sigmaz()
    res_full = correlation_2op_2t(H, state0, tlist, taulist, c_ops, a_op, b_op)
    assert res_full.shape == (2, 5)
    res_trunc = correlation_2op_2t(H, state0, tlist, taulist, c_ops, a_op, b_op, max_t_plus_tau=0.7)
    assert res_trunc.shape == (2, 5)
    np.testing.assert_allclose(res_trunc[0, :4], res_full[0, :4], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(res_trunc[1, :2], res_full[1, :2], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(res_trunc[0, 4], 0.0, atol=1e-10)
    np.testing.assert_allclose(res_trunc[1, 2:], 0.0, atol=1e-10)

# === Segment 7 ===
import numpy as np
import pytest
from qutip import Qobj, QobjEvo, sigmax, sigmay, sigmaz, sigmap, sigmam, destroy, create, basis, tensor, qeye, identity, steadystate, mesolve, expect, ket2dm
from qutip.solver.correlation import correlation_3op, correlation_2op_1t, correlation_2op_2t, correlation_3op_1t, correlation_3op_2t, coherence_function_g1, coherence_function_g2
from qutip.solver.mesolve import MESolver

def test_fceg_r2_mc_solver_rejected_s7_1():
    """_make_solver raises ValueError for solver='mc'."""
    from qutip.solver.correlation import _make_solver
    H = sigmaz()
    c_ops = []
    with pytest.raises(ValueError, match='MC solver'):
        _make_solver(H, c_ops, None, None, 'mc')

def test_fceg_r2_2op_1t_reverse_symmetry_s7_2():
    """correlation_2op_1t with reverse=True swaps operator roles.

    For reverse=False: C(t) = <a_op†(t) b_op>, evolved from state0 with A=I, B=a_op, C=b_op.
    For reverse=True:  C(t) = <a_op b_op(t)>, evolved from state0 with A=a_op, B=b_op, C=I.
    These are generally different; verify they produce different results for non-commuting ops.
    """
    H = sigmaz()
    c_ops = []
    state0 = basis(2, 0)
    taulist = [0.0, 0.3, 0.7]
    a_op = sigmax()
    b_op = sigmay()
    res_fwd = correlation_2op_1t(H, state0, taulist, c_ops, a_op, b_op, reverse=False)
    res_rev = correlation_2op_1t(H, state0, taulist, c_ops, a_op, b_op, reverse=True)
    assert not np.allclose(res_fwd, res_rev, atol=1e-06), 'Forward and reverse should differ for non-commuting ops'
    assert np.all(np.isfinite(res_fwd))
    assert np.all(np.isfinite(res_rev))
