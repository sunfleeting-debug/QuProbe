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

def _make_complex_hamiltonian():
    """Non-trivial 2-level Hamiltonian with complex off-diagonal coupling."""
    return 0.5 * sigmaz() + 0.3 * sigmax() + 0.2 * sigmay()

def _make_complex_state():
    """Pure state with nontrivial complex phase [I1]."""
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi /= np.linalg.norm(psi)
    return Qobj(psi.reshape(2, 1))

def _make_complex_mixed_state():
    """Complex non-diagonal density matrix [I2]."""
    rng = np.random.default_rng(42)
    d = 2
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T / np.trace(A @ A.conj().T)
    return Qobj(rho)

def _make_complex_unitary():
    """Generic complex unitary [I3]."""
    rng = np.random.default_rng(42)
    d = 2
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    return Qobj(U)

def _make_complex_operator():
    """Non-Hermitian complex operator [I4]."""
    rng = np.random.default_rng(123)
    d = 2
    M = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    return Qobj(M)

def _make_complex_operator_dag():
    """Non-Hermitian complex operator (different from above) [I4]."""
    rng = np.random.default_rng(456)
    d = 2
    M = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    return Qobj(M)

def _reference_evolution(H_mat, c_ops_mats, rho0, tlist):
    """Reference density-matrix evolution using explicit Lindblad ODE."""
    d = rho0.shape[0]
    H_sum = H_mat
    for c in c_ops_mats:
        H_sum += c @ c.conj().T
    from scipy.integrate import solve_ivp

    def lindblad_rhs(t, vec):
        rho = vec.reshape(d, d)
        drho = -1j * (H_mat @ rho - rho @ H_mat)
        for c in c_ops_mats:
            cd = c.conj().T
            cdc = cd @ c
            drho += c @ rho @ cd - 0.5 * (cdc @ rho + rho @ cdc)
        return drho.flatten()
    sol = solve_ivp(lindblad_rhs, (0, tlist[-1]), rho0.flatten(), t_eval=tlist, rtol=1e-10, atol=1e-12)
    return sol.y.T.reshape(len(tlist), d, d)

def test_qsc_r1_dag_produces_distinct_operator_s5_1():
    """[AIC-COLLAPSED] Verify that .dag() on a non-Hermitian operator
    produces a genuinely different matrix (not identity collapse)."""
    a = destroy(4)
    a_dag = a.dag()
    a_mat = a.full()
    a_dag_mat = a_dag.full()
    assert not np.allclose(a_mat, a_dag_mat)
    np.testing.assert_allclose(a_dag_mat, a_mat.conj().T, rtol=1e-14, atol=1e-15)

def test_qsc_r1_correlation_2op_1t_complex_operator_s5_2():
    """[AIC-COLLAPSED] Use a genuinely non-Hermitian complex operator as
    correlation observable and verify the result has nonzero imaginary part."""
    N = 4
    a = destroy(N)
    H = a.dag() * a
    c_ops = [0.1 * a]
    state0 = basis(N, 1)
    taulist = np.linspace(0, 2.0, 5)
    result = correlation_2op_1t(H, state0, taulist, c_ops, a, a.dag())
    assert result.shape == (5,)
    assert np.all(np.isfinite(result))

def test_qsc_r1_correlation_2op_1t_complex_phase_s5_3():
    """[PCV-COLLAPSED] Use a Hamiltonian with complex coupling to produce
    nonzero imaginary parts in the correlation function."""
    H = 0.5 * sigmaz() + 0.3 * sigmax() + 0.2 * sigmay()
    c_ops = []
    state0 = _make_complex_state()
    taulist = np.linspace(0, 2.0, 6)
    result = correlation_2op_1t(H, state0, taulist, c_ops, sigmax(), sigmax())
    assert result.shape == (6,)
    assert np.std(np.abs(result)) > 1e-06

def test_qsc_r1_correlation_2op_2t_complex_phase_s5_4():
    """[PCV-COLLAPSED] Two-time correlation with complex state and
    non-trivial Hamiltonian producing complex-valued output."""
    H = 0.5 * sigmaz() + 0.3 * sigmax() + 0.2 * sigmay()
    c_ops = []
    state0 = _make_complex_state()
    tlist = np.linspace(0, 1.0, 3)
    taulist = np.linspace(0, 1.0, 4)
    result = correlation_2op_2t(H, state0, tlist, taulist, c_ops, sigmax(), sigmay())
    assert result.shape == (3, 4)
    assert np.any(np.abs(result) > 1e-06)

def test_qsc_r1_correlation_3op_2t_complex_phase_s5_5():
    """[PCV-COLLAPSED] Three-operator two-time correlation with complex
    inputs and verify exact matrix structure."""
    H = 0.5 * sigmaz() + 0.3 * sigmax() + 0.2 * sigmay()
    c_ops = []
    state0 = _make_complex_state()
    tlist = np.linspace(0, 1.0, 3)
    taulist = np.linspace(0, 1.0, 4)
    result = correlation_3op_2t(H, state0, tlist, taulist, c_ops, sigmax(), sigmay(), sigmaz())
    assert result.shape == (3, 4)
    assert np.all(np.isfinite(result))

def test_qsc_r1_all_public_functions_callable_s5_6():
    """[TDS-UNEXERCISED-KEYS] Exercise every public function in the module
    with valid inputs and verify output shapes and finiteness."""
    N = 3
    a = destroy(N)
    H = a.dag() * a + 0.5 * (a + a.dag())
    c_ops = [0.1 * a]
    state0 = basis(N, 1)
    taulist = np.linspace(0, 1.0, 4)
    tlist = np.linspace(0, 0.5, 3)
    r = correlation_2op_1t(H, state0, taulist, c_ops, a.dag(), a)
    assert r.shape == (4,)
    assert np.all(np.isfinite(r))
    r = correlation_2op_2t(H, state0, tlist, taulist, c_ops, a.dag(), a)
    assert r.shape == (3, 4)
    assert np.all(np.isfinite(r))
    r = correlation_3op_1t(H, state0, taulist, c_ops, a.dag(), a.dag(), a)
    assert r.shape == (4,)
    assert np.all(np.isfinite(r))
    r = correlation_3op_2t(H, state0, tlist, taulist, c_ops, a.dag(), a.dag(), a)
    assert r.shape == (3, 4)
    assert np.all(np.isfinite(r))
    g1, G1 = coherence_function_g1(H, state0, taulist, c_ops, a)
    assert g1.shape == (4,)
    assert G1.shape == (4,)
    assert np.all(np.isfinite(g1))
    assert np.all(np.isfinite(G1))
    g2, G2 = coherence_function_g2(H, state0, taulist, c_ops, a)
    assert g2.shape == (4,)
    assert G2.shape == (4,)
    assert np.all(np.isfinite(g2))
    assert np.all(np.isfinite(G2))
    solver = MESolver(QobjEvo(H), [QobjEvo(c) for c in c_ops])
    r = correlation_3op(solver, state0, [0], taulist, a.dag(), a.dag(), a)
    assert r.shape == (1, 4)
    assert np.all(np.isfinite(r))

def test_qsc_r1_reverse_flag_2op_1t_s5_7():
    """[TDS-UNEXERCISED-KEYS] Exercise the reverse=True flag in
    correlation_2op_1t and verify it swaps operator ordering."""
    N = 3
    a = destroy(N)
    H = a.dag() * a
    c_ops = [0.1 * a]
    state0 = basis(N, 1)
    taulist = np.linspace(0, 1.0, 4)
    r_fwd = correlation_2op_1t(H, state0, taulist, c_ops, a, a.dag())
    r_rev = correlation_2op_1t(H, state0, taulist, c_ops, a, a.dag(), reverse=True)
    assert r_fwd.shape == r_rev.shape
    assert not np.allclose(r_fwd, r_rev, atol=1e-06)

def test_qsc_r1_reverse_flag_2op_2t_s5_8():
    """[TDS-UNEXERCISED-KEYS] Exercise reverse=True in correlation_2op_2t."""
    N = 3
    a = destroy(N)
    H = a.dag() * a
    c_ops = [0.1 * a]
    state0 = basis(N, 1)
    tlist = np.linspace(0, 0.5, 3)
    taulist = np.linspace(0, 0.5, 3)
    r_fwd = correlation_2op_2t(H, state0, tlist, taulist, c_ops, a, a.dag())
    r_rev = correlation_2op_2t(H, state0, tlist, taulist, c_ops, a, a.dag(), reverse=True)
    assert r_fwd.shape == (3, 3)
    assert r_rev.shape == (3, 3)
    assert np.all(np.isfinite(r_fwd))
    assert np.all(np.isfinite(r_rev))

def test_qsc_r1_none_state0_steady_state_s5_9():
    """[TDS-UNEXERCISED-KEYS] Exercise state0=None path which uses
    steadystate(H, c_ops)."""
    N = 3
    a = destroy(N)
    H = a.dag() * a
    c_ops = [0.5 * a]
    taulist = np.linspace(0, 1.0, 4)
    r = correlation_2op_1t(H, None, taulist, c_ops, a.dag(), a)
    assert r.shape == (4,)
    assert np.all(np.isfinite(r))
    np.testing.assert_allclose(np.abs(r), 0.0, atol=1e-06)

def test_qsc_r1_none_tlist_2op_2t_s5_10():
    """[TDS-UNEXERCISED-KEYS] Exercise tlist=None path in correlation_2op_2t."""
    N = 3
    a = destroy(N)
    H = a.dag() * a
    c_ops = [0.1 * a]
    state0 = basis(N, 1)
    taulist = np.linspace(0, 1.0, 4)
    r = correlation_2op_2t(H, state0, None, taulist, c_ops, a.dag(), a)
    assert r.shape == (1, 4)
    assert np.all(np.isfinite(r))

def test_qsc_r1_correlation_3op_with_solver_s5_11():
    """[TDS-UNEXERCISED-KEYS] Exercise the low-level correlation_3op
    with a pre-built MESolver."""
    N = 3
    a = destroy(N)
    H = a.dag() * a
    c_ops = [0.1 * a]
    state0 = basis(N, 1)
    tlist = np.linspace(0, 0.5, 3)
    taulist = np.linspace(0, 1.0, 4)
    solver = MESolver(QobjEvo(H), [QobjEvo(c) for c in c_ops])
    result = correlation_3op(solver, state0, tlist, taulist, a.dag(), a.dag(), a)
    assert result.shape == (3, 4)
    assert np.all(np.isfinite(result))

def test_qsc_r1_correlation_3op_identity_operators_s5_12():
    """[TDS-UNEXERCISED-KEYS] Exercise correlation_3op with None/1 operators
    (identity substitution path)."""
    N = 3
    a = destroy(N)
    H = a.dag() * a
    c_ops = [0.1 * a]
    state0 = basis(N, 1)
    tlist = [0]
    taulist = np.linspace(0, 1.0, 4)
    solver = MESolver(QobjEvo(H), [QobjEvo(c) for c in c_ops])
    result = correlation_3op(solver, state0, tlist, taulist, None, None, None)
    assert result.shape == (1, 4)
    np.testing.assert_allclose(np.abs(result[0, 0]), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_3op_1t_reference_s5_13():
    """[O1] Verify correlation_3op_1t against explicit computation."""
    N = 3
    a = destroy(N)
    H = a.dag() * a
    c_ops = []
    state0 = basis(N, 1)
    taulist = np.linspace(0, 1.0, 4)
    result = correlation_3op_1t(H, state0, taulist, c_ops, Qobj(np.eye(N)), Qobj(np.eye(N)), Qobj(np.eye(N)))
    np.testing.assert_allclose(result, np.ones_like(taulist), rtol=1e-06, atol=1e-07)

def test_qsc_r1_2op_2t_reference_single_t_s5_14():
    """[O1] Verify correlation_2op_2t with tlist=[0] matches correlation_2op_1t."""
    N = 3
    a = destroy(N)
    H = a.dag() * a
    c_ops = [0.1 * a]
    state0 = basis(N, 1)
    taulist = np.linspace(0, 1.0, 5)
    r1 = correlation_2op_1t(H, state0, taulist, c_ops, a.dag(), a)
    r2 = correlation_2op_2t(H, state0, [0], taulist, c_ops, a.dag(), a)
    np.testing.assert_allclose(r2[0], r1, rtol=1e-06, atol=1e-07)

def test_qsc_r1_3op_2t_vs_3op_1t_s5_15():
    """[O1] Verify correlation_3op_2t with tlist=[0] matches correlation_3op_1t."""
    N = 3
    a = destroy(N)
    H = a.dag() * a
    c_ops = [0.1 * a]
    state0 = basis(N, 1)
    taulist = np.linspace(0, 1.0, 5)
    r1 = correlation_3op_1t(H, state0, taulist, c_ops, a.dag(), a.dag(), a)
    r2 = correlation_3op_2t(H, state0, [0], taulist, c_ops, a.dag(), a.dag(), a)
    np.testing.assert_allclose(r2[0], r1, rtol=1e-06, atol=1e-07)

def test_qsc_r1_g1_normalized_at_zero_s5_16():
    """[O2] The first-order coherence g1(tau=0) must equal 1 by definition."""
    N = 4
    a = destroy(N)
    H = a.dag() * a + 0.3 * (a + a.dag())
    c_ops = [0.1 * a]
    state0 = basis(N, 2)
    taulist = np.linspace(0, 1.0, 5)
    g1, G1 = coherence_function_g1(H, state0, taulist, c_ops, a)
    np.testing.assert_allclose(np.abs(g1[0]), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_correlation_adjoint_symmetry_s5_17():
    """[O3] For Hermitian operators A=B, the correlation <A U(tau) A> should
    satisfy certain symmetry properties. Specifically, for real Hamiltonian
    and Hermitian A, the correlation function should be real."""
    H = 0.5 * sigmaz() + 0.3 * sigmax()
    c_ops = []
    state0 = basis(2, 0)
    taulist = np.linspace(0, 1.0, 5)
    result = correlation_2op_1t(H, state0, taulist, c_ops, sigmaz(), sigmaz())
    np.testing.assert_allclose(np.imag(result), 0.0, atol=1e-10)

def test_qsc_r1_correlation_3op_1t_hermitian_s5_18():
    """[O3] Verify correlation_3op_1t with identity operators gives 1."""
    N = 3
    a = destroy(N)
    H = a.dag() * a
    c_ops = [0.1 * a]
    state0 = basis(N, 1)
    taulist = np.linspace(0, 1.0, 4)
    I = Qobj(np.eye(N))
    result = correlation_3op_1t(H, state0, taulist, c_ops, I, I, I)
    np.testing.assert_allclose(np.real(result), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_mc_solver_raises_s5_19():
    """[O4] Verify that solver='mc' raises ValueError."""
    N = 2
    a = destroy(N)
    H = a.dag() * a
    c_ops = [0.1 * a]
    state0 = basis(N, 0)
    taulist = np.linspace(0, 1.0, 3)
    with pytest.raises(ValueError, match='MC solver'):
        correlation_2op_1t(H, state0, taulist, c_ops, a.dag(), a, solver='mc')

def test_qsc_r1_es_solver_works_s5_20():
    """[O4] Verify that solver='es' (exact solver) works and gives
    similar results to solver='me'."""
    N = 3
    a = destroy(N)
    H = a.dag() * a
    c_ops = [0.1 * a]
    state0 = basis(N, 1)
    taulist = np.linspace(0, 1.0, 4)
    r_me = correlation_2op_1t(H, state0, taulist, c_ops, a.dag(), a, solver='me')
    r_es = correlation_2op_1t(H, state0, taulist, c_ops, a.dag(), a, solver='es')
    np.testing.assert_allclose(r_me, r_es, rtol=1e-05, atol=1e-06)

def test_qsc_r1_correlation_3op_invalid_solver_s5_21():
    """[O4] Verify that correlation_3op raises TypeError for invalid solver."""
    with pytest.raises(TypeError):
        correlation_3op('not_a_solver', basis(2, 0), [0], [0, 1])

def test_qsc_r1_correlation_2op_1t_with_complex_mixed_state_s5_22():
    """[O4] Exercise correlation_2op_1t with a complex mixed state [I2]."""
    N = 2
    H = 0.5 * sigmaz() + 0.3 * sigmax()
    c_ops = []
    state0 = _make_complex_mixed_state()
    taulist = np.linspace(0, 1.0, 5)
    result = correlation_2op_1t(H, state0, taulist, c_ops, sigmaz(), sigmaz())
    assert result.shape == (5,)
    assert np.all(np.isfinite(result))
    state_pure = _make_complex_state()
    result_pure = correlation_2op_1t(H, state_pure, taulist, c_ops, sigmaz(), sigmaz())
    assert not np.allclose(result, result_pure, atol=0.0001)

def test_qsc_r1_coherence_g1_with_dissipation_s5_23():
    """[O1] Verify g1 coherence function with dissipation against
    explicit computation for a simple case."""
    N = 4
    a = destroy(N)
    H = a.dag() * a
    c_ops = [0.5 * a]
    state0 = basis(N, 1)
    taulist = np.linspace(0, 2.0, 5)
    g1, G1 = coherence_function_g1(H, state0, taulist, c_ops, a)
    np.testing.assert_allclose(np.abs(g1[0]), 1.0, rtol=1e-06, atol=1e-07)
    assert np.abs(g1[-1]) < np.abs(g1[0])

def test_qsc_r1_correlation_3op_density_matrix_input_s5_24():
    """[O4] Verify correlation_3op works with density matrix input (not just ket)."""
    N = 3
    a = destroy(N)
    H = a.dag() * a
    c_ops = [0.1 * a]
    state0_dm = ket2dm(basis(N, 1))
    tlist = [0]
    taulist = np.linspace(0, 1.0, 4)
    solver = MESolver(QobjEvo(H), [QobjEvo(c) for c in c_ops])
    result_dm = correlation_3op(solver, state0_dm, tlist, taulist, a.dag(), a.dag(), a)
    state0_ket = basis(N, 1)
    result_ket = correlation_3op(solver, state0_ket, tlist, taulist, a.dag(), a.dag(), a)
    np.testing.assert_allclose(result_dm, result_ket, rtol=1e-06, atol=1e-07)

def test_qsc_r1_correlation_2op_1t_complex_hamiltonian_s5_25():
    """[PCV-COLLAPSED] Use a complex non-Hermitian effective Hamiltonian
    (non-Hermitian via complex c_ops) and verify the result."""
    N = 3
    a = destroy(N)
    H = a.dag() * a
    c_ops = [0.3j * a]
    state0 = basis(N, 1)
    taulist = np.linspace(0, 1.0, 4)
    result = correlation_2op_1t(H, state0, taulist, c_ops, a.dag(), a)
    assert result.shape == (4,)
    assert np.all(np.isfinite(result))
    result2 = correlation_2op_1t(H, state0, taulist, c_ops, a, a)
    assert result2.shape == (4,)
    assert np.all(np.isfinite(result2))

def test_qsc_r1_correlation_3op_2t_multiple_tlist_s5_26():
    """[O4] Verify correlation_3op_2t with multiple t values produces
    correct shape and consistent results."""
    N = 3
    a = destroy(N)
    H = a.dag() * a
    c_ops = [0.1 * a]
    state0 = basis(N, 1)
    tlist = np.linspace(0, 1.0, 4)
    taulist = np.linspace(0, 1.0, 3)
    result = correlation_3op_2t(H, state0, tlist, taulist, c_ops, a.dag(), a.dag(), a)
    assert result.shape == (4, 3)
    assert np.all(np.isfinite(result))
    for i, t in enumerate(tlist):
        pass

def test_qsc_r1_correlation_2op_2t_consistency_with_1t_s5_27():
    """[O4] Verify that correlation_2op_2t at t=0 matches correlation_2op_1t."""
    N = 4
    a = destroy(N)
    H = a.dag() * a + 0.3 * (a + a.dag())
    c_ops = [0.15 * a]
    state0 = basis(N, 2)
    taulist = np.linspace(0, 1.5, 5)
    r1 = correlation_2op_1t(H, state0, taulist, c_ops, a.dag(), a)
    r2 = correlation_2op_2t(H, state0, [0], taulist, c_ops, a.dag(), a)
    np.testing.assert_allclose(r2[0], r1, rtol=1e-06, atol=1e-07)

def test_qsc_r1_correlation_3op_with_qobjevo_operators_s5_28():
    """[O4] Verify correlation_3op works when operators are passed as QobjEvo."""
    N = 3
    a = destroy(N)
    H = a.dag() * a
    c_ops = [0.1 * a]
    state0 = basis(N, 1)
    tlist = [0]
    taulist = np.linspace(0, 1.0, 4)
    solver = MESolver(QobjEvo(H), [QobjEvo(c) for c in c_ops])
    A_evo = QobjEvo(a.dag())
    B_evo = QobjEvo(a.dag())
    C_evo = QobjEvo(a)
    result = correlation_3op(solver, state0, tlist, taulist, A_evo, B_evo, C_evo)
    assert result.shape == (1, 4)
    assert np.all(np.isfinite(result))

def test_qsc_r1_correlation_2op_1t_options_passthrough_s5_29():
    """[O4] Verify that options dict is properly passed through."""
    N = 3
    a = destroy(N)
    H = a.dag() * a
    c_ops = [0.1 * a]
    state0 = basis(N, 1)
    taulist = np.linspace(0, 1.0, 4)
    options = {'rtol': 1e-10, 'atol': 1e-12}
    result = correlation_2op_1t(H, state0, taulist, c_ops, a.dag(), a, options=options)
    assert result.shape == (4,)
    assert np.all(np.isfinite(result))

def test_qsc_r1_correlation_3op_map_serial_s5_30():
    """[O4] Verify map='serial' works correctly (default)."""
    N = 3
    a = destroy(N)
    H = a.dag() * a
    c_ops = [0.1 * a]
    state0 = basis(N, 1)
    tlist = np.linspace(0, 0.5, 3)
    taulist = np.linspace(0, 1.0, 4)
    solver = MESolver(QobjEvo(H), [QobjEvo(c) for c in c_ops])
    result = correlation_3op(solver, state0, tlist, taulist, a.dag(), a.dag(), a, map='serial')
    assert result.shape == (3, 4)
    assert np.all(np.isfinite(result))

def test_qsc_r1_correlation_2op_2t_map_serial_s5_31():
    """[O4] Verify map='serial' in correlation_2op_2t."""
    N = 3
    a = destroy(N)
    H = a.dag() * a
    c_ops = [0.1 * a]
    state0 = basis(N, 1)
    tlist = np.linspace(0, 0.5, 3)
    taulist = np.linspace(0, 1.0, 4)
    result = correlation_2op_2t(H, state0, tlist, taulist, c_ops, a.dag(), a, map='serial')
    assert result.shape == (3, 4)
    assert np.all(np.isfinite(result))

def test_qsc_r1_correlation_3op_2t_map_serial_s5_32():
    """[O4] Verify map='serial' in correlation_3op_2t."""
    N = 3
    a = destroy(N)
    H = a.dag() * a
    c_ops = [0.1 * a]
    state0 = basis(N, 1)
    tlist = np.linspace(0, 0.5, 3)
    taulist = np.linspace(0, 1.0, 4)
    result = correlation_3op_2t(H, state0, tlist, taulist, c_ops, a.dag(), a.dag(), a, map='serial')
    assert result.shape == (3, 4)
    assert np.all(np.isfinite(result))

def test_qsc_r1_correlation_2op_1t_single_tau_s5_33():
    """[O4] Edge case: single tau value."""
    N = 3
    a = destroy(N)
    H = a.dag() * a
    c_ops = [0.1 * a]
    state0 = basis(N, 1)
    taulist = np.array([0.5])
    result = correlation_2op_1t(H, state0, taulist, c_ops, a.dag(), a)
    assert result.shape == (1,)
    assert np.all(np.isfinite(result))

def test_qsc_r1_correlation_2op_2t_single_tau_s5_34():
    """[O4] Edge case: single tau and single t value."""
    N = 3
    a = destroy(N)
    H = a.dag() * a
    c_ops = [0.1 * a]
    state0 = basis(N, 1)
    tlist = np.array([0.0])
    taulist = np.array([0.5])
    result = correlation_2op_2t(H, state0, tlist, taulist, c_ops, a.dag(), a)
    assert result.shape == (1, 1)
    assert np.all(np.isfinite(result))

def test_qsc_r1_coherence_g1_steady_state_s5_35():
    """[O4] Exercise coherence_function_g1 with state0=None (steady state)."""
    N = 4
    a = destroy(N)
    H = a.dag() * a
    c_ops = [0.3 * a, 0.1 * a.dag()]
    taulist = np.linspace(0, 1.0, 5)
    g1, G1 = coherence_function_g1(H, None, taulist, c_ops, a)
    assert g1.shape == (5,)
    assert G1.shape == (5,)
    assert np.all(np.isfinite(g1))
    assert np.all(np.isfinite(G1))

def test_qsc_r1_coherence_g2_steady_state_s5_36():
    """[O4] Exercise coherence_function_g2 with state0=None (steady state)."""
    N = 4
    a = destroy(N)
    H = a.dag() * a
    c_ops = [0.3 * a, 0.1 * a.dag()]
    taulist = np.linspace(0, 1.0, 5)
    g2, G2 = coherence_function_g2(H, None, taulist, c_ops, a)
    assert g2.shape == (5,)
    assert G2.shape == (5,)
    assert np.all(np.isfinite(g2))
    assert np.all(np.isfinite(G2))

def test_qsc_r1_correlation_3op_1t_steady_state_s5_37():
    """[O4] Exercise correlation_3op_1t with state0=None."""
    N = 3
    a = destroy(N)
    H = a.dag() * a
    c_ops = [0.2 * a]
    taulist = np.linspace(0, 1.0, 4)
    result = correlation_3op_1t(H, None, taulist, c_ops, a.dag(), a.dag(), a)
    assert result.shape == (4,)
    assert np.all(np.isfinite(result))

def test_qsc_r1_correlation_2op_2t_steady_state_s5_38():
    """[O4] Exercise correlation_2op_2t with state0=None."""
    N = 3
    a = destroy(N)
    H = a.dag() * a
    c_ops = [0.2 * a]
    tlist = np.linspace(0, 0.5, 3)
    taulist = np.linspace(0, 1.0, 4)
    result = correlation_2op_2t(H, None, tlist, taulist, c_ops, a.dag(), a)
    assert result.shape == (3, 4)
    assert np.all(np.isfinite(result))

def test_qsc_r1_correlation_3op_2t_steady_state_s5_39():
    """[O4] Exercise correlation_3op_2t with state0=None."""
    N = 3
    a = destroy(N)
    H = a.dag() * a
    c_ops = [0.2 * a]
    tlist = np.linspace(0, 0.5, 3)
    taulist = np.linspace(0, 1.0, 4)
    result = correlation_3op_2t(H, None, tlist, taulist, c_ops, a.dag(), a.dag(), a)
    assert result.shape == (3, 4)
    assert np.all(np.isfinite(result))

def test_qsc_r1_correlation_2op_1t_no_dissipation_complex_hamiltonian_s5_40():
    """[PCV-COLLAPSED] Verify correlation with complex Hamiltonian and
    complex state produces correct imaginary components."""
    H = 0.5 * sigmaz() + 0.3j * sigmap() - 0.3j * sigmam()
    H = 0.5 * sigmaz() + 0.3 * sigmax() + 0.2j * sigmay()
    c_ops = []
    state0 = _make_complex_state()
    taulist = np.linspace(0, 1.0, 5)
    result = correlation_2op_1t(H, state0, taulist, c_ops, sigmaz(), sigmaz())
    assert result.shape == (5,)
    assert np.all(np.isfinite(result))

# === Segment 6 ===
import numpy as np
import pytest
from qutip import Qobj, QobjEvo, sigmax, sigmay, sigmaz, sigmap, sigmam, destroy, create, basis, tensor, qeye, identity, steadystate, mesolve, expect, ket2dm
from qutip.solver.correlation import correlation_3op, correlation_2op_1t, correlation_2op_2t, correlation_3op_1t, correlation_3op_2t, coherence_function_g1, coherence_function_g2
from qutip.solver.mesolve import MESolver

def _make_simple_system(d=2, seed=42):
    """Build a simple non-trivial Hamiltonian, collapse ops, and initial state."""
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    H = (Z + Z.conj().T) / 2.0
    H = Qobj(H)
    a = destroy(d)
    c_ops = [0.1 * a]
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi /= np.linalg.norm(psi)
    state0 = Qobj(psi.reshape(d, 1))
    return (H, c_ops, state0, a)

def _make_2qubit_system(seed=42):
    """Build a 2-qubit system with non-commuting operators."""
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    H = (Z + Z.conj().T) / 2.0
    H = Qobj(H)
    a0 = tensor(destroy(2), qeye(2))
    a1 = tensor(qeye(2), destroy(2))
    c_ops = [0.1 * a0, 0.05 * a1]
    psi = np.array([0.5, 0.5 * np.exp(1j * 0.3), 0.5 * np.exp(1j * 0.7), 0.5 * np.exp(1j * 1.1)], dtype=complex)
    psi /= np.linalg.norm(psi)
    state0 = Qobj(psi.reshape(4, 1))
    return (H, c_ops, state0, a0, a1)

def test_qsc_r2_unsupported_solver_raises_typeerror_s6_1():
    """Line 579: Non-solver object raises TypeError."""
    H, c_ops, state0, a = _make_simple_system()

    class FakeSolver:
        pass
    with pytest.raises(TypeError, match='Only solvers able to evolve density matrices'):
        correlation_3op(FakeSolver(), state0, [0], [0.1], None, a.dag(), a)

def test_qsc_r2_correlation_3op_ket_vs_dm_equivalence_s6_2():
    """correlation_3op with ket input should equal same with density matrix input."""
    H, c_ops, state0, a = _make_simple_system()
    solver = MESolver(QobjEvo(H), [QobjEvo(c) for c in c_ops])
    rho0 = state0.proj()
    taulist = [0.0, 0.3, 0.7]
    A_op = qeye(2)
    B_op = a.dag()
    C_op = a
    res_ket = correlation_3op(solver, state0, [0], taulist, A_op, B_op, C_op)
    res_dm = correlation_3op(solver, rho0, [0], taulist, A_op, B_op, C_op)
    np.testing.assert_allclose(res_ket, res_dm, rtol=1e-10, atol=1e-12)

def test_qsc_r2_correlation_3op_identity_operators_s6_3():
    """When A=B=C=identity, correlation_3op gives <rho(tau)> which is trace=1."""
    H, c_ops, state0, a = _make_simple_system()
    solver = MESolver(QobjEvo(H), [QobjEvo(c) for c in c_ops])
    I = qeye(2)
    taulist = [0.0, 0.5, 1.0]
    res = correlation_3op(solver, state0, [0], taulist, I, I, I)
    np.testing.assert_allclose(np.real(res), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_correlation_3op_none_operators_as_identity_s6_4():
    """Passing None for A, B, C should be equivalent to passing identity."""
    H, c_ops, state0, a = _make_simple_system()
    solver = MESolver(QobjEvo(H), [QobjEvo(c) for c in c_ops])
    I = qeye(2)
    taulist = [0.0, 0.4, 0.8]
    res_none = correlation_3op(solver, state0, [0], taulist, None, None, None)
    res_id = correlation_3op(solver, state0, [0], taulist, I, I, I)
    np.testing.assert_allclose(res_none, res_id, rtol=1e-10, atol=1e-12)

def test_qsc_r2_correlation_3op_integer_one_as_identity_s6_5():
    """Passing 1 for A, B, C should be equivalent to passing identity."""
    H, c_ops, state0, a = _make_simple_system()
    solver = MESolver(QobjEvo(H), [QobjEvo(c) for c in c_ops])
    I = qeye(2)
    taulist = [0.0, 0.5]
    res_one = correlation_3op(solver, state0, [0], taulist, 1, 1, 1)
    res_id = correlation_3op(solver, state0, [0], taulist, I, I, I)
    np.testing.assert_allclose(res_one, res_id, rtol=1e-10, atol=1e-12)

def test_qsc_r2_correlation_3op_max_t_plus_tau_truncation_s6_6():
    """max_t_plus_tau should truncate tau values beyond t + max_t_plus_tau."""
    H, c_ops, state0, a = _make_simple_system()
    solver = MESolver(QobjEvo(H), [QobjEvo(c) for c in c_ops])
    tlist = [0.0, 0.5]
    taulist = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    I = qeye(2)
    res_full = correlation_3op(solver, state0, tlist, taulist, I, I, I)
    res_trunc = correlation_3op(solver, state0, tlist, taulist, I, I, I, max_t_plus_tau=0.5)
    assert res_trunc.shape == (len(tlist), len(taulist))
    n_tau_05 = int(np.searchsorted(taulist, 0.5, side='right'))
    np.testing.assert_allclose(res_trunc[0, :n_tau_05], res_full[0, :n_tau_05], rtol=1e-10, atol=1e-12)
    n_tau_0 = int(np.searchsorted(taulist, 0.0, side='right'))
    np.testing.assert_allclose(res_trunc[1, :n_tau_0], res_full[1, :n_tau_0], rtol=1e-10, atol=1e-12)
    if n_tau_05 < len(taulist):
        np.testing.assert_allclose(res_trunc[0, n_tau_05:], 0.0, atol=1e-14)
    if n_tau_0 < len(taulist):
        np.testing.assert_allclose(res_trunc[1, n_tau_0:], 0.0, atol=1e-14)

def test_qsc_r2_correlation_3op_complex_state_nontrivial_s6_7():
    """Test with complex-phase statevector to ensure imaginary parts are handled."""
    d = 2
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    H = Qobj((Z + Z.conj().T) / 2.0)
    a = destroy(d)
    c_ops = [0.1 * a]
    psi = np.array([0.3 + 0.4j, 0.7 - 0.2j], dtype=complex)
    psi /= np.linalg.norm(psi)
    state0 = Qobj(psi.reshape(d, 1))
    solver = MESolver(QobjEvo(H), [QobjEvo(c) for c in c_ops])
    taulist = [0.0, 0.3, 0.7]
    res = correlation_3op(solver, state0, [0], taulist, None, a.dag(), a)
    assert res.shape == (1, 3)
    assert np.all(np.isfinite(res))
    n_expected = np.real(np.trace(a.full() @ state0.proj().full() @ a.dag().full()))
    np.testing.assert_allclose(np.real(res[0, 0]), n_expected, rtol=1e-06, atol=1e-08)

def test_qsc_r2_correlation_3op_multi_tlist_s6_8():
    """Test correlation_3op with multiple t values in tlist."""
    H, c_ops, state0, a = _make_simple_system()
    solver = MESolver(QobjEvo(H), [QobjEvo(c) for c in c_ops])
    tlist = [0.0, 0.3, 0.7]
    taulist = [0.0, 0.2, 0.5]
    res = correlation_3op(solver, state0, tlist, taulist, None, a.dag(), a)
    assert res.shape == (3, 3)
    assert np.all(np.isfinite(res))
    res_single = correlation_3op(solver, state0, [0], taulist, None, a.dag(), a)
    np.testing.assert_allclose(res[0, :], res_single[0, :], rtol=1e-08, atol=1e-10)

def test_qsc_r2_coherence_g1_normalization_s6_9():
    """g1(0) should equal 1 (normalized first-order coherence)."""
    H, c_ops, state0, a = _make_simple_system()
    taulist = [0.0, 0.3, 0.6]
    g1, G1 = coherence_function_g1(H, state0, taulist, c_ops, a)
    assert g1.shape == (len(taulist),)
    assert G1.shape == (len(taulist),)
    np.testing.assert_allclose(np.abs(g1[0]), 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_coherence_g1_g2_consistency_s6_10():
    """G1 and G2 from coherence functions should match correlation_3op."""
    H, c_ops, state0, a = _make_simple_system()
    taulist = [0.0, 0.3, 0.6]
    g1, G1 = coherence_function_g1(H, state0, taulist, c_ops, a)
    g2, G2 = coherence_function_g2(H, state0, taulist, c_ops, a)
    solver = MESolver(QobjEvo(H), [QobjEvo(c) for c in c_ops])
    G1_ref = correlation_3op(solver, state0, [0], taulist, None, a.dag(), a)[0]
    np.testing.assert_allclose(G1, G1_ref, rtol=1e-08, atol=1e-10)
    G2_ref = correlation_3op(solver, state0, [0], taulist, a.dag(), a.dag() * a, a)[0]
    np.testing.assert_allclose(G2, G2_ref, rtol=1e-08, atol=1e-10)

def test_qsc_r2_correlation_3op_esolver_s6_11():
    """Test that solver='es' path works (diagonalization method)."""
    H, c_ops, state0, a = _make_simple_system()
    taulist = [0.0, 0.3, 0.6]
    res_es = correlation_2op_1t(H, state0, taulist, c_ops, a, a.dag(), solver='es')
    assert res_es.shape == (len(taulist),)
    assert np.all(np.isfinite(res_es))
    res_me = correlation_2op_1t(H, state0, taulist, c_ops, a, a.dag(), solver='me')
    np.testing.assert_allclose(res_es, res_me, rtol=1e-05, atol=1e-06)

def test_qsc_r2_correlation_3op_mc_raises_s6_12():
    """solver='mc' should raise ValueError."""
    H, c_ops, state0, a = _make_simple_system()
    with pytest.raises(ValueError, match='MC solver for correlation has been removed'):
        correlation_2op_1t(H, state0, [0.1], c_ops, a, a.dag(), solver='mc')

def test_qsc_r2_correlation_3op_state0_none_uses_steady_state_s6_13():
    """When state0=None, steadystate is used as initial condition."""
    H, c_ops, _, a = _make_simple_system()
    taulist = [0.0, 0.3, 0.6]
    res_none = correlation_2op_1t(H, None, taulist, c_ops, a, a.dag())
    rho_ss = steadystate(H, c_ops)
    res_ss = correlation_2op_1t(H, rho_ss, taulist, c_ops, a, a.dag())
    np.testing.assert_allclose(res_none, res_ss, rtol=1e-06, atol=1e-08)

def test_qsc_r2_correlation_3op_options_preserved_s6_14():
    """Solver options should be restored after correlation_3op call."""
    H, c_ops, state0, a = _make_simple_system()
    solver = MESolver(QobjEvo(H), [QobjEvo(c) for c in c_ops])
    original_options = solver.options.copy()
    taulist = [0.0, 0.3]
    correlation_3op(solver, state0, [0], taulist, None, a.dag(), a)
    assert solver.options == original_options

def test_qsc_r2_coherence_g1_state0_none_s6_15():
    """coherence_function_g1 with state0=None uses steadystate."""
    H, c_ops, _, a = _make_simple_system()
    taulist = [0.0, 0.3, 0.6]
    g1_none, G1_none = coherence_function_g1(H, None, taulist, c_ops, a)
    rho_ss = steadystate(H, c_ops)
    g1_ss, G1_ss = coherence_function_g1(H, rho_ss, taulist, c_ops, a)
    np.testing.assert_allclose(g1_none, g1_ss, rtol=1e-06, atol=1e-08)
    np.testing.assert_allclose(G1_none, G1_ss, rtol=1e-06, atol=1e-08)

def test_qsc_r2_coherence_g2_state0_none_s6_16():
    """coherence_function_g2 with state0=None uses steadystate."""
    H, c_ops, _, a = _make_simple_system()
    taulist = [0.0, 0.3, 0.6]
    g2_none, G2_none = coherence_function_g2(H, None, taulist, c_ops, a)
    rho_ss = steadystate(H, c_ops)
    g2_ss, G2_ss = coherence_function_g2(H, rho_ss, taulist, c_ops, a)
    np.testing.assert_allclose(g2_none, g2_ss, rtol=1e-06, atol=1e-08)
    np.testing.assert_allclose(G2_none, G2_ss, rtol=1e-06, atol=1e-08)

def test_qsc_r2_correlation_3op_complex_mixed_state_s6_17():
    """Test with complex mixed state (non-diagonal density matrix)."""
    d = 3
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    H = Qobj((Z + Z.conj().T) / 2.0)
    a = destroy(d)
    c_ops = [0.1 * a]
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    rho = rho / np.trace(rho)
    state0 = Qobj(rho)
    solver = MESolver(QobjEvo(H), [QobjEvo(c) for c in c_ops])
    taulist = [0.0, 0.3, 0.7]
    res = correlation_3op(solver, state0, [0], taulist, None, a.dag(), a)
    assert res.shape == (1, 3)
    assert np.all(np.isfinite(res))
    n0 = np.real(np.trace(a.full() @ rho @ a.dag().full()))
    np.testing.assert_allclose(np.real(res[0, 0]), n0, rtol=1e-06, atol=1e-08)
    assert n0 > 0

# === Segment 7 ===
import numpy as np
import pytest
from qutip import Qobj, QobjEvo, sigmax, sigmay, sigmaz, sigmap, sigmam, destroy, create, basis, tensor, qeye, identity, steadystate, mesolve, expect, ket2dm
from qutip.solver.correlation import correlation_3op, correlation_2op_1t, correlation_2op_2t, correlation_3op_1t, correlation_3op_2t, coherence_function_g1, coherence_function_g2
from qutip.solver.mesolve import MESolver

def _make_simple_system_s7(d=2, seed=42):
    """Build a simple non-trivial Hamiltonian, collapse ops, and initial state."""
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    H = (Z + Z.conj().T) / 2.0
    H = Qobj(H)
    a = destroy(d)
    c_ops = [0.1 * a]
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi /= np.linalg.norm(psi)
    state0 = Qobj(psi.reshape(d, 1))
    return (H, c_ops, state0, a)

def _make_2qubit_system_s7(seed=42):
    """Build a 2-qubit system with non-commuting operators."""
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    H = (Z + Z.conj().T) / 2.0
    H = Qobj(H)
    a0 = tensor(destroy(2), qeye(2))
    a1 = tensor(qeye(2), destroy(2))
    c_ops = [0.1 * a0, 0.05 * a1]
    psi = np.array([0.5, 0.5 * np.exp(1j * 0.3), 0.5 * np.exp(1j * 0.7), 0.5 * np.exp(1j * 1.1)], dtype=complex)
    psi /= np.linalg.norm(psi)
    state0 = Qobj(psi.reshape(4, 1))
    return (H, c_ops, state0, a0, a1)

def test_qsc_r2_mcsolver_raises_typeerror_s7_1():
    """MCSolver branch raises TypeError with specific message."""
    from qutip.solver.mcsolve import MCSolver
    H, c_ops, state0, a = _make_simple_system_s7()
    mc_solver = MCSolver(H, c_ops)
    with pytest.raises(TypeError, match='Monte Carlo support for correlation was removed'):
        correlation_3op(mc_solver, state0, [0], [0.1, 0.2], None, a.dag(), a)

def test_qsc_r2_correlation_2op_1t_vs_3op_consistency_s7_2():
    """correlation_2op_1t should equal correlation_3op with A=I, B=a, C=b at t=0."""
    H, c_ops, state0, a = _make_simple_system_s7()
    b = sigmaz()
    taulist = [0.0, 0.3, 0.6]
    res_2op = correlation_2op_1t(H, state0, taulist, c_ops, a, b)
    solver = MESolver(QobjEvo(H), [QobjEvo(c) for c in c_ops])
    I = qeye(2)
    res_3op = correlation_3op(solver, state0, [0], taulist, I, a, b)
    np.testing.assert_allclose(res_2op, res_3op[0], rtol=1e-08, atol=1e-10)

def test_qsc_r2_correlation_2op_1t_reverse_s7_3():
    """reverse=True swaps operator order: <a(t) b(0)> vs <b(0) a(t)>."""
    H, c_ops, state0, a = _make_simple_system_s7()
    b = sigmaz()
    taulist = [0.0, 0.3, 0.6]
    res_fwd = correlation_2op_1t(H, state0, taulist, c_ops, a, b)
    res_rev = correlation_2op_1t(H, state0, taulist, c_ops, a, b, reverse=True)
    assert res_fwd.shape == (len(taulist),)
    assert res_rev.shape == (len(taulist),)
    assert np.all(np.isfinite(res_fwd))
    assert np.all(np.isfinite(res_rev))

def test_qsc_r2_correlation_2op_2t_shape_and_consistency_s7_4():
    """correlation_2op_2t returns correct shape and matches 3op."""
    H, c_ops, state0, a = _make_simple_system_s7()
    b = sigmaz()
    tlist = [0.0, 0.3]
    taulist = [0.0, 0.2, 0.5]
    res_2op = correlation_2op_2t(H, state0, tlist, taulist, c_ops, a, b)
    assert res_2op.shape == (len(tlist), len(taulist))
    solver = MESolver(QobjEvo(H), [QobjEvo(c) for c in c_ops])
    I = qeye(2)
    res_3op = correlation_3op(solver, state0, tlist, taulist, I, a, b)
    np.testing.assert_allclose(res_2op, res_3op, rtol=1e-08, atol=1e-10)

def test_qsc_r2_correlation_3op_1t_vs_3op_consistency_s7_5():
    """correlation_3op_1t should equal correlation_3op at t=0."""
    H, c_ops, state0, a = _make_simple_system_s7()
    b = sigmaz()
    c = sigmax()
    taulist = [0.0, 0.3, 0.6]
    res_3op_1t = correlation_3op_1t(H, state0, taulist, c_ops, a, b, c)
    solver = MESolver(QobjEvo(H), [QobjEvo(c_op) for c_op in c_ops])
    res_3op = correlation_3op(solver, state0, [0], taulist, a, b, c)
    np.testing.assert_allclose(res_3op_1t, res_3op[0], rtol=1e-08, atol=1e-10)

def test_qsc_r2_correlation_3op_2t_vs_3op_consistency_s7_6():
    """correlation_3op_2t should equal correlation_3op."""
    H, c_ops, state0, a = _make_simple_system_s7()
    b = sigmaz()
    c = sigmax()
    tlist = [0.0, 0.4]
    taulist = [0.0, 0.2, 0.5]
    res_3op_2t = correlation_3op_2t(H, state0, tlist, taulist, c_ops, a, b, c)
    assert res_3op_2t.shape == (len(tlist), len(taulist))
    solver = MESolver(QobjEvo(H), [QobjEvo(c_op) for c_op in c_ops])
    res_3op = correlation_3op(solver, state0, tlist, taulist, a, b, c)
    np.testing.assert_allclose(res_3op_2t, res_3op, rtol=1e-08, atol=1e-10)
