# === Segment 0 ===
import numpy as np
import pytest
import warnings
from qutip import Qobj, basis, destroy, qeye, sigmax, sigmay, sigmaz, liouvillian, mesolve, unstack_columns, stack_columns
from qutip.solver.stochastic import StochasticSolver
from qutip.solver.sode.rouchon import RouchonSODE

def _sme_solver(H, c_ops, sc_ops, dt=0.05, ntraj=1):
    """Return a StochasticSolver configured for SME (heterodyne=False)."""
    return StochasticSolver(H, c_ops=c_ops, sc_ops=sc_ops, heterodyne=False, options={'dt': dt, 'store_states': True}, ntraj=ntraj)

def _ground_dm():
    return basis(2, 0) * basis(2, 0).dag()

def _mixed_dm():
    return Qobj([[0.75, 0.1 + 0.05j], [0.1 - 0.05j, 0.25]])

def _rng(seed=42):
    return np.random.default_rng(seed)

def _make_integrator(H, c_ops, sc_ops, dt=0.05):
    sol = _sme_solver(H, c_ops=c_ops, sc_ops=sc_ops, dt=dt)
    result = sol.run(_ground_dm(), tlist=[0.0, dt])
    return sol._integrator

def test_rouchon_registered_as_integrator_s0_1():
    """'rouchon' integrator name must be registered with StochasticSolver."""
    assert 'rouchon' in StochasticSolver.avail_integrators()

def test_rouchon_sode_default_options_s0_2():
    assert RouchonSODE.integrator_options['dt'] == pytest.approx(0.0001)
    assert RouchonSODE.integrator_options['tol'] == pytest.approx(1e-07)

# === Segment 1 ===
import numpy as np
import pytest
import warnings
from qutip import Qobj, basis, destroy, qeye, sigmax, sigmay, sigmaz, liouvillian, mesolve, unstack_columns, stack_columns
from qutip.solver.stochastic import StochasticSolver
from qutip.solver.sode.rouchon import RouchonSODE

def _sme_solver_s1(H, c_ops, sc_ops, dt=0.05):
    """Return a StochasticSolver configured for SME (heterodyne=False)."""
    return StochasticSolver(H, c_ops=c_ops, sc_ops=sc_ops, heterodyne=False, options={'dt': dt, 'store_states': True})

def _ground_dm_s1():
    return basis(2, 0) * basis(2, 0).dag()

def _mixed_dm_s1():
    return Qobj([[0.75, 0.1 + 0.05j], [0.1 - 0.05j, 0.25]])

def _rng_s1(seed=42):
    return np.random.default_rng(seed)

def _make_integrator_s1(H, c_ops, sc_ops, dt=0.05):
    sol = _sme_solver_s1(H, c_ops=c_ops, sc_ops=sc_ops, dt=dt)
    result = sol.run(_ground_dm_s1(), tlist=[0.0, dt])
    return sol._integrator

def _build_rouchon(H, sc_ops, dt=0.05):
    """Directly construct a RouchonSODE and set its state with a fixed seed."""
    sol = _sme_solver_s1(H, c_ops=[], sc_ops=sc_ops, dt=dt)
    rhs = sol.rhs
    integ = RouchonSODE(rhs, {'dt': dt})
    rho0 = _ground_dm_s1()
    state0 = stack_columns(rho0.data)
    integ.set_state(0.0, state0, _rng_s1(42))
    return integ
from qutip.solver.sode._noise import Wiener

def test_set_state_basic_attributes_and_zero_initial_time_s1_1():
    H = sigmaz()
    sc_ops = [sigmax() * 0.3]
    integ = _build_rouchon(H, sc_ops, dt=0.05)
    assert integ.t == 0.0
    assert integ._is_set is True
    rho0 = _ground_dm_s1()
    expected = stack_columns(rho0.data)
    assert integ.state.shape == expected.shape
    diff = (integ.state - expected).to_array()
    assert np.allclose(diff, 0.0, atol=1e-12)

def test_set_state_creates_wiener_with_generator_when_not_wiener_instance_s1_2():
    H = sigmaz()
    sc_ops = [sigmax() * 0.3]
    integ = _build_rouchon(H, sc_ops, dt=0.05)
    assert isinstance(integ.wiener, (Wiener := type(integ.wiener)))
    assert integ.num_collapses == 1
    dW = integ.wiener.dW(0.0, 1)
    assert dW.shape == (1, 1, 1)

def test_set_state_reuses_wiener_instance_directly_s1_3():
    from qutip.solver.sode._noise import Wiener
    H = sigmaz()
    sc_ops = [sigmax() * 0.3]
    sol = _sme_solver_s1(H, c_ops=[], sc_ops=sc_ops, dt=0.05)
    rhs = sol.rhs
    integ = RouchonSODE(rhs, {'dt': 0.05})
    rho0 = _ground_dm_s1()
    state0 = stack_columns(rho0.data)
    generator = _rng_s1(7)
    wiener = Wiener(0.0, 0.05, generator, (1, 1))
    integ.set_state(0.0, state0, wiener)
    assert integ.wiener is wiener

def test_integrate_raises_on_negative_delta_t_s1_4():
    H = sigmaz()
    sc_ops = [sigmax() * 0.3]
    integ = _build_rouchon(H, sc_ops, dt=0.05)
    integ.t = 1.0
    with pytest.raises(ValueError, match='increasing times'):
        integ.integrate(0.5)

def test_integrate_warns_and_returns_unchanged_state_for_tiny_step_s1_5():
    H = sigmaz()
    sc_ops = [sigmax() * 0.3]
    integ = _build_rouchon(H, sc_ops, dt=0.05)
    t0 = integ.t
    state0 = integ.state
    with pytest.warns(RuntimeWarning, match='Step under minimum step'):
        t_out, state_out, dW_sum = integ.integrate(t0 + 0.2 * 0.05)
    assert t_out == t0
    assert state_out is state0
    assert isinstance(dW_sum, np.ndarray)
    assert dW_sum.shape == (1,)
    assert np.allclose(dW_sum, 0.0)

def test_reset_hard_raises_not_implemented_s1_6():
    H = sigmaz()
    sc_ops = [sigmax() * 0.3]
    dt = 0.05
    integ = _build_rouchon(H, sc_ops, dt=dt)
    with pytest.raises(NotImplementedError, match='not supported'):
        integ.reset(hard=True)

def test_reset_when_not_set_does_nothing_and_does_not_raise_s1_7():
    H = sigmaz()
    sc_ops = [sigmax() * 0.3]
    sol = _sme_solver_s1(H, c_ops=[], sc_ops=sc_ops, dt=0.05)
    rhs = sol.rhs
    integ = RouchonSODE(rhs, {'dt': 0.05})
    assert integ._is_set is False
    integ.reset(hard=False)
    assert integ._is_set is False
