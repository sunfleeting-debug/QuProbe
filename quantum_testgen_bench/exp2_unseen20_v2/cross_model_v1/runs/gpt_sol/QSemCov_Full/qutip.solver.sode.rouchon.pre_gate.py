# === Segment 0 ===
from types import SimpleNamespace
import numpy as np
import pytest
from numpy.testing import assert_allclose
from qutip import Qobj, QobjEvo, basis, destroy, ket2dm, liouvillian, qeye, sigmax, sigmay, sigmaz, stack_columns, tensor, unstack_columns
from qutip.solver.sode.rouchon import RouchonSODE, StochasticSolver, Wiener

def _make_rhs(H, sc_ops=(), c_ops=(), issuper=False):
    registrations = []
    rhs = SimpleNamespace(H=H if isinstance(H, QobjEvo) else QobjEvo(H), sc_ops=[op if isinstance(op, QobjEvo) else QobjEvo(op) for op in sc_ops], c_ops=[op if isinstance(op, QobjEvo) else QobjEvo(op) for op in c_ops], issuper=issuper, _register_feedback=registrations.append)
    return (rhs, registrations)

def _initial_state(density=False, composite=False):
    if composite:
        ket = Qobj(np.array([1 + 2j, -2 + 0.5j, 0.7 - 1j, 1.3 + 0.2j]), dims=[[2, 2], [1, 1]]).unit()
        if density:
            other = Qobj(np.array([0.4j, 1 - 0.3j, -0.6 + 0.8j, 0.9]), dims=[[2, 2], [1, 1]]).unit()
    else:
        ket = Qobj(np.array([1 + 2j, -0.7 + 0.4j])).unit()
        if density:
            other = Qobj(np.array([0.2 - 0.6j, 1 + 0.3j])).unit()
    return 0.73 * ket2dm(ket) + 0.27 * ket2dm(other) if density else ket

def _data_state(state, density):
    return stack_columns(state.data) if density else state.data.copy()

def _matrix_state(data, density):
    return (unstack_columns(data) if density else data).to_array()

def _reference_step(rhs, state, t, dt, dw):
    """Independent dense implementation of the normalized Rouchon map."""
    H = rhs.H(t).full()
    monitored = [op(t).full() for op in rhs.sc_ops]
    unmonitored = [op(t).full() for op in rhs.c_ops]
    drift = -1j * H
    for op in monitored + unmonitored:
        drift = drift - 0.5 * op.conj().T @ op
    measurements = []
    for op, increment in zip(monitored, dw):
        observable = op + op.conj().T
        if rhs.issuper:
            mean = np.trace(observable @ state)
        else:
            mean = (state.conj().T @ observable @ state).item()
        measurements.append(mean * dt + increment)
    K = np.eye(H.shape[0], dtype=complex) + dt * drift
    for i, op in enumerate(monitored):
        dy = measurements[i]
        K += dy * op + 0.5 * (dy ** 2 - dt) * (op @ op)
        for j in range(i):
            K += dy * measurements[j] * (monitored[j] @ op)
    if rhs.issuper:
        result = K @ state @ K.conj().T
        for op in unmonitored:
            result += dt * op @ state @ op.conj().T
        return result / np.trace(result)
    result = K @ state
    return result / np.linalg.norm(result)

def _assert_physical(state, density, atol=2e-12):
    if density:
        assert_allclose(state, state.conj().T, atol=atol, rtol=0)
        assert_allclose(np.trace(state), 1, atol=atol, rtol=0)
        assert np.linalg.eigvalsh(state).min() >= -atol
    else:
        assert_allclose(np.vdot(state, state), 1, atol=atol, rtol=0)

def test_defaults_options_are_independent_and_integrator_is_registered_s0_1():
    rhs, _ = _make_rhs(0.3 * sigmaz())
    first = RouchonSODE(rhs, {})
    second = RouchonSODE(rhs, {'dt': 0.03125, 'tol': 2e-08})
    assert first.options['dt'] == 0.0001
    assert first.options['tol'] == 1e-07
    assert second.options['dt'] == 0.03125
    assert second.options['tol'] == 2e-08
    assert first.options is not second.options
    assert first.options is not RouchonSODE.integrator_options
    second.options = {'dt': 0.015625}
    assert second.options['dt'] == 0.015625
    assert second.options['tol'] == 2e-08
    assert first.options['dt'] == 0.0001
    assert RouchonSODE.integrator_options == {'dt': 0.0001, 'tol': 1e-07}
    assert StochasticSolver.avail_integrators()['rouchon'] is RouchonSODE

def test_premade_liouvillian_is_rejected_s0_2():
    rhs, registrations = _make_rhs(liouvillian(0.2 * sigmax(), [0.1 * destroy(2)]), issuper=True)
    with pytest.raises(TypeError, match='premade Liouvillian'):
        RouchonSODE(rhs, {})
    assert registrations == []

@pytest.mark.parametrize('storage', ['dense', 'csr'])
def test_constructed_operators_match_exact_noncommuting_products_s0_3(storage):
    H = (0.3 * sigmax() + 0.17 * sigmay()).to(storage)
    monitored = [(0.2 * destroy(2) + 0.07j * sigmaz()).to(storage), (0.11 * sigmax() + 0.08j * sigmay()).to(storage)]
    unmonitored = [(0.13 * sigmaz()).to(storage)]
    rhs, _ = _make_rhs(H, monitored, unmonitored, issuper=True)
    solver = RouchonSODE(rhs, {})
    expected_drift = -1j * H.full()
    for op in monitored + unmonitored:
        expected_drift -= 0.5 * op.full().conj().T @ op.full()
    assert solver.num_collapses == 2
    assert solver._issuper is True
    assert [len(row) for row in solver.scc] == [1, 2]
    assert_allclose(solver.M(0).full(), expected_drift, atol=1e-14)
    for i, op in enumerate(monitored):
        assert_allclose(solver.cpcds[i](0).full(), op.full() + op.full().conj().T, atol=1e-14)
        for j in range(i + 1):
            assert_allclose(solver.scc[i][j](0).full(), monitored[j].full() @ op.full(), atol=1e-14)

@pytest.mark.parametrize('density', [False, True])
@pytest.mark.parametrize('composite', [False, True])
@pytest.mark.parametrize('storage', ['dense', 'csr'])
def test_multistep_matches_dense_reference_and_preserves_quantum_invariants_s0_4(density, composite, storage):
    dt = 0.015625
    if composite:
        H0 = 0.23 * tensor(sigmax(), sigmay()) + 0.19 * tensor(qeye(2), sigmaz())
        monitored = [0.21 * tensor(destroy(2), qeye(2)), 0.17 * tensor(sigmaz(), sigmax()) + 0.04j * tensor(sigmay(), qeye(2))]
        unmonitored = [0.12 * tensor(qeye(2), destroy(2))] if density else []
    else:
        H0 = 0.23 * sigmax() + 0.19 * sigmay()
        monitored = [0.21 * destroy(2), 0.17 * sigmaz() + 0.04j * sigmay()]
        unmonitored = [0.12 * destroy(2)] if density else []
    H = QobjEvo([H0.to(storage), [0.09 * H0.to(storage), lambda t: np.cos(1.7 * t)]])
    rhs, registrations = _make_rhs(H, [op.to(storage) for op in monitored], [op.to(storage) for op in unmonitored], density)
    solver = RouchonSODE(rhs, {'dt': dt})
    initial = _initial_state(density, composite)
    solver.set_state(0.125, _data_state(initial, density), np.random.default_rng(42))
    assert registrations == [solver.wiener]
    assert solver._is_set
    expected = initial.full()
    start = solver.t
    for step_count in (1, 3, 2):
        increments = solver.wiener.dW(start, step_count)[:, 0, :].copy()
        for index, increment in enumerate(increments):
            expected = _reference_step(rhs, expected, start + index * dt, dt, increment)
        t, actual, noise = solver.integrate(start + step_count * dt)
        assert t == start + step_count * dt
        assert_allclose(noise, increments.sum(axis=0), atol=1e-15, rtol=0)
        matrix = _matrix_state(actual, density)
        assert_allclose(matrix, expected, atol=3e-13, rtol=3e-13)
        _assert_physical(matrix, density)
        start = t

@pytest.mark.parametrize('density', [False, True])
def test_no_collapse_map_matches_normalized_euler_and_short_time_unitary_s0_5(density):
    dt = 1 / 4096
    H = 0.31 * sigmax() + 0.27 * sigmay() - 0.13 * sigmaz()
    rhs, _ = _make_rhs(H, issuper=density)
    solver = RouchonSODE(rhs, {'dt': dt})
    initial = _initial_state(density)
    solver.set_state(0, _data_state(initial, density), np.random.default_rng(42))
    expected = initial.full()
    for index in range(8):
        expected = _reference_step(rhs, expected, index * dt, dt, [])
    t, result, noise = solver.integrate(8 * dt)
    actual = _matrix_state(result, density)
    U = (-1j * H * t).expm().full()
    exact = U @ initial.full()
    if density:
        exact = exact @ U.conj().T
    assert t == 8 * dt
    assert noise.shape == (0,)
    assert_allclose(actual, expected, atol=2e-13, rtol=2e-13)
    assert_allclose(actual, exact, atol=3e-07, rtol=0)
    _assert_physical(actual, density)

def test_unmonitored_decay_has_exact_one_step_population_update_s0_6():
    dt = 0.03125
    rate = 0.7
    rho = ket2dm(basis(2, 1))
    rhs, _ = _make_rhs(0 * sigmaz(), c_ops=[np.sqrt(rate) * destroy(2)], issuper=True)
    solver = RouchonSODE(rhs, {'dt': dt})
    solver.set_state(0, stack_columns(rho.data), np.random.default_rng(42))
    _, result, noise = solver.integrate(dt)
    excited_weight = (1 - rate * dt / 2) ** 2
    ground_weight = rate * dt
    expected = np.diag([ground_weight, excited_weight])
    expected /= ground_weight + excited_weight
    assert noise.shape == (0,)
    assert_allclose(unstack_columns(result).to_array(), expected, atol=1e-14)
    _assert_physical(unstack_columns(result).to_array(), True)

@pytest.mark.parametrize('fraction', [0, 0.49])
def test_under_minimum_step_warns_and_leaves_state_and_time_unchanged_s0_7(fraction):
    dt = 0.03125
    rhs, _ = _make_rhs(0.2 * sigmay(), [0.1 * sigmax()])
    solver = RouchonSODE(rhs, {'dt': dt})
    initial = _initial_state()
    solver.set_state(0.25, initial.data.copy(), np.random.default_rng(42))
    original = solver.state
    with pytest.warns(RuntimeWarning, match='Step under minimum step'):
        t, state, noise = solver.integrate(0.25 + fraction * dt)
    assert t == solver.t == 0.25
    assert state is original
    assert solver.state is original
    assert_allclose(state.to_array(), initial.full(), atol=0, rtol=0)
    assert_allclose(noise, [0], atol=0, rtol=0)

def test_decreasing_time_is_rejected_without_mutating_state_s0_8():
    rhs, _ = _make_rhs(sigmaz(), [0.1 * sigmax()])
    solver = RouchonSODE(rhs, {'dt': 0.03125})
    initial = _initial_state()
    solver.set_state(0.25, initial.data.copy(), np.random.default_rng(42))
    with pytest.raises(ValueError, match='increasing times'):
        solver.integrate(0.125)
    assert solver.t == 0.25
    assert_allclose(solver.state.to_array(), initial.full(), atol=0, rtol=0)

@pytest.mark.parametrize(('requested_steps', 'actual_steps'), [(1.49, 1), (1.51, 2), (2.5, 2), (2.75, 3)])
def test_requested_time_rounds_to_nearest_internal_step_s0_9(requested_steps, actual_steps):
    dt = 0.03125
    rhs, _ = _make_rhs(0.2 * sigmay(), [0.13 * destroy(2)])
    solver = RouchonSODE(rhs, {'dt': dt})
    initial = _initial_state()
    solver.set_state(0, initial.data.copy(), np.random.default_rng(42))
    increments = solver.wiener.dW(0, actual_steps)[:, 0, :].copy()
    expected = initial.full()
    for index, increment in enumerate(increments):
        expected = _reference_step(rhs, expected, index * dt, dt, increment)
    t, state, noise = solver.integrate(requested_steps * dt)
    assert t == actual_steps * dt
    assert_allclose(noise, increments.sum(axis=0), atol=1e-15, rtol=0)
    assert_allclose(state.to_array(), expected, atol=2e-13, rtol=2e-13)

@pytest.mark.parametrize('density', [False, True])
def test_copy_argument_controls_aliasing_without_changing_results_s0_10(density):
    dt = 0.015625
    rhs, _ = _make_rhs(0.3 * sigmay(), [0.12 * sigmax()], issuper=density)
    solver = RouchonSODE(rhs, {'dt': dt})
    initial = _initial_state(density)
    solver.set_state(0, _data_state(initial, density), np.random.default_rng(42))
    _, copied, _ = solver.integrate(dt, copy=True)
    assert copied is not solver.state
    assert_allclose(copied.to_array(), solver.state.to_array(), atol=0, rtol=0)
    saved = copied.to_array().copy()
    _, aliased, _ = solver.integrate(2 * dt, copy=False)
    assert aliased is solver.state
    assert_allclose(aliased.to_array(), solver.state.to_array(), atol=0, rtol=0)
    assert_allclose(copied.to_array(), saved, atol=0, rtol=0)
    _assert_physical(_matrix_state(aliased, density), density)

@pytest.mark.parametrize('density', [False, True])
def test_existing_wiener_and_soft_reset_preserve_noise_and_trajectory_s0_11(density):
    dt = 0.015625
    rhs, registrations = _make_rhs(0.2 * sigmax() + 0.1 * sigmaz(), [0.13 * destroy(2)], issuper=density)
    initial = _initial_state(density)
    noise = Wiener(0, dt, np.random.default_rng(42), (1, 1))
    solver = RouchonSODE(rhs, {'dt': dt})
    solver.set_state(0, _data_state(initial, density), noise)
    assert solver.wiener is noise
    solver.integrate(2 * dt)
    before = solver.state.to_array().copy()
    old_t = solver.t
    solver.reset()
    assert solver.t == old_t
    assert solver.wiener is noise
    assert registrations == [noise, noise]
    assert_allclose(solver.state.to_array(), before, atol=0, rtol=0)
    reference = RouchonSODE(rhs, {'dt': dt})
    reference.set_state(0, _data_state(initial, density), np.random.default_rng(42))
    reference.integrate(2 * dt)
    expected_t, expected_state, expected_noise = reference.integrate(5 * dt)
    actual_t, actual_state, actual_noise = solver.integrate(5 * dt)
    assert actual_t == expected_t == 5 * dt
    assert_allclose(actual_noise, expected_noise, atol=0, rtol=0)
    assert_allclose(actual_state.to_array(), expected_state.to_array(), atol=2e-13, rtol=0)
    _assert_physical(_matrix_state(actual_state, density), density)

@pytest.mark.parametrize('initialized', [False, True])
def test_hard_reset_is_explicitly_unsupported_s0_12(initialized):
    rhs, _ = _make_rhs(0.2 * sigmaz())
    solver = RouchonSODE(rhs, {'dt': 0.03125})
    if initialized:
        initial = _initial_state()
        solver.set_state(0.125, initial.data.copy(), np.random.default_rng(42))
        before = solver.state.to_array().copy()
    with pytest.raises(NotImplementedError, match='not supported'):
        solver.reset(hard=True)
    if initialized:
        assert solver.t == 0.125
        assert_allclose(solver.state.to_array(), before, atol=0, rtol=0)

def test_soft_reset_before_initialization_does_not_register_feedback_s0_13():
    rhs, registrations = _make_rhs(0.2 * sigmaz())
    solver = RouchonSODE(rhs, {'dt': 0.03125})
    solver.reset()
    assert registrations == []
    assert solver.options['dt'] == 0.03125
    initial = _initial_state()
    solver.set_state(0, initial.data.copy(), np.random.default_rng(42))
    _, result, noise = solver.integrate(0.03125)
    expected = _reference_step(rhs, initial.full(), 0, 0.03125, [])
    assert noise.shape == (0,)
    assert_allclose(result.to_array(), expected, atol=2e-13, rtol=0)

# === Segment 1 ===
from types import SimpleNamespace
import numpy as np
import pytest
from numpy.testing import assert_allclose
from qutip import Qobj, QobjEvo, liouvillian, smesolve, ssesolve, stack_columns, unstack_columns
from qutip.solver.sode.rouchon import RouchonSODE, StochasticSolver, Wiener

def _qsc_r1_linear_coefficient(slope):

    def coefficient(t):
        return 1.0 + slope * t
    return coefficient

def _qsc_r1_problem(dimension=3, n_sc=3, n_c=2, time_dependent=False, storage='dense', basis_change=None, density=True):
    rng = np.random.default_rng(42)

    def ginibre():
        return rng.normal(size=(dimension, dimension)) + 1j * rng.normal(size=(dimension, dimension))
    z0, z1 = (ginibre(), ginibre())
    h0 = 0.19 * (z0 + z0.conj().T)
    h1 = 0.11 * (z1 + z1.conj().T)
    cs = [0.14 * ginibre() for _ in range(n_c)]
    ss = [0.21 * ginibre() for _ in range(n_sc)]
    if basis_change is not None:
        v = basis_change

        def transform(a):
            return v @ a @ v.conj().T
        h0, h1 = (transform(h0), transform(h1))
        cs = [transform(c) for c in cs]
        ss = [transform(s) for s in ss]
    c_slopes = [(0.11 + 0.17j) * (i + 1) for i in range(n_c)]
    s_slopes = [(-0.13 + 0.23j) * (i + 1) for i in range(n_sc)]

    def matrices_at(t):
        if not time_dependent:
            return (h0, cs, ss)
        return (h0 + (0.29 + np.sin(1.7 * t)) * h1, [(1.0 + slope * t) * c for slope, c in zip(c_slopes, cs)], [(1.0 + slope * t) * s for slope, s in zip(s_slopes, ss)])

    def q(a):
        return Qobj(a).to(storage)
    if time_dependent:
        h_evo = QobjEvo([q(h0), [q(h1), lambda t: 0.29 + np.sin(1.7 * t)]])
        c_evos = [QobjEvo([[q(c), _qsc_r1_linear_coefficient(slope)]]) for c, slope in zip(cs, c_slopes)]
        s_evos = [QobjEvo([[q(s), _qsc_r1_linear_coefficient(slope)]]) for s, slope in zip(ss, s_slopes)]
    else:
        h_evo = QobjEvo(q(h0))
        c_evos = [QobjEvo(q(c)) for c in cs]
        s_evos = [QobjEvo(q(s)) for s in ss]
    registrations = []
    rhs = SimpleNamespace(H=h_evo, c_ops=c_evos, sc_ops=s_evos, issuper=density, _register_feedback=registrations.append)
    return (rhs, matrices_at, registrations)

def _qsc_r1_initial(dimension, density):
    if density:
        rng = np.random.default_rng(2718)
        a = rng.normal(size=(dimension, dimension)) + 1j * rng.normal(size=(dimension, dimension))
        rho = a @ a.conj().T
        return rho / np.trace(rho).real
    indices = np.arange(dimension)
    psi = ((indices + 1.0) * np.exp(1j * (0.37 * indices + 0.11 * indices ** 2)))[:, None]
    return psi / np.linalg.norm(psi)

def _qsc_r1_state_data(state, density):
    data = Qobj(state).to('dense').data
    return stack_columns(data) if density else data

def _qsc_r1_read_state(data, density):
    return (unstack_columns(data) if density else data).to_array()

def _qsc_r1_y(dimension):
    y = np.zeros((dimension, dimension), dtype=complex)
    y[0, 1], y[1, 0] = (-1j, 1j)
    return y

def _qsc_r1_assert_state(actual, expected, density):
    actual_rho = actual if density else actual @ actual.conj().T
    expected_rho = expected if density else expected @ expected.conj().T
    assert_allclose(actual_rho, expected_rho, rtol=2e-10, atol=2e-12)
    assert_allclose(actual_rho, actual_rho.conj().T, rtol=0, atol=2e-12)
    assert_allclose(np.trace(actual_rho), 1.0, rtol=0, atol=2e-12)
    assert np.linalg.eigvalsh(actual_rho).min() >= -2e-12
    y = _qsc_r1_y(actual_rho.shape[0])
    assert_allclose(np.trace(y @ actual_rho), np.trace(y @ expected_rho), rtol=2e-10, atol=2e-12)

def _qsc_r1_reference_step(state, t, dt, dw, matrices_at, density):
    """Independent dense Kraus-polynomial reference for one Rouchon step."""
    h, cs, ss = matrices_at(t)
    rho = state if density else state @ state.conj().T
    dy = np.array([dt * np.trace((s + s.conj().T) @ rho).real + increment for s, increment in zip(ss, dw)])
    drift = -1j * h
    for collapse in (*cs, *ss):
        drift = drift - 0.5 * collapse.conj().T @ collapse
    k = np.eye(h.shape[0], dtype=complex) + dt * drift
    for i, s in enumerate(ss):
        k += dy[i] * s
        k += 0.5 * (dy[i] ** 2 - dt) * (s @ s)
        for j in range(i):
            k += dy[j] * dy[i] * (ss[j] @ s)
    if density:
        out = k @ state @ k.conj().T
        for c in cs:
            out += dt * (c @ state @ c.conj().T)
        return out / np.trace(out)
    out = k @ state
    return out / np.linalg.norm(out)

def _qsc_r1_reference_path(state, t0, dt, increments, matrices_at, density):
    result = state.copy()
    for index, dw in enumerate(increments):
        result = _qsc_r1_reference_step(result, t0 + index * dt, dt, dw, matrices_at, density)
    return result

@pytest.mark.parametrize('storage', ['dense', 'csr'])
@pytest.mark.parametrize('time_dependent', [False, True])
def test_qsc_r1_make_operators_preserves_complex_adjoints_and_product_order_s1_1(storage, time_dependent):
    rhs, matrices_at, registrations = _qsc_r1_problem(storage=storage, time_dependent=time_dependent)
    integrator = RouchonSODE(rhs, {'dt': 1 / 32})
    integrator._make_operators()
    assert registrations == []
    assert integrator.num_collapses == 3
    assert [len(row) for row in integrator.scc] == [1, 2, 3]
    for t in (0.0, 0.271, 0.613):
        h, cs, ss = matrices_at(t)
        assert np.linalg.norm(ss[0] - ss[0].conj().T) > 0.1
        assert np.linalg.norm(ss[0] - ss[0].T) > 0.1
        assert np.linalg.norm(ss[0] @ ss[1] - ss[1] @ ss[0]) > 0.001
        expected_m = -1j * h
        for collapse in (*cs, *ss):
            expected_m -= 0.5 * collapse.conj().T @ collapse
        assert_allclose(integrator.H(t).full(), h, rtol=1e-12, atol=1e-12)
        assert_allclose(integrator.M(t).full(), expected_m, rtol=1e-12, atol=1e-12)
        for i, s in enumerate(ss):
            expected_quadrature = s + s.conj().T
            assert np.linalg.norm(expected_quadrature.imag) > 0.001
            assert_allclose(integrator.cpcds[i](t).full(), expected_quadrature, rtol=1e-12, atol=1e-12)
            for j in range(i + 1):
                assert_allclose(integrator.scc[i][j](t).full(), ss[j] @ s, rtol=1e-12, atol=1e-12)

@pytest.mark.parametrize('density,dimension,n_sc,n_c,time_dependent,storage', [(False, 2, 1, 0, False, 'dense'), (False, 3, 3, 0, True, 'csr'), (False, 4, 0, 0, True, 'dense'), (True, 2, 1, 0, True, 'csr'), (True, 3, 3, 2, True, 'dense'), (True, 4, 3, 2, False, 'csr'), (True, 3, 0, 2, False, 'csr'), (True, 3, 0, 0, True, 'dense')])
def test_qsc_r1_step_matches_dense_reference_with_reused_work_buffers_s1_2(density, dimension, n_sc, n_c, time_dependent, storage):
    rhs, matrices_at, registrations = _qsc_r1_problem(dimension=dimension, n_sc=n_sc, n_c=n_c, time_dependent=time_dependent, storage=storage, density=density)
    initial = _qsc_r1_initial(dimension, density)
    t0, dt = (0.375, 1 / 32)
    integrator = RouchonSODE(rhs, {'dt': dt})
    integrator.set_state(t0, _qsc_r1_state_data(initial, density), np.random.default_rng(42))
    assert len(registrations) == 1
    assert registrations[0] is integrator.wiener
    step_input = Qobj(initial).to('dense').data
    dw = np.array([0.14, -0.095, 0.071])[:n_sc]
    expected = _qsc_r1_reference_step(initial, t0, dt, dw, matrices_at, density)
    actual = integrator._step(t0, step_input, dt, dw)
    _qsc_r1_assert_state(actual.to_array(), expected, density)
    _qsc_r1_assert_state(step_input.to_array(), initial, density)
    second_dw = -0.7 * dw[::-1]
    expected_second = _qsc_r1_reference_step(expected, t0 + dt, dt, second_dw, matrices_at, density)
    actual_second = integrator._step(t0 + dt, actual, dt, second_dw)
    _qsc_r1_assert_state(actual_second.to_array(), expected_second, density)
    _qsc_r1_assert_state(step_input.to_array(), initial, density)

@pytest.mark.parametrize('density', [False, True])
@pytest.mark.parametrize('requested_steps,actual_steps', [(0.75, 1), (1.0, 1), (1.25, 1), (1.5, 1), (1.75, 2), (3.25, 3), (3.75, 4)])
def test_qsc_r1_integrate_rounding_noise_sum_and_complex_state_s1_3(density, requested_steps, actual_steps):
    rhs, matrices_at, registrations = _qsc_r1_problem(n_sc=2, n_c=2 if density else 0, time_dependent=True, density=density)
    initial = _qsc_r1_initial(3, density)
    t0, dt = (0.125, 1 / 32)
    noise = Wiener(t0, dt, np.random.default_rng(42), (1, 2))
    increments = noise.dW(t0, actual_steps)[:, 0, :].copy()
    integrator = RouchonSODE(rhs, {'dt': dt})
    generator = noise if density else np.random.default_rng(42)
    integrator.set_state(t0, _qsc_r1_state_data(initial, density), generator)
    if density:
        assert integrator.wiener is noise
    assert registrations[-1] is integrator.wiener
    actual_t, actual_data, summed_noise = integrator.integrate(t0 + requested_steps * dt)
    expected = _qsc_r1_reference_path(initial, t0, dt, increments, matrices_at, density)
    assert actual_t == t0 + actual_steps * dt
    assert integrator.t == actual_t
    assert_allclose(summed_noise, increments.sum(axis=0), rtol=0, atol=1e-14)
    _qsc_r1_assert_state(_qsc_r1_read_state(actual_data, density), expected, density)
    _qsc_r1_assert_state(_qsc_r1_read_state(integrator.state, density), expected, density)

@pytest.mark.parametrize('density', [False, True])
def test_qsc_r1_skipped_and_backward_times_leave_state_and_noise_untouched_s1_4(density):
    rhs, matrices_at, _ = _qsc_r1_problem(n_sc=2, n_c=1 if density else 0, time_dependent=True, density=density)
    initial = _qsc_r1_initial(3, density)
    t0, dt = (0.125, 1 / 32)
    integrator = RouchonSODE(rhs, {'dt': dt})
    integrator.set_state(t0, _qsc_r1_state_data(initial, density), np.random.default_rng(402))
    for target in (t0 - dt, t0 - dt / 8):
        with pytest.raises(ValueError) as error:
            integrator.integrate(target)
        assert str(error.value) == 'Stochastic integration need increasing times'
        assert integrator.t == t0
        _qsc_r1_assert_state(_qsc_r1_read_state(integrator.state, density), initial, density)
    for target in (t0, t0 + 0.25 * dt, t0 + 0.49 * dt):
        with pytest.warns(RuntimeWarning) as caught:
            actual_t, actual_data, summed_noise = integrator.integrate(target)
        assert len(caught) == 1
        assert str(caught[0].message) == f'Step under minimum step ({dt}), skipped.'
        assert actual_t == t0
        assert integrator.t == t0
        assert_allclose(summed_noise, np.zeros(2), rtol=0, atol=0)
        _qsc_r1_assert_state(_qsc_r1_read_state(actual_data, density), initial, density)
    reference_noise = Wiener(t0, dt, np.random.default_rng(402), (1, 2)).dW(t0, 1)[:, 0, :]
    expected = _qsc_r1_reference_step(initial, t0, dt, reference_noise[0], matrices_at, density)
    actual_t, actual_data, summed_noise = integrator.integrate(t0 + dt)
    assert actual_t == t0 + dt
    assert_allclose(summed_noise, reference_noise[0], rtol=0, atol=1e-14)
    _qsc_r1_assert_state(_qsc_r1_read_state(actual_data, density), expected, density)

@pytest.mark.parametrize('density', [False, True])
def test_qsc_r1_complex_unitary_basis_covariance_s1_5(density):
    rng = np.random.default_rng(123)
    z = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    v, r = np.linalg.qr(z)
    v = v * (np.diag(r) / np.abs(np.diag(r)))
    assert_allclose(v.conj().T @ v, np.eye(3), rtol=0, atol=1e-12)
    assert np.linalg.norm(v - v.conj()) > 0.1
    assert np.linalg.norm(v - v.T) > 0.1
    common = dict(n_sc=3, n_c=2 if density else 0, time_dependent=True, density=density)
    rhs, matrices_at, _ = _qsc_r1_problem(**common)
    rotated_rhs, _, _ = _qsc_r1_problem(**common, basis_change=v)
    initial = _qsc_r1_initial(3, density)
    rotated_initial = v @ initial @ v.conj().T if density else v @ initial
    t0, dt, count = (0.25, 1 / 64, 4)
    reference_noise = Wiener(t0, dt, np.random.default_rng(42), (1, 3)).dW(t0, count)[:, 0, :]
    expected = _qsc_r1_reference_path(initial, t0, dt, reference_noise, matrices_at, density)
    results = []
    for system, state in ((rhs, initial), (rotated_rhs, rotated_initial)):
        integrator = RouchonSODE(system, {'dt': dt})
        integrator.set_state(t0, _qsc_r1_state_data(state, density), np.random.default_rng(42))
        actual_t, actual_data, summed_noise = integrator.integrate(t0 + count * dt)
        assert actual_t == t0 + count * dt
        assert_allclose(summed_noise, reference_noise.sum(axis=0), rtol=0, atol=1e-14)
        results.append(_qsc_r1_read_state(actual_data, density))
    original, rotated = results
    _qsc_r1_assert_state(original, expected, density)
    transformed = v @ original @ v.conj().T if density else v @ original
    _qsc_r1_assert_state(rotated, transformed, density)

def test_qsc_r1_pure_density_and_ket_trajectories_have_identical_channel_action_s1_6():
    ket_rhs, matrices_at, _ = _qsc_r1_problem(dimension=2, n_sc=3, n_c=0, time_dependent=True, density=False)
    rho_rhs, _, _ = _qsc_r1_problem(dimension=2, n_sc=3, n_c=0, time_dependent=True, density=True)
    psi = _qsc_r1_initial(2, False)
    rho = psi @ psi.conj().T
    assert abs(np.trace(_qsc_r1_y(2) @ rho).real) > 0.1
    t0, dt, count = (0.125, 1 / 64, 4)
    increments = Wiener(t0, dt, np.random.default_rng(42), (1, 3)).dW(t0, count)[:, 0, :]
    expected_psi = _qsc_r1_reference_path(psi, t0, dt, increments, matrices_at, False)
    outputs = []
    for rhs, state, density in ((ket_rhs, psi, False), (rho_rhs, rho, True)):
        integrator = RouchonSODE(rhs, {'dt': dt})
        integrator.set_state(t0, _qsc_r1_state_data(state, density), np.random.default_rng(42))
        actual_t, actual_data, summed_noise = integrator.integrate(t0 + count * dt)
        assert actual_t == t0 + count * dt
        assert_allclose(summed_noise, increments.sum(axis=0), rtol=0, atol=1e-14)
        outputs.append(_qsc_r1_read_state(actual_data, density))
    actual_psi, actual_rho = outputs
    _qsc_r1_assert_state(actual_psi, expected_psi, False)
    _qsc_r1_assert_state(actual_rho, actual_psi @ actual_psi.conj().T, True)
    assert_allclose(np.trace(actual_rho @ actual_rho), 1.0, rtol=0, atol=2e-12)

@pytest.mark.parametrize('density', [False, True])
def test_qsc_r1_reset_resume_and_copy_contract_preserve_the_noise_path_s1_7(density):
    rhs, matrices_at, registrations = _qsc_r1_problem(n_sc=3, n_c=2 if density else 0, time_dependent=True, density=density)
    initial = _qsc_r1_initial(3, density)
    t0, dt = (0.25, 1 / 64)
    noise = Wiener(t0, dt, np.random.default_rng(98), (1, 3))
    increments = noise.dW(t0, 5)[:, 0, :].copy()
    expected_first = _qsc_r1_reference_path(initial, t0, dt, increments[:2], matrices_at, density)
    expected_final = _qsc_r1_reference_path(initial, t0, dt, increments, matrices_at, density)
    integrator = RouchonSODE(rhs, {'dt': dt})
    integrator.set_state(t0, _qsc_r1_state_data(initial, density), noise)
    first_t, first_copy, first_noise = integrator.integrate(t0 + 2 * dt, copy=True)
    assert first_t == t0 + 2 * dt
    assert first_copy is not integrator.state
    assert_allclose(first_noise, increments[:2].sum(axis=0), atol=1e-14)
    _qsc_r1_assert_state(_qsc_r1_read_state(first_copy, density), expected_first, density)
    saved_t, saved_data, saved_generator = integrator.get_state()
    assert saved_t == first_t
    _qsc_r1_assert_state(_qsc_r1_read_state(saved_data, density), expected_first, density)
    integrator.reset()
    assert len(registrations) == 2
    assert registrations[-1] is integrator.wiener
    assert integrator.t == first_t
    _qsc_r1_assert_state(_qsc_r1_read_state(integrator.state, density), expected_first, density)
    with pytest.raises(NotImplementedError) as error:
        integrator.reset(hard=True)
    assert str(error.value) == 'Changing stochastic integrator options is not supported.'
    assert len(registrations) == 2
    assert integrator.t == first_t
    _qsc_r1_assert_state(_qsc_r1_read_state(integrator.state, density), expected_first, density)
    resumed = RouchonSODE(rhs, {'dt': dt})
    resumed.set_state(saved_t, saved_data.copy(), saved_generator)
    for trajectory in (integrator, resumed):
        actual_t, actual_data, summed_noise = trajectory.integrate(t0 + 5 * dt, copy=False)
        assert actual_t == t0 + 5 * dt
        assert actual_data is trajectory.state
        assert_allclose(summed_noise, increments[2:].sum(axis=0), rtol=0, atol=1e-14)
        _qsc_r1_assert_state(_qsc_r1_read_state(actual_data, density), expected_final, density)
    _qsc_r1_assert_state(_qsc_r1_read_state(first_copy, density), expected_first, density)

def test_qsc_r1_options_are_instance_local_and_updated_dt_controls_evolution_s1_8():
    rhs, matrices_at, _ = _qsc_r1_problem(n_sc=2, n_c=1, time_dependent=True)
    defaults = RouchonSODE(rhs, {})
    supplied = {'dt': 1 / 32, 'tol': 3.1e-09}
    customized = RouchonSODE(rhs, supplied)
    assert defaults.options == {'dt': 0.0001, 'tol': 1e-07}
    assert customized.options == supplied
    assert supplied == {'dt': 1 / 32, 'tol': 3.1e-09}
    dt = 1 / 64
    customized.options = {'dt': dt}
    assert customized.options == {'dt': dt, 'tol': 3.1e-09}
    assert defaults.options == {'dt': 0.0001, 'tol': 1e-07}
    assert RouchonSODE.integrator_options == {'dt': 0.0001, 'tol': 1e-07}
    initial = _qsc_r1_initial(3, True)
    t0 = 0.125
    increments = Wiener(t0, dt, np.random.default_rng(42), (1, 2)).dW(t0, 2)[:, 0, :]
    customized.set_state(t0, _qsc_r1_state_data(initial, True), np.random.default_rng(42))
    actual_t, actual_data, summed_noise = customized.integrate(t0 + 1.75 * dt)
    expected = _qsc_r1_reference_path(initial, t0, dt, increments, matrices_at, True)
    assert actual_t == t0 + 2 * dt
    assert_allclose(summed_noise, increments.sum(axis=0), rtol=0, atol=1e-14)
    _qsc_r1_assert_state(_qsc_r1_read_state(actual_data, True), expected, True)

@pytest.mark.parametrize('rebuild', [False, True])
def test_qsc_r1_premade_liouvillian_is_rejected_with_exact_contract_s1_9(rebuild):
    rhs, matrices_at, _ = _qsc_r1_problem(dimension=3, n_sc=2, n_c=1, time_dependent=True)
    h, cs, _ = matrices_at(0.271)
    premade = QobjEvo(liouvillian(Qobj(h), [Qobj(c) for c in cs]))
    if rebuild:
        integrator = RouchonSODE(rhs, {'dt': 1 / 32})
        rhs.H = premade
        with pytest.raises(TypeError) as error:
            integrator._make_operators()
    else:
        rhs.H = premade
        with pytest.raises(TypeError) as error:
            RouchonSODE(rhs, {'dt': 1 / 32})
    assert str(error.value) == "The rouchon stochastic integration method can't use a premade Liouvillian."

@pytest.mark.parametrize('density', [False, True])
def test_qsc_r1_registered_public_solver_matches_discrete_dense_oracle_s1_10(density):
    assert StochasticSolver.avail_integrators()['rouchon'] is RouchonSODE
    rhs, matrices_at, _ = _qsc_r1_problem(dimension=3, n_sc=0, n_c=2 if density else 0, time_dependent=True, density=density)
    initial = _qsc_r1_initial(3, density)
    t0, dt = (0.125, 1 / 64)
    tlist = t0 + np.arange(4) * (2 * dt)
    h_at_zero, _, _ = matrices_at(0.0)
    observables = [_qsc_r1_y(3), np.diag([-0.2, 0.3, 0.9]) + 0.13 * h_at_zero]
    kwargs = dict(sc_ops=[], e_ops=[Qobj(op) for op in observables], ntraj=1, seeds=42, options={'method': 'rouchon', 'dt': dt, 'store_states': True, 'progress_bar': ''})
    if density:
        result = smesolve(rhs.H, Qobj(initial), tlist, c_ops=rhs.c_ops, **kwargs)
    else:
        result = ssesolve(rhs.H, Qobj(initial), tlist, **kwargs)
    expected_states = [initial.copy() if density else initial @ initial.conj().T]
    reference = initial.copy()
    for start in tlist[:-1]:
        reference = _qsc_r1_reference_path(reference, start, dt, np.empty((2, 0)), matrices_at, density)
        expected_states.append(reference.copy() if density else reference @ reference.conj().T)
    assert len(result.states) == len(tlist)
    for state, expected_rho in zip(result.states, expected_states):
        actual = state.full()
        actual_rho = actual @ actual.conj().T if state.isket else actual
        _qsc_r1_assert_state(actual_rho, expected_rho, True)
    expected_expectations = np.array([[np.trace(op @ rho).real for rho in expected_states] for op in observables])
    assert_allclose(np.asarray(result.expect), expected_expectations, rtol=2e-10, atol=2e-12)

# === Segment 2 ===
from types import SimpleNamespace
import numpy as np
import pytest
from numpy.testing import assert_allclose
from qutip import Qobj, QobjEvo, liouvillian, stack_columns
from qutip.solver.sode.rouchon import RouchonSODE, Wiener

def _r2_coefficient(slope):

    def coefficient(t):
        return 1.0 + slope * t
    return coefficient

def _r2_model(density=True, dim=3, time_dependent=False, storage='Dense', n_sc=3, n_c=None, seed=42):
    rng = np.random.default_rng(seed)

    def matrix(scale):
        return scale * (rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim)))
    a, b = (matrix(0.31), matrix(0.17))
    h0 = (a + a.conj().T) / 2
    h1 = (b + b.conj().T) / 2
    if n_c is None:
        n_c = 2 if density else 0
    cs = [matrix(0.11 + 0.03 * i) for i in range(n_c)]
    ss = [matrix(0.16 + 0.025 * i) for i in range(n_sc)]
    c_slopes = [0.09 * (i + 1) - 0.07j * (i + 2) for i in range(n_c)]
    s_slopes = [-0.13 * (i + 1) + 0.11j * (i + 2) for i in range(n_sc)]

    def operator(a):
        return Qobj(a).to(storage)

    def collapse(a, slope):
        if time_dependent:
            return QobjEvo([[operator(a), _r2_coefficient(slope)]])
        return QobjEvo(operator(a))
    h_evo = QobjEvo([operator(h0), [operator(h1), lambda t: t]]) if time_dependent else QobjEvo(operator(h0))
    feedback = []
    rhs = SimpleNamespace(H=h_evo, c_ops=[collapse(a, slope) for a, slope in zip(cs, c_slopes)], sc_ops=[collapse(a, slope) for a, slope in zip(ss, s_slopes)], issuper=density, _register_feedback=feedback.append)

    def at_time(t):
        h = h0 + t * h1 if time_dependent else h0.copy()
        c = [(1 + slope * t if time_dependent else 1) * a for a, slope in zip(cs, c_slopes)]
        s = [(1 + slope * t if time_dependent else 1) * a for a, slope in zip(ss, s_slopes)]
        return (h, c, s)
    if density:
        a = matrix(1.0)
        initial = a @ a.conj().T
        initial /= np.trace(initial)
    else:
        phases = np.array([0.13, 0.67, 1.31, 2.19])[:dim]
        initial = np.arange(1, dim + 1) * np.exp(1j * phases)
        initial = (initial / np.linalg.norm(initial)).reshape(dim, 1)
    return (rhs, at_time, initial, feedback)

def _r2_pack(state, density):
    data = Qobj(state).to('Dense').data
    return stack_columns(data) if density else data

def _r2_drift(h, cs, ss):
    result = -1j * h
    for op in cs + ss:
        result = result - 0.5 * op.conj().T @ op
    return result

def _r2_reference(h, cs, ss, state, dt, dw, density):
    rho = state if density else state @ state.conj().T
    dy = [np.trace((op + op.conj().T) @ rho).real * dt + increment for op, increment in zip(ss, dw)]
    update = np.eye(h.shape[0], dtype=complex) + dt * _r2_drift(h, cs, ss)
    for i, op in enumerate(ss):
        update += dy[i] * op
        update += 0.5 * (dy[i] ** 2 - dt) * (op @ op)
        for j in range(i):
            update += dy[i] * dy[j] * (ss[j] @ op)
    if density:
        result = update @ state @ update.conj().T
        for op in cs:
            result += dt * op @ state @ op.conj().T
        return result / np.trace(result)
    result = update @ state
    return result / np.linalg.norm(result)

def _r2_assert_state(actual, expected, density):
    actual = np.asarray(actual)
    if density:
        rho = actual.reshape(expected.shape, order='F')
        reference = expected
    else:
        vector = actual.reshape(-1)
        ref_vector = expected.reshape(-1)
        assert_allclose(np.vdot(vector, vector), 1.0, atol=2e-12, rtol=2e-11)
        rho = np.outer(vector, vector.conj())
        reference = np.outer(ref_vector, ref_vector.conj())
    assert_allclose(rho, reference, rtol=2e-11, atol=2e-12)
    assert_allclose(rho, rho.conj().T, rtol=2e-11, atol=2e-12)
    assert_allclose(np.trace(rho), 1.0, rtol=2e-11, atol=2e-12)
    assert np.linalg.eigvalsh((rho + rho.conj().T) / 2).min() >= -2e-12
    y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    observable = np.zeros_like(rho)
    observable[:2, :2] = y
    observables = [observable]
    if rho.shape[0] == 4:
        observables += [np.kron(np.eye(2), y), np.kron(y, np.eye(2))]
    for observable in observables:
        assert_allclose(np.trace(observable @ rho), np.trace(observable @ reference), rtol=2e-11, atol=2e-12)
    return rho

def test_qsc_r2_defaults_and_option_updates_have_quantitative_effect_s2_1():
    rhs, at_time, initial, _ = _r2_model()
    default_solver = RouchonSODE(rhs, {})
    solver = RouchonSODE(rhs, {'dt': 1 / 128, 'tol': 2e-09})
    assert default_solver.options == {'dt': 0.0001, 'tol': 1e-07}
    assert solver.options == {'dt': 1 / 128, 'tol': 2e-09}
    solver.options = {'dt': 1 / 64, 'tol': 3e-08}
    assert solver.options == {'dt': 1 / 64, 'tol': 3e-08}
    assert default_solver.options == {'dt': 0.0001, 'tol': 1e-07}
    dt = solver.options['dt']
    seed = 217
    noise = Wiener(0.0, dt, np.random.default_rng(seed), (1, len(rhs.sc_ops)))
    dw = noise.dW(0.0, 1)[0, 0, :].copy()
    solver.set_state(0.0, _r2_pack(initial, True), np.random.default_rng(seed))
    t, state, increments = solver.integrate(dt)
    expected = _r2_reference(*at_time(0.0), initial, dt, dw, True)
    assert t == dt
    _r2_assert_state(state.to_array(), expected, True)
    assert_allclose(increments, dw, rtol=0, atol=1e-15)

@pytest.mark.parametrize('storage', ['Dense', 'CSR'])
def test_qsc_r2_make_operators_matches_time_dependent_matrix_algebra_s2_2(storage):
    rhs, at_time, _, _ = _r2_model(time_dependent=True, storage=storage)
    solver = RouchonSODE(rhs, {'dt': 1 / 64})
    assert solver.num_collapses == 3
    assert solver._issuper is True
    assert len(solver.cpcds) == 3
    assert [len(row) for row in solver.scc] == [1, 2, 3]
    for t in (0.0, 0.125, 0.73):
        h, cs, ss = at_time(t)
        assert np.linalg.norm(ss[0] @ ss[1] - ss[1] @ ss[0]) > 0.001
        assert_allclose(solver.H(t).full(), h, rtol=1e-12, atol=1e-13)
        assert_allclose(solver.M(t).full(), _r2_drift(h, cs, ss), rtol=1e-12, atol=1e-13)
        for i, op in enumerate(ss):
            assert_allclose(solver.cpcds[i](t).full(), op + op.conj().T, rtol=1e-12, atol=1e-13)
        for j in range(len(ss)):
            for i in range(j + 1):
                assert_allclose(solver.scc[j][i](t).full(), ss[i] @ ss[j], rtol=1e-12, atol=1e-13)

@pytest.mark.parametrize('density', [False, True])
def test_qsc_r2_rejects_premade_liouvillian_s2_3(density):
    h = Qobj([[0.23, 0.17 + 0.29j], [0.17 - 0.29j, -0.41]])
    c = Qobj([[0.07 + 0.03j, 0.21 - 0.11j], [-0.13 + 0.09j, -0.05 + 0.17j]])
    rhs = SimpleNamespace(H=QobjEvo(liouvillian(h, [c])), c_ops=[], sc_ops=[], issuper=density, _register_feedback=lambda noise: None)
    with pytest.raises(TypeError, match="can't use a premade Liouvillian"):
        RouchonSODE(rhs, {'dt': 1 / 64})

@pytest.mark.parametrize('density', [False, True])
@pytest.mark.parametrize('storage', ['Dense', 'CSR'])
def test_qsc_r2_step_complex_noncommuting_channels_matches_numpy_s2_4(density, storage):
    rhs, at_time, initial, feedback = _r2_model(density=density, time_dependent=True, storage=storage)
    dt, t = (1 / 64, 0.375)
    dw = np.array([0.073, -0.119, 0.041])
    solver = RouchonSODE(rhs, {'dt': dt})
    packed = _r2_pack(initial, density)
    solver.set_state(t, packed, np.random.default_rng(42))
    assert feedback[-1] is solver.wiener
    state = Qobj(initial).to('Dense').data
    before = state.to_array().copy()
    actual = solver._step(t, state, dt, dw)
    expected = _r2_reference(*at_time(t), initial, dt, dw, density)
    _r2_assert_state(actual.to_array(), expected, density)
    assert_allclose(state.to_array(), before, rtol=0, atol=0)

@pytest.mark.parametrize('density', [False, True])
def test_qsc_r2_integrate_multiple_steps_time_dependence_and_noise_s2_5(density):
    rhs, at_time, initial, feedback = _r2_model(density=density, dim=4, time_dependent=True)
    dt, t0, steps, seed = (1 / 128, 0.125, 5, 912)
    solver = RouchonSODE(rhs, {'dt': dt})
    reference_noise = Wiener(t0, dt, np.random.default_rng(seed), (1, len(rhs.sc_ops)))
    increments = reference_noise.dW(t0, steps)[:, 0, :].copy()
    solver.set_state(t0, _r2_pack(initial, density), np.random.default_rng(seed))
    assert feedback[-1] is solver.wiener
    expected = initial.copy()
    for k, dw in enumerate(increments):
        expected = _r2_reference(*at_time(t0 + k * dt), expected, dt, dw, density)
    t, actual, total_noise = solver.integrate(t0 + steps * dt)
    assert t == t0 + steps * dt
    _r2_assert_state(actual.to_array(), expected, density)
    assert_allclose(total_noise, increments.sum(axis=0), rtol=0, atol=1e-15)
    snapshot = actual.to_array().copy()
    solver.integrate(t + dt)
    assert_allclose(actual.to_array(), snapshot, rtol=0, atol=0)

@pytest.mark.parametrize('density', [False, True])
def test_qsc_r2_skipped_and_backward_steps_do_not_change_state_or_noise_s2_6(density):
    rhs, _, initial, _ = _r2_model(density=density)
    dt, t0, seed = (1 / 64, 0.125, 127)
    solver = RouchonSODE(rhs, {'dt': dt})
    control = RouchonSODE(rhs, {'dt': dt})
    for integrator in (solver, control):
        integrator.set_state(t0, _r2_pack(initial, density), np.random.default_rng(seed))
    with pytest.raises(ValueError, match='need increasing times'):
        solver.integrate(t0 - dt)
    original = solver.state
    for target in (t0, t0 + dt / 4):
        with pytest.warns(RuntimeWarning, match='Step under minimum step'):
            t, actual, noise = solver.integrate(target)
        assert t == t0
        assert actual is original
        assert_allclose(noise, np.zeros(len(rhs.sc_ops)), rtol=0, atol=0)
        _r2_assert_state(actual.to_array(), initial, density)
    t, actual, noise = solver.integrate(t0 + 2 * dt)
    ref_t, expected, ref_noise = control.integrate(t0 + 2 * dt)
    assert t == ref_t == t0 + 2 * dt
    assert_allclose(actual.to_array(), expected.to_array(), rtol=0, atol=0)
    assert_allclose(noise, ref_noise, rtol=0, atol=0)

@pytest.mark.parametrize('density', [False, True])
def test_qsc_r2_existing_wiener_copy_false_and_soft_reset_s2_7(density):
    rhs, _, initial, feedback = _r2_model(density=density)
    dt, t0, seed = (1 / 64, 0.125, 318)
    noise = Wiener(t0, dt, np.random.default_rng(seed), (1, len(rhs.sc_ops)))
    solver = RouchonSODE(rhs, {'dt': dt})
    control = RouchonSODE(rhs, {'dt': dt})
    solver.set_state(t0, _r2_pack(initial, density), noise)
    assert solver.wiener is noise
    assert feedback[-1] is noise
    control.set_state(t0, _r2_pack(initial, density), np.random.default_rng(seed))
    t, actual, dw = solver.integrate(t0 + 2 * dt, copy=False)
    ref_t, expected, ref_dw = control.integrate(t0 + 2 * dt)
    assert actual is solver.state
    assert t == ref_t
    assert_allclose(actual.to_array(), expected.to_array(), rtol=0, atol=0)
    assert_allclose(dw, ref_dw, rtol=0, atol=0)
    snapshot = solver.state.to_array().copy()
    solver.reset()
    assert solver.t == t
    assert solver.wiener is noise
    assert_allclose(solver.state.to_array(), snapshot, rtol=0, atol=0)
    t, actual, dw = solver.integrate(t0 + 4 * dt)
    ref_t, expected, ref_dw = control.integrate(t0 + 4 * dt)
    assert t == ref_t
    assert_allclose(actual.to_array(), expected.to_array(), rtol=0, atol=0)
    assert_allclose(dw, ref_dw, rtol=0, atol=0)
    snapshot = solver.state.to_array().copy()
    with pytest.raises(NotImplementedError, match='not supported'):
        solver.reset(hard=True)
    assert solver.t == t
    assert_allclose(solver.state.to_array(), snapshot, rtol=0, atol=0)

@pytest.mark.parametrize('density', [False, True])
def test_qsc_r2_pure_state_density_path_agrees_with_ket_path_s2_8(density):
    _, _, psi, _ = _r2_model(density=False, dim=3)
    rho = psi @ psi.conj().T
    ket_rhs, _, _, _ = _r2_model(density=False, n_c=0, seed=81)
    density_rhs, _, _, _ = _r2_model(density=True, n_c=0, seed=81)
    dt, t0, seed = (1 / 128, 0.125, 19)
    ket_solver = RouchonSODE(ket_rhs, {'dt': dt})
    density_solver = RouchonSODE(density_rhs, {'dt': dt})
    ket_solver.set_state(t0, _r2_pack(psi, False), np.random.default_rng(seed))
    density_solver.set_state(t0, _r2_pack(rho, True), np.random.default_rng(seed))
    targets = [t0 + 4 * dt] if density else [t0 + dt, t0 + 4 * dt]
    for target in targets:
        kt, ket, knoise = ket_solver.integrate(target)
        rt, state, rnoise = density_solver.integrate(target)
        assert kt == rt == target
        vector = ket.to_array().reshape(-1)
        expected = np.outer(vector, vector.conj())
        _r2_assert_state(state.to_array(), expected, True)
        assert_allclose(knoise, rnoise, rtol=0, atol=1e-15)

@pytest.mark.parametrize('density', [False, True])
def test_qsc_r2_zero_stochastic_channels_matches_deterministic_update_s2_9(density):
    rhs, at_time, initial, _ = _r2_model(density=density, n_sc=0, time_dependent=True)
    dt, t0 = (1 / 64, 0.25)
    solver = RouchonSODE(rhs, {'dt': dt})
    solver.set_state(t0, _r2_pack(initial, density), np.random.default_rng(42))
    expected = initial.copy()
    for k in range(3):
        expected = _r2_reference(*at_time(t0 + k * dt), expected, dt, np.empty(0), density)
    t, actual, noise = solver.integrate(t0 + 3 * dt)
    assert t == t0 + 3 * dt
    assert noise.shape == (0,)
    assert_allclose(noise, np.empty(0), rtol=0, atol=0)
    _r2_assert_state(actual.to_array(), expected, density)
