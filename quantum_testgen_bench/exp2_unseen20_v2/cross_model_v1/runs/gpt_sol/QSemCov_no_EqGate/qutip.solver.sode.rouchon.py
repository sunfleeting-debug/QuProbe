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
import warnings
from types import SimpleNamespace
import numpy as np
import pytest
from numpy.testing import assert_allclose
from qutip import Qobj, QobjEvo, liouvillian, stack_columns
from qutip.solver.sode.rouchon import RouchonSODE, StochasticSolver, Wiener
_RTOL = 2e-11
_ATOL = 2e-12

def _qsc_r2_problem(issuper, *, dim=3, seed=481, storage='Dense', with_c_ops=None, n_sc=3, rotation=None):
    """Return a minimal RHS and an independent NumPy operator evaluator."""
    rng = np.random.default_rng(seed)

    def draw():
        return rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    a, b = (draw(), draw())
    h0 = 0.18 * (a + a.conj().T)
    h1 = 0.11 * (b + b.conj().T)
    c_pairs = [(0.13 * draw(), 0.09 * draw()) for _ in range(2)]
    sc_pairs = [(0.16 * draw(), 0.08 * draw()) for _ in range(n_sc)]
    if with_c_ops is None:
        with_c_ops = issuper
    if not with_c_ops:
        c_pairs = []
    if rotation is not None:

        def rotate(matrix):
            return rotation @ matrix @ rotation.conj().T
        h0, h1 = (rotate(h0), rotate(h1))
        c_pairs = [(rotate(x), rotate(y)) for x, y in c_pairs]
        sc_pairs = [(rotate(x), rotate(y)) for x, y in sc_pairs]

    def h_coefficient(t):
        return t + 0.21 * t * t

    def collapse_coefficient(t):
        return (0.19 + 0.13j) * t + (0.07 - 0.03j) * t * t

    def pack(matrix):
        return Qobj(matrix).to(storage)

    def make_evo(pair):
        x, y = pair
        return QobjEvo([pack(x), [pack(y), collapse_coefficient]])
    feedback = []
    rhs = SimpleNamespace(H=QobjEvo([pack(h0), [pack(h1), h_coefficient]]), c_ops=[make_evo(pair) for pair in c_pairs], sc_ops=[make_evo(pair) for pair in sc_pairs], issuper=issuper, _register_feedback=feedback.append)

    def operators(t):
        h = h0 + (t + 0.21 * t * t) * h1
        coefficient = (0.19 + 0.13j) * t + (0.07 - 0.03j) * t * t
        cs = [x + coefficient * y for x, y in c_pairs]
        scs = [x + coefficient * y for x, y in sc_pairs]
        return (h, cs, scs)
    return (rhs, operators, feedback)

def _qsc_r2_initial(mode, dim=3):
    if mode == 'mixed':
        rng = np.random.default_rng(731 + dim)
        a = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
        rho = a @ a.conj().T
        return rho / np.trace(rho)
    indices = np.arange(dim)
    psi = (indices + 1.3) * np.exp(1j * (0.31 * indices ** 2 + 0.43 * indices))
    psi = (psi / np.linalg.norm(psi)).reshape((dim, 1))
    return psi if mode == 'ket' else psi @ psi.conj().T

def _qsc_r2_encode(state, issuper):
    data = Qobj(state).data
    return stack_columns(data) if issuper else data

def _qsc_r2_reference_step(state, t, dt, dw, operators):
    """Explicit small-matrix Rouchon measurement/Kraus update."""
    h, cs, scs = operators(t)
    is_ket = state.shape[1] == 1
    rho = state @ state.conj().T if is_ket else state
    dy = np.array([np.trace((op + op.conj().T) @ rho).real * dt + increment for op, increment in zip(scs, dw)])
    update = np.eye(state.shape[0], dtype=complex) - 1j * dt * h
    for op in cs + scs:
        update -= 0.5 * dt * (op.conj().T @ op)
    for index, op in enumerate(scs):
        update += dy[index] * op
        update += 0.5 * (dy[index] ** 2 - dt) * (op @ op)
    for left in range(len(scs)):
        for right in range(left + 1, len(scs)):
            update += dy[left] * dy[right] * (scs[left] @ scs[right])
    if is_ket:
        out = update @ state
        return out / np.linalg.norm(out)
    out = update @ state @ update.conj().T
    for op in cs:
        out += dt * (op @ state @ op.conj().T)
    return out / np.trace(out)

def _qsc_r2_assert_state(data, expected, issuper, *, vectorized=False):
    actual = data.to_array()
    dim = expected.shape[0]
    y01 = np.zeros((dim, dim), dtype=complex)
    y01[0, 1], y01[1, 0] = (-1j, 1j)
    if issuper:
        if vectorized:
            assert actual.shape == (dim * dim, 1)
            assert_allclose(actual, expected.reshape((-1, 1), order='F'), rtol=_RTOL, atol=_ATOL)
            actual = actual.reshape((dim, dim), order='F')
        assert_allclose(actual, expected, rtol=_RTOL, atol=_ATOL)
        assert_allclose(actual, actual.conj().T, rtol=0, atol=_ATOL)
        assert_allclose(np.trace(actual), 1.0, rtol=0, atol=_ATOL)
        assert np.linalg.eigvalsh(actual).min() >= -_ATOL
        assert_allclose(np.trace(y01 @ actual), np.trace(y01 @ expected), rtol=_RTOL, atol=_ATOL)
    else:
        assert actual.shape == (dim, 1)
        actual_rho = actual @ actual.conj().T
        expected_rho = expected @ expected.conj().T
        assert_allclose(actual_rho, expected_rho, rtol=_RTOL, atol=_ATOL)
        assert_allclose(np.linalg.norm(actual), 1.0, rtol=0, atol=_ATOL)
        assert_allclose(np.trace(y01 @ actual_rho), np.trace(y01 @ expected_rho), rtol=_RTOL, atol=_ATOL)

@pytest.mark.parametrize('storage', ['Dense', 'CSR'])
def test_qsc_r2_time_dependent_operator_products_use_daggers_and_order_s1_1(storage):
    rhs, operators, _ = _qsc_r2_problem(True, storage=storage)
    integrator = RouchonSODE(rhs, {'dt': 1 / 32})
    assert integrator.num_collapses == 3
    assert [len(row) for row in integrator.scc] == [1, 2, 3]
    for t in (0.0, 0.137, 0.429):
        h, cs, scs = operators(t)
        expected_m = -1j * h
        for op in cs + scs:
            expected_m -= 0.5 * (op.conj().T @ op)
        assert_allclose(integrator.H(t).full(), h, rtol=_RTOL, atol=_ATOL)
        assert_allclose(integrator.M(t).full(), expected_m, rtol=_RTOL, atol=_ATOL)
        for index, op in enumerate(scs):
            assert_allclose(integrator.cpcds[index](t).full(), op + op.conj().T, rtol=_RTOL, atol=_ATOL)
        for right in range(len(scs)):
            for left in range(right + 1):
                assert_allclose(integrator.scc[right][left](t).full(), scs[left] @ scs[right], rtol=_RTOL, atol=_ATOL)
        assert np.linalg.norm(scs[0] @ scs[1] - scs[1] @ scs[0]) > 0.001
        assert np.linalg.norm(scs[0] - scs[0].conj().T) > 0.001

@pytest.mark.parametrize('storage', ['Dense', 'CSR'])
@pytest.mark.parametrize('mode', ['ket', 'pure', 'mixed'])
def test_qsc_r2_step_matches_numpy_including_mixed_milstein_terms_s1_2(storage, mode):
    issuper = mode != 'ket'
    rhs, operators, feedback = _qsc_r2_problem(issuper, storage=storage, with_c_ops=mode == 'mixed')
    dt, t0 = (1 / 32, 0.1875)
    initial = _qsc_r2_initial(mode)
    state_data = Qobj(initial).data
    integrator = RouchonSODE(rhs, {'dt': dt})
    integrator.set_state(t0, stack_columns(state_data) if issuper else state_data.copy(), np.random.default_rng(42))
    assert len(feedback) == 1
    assert feedback[0] is integrator.wiener
    state_snapshot = state_data.to_array().copy()
    encoded_snapshot = integrator.state.to_array().copy()
    cases = [(t0, np.array([0.14, -0.23, 0.09])), (0.40625, np.array([-0.19, 0.07, 0.21])), (t0, np.array([0.14, -0.23, 0.09]))]
    for t, dw in cases:
        expected = _qsc_r2_reference_step(initial, t, dt, dw, operators)
        actual = integrator._step(t, state_data, dt, dw)
        _qsc_r2_assert_state(actual, expected, issuper)
        assert_allclose(state_data.to_array(), state_snapshot, rtol=0, atol=0)
        assert_allclose(integrator.state.to_array(), encoded_snapshot, rtol=0, atol=0)
        assert integrator.t == t0

def test_qsc_r2_set_state_rebuilds_operators_after_feedback_registration_s1_3():
    rhs, _, _ = _qsc_r2_problem(True, seed=104)
    replacement, operators, _ = _qsc_r2_problem(True, seed=932)
    registered = []

    def register_feedback(wiener):
        registered.append(wiener)
        rhs.H = replacement.H
        rhs.c_ops = replacement.c_ops
        rhs.sc_ops = replacement.sc_ops
    rhs._register_feedback = register_feedback
    dt, t0 = (1 / 32, 0.25)
    integrator = RouchonSODE
