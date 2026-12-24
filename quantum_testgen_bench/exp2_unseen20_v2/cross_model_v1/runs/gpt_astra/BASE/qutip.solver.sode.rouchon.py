# === Segment 0 ===
import warnings
from copy import deepcopy
from types import SimpleNamespace
import numpy as np
import pytest
from numpy.testing import assert_allclose
from qutip import Qobj, QobjEvo, liouvillian
from qutip.solver.sode.rouchon import RouchonSODE, StochasticSolver, Wiener, stack_columns, unstack_columns

def _linear_coefficient(t):
    return 0.2 + 0.3 * t

def _quadratic_coefficient(t):
    return -0.15 + 0.1 * t * t

def _operators(dim=2, backend='Dense', time_dependent=False):
    rng = np.random.default_rng(42)
    dims = [[2], [2]] if dim == 2 else [[2, 2], [2, 2]]

    def matrix():
        return rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))

    def operator(array):
        return Qobj(array, dims=dims).to(backend)
    a = matrix()
    h = operator(0.2 * (a + a.conj().T))
    c_ops = [operator(0.08 * matrix()) for _ in range(2)]
    sc_ops = [operator(0.12 * matrix()) for _ in range(2)]
    if time_dependent:
        b = matrix()
        h_extra = operator(0.1 * (b + b.conj().T))
        h = QobjEvo([h, [h_extra, _linear_coefficient]])
        c_ops = [QobjEvo([op, [op.dag(), _quadratic_coefficient]]) for op in c_ops]
        sc_ops = [QobjEvo([op, [op.dag(), _linear_coefficient]]) for op in sc_ops]
    return (h, c_ops, sc_ops)

def _rhs(h, c_ops, sc_ops, density):

    def evo(op):
        return op if isinstance(op, QobjEvo) else QobjEvo(op)
    rhs = SimpleNamespace(H=evo(h), c_ops=[evo(op) for op in c_ops], sc_ops=[evo(op) for op in sc_ops], issuper=density, feedback_calls=[])
    rhs._register_feedback = rhs.feedback_calls.append
    return rhs

def _build(density=False, dim=2, channels=2, backend='Dense', time_dependent=False, dt=1 / 64):
    h, c_ops, sc_ops = _operators(dim, backend, time_dependent)
    rhs = _rhs(h, c_ops if density else [], sc_ops[:channels], density)
    return (RouchonSODE(rhs, {'dt': dt}), rhs)

def _initial_state(dim, density):
    rng = np.random.default_rng(42)
    if density:
        a = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
        state = a @ a.conj().T
        return state / np.trace(state).real
    state = rng.normal(size=(dim, 1)) + 1j * rng.normal(size=(dim, 1))
    return state / np.linalg.norm(state)

def _pack(state, density):
    data = Qobj(state).to('Dense').data
    return stack_columns(data) if density else data

def _unpack(data, density):
    return (unstack_columns(data) if density else data).to_array()

def _reference_step(rhs, t, state, dt, dw):
    """Independent dense Kraus-map oracle, without integrator intermediates."""
    h = rhs.H(t).full()
    c_ops = [op(t).full() for op in rhs.c_ops]
    sc_ops = [op(t).full() for op in rhs.sc_ops]
    rho = state if rhs.issuper else state @ state.conj().T
    means = np.array([np.trace((op + op.conj().T) @ rho).real for op in sc_ops])
    dy = means * dt + np.asarray(dw)
    kraus = np.eye(h.shape[0], dtype=complex) - 1j * dt * h
    for op in c_ops + sc_ops:
        kraus -= 0.5 * dt * (op.conj().T @ op)
    for i, op in enumerate(sc_ops):
        kraus += dy[i] * op
        kraus += 0.5 * (dy[i] ** 2 - dt) * (op @ op)
        for j in range(i):
            kraus += dy[i] * dy[j] * (sc_ops[j] @ op)
    if rhs.issuper:
        result = kraus @ state @ kraus.conj().T
        for op in c_ops:
            result += dt * (op @ state @ op.conj().T)
        return result / np.trace(result)
    result = kraus @ state
    return result / np.linalg.norm(result)

def _assert_quantum_state(state, density):
    assert np.isfinite(state).all()
    if density:
        assert_allclose(state, state.conj().T, rtol=0, atol=3e-12)
        assert_allclose(np.trace(state), 1.0, rtol=0, atol=3e-12)
        eigenvalues = np.linalg.eigvalsh(state)
        assert eigenvalues.min() >= -3e-12
        assert eigenvalues.max() <= 1.0 + 3e-12
        purity = np.trace(state @ state).real
        assert 1 / state.shape[0] - 3e-12 <= purity <= 1.0 + 3e-12
    else:
        assert_allclose(np.vdot(state, state), 1.0, rtol=0, atol=3e-12)

def test_registration_defaults_and_independent_option_updates_s0_1():
    h, _, sc_ops = _operators()
    rhs = _rhs(h, [], sc_ops, False)
    default = RouchonSODE(rhs, {})
    configured = RouchonSODE(rhs, {'dt': 1 / 32, 'tol': 2e-09})
    assert StochasticSolver.avail_integrators()['rouchon'] is RouchonSODE
    assert default.options == {'dt': 0.0001, 'tol': 1e-07}
    assert configured.options == {'dt': 1 / 32, 'tol': 2e-09}
    assert default.options is not configured.options
    assert default.options is not RouchonSODE.integrator_options
    configured.options = {'dt': 1 / 128}
    assert configured.options == {'dt': 1 / 128, 'tol': 2e-09}
    default.options = {'tol': 4e-08}
    assert default.options == {'dt': 0.0001, 'tol': 4e-08}
    assert configured.options == {'dt': 1 / 128, 'tol': 2e-09}
    assert RouchonSODE.integrator_options == {'dt': 0.0001, 'tol': 1e-07}

@pytest.mark.parametrize('density', [False, True])
def test_premade_liouvillian_is_rejected_s0_2(density):
    h = Qobj([[0.3, 0.2 + 0.1j], [0.2 - 0.1j, -0.3]])
    rhs = _rhs(liouvillian(h), [], [], density)
    with pytest.raises(TypeError, match='premade Liouvillian'):
        RouchonSODE(rhs, {})

@pytest.mark.parametrize('backend', ['Dense', 'CSR'])
@pytest.mark.parametrize('channels', [0, 1, 2])
def test_operator_assembly_matches_dense_algebra_s0_3(backend, channels):
    solver, rhs = _build(density=True, channels=channels, backend=backend, time_dependent=True)
    assert solver.H is rhs.H
    assert solver.c_ops is rhs.c_ops
    assert solver.sc_ops is rhs.sc_ops
    assert solver._issuper is True
    assert solver.num_collapses == channels
    assert len(solver.cpcds) == channels
    assert [len(row) for row in solver.scc] == list(range(1, channels + 1))
    for t in (0.0, 0.37):
        c_ops = [op(t).full() for op in rhs.c_ops]
        sc_ops = [op(t).full() for op in rhs.sc_ops]
        expected_m = -1j * rhs.H(t).full()
        for op in c_ops + sc_ops:
            expected_m -= 0.5 * op.conj().T @ op
        assert_allclose(solver.M(t).full(), expected_m, rtol=2e-13, atol=2e-13)
        for i, op in enumerate(sc_ops):
            assert_allclose(solver.cpcds[i](t).full(), op + op.conj().T, rtol=2e-13, atol=2e-13)
        for j in range(channels):
            for i in range(j + 1):
                assert_allclose(solver.scc[j][i](t).full(), sc_ops[i] @ sc_ops[j], rtol=2e-13, atol=2e-13)
        if channels == 2:
            assert np.linalg.norm(sc_ops[0] @ sc_ops[1] - sc_ops[1] @ sc_ops[0]) > 0.0001

@pytest.mark.parametrize('density', [False, True])
@pytest.mark.parametrize('existing_wiener', [False, True])
def test_set_state_initializes_buffers_feedback_and_seeded_noise_s0_4(density, existing_wiener):
    dt, t0, dim = (1 / 64, 0.125, 4)
    solver, rhs = _build(density=density, dim=dim, dt=dt)
    initial = _initial_state(dim, density)
    data = _pack(initial, density)
    rng = np.random.default_rng(42)
    generator = Wiener(t0, dt, rng, (1, 2)) if existing_wiener else rng
    solver.set_state(t0, data, generator)
    assert solver.t == t0
    assert solver.state is data
    assert solver._is_set
    assert solver._issuper is density
    assert len(rhs.feedback_calls) == 1
    assert rhs.feedback_calls[0] is solver.wiener
    if existing_wiener:
        assert solver.wiener is generator
    buffer_shape = (dim, dim) if density else (dim, 1)
    assert_allclose(solver._tmp.to_array(), np.zeros(buffer_shape), rtol=0, atol=0)
    assert_allclose(solver._out.to_array(), np.zeros(buffer_shape), rtol=0, atol=0)
    assert solver._tmp is not solver._out
    assert_allclose(_unpack(solver.state, density), initial, rtol=0, atol=0)
    reference_noise = Wiener(t0, dt, np.random.default_rng(42), (1, 2))
    assert_allclose(solver.wiener.dW(t0, 3), reference_noise.dW(t0, 3), rtol=0, atol=0)
    _assert_quantum_state(_unpack(solver.state, density), density)

@pytest.mark.parametrize('density', [False, True])
def test_set_state_rebuilds_operators_after_feedback_registration_s0_5(density):
    dt, t0 = (1 / 32, 0.25)
    solver, rhs = _build(density=density, dt=dt)
    new_h = QobjEvo(Qobj([[0.31, 0.11 - 0.18j], [0.11 + 0.18j, -0.24]]))
    new_c_ops = [0.8 * op for op in rhs.c_ops]
    new_sc_ops = [0.7 * op + 0.13j * op.dag() for op in rhs.sc_ops]

    def register_feedback(noise):
        rhs.feedback_calls.append(noise)
        rhs.H = new_h
        rhs.c_ops = new_c_ops
        rhs.sc_ops = new_sc_ops
    rhs._register_feedback = register_feedback
    initial = _initial_state(2, density)
    solver.set_state(t0, _pack(initial, density), np.random.default_rng(42))
    assert solver.H is new_h
    assert solver.c_ops is new_c_ops
    assert solver.sc_ops is new_sc_ops
    assert len(rhs.feedback_calls) == 1
    assert rhs.feedback_calls[0] is solver.wiener
    for actual, op in zip(solver.cpcds, new_sc_ops):
        matrix = op(t0).full()
        assert_allclose(actual(t0).full(), matrix + matrix.conj().T, atol=2e-13, rtol=2e-13)
    state = unstack_columns(solver.state) if density else solver.state
    dw = np.array([0.08, -0.04])
    actual = solver._step(t0, state, dt, dw).to_array()
    expected = _reference_step(rhs, t0, initial, dt, dw)
    assert_allclose(actual, expected, atol=2e-12, rtol=2e-12)
    _assert_quantum_state(actual, density)

@pytest.mark.parametrize('dim', [2, 4])
@pytest.mark.parametrize('density', [False, True])
@pytest.mark.parametrize('channels', [0, 1, 2])
@pytest.mark.parametrize('backend', ['Dense', 'CSR'])
def test_step_matches_kraus_oracle_for_complex_states_s0_6(dim, density, channels, backend):
    dt, t0 = (1 / 32, 0.375)
    solver, rhs = _build(density=density, dim=dim, channels=channels, backend=backend, time_dependent=True, dt=dt)
    initial = _initial_state(dim, density)
    data = _pack(initial, density)
    solver.set_state(t0, data, np.random.default_rng(42))
    state = unstack_columns(data) if density else data
    dw = np.array([0.14, -0.08])[:channels]
    expected = _reference_step(rhs, t0, initial, dt, dw)
    actual = solver._step(t0, state, dt, dw).to_array()
    assert_allclose(actual, expected, rtol=2e-12, atol=2e-12)
    assert_allclose(state.to_array(), initial, rtol=0, atol=0)
    assert_allclose(_unpack(solver.state, density), initial, rtol=0, atol=0)
    assert solver.t == t0
    _assert_quantum_state(actual, density)

def test_pure_density_and_ket_trajectories_agree_for_two_qubits_s0_7():
    dt, t0 = (1 / 64, 0.125)
    ket_solver, ket_rhs = _build(dim=4, time_dependent=True, dt=dt)
    density_rhs = _rhs(ket_rhs.H, [], ket_rhs.sc_ops, True)
    density_solver = RouchonSODE(density_rhs, {'dt': dt})
    psi = _initial_state(4, False)
    rho = psi @ psi.conj().T
    ket_solver.set_state(t0, _pack(psi, False), np.random.default_rng(42))
    density_solver.set_state(t0, _pack(rho, True), np.random.default_rng(42))
    for steps in (1, 3, 6):
        requested = t0 + steps * dt
        ket_t, ket_data, ket_noise = ket_solver.integrate(requested)
        rho_t, rho_data, rho_noise = density_solver.integrate(requested)
        actual_psi = _unpack(ket_data, False)
        actual_rho = _unpack(rho_data, True)
        assert ket_t == rho_t == requested
        assert_allclose(ket_noise, rho_noise, rtol=0, atol=0)
        assert_allclose(actual_rho, actual_psi @ actual_psi.conj().T, rtol=3e-12, atol=3e-12)
        assert_allclose(np.trace(actual_rho @ actual_rho), 1.0, rtol=0, atol=3e-12)
        _assert_quantum_state(actual_psi, False)
        _assert_quantum_state(actual_rho, True)

@pytest.mark.parametrize('density', [False, True])
@pytest.mark.parametrize('channels', [0, 1, 2])
@pytest.mark.parametrize('copy_output', [False, True])
def test_integrate_matches_seeded_multistep_oracle_and_copy_contract_s0_8(density, channels, copy_output):
    dt, t0 = (1 / 64, 0.125)
    solver, rhs = _build(density=density, channels=channels, time_dependent=True, dt=dt)
    initial = _initial_state(2, density)
    solver.set_state(t0, _pack(initial, density), np.random.default_rng(42))
    reference_noise = Wiener(t0, dt, np.random.default_rng(42), (1, channels))
    increments = reference_noise.dW(t0, 6)[:, 0, :].copy()
    expected = initial.copy()
    previous = 0
    retained_copies = []
    for stop in (1, 3, 6):
        for step in range(previous, stop):
            expected = _reference_step(rhs, t0 + step * dt, expected, dt, increments[step])
        actual_t, actual_data, actual_noise = solver.integrate(t0 + stop * dt, copy=copy_output)
        assert actual_t == solver.t == t0 + stop * dt
        assert_allclose(_unpack(actual_data, density), expected, rtol=3e-12, atol=3e-12)
        assert_allclose(_unpack(solver.state, density), expected, rtol=3e-12, atol=3e-12)
        assert_allclose(actual_noise, increments[previous:stop].sum(axis=0), rtol=0, atol=0)
        _assert_quantum_state(_unpack(actual_data, density), density)
        if copy_output:
            assert actual_data is not solver.state
            for retained, snapshot in retained_copies:
                assert_allclose(retained.to_array(), snapshot, rtol=0, atol=0)
            retained_copies.append((actual_data, actual_data.to_array().copy()))
        else:
            assert actual_data is solver.state
        previous = stop

@pytest.mark.parametrize('fraction, expected_steps, skipped', [(0.0, 0, True), (0.49, 0, True), (0.5, 0, False), (0.51, 1, False), (1.0, 1, False), (1.49, 1, False), (1.5, 1, False), (1.51, 2, False), (2.5, 2, False), (2.51, 3, False)])
def test_integrate_minimum_step_and_rounding_boundaries_s0_9(fraction, expected_steps, skipped):
    dt, t0 = (0.125, 0.25)
    solver, rhs = _build(density=True, time_dependent=True, dt=dt)
    initial = _initial_state(2, True)
    data = _pack(initial, True)
    rng = np.random.default_rng(42)
    solver.set_state(t0, data, rng)
    rng_before = deepcopy(rng.bit_generator.state)
    if expected_steps:
        reference_noise = Wiener(t0, dt, np.random.default_rng(42), (1, 2))
        increments = reference_noise.dW(t0, expected_steps)[:, 0, :].copy()
    else:
        increments = np.zeros((0, 2))
    expected = initial.copy()
    for step, dw in enumerate(increments):
        expected = _reference_step(rhs, t0 + step * dt, expected, dt, dw)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        actual_t, actual_data, actual_noise = solver.integrate(t0 + fraction * dt)
    if skipped:
        assert len(caught) == 1
        assert issubclass(caught[0].category, RuntimeWarning)
        assert str(caught[0].message) == f'Step under minimum step ({dt}), skipped.'
        assert actual_data is data
        assert solver.state is data
        assert rng.bit_generator.state == rng_before
    else:
        assert not caught
        assert actual_data is not solver.state
    assert actual_t == solver.t == t0 + expected_steps * dt
    assert_allclose(_unpack(actual_data, True), expected, rtol=3e-12, atol=3e-12)
    assert_allclose(actual_noise, increments.sum(axis=0), rtol=0, atol=0)
    _assert_quantum_state(_unpack(actual_data, True), True)

@pytest.mark.parametrize('density', [False, True])
def test_backward_integration_fails_without_mutating_state_or_rng_s0_10(density):
    dt, t0 = (1 / 32, 0.25)
    solver, rhs = _build(density=density, dt=dt)
    initial = _initial_state(2, density)
    data = _pack(initial, density)
    rng = np.random.default_rng(42)
    solver.set_state(t0, data, rng)
    rng_before = deepcopy(rng.bit_generator.state)
    noise_before = solver.wiener
    with pytest.raises(ValueError, match='increasing times'):
        solver.integrate(t0 - dt)
    assert solver.t == t0
    assert solver.state is data
    assert solver.wiener is noise_before
    assert len(rhs.feedback_calls) == 1
    assert rng.bit_generator.state == rng_before
    assert_allclose(_unpack(solver.state, density), initial, rtol=0, atol=0)

@pytest.mark.parametrize('density', [False, True])
def test_hamiltonian_only_evolution_preserves_energy_and_matches_exact_discrete_unitary_s0_11(density):
    dt, steps = (1 / 128, 8)
    h = np.array([[0.5, 0.3 - 0.4j], [0.3 + 0.4j, -0.5]])
    rhs = _rhs(Qobj(h), [], [], density)
    solver = RouchonSODE(rhs, {'dt': dt})
    initial = _initial_state(2, density)
    solver.set_state(0.0, _pack(initial, density), np.random.default_rng(42))
    actual_t, actual_data, noise = solver.integrate(steps * dt)
    actual = _unpack(actual_data, density)
    energy_scale = np.sqrt(0.5)
    discrete_angle = steps * np.arctan(energy_scale * dt)
    physical_angle = energy_scale * steps * dt

    def evolved(angle):
        unitary = np.cos(angle) * np.eye(2) - 1j * np.sin(angle) * h / energy_scale
        if density:
            return unitary @ initial @ unitary.conj().T
        return unitary @ initial
    assert actual_t == steps * dt
    assert_allclose(noise, np.zeros(0), rtol=0, atol=0)
    assert_allclose(actual, evolved(discrete_angle), rtol=3e-12, atol=3e-12)
    assert_allclose(actual, evolved(physical_angle), rtol=0, atol=1e-06)
    initial_rho = initial if density else initial @ initial.conj().T
    actual_rho = actual if density else actual @ actual.conj().T
    assert_allclose(np.trace(h @ actual_rho), np.trace(h @ initial_rho), rtol=0, atol=3e-12)
    assert_allclose(np.trace(actual_rho @ actual_rho), np.trace(initial_rho @ initial_rho), rtol=0, atol=3e-12)
    _assert_quantum_state(actual, density)

def test_unobserved_amplitude_damping_has_correct_populations_and_coherences_s0_12():
    dt, gamma = (1 / 16, 0.7)
    collapse = np.array([[0.0, np.sqrt(gamma)], [0.0, 0.0]], dtype=complex)
    rhs = _rhs(Qobj(np.zeros((2, 2))), [Qobj(collapse)], [], True)
    solver = RouchonSODE(rhs, {'dt': dt})
    psi = np.array([[np.sqrt(0.37)], [np.exp(0.7j) * np.sqrt(0.63)]])
    initial = 0.8 * (psi @ psi.conj().T) + 0.1 * np.eye(2)
    solver.set_state(0.0, _pack(initial, True), np.random.default_rng(42))
    actual_t, actual_data, noise = solver.integrate(dt)
    actual = _unpack(actual_data, True)
    attenuation = 1 - gamma * dt / 2
    expected = np.array([[initial[0, 0] + gamma * dt * initial[1, 1], attenuation * initial[0, 1]], [attenuation * initial[1, 0], attenuation ** 2 * initial[1, 1]]])
    normalizer = 1 + (gamma * dt) ** 2 * initial[1, 1] / 4
    expected /= normalizer
    assert actual_t == dt
    assert_allclose(noise, np.zeros(0), rtol=0, atol=0)
    assert_allclose(actual, expected, rtol=2e-13, atol=2e-13)
    assert 0 < actual[1, 1].real < initial[1, 1].real
    assert actual[0, 0].real > initial[0, 0].real
    assert 0 < abs(actual[0, 1]) < abs(initial[0, 1])
    _assert_quantum_state(actual, True)

def test_soft_reset_before_set_state_is_a_noop_s0_13():
    solver, rhs = _build()
    options_before = solver.options.copy()
    assert not solver._is_set
    solver.reset()
    assert not solver._is_set
    assert rhs.feedback_calls == []
    assert solver.options == options_before

@pytest.mark.parametrize('initialized', [False, True])
def test_hard_reset_is_rejected_without_changing_an_existing_state_s0_14(initialized):
    solver, rhs = _build(density=True)
    if initialized:
        initial = _initial_state(2, True)
        solver.set_state(0.25, _pack(initial, True), np.random.default_rng(42))
        old_state = solver.state
        old_noise = solver.wiener
    with pytest.raises(NotImplementedError, match='Changing stochastic integrator options'):
        solver.reset(hard=True)
    assert bool(solver._is_set) == initialized
    assert len(rhs.feedback_calls) == int(initialized)
    if initialized:
        assert solver.t == 0.25
        assert solver.state is old_state
        assert solver.wiener is old_noise
        assert_allclose(_unpack(solver.state, True), initial, rtol=0, atol=0)

@pytest.mark.parametrize('density', [False, True])
def test_soft_reset_preserves_state_noise_and_future_trajectory_s0_15(density):
    dt, t0 = (1 / 64, 0.125)
    reset_solver, rhs = _build(density=density, time_dependent=True, dt=dt)
    control_solver, _ = _build(density=density, time_dependent=True, dt=dt)
    initial = _initial_state(2, density)
    for solver in (reset_solver, control_solver):
        solver.set_state(t0, _pack(initial, density), np.random.default_rng(42))
        solver.integrate(t0 + 2 * dt)
    old_t = reset_solver.t
    old_state = _unpack(reset_solver.state, density).copy()
    old_noise = reset_solver.wiener
    reset_solver.reset()
    assert reset_solver._is_set
    assert reset_solver.t == old_t
    assert reset_solver.wiener is old_noise
    assert len(rhs.feedback_calls) == 2
    assert all((noise is old_noise for noise in rhs.feedback_calls))
    assert_allclose(_unpack(reset_solver.state, density), old_state, rtol=0, atol=0)
    buffer_shape = (2, 2) if density else (2, 1)
    assert_allclose(reset_solver._tmp.to_array(), np.zeros(buffer_shape), rtol=0, atol=0)
    assert_allclose(reset_solver._out.to_array(), np.zeros(buffer_shape), rtol=0, atol=0)
    actual_t, actual_data, actual_noise = reset_solver.integrate(t0 + 5 * dt)
    expected_t, expected_data, expected_noise = control_solver.integrate(t0 + 5 * dt)
    assert actual_t == expected_t == t0 + 5 * dt
    assert_allclose(actual_noise, expected_noise, rtol=0, atol=0)
    assert_allclose(_unpack(actual_data, density), _unpack(expected_data, density), rtol=3e-12, atol=3e-12)
    _assert_quantum_state(_unpack(actual_data, density), density)
