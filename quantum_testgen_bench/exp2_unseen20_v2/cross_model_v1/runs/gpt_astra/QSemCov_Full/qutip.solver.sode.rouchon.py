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

# === Segment 1 ===
import numpy as np
import pytest
from types import SimpleNamespace
from numpy.testing import assert_allclose
from qutip import Qobj, QobjEvo, liouvillian
from qutip.solver.sode.rouchon import RouchonSODE, StochasticSolver, Wiener, stack_columns, unstack_columns

def _complex_case():
    H = np.array([[0.23, 0.17 + 0.29j], [0.17 - 0.29j, -0.11]], dtype=complex)
    c_op = np.array([[0.07 + 0.12j, 0.31 - 0.27j], [-0.19 + 0.23j, -0.04 + 0.16j]], dtype=complex)
    sc0 = np.array([[0.11 - 0.08j, 0.24 + 0.31j], [-0.16 + 0.05j, -0.21 + 0.14j]], dtype=complex)
    sc1 = np.array([[-0.09 + 0.04j, 0.28 - 0.13j], [0.07 + 0.22j, 0.15 - 0.19j]], dtype=complex)
    return (H, [c_op], [sc0, sc1])

def _build_rhs(H, c_ops, sc_ops, issuper=False):
    rhs = SimpleNamespace(H=QobjEvo(Qobj(H)), c_ops=[QobjEvo(Qobj(op)) for op in c_ops], sc_ops=[QobjEvo(Qobj(op)) for op in sc_ops], issuper=issuper, feedback=None)

    def register_feedback(wiener):
        rhs.feedback = wiener
    rhs._register_feedback = register_feedback
    return rhs

def _build_integrator(dt=0.1, issuper=False):
    H, c_ops, sc_ops = _complex_case()
    rhs = _build_rhs(H, c_ops, sc_ops, issuper=issuper)
    integrator = RouchonSODE(rhs, {'dt': dt, 'tol': 2e-09})
    return (integrator, rhs, H, c_ops, sc_ops)

def _data_array(value):
    if hasattr(value, 'to_array'):
        return np.asarray(value.to_array(), dtype=complex)
    return np.asarray(value, dtype=complex)

def _evo_array(operator):
    return np.asarray(operator(0.0).full(), dtype=complex)

def _fixed_wiener(rows):
    rows = np.asarray(rows, dtype=float)
    if rows.ndim == 1:
        rows = rows[:, None]
    wiener = object.__new__(Wiener)

    def dW(t, n):
        return rows[:n, None, :]
    wiener.dW = dW
    return wiener

def _state_step_reference(H, c_ops, sc_ops, psi, dt, dW):
    psi = np.asarray(psi, dtype=complex).reshape((-1, 1))
    effective = -1j * H
    for op in c_ops + sc_ops:
        effective = effective - 0.5 * (op.conj().T @ op)
    dy = [np.vdot(psi[:, 0], (op + op.conj().T) @ psi[:, 0]) * dt + dw for op, dw in zip(sc_ops, dW)]
    tmp = psi + effective @ psi * dt
    for i, op in enumerate(sc_ops):
        tmp = tmp + op @ psi * dy[i]
        tmp = tmp + op @ op @ psi * ((dy[i] ** 2 - dt) / 2)
        for j in range(i):
            tmp = tmp + op @ sc_ops[j] @ psi * (dy[i] * dy[j])
    return tmp / np.linalg.norm(tmp)

def _density_step_reference(H, c_ops, sc_ops, rho, dt, dW):
    rho = np.asarray(rho, dtype=complex)
    effective = -1j * H
    for op in c_ops + sc_ops:
        effective = effective - 0.5 * (op.conj().T @ op)
    dy = [np.trace((op + op.conj().T) @ rho) * dt + dw for op, dw in zip(sc_ops, dW)]
    tmp = rho + effective @ rho * dt
    for i, op in enumerate(sc_ops):
        tmp = tmp + op @ rho * dy[i]
        tmp = tmp + op @ op @ rho * ((dy[i] ** 2 - dt) / 2)
        for j in range(i):
            tmp = tmp + op @ sc_ops[j] @ rho * (dy[i] * dy[j])
    out = tmp.copy()
    out = out + tmp @ effective.conj().T * dt
    for i, op in enumerate(sc_ops):
        out = out + tmp @ op.conj().T * dy[i]
        out = out + tmp @ (op @ op).conj().T * ((dy[i] ** 2 - dt) / 2)
        for j in range(i):
            out = out + tmp @ (op @ sc_ops[j]).conj().T * (dy[i] * dy[j])
    for op in c_ops:
        out = out + op @ rho @ op.conj().T * dt
    return out / np.trace(out)

def test_qsc_r1_rouchon_registration_and_options_are_exact_s1_1():
    available = StochasticSolver.avail_integrators()
    assert 'rouchon' in available
    integrator, _, _, _, _ = _build_integrator(dt=0.037)
    assert_allclose(integrator.options['dt'], 0.037, rtol=0.0, atol=0.0)
    assert_allclose(integrator.options['tol'], 2e-09, rtol=0.0, atol=0.0)
    assert integrator._issuper is False

def test_qsc_r1_reset_preserves_state_and_hard_reset_has_exact_contract_s1_2():
    integrator, _, _, _, _ = _build_integrator(dt=0.1)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    integrator.set_state(0.0, Qobj(psi.reshape((-1, 1))).data, _fixed_wiener([[0.02, -0.03]]))
    integrator.integrate(0.1)
    saved_t = integrator.t
    saved_state = _data_array(integrator.state).copy()
    saved_wiener = integrator.wiener
    integrator.reset()
    assert_allclose(integrator.t, saved_t, rtol=1e-06, atol=1e-07)
    assert_allclose(_data_array(integrator.state), saved_state, rtol=1e-06, atol=1e-07)
    assert integrator.wiener is saved_wiener
    with pytest.raises(NotImplementedError, match='Changing stochastic integrator options is not supported'):
        integrator.reset(hard=True)
    assert_allclose(integrator.t, saved_t, rtol=1e-06, atol=1e-07)
    assert_allclose(_data_array(integrator.state), saved_state, rtol=1e-06, atol=1e-07)

def test_qsc_r1_set_state_constructs_real_wiener_for_rng_generator_s1_3():
    integrator, rhs, _, _, _ = _build_integrator(dt=0.05)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    initial = _data_array(Qobj(psi.reshape((-1, 1))).data)
    integrator.set_state(0.0, Qobj(psi.reshape((-1, 1))).data, np.random.default_rng(42))
    assert isinstance(integrator.wiener, Wiener)
    assert rhs.feedback is integrator.wiener
    t_final, state_final, noise_sum = integrator.integrate(0.05)
    final_array = _data_array(state_final)
    assert_allclose(t_final, 0.05, rtol=1e-06, atol=1e-07)
    assert noise_sum.shape == (2,)
    assert np.all(np.isfinite(noise_sum))
    assert np.linalg.norm(noise_sum) > 1e-10
    assert_allclose(np.linalg.norm(final_array), 1.0, rtol=1e-06, atol=1e-07)
    assert np.all(np.isfinite(final_array))
    assert np.max(np.abs(final_array - initial)) > 1e-08

def test_qsc_r1_premade_liouvillian_is_rejected_exactly_s1_4():
    H, _, _ = _complex_case()
    liouvillian_rhs = SimpleNamespace(H=QobjEvo(liouvillian(Qobj(H))), c_ops=[], sc_ops=[], issuper=True)
    liouvillian_rhs._register_feedback = lambda wiener: None
    with pytest.raises(TypeError, match="The rouchon stochastic integration method can't use a premade Liouvillian\\."):
        RouchonSODE(liouvillian_rhs, {'dt': 0.1, 'tol': 1e-08})

# === Segment 2 ===
from types import SimpleNamespace
import numpy as np
import pytest
from numpy.testing import assert_allclose
from qutip import Qobj, QobjEvo
from qutip.solver.sode.rouchon import RouchonSODE, Wiener, stack_columns, unstack_columns

def _complex_case_s2():
    H = np.array([[0.23, 0.17 + 0.29j], [0.17 - 0.29j, -0.11]], dtype=complex)
    c_op = np.array([[0.07 + 0.12j, 0.31 - 0.27j], [-0.19 + 0.23j, -0.04 + 0.16j]], dtype=complex)
    sc0 = np.array([[0.11 - 0.08j, 0.24 + 0.31j], [-0.16 + 0.05j, -0.21 + 0.14j]], dtype=complex)
    sc1 = np.array([[-0.09 + 0.04j, 0.28 - 0.13j], [0.07 + 0.22j, 0.15 - 0.19j]], dtype=complex)
    return (H, [c_op], [sc0, sc1])

def _build_rhs_s2(H, c_ops, sc_ops, issuper=False):
    rhs = SimpleNamespace(H=QobjEvo(Qobj(H)), c_ops=[QobjEvo(Qobj(op)) for op in c_ops], sc_ops=[QobjEvo(Qobj(op)) for op in sc_ops], issuper=issuper, feedback=None)

    def register_feedback(wiener):
        rhs.feedback = wiener
    rhs._register_feedback = register_feedback
    return rhs

def _build_integrator_s2(dt=0.1, issuper=False):
    H, c_ops, sc_ops = _complex_case_s2()
    rhs = _build_rhs_s2(H, c_ops, sc_ops, issuper=issuper)
    integrator = RouchonSODE(rhs, {'dt': dt, 'tol': 2e-09})
    return (integrator, rhs, H, c_ops, sc_ops)

def _data_array_s2(value):
    if hasattr(value, 'to_array'):
        return np.asarray(value.to_array(), dtype=complex)
    return np.asarray(value, dtype=complex)

def _evo_array_s2(operator):
    return np.asarray(operator(0.0).full(), dtype=complex)

def _fixed_wiener_s2(rows):
    rows = np.asarray(rows, dtype=float)
    if rows.ndim == 1:
        rows = rows[:, None]
    wiener = object.__new__(Wiener)

    def dW(t, n):
        return rows[:n, None, :]
    wiener.dW = dW
    return wiener

def _assert_qubit_state_equivalent(actual, expected):
    actual_array = _data_array_s2(actual)
    assert actual_array.shape == (2, 1)
    v = actual_array[:, 0]
    ref = np.asarray(expected, dtype=complex).reshape(-1)
    assert ref.shape == (2,)
    assert_allclose(np.outer(v, np.conj(v)), np.outer(ref, np.conj(ref)), rtol=1e-06, atol=1e-07)
    assert_allclose(np.linalg.norm(v), 1.0, rtol=1e-06, atol=1e-07)
    paulis = (np.array([[0, 1], [1, 0]], dtype=complex), np.array([[0, -1j], [1j, 0]], dtype=complex), np.array([[1, 0], [0, -1]], dtype=complex))
    for pauli in paulis:
        assert_allclose(np.vdot(v, pauli @ v), np.vdot(ref, pauli @ ref), rtol=1e-06, atol=1e-07)

def _state_step_reference_s2(H, c_ops, sc_ops, psi, dt, dW):
    psi = np.asarray(psi, dtype=complex).reshape((-1, 1))
    effective = -1j * H
    for op in c_ops + sc_ops:
        effective = effective - 0.5 * (op.conj().T @ op)
    dy = [np.vdot(psi[:, 0], (op + op.conj().T) @ psi[:, 0]) * dt + dw for op, dw in zip(sc_ops, dW)]
    tmp = psi + effective @ psi * dt
    for i, op in enumerate(sc_ops):
        tmp = tmp + op @ psi * dy[i]
        tmp = tmp + op @ op @ psi * ((dy[i] ** 2 - dt) / 2)
        for j in range(i):
            tmp = tmp + sc_ops[j] @ op @ psi * (dy[i] * dy[j])
    return tmp / np.linalg.norm(tmp)

def _density_step_reference_s2(H, c_ops, sc_ops, rho, dt, dW):
    rho = np.asarray(rho, dtype=complex)
    effective = -1j * H
    for op in c_ops + sc_ops:
        effective = effective - 0.5 * (op.conj().T @ op)
    dy = [np.trace((op + op.conj().T) @ rho) * dt + dw for op, dw in zip(sc_ops, dW)]
    tmp = rho + effective @ rho * dt
    for i, op in enumerate(sc_ops):
        tmp = tmp + op @ rho * dy[i]
        tmp = tmp + op @ op @ rho * ((dy[i] ** 2 - dt) / 2)
        for j in range(i):
            tmp = tmp + sc_ops[j] @ op @ rho * (dy[i] * dy[j])
    out = tmp.copy()
    out = out + tmp @ effective.conj().T * dt
    for i, op in enumerate(sc_ops):
        out = out + tmp @ op.conj().T * dy[i]
        out = out + tmp @ (op @ op).conj().T * ((dy[i] ** 2 - dt) / 2)
        for j in range(i):
            out = out + tmp @ (sc_ops[j] @ op).conj().T * (dy[i] * dy[j])
    for op in c_ops:
        out = out + op @ rho @ op.conj().T * dt
    return out / np.trace(out)

def test_qsc_r1_make_operators_matches_complex_matrix_algebra_s2_1():
    integrator, _, H, c_ops, sc_ops = _build_integrator_s2(dt=0.037)
    expected_cpcds = [op + op.conj().T for op in sc_ops]
    expected_m = -1j * H
    for op in c_ops + sc_ops:
        expected_m = expected_m - 0.5 * (op.conj().T @ op)
    assert_allclose(_evo_array_s2(integrator.H), H, rtol=1e-06, atol=1e-07)
    assert_allclose(_evo_array_s2(integrator.M), expected_m, rtol=1e-06, atol=1e-07)
    assert len(integrator.cpcds) == len(expected_cpcds)
    for actual, expected in zip(integrator.cpcds, expected_cpcds):
        assert_allclose(_evo_array_s2(actual), expected, rtol=1e-06, atol=1e-07)
    assert len(integrator.scc) == 2
    assert len(integrator.scc[0]) == 1
    assert len(integrator.scc[1]) == 2
    assert_allclose(_evo_array_s2(integrator.scc[0][0]), sc_ops[0] @ sc_ops[0], rtol=1e-06, atol=1e-07)
    assert_allclose(_evo_array_s2(integrator.scc[1][0]), sc_ops[0] @ sc_ops[1], rtol=1e-06, atol=1e-07)
    assert_allclose(_evo_array_s2(integrator.scc[1][1]), sc_ops[1] @ sc_ops[1], rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(sc_ops[0] - sc_ops[0].conj().T)) > 1e-08
    assert np.max(np.abs(sc_ops[0] @ sc_ops[1] - sc_ops[1] @ sc_ops[0])) > 1e-08
    assert np.max(np.abs(expected_cpcds[0].imag)) > 1e-08

def test_qsc_r1_statevector_step_matches_explicit_rouchon_reference_s2_2():
    integrator, rhs, H, c_ops, sc_ops = _build_integrator_s2(dt=0.037)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    dt = 0.037
    dW = np.array([0.071, -0.113], dtype=float)
    state0 = Qobj(psi.reshape((-1, 1))).data
    integrator.set_state(0.0, state0, _fixed_wiener_s2([dW]))
    assert rhs.feedback is integrator.wiener
    actual = integrator._step(0.0, state0, dt, dW)
    expected = _state_step_reference_s2(H, c_ops, sc_ops, psi, dt, dW)
    _assert_qubit_state_equivalent(actual, expected)
    v = _data_array_s2(actual)[:, 0]
    actual_projector = np.outer(v, np.conj(v))
    initial_projector = np.outer(psi, np.conj(psi))
    assert np.max(np.abs(actual_projector - initial_projector)) > 1e-06
    assert np.max(np.abs(actual_projector.imag)) > 1e-08

def test_qsc_r1_density_step_matches_explicit_left_right_reference_s2_3():
    integrator, rhs, H, c_ops, sc_ops = _build_integrator_s2(dt=0.031, issuper=True)
    rng = np.random.default_rng(42)
    a_mat = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    rho = a_mat @ a_mat.conj().T
    rho = rho / np.trace(rho)
    assert np.max(np.abs(rho[0, 1].imag)) > 1e-08
    rho_data = Qobj(rho).data
    stacked = stack_columns(rho_data)
    assert_allclose(_data_array_s2(unstack_columns(stacked)), rho, rtol=1e-06, atol=1e-07)
    dt = 0.031
    dW = np.array([0.043, -0.079], dtype=float)
    integrator.set_state(0.0, stacked, _fixed_wiener_s2([dW]))
    assert rhs.feedback is integrator.wiener
    assert integrator._issuper is True
    actual = integrator._step(0.0, rho_data, dt, dW)
    expected = _density_step_reference_s2(H, c_ops, sc_ops, rho, dt, dW)
    actual_array = _data_array_s2(actual)
    assert_allclose(actual_array, expected, rtol=1e-06, atol=1e-07)
    assert_allclose(np.trace(actual_array), 1.0, rtol=1e-06, atol=1e-07)
    assert_allclose(actual_array, actual_array.conj().T, rtol=1e-06, atol=1e-07)
    assert np.linalg.eigvalsh(actual_array).min() > -1e-08

def test_qsc_r1_integrate_rounding_warning_copy_and_exact_noise_sum_s2_4():
    integrator, _, H, c_ops, sc_ops = _build_integrator_s2(dt=0.1)
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    initial = Qobj(psi.reshape((-1, 1))).data
    noise_rows = np.array([[0.03, -0.04], [0.01, 0.02], [-0.02, 0.05]], dtype=float)
    integrator.set_state(0.0, initial, _fixed_wiener_s2(noise_rows))
    with pytest.warns(RuntimeWarning, match='Step under minimum step \\(0\\.1\\), skipped\\.'):
        small_t, small_state, small_noise = integrator.integrate(0.04)
    assert_allclose(small_t, 0.0, rtol=0.0, atol=0.0)
    assert small_state is integrator.state
    _assert_qubit_state_equivalent(small_state, psi)
    assert_allclose(small_noise, np.zeros(2), rtol=0.0, atol=0.0)
    returned_t, returned_state, returned_noise = integrator.integrate(0.26)
    expected = psi.reshape((-1, 1))
    for dw in noise_rows:
        expected = _state_step_reference_s2(H, c_ops, sc_ops, expected, 0.1, dw)
    assert_allclose(returned_t, 0.3, rtol=1e-06, atol=1e-07)
    assert_allclose(returned_noise, np.sum(noise_rows, axis=0), rtol=1e-06, atol=1e-07)
    assert returned_state is not integrator.state
    _assert_qubit_state_equivalent(returned_state, expected)
    _assert_qubit_state_equivalent(integrator.state, expected)
    with pytest.raises(ValueError, match='Stochastic integration need increasing times'):
        integrator.integrate(0.2)
    integrator_no_copy, _, H2, c_ops2, sc_ops2 = _build_integrator_s2(dt=0.1)
    integrator_no_copy.set_state(0.0, Qobj(psi.reshape((-1, 1))).data, _fixed_wiener_s2(noise_rows[:1]))
    no_copy_t, no_copy_state, _ = integrator_no_copy.integrate(0.1, copy=False)
    expected_one_step = _state_step_reference_s2(H2, c_ops2, sc_ops2, psi.reshape((-1, 1)), 0.1, noise_rows[0])
    assert_allclose(no_copy_t, 0.1, rtol=1e-06, atol=1e-07)
    assert no_copy_state is integrator_no_copy.state
    _assert_qubit_state_equivalent(no_copy_state, expected_one_step)

# === Segment 3 ===
import warnings
from types import SimpleNamespace
import numpy as np
import pytest
from numpy.testing import assert_allclose
from qutip import Qobj, QobjEvo, liouvillian
from qutip.solver.sode.rouchon import RouchonSODE, StochasticSolver, Wiener, stack_columns

def _qsc_r2_arrays(d=3, seed=42):
    rng = np.random.default_rng(seed)

    def draw():
        return rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    a = draw()
    h = 0.17 * (a + a.conj().T)
    c_ops = [0.16 * draw() for _ in range(2)]
    sc_ops = [0.21 * draw() for _ in range(3)]
    a = draw()
    rho = a @ a.conj().T
    rho /= np.trace(rho)
    k = np.arange(d, dtype=float)
    psi = (k + 1) * np.exp(1j * (0.37 * k + 0.19 * k ** 2))
    psi /= np.linalg.norm(psi)
    return (h, c_ops, sc_ops, rho, psi)

def _qsc_r2_rhs(h, c_ops, sc_ops, issuper, timed=False, storage='Dense'):
    h_aux = np.diag(np.linspace(-0.27, 0.41, h.shape[0])).astype(complex)

    def h_coefficient(t):
        return 0.23 + 0.37 * t if timed else 0.0

    def make_coefficient(index, monitored):

        def coefficient(t):
            if not timed:
                return 1.0
            amplitude_rate = 0.13 if monitored else 0.17
            phase_rate = -0.31 if monitored else 0.23
            return (1 + amplitude_rate * (index + 1) * t) * np.exp(1j * phase_rate * (index + 1) * t)
        return coefficient
    c_coefficients = [make_coefficient(i, False) for i in range(len(c_ops))]
    sc_coefficients = [make_coefficient(i, True) for i in range(len(sc_ops))]

    def q(a):
        return Qobj(a).to(storage)

    def collapse_evo(a, coefficient):
        if timed:
            return QobjEvo([[q(a), coefficient]])
        return QobjEvo(q(a))
    h_evo = QobjEvo([q(h), [q(h_aux), h_coefficient]]) if timed else QobjEvo(q(h))
    feedback = []
    rhs = SimpleNamespace(H=h_evo, c_ops=[collapse_evo(a, f) for a, f in zip(c_ops, c_coefficients)], sc_ops=[collapse_evo(a, f) for a, f in zip(sc_ops, sc_coefficients)], issuper=issuper, feedback=feedback, _register_feedback=feedback.append)

    def model(t):
        return (h + h_coefficient(t) * h_aux, [f(t) * a for a, f in zip(c_ops, c_coefficients)], [f(t) * a for a, f in zip(sc_ops, sc_coefficients)])
    return (rhs, model)

def _qsc_r2_state_data(state, issuper):
    if issuper:
        return stack_columns(Qobj(state).data)
    return Qobj(np.asarray(state).reshape(-1, 1)).data

def _qsc_r2_decode(data, d, issuper):
    array = data.to_array().copy()
    return array.reshape((d, d), order='F') if issuper else array.ravel()

def _qsc_r2_numpy_step(h, c_ops, sc_ops, state, dt, dw):
    density = state.ndim == 2
    rho = state if density else np.outer(state, state.conj())
    signals = np.array([np.trace((op + op.conj().T) @ rho).real for op in sc_ops])
    dy = np.asarray(dw) + dt * signals
    drift = -1j * h.copy()
    for op in [*c_ops, *sc_ops]:
        drift -= 0.5 * (op.conj().T @ op)
    kraus = np.eye(h.shape[0], dtype=complex) + dt * drift
    for i, op in enumerate(sc_ops):
        kraus += dy[i] * op
        kraus += 0.5 * (dy[i] ** 2 - dt) * (op @ op)
        for j in range(i + 1, len(sc_ops)):
            kraus += dy[i] * dy[j] * (op @ sc_ops[j])
    if density:
        out = kraus @ rho @ kraus.conj().T
        for op in c_ops:
            out += dt * (op @ rho @ op.conj().T)
        return out / np.trace(out)
    out = kraus @ state
    return out / np.linalg.norm(out)

def _qsc_r2_assert_state(actual, expected, issuper):
    if issuper:
        assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)
        assert_allclose(actual, actual.conj().T, rtol=0, atol=1e-12)
        assert_allclose(np.trace(actual), 1.0, rtol=0, atol=1e-12)
        assert np.linalg.eigvalsh(actual).min() >= -1e-12
    else:
        actual = np.asarray(actual).ravel()
        expected = np.asarray(expected).ravel()
        assert_allclose(np.vdot(actual, actual), 1.0, rtol=0, atol=1e-12)
        assert_allclose(np.outer(actual, actual.conj()), np.outer(expected, expected.conj()), rtol=1e-10, atol=1e-12)
        y = np.zeros((actual.size, actual.size), dtype=complex)
        y[0, 1], y[1, 0] = (-1j, 1j)
        assert_allclose(np.vdot(actual, y @ actual), np.vdot(expected, y @ expected), rtol=1e-10, atol=1e-12)

@pytest.mark.parametrize('storage', ['Dense', 'CSR'])
def test_qsc_r2_operator_products_and_time_dependence_s3_1(storage):
    h, c_ops, sc_ops, rho, _ = _qsc_r2_arrays()
    assert np.linalg.norm(sc_ops[0] @ sc_ops[1] - sc_ops[1] @ sc_ops[0]) > 0.0001
    assert np.linalg.norm(rho.imag) > 0.0001
    rhs, model = _qsc_r2_rhs(h, c_ops, sc_ops, True, timed=True, storage=storage)
    solver = RouchonSODE(rhs, {'dt': 1 / 64})
    assert solver.num_collapses == 3
    assert [len(row) for row in solver.scc] == [1, 2, 3]
    for t in (0.0, 0.173, 0.619):
        ht, ct, st = model(t)
        drift = -1j * ht
        for op in [*ct, *st]:
            drift -= 0.5 * (op.conj().T @ op)
        assert_allclose(solver.H(t).full(), ht, rtol=1e-12, atol=1e-13)
        assert_allclose(solver.M(t).full(), drift, rtol=1e-12, atol=1e-13)
        for actual, expected in zip(solver.c_ops, ct):
            assert_allclose(actual(t).full(), expected, rtol=1e-12, atol=1e-13)
        for i, op in enumerate(st):
            assert_allclose(solver.cpcds[i](t).full(), op + op.conj().T, rtol=1e-12, atol=1e-13)
        for j in range(3):
            for i in range(j + 1):
                assert_allclose(solver.scc[j][i](t).full(), st[i] @ st[j], rtol=1e-12, atol=1e-13)

@pytest.mark.parametrize('issuper', [False, True], ids=['ket', 'density'])
@pytest.mark.parametrize('num_sc', [0, 1, 3])
@pytest.mark.parametrize('storage', ['Dense', 'CSR'])
def test_qsc_r2_step_matches_noncommuting_numpy_instrument_s3_2(issuper, num_sc, storage):
    h, c_ops, sc_ops, rho, psi = _qsc_r2_arrays(seed=73)
    c_ops = c_ops if issuper else []
    sc_ops = sc_ops[:num_sc]
    initial = rho if issuper else psi
    rhs, _ = _qsc_r2_rhs(h, c_ops, sc_ops, issuper, storage=storage)
    dt, t0 = (1 / 32, 0.375)
    solver = RouchonSODE(rhs, {'dt': dt})
    solver.set_state(t0, _qsc_r2_state_data(initial, issuper), np.random.default_rng(42))
    input_data = Qobj(initial).data
    before = input_data.to_array().copy()
    dw = np.array([0.17, -0.11, 0.09])[:num_sc]
    for increments in (dw, -0.6 * dw + 0.02):
        expected = _qsc_r2_numpy_step(h, c_ops, sc_ops, initial, dt, increments)
        actual = solver._step(t0, input_data, dt, increments)
        _qsc_r2_assert_state(_qsc_r2_decode(actual, 3, issuper), expected, issuper)
        assert_allclose(input_data.to_array(), before, rtol=0, atol=0)

@pytest.mark.parametrize('issuper', [False, True], ids=['ket', 'density'])
def test_qsc_r2_complex_unitary_covariance_s3_3(issuper):
    h, c_ops, sc_ops, rho, psi = _qsc_r2_arrays(d=4, seed=91)
    c_ops = c_ops if issuper else []
    initial = rho if issuper else psi
    projector = rho if issuper else np.outer(psi, psi.conj())
    swap = np.eye(4)[[0, 2, 1, 3]]
    assert np.linalg.norm(swap @ projector @ swap.T - projector) > 0.0001
    rng = np.random.default_rng(92)
    z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    q, r = np.linalg.qr(z)
    phases = np.diag(r) / np.abs(np.diag(r))
    unitary = q * phases
    assert_allclose(unitary.conj().T @ unitary, np.eye(4), rtol=0, atol=1e-12)

    def rotate(op):
        return unitary @ op @ unitary.conj().T
    rotated = rotate(initial) if issuper else unitary @ initial
    dt, t0 = (1 / 32, 0.25)
    dw = np.array([0.12, -0.08, 0.15])
    outputs = []
    for ht, ct, st, state in ((h, c_ops, sc_ops, initial), (rotate(h), [rotate(op) for op in c_ops], [rotate(op) for op in sc_ops], rotated)):
        rhs, _ = _qsc_r2_rhs(ht, ct, st, issuper)
        solver = RouchonSODE(rhs, {'dt': dt})
        solver.set_state(t0, _qsc_r2_state_data(state, issuper), np.random.default_rng(42))
        out = solver._step(t0, Qobj(state).data, dt, dw)
        actual = _qsc_r2_decode(out, 4, issuper)
        expected = _qsc_r2_numpy_step(ht, ct, st, state, dt, dw)
        _qsc_r2_assert_state(actual, expected, issuper)
        outputs.append(actual)
    expected_rotated = rotate(outputs[0]) if issuper else unitary @ outputs[0]
    _qsc_r2_assert_state(outputs[1], expected_rotated, issuper)

def test_qsc_r2_ket_and_density_paths_agree_on_pure_states_s3_4():
    h, _, sc_ops, _, psi = _qsc_r2_arrays(seed=51)
    rho = np.outer(psi, psi.conj())
    dt, t0 = (1 / 64, 0.125)
    ket_rhs, _ = _qsc_r2_rhs(h, [], sc_ops, False)
    rho_rhs, _ = _qsc_r2_rhs(h, [], sc_ops, True)
    ket_solver = RouchonSODE(ket_rhs, {'dt': dt})
    rho_solver = RouchonSODE(rho_rhs, {'dt': dt})
    ket_solver.set_state(t0, _qsc_r2_state_data(psi, False), np.random.default_rng(42))
    rho_solver.set_state(t0, _qsc_r2_state_data(rho, True), np.random.default_rng(42))
    reference = psi.copy()
    for j, dw in enumerate((np.array([0.12, -0.08, 0.04]), np.array([-0.03, 0.11, -0.09]), np.array([0.07, 0.02, -0.04]))):
        t = t0 + j * dt
        reference = _qsc_r2_numpy_step(h, [], sc_ops, reference, dt, dw)
        psi = _qsc_r2_decode(ket_solver._step(t, Qobj(psi).data, dt, dw), 3, False)
        rho = _qsc_r2_decode(rho_solver._step(t, Qobj(rho).data, dt, dw), 3, True)
        _qsc_r2_assert_state(psi, reference, False)
        _qsc_r2_assert_state(rho, np.outer(reference, reference.conj()), True)
        assert_allclose(rho, np.outer(psi, psi.conj()), rtol=1e-10, atol=1e-12)

@pytest.mark.parametrize('issuper', [False, True], ids=['ket', 'density'])
@pytest.mark.parametrize('source_kind', ['generator', 'wiener'])
def test_qsc_r2_time_dependent_integration_noise_partition_and_copy_s3_5(issuper, source_kind):
    h, c_ops, sc_ops, rho, psi = _qsc_r2_arrays(seed=66)
    c_ops = c_ops if issuper else []
    initial = rho if issuper else psi
    rhs, model = _qsc_r2_rhs(h, c_ops, sc_ops, issuper, timed=True)
    dt, t0, seed = (1 / 64, 0.125, 2025)
    solver = RouchonSODE(rhs, {'dt': dt})
    source = np.random.default_rng(seed)
    if source_kind == 'wiener':
        source = Wiener(t0, dt, source, (1, len(sc_ops)))
    solver.set_state(t0, _qsc_r2_state_data(initial, issuper), source)
    assert len(rhs.feedback) == 1
    assert rhs.feedback[0] is solver.wiener
    if source_kind == 'wiener':
        assert solver.wiener is source
    reference_noise = Wiener(t0, dt, np.random.default_rng(seed), (1, len(sc_ops)))
    expected = initial.copy()
    current_time = t0
    total_noise = np.zeros(len(sc_ops))
    for chunk_index, (count, copy) in enumerate(((2, True), (3, False))):
        increments = reference_noise.dW(current_time, count)[:, 0, :]
        for j, dw in enumerate(increments):
            ht, ct, st = model(current_time + j * dt)
            expected = _qsc_r2_numpy_step(ht, ct, st, expected, dt, dw)
        target = current_time + count * dt
        actual_time, actual_data, noise = solver.integrate(target, copy=copy)
        assert_allclose(actual_time, target, rtol=0, atol=0)
        assert_allclose(solver.t, target, rtol=0, atol=0)
        assert_allclose(noise, increments.sum(axis=0), rtol=0, atol=1e-14)
        _qsc_r2_assert_state(_qsc_r2_decode(actual_data, 3, issuper), expected, issuper)
        if copy:
            assert actual_data is not solver.state
        else:
            assert actual_data is solver.state
        if chunk_index == 0:
            saved_data = actual_data
            saved_values = actual_data.to_array().copy()
        else:
            assert_allclose(saved_data.to_array(), saved_values, rtol=0, atol=0)
        total_noise += noise
        current_time = target
    whole_rhs, _ = _qsc_r2_rhs(h, c_ops, sc_ops, issuper, timed=True)
    whole = RouchonSODE(whole_rhs, {'dt': dt})
    whole.set_state(t0, _qsc_r2_state_data(initial, issuper), np.random.default_rng(seed))
    whole_time, whole_data, whole_noise = whole.integrate(t0 + 5 * dt)
    assert_allclose(whole_time, current_time, rtol=0, atol=0)
    assert_allclose(whole_noise, total_noise, rtol=0, atol=1e-14)
    _qsc_r2_assert_state(_qsc_r2_decode(whole_data, 3, issuper), expected, issuper)

@pytest.mark.parametrize('multiple, expected_steps, skipped', [(0.0, 0, True), (0.25, 0, True), (0.5 - 2 ** (-10), 0, True), (0.5, 0, False), (0.5 + 2 ** (-10), 1, False), (1.0, 1, False), (1.5 - 2 ** (-10), 1, False), (1.5, 1, False), (1.5 + 2 ** (-10), 2, False), (2.75, 3, False)])
def test_qsc_r2_rounding_thresholds_and_unconsumed_noise_s3_6(multiple, expected_steps, skipped):
    h, c_ops, sc_ops, rho, _ = _qsc_r2_arrays(d=2, seed=43)
    c_ops, sc_ops = (c_ops[:1], sc_ops[:1])
    rhs, _ = _qsc_r2_rhs(h, c_ops, sc_ops, True)
    dt, t0, seed = (1 / 32, 0.125, 121)
    solver = RouchonSODE(rhs, {'dt': dt})
    solver.set_state(t0, _qsc_r2_state_data(rho, True), np.random.default_rng(seed))
    reference_noise = Wiener(t0, dt, np.random.default_rng(seed), (1, 1))
    increments = reference_noise.dW(t0, expected_steps + 1)[:, 0, :]
    expected = rho.copy()
    for dw in increments[:expected_steps]:
        expected = _qsc_r2_numpy_step(h, c_ops, sc_ops, expected, dt, dw)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        actual_time, actual_data, noise = solver.integrate(t0 + multiple * dt)
    if skipped:
        assert len(caught) == 1
        assert caught[0].category is RuntimeWarning
        assert 'Step under minimum step' in str(caught[0].message)
    else:
        assert len(caught) == 0
    expected_time = t0 + expected_steps * dt
    assert_allclose(actual_time, expected_time, rtol=0, atol=0)
    assert_allclose(solver.t, expected_time, rtol=0, atol=0)
    assert_allclose(noise, increments[:expected_steps].sum(axis=0), rtol=0, atol=1e-14)
    _qsc_r2_assert_state(_qsc_r2_decode(actual_data, 2, True), expected, True)
    expected = _qsc_r2_numpy_step(h, c_ops, sc_ops, expected, dt, increments[expected_steps])
    next_time, next_data, next_noise = solver.integrate(expected_time + dt)
    assert_allclose(next_time, expected_time + dt, rtol=0, atol=0)
    assert_allclose(next_noise, increments[expected_steps], rtol=0, atol=1e-14)
    _qsc_r2_assert_state(_qsc_r2_decode(next_data, 2, True), expected, True)

def test_qsc_r2_soft_reset_preserves_trajectory_and_wiener_s3_7():
    h, c_ops, sc_ops, rho, _ = _qsc_r2_arrays(seed=87)
    rhs, model = _qsc_r2_rhs(h, c_ops, sc_ops, True, timed=True)
    dt, t0, seed = (1 / 64, 0.125, 912)
    solver = RouchonSODE(rhs, {'dt': dt})
    solver.set_state(t0, _qsc_r2_state_data(rho, True), np.random.default_rng(seed))
    reference_noise = Wiener(t0, dt, np.random.default_rng(seed), (1, 3))
    increments = reference_noise.dW(t0, 4)[:, 0, :]
    expected = rho.copy()
    for j in range(2):
        expected = _qsc_r2_numpy_step(*model(t0 + j * dt), expected, dt, increments[j])
    time_before, data_before, noise_before = solver.integrate(t0 + 2 * dt)
    _qsc_r2_assert_state(_qsc_r2_decode(data_before, 3, True), expected, True)
    assert_allclose(noise_before, increments[:2].sum(axis=0), rtol=0, atol=1e-14)
    snapshot = solver.state.to_array().copy()
    wiener_before = solver.wiener
    solver.reset()
    assert solver.wiener is wiener_before
    assert len(rhs.feedback) == 2
    assert rhs.feedback[0] is rhs.feedback[1] is wiener_before
    assert_allclose(solver.t, time_before, rtol=0, atol=0)
    assert_allclose(solver.state.to_array(), snapshot, rtol=0, atol=0)
    assert_allclose(solver._tmp.to_array(), np.zeros((3, 3)), rtol=0, atol=0)
    assert_allclose(solver._out.to_array(), np.zeros((3, 3)), rtol=0, atol=0)
    for j in range(2, 4):
        expected = _qsc_r2_numpy_step(*model(t0 + j * dt), expected, dt, increments[j])
    actual_time, actual_data, noise = solver.integrate(t0 + 4 * dt)
    assert_allclose(actual_time, t0 + 4 * dt, rtol=0, atol=0)
    assert_allclose(noise, increments[2:].sum(axis=0), rtol=0, atol=1e-14)
    _qsc_r2_assert_state(_qsc_r2_decode(actual_data, 3, True), expected, True)

@pytest.mark.parametrize('issuper', [False, True], ids=['ket', 'density'])
def test_qsc_r2_invalid_requests_leave_state_and_noise_unchanged_s3_8(issuper):
    h, c_ops, sc_ops, rho, psi = _qsc_r2_arrays(d=2, seed=49)
    c_ops = c_ops[:1] if issuper else []
    sc_ops = sc_ops[:2]
    initial = rho if issuper else psi
    rhs, _ = _qsc_r2_rhs(h, c_ops, sc_ops, issuper)
    dt, t0, seed = (1 / 32, 0.125, 102)
    solver = RouchonSODE(rhs, {'dt': dt})
    solver.set_state(t0, _qsc_r2_state_data(initial, issuper), np.random.default_rng(seed))
    snapshot = solver.state.to_array().copy()
    original_wiener = solver.wiener
    with pytest.raises(ValueError, match='Stochastic integration need increasing times'):
        solver.integrate(t0 - dt / 8)
    assert_allclose(solver.t, t0, rtol=0, atol=0)
    assert_allclose(solver.state.to_array(), snapshot, rtol=0, atol=0)
    with pytest.raises(NotImplementedError, match='Changing stochastic integrator options is not supported'):
        solver.reset(hard=True)
    assert solver.wiener is original_wiener
    assert len(rhs.feedback) == 1
    assert_allclose(solver.t, t0, rtol=0, atol=0)
    assert_allclose(solver.state.to_array(), snapshot, rtol=0, atol=0)
    reference_noise = Wiener(t0, dt, np.random.default_rng(seed), (1, 2))
    dw = reference_noise.dW(t0, 1)[0, 0, :]
    expected = _qsc_r2_numpy_step(h, c_ops, sc_ops, initial, dt, dw)
    actual_time, actual_data, noise = solver.integrate(t0 + dt)
    assert_allclose(actual_time, t0 + dt, rtol=0, atol=0)
    assert_allclose(noise, dw, rtol=0, atol=1e-14)
    _qsc_r2_assert_state(_qsc_r2_decode(actual_data, 2, issuper), expected, issuper)

def test_qsc_r2_feedback_refresh_and_reinitialization_s3_9():
    h, c_ops, sc_ops, rho, _ = _qsc_r2_arrays(seed=96)
    rhs, _ = _qsc_r2_rhs(h, c_ops, sc_ops, True)
    dt = 1 / 32
    solver = RouchonSODE(rhs, {'dt': dt})
    new_h = 0.7 * h + np.diag([0.1, -0.2, 0.3])
    new_c = [1.2 * c_ops[0], (0.8 - 0.2j) * c_ops[1]]
    new_sc = [scale * op for scale, op in zip((0.7 + 0.2j, 1.1 - 0.3j, -0.4 + 0.6j), sc_ops)]

    def register_feedback(wiener):
        rhs.feedback.append(wiener)
        rhs.H = QobjEvo(Qobj(new_h))
        rhs.c_ops = [QobjEvo(Qobj(op)) for op in new_c]
        rhs.sc_ops = [QobjEvo(Qobj(op)) for op in new_sc]
    rhs._register_feedback = register_feedback
    second_rho = _qsc_r2_arrays(seed=97)[3]
    dw = np.array([0.14, -0.06, 0.09])
    for index, initial in enumerate((rho, second_rho)):
        t0 = 0.125 + index * 0.25
        solver.set_state(t0, _qsc_r2_state_data(initial, True), np.random.default_rng(42 + index))
        assert len(rhs.feedback) == index + 1
        assert rhs.feedback[-1] is solver.wiener
        assert_allclose(solver.t, t0, rtol=0, atol=0)
        assert_allclose(solver.state.to_array(), initial.reshape(-1, 1, order='F'), rtol=0, atol=0)
        assert_allclose(solver.H(t0).full(), new_h, rtol=0, atol=0)
        assert_allclose(solver._tmp.to_array(), np.zeros((3, 3)), rtol=0, atol=0)
        assert_allclose(solver._out.to_array(), np.zeros((3, 3)), rtol=0, atol=0)
        expected = _qsc_r2_numpy_step(new_h, new_c, new_sc, initial, dt, dw)
        old_operator_result = _qsc_r2_numpy_step(h, c_ops, sc_ops, initial, dt, dw)
        assert np.linalg.norm(expected - old_operator_result) > 1e-05
        actual = solver._step(t0, Qobj(initial).data, dt, dw)
        _qsc_r2_assert_state(_qsc_r2_decode(actual, 3, True), expected, True)

@pytest.mark.parametrize('issuper', [False, True], ids=['ket', 'density'])
def test_qsc_r2_no_collapse_integrates_normalized_euler_power_s3_10(issuper):
    h, _, _, rho, psi = _qsc_r2_arrays(d=2, seed=39)
    initial = rho if issuper else psi
    rhs, _ = _qsc_r2_rhs(h, [], [], issuper)
    dt, t0 = (1 / 32, 0.125)
    solver = RouchonSODE(rhs, {'dt': dt})
    solver.set_state(t0, _qsc_r2_state_data(initial, issuper), np.random.default_rng(42))
    propagator = np.linalg.matrix_power(np.eye(2) - 1j * dt * h, 3)
    if issuper:
        expected = propagator @ rho @ propagator.conj().T
        expected /= np.trace(expected)
    else:
        expected = propagator @ psi
        expected /= np.linalg.norm(expected)
    actual_time, actual_data, noise = solver.integrate(t0 + 3 * dt)
    assert_allclose(actual_time, t0 + 3 * dt, rtol=0, atol=0)
    np.testing.assert_array_equal(noise, np.zeros(0))
    _qsc_r2_assert_state(_qsc_r2_decode(actual_data, 2, issuper), expected, issuper)

def test_qsc_r2_options_are_isolated_and_method_registered_s3_11():
    h, c_ops, sc_ops, _, _ = _qsc_r2_arrays(d=2)
    rhs, _ = _qsc_r2_rhs(h, c_ops, sc_ops, True)
    first = RouchonSODE(rhs, {'dt': 1 / 32, 'tol': 3e-09})
    second = RouchonSODE(rhs, {})
    defaults = {'dt': 0.0001, 'tol': 1e-07}
    assert first.options == {'dt': 1 / 32, 'tol': 3e-09}
    assert second.options == defaults
    first.options = {'dt': 1 / 64, 'tol': 7e-10}
    assert first.options == {'dt': 1 / 64, 'tol': 7e-10}
    assert second.options == defaults
    assert RouchonSODE.integrator_options == defaults
    assert StochasticSolver.avail_integrators()['rouchon'] is RouchonSODE
    first.reset()
    with pytest.raises(NotImplementedError, match='Changing stochastic integrator options is not supported'):
        first.reset(hard=True)
    assert first.options == {'dt': 1 / 64, 'tol': 7e-10}
    assert rhs.feedback == []

def test_qsc_r2_premade_liouvillian_is_rejected_s3_12():
    h, c_ops, sc_ops, _, _ = _qsc_r2_arrays(d=2, seed=57)
    rhs, _ = _qsc_r2_rhs(h, c_ops, sc_ops, True)
    rhs.H = QobjEvo(liouvillian(Qobj(h), [Qobj(op) for op in c_ops]))
    with pytest.raises(TypeError, match='premade Liouvillian'):
        RouchonSODE(rhs, {'dt': 1 / 64})
    assert rhs.feedback == []
