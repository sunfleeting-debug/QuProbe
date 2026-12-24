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
import warnings
from types import SimpleNamespace
import numpy as np
import pytest
from numpy.testing import assert_allclose
from qutip import Qobj, QobjEvo, liouvillian
from qutip.solver.sode.rouchon import RouchonSODE, StochasticSolver, Wiener, stack_columns, unstack_columns

@pytest.mark.parametrize('storage', ['Dense', 'CSR'])
def test_qsc_noobs_r1_time_dependent_operator_algebra_s1_1(storage):
    rng = np.random.default_rng(4217)
    d = 3
    a = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    b = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    h0 = 0.19 * (a + a.conj().T)
    h1 = 0.11 * (b + b.conj().T)
    sc = [0.21 * (rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))) for _ in range(3)]
    c = [0.17 * (rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))) for _ in range(2)]
    assert np.linalg.norm(h0 @ h1 - h1 @ h0) > 0.001
    assert np.linalg.norm(sc[0] @ sc[1] - sc[1] @ sc[0]) > 0.001
    for op in sc + c:
        assert np.linalg.norm(op - op.conj().T) > 0.001
        assert np.linalg.norm(op - op.T) > 0.001
    rhs = SimpleNamespace(H=QobjEvo([Qobj(h0).to(storage), [Qobj(h1).to(storage), lambda t: 0.23 + 0.41 * t]]), c_ops=[QobjEvo([[Qobj(c[0]).to(storage), lambda t: 0.91 + 0.27 * t]]), QobjEvo(Qobj(c[1]).to(storage))], sc_ops=[QobjEvo(Qobj(sc[0]).to(storage)), QobjEvo([[Qobj(sc[1]).to(storage), lambda t: 1 + (0.31 + 0.47j) * t]]), QobjEvo([[Qobj(sc[2]).to(storage), lambda t: np.exp(-0.39j * t)]])], issuper=True, _register_feedback=lambda noise: None)
    solver = RouchonSODE(rhs, {'dt': 0.03125})
    assert solver.num_collapses == 3
    assert [len(row) for row in solver.scc] == [1, 2, 3]
    for t in (0.0, 0.173, 0.421):
        ht = h0 + (0.23 + 0.41 * t) * h1
        ct = [(0.91 + 0.27 * t) * c[0], c[1]]
        st = [sc[0], (1 + (0.31 + 0.47j) * t) * sc[1], np.exp(-0.39j * t) * sc[2]]
        gram = sum((op.conj().T @ op for op in ct + st), np.zeros((d, d), dtype=complex))
        assert_allclose(solver.H(t).full(), ht, rtol=1e-12, atol=1e-12)
        assert_allclose(solver.M(t).full(), -1j * ht - 0.5 * gram, rtol=1e-12, atol=1e-12)
        for i, op in enumerate(st):
            assert_allclose(solver.cpcds[i](t).full(), op + op.conj().T, rtol=1e-12, atol=1e-12)
        for j in range(len(st)):
            for i in range(j + 1):
                assert_allclose(solver.scc[j][i](t).full(), st[i] @ st[j], rtol=1e-12, atol=1e-12)

@pytest.mark.parametrize('storage', ['Dense', 'CSR'])
@pytest.mark.parametrize('issuper', [False, True])
@pytest.mark.parametrize('num_noise', [0, 1, 3])
def test_qsc_noobs_r1_step_matches_normalized_kraus_polynomial_s1_2(storage, issuper, num_noise):
    rng = np.random.default_rng(813)
    d = 3
    a = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    h = 0.23 * (a + a.conj().T)
    sc = [0.19 * (rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))) for _ in range(num_noise)]
    c = [0.16 * (rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))) for _ in range(2 if issuper else 0)]
    psi = np.array([0.42, 0.63 * np.exp(0.73j), 0.51 * np.exp(-0.41j)], dtype=complex)
    psi /= np.linalg.norm(psi)
    if issuper:
        a = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
        rho = a @ a.conj().T
        rho /= np.trace(rho)
        state0 = stack_columns(Qobj(rho).to('Dense').data)
        assert_allclose(state0.to_array()[:, 0], rho.reshape(-1, order='F'))
        assert_allclose(unstack_columns(state0).to_array(), rho)
    else:
        rho = np.outer(psi, psi.conj())
        state0 = Qobj(psi).to('Dense').data
    feedback = []
    rhs = SimpleNamespace(H=QobjEvo(Qobj(h).to(storage)), c_ops=[QobjEvo(Qobj(op).to(storage)) for op in c], sc_ops=[QobjEvo(Qobj(op).to(storage)) for op in sc], issuper=issuper, _register_feedback=feedback.append)
    dt = 0.037
    t = 0.213
    solver = RouchonSODE(rhs, {'dt': dt})
    solver.set_state(t, state0, np.random.default_rng(42))
    assert feedback == [solver.wiener]
    assert solver.t == t
    assert solver._is_set
    buffer_shape = (d, d) if issuper else (d, 1)
    assert_allclose(solver._tmp.to_array(), np.zeros(buffer_shape), atol=0)
    assert_allclose(solver._out.to_array(), np.zeros(buffer_shape), atol=0)
    dw = np.array([0.123, -0.084, 0.067])[:num_noise]
    dy = np.array([dt * np.trace((op + op.conj().T) @ rho).real for op in sc]) + dw
    gram = sum((op.conj().T @ op for op in c + sc), np.zeros((d, d), dtype=complex))
    k = np.eye(d, dtype=complex) + dt * (-1j * h - 0.5 * gram)
    for i, op in enumerate(sc):
        k += dy[i] * op + 0.5 * (dy[i] ** 2 - dt) * (op @ op)
    for j in range(num_noise):
        for i in range(j):
            k += dy[i] * dy[j] * (sc[i] @ sc[j])
    expected = k @ rho @ k.conj().T
    for op in c:
        expected += dt * (op @ rho @ op.conj().T)
    expected /= np.trace(expected)
    step_input = unstack_columns(state0) if issuper else state0
    input_snapshot = step_input.to_array().copy()
    result = solver._step(t, step_input, dt, dw).to_array()
    assert_allclose(step_input.to_array(), input_snapshot, rtol=0, atol=0)
    if issuper:
        actual = result
    else:
        ket = result[:, 0]
        assert_allclose(np.vdot(ket, ket), 1.0, rtol=1e-12, atol=1e-12)
        actual = np.outer(ket, ket.conj())
    assert_allclose(actual, expected, rtol=1e-11, atol=1e-12)
    assert_allclose(actual, actual.conj().T, rtol=1e-12, atol=1e-12)
    assert_allclose(np.trace(actual), 1.0, rtol=1e-12, atol=1e-12)
    assert np.linalg.eigvalsh(actual).min() >= -1e-12
    assert np.linalg.norm(expected - rho) > 0.0001
    y01 = np.zeros((d, d), dtype=complex)
    y01[0, 1], y01[1, 0] = (-1j, 1j)
    assert_allclose(np.trace(y01 @ actual), np.trace(y01 @ expected), rtol=1e-11, atol=1e-12)

@pytest.mark.parametrize('issuper', [False, True])
def test_qsc_noobs_r1_time_dependent_integration_matches_numpy_path_s1_3(issuper):
    rng = np.random.default_rng(9601)
    d = 3
    a = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    b = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    h0 = 0.18 * (a + a.conj().T)
    h1 = 0.13 * (b + b.conj().T)
    sc = [0.18 * (rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))) for _ in range(3)]
    c = [0.14 * (rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))) for _ in range(2 if issuper else 0)]
    psi = np.array([0.47, 0.61 * np.exp(0.83j), 0.53 * np.exp(-0.57j)])
    psi /= np.linalg.norm(psi)
    if issuper:
        a = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
        initial_rho = a @ a.conj().T
        initial_rho /= np.trace(initial_rho)
        state0 = stack_columns(Qobj(initial_rho).data)
    else:
        initial_rho = np.outer(psi, psi.conj())
        state0 = Qobj(psi).data
    feedback = []
    rhs = SimpleNamespace(H=QobjEvo([Qobj(h0), [Qobj(h1), lambda t: 0.19 + 0.7 * t]]), c_ops=[QobjEvo([[Qobj(c[0]), lambda t: 0.83 + 0.29 * t]]), QobjEvo(Qobj(c[1]))] if issuper else [], sc_ops=[QobjEvo([[Qobj(sc[0]), lambda t: 1 + (0.27 + 0.31j) * t]]), QobjEvo([[Qobj(sc[1]), lambda t: np.exp(-0.41j * t)]]), QobjEvo(Qobj(sc[2]))], issuper=issuper, _register_feedback=feedback.append)
    t0, dt = (0.125, 0.03125)
    noise = Wiener(t0, dt, np.random.default_rng(42), (1, 3))
    increments = noise.dW(t0, 5)[:, 0, :].copy()
    solver = RouchonSODE(rhs, {'dt': dt})
    solver.set_state(t0, state0, noise)
    assert solver.wiener is noise
    assert feedback == [noise]
    expected_states = [initial_rho.copy()]
    for n, dw in enumerate(increments):
        t = t0 + n * dt
        rho = expected_states[-1]
        ht = h0 + (0.19 + 0.7 * t) * h1
        st = [(1 + (0.27 + 0.31j) * t) * sc[0], np.exp(-0.41j * t) * sc[1], sc[2]]
        ct = [(0.83 + 0.29 * t) * c[0], c[1]] if issuper else []
        dy = dw + dt * np.array([np.trace((op + op.conj().T) @ rho).real for op in st])
        gram = sum((op.conj().T @ op for op in ct + st), np.zeros((d, d), dtype=complex))
        k = np.eye(d, dtype=complex) + dt * (-1j * ht - 0.5 * gram)
        for i, op in enumerate(st):
            k += dy[i] * op + 0.5 * (dy[i] ** 2 - dt) * (op @ op)
        for j in range(len(st)):
            for i in range(j):
                k += dy[i] * dy[j] * (st[i] @ st[j])
        updated = k @ rho @ k.conj().T
        for op in ct:
            updated += dt * (op @ rho @ op.conj().T)
        expected_states.append(updated / np.trace(updated))
    returned_copies = []
    for requested_steps, completed_steps, start, copy in ((2.75, 3, 0, True), (5.25, 5, 3, False)):
        time, data, total_dw = solver.integrate(t0 + requested_steps * dt, copy=copy)
        assert time == t0 + completed_steps * dt
        assert solver.t == time
        assert_allclose(total_dw, increments[start:completed_steps].sum(axis=0), rtol=1e-13, atol=1e-13)
        if copy:
            assert data is not solver.state
            returned_copies.append((data, data.to_array().copy()))
        else:
            assert data is solver.state
        array = data.to_array()
        if issuper:
            actual = array.reshape((d, d), order='F')
            assert_allclose(unstack_columns(data).to_array(), actual, rtol=0, atol=0)
        else:
            ket = array[:, 0]
            assert_allclose(np.vdot(ket, ket), 1.0, atol=1e-12)
            actual = np.outer(ket, ket.conj())
        assert_allclose(actual, expected_states[completed_steps], rtol=1e-10, atol=1e-12)
        assert_allclose(np.trace(actual), 1.0, atol=1e-12)
        assert np.linalg.eigvalsh(actual).min() >= -1e-12
    for data, snapshot in returned_copies:
        assert_allclose(data.to_array(), snapshot, rtol=0, atol=0)

@pytest.mark.parametrize('issuper', [False, True])
def test_qsc_noobs_r1_step_is_covariant_under_complex_basis_change_s1_4(issuper):
    rng = np.random.default_rng(577)
    d = 3
    z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    u, r = np.linalg.qr(z)
    u = u * (np.diag(r) / np.abs(np.diag(r)))
    assert_allclose(u.conj().T @ u, np.eye(d), atol=1e-12)
    a = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    h = 0.17 * (a + a.conj().T)
    sc = [0.22 * (rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))) for _ in range(3)]
    c = [0.15 * (rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))) for _ in range(2 if issuper else 0)]
    psi = np.array([0.57, 0.39 * np.exp(0.67j), 0.72 * np.exp(-0.91j)])
    psi /= np.linalg.norm(psi)
    if issuper:
        a = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
        rho = a @ a.conj().T
        rho /= np.trace(rho)
    else:
        rho = np.outer(psi, psi.conj())
    outputs = []
    for basis in (np.eye(d, dtype=complex), u):
        transformed_rho = basis @ rho @ basis.conj().T
        rhs = SimpleNamespace(H=QobjEvo(Qobj(basis @ h @ basis.conj().T)), c_ops=[QobjEvo(Qobj(basis @ op @ basis.conj().T)) for op in c], sc_ops=[QobjEvo(Qobj(basis @ op @ basis.conj().T)) for op in sc], issuper=issuper, _register_feedback=lambda noise: None)
        state0 = stack_columns(Qobj(transformed_rho).data) if issuper else Qobj(basis @ psi).data
        solver = RouchonSODE(rhs, {'dt': 0.029})
        solver.set_state(0.173, state0, np.random.default_rng(42))
        step_input = unstack_columns(state0) if issuper else state0
        result = solver._step(0.173, step_input, 0.029, np.array([0.113, -0.079, 0.051])).to_array()
        if issuper:
            outputs.append(result)
        else:
            ket = result[:, 0]
            assert_allclose(np.vdot(ket, ket), 1.0, atol=1e-12)
            outputs.append(np.outer(ket, ket.conj()))
    assert_allclose(outputs[1], u @ outputs[0] @ u.conj().T, rtol=1e-11, atol=1e-12)
    y01 = np.zeros((d, d), dtype=complex)
    y01[0, 1], y01[1, 0] = (-1j, 1j)
    assert_allclose(np.trace(u @ y01 @ u.conj().T @ outputs[1]), np.trace(y01 @ outputs[0]), rtol=1e-11, atol=1e-12)
    assert_allclose(np.linalg.eigvalsh(outputs[1]), np.linalg.eigvalsh(outputs[0]), rtol=1e-11, atol=1e-12)

def test_qsc_noobs_r1_pure_density_and_ket_trajectories_agree_s1_5():
    rng = np.random.default_rng(2027)
    d = 4
    a = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    h = 0.12 * (a + a.conj().T)
    sc = [0.14 * (rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))) for _ in range(3)]
    psi = np.array([0.41, 0.2 * np.exp(0.37j), 0.56 * np.exp(0.73j), 0.67 * np.exp(-0.43j)])
    psi /= np.linalg.norm(psi)
    rho = np.outer(psi, psi.conj())
    t0, dt = (0.0625, 0.015625)
    solvers = []
    for issuper in (False, True):
        rhs = SimpleNamespace(H=QobjEvo(Qobj(h)), c_ops=[], sc_ops=[QobjEvo(Qobj(op)) for op in sc], issuper=issuper, _register_feedback=lambda noise: None)
        solver = RouchonSODE(rhs, {'dt': dt})
        initial = stack_columns(Qobj(rho).data) if issuper else Qobj(psi).data
        solver.set_state(t0, initial, np.random.default_rng(42))
        solvers.append(solver)
    reference_noise = Wiener(t0, dt, np.random.default_rng(42), (1, 3))
    increments = reference_noise.dW(t0, 4)[:, 0, :].copy()
    y = np.array([[0, -1j], [1j, 0]])
    z = np.diag([1.0, -1.0])
    observables = (np.kron(np.eye(2), y), np.kron(y, z), np.kron(y, y))
    for n in range(1, 5):
        target = t0 + n * dt
        tk, ket_data, dwk = solvers[0].integrate(target, copy=False)
        tr, rho_data, dwr = solvers[1].integrate(target, copy=False)
        assert tk == tr == target
        assert ket_data is solvers[0].state
        assert rho_data is solvers[1].state
        assert_allclose(dwk, increments[n - 1], rtol=0, atol=0)
        assert_allclose(dwr, increments[n - 1], rtol=0, atol=0)
        ket = ket_data.to_array()[:, 0]
        actual_rho = rho_data.to_array().reshape((d, d), order='F')
        projector = np.outer(ket, ket.conj())
        assert_allclose(actual_rho, projector, rtol=1e-10, atol=1e-12)
        assert_allclose(np.vdot(ket, ket), 1.0, atol=1e-12)
        assert_allclose(np.trace(actual_rho @ actual_rho), 1.0, atol=1e-12)
        assert_allclose(np.linalg.eigvalsh(actual_rho), [0, 0, 0, 1], rtol=1e-11, atol=1e-12)
        for observable in observables:
            assert_allclose(np.trace(observable @ actual_rho), np.vdot(ket, observable @ ket), rtol=1e-11, atol=1e-12)

@pytest.mark.parametrize('fraction,steps,skipped', [(0.0, 0, True), (0.25, 0, True), (0.5, 0, False), (0.75, 1, False), (1.0, 1, False), (1.25, 1, False), (1.5, 1, False), (1.75, 2, False), (2.5, 2, False), (2.75, 3, False)])
def test_qsc_noobs_r1_time_rounding_and_skipped_step_semantics_s1_6(fraction, steps, skipped):
    h = np.array([[0.21, 0.17 + 0.23j], [0.17 - 0.23j, -0.36]])
    sc = [np.array([[0.13 + 0.07j, -0.19 + 0.11j], [0.09 - 0.17j, -0.04 + 0.15j]]), np.array([[-0.08 + 0.03j, 0.16 + 0.09j], [-0.12 + 0.14j, 0.11 - 0.06j]])]
    rho0 = np.array([[0.63, 0.12 + 0.19j], [0.12 - 0.19j, 0.37]])
    rhs = SimpleNamespace(H=QobjEvo(Qobj(h)), c_ops=[], sc_ops=[QobjEvo(Qobj(op)) for op in sc], issuper=True, _register_feedback=lambda noise: None)
    t0, dt = (0.125, 0.03125)
    noise = Wiener(t0, dt, np.random.default_rng(42), (1, 2))
    increments = noise.dW(t0, 3)[:, 0, :].copy()
    solver = RouchonSODE(rhs, {'dt': dt})
    solver.set_state(t0, stack_columns(Qobj(rho0).data), noise)
    expected = rho0.copy()
    gram = sum((op.conj().T @ op for op in sc))
    for dw in increments[:steps]:
        dy = dw + dt * np.array([np.trace((op + op.conj().T) @ expected).real for op in sc])
        k = np.eye(2, dtype=complex) + dt * (-1j * h - 0.5 * gram)
        for i, op in enumerate(sc):
            k += dy[i] * op + 0.5 * (dy[i] ** 2 - dt) * (op @ op)
        k += dy[0] * dy[1] * (sc[0] @ sc[1])
        expected = k @ expected @ k.conj().T
        expected /= np.trace(expected)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always', RuntimeWarning)
        time, data, total_dw = solver.integrate(t0 + fraction * dt)
    runtime_warnings = [warning for warning in caught if issubclass(warning.category, RuntimeWarning)]
    assert len(runtime_warnings) == int(skipped)
    if skipped:
        assert 'Step under minimum step' in str(runtime_warnings[0].message)
        assert 'skipped' in str(runtime_warnings[0].message)
    assert time == solver.t == t0 + steps * dt
    assert_allclose(data.to_array()[:, 0], expected.reshape(-1, order='F'), rtol=1e-11, atol=1e-12)
    assert_allclose(total_dw, increments[:steps].sum(axis=0), rtol=1e-13, atol=1e-13)
    assert_allclose(unstack_columns(solver.state).to_array(), expected, rtol=1e-11, atol=1e-12)

@pytest.mark.parametrize('issuper', [False, True])
def test_qsc_noobs_r1_reset_and_failed_requests_preserve_seeded_trajectory_s1_7(issuper):
    h = np.array([[0.28, -0.19 + 0.31j], [-0.19 - 0.31j, -0.17]])
    sc = [np.array([[0.11 + 0.08j, -0.23 + 0.14j], [0.17 - 0.09j, -0.06 + 0.19j]]), np.array([[-0.13 + 0.04j, 0.09 + 0.18j], [-0.21 + 0.07j, 0.16 - 0.12j]])]
    c = np.array([[0.04 + 0.08j, 0.12 - 0.03j], [-0.07 + 0.11j, -0.02 + 0.05j]])
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)])
    rho = np.array([[0.61, 0.14 + 0.22j], [0.14 - 0.22j, 0.39]])
    t0, dt = (0.125, 0.015625)
    feedback_lists = [[], []]
    solvers = []
    for feedback in feedback_lists:
        rhs = SimpleNamespace(H=QobjEvo(Qobj(h)), c_ops=[QobjEvo(Qobj(c))] if issuper else [], sc_ops=[QobjEvo(Qobj(op)) for op in sc], issuper=issuper, _register_feedback=feedback.append)
        solver = RouchonSODE(rhs, {'dt': dt})
        solver.reset()
        assert not solver._is_set
        assert feedback == []
        with pytest.raises(NotImplementedError, match='Changing stochastic integrator options is not supported'):
            solver.reset(hard=True)
        initial = stack_columns(Qobj(rho).data) if issuper else Qobj(psi).data
        solver.set_state(t0, initial, np.random.default_rng(42))
        solver.integrate(t0 + dt)
        solvers.append(solver)
    subject, control = solvers
    snapshot = subject.state.to_array().copy()
    original_noise = subject.wiener
    original_time = subject.t
    for backward_time in (original_time - dt, original_time - dt / 2):
        with pytest.raises(ValueError, match='Stochastic integration need increasing times'):
            subject.integrate(backward_time)
        assert subject.t == original_time
        assert_allclose(subject.state.to_array(), snapshot, rtol=0, atol=0)
        assert subject.wiener is original_noise
    with pytest.raises(NotImplementedError, match='Changing stochastic integrator options is not supported'):
        subject.reset(hard=True)
    assert subject.t == original_time
    assert_allclose(subject.state.to_array(), snapshot, rtol=0, atol=0)
    subject.reset()
    assert subject.t == original_time
    assert subject.wiener is original_noise
    assert feedback_lists[0] == [original_noise, original_noise]
    assert_allclose(subject.state.to_array(), snapshot, rtol=0, atol=0)
    buffer_shape = (2, 2) if issuper else (2, 1)
    assert_allclose(subject._tmp.to_array(), np.zeros(buffer_shape), atol=0)
    assert_allclose(subject._out.to_array(), np.zeros(buffer_shape), atol=0)
    ts, xs, ws = subject.integrate(t0 + 4 * dt)
    tc, xc, wc = control.integrate(t0 + 4 * dt)
    assert ts == tc == t0 + 4 * dt
    assert_allclose(ws, wc, rtol=0, atol=0)
    if issuper:
        actual = xs.to_array().reshape((2, 2), order='F')
        expected = xc.to_array().reshape((2, 2), order='F')
    else:
        actual_ket = xs.to_array()[:, 0]
        expected_ket = xc.to_array()[:, 0]
        actual = np.outer(actual_ket, actual_ket.conj())
        expected = np.outer(expected_ket, expected_ket.conj())
        assert_allclose(np.vdot(actual_ket, actual_ket), 1.0, atol=1e-12)
    assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
    assert_allclose(np.trace(actual), 1.0, atol=1e-12)
    y = np.array([[0, -1j], [1j, 0]])
    assert_allclose(np.trace(y @ actual), np.trace(y @ expected), rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r1_options_are_instance_local_and_method_is_registered_s1_8():
    h = np.array([[0.17, 0.29 + 0.21j], [0.29 - 0.21j, -0.32]])
    s = np.array([[0.12 + 0.09j, -0.24 + 0.07j], [0.18 - 0.13j, -0.05 + 0.16j]])
    rhs = SimpleNamespace(H=QobjEvo(Qobj(h)), c_ops=[], sc_ops=[QobjEvo(Qobj(s))], issuper=False, _register_feedback=lambda noise: None)
    supplied = {'dt': 0.03125, 'tol': 2e-09}
    first = RouchonSODE(rhs, supplied)
    second = RouchonSODE(rhs, {})
    assert StochasticSolver.avail_integrators()['rouchon'] is RouchonSODE
    assert first.options == {'dt': 0.03125, 'tol': 2e-09}
    assert second.options == {'dt': 0.0001, 'tol': 1e-07}
    assert supplied == {'dt': 0.03125, 'tol': 2e-09}
    first.options = {'dt': 0.0078125}
    assert first.options == {'dt': 0.0078125, 'tol': 2e-09}
    assert second.options == {'dt': 0.0001, 'tol': 1e-07}
    assert RouchonSODE.integrator_options == {'dt': 0.0001, 'tol': 1e-07}
    assert supplied == {'dt': 0.03125, 'tol': 2e-09}
    expected_m = -1j * h - 0.5 * s.conj().T @ s
    for solver in (first, second):
        assert_allclose(solver.M(0.237).full(), expected_m, rtol=1e-12, atol=1e-12)
        assert_allclose(solver.cpcds[0](0.237).full(), s + s.conj().T, rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r1_rejects_premade_liouvillian_s1_9():
    h = Qobj(np.array([[0.31, -0.17 + 0.29j], [-0.17 - 0.29j, -0.23]]))
    c = Qobj(np.array([[0.07 + 0.13j, 0.21 - 0.09j], [-0.16 + 0.11j, -0.04 + 0.08j]]))
    feedback = []
    rhs = SimpleNamespace(H=QobjEvo(liouvillian(h, [c])), c_ops=[], sc_ops=[QobjEvo(c)], issuper=True, _register_feedback=feedback.append)
    with pytest.raises(TypeError, match="rouchon stochastic integration method can't use a premade Liouvillian"):
        RouchonSODE(rhs, {'dt': 0.015625})
    assert feedback == []

# === Segment 2 ===
from types import SimpleNamespace
import numpy as np
import pytest
from numpy.testing import assert_allclose
from qutip import Qobj, QobjEvo
from qutip.solver.sode.rouchon import RouchonSODE, StochasticSolver, Wiener, stack_columns, unstack_columns

@pytest.mark.parametrize('storage', ['dense', 'csr', 'dia'])
def test_qsc_noobs_r1_close_time_dependent_operator_products_s2_1(storage):
    h0 = np.array([[0.31, 0.27 - 0.19j], [0.27 + 0.19j, -0.23]])
    h1 = np.array([[-0.11, -0.16 + 0.29j], [-0.16 - 0.29j, 0.17]])
    c_bases = [np.array([[0.12 + 0.23j, -0.31j], [0.41 - 0.17j, -0.09]]), np.array([[-0.18j, 0.29 + 0.13j], [-0.07 + 0.21j, 0.32]])]
    s_bases = [np.array([[0.13 + 0.21j, 0.47 - 0.28j], [-0.19 + 0.31j, -0.09 + 0.16j]]), np.array([[-0.24 + 0.08j, 0.17 + 0.39j], [0.38 + 0.12j, 0.22 - 0.26j]]), np.array([[0.07 - 0.32j, -0.26 + 0.14j], [0.11 + 0.43j, -0.18 + 0.09j]])]
    h_coeff = lambda t: 0.2 + 0.6 * t
    c_coeffs = [lambda t: (0.73 + 0.11 * t) * np.exp(1j * (np.pi / 7 + 0.29 * t)), lambda t: (1.04 - 0.07 * t) * np.exp(-1j * (np.pi / 5 + 0.31 * t))]
    s_coeffs = [lambda t: (0.81 + 0.17 * t) * np.exp(1j * (np.pi / 9 + 0.37 * t)), lambda t: (1.13 - 0.09 * t) * np.exp(-1j * (np.pi / 6 + 0.23 * t)), lambda t: (0.92 + 0.08 * t) * np.exp(1j * (np.pi / 11 - 0.41 * t))]
    rhs = SimpleNamespace(H=QobjEvo([Qobj(h0).to(storage), [Qobj(h1).to(storage), h_coeff]]), c_ops=[QobjEvo([Qobj(a).to(storage), f]) for a, f in zip(c_bases, c_coeffs)], sc_ops=[QobjEvo([Qobj(a).to(storage), f]) for a, f in zip(s_bases, s_coeffs)], issuper=True, _register_feedback=lambda w: None)
    solver = RouchonSODE(rhs, {'dt': 1 / 32})
    assert solver.num_collapses == 3
    assert [len(row) for row in solver.scc] == [1, 2, 3]
    for t in (0.0, 0.125, 0.59375):
        h = h0 + h_coeff(t) * h1
        cs = [f(t) * a for a, f in zip(c_bases, c_coeffs)]
        ss = [f(t) * a for a, f in zip(s_bases, s_coeffs)]
        expected_m = -1j * h - 0.5 * sum((a.conj().T @ a for a in cs + ss), np.zeros_like(h))
        assert_allclose(solver.H(t).full(), h, rtol=1e-12, atol=1e-13)
        assert_allclose(solver.M(t).full(), expected_m, rtol=1e-12, atol=1e-13)
        for i, s in enumerate(ss):
            assert_allclose(solver.cpcds[i](t).full(), s + s.conj().T, rtol=1e-12, atol=1e-13)
            for j in range(i + 1):
                assert_allclose(solver.scc[i][j](t).full(), ss[j] @ s, rtol=1e-12, atol=1e-13)

@pytest.mark.parametrize('storage', ['dense', 'csr'])
@pytest.mark.parametrize('issuper', [False, True])
@pytest.mark.parametrize('num_sc', [0, 1, 3])
def test_qsc_noobs_r1_close_repeated_steps_against_complex_numpy_map_s2_2(storage, issuper, num_sc):
    dt = 1 / 32
    t0 = 0.1875
    h_base = np.array([[0.31, 0.27 - 0.19j], [0.27 + 0.19j, -0.23]])
    s_bases = [np.array([[0.13 + 0.21j, 0.47 - 0.28j], [-0.19 + 0.31j, -0.09 + 0.16j]]), np.array([[-0.24 + 0.08j, 0.17 + 0.39j], [0.38 + 0.12j, 0.22 - 0.26j]]), np.array([[0.07 - 0.32j, -0.26 + 0.14j], [0.11 + 0.43j, -0.18 + 0.09j]])][:num_sc]
    s_coeffs = [lambda t: (0.81 + 0.17 * t) * np.exp(1j * (np.pi / 9 + 0.37 * t)), lambda t: (1.13 - 0.09 * t) * np.exp(-1j * (np.pi / 6 + 0.23 * t)), lambda t: (0.92 + 0.08 * t) * np.exp(1j * (np.pi / 11 - 0.41 * t))][:num_sc]
    c_bases = [np.array([[0.12 + 0.23j, -0.31j], [0.41 - 0.17j, -0.09]]), np.array([[-0.18j, 0.29 + 0.13j], [-0.07 + 0.21j, 0.32]])] if issuper else []
    c_coeffs = [lambda t: (0.73 + 0.11 * t) * np.exp(1j * (np.pi / 7 + 0.29 * t)), lambda t: (1.04 - 0.07 * t) * np.exp(-1j * (np.pi / 5 + 0.31 * t))][:len(c_bases)]
    h_coeff = lambda t: 1 + 0.23 * t
    feedback = []
    rhs = SimpleNamespace(H=QobjEvo([Qobj(h_base).to(storage), h_coeff]), c_ops=[QobjEvo([Qobj(a).to(storage), f]) for a, f in zip(c_bases, c_coeffs)], sc_ops=[QobjEvo([Qobj(a).to(storage), f]) for a, f in zip(s_bases, s_coeffs)], issuper=issuper, _register_feedback=feedback.append)
    solver = RouchonSODE(rhs, {'dt': dt})
    if issuper:
        b = np.array([[0.68 + 0.13j, 0.17 - 0.29j], [-0.22 + 0.31j, 0.57 - 0.08j]])
        expected = b @ b.conj().T
        expected /= np.trace(expected)
        state = Qobj(expected).to('dense').data
        initial = stack_columns(state)
    else:
        expected = np.array([np.sqrt(0.37), np.sqrt(0.63) * np.exp(0.37j * np.pi)])
        state = Qobj(expected[:, None]).to('dense').data
        initial = state
    solver.set_state(t0, initial, np.random.default_rng(42))
    assert len(feedback) == 1
    assert feedback[0] is solver.wiener
    pauli_y = np.array([[0, -1j], [1j, 0]])
    increments = np.array([[0.113, -0.071, 0.157], [-0.089, 0.137, 0.043], [0.067, 0.029, -0.121]])
    for k, dw_full in enumerate(increments):
        t = t0 + k * dt
        dw = dw_full[:num_sc]
        h = h_coeff(t) * h_base
        cs = [f(t) * a for a, f in zip(c_bases, c_coeffs)]
        ss = [f(t) * a for a, f in zip(s_bases, s_coeffs)]
        rho_before = expected if issuper else np.outer(expected, expected.conj())
        dy = np.array([np.trace((s + s.conj().T) @ rho_before).real * dt + noise for s, noise in zip(ss, dw)])
        drift = -1j * h - 0.5 * sum((a.conj().T @ a for a in cs + ss), np.zeros_like(h))
        a_step = np.eye(2, dtype=complex) + dt * drift
        for i, s in enumerate(ss):
            a_step += dy[i] * s + 0.5 * (dy[i] ** 2 - dt) * (s @ s)
            for j in range(i):
                a_step += dy[i] * dy[j] * (ss[j] @ s)
        if issuper:
            expected = a_step @ rho_before @ a_step.conj().T
            expected += dt * sum((c @ rho_before @ c.conj().T for c in cs), np.zeros_like(h))
            expected /= np.trace(expected)
        else:
            expected = a_step @ expected
            expected /= np.linalg.norm(expected)
        result = solver._step(t, state, dt, dw)
        actual = result.to_array()
        if issuper:
            assert_allclose(actual, expected, rtol=2e-12, atol=2e-13)
            assert_allclose(actual, actual.conj().T, rtol=0, atol=2e-13)
            assert_allclose(np.trace(actual), 1, rtol=0, atol=2e-13)
            assert np.linalg.eigvalsh(actual).min() >= -2e-13
            assert_allclose(np.trace(pauli_y @ actual), np.trace(pauli_y @ expected), rtol=2e-12, atol=2e-13)
        else:
            actual = actual.ravel()
            assert_allclose(np.vdot(actual, actual), 1, rtol=0, atol=2e-13)
            assert_allclose(np.outer(actual, actual.conj()), np.outer(expected, expected.conj()), rtol=2e-12, atol=2e-13)
            assert_allclose(np.vdot(actual, pauli_y @ actual), np.vdot(expected, pauli_y @ expected), rtol=2e-12, atol=2e-13)
        state = result.copy()

@pytest.mark.parametrize('issuper', [False, True])
@pytest.mark.parametrize('copy', [False, True])
@pytest.mark.parametrize('requested_steps, expected_steps', [(2.25, 2), (2.5, 2), (2.75, 3)])
def test_qsc_noobs_r1_close_registered_integrator_rounding_and_noise_sum_s2_3(issuper, copy, requested_steps, expected_steps):
    dt = 1 / 32
    t0 = 1 / 8
    h = np.array([[0.29, -0.17 + 0.23j], [-0.17 - 0.23j, -0.11]])
    ss = [np.array([[0.14 + 0.19j, 0.32 - 0.27j], [-0.21 + 0.11j, -0.08 + 0.31j]]), np.array([[-0.12 + 0.09j, 0.18 + 0.37j], [0.26 - 0.16j, 0.23 - 0.13j]])]
    cs = [np.array([[0.11 - 0.17j, 0.29 + 0.13j], [-0.07 + 0.31j, -0.19 + 0.05j]])] if issuper else []
    feedback = []
    rhs = SimpleNamespace(H=QobjEvo(Qobj(h)), c_ops=[QobjEvo(Qobj(c)) for c in cs], sc_ops=[QobjEvo(Qobj(s)) for s in ss], issuper=issuper, _register_feedback=feedback.append)
    integrator_type = StochasticSolver.avail_integrators()['rouchon']
    assert integrator_type is RouchonSODE
    solver = integrator_type(rhs, {'dt': dt})
    if issuper:
        expected = np.array([[0.61, 0.13 - 0.21j], [0.13 + 0.21j, 0.39]])
        initial = stack_columns(Qobj(expected).to('dense').data)
    else:
        expected = np.array([np.sqrt(0.43), np.sqrt(0.57) * np.exp(1j * np.pi / 3.7)])
        initial = Qobj(expected[:, None]).to('dense').data
    reference_wiener = Wiener(t0, dt, np.random.default_rng(42), (1, len(ss)))
    increments = reference_wiener.dW(t0, expected_steps)[:, 0, :].copy()
    generator = Wiener(t0, dt, np.random.default_rng(42), (1, len(ss))) if copy else np.random.default_rng(42)
    solver.set_state(t0, initial, generator)
    assert len(feedback) == 1
    assert feedback[0] is solver.wiener
    if copy:
        assert solver.wiener is generator
    drift = -1j * h - 0.5 * sum((a.conj().T @ a for a in cs + ss))
    for dw in increments:
        rho_before = expected if issuper else np.outer(expected, expected.conj())
        dy = np.array([np.trace((s + s.conj().T) @ rho_before).real * dt + noise for s, noise in zip(ss, dw)])
        a_step = np.eye(2, dtype=complex) + dt * drift
        for i, s in enumerate(ss):
            a_step += dy[i] * s + 0.5 * (dy[i] ** 2 - dt) * (s @ s)
            for j in range(i):
                a_step += dy[i] * dy[j] * (ss[j] @ s)
        if issuper:
            expected = a_step @ rho_before @ a_step.conj().T
            expected += dt * sum((c @ rho_before @ c.conj().T for c in cs))
            expected /= np.trace(expected)
        else:
            expected = a_step @ expected
            expected /= np.linalg.norm(expected)
    actual_t, actual_data, actual_noise = solver.integrate(t0 + requested_steps * dt, copy=copy)
    assert actual_t == t0 + expected_steps * dt
    assert solver.t == actual_t
    assert_allclose(actual_noise, increments.sum(axis=0), rtol=1e-14, atol=1e-15)
    if copy:
        assert actual_data is not solver.state
    else:
        assert actual_data is solver.state
    pauli_y = np.array([[0, -1j], [1j, 0]])
    if issuper:
        actual = unstack_columns(actual_data).to_array()
        assert_allclose(actual, expected, rtol=2e-12, atol=2e-13)
        assert_allclose(np.trace(actual), 1, rtol=0, atol=2e-13)
        assert_allclose(actual, actual.conj().T, rtol=0, atol=2e-13)
        assert np.linalg.eigvalsh(actual).min() >= -2e-13
    else:
        actual = actual_data.to_array().ravel()
        assert_allclose(np.outer(actual, actual.conj()), np.outer(expected, expected.conj()), rtol=2e-12, atol=2e-13)
        assert_allclose(np.vdot(actual, actual), 1, rtol=0, atol=2e-13)
        assert_allclose(np.vdot(actual, pauli_y @ actual), np.vdot(expected, pauli_y @ expected), rtol=2e-12, atol=2e-13)

def test_qsc_noobs_r1_close_reset_and_skipped_steps_preserve_wiener_path_s2_4():
    dt = 1 / 32
    t0 = 1 / 8
    h = np.array([[0.19, 0.23 - 0.17j], [0.23 + 0.17j, -0.31]])
    s = np.exp(1j * np.pi / 7) * np.array([[0.17 + 0.09j, 0.37 - 0.21j], [-0.13 + 0.29j, -0.11 + 0.08j]])
    c = np.array([[0.07 - 0.19j, 0.31 + 0.12j], [-0.22 + 0.17j, 0.09 + 0.23j]])
    rho = np.array([[0.61, 0.13 - 0.21j], [0.13 + 0.21j, 0.39]])
    feedback = []
    rhs = SimpleNamespace(H=QobjEvo(Qobj(h)), c_ops=[QobjEvo(Qobj(c))], sc_ops=[QobjEvo(Qobj(s))], issuper=True, _register_feedback=feedback.append)
    solver = RouchonSODE(rhs, {'dt': dt})
    solver.set_state(t0, stack_columns(Qobj(rho).to('dense').data), np.random.default_rng(42))
    original_wiener = solver.wiener
    reference_wiener = Wiener(t0, dt, np.random.default_rng(42), (1, 1))
    increments = reference_wiener.dW(t0, 3)[:, 0, :].copy()
    drift = -1j * h - 0.5 * (s.conj().T @ s + c.conj().T @ c)
    expected_states = []
    for dw in increments[:, 0]:
        dy = np.trace((s + s.conj().T) @ rho).real * dt + dw
        a_step = np.eye(2) + dt * drift + dy * s + 0.5 * (dy ** 2 - dt) * (s @ s)
        rho = a_step @ rho @ a_step.conj().T + dt * c @ rho @ c.conj().T
        rho /= np.trace(rho)
        expected_states.append(rho.copy())
    first_t, first_state, first_noise = solver.integrate(t0 + dt)
    assert first_t == t0 + dt
    assert_allclose(unstack_columns(first_state).to_array(), expected_states[0], rtol=2e-12, atol=2e-13)
    assert_allclose(first_noise, increments[0], rtol=1e-14, atol=1e-15)
    solver.reset()
    assert solver.t == first_t
    assert solver.wiener is original_wiener
    assert len(feedback) == 2
    assert all((w is original_wiener for w in feedback))
    assert_allclose(unstack_columns(solver.state).to_array(), expected_states[0], rtol=2e-12, atol=2e-13)
    with pytest.warns(RuntimeWarning, match='Step under minimum step'):
        skipped_t, skipped_state, skipped_noise = solver.integrate(first_t + dt / 4, copy=False)
    assert skipped_t == first_t
    assert skipped_state is solver.state
    assert_allclose(skipped_noise, np.zeros(1), rtol=0, atol=0)
    assert_allclose(unstack_columns(skipped_state).to_array(), expected_states[0], rtol=2e-12, atol=2e-13)
    with pytest.raises(ValueError, match='increasing times'):
        solver.integrate(first_t - dt)
    with pytest.raises(NotImplementedError, match='Changing stochastic'):
        solver.reset(hard=True)
    final_t, final_state, final_noise = solver.integrate(t0 + 3 * dt)
    assert final_t == t0 + 3 * dt
    assert solver.wiener is original_wiener
    assert_allclose(unstack_columns(final_state).to_array(), expected_states[2], rtol=2e-12, atol=2e-13)
    assert_allclose(final_noise, increments[1:].sum(axis=0), rtol=1e-14, atol=1e-15)
    assert_allclose(unstack_columns(first_state).to_array(), expected_states[0], rtol=2e-12, atol=2e-13)

def test_qsc_noobs_r1_close_set_state_rebuilds_feedback_dependent_operators_s2_5():
    dt = 1 / 64
    t0 = 0.21875
    old_h = np.array([[0.11, 0.07 - 0.13j], [0.07 + 0.13j, -0.19]])
    old_s = np.array([[0.09j, 0.21 - 0.17j], [0.13 + 0.08j, -0.12]])
    old_c = np.array([[0.04, -0.11j], [0.17 + 0.09j, 0.06]])
    new_h = np.array([[0.37, -0.23 + 0.31j], [-0.23 - 0.31j, -0.16]])
    new_s = np.exp(1j * np.pi / 5.3) * np.array([[0.19 - 0.11j, 0.43 + 0.17j], [-0.29 + 0.23j, -0.07 + 0.31j]])
    new_c = np.exp(-1j * np.pi / 4.7) * np.array([[-0.13 + 0.21j, 0.27 - 0.19j], [0.11 + 0.37j, 0.08 - 0.17j]])
    feedback = []
    rhs = SimpleNamespace(H=QobjEvo(Qobj(old_h)), c_ops=[QobjEvo(Qobj(old_c))], sc_ops=[QobjEvo(Qobj(old_s))], issuper=True)

    def register_feedback(wiener):
        feedback.append(wiener)
        rhs.H = QobjEvo(Qobj(new_h))
        rhs.c_ops = [QobjEvo(Qobj(new_c))]
        rhs.sc_ops = [QobjEvo(Qobj(new_s))]
    rhs._register_feedback = register_feedback
    solver = RouchonSODE(rhs, {'dt': dt})
    old_drift = -1j * old_h - 0.5 * (old_s.conj().T @ old_s + old_c.conj().T @ old_c)
    assert_allclose(solver.M(t0).full(), old_drift, rtol=1e-12, atol=1e-13)
    rho = np.array([[0.57, -0.14 + 0.19j], [-0.14 - 0.19j, 0.43]])
    state = Qobj(rho).to('dense').data
    supplied_wiener = Wiener(t0, dt, np.random.default_rng(42), (1, 1))
    solver.set_state(t0, stack_columns(state), supplied_wiener)
    assert len(feedback) == 1
    assert feedback[0] is supplied_wiener
    assert solver.wiener is supplied_wiener
    new_drift = -1j * new_h - 0.5 * (new_s.conj().T @ new_s + new_c.conj().T @ new_c)
    assert_allclose(solver.H(t0).full(), new_h, rtol=1e-12, atol=1e-13)
    assert_allclose(solver.M(t0).full(), new_drift, rtol=1e-12, atol=1e-13)
    assert_allclose(solver.cpcds[0](t0).full(), new_s + new_s.conj().T, rtol=1e-12, atol=1e-13)
    assert_allclose(solver.scc[0][0](t0).full(), new_s @ new_s, rtol=1e-12, atol=1e-13)
    dw = 0.073
    dy = np.trace((new_s + new_s.conj().T) @ rho).real * dt + dw
    a_step = np.eye(2) + dt * new_drift + dy * new_s + 0.5 * (dy ** 2 - dt) * (new_s @ new_s)
    expected = a_step @ rho @ a_step.conj().T + dt * new_c @ rho @ new_c.conj().T
    expected /= np.trace(expected)
    actual = solver._step(t0, state, dt, np.array([dw])).to_array()
    assert_allclose(actual, expected, rtol=2e-12, atol=2e-13)
    assert_allclose(actual, actual.conj().T, rtol=0, atol=2e-13)
    assert_allclose(np.trace(actual), 1, rtol=0, atol=2e-13)
    assert np.linalg.eigvalsh(actual).min() >= -2e-13

# === Segment 3 ===
import warnings
from types import SimpleNamespace
import numpy as np
import pytest
from numpy.testing import assert_allclose
from qutip import Qobj, QobjEvo, liouvillian
from qutip.solver.sode.rouchon import RouchonSODE, Wiener, stack_columns, unstack_columns

def _qsc_matrices(d, seed=42):
    rng = np.random.default_rng(seed)

    def complex_matrix():
        return rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    raw = complex_matrix()
    h = 0.17 * (raw + raw.conj().T)
    c_ops = [0.12 * complex_matrix() for _ in range(2)]
    sc_ops = [0.19 * complex_matrix() for _ in range(3)]
    return (h, c_ops, sc_ops)

def _qsc_initial_state(d, issuper, seed=193):
    if issuper:
        rng = np.random.default_rng(seed)
        a = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
        rho = a @ a.conj().T
        return rho / np.trace(rho)
    j = np.arange(d, dtype=float)
    psi = (j + 1) * np.exp(1j * (0.23 * j + 0.17 * j ** 2))
    return (psi / np.linalg.norm(psi)).reshape(d, 1)

def _qsc_as_evo(operator, storage):
    if isinstance(operator, QobjEvo):
        return operator
    return QobjEvo(Qobj(operator).to(storage))

def _qsc_rhs(h, c_ops, sc_ops, issuper, storage='dense'):
    feedback = []
    return SimpleNamespace(H=_qsc_as_evo(h, storage), c_ops=[_qsc_as_evo(c, storage) for c in c_ops], sc_ops=[_qsc_as_evo(s, storage) for s in sc_ops], issuper=issuper, feedback=feedback, _register_feedback=feedback.append)

def _qsc_state_data(state, issuper):
    data = Qobj(state).to('dense').data
    return stack_columns(data) if issuper else data

def _qsc_read_state(data, issuper):
    return (unstack_columns(data) if issuper else data).to_array()

def _qsc_reference_step(state, h, c_ops, sc_ops, dt, dw, issuper):
    rho = state if issuper else state @ state.conj().T
    drift = -1j * h.copy()
    for operator in [*c_ops, *sc_ops]:
        drift -= 0.5 * operator.conj().T @ operator
    dy = np.array([np.trace((s + s.conj().T) @ rho).real * dt + increment for s, increment in zip(sc_ops, dw)])
    kraus = np.eye(h.shape[0], dtype=complex) + dt * drift
    for i, s in enumerate(sc_ops):
        kraus += dy[i] * s
        kraus += 0.5 * (dy[i] ** 2 - dt) * (s @ s)
        for j in range(i):
            kraus += dy[i] * dy[j] * (sc_ops[j] @ s)
    if issuper:
        result = kraus @ state @ kraus.conj().T
        for c in c_ops:
            result += dt * (c @ state @ c.conj().T)
        return result / np.trace(result)
    result = kraus @ state
    return result / np.linalg.norm(result)

def _qsc_assert_state(actual, expected, issuper):
    if issuper:
        assert_allclose(actual, expected, rtol=2e-11, atol=2e-12)
        assert_allclose(actual, actual.conj().T, rtol=0, atol=2e-12)
        assert_allclose(np.trace(actual), 1, rtol=0, atol=2e-12)
        assert np.linalg.eigvalsh(actual).min() >= -2e-12
        actual_rho, expected_rho = (actual, expected)
    else:
        assert_allclose(np.vdot(actual, actual), 1, rtol=0, atol=2e-12)
        actual_rho = actual @ actual.conj().T
        expected_rho = expected @ expected.conj().T
        assert_allclose(actual_rho, expected_rho, rtol=2e-11, atol=2e-12)
    y = np.zeros_like(actual_rho)
    y[0, 1], y[1, 0] = (-1j, 1j)
    assert_allclose(np.trace(y @ actual_rho), np.trace(y @ expected_rho), rtol=2e-11, atol=2e-12)

def _qsc_time_coefficient(t, args):
    return t

def _qsc_time_model(issuper, storage='dense'):
    h0, c0, s0 = _qsc_matrices(3, 42)
    h1, c1, s1 = _qsc_matrices(3, 128)
    c1 = [(0.4 + 0.2j) * c for c in c1]
    s1 = [(0.6 - 0.3j) * s for s in s1]
    if not issuper:
        c0, c1 = ([], [])

    def linear_evo(a, b):
        return QobjEvo([Qobj(a).to(storage), [Qobj(b).to(storage), _qsc_time_coefficient]])
    rhs = _qsc_rhs(linear_evo(h0, h1), [linear_evo(a, b) for a, b in zip(c0, c1)], [linear_evo(a, b) for a, b in zip(s0, s1)], issuper, storage)

    def evaluate(t):
        return (h0 + t * h1, [a + t * b for a, b in zip(c0, c1)], [a + t * b for a, b in zip(s0, s1)])
    return (rhs, evaluate)

@pytest.mark.parametrize('storage', ['dense', 'csr'])
def test_qsc_noobs_r2_operator_tables_match_time_dependent_algebra_s3_1(storage):
    rhs, evaluate = _qsc_time_model(True, storage)
    solver = RouchonSODE(rhs, {'dt': 1 / 64})
    assert solver.num_collapses == 3
    assert [len(row) for row in solver.scc] == [1, 2, 3]
    assert len(solver.cpcds) == 3
    assert len(solver.c_ops) == 2
    assert solver._issuper is True
    for t in (0.0, 0.1875, 0.6875):
        h, c_ops, sc_ops = evaluate(t)
        assert np.linalg.norm(sc_ops[0] @ sc_ops[1] - sc_ops[1] @ sc_ops[0]) > 0.01
        expected_m = -1j * h.copy()
        for c in [*c_ops, *sc_ops]:
            expected_m -= 0.5 * c.conj().T @ c
        assert_allclose(solver.H(t).full(), h, rtol=2e-12, atol=2e-13)
        assert_allclose(solver.M(t).full(), expected_m, rtol=2e-12, atol=2e-13)
        for i, s in enumerate(sc_ops):
            assert_allclose(solver.cpcds[i](t).full(), s + s.conj().T, rtol=2e-12, atol=2e-13)
        for j in range(3):
            for i in range(j + 1):
                assert_allclose(solver.scc[j][i](t).full(), sc_ops[i] @ sc_ops[j], rtol=2e-12, atol=2e-13)

@pytest.mark.parametrize('d,issuper,storage', [(2, False, 'dense'), (3, False, 'csr'), (3, True, 'dense'), (4, True, 'csr')])
def test_qsc_noobs_r2_step_matches_full_numpy_instrument_s3_2(d, issuper, storage):
    h, c_ops, sc_ops = _qsc_matrices(d)
    if not issuper:
        c_ops = []
    initial = _qsc_initial_state(d, issuper)
    dt, t0 = (1 / 32, 0.25)
    rhs = _qsc_rhs(h, c_ops, sc_ops, issuper, storage)
    solver = RouchonSODE(rhs, {'dt': dt})
    solver.set_state(t0, _qsc_state_data(initial, issuper), np.random.default_rng(42))
    step_input = unstack_columns(solver.state) if issuper else solver.state
    saved_input = step_input.to_array().copy()
    for dw in (np.array([0.11, -0.07, 0.05]), np.zeros(3), np.array([-0.08, 0.06, -0.12])):
        expected = _qsc_reference_step(initial, h, c_ops, sc_ops, dt, dw, issuper)
        actual = solver._step(t0, step_input, dt, dw).to_array()
        _qsc_assert_state(actual, expected, issuper)
        assert_allclose(step_input.to_array(), saved_input, rtol=0, atol=0)
        assert solver.t == t0

@pytest.mark.parametrize('issuper', [False, True])
def test_qsc_noobs_r2_time_dependent_batch_split_and_noise_sum_s3_3(issuper):
    dt, t0 = (1 / 64, 3 / 16)
    rhs, evaluate = _qsc_time_model(issuper)
    split_rhs, _ = _qsc_time_model(issuper, 'csr')
    initial = _qsc_initial_state(3, issuper)
    batch = RouchonSODE(rhs, {'dt': dt})
    split = RouchonSODE(split_rhs, {'dt': dt})
    batch.set_state(t0, _qsc_state_data(initial, issuper), np.random.default_rng(147))
    supplied_wiener = Wiener(t0, dt, np.random.default_rng(147), (1, 3))
    split.set_state(t0, _qsc_state_data(initial, issuper), supplied_wiener)
    assert split.wiener is supplied_wiener
    assert rhs.feedback[-1] is batch.wiener
    assert split_rhs.feedback[-1] is supplied_wiener
    noise = batch.wiener.dW(t0, 5)[:, 0, :].copy()
    history = [initial]
    for k in range(5):
        h, c_ops, sc_ops = evaluate(t0 + k * dt)
        history.append(_qsc_reference_step(history[-1], h, c_ops, sc_ops, dt, noise[k], issuper))
    end, batch_state, total_dw = batch.integrate(t0 + 4 * dt, copy=True)
    assert end == t0 + 4 * dt
    assert batch_state is not batch.state
    batch_snapshot = batch_state.to_array().copy()
    _qsc_assert_state(_qsc_read_state(batch_state, issuper), history[4], issuper)
    assert_allclose(total_dw, noise[:4].sum(axis=0), rtol=0, atol=2e-15)
    increments = []
    saved_copy = None
    saved_values = None
    for k in range(4):
        copy = k % 2 == 0
        end, state, dw = split.integrate(t0 + (k + 1) * dt, copy=copy)
        assert end == t0 + (k + 1) * dt
        if copy:
            assert state is not split.state
        else:
            assert state is split.state
        if k == 0:
            saved_copy = state
            saved_values = state.to_array().copy()
        _qsc_assert_state(_qsc_read_state(state, issuper), history[k + 1], issuper)
        assert_allclose(dw, noise[k], rtol=0, atol=2e-15)
        increments.append(dw)
    assert_allclose(np.sum(increments, axis=0), total_dw, rtol=0, atol=2e-15)
    assert_allclose(saved_copy.to_array(), saved_values, rtol=0, atol=0)
    _qsc_assert_state(_qsc_read_state(split.state, issuper), _qsc_read_state(batch_state, issuper), issuper)
    end, next_state, next_dw = batch.integrate(t0 + 5 * dt, copy=False)
    assert end == t0 + 5 * dt
    assert next_state is batch.state
    _qsc_assert_state(_qsc_read_state(next_state, issuper), history[5], issuper)
    assert_allclose(next_dw, noise[4], rtol=0, atol=2e-15)
    assert_allclose(batch_state.to_array(), batch_snapshot, rtol=0, atol=0)

def test_qsc_noobs_r2_pure_and_density_unravellings_agree_pathwise_s3_4():
    dt, t0 = (1 / 64, 0.125)
    ket_rhs, evaluate = _qsc_time_model(False)
    density_rhs = _qsc_rhs(ket_rhs.H, [], ket_rhs.sc_ops, True)
    ket_solver = RouchonSODE(ket_rhs, {'dt': dt})
    density_solver = RouchonSODE(density_rhs, {'dt': dt})
    psi = _qsc_initial_state(3, False)
    rho = psi @ psi.conj().T
    wiener = Wiener(t0, dt, np.random.default_rng(681), (1, 3))
    ket_solver.set_state(t0, _qsc_state_data(psi, False), wiener)
    density_solver.set_state(t0, _qsc_state_data(rho, True), wiener)
    noise = wiener.dW(t0, 4)[:, 0, :].copy()
    expected = psi.copy()
    for k in range(4):
        h, c_ops, sc_ops = evaluate(t0 + k * dt)
        expected = _qsc_reference_step(expected, h, c_ops, sc_ops, dt, noise[k], False)
        t_psi, psi_data, dw_psi = ket_solver.integrate(t0 + (k + 1) * dt)
        t_rho, rho_data, dw_rho = density_solver.integrate(t0 + (k + 1) * dt)
        actual_psi = psi_data.to_array()
        actual_rho = unstack_columns(rho_data).to_array()
        assert t_psi == t_rho == t0 + (k + 1) * dt
        _qsc_assert_state(actual_psi, expected, False)
        _qsc_assert_state(actual_rho, expected @ expected.conj().T, True)
        assert_allclose(actual_rho, actual_psi @ actual_psi.conj().T, rtol=2e-11, atol=2e-12)
        assert_allclose(np.trace(actual_rho @ actual_rho), 1, rtol=0, atol=2e-12)
        assert_allclose(dw_psi, noise[k], rtol=0, atol=2e-15)
        assert_allclose(dw_rho, dw_psi, rtol=0, atol=0)

def test_qsc_noobs_r2_complex_basis_covariance_with_unmonitored_channels_s3_5():
    d, dt, t0 = (3, 1 / 32, 0.125)
    h, c_ops, sc_ops = _qsc_matrices(d, 57)
    rho = _qsc_initial_state(d, True, 683)
    rng = np.random.default_rng(891)
    z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    q, r = np.linalg.qr(z)
    diagonal = np.diag(r)
    u = q * (diagonal / np.abs(diagonal))
    assert_allclose(u.conj().T @ u, np.eye(d), rtol=0, atol=2e-15)

    def rotate(a):
        return u @ a @ u.conj().T
    original = RouchonSODE(_qsc_rhs(h, c_ops, sc_ops, True), {'dt': dt})
    rotated = RouchonSODE(_qsc_rhs(rotate(h), [rotate(c) for c in c_ops], [rotate(s) for s in sc_ops], True, 'csr'), {'dt': dt})
    wiener = Wiener(t0, dt, np.random.default_rng(53), (1, 3))
    original.set_state(t0, _qsc_state_data(rho, True), wiener)
    rotated.set_state(t0, _qsc_state_data(rotate(rho), True), wiener)
    noise = wiener.dW(t0, 3)[:, 0, :].copy()
    expected = rho.copy()
    for k in range(3):
        expected = _qsc_reference_step(expected, h, c_ops, sc_ops, dt, noise[k], True)
        t_a, a, dw_a = original.integrate(t0 + (k + 1) * dt)
        t_b, b, dw_b = rotated.integrate(t0 + (k + 1) * dt)
        a, b = (unstack_columns(a).to_array(), unstack_columns(b).to_array())
        assert t_a == t_b == t0 + (k + 1) * dt
        _qsc_assert_state(a, expected, True)
        _qsc_assert_state(b, rotate(expected), True)
        assert_allclose(b, rotate(a), rtol=2e-11, atol=2e-12)
        assert_allclose(dw_a, noise[k], rtol=0, atol=2e-15)
        assert_allclose(dw_b, dw_a, rtol=0, atol=0)

@pytest.mark.parametrize('issuper', [False, True])
@pytest.mark.parametrize('factor,steps,skipped', [(0.0, 0, True), (0.25, 0, True), (0.5, 0, False), (0.75, 1, False), (1.0, 1, False), (1.5, 1, False), (1.75, 2, False), (2.5, 2, False), (2.75, 3, False)])
def test_qsc_noobs_r2_step_rounding_boundaries_s3_6(issuper, factor, steps, skipped):
    dt, t0 = (1 / 32, 0.125)
    h, c_ops, sc_ops = _qsc_matrices(2, 73)
    if not issuper:
        c_ops = []
    initial = _qsc_initial_state(2, issuper)
    solver = RouchonSODE(_qsc_rhs(h, c_ops, sc_ops, issuper), {'dt': dt})
    solver.set_state(t0, _qsc_state_data(initial, issuper), np.random.default_rng(103))
    initial_data = solver.state
    noise = solver.wiener.dW(t0, 4)[:, 0, :].copy()
    expected = initial.copy()
    for k in range(steps):
        expected = _qsc_reference_step(expected, h, c_ops, sc_ops, dt, noise[k], issuper)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        end, state, dw = solver.integrate(t0 + factor * dt)
    runtime_warnings = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert len(runtime_warnings) == int(skipped)
    if skipped:
        assert str(runtime_warnings[0].message) == f'Step under minimum step ({dt}), skipped.'
        assert state is initial_data
    assert end == solver.t == t0 + steps * dt
    _qsc_assert_state(_qsc_read_state(state, issuper), expected, issuper)
    assert_allclose(dw, noise[:steps].sum(axis=0), rtol=0, atol=2e-15)
    assert_allclose(solver.wiener.dW(t0, 4)[:, 0, :], noise, rtol=0, atol=0)

@pytest.mark.parametrize('issuper,with_collapse', [(False, False), (True, False), (True, True)])
def test_qsc_noobs_r2_zero_monitored_channels_have_exact_discrete_evolution_s3_7(issuper, with_collapse):
    dt, t0, count = (1 / 32, 0.125, 3)
    h, c_ops, _ = _qsc_matrices(3, 112)
    c_ops = c_ops if with_collapse else []
    initial = _qsc_initial_state(3, issuper)
    solver = RouchonSODE(_qsc_rhs(h, c_ops, [], issuper), {'dt': dt})
    solver.set_state(t0, _qsc_state_data(initial, issuper), np.random.default_rng(42))
    end, data, dw = solver.integrate(t0 + count * dt)
    assert end == t0 + count * dt
    assert_allclose(dw, np.zeros(0), rtol=0, atol=0)
    if not with_collapse:
        propagator = np.linalg.matrix_power(np.eye(3) - 1j * dt * h, count)
        if issuper:
            expected = propagator @ initial @ propagator.conj().T
            expected /= np.trace(expected)
        else:
            expected = propagator @ initial
            expected /= np.linalg.norm(expected)
    else:
        drift = -1j * h.copy()
        for c in c_ops:
            drift -= 0.5 * c.conj().T @ c
        propagator = np.eye(3) + dt * drift
        expected = initial.copy()
        for _ in range(count):
            next_state = propagator @ expected @ propagator.conj().T
            for c in c_ops:
                next_state += dt * c @ expected @ c.conj().T
            expected = next_state / np.trace(next_state)
    _qsc_assert_state(_qsc_read_state(data, issuper), expected, issuper)

def test_qsc_noobs_r2_soft_reset_preserves_cached_noise_and_continuation_s3_8():
    dt, t0 = (1 / 64, 0.125)
    rhs, evaluate = _qsc_time_model(True)
    initial = _qsc_initial_state(3, True)
    solver = RouchonSODE(rhs, {'dt': dt})
    solver.reset()
    assert rhs.feedback == []
    solver.set_state(t0, _qsc_state_data(initial, True), np.random.default_rng(213))
    wiener = solver.wiener
    noise = wiener.dW(t0, 4)[:, 0, :].copy()
    expected = initial.copy()
    for k in range(2):
        h, c_ops, sc_ops = evaluate(t0 + k * dt)
        expected = _qsc_reference_step(expected, h, c_ops, sc_ops, dt, noise[k], True)
    end, before, dw = solver.integrate(t0 + 2 * dt)
    assert end == t0 + 2 * dt
    _qsc_assert_state(unstack_columns(before).to_array(), expected, True)
    assert_allclose(dw, noise[:2].sum(axis=0), rtol=0, atol=2e-15)
    saved = solver.state.to_array().copy()
    solver.reset()
    assert solver.t == t0 + 2 * dt
    assert solver.wiener is wiener
    assert len(rhs.feedback) == 2
    assert all((item is wiener for item in rhs.feedback))
    assert_allclose(solver.state.to_array(), saved, rtol=0, atol=0)
    assert_allclose(solver._tmp.to_array(), np.zeros((3, 3)), rtol=0, atol=0)
    assert_allclose(solver._out.to_array(), np.zeros((3, 3)), rtol=0, atol=0)
    for k in range(2, 4):
        h, c_ops, sc_ops = evaluate(t0 + k * dt)
        expected = _qsc_reference_step(expected, h, c_ops, sc_ops, dt, noise[k], True)
    end, after, dw = solver.integrate(t0 + 4 * dt)
    assert end == t0 + 4 * dt
    _qsc_assert_state(unstack_columns(after).to_array(), expected, True)
    assert_allclose(dw, noise[2:4].sum(axis=0), rtol=0, atol=2e-15)
    assert_allclose(unstack_columns(before).to_array(), unstack_columns(Qobj(saved).data).to_array(), rtol=0, atol=0)

@pytest.mark.parametrize('issuper', [False, True])
def test_qsc_noobs_r2_rejected_operations_preserve_state_and_noise_s3_9(issuper):
    dt, t0 = (1 / 32, 0.25)
    h, c_ops, sc_ops = _qsc_matrices(2, 93)
    if not issuper:
        c_ops = []
    initial = _qsc_initial_state(2, issuper)
    rhs = _qsc_rhs(h, c_ops, sc_ops, issuper)
    solver = RouchonSODE(rhs, {'dt': dt})
    with pytest.raises(NotImplementedError, match='Changing stochastic integrator options is not supported'):
        solver.reset(hard=True)
    solver.set_state(t0, _qsc_state_data(initial, issuper), np.random.default_rng(42))
    original_wiener = solver.wiener
    first_dw = original_wiener.dW(t0, 1)[0, 0, :].copy()
    saved = solver.state.to_array().copy()
    with pytest.raises(ValueError, match='Stochastic integration need increasing times'):
        solver.integrate(t0 - dt)
    assert solver.t == t0
    assert_allclose(solver.state.to_array(), saved, rtol=0, atol=0)
    with pytest.raises(NotImplementedError, match='Changing stochastic integrator options is not supported'):
        solver.reset(hard=True)
    assert solver.t == t0
    assert solver.wiener is original_wiener
    assert len(rhs.feedback) == 1
    assert_allclose(solver.state.to_array(), saved, rtol=0, atol=0)
    expected = _qsc_reference_step(initial, h, c_ops, sc_ops, dt, first_dw, issuper)
    end, state, dw = solver.integrate(t0 + dt)
    assert end == t0 + dt
    _qsc_assert_state(_qsc_read_state(state, issuper), expected, issuper)
    assert_allclose(dw, first_dw, rtol=0, atol=0)

def test_qsc_noobs_r2_premade_liouvillian_is_rejected_s3_10():
    h, c_ops, sc_ops = _qsc_matrices(3, 42)
    rhs = _qsc_rhs(h, c_ops, sc_ops, True)
    rhs.H = QobjEvo(liouvillian(Qobj(h), [Qobj(c) for c in c_ops]))
    with pytest.raises(TypeError, match='The rouchon stochastic integration method can.t use a premade Liouvillian'):
        RouchonSODE(rhs, {'dt': 1 / 64})
    assert rhs.feedback == []

def test_qsc_noobs_r2_instance_options_do_not_modify_defaults_or_other_instances_s3_11():
    h, _, _ = _qsc_matrices(2)
    defaults = RouchonSODE.integrator_options.copy()
    supplied = {'dt': 1 / 64, 'tol': 3e-09}
    first = RouchonSODE(_qsc_rhs(h, [], [], False), supplied)
    second = RouchonSODE(_qsc_rhs(h, [], [], False), {})
    assert first.options['dt'] == 1 / 64
    assert first.options['tol'] == 3e-09
    assert second.options == defaults
    assert RouchonSODE.integrator_options == defaults
    first.options['dt'] = 1 / 32
    assert supplied == {'dt': 1 / 64, 'tol': 3e-09}
    assert second.options == defaults
    assert RouchonSODE.integrator_options == defaults
    psi = _qsc_initial_state(2, False)
    first.set_state(0.0, _qsc_state_data(psi, False), np.random.default_rng(42))
    end, state, dw = first.integrate(1 / 32)
    expected = (np.eye(2) - 1j * h / 32) @ psi
    expected /= np.linalg.norm(expected)
    assert end == 1 / 32
    _qsc_assert_state(state.to_array(), expected, False)
    assert_allclose(dw, np.zeros(0), rtol=0, atol=0)

# === Segment 4 ===
import warnings
from types import SimpleNamespace
import numpy as np
import pytest
from numpy.testing import assert_allclose
from qutip import Qobj, QobjEvo
from qutip.solver.sode.rouchon import RouchonSODE, StochasticSolver, Wiener, stack_columns

@pytest.mark.parametrize('storage', ['Dense', 'CSR', 'Dia'])
def test_qsc_noobs_r2_close_time_dependent_operator_algebra_s4_1(storage):
    h0 = np.array([[0.31, 0.17 + 0.29j], [0.17 - 0.29j, -0.23]], dtype=complex)
    h1 = np.array([[-0.12, 0.08 - 0.19j], [0.08 + 0.19j, 0.27]], dtype=complex)
    sc_bases = [np.array([[0.13 + 0.06j, 0.32 - 0.21j], [-0.11 + 0.27j, -0.08 + 0.14j]]), np.array([[0.07 - 0.18j, -0.24 + 0.13j], [0.19 + 0.09j, 0.12 + 0.04j]]), np.array([[-0.09 + 0.11j, 0.16 + 0.23j], [-0.07 - 0.12j, 0.21 - 0.05j]])]
    c_bases = [np.array([[0.12 + 0.03j, -0.17 + 0.09j], [0.06 - 0.14j, 0.2 + 0.08j]]), np.array([[-0.04 + 0.16j, 0.09 + 0.12j], [-0.15 + 0.07j, 0.11 - 0.06j]])]
    sc_coefficients = [lambda t: (0.6 + 0.2 * t) * np.exp(1j * (np.pi / 7 + 0.3 * t)), lambda t: (0.8 - 0.1 * t) * np.exp(-1j * (np.pi / 5 + 0.2 * t)), lambda t: 0.4 + 0.3 * t + 1j * (0.25 - 0.4 * t)]
    c_coefficients = [lambda t: (0.7 + 0.15 * t) * np.exp(1j * (0.41 + 0.2 * t)), lambda t: (0.5 - 0.1 * t) * np.exp(-0.37j) * (1 + 0.2j * t)]
    h_coefficient = lambda t: 0.2 + 0.4 * t
    rhs = SimpleNamespace(H=QobjEvo([Qobj(h0).to(storage), [Qobj(h1).to(storage), h_coefficient]]), c_ops=[QobjEvo([[Qobj(base).to(storage), coefficient]]) for base, coefficient in zip(c_bases, c_coefficients)], sc_ops=[QobjEvo([[Qobj(base).to(storage), coefficient]]) for base, coefficient in zip(sc_bases, sc_coefficients)], issuper=True, _register_feedback=lambda noise: None)
    integrator = RouchonSODE(rhs, {'dt': 0.03125})
    assert integrator.num_collapses == 3
    assert len(integrator.cpcds) == 3
    assert [len(row) for row in integrator.scc] == [1, 2, 3]
    for t in (0.0, 0.1375, 0.425):
        h = h0 + h_coefficient(t) * h1
        sc = [coefficient(t) * base for base, coefficient in zip(sc_bases, sc_coefficients)]
        cs = [coefficient(t) * base for base, coefficient in zip(c_bases, c_coefficients)]
        expected_m = -1j * h - 0.5 * sum((op.conj().T @ op for op in cs + sc), np.zeros_like(h))
        assert_allclose(integrator.H(t).full(), h, rtol=1e-12, atol=1e-13)
        assert_allclose(integrator.M(t).full(), expected_m, rtol=1e-12, atol=1e-13)
        for i, op in enumerate(sc):
            actual = integrator.cpcds[i](t).full()
            assert_allclose(actual, op + op.conj().T, rtol=1e-12, atol=1e-13)
            assert_allclose(actual, actual.conj().T, rtol=1e-12, atol=1e-13)
        for j in range(3):
            for i in range(j + 1):
                assert_allclose(integrator.scc[j][i](t).full(), sc[i] @ sc[j], rtol=1e-12, atol=1e-13)

@pytest.mark.parametrize('storage', ['Dense', 'CSR', 'Dia'])
@pytest.mark.parametrize('issuper', [False, True], ids=['ket', 'density'])
def test_qsc_noobs_r2_close_multichannel_step_against_dense_oracle_s4_2(storage, issuper):
    h = np.array([[0.32, 0.17 + 0.29j], [0.17 - 0.29j, -0.23]], dtype=complex)
    sc = [np.exp(1j * np.pi / 7) * np.array([[0.13 + 0.06j, 0.32 - 0.21j], [-0.11 + 0.27j, -0.08 + 0.14j]]), np.exp(-1j * np.pi / 5) * np.array([[0.07 - 0.18j, -0.24 + 0.13j], [0.19 + 0.09j, 0.12 + 0.04j]]), np.exp(1j * np.pi / 11) * np.array([[-0.09 + 0.11j, 0.16 + 0.23j], [-0.07 - 0.12j, 0.21 - 0.05j]])]
    cs = [np.array([[0.12 + 0.03j, -0.17 + 0.09j], [0.06 - 0.14j, 0.2 + 0.08j]]), np.array([[-0.04 + 0.16j, 0.09 + 0.12j], [-0.15 + 0.07j, 0.11 - 0.06j]])] if issuper else []
    feedback = []
    rhs = SimpleNamespace(H=QobjEvo(Qobj(h).to(storage)), c_ops=[QobjEvo(Qobj(op).to(storage)) for op in cs], sc_ops=[QobjEvo(Qobj(op).to(storage)) for op in sc], issuper=issuper, _register_feedback=feedback.append)
    dt = 0.03125
    t0 = 0.125
    integrator = RouchonSODE(rhs, {'dt': dt})
    reference_ket = np.array([np.sqrt(0.37), np.sqrt(0.63) * np.exp(0.73j)])
    reference_rho = np.outer(reference_ket, reference_ket.conj())
    if issuper:
        second_ket = np.array([np.sqrt(0.61) * np.exp(-0.44j), np.sqrt(0.39) * np.exp(1.19j)])
        reference_rho = 0.68 * reference_rho + 0.32 * np.outer(second_ket, second_ket.conj())
        current = Qobj(reference_rho).to('Dense').data
        initial_state = stack_columns(current)
    else:
        current = Qobj(reference_ket.reshape(2, 1)).to('Dense').data
        initial_state = current
    integrator.set_state(t0, initial_state, np.random.default_rng(42))
    assert len(feedback) == 1
    assert feedback[0] is integrator.wiener
    m = -1j * h - 0.5 * sum((op.conj().T @ op for op in cs + sc), np.zeros_like(h))
    pauli_y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    increments = np.array([[0.12, -0.095, 0.045], [-0.075, 0.11, -0.065], [0.033, 0.085, -0.115]])
    for step, dw in enumerate(increments):
        dy = np.array([np.trace((op + op.conj().T) @ reference_rho).real * dt + dw_i for op, dw_i in zip(sc, dw)])
        k = np.eye(2, dtype=complex) + dt * m
        for i, op in enumerate(sc):
            k += dy[i] * op
            k += 0.5 * (dy[i] ** 2 - dt) * (op @ op)
            for j in range(i):
                k += dy[i] * dy[j] * (sc[j] @ op)
        if issuper:
            next_rho = k @ reference_rho @ k.conj().T
            for op in cs:
                next_rho += dt * (op @ reference_rho @ op.conj().T)
            reference_rho = next_rho / np.trace(next_rho)
        else:
            reference_ket = k @ reference_ket
            reference_ket /= np.linalg.norm(reference_ket)
            reference_rho = np.outer(reference_ket, reference_ket.conj())
        result = integrator._step(t0 + step * dt, current, dt, dw)
        actual = result.to_array()
        if issuper:
            assert_allclose(actual, reference_rho, rtol=1e-11, atol=1e-12)
            assert_allclose(actual, actual.conj().T, rtol=1e-11, atol=1e-12)
            assert_allclose(np.trace(actual), 1.0, rtol=0, atol=1e-12)
            assert np.linalg.eigvalsh(actual).min() >= -1e-12
            actual_y = np.trace(pauli_y @ actual)
        else:
            actual_ket = actual.reshape(-1)
            assert_allclose(np.outer(actual_ket, actual_ket.conj()), reference_rho, rtol=1e-06, atol=1e-07)
            assert_allclose(np.vdot(actual_ket, actual_ket), 1.0, rtol=0, atol=1e-12)
            actual_y = np.vdot(actual_ket, pauli_y @ actual_ket)
        assert_allclose(actual_y, np.trace(pauli_y @ reference_rho), rtol=1e-11, atol=1e-12)
        current, integrator._out = (result, current)

def test_qsc_noobs_r2_close_time_dependent_integration_wiener_and_soft_reset_s4_3():
    dt = 0.03125
    t0 = 0.125
    h0 = np.array([[0.28, -0.13 + 0.24j], [-0.13 - 0.24j, -0.19]])
    h1 = np.array([[-0.11, 0.21 - 0.08j], [0.21 + 0.08j, 0.17]])
    sc_bases = [np.array([[0.09 + 0.16j, 0.27 - 0.14j], [-0.12 + 0.23j, -0.07 + 0.05j]]), np.array([[-0.14 + 0.06j, 0.11 + 0.19j], [0.22 - 0.17j, 0.08 - 0.13j]])]
    c_base = np.array([[0.16 - 0.04j, -0.09 + 0.18j], [0.13 + 0.07j, -0.05 + 0.11j]])
    h_coefficient = lambda t: 0.3 + 0.7 * t
    sc_coefficients = [lambda t: (0.7 + 0.4 * t) * np.exp(1j * (np.pi / 7 + 0.6 * t)), lambda t: (0.9 - 0.3 * t) * np.exp(-1j * (np.pi / 9 + 0.8 * t))]
    c_coefficient = lambda t: (0.6 + 0.2 * t) * np.exp(1j * (0.37 - t))
    feedback = []
    rhs = SimpleNamespace(H=QobjEvo([Qobj(h0), [Qobj(h1), h_coefficient]]), c_ops=[QobjEvo([[Qobj(c_base), c_coefficient]])], sc_ops=[QobjEvo([[Qobj(base), coefficient]]) for base, coefficient in zip(sc_bases, sc_coefficients)], issuper=True, _register_feedback=feedback.append)
    integrator = RouchonSODE(rhs, {'dt': dt})
    noise = Wiener(t0, dt, np.random.default_rng(42), (1, 2))
    expected_increments = noise.dW(t0, 4)[:, 0, :].copy()
    reference_rho = np.array([[0.58, 0.16 + 0.21j], [0.16 - 0.21j, 0.42]], dtype=complex)
    integrator.set_state(t0, stack_columns(Qobj(reference_rho).to('Dense').data), noise)
    assert integrator.wiener is noise
    assert len(feedback) == 1
    assert feedback[0] is noise
    pauli_y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    previous_stop = 0
    saved_output = None
    saved_values = None
    for stop in (2, 4):
        for step in range(previous_stop, stop):
            t = t0 + step * dt
            h = h0 + h_coefficient(t) * h1
            sc = [coefficient(t) * base for base, coefficient in zip(sc_bases, sc_coefficients)]
            c = c_coefficient(t) * c_base
            m = -1j * h - 0.5 * (c.conj().T @ c + sum((op.conj().T @ op for op in sc), np.zeros_like(h)))
            dy = np.array([np.trace((op + op.conj().T) @ reference_rho).real * dt + expected_increments[step, i] for i, op in enumerate(sc)])
            k = np.eye(2, dtype=complex) + dt * m
            for i, op in enumerate(sc):
                k += dy[i] * op
                k += 0.5 * (dy[i] ** 2 - dt) * (op @ op)
                for j in range(i):
                    k += dy[i] * dy[j] * (sc[j] @ op)
            next_rho = k @ reference_rho @ k.conj().T + dt * (c @ reference_rho @ c.conj().T)
            reference_rho = next_rho / np.trace(next_rho)
        actual_t, output, total_dw = integrator.integrate(t0 + stop * dt, copy=True)
        expected_vector = reference_rho.reshape(4, 1, order='F')
        assert actual_t == t0 + stop * dt
        assert integrator.t == actual_t
        assert_allclose(output.to_array(), expected_vector, rtol=1e-11, atol=1e-12)
        assert_allclose(integrator.state.to_array(), expected_vector, rtol=1e-11, atol=1e-12)
        assert_allclose(total_dw, expected_increments[previous_stop:stop].sum(axis=0), rtol=1e-12, atol=1e-13)
        actual_rho = output.to_array().reshape(2, 2, order='F')
        assert_allclose(actual_rho, actual_rho.conj().T, rtol=1e-11, atol=1e-12)
        assert_allclose(np.trace(actual_rho), 1.0, rtol=0, atol=1e-12)
        assert np.linalg.eigvalsh(actual_rho).min() >= -1e-12
        assert_allclose(np.trace(pauli_y @ actual_rho), np.trace(pauli_y @ reference_rho), rtol=1e-11, atol=1e-12)
        if stop == 2:
            saved_output = output
            saved_values = output.to_array().copy()
            integrator.reset()
            assert integrator.t == actual_t
            assert integrator.wiener is noise
            assert len(feedback) == 2
            assert feedback[1] is noise
            assert_allclose(integrator.state.to_array(), expected_vector, rtol=1e-11, atol=1e-12)
        previous_stop = stop
    assert_allclose(saved_output.to_array(), saved_values, rtol=0, atol=0)

@pytest.mark.parametrize('requested_steps, executed_steps', [(0.25, 0), (0.5, 0), (0.75, 1), (1.5, 1), (1.75, 2), (2.5, 2), (2.75, 3)])
def test_qsc_noobs_r2_close_registry_empty_noise_and_fractional_step_rounding_s4_4(requested_steps, executed_steps):
    integrator_class = StochasticSolver.avail_integrators()['rouchon']
    assert integrator_class is RouchonSODE
    dt = 0.0625
    t0 = 0.125
    h = np.array([[0.43, 0.21 + 0.37j], [0.21 - 0.37j, -0.16]], dtype=complex)
    initial_ket = np.array([np.sqrt(0.41) * np.exp(1j * np.pi / 13), np.sqrt(0.59) * np.exp(-1j * np.pi / 7)])
    rhs = SimpleNamespace(H=QobjEvo(Qobj(h)), c_ops=[], sc_ops=[], issuper=False, _register_feedback=lambda noise: None)
    integrator = integrator_class(rhs, {'dt': dt})
    integrator.set_state(t0, Qobj(initial_ket.reshape(2, 1)).to('Dense').data, np.random.default_rng(42))
    noise_calls = []

    def empty_noise(t, count):
        noise_calls.append((t, count))
        return np.zeros((count, 1, 0), dtype=float)
    integrator.wiener = SimpleNamespace(dW=empty_noise)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        actual_t, output, total_dw = integrator.integrate(t0 + requested_steps * dt)
    runtime_warnings = [item for item in caught if issubclass(item.category, RuntimeWarning)]
    if requested_steps < 0.5:
        assert len(runtime_warnings) == 1
        assert 'skipped' in str(runtime_warnings[0].message)
        assert noise_calls == []
    else:
        assert runtime_warnings == []
        assert noise_calls == [(t0, executed_steps)]
    assert actual_t == t0 + executed_steps * dt
    assert integrator.t == actual_t
    assert_allclose(total_dw, np.zeros(0), rtol=0, atol=0)
    k = np.eye(2, dtype=complex) - 1j * dt * h
    reference_ket = np.linalg.matrix_power(k, executed_steps) @ initial_ket
    reference_ket /= np.linalg.norm(reference_ket)
    reference_projector = np.outer(reference_ket, reference_ket.conj())
    pauli_y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    for actual in (output.to_array(), integrator.state.to_array()):
        actual_ket = actual.reshape(-1)
        assert_allclose(np.outer(actual_ket, actual_ket.conj()), reference_projector, rtol=1e-06, atol=1e-07)
        assert_allclose(np.vdot(actual_ket, actual_ket), 1.0, rtol=0, atol=1e-12)
        assert_allclose(np.vdot(actual_ket, pauli_y @ actual_ket), np.vdot(reference_ket, pauli_y @ reference_ket), rtol=1e-11, atol=1e-12)
