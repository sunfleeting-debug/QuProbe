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

def _to_numpy(data):
    return np.asarray(data.to_array())

def _complex_operator_fixture(dimension):
    rng = np.random.default_rng(42)
    raw_h = rng.normal(size=(dimension, dimension))
    raw_h = raw_h + 1j * rng.normal(size=(dimension, dimension))
    hamiltonian = (raw_h + raw_h.conj().T) / 2
    collapse = rng.normal(size=(dimension, dimension)) + 1j * rng.normal(size=(dimension, dimension))
    stochastic = rng.normal(size=(dimension, dimension)) + 1j * rng.normal(size=(dimension, dimension))
    ginibre = rng.normal(size=(dimension, dimension)) + 1j * rng.normal(size=(dimension, dimension))
    unitary, triangular = np.linalg.qr(ginibre)
    phases = np.diag(triangular) / np.abs(np.diag(triangular))
    unitary = unitary * phases
    return (hamiltonian, collapse, stochastic, unitary)

def _make_rhs(hamiltonian, c_ops=(), sc_ops=(), issuper=False):
    rhs = SimpleNamespace(H=QobjEvo(Qobj(np.asarray(hamiltonian, dtype=complex))), c_ops=[QobjEvo(Qobj(np.asarray(operator, dtype=complex))) for operator in c_ops], sc_ops=[QobjEvo(Qobj(np.asarray(operator, dtype=complex))) for operator in sc_ops], issuper=issuper, feedback=None)

    def register_feedback(wiener):
        rhs.feedback = wiener
    rhs._register_feedback = register_feedback
    return rhs

def _zero_wiener(t0, dt, channels):
    wiener = Wiener(t0, dt, np.random.default_rng(42), (1, int(channels)))

    def deterministic_dW(_t, n_steps):
        return np.zeros((int(n_steps), 1, int(channels)), dtype=float)
    wiener.dW = deterministic_dW
    return wiener

def test_qsc_r1_stack_and_unstack_columns_preserve_complex_density_entries_s1_1():
    rng = np.random.default_rng(42)
    matrix = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    rho = matrix @ matrix.conj().T
    rho = rho / np.trace(rho)
    rho_data = Qobj(rho).data
    stacked = stack_columns(rho_data)
    restored = unstack_columns(stacked)
    expected_stacked = rho.reshape((9, 1), order='F')
    assert_allclose(_to_numpy(stacked), expected_stacked, rtol=1e-06, atol=1e-07)
    assert_allclose(_to_numpy(restored), rho, rtol=1e-06, atol=1e-07)
    assert abs(np.trace(rho) - 1.0) < 1e-12
    assert np.max(np.abs(np.imag(rho - np.diag(np.diag(rho))))) > 1e-06

def test_qsc_r1_rejects_a_premade_liouvillian_with_the_documented_error_s1_2():
    hamiltonian, collapse, _, _ = _complex_operator_fixture(2)
    premade = liouvillian(Qobj(hamiltonian), [Qobj(collapse)])
    assert premade.issuper
    rhs = SimpleNamespace(H=QobjEvo(premade), c_ops=[], sc_ops=[], issuper=True, _register_feedback=lambda _wiener: None)
    with pytest.raises(TypeError) as exc_info:
        RouchonSODE(rhs, {'dt': 0.01})
    assert str(exc_info.value) == "The rouchon stochastic integration method can't use a premade Liouvillian."

def test_qsc_r1_integrate_rounding_copy_warning_error_and_reset_contracts_s1_3():
    hamiltonian, collapse, stochastic, unitary = _complex_operator_fixture(2)
    rhs = _make_rhs(hamiltonian, c_ops=[collapse], sc_ops=[stochastic, unitary], issuper=False)
    dt = 0.1
    integrator = RouchonSODE(rhs, {'dt': dt})
    psi = np.array([0.6, 0.8 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    initial_state = Qobj(psi.reshape((-1, 1))).data
    wiener = _zero_wiener(0.0, dt, 2)
    integrator.set_state(0.0, initial_state, wiener)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        skipped_t, skipped_state, skipped_dw = integrator.integrate(0.02)
    assert skipped_t == pytest.approx(0.0)
    assert len(caught) == 1
    assert caught[0].category is RuntimeWarning
    assert str(caught[0].message) == 'Step under minimum step (0.1), skipped.'
    assert_allclose(_to_numpy(skipped_state), _to_numpy(initial_state), rtol=1e-06, atol=1e-07)
    assert_allclose(skipped_dw, np.zeros(2), rtol=1e-06, atol=1e-07)
    zero_dw = np.zeros(2)
    expected_one_step = _to_numpy(integrator._step(integrator.t, integrator.state, dt, zero_dw))
    t_one, state_one, summed_one = integrator.integrate(0.14)
    assert t_one == pytest.approx(0.1)
    assert_allclose(_to_numpy(state_one), expected_one_step, rtol=1e-06, atol=1e-07)
    assert_allclose(summed_one, np.zeros(2), rtol=1e-06, atol=1e-07)
    expected_two_step = _to_numpy(integrator._step(integrator.t, integrator.state, dt, zero_dw))
    t_two, state_two, summed_two = integrator.integrate(0.16)
    assert t_two == pytest.approx(0.2)
    assert_allclose(_to_numpy(state_two), expected_two_step, rtol=1e-06, atol=1e-07)
    assert_allclose(summed_two, np.zeros(2), rtol=1e-06, atol=1e-07)
    expected_three_step = _to_numpy(integrator._step(integrator.t, integrator.state, dt, zero_dw))
    t_three, state_three, summed_three = integrator.integrate(0.3, copy=False)
    assert t_three == pytest.approx(0.3)
    assert state_three is integrator.state
    assert_allclose(_to_numpy(state_three), expected_three_step, rtol=1e-06, atol=1e-07)
    assert_allclose(summed_three, np.zeros(2), rtol=1e-06, atol=1e-07)
    with pytest.raises(ValueError) as exc_info:
        integrator.integrate(0.29)
    assert str(exc_info.value) == 'Stochastic integration need increasing times'
    state_before_reset = _to_numpy(integrator.state).copy()
    time_before_reset = integrator.t
    integrator.reset()
    assert integrator.t == pytest.approx(time_before_reset)
    assert_allclose(_to_numpy(integrator.state), state_before_reset, rtol=1e-06, atol=1e-07)
    assert integrator._is_set is True
    assert rhs.feedback is integrator.wiener
    with pytest.raises(NotImplementedError) as exc_info:
        integrator.reset(hard=True)
    assert str(exc_info.value) == 'Changing stochastic integrator options is not supported.'

def test_qsc_r1_zero_monitored_channels_follow_the_deterministic_ket_path_s1_4():
    hamiltonian, collapse, _, _ = _complex_operator_fixture(2)
    rhs = _make_rhs(hamiltonian, c_ops=[collapse], sc_ops=[], issuper=False)
    dt = 0.02
    integrator = RouchonSODE(rhs, {'dt': dt})
    assert integrator.options['dt'] == pytest.approx(dt)
    assert integrator.options['tol'] == pytest.approx(1e-07)
    assert integrator.num_collapses == 0
    psi = np.array([0.37, 0.91 * np.exp(1j * np.pi / 4)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    state = Qobj(psi.reshape((-1, 1))).data
    wiener = _zero_wiener(0.0, dt, 0)
    integrator.set_state(0.0, state, wiener)
    m = -1j * hamiltonian - 0.5 * collapse.conj().T @ collapse
    expected_tmp = psi.reshape((-1, 1)) + dt * (m @ psi.reshape((-1, 1)))
    expected = expected_tmp / np.linalg.norm(expected_tmp)
    direct = _to_numpy(integrator._step(0.0, state, dt, []))
    assert_allclose(direct, expected, rtol=1e-06, atol=1e-07)
    assert_allclose(np.linalg.norm(direct), 1.0, rtol=1e-06, atol=1e-07)
    t_out, integrated, summed_dw = integrator.integrate(dt)
    assert t_out == pytest.approx(dt)
    assert_allclose(_to_numpy(integrated), expected, rtol=1e-06, atol=1e-07)
    assert summed_dw.shape == (0,)
    assert_allclose(summed_dw, np.zeros(0), rtol=1e-06, atol=1e-07)

def test_qsc_r1_non_wiener_generator_path_is_seed_reproducible_s1_5():
    hamiltonian, _, stochastic, _ = _complex_operator_fixture(2)
    psi = np.array([0.4, 0.9 * np.exp(1j * np.pi / 3)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    state = Qobj(psi.reshape((-1, 1))).data
    rhs_one = _make_rhs(hamiltonian, c_ops=[], sc_ops=[stochastic], issuper=False)
    solver_one = RouchonSODE(rhs_one, {'dt': 0.02})
    generator_one = np.random.default_rng(42)
    solver_one.set_state(0.0, state, generator_one)
    draws_one = solver_one.wiener.dW(0.0, 3)
    rhs_two = _make_rhs(hamiltonian, c_ops=[], sc_ops=[stochastic], issuper=False)
    solver_two = RouchonSODE(rhs_two, {'dt': 0.02})
    generator_two = np.random.default_rng(42)
    solver_two.set_state(0.0, state, generator_two)
    draws_two = solver_two.wiener.dW(0.0, 3)
    assert isinstance(solver_one.wiener, Wiener)
    assert rhs_one.feedback is solver_one.wiener
    assert draws_one.shape == (3, 1, 1)
    assert np.all(np.isfinite(draws_one))
    assert np.any(np.abs(draws_one) > 0)
    assert_allclose(draws_one, draws_two, rtol=1e-12, atol=1e-12)

# === Segment 2 ===
from types import SimpleNamespace
import numpy as np
import pytest
from numpy.testing import assert_allclose
from qutip import Qobj, QobjEvo
from qutip.solver.sode.rouchon import RouchonSODE, Wiener, stack_columns, unstack_columns

def _to_numpy_s2(data):
    return np.asarray(data.to_array())

def _complex_operator_fixture_s2(dimension):
    rng = np.random.default_rng(42)
    raw_h = rng.normal(size=(dimension, dimension))
    raw_h = raw_h + 1j * rng.normal(size=(dimension, dimension))
    hamiltonian = (raw_h + raw_h.conj().T) / 2
    collapse = rng.normal(size=(dimension, dimension)) + 1j * rng.normal(size=(dimension, dimension))
    stochastic = rng.normal(size=(dimension, dimension)) + 1j * rng.normal(size=(dimension, dimension))
    ginibre = rng.normal(size=(dimension, dimension)) + 1j * rng.normal(size=(dimension, dimension))
    unitary, triangular = np.linalg.qr(ginibre)
    phases = np.diag(triangular) / np.abs(np.diag(triangular))
    unitary = unitary * phases
    return (hamiltonian, collapse, stochastic, unitary)

def _make_rhs_s2(hamiltonian, c_ops=(), sc_ops=(), issuper=False):
    rhs = SimpleNamespace(H=QobjEvo(Qobj(np.asarray(hamiltonian, dtype=complex))), c_ops=[QobjEvo(Qobj(np.asarray(operator, dtype=complex))) for operator in c_ops], sc_ops=[QobjEvo(Qobj(np.asarray(operator, dtype=complex))) for operator in sc_ops], issuper=issuper, feedback=None)

    def register_feedback(wiener):
        rhs.feedback = wiener
    rhs._register_feedback = register_feedback
    return rhs

def _zero_wiener_s2(t0, dt, channels):
    wiener = Wiener(t0, dt, np.random.default_rng(42), (1, int(channels)))

    def deterministic_dW(_t, n_steps):
        return np.zeros((int(n_steps), 1, int(channels)), dtype=float)
    wiener.dW = deterministic_dW
    return wiener

def test_qsc_r1_make_operators_uses_exact_adjoint_products_and_complex_phases_s2_1():
    hamiltonian, collapse, stochastic, unitary = _complex_operator_fixture_s2(3)
    rhs = _make_rhs_s2(hamiltonian, c_ops=[collapse], sc_ops=[stochastic, unitary], issuper=False)
    integrator = RouchonSODE(rhs, {'dt': 0.025, 'tol': 2e-08})
    expected_cpcd_0 = stochastic + stochastic.conj().T
    expected_cpcd_1 = unitary + unitary.conj().T
    expected_m = -1j * hamiltonian - 0.5 * collapse.conj().T @ collapse - 0.5 * stochastic.conj().T @ stochastic - 0.5 * unitary.conj().T @ unitary
    assert integrator._issuper is False
    assert integrator.num_collapses == 2
    assert integrator.options['dt'] == pytest.approx(0.025)
    assert integrator.options['tol'] == pytest.approx(2e-08)
    assert_allclose(integrator.cpcds[0](0.0).full(), expected_cpcd_0, rtol=1e-06, atol=1e-07)
    assert_allclose(integrator.cpcds[1](0.0).full(), expected_cpcd_1, rtol=1e-06, atol=1e-07)
    assert_allclose(integrator.M(0.0).full(), expected_m, rtol=1e-06, atol=1e-07)
    assert_allclose(integrator.scc[0][0](0.0).full(), stochastic @ stochastic, rtol=1e-06, atol=1e-07)
    assert_allclose(integrator.scc[1][0](0.0).full(), stochastic @ unitary, rtol=1e-06, atol=1e-07)
    assert_allclose(integrator.scc[1][1](0.0).full(), unitary @ unitary, rtol=1e-06, atol=1e-07)
    assert_allclose(unitary.conj().T @ unitary, np.eye(3), rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(np.imag(unitary))) > 0.0001
    assert np.linalg.norm(stochastic @ unitary - unitary @ stochastic) > 1e-05
    assert not np.allclose(collapse, collapse.conj().T)
    assert not np.allclose(unitary, unitary.conj().T)
    integrator.options = {'dt': 0.03125}
    assert integrator.options['dt'] == pytest.approx(0.03125)

def test_qsc_r1_ket_step_matches_the_explicit_rouchon_polynomial_oracle_s2_2():
    hamiltonian, collapse, stochastic, unitary = _complex_operator_fixture_s2(3)
    rhs = _make_rhs_s2(hamiltonian, c_ops=[collapse], sc_ops=[stochastic, unitary], issuper=False)
    dt = 0.03125
    integrator = RouchonSODE(rhs, {'dt': dt})
    psi = np.array([0.21, 0.53 * np.exp(1j * np.pi / 3), 0.77 * np.exp(-1j * np.pi / 5)], dtype=complex)
    psi = psi / np.linalg.norm(psi)
    psi_column = psi.reshape((-1, 1))
    state = Qobj(psi_column).data
    wiener = _zero_wiener_s2(0.0, dt, 2)
    integrator.set_state(0.0, state, wiener)
    d_w = np.array([0.017, -0.013], dtype=float)
    operators = [stochastic, unitary]
    m = -1j * hamiltonian - 0.5 * collapse.conj().T @ collapse - 0.5 * stochastic.conj().T @ stochastic - 0.5 * unitary.conj().T @ unitary
    dy = np.array([np.vdot(psi, (operator + operator.conj().T) @ psi).real * dt + d_w[i] for i, operator in enumerate(operators)], dtype=float)
    expected_tmp = psi_column + dt * (m @ psi_column)
    for i, operator in enumerate(operators):
        expected_tmp += dy[i] * (operator @ psi_column)
        expected_tmp += (dy[i] ** 2 - dt) / 2 * (operator @ operator @ psi_column)
        for j in range(i):
            expected_tmp += dy[i] * dy[j] * (operators[j] @ operator @ psi_column)
    expected = expected_tmp / np.linalg.norm(expected_tmp)
    actual = _to_numpy_s2(integrator._step(0.0, state, dt, d_w))
    assert actual.shape == (3, 1)
    assert_allclose(np.linalg.norm(actual), 1.0, rtol=1e-06, atol=1e-07)
    actual_vector = actual[:, 0]
    expected_vector = expected[:, 0]
    actual_projector = np.outer(actual_vector, actual_vector.conj())
    expected_projector = np.outer(expected_vector, expected_vector.conj())
    assert_allclose(actual_projector, expected_projector, rtol=1e-06, atol=1e-07)
    for a, b in ((0, 1), (0, 2), (1, 2)):
        pauli_y = np.zeros((3, 3), dtype=complex)
        pauli_y[a, b] = -1j
        pauli_y[b, a] = 1j
        assert_allclose(np.vdot(actual_vector, pauli_y @ actual_vector), np.vdot(expected_vector, pauli_y @ expected_vector), rtol=1e-06, atol=1e-07)
    assert np.max(np.abs(actual_projector.imag)) > 1e-05
    assert np.linalg.norm(actual_projector - np.outer(psi, psi.conj())) > 1e-05

def test_qsc_r1_density_step_matches_left_right_adjoint_and_jump_oracle_s2_3():
    hamiltonian, collapse, stochastic, unitary = _complex_operator_fixture_s2(3)
    rhs = _make_rhs_s2(hamiltonian, c_ops=[collapse], sc_ops=[stochastic, unitary], issuper=True)
    dt = 0.017
    integrator = RouchonSODE(rhs, {'dt': dt})
    rng = np.random.default_rng(42)
    a = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    rho = a @ a.conj().T
    rho = rho / np.trace(rho)
    stacked_state = stack_columns(Qobj(rho).data)
    matrix_state = unstack_columns(stacked_state)
    assert_allclose(_to_numpy_s2(matrix_state), rho, rtol=1e-06, atol=1e-07)
    wiener = _zero_wiener_s2(0.0, dt, 2)
    integrator.set_state(0.0, stacked_state, wiener)
    assert integrator._issuper is True
    assert rhs.feedback is wiener
    d_w = np.array([0.011, -0.019], dtype=float)
    operators = [stochastic, unitary]
    m = -1j * hamiltonian - 0.5 * collapse.conj().T @ collapse - 0.5 * stochastic.conj().T @ stochastic - 0.5 * unitary.conj().T @ unitary

    def density_oracle(noise):
        dy = np.array([np.trace((operator + operator.conj().T) @ rho).real * dt + noise[i] for i, operator in enumerate(operators)], dtype=float)
        step_operator = np.eye(3, dtype=complex) + dt * m
        for i, operator in enumerate(operators):
            step_operator += dy[i] * operator
            step_operator += (dy[i] ** 2 - dt) / 2 * (operator @ operator)
            for j in range(i):
                step_operator += dy[i] * dy[j] * (operators[j] @ operator)
        result = step_operator @ rho @ step_operator.conj().T + dt * (collapse @ rho @ collapse.conj().T)
        return result / np.trace(result)
    expected_direct = density_oracle(d_w)
    direct = _to_numpy_s2(integrator._step(0.0, matrix_state, dt, d_w))
    assert_allclose(direct, expected_direct, rtol=1e-06, atol=1e-07)
    assert_allclose(np.trace(direct), 1.0, rtol=1e-06, atol=1e-07)
    assert_allclose(direct, direct.conj().T, rtol=1e-06, atol=1e-07)
    assert np.linalg.eigvalsh((direct + direct.conj().T) / 2).min() > -1e-07
    expected_integrated = density_oracle(np.zeros(2, dtype=float))
    expected_stacked = expected_integrated.reshape((-1, 1), order='F')
    t_out, integrated, summed_dw = integrator.integrate(dt)
    assert t_out == pytest.approx(dt)
    assert_allclose(_to_numpy_s2(integrated), expected_stacked, rtol=1e-06, atol=1e-07)
    assert_allclose(summed_dw, np.zeros(2), rtol=1e-06, atol=1e-07)
    integrated_density = _to_numpy_s2(unstack_columns(integrated))
    assert_allclose(integrated_density, expected_integrated, rtol=1e-06, atol=1e-07)
    assert_allclose(np.trace(integrated_density), 1.0, rtol=1e-06, atol=1e-07)
    assert_allclose(integrated_density, integrated_density.conj().T, rtol=1e-06, atol=1e-07)
    assert np.linalg.eigvalsh((integrated_density + integrated_density.conj().T) / 2).min() > -1e-07

# === Segment 3 ===
import warnings
from types import SimpleNamespace
import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.linalg import expm
from qutip import Qobj, QobjEvo, liouvillian
from qutip.solver.sode.rouchon import RouchonSODE, StochasticSolver, Wiener, stack_columns, unstack_columns

def _qsc_r2_inputs(d=3):
    rng = np.random.default_rng(4200 + d)

    def matrix():
        return rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    z = matrix()
    h = 0.19 * (z + z.conj().T)
    c_ops = [0.09 * matrix(), 0.13 * matrix()]
    sc_ops = [scale * matrix() for scale in (0.16, 0.11, 0.14)]
    indices = np.arange(d)
    psi = (indices + 1) * np.exp(1j * (0.71 * indices + 0.13 * indices ** 2))
    psi = psi / np.linalg.norm(psi)
    a = matrix()
    rho = a @ a.conj().T
    rho = rho / np.trace(rho)
    return (h, c_ops, sc_ops, psi, rho)

def _qsc_r2_linear(t, args):
    return t

def _qsc_r2_slopes(h, c_ops, sc_ops):
    return (0.11 * (sc_ops[0] + sc_ops[0].conj().T), [0.13 * sc_ops[(i + 1) % len(sc_ops)] for i in range(len(c_ops))], [0.09j * sc_ops[(i + 1) % len(sc_ops)] + 0.04 * h for i in range(len(sc_ops))])

def _qsc_r2_at(h, c_ops, sc_ops, slopes, t):
    if slopes is None:
        return (h, c_ops, sc_ops)
    dh, dc, dsc = slopes
    return (h + t * dh, [a + t * b for a, b in zip(c_ops, dc)], [a + t * b for a, b in zip(sc_ops, dsc)])

def _qsc_r2_solver(h, c_ops, sc_ops, *, density=True, dt=1 / 64, dtype='dense', slopes=None):

    def evo(a, b=None):
        op = Qobj(a).to(dtype)
        if b is None:
            return QobjEvo(op)
        return QobjEvo([op, [Qobj(b).to(dtype), _qsc_r2_linear]])
    if slopes is None:
        dh, dc, dsc = (None, [None] * len(c_ops), [None] * len(sc_ops))
    else:
        dh, dc, dsc = slopes
    feedback = []
    rhs = SimpleNamespace(H=evo(h, dh), c_ops=[evo(a, b) for a, b in zip(c_ops, dc)], sc_ops=[evo(a, b) for a, b in zip(sc_ops, dsc)], issuper=density, _register_feedback=feedback.append)
    return (RouchonSODE(rhs, {'dt': dt, 'tol': 1e-07}), feedback)

def _qsc_r2_set(solver, state, t=0.0, generator=None):
    array = np.asarray(state)
    if not solver._issuper:
        array = array.reshape(-1, 1)
    data = Qobj(array).to('dense').data
    if solver._issuper:
        data = stack_columns(data)
    if generator is None:
        generator = np.random.default_rng(42)
    solver.set_state(t, data, generator)
    return data

def _qsc_r2_read(data, density):
    if density:
        return unstack_columns(data).to_array().copy()
    return data.to_array().reshape(-1).copy()

def _qsc_r2_map(h, c_ops, sc_ops, state, dt, dw):
    state = np.asarray(state)
    density = state.ndim == 2
    rho = state if density else np.outer(state, state.conj())
    means = np.array([np.trace((op + op.conj().T) @ rho).real for op in sc_ops])
    dy = means * dt + np.asarray(dw)
    k = np.eye(h.shape[0], dtype=complex) - 1j * dt * h
    for op in list(c_ops) + list(sc_ops):
        k -= 0.5 * dt * (op.conj().T @ op)
    for i, op in enumerate(sc_ops):
        k += dy[i] * op
        k += 0.5 * (dy[i] ** 2 - dt) * (op @ op)
        for j in range(i):
            k += dy[i] * dy[j] * (sc_ops[j] @ op)
    if density:
        out = k @ state @ k.conj().T
        for op in c_ops:
            out += dt * (op @ state @ op.conj().T)
        return out / np.trace(out)
    out = k @ state
    return out / np.linalg.norm(out)

def _qsc_r2_check(actual, expected, density):
    if density:
        actual_rho = np.asarray(actual)
        expected_rho = np.asarray(expected)
    else:
        actual = np.asarray(actual).reshape(-1)
        expected = np.asarray(expected).reshape(-1)
        assert_allclose(np.linalg.norm(actual), 1.0, rtol=0, atol=2e-12)
        actual_rho = np.outer(actual, actual.conj())
        expected_rho = np.outer(expected, expected.conj())
    assert_allclose(actual_rho, expected_rho, rtol=2e-11, atol=2e-12)
    assert_allclose(actual_rho, actual_rho.conj().T, rtol=0, atol=2e-12)
    assert_allclose(np.trace(actual_rho), 1.0, rtol=0, atol=2e-12)
    assert np.linalg.eigvalsh(actual_rho).min() >= -2e-12
    y = np.zeros_like(actual_rho)
    y[0, 1], y[1, 0] = (-1j, 1j)
    assert_allclose(np.trace(y @ actual_rho), np.trace(y @ expected_rho), rtol=2e-11, atol=2e-12)

@pytest.mark.parametrize('dtype', ['dense', 'csr'])
def test_qsc_r2_time_dependent_operator_construction_s3_1(dtype):
    h, c_ops, sc_ops, _, _ = _qsc_r2_inputs()
    slopes = _qsc_r2_slopes(h, c_ops, sc_ops)
    solver, _ = _qsc_r2_solver(h, c_ops, sc_ops, dtype=dtype, slopes=slopes)
    assert solver.num_collapses == 3
    assert len(solver.cpcds) == 3
    assert [len(row) for row in solver.scc] == [1, 2, 3]
    assert np.linalg.norm(sc_ops[0] @ sc_ops[1] - sc_ops[1] @ sc_ops[0]) > 0.001
    for t in (0.0, 0.1875, 0.6875):
        ht, ct, st = _qsc_r2_at(h, c_ops, sc_ops, slopes, t)
        expected_m = -1j * ht
        for op in ct + st:
            expected_m -= 0.5 * (op.conj().T @ op)
        assert_allclose(solver.H(t).full(), ht, rtol=2e-12, atol=2e-13)
        assert_allclose(solver.M(t).full(), expected_m, rtol=2e-12, atol=2e-13)
        for i, op in enumerate(st):
            assert_allclose(solver.cpcds[i](t).full(), op + op.conj().T, rtol=2e-12, atol=2e-13)
        for j, row in enumerate(solver.scc):
            for i, product in enumerate(row):
                assert_allclose(product(t).full(), st[i] @ st[j], rtol=2e-12, atol=2e-13)

@pytest.mark.parametrize('density', [False, True])
@pytest.mark.parametrize('dtype', ['dense', 'csr'])
def test_qsc_r2_step_complex_multichannel_map_and_scratch_reuse_s3_2(density, dtype):
    h, c_ops, sc_ops, psi, rho = _qsc_r2_inputs()
    c_ops = c_ops if density else []
    slopes = _qsc_r2_slopes(h, c_ops, sc_ops)
    dt, t0 = (1 / 32, 0.375)
    solver, _ = _qsc_r2_solver(h, c_ops, sc_ops, density=density, dt=dt, dtype=dtype, slopes=slopes)
    initial = rho if density else psi
    _qsc_r2_set(solver, initial, t0)
    cases = [(t0, initial, np.array([0.13, -0.21, 0.08])), (t0 + dt, initial.conj(), np.array([-0.17, 0.09, 0.23]))]
    for t, state, dw in cases:
        array = state if density else state.reshape(-1, 1)
        data = Qobj(array).to('dense').data
        before = data.to_array().copy()
        actual = solver._step(t, data, dt, dw).to_array().copy()
        ht, ct, st = _qsc_r2_at(h, c_ops, sc_ops, slopes, t)
        expected = _qsc_r2_map(ht, ct, st, state, dt, dw)
        _qsc_r2_check(actual, expected, density)
        assert_allclose(data.to_array(), before, rtol=0, atol=0)

def test_qsc_r2_unmonitored_dissipation_with_no_stochastic_channels_s3_3():
    h, c_ops, _, _, rho = _qsc_r2_inputs()
    dt, t0 = (1 / 32, 0.125)
    solver, _ = _qsc_r2_solver(h, c_ops, [], dt=dt)
    _qsc_r2_set(solver, rho, t0)
    t, data, noise = solver.integrate(t0 + 3 * dt)
    expected = rho.copy()
    without_dissipation = rho.copy()
    for _ in range(3):
        expected = _qsc_r2_map(h, c_ops, [], expected, dt, [])
        without_dissipation = _qsc_r2_map(h, [], [], without_dissipation, dt, [])
    assert t == t0 + 3 * dt
    assert noise.shape == (0,)
    _qsc_r2_check(_qsc_r2_read(data, True), expected, True)
    assert np.linalg.norm(expected - without_dissipation) > 1e-05

@pytest.mark.parametrize('density', [False, True])
def test_qsc_r2_hamiltonian_only_discrete_oracle_and_unitary_limit_s3_4(density):
    h, _, _, psi, rho = _qsc_r2_inputs()
    dt, steps = (1 / 16384, 8)
    initial = rho if density else psi
    solver, _ = _qsc_r2_solver(h, [], [], density=density, dt=dt)
    _qsc_r2_set(solver, initial)
    t, data, noise = solver.integrate(steps * dt)
    k = np.linalg.matrix_power(np.eye(h.shape[0]) - 1j * dt * h, steps)
    if density:
        expected = k @ rho @ k.conj().T
        expected /= np.trace(expected)
    else:
        expected = k @ psi
        expected /= np.linalg.norm(expected)
    actual = _qsc_r2_read(data, density)
    _qsc_r2_check(actual, expected, density)
    assert t == steps * dt
    assert noise.shape == (0,)
    u = expm(-1j * h * t)
    initial_rho = rho if density else np.outer(psi, psi.conj())
    actual_rho = actual if density else np.outer(actual, actual.conj())
    assert_allclose(actual_rho, u @ initial_rho @ u.conj().T, rtol=0, atol=1e-06)

def test_qsc_r2_seeded_ket_density_and_numpy_trajectory_agree_s3_5():
    h, _, sc_ops, psi, _ = _qsc_r2_inputs()
    slopes = _qsc_r2_slopes(h, [], sc_ops)
    dt, t0, seed = (1 / 64, 0.125, 311)
    ket_solver, _ = _qsc_r2_solver(h, [], sc_ops, density=False, dt=dt, slopes=slopes)
    rho_solver, _ = _qsc_r2_solver(h, [], sc_ops, dt=dt, slopes=slopes)
    supplied_wiener = Wiener(t0, dt, np.random.default_rng(seed), (1, 3))
    _qsc_r2_set(ket_solver, psi, t0, np.random.default_rng(seed))
    _qsc_r2_set(rho_solver, np.outer(psi, psi.conj()), t0, supplied_wiener)
    assert rho_solver.wiener is supplied_wiener
    reference = Wiener(t0, dt, np.random.default_rng(seed), (1, 3))
    increments = reference.dW(t0, 5)[:, 0, :].copy()
    expected = psi.copy()
    start = 0
    for stop in (1, 3, 5):
        target = t0 + stop * dt
        tk, ket_data, wk = ket_solver.integrate(target)
        tr, rho_data, wr = rho_solver.integrate(target)
        for i in range(start, stop):
            ht, ct, st = _qsc_r2_at(h, [], sc_ops, slopes, t0 + i * dt)
            expected = _qsc_r2_map(ht, ct, st, expected, dt, increments[i])
        ket = _qsc_r2_read(ket_data, False)
        density = _qsc_r2_read(rho_data, True)
        _qsc_r2_check(ket, expected, False)
        _qsc_r2_check(density, np.outer(expected, expected.conj()), True)
        assert_allclose(density, np.outer(ket, ket.conj()), rtol=2e-11, atol=2e-12)
        assert tk == tr == target
        expected_noise = increments[start:stop].sum(axis=0)
        assert_allclose(wk, expected_noise, rtol=0, atol=2e-15)
        assert_allclose(wr, expected_noise, rtol=0, atol=2e-15)
        start = stop

def test_qsc_r2_complex_basis_covariance_on_asymmetric_four_level_state_s3_6():
    h, c_ops, sc_ops, _, rho = _qsc_r2_inputs(4)
    rng = np.random.default_rng(917)
    z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    u, r = np.linalg.qr(z)
    phases = np.diag(r) / np.abs(np.diag(r))
    u = u * phases
    assert_allclose(u.conj().T @ u, np.eye(4), rtol=0, atol=2e-15)
    swap = np.eye(4)[:, [0, 2, 1, 3]]
    assert np.linalg.norm(rho - swap @ rho @ swap.T) > 0.001

    def rotate(a):
        return u @ a @ u.conj().T
    dt, t0 = (1 / 32, 0.1875)
    original, _ = _qsc_r2_solver(h, c_ops, sc_ops, dt=dt)
    rotated, _ = _qsc_r2_solver(rotate(h), [rotate(a) for a in c_ops], [rotate(a) for a in sc_ops], dt=dt)
    _qsc_r2_set(original, rho, t0)
    _qsc_r2_set(rotated, rotate(rho), t0)
    dw = np.array([0.17, -0.11, 0.23])
    a = original._step(t0, unstack_columns(original.state), dt, dw).to_array().copy()
    b = rotated._step(t0, unstack_columns(rotated.state), dt, dw).to_array().copy()
    expected = _qsc_r2_map(h, c_ops, sc_ops, rho, dt, dw)
    _qsc_r2_check(a, expected, True)
    _qsc_r2_check(b, rotate(expected), True)
    assert_allclose(b, rotate(a), rtol=2e-11, atol=2e-12)

@pytest.mark.parametrize('fraction, steps', [(0.0, 0), (0.25, 0), (0.5, 0), (1.0, 1), (1.5, 1), (1.75, 2), (2.5, 2), (2.75, 3)])
def test_qsc_r2_integrate_exact_half_step_boundaries_s3_7(fraction, steps):
    h, c_ops, sc_ops, _, rho = _qsc_r2_inputs()
    dt, t0, seed = (1 / 32, 0.125, 512)
    solver, _ = _qsc_r2_solver(h, c_ops, sc_ops, dt=dt)
    _qsc_r2_set(solver, rho, t0, np.random.default_rng(seed))
    reference = Wiener(t0, dt, np.random.default_rng(seed), (1, 3))
    increments = reference.dW(t0, 3)[:, 0, :].copy()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        t, data, noise = solver.integrate(t0 + fraction * dt)
    if fraction < 0.5:
        assert len(caught) == 1
        assert caught[0].category is RuntimeWarning
        assert 'Step under minimum step' in str(caught[0].message)
    else:
        assert len(caught) == 0
    expected = rho.copy()
    for dw in increments[:steps]:
        expected = _qsc_r2_map(h, c_ops, sc_ops, expected, dt, dw)
    assert t == solver.t == t0 + steps * dt
    _qsc_r2_check(_qsc_r2_read(data, True), expected, True)
    assert_allclose(noise, increments[:steps].sum(axis=0), rtol=0, atol=2e-15)
    assert_allclose(solver.state.to_array(), data.to_array(), rtol=0, atol=0)

def test_qsc_r2_decreasing_times_raise_without_changing_trajectory_s3_8():
    h, c_ops, sc_ops, _, rho = _qsc_r2_inputs()
    dt, t0, seed = (1 / 32, 0.25, 817)
    solver, feedback = _qsc_r2_solver(h, c_ops, sc_ops, dt=dt)
    _qsc_r2_set(solver, rho, t0, np.random.default_rng(seed))
    before = solver.state.to_array().copy()
    original_wiener = solver.wiener
    for bad_time in (np.nextafter(t0, -np.inf), t0 - dt):
        with pytest.raises(ValueError, match='Stochastic integration need increasing times'):
            solver.integrate(bad_time)
        assert solver.t == t0
        assert solver.wiener is original_wiener
        assert_allclose(solver.state.to_array(), before, rtol=0, atol=0)
    assert feedback == [original_wiener]
    reference = Wiener(t0, dt, np.random.default_rng(seed), (1, 3))
    dw = reference.dW(t0, 1)[0, 0, :].copy()
    t, data, noise = solver.integrate(t0 + dt)
    assert t == t0 + dt
    _qsc_r2_check(_qsc_r2_read(data, True), _qsc_r2_map(h, c_ops, sc_ops, rho, dt, dw), True)
    assert_allclose(noise, dw, rtol=0, atol=2e-15)

@pytest.mark.parametrize('copy', [False, True])
def test_qsc_r2_integrate_copy_controls_actual_storage_aliasing_s3_9(copy):
    h, c_ops, sc_ops, _, rho = _qsc_r2_inputs()
    dt, seed = (1 / 64, 819)
    solver, _ = _qsc_r2_solver(h, c_ops, sc_ops, dt=dt)
    _qsc_r2_set(solver, rho, generator=np.random.default_rng(seed))
    reference = Wiener(0.0, dt, np.random.default_rng(seed), (1, 3))
    dw = reference.dW(0.0, 1)[0, 0, :].copy()
    t, returned, noise = solver.integrate(dt, copy=copy)
    expected = _qsc_r2_map(h, c_ops, sc_ops, rho, dt, dw)
    assert t == dt
    assert_allclose(noise, dw, rtol=0, atol=2e-15)
    _qsc_r2_check(_qsc_r2_read(returned, True), expected, True)
    assert_allclose(returned.to_array(), expected.reshape(-1, 1, order='F'), rtol=2e-11, atol=2e-12)
    before = solver.state.to_array().copy()
    if copy:
        assert returned is not solver.state
    else:
        assert returned is solver.state
    assert np.shares_memory(returned.as_ndarray(), solver.state.as_ndarray()) == (not copy)
    change = 0.25 + 0.125j
    returned.as_ndarray()[1, 0] += change
    modified = before.copy()
    modified[1, 0] += change
    assert_allclose(returned.to_array(), modified, rtol=0, atol=0)
    assert_allclose(solver.state.to_array(), before if copy else modified, rtol=0, atol=0)

@pytest.mark.parametrize('density', [False, True])
def test_qsc_r2_set_state_rebuilds_operators_after_feedback_registration_s3_10(density):
    h, c_ops, sc_ops, psi, rho = _qsc_r2_inputs()
    c_ops = c_ops if density else []
    dt, t0 = (1 / 32, 0.125)
    solver, feedback = _qsc_r2_solver(h, c_ops, sc_ops, density=density, dt=dt)
    new_h = h + 0.11 * (sc_ops[0] + sc_ops[0].conj().T)
    new_c = [0.83 * op + 0.02j * h for op in c_ops]
    new_sc = [0.91 * op + 0.03j * h for op in sc_ops]

    def register(wiener):
        feedback.append(wiener)
        solver.rhs.H = QobjEvo(Qobj(new_h))
        solver.rhs.c_ops = [QobjEvo(Qobj(op)) for op in new_c]
        solver.rhs.sc_ops = [QobjEvo(Qobj(op)) for op in new_sc]
    solver.rhs._register_feedback = register
    wiener = Wiener(t0, dt, np.random.default_rng(42), (1, 3))
    initial = rho if density else psi
    _qsc_r2_set(solver, initial, t0, wiener)
    assert feedback == [wiener]
    assert solver.wiener is wiener
    assert solver.t == t0
    assert solver._is_set
    _qsc_r2_check(_qsc_r2_read(solver.state, density), initial, density)
    shape = rho.shape if density else (psi.size, 1)
    assert_allclose(solver._tmp.to_array(), np.zeros(shape), rtol=0, atol=0)
    assert_allclose(solver._out.to_array(), np.zeros(shape), rtol=0, atol=0)
    expected_m = -1j * new_h
    for op in new_c + new_sc:
        expected_m -= 0.5 * (op.conj().T @ op)
    assert_allclose(solver.M(t0).full(), expected_m, rtol=2e-12, atol=2e-13)
    raw_state = unstack_columns(solver.state) if density else solver.state
    dw = wiener.dW(t0, 1)[0, 0, :].copy()
    actual = solver._step(t0, raw_state, dt, dw).to_array().copy()
    expected = _qsc_r2_map(new_h, new_c, new_sc, initial, dt, dw)
    _qsc_r2_check(actual, expected, density)

def test_qsc_r2_soft_reset_preserves_noise_and_time_dependent_continuation_s3_11():
    h, c_ops, sc_ops, _, rho = _qsc_r2_inputs()
    slopes = _qsc_r2_slopes(h, c_ops, sc_ops)
    dt, t0, seed = (1 / 64, 0.125, 777)
    solver, feedback = _qsc_r2_solver(h, c_ops, sc_ops, dt=dt, slopes=slopes)
    control, _ = _qsc_r2_solver(h, c_ops, sc_ops, dt=dt, slopes=slopes)
    _qsc_r2_set(solver, rho, t0, np.random.default_rng(seed))
    _qsc_r2_set(control, rho, t0, np.random.default_rng(seed))
    first_t, first_state, first_noise = solver.integrate(t0 + 2 * dt)
    saved = first_state.to_array().copy()
    wiener = solver.wiener
    solver.reset()
    assert solver.t == first_t
    assert solver.wiener is wiener
    assert feedback == [wiener, wiener]
    assert_allclose(solver.state.to_array(), saved, rtol=0, atol=0)
    assert_allclose(solver._tmp.to_array(), np.zeros_like(rho), rtol=0, atol=0)
    assert_allclose(solver._out.to_array(), np.zeros_like(rho), rtol=0, atol=0)
    t, data, remaining_noise = solver.integrate(t0 + 5 * dt)
    tc, control_data, all_noise = control.integrate(t0 + 5 * dt)
    assert t == tc == t0 + 5 * dt
    _qsc_r2_check(_qsc_r2_read(data, True), _qsc_r2_read(control_data, True), True)
    assert_allclose(first_noise + remaining_noise, all_noise, rtol=0, atol=2e-15)
    assert_allclose(first_state.to_array(), saved, rtol=0, atol=0)

@pytest.mark.parametrize('initialized', [False, True])
def test_qsc_r2_hard_reset_exception_is_non_destructive_s3_12(initialized):
    h, c_ops, sc_ops, _, rho = _qsc_r2_inputs()
    solver, feedback = _qsc_r2_solver(h, c_ops, sc_ops)
    options = solver.options.copy()
    if initialized:
        _qsc_r2_set(solver, rho, 0.125)
        before = solver.state.to_array().copy()
        wiener = solver.wiener
    else:
        solver.reset()
        assert feedback == []
        assert not solver._is_set
    with pytest.raises(NotImplementedError, match='Changing stochastic integrator options is not supported'):
        solver.reset(hard=True)
    assert solver.options == options
    if initialized:
        assert solver.t == 0.125
        assert solver.wiener is wiener
        assert feedback == [wiener]
        assert_allclose(solver.state.to_array(), before, rtol=0, atol=0)
    else:
        assert feedback == []
        assert not solver._is_set

def test_qsc_r2_options_are_independent_and_dt_drives_the_registered_method_s3_13():
    h, c_ops, sc_ops, _, rho = _qsc_r2_inputs()
    template, _ = _qsc_r2_solver(h, c_ops, sc_ops)
    first = RouchonSODE(template.rhs, {})
    second = RouchonSODE(template.rhs, {})
    defaults = {'dt': 0.0001, 'tol': 1e-07}
    assert first.options == second.options == defaults
    assert first.options is not second.options
    first.options = {'dt': 1 / 64}
    first.options = {'tol': 2e-09}
    assert first.options == {'dt': 1 / 64, 'tol': 2e-09}
    assert second.options == defaults
    assert RouchonSODE.integrator_options == defaults
    assert StochasticSolver.avail_integrators()['rouchon'] is RouchonSODE
    dt, seed = (first.options['dt'], 412)
    _qsc_r2_set(first, rho, generator=np.random.default_rng(seed))
    reference = Wiener(0.0, dt, np.random.default_rng(seed), (1, 3))
    dw = reference.dW(0.0, 1)[0, 0, :].copy()
    t, data, noise = first.integrate(dt)
    assert t == dt
    assert_allclose(noise, dw, rtol=0, atol=2e-15)
    _qsc_r2_check(_qsc_r2_read(data, True), _qsc_r2_map(h, c_ops, sc_ops, rho, dt, dw), True)

@pytest.mark.parametrize('issuper', [False, True])
def test_qsc_r2_premade_liouvillian_is_rejected_regardless_of_state_mode_s3_14(issuper):
    h, c_ops, _, _, _ = _qsc_r2_inputs(2)
    feedback = []
    rhs = SimpleNamespace(H=QobjEvo(liouvillian(Qobj(h), [Qobj(op) for op in c_ops])), c_ops=[], sc_ops=[], issuper=issuper, _register_feedback=feedback.append)
    with pytest.raises(TypeError, match='rouchon.*premade Liouvillian'):
        RouchonSODE(rhs, {'dt': 1 / 64})
    assert feedback == []
