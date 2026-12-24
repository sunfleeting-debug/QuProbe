# === Segment 0 ===
import dataclasses
import itertools
from types import SimpleNamespace
import cirq
import numpy as np
import pandas as pd
import pytest
import sympy
from cirq.experiments.xeb_fitting import CHI_SYMBOL, GAMMA_SYMBOL, PHI_SYMBOL, THETA_SYMBOL, ZETA_SYMBOL, SqrtISwapXEBOptions, XEBCharacterizationOptions, XEBCharacterizationResult, XEBPhasedFSimCharacterizationOptions, _fit_exponential_decay, before_and_after_characterization, benchmark_2q_xeb_fidelities, characterize_phased_fsim_parameters_with_xeb, characterize_phased_fsim_parameters_with_xeb_by_pair, exponential_decay, fit_exponential_decays, parameterize_circuit, phased_fsim_angles_from_gate
_MODULE = 'cirq.experiments.xeb_fitting'
_ANGLES = ('theta', 'zeta', 'chi', 'gamma', 'phi')
_ANGLE_VALUES = dict(theta=0.37, zeta=-0.21, chi=0.19, gamma=-0.17, phi=0.29)
_DEFAULTS = {f'{name}_default': value for name, value in _ANGLE_VALUES.items()}
_ZERO_DEFAULTS = {f'{name}_default': 0.0 for name in _ANGLES}

def _indexed_frame(records):
    return pd.DataFrame.from_records(records).set_index(['circuit_i', 'cycle_depth'])

def _xeb_variance(probabilities):
    probabilities = np.asarray(probabilities)
    contrasts = np.sum(probabilities ** 2, axis=1) - 0.25
    individual_variances = np.sum(probabilities ** 3 * (1 - probabilities), axis=1)
    return np.dot(contrasts ** 2, individual_variances) / np.dot(contrasts, contrasts) ** 2

def test_angle_symbols_and_abstract_options_contract_s0_1():
    assert (THETA_SYMBOL, ZETA_SYMBOL, CHI_SYMBOL, GAMMA_SYMBOL, PHI_SYMBOL) == (sympy.Symbol('theta'), sympy.Symbol('zeta'), sympy.Symbol('chi'), sympy.Symbol('gamma'), sympy.Symbol('phi'))
    assert XEBCharacterizationOptions.__abstractmethods__ == {'should_parameterize', 'get_parameterized_gate', 'get_initial_simplex_and_names'}
    with pytest.raises(TypeError, match='abstract'):
        XEBCharacterizationOptions()

@pytest.mark.parametrize('gate, expected', [(cirq.SQRT_ISWAP, {**_ZERO_DEFAULTS, 'theta_default': -np.pi / 4}), (cirq.SQRT_ISWAP_INV, {**_ZERO_DEFAULTS, 'theta_default': np.pi / 4}), (cirq.FSimGate(theta=0.37, phi=0.29), {**_ZERO_DEFAULTS, 'theta_default': 0.37, 'phi_default': 0.29}), (cirq.PhasedFSimGate(**_ANGLE_VALUES), _DEFAULTS)])
def test_phased_fsim_angles_known_gates_preserve_exact_angles_and_unitaries_s0_2(gate, expected):
    actual = phased_fsim_angles_from_gate(gate)
    assert actual == expected
    reconstructed = cirq.PhasedFSimGate(**{name: actual[f'{name}_default'] for name in _ANGLES})
    original_unitary = cirq.unitary(gate)
    reconstructed_unitary = cirq.unitary(reconstructed)
    np.testing.assert_allclose(reconstructed_unitary, original_unitary, atol=1e-14, rtol=0)
    np.testing.assert_allclose(reconstructed_unitary.conj().T @ reconstructed_unitary, np.eye(4), atol=1e-14, rtol=0)
    rng = np.random.default_rng(42)
    state = rng.normal(size=4) + 1j * rng.normal(size=4)
    state /= np.linalg.norm(state)
    np.testing.assert_allclose(reconstructed_unitary @ state, original_unitary @ state, atol=1e-14, rtol=0)
    assert np.linalg.norm(reconstructed_unitary @ state) == pytest.approx(1.0, abs=1e-14)

@pytest.mark.parametrize('phased', [False, True])
def test_phased_fsim_angles_preserve_symbolic_parameters_s0_3(phased):
    symbols = dict(zip(_ANGLES, sympy.symbols('t z c g p')))
    if phased:
        gate = cirq.PhasedFSimGate(**symbols)
        expected = {f'{name}_default': value for name, value in symbols.items()}
    else:
        gate = cirq.FSimGate(theta=symbols['theta'], phi=symbols['phi'])
        expected = {**_ZERO_DEFAULTS, 'theta_default': symbols['theta'], 'phi_default': symbols['phi']}
    assert phased_fsim_angles_from_gate(gate) == expected

@pytest.mark.parametrize('case', ['general', 'diagonal', 'iswap', 'identity'])
def test_phased_fsim_angles_inferred_from_matrix_gate_s0_4(case):
    if case == 'general':
        expected = _ANGLE_VALUES
        matrix = cirq.unitary(cirq.PhasedFSimGate(**expected))
    elif case == 'diagonal':
        expected = {**_ANGLE_VALUES, 'theta': 0.0, 'chi': 0.0}
        matrix = np.diag([1, np.exp(-1j * (expected['gamma'] + expected['zeta'])), np.exp(-1j * (expected['gamma'] - expected['zeta'])), np.exp(-1j * (2 * expected['gamma'] + expected['phi']))])
    elif case == 'iswap':
        expected = dict(theta=-np.pi / 2, zeta=0.0, chi=0.0, gamma=0.0, phi=0.0)
        matrix = np.array([[1, 0, 0, 0], [0, 0, 1j, 0], [0, 1j, 0, 0], [0, 0, 0, 1]], dtype=complex)
    else:
        expected = dict.fromkeys(_ANGLES, 0.0)
        matrix = np.eye(4, dtype=complex)
    actual = phased_fsim_angles_from_gate(cirq.MatrixGate(matrix))
    assert set(actual) == set(_DEFAULTS)
    np.testing.assert_allclose([actual[f'{name}_default'] for name in _ANGLES], [expected[name] for name in _ANGLES], atol=1e-14, rtol=0)
    reconstructed = cirq.PhasedFSimGate(**{name: actual[f'{name}_default'] for name in _ANGLES})
    np.testing.assert_allclose(cirq.unitary(reconstructed), matrix, atol=1e-14, rtol=0)

@pytest.mark.parametrize('gate', [cirq.CNOT, cirq.depolarize(0.1)])
def test_phased_fsim_angles_reject_unavailable_or_incompatible_gates_s0_5(gate):
    with pytest.raises(ValueError, match='Unknown default angles'):
        phased_fsim_angles_from_gate(gate)

def test_options_unset_defaults_and_default_simplex_step_s0_6():
    options = XEBPhasedFSimCharacterizationOptions()
    assert options.defaults_set() is False
    with pytest.raises(ValueError, match='theta_default was not set'):
        options.get_initial_simplex_and_names()
    populated = options.with_defaults_from_gate(cirq.PhasedFSimGate(**_ANGLE_VALUES))
    simplex, names = populated.get_initial_simplex_and_names()
    assert names == list(_ANGLES)
    np.testing.assert_allclose(simplex[1:] - simplex[0], 0.1 * np.eye(5), atol=1e-15, rtol=0)

@pytest.mark.parametrize('missing', _ANGLES)
def test_options_partial_defaults_report_missing_angle_s0_7(missing):
    defaults = dict(_DEFAULTS)
    defaults[f'{missing}_default'] = None
    options = XEBPhasedFSimCharacterizationOptions(**defaults)
    with pytest.raises(ValueError, match=f"values for \\['{missing}'\\] are not"):
        options.defaults_set()
    with pytest.raises(ValueError, match=f'{missing}_default was not set'):
        options.get_initial_simplex_and_names()

def test_simplex_uses_only_selected_parameters_and_handles_zero_parameters_s0_8():
    selected = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=False, characterize_gamma=False, characterize_phi=False, theta_default=0.0)
    simplex, names = selected.get_initial_simplex_and_names()
    assert names == ['theta']
    np.testing.assert_allclose(simplex, [[0.0], [0.1]], atol=1e-15, rtol=0)
    with pytest.raises(ValueError, match='zeta.*chi.*gamma.*phi'):
        selected.defaults_set()
    disabled = XEBPhasedFSimCharacterizationOptions(**{f'characterize_{name}': False for name in _ANGLES}, **_ZERO_DEFAULTS)
    assert disabled.defaults_set() is True
    empty_simplex, empty_names = disabled.get_initial_simplex_and_names()
    assert empty_names == []
    np.testing.assert_array_equal(empty_simplex, np.empty((1, 0)))

def test_options_with_defaults_is_immutable_and_preserves_selection_s0_9():
    original = XEBPhasedFSimCharacterizationOptions(characterize_theta=False, characterize_chi=False, theta_default=0.91)
    original_fields = dataclasses.asdict(original)
    calls = []

    def converter(gate):
        calls.append(gate)
        return dict(_DEFAULTS)
    updated = original.with_defaults_from_gate(cirq.CNOT, converter)
    assert calls == [cirq.CNOT]
    assert updated.defaults_set() is True
    for name in _ANGLES:
        assert getattr(updated, f'{name}_default') == _ANGLE_VALUES[name]
        assert getattr(updated, f'characterize_{name}') == getattr(original, f'characterize_{name}')
    assert dataclasses.asdict(original) == original_fields
    with pytest.raises(dataclasses.FrozenInstanceError):
        updated.theta_default = 0.0

def test_sqrt_iswap_options_factory_and_json_dict_s0_10():
    options = SqrtISwapXEBOptions(characterize_theta=False, characterize_zeta=True, characterize_chi=False, characterize_gamma=True, characterize_phi=False, theta_default=0.99, phi_default=0.23)
    assert [getattr(options, f'characterize_{name}') for name in _ANGLES] == [False, True, False, True, False]
    assert {f'{name}_default': getattr(options, f'{name}_default') for name in _ANGLES} == {**_ZERO_DEFAULTS, 'theta_default': -np.pi / 4}
    assert options.defaults_set() is True
    simplex, names = options.get_initial_simplex_and_names()
    assert names == ['zeta', 'gamma']
    np.testing.assert_allclose(simplex, [[0.0, 0.0], [0.1, 0.0], [0.0, 0.1]], atol=1e-15, rtol=0)
    assert options._json_dict_() == dataclasses.asdict(options)

@pytest.mark.parametrize('operation, expected', [((cirq.ISWAP ** 0.23).on(*cirq.LineQubit.range(2)), True), (cirq.SQRT_ISWAP_INV.on(*cirq.LineQubit.range(2)), True), (cirq.FSimGate(theta=0.2, phi=0.3).on(*cirq.LineQubit.range(2)), True), (cirq.PhasedFSimGate(**_ANGLE_VALUES).on(*cirq.LineQubit.range(2)), True), (cirq.FSimGate(theta=sympy.Symbol('t'), phi=0).on(*cirq.LineQubit.range(2)), True), (cirq.CNOT.on(*cirq.LineQubit.range(2)), False), (cirq.H.on(cirq.LineQubit(0)), False), (cirq.measure(cirq.LineQubit(0), key='m'), False)])
def test_options_should_parameterize_gate_families_s0_11(operation, expected):
    assert XEBPhasedFSimCharacterizationOptions.should_parameterize(operation) is expected

def test_parameterize_circuit_resolves_to_original_three_qubit_unitary_s0_12():
    q0, q1, q2 = cirq.LineQubit.range(3)
    original = cirq.Circuit([cirq.Moment([cirq.X(q0) ** 0.31, cirq.Y(q1) ** (-0.27), cirq.H(q2)]), cirq.Moment([cirq.SQRT_ISWAP(q0, q1)]), cirq.Moment([cirq.Z(q0) ** 0.19, cirq.X(q2) ** (-0.43)]), cirq.Moment([cirq.FSimGate(-np.pi / 4, 0)(q1, q2)]), cirq.Moment([cirq.PhasedFSimGate(-np.pi / 4, 0, 0, 0, 0)(q2, q0)])])
    parameterized = parameterize_circuit(original, SqrtISwapXEBOptions())
    resolved = cirq.resolve_parameters(parameterized, dict(theta=-np.pi / 4, zeta=0, chi=0, gamma=0, phi=0))
    expected_unitary = cirq.unitary(original)
    actual_unitary = cirq.unitary(resolved)
    np.testing.assert_allclose(actual_unitary, expected_unitary, atol=1e-13, rtol=0)
    np.testing.assert_allclose(actual_unitary.conj().T @ actual_unitary, np.eye(8), atol=1e-13, rtol=0)
    rng = np.random.default_rng(42)
    state = rng.normal(size=8) + 1j * rng.normal(size=8)
    state /= np.linalg.norm(state)
    np.testing.assert_allclose(actual_unitary @ state, expected_unitary @ state, atol=1e-13, rtol=0)
    assert np.sum(np.abs(actual_unitary @ state) ** 2) == pytest.approx(1.0, abs=1e-13)

def test_parameterize_empty_circuit_s0_13():
    original = cirq.Circuit()
    actual = parameterize_circuit(original, SqrtISwapXEBOptions())
    assert actual == cirq.Circuit()
    assert list(actual.all_operations()) == []
    assert original == cirq.Circuit()

@pytest.mark.parametrize('requested_depths', [None, [3], np.array([3, 1])], ids=['inferred', 'subset', 'array'])
def test_benchmark_weighted_lsq_variance_inner_join_and_argument_forwarding_s0_14(monkeypatch, requested_depths):
    probabilities = np.array([[0.52, 0.08, 0.17, 0.23], [0.11, 0.62, 0.21, 0.06], [0.04, 0.16, 0.3, 0.5], [0.25, 0.25, 0.25, 0.25]])
    fidelities = {1: np.array([0.1, 0.4, 0.9, 0.3]), 3: np.array([0.8, 0.3, 0.1, 0.7])}
    sampled_records = []
    simulated_records = []
    for depth in [3, 1]:
        for circuit_i, base_probabilities in enumerate(probabilities):
            pure_probabilities = np.roll(base_probabilities, depth + circuit_i)
            fidelity = fidelities[depth][circuit_i]
            sampled_probabilities = fidelity * pure_probabilities + (1 - fidelity) / 4
            sampled_records.append(dict(circuit_i=circuit_i, cycle_depth=depth, sampled_probs=sampled_probabilities))
            simulated_records.append(dict(circuit_i=circuit_i, cycle_depth=depth, pure_probs=pure_probabilities))
        sampled_records.append(dict(circuit_i=98, cycle_depth=depth, sampled_probs=np.array([1.0, 0.0, 0.0, 0.0])))
        simulated_records.append(dict(circuit_i=99, cycle_depth=depth, pure_probs=np.array([1.0, 0.0, 0.0, 0.0])))
    sampled = _indexed_frame(sampled_records)
    simulated = _indexed_frame(simulated_records[::-1])
    snapshot = sampled.copy(deep=True)
    circuits = [cirq.Circuit() for _ in range(4)]
    resolver = cirq.ParamResolver({'t': 0.31})
    pool = object()
    calls = []

    def simulate(*, circuits, cycle_depths, param_resolver, pool):
        calls.append(dict(circuits=circuits, cycle_depths=cycle_depths, param_resolver=param_resolver, pool=pool))
        return simulated[simulated.index.get_level_values('cycle_depth').isin(list(cycle_depths))]
    monkeypatch.setattr(f'{_MODULE}.simulate_2q_xeb_circuits', simulate)
    actual = benchmark_2q_xeb_fidelities(sampled, circuits, requested_depths, param_resolver=resolver, pool=pool)
    assert len(calls) == 1
    assert calls[0]['circuits'] is circuits
    assert calls[0]['param_resolver'] is resolver
    assert calls[0]['pool'] is pool
    expected_depths = [1, 3] if requested_depths is None else list(requested_depths)
    np.testing.assert_array_equal(np.asarray(calls[0]['cycle_depths']), np.asarray(expected_depths))
    assert set(actual.columns) == {'cycle_depth', 'fidelity', 'fidelity_variance'}
    assert actual['cycle_depth'].tolist() == sorted(expected_depths)
    contrasts = np.sum(probabilities ** 2, axis=1) - 0.25
    weights = contrasts ** 2
    expected_variance = _xeb_variance(probabilities)
    for row in actual.itertuples(index=False):
        expected_fidelity = np.dot(weights, fidelities[row.cycle_depth]) / weights.sum()
        assert abs(expected_fidelity - fidelities[row.cycle_depth].mean()) > 0.01
        assert row.fidelity == pytest.approx(expected_fidelity, abs=1e-13)
        assert row.fidelity_variance == pytest.approx(expected_variance, abs=1e-13)
    pd.testing.assert_frame_equal(sampled, snapshot)

def test_benchmark_rejects_empty_and_unavailable_cycle_depths_s0_15(monkeypatch):
    sampled = _indexed_frame([dict(circuit_i=0, cycle_depth=1, sampled_probs=np.array([0.4, 0.3, 0.2, 0.1]))])
    simulation_called = []

    def simulate(**kwargs):
        simulation_called.append(kwargs)
        raise AssertionError('simulation must not run for invalid depths')
    monkeypatch.setattr(f'{_MODULE}.simulate_2q_xeb_circuits', simulate)
    with pytest.raises(ValueError, match='cycle_depths.*non-empty'):
        benchmark_2q_xeb_fidelities(sampled, [], cycle_depths=[])
    with pytest.raises(ValueError, match='not available'):
        benchmark_2q_xeb_fidelities(sampled, [], cycle_depths=[2])
    assert simulation_called == []

def test_benchmark_groups_layers_and_pairs_without_cross_contamination_s0_16(monkeypatch):
    q0, q1, q2 = cirq.LineQubit.range(3)
    pairs = [(q0, q1), (q1, q2)]
    probabilities = np.array([[0.6, 0.1, 0.2, 0.1], [0.1, 0.2, 0.15, 0.55]])
    sampled_records = []
    simulated_records = []
    for layer_i in [0, 1]:
        for pair_i, pair in enumerate(pairs):
            for depth in [1, 2]:
                fidelity = 0.9 - 0.1 * layer_i - 0.2 * pair_i - 0.05 * depth
                for circuit_i, pure_probabilities in enumerate(probabilities):
                    sampled_records.append(dict(layer_i=layer_i, pair_i=pair_i, circuit_i=circuit_i, cycle_depth=depth, pair=pair, sampled_probs=fidelity * pure_probabilities + (1 - fidelity) / 4))
                    simulated_records.append(dict(layer_i=layer_i, pair_i=pair_i, circuit_i=circuit_i, cycle_depth=depth, pure_probs=pure_probabilities))
    sampled = pd.DataFrame.from_records(sampled_records).set_index(['layer_i', 'pair_i', 'circuit_i', 'cycle_depth'])
    simulated = pd.DataFrame.from_records(simulated_records).set_index(['layer_i', 'pair_i', 'circuit_i', 'cycle_depth'])
    monkeypatch.setattr(f'{_MODULE}.simulate_2q_xeb_circuits', lambda **kwargs: simulated)
    actual = benchmark_2q_xeb_fidelities(sampled, [])
    assert len(actual) == 8
    assert set(actual.columns) == {'layer_i', 'pair_i', 'cycle_depth', 'pair', 'fidelity', 'fidelity_variance'}
    assert set(zip(actual.layer_i, actual.pair_i, actual.cycle_depth)) == set(itertools.product([0, 1], [0, 1], [1, 2]))
    expected_variance = _xeb_variance(probabilities)
    for row in actual.itertuples(index=False):
        assert row.pair == pairs[row.pair_i]
        assert row.fidelity == pytest.approx(0.9 - 0.1 * row.layer_i - 0.2 * row.pair_i - 0.05 * row.cycle_depth, abs=1e-13)
        assert row.fidelity_variance == pytest.approx(expected_variance, abs=1e-13)

def test_benchmark_rejects_conflicting_pair_metadata_within_a_group_s0_17(monkeypatch):
    q0, q1, q2 = cirq.LineQubit.range(3)
    probabilities = np.array([0.6, 0.1, 0.2, 0.1])
    sampled_records = [dict(layer_i=0, pair_i=0, circuit_i=0, cycle_depth=1, pair=(q0, q1), sampled_probs=probabilities), dict(layer_i=0, pair_i=0, circuit_i=1, cycle_depth=1, pair=(q1, q2), sampled_probs=probabilities)]
    simulated_records = [dict(layer_i=0, pair_i=0, circuit_i=0, cycle_depth=1, pure_probs=probabilities), dict(layer_i=0, pair_i=0, circuit_i=1, cycle_depth=1, pure_probs=probabilities)]
    sampled = pd.DataFrame.from_records(sampled_records).set_index(['layer_i', 'pair_i', 'circuit_i', 'cycle_depth'])
    simulated = pd.DataFrame.from_records(simulated_records).set_index(['layer_i', 'pair_i', 'circuit_i', 'cycle_depth'])
    monkeypatch.setattr(f'{_MODULE}.simulate_2q_xeb_circuits', lambda **kwargs: simulated)
    with pytest.raises(AssertionError, match='multiple values for pair'):
        benchmark_2q_xeb_fidelities(sampled, [])

def test_characterize_phased_fsim_parameters_runs_objective_and_returns_result_s0_18(monkeypatch, capsys):
    pair = (cirq.LineQubit(0), cirq.LineQubit(1))
    sampled = pd.DataFrame({'pair': [pair, pair], 'cycle_depth': [1, 2]})
    circuits = [cirq.Circuit()]
    cycle_depths = [1, 2]
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=False, characterize_gamma=False, characterize_phi=False, theta_default=0.2, zeta_default=0.0, chi_default=0.0, gamma_default=0.0, phi_default=0.0)
    benchmark_calls = []
    minimize_calls = []

    def fake_benchmark(sampled_df, parameterized_circuits, requested_depths, param_resolver=None, pool=None):
        theta = float(param_resolver['theta'])
        benchmark_calls.append({'sampled_df': sampled_df, 'circuits': parameterized_circuits, 'cycle_depths': requested_depths, 'params': dict(param_resolver), 'pool': pool})
        return pd.DataFrame({'cycle_depth': [1, 2], 'fidelity': [0.6 + 0.1 * theta, 0.7 + 0.05 * theta]})

    def fake_minimize(fun, x0, options, method):
        minimize_calls.append({'x0': np.asarray(x0, dtype=float).copy(), 'options': options, 'method': method})
        initial_loss = fun(np.asarray(x0, dtype=float))
        candidate = np.asarray(x0, dtype=float) + 0.03
        candidate_loss = fun(candidate)
        assert candidate_loss < initial_loss
        return SimpleNamespace(x=candidate, fun=candidate_loss)
    monkeypatch.setattr(f'{_MODULE}.benchmark_2q_xeb_fidelities', fake_benchmark)
    monkeypatch.setattr(f'{_MODULE}.optimize', SimpleNamespace(minimize=fake_minimize))
    result = characterize_phased_fsim_parameters_with_xeb(sampled_df=sampled, parameterized_circuits=circuits, cycle_depths=cycle_depths, options=options, initial_simplex_step_size=0.04, xatol=1e-05, fatol=2e-05, verbose=True, pool=None)
    assert isinstance(result, XEBCharacterizationResult)
    assert set(result.optimization_results) == {pair}
    assert set(result.final_params) == {pair}
    assert result.final_params[pair]['theta'] == pytest.approx(0.23, abs=1e-15)
    assert result.optimization_results[pair].x.tolist() == pytest.approx([0.23], abs=1e-15)
    assert len(minimize_calls) == 1
    assert minimize_calls[0]['method'] == 'nelder-mead'
    assert minimize_calls[0]['x0'].tolist() == pytest.approx([0.2], abs=1e-15)
    np.testing.assert_allclose(minimize_calls[0]['options']['initial_simplex'], [[0.2], [0.24]], atol=1e-15, rtol=0)
    assert minimize_calls[0]['options']['xatol'] == 1e-05
    assert minimize_calls[0]['options']['fatol'] == 2e-05
    assert len(benchmark_calls) == 3
    assert all((call['sampled_df'] is sampled for call in benchmark_calls))
    assert all((call['circuits'] is circuits for call in benchmark_calls))
    assert all((call['cycle_depths'] == cycle_depths for call in benchmark_calls))
    assert benchmark_calls[-1]['params'] == {'theta': pytest.approx(0.23)}
    assert benchmark_calls[-1]['pool'] is None
    expected_final_fidelities = np.array([0.623, 0.7115])
    np.testing.assert_allclose(result.fidelities_df['fidelity'].to_numpy(), expected_final_fidelities, atol=1e-15, rtol=0)
    captured = capsys.readouterr()
    assert 'Simulating' in captured.out
    assert 'Loss:' in captured.out

def test_characterize_by_pair_uses_pool_map_and_combines_pair_results_s0_19(monkeypatch):
    q0, q1, q2 = cirq.LineQubit.range(3)
    pair_a = (q0, q1)
    pair_b = (q1, q2)
    sampled = pd.DataFrame({'pair': [pair_a, pair_a, pair_b, pair_b], 'cycle_depth': [1, 2, 1, 2]})
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=False, characterize_gamma=False, characterize_phi=False, theta_default=0.12, zeta_default=0.0, chi_default=0.0, gamma_default=0.0, phi_default=0.0)
    benchmark_calls = []

    def fake_benchmark(sampled_df, parameterized_circuits, requested_depths, param_resolver=None, pool=None):
        pair = sampled_df['pair'].iloc[0]
        benchmark_calls.append((pair, dict(param_resolver)))
        return pd.DataFrame({'pair': [pair], 'cycle_depth': [1], 'fidelity': [0.8 + 0.1 * float(param_resolver['theta'])]})

    def fake_minimize(fun, x0, options, method):
        loss = fun(np.asarray(x0, dtype=float))
        return SimpleNamespace(x=np.asarray(x0, dtype=float), fun=loss)

    class RecordingPool:

        def __init__(self):
            self.map_calls = []

        def map(self, function, values):
            values = list(values)
            self.map_calls.append((function, values))
            return [function(value) for value in values]
    pool = RecordingPool()
    monkeypatch.setattr(f'{_MODULE}.benchmark_2q_xeb_fidelities', fake_benchmark)
    monkeypatch.setattr(f'{_MODULE}.optimize', SimpleNamespace(minimize=fake_minimize))
    result = characterize_phased_fsim_parameters_with_xeb_by_pair(sampled_df=sampled, parameterized_circuits=[cirq.Circuit()], cycle_depths=[1, 2], options=options, initial_simplex_step_size=0.05, xatol=0.0001, fatol=0.0002, pool=pool)
    assert len(pool.map_calls) == 1
    mapped_function, mapped_values = pool.map_calls[0]
    assert callable(mapped_function)
    assert len(mapped_values) == 2
    assert {value['pair'].iloc[0] for value in mapped_values} == {pair_a, pair_b}
    assert set(result.final_params) == {pair_a, pair_b}
    assert result.final_params[pair_a] == {'theta': pytest.approx(0.12)}
    assert result.final_params[pair_b] == {'theta': pytest.approx(0.12)}
    assert set(result.optimization_results) == {pair_a, pair_b}
    assert len(result.fidelities_df) == 2
    assert set(result.fidelities_df['pair']) == {pair_a, pair_b}
    assert len(benchmark_calls) == 4

def test_exponential_decay_matches_exact_model_and_preserves_vectorization_s0_20():
    cycle_depths = np.arange(0, 7, dtype=float)
    a = 0.83
    layer_fid = 0.941
    actual = exponential_decay(cycle_depths, a, layer_fid)
    expected = a * layer_fid ** cycle_depths
    np.testing.assert_allclose(actual, expected, atol=1e-15, rtol=0)
    assert actual.shape == cycle_depths.shape
    assert actual[0] == pytest.approx(a, abs=1e-15)
    assert np.all(actual[1:] < actual[:-1])
    assert np.all((actual >= 0) & (actual <= 1))

@pytest.mark.parametrize('fidelities', [np.array([-0.1, 0.0, -0.3]), np.array([0.0, 0.4, 0.0])])
def test_fit_exponential_decay_returns_sentinel_for_zero_or_one_positive_value_s0_21(fidelities):
    depths = np.arange(len(fidelities), dtype=float)
    result = _fit_exponential_decay(depths, fidelities)
    assert result == (0, 0, np.inf, np.inf)

def test_fit_exponential_decay_recovers_parameters_from_exact_data_s0_22():
    depths = np.arange(1, 8, dtype=float)
    expected_a = 0.86
    expected_layer_fid = 0.935
    fidelities = exponential_decay(depths, expected_a, expected_layer_fid)
    fitted_a, fitted_layer_fid, a_std, layer_fid_std = _fit_exponential_decay(depths, fidelities)
    assert fitted_a == pytest.approx(expected_a, abs=1e-08)
    assert fitted_layer_fid == pytest.approx(expected_layer_fid, abs=1e-08)
    assert np.isfinite(a_std)
    assert np.isfinite(layer_fid_std)
    assert a_std >= 0
    assert layer_fid_std >= 0
    assert 0 <= fitted_a <= 1
    assert 0 <= fitted_layer_fid <= 1

def test_fit_exponential_decay_handles_nonpositive_outlier_with_valid_positive_data_s0_23():
    depths = np.arange(1, 7, dtype=float)
    positive_values = exponential_decay(depths, 0.78, 0.91)
    fidelities = positive_values.copy()
    fidelities[2] = 0.0
    fitted_a, fitted_layer_fid, a_std, layer_fid_std = _fit_exponential_decay(depths, fidelities)
    assert 0 <= fitted_a <= 1
    assert 0 <= fitted_layer_fid <= 1
    assert np.isfinite(fitted_a)
    assert np.isfinite(fitted_layer_fid)
    assert np.isfinite(a_std)
    assert np.isfinite(layer_fid_std)

def test_fit_exponential_decays_groups_pairs_and_propagates_variance_s0_24():
    q0, q1, q2 = cirq.LineQubit.range(3)
    pair_a = (q0, q1)
    pair_b = (q1, q2)
    depths = np.arange(1, 7, dtype=float)
    records_without_variance = []
    records_with_variance = []
    parameter_sets = {pair_a: (0.82, 0.93), pair_b: (0.74, 0.89)}
    for pair, (a, layer_fid) in parameter_sets.items():
        values = exponential_decay(depths, a, layer_fid)
        for depth, fidelity in zip(depths, values):
            records_without_variance.append({'pair': pair, 'cycle_depth': depth, 'fidelity': fidelity})
            records_with_variance.append({'pair': pair, 'cycle_depth': depth, 'fidelity': fidelity, 'fidelity_variance': 0.0004})
    without_variance = fit_exponential_decays(pd.DataFrame.from_records(records_without_variance))
    with_variance = fit_exponential_decays(pd.DataFrame.from_records(records_with_variance))
    assert without_variance.index.names == ['pair']
    assert with_variance.index.names == ['pair']
    assert set(without_variance.index) == {pair_a, pair_b}
    for pair, (expected_a, expected_layer_fid) in parameter_sets.items():
        row_without = without_variance.iloc[list(without_variance.index).index(pair)]
        row_with = with_variance.iloc[list(with_variance.index).index(pair)]
        assert row_without['a'] == pytest.approx(expected_a, abs=1e-08)
        assert row_without['layer_fid'] == pytest.approx(expected_layer_fid, abs=1e-08)
        np.testing.assert_array_equal(row_without['cycle_depths'], depths)
        np.testing.assert_allclose(row_without['fidelities'], exponential_decay(depths, expected_a, expected_layer_fid), atol=1e-08, rtol=0)
        assert np.isfinite(row_without['a_std'])
        assert np.isfinite(row_without['layer_fid_std'])
        assert row_with['a'] == pytest.approx(row_without['a'], abs=1e-10)
        assert row_with['layer_fid'] == pytest.approx(row_without['layer_fid'], abs=1e-10)
        assert row_with['a_std'] == pytest.approx(row_without['a_std'], abs=1e-12)
        assert row_with['layer_fid_std'] == pytest.approx(np.sqrt(row_without['layer_fid_std'] ** 2 + 0.0004), abs=1e-12)

def test_fit_exponential_decays_groups_layer_pair_metadata_s0_25():
    q0, q1, q2 = cirq.LineQubit.range(3)
    depths = np.arange(1, 6, dtype=float)
    records = []
    groups = [(0, 0, (q0, q1), 0.81, 0.92), (1, 1, (q1, q2), 0.76, 0.88)]
    for layer_i, pair_i, pair, a, layer_fid in groups:
        for depth, fidelity in zip(depths, exponential_decay(depths, a, layer_fid)):
            records.append({'layer_i': layer_i, 'pair_i': pair_i, 'pair': pair, 'cycle_depth': depth, 'fidelity': fidelity})
    fitted = fit_exponential_decays(pd.DataFrame.from_records(records))
    assert fitted.index.names == ['layer_i', 'pair_i', 'pair']
    assert len(fitted) == 2
    for layer_i, pair_i, pair, expected_a, expected_layer_fid in groups:
        matching = [row for index, row in fitted.iterrows() if index[0] == layer_i and index[1] == pair_i and (index[2] == pair)]
        assert len(matching) == 1
        row = matching[0]
        assert row['a'] == pytest.approx(expected_a, abs=1e-08)
        assert row['layer_fid'] == pytest.approx(expected_layer_fid, abs=1e-08)
        np.testing.assert_array_equal(row['cycle_depths'], depths)

# === Segment 1 ===
from types import SimpleNamespace
import cirq
import numpy as np
import pandas as pd
import pytest
import sympy
from cirq.experiments import xeb_fitting

@pytest.mark.parametrize('use_pool', [False, True], ids=['serial', 'pool'])
def test_characterize_phased_fsim_parameters_with_xeb_by_pair_groups_and_merges_s1_1(monkeypatch, use_pool):
    q0, q1, q2 = cirq.LineQubit.range(3)
    pair_a, pair_b = ((q0, q1), (q1, q2))
    sampled_df = pd.DataFrame({'circuit_i': [0, 1, 2], 'cycle_depth': [1, 3, 1], 'layer_i': [0, 0, 1], 'pair_i': [0, 1, 0], 'pair': [pair_a, pair_b, pair_a], 'sampled_probs': [np.array([0.1, 0.2, 0.3, 0.4]), np.array([0.4, 0.1, 0.2, 0.3]), np.array([0.2, 0.3, 0.1, 0.4])]}).set_index(['circuit_i', 'cycle_depth'])
    sampled_original = sampled_df.copy(deep=True)
    expected_groups = {pair_a: sampled_df.iloc[[0, 2]].copy(), pair_b: sampled_df.iloc[[1]].copy()}
    options = xeb_fitting.SqrtISwapXEBOptions()
    parameterized_circuits = [cirq.Circuit(options.get_parameterized_gate().on(q0, q1))]
    cycle_depths = [1, 3]
    final_params = {pair_a: {'theta': 0.11, 'phi': -0.07}, pair_b: {'theta': -0.23, 'phi': 0.19}}
    optimization_results = {pair_a: SimpleNamespace(x=np.array([0.11, -0.07]), fun=0.02, success=True), pair_b: SimpleNamespace(x=np.array([-0.23, 0.19]), fun=0.04, success=True)}
    fitted_frames = {pair_a: pd.DataFrame({'pair': [pair_a, pair_a], 'cycle_depth': [1, 3], 'fidelity': [0.96, 0.88]}), pair_b: pd.DataFrame({'pair': [pair_b], 'cycle_depth': [3], 'fidelity': [0.83]})}
    per_pair_results = {pair: xeb_fitting.XEBCharacterizationResult(optimization_results={pair: optimization_results[pair]}, final_params={pair: final_params[pair]}, fidelities_df=fitted_frames[pair]) for pair in (pair_a, pair_b)}
    constructor_calls = []
    group_calls = []

    def make_closure(**kwargs):
        constructor_calls.append(kwargs)

        def characterize_group(pair_df):
            pair = pair_df['pair'].iloc[0]
            pd.testing.assert_frame_equal(pair_df, expected_groups[pair])
            group_calls.append(pair)
            return per_pair_results[pair]
        return characterize_group

    class InlinePool:

        def __init__(self):
            self.map_calls = 0

        def map(self, function, iterable):
            self.map_calls += 1
            return [function(item) for item in iterable]
    monkeypatch.setattr(xeb_fitting, '_CharacterizePhasedFsimParametersWithXebClosure', make_closure)
    pool = InlinePool() if use_pool else None
    actual = xeb_fitting.characterize_phased_fsim_parameters_with_xeb_by_pair(sampled_df, parameterized_circuits, cycle_depths, options, initial_simplex_step_size=0.073, xatol=0.002, fatol=0.003, pool=pool)
    assert len(constructor_calls) == 1
    kwargs = constructor_calls[0]
    assert set(kwargs) == {'parameterized_circuits', 'cycle_depths', 'options', 'initial_simplex_step_size', 'xatol', 'fatol'}
    assert kwargs['parameterized_circuits'] is parameterized_circuits
    assert kwargs['cycle_depths'] is cycle_depths
    assert kwargs['options'] is options
    assert kwargs['initial_simplex_step_size'] == 0.073
    assert kwargs['xatol'] == 0.002
    assert kwargs['fatol'] == 0.003
    assert group_calls == [pair_a, pair_b]
    if use_pool:
        assert pool.map_calls == 1
    assert actual.final_params == final_params
    assert set(actual.optimization_results) == {pair_a, pair_b}
    for pair in (pair_a, pair_b):
        assert actual.optimization_results[pair] is optimization_results[pair]
    expected_fidelities = pd.concat([fitted_frames[pair_a], fitted_frames[pair_b]], ignore_index=True)
    pd.testing.assert_frame_equal(actual.fidelities_df.reset_index(drop=True), expected_fidelities)
    pd.testing.assert_frame_equal(sampled_df, sampled_original)

# === Segment 2 ===
from types import SimpleNamespace
import cirq
import numpy as np
import pandas as pd
import pytest
import cirq.experiments.xeb_fitting as xeb_fitting

@pytest.mark.parametrize('include_angles', [True, False], ids=['angles', 'no_angles'])
def test_before_and_after_characterization_outer_join_and_contexts_s2_1(monkeypatch, include_angles):
    q0, q1, q2 = cirq.LineQubit.range(3)
    pair_a, pair_b, pair_c = ((q0, q1), (q1, q2), (q0, q2))
    index_names = ['layer_i', 'pair_i', 'pair']
    fitted_before = pd.DataFrame({'a': [0.91, 0.88, 0.86], 'layer_fid': [0.96, 0.93, 0.9]}, index=pd.MultiIndex.from_tuples([(0, 0, pair_a), (1, 0, pair_a), (0, 1, pair_b)], names=index_names))
    fitted_after = pd.DataFrame({'a': [0.97, 0.95, 0.94], 'layer_fid': [0.99, 0.98, 0.97]}, index=pd.MultiIndex.from_tuples([(0, 0, pair_a), (1, 0, pair_a), (0, 2, pair_c)], names=index_names))

    def observations(fitted):
        return pd.concat([fitted.reset_index().assign(cycle_depth=depth, fidelity=lambda frame: frame['a'] * frame['layer_fid'] ** depth).drop(columns=['a', 'layer_fid']) for depth in (0, 1, 3, 5)], ignore_index=True)
    before = observations(fitted_before)
    after = observations(fitted_after)
    fit_calls = []

    def fake_fit_exponential_decays(frame):
        fit_calls.append(frame)
        if frame is before:
            return fitted_before
        assert frame is after
        return fitted_after
    monkeypatch.setattr(xeb_fitting, 'fit_exponential_decays', fake_fit_exponential_decays)
    final_params = {pair_a: {'theta': 0.37, 'phi': 0.29}, pair_b: {'theta': -0.22, 'phi': 0.18}, pair_c: {'theta': 0.13, 'phi': -0.31}}
    if not include_angles:
        final_params = {pair: {} for pair in final_params}
    characterization_result = SimpleNamespace(fidelities_df=after, final_params=final_params)
    actual = xeb_fitting.before_and_after_characterization(before, characterization_result)
    assert len(fit_calls) == 2
    assert fit_calls[0] is before
    assert fit_calls[1] is after
    expected = pd.DataFrame({'pair': [pair_a, pair_b, pair_c, pair_a], 'layer_i': [0, 0, 0, 1], 'pair_i': [0, 1, 2, 0], 'a_0': [0.91, 0.86, np.nan, 0.88], 'layer_fid_0': [0.96, 0.9, np.nan, 0.93], 'a_c': [0.97, np.nan, 0.94, 0.95], 'layer_fid_c': [0.99, np.nan, 0.97, 0.98], 'characterized_angles': [final_params[pair_a], final_params[pair_b], final_params[pair_c], final_params[pair_a]]}).set_index('pair')
    if include_angles:
        expected['theta'] = [0.37, -0.22, 0.13, 0.37]
        expected['phi'] = [0.29, 0.18, -0.31, 0.29]
    pd.testing.assert_frame_equal(actual.sort_values(['layer_i', 'pair_i']), expected, check_exact=True)

def test_parameterize_circuit_target_family_and_options_s2_2():
    q0, q1, q2 = cirq.LineQubit.range(3)
    family_op = (cirq.CZ ** 0.31).on(q0, q1)
    option_op = (cirq.ISWAP ** 0.5).on(q1, q2)
    predicate_calls = []

    class RecordingOptions(xeb_fitting.XEBPhasedFSimCharacterizationOptions):

        @staticmethod
        def should_parameterize(op):
            predicate_calls.append(op)
            return op == option_op
    angles = {'theta': 0.37, 'zeta': -0.21, 'chi': 0.19, 'gamma': -0.17, 'phi': 0.29}
    options = RecordingOptions(**{f'characterize_{name}': name == 'theta' for name in angles}, **{f'{name}_default': value for name, value in angles.items()})
    preparation = cirq.Moment([cirq.rx(0.23).on(q0), cirq.ry(-0.41).on(q1), cirq.rz(0.17).on(q2)])
    tail = cirq.Moment([cirq.CNOT.on(q0, q2), cirq.ry(0.11).on(q1)])
    original = cirq.Circuit(preparation, cirq.Moment([family_op]), cirq.Moment([option_op]), tail)
    original_copy = original.copy()
    actual = xeb_fitting.parameterize_circuit(original, options, target_gatefamily=cirq.GateFamily(cirq.CZPowGate))

    def expected_circuit(gate):
        return cirq.Circuit(preparation, cirq.Moment([gate.on(q0, q1)]), cirq.Moment([gate.on(q1, q2)]), tail)
    symbolic_gate = cirq.PhasedFSimGate(**{**angles, 'theta': xeb_fitting.THETA_SYMBOL})
    assert actual == expected_circuit(symbolic_gate)
    assert original == original_copy
    assert predicate_calls == [op for op in original.all_operations() if op != family_op]
    resolved = cirq.resolve_parameters(actual, {xeb_fitting.THETA_SYMBOL: angles['theta']})
    numeric_reference = expected_circuit(cirq.PhasedFSimGate(**angles))
    rng = np.random.default_rng(42)
    state = rng.normal(size=8) + 1j * rng.normal(size=8)
    state /= np.linalg.norm(state)
    actual_state = cirq.unitary(resolved) @ state
    expected_state = cirq.unitary(numeric_reference) @ state
    np.testing.assert_allclose(actual_state, expected_state, rtol=1e-12, atol=1e-12)
    assert np.linalg.norm(actual_state) == pytest.approx(1.0, abs=1e-12)

@pytest.mark.parametrize('nonfinite_field', ['fidelities', 'cycle_depths'])
def test_fit_exponential_decay_nonfinite_input_returns_failure_sentinel_s2_3(nonfinite_field):
    cycle_depths = np.arange(5, dtype=float)
    fidelities = 0.91 * 0.96 ** cycle_depths
    if nonfinite_field == 'fidelities':
        fidelities[2] = np.nan
    else:
        cycle_depths[2] = np.nan
        fidelities[2] = 0.0
    positives = fidelities > 0
    assert np.count_nonzero(positives) == 4
    assert np.isfinite(cycle_depths[positives]).all()
    assert np.isfinite(fidelities[positives]).all()
    actual = xeb_fitting._fit_exponential_decay(cycle_depths, fidelities)
    assert actual == (0, 0, np.inf, np.inf)

# === Segment 3 ===
import cirq
import numpy as np
import pandas as pd
import pytest
import sympy
from cirq import ops, protocols
from cirq.experiments import xeb_fitting as xf
from cirq.experiments.xeb_fitting import CHI_SYMBOL, GAMMA_SYMBOL, PHI_SYMBOL, THETA_SYMBOL, ZETA_SYMBOL, SqrtISwapXEBOptions, XEBCharacterizationOptions, XEBCharacterizationResult, XEBPhasedFSimCharacterizationOptions, _fit_exponential_decay, before_and_after_characterization, benchmark_2q_xeb_fidelities, characterize_phased_fsim_parameters_with_xeb, characterize_phased_fsim_parameters_with_xeb_by_pair, exponential_decay, fit_exponential_decays, parameterize_circuit, phased_fsim_angles_from_gate

def _complex_unitary(seed=42, d=4):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    q, r = np.linalg.qr(z)
    diagonal = np.diag(r)
    return q * (diagonal / np.abs(diagonal))

def _decay_frame(pair='ab', a=0.83, layer_fid=0.965, variance=None):
    depths = np.arange(1, 7)
    fidelities = exponential_decay(depths, a, layer_fid)
    result = pd.DataFrame({'pair': [pair] * len(depths), 'cycle_depth': depths, 'fidelity': fidelities})
    if variance is not None:
        result['fidelity_variance'] = variance
    return result

def test_qsc_noobs_r1_phased_fsim_lookup_paths_have_exact_angles_s3_1():
    assert phased_fsim_angles_from_gate(ops.SQRT_ISWAP) == {'theta_default': -np.pi / 4, 'zeta_default': 0.0, 'chi_default': 0.0, 'gamma_default': 0.0, 'phi_default': 0.0}
    assert phased_fsim_angles_from_gate(ops.SQRT_ISWAP_INV) == {'theta_default': np.pi / 4, 'zeta_default': 0.0, 'chi_default': 0.0, 'gamma_default': 0.0, 'phi_default': 0.0}
    fsim = ops.FSimGate(theta=0.37, phi=-0.73)
    assert phased_fsim_angles_from_gate(fsim) == {'theta_default': 0.37, 'zeta_default': 0.0, 'chi_default': 0.0, 'gamma_default': 0.0, 'phi_default': -0.73}
    phased = ops.PhasedFSimGate(theta=0.37, zeta=-0.11, chi=0.23, gamma=-0.31, phi=0.73)
    assert phased_fsim_angles_from_gate(phased) == {'theta_default': 0.37, 'zeta_default': -0.11, 'chi_default': 0.23, 'gamma_default': -0.31, 'phi_default': 0.73}

def test_qsc_noobs_r1_try_defaults_recovers_a_generic_complex_phased_unitary_s3_2():
    source = ops.PhasedFSimGate(theta=0.37, zeta=-0.19, chi=0.29, gamma=0.17, phi=-0.73)
    matrix_gate = cirq.MatrixGate(protocols.unitary(source))
    defaults = xf._try_defaults_from_unitary(matrix_gate)
    assert defaults is not None
    recovered = ops.PhasedFSimGate(theta=defaults['theta_default'], zeta=defaults['zeta_default'], chi=defaults['chi_default'], gamma=defaults['gamma_default'], phi=defaults['phi_default'])
    np.testing.assert_allclose(protocols.unitary(recovered), protocols.unitary(source), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_try_defaults_exercises_zero_sine_and_zero_cosine_paths_s3_3():
    zero_sine = ops.PhasedFSimGate(theta=0.0, zeta=0.19, chi=-0.29, gamma=0.17, phi=0.31)
    zero_sine_defaults = xf._try_defaults_from_unitary(cirq.MatrixGate(protocols.unitary(zero_sine)))
    assert zero_sine_defaults is not None
    zero_sine_recovered = ops.PhasedFSimGate(theta=zero_sine_defaults['theta_default'], zeta=zero_sine_defaults['zeta_default'], chi=zero_sine_defaults['chi_default'], gamma=zero_sine_defaults['gamma_default'], phi=zero_sine_defaults['phi_default'])
    np.testing.assert_allclose(protocols.unitary(zero_sine_recovered), protocols.unitary(zero_sine), rtol=1e-06, atol=1e-07)
    source = protocols.unitary(ops.PhasedFSimGate(theta=np.pi / 2, zeta=0.19, chi=-0.29, gamma=0.17, phi=0.31))
    source[1, 1] = 0
    source[2, 2] = 0
    source[1, 2] /= abs(source[1, 2])
    source[2, 1] /= abs(source[2, 1])
    zero_cosine_defaults = xf._try_defaults_from_unitary(cirq.MatrixGate(source))
    assert zero_cosine_defaults is not None
    zero_cosine_recovered = ops.PhasedFSimGate(theta=zero_cosine_defaults['theta_default'], zeta=zero_cosine_defaults['zeta_default'], chi=zero_cosine_defaults['chi_default'], gamma=zero_cosine_defaults['gamma_default'], phi=zero_cosine_defaults['phi_default'])
    np.testing.assert_allclose(protocols.unitary(zero_cosine_recovered), source, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_unknown_or_nonunitary_gates_raise_the_documented_error_s3_4():
    generic = cirq.MatrixGate(_complex_unitary(seed=42, d=4))
    with pytest.raises(ValueError, match='Unknown default angles'):
        phased_fsim_angles_from_gate(generic)
    assert xf._try_defaults_from_unitary(cirq.MeasurementGate(2)) is None
    with pytest.raises(ValueError, match='Unknown default angles'):
        phased_fsim_angles_from_gate(cirq.MeasurementGate(2))

def test_qsc_noobs_r1_options_iterators_defaults_and_simplex_are_quantitative_s3_5():
    options = XEBPhasedFSimCharacterizationOptions(theta_default=0.11, zeta_default=-0.12, chi_default=0.23, gamma_default=-0.34, phi_default=0.45)
    iterated = list(options._iter_angles())
    assert iterated == [(True, 0.11, THETA_SYMBOL), (True, -0.12, ZETA_SYMBOL), (True, 0.23, CHI_SYMBOL), (True, -0.34, GAMMA_SYMBOL), (True, 0.45, PHI_SYMBOL)]
    assert list(options._iter_angles_for_characterization()) == [(0.11, THETA_SYMBOL), (-0.12, ZETA_SYMBOL), (0.23, CHI_SYMBOL), (-0.34, GAMMA_SYMBOL), (0.45, PHI_SYMBOL)]
    assert options.defaults_set() is True
    simplex, names = options.get_initial_simplex_and_names(initial_simplex_step_size=0.073)
    np.testing.assert_allclose(simplex[0], [0.11, -0.12, 0.23, -0.34, 0.45], rtol=0, atol=1e-12)
    assert simplex.shape == (6, 5)
    assert names == ['theta', 'zeta', 'chi', 'gamma', 'phi']
    for i in range(5):
        expected = simplex[0].copy()
        expected[i] += 0.073
        np.testing.assert_allclose(simplex[i + 1], expected, rtol=0, atol=1e-12)
    json_dict = options._json_dict_()
    assert json_dict['theta_default'] == 0.11
    assert json_dict['zeta_default'] == -0.12
    assert json_dict['chi_default'] == 0.23
    assert json_dict['gamma_default'] == -0.34
    assert json_dict['phi_default'] == 0.45

def test_qsc_noobs_r1_options_parameterize_dispatch_and_factory_semantics_s3_6():
    q0, q1 = cirq.LineQubit.range(2)
    options = XEBPhasedFSimCharacterizationOptions()
    assert options.should_parameterize(ops.PhasedFSimGate(theta=0.37).on(q0, q1))
    assert options.should_parameterize(ops.FSimGate(theta=0.37, phi=0.73).on(q0, q1))
    assert options.should_parameterize(ops.ISWAP.on(q0, q1))
    assert not options.should_parameterize(cirq.CZ.on(q0, q1))
    sqrt_options = SqrtISwapXEBOptions()
    assert sqrt_options.theta_default == -np.pi / 4
    assert sqrt_options.zeta_default == 0.0
    assert sqrt_options.chi_default == 0.0
    assert sqrt_options.gamma_default == 0.0
    assert sqrt_options.phi_default == 0.0
    converted = options.with_defaults_from_gate(cirq.CZ, lambda _: {'theta_default': 0.1, 'zeta_default': 0.2, 'chi_default': 0.3, 'gamma_default': 0.4, 'phi_default': 0.5})
    assert converted.characterize_theta is True
    assert converted.theta_default == 0.1
    assert converted.zeta_default == 0.2
    assert converted.chi_default == 0.3
    assert converted.gamma_default == 0.4
    assert converted.phi_default == 0.5

def test_qsc_noobs_r1_parameterize_circuit_preserves_unmatched_operations_s3_7():
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(ops.FSimGate(theta=0.37, phi=0.73).on(q0, q1), cirq.CZ.on(q0, q1))
    options = XEBPhasedFSimCharacterizationOptions()
    parameterized = parameterize_circuit(circuit, options)
    assert isinstance(parameterized[0].operations[0].gate, ops.PhasedFSimGate)
    assert parameterized[0].operations[0].gate.theta == THETA_SYMBOL
    assert parameterized[0].operations[0].gate.zeta == ZETA_SYMBOL
    assert parameterized[0].operations[0].gate.chi == CHI_SYMBOL
    assert parameterized[0].operations[0].gate.gamma == GAMMA_SYMBOL
    assert parameterized[0].operations[0].gate.phi == PHI_SYMBOL
    assert parameterized[1].operations[0] == cirq.CZ.on(q0, q1)
    fixed_options = XEBPhasedFSimCharacterizationOptions(characterize_theta=False, characterize_zeta=False, characterize_chi=False, characterize_gamma=False, characterize_phi=False, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    targeted = parameterize_circuit(cirq.Circuit(cirq.CZ.on(q0, q1)), fixed_options, target_gatefamily=ops.GateFamily(cirq.CZ))
    assert isinstance(targeted[0].operations[0].gate, ops.PhasedFSimGate)
    assert targeted[0].operations[0].gate.theta == 0.1

def test_qsc_noobs_r1_benchmark_supports_pair_grouping_and_preserves_pair_s3_8():
    pure = np.array([[0.55, 0.25, 0.15, 0.05]])
    sampled = np.array([[0.5, 0.3, 0.1, 0.1]])
    index = pd.MultiIndex.from_tuples([(2, 7, 1)], names=['layer_i', 'pair_i', 'cycle_depth'])
    sampled_df = pd.DataFrame({'pair': [('q0', 'q1')], 'sampled_probs': list(sampled)}, index=index)
    simulated_df = pd.DataFrame({'pure_probs': list(pure)}, index=index)
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(xf, 'simulate_2q_xeb_circuits', lambda **_: simulated_df)
    try:
        result = benchmark_2q_xeb_fidelities(sampled_df, circuits=[cirq.Circuit()], cycle_depths=[1])
    finally:
        monkeypatch.undo()
    assert list(result['layer_i']) == [2]
    assert list(result['pair_i']) == [7]
    assert list(result['cycle_depth']) == [1]
    assert result['pair'].iloc[0] == ('q0', 'q1')

def test_qsc_noobs_r1_benchmark_rejects_invalid_depths_and_inconsistent_pairs_s3_9(monkeypatch):
    index = pd.Index([1], name='cycle_depth')
    sampled_df = pd.DataFrame({'sampled_probs': [np.array([0.25, 0.25, 0.25, 0.25])]}, index=index)
    with pytest.raises(ValueError, match='non-empty'):
        benchmark_2q_xeb_fidelities(sampled_df, circuits=[], cycle_depths=[])
    with pytest.raises(ValueError, match='not available'):
        benchmark_2q_xeb_fidelities(sampled_df, circuits=[], cycle_depths=[9])
    duplicate_index = pd.Index([1, 1], name='cycle_depth')
    inconsistent = pd.DataFrame({'pair': ['ab', 'cd'], 'sampled_probs': [np.array([0.5, 0.25, 0.15, 0.1]), np.array([0.45, 0.3, 0.15, 0.1])]}, index=duplicate_index)
    simulated = pd.DataFrame({'pure_probs': [np.array([0.55, 0.25, 0.15, 0.05]), np.array([0.5, 0.25, 0.15, 0.1])]}, index=duplicate_index)
    monkeypatch.setattr(xf, 'simulate_2q_xeb_circuits', lambda **_: simulated)
    with pytest.raises(AssertionError, match='multiple values'):
        benchmark_2q_xeb_fidelities(inconsistent, circuits=[], cycle_depths=[1])

def test_qsc_noobs_r1_exponential_fit_matches_a_known_decay_and_boundaries_s3_10():
    depths = np.arange(1, 7)
    expected_a = 0.83
    expected_layer_fid = 0.965
    fidelities = exponential_decay(depths, expected_a, expected_layer_fid)
    np.testing.assert_allclose(fidelities, expected_a * expected_layer_fid ** depths, rtol=1e-14, atol=1e-14)
    a, layer_fid, a_std, layer_fid_std = _fit_exponential_decay(depths, fidelities)
    np.testing.assert_allclose(a, expected_a, rtol=1e-05, atol=1e-07)
    np.testing.assert_allclose(layer_fid, expected_layer_fid, rtol=1e-05, atol=1e-07)
    assert np.isfinite(a_std)
    assert np.isfinite(layer_fid_std)
    assert _fit_exponential_decay(np.array([1, 2]), np.array([0.0, -0.1])) == (0, 0, np.inf, np.inf)
    assert _fit_exponential_decay(np.array([1, 2]), np.array([0.0, 0.5])) == (0, 0, np.inf, np.inf)

def test_qsc_noobs_r1_fit_exponential_decays_handles_variance_and_layer_groups_s3_11():
    depths = np.arange(1, 7)
    variance = np.full(len(depths), 2.5e-05)
    frame = _decay_frame(variance=variance)
    fitted = fit_exponential_decays(frame)
    assert list(fitted.index) == ['ab']
    row = fitted.iloc[0]
    np.testing.assert_array_equal(row['cycle_depths'], depths)
    np.testing.assert_allclose(row['fidelities'], frame['fidelity'].to_numpy())
    np.testing.assert_allclose(row['layer_fid_std'], np.sqrt(row['layer_fid_std'] ** 2), rtol=1e-12, atol=1e-12)
    layered = frame.assign(layer_i=2, pair_i=7)
    layered_fitted = fit_exponential_decays(layered)
    assert list(layered_fitted.index.names) == ['layer_i', 'pair_i', 'pair']
    assert layered_fitted.index.tolist() == [(2, 7, 'ab')]
    no_variance = fit_exponential_decays(frame.drop(columns='fidelity_variance'))
    assert list(no_variance.index) == ['ab']
    assert np.all(np.asarray(no_variance.iloc[0]['layer_fid_std']) >= 0)

def test_qsc_noobs_r1_before_and_after_characterization_stacks_angles_and_fits_s3_12():
    before = _decay_frame(pair='ab', a=0.78, layer_fid=0.94)
    after = _decay_frame(pair='ab', a=0.86, layer_fid=0.97)
    characterization = XEBCharacterizationResult(optimization_results={}, final_params={'ab': {'theta': 0.37, 'phi': -0.73}}, fidelities_df=after)
    result = before_and_after_characterization(before, characterization)
    assert list(result.index) == ['ab']
    assert result.loc['ab', 'characterized_angles'] == {'theta': 0.37, 'phi': -0.73}
    assert result.loc['ab', 'theta'] == 0.37
    assert result.loc['ab', 'phi'] == -0.73
    assert np.isfinite(result.loc['ab', 'a_0'])
    assert np.isfinite(result.loc['ab', 'a_c'])
    assert np.isfinite(result.loc['ab', 'layer_fid_0'])
    assert np.isfinite(result.loc['ab', 'layer_fid_c'])

# === Segment 4 ===
import cirq
import numpy as np
import pandas as pd
import pytest
from cirq.experiments import xeb_fitting as xf
from cirq.experiments.xeb_fitting import THETA_SYMBOL, XEBPhasedFSimCharacterizationOptions, benchmark_2q_xeb_fidelities, characterize_phased_fsim_parameters_with_xeb, characterize_phased_fsim_parameters_with_xeb_by_pair

def test_qsc_noobs_r1_options_reject_partial_defaults_and_missing_simplex_defaults_s4_1():
    unset = XEBPhasedFSimCharacterizationOptions()
    assert unset.defaults_set() is False
    with pytest.raises(ValueError) as exc_info:
        XEBPhasedFSimCharacterizationOptions(theta_default=0.1).defaults_set()
    for missing_angle in ('zeta', 'chi', 'gamma', 'phi'):
        assert missing_angle in str(exc_info.value)
    with pytest.raises(ValueError):
        unset.get_initial_simplex_and_names(0.1)
    partially_parameterized = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=False, characterize_gamma=False, characterize_phi=False, theta_default=0.17, zeta_default=-0.21, chi_default=0.31, gamma_default=-0.41, phi_default=0.51)
    gate = partially_parameterized.get_parameterized_gate()
    assert gate.theta == THETA_SYMBOL
    np.testing.assert_allclose(np.asarray([gate.zeta, gate.chi, gate.gamma, gate.phi], dtype=float), [-0.21, 0.31, -0.41, 0.51], rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r1_benchmark_uses_exact_complex_probability_statistics_s4_2(monkeypatch):
    pure = np.array([[0.55, 0.25, 0.15, 0.05], [0.1, 0.2, 0.3, 0.4]])
    sampled = np.array([[0.5, 0.3, 0.1, 0.1], [0.05, 0.2, 0.35, 0.4]])
    index = pd.Index([1, 2], name='cycle_depth')
    sampled_df = pd.DataFrame({'sampled_probs': list(sampled)}, index=index)
    simulated_df = pd.DataFrame({'pure_probs': list(pure)}, index=index)

    def fake_simulate(**kwargs):
        assert list(kwargs['cycle_depths']) == [1, 2]
        return simulated_df
    monkeypatch.setattr(xf, 'simulate_2q_xeb_circuits', fake_simulate)
    result = benchmark_2q_xeb_fidelities(sampled_df, circuits=[cirq.Circuit()], cycle_depths=[1, 2])
    e_u = np.sum(pure ** 2, axis=1)
    u_u = np.sum(pure, axis=1) / 4
    m_u = np.sum(pure * sampled, axis=1)
    var_m_u = np.sum(pure ** 3 * (1 - pure), axis=1)
    x = e_u - u_u
    y = m_u - u_u
    expected_fidelity = y / x
    expected_variance = var_m_u / x ** 2
    actual = result.sort_values('cycle_depth')
    np.testing.assert_array_equal(actual['cycle_depth'].to_numpy(), [1, 2])
    np.testing.assert_allclose(actual['fidelity'].to_numpy(), expected_fidelity, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(actual['fidelity_variance'].to_numpy(), expected_variance, rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r1_characterization_returns_optimized_parameters_s4_3(monkeypatch):
    target = 0.23

    def fake_benchmark(sampled_df, circuits, cycle_depths=None, param_resolver=None, **_):
        pair = sampled_df['pair'].iloc[0]
        theta = float(param_resolver['theta'])
        return pd.DataFrame({'pair': [pair], 'cycle_depth': [1], 'fidelity': [1.0 - (theta - target) ** 2], 'fidelity_variance': [0.0]})
    monkeypatch.setattr(xf, 'benchmark_2q_xeb_fidelities', fake_benchmark)
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=False, characterize_gamma=False, characterize_phi=False, theta_default=0.1, zeta_default=0.0, chi_default=0.0, gamma_default=0.0, phi_default=0.0)
    sampled_df = pd.DataFrame({'pair': ['ab']})
    result = characterize_phased_fsim_parameters_with_xeb(sampled_df=sampled_df, parameterized_circuits=[], cycle_depths=[1], options=options, initial_simplex_step_size=0.05, xatol=1e-08, fatol=1e-08, verbose=False)
    assert set(result.optimization_results) == {'ab'}
    assert set(result.final_params) == {'ab'}
    assert result.final_params['ab']['theta'] == pytest.approx(target, abs=0.001)
    np.testing.assert_allclose(result.optimization_results['ab'].x, [target], rtol=0, atol=0.001)
    assert list(result.fidelities_df['pair']) == ['ab']
    np.testing.assert_allclose(result.fidelities_df['fidelity'].to_numpy(), [1.0], rtol=0, atol=1e-06)

def test_qsc_noobs_r1_characterization_by_pair_runs_each_pair_and_concats_results_s4_4(monkeypatch):
    target = 0.23

    def fake_benchmark(sampled_df, circuits, cycle_depths=None, param_resolver=None, **_):
        pair = sampled_df['pair'].iloc[0]
        theta = float(param_resolver['theta'])
        return pd.DataFrame({'pair': [pair], 'cycle_depth': [1], 'fidelity': [1.0 - (theta - target) ** 2], 'fidelity_variance': [0.0]})
    monkeypatch.setattr(xf, 'benchmark_2q_xeb_fidelities', fake_benchmark)
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=False, characterize_gamma=False, characterize_phi=False, theta_default=0.1, zeta_default=0.0, chi_default=0.0, gamma_default=0.0, phi_default=0.0)
    sampled_df = pd.DataFrame({'pair': ['ab', 'cd']})
    result = characterize_phased_fsim_parameters_with_xeb_by_pair(sampled_df=sampled_df, parameterized_circuits=[], cycle_depths=[1], options=options, initial_simplex_step_size=0.05, xatol=1e-08, fatol=1e-08)
    assert set(result.optimization_results) == {'ab', 'cd'}
    assert set(result.final_params) == {'ab', 'cd'}
    assert sorted(result.fidelities_df['pair']) == ['ab', 'cd']
    for pair in ('ab', 'cd'):
        assert result.final_params[pair]['theta'] == pytest.approx(target, abs=0.001)
        np.testing.assert_allclose(result.optimization_results[pair].x, [target], rtol=0, atol=0.001)
    np.testing.assert_allclose(result.fidelities_df['fidelity'].to_numpy(), [1.0, 1.0], rtol=0, atol=1e-06)

# === Segment 5 ===
import dataclasses
import itertools
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import cirq
import numpy as np
import pandas as pd
import pytest
import sympy
from scipy.linalg import expm
from scipy.optimize import OptimizeResult, minimize_scalar
import cirq.experiments.xeb_fitting as xf
_ANGLE_NAMES = ('theta', 'zeta', 'chi', 'gamma', 'phi')
_ANGLES = dict(theta=0.37, zeta=-0.29, chi=0.43, gamma=0.13, phi=-0.61)

def _qsc_reference_phased_fsim(theta, zeta, chi, gamma, phi):
    c, s = (np.cos(theta), np.sin(theta))
    return np.array([[1, 0, 0, 0], [0, np.exp(-1j * (gamma + zeta)) * c, -1j * np.exp(-1j * (gamma - chi)) * s, 0], [0, -1j * np.exp(-1j * (gamma + chi)) * s, np.exp(-1j * (gamma - zeta)) * c, 0], [0, 0, 0, np.exp(-1j * (2 * gamma + phi))]], dtype=complex)

def _qsc_default_kwargs(angles):
    return {f'{name}_default': angles[name] for name in _ANGLE_NAMES}

def _qsc_xeb_oracle(pure_probs, sampled_probs):
    p = np.asarray(pure_probs, dtype=float)
    q = np.asarray(sampled_probs, dtype=float)
    x = np.sum(p * p, axis=1) - np.sum(p, axis=1) / 4
    y = np.sum(p * q, axis=1) - np.sum(p, axis=1) / 4
    denominator = np.dot(x, x)
    variance_per_circuit = np.sum(p ** 3 * (1 - p), axis=1)
    return (np.dot(x, y) / denominator, np.dot(x * x, variance_per_circuit) / denominator ** 2)

@pytest.mark.parametrize('gate, expected', [(cirq.SQRT_ISWAP, dict(theta=-np.pi / 4, zeta=0.0, chi=0.0, gamma=0.0, phi=0.0)), (cirq.SQRT_ISWAP_INV, dict(theta=np.pi / 4, zeta=0.0, chi=0.0, gamma=0.0, phi=0.0)), (cirq.FSimGate(theta=0.37, phi=-0.61), dict(theta=0.37, zeta=0.0, chi=0.0, gamma=0.0, phi=-0.61)), (cirq.FSimGate(theta=sympy.Symbol('t'), phi=sympy.Symbol('p') + 0.2), dict(theta=sympy.Symbol('t'), zeta=0.0, chi=0.0, gamma=0.0, phi=sympy.Symbol('p') + 0.2)), (cirq.PhasedFSimGate(**_ANGLES), _ANGLES), (cirq.PhasedFSimGate(**{name: sympy.Symbol(name) for name in _ANGLE_NAMES}), {name: sympy.Symbol(name) for name in _ANGLE_NAMES})])
def test_qsc_noobs_r2_known_gate_angle_table_s5_1(gate, expected):
    actual = xf.phased_fsim_angles_from_gate(gate)
    assert actual == _qsc_default_kwargs(expected)
    if not cirq.is_parameterized(gate):
        np.testing.assert_allclose(cirq.unitary(gate), _qsc_reference_phased_fsim(**expected), rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('transformation', ['identity', 'adjoint', 'qubit_swap'])
def test_qsc_noobs_r2_matrix_angle_recovery_and_covariance_s5_2(transformation):
    reference = _qsc_reference_phased_fsim(**_ANGLES)
    expected = dict(_ANGLES)
    swap = np.eye(4)[[0, 2, 1, 3]]
    if transformation == 'adjoint':
        reference = reference.conj().T
        for name in ('theta', 'zeta', 'gamma', 'phi'):
            expected[name] *= -1
    elif transformation == 'qubit_swap':
        reference = swap @ reference @ swap
        expected['zeta'] *= -1
        expected['chi'] *= -1
    gate = cirq.MatrixGate(reference)
    recovered = xf._try_defaults_from_unitary(gate)
    public_recovered = xf.phased_fsim_angles_from_gate(gate)
    assert set(recovered) == {f'{name}_default' for name in _ANGLE_NAMES}
    for name in _ANGLE_NAMES:
        np.testing.assert_allclose(recovered[f'{name}_default'], expected[name], rtol=1e-06, atol=1e-07)
        np.testing.assert_allclose(public_recovered[f'{name}_default'], expected[name], rtol=1e-06, atol=1e-07)
    rebuilt = cirq.PhasedFSimGate(**{name: recovered[f'{name}_default'] for name in _ANGLE_NAMES})
    actual = cirq.unitary(rebuilt)
    np.testing.assert_allclose(actual, reference, rtol=1e-06, atol=1e-07)
    rng = np.random.default_rng(42)
    a = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    rho = a @ a.conj().T
    rho /= np.trace(rho)
    actual_rho = actual @ rho @ actual.conj().T
    expected_rho = reference @ rho @ reference.conj().T
    np.testing.assert_allclose(actual_rho, expected_rho, rtol=1e-06, atol=1e-07)
    y = np.array([[0, -1j], [1j, 0]])
    observable = np.kron(np.eye(2), y)
    np.testing.assert_allclose(np.trace(observable @ actual_rho), np.trace(observable @ expected_rho), rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('theta', [0.0, np.pi / 2, -np.pi / 2])
def test_qsc_noobs_r2_exact_zero_blocks_have_reconstructible_defaults_s5_3(theta):
    angles = dict(_ANGLES, theta=theta)
    reference = _qsc_reference_phased_fsim(**angles)
    expected = dict(angles)
    if theta == 0:
        reference[1, 2] = reference[2, 1] = 0
        expected['chi'] = 0.0
    else:
        reference[1, 1] = reference[2, 2] = 0
        expected['zeta'] = 0.0
    recovered = xf.phased_fsim_angles_from_gate(cirq.MatrixGate(reference))
    assert set(recovered) == set(_qsc_default_kwargs(expected))
    for name in _ANGLE_NAMES:
        np.testing.assert_allclose(recovered[f'{name}_default'], expected[name], rtol=1e-06, atol=1e-07)
    rebuilt = cirq.PhasedFSimGate(**{name: recovered[f'{name}_default'] for name in _ANGLE_NAMES})
    np.testing.assert_allclose(cirq.unitary(rebuilt), reference, rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('kind', ['identity', 'diagonal'])
def test_qsc_noobs_r2_diagonal_matrix_angle_defaults_s5_4(kind):
    angles = dict(_ANGLES, theta=0.0, chi=0.0)
    if kind == 'identity':
        angles = dict.fromkeys(_ANGLE_NAMES, 0.0)
    reference = _qsc_reference_phased_fsim(**angles)
    result = xf.phased_fsim_angles_from_gate(cirq.MatrixGate(reference))
    assert set(result) == set(_qsc_default_kwargs(angles))
    np.testing.assert_allclose([result[f'{name}_default'] for name in _ANGLE_NAMES], [angles[name] for name in _ANGLE_NAMES], rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('kind', ['generic_unitary', 'cnot', 'global_phase', 'channel'])
def test_qsc_noobs_r2_unknown_gate_defaults_are_rejected_s5_5(kind):
    if kind == 'generic_unitary':
        rng = np.random.default_rng(42)
        z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
        q, r = np.linalg.qr(z)
        phases = np.diag(r) / np.abs(np.diag(r))
        gate = cirq.MatrixGate(q * phases)
    elif kind == 'cnot':
        gate = cirq.CNOT
    elif kind == 'global_phase':
        gate = cirq.MatrixGate(np.exp(0.23j) * _qsc_reference_phased_fsim(**_ANGLES))
    else:
        gate = cirq.depolarize(0.17, n_qubits=2)
    assert xf._try_defaults_from_unitary(gate) is None
    with pytest.raises(ValueError, match='Unknown default angles'):
        xf.phased_fsim_angles_from_gate(gate)

@pytest.mark.parametrize('missing_name', _ANGLE_NAMES)
def test_qsc_noobs_r2_missing_defaults_and_inactive_missing_defaults_s5_6(missing_name):
    defaults = _qsc_default_kwargs(_ANGLES)
    defaults[f'{missing_name}_default'] = None
    options = xf.XEBPhasedFSimCharacterizationOptions(**defaults)
    with pytest.raises(ValueError) as exc:
        options.defaults_set()
    assert str(exc.value) == f"Some angles are set, but values for ['{missing_name}'] are not."
    with pytest.raises(ValueError, match=f'^{missing_name}_default was not set\\.$'):
        options.get_initial_simplex_and_names()
    inactive = dataclasses.replace(options, **{f'characterize_{missing_name}': False})
    with pytest.raises(ValueError, match=missing_name):
        inactive.defaults_set()
    simplex, names = inactive.get_initial_simplex_and_names()
    assert names == [name for name in _ANGLE_NAMES if name != missing_name]
    np.testing.assert_allclose(simplex[0], [_ANGLES[name] for name in names], rtol=0, atol=0)

def test_qsc_noobs_r2_defaults_copy_callback_factory_and_json_s5_7():
    unset = xf.XEBPhasedFSimCharacterizationOptions(characterize_theta=False, characterize_zeta=True, characterize_chi=False, characterize_gamma=True, characterize_phi=False)
    original = dataclasses.asdict(unset)
    assert unset.defaults_set() is False
    gate = cirq.PhasedFSimGate(**_ANGLES)
    inferred = unset.with_defaults_from_gate(gate)
    expected = {**original, **_qsc_default_kwargs(_ANGLES)}
    assert dataclasses.asdict(inferred) == expected
    assert dataclasses.asdict(unset) == original
    assert inferred._json_dict_() == expected
    assert cirq.read_json(json_text=cirq.to_json(inferred)) == inferred
    callback_calls = []

    def custom_angles(actual_gate):
        callback_calls.append(actual_gate)
        return _qsc_default_kwargs({name: -value for name, value in _ANGLES.items()})
    custom = inferred.with_defaults_from_gate(cirq.CNOT, custom_angles)
    assert callback_calls == [cirq.CNOT]
    assert dataclasses.asdict(custom) == {**expected, **_qsc_default_kwargs({name: -value for name, value in _ANGLES.items()})}
    assert dataclasses.asdict(inferred) == expected
    sqrt_options = xf.SqrtISwapXEBOptions(characterize_theta=False, characterize_chi=False, **_qsc_default_kwargs(_ANGLES))
    assert dataclasses.asdict(sqrt_options) == {**{f'characterize_{name}': name not in ('theta', 'chi') for name in _ANGLE_NAMES}, **_qsc_default_kwargs(dict(theta=-np.pi / 4, zeta=0.0, chi=0.0, gamma=0.0, phi=0.0))}
    zero_defaults = xf.XEBPhasedFSimCharacterizationOptions(**_qsc_default_kwargs(dict.fromkeys(_ANGLE_NAMES, 0.0)))
    assert zero_defaults.defaults_set() is True

@pytest.mark.parametrize('gate, expected', [(cirq.PhasedFSimGate(**_ANGLES), True), (cirq.FSimGate(theta=0.37, phi=-0.61), True), (cirq.ISWAP ** 0.37, True), (cirq.CZ, False), (cirq.CNOT, False), (cirq.MatrixGate(_qsc_reference_phased_fsim(**_ANGLES)), False), (cirq.rx(0.37), False), (cirq.MeasurementGate(2), False)])
def test_qsc_noobs_r2_parameterization_gate_selection_s5_8(gate, expected):
    qubits = cirq.LineQubit.range(cirq.num_qubits(gate))
    assert xf.XEBPhasedFSimCharacterizationOptions.should_parameterize(gate.on(*qubits)) is expected

@pytest.mark.parametrize('include_cz_family', [False, True])
def test_qsc_noobs_r2_parameterized_circuit_preserves_order_and_physics_s5_9(include_cz_family):
    q0, q1 = cirq.LineQubit.range(2)
    options = xf.XEBPhasedFSimCharacterizationOptions(characterize_zeta=False, characterize_gamma=False, **_qsc_default_kwargs(_ANGLES))
    circuit = cirq.Circuit(cirq.Moment([cirq.rx(0.37)(q0), cirq.ry(0.73)(q1)]), cirq.Moment([cirq.FSimGate(theta=0.21, phi=-0.17).on(q1, q0)]), cirq.Moment(), cirq.Moment([cirq.rz(-0.23)(q0), cirq.rx(0.41)(q1)]), cirq.Moment([cirq.CZ(q0, q1)]), cirq.Moment([cirq.SQRT_ISWAP(q0, q1)]), cirq.Moment([cirq.CNOT(q1, q0)]), cirq.Moment([cirq.PhasedFSimGate(**_ANGLES).on(q0, q1)]))
    original = circuit.copy()
    family = cirq.GateFamily(cirq.CZ) if include_cz_family else None
    parameterized = xf.parameterize_circuit(circuit, options, family)
    replacement = options.get_parameterized_gate()
    expected_moments = [circuit[0], cirq.Moment([replacement.on(q1, q0)]), circuit[2], circuit[3], cirq.Moment([replacement.on(q0, q1)]) if include_cz_family else circuit[4], cirq.Moment([replacement.on(q0, q1)]), circuit[6], cirq.Moment([replacement.on(q0, q1)])]
    assert list(parameterized) == expected_moments
    assert circuit == original
    resolved = cirq.resolve_parameters(parameterized, _ANGLES)
    actual = resolved.unitary(qubit_order=[q0, q1])
    x = np.array([[0, 1], [1, 0]], dtype=complex)
    y = np.array([[0, -1j], [1j, 0]])
    z = np.diag([1, -1])
    swap = np.eye(4)[[0, 2, 1, 3]]
    cnot = np.eye(4)[[0, 1, 3, 2]]
    fsim = _qsc_reference_phased_fsim(**_ANGLES)
    local0 = np.kron(expm(-0.5j * 0.37 * x), expm(-0.5j * 0.73 * y))
    local1 = np.kron(expm(-0.5j * -0.23 * z), expm(-0.5j * 0.41 * x))
    middle = fsim if include_cz_family else np.diag([1, 1, 1, -1])
    reference = fsim @ (swap @ cnot @ swap) @ fsim @ middle @ local1 @ (swap @ fsim @ swap) @ local0
    np.testing.assert_allclose(abs(np.trace(reference.conj().T @ actual)) / 4, 1.0, rtol=1e-06, atol=1e-07)
    paulis = [np.kron(np.eye(2), y), np.kron(x, y), np.kron(y, y), np.kron(z, x)]
    for p, q in itertools.product(paulis, repeat=2):
        np.testing.assert_allclose(np.trace(actual.conj().T @ p @ actual @ q).real / 4, np.trace(reference.conj().T @ p @ reference @ q).real / 4, rtol=1e-06, atol=1e-07)

@pytest.mark.parametrize('requested_depths', [None, [7, 1]])
def test_qsc_noobs_r2_xeb_weighted_regression_grouping_and_join_s5_10(monkeypatch, requested_depths):
    qubits = cirq.LineQubit.range(3)
    groups = [(2, 0, (qubits[0], qubits[1])), (2, 1, (qubits[1], qubits[2])), (5, 0, (qubits[2], qubits[0]))]
    base_probs = np.array([[0.52, 0.23, 0.17, 0.08], [0.09, 0.34, 0.46, 0.11], [0.18, 0.07, 0.21, 0.54]])
    pure_lookup = {(i, depth): np.roll(base_probs[i], depth % 4) for i in range(3) for depth in (1, 3, 7)}
    simulated = pd.DataFrame([dict(circuit_i=i, cycle_depth=depth, pure_probs=p) for (i, depth), p in pure_lookup.items()]).set_index(['circuit_i', 'cycle_depth'])
    records = []
    oracle_inputs = {}
    for g, (layer_i, pair_i, pair) in enumerate(groups):
        for depth in (1, 3, 7):
            ps, qs = ([], [])
            for i in range(3):
                p = pure_lookup[i, depth]
                fidelity = 0.19 + 0.13 * g + 0.07 * i + 0.013 * depth
                q = fidelity * p + (1 - fidelity) / 4
                q = q + 0.006 * np.array([1, -2, 0, 1])
                records.append(dict(circuit_i=i, cycle_depth=depth, sampled_probs=q, layer_i=layer_i, pair_i=pair_i, pair=pair))
                ps.append(p)
                qs.append(q)
            oracle_inputs[layer_i, pair_i, depth] = (pair, ps, qs)
    sampled = pd.DataFrame(records).set_index(['circuit_i', 'cycle_depth']).sample(frac=1, random_state=42)
    original = sampled.copy(deep=True)
    circuits = [cirq.Circuit() for _ in range(3)]
    resolver = {'theta': 0.37}
    pool_token = object()
    calls = []

    def fake_simulate(*, circuits, cycle_depths, param_resolver, pool):
        calls.append((circuits, list(cycle_depths), param_resolver, pool))
        selected = simulated[simulated.index.get_level_values('cycle_depth').isin(cycle_depths)]
        return selected.sample(frac=1, random_state=17)
    monkeypatch.setattr(xf, 'simulate_2q_xeb_circuits', fake_simulate)
    result = xf.benchmark_2q_xeb_fidelities(sampled, circuits, cycle_depths=requested_depths, param_resolver=resolver, pool=pool_token)
    expected_depths = [1, 3, 7] if requested_depths is None else requested_depths
    assert len(calls) == 1
    assert calls[0][0] is circuits
    assert calls[0][1] == expected_depths
    assert calls[0][2] is resolver
    assert calls[0][3] is pool_token
    assert set(result.columns) == {'layer_i', 'pair_i', 'cycle_depth', 'fidelity', 'fidelity_variance', 'pair'}
    indexed = result.set_index(['layer_i', 'pair_i', 'cycle_depth'])
    expected_keys = {key for key in oracle_inputs if key[2] in expected_depths}
    assert set(indexed.index) == expected_keys
    for key, row in indexed.iterrows():
        pair, ps, qs = oracle_inputs[key]
        fidelity, variance = _qsc_xeb_oracle(ps, qs)
        assert row['pair'] == pair
        np.testing.assert_allclose([row['fidelity'], row['fidelity_variance']], [fidelity, variance], rtol=1e-12, atol=1e-12)
    pd.testing.assert_frame_equal(sampled, original)

@pytest.mark.parametrize('with_pair', [False, True])
def test_qsc_noobs_r2_xeb_unlayered_metadata_and_exact_mixture_s5_11(monkeypatch, with_pair):
    pair = tuple(cirq.LineQubit.range(2))
    ps = np.array([[0.51, 0.27, 0.13, 0.09], [0.12, 0.18, 0.41, 0.29]])
    index = pd.MultiIndex.from_product([[0, 1], [1, 3]], names=['circuit_i', 'cycle_depth'])
    pure = [ps[i] for i, _ in index]
    fidelities = {1: 0.27, 3: 0.83}
    sampled = pd.DataFrame({'sampled_probs': [fidelities[depth] * ps[i] + (1 - fidelities[depth]) / 4 for i, depth in index]}, index=index)
    if with_pair:
        sampled['pair'] = [pair] * len(sampled)
    simulated = pd.DataFrame({'pure_probs': pure}, index=index)
    monkeypatch.setattr(xf, 'simulate_2q_xeb_circuits', lambda **kwargs: simulated)
    result = xf.benchmark_2q_xeb_fidelities(sampled, [cirq.Circuit()] * 2)
    assert set(result.columns) == ({'cycle_depth', 'fidelity', 'fidelity_variance', 'pair'} if with_pair else {'cycle_depth', 'fidelity', 'fidelity_variance'})
    assert result['cycle_depth'].tolist() == [1, 3]
    for _, row in result.iterrows():
        depth = row['cycle_depth']
        expected_q = fidelities[depth] * ps + (1 - fidelities[depth]) / 4
        _, variance = _qsc_xeb_oracle(ps, expected_q)
        np.testing.assert_allclose([row['fidelity'], row['fidelity_variance']], [fidelities[depth], variance], rtol=1e-12, atol=1e-12)
        if with_pair:
            assert row['pair'] == pair

@pytest.mark.parametrize('depths, message', [([], 'non-empty array_like'), ([1, 4], 'not available')])
def test_qsc_noobs_r2_xeb_invalid_depths_fail_before_simulation_s5_12(monkeypatch, depths, message):
    sampled = pd.DataFrame({'sampled_probs': [np.array([0.4, 0.3, 0.2, 0.1])]}, index=pd.MultiIndex.from_tuples([(0, 1)], names=['circuit_i', 'cycle_depth']))

    def unexpected_simulation(**kwargs):
        pytest.fail('Invalid cycle depths must be rejected before simulation.')
    monkeypatch.setattr(xf, 'simulate_2q_xeb_circuits', unexpected_simulation)
    with pytest.raises(ValueError, match=message):
        xf.benchmark_2q_xeb_fidelities(sampled, [cirq.Circuit()], cycle_depths=depths)

def test_qsc_noobs_r2_xeb_inconsistent_pair_metadata_is_rejected_s5_13(monkeypatch):
    q0, q1, q2 = cirq.LineQubit.range(3)
    index = pd.MultiIndex.from_tuples([(0, 1), (1, 1)], names=['circuit_i', 'cycle_depth'])
    probs = [np.array([0.4, 0.3, 0.2, 0.1]), np.array([0.1, 0.2, 0.3, 0.4])]
    sampled = pd.DataFrame({'sampled_probs': probs, 'pair': [(q0, q1), (q1, q2)]}, index=index)
    simulated = pd.DataFrame({'pure_probs': probs}, index=index)
    monkeypatch.setattr(xf, 'simulate_2q_xeb_circuits', lambda **kwargs: simulated)
    with pytest.raises(AssertionError, match='multiple values for pair were grouped together'):
        xf.benchmark_2q_xeb_fidelities(sampled, [cirq.Circuit()] * 2)

def test_qsc_noobs_r2_xeb_real_simulator_matches_complex_matrix_oracle_s5_14():
    rng = np.random.default_rng(42)
    q0, q1 = cirq.LineQubit.range(2)
    pair = (q0, q1)
    fsim_matrix = _qsc_reference_phased_fsim(**_ANGLES)
    symbolic_gate = cirq.PhasedFSimGate(**{**_ANGLES, 'theta': xf.THETA_SYMBOL, 'chi': xf.CHI_SYMBOL})
    swap = np.eye(4)[[0, 2, 1, 3]]
    circuits = []
    records = []
    expected_inputs = {1: ([], []), 2: ([], [])}
    for circuit_i in range(3):
        local_matrices = []
        local_moments = []
        for _ in range(3):
            matrices = []
            for _ in range(2):
                z = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
                q, r = np.linalg.qr(z)
                matrices.append(q * (np.diag(r) / np.abs(np.diag(r))))
            local_matrices.append(np.kron(*matrices))
            local_moments.append(cirq.Moment([cirq.MatrixGate(matrices[0])(q0), cirq.MatrixGate(matrices[1])(q1)]))
        circuits.append(cirq.Circuit(local_moments[0], cirq.Moment([symbolic_gate(q0, q1)]), local_moments[1], cirq.Moment([symbolic_gate(q1, q0)]), local_moments[2]))
        unitary1 = local_matrices[1] @ fsim_matrix @ local_matrices[0]
        unitary2 = local_matrices[2] @ (swap @ fsim_matrix @ swap) @ unitary1
        for depth, unitary in [(1, unitary1), (2, unitary2)]:
            p = np.abs(unitary[:, 0]) ** 2
            fidelity = 0.23 + 0.1 * circuit_i + 0.06 * depth
            sampled_p = fidelity * p + (1 - fidelity) / 4
            records.append(dict(circuit_i=circuit_i, cycle_depth=depth, sampled_probs=sampled_p, pair=pair))
            expected_inputs[depth][0].append(p)
            expected_inputs[depth][1].append(sampled_p)
    sampled = pd.DataFrame(records).set_index(['circuit_i', 'cycle_depth'])
    resolver = {'theta': _ANGLES['theta'], 'chi': _ANGLES['chi']}
    inferred = xf.benchmark_2q_xeb_fidelities(sampled, circuits, param_resolver=resolver)
    explicit = xf.benchmark_2q_xeb_fidelities(sampled, circuits, cycle_depths=[2, 1], param_resolver=resolver)
    pd.testing.assert_frame_equal(inferred, explicit)
    assert inferred['cycle_depth'].tolist() == [1, 2]
    for _, row in inferred.iterrows():
        expected = _qsc_xeb_oracle(*expected_inputs[row['cycle_depth']])
        assert row['pair'] == pair
        np.testing.assert_allclose([row['fidelity'], row['fidelity_variance']], expected, rtol=1e-05, atol=1e-07)

@pytest.mark.parametrize('a, layer_fid', [(0.83, 0.71), (0.83, 0.0), (0.83, 1.0), (0.0, 0.71)])
def test_qsc_noobs_r2_exponential_decay_exact_values_and_boundaries_s5_15(a, layer_fid):
    depths = np.array([0, 1, 2, 5, 9])
    original = depths.copy()
    expected = np.array([a * layer_fid ** int(depth) for depth in depths])
    np.testing.assert_allclose(xf.exponential_decay(depths, a, layer_fid), expected, rtol=1e-14, atol=1e-15)
    np.testing.assert_array_equal(depths, original)

@pytest.mark.parametrize('fidelities', [[0.0, 0.0, 0.0, 0.0], [-0.1, -0.2, 0.0, -0.3], [-0.1, 0.7, 0.0, -0.3]])
def test_qsc_noobs_r2_decay_insufficient_positive_data_s5_16(fidelities):
    assert xf._fit_exponential_decay([1, 2, 4, 7], fidelities) == (0, 0, np.inf, np.inf)

@pytest.mark.parametrize('include_nonpositive', [False, True])
def test_qsc_noobs_r2_decay_fit_against_profiled_least_squares_and_covariance_s5_17(include_nonpositive):
    depths = np.array([0.0, 1.0, 2.0, 4.0, 7.0, 11.0])
    observations = 0.78 * 0.82 ** depths + np.array([0.011, -0.009, 0.004, -0.003, 0.007, -0.006])
    if include_nonpositive:
        observations[-2:] = [0.0, -0.035]

    def profiled_residual_sum_of_squares(layer_fid):
        basis = layer_fid ** depths
        amplitude = np.clip(np.dot(basis, observations) / np.dot(basis, basis), 0, 1)
        residual = amplitude * basis - observations
        return np.dot(residual, residual)
    reference_fit = minimize_scalar(profiled_residual_sum_of_squares, bounds=(0.05, 0.99999), method='bounded', options={'xatol': 1e-14})
    assert reference_fit.success
    expected_layer_fid = reference_fit.x
    basis = expected_layer_fid ** depths
    expected_a = np.dot(basis, observations) / np.dot(basis, basis)
    assert 0 < expected_a < 1
    residual = expected_a * basis - observations
    jacobian = np.column_stack([basis, expected_a * depths * expected_layer_fid ** (depths - 1)])
    covariance = np.linalg.inv(jacobian.T @ jacobian) * np.dot(residual, residual) / (len(depths) - 2)
    expected_stds = np.sqrt(np.diag(covariance))
    a, layer_fid, a_std, layer_fid_std = xf._fit_exponential_decay(depths, observations)
    np.testing.assert_allclose([a, layer_fid], [expected_a, expected_layer_fid], rtol=3e-05, atol=2e-07)
    np.testing.assert_allclose([a_std, layer_fid_std], expected_stds, rtol=0.0002, atol=2e-07)

@pytest.mark.parametrize('fail', [False, True])
def test_qsc_noobs_r2_decay_initial_guess_clipping_and_value_error_fallback_s5_18(monkeypatch, fail):
    depths = np.array([0, 1, 2, 3])
    observations = 1.3 * 1.1 ** depths
    calls = []

    def fake_curve_fit(function, xdata, ydata, *, p0, bounds, maxfev):
        calls.append(True)
        assert function is xf.exponential_decay
        np.testing.assert_array_equal(xdata, depths)
        np.testing.assert_array_equal(ydata, observations)
        np.testing.assert_allclose(p0, [1.0, 1.0], rtol=0, atol=0)
        assert bounds == ((0, 0), (1, 1))
        assert maxfev == 1000
        if fail:
            raise ValueError('Controlled invalid fit.')
        return (np.array([0.67, 0.91]), np.array([[0.04, 0.003], [0.003, 0.0025]]))
    monkeypatch.setattr(xf, 'optimize', SimpleNamespace(curve_fit=fake_curve_fit))
    result = xf._fit_exponential_decay(depths, observations)
    assert calls == [True]
    if fail:
        assert result == (0, 0, np.inf, np.inf)
    else:
        np.testing.assert_allclose(result, [0.67, 0.91, 0.2, 0.05], rtol=1e-14, atol=1e-15)

@pytest.mark.parametrize('layered', [False, True])
@pytest.mark.parametrize('with_variance', [False, True])
def test_qsc_noobs_r2_grouped_decay_fits_preserve_arrays_and_propagate_variance_s5_19(layered, with_variance):
    q0, q1, q2 = cirq.LineQubit.range(3)
    specs = [(1, 2, (q0, q1), 0.67, 0.91), (3, 0, (q1, q2), 0.83, 0.79)]
    if layered:
        specs.append((3, 2, (q0, q1), 0.74, 0.85))
    depths = np.array([6, 1, 10, 3])
    records = []
    expected = {}
    for g, (layer_i, pair_i, pair, a, layer_fid) in enumerate(specs):
        variances = (g + 1) * np.array([0.0004, 0.0009, 0.0016, 0.0025])
        key = (layer_i, pair_i, pair) if layered else pair
        expected[key] = (a, layer_fid, variances)
        for depth, variance in zip(depths, variances):
            record = dict(pair=pair, cycle_depth=depth, fidelity=a * layer_fid ** depth)
            if layered:
                record.update(layer_i=layer_i, pair_i=pair_i)
            if with_variance:
                record['fidelity_variance'] = variance
            records.append(record)
    frame = pd.DataFrame(records)
    original = frame.copy(deep=True)
    result = xf.fit_exponential_decays(frame)
    assert result.index.names == (['layer_i', 'pair_i', 'pair'] if layered else ['pair'])
    assert set(result.index) == set(expected)
    assert set(result.columns) == {'a', 'layer_fid', 'cycle_depths', 'fidelities', 'a_std', 'layer_fid_std'}
    for key, row in result.iterrows():
        a, layer_fid, variances = expected[key]
        np.testing.assert_allclose([row['a'], row['layer_fid']], [a, layer_fid], rtol=1e-06, atol=1e-07)
        np.testing.assert_array_equal(row['cycle_depths'], depths)
        np.testing.assert_allclose(row['fidelities'], a * layer_fid ** depths, rtol=1e-14, atol=1e-15)
        assert 0 <= row['a_std'] < 1e-07
        if with_variance:
            np.testing.assert_allclose(row['layer_fid_std'], np.sqrt(variances), rtol=1e-06, atol=1e-07)
        else:
            assert np.ndim(row['layer_fid_std']) == 0
            assert 0 <= row['layer_fid_std'] < 1e-07
    pd.testing.assert_frame_equal(frame, original)

@pytest.mark.parametrize('layered', [False, True])
def test_qsc_noobs_r2_before_after_outer_join_and_all_angle_columns_s5_20(layered):
    q0, q1, q2 = cirq.LineQubit.range(3)
    pair_a, pair_b, pair_c = ((q0, q1), (q1, q2), (q0, q2))
    before_specs = [(2, 0, pair_a, 0.71, 0.83), (2, 1, pair_b, 0.81, 0.87)]
    after_specs = [(2, 1, pair_b, 0.85, 0.94), (5, 1, pair_c, 0.79, 0.92)]
    if layered:
        before_specs.append((5, 0, pair_a, 0.69, 0.79))
        after_specs.append((5, 0, pair_a, 0.82, 0.96))
    depths = np.array([1, 3, 6, 9])

    def make_frame(specs, variance):
        records = []
        for layer_i, pair_i, pair, a, layer_fid in specs:
            for depth in depths:
                row = dict(pair=pair, cycle_depth=depth, fidelity=a * layer_fid ** depth, fidelity_variance=variance)
                if layered:
                    row.update(layer_i=layer_i, pair_i=pair_i)
                records.append(row)
        return pd.DataFrame(records)
    before = make_frame(before_specs, 0.0004)
    after = make_frame(after_specs, 0.0009)
    final_params = {pair: {name: value + 0.017 * i * (j + 1) for j, (name, value) in enumerate(_ANGLES.items())} for i, pair in enumerate([pair_a, pair_b, pair_c])}
    characterization = xf.XEBCharacterizationResult(optimization_results={}, final_params=final_params, fidelities_df=after)
    result = xf.before_and_after_characterization(before, characterization)
    assert result.index.name == 'pair'

    def lookup(specs):
        return {(layer_i, pair_i, pair) if layered else pair: (a, layer_fid) for layer_i, pair_i, pair, a, layer_fid in specs}
    before_lookup = lookup(before_specs)
    after_lookup = lookup(after_specs)
    expected_keys = set(before_lookup) | set(after_lookup)
    observed_keys = set()
    assert len(result) == len(expected_keys)
    for pair, row in result.iterrows():
        key = (row['layer_i'], row['pair_i'], pair) if layered else pair
        observed_keys.add(key)
        assert row['characterized_angles'] == final_params[pair]
        for name in _ANGLE_NAMES:
            assert row[name] == final_params[pair][name]
        for suffix, values, standard_deviation in [('0', before_lookup, 0.02), ('c', after_lookup, 0.03)]:
            if key not in values:
                for column in ('a', 'layer_fid', 'cycle_depths', 'fidelities', 'a_std', 'layer_fid_std'):
                    assert pd.isna(row[f'{column}_{suffix}'])
                continue
            a, layer_fid = values[key]
            np.testing.assert_allclose([row[f'a_{suffix}'], row[f'layer_fid_{suffix}']], [a, layer_fid], rtol=1e-06, atol=1e-07)
            np.testing.assert_array_equal(row[f'cycle_depths_{suffix}'], depths)
            np.testing.assert_allclose(row[f'fidelities_{suffix}'], a * layer_fid ** depths, rtol=1e-14, atol=1e-15)
            assert 0 <= row[f'a_std_{suffix}'] < 1e-07
            np.testing.assert_allclose(row[f'layer_fid_std_{suffix}'], np.full(len(depths), standard_deviation), rtol=1e-06, atol=1e-07)
    assert observed_keys == expected_keys

@pytest.mark.parametrize('verbose', [False, True])
def test_qsc_noobs_r2_characterization_objective_parameter_order_and_final_result_s5_21(monkeypatch, capsys, verbose):
    pair = tuple(cirq.LineQubit.range(2))
    sampled = pd.DataFrame({'pair': [pair, pair]})
    circuits = [cirq.Circuit(cirq.SQRT_ISWAP(*pair))]
    depths = [1, 3]
    options = xf.XEBPhasedFSimCharacterizationOptions(characterize_zeta=False, characterize_gamma=False, **_qsc_default_kwargs(_ANGLES))
    names = ['theta', 'chi', 'phi']
    x0 = np.array([_ANGLES[name] for name in names])
    optimum = np.array([0.41, -0.17, -0.53])
    weights = np.array([1.0, 2.0, 3.0])
    step, xatol, fatol = (0.073, 2e-05, 3e-06)
    pool_token = object()
    benchmark_calls = []
    optimization_result = OptimizeResult(x=optimum.copy(), fun=0.04, success=True, nfev=3, nit=2)

    def fake_benchmark(actual_sampled, actual_circuits, actual_depths, param_resolver=None, pool=None):
        assert actual_sampled is sampled
        assert actual_circuits is circuits
        assert actual_depths is depths
        assert list(param_resolver) == names
        point = np.array([param_resolver[name] for name in names])
        loss = 0.04 + np.dot(weights, (point - optimum) ** 2)
        benchmark_calls.append((dict(param_resolver), pool))
        return pd.DataFrame({'cycle_depth': depths, 'fidelity': [1 - loss - 0.02, 1 - loss + 0.02], 'pair': [pair, pair]})

    def fake_minimize(function, *, x0, options, method):
        assert method == 'nelder-mead'
        np.testing.assert_allclose(x0, [_ANGLES[name] for name in names], rtol=0, atol=0)
        assert set(options) == {'initial_simplex', 'xatol', 'fatol'}
        assert options['xatol'] == xatol
        assert options['fatol'] == fatol
        np.testing.assert_allclose(options['initial_simplex'], np.vstack([x0, x0 + step * np.eye(3)]), rtol=0, atol=1e-15)
        for point in [x0, optimum, optimum + np.array([0.07, -0.03, 0.02])]:
            expected_loss = 0.04 + np.dot(weights, (point - optimum) ** 2)
            np.testing.assert_allclose(function(point), expected_loss, rtol=1e-13, atol=1e-14)
        return optimization_result
    monkeypatch.setattr(xf, 'benchmark_2q_xeb_fidelities', fake_benchmark)
    monkeypatch.setattr(xf, 'optimize', SimpleNamespace(minimize=fake_minimize))
    result = xf.characterize_phased_fsim_parameters_with_xeb(sampled, circuits, depths, options, initial_simplex_step_size=step, xatol=xatol, fatol=fatol, verbose=verbose, pool=pool_token)
    assert result.optimization_results == {pair: optimization_result}
    assert result.optimization_results[pair] is optimization_result
    assert result.final_params == {pair: dict(zip(names, optimum))}
    assert len(benchmark_calls) == 4
    assert all((pool is pool_token for _, pool in benchmark_calls[:3]))
    assert benchmark_calls[-1][0] == dict(zip(names, optimum))
    pd.testing.assert_frame_equal(result.fidelities_df, pd.DataFrame({'cycle_depth': depths, 'fidelity': [0.94, 0.98], 'pair': [pair, pair]}))
    output = capsys.readouterr().out
    if verbose:
        assert output.count('Simulating with ') == 3
        assert output.count('Loss:') == 3
        for name in names:
            assert output.count(name) == 3
        assert 'zeta' not in output
        assert 'gamma' not in output
    else:
        assert output == ''

@pytest.mark.parametrize('pair_count', [0, 2])
def test_qsc_noobs_r2_single_pair_characterization_rejects_wrong_pair_count_s5_22(monkeypatch, pair_count):
    q0, q1, q2 = cirq.LineQubit.range(3)
    sampled = pd.DataFrame({'pair': [(q0, q1), (q1, q2)][:pair_count]})

    def unexpected_minimize(*args, **kwargs):
        pytest.fail('A single pair must be established before optimization.')
    monkeypatch.setattr(xf, 'optimize', SimpleNamespace(minimize=unexpected_minimize))
    with pytest.raises(ValueError, match='unpack'):
        xf.characterize_phased_fsim_parameters_with_xeb(sampled, [], [1], xf.SqrtISwapXEBOptions(), verbose=False)

@pytest.mark.parametrize('use_executor', [False, True])
def test_qsc_noobs_r2_by_pair_dispatch_and_result_merging_s5_23(monkeypatch, use_executor):
    q0, q1, q2 = cirq.LineQubit.range(3)
    pairs = [(q1, q2), (q0, q1)]
    sampled = pd.DataFrame({'pair': [pairs[0], pairs[1], pairs[0], pairs[1]], 'sampled_probs': [np.array([0.41, 0.29, 0.19, 0.11]), np.array([0.13, 0.37, 0.31, 0.19]), np.array([0.17, 0.23, 0.43, 0.17]), np.array([0.32, 0.14, 0.21, 0.33])]}, index=pd.MultiIndex.from_tuples([(2, 1), (0, 1), (2, 3), (0, 3)], names=['circuit_i', 'cycle_depth']))
    original = sampled.copy(deep=True)
    circuits = [cirq.Circuit(cirq.SQRT_ISWAP(q0, q1))]
    depths = [1, 3]
    options = xf.SqrtISwapXEBOptions(characterize_phi=False)
    expected_params = {pair: {'theta': 0.31 + 0.07 * i, 'chi': -0.23 + 0.03 * i} for i, pair in enumerate(pairs)}
    expected_optimizations = {pair: OptimizeResult(x=np.array(list(expected_params[pair].values())), fun=0.02 + 0.01 * i, success=True) for i, pair in enumerate(pairs)}
    expected_frames = {pair: pd.DataFrame({'pair': [pair, pair], 'cycle_depth': depths, 'fidelity': [0.91 + 0.01 * i, 0.81 + 0.02 * i]}, index=[10 + 2 * i, 11 + 2 * i]) for i, pair in enumerate(pairs)}
    seen = []

    def fake_characterize(**kwargs):
        subset = kwargs['sampled_df']
        pair, = subset['pair'].unique()
        pd.testing.assert_frame_equal(subset, sampled[sampled['pair'] == pair])
        assert kwargs['parameterized_circuits'] is circuits
        assert kwargs['cycle_depths'] is depths
        assert kwargs['options'] is options
        assert kwargs['initial_simplex_step_size'] == 0.073
        assert kwargs['xatol'] == 2e-05
        assert kwargs['fatol'] == 3e-06
        assert kwargs['verbose'] is False
        assert kwargs['pool'] is None
        seen.append(pair)
        return xf.XEBCharacterizationResult(optimization_results={pair: expected_optimizations[pair]}, final_params={pair: expected_params[pair]}, fidelities_df=expected_frames[pair])
    monkeypatch.setattr(xf, 'characterize_phased_fsim_parameters_with_xeb', fake_characterize)
    with ThreadPoolExecutor(max_workers=2) as executor:
        result = xf.characterize_phased_fsim_parameters_with_xeb_by_pair(sampled, circuits, depths, options, initial_simplex_step_size=0.073, xatol=2e-05, fatol=3e-06, pool=executor if use_executor else None)
    assert len(seen) == 2
    assert set(seen) == set(pairs)
    assert result.final_params == expected_params
    assert set(result.optimization_results) == set(pairs)
    for pair in pairs:
        assert result.optimization_results[pair] is expected_optimizations[pair]
        np.testing.assert_allclose(result.optimization_results[pair].x, list(expected_params[pair].values()), rtol=0, atol=0)
    pd.testing.assert_frame_equal(result.fidelities_df, pd.concat([expected_frames[pair] for pair in pairs]))
    pd.testing.assert_frame_equal(sampled, original)

# === Segment 6 ===
import itertools
import cirq
import numpy as np
import pytest
import sympy
import cirq.experiments.xeb_fitting as xf
_ANGLE_NAMES = ('theta', 'zeta', 'chi', 'gamma', 'phi')
_ANGLES = dict(theta=0.37, zeta=-0.29, chi=0.43, gamma=0.13, phi=-0.61)

def _qsc_reference_phased_fsim_s6(theta, zeta, chi, gamma, phi):
    c, s = (np.cos(theta), np.sin(theta))
    return np.array([[1, 0, 0, 0], [0, np.exp(-1j * (gamma + zeta)) * c, -1j * np.exp(-1j * (gamma - chi)) * s, 0], [0, -1j * np.exp(-1j * (gamma + chi)) * s, np.exp(-1j * (gamma - zeta)) * c, 0], [0, 0, 0, np.exp(-1j * (2 * gamma + phi))]], dtype=complex)

def _qsc_default_kwargs_s6(angles):
    return {f'{name}_default': angles[name] for name in _ANGLE_NAMES}

@pytest.mark.parametrize('flags', list(itertools.product([False, True], repeat=5)))
def test_qsc_noobs_r2_all_characterization_masks_and_simplex_coordinates_s6_1(flags):
    options = xf.XEBPhasedFSimCharacterizationOptions(**dict(zip((f'characterize_{name}' for name in _ANGLE_NAMES), flags)), **_qsc_default_kwargs_s6(_ANGLES))
    symbols = tuple((sympy.Symbol(name) for name in _ANGLE_NAMES))
    expected_angles = [(flag, _ANGLES[name], symbol) for flag, name, symbol in zip(flags, _ANGLE_NAMES, symbols)]
    assert list(options._iter_angles()) == expected_angles
    assert list(options._iter_angles_for_characterization()) == [(value, symbol) for flag, value, symbol in expected_angles if flag]
    assert options.defaults_set() is True
    step = 0.073
    simplex, names = options.get_initial_simplex_and_names(step)
    expected_names = [name for name, flag in zip(_ANGLE_NAMES, flags) if flag]
    x0 = np.array([_ANGLES[name] for name in expected_names], dtype=float)
    expected_simplex = np.vstack([x0] + [x0 + step * row for row in np.eye(len(x0))])
    assert names == expected_names
    np.testing.assert_allclose(simplex, expected_simplex, rtol=0, atol=1e-15)
    gate = options.get_parameterized_gate()
    replacements = {name: _ANGLES[name] + 0.019 * (i + 1) for i, name in enumerate(expected_names)}
    resolved = cirq.resolve_parameters(gate, replacements)
    expected_values = {**_ANGLES, **replacements}
    np.testing.assert_allclose(cirq.unitary(resolved), _qsc_reference_phased_fsim_s6(**expected_values), rtol=1e-06, atol=1e-07)
