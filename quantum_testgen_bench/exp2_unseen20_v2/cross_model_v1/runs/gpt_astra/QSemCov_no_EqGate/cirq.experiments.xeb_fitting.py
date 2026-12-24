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
import numpy as np
import pandas as pd
import pytest
import cirq
from types import SimpleNamespace
import cirq.experiments.xeb_fitting as xeb_fitting
from cirq import ops
from cirq.experiments.xeb_fitting import CHI_SYMBOL, GAMMA_SYMBOL, PHI_SYMBOL, THETA_SYMBOL, ZETA_SYMBOL, XEBPhasedFSimCharacterizationOptions, SqrtISwapXEBOptions, _fit_exponential_decay, benchmark_2q_xeb_fidelities, exponential_decay, fit_exponential_decays, parameterize_circuit, phased_fsim_angles_from_gate

def test_qsc_r2_try_defaults_from_unitary_recovers_all_phased_fsim_angles_s3_1():
    theta = 0.37
    zeta = 0.11
    chi = -0.19
    gamma = 0.07
    phi = 0.23
    source_gate = ops.PhasedFSimGate(theta=theta, zeta=zeta, chi=chi, gamma=gamma, phi=phi)
    unitary = cirq.unitary(source_gate)
    extracted = phased_fsim_angles_from_gate(ops.MatrixGate(unitary))
    expected = {'theta_default': theta, 'zeta_default': zeta, 'chi_default': chi, 'gamma_default': gamma, 'phi_default': phi}
    assert set(extracted) == set(expected)
    for key, value in expected.items():
        np.testing.assert_allclose(extracted[key], value, rtol=1e-09, atol=1e-10)
    reconstructed = ops.PhasedFSimGate(theta=extracted['theta_default'], zeta=extracted['zeta_default'], chi=extracted['chi_default'], gamma=extracted['gamma_default'], phi=extracted['phi_default'])
    np.testing.assert_allclose(cirq.unitary(reconstructed), unitary, rtol=1e-09, atol=1e-10)
    np.testing.assert_allclose(np.exp(-2j * extracted['gamma_default']), unitary[1, 1] * unitary[2, 2] - unitary[1, 2] * unitary[2, 1], rtol=1e-09, atol=1e-10)
    np.testing.assert_allclose(np.exp(2j * extracted['zeta_default']), unitary[2, 2] / unitary[1, 1], rtol=1e-09, atol=1e-10)
    np.testing.assert_allclose(np.exp(2j * extracted['chi_default']), unitary[1, 2] / unitary[2, 1], rtol=1e-09, atol=1e-10)
    np.testing.assert_allclose(np.exp(-1j * (extracted['phi_default'] + 2 * extracted['gamma_default'])), unitary[3, 3], rtol=1e-09, atol=1e-10)
    np.testing.assert_allclose(np.exp(1j * extracted['theta_default']), np.exp(1j * (extracted['gamma_default'] + extracted['zeta_default'])) * unitary[1, 1] - np.exp(1j * (extracted['gamma_default'] - extracted['chi_default'])) * unitary[1, 2], rtol=1e-09, atol=1e-10)

def test_qsc_r2_characterization_options_preserve_angles_and_gate_semantics_s3_2():
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=True, characterize_gamma=False, characterize_phi=False, theta_default=0.31, zeta_default=-0.12, chi_default=0.22, gamma_default=0.08, phi_default=-0.17)
    assert options.defaults_set() is True
    simplex, names = options.get_initial_simplex_and_names(initial_simplex_step_size=0.23)
    assert names == ['theta', 'chi']
    np.testing.assert_allclose(simplex, np.array([[0.31, 0.22], [0.54, 0.22], [0.31, 0.45]]), rtol=0, atol=1e-12)
    parameterized_gate = options.get_parameterized_gate()
    assert parameterized_gate.theta == THETA_SYMBOL
    assert parameterized_gate.zeta == pytest.approx(-0.12)
    assert parameterized_gate.chi == CHI_SYMBOL
    assert parameterized_gate.gamma == pytest.approx(0.08)
    assert parameterized_gate.phi == pytest.approx(-0.17)
    resolved_gate = cirq.resolve_parameters(parameterized_gate, {'theta': 0.29, 'chi': -0.16})
    expected_gate = ops.PhasedFSimGate(theta=0.29, zeta=-0.12, chi=-0.16, gamma=0.08, phi=-0.17)
    np.testing.assert_allclose(cirq.unitary(resolved_gate), cirq.unitary(expected_gate), rtol=1e-09, atol=1e-10)
    source_gate = ops.PhasedFSimGate(theta=-0.24, zeta=0.14, chi=-0.18, gamma=0.06, phi=0.27)
    inferred = options.with_defaults_from_gate(source_gate)
    for field, value in (('theta_default', -0.24), ('zeta_default', 0.14), ('chi_default', -0.18), ('gamma_default', 0.06), ('phi_default', 0.27)):
        assert getattr(inferred, field) == pytest.approx(value)
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(ops.FSimGate(theta=0.41, phi=0.03).on(q0, q1), cirq.X(q0))
    parameterized_circuit = parameterize_circuit(circuit, options)
    operations = list(parameterized_circuit.all_operations())
    assert any((op == cirq.X(q0) for op in operations))
    parameterized_operations = [op for op in operations if isinstance(op.gate, ops.PhasedFSimGate)]
    assert len(parameterized_operations) == 1
    resolved_parameterized_gate = cirq.resolve_parameters(parameterized_operations[0].gate, {'theta': 0.41, 'chi': 0.22})
    expected_parameterized_gate = ops.PhasedFSimGate(theta=0.41, zeta=-0.12, chi=0.22, gamma=0.08, phi=-0.17)
    np.testing.assert_allclose(cirq.unitary(resolved_parameterized_gate), cirq.unitary(expected_parameterized_gate), rtol=1e-09, atol=1e-10)
    sqrt_options = SqrtISwapXEBOptions()
    assert sqrt_options.defaults_set() is True
    assert sqrt_options.theta_default == pytest.approx(-np.pi / 4)
    assert sqrt_options.zeta_default == pytest.approx(0.0)
    assert sqrt_options.chi_default == pytest.approx(0.0)
    assert sqrt_options.gamma_default == pytest.approx(0.0)
    assert sqrt_options.phi_default == pytest.approx(0.0)

def test_qsc_r2_fit_exponential_decays_returns_all_pair_record_fields_s3_3():
    cycle_depths = np.arange(1, 7, dtype=int)
    a_true = 0.83
    layer_fid_true = 0.91
    perturbations = np.array([0.002, -0.0015, 0.001, -0.001, 0.0012, -0.0007])
    fidelities = exponential_decay(cycle_depths, a_true, layer_fid_true) * (1.0 + perturbations)
    fidelity_variance = np.array([1e-05, 4e-05, 9e-05, 0.00016, 0.00025, 0.00036])
    fidelities_df = pd.DataFrame({'pair': ['q0-q1'] * len(cycle_depths), 'cycle_depth': cycle_depths, 'fidelity': fidelities, 'fidelity_variance': fidelity_variance})
    direct_fit = _fit_exponential_decay(cycle_depths, fidelities)
    result = fit_exponential_decays(fidelities_df)
    assert list(result.columns) == ['a', 'layer_fid', 'cycle_depths', 'fidelities', 'a_std', 'layer_fid_std']
    row = result.loc['q0-q1']
    assert row['a'] == pytest.approx(direct_fit[0], rel=1e-10, abs=1e-12)
    assert row['layer_fid'] == pytest.approx(direct_fit[1], rel=1e-10, abs=1e-12)
    assert row['a_std'] == pytest.approx(direct_fit[2], rel=1e-10, abs=1e-12)
    np.testing.assert_allclose(row['cycle_depths'], cycle_depths, rtol=0, atol=0)
    np.testing.assert_allclose(row['fidelities'], fidelities, rtol=0, atol=0)
    np.testing.assert_allclose(row['layer_fid_std'], np.sqrt(direct_fit[3] ** 2 + fidelity_variance), rtol=1e-10, atol=1e-12)
    assert 0.8 < row['a'] < 0.86
    assert 0.89 < row['layer_fid'] < 0.93
    assert np.all(np.asarray(row['layer_fid_std']) >= 0)

def test_qsc_r2_benchmark_fidelities_matches_first_principles_xeb_formula_s3_4(monkeypatch):
    index = pd.MultiIndex.from_tuples([(0, 1), (1, 2)], names=['circuit_index', 'cycle_depth'])
    pure_probs = [np.array([0.4, 0.3, 0.2, 0.1]), np.array([0.1, 0.2, 0.3, 0.4])]
    sampled_probs = [np.array([0.35, 0.25, 0.25, 0.15]), np.array([0.15, 0.2, 0.25, 0.4])]
    sampled_df = pd.DataFrame({'sampled_probs': sampled_probs}, index=index)
    simulated_df = pd.DataFrame({'pure_probs': pure_probs}, index=index)
    simulation_calls = []

    def fake_simulate(circuits, cycle_depths, param_resolver=None, pool=None):
        simulation_calls.append({'circuits': circuits, 'cycle_depths': list(cycle_depths), 'param_resolver': param_resolver, 'pool': pool})
        return simulated_df.copy()
    monkeypatch.setattr(xeb_fitting, 'simulate_2q_xeb_circuits', fake_simulate)
    result = benchmark_2q_xeb_fidelities(sampled_df=sampled_df, circuits=[cirq.Circuit()], cycle_depths=None)
    assert len(simulation_calls) == 1
    assert simulation_calls[0]['cycle_depths'] == [1, 2]
    assert simulation_calls[0]['param_resolver'] is None
    assert simulation_calls[0]['pool'] is None
    expected_fidelities = []
    expected_variances = []
    for pure, sampled in zip(pure_probs, sampled_probs):
        e_u = np.sum(pure ** 2)
        u_u = np.sum(pure) / 4
        m_u = np.sum(pure * sampled)
        var_m_u = np.sum(pure ** 3 * (1 - pure))
        x = e_u - u_u
        y = m_u - u_u
        expected_fidelities.append(x * y / x ** 2)
        expected_variances.append(var_m_u * x ** 2 / (x ** 2) ** 2)
    actual = result.sort_values('cycle_depth').reset_index(drop=True)
    assert actual['cycle_depth'].tolist() == [1, 2]
    np.testing.assert_allclose(actual['fidelity'].to_numpy(), np.asarray(expected_fidelities), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(actual['fidelity_variance'].to_numpy(), np.asarray(expected_variances), rtol=1e-12, atol=1e-12)
    with pytest.raises(ValueError, match='non-empty'):
        benchmark_2q_xeb_fidelities(sampled_df=sampled_df, circuits=[cirq.Circuit()], cycle_depths=[])
    with pytest.raises(ValueError, match='not available'):
        benchmark_2q_xeb_fidelities(sampled_df=sampled_df, circuits=[cirq.Circuit()], cycle_depths=[3])

def test_qsc_r2_exponential_decay_has_exact_boundary_and_complexity_invariants_s3_5():
    cycle_depths = np.array([0, 1, 2, 3], dtype=int)
    a = 0.73
    layer_fid = 0.89
    expected = a * layer_fid ** cycle_depths
    actual = exponential_decay(cycle_depths, a, layer_fid)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-15)
    assert actual[0] == pytest.approx(a)
    assert np.all(np.diff(actual) < 0)
    assert np.all(actual > 0)
    assert np.all(actual <= 1)

# === Segment 4 ===
import scipy.optimize as scipy_optimize
import cirq
import cirq.experiments.xeb_fitting as xeb_fitting
import numpy as np
import pandas as pd
import pytest
from types import SimpleNamespace
from cirq import ops
from cirq.experiments.xeb_fitting import CHI_SYMBOL, GAMMA_SYMBOL, PHI_SYMBOL, THETA_SYMBOL, ZETA_SYMBOL, XEBPhasedFSimCharacterizationOptions, benchmark_2q_xeb_fidelities, exponential_decay, fit_exponential_decays, phased_fsim_angles_from_gate

def test_qsc_r2_phased_fsim_angles_from_gate_covers_default_phased_and_unitary_branches_s4_1():
    fsim = ops.FSimGate(theta=0.37, phi=-0.23)
    fsim_angles = phased_fsim_angles_from_gate(fsim)
    expected_fsim = {'theta_default': 0.37, 'zeta_default': 0.0, 'chi_default': 0.0, 'gamma_default': 0.0, 'phi_default': -0.23}
    assert set(fsim_angles) == set(expected_fsim)
    np.testing.assert_allclose(fsim_angles['theta_default'], expected_fsim['theta_default'], rtol=0, atol=1e-12)
    np.testing.assert_allclose(fsim_angles['zeta_default'], expected_fsim['zeta_default'], rtol=0, atol=1e-12)
    np.testing.assert_allclose(fsim_angles['chi_default'], expected_fsim['chi_default'], rtol=0, atol=1e-12)
    np.testing.assert_allclose(fsim_angles['gamma_default'], expected_fsim['gamma_default'], rtol=0, atol=1e-12)
    np.testing.assert_allclose(fsim_angles['phi_default'], expected_fsim['phi_default'], rtol=0, atol=1e-12)
    fsim_reconstructed = ops.PhasedFSimGate(theta=fsim_angles['theta_default'], zeta=fsim_angles['zeta_default'], chi=fsim_angles['chi_default'], gamma=fsim_angles['gamma_default'], phi=fsim_angles['phi_default'])
    np.testing.assert_allclose(cirq.unitary(fsim_reconstructed), cirq.unitary(fsim), rtol=1e-09, atol=1e-10)
    matrix_gate_angles = phased_fsim_angles_from_gate(ops.MatrixGate(cirq.unitary(fsim)))
    assert set(matrix_gate_angles) == set(expected_fsim)
    matrix_gate_reconstructed = ops.PhasedFSimGate(theta=matrix_gate_angles['theta_default'], zeta=matrix_gate_angles['zeta_default'], chi=matrix_gate_angles['chi_default'], gamma=matrix_gate_angles['gamma_default'], phi=matrix_gate_angles['phi_default'])
    np.testing.assert_allclose(cirq.unitary(matrix_gate_reconstructed), cirq.unitary(fsim), rtol=1e-09, atol=1e-10)
    sqrt_iswap_angles = phased_fsim_angles_from_gate(ops.SQRT_ISWAP)
    expected_sqrt_iswap = {'theta_default': -np.pi / 4, 'zeta_default': 0.0, 'chi_default': 0.0, 'gamma_default': 0.0, 'phi_default': 0.0}
    assert set(sqrt_iswap_angles) == set(expected_sqrt_iswap)
    np.testing.assert_allclose(sqrt_iswap_angles['theta_default'], expected_sqrt_iswap['theta_default'], rtol=0, atol=1e-12)
    np.testing.assert_allclose(sqrt_iswap_angles['zeta_default'], expected_sqrt_iswap['zeta_default'], rtol=0, atol=1e-12)
    np.testing.assert_allclose(sqrt_iswap_angles['chi_default'], expected_sqrt_iswap['chi_default'], rtol=0, atol=1e-12)
    np.testing.assert_allclose(sqrt_iswap_angles['gamma_default'], expected_sqrt_iswap['gamma_default'], rtol=0, atol=1e-12)
    np.testing.assert_allclose(sqrt_iswap_angles['phi_default'], expected_sqrt_iswap['phi_default'], rtol=0, atol=1e-12)
    np.testing.assert_allclose(cirq.unitary(ops.PhasedFSimGate(theta=sqrt_iswap_angles['theta_default'], zeta=sqrt_iswap_angles['zeta_default'], chi=sqrt_iswap_angles['chi_default'], gamma=sqrt_iswap_angles['gamma_default'], phi=sqrt_iswap_angles['phi_default'])), cirq.unitary(ops.SQRT_ISWAP), rtol=1e-09, atol=1e-10)
    inverse_angles = phased_fsim_angles_from_gate(ops.SQRT_ISWAP_INV)
    expected_inverse = {'theta_default': np.pi / 4, 'zeta_default': 0.0, 'chi_default': 0.0, 'gamma_default': 0.0, 'phi_default': 0.0}
    assert set(inverse_angles) == set(expected_inverse)
    np.testing.assert_allclose(inverse_angles['theta_default'], expected_inverse['theta_default'], rtol=0, atol=1e-12)
    np.testing.assert_allclose(inverse_angles['zeta_default'], expected_inverse['zeta_default'], rtol=0, atol=1e-12)
    np.testing.assert_allclose(inverse_angles['chi_default'], expected_inverse['chi_default'], rtol=0, atol=1e-12)
    np.testing.assert_allclose(inverse_angles['gamma_default'], expected_inverse['gamma_default'], rtol=0, atol=1e-12)
    np.testing.assert_allclose(inverse_angles['phi_default'], expected_inverse['phi_default'], rtol=0, atol=1e-12)
    np.testing.assert_allclose(cirq.unitary(ops.PhasedFSimGate(theta=inverse_angles['theta_default'], zeta=inverse_angles['zeta_default'], chi=inverse_angles['chi_default'], gamma=inverse_angles['gamma_default'], phi=inverse_angles['phi_default'])), cirq.unitary(ops.SQRT_ISWAP_INV), rtol=1e-09, atol=1e-10)
    phased = ops.PhasedFSimGate(theta=-0.29, zeta=0.13, chi=-0.17, gamma=0.09, phi=0.21)
    phased_angles = phased_fsim_angles_from_gate(phased)
    expected_phased = {'theta_default': -0.29, 'zeta_default': 0.13, 'chi_default': -0.17, 'gamma_default': 0.09, 'phi_default': 0.21}
    assert set(phased_angles) == set(expected_phased)
    np.testing.assert_allclose(phased_angles['theta_default'], expected_phased['theta_default'], rtol=0, atol=1e-12)
    np.testing.assert_allclose(phased_angles['zeta_default'], expected_phased['zeta_default'], rtol=0, atol=1e-12)
    np.testing.assert_allclose(phased_angles['chi_default'], expected_phased['chi_default'], rtol=0, atol=1e-12)
    np.testing.assert_allclose(phased_angles['gamma_default'], expected_phased['gamma_default'], rtol=0, atol=1e-12)
    np.testing.assert_allclose(phased_angles['phi_default'], expected_phased['phi_default'], rtol=0, atol=1e-12)
    np.testing.assert_allclose(cirq.unitary(ops.PhasedFSimGate(theta=phased_angles['theta_default'], zeta=phased_angles['zeta_default'], chi=phased_angles['chi_default'], gamma=phased_angles['gamma_default'], phi=phased_angles['phi_default'])), cirq.unitary(phased), rtol=1e-09, atol=1e-10)
    cz_angles = phased_fsim_angles_from_gate(cirq.CZ)
    assert set(cz_angles) == set(expected_fsim)
    np.testing.assert_allclose(cirq.unitary(ops.PhasedFSimGate(theta=cz_angles['theta_default'], zeta=cz_angles['zeta_default'], chi=cz_angles['chi_default'], gamma=cz_angles['gamma_default'], phi=cz_angles['phi_default'])), cirq.unitary(cirq.CZ), rtol=1e-09, atol=1e-10)

def test_qsc_r2_fit_exponential_decays_returns_all_per_pair_statistics_s4_2():
    pair = (cirq.LineQubit(0), cirq.LineQubit(1))
    cycle_depths = np.arange(1, 7, dtype=int)
    expected_a = 0.83
    expected_layer_fid = 0.97
    fidelities = np.asarray(exponential_decay(cycle_depths, expected_a, expected_layer_fid), dtype=float)
    fidelities_df = pd.DataFrame({'pair': pd.Series([pair] * len(cycle_depths), dtype=object), 'cycle_depth': cycle_depths, 'fidelity': fidelities})
    fitted = fit_exponential_decays(fidelities_df)
    assert isinstance(fitted, pd.DataFrame)
    assert len(fitted) == 1
    expected_columns = {'a', 'layer_fid', 'cycle_depths', 'fidelities', 'a_std', 'layer_fid_std'}
    assert expected_columns.issubset(set(fitted.columns))
    row = fitted.iloc[0]
    np.testing.assert_allclose(row['a'], expected_a, rtol=1e-05, atol=1e-08)
    np.testing.assert_allclose(row['layer_fid'], expected_layer_fid, rtol=1e-05, atol=1e-08)
    np.testing.assert_array_equal(np.asarray(row['cycle_depths'], dtype=int), cycle_depths)
    np.testing.assert_allclose(np.asarray(row['fidelities'], dtype=float), fidelities, rtol=1e-12, atol=1e-12)
    assert np.isfinite(float(row['a_std']))
    assert np.isfinite(float(row['layer_fid_std']))
    assert float(row['a_std']) >= 0.0
    assert float(row['layer_fid_std']) >= 0.0
    assert float(row['a_std']) < 1e-05
    assert float(row['layer_fid_std']) < 1e-05
    if 'pair' in fitted.columns:
        assert fitted.iloc[0]['pair'] == pair
    else:
        assert fitted.index[0] == pair
