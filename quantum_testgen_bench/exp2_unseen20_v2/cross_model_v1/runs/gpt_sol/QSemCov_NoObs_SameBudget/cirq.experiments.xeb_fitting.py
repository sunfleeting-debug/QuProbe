# === Segment 0 ===
import dataclasses
import itertools
from concurrent.futures import ThreadPoolExecutor
from unittest import mock
import cirq
import numpy as np
import pandas as pd
import pytest
import sympy
from scipy.optimize import OptimizeResult
from cirq.experiments import xeb_fitting
from cirq.experiments.xeb_fitting import CHI_SYMBOL, GAMMA_SYMBOL, PHI_SYMBOL, THETA_SYMBOL, ZETA_SYMBOL, SqrtISwapXEBOptions, XEBCharacterizationOptions, XEBCharacterizationResult, XEBPhasedFSimCharacterizationOptions, _fit_exponential_decay, before_and_after_characterization, benchmark_2q_xeb_fidelities, characterize_phased_fsim_parameters_with_xeb, characterize_phased_fsim_parameters_with_xeb_by_pair, exponential_decay, fit_exponential_decays, parameterize_circuit, phased_fsim_angles_from_gate
ANGLE_NAMES = ('theta', 'zeta', 'chi', 'gamma', 'phi')
ANGLE_VALUES = (0.31, -0.17, 0.23, -0.11, 0.43)
DEFAULTS = dict(zip((f'{name}_default' for name in ANGLE_NAMES), ANGLE_VALUES))

@pytest.mark.parametrize('gate,expected', [(cirq.SQRT_ISWAP, (-np.pi / 4, 0, 0, 0, 0)), (cirq.SQRT_ISWAP_INV, (np.pi / 4, 0, 0, 0, 0)), (cirq.FSimGate(theta=0.32, phi=-0.21), (0.32, 0, 0, 0, -0.21)), (cirq.PhasedFSimGate(**dict(zip(ANGLE_NAMES, ANGLE_VALUES))), ANGLE_VALUES)])
def test_phased_fsim_angles_known_gates_s0_1(gate, expected):
    result = phased_fsim_angles_from_gate(gate)
    assert set(result) == {f'{name}_default' for name in ANGLE_NAMES}
    np.testing.assert_allclose([result[f'{name}_default'] for name in ANGLE_NAMES], expected, atol=1e-14)
    reconstructed = cirq.PhasedFSimGate(**{name: result[f'{name}_default'] for name in ANGLE_NAMES})
    np.testing.assert_allclose(cirq.unitary(reconstructed), cirq.unitary(gate), atol=1e-14)

def test_phased_fsim_angles_preserve_symbolic_parameters_s0_2():
    theta, phi = sympy.symbols('t p')
    result = phased_fsim_angles_from_gate(cirq.FSimGate(theta=theta, phi=phi))
    assert result == {'theta_default': theta, 'phi_default': phi, 'zeta_default': 0.0, 'chi_default': 0.0, 'gamma_default': 0.0}

@pytest.mark.parametrize('unitary', [cirq.unitary(cirq.PhasedFSimGate(**dict(zip(ANGLE_NAMES, ANGLE_VALUES)))), np.eye(4, dtype=complex), np.array([[1, 0, 0, 0], [0, 0, -1j, 0], [0, -1j, 0, 0], [0, 0, 0, 1]], dtype=complex)])
def test_phased_fsim_angles_inferred_from_matrix_s0_3(unitary):
    angles = phased_fsim_angles_from_gate(cirq.MatrixGate(unitary))
    reconstructed = cirq.PhasedFSimGate(**{name: angles[f'{name}_default'] for name in ANGLE_NAMES})
    np.testing.assert_allclose(cirq.unitary(reconstructed), unitary, atol=1e-13)
    if np.array_equal(unitary, np.eye(4)):
        assert angles['chi_default'] == 0
    if unitary[1, 1] == 0:
        assert angles['zeta_default'] == 0

@pytest.mark.parametrize('gate', [cirq.CNOT, cirq.depolarize(0.1, n_qubits=2)])
def test_phased_fsim_angles_reject_unsupported_gates_s0_4(gate):
    with pytest.raises(ValueError, match='Unknown default angles'):
        phased_fsim_angles_from_gate(gate)

def test_characterization_options_abstract_contract_s0_5():
    with pytest.raises(TypeError, match='abstract'):
        XEBCharacterizationOptions()

@pytest.mark.parametrize('missing_name', ANGLE_NAMES)
def test_options_missing_active_default_is_reported_s0_6(missing_name):
    defaults = {**DEFAULTS, f'{missing_name}_default': None}
    options = XEBPhasedFSimCharacterizationOptions(**defaults)
    with pytest.raises(ValueError, match=f'{missing_name}_default was not set'):
        options.get_initial_simplex_and_names()

def test_options_defaults_validation_immutability_and_factory_s0_7():
    unset = XEBPhasedFSimCharacterizationOptions(characterize_phi=False)
    assert unset.defaults_set() is False
    with pytest.raises(ValueError, match='Some angles are set'):
        XEBPhasedFSimCharacterizationOptions(theta_default=0.2).defaults_set()
    inferred = unset.with_defaults_from_gate(cirq.FSimGate(theta=0.4, phi=0.2))
    assert inferred.defaults_set() is True
    assert inferred.characterize_phi is False
    assert inferred.theta_default == 0.4
    assert inferred.phi_default == 0.2
    assert unset.theta_default is None
    with pytest.raises(dataclasses.FrozenInstanceError):
        inferred.theta_default = 0.9
    factory = SqrtISwapXEBOptions(characterize_chi=False)
    assert factory == XEBPhasedFSimCharacterizationOptions(characterize_chi=False, theta_default=-np.pi / 4, zeta_default=0, chi_default=0, gamma_default=0, phi_default=0)

def test_options_custom_angle_inference_and_json_s0_8():
    gate = cirq.CZ
    callback = mock.Mock(return_value=DEFAULTS)
    options = XEBPhasedFSimCharacterizationOptions(characterize_gamma=False)
    result = options.with_defaults_from_gate(gate, gate_to_angles_func=callback)
    callback.assert_called_once_with(gate)
    assert result == XEBPhasedFSimCharacterizationOptions(characterize_gamma=False, **DEFAULTS)
    assert result._json_dict_() == dataclasses.asdict(result)
    assert cirq.read_json(json_text=cirq.to_json(result)) == result

@pytest.mark.parametrize('gate,expected', [(cirq.ISWAP, True), (cirq.SQRT_ISWAP_INV, True), (cirq.FSimGate(0.3, 0.2), True), (cirq.PhasedFSimGate(0.3, 0.1, 0.2, 0.1, 0.4), True), (cirq.CZ, False), (cirq.CNOT, False)])
def test_should_parameterize_s0_9(gate, expected):
    q = cirq.LineQubit.range(2)
    assert XEBPhasedFSimCharacterizationOptions.should_parameterize(gate(*q)) is expected

@pytest.mark.parametrize('use_target_family', [False, True])
def test_parameterize_circuit_preserves_moments_qubits_and_other_operations_s0_10(use_target_family):
    q0, q1, q2 = cirq.LineQubit.range(3)
    original = cirq.Circuit(cirq.Moment([cirq.X(q0), cirq.Y(q2) ** 0.3]), cirq.Moment([cirq.SQRT_ISWAP(q1, q0)]), cirq.Moment(), cirq.Moment([cirq.CZ(q0, q2)]), cirq.Moment([cirq.measure(q0, q1, key='result')]))
    snapshot = original.copy()
    options = SqrtISwapXEBOptions()
    family = cirq.GateFamily(cirq.CZ) if use_target_family else None
    result = parameterize_circuit(original, options, target_gatefamily=family)
    assert original == snapshot
    assert len(result) == len(original)
    assert result[0] == original[0]
    assert result[2] == original[2]
    assert result[4] == original[4]
    replacement = options.get_parameterized_gate()
    assert result[1] == cirq.Moment([replacement(q1, q0)])
    expected_cz_moment = cirq.Moment([replacement(q0, q2)]) if use_target_family else original[3]
    assert result[3] == expected_cz_moment
    if not use_target_family:
        resolver = dict(zip(ANGLE_NAMES, (-np.pi / 4, 0, 0, 0, 0)))
        resolved = cirq.resolve_parameters(result[:-1], resolver)
        np.testing.assert_allclose(cirq.unitary(resolved), cirq.unitary(original[:-1]), atol=1e-14)

@pytest.mark.parametrize('with_pair_metadata', [False, True])
@pytest.mark.parametrize('selected_depths', [None, [3]])
def test_benchmark_quantitative_lsq_variance_and_argument_forwarding_s0_11(monkeypatch, with_pair_metadata, selected_depths):
    rng = np.random.default_rng(42)
    rows = []
    pure_rows = []
    expected = {}
    q = tuple(cirq.LineQubit.range(2))
    for depth in (1, 3):
        probabilities = []
        for circuit_i in range(3):
            state = rng.normal(size=4) + 1j * rng.normal(size=4)
            state /= np.linalg.norm(state)
            p = np.abs(state) ** 2
            probabilities.append(p)
            sampled = (0.63 if depth == 1 else 0.41) * p
            sampled += (1 - (0.63 if depth == 1 else 0.41)) / 4
            np.testing.assert_allclose(sampled.sum(), 1, atol=1e-14)
            record = {'circuit_i': circuit_i, 'cycle_depth': depth, 'sampled_probs': sampled}
            if with_pair_metadata:
                record.update(layer_i=2, pair_i=0, pair=q)
            rows.append(record)
            pure_rows.append({'circuit_i': circuit_i, 'cycle_depth': depth, 'pure_probs': p})
        p = np.asarray(probabilities)
        x = np.sum(p ** 2, axis=1) - 0.25
        variance = np.sum(p ** 3 * (1 - p), axis=1)
        expected[depth] = np.sum(variance * x ** 2) / np.sum(x ** 2) ** 2
    sampled_df = pd.DataFrame(rows).set_index(['circuit_i', 'cycle_depth'])
    simulated_df = pd.DataFrame(pure_rows).set_index(['circuit_i', 'cycle_depth'])
    snapshot = sampled_df.copy(deep=True)
    simulator = mock.Mock(return_value=simulated_df)
    monkeypatch.setattr(xeb_fitting, 'simulate_2q_xeb_circuits', simulator)
    circuits = [cirq.Circuit()] * 3
    resolver = {'theta': 0.2}
    pool = object()
    if selected_depths is not None:
        simulator.return_value = simulated_df.loc[simulated_df.index.get_level_values('cycle_depth').isin(selected_depths)]
    result = benchmark_2q_xeb_fidelities(sampled_df, circuits, selected_depths, param_resolver=resolver, pool=pool)
    assert len(result) == (2 if selected_depths is None else 1)
    assert set(result.cycle_depth) == set(selected_depths or [1, 3])
    for _, row in result.iterrows():
        depth = int(row.cycle_depth)
        assert row.fidelity == pytest.approx(0.63 if depth == 1 else 0.41, abs=1e-13)
        assert row.fidelity_variance == pytest.approx(expected[depth], rel=1e-13)
        assert row.fidelity_variance > 0
        if with_pair_metadata:
            assert row.pair == q
            assert row.layer_i == 2
            assert row.pair_i == 0
    pd.testing.assert_frame_equal(sampled_df, snapshot)
    kwargs = simulator.call_args.kwargs
    assert kwargs['circuits'] is circuits
    assert kwargs['param_resolver'] is resolver
    assert kwargs['pool'] is pool
    np.testing.assert_array_equal(kwargs['cycle_depths'], selected_depths or [1, 3])

@pytest.mark.parametrize('depths,message', [([], 'non-empty'), ([2], 'not available'), ([1, 8], 'not available')])
def test_benchmark_rejects_invalid_depths_before_simulating_s0_12(monkeypatch, depths, message):
    sampled = pd.DataFrame({'sampled_probs': [np.array([0.4, 0.3, 0.2, 0.1])]}, index=pd.MultiIndex.from_tuples([(0, 1)], names=['circuit_i', 'cycle_depth']))
    simulator = mock.Mock()
    monkeypatch.setattr(xeb_fitting, 'simulate_2q_xeb_circuits', simulator)
    with pytest.raises(ValueError, match=message):
        benchmark_2q_xeb_fidelities(sampled, [], depths)
    simulator.assert_not_called()

def test_benchmark_rejects_inconsistent_pair_metadata_s0_13(monkeypatch):
    pairs = [tuple(cirq.LineQubit.range(2)), tuple(cirq.LineQubit.range(1, 3))]
    index = pd.MultiIndex.from_tuples([(0, 1), (1, 1)], names=['circuit_i', 'cycle_depth'])
    p = np.array([0.7, 0.1, 0.1, 0.1])
    sampled = pd.DataFrame({'sampled_probs': [p, p], 'pair': pairs}, index=index)
    simulated = pd.DataFrame({'pure_probs': [p, p]}, index=index)
    monkeypatch.setattr(xeb_fitting, 'simulate_2q_xeb_circuits', mock.Mock(return_value=simulated))
    with pytest.raises(AssertionError, match='multiple values for pair'):
        benchmark_2q_xeb_fidelities(sampled, [cirq.Circuit(), cirq.Circuit()])

@pytest.mark.parametrize('verbose', [False, True])
def test_characterize_real_optimizer_with_known_quadratic_objective_s0_14(monkeypatch, capsys, verbose):
    pair = tuple(cirq.LineQubit.range(2))
    sampled = pd.DataFrame({'pair': [pair]})
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=False, characterize_gamma=False, characterize_phi=True, **DEFAULTS)
    circuits = [cirq.Circuit()]
    pool = object()
    calls = []
    target = np.array([0.17, -0.29])

    def benchmark(sampled_arg, circuits_arg, depths_arg, param_resolver=None, pool=None):
        assert sampled_arg is sampled
        assert circuits_arg is circuits
        assert depths_arg == [1, 3]
        assert set(param_resolver) == {'theta', 'phi'}
        values = np.array([param_resolver['theta'], param_resolver['phi']])
        fidelity = 1 - np.sum((values - target) ** 2)
        calls.append((dict(param_resolver), pool))
        return pd.DataFrame({'pair': [pair, pair], 'cycle_depth': [1, 3], 'fidelity': [fidelity] * 2})
    monkeypatch.setattr(xeb_fitting, 'benchmark_2q_xeb_fidelities', benchmark)
    result = characterize_phased_fsim_parameters_with_xeb(sampled, circuits, [1, 3], options, initial_simplex_step_size=0.08, xatol=1e-07, fatol=1e-12, verbose=verbose, pool=pool)
    optimum = result.optimization_results[pair]
    assert optimum.success
    assert optimum.fun == pytest.approx(0, abs=1e-12)
    np.testing.assert_allclose(optimum.x, target, atol=2e-07)
    np.testing.assert_allclose([result.final_params[pair]['theta'], result.final_params[pair]['phi']], target, atol=2e-07)
    np.testing.assert_allclose(result.fidelities_df.fidelity, 1, atol=1e-12)
    assert all((call_pool is pool for _, call_pool in calls[:-1]))
    assert calls[-1][1] is None
    assert calls[-1][0] == result.final_params[pair]
    output = capsys.readouterr().out
    if verbose:
        assert 'Simulating with' in output
        assert 'theta' in output and 'phi' in output
        assert 'Loss:' in output
    else:
        assert output == ''

def test_characterize_rejects_multiple_pairs_s0_15(monkeypatch):
    pairs = [tuple(cirq.LineQubit.range(2)), tuple(cirq.LineQubit.range(1, 3))]
    benchmark = mock.Mock()
    monkeypatch.setattr(xeb_fitting, 'benchmark_2q_xeb_fidelities', benchmark)
    with pytest.raises(ValueError):
        characterize_phased_fsim_parameters_with_xeb(pd.DataFrame({'pair': pairs}), [], [1], SqrtISwapXEBOptions(), verbose=False)
    benchmark.assert_not_called()

@pytest.mark.parametrize('use_executor', [False, True])
def test_characterize_by_pair_subselects_forwards_and_merges_s0_16(monkeypatch, use_executor):
    pairs = [tuple(cirq.LineQubit.range(2)), tuple(cirq.LineQubit.range(1, 3))]
    sampled = pd.DataFrame({'pair': [pairs[0], pairs[1], pairs[0], pairs[1]], 'cycle_depth': [1, 1, 3, 3], 'marker': [10, 20, 11, 21]})
    circuits = [cirq.Circuit()]
    options = SqrtISwapXEBOptions()
    optimization_results = {pair: OptimizeResult(x=np.array([0.1 + i]), success=True) for i, pair in enumerate(pairs)}

    def characterize(**kwargs):
        subframe = kwargs.pop('sampled_df')
        pair, = subframe['pair'].unique()
        pd.testing.assert_frame_equal(subframe, sampled[sampled['pair'] == pair])
        assert kwargs == {'parameterized_circuits': circuits, 'cycle_depths': [1, 3], 'options': options, 'initial_simplex_step_size': 0.07, 'xatol': 0.002, 'fatol': 0.003, 'verbose': False, 'pool': None}
        i = pairs.index(pair)
        return XEBCharacterizationResult(optimization_results={pair: optimization_results[pair]}, final_params={pair: {'theta': 0.1 + i}}, fidelities_df=pd.DataFrame({'pair': [pair], 'cycle_depth': [3], 'fidelity': [0.9 - 0.1 * i]}))
    monkeypatch.setattr(xeb_fitting, 'characterize_phased_fsim_parameters_with_xeb', characterize)

    def run(pool):
        return characterize_phased_fsim_parameters_with_xeb_by_pair(sampled, circuits, [1, 3], options, initial_simplex_step_size=0.07, xatol=0.002, fatol=0.003, pool=pool)
    if use_executor:
        with ThreadPoolExecutor(max_workers=2) as executor:
            result = run(executor)
    else:
        result = run(None)
    assert result.final_params == {pairs[0]: {'theta': 0.1}, pairs[1]: {'theta': 1.1}}
    assert set(result.optimization_results) == set(pairs)
    for pair in pairs:
        assert result.optimization_results[pair] is optimization_results[pair]
    assert result.fidelities_df.pair.tolist() == pairs
    np.testing.assert_allclose(result.fidelities_df.fidelity, [0.9, 0.8])
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.final_params = {}

@pytest.mark.parametrize('a,layer_fid', [(0.8, 0.93), (0.4, 0.7), (0.0, 0.8), (1.0, 1.0)])
def test_exponential_decay_exact_values_s0_17(a, layer_fid):
    depths = np.array([0, 1, 2, 4, 7])
    actual = exponential_decay(depths, a, layer_fid)
    expected = np.array([a * layer_fid ** int(depth) for depth in depths])
    np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=0)
    assert actual[0] == a
    assert np.all(actual >= 0)
    assert np.all(np.diff(actual) <= 0)

@pytest.mark.parametrize('a,layer_fid', [(0.82, 0.94), (0.43, 0.71)])
def test_fit_exponential_decay_recovers_exact_curve_s0_18(a, layer_fid):
    depths = np.arange(8)
    fidelities = a * layer_fid ** depths
    fitted_a, fitted_layer, a_std, layer_std = _fit_exponential_decay(depths.tolist(), fidelities.tolist())
    assert fitted_a == pytest.approx(a, abs=1e-08)
    assert fitted_layer == pytest.approx(layer_fid, abs=1e-08)
    assert 0 <= a_std < 1e-08
    assert 0 <= layer_std < 1e-08

@pytest.mark.parametrize('fidelities', [[0, 0, 0], [-0.3, 0, -0.1], [0.4, 0, -0.2]])
def test_fit_exponential_decay_insufficient_positive_values_s0_19(fidelities):
    assert _fit_exponential_decay([1, 2, 3], fidelities) == (0, 0, np.inf, np.inf)

def test_fit_exponential_decay_with_noise_and_negative_observation_s0_20():
    depths = np.arange(8)
    fidelities = 0.76 * 0.86 ** depths + np.array([0.003, -0.004, 0.002, -0.003, 0.004, -0.002, 0.001, -0.001])
    a, layer, a_std, layer_std = _fit_exponential_decay(depths, fidelities)
    assert a == pytest.approx(0.76, abs=0.008)
    assert layer == pytest.approx(0.86, abs=0.005)
    assert 0 < a_std < 0.02
    assert 0 < layer_std < 0.02
    residual = exponential_decay(depths, a, layer) - fidelities
    jacobian = np.column_stack([layer ** depths, a * depths * layer ** np.maximum(depths - 1, 0)])
    np.testing.assert_allclose(jacobian.T @ residual, 0, atol=1e-07)
    values = np.array([0.8, 0.5, 0.3, -0.05])
    a, layer, _, _ = _fit_exponential_decay(np.arange(4), values)
    assert 0 <= a <= 1
    assert 0 <= layer <= 1
    fitted_sse = np.sum((exponential_decay(np.arange(4), a, layer) - values) ** 2)
    positive_only_sse = np.sum((exponential_decay(np.arange(4), 0.8, np.sqrt(0.3 / 0.8)) - values) ** 2)
    assert fitted_sse < positive_only_sse

def test_fit_exponential_decay_curve_fit_value_error_fallback_s0_21(monkeypatch):
    curve_fit = mock.Mock(side_effect=ValueError('invalid input'))
    monkeypatch.setattr(xeb_fitting.optimize, 'curve_fit', curve_fit)
    assert _fit_exponential_decay([1, 2, 3], [0.8, 0.6, 0.4]) == (0, 0, np.inf, np.inf)
    assert curve_fit.call_count == 1
    kwargs = curve_fit.call_args.kwargs
    assert kwargs['bounds'] == ((0, 0), (1, 1))
    assert kwargs['maxfev'] == 1000
    assert np.all((np.asarray(kwargs['p0']) >= 0) & (np.asarray(kwargs['p0']) <= 1))

@pytest.mark.parametrize('with_metadata', [False, True])
@pytest.mark.parametrize('with_variance', [False, True])
def test_fit_exponential_decays_grouping_data_and_uncertainties_s0_22(with_metadata, with_variance):
    pairs = [tuple(cirq.LineQubit.range(2)), tuple(cirq.LineQubit.range(1, 3))]
    rows = []
    depths = np.arange(6)
    for i, pair in enumerate(pairs):
        a, layer = (0.83, 0.94) if i == 0 else (0.67, 0.86)
        for depth in depths:
            row = {'pair': pair, 'cycle_depth': depth, 'fidelity': a * layer ** depth}
            if with_metadata:
                row.update(layer_i=i, pair_i=0)
            if with_variance:
                row['fidelity_variance'] = 0.0001 * (depth + 1)
            rows.append(row)
    frame = pd.DataFrame(rows)
    result = fit_exponential_decays(frame)
    assert result.index.names == (['layer_i', 'pair_i', 'pair'] if with_metadata else ['pair'])
    assert len(result) == 2
    for i, pair in enumerate(pairs):
        key = (i, 0, pair) if with_metadata else (pair,)
        row = result.loc[key] if with_metadata else result.loc[[pair]].iloc[0]
        a, layer = (0.83, 0.94) if i == 0 else (0.67, 0.86)
        assert row['a'] == pytest.approx(a, abs=1e-08)
        assert row['layer_fid'] == pytest.approx(layer, abs=1e-08)
        np.testing.assert_array_equal(row['cycle_depths'], depths)
        np.testing.assert_allclose(row['fidelities'], a * layer ** depths, atol=1e-14)
        assert 0 <= row['a_std'] < 1e-08
        if with_variance:
            np.testing.assert_allclose(row['layer_fid_std'] ** 2, 0.0001 * (depths + 1), atol=1e-14)
        else:
            assert 0 <= row['layer_fid_std'] < 1e-08

def test_before_and_after_characterization_preserves_fits_and_expands_angles_s0_23():
    pairs = [tuple(cirq.LineQubit.range(2)), tuple(cirq.LineQubit.range(1, 3))]
    before_rows, after_rows = ([], [])
    final_params = {}
    depths = np.arange(6)
    for i, pair in enumerate(pairs):
        final_params[pair] = {'theta': 0.2 + i * 0.1, 'phi': -0.1 - i * 0.05}
        for depth in depths:
            metadata = {'pair': pair, 'layer_i': i, 'pair_i': 0, 'cycle_depth': depth}
            before_rows.append({**metadata, 'fidelity': 0.75 * (0.82 + 0.02 * i) ** depth})
            after_rows.append({**metadata, 'fidelity': 0.91 * (0.96 + 0.01 * i) ** depth})
    before = pd.DataFrame(before_rows)
    after = pd.DataFrame(after_rows)
    characterization = XEBCharacterizationResult(optimization_results={}, final_params=final_params, fidelities_df=after)
    result = before_and_after_characterization(before, characterization)
    assert result.index.name == 'pair'
    assert len(result) == 2
    for i, pair in enumerate(pairs):
        row = result.loc[[pair]].iloc[0]
        assert row['layer_i'] == i
        assert row['pair_i'] == 0
        assert row['a_0'] == pytest.approx(0.75, abs=1e-08)
        assert row['a_c'] == pytest.approx(0.91, abs=1e-08)
        assert row['layer_fid_0'] == pytest.approx(0.82 + 0.02 * i, abs=1e-08)
        assert row['layer_fid_c'] == pytest.approx(0.96 + 0.01 * i, abs=1e-08)
        assert row['layer_fid_c'] > row['layer_fid_0']
        assert row['characterized_angles'] == final_params[pair]
        assert row['theta'] == final_params[pair]['theta']
        assert row['phi'] == final_params[pair]['phi']
        np.testing.assert_array_equal(row['cycle_depths_0'], depths)
        np.testing.assert_array_equal(row['cycle_depths_c'], depths)
        np.testing.assert_allclose(row['fidelities_0'], 0.75 * (0.82 + 0.02 * i) ** depths, atol=1e-14)
        np.testing.assert_allclose(row['fidelities_c'], 0.91 * (0.96 + 0.01 * i) ** depths, atol=1e-14)

# === Segment 1 ===
import itertools
import cirq
import numpy as np
import pytest
import sympy
from cirq.experiments.xeb_fitting import XEBPhasedFSimCharacterizationOptions

@pytest.mark.parametrize('flags', list(itertools.product([False, True], repeat=5)))
def test_options_simplex_parameterization_and_resolution_s1_1(flags):
    angle_names = ('theta', 'zeta', 'chi', 'gamma', 'phi')
    angle_values = (0.31, -0.17, 0.23, -0.11, 0.43)
    options = XEBPhasedFSimCharacterizationOptions(**{f'{name}_default': value for name, value in zip(angle_names, angle_values)}, **{f'characterize_{name}': flag for name, flag in zip(angle_names, flags)})
    simplex, names = options.get_initial_simplex_and_names(initial_simplex_step_size=0.037)
    expected_names = [name for name, flag in zip(angle_names, flags) if flag]
    initial = np.array([value for value, flag in zip(angle_values, flags) if flag], dtype=float)
    assert names == expected_names
    assert simplex.shape == (len(names) + 1, len(names))
    np.testing.assert_array_equal(simplex[0], initial)
    np.testing.assert_allclose(simplex[1:] - simplex[0], 0.037 * np.eye(len(names)), rtol=0, atol=1e-15)
    gate = options.get_parameterized_gate()
    assert isinstance(gate, cirq.PhasedFSimGate)
    actual_symbols = set()
    for name, flag, value in zip(angle_names, flags, angle_values):
        angle = getattr(gate, name)
        if flag:
            assert angle == sympy.Symbol(name)
            actual_symbols.update(sympy.sympify(angle).free_symbols)
        else:
            assert angle == value
    assert actual_symbols == {sympy.Symbol(name) for name in expected_names}
    resolver = cirq.ParamResolver(dict(zip(angle_names, angle_values)))
    resolved = cirq.resolve_parameters(gate, resolver)
    for name, value in zip(angle_names, angle_values):
        assert getattr(resolved, name) == pytest.approx(value, rel=0, abs=1e-15)
    expected_gate = cirq.PhasedFSimGate(**dict(zip(angle_names, angle_values)))
    np.testing.assert_allclose(cirq.unitary(resolved), cirq.unitary(expected_gate), rtol=0, atol=1e-14)

# === Segment 2 ===
import dataclasses
from concurrent.futures import ThreadPoolExecutor
from unittest import mock
import cirq
import numpy as np
import pandas as pd
import pytest
import sympy
from scipy.optimize import OptimizeResult
from cirq.experiments import xeb_fitting as xf

@pytest.mark.parametrize('representation', ['native', 'matrix', 'inverse_matrix'])
def test_qsc_noobs_r1_phase_rich_angle_extraction_s2_1(representation):
    theta, zeta, chi, gamma, phi = (0.37, -0.23, 0.41, 0.19, -0.53)
    expected = np.array([[1, 0, 0, 0], [0, np.exp(-1j * (gamma + zeta)) * np.cos(theta), -1j * np.exp(-1j * (gamma - chi)) * np.sin(theta), 0], [0, -1j * np.exp(-1j * (gamma + chi)) * np.sin(theta), np.exp(-1j * (gamma - zeta)) * np.cos(theta), 0], [0, 0, 0, np.exp(-1j * (2 * gamma + phi))]], dtype=complex)
    native = cirq.PhasedFSimGate(theta=theta, zeta=zeta, chi=chi, gamma=gamma, phi=phi)
    np.testing.assert_allclose(cirq.unitary(native), expected, atol=1e-14)
    assert not np.allclose(expected, expected.T)
    assert not np.allclose(expected, expected.conj().T)
    if representation == 'native':
        gate = native
    elif representation == 'matrix':
        gate = cirq.MatrixGate(expected)
    else:
        expected = expected.conj().T
        gate = cirq.MatrixGate(expected)
    defaults = xf.phased_fsim_angles_from_gate(gate)
    assert set(defaults) == {'theta_default', 'zeta_default', 'chi_default', 'gamma_default', 'phi_default'}
    recovered = cirq.PhasedFSimGate(**{key.removesuffix('_default'): value for key, value in defaults.items()})
    np.testing.assert_allclose(cirq.unitary(recovered), expected, rtol=1e-12, atol=1e-12)
    if representation != 'inverse_matrix':
        for name, value in zip(['theta', 'zeta', 'chi', 'gamma', 'phi'], [theta, zeta, chi, gamma, phi]):
            assert defaults[name + '_default'] == pytest.approx(value, abs=1e-12)

@pytest.mark.parametrize('gate,theta,phi', [(cirq.SQRT_ISWAP, -np.pi / 4, 0), (cirq.SQRT_ISWAP_INV, np.pi / 4, 0), (cirq.FSimGate(theta=0.37, phi=-0.73), 0.37, -0.73), (cirq.ISwapPowGate(exponent=0.31), -0.31 * np.pi / 2, 0)])
def test_qsc_noobs_r1_gate_dispatch_exact_angles_s2_2(gate, theta, phi):
    defaults = xf.phased_fsim_angles_from_gate(gate)
    expected = dict(theta_default=theta, phi_default=phi, zeta_default=0, chi_default=0, gamma_default=0)
    for name, value in expected.items():
        assert defaults[name] == pytest.approx(value, abs=1e-12)
    reconstructed = cirq.PhasedFSimGate(**{name.removesuffix('_default'): value for name, value in defaults.items()})
    np.testing.assert_allclose(cirq.unitary(reconstructed), cirq.unitary(gate), atol=1e-12)

@pytest.mark.parametrize('theta', [0.0, np.pi / 2])
def test_qsc_noobs_r1_unitary_extraction_boundary_reconstruction_s2_3(theta):
    gate = cirq.PhasedFSimGate(theta=theta, zeta=-0.27, chi=0.31, gamma=0.17, phi=-0.43)
    defaults = xf.phased_fsim_angles_from_gate(cirq.MatrixGate(cirq.unitary(gate)))
    recovered = cirq.PhasedFSimGate(**{name.removesuffix('_default'): value for name, value in defaults.items()})
    np.testing.assert_allclose(cirq.unitary(recovered), cirq.unitary(gate), atol=1e-12)

def test_qsc_noobs_r1_unknown_and_nonunitary_gate_rejection_s2_4():
    rng = np.random.default_rng(42)
    z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    q, r = np.linalg.qr(z)
    u = q * (np.diag(r) / np.abs(np.diag(r)))
    gate = cirq.MatrixGate(u)
    assert xf._try_defaults_from_unitary(gate) is None
    with pytest.raises(ValueError, match='Unknown default angles'):
        xf.phased_fsim_angles_from_gate(gate)
    symbolic = cirq.ISwapPowGate(exponent=sympy.Symbol('t'))
    assert xf._try_defaults_from_unitary(symbolic) is None
    with pytest.raises(ValueError, match='Unknown default angles'):
        xf.phased_fsim_angles_from_gate(symbolic)

def test_qsc_noobs_r1_options_default_contracts_and_factory_s2_5():
    empty = xf.XEBPhasedFSimCharacterizationOptions()
    assert empty.defaults_set() is False
    with pytest.raises(ValueError, match='theta_default was not set'):
        empty.get_initial_simplex_and_names()
    partial = dataclasses.replace(empty, theta_default=0.37)
    with pytest.raises(ValueError, match='Some angles are set'):
        partial.defaults_set()
    original = dataclasses.replace(empty, characterize_zeta=False, characterize_phi=False)
    gate = cirq.PhasedFSimGate(theta=0.37, zeta=-0.23, chi=0.41, gamma=0.19, phi=-0.53)
    updated = original.with_defaults_from_gate(gate)
    assert original.theta_default is None
    assert updated.characterize_zeta is False
    assert updated.characterize_phi is False
    assert updated.defaults_set() is True
    np.testing.assert_allclose([updated.theta_default, updated.zeta_default, updated.chi_default, updated.gamma_default, updated.phi_default], [0.37, -0.23, 0.41, 0.19, -0.53])
    factory = xf.SqrtISwapXEBOptions(characterize_gamma=False)
    assert factory.characterize_gamma is False
    np.testing.assert_allclose([factory.theta_default, factory.zeta_default, factory.chi_default, factory.gamma_default, factory.phi_default], [-np.pi / 4, 0, 0, 0, 0])
    with pytest.raises(dataclasses.FrozenInstanceError):
        updated.theta_default = 0.5

@pytest.mark.parametrize('use_family', [False, True])
def test_qsc_noobs_r1_parameterize_circuit_preserves_untargeted_phases_s2_6(use_family):
    a, b = cirq.LineQubit.range(2)
    source_gate = cirq.PhasedFSimGate(theta=0.37, zeta=-0.23, chi=0.41, gamma=0.19, phi=-0.53)
    circuit = cirq.Circuit(cirq.Moment([cirq.rx(0.31)(a), cirq.ry(-0.47)(b)]), cirq.Moment([source_gate(b, a)]), cirq.Moment([cirq.CZ(a, b)]), cirq.Moment([cirq.rz(0.73)(a), cirq.rx(-0.29)(b)]))
    options = xf.XEBPhasedFSimCharacterizationOptions().with_defaults_from_gate(source_gate)
    family = cirq.GateFamily(cirq.CZ) if use_family else None
    result = xf.parameterize_circuit(circuit, options, target_gatefamily=family)
    assert len(result) == len(circuit)
    assert result[0] == circuit[0]
    assert result[3] == circuit[3]
    assert tuple(result[1].operations)[0].qubits == (b, a)
    replacement = options.get_parameterized_gate()
    assert tuple(result[1].operations) == (replacement(b, a),)
    assert tuple(result[2].operations) == (replacement(a, b) if use_family else cirq.CZ(a, b),)
    params = dict(theta=0.37, zeta=-0.23, chi=0.41, gamma=0.19, phi=-0.53)
    resolved = cirq.resolve_parameters(result, params)
    reference = circuit.copy()
    if use_family:
        reference = cirq.Circuit(circuit[0], circuit[1], cirq.Moment([source_gate(a, b)]), circuit[3])
    u = resolved.unitary(qubit_order=[a, b])
    ref = reference.unitary(qubit_order=[a, b])
    assert abs(np.trace(ref.conj().T @ u)) / 4 == pytest.approx(1, abs=1e-12)
    p = np.kron(cirq.unitary(cirq.Y), cirq.unitary(cirq.X))
    q = np.kron(cirq.unitary(cirq.Z), cirq.unitary(cirq.Y))
    np.testing.assert_allclose(np.trace(u.conj().T @ p @ u @ q), np.trace(ref.conj().T @ p @ ref @ q), atol=1e-12)

@pytest.mark.parametrize('parallel_metadata', [False, True])
def test_qsc_noobs_r1_benchmark_least_squares_and_variance_s2_7(parallel_metadata):
    a, b = cirq.LineQubit.range(2)
    pure = [np.array([0.11, 0.23, 0.29, 0.37]), np.array([0.43, 0.07, 0.31, 0.19]), np.array([0.17, 0.51, 0.13, 0.19]), np.array([0.29, 0.09, 0.47, 0.15])]
    sampled = [0.71 * pure[0] + 0.29 / 4, 0.49 * pure[1] + 0.51 / 4, 0.63 * pure[2] + 0.37 / 4, 0.82 * pure[3] + 0.18 / 4]
    index = pd.MultiIndex.from_tuples([(0, 1), (1, 1), (0, 3), (1, 3)], names=['circuit_i', 'cycle_depth'])
    samples = pd.DataFrame({'sampled_probs': sampled, 'pair': [(a, b)] * 4}, index=index)
    if parallel_metadata:
        samples['layer_i'] = 7
        samples['pair_i'] = 2
    simulated = pd.DataFrame({'pure_probs': pure}, index=index)
    resolver = {'theta': 0.37}
    sentinel_pool = object()
    with mock.patch.object(xf, 'simulate_2q_xeb_circuits', return_value=simulated) as sim:
        result = xf.benchmark_2q_xeb_fidelities(samples, [], param_resolver=resolver, pool=sentinel_pool)
    assert sim.call_args.kwargs['param_resolver'] == resolver
    assert sim.call_args.kwargs['pool'] is sentinel_pool
    np.testing.assert_array_equal(sim.call_args.kwargs['cycle_depths'], [1, 3])
    assert len(result) == 2
    for depth, indices in [(1, [0, 1]), (3, [2, 3])]:
        row = result.loc[result.cycle_depth == depth].iloc[0]
        x = np.array([np.dot(pure[i], pure[i]) - 0.25 for i in indices])
        y = np.array([np.dot(pure[i], sampled[i]) - 0.25 for i in indices])
        variance_terms = np.array([np.sum(pure[i] ** 3 * (1 - pure[i])) for i in indices])
        assert row.fidelity == pytest.approx(np.dot(x, y) / np.dot(x, x))
        assert row.fidelity_variance == pytest.approx(np.dot(variance_terms, x ** 2) / np.dot(x, x) ** 2)
        assert row['pair'] == (a, b)
        if parallel_metadata:
            assert row.layer_i == 7
            assert row.pair_i == 2

@pytest.mark.parametrize('depths,match', [([], 'non-empty'), ([2], 'not available')])
def test_qsc_noobs_r1_benchmark_depth_preconditions_s2_8(depths, match):
    index = pd.MultiIndex.from_tuples([(0, 1)], names=['circuit_i', 'cycle_depth'])
    samples = pd.DataFrame({'sampled_probs': [np.array([0.1, 0.2, 0.3, 0.4])]}, index=index)
    with mock.patch.object(xf, 'simulate_2q_xeb_circuits') as sim:
        with pytest.raises(ValueError, match=match):
            xf.benchmark_2q_xeb_fidelities(samples, [], cycle_depths=depths)
        sim.assert_not_called()

@pytest.mark.parametrize('threaded', [False, True])
def test_qsc_noobs_r1_by_pair_partition_and_merge_s2_9(threaded):
    a, b, c = cirq.LineQubit.range(3)
    pairs = [(a, b), (b, c)]
    samples = pd.DataFrame({'pair': [pairs[0], pairs[1], pairs[0]], 'marker': [2, 5, 7]})
    options = xf.SqrtISwapXEBOptions()
    results = {pair: xf.XEBCharacterizationResult(optimization_results={pair: OptimizeResult(x=np.array([value]))}, final_params={pair: {'theta': value}}, fidelities_df=pd.DataFrame({'pair': [pair], 'fidelity': [value]})) for pair, value in zip(pairs, [0.37, 0.73])}

    def characterize(**kwargs):
        subset = kwargs['sampled_df']
        pair, = subset['pair'].unique()
        assert subset.marker.tolist() == ([2, 7] if pair == pairs[0] else [5])
        assert kwargs['parameterized_circuits'] == []
        assert kwargs['cycle_depths'] == [1, 3]
        assert kwargs['options'] is options
        assert kwargs['initial_simplex_step_size'] == 0.071
        assert kwargs['xatol'] == 0.002
        assert kwargs['fatol'] == 0.004
        assert kwargs['verbose'] is False
        assert kwargs['pool'] is None
        return results[pair]
    with mock.patch.object(xf, 'characterize_phased_fsim_parameters_with_xeb', side_effect=characterize):
        with ThreadPoolExecutor(max_workers=2) as executor:
            result = xf.characterize_phased_fsim_parameters_with_xeb_by_pair(samples, [], [1, 3], options, initial_simplex_step_size=0.071, xatol=0.002, fatol=0.004, pool=executor if threaded else None)
    assert result.final_params == {pair: results[pair].final_params[pair] for pair in pairs}
    assert set(result.optimization_results) == set(pairs)
    assert result.fidelities_df['pair'].tolist() == pairs
    np.testing.assert_allclose(result.fidelities_df.fidelity, [0.37, 0.73])

def test_qsc_noobs_r1_exponential_fit_exact_and_nonpositive_boundaries_s2_10():
    depths = np.array([0, 1, 2, 4, 7, 11])
    expected = 0.83 * np.power(0.937, depths)
    np.testing.assert_allclose(xf.exponential_decay(depths, 0.83, 0.937), expected)
    a, fidelity, a_std, fidelity_std = xf._fit_exponential_decay(depths, expected)
    assert a == pytest.approx(0.83, abs=1e-07)
    assert fidelity == pytest.approx(0.937, abs=1e-07)
    assert 0 <= a_std < 1e-07
    assert 0 <= fidelity_std < 1e-07
    for values in [[0, -0.1, -0.3], [-0.2, 0.7, 0]]:
        assert xf._fit_exponential_decay([1, 2, 3], values) == (0, 0, np.inf, np.inf)

@pytest.mark.parametrize('layer_metadata', [False, True])
def test_qsc_noobs_r1_decay_grouping_uncertainties_and_before_after_s2_11(layer_metadata):
    a, b, c = cirq.LineQubit.range(3)
    pairs = [(a, b), (b, c)]
    depths = np.array([0, 1, 3, 5, 8])
    rows_before, rows_after = ([], [])
    for i, pair in enumerate(pairs):
        for j, depth in enumerate(depths):
            metadata = {'pair': pair, 'cycle_depth': depth, 'fidelity_variance': 0.0001 * (j + 1)}
            if layer_metadata:
                metadata.update(layer_i=2, pair_i=i)
            rows_before.append(dict(metadata, fidelity=(0.81 + 0.03 * i) * (0.91 + 0.02 * i) ** depth))
            rows_after.append(dict(metadata, fidelity=(0.87 + 0.02 * i) * (0.96 + 0.01 * i) ** depth))
    before = pd.DataFrame(rows_before)
    after = pd.DataFrame(rows_after)
    fits = xf.fit_exponential_decays(before)
    for i, pair in enumerate(pairs):
        key = (2, i, pair) if layer_metadata else pair
        row = fits.loc[[key]].iloc[0]
        assert row.a == pytest.approx(0.81 + 0.03 * i, abs=1e-07)
        assert row.layer_fid == pytest.approx(0.91 + 0.02 * i, abs=1e-07)
        np.testing.assert_array_equal(row.cycle_depths, depths)
        np.testing.assert_allclose(row.fidelities, (0.81 + 0.03 * i) * (0.91 + 0.02 * i) ** depths)
        np.testing.assert_allclose(row.layer_fid_std, np.sqrt(0.0001 * np.arange(1, 6)), atol=1e-09)
    params = {pairs[0]: {'theta': 0.37, 'chi': -0.23}, pairs[1]: {'theta': -0.41, 'chi': 0.19}}
    characterization = xf.XEBCharacterizationResult({}, params, after)
    joined = xf.before_and_after_characterization(before, characterization)
    for i, pair in enumerate(pairs):
        row = joined.loc[[pair]].iloc[0]
        assert row.a_0 == pytest.approx(0.81 + 0.03 * i, abs=1e-07)
        assert row.a_c == pytest.approx(0.87 + 0.02 * i, abs=1e-07)
        assert row.layer_fid_0 == pytest.approx(0.91 + 0.02 * i, abs=1e-07)
        assert row.layer_fid_c == pytest.approx(0.96 + 0.01 * i, abs=1e-07)
        assert row.characterized_angles == params[pair]
        assert row.theta == params[pair]['theta']
        assert row.chi == params[pair]['chi']
    no_variance = xf.fit_exponential_decays(before.drop(columns='fidelity_variance'))
    for value in no_variance.layer_fid_std:
        assert 0 <= value < 1e-07

# === Segment 3 ===
import cirq
import numpy as np
import pytest
import sympy
from cirq.experiments import xeb_fitting as xf

@pytest.mark.parametrize('mask', range(32))
def test_qsc_noobs_r1_options_every_parameter_subset_s3_1(mask):
    names = ['theta', 'zeta', 'chi', 'gamma', 'phi']
    values = [0.37, -0.23, 0.41, 0.19, -0.53]
    flags = [bool(mask & 1 << i) for i in range(5)]
    kwargs = {**{f'{name}_default': value for name, value in zip(names, values)}, **{f'characterize_{name}': flag for name, flag in zip(names, flags)}}
    options = xf.XEBPhasedFSimCharacterizationOptions(**kwargs)
    assert options.defaults_set() is True
    assert list(options._iter_angles()) == [(flag, value, sympy.Symbol(name)) for flag, value, name in zip(flags, values, names)]
    assert list(options._iter_angles_for_characterization()) == [(value, sympy.Symbol(name)) for flag, value, name in zip(flags, values, names) if flag]
    simplex, actual_names = options.get_initial_simplex_and_names(0.073)
    selected = np.array([value for value, flag in zip(values, flags) if flag])
    assert actual_names == [name for name, flag in zip(names, flags) if flag]
    expected = np.tile(selected, (len(selected) + 1, 1))
    if len(selected):
        expected[1:] += 0.073 * np.eye(len(selected))
    assert simplex.shape == expected.shape
    np.testing.assert_allclose(simplex, expected, atol=1e-15)
    gate = options.get_parameterized_gate()
    for name, value, flag in zip(names, values, flags):
        angle = getattr(gate, name)
        if flag:
            assert angle == sympy.Symbol(name)
        else:
            np.testing.assert_allclose(float(angle), value, rtol=0, atol=1e-14)
    resolved = cirq.resolve_parameters(gate, dict(zip(names, values)))
    reference = cirq.PhasedFSimGate(**dict(zip(names, values)))
    np.testing.assert_allclose(cirq.unitary(resolved), cirq.unitary(reference), atol=1e-14)
    assert options._json_dict_() == kwargs
    assert cirq.read_json(json_text=cirq.to_json(options)) == options

# === Segment 4 ===
import itertools
import cirq
import numpy as np
import pytest
from cirq.experiments import xeb_fitting

@pytest.mark.parametrize('mask', list(itertools.product([False, True], repeat=5)))
def test_qsc_noobs_r2_every_characterization_subset_s4_1(mask):
    names = ['theta', 'zeta', 'chi', 'gamma', 'phi']
    values = [0.37, -0.23, 0.41, -0.19, 0.73]
    kwargs = {f'{name}_default': value for name, value in zip(names, values)}
    kwargs.update({f'characterize_{name}': flag for name, flag in zip(names, mask)})
    options = xeb_fitting.XEBPhasedFSimCharacterizationOptions(**kwargs)
    selected = [name for name, flag in zip(names, mask) if flag]
    x0 = np.array([value for value, flag in zip(values, mask) if flag])
    simplex, actual_names = options.get_initial_simplex_and_names(0.071)
    assert actual_names == selected
    expected = np.tile(x0, (len(selected) + 1, 1))
    expected[1:] += 0.071 * np.eye(len(selected))
    np.testing.assert_allclose(simplex, expected, rtol=0, atol=1e-15)
    assert options.defaults_set() is True
    assert list(options._iter_angles()) == [(flag, value, getattr(xeb_fitting, f'{name.upper()}_SYMBOL')) for name, flag, value in zip(names, mask, values)]
    gate = options.get_parameterized_gate()
    for name, flag, value in zip(names, mask, values):
        angle = getattr(gate, name)
        if flag:
            assert angle == getattr(xeb_fitting, f'{name.upper()}_SYMBOL')
        else:
            np.testing.assert_allclose(angle, value, rtol=0, atol=1e-15)
    resolver = dict(zip(names, values))
    resolved = cirq.PhasedFSimGate(**{name: cirq.resolve_parameters(getattr(gate, name), resolver) for name in names})
    reference = cirq.PhasedFSimGate(**dict(zip(names, values)))
    u = cirq.unitary(resolved)
    ref = cirq.unitary(reference)
    assert u.shape == ref.shape == (4, 4)
    np.testing.assert_allclose(abs(np.trace(ref.conj().T @ u)) / 4, 1.0, rtol=1e-12, atol=1e-12)
    p = np.kron(cirq.unitary(cirq.Y), np.eye(2))
    q = np.kron(cirq.unitary(cirq.X), cirq.unitary(cirq.Z))
    np.testing.assert_allclose(np.real(np.trace(u.conj().T @ p @ u @ q)) / 4, np.real(np.trace(ref.conj().T @ p @ ref @ q)) / 4, rtol=1e-12, atol=1e-12)
