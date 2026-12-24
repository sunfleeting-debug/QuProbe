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
import itertools
from concurrent.futures import ThreadPoolExecutor
from unittest import mock
import cirq
import numpy as np
import pandas as pd
import pytest
import sympy
from cirq.experiments import xeb_fitting

@pytest.mark.parametrize('gate,theta,phi', [(cirq.SQRT_ISWAP, -np.pi / 4, 0.0), (cirq.SQRT_ISWAP_INV, np.pi / 4, 0.0), (cirq.ISWAP ** 0.37, -0.37 * np.pi / 2, 0.0), (cirq.FSimGate(theta=0.37, phi=-0.61), 0.37, -0.61), (cirq.FSimGate(theta=-0.43, phi=0.57), -0.43, 0.57)])
def test_qsc_r2_known_gate_defaults_have_exact_phase_conventions_s2_1(gate, theta, phi):
    defaults = xeb_fitting.phased_fsim_angles_from_gate(gate)
    assert set(defaults) == {'theta_default', 'zeta_default', 'chi_default', 'gamma_default', 'phi_default'}
    values = np.array([defaults['theta_default'], defaults['zeta_default'], defaults['chi_default'], defaults['gamma_default'], defaults['phi_default']], dtype=float)
    np.testing.assert_allclose(values, [theta, 0, 0, 0, phi], rtol=0, atol=1e-12)
    expected = np.array([[1, 0, 0, 0], [0, np.cos(theta), -1j * np.sin(theta), 0], [0, -1j * np.sin(theta), np.cos(theta), 0], [0, 0, 0, np.exp(-1j * phi)]], dtype=complex)
    reconstructed = cirq.PhasedFSimGate(theta=values[0], zeta=values[1], chi=values[2], gamma=values[3], phi=values[4])
    np.testing.assert_allclose(cirq.unitary(gate), expected, rtol=0, atol=1e-12)
    np.testing.assert_allclose(cirq.unitary(reconstructed), expected, rtol=0, atol=1e-12)

@pytest.mark.parametrize('full_exchange', [False, True])
def test_qsc_r2_unitary_defaults_handle_exact_zero_blocks_and_adjoint_s2_2(full_exchange):
    c, s = (0.0, 1.0) if full_exchange else (1.0, 0.0)
    zeta, chi, gamma, phi = (-0.27, 0.43, 0.19, -0.31)
    unitary = np.array([[1, 0, 0, 0], [0, np.exp(-1j * (gamma + zeta)) * c, -1j * np.exp(-1j * (gamma - chi)) * s, 0], [0, -1j * np.exp(-1j * (gamma + chi)) * s, np.exp(-1j * (gamma - zeta)) * c, 0], [0, 0, 0, np.exp(-1j * (2 * gamma + phi))]], dtype=complex)
    for expected in (unitary, unitary.conj().T):
        defaults = xeb_fitting.phased_fsim_angles_from_gate(cirq.MatrixGate(expected))
        recovered = cirq.PhasedFSimGate(theta=defaults['theta_default'], zeta=defaults['zeta_default'], chi=defaults['chi_default'], gamma=defaults['gamma_default'], phi=defaults['phi_default'])
        np.testing.assert_allclose(cirq.unitary(recovered), expected, rtol=0, atol=1e-12)

def test_qsc_r2_unknown_unitary_and_unresolved_gate_reject_default_inference_s2_3():
    rng = np.random.default_rng(42)
    z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    q, r = np.linalg.qr(z)
    phases = np.diag(r) / np.abs(np.diag(r))
    generic_unitary = q * phases
    np.testing.assert_allclose(generic_unitary.conj().T @ generic_unitary, np.eye(4), atol=1e-12)
    options = xeb_fitting.XEBPhasedFSimCharacterizationOptions()
    for gate in (cirq.MatrixGate(generic_unitary), cirq.CZ ** sympy.Symbol('unresolved_exponent')):
        with pytest.raises(ValueError, match='Unknown default angles'):
            xeb_fitting.phased_fsim_angles_from_gate(gate)
        with pytest.raises(ValueError, match='Unknown default angles'):
            options.with_defaults_from_gate(gate)
    assert options.defaults_set() is False

@pytest.mark.parametrize('missing', ['theta', 'zeta', 'chi', 'gamma', 'phi'])
def test_qsc_r2_each_missing_characterized_default_has_an_explicit_error_s2_4(missing):
    defaults = {'theta_default': 0.37, 'zeta_default': -0.23, 'chi_default': 0.41, 'gamma_default': -0.19, 'phi_default': 0.61}
    defaults[f'{missing}_default'] = None
    options = xeb_fitting.XEBPhasedFSimCharacterizationOptions(**defaults)
    with pytest.raises(ValueError, match=f'{missing}_default was not set\\.'):
        options.get_initial_simplex_and_names()
    with pytest.raises(ValueError, match=missing):
        options.defaults_set()

def test_qsc_r2_optimizer_options_and_mean_loss_use_physical_gate_parameters_s2_5():

    def reference_matrix(values):
        theta, zeta, chi, gamma, phi = values
        c, s = (np.cos(theta), np.sin(theta))
        return np.array([[1, 0, 0, 0], [0, np.exp(-1j * (gamma + zeta)) * c, -1j * np.exp(-1j * (gamma - chi)) * s, 0], [0, -1j * np.exp(-1j * (gamma + chi)) * s, np.exp(-1j * (gamma - zeta)) * c, 0], [0, 0, 0, np.exp(-1j * (2 * gamma + phi))]], dtype=complex)
    q0, q1 = cirq.LineQubit.range(2)
    pair = (q0, q1)
    defaults = np.array([0.26, -0.29, 0.31, 0.17, -0.43])
    target_values = defaults.copy()
    target_values[[0, 2]] = [0.49, -0.27]
    target = reference_matrix(target_values)
    options = xeb_fitting.XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=True, characterize_gamma=False, characterize_phi=False, theta_default=defaults[0], zeta_default=defaults[1], chi_default=defaults[2], gamma_default=defaults[3], phi_default=defaults[4])

    def preparation(angle, phase):
        c, s = (np.cos(angle / 2), np.sin(angle / 2))
        return np.diag([np.exp(-0.5j * phase), np.exp(0.5j * phase)]) @ np.array([[c, -s], [s, c]], dtype=complex)
    prep0, prep1 = (preparation(0.73, 0.41), preparation(1.13, -0.37))
    initial_state = np.kron(prep0[:, 0], prep1[:, 0])
    depths = np.array([1, 2, 3])
    moments = [cirq.Moment([cirq.MatrixGate(prep0)(q0), cirq.MatrixGate(prep1)(q1)])]
    for _ in range(int(depths.max())):
        moments.extend([cirq.Moment([options.get_parameterized_gate()(q0, q1)]), cirq.Moment([cirq.I(q0), cirq.I(q1)])])
    parameterized_circuits = [cirq.Circuit(moments)]
    samples = pd.DataFrame({'pair': [pair] * len(depths), 'sampled_probs': [np.abs(np.linalg.matrix_power(target, int(d)) @ initial_state) ** 2 for d in depths]}, index=pd.MultiIndex.from_tuples([(0, int(d)) for d in depths], names=['circuit_i', 'cycle_depth']))
    scales = np.array([0.83, 0.77, 0.71])
    step, xatol, fatol = (0.17, 2.5e-07, 6e-11)
    expected_x0 = defaults[[0, 2]]
    expected_simplex = np.vstack([expected_x0, expected_x0 + step * np.eye(2)])
    observed_calls = []

    def expected_loss(vector):
        values = defaults.copy()
        values[[0, 2]] = vector
        process_fidelity = abs(np.trace(target.conj().T @ reference_matrix(values))) ** 2 / 16
        return 1 - np.mean(scales * process_fidelity ** depths)

    def benchmark(sampled_df, circuits, cycle_depths=None, param_resolver=None, pool=None):
        assert sampled_df is samples
        assert circuits is parameterized_circuits
        np.testing.assert_array_equal(cycle_depths, depths)
        assert set(param_resolver) == {'theta', 'chi'}
        observed_calls.append((dict(param_resolver), pool))
        parameterized_gate = next((op.gate for op in circuits[0].all_operations() if isinstance(op.gate, cirq.PhasedFSimGate)))
        candidate = cirq.unitary(cirq.resolve_parameters(parameterized_gate, param_resolver))
        values = defaults.copy()
        values[[0, 2]] = [param_resolver['theta'], param_resolver['chi']]
        np.testing.assert_allclose(candidate, reference_matrix(values), rtol=0, atol=1e-12)
        process_fidelity = abs(np.trace(target.conj().T @ candidate)) ** 2 / 16
        return pd.DataFrame({'pair': [pair] * len(depths), 'cycle_depth': depths, 'fidelity': scales * process_fidelity ** depths})
    real_minimize = xeb_fitting.optimize.minimize

    def recording_minimize(fun, x0, options, method):
        assert method == 'nelder-mead'
        np.testing.assert_allclose(x0, expected_x0, rtol=0, atol=1e-15)
        np.testing.assert_allclose(options['initial_simplex'], expected_simplex, rtol=0, atol=1e-15)
        assert options['xatol'] == xatol
        assert options['fatol'] == fatol
        losses = [fun(vertex) for vertex in options['initial_simplex']]
        np.testing.assert_allclose(losses, [expected_loss(vertex) for vertex in expected_simplex], rtol=0, atol=1e-12)
        assert np.ptp(losses) > 0.001
        return real_minimize(fun, x0=x0, options=options, method=method)
    with ThreadPoolExecutor(max_workers=1) as executor:
        with mock.patch.object(xeb_fitting, 'benchmark_2q_xeb_fidelities', side_effect=benchmark), mock.patch.object(xeb_fitting.optimize, 'minimize', side_effect=recording_minimize) as minimize_mock:
            result = xeb_fitting.characterize_phased_fsim_parameters_with_xeb(samples, parameterized_circuits, depths, options, initial_simplex_step_size=step, xatol=xatol, fatol=fatol, verbose=False, pool=executor)
        assert all((pool is executor for _, pool in observed_calls[:-1]))
    assert minimize_mock.call_count == 1
    assert set(result.optimization_results) == {pair}
    assert set(result.final_params) == {pair}
    assert set(result.final_params[pair]) == {'theta', 'chi'}
    optimization_result = result.optimization_results[pair]
    assert optimization_result.success
    np.testing.assert_allclose(optimization_result.x, target_values[[0, 2]], rtol=0, atol=2e-06)
    np.testing.assert_allclose(optimization_result.fun, 1 - scales.mean(), rtol=0, atol=1e-10)
    assert observed_calls[-1][0] == result.final_params[pair]
    np.testing.assert_allclose(cirq.unitary(cirq.resolve_parameters(options.get_parameterized_gate(), result.final_params[pair])), target, rtol=0, atol=2e-06)
    np.testing.assert_array_equal(result.fidelities_df['cycle_depth'], depths)
    np.testing.assert_allclose(result.fidelities_df['fidelity'], scales, rtol=0, atol=1e-09)
    assert result.fidelities_df['pair'].tolist() == [pair] * len(depths)

@pytest.mark.parametrize('layered', [False, True])
@pytest.mark.parametrize('with_variance', [False, True])
def test_qsc_r2_decay_records_preserve_every_group_value_and_exact_model_s2_6(layered, with_variance):
    q0, q1, q2 = cirq.LineQubit.range(3)
    specifications = [(0, 0, (q0, q1), 0.84, 0.93), (0, 1, (q1, q2), 0.72, 0.87)]
    if layered:
        specifications.append((1, 0, (q0, q1), 0.66, 0.9))
    base_depths = np.array([5, 1, 7, 3, 9, 2])
    expected = {}
    records = []
    for group_i, (layer_i, pair_i, pair, a, layer_fid) in enumerate(specifications):
        depths = np.roll(base_depths, group_i)
        fidelities = a * layer_fid ** depths
        variances = (group_i + 1) * 1e-05 * np.array([0, 1, 4, 2, 8, 3])
        key = (layer_i, pair_i, pair) if layered else pair
        expected[key] = (a, layer_fid, depths, fidelities, variances)
        for depth, fidelity, variance in zip(depths, fidelities, variances):
            record = {'pair': pair, 'cycle_depth': int(depth), 'fidelity': fidelity}
            if layered:
                record.update(layer_i=layer_i, pair_i=pair_i)
            if with_variance:
                record['fidelity_variance'] = variance
            records.append(record)
    fitted = xeb_fitting.fit_exponential_decays(pd.DataFrame(records))
    assert fitted.index.names == (['layer_i', 'pair_i', 'pair'] if layered else ['pair'])
    assert set(fitted.index) == set(expected)
    assert set(fitted.columns) == {'a', 'layer_fid', 'cycle_depths', 'fidelities', 'a_std', 'layer_fid_std'}
    for key, record in fitted.iterrows():
        a, layer_fid, depths, fidelities, variances = expected[key]
        np.testing.assert_allclose(record['a'], a, rtol=0, atol=1e-09)
        np.testing.assert_allclose(record['layer_fid'], layer_fid, rtol=0, atol=1e-09)
        np.testing.assert_array_equal(record['cycle_depths'], depths)
        np.testing.assert_array_equal(record['fidelities'], fidelities)
        assert record['a_std'] >= 0
        np.testing.assert_allclose(record['a_std'], 0, rtol=0, atol=1e-09)
        np.testing.assert_allclose(record['layer_fid_std'], np.sqrt(variances) if with_variance else 0, rtol=0, atol=1e-09)
        np.testing.assert_allclose(record['a'] * record['layer_fid'] ** record['cycle_depths'], record['fidelities'], rtol=0, atol=1e-09)

def test_qsc_r2_decay_uncertainties_match_analytic_jacobian_and_quadrature_s2_7():
    depths = np.array([1, 2, 4, 5, 7, 9, 11])
    a, layer_fid = (0.86, 0.92)
    powers = layer_fid ** depths
    jacobian = np.column_stack([powers, a * depths * layer_fid ** (depths - 1)])
    raw_noise = np.array([0.004, -0.006, 0.003, 0.007, -0.005, 0.002, -0.004])
    noise = raw_noise - jacobian @ np.linalg.solve(jacobian.T @ jacobian, jacobian.T @ raw_noise)
    np.testing.assert_allclose(jacobian.T @ noise, 0, rtol=0, atol=1e-15)
    fidelities = a * powers + noise
    covariance = noise @ noise / (len(depths) - 2) * np.linalg.inv(jacobian.T @ jacobian)
    expected_std = np.sqrt(np.diag(covariance))
    assert np.all(expected_std > 1e-05)
    variances = np.array([0, 2e-06, 1e-05, 4e-06, 3e-05, 5e-07, 7e-06])
    pair = tuple(cirq.LineQubit.range(2))
    frame = pd.DataFrame({'pair': [pair] * len(depths), 'cycle_depth': depths, 'fidelity': fidelities, 'fidelity_variance': variances})
    record = xeb_fitting.fit_exponential_decays(frame).iloc[0]
    bare = xeb_fitting.fit_exponential_decays(frame.drop(columns='fidelity_variance')).iloc[0]
    np.testing.assert_allclose(record['a'], a, rtol=0, atol=5e-07)
    np.testing.assert_allclose(record['layer_fid'], layer_fid, rtol=0, atol=5e-07)
    np.testing.assert_array_equal(record['cycle_depths'], depths)
    np.testing.assert_array_equal(record['fidelities'], fidelities)
    np.testing.assert_allclose(record['a_std'], expected_std[0], rtol=0.0001, atol=1e-09)
    np.testing.assert_allclose(bare['layer_fid_std'], expected_std[1], rtol=0.0001, atol=1e-09)
    np.testing.assert_allclose(record['layer_fid_std'], np.sqrt(expected_std[1] ** 2 + variances), rtol=0.0001, atol=1e-09)
    for name in ('a', 'layer_fid', 'a_std'):
        np.testing.assert_allclose(record[name], bare[name], rtol=0, atol=1e-12)
    np.testing.assert_allclose(record['layer_fid_std'] ** 2, bare['layer_fid_std'] ** 2 + variances, rtol=1e-12, atol=1e-15)

@pytest.mark.parametrize('fidelities', [[0.0, -0.2, 0.0, -0.03], [0.0, 0.27, -0.1, 0.0]])
def test_qsc_r2_decay_records_with_insufficient_positive_data_are_explicit_s2_8(fidelities):
    depths = np.array([4, 1, 7, 2])
    fidelities = np.asarray(fidelities)
    pair = tuple(cirq.LineQubit.range(2))
    frame = pd.DataFrame({'pair': [pair] * len(depths), 'cycle_depth': depths, 'fidelity': fidelities, 'fidelity_variance': [0.0, 1e-05, 4e-05, 2e-05]})
    fitted = xeb_fitting.fit_exponential_decays(frame)
    assert fitted.index.tolist() == [pair]
    record = fitted.iloc[0]
    assert record['a'] == 0
    assert record['layer_fid'] == 0
    np.testing.assert_array_equal(record['cycle_depths'], depths)
    np.testing.assert_array_equal(record['fidelities'], fidelities)
    assert record['a_std'] == np.inf
    np.testing.assert_array_equal(record['layer_fid_std'], np.full(len(depths), np.inf))

# === Segment 3 ===
import itertools
import cirq
import numpy as np
import pytest
from cirq.experiments import xeb_fitting

@pytest.mark.parametrize('matrix_backed', [False, True])
@pytest.mark.parametrize('angles', [(0.37, -0.23, 0.41, -0.19, 0.61), (-0.47, 0.29, -0.31, 0.17, -0.53)])
def test_qsc_r2_all_five_defaults_control_the_correct_matrix_entries_s3_1(matrix_backed, angles):

    def reference_matrix(values):
        theta, zeta, chi, gamma, phi = values
        c, s = (np.cos(theta), np.sin(theta))
        return np.array([[1, 0, 0, 0], [0, np.exp(-1j * (gamma + zeta)) * c, -1j * np.exp(-1j * (gamma - chi)) * s, 0], [0, -1j * np.exp(-1j * (gamma + chi)) * s, np.exp(-1j * (gamma - zeta)) * c, 0], [0, 0, 0, np.exp(-1j * (2 * gamma + phi))]], dtype=complex)
    names = ['theta', 'zeta', 'chi', 'gamma', 'phi']
    expected = reference_matrix(angles)
    native_gate = cirq.PhasedFSimGate(**dict(zip(names, angles)))
    gate = cirq.MatrixGate(expected) if matrix_backed else native_gate
    defaults = xeb_fitting.phased_fsim_angles_from_gate(gate)
    assert set(defaults) == {'theta_default', 'zeta_default', 'chi_default', 'gamma_default', 'phi_default'}
    values = np.array([defaults['theta_default'], defaults['zeta_default'], defaults['chi_default'], defaults['gamma_default'], defaults['phi_default']], dtype=float)
    np.testing.assert_allclose(reference_matrix(values), expected, rtol=0, atol=1e-12)
    if not matrix_backed:
        np.testing.assert_allclose(values, angles, rtol=0, atol=1e-12)
    original_options = xeb_fitting.XEBPhasedFSimCharacterizationOptions()
    options = original_options.with_defaults_from_gate(gate)
    assert original_options.defaults_set() is False
    assert options.defaults_set() is True
    step = 0.137
    simplex, actual_names = options.get_initial_simplex_and_names(step)
    assert actual_names == names
    expected_simplex = np.vstack([values, values + step * np.eye(5)])
    np.testing.assert_allclose(simplex, expected_simplex, rtol=0, atol=1e-14)
    parameterized_gate = options.get_parameterized_gate()
    for vertex in simplex:
        resolved = cirq.resolve_parameters(parameterized_gate, dict(zip(actual_names, vertex)))
        np.testing.assert_allclose(cirq.unitary(resolved), reference_matrix(vertex), rtol=0, atol=1e-12)
    for vertex in simplex[1:]:
        assert np.linalg.norm(reference_matrix(vertex) - expected) > 0.001
    frozen_options = xeb_fitting.XEBPhasedFSimCharacterizationOptions(**{f'characterize_{name}': False for name in names}).with_defaults_from_gate(gate)
    np.testing.assert_allclose(cirq.unitary(frozen_options.get_parameterized_gate()), expected, rtol=0, atol=1e-12)
    empty_simplex, empty_names = frozen_options.get_initial_simplex_and_names(step)
    assert empty_names == []
    np.testing.assert_array_equal(empty_simplex, np.empty((1, 0)))

def test_qsc_r2_parameterization_preserves_asymmetric_qubit_order_and_fixed_phases_s3_2():

    def reference_matrix(values):
        theta, zeta, chi, gamma, phi = values
        c, s = (np.cos(theta), np.sin(theta))
        return np.array([[1, 0, 0, 0], [0, np.exp(-1j * (gamma + zeta)) * c, -1j * np.exp(-1j * (gamma - chi)) * s, 0], [0, -1j * np.exp(-1j * (gamma + chi)) * s, np.exp(-1j * (gamma - zeta)) * c, 0], [0, 0, 0, np.exp(-1j * (2 * gamma + phi))]], dtype=complex)

    def ry(angle):
        c, s = (np.cos(angle / 2), np.sin(angle / 2))
        return np.array([[c, -s], [s, c]], dtype=complex)

    def rz(angle):
        return np.diag([np.exp(-0.5j * angle), np.exp(0.5j * angle)])
    q0, q1 = cirq.LineQubit.range(2)
    defaults = (0.37, -0.23, 0.41, -0.19, 0.61)
    original_wrapped_matrix = reference_matrix((0.21, -0.18, 0.37, 0.11, -0.43))
    wrapped_gate = cirq.MatrixGate(original_wrapped_matrix)
    options = xeb_fitting.XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=True, characterize_gamma=False, characterize_phi=True).with_defaults_from_gate(cirq.PhasedFSimGate(theta=defaults[0], zeta=defaults[1], chi=defaults[2], gamma=defaults[3], phi=defaults[4]))
    circuit = cirq.Circuit(cirq.Moment([cirq.rz(0.37)(q0), cirq.ry(-0.73)(q1)]), cirq.Moment([cirq.FSimGate(theta=0.14, phi=-0.27)(q0, q1)]), cirq.Moment([cirq.ry(0.29)(q0), cirq.rz(-0.47)(q1)]), cirq.Moment([wrapped_gate(q1, q0)]), cirq.Moment([cirq.CZ(q0, q1)]))
    params = {'theta': 0.48, 'chi': -0.32, 'phi': 0.54}
    replacement = reference_matrix((0.48, -0.23, -0.32, -0.19, 0.54))
    swap = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)
    local1 = np.kron(rz(0.37), ry(-0.73))
    local2 = np.kron(ry(0.29), rz(-0.47))
    controlled_z = np.diag([1, 1, 1, -1])
    identity = np.eye(2)
    x = np.array([[0, 1], [1, 0]], dtype=complex)
    y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    z = np.diag([1, -1])
    probes = [np.kron(identity, y), np.kron(x, y), np.kron(y, y), np.kron(z, x)]
    for include_wrapped in (False, True):
        family = cirq.GateFamily(wrapped_gate) if include_wrapped else None
        parameterized = xeb_fitting.parameterize_circuit(circuit, options, target_gatefamily=family)
        assert len(parameterized) == len(circuit)
        assert [op.qubits for op in parameterized.all_operations()] == [op.qubits for op in circuit.all_operations()]
        second_gate = replacement if include_wrapped else original_wrapped_matrix
        expected = controlled_z @ swap @ second_gate @ swap @ local2 @ replacement @ local1
        actual = cirq.unitary(cirq.resolve_parameters(parameterized, params))
        np.testing.assert_allclose(abs(np.trace(expected.conj().T @ actual)) / 4, 1.0, rtol=1e-12, atol=1e-12)
        for p, q in itertools.product(probes, repeat=2):
            actual_transfer = np.real(np.trace(actual.conj().T @ p @ actual @ q)) / 4
            expected_transfer = np.real(np.trace(expected.conj().T @ p @ expected @ q)) / 4
            np.testing.assert_allclose(actual_transfer, expected_transfer, rtol=1e-10, atol=1e-11)
