# === Segment 0 ===
import dataclasses
import cirq
import numpy as np
import pandas as pd
import pytest
from cirq.experiments import xeb_fitting
from cirq.experiments.xeb_fitting import SqrtISwapXEBOptions, XEBCharacterizationResult, XEBPhasedFSimCharacterizationOptions, before_and_after_characterization, benchmark_2q_xeb_fidelities, characterize_phased_fsim_parameters_with_xeb, characterize_phased_fsim_parameters_with_xeb_by_pair, exponential_decay, fit_exponential_decays, parameterize_circuit, phased_fsim_angles_from_gate

def test_benchmark_fidelities_quantitative_grouping_subset_and_invalid_depths_s0_1(monkeypatch):
    pair = (cirq.LineQubit(0), cirq.LineQubit(1))
    pure = [np.array([0.5, 0.25, 0.125, 0.125]), np.array([0.4, 0.3, 0.2, 0.1])]
    index = pd.MultiIndex.from_tuples([(i, depth) for depth in (1, 2) for i in range(2)], names=['circuit_i', 'cycle_depth'])
    sampled = pd.DataFrame({'sampled_probs': [0.7 * pure[i] + 0.3 * np.full(4, 0.25) for depth in (1, 2) for i in range(2)], 'pair': [pair] * 4, 'pair_i': [0] * 4, 'layer_i': [3] * 4}, index=index)
    calls = []

    def simulate(circuits, cycle_depths, param_resolver=None, pool=None):
        calls.append((list(cycle_depths), param_resolver, pool))
        return pd.DataFrame({'pure_probs': [pure[i] for depth in cycle_depths for i in range(2)]}, index=pd.MultiIndex.from_tuples([(i, depth) for depth in cycle_depths for i in range(2)], names=index.names))
    monkeypatch.setattr(xeb_fitting, 'simulate_2q_xeb_circuits', simulate)
    expected_variance = sum((np.sum(p ** 3 * (1 - p)) * (np.sum(p ** 2) - 0.25) ** 2 for p in pure)) / sum(((np.sum(p ** 2) - 0.25) ** 2 for p in pure)) ** 2
    result = benchmark_2q_xeb_fidelities(sampled, circuits=[])
    assert result['cycle_depth'].tolist() == [1, 2]
    np.testing.assert_allclose(result['fidelity'], [0.7, 0.7], atol=1e-14)
    np.testing.assert_allclose(result['fidelity_variance'], [expected_variance] * 2, rtol=1e-14)
    assert result['pair'].tolist() == [pair, pair]
    assert result['layer_i'].tolist() == [3, 3]
    assert result['pair_i'].tolist() == [0, 0]
    assert calls[0][0] == [1, 2]
    subset = benchmark_2q_xeb_fidelities(sampled, circuits=[], cycle_depths=[2], param_resolver={'theta': 0.2})
    assert subset['cycle_depth'].tolist() == [2]
    assert subset['fidelity'].iloc[0] == pytest.approx(0.7)
    assert calls[-1][:2] == ([2], {'theta': 0.2})
    for depths, message in [([], 'non-empty'), ([3], 'not available')]:
        with pytest.raises(ValueError, match=message):
            benchmark_2q_xeb_fidelities(sampled, circuits=[], cycle_depths=depths)
    assert len(calls) == 2

def test_benchmark_without_pair_index_groups_only_by_depth_s0_2(monkeypatch):
    index = pd.MultiIndex.from_tuples([(0, 1)], names=['circuit_i', 'cycle_depth'])
    pure = np.array([0.7, 0.1, 0.1, 0.1])
    sampled = pd.DataFrame({'sampled_probs': [pure]}, index=index)
    monkeypatch.setattr(xeb_fitting, 'simulate_2q_xeb_circuits', lambda **kwargs: pd.DataFrame({'pure_probs': [pure]}, index=index))
    result = benchmark_2q_xeb_fidelities(sampled, circuits=[])
    assert result['cycle_depth'].tolist() == [1]
    assert result['fidelity'].iloc[0] == pytest.approx(1.0, abs=1e-14)
    assert 'pair_i' not in result.columns

def test_gate_angle_defaults_unitary_reconstruction_and_rejection_s0_3():
    keys = {'theta_default', 'zeta_default', 'chi_default', 'gamma_default', 'phi_default'}
    for gate, theta in [(cirq.SQRT_ISWAP, -np.pi / 4), (cirq.SQRT_ISWAP_INV, np.pi / 4)]:
        angles = phased_fsim_angles_from_gate(gate)
        assert set(angles) == keys
        assert angles['theta_default'] == pytest.approx(theta)
        assert all((angles[k] == 0 for k in keys - {'theta_default'}))
    fsim = cirq.FSimGate(theta=0.23, phi=-0.31)
    angles = phased_fsim_angles_from_gate(fsim)
    assert angles['theta_default'] == pytest.approx(0.23)
    assert angles['phi_default'] == pytest.approx(-0.31)
    assert all((angles[k] == 0 for k in keys - {'theta_default', 'phi_default'}))
    gate = cirq.PhasedFSimGate(theta=0.31, zeta=-0.17, chi=0.22, gamma=0.13, phi=-0.27)
    direct = phased_fsim_angles_from_gate(gate)
    for name in ('theta', 'zeta', 'chi', 'gamma', 'phi'):
        assert direct[f'{name}_default'] == pytest.approx(getattr(gate, name))
    inferred = phased_fsim_angles_from_gate(cirq.CZ)
    reconstructed = cirq.PhasedFSimGate(**{name.removesuffix('_default'): value for name, value in inferred.items()})
    np.testing.assert_allclose(cirq.unitary(reconstructed), cirq.unitary(cirq.CZ), atol=1e-12)
    with pytest.raises(ValueError, match='Unknown default angles'):
        phased_fsim_angles_from_gate(cirq.amplitude_damp(0.1))

def test_options_simplex_defaults_and_circuit_parameterization_s0_4():
    options = XEBPhasedFSimCharacterizationOptions(characterize_zeta=False, characterize_chi=False, characterize_phi=False, theta_default=0.2, zeta_default=0.3, chi_default=-0.4, gamma_default=-0.1, phi_default=0.5)
    assert options.defaults_set()
    simplex, names = options.get_initial_simplex_and_names(0.05)
    assert names == ['theta', 'gamma']
    np.testing.assert_allclose(simplex, [[0.2, -0.1], [0.25, -0.1], [0.2, -0.05]])
    resolved = cirq.resolve_parameters(options.get_parameterized_gate(), {'theta': 0.37, 'gamma': -0.23})
    assert resolved == cirq.PhasedFSimGate(theta=0.37, zeta=0.3, chi=-0.4, gamma=-0.23, phi=0.5)
    assert not cirq.is_parameterized(resolved)
    assert not options.should_parameterize(cirq.CZ.on(*cirq.LineQubit.range(2)))
    assert options.should_parameterize(cirq.FSimGate(theta=0.1, phi=0.2).on(*cirq.LineQubit.range(2)))
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.Moment([cirq.X(q0), cirq.Y(q1)]), cirq.Moment([cirq.FSimGate(0.1, 0.2).on(q0, q1)]), cirq.Moment([cirq.CZ(q0, q1)]))
    result = parameterize_circuit(circuit, options)
    assert len(result) == len(circuit)
    assert list(result[0].operations) == list(circuit[0].operations)
    assert result[1].operations[0].gate == options.get_parameterized_gate()
    assert result[2].operations[0] == cirq.CZ(q0, q1)
    targeted = parameterize_circuit(circuit, options, cirq.GateFamily(cirq.CZ))
    assert targeted[2].operations[0].gate == options.get_parameterized_gate()
    assert targeted[1].operations[0].gate == options.get_parameterized_gate()
    unset = XEBPhasedFSimCharacterizationOptions()
    assert not unset.defaults_set()
    with pytest.raises(ValueError, match='theta_default'):
        unset.get_initial_simplex_and_names()
    with pytest.raises(ValueError, match='Some angles'):
        XEBPhasedFSimCharacterizationOptions(theta_default=0.1).defaults_set()
    sqrt_options = SqrtISwapXEBOptions(characterize_phi=False)
    assert sqrt_options.defaults_set()
    assert sqrt_options.theta_default == pytest.approx(-np.pi / 4)
    assert not sqrt_options.characterize_phi
    assert unset.with_defaults_from_gate(cirq.FSimGate(0.2, 0.3)).phi_default == pytest.approx(0.3)
    with pytest.raises(dataclasses.FrozenInstanceError):
        options.theta_default = 0.0

def test_characterization_optimization_by_pair_and_before_after_s0_5(monkeypatch):
    pairs = [tuple(cirq.LineQubit.range(2)), tuple(cirq.LineQubit.range(2, 4))]
    targets = {pairs[0]: -0.72, pairs[1]: -0.64}
    sampled = pd.DataFrame({'pair': [pairs[0], pairs[0], pairs[1], pairs[1]]})
    calls = []

    def benchmark(sampled_df, circuits, cycle_depths, param_resolver=None, pool=None):
        pair = sampled_df['pair'].iloc[0]
        theta = float(param_resolver['theta'])
        calls.append((pair, tuple(cycle_depths), theta, pool))
        return pd.DataFrame({'pair': [pair] * len(cycle_depths), 'cycle_depth': list(cycle_depths), 'fidelity': [0.8 * 0.95 ** depth - (theta - targets[pair]) ** 2 for depth in cycle_depths]})
    monkeypatch.setattr(xeb_fitting, 'benchmark_2q_xeb_fidelities', benchmark)
    options = SqrtISwapXEBOptions(characterize_zeta=False, characterize_chi=False, characterize_gamma=False, characterize_phi=False)
    one = characterize_phased_fsim_parameters_with_xeb(sampled[sampled['pair'] == pairs[0]], parameterized_circuits=[], cycle_depths=[1, 2, 3], options=options, xatol=1e-06, fatol=1e-09, verbose=False)
    assert one.final_params[pairs[0]]['theta'] == pytest.approx(targets[pairs[0]], abs=1e-05)
    assert one.optimization_results[pairs[0]].success
    np.testing.assert_allclose(one.fidelities_df['fidelity'], 0.8 * 0.95 ** np.array([1, 2, 3]), atol=1e-09)
    assert all((depths == (1, 2, 3) for _, depths, _, _ in calls))

    class MapPool:

        def __init__(self):
            self.map_calls = 0

        def map(self, function, inputs):
            self.map_calls += 1
            return [function(value) for value in inputs]
    pool = MapPool()
    both = characterize_phased_fsim_parameters_with_xeb_by_pair(sampled, parameterized_circuits=[], cycle_depths=[1, 2, 3], options=options, xatol=1e-06, fatol=1e-09, pool=pool)
    assert pool.map_calls == 1
    assert set(both.final_params) == set(pairs)
    for pair in pairs:
        assert both.optimization_results[pair].success
        assert both.final_params[pair]['theta'] == pytest.approx(targets[pair], abs=1e-05)
    assert len(both.fidelities_df) == 6
    baseline = pd.DataFrame([{'pair': pair, 'cycle_depth': depth, 'fidelity': 0.7 * 0.85 ** depth} for pair in pairs for depth in (1, 2, 3)])
    comparison = before_and_after_characterization(baseline, both)
    for pair in pairs:
        row = comparison.loc[[pair]].iloc[0]
        assert row['layer_fid_0'] == pytest.approx(0.85, abs=1e-08)
        assert row['layer_fid_c'] == pytest.approx(0.95, abs=1e-07)
        assert row['theta'] == pytest.approx(targets[pair], abs=1e-05)
        assert row['characterized_angles'] == both.final_params[pair]

# === Segment 1 ===
import cirq
import numpy as np
import pandas as pd
import pytest
from cirq.experiments.xeb_fitting import exponential_decay, fit_exponential_decays

def test_exponential_decay_fitting_grouping_and_degenerate_data_s1_1():
    depths = np.arange(5)
    np.testing.assert_allclose(exponential_decay(depths, 0.8, 0.9), 0.8 * np.array([1, 0.9, 0.9 ** 2, 0.9 ** 3, 0.9 ** 4]))
    pair1 = tuple(cirq.LineQubit.range(2))
    pair2 = tuple(cirq.LineQubit.range(2, 4))
    rows = []
    for pair, a, layer in [(pair1, 0.83, 0.91), (pair2, 0.72, 0.78)]:
        for depth in depths:
            rows.append({'pair': pair, 'cycle_depth': depth, 'fidelity': a * layer ** depth})
    fitted = fit_exponential_decays(pd.DataFrame(rows))
    for pair, a, layer in [(pair1, 0.83, 0.91), (pair2, 0.72, 0.78)]:
        row = fitted.loc[[pair]].iloc[0]
        assert row['a'] == pytest.approx(a, abs=1e-09)
        assert row['layer_fid'] == pytest.approx(layer, abs=1e-09)
        np.testing.assert_array_equal(row['cycle_depths'], depths)
        np.testing.assert_allclose(row['fidelities'], a * layer ** depths, atol=1e-12)
        assert row['a_std'] < 1e-07
        assert row['layer_fid_std'] < 1e-07
    degenerate = pd.DataFrame({'pair': [pair1] * 3, 'cycle_depth': [0, 1, 2], 'fidelity': [0, -0.2, 0.3]})
    row = fit_exponential_decays(degenerate).iloc[0]
    assert row['a'] == row['layer_fid'] == 0
    assert np.isinf(row['a_std'])
    assert np.isinf(row['layer_fid_std'])
    layered = pd.DataFrame(rows)
    layered['layer_i'] = 2
    layered['pair_i'] = layered['pair'].map({pair1: 0, pair2: 1})
    grouped = fit_exponential_decays(layered)
    assert grouped.index.names == ['layer_i', 'pair_i', 'pair']
    for pair_i, pair, expected_layer in [(0, pair1, 0.91), (1, pair2, 0.78)]:
        matches = grouped.loc[[(2, pair_i, pair)], 'layer_fid']
        assert len(matches) == 1
        assert matches.iloc[0] == pytest.approx(expected_layer, abs=1e-09)

# === Segment 2 ===
from concurrent.futures import ThreadPoolExecutor
import cirq
import numpy as np
import pandas as pd
from cirq.experiments import xeb_fitting

def test_characterize_phased_fsim_verbose_reports_parameters_and_loss_s2_1(monkeypatch, capsys):
    pair = (cirq.LineQubit(0), cirq.LineQubit(1))
    sampled_df = pd.DataFrame({'pair': [pair]})
    circuits = [cirq.Circuit()]
    options = xeb_fitting.XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=False, characterize_gamma=True, characterize_phi=False).with_defaults_from_gate(cirq.ISWAP ** 0.5)
    simplex, names = options.get_initial_simplex_and_names(initial_simplex_step_size=0.05)
    assert set(names) == {'theta', 'gamma'}
    target = dict(zip(names, simplex[0] + np.array([0.02, -0.03])))
    evaluated_losses = []

    def fake_benchmark(df, supplied_circuits, depths, param_resolver=None, pool=None):
        assert df is sampled_df
        assert supplied_circuits is circuits
        assert depths == [1]
        assert pool is None
        assert set(param_resolver) == set(names)
        loss = sum(((float(param_resolver[name]) - target[name]) ** 2 for name in names))
        evaluated_losses.append(loss)
        return pd.DataFrame({'fidelity': [1.0 - loss]})
    monkeypatch.setattr(xeb_fitting, 'benchmark_2q_xeb_fidelities', fake_benchmark)
    xeb_fitting.characterize_phased_fsim_parameters_with_xeb(sampled_df, circuits, [1], options, initial_simplex_step_size=0.05, xatol=1e-07, fatol=1e-09, verbose=True)
    output = capsys.readouterr().out
    assert 'Simulating with' in output
    assert 'theta' in output
    assert 'gamma' in output
    assert 'Loss:' in output
    assert len(evaluated_losses) > 2
    assert min(evaluated_losses) < 1e-10

def test_characterize_phased_fsim_by_pair_with_executor_optimizes_each_pair_s2_2(monkeypatch):
    q0, q1, q2 = cirq.LineQubit.range(3)
    pairs = [(q0, q1), (q1, q2)]
    sampled_df = pd.DataFrame({'pair': pairs})
    circuits = [cirq.Circuit()]
    options = xeb_fitting.XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=False, characterize_gamma=False, characterize_phi=False).with_defaults_from_gate(cirq.ISWAP ** 0.5)
    simplex, names = options.get_initial_simplex_and_names(initial_simplex_step_size=0.05)
    assert names == ['theta']
    targets = {pairs[0]: float(simplex[0, 0] + 0.02), pairs[1]: float(simplex[0, 0] - 0.03)}
    evaluated = {pair: [] for pair in pairs}

    def fake_benchmark(df, supplied_circuits, depths, param_resolver=None, pool=None):
        assert supplied_circuits is circuits
        assert depths == [1]
        assert pool is None
        assert len(df) == 1
        pair = df['pair'].iloc[0]
        assert pair in targets
        assert set(param_resolver) == {'theta'}
        theta = float(param_resolver['theta'])
        evaluated[pair].append(theta)
        return pd.DataFrame({'fidelity': [1.0 - (theta - targets[pair]) ** 2]})
    monkeypatch.setattr(xeb_fitting, 'benchmark_2q_xeb_fidelities', fake_benchmark)
    with ThreadPoolExecutor(max_workers=2) as executor:
        xeb_fitting.characterize_phased_fsim_parameters_with_xeb_by_pair(sampled_df, circuits, [1], options, initial_simplex_step_size=0.05, xatol=1e-07, fatol=1e-09, pool=executor)
    for pair in pairs:
        assert len(evaluated[pair]) > 2
        assert min((abs(theta - targets[pair]) for theta in evaluated[pair])) < 1e-05

# === Segment 3 ===
import numpy as np
import pandas as pd
from cirq.experiments import xeb_fitting

def test_fit_exponential_decays_propagates_each_fidelity_variance_s3_1():
    depths = np.arange(1, 6)
    fidelities = xeb_fitting.exponential_decay(depths, 0.82, 0.93)
    variances = np.array([0.01, 0.04, 0.09, 0.16, 0.25])
    frame = pd.DataFrame({'pair': ['ab'] * len(depths), 'cycle_depth': depths, 'fidelity': fidelities, 'fidelity_variance': variances})
    fitted = xeb_fitting.fit_exponential_decays(frame)
    assert fitted.index.tolist() == ['ab']
    row = fitted.loc['ab']
    np.testing.assert_allclose([row['a'], row['layer_fid']], [0.82, 0.93], atol=1e-06)
    np.testing.assert_array_equal(row['cycle_depths'], depths)
    np.testing.assert_allclose(row['fidelities'], fidelities, atol=1e-14)
    np.testing.assert_allclose(row['layer_fid_std'], np.sqrt(row['layer_fid_std'][0] ** 2 - variances[0] + variances), atol=1e-12)
    np.testing.assert_allclose(row['layer_fid_std'], np.sqrt(variances), atol=1e-06)

def test_fit_exponential_decays_groups_by_layer_pair_and_pair_index_s3_2():
    depths = np.arange(1, 6)
    rows = []
    for layer_i, pair_i, pair, amplitude, decay in ((0, 0, 'ab', 0.75, 0.91), (1, 0, 'ab', 0.64, 0.87), (1, 1, 'cd', 0.83, 0.95)):
        for depth, fidelity in zip(depths, xeb_fitting.exponential_decay(depths, amplitude, decay)):
            rows.append(dict(layer_i=layer_i, pair_i=pair_i, pair=pair, cycle_depth=depth, fidelity=fidelity))
    fitted = xeb_fitting.fit_exponential_decays(pd.DataFrame(rows))
    assert fitted.index.names == ['layer_i', 'pair_i', 'pair']
    assert set(fitted.index.tolist()) == {(0, 0, 'ab'), (1, 0, 'ab'), (1, 1, 'cd')}
    for key, amplitude, decay in (((0, 0, 'ab'), 0.75, 0.91), ((1, 0, 'ab'), 0.64, 0.87), ((1, 1, 'cd'), 0.83, 0.95)):
        row = fitted.loc[key]
        np.testing.assert_allclose([row['a'], row['layer_fid']], [amplitude, decay], atol=1e-06)
        np.testing.assert_array_equal(row['cycle_depths'], depths)
        np.testing.assert_allclose(row['fidelities'], xeb_fitting.exponential_decay(depths, amplitude, decay))
        assert row['layer_fid_std'] >= 0

# === Segment 4 ===
import dataclasses
from concurrent import futures
import cirq
import numpy as np
import pandas as pd
import pytest
from cirq.experiments import xeb_fitting
from cirq.experiments.xeb_fitting import SqrtISwapXEBOptions, XEBCharacterizationResult, XEBPhasedFSimCharacterizationOptions, before_and_after_characterization, benchmark_2q_xeb_fidelities, characterize_phased_fsim_parameters_with_xeb_by_pair, exponential_decay, fit_exponential_decays, parameterize_circuit, phased_fsim_angles_from_gate

def _sample_small_xeb_dataset():
    q0, q1 = cirq.LineQubit.range(2)
    circuits = [cirq.Circuit(cirq.H(q0), cirq.X(q1) ** 0.25, cirq.ISWAP(q0, q1) ** 0.5)]
    from cirq.experiments.xeb_sampling import sample_2q_xeb_circuits
    sampled = sample_2q_xeb_circuits(circuits=circuits, cycle_depths=[1], repetitions=64, seed=42)
    return (sampled, circuits)

def test_try_defaults_from_unitary_handles_zero_cosine_and_zero_sine_s4_1():
    zero_cosine = cirq.PhasedFSimGate(theta=np.pi / 2, phi=0.13, gamma=-0.07, zeta=0.0, chi=0.21)
    angles_cosine = xeb_fitting._try_defaults_from_unitary(zero_cosine)
    assert angles_cosine is not None
    assert set(angles_cosine) == {'theta_default', 'phi_default', 'gamma_default', 'zeta_default', 'chi_default'}
    assert angles_cosine['zeta_default'] == 0
    assert np.isclose(np.sin(float(angles_cosine['theta_default'])), 1.0, atol=1e-07)
    zero_sine = cirq.PhasedFSimGate(theta=0.0, phi=-0.19, gamma=0.08, zeta=0.17, chi=0.0)
    angles_sine = xeb_fitting._try_defaults_from_unitary(zero_sine)
    assert angles_sine is not None
    assert angles_sine['chi_default'] == 0
    assert np.isclose(float(angles_sine['theta_default']), 0.0, atol=1e-07)
    assert xeb_fitting._try_defaults_from_unitary(cirq.MeasurementGate(2)) is None
    assert xeb_fitting._try_defaults_from_unitary(cirq.CNOT) is None

def test_private_unitary_default_extraction_preserves_phased_fsim_unitary_s4_2():
    gate = cirq.PhasedFSimGate(theta=0.23, phi=-0.17, gamma=0.11, zeta=0.07, chi=-0.09)
    extracted = phased_fsim_angles_from_gate(gate)
    reconstructed = cirq.PhasedFSimGate(theta=extracted['theta_default'], phi=extracted.get('phi_default', 0), gamma=extracted['gamma_default'], zeta=extracted['zeta_default'], chi=extracted.get('chi_default', 0))
    np.testing.assert_allclose(cirq.unitary(gate), cirq.unitary(reconstructed), atol=1e-07, rtol=1e-07)
