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

# === Segment 5 ===
import types
import cirq
import numpy as np
import pandas as pd
import pytest
from cirq.experiments import xeb_fitting
from cirq.experiments.xeb_fitting import XEBPhasedFSimCharacterizationOptions, characterize_phased_fsim_parameters_with_xeb, exponential_decay, fit_exponential_decays, phased_fsim_angles_from_gate

def test_qsc_r1_phased_fsim_gate_defaults_preserve_all_five_angles_s5_1():
    angles = dict(theta=0.37, zeta=-0.23, chi=0.61, gamma=-0.41, phi=0.73)
    gate = cirq.PhasedFSimGate(**angles)
    defaults = phased_fsim_angles_from_gate(gate)
    assert defaults == {'theta_default': angles['theta'], 'zeta_default': angles['zeta'], 'chi_default': angles['chi'], 'gamma_default': angles['gamma'], 'phi_default': angles['phi']}
    np.testing.assert_allclose(cirq.unitary(gate), cirq.unitary(cirq.PhasedFSimGate(theta=defaults['theta_default'], zeta=defaults['zeta_default'], chi=defaults['chi_default'], gamma=defaults['gamma_default'], phi=defaults['phi_default'])), rtol=1e-12, atol=1e-12)

def test_qsc_r1_try_defaults_from_generic_phased_fsim_unitary_reconstructs_gate_s5_2():
    gate = cirq.PhasedFSimGate(theta=0.37, zeta=-0.23, chi=0.61, gamma=-0.41, phi=0.73)
    defaults = xeb_fitting._try_defaults_from_unitary(gate)
    assert defaults is not None
    assert set(defaults) == {'theta_default', 'phi_default', 'gamma_default', 'zeta_default', 'chi_default'}
    reconstructed = cirq.PhasedFSimGate(theta=defaults['theta_default'], phi=defaults['phi_default'], gamma=defaults['gamma_default'], zeta=defaults['zeta_default'], chi=defaults['chi_default'])
    np.testing.assert_allclose(cirq.unitary(reconstructed), cirq.unitary(gate), rtol=1e-07, atol=1e-07)
    assert abs(defaults['theta_default']) > 0.1
    assert abs(defaults['phi_default']) > 0.1
    assert abs(defaults['gamma_default']) > 0.1
    assert abs(defaults['zeta_default']) > 0.1
    assert abs(defaults['chi_default']) > 0.1

def test_qsc_r1_fsim_and_special_gate_defaults_are_exact_s5_3():
    fsim = cirq.FSimGate(theta=0.37, phi=-0.73)
    assert phased_fsim_angles_from_gate(fsim) == {'theta_default': 0.37, 'zeta_default': 0.0, 'chi_default': 0.0, 'gamma_default': 0.0, 'phi_default': -0.73}
    assert phased_fsim_angles_from_gate(cirq.SQRT_ISWAP)['theta_default'] == -np.pi / 4
    assert phased_fsim_angles_from_gate(cirq.SQRT_ISWAP_INV)['theta_default'] == np.pi / 4
    unitary = cirq.unitary(fsim)
    np.testing.assert_allclose(unitary[0, 0], 1.0, rtol=0, atol=1e-12)
    np.testing.assert_allclose(unitary[3, 3], np.exp(-1j * fsim.phi), atol=1e-12)
    np.testing.assert_allclose(unitary[1:3, 1:3], np.array([[np.cos(fsim.theta), -1j * np.sin(fsim.theta)], [-1j * np.sin(fsim.theta), np.cos(fsim.theta)]]), atol=1e-12)

def test_qsc_r1_characterization_simplex_and_parameterized_gate_use_defaults_s5_4():
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=True, characterize_gamma=False, characterize_phi=True, theta_default=0.37, zeta_default=-0.23, chi_default=0.61, gamma_default=-0.41, phi_default=0.73)
    simplex, names = options.get_initial_simplex_and_names(0.05)
    assert names == ['theta', 'chi', 'phi']
    np.testing.assert_allclose(simplex, [[0.37, 0.61, 0.73], [0.42, 0.61, 0.73], [0.37, 0.66, 0.73], [0.37, 0.61, 0.78]], atol=1e-12)
    gate = options.get_parameterized_gate()
    assert gate.theta == xeb_fitting.THETA_SYMBOL
    assert gate.chi == xeb_fitting.CHI_SYMBOL
    assert gate.phi == xeb_fitting.PHI_SYMBOL
    assert gate.zeta == -0.23
    assert gate.gamma == -0.41

def test_qsc_r1_exponential_fit_degenerate_positive_data_returns_infinite_uncertainty_s5_5():
    a, layer_fid, a_std, layer_fid_std = xeb_fitting._fit_exponential_decay(np.array([1.0, 2.0, 3.0]), np.array([0.0, -0.2, 0.0]))
    assert (a, layer_fid) == (0, 0)
    assert np.isinf(a_std)
    assert np.isinf(layer_fid_std)

# === Segment 6 ===
import types
import cirq
import numpy as np
import pandas as pd
import pytest
from cirq.experiments import xeb_fitting
from cirq.experiments.xeb_fitting import XEBPhasedFSimCharacterizationOptions, characterize_phased_fsim_parameters_with_xeb, exponential_decay, fit_exponential_decays, phased_fsim_angles_from_gate

def test_qsc_r1_characterization_optimizer_receives_and_uses_requested_controls_s6_1(monkeypatch):
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=False, characterize_gamma=False, characterize_phi=False, theta_default=0.37, zeta_default=0.0, chi_default=0.0, gamma_default=0.0, phi_default=0.0)
    pair = (cirq.LineQubit(0), cirq.LineQubit(1))
    sampled = pd.DataFrame({'pair': [pair]})
    circuits = [cirq.Circuit()]
    fid_df = pd.DataFrame({'fidelity': [0.91], 'cycle_depth': [1]})
    seen = {'benchmark_calls': []}

    def fake_benchmark(sampled_df, supplied_circuits, cycle_depths, param_resolver=None, pool=None):
        assert sampled_df is sampled
        assert supplied_circuits is circuits
        seen['benchmark_calls'].append((list(cycle_depths), dict(param_resolver), pool))
        return fid_df

    def fake_minimize(fun, *, x0, options, method):
        seen['x0'] = np.asarray(x0).copy()
        seen['initial_simplex'] = np.asarray(options['initial_simplex']).copy()
        seen['xatol'] = options['xatol']
        seen['fatol'] = options['fatol']
        seen['method'] = method
        seen['loss'] = fun(np.array([0.42]))
        return types.SimpleNamespace(x=np.array([0.42]), success=True)
    monkeypatch.setattr(xeb_fitting, 'benchmark_2q_xeb_fidelities', fake_benchmark)
    monkeypatch.setattr(xeb_fitting, 'optimize', types.SimpleNamespace(minimize=fake_minimize))
    result = characterize_phased_fsim_parameters_with_xeb(sampled, circuits, [1, 2], options, initial_simplex_step_size=0.07, xatol=2e-05, fatol=3e-06, verbose=False)
    np.testing.assert_allclose(seen['x0'], [0.37], rtol=0, atol=1e-14)
    np.testing.assert_allclose(seen['initial_simplex'], [[0.37], [0.44]], rtol=0, atol=1e-14)
    assert seen['xatol'] == 2e-05
    assert seen['fatol'] == 3e-06
    assert seen['method'] == 'nelder-mead'
    assert seen['loss'] == pytest.approx(0.09)
    assert seen['benchmark_calls'] == [([1, 2], {'theta': 0.42}, None), ([1, 2], {'theta': 0.42}, None)]
    assert result.final_params == {pair: {'theta': 0.42}}
    assert result.optimization_results[pair].success is True
    assert result.fidelities_df is fid_df
    resolved_gate = cirq.resolve_parameters(options.get_parameterized_gate(), {'theta': 0.42})
    cosine, sine = (np.cos(0.42), np.sin(0.42))
    expected_unitary = np.array([[1, 0, 0, 0], [0, cosine, -1j * sine, 0], [0, -1j * sine, cosine, 0], [0, 0, 0, 1]], dtype=complex)
    np.testing.assert_allclose(cirq.unitary(resolved_gate), expected_unitary, atol=1e-14)

def test_qsc_r1_exponential_decay_and_fit_dataframe_fields_are_quantitative_s6_2():
    depths = np.array([1, 2, 3, 4], dtype=float)
    expected = 0.93 * 0.82 ** depths
    np.testing.assert_allclose(exponential_decay(depths, 0.93, 0.82), expected, atol=1e-14)
    pair = (cirq.LineQubit(0), cirq.LineQubit(1))
    variances = np.array([1e-05, 2e-05, 3e-05, 4e-05])
    fidelities = pd.DataFrame({'pair': [pair] * len(depths), 'cycle_depth': depths, 'fidelity': expected, 'fidelity_variance': variances})
    fitted = fit_exponential_decays(fidelities)
    assert list(fitted.index) == [pair]
    row = fitted.iloc[0]
    assert row['a'] == pytest.approx(0.93, abs=1e-05)
    assert row['layer_fid'] == pytest.approx(0.82, abs=1e-05)
    np.testing.assert_array_equal(row['cycle_depths'], depths)
    np.testing.assert_allclose(row['fidelities'], expected, rtol=1e-12, atol=1e-12)
    assert np.isfinite(row['a_std'])
    assert row['a_std'] == pytest.approx(0.0, abs=1e-05)
    np.testing.assert_allclose(np.asarray(row['layer_fid_std'], dtype=float), np.sqrt(variances), rtol=0, atol=1e-05)
    np.testing.assert_allclose(exponential_decay(depths, row['a'], row['layer_fid']), row['fidelities'], rtol=1e-05, atol=1e-07)

def test_qsc_r1_gate_defaults_recover_all_five_phased_fsim_matrix_parameters_s6_3():
    theta, zeta, chi, gamma, phi = (0.31, 0.17, -0.23, 0.11, 0.29)
    cosine, sine = (np.cos(theta), np.sin(theta))
    expected_unitary = np.array([[1, 0, 0, 0], [0, np.exp(-1j * (gamma + zeta)) * cosine, -1j * np.exp(-1j * (gamma - chi)) * sine, 0], [0, -1j * np.exp(-1j * (gamma + chi)) * sine, np.exp(-1j * (gamma - zeta)) * cosine, 0], [0, 0, 0, np.exp(-1j * (2 * gamma + phi))]], dtype=complex)
    expected_defaults = {'theta_default': theta, 'zeta_default': zeta, 'chi_default': chi, 'gamma_default': gamma, 'phi_default': phi}
    explicit_gate = cirq.PhasedFSimGate(theta, zeta, chi, gamma, phi)
    np.testing.assert_allclose(cirq.unitary(explicit_gate), expected_unitary, atol=1e-14)
    for gate in (explicit_gate, cirq.MatrixGate(expected_unitary)):
        defaults = phased_fsim_angles_from_gate(gate)
        assert set(defaults) == set(expected_defaults)
        for key, value in expected_defaults.items():
            assert defaults[key] == pytest.approx(value, abs=1e-12)
        inferred = XEBPhasedFSimCharacterizationOptions().with_defaults_from_gate(gate)
        reconstructed = inferred.get_parameterized_gate()
        reconstructed = cirq.resolve_parameters(reconstructed, {name: value for name, value in zip(('theta', 'zeta', 'chi', 'gamma', 'phi'), (theta, zeta, chi, gamma, phi))})
        np.testing.assert_allclose(cirq.unitary(reconstructed), expected_unitary, atol=1e-12)
    fsim = cirq.FSimGate(theta=theta, phi=phi)
    fsim_defaults = phased_fsim_angles_from_gate(fsim)
    assert fsim_defaults == {'theta_default': theta, 'zeta_default': 0.0, 'chi_default': 0.0, 'gamma_default': 0.0, 'phi_default': phi}
    fsim_as_phased = cirq.PhasedFSimGate(theta=fsim_defaults['theta_default'], zeta=fsim_defaults['zeta_default'], chi=fsim_defaults['chi_default'], gamma=fsim_defaults['gamma_default'], phi=fsim_defaults['phi_default'])
    np.testing.assert_allclose(cirq.unitary(fsim_as_phased), cirq.unitary(fsim), atol=1e-14)

# === Segment 7 ===
import numpy as np
import pandas as pd
import pytest
import cirq
from cirq.experiments import xeb_fitting
from cirq.experiments.xeb_fitting import XEBPhasedFSimCharacterizationOptions, exponential_decay, fit_exponential_decays, phased_fsim_angles_from_gate

def test_qsc_r2_phased_fsim_defaults_are_read_and_preserved_s7_1():
    angles = dict(theta=0.37, zeta=-0.21, chi=0.43, gamma=-0.16, phi=0.29)
    gate = cirq.PhasedFSimGate(**angles)
    defaults = phased_fsim_angles_from_gate(gate)
    expected = {f'{name}_default': value for name, value in angles.items()}
    assert set(defaults) == set(expected)
    for name, value in expected.items():
        assert defaults[name] == pytest.approx(value)
    unitary = cirq.unitary(gate)
    inferred = xeb_fitting._try_defaults_from_unitary(cirq.MatrixGate(unitary))
    assert inferred is not None
    assert set(inferred) == {'theta_default', 'phi_default', 'gamma_default', 'zeta_default', 'chi_default'}
    reconstructed = cirq.unitary(cirq.PhasedFSimGate(theta=inferred['theta_default'], phi=inferred['phi_default'], gamma=inferred['gamma_default'], zeta=inferred['zeta_default'], chi=inferred['chi_default']))
    np.testing.assert_allclose(reconstructed, unitary, rtol=1e-07, atol=1e-08)

def test_qsc_r2_angle_defaults_specialized_gate_paths_s7_2():
    fsim = cirq.FSimGate(theta=0.31, phi=-0.27)
    fsim_defaults = phased_fsim_angles_from_gate(fsim)
    assert fsim_defaults == {'theta_default': pytest.approx(0.31), 'zeta_default': 0.0, 'chi_default': 0.0, 'gamma_default': 0.0, 'phi_default': pytest.approx(-0.27)}
    for gate, theta in ((cirq.SQRT_ISWAP, -np.pi / 4), (cirq.SQRT_ISWAP_INV, np.pi / 4)):
        defaults = phased_fsim_angles_from_gate(gate)
        assert defaults['theta_default'] == pytest.approx(theta)
        assert defaults['zeta_default'] == 0.0
        assert defaults['chi_default'] == 0.0
        assert defaults['gamma_default'] == 0.0
        assert defaults['phi_default'] == 0.0

def test_qsc_r2_characterization_options_json_and_parameterized_gate_s7_3():
    values = dict(theta=0.37, zeta=-0.21, chi=0.43, gamma=-0.16, phi=0.29)
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=False, characterize_zeta=False, characterize_chi=False, characterize_gamma=False, characterize_phi=False, **{f'{name}_default': value for name, value in values.items()})
    assert options.defaults_set()
    json_dict = options._json_dict_()
    for name, value in values.items():
        assert json_dict[f'{name}_default'] == pytest.approx(value)
        assert json_dict[f'characterize_{name}'] is False
    gate = options.get_parameterized_gate()
    np.testing.assert_allclose(cirq.unitary(gate), cirq.unitary(cirq.PhasedFSimGate(**values)), rtol=1e-07, atol=1e-08)

def test_qsc_r2_benchmark_rejects_inconsistent_pair_values_s7_4(monkeypatch):
    index = pd.MultiIndex.from_tuples([(1, 'row-a'), (1, 'row-b')], names=['cycle_depth', 'sample'])
    sampled = pd.DataFrame({'pair': ['pair-a', 'pair-b'], 'sampled_probs': [[0.4] * 4, [0.4] * 4]}, index=index)
    simulated = pd.DataFrame({'pure_probs': [[0.7, 0.1, 0.1, 0.1], [0.7, 0.1, 0.1, 0.1]]}, index=index)
    monkeypatch.setattr(xeb_fitting, 'simulate_2q_xeb_circuits', lambda **kwargs: simulated)
    with pytest.raises(AssertionError, match='multiple values for pair'):
        xeb_fitting.benchmark_2q_xeb_fidelities(sampled, circuits=[])

# === Segment 8 ===
import numpy as np
import pandas as pd
import pytest
import cirq
from cirq.experiments import xeb_fitting
from cirq.experiments.xeb_fitting import XEBPhasedFSimCharacterizationOptions, exponential_decay, fit_exponential_decays, phased_fsim_angles_from_gate

def test_qsc_r2_fit_exponential_decays_quantitative_records_s8_1():
    depths = np.array([1, 2, 3, 4], dtype=float)
    a, layer_fid = (0.83, 0.91)
    fids = exponential_decay(depths, a, layer_fid)
    df = pd.DataFrame({'pair': ['p'] * len(depths), 'cycle_depth': depths, 'fidelity': fids, 'fidelity_variance': np.full(len(depths), 0.0004)})
    result = fit_exponential_decays(df)
    record = result.loc['p']
    assert record['a'] == pytest.approx(a, abs=2e-05)
    assert record['layer_fid'] == pytest.approx(layer_fid, abs=2e-05)
    np.testing.assert_array_equal(np.asarray(record['cycle_depths']), depths)
    np.testing.assert_allclose(np.asarray(record['fidelities']), fids, rtol=1e-10, atol=1e-12)
    a_std = np.asarray(record['a_std'], dtype=float)
    layer_fid_std = np.asarray(record['layer_fid_std'], dtype=float)
    assert np.all(np.isfinite(a_std))
    assert np.all(np.isfinite(layer_fid_std))
    assert np.all(a_std >= 0)
    assert np.all(layer_fid_std >= 0.02)

def test_try_defaults_from_unitary_reads_all_default_keys_and_phases_s8_2():
    gate = cirq.CZPowGate(exponent=1)
    defaults = xeb_fitting._try_defaults_from_unitary(cirq.unitary(gate))
    assert set(defaults) >= {'theta_default', 'phi_default', 'gamma_default', 'zeta_default', 'chi_default'}
    assert defaults['theta_default'] == pytest.approx(0)
    assert defaults['gamma_default'] == pytest.approx(0)
    assert defaults['zeta_default'] == pytest.approx(0)
    assert defaults['chi_default'] == pytest.approx(0)
    np.testing.assert_allclose(np.exp(-1j * defaults['phi_default']), -1, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(cirq.unitary(gate), np.diag([1, 1, 1, -1]), rtol=1e-12, atol=1e-12)
