from __future__ import annotations

# === Segment 0 ===
import importlib
from concurrent.futures import ThreadPoolExecutor
import cirq
import numpy as np
import pandas as pd
import pytest
import scipy.optimize
from cirq.experiments.xeb_fitting import XEBCharacterizationOptions, XEBCharacterizationResult, XEBPhasedFSimCharacterizationOptions, SqrtISwapXEBOptions, _CharacterizePhasedFsimParametersWithXebClosure, _fit_exponential_decay, _try_defaults_from_unitary, before_and_after_characterization, benchmark_2q_xeb_fidelities, characterize_phased_fsim_parameters_with_xeb, characterize_phased_fsim_parameters_with_xeb_by_pair, exponential_decay, fit_exponential_decays, parameterize_circuit, phased_fsim_angles_from_gate
xeb_fitting = importlib.import_module('cirq.experiments.xeb_fitting')

def _sample_sampled_df() -> pd.DataFrame:
    index = pd.MultiIndex.from_tuples([(0, 0), (0, 1)], names=['layer_i', 'cycle_depth'])
    return pd.DataFrame({'sampled_probs': [np.array([0.4, 0.4, 0.1, 0.1]), np.array([0.5, 0.3, 0.1, 0.1])], 'pair': [('a', 'b'), ('a', 'b')]}, index=index)

@pytest.mark.parametrize('cycle_depths,match', [([], 'non-empty'), ([0, 2], 'not.*available.*2')])
def test_benchmark_2q_xeb_fidelities_rejects_invalid_cycle_depths_s0_1(cycle_depths, match):
    with pytest.raises(ValueError, match=match):
        benchmark_2q_xeb_fidelities(_sample_sampled_df(), circuits=[], cycle_depths=cycle_depths)

def test_characterization_options_is_abstract_s0_2():
    with pytest.raises(TypeError):
        XEBCharacterizationOptions()

def test_phased_fsim_options_simplex_names_and_shape_s0_3():
    options = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    simplex, names = options.get_initial_simplex_and_names(initial_simplex_step_size=0.25)
    assert names == ['theta', 'zeta', 'chi', 'gamma', 'phi']
    assert simplex.shape == (6, 5)
    assert simplex[0].tolist() == pytest.approx([0.1, 0.2, 0.3, 0.4, 0.5])
    for i in range(5):
        expected = simplex[0].copy()
        expected[i] += 0.25
        assert simplex[i + 1].tolist() == pytest.approx(expected.tolist())

def test_phased_fsim_options_defaults_set_requires_all_or_none_s0_4():
    all_unset = XEBPhasedFSimCharacterizationOptions()
    all_set = XEBPhasedFSimCharacterizationOptions(theta_default=0.0, zeta_default=0.0, chi_default=0.0, gamma_default=0.0, phi_default=0.0)
    assert all_unset.defaults_set() is False
    assert all_set.defaults_set() is True

def test_options_json_dictionary_contains_angles_and_characterization_flags_s0_5():
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=False, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    data = options._json_dict_()
    assert data['characterize_theta'] is False
    assert data['characterize_zeta'] is True
    assert data['theta_default'] == pytest.approx(0.1)
    assert data['phi_default'] == pytest.approx(0.5)

def test_exponential_decay_matches_exact_model_s0_6():
    depths = np.arange(6)
    result = exponential_decay(depths, a=0.8, layer_fid=0.99)
    expected = 0.8 * 0.99 ** depths
    assert result.tolist() == pytest.approx(expected.tolist(), rel=1e-14)
    assert result[0] == pytest.approx(0.8)
    assert np.all(np.diff(result) < 0)

def test_private_exponential_fit_handles_nonpositive_fidelities_s0_7():
    a, layer_fid, a_std, layer_fid_std = _fit_exponential_decay(np.array([0, 1, 2]), np.array([0.0, 0.0, 0.0]))
    assert a == 0
    assert layer_fid == 0
    assert np.isinf(a_std)
    assert np.isinf(layer_fid_std)

def test_fit_exponential_decays_supports_layer_and_pair_indices_s0_8():
    depths = np.arange(4)
    rows = []
    for layer_i in [0, 1]:
        for pair_i, pair in [(0, ('a', 'b')), (1, ('c', 'd'))]:
            for depth in depths:
                rows.append({'layer_i': layer_i, 'pair_i': pair_i, 'pair': pair, 'cycle_depth': depth, 'fidelity': 0.9 * 0.98 ** depth, 'fidelity_variance': 1e-07})
    fidelities_df = pd.DataFrame(rows)
    result = fit_exponential_decays(fidelities_df)
    assert len(result) == 4
    assert result.index.names == ['layer_i', 'pair_i', 'pair']
    assert np.all(result['a'].to_numpy() == pytest.approx(0.9, abs=0.0001))
    assert np.all(result['layer_fid'].to_numpy() == pytest.approx(0.98, abs=0.0001))

def test_characterize_phased_fsim_parameters_optimizes_and_returns_pair_result_s0_9(monkeypatch, capsys):
    sampled_df = pd.DataFrame({'pair': [('a', 'b')]})
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=False, characterize_gamma=False, characterize_phi=False, theta_default=0.2, zeta_default=0.0, chi_default=0.0, gamma_default=0.0, phi_default=0.0)
    benchmark_calls = []
    minimize_calls = []

    def fake_benchmark(df, circuits, cycle_depths, param_resolver=None, pool=None):
        benchmark_calls.append((df, circuits, cycle_depths, param_resolver, pool))
        params = dict(param_resolver or {})
        theta = params.get('theta', 0.0)
        return pd.DataFrame({'fidelity': [1.0 - 0.1 * theta ** 2]})

    def fake_minimize(fun, x0, options=None, method=None):
        minimize_calls.append((x0.copy(), options.copy(), method))
        loss = fun(x0)
        result = scipy.optimize.OptimizeResult(x=np.array([0.125]), fun=loss, success=True, message='deterministic test result')
        return result
    monkeypatch.setattr(xeb_fitting, 'benchmark_2q_xeb_fidelities', fake_benchmark)
    monkeypatch.setattr(xeb_fitting.optimize, 'minimize', fake_minimize)
    result = characterize_phased_fsim_parameters_with_xeb(sampled_df=sampled_df, parameterized_circuits=[], cycle_depths=[0, 1], options=options, initial_simplex_step_size=0.15, xatol=0.0001, fatol=1e-05, verbose=True)
    assert isinstance(result, XEBCharacterizationResult)
    assert set(result.optimization_results) == {('a', 'b')}
    assert result.optimization_results['a', 'b'].success is True
    assert result.final_params['a', 'b']['theta'] == pytest.approx(0.125)
    assert set(result.final_params['a', 'b']) == {'theta'}
    assert result.fidelities_df['fidelity'].iloc[0] == pytest.approx(1.0 - 0.1 * 0.125 ** 2)
    assert minimize_calls[0][0].tolist() == pytest.approx([0.2])
    assert minimize_calls[0][1]['initial_simplex'].shape == (2, 1)
    assert minimize_calls[0][1]['initial_simplex'][1, 0] == pytest.approx(0.35)
    assert minimize_calls[0][1]['xatol'] == 0.0001
    assert minimize_calls[0][1]['fatol'] == 1e-05
    assert minimize_calls[0][2] == 'nelder-mead'
    assert len(benchmark_calls) == 2
    assert benchmark_calls[0][3] == {'theta': pytest.approx(0.2)}
    assert benchmark_calls[1][3] == {'theta': pytest.approx(0.125)}
    output = capsys.readouterr().out
    assert 'Simulating with' in output
    assert 'theta' in output
    assert 'Loss:' in output

def test_characterization_by_pair_aggregates_without_pool_s0_10(monkeypatch):
    sampled_df = pd.DataFrame({'pair': [('a', 'b'), ('c', 'd'), ('a', 'b')], 'value': [1, 2, 3]})
    calls = []

    def fake_characterize(sampled_df, parameterized_circuits, cycle_depths, options, **kwargs):
        pair = sampled_df['pair'].unique()[0]
        calls.append((pair, sampled_df['value'].sum(), kwargs['verbose']))
        return XEBCharacterizationResult(optimization_results={pair: scipy.optimize.OptimizeResult(x=np.array([1.0]), success=True)}, final_params={pair: {'theta': float(pair[0] == 'a')}}, fidelities_df=pd.DataFrame({'pair': [pair], 'fidelity': [0.9], 'cycle_depth': [0]}))
    monkeypatch.setattr(xeb_fitting, 'characterize_phased_fsim_parameters_with_xeb', fake_characterize)
    options = XEBPhasedFSimCharacterizationOptions(theta_default=0.0, zeta_default=0.0, chi_default=0.0, gamma_default=0.0, phi_default=0.0)
    result = characterize_phased_fsim_parameters_with_xeb_by_pair(sampled_df, parameterized_circuits=[], cycle_depths=[0], options=options)
    assert set(result.optimization_results) == {('a', 'b'), ('c', 'd')}
    assert result.final_params['a', 'b']['theta'] == 1.0
    assert result.final_params['c', 'd']['theta'] == 0.0
    assert len(result.fidelities_df) == 2
    assert sorted(calls) == [(('a', 'b'), 4, False), (('c', 'd'), 2, False)]

def test_characterization_by_pair_uses_executor_map_s0_11(monkeypatch):
    sampled_df = pd.DataFrame({'pair': [('a', 'b'), ('c', 'd')]})

    def fake_characterize(sampled_df, parameterized_circuits, cycle_depths, options, **kwargs):
        pair = sampled_df['pair'].unique()[0]
        return XEBCharacterizationResult(optimization_results={pair: scipy.optimize.OptimizeResult(success=True)}, final_params={pair: {'theta': 0.5}}, fidelities_df=pd.DataFrame({'pair': [pair], 'fidelity': [0.8], 'cycle_depth': [0]}))
    monkeypatch.setattr(xeb_fitting, 'characterize_phased_fsim_parameters_with_xeb', fake_characterize)
    options = XEBPhasedFSimCharacterizationOptions(theta_default=0.0, zeta_default=0.0, chi_default=0.0, gamma_default=0.0, phi_default=0.0)
    with ThreadPoolExecutor(max_workers=2) as pool:
        result = characterize_phased_fsim_parameters_with_xeb_by_pair(sampled_df, parameterized_circuits=[], cycle_depths=[0], options=options, pool=pool)
    assert set(result.final_params) == {('a', 'b'), ('c', 'd')}
    assert all((params['theta'] == 0.5 for params in result.final_params.values()))
    assert len(result.fidelities_df) == 2

def test_closure_for_characterization_disables_verbosity_and_pool_s0_12(monkeypatch):
    calls = {}

    def fake_characterize(**kwargs):
        calls.update(kwargs)
        pair = kwargs['sampled_df']['pair'].unique()[0]
        return XEBCharacterizationResult(optimization_results={pair: scipy.optimize.OptimizeResult()}, final_params={pair: {'theta': 0.1}}, fidelities_df=pd.DataFrame())
    monkeypatch.setattr(xeb_fitting, 'characterize_phased_fsim_parameters_with_xeb', fake_characterize)
    options = XEBPhasedFSimCharacterizationOptions(theta_default=0.0, zeta_default=0.0, chi_default=0.0, gamma_default=0.0, phi_default=0.0)
    closure = _CharacterizePhasedFsimParametersWithXebClosure(parameterized_circuits=[], cycle_depths=[0], options=options, initial_simplex_step_size=0.2, xatol=0.0001, fatol=1e-05)
    result = closure(pd.DataFrame({'pair': [('a', 'b')]}))
    assert result.final_params['a', 'b']['theta'] == 0.1
    assert calls['verbose'] is False
    assert calls['pool'] is None
    assert calls['initial_simplex_step_size'] == 0.2
    assert calls['xatol'] == 0.0001
    assert calls['fatol'] == 1e-05

# === Segment 1 ===
import importlib
from concurrent.futures import ThreadPoolExecutor
import cirq
from cirq import ops
import numpy as np
import pandas as pd
import pytest
import scipy.optimize
from cirq.experiments.xeb_fitting import XEBCharacterizationOptions, XEBCharacterizationResult, XEBPhasedFSimCharacterizationOptions, SqrtISwapXEBOptions, _CharacterizePhasedFsimParametersWithXebClosure, _fit_exponential_decay, _try_defaults_from_unitary, before_and_after_characterization, benchmark_2q_xeb_fidelities, characterize_phased_fsim_parameters_with_xeb, characterize_phased_fsim_parameters_with_xeb_by_pair, exponential_decay, fit_exponential_decays, parameterize_circuit, phased_fsim_angles_from_gate
xeb_fitting = importlib.import_module('cirq.experiments.xeb_fitting')

def _sample_sampled_df_s1() -> pd.DataFrame:
    index = pd.MultiIndex.from_tuples([(0, 0), (0, 1)], names=['layer_i', 'cycle_depth'])
    return pd.DataFrame({'sampled_probs': [np.array([0.4, 0.4, 0.1, 0.1]), np.array([0.5, 0.3, 0.1, 0.1])], 'pair': [('a', 'b'), ('a', 'b')]}, index=index)

def test_phased_fsim_angles_from_known_gate_families_s1_1():
    sqrt = phased_fsim_angles_from_gate(ops.SQRT_ISWAP)
    sqrt_inv = phased_fsim_angles_from_gate(ops.SQRT_ISWAP_INV)
    fsim = phased_fsim_angles_from_gate(ops.FSimGate(theta=0.2, phi=-0.3))
    phased = phased_fsim_angles_from_gate(ops.PhasedFSimGate(theta=0.1, zeta=0.2, chi=0.3, gamma=0.4, phi=0.5))
    assert sqrt['theta_default'] == pytest.approx(-np.pi / 4)
    assert sqrt_inv['theta_default'] == pytest.approx(np.pi / 4)
    assert sqrt['gamma_default'] == 0
    assert fsim['theta_default'] == pytest.approx(0.2)
    assert fsim['phi_default'] == pytest.approx(-0.3)
    assert fsim['zeta_default'] == 0
    assert phased == {'theta_default': pytest.approx(0.1), 'zeta_default': pytest.approx(0.2), 'chi_default': pytest.approx(0.3), 'gamma_default': pytest.approx(0.4), 'phi_default': pytest.approx(0.5)}

def test_phased_fsim_angles_from_unitary_reconstructs_gate_s1_2():
    original = ops.PhasedFSimGate(theta=0.17, zeta=-0.23, chi=0.31, gamma=-0.11, phi=0.29)
    matrix_gate = ops.MatrixGate(cirq.unitary(original))
    defaults = phased_fsim_angles_from_gate(matrix_gate)
    reconstructed = ops.PhasedFSimGate(theta=defaults['theta_default'], zeta=defaults['zeta_default'], chi=defaults['chi_default'], gamma=defaults['gamma_default'], phi=defaults['phi_default'])
    assert np.allclose(cirq.unitary(reconstructed), cirq.unitary(original), atol=1e-07)

def test_unitary_angle_extraction_handles_zero_sin_and_cos_branches_s1_3():
    identity = ops.MatrixGate(np.eye(4))
    defaults = _try_defaults_from_unitary(identity)
    assert defaults is not None
    assert defaults['theta_default'] == pytest.approx(0.0, abs=1e-12)
    assert defaults['zeta_default'] == pytest.approx(0.0, abs=1e-12)
    assert defaults['chi_default'] == pytest.approx(0.0, abs=1e-12)
    assert defaults['gamma_default'] == pytest.approx(0.0, abs=1e-12)
    assert defaults['phi_default'] == pytest.approx(0.0, abs=1e-12)

# === Segment 2 ===
import dataclasses
import importlib
import inspect
from concurrent.futures import ThreadPoolExecutor
import cirq
import numpy as np
import pandas as pd
import pytest
import sympy
from cirq.experiments.xeb_fitting import XEBCharacterizationResult, XEBPhasedFSimCharacterizationOptions, before_and_after_characterization, benchmark_2q_xeb_fidelities
from cirq.experiments.xeb_simulation import simulate_2q_xeb_circuits
xeb_fitting = importlib.import_module('cirq.experiments.xeb_fitting')
Q0, Q1 = cirq.LineQubit.range(2)

def _prob_column_name(df: pd.DataFrame) -> str:
    """Find the array-valued probability column of a simulation dataframe."""
    for col in df.columns:
        values = list(df[col])
        if values and isinstance(values[0], (np.ndarray, list, tuple)):
            return col
    raise AssertionError(f'No array-valued column in {list(df.columns)}')

def _simulate(circuits_lib, cycle_depths, param_resolver=None, pool=None):
    sim_df = simulate_2q_xeb_circuits(circuits=circuits_lib, cycle_depths=cycle_depths, param_resolver=param_resolver, pool=pool)
    return sim_df

def _make_sampled_df(circuits_lib, cycle_depths, pairs, param_resolver=None, pool=None, noisy=False, seed=42):
    """Build a `sampled_df` compatible with the XEB benchmarking utilities."""
    sim_df = _simulate(circuits_lib, cycle_depths, param_resolver=param_resolver, pool=pool)
    flat = sim_df.reset_index()
    cols = list(flat.columns)
    prob_col = _prob_column_name(flat)
    if 'layer_i' in cols and 'cycle_depth' in cols:
        layer_col, depth_col = ('layer_i', 'cycle_depth')
        layer_vals = list(flat[layer_col])
        depth_vals = list(flat[depth_col])
    else:
        layer_vals, depth_vals = ([], [])
        for i in range(len(circuits_lib)):
            for d in cycle_depths:
                layer_vals.append(i)
                depth_vals.append(d)
        flat = flat.iloc[:len(layer_vals)]
    probs = [np.asarray(v, dtype=float) for v in flat[prob_col]]
    if noisy:
        rng = np.random.default_rng(seed)
        probs = [rng.dirichlet(np.ones(len(p))) for p in probs]
    index = pd.MultiIndex.from_arrays([np.asarray(layer_vals), np.asarray(depth_vals)], names=['layer_i', 'cycle_depth'])
    sampled_df = pd.DataFrame({'sampled_probs': probs, 'pair': [pairs[int(l)] for l in layer_vals]}, index=index)
    return sampled_df

def _rows(df: pd.DataFrame) -> pd.DataFrame:
    rows = df.reset_index()
    assert 'fidelity' in rows.columns
    assert 'pair' in rows.columns
    assert 'cycle_depth' in rows.columns
    return rows

def _make_result(final_params, fidelities_df) -> XEBCharacterizationResult:
    kwargs = {}
    for f in dataclasses.fields(XEBCharacterizationResult):
        if f.name == 'final_params':
            kwargs['final_params'] = final_params
        elif f.name == 'fidelities_df':
            kwargs['fidelities_df'] = fidelities_df
        else:
            kwargs[f.name] = None
    return XEBCharacterizationResult(**kwargs)

def _make_options(**overrides) -> XEBPhasedFSimCharacterizationOptions:
    """Construct XEBPhasedFSimCharacterizationOptions without hard-coding its signature."""
    sig = inspect.signature(XEBPhasedFSimCharacterizationOptions)
    kwargs = {}
    for name, param in sig.parameters.items():
        if name == 'self':
            continue
        if name in overrides:
            kwargs[name] = overrides[name]
        elif name.startswith('characterize_'):
            kwargs[name] = True
        elif name.endswith('_default'):
            kwargs[name] = 0.25
        elif param.default is not inspect.Parameter.empty:
            continue
        else:
            kwargs[name] = None
    return XEBPhasedFSimCharacterizationOptions(**kwargs)

def _default_field(options_cls, angle: str) -> str:
    names = {f.name for f in dataclasses.fields(options_cls)}
    for candidate in (f'{angle}_default', f'default_{angle}'):
        if candidate in names:
            return candidate
    pytest.fail(f"No default field for '{angle}' in {sorted(names)}")

def _symbol_for(angle: str) -> sympy.Symbol:
    for attr in (f'{angle.upper()}_SYMBOL', f'{angle}_SYMBOL'):
        val = getattr(xeb_fitting, attr, None)
        if isinstance(val, sympy.Symbol):
            return val
    return sympy.Symbol(angle)

def _fidelity_frame(pairs, cycle_depths, layer_fid, a):
    """A fidelities dataframe in the format produced by `benchmark_2q_xeb_fidelities`."""
    index = pd.Index(cycle_depths, name='cycle_depth')
    rows = []
    for pair in pairs:
        for d in cycle_depths:
            rows.append({'pair': pair, 'cycle_depth': d, 'fidelity': layer_fid * a ** d, 'fidelity_variance': 1e-06})
    df = pd.DataFrame(rows)
    return df.set_index('cycle_depth').sort_index()

def test_benchmark_2q_xeb_fidelities_raises_on_invalid_cycle_depths_s2_1():
    circuit = cirq.Circuit(cirq.H(Q0), cirq.CNOT(Q0, Q1))
    sampled_df = _make_sampled_df([circuit], [0], [('a', 'b')])
    with pytest.raises(ValueError, match='non-empty'):
        benchmark_2q_xeb_fidelities(sampled_df, [circuit], cycle_depths=[])
    with pytest.raises(ValueError):
        benchmark_2q_xeb_fidelities(sampled_df, [circuit], cycle_depths=[0, 5])

def test_get_parameterized_gate_uses_symbols_when_all_characterized_s2_2():
    options = _make_options(characterize_theta=True, characterize_zeta=True, characterize_chi=True, characterize_gamma=True, characterize_phi=True)
    gate = options.get_parameterized_gate()
    assert isinstance(gate, cirq.PhasedFSimGate)
    assert gate.num_qubits() == 2
    assert gate.theta == _symbol_for('theta')
    assert gate.zeta == _symbol_for('zeta')
    assert gate.chi == _symbol_for('chi')
    assert gate.gamma == _symbol_for('gamma')
    assert gate.phi == _symbol_for('phi')

def test_get_parameterized_gate_uses_defaults_when_none_characterized_s2_3():
    defaults = {'theta_default': 0.1, 'zeta_default': 0.2, 'chi_default': 0.3, 'gamma_default': 0.4, 'phi_default': 0.5}
    options = _make_options(characterize_theta=False, characterize_zeta=False, characterize_chi=False, characterize_gamma=False, characterize_phi=False, **defaults)
    gate = options.get_parameterized_gate()
    assert isinstance(gate, cirq.PhasedFSimGate)
    assert gate.theta == pytest.approx(0.1)
    assert gate.zeta == pytest.approx(0.2)
    assert gate.chi == pytest.approx(0.3)
    assert gate.gamma == pytest.approx(0.4)
    assert gate.phi == pytest.approx(0.5)

def test_get_parameterized_gate_mixes_symbols_and_defaults_s2_4():
    options = _make_options(characterize_theta=True, characterize_zeta=False, characterize_chi=True, characterize_gamma=False, characterize_phi=False, theta_default=0.15, zeta_default=0.25, chi_default=0.35, gamma_default=0.45, phi_default=0.55)
    gate = options.get_parameterized_gate()
    assert gate.theta == _symbol_for('theta')
    assert gate.chi == _symbol_for('chi')
    assert gate.zeta == pytest.approx(0.25)
    assert gate.gamma == pytest.approx(0.45)
    assert gate.phi == pytest.approx(0.55)

# === Segment 3 ===
from unittest import mock
import cirq
import numpy as np
import pytest
import importlib
xeb_fitting = importlib.import_module('cirq.experiments.xeb_fitting')
from cirq.experiments.xeb_fitting import XEBPhasedFSimCharacterizationOptions, phased_fsim_angles_from_gate

def test_defaults_set_is_false_when_no_relevant_defaults_are_set_s3_1():
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=False, characterize_gamma=False, characterize_phi=False, theta_default=None, zeta_default=None)
    assert options.defaults_set() is False

def test_get_initial_simplex_and_names_raises_when_default_is_missing_s3_2():
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=False, characterize_gamma=False, characterize_phi=False, theta_default=None)
    with pytest.raises(ValueError, match='theta_default was not set'):
        options.get_initial_simplex_and_names()

def test_get_initial_simplex_and_names_has_expected_values_and_geometry_s3_3():
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=False, characterize_gamma=False, characterize_phi=False, theta_default=0.1, zeta_default=0.2)
    simplex, names = options.get_initial_simplex_and_names(initial_simplex_step_size=0.05)
    assert names == ['theta', 'zeta']
    assert simplex.shape == (3, 2)
    np.testing.assert_allclose(simplex, np.array([[0.1, 0.2], [0.15, 0.2], [0.1, 0.25]]), atol=1e-12)

def test_phased_fsim_angles_from_gate_reads_all_angles_from_phased_fsim_gate_s3_4():
    gate = cirq.ops.PhasedFSimGate(theta=0.1, zeta=0.2, chi=0.3, gamma=0.4, phi=0.5)
    assert phased_fsim_angles_from_gate(gate) == {'theta_default': 0.1, 'zeta_default': 0.2, 'chi_default': 0.3, 'gamma_default': 0.4, 'phi_default': 0.5}

# === Segment 4 ===
import importlib
import cirq
import numpy as np
import pandas as pd
import pytest
import scipy.optimize
from cirq.experiments.xeb_fitting import XEBCharacterizationOptions, XEBCharacterizationResult, XEBPhasedFSimCharacterizationOptions, SqrtISwapXEBOptions, _CharacterizePhasedFsimParametersWithXebClosure, _fit_exponential_decay, _try_defaults_from_unitary, before_and_after_characterization, benchmark_2q_xeb_fidelities, characterize_phased_fsim_parameters_with_xeb, characterize_phased_fsim_parameters_with_xeb_by_pair, exponential_decay, fit_exponential_decays, parameterize_circuit, phased_fsim_angles_from_gate

def _phase_distance(actual, expected):
    return float(np.angle(np.exp(1j * (np.asarray(actual) - np.asarray(expected)))))

def test_qsc_r1_try_defaults_from_unitary_exercises_all_five_angle_keys_s4_1():
    expected_angles = {'theta': 0.37, 'zeta': 0.73, 'chi': -0.41, 'gamma': 0.29, 'phi': 0.83}
    gate = cirq.PhasedFSimGate(**expected_angles)
    expected_unitary = cirq.unitary(gate)
    defaults = _try_defaults_from_unitary(gate)
    assert defaults is not None
    assert set(defaults) == {'theta_default', 'phi_default', 'gamma_default', 'zeta_default', 'chi_default'}
    for name, angle in expected_angles.items():
        assert _phase_distance(defaults[f'{name}_default'], angle) < 1e-10
    reconstructed = cirq.unitary(cirq.PhasedFSimGate(theta=defaults['theta_default'], zeta=defaults['zeta_default'], chi=defaults['chi_default'], gamma=defaults['gamma_default'], phi=defaults['phi_default']))
    np.testing.assert_allclose(reconstructed, expected_unitary, rtol=1e-06, atol=1e-07)

def test_qsc_r1_phased_fsim_angles_from_gate_exercises_all_five_angle_keys_s4_2():
    expected_angles = {'theta': -0.37, 'zeta': 0.73, 'chi': 0.41, 'gamma': -0.29, 'phi': 0.83}
    gate = cirq.PhasedFSimGate(**expected_angles)
    defaults = phased_fsim_angles_from_gate(gate)
    assert defaults == {'theta_default': expected_angles['theta'], 'zeta_default': expected_angles['zeta'], 'chi_default': expected_angles['chi'], 'gamma_default': expected_angles['gamma'], 'phi_default': expected_angles['phi']}
    reconstructed = cirq.unitary(cirq.PhasedFSimGate(theta=defaults['theta_default'], zeta=defaults['zeta_default'], chi=defaults['chi_default'], gamma=defaults['gamma_default'], phi=defaults['phi_default']))
    np.testing.assert_allclose(reconstructed, cirq.unitary(gate), rtol=1e-06, atol=1e-07)

def test_qsc_r1_specialized_gate_defaults_are_exact_s4_3():
    sqrt_defaults = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP)
    assert sqrt_defaults == {'theta_default': -np.pi / 4, 'zeta_default': 0.0, 'chi_default': 0.0, 'gamma_default': 0.0, 'phi_default': 0.0}
    sqrt_inv_defaults = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP_INV)
    assert sqrt_inv_defaults == {'theta_default': np.pi / 4, 'zeta_default': 0.0, 'chi_default': 0.0, 'gamma_default': 0.0, 'phi_default': 0.0}
    fsim_defaults = phased_fsim_angles_from_gate(cirq.FSimGate(theta=0.37, phi=-0.83))
    assert fsim_defaults == {'theta_default': 0.37, 'zeta_default': 0.0, 'chi_default': 0.0, 'gamma_default': 0.0, 'phi_default': -0.83}

# === Segment 5 ===
import importlib
import cirq
import numpy as np
import pandas as pd
import pytest
import scipy.optimize
from cirq.experiments.xeb_fitting import XEBCharacterizationOptions, XEBCharacterizationResult, XEBPhasedFSimCharacterizationOptions, SqrtISwapXEBOptions, _CharacterizePhasedFsimParametersWithXebClosure, _fit_exponential_decay, _try_defaults_from_unitary, before_and_after_characterization, benchmark_2q_xeb_fidelities, characterize_phased_fsim_parameters_with_xeb, characterize_phased_fsim_parameters_with_xeb_by_pair, exponential_decay, fit_exponential_decays, parameterize_circuit, phased_fsim_angles_from_gate

def _phase_distance_s5(actual, expected):
    return float(np.angle(np.exp(1j * (np.asarray(actual) - np.asarray(expected)))))

def test_qsc_r1_fit_exponential_decays_exposes_every_record_key_with_exact_values_s5_1():
    cycle_depths = np.array([0, 1, 2, 3, 4], dtype=int)
    a = 0.91
    layer_fid = 0.82
    fidelities = exponential_decay(cycle_depths, a, layer_fid)
    fidelity_variance = np.array([0.01, 0.02, 0.03, 0.04, 0.05])
    df = pd.DataFrame({'pair': [('q0', 'q1')] * 5, 'cycle_depth': cycle_depths, 'fidelity': fidelities, 'fidelity_variance': fidelity_variance})
    fitted = fit_exponential_decays(df)
    assert list(fitted.columns) == ['a', 'layer_fid', 'cycle_depths', 'fidelities', 'a_std', 'layer_fid_std']
    assert fitted.index.tolist() == [('q0', 'q1')]
    row = fitted.iloc[0]
    np.testing.assert_allclose(row['a'], a, rtol=1e-06, atol=1e-08)
    np.testing.assert_allclose(row['layer_fid'], layer_fid, rtol=1e-06, atol=1e-08)
    np.testing.assert_array_equal(row['cycle_depths'], cycle_depths)
    np.testing.assert_allclose(row['fidelities'], fidelities, rtol=1e-12, atol=1e-14)
    reference_params, reference_pcov = scipy.optimize.curve_fit(exponential_decay, cycle_depths, fidelities, p0=(a, layer_fid), bounds=((0, 0), (1, 1)), maxfev=1000)
    reference_a_std, reference_layer_fid_std = np.sqrt(np.diag(reference_pcov))
    np.testing.assert_allclose(row['a_std'], reference_a_std, rtol=1e-06, atol=1e-10)
    np.testing.assert_allclose(row['layer_fid_std'], np.sqrt(reference_layer_fid_std ** 2 + fidelity_variance), rtol=1e-06, atol=1e-10)

def test_qsc_r1_before_and_after_characterization_joins_exact_fit_and_parameters_s5_2():
    cycle_depths = np.array([0, 1, 2, 3])
    before_fidelities = pd.DataFrame({'pair': [('q0', 'q1')] * 4, 'cycle_depth': cycle_depths, 'fidelity': exponential_decay(cycle_depths, 0.9, 0.8), 'fidelity_variance': np.full(4, 0.01)})
    after_fidelities = pd.DataFrame({'pair': [('q0', 'q1')] * 4, 'cycle_depth': cycle_depths, 'fidelity': exponential_decay(cycle_depths, 0.95, 0.86), 'fidelity_variance': np.full(4, 0.02)})
    characterization = XEBCharacterizationResult(optimization_results={('q0', 'q1'): scipy.optimize.OptimizeResult(x=np.array([0.37, 0.73]), success=True)}, final_params={('q0', 'q1'): {'theta': 0.37, 'zeta': 0.73}}, fidelities_df=after_fidelities)
    joined = before_and_after_characterization(before_fidelities, characterization)
    assert joined.index.tolist() == [('q0', 'q1')]
    row = joined.iloc[0]
    np.testing.assert_allclose(row['a_0'], 0.9, rtol=1e-06, atol=1e-08)
    np.testing.assert_allclose(row['layer_fid_0'], 0.8, rtol=1e-06, atol=1e-08)
    np.testing.assert_allclose(row['a_c'], 0.95, rtol=1e-06, atol=1e-08)
    np.testing.assert_allclose(row['layer_fid_c'], 0.86, rtol=1e-06, atol=1e-08)
    assert row['theta'] == 0.37
    assert row['zeta'] == 0.73
    assert row['characterized_angles'] == {'theta': 0.37, 'zeta': 0.73}

# === Segment 6 ===
import importlib
import cirq
import numpy as np
import pandas as pd
import pytest
import scipy.optimize
from cirq.experiments.xeb_fitting import XEBCharacterizationOptions, XEBPhasedFSimCharacterizationOptions, _fit_exponential_decay, _try_defaults_from_unitary, benchmark_2q_xeb_fidelities, characterize_phased_fsim_parameters_with_xeb, fit_exponential_decays, parameterize_circuit, phased_fsim_angles_from_gate
xeb_fitting = importlib.import_module('cirq.experiments.xeb_fitting')

def test_qsc_r2_phased_fsim_angles_from_gate_exact_all_default_keys_s6_1():
    phased_gate = cirq.PhasedFSimGate(theta=0.37, zeta=0.73, chi=0.41, gamma=0.29, phi=0.53)
    defaults = phased_fsim_angles_from_gate(phased_gate)
    assert set(defaults) == {'theta_default', 'zeta_default', 'chi_default', 'gamma_default', 'phi_default'}
    assert defaults == {'theta_default': phased_gate.theta, 'zeta_default': phased_gate.zeta, 'chi_default': phased_gate.chi, 'gamma_default': phased_gate.gamma, 'phi_default': phased_gate.phi}
    reconstructed = cirq.PhasedFSimGate(theta=defaults['theta_default'], zeta=defaults['zeta_default'], chi=defaults['chi_default'], gamma=defaults['gamma_default'], phi=defaults['phi_default'])
    np.testing.assert_allclose(cirq.unitary(reconstructed), cirq.unitary(phased_gate), rtol=1e-07, atol=1e-08)

def test_qsc_r2_fsim_and_sqrt_iswap_default_angles_are_exact_s6_2():
    fsim = cirq.FSimGate(theta=0.37, phi=-0.53)
    fsim_defaults = phased_fsim_angles_from_gate(fsim)
    assert fsim_defaults == {'theta_default': 0.37, 'zeta_default': 0.0, 'chi_default': 0.0, 'gamma_default': 0.0, 'phi_default': -0.53}
    sqrt_defaults = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP)
    assert sqrt_defaults == {'theta_default': -np.pi / 4, 'zeta_default': 0.0, 'chi_default': 0.0, 'gamma_default': 0.0, 'phi_default': 0.0}
    inv_sqrt_defaults = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP_INV)
    assert inv_sqrt_defaults == {'theta_default': np.pi / 4, 'zeta_default': 0.0, 'chi_default': 0.0, 'gamma_default': 0.0, 'phi_default': 0.0}
    np.testing.assert_allclose(cirq.unitary(cirq.PhasedFSimGate(theta=sqrt_defaults['theta_default'], zeta=sqrt_defaults['zeta_default'], chi=sqrt_defaults['chi_default'], gamma=sqrt_defaults['gamma_default'], phi=sqrt_defaults['phi_default'])), cirq.unitary(cirq.SQRT_ISWAP), rtol=1e-07, atol=1e-08)
    np.testing.assert_allclose(cirq.unitary(cirq.PhasedFSimGate(theta=inv_sqrt_defaults['theta_default'], zeta=inv_sqrt_defaults['zeta_default'], chi=inv_sqrt_defaults['chi_default'], gamma=inv_sqrt_defaults['gamma_default'], phi=inv_sqrt_defaults['phi_default'])), cirq.unitary(cirq.SQRT_ISWAP_INV), rtol=1e-07, atol=1e-08)

def test_qsc_r2_try_defaults_from_generic_unitary_exercises_all_five_keys_s6_3():
    source_gate = cirq.PhasedFSimGate(theta=0.37, zeta=0.73, chi=0.41, gamma=0.29, phi=0.53)
    source_unitary = cirq.unitary(source_gate)
    matrix_gate = cirq.MatrixGate(source_unitary)
    inferred = _try_defaults_from_unitary(matrix_gate)
    assert inferred is not None
    assert set(inferred) == {'theta_default', 'zeta_default', 'chi_default', 'gamma_default', 'phi_default'}
    u = source_unitary
    expected_gamma = np.angle(u[1, 1] * u[2, 2] - u[1, 2] * u[2, 1]) / -2
    expected_phi = -np.angle(u[3, 3]) - 2 * expected_gamma
    expected_zeta = np.angle(u[2, 2] / u[1, 1]) / 2
    expected_chi = np.angle(u[1, 2] / u[2, 1]) / 2
    expected_theta = np.angle(np.exp(1j * (expected_gamma + expected_zeta)) * u[1, 1] - np.exp(1j * (expected_gamma - expected_chi)) * u[1, 2])
    np.testing.assert_allclose(inferred['gamma_default'], expected_gamma, atol=1e-07)
    np.testing.assert_allclose(inferred['phi_default'], expected_phi, atol=1e-07)
    np.testing.assert_allclose(inferred['zeta_default'], expected_zeta, atol=1e-07)
    np.testing.assert_allclose(inferred['chi_default'], expected_chi, atol=1e-07)
    np.testing.assert_allclose(inferred['theta_default'], expected_theta, atol=1e-07)
    reconstructed = cirq.PhasedFSimGate(theta=inferred['theta_default'], zeta=inferred['zeta_default'], chi=inferred['chi_default'], gamma=inferred['gamma_default'], phi=inferred['phi_default'])
    np.testing.assert_allclose(cirq.unitary(reconstructed), source_unitary, rtol=1e-07, atol=1e-08)
    public_defaults = phased_fsim_angles_from_gate(matrix_gate)
    for key in inferred:
        np.testing.assert_allclose(public_defaults[key], inferred[key], rtol=1e-07, atol=1e-08)

def test_qsc_r2_options_defaults_set_exact_all_none_all_and_partial_s6_4():
    all_defaults = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    assert all_defaults.defaults_set() is True
    no_defaults = XEBPhasedFSimCharacterizationOptions()
    assert no_defaults.defaults_set() is False
    partial = XEBPhasedFSimCharacterizationOptions(theta_default=0.1)
    with pytest.raises(ValueError, match="Some angles are set, but values for \\['zeta', 'chi', 'gamma', 'phi'\\] are not\\."):
        partial.defaults_set()

def test_qsc_r2_benchmark_uses_all_sampled_depths_and_rejects_bad_depths_s6_5(monkeypatch):
    index = pd.MultiIndex.from_tuples([('a', 0, 0), ('a', 0, 1)], names=['pair', 'layer_i', 'cycle_depth'])
    sampled_df = pd.DataFrame({'sampled_probs': [[0.25, 0.25, 0.25, 0.25], [0.25, 0.25, 0.25, 0.25]]}, index=index)
    calls = []

    def fake_simulate(circuits, cycle_depths, param_resolver=None, pool=None):
        calls.append(list(cycle_depths))
        depths = np.asarray(cycle_depths)
        mask = sampled_df.index.get_level_values('cycle_depth').isin(depths)
        return pd.DataFrame({'pure_probs': [[0.4, 0.3, 0.2, 0.1]] * int(mask.sum())}, index=sampled_df.index[mask])
    monkeypatch.setattr(xeb_fitting, 'simulate_2q_xeb_circuits', fake_simulate)
    q0, q1 = cirq.LineQubit.range(2)
    circuits = [cirq.Circuit(cirq.CNOT(q0, q1))]
    result = benchmark_2q_xeb_fidelities(sampled_df, circuits)
    assert calls == [[0, 1]]
    assert result['cycle_depth'].tolist() == [0, 1]
    with pytest.raises(ValueError, match='non-empty array_like'):
        benchmark_2q_xeb_fidelities(sampled_df, circuits, cycle_depths=[])
    with pytest.raises(ValueError, match='not available in `sampled_df`'):
        benchmark_2q_xeb_fidelities(sampled_df, circuits, cycle_depths=[2])

def test_qsc_r2_fit_exponential_decays_exact_record_keys_and_values_s6_6():
    cycle_depths = np.arange(4)
    fidelities = np.array([1.0, 0.8, 0.64, 0.512])
    fidelity_variance = np.array([0.0001, 0.0002, 0.0003, 0.0004])
    fidelities_df = pd.DataFrame({'pair': [('a', 'b')] * 4, 'cycle_depth': cycle_depths, 'fidelity': fidelities, 'fidelity_variance': fidelity_variance})
    result = fit_exponential_decays(fidelities_df)
    assert result.index.tolist() == [('a', 'b')]
    assert set(result.columns) == {'a', 'layer_fid', 'cycle_depths', 'fidelities', 'a_std', 'layer_fid_std'}
    params, covariance = scipy.optimize.curve_fit(lambda x, a, layer_fid: a * layer_fid ** x, cycle_depths, fidelities, p0=(1.0, 0.8), bounds=((0, 0), (1, 1)), maxfev=1000)
    expected_stds = np.sqrt(np.diag(covariance))
    assert result.iloc[0]['a'] == pytest.approx(params[0], abs=1e-10)
    assert result.iloc[0]['layer_fid'] == pytest.approx(params[1], abs=1e-10)
    assert result.iloc[0]['a_std'] == pytest.approx(expected_stds[0], abs=1e-10)
    np.testing.assert_allclose(result.iloc[0]['cycle_depths'], cycle_depths)
    np.testing.assert_allclose(result.iloc[0]['fidelities'], fidelities)
    np.testing.assert_allclose(result.iloc[0]['layer_fid_std'], np.sqrt(expected_stds[1] ** 2 + fidelity_variance), rtol=1e-07, atol=1e-12)

def test_qsc_r2_fit_exponential_decay_degenerate_and_exact_model_s6_7():
    zero, zero_fid, inf_a, inf_fid = _fit_exponential_decay(np.array([0, 1]), np.array([0.0, 0.0]))
    assert zero == 0
    assert zero_fid == 0
    assert np.isinf(inf_a)
    assert np.isinf(inf_fid)
    x = np.arange(5)
    y = 0.97 * np.array([0.91 ** n for n in x])
    a, layer_fid, a_std, layer_fid_std = _fit_exponential_decay(x, y)
    assert a == pytest.approx(0.97, abs=1e-09)
    assert layer_fid == pytest.approx(0.91, abs=1e-09)
    assert a_std >= 0
    assert layer_fid_std >= 0

# === Segment 7 ===
import importlib
import cirq
import numpy as np
import pandas as pd
import pytest
import scipy.optimize
from cirq.experiments.xeb_fitting import XEBCharacterizationOptions, XEBPhasedFSimCharacterizationOptions, _fit_exponential_decay, _try_defaults_from_unitary, benchmark_2q_xeb_fidelities, characterize_phased_fsim_parameters_with_xeb, fit_exponential_decays, parameterize_circuit, phased_fsim_angles_from_gate
xeb_fitting = importlib.import_module('cirq.experiments.xeb_fitting')

def test_qsc_r2_parameterize_circuit_with_and_without_gate_family_s7_1():

    class _Options(XEBCharacterizationOptions):

        def should_parameterize(self, op):
            return False

        def get_parameterized_gate(self):
            return cirq.CZ

        def get_initial_simplex_and_names(self, initial_simplex_step_size=0.1):
            return (np.zeros((1, 0)), [])
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.X(q0), cirq.CNOT(q0, q1))
    without_family = parameterize_circuit(circuit, _Options())
    assert without_family == circuit
    with_family = parameterize_circuit(circuit, _Options(), target_gatefamily=cirq.GateFamily(cirq.CNOT))
    assert len(with_family) == 2
    assert with_family[0].operations[0] == cirq.X(q0)
    assert len(with_family[0].operations) == 1
    assert len(with_family[1].operations) == 1
    assert with_family[1].operations[0] == cirq.CZ(q0, q1)
    np.testing.assert_allclose(cirq.unitary(with_family), cirq.unitary(cirq.Circuit(cirq.X(q0), cirq.CZ(q0, q1))), rtol=1e-12, atol=1e-12)

def test_qsc_r2_benchmark_fidelities_exact_formula_and_depth_selection_s7_2(monkeypatch):
    pure_probs = np.array([[0.5, 0.25, 0.15, 0.1], [0.4, 0.3, 0.2, 0.1]], dtype=float)
    sampled_probs = np.array([[0.46, 0.29, 0.15, 0.1], [0.38, 0.31, 0.21, 0.1]], dtype=float)
    index = pd.MultiIndex.from_tuples([('a', 0, 0), ('a', 0, 1)], names=['pair', 'layer_i', 'cycle_depth'])
    sampled_df = pd.DataFrame({'sampled_probs': list(sampled_probs)}, index=index)
    calls = []

    def fake_simulate(circuits, cycle_depths, param_resolver=None, pool=None):
        calls.append((list(cycle_depths), param_resolver, pool))
        depths = np.asarray(cycle_depths)
        mask = sampled_df.index.get_level_values('cycle_depth').isin(depths)
        return pd.DataFrame({'pure_probs': list(pure_probs[mask])}, index=sampled_df.index[mask])
    monkeypatch.setattr(xeb_fitting, 'simulate_2q_xeb_circuits', fake_simulate)
    q0, q1 = cirq.LineQubit.range(2)
    circuits = [cirq.Circuit(cirq.CNOT(q0, q1))]
    executor = None
    result = benchmark_2q_xeb_fidelities(sampled_df, circuits, cycle_depths=[1], param_resolver={'theta': 0.25}, pool=executor)
    assert calls == [([1], {'theta': 0.25}, executor)]
    assert list(result.columns) == ['cycle_depth', 'fidelity', 'fidelity_variance', 'pair']
    assert result['cycle_depth'].tolist() == [1]
    assert result['pair'].tolist() == ['a']
    p = pure_probs[1]
    s = sampled_probs[1]
    e_u = np.sum(p ** 2)
    u_u = np.sum(p) / 4
    m_u = np.sum(p * s)
    var_m_u = np.sum(p ** 3 * (1 - p))
    x = e_u - u_u
    y = m_u - u_u
    expected_fidelity = x * y / x ** 2
    expected_variance = var_m_u * x ** 2 / x ** 2 ** 2
    assert result.iloc[0]['fidelity'] == pytest.approx(expected_fidelity, abs=1e-14)
    assert result.iloc[0]['fidelity_variance'] == pytest.approx(expected_variance, abs=1e-14)
