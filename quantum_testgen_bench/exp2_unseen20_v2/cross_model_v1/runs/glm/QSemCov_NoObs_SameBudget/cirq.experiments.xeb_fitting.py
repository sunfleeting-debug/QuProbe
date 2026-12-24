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
import numpy as np
import pandas as pd
import pytest
import scipy.optimize
import cirq
from cirq import ops
from cirq.experiments import xeb_fitting
from cirq.experiments.xeb_fitting import SqrtISwapXEBOptions, XEBCharacterizationResult, XEBPhasedFSimCharacterizationOptions, _CharacterizePhasedFsimParametersWithXebClosure, _fit_exponential_decay, _try_defaults_from_unitary, before_and_after_characterization, benchmark_2q_xeb_fidelities, characterize_phased_fsim_parameters_with_xeb_by_pair, exponential_decay, fit_exponential_decays, parameterize_circuit, phased_fsim_angles_from_gate

def test_qsc_noobs_r1_sqrt_iswap_and_fsim_dispatch_are_exact_s4_1():
    assert phased_fsim_angles_from_gate(ops.SQRT_ISWAP) == {'theta_default': -np.pi / 4, 'zeta_default': 0.0, 'chi_default': 0.0, 'gamma_default': 0.0, 'phi_default': 0.0}
    assert phased_fsim_angles_from_gate(ops.SQRT_ISWAP_INV) == {'theta_default': np.pi / 4, 'zeta_default': 0.0, 'chi_default': 0.0, 'gamma_default': 0.0, 'phi_default': 0.0}
    inv_sqrt2 = 1 / np.sqrt(2)
    expected_sqrt_iswap = np.array([[1, 0, 0, 0], [0, inv_sqrt2, 1j * inv_sqrt2, 0], [0, 1j * inv_sqrt2, inv_sqrt2, 0], [0, 0, 0, 1]], dtype=complex)
    np.testing.assert_allclose(cirq.unitary(ops.SQRT_ISWAP), expected_sqrt_iswap, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(cirq.unitary(ops.SQRT_ISWAP_INV), expected_sqrt_iswap.conj().T, rtol=1e-06, atol=1e-07)
    fsim = ops.FSimGate(theta=0.37, phi=0.83)
    assert phased_fsim_angles_from_gate(fsim) == {'theta_default': 0.37, 'zeta_default': 0.0, 'chi_default': 0.0, 'gamma_default': 0.0, 'phi_default': 0.83}
    expected_fsim = np.array([[1, 0, 0, 0], [0, np.cos(0.37), -1j * np.sin(0.37), 0], [0, -1j * np.sin(0.37), np.cos(0.37), 0], [0, 0, 0, np.exp(-1j * 0.83)]], dtype=complex)
    np.testing.assert_allclose(cirq.unitary(fsim), expected_fsim, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_try_defaults_from_unitary_reconstructs_phased_fsim_s4_2():
    gate = ops.PhasedFSimGate(theta=0.37, zeta=0.73, chi=0.41, gamma=0.29, phi=0.83)
    defaults = _try_defaults_from_unitary(gate)
    assert defaults is not None
    assert set(defaults) == {'theta_default', 'phi_default', 'gamma_default', 'zeta_default', 'chi_default'}
    reconstructed = ops.PhasedFSimGate(theta=defaults['theta_default'], phi=defaults['phi_default'], gamma=defaults['gamma_default'], zeta=defaults['zeta_default'], chi=defaults['chi_default'])
    np.testing.assert_allclose(cirq.unitary(reconstructed), cirq.unitary(gate), rtol=1e-06, atol=1e-07)
    rng = np.random.default_rng(42)
    z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    q, r = np.linalg.qr(z)
    phases = np.diag(r) / np.abs(np.diag(r))
    unitary = q * phases
    assert not np.allclose(unitary, unitary.conj().T)
    assert not np.allclose(unitary, unitary.T)
    generic_gate = ops.MatrixGate(unitary)
    assert _try_defaults_from_unitary(generic_gate) is None
    with pytest.raises(ValueError, match='Unknown default angles'):
        phased_fsim_angles_from_gate(generic_gate)

def test_qsc_noobs_r1_options_simplex_names_and_parameterized_gate_s4_3():
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=True, characterize_gamma=False, characterize_phi=False, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    simplex, names = options.get_initial_simplex_and_names(initial_simplex_step_size=0.25)
    assert names == ['theta', 'zeta', 'chi']
    expected = np.array([[0.1, 0.2, 0.3], [0.35, 0.2, 0.3], [0.1, 0.45, 0.3], [0.1, 0.2, 0.55]])
    np.testing.assert_allclose(simplex, expected, rtol=1e-12, atol=1e-12)
    gate = options.get_parameterized_gate()
    assert isinstance(gate, ops.PhasedFSimGate)
    assert gate.theta == xeb_fitting.THETA_SYMBOL
    assert gate.zeta == xeb_fitting.ZETA_SYMBOL
    assert gate.chi == xeb_fitting.CHI_SYMBOL
    assert gate.gamma == 0.4
    assert gate.phi == 0.5
    resolved = cirq.resolve_parameters(gate, {'theta': 0.37, 'zeta': 0.73, 'chi': 0.41})
    expected_resolved = ops.PhasedFSimGate(theta=0.37, zeta=0.73, chi=0.41, gamma=0.4, phi=0.5)
    np.testing.assert_allclose(cirq.unitary(resolved), cirq.unitary(expected_resolved), rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_options_defaults_contract_and_json_s4_4():
    empty = XEBPhasedFSimCharacterizationOptions()
    assert empty.defaults_set() is False
    assert empty._json_dict_() == {'characterize_theta': True, 'characterize_zeta': True, 'characterize_chi': True, 'characterize_gamma': True, 'characterize_phi': True, 'theta_default': None, 'zeta_default': None, 'chi_default': None, 'gamma_default': None, 'phi_default': None}
    partial = XEBPhasedFSimCharacterizationOptions(theta_default=0.37)
    with pytest.raises(ValueError, match='Some angles are set.*zeta.*chi.*gamma.*phi'):
        partial.defaults_set()
    complete = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    assert complete.defaults_set() is True
    sqrt_options = SqrtISwapXEBOptions()
    assert sqrt_options.theta_default == -np.pi / 4
    assert sqrt_options.zeta_default == 0.0
    assert sqrt_options.chi_default == 0.0
    assert sqrt_options.gamma_default == 0.0
    assert sqrt_options.phi_default == 0.0

def test_qsc_noobs_r1_should_parameterize_all_documented_gate_families_s4_5():
    q0, q1 = cirq.LineQubit.range(2)
    options = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    assert options.should_parameterize(ops.PhasedFSimGate(theta=0.37, zeta=0.73, chi=0.41).on(q0, q1))
    assert options.should_parameterize(ops.ISwapPowGate(exponent=0.37).on(q0, q1))
    assert options.should_parameterize(ops.FSimGate(theta=0.37, phi=0.73).on(q0, q1))
    assert not options.should_parameterize(ops.CZPowGate(exponent=0.37).on(q0, q1))
    assert not options.should_parameterize(ops.X(q0))

def test_qsc_noobs_r1_benchmark_rejects_invalid_cycle_depths_s4_6():
    index = pd.MultiIndex.from_tuples([(0, 0), (0, 1)], names=['layer_i', 'cycle_depth'])
    sampled_df = pd.DataFrame({'sampled_probs': [np.full(16, 1 / 16), np.full(16, 1 / 16)], 'pair': [('a', 'b'), ('a', 'b')]}, index=index)
    with pytest.raises(ValueError, match='non-empty'):
        benchmark_2q_xeb_fidelities(sampled_df, [], cycle_depths=[])
    with pytest.raises(ValueError, match='not.*available.*\\[2\\]'):
        benchmark_2q_xeb_fidelities(sampled_df, [], cycle_depths=[2])

def test_qsc_noobs_r1_exponential_decay_and_nonlinear_fit_are_exact_s4_7():
    depths = np.arange(7)
    a = 0.8
    layer_fid = 0.93
    values = exponential_decay(depths, a, layer_fid)
    np.testing.assert_allclose(values, a * layer_fid ** depths, rtol=1e-14, atol=1e-14)
    fitted_a, fitted_fid, a_std, fid_std = _fit_exponential_decay(depths, values)
    assert fitted_a == pytest.approx(a, rel=1e-07, abs=1e-08)
    assert fitted_fid == pytest.approx(layer_fid, rel=1e-07, abs=1e-08)
    assert np.isfinite(a_std) and a_std >= 0
    assert np.isfinite(fid_std) and fid_std >= 0
    edge = _fit_exponential_decay(np.array([0, 1]), np.array([0.0, 0.0]))
    assert edge == (0, 0, np.inf, np.inf)

def test_qsc_noobs_r1_characterization_by_pair_partitions_inputs_and_merges_results_s4_8(monkeypatch):
    sampled_df = pd.DataFrame({'pair': ['a', 'a', 'b', 'b'], 'cycle_depth': [0, 1, 0, 1], 'sampled_probs': [np.full(16, 1 / 16)] * 4})
    options = object()
    captured = []

    def fake_characterize(**kwargs):
        captured.append(kwargs)
        pair = kwargs['sampled_df']['pair'].iloc[0]
        optimization = scipy.optimize.OptimizeResult(x=np.array([0.1, 0.2]), fun=0.25, success=True)
        return XEBCharacterizationResult(optimization_results={pair: optimization}, final_params={pair: {'theta': 0.1 + 0.01 * len(pair), 'zeta': 0.2}}, fidelities_df=pd.DataFrame({'pair': [pair], 'cycle_depth': [0], 'fidelity': [0.9], 'fidelity_variance': [0.01]}))
    monkeypatch.setattr(xeb_fitting, 'characterize_phased_fsim_parameters_with_xeb', fake_characterize)
    result = characterize_phased_fsim_parameters_with_xeb_by_pair(sampled_df=sampled_df, parameterized_circuits=[], cycle_depths=[0, 1], options=options, initial_simplex_step_size=0.2, xatol=0.003, fatol=0.004)
    assert [call['sampled_df']['pair'].unique().tolist() for call in captured] == [['a'], ['b']]
    for call in captured:
        assert call['options'] is options
        assert call['cycle_depths'] == [0, 1]
        assert call['initial_simplex_step_size'] == 0.2
        assert call['xatol'] == 0.003
        assert call['fatol'] == 0.004
        assert call['verbose'] is False
        assert call['pool'] is None
    assert set(result.final_params) == {'a', 'b'}
    assert result.final_params['a'] == {'theta': 0.11, 'zeta': 0.2}
    assert result.final_params['b'] == {'theta': 0.11, 'zeta': 0.2}
    assert set(result.optimization_results) == {'a', 'b'}
    assert result.fidelities_df['pair'].tolist() == ['a', 'b']

# === Segment 5 ===
import numpy as np
import pandas as pd
import pytest
import scipy.optimize
import cirq
from cirq import ops
from cirq.experiments import xeb_fitting
from cirq.experiments.xeb_fitting import XEBCharacterizationResult, XEBPhasedFSimCharacterizationOptions, _fit_exponential_decay, before_and_after_characterization, benchmark_2q_xeb_fidelities, fit_exponential_decays, parameterize_circuit, phased_fsim_angles_from_gate

def test_qsc_noobs_r1_benchmark_uses_first_principles_fidelity_and_variance_s5_1(monkeypatch):
    rng = np.random.default_rng(42)
    pure = rng.random((2, 16)) + 0.1
    sampled = rng.random((2, 16)) + 0.2
    pure /= pure.sum(axis=1, keepdims=True)
    sampled /= sampled.sum(axis=1, keepdims=True)
    index = pd.MultiIndex.from_tuples([(0, 0), (0, 1)], names=['layer_i', 'cycle_depth'])
    sampled_df = pd.DataFrame({'sampled_probs': list(sampled), 'pair': [('a', 'b'), ('a', 'b')]}, index=index)

    def fake_simulate(**kwargs):
        np.testing.assert_array_equal(kwargs['cycle_depths'], [0, 1])
        return pd.DataFrame({'pure_probs': list(pure)}, index=index)
    monkeypatch.setattr(xeb_fitting, 'simulate_2q_xeb_circuits', fake_simulate)
    result = benchmark_2q_xeb_fidelities(sampled_df, [cirq.Circuit(cirq.CZ(*cirq.LineQubit.range(2)))])
    assert {'cycle_depth', 'fidelity', 'fidelity_variance', 'pair'}.issubset(result.columns)
    if 'layer_i' in result.columns:
        assert result['layer_i'].tolist() == [0, 0]
    assert sorted(result['cycle_depth'].tolist()) == [0, 1]
    for depth in [0, 1]:
        row = result.loc[result['cycle_depth'] == depth].iloc[0]
        p = pure[depth]
        q = sampled[depth]
        e_u = np.sum(p ** 2)
        u_u = np.sum(p) / 4
        m_u = np.sum(p * q)
        var_m_u = np.sum(p ** 3 * (1 - p))
        x = e_u - u_u
        y = m_u - u_u
        expected_fidelity = x * y / x ** 2
        expected_variance = var_m_u / x ** 2
        assert row.fidelity == pytest.approx(expected_fidelity, rel=1e-12, abs=1e-12)
        assert row.fidelity_variance == pytest.approx(expected_variance, rel=1e-12, abs=1e-12)
        assert row.pair == ('a', 'b')

# === Segment 6 ===
import cirq
import numpy as np
import pandas as pd
import pytest
from cirq.experiments import xeb_fitting
from cirq.experiments.xeb_fitting import XEBCharacterizationResult, XEBPhasedFSimCharacterizationOptions, before_and_after_characterization, benchmark_2q_xeb_fidelities, fit_exponential_decays, parameterize_circuit

def test_qsc_noobs_r2_benchmark_pair_i_grouping_path_s6_1(monkeypatch):
    pure_probs = np.array([0.5, 0.25, 0.125, 0.125], dtype=float)
    sampled_probs = np.array([0.4, 0.3, 0.2, 0.1], dtype=float)
    pair = (cirq.LineQubit(0), cirq.LineQubit(1))

    def fake_simulate_2q_xeb_circuits(**kwargs):
        return pd.DataFrame({'pure_probs': [pure_probs]}, index=pd.Index([2], name='cycle_depth'))
    monkeypatch.setattr(xeb_fitting, 'simulate_2q_xeb_circuits', fake_simulate_2q_xeb_circuits)
    sampled_df = pd.DataFrame({'sampled_probs': [sampled_probs], 'layer_i': [3], 'pair_i': [7], 'pair': [pair]}, index=pd.Index([2], name='cycle_depth'))
    result = benchmark_2q_xeb_fidelities(sampled_df, [cirq.Circuit()])
    assert result['layer_i'].tolist() == [3]
    assert result['pair_i'].tolist() == [7]
    assert result['cycle_depth'].tolist() == [2]
    assert result['pair'].iloc[0] == pair
    e_u = np.sum(pure_probs ** 2)
    u_u = np.sum(pure_probs) / 4
    m_u = np.sum(pure_probs * sampled_probs)
    x = e_u - u_u
    y = m_u - u_u
    np.testing.assert_allclose(result['fidelity'].iloc[0], x * y / x ** 2, rtol=1e-12, atol=1e-12)
    expected_variance = np.sum(pure_probs ** 3 * (1 - pure_probs)) / x ** 2
    np.testing.assert_allclose(result['fidelity_variance'].iloc[0], expected_variance, rtol=1e-12, atol=1e-12)

def test_qsc_noobs_r2_benchmark_rejects_ambiguous_pair_in_group_s6_2(monkeypatch):
    pure_probs = np.array([0.5, 0.25, 0.125, 0.125], dtype=float)
    sampled_probs = np.array([0.4, 0.3, 0.2, 0.1], dtype=float)
    pairs = [(cirq.LineQubit(0), cirq.LineQubit(1)), (cirq.LineQubit(0), cirq.LineQubit(2))]

    def fake_simulate_2q_xeb_circuits(**kwargs):
        return pd.DataFrame({'pure_probs': [pure_probs, pure_probs]}, index=pd.Index([0, 0], name='cycle_depth'))
    monkeypatch.setattr(xeb_fitting, 'simulate_2q_xeb_circuits', fake_simulate_2q_xeb_circuits)
    sampled_df = pd.DataFrame({'sampled_probs': [sampled_probs, sampled_probs], 'pair': pairs}, index=pd.Index([0, 0], name='cycle_depth'))
    with pytest.raises(AssertionError, match='multiple values for pair'):
        benchmark_2q_xeb_fidelities(sampled_df, [cirq.Circuit()])

def test_qsc_noobs_r2_benchmark_cycle_depth_contract_s6_3(monkeypatch):
    monkeypatch.setattr(xeb_fitting, 'simulate_2q_xeb_circuits', lambda **kwargs: pd.DataFrame({'pure_probs': [np.full(4, 0.25)]}, index=pd.Index([0], name='cycle_depth')))
    sampled_df = pd.DataFrame({'sampled_probs': [np.full(4, 0.25)]}, index=pd.Index([0], name='cycle_depth'))
    with pytest.raises(ValueError, match='non-empty array_like'):
        benchmark_2q_xeb_fidelities(sampled_df, [cirq.Circuit()], cycle_depths=[])
    with pytest.raises(ValueError, match='not available in.*sampled_df'):
        benchmark_2q_xeb_fidelities(sampled_df, [cirq.Circuit()], cycle_depths=[2])

def test_qsc_noobs_r2_before_after_uses_actual_exponential_fit_s6_4():
    pair = (cirq.LineQubit(0), cirq.LineQubit(1))
    depths = np.array([0, 1, 2, 3], dtype=int)
    pre_fidelities = 0.97 ** depths
    post_fidelities = 0.99 ** depths

    def make_frame(fidelities):
        return pd.DataFrame({'pair': [pair] * len(depths), 'cycle_depth': depths, 'fidelity': fidelities, 'fidelity_variance': np.zeros(len(depths))})
    pre_input = make_frame(pre_fidelities)
    post_input = make_frame(post_fidelities)
    independent_fit = fit_exponential_decays(pre_input)
    np.testing.assert_allclose(independent_fit['layer_fid'].to_numpy(), [0.97], rtol=2e-05, atol=2e-06)
    np.testing.assert_allclose(independent_fit['a'].to_numpy(), [1.0], rtol=2e-05, atol=2e-06)
    characterization_result = XEBCharacterizationResult(optimization_results={pair: None}, final_params={pair: {'theta': 0.37, 'zeta': 0.73}}, fidelities_df=post_input)
    result = before_and_after_characterization(pre_input, characterization_result)
    np.testing.assert_allclose(result['layer_fid_0'].to_numpy(), [0.97], rtol=2e-05, atol=2e-06)
    np.testing.assert_allclose(result['layer_fid_c'].to_numpy(), [0.99], rtol=2e-05, atol=2e-06)
    np.testing.assert_allclose(result['theta'].to_numpy(), [0.37], rtol=0, atol=0)
    np.testing.assert_allclose(result['zeta'].to_numpy(), [0.73], rtol=0, atol=0)
    assert result['characterized_angles'].iloc[0] == {'theta': 0.37, 'zeta': 0.73}

# === Segment 7 ===
import cirq
import numpy as np
import pandas as pd
import pytest
import sympy
from cirq.experiments import xeb_fitting
from cirq.experiments.xeb_fitting import XEBCharacterizationResult, XEBPhasedFSimCharacterizationOptions, before_and_after_characterization, benchmark_2q_xeb_fidelities, parameterize_circuit

def test_qsc_noobs_r2_benchmark_explicit_depths_and_missing_pair_key_s7_1(monkeypatch):
    pure_probs = np.array([0.5, 0.25, 0.125, 0.125], dtype=float)
    sampled_probs = np.array([0.4, 0.3, 0.2, 0.1], dtype=float)
    captured = {}

    def fake_simulate_2q_xeb_circuits(**kwargs):
        captured.update(kwargs)
        return pd.DataFrame({'pure_probs': [pure_probs]}, index=pd.Index([0], name='cycle_depth'))
    monkeypatch.setattr(xeb_fitting, 'simulate_2q_xeb_circuits', fake_simulate_2q_xeb_circuits)
    sampled_df = pd.DataFrame({'sampled_probs': [sampled_probs]}, index=pd.Index([0], name='cycle_depth'))
    circuits = [cirq.Circuit(cirq.I(cirq.LineQubit(0)), cirq.I(cirq.LineQubit(1)))]
    result = benchmark_2q_xeb_fidelities(sampled_df, circuits, cycle_depths=[0])
    assert captured['cycle_depths'] == [0]
    assert captured['circuits'] is circuits
    assert captured['param_resolver'] is None
    assert result['cycle_depth'].tolist() == [0]
    e_u = np.sum(pure_probs ** 2)
    u_u = np.sum(pure_probs) / 4
    m_u = np.sum(pure_probs * sampled_probs)
    x = e_u - u_u
    y = m_u - u_u
    expected_fidelity = x * y / x ** 2
    expected_variance = np.sum(pure_probs ** 3 * (1 - pure_probs)) * x ** 2 / x ** 4
    np.testing.assert_allclose(result['fidelity'].iloc[0], expected_fidelity, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(result['fidelity_variance'].iloc[0], expected_variance, rtol=1e-12, atol=1e-12)
    assert expected_fidelity == pytest.approx(2 / 3, rel=1e-12)
    assert expected_variance == pytest.approx(53 / 6, rel=1e-12)
    assert 'pair' not in result.columns

def test_qsc_noobs_r2_before_after_characterization_exact_angle_mapping_s7_2(monkeypatch):
    pairs = [(cirq.LineQubit(0), cirq.LineQubit(1)), (cirq.LineQubit(0), cirq.LineQubit(2))]
    pair_column = [pairs[0], pairs[1], pairs[0], pairs[1]]
    pre_input = pd.DataFrame({'pair': pair_column, 'cycle_depth': [0, 1, 0, 1], 'fidelity': [1.0, 0.9, 1.0, 0.8], 'fidelity_variance': [0.0, 0.0, 0.0, 0.0]})
    post_input = pd.DataFrame({'pair': pair_column, 'cycle_depth': [0, 1, 0, 1], 'fidelity': [1.0, 0.95, 1.0, 0.75], 'fidelity_variance': [0.0, 0.0, 0.0, 0.0]})
    pair_index = pd.Index(pairs, tupleize_cols=False, name='pair')
    pre_fit = pd.DataFrame({'a': [0.98, 0.97], 'layer_fid': [0.9, 0.8], 'a_std': [0.01, 0.02], 'layer_fid_std': [0.03, 0.04]}, index=pair_index)
    post_fit = pd.DataFrame({'a': [0.99, 0.96], 'layer_fid': [0.95, 0.75], 'a_std': [0.005, 0.01], 'layer_fid_std': [0.015, 0.02]}, index=pair_index)
    fit_calls = []

    def fake_fit_exponential_decays(frame):
        fit_calls.append(frame)
        return pre_fit if fit_calls[-1] is pre_input else post_fit
    monkeypatch.setattr(xeb_fitting, 'fit_exponential_decays', fake_fit_exponential_decays)
    final_params = {pairs[0]: {'theta': 0.11, 'zeta': 0.22, 'chi': 0.33, 'gamma': 0.44, 'phi': 0.55}, pairs[1]: {'theta': 1.11, 'zeta': 1.22, 'chi': 1.33, 'gamma': 1.44, 'phi': 1.55}}
    characterization_result = XEBCharacterizationResult(optimization_results={pair: None for pair in pairs}, final_params=final_params, fidelities_df=post_input)
    result = before_and_after_characterization(pre_input, characterization_result)
    assert len(fit_calls) == 2
    assert fit_calls[0] is pre_input
    assert fit_calls[1] is post_input
    assert result.index.tolist() == pairs
    np.testing.assert_allclose(result['a_0'], [0.98, 0.97], rtol=0, atol=0)
    np.testing.assert_allclose(result['a_c'], [0.99, 0.96], rtol=0, atol=0)
    np.testing.assert_allclose(result['layer_fid_0'], [0.9, 0.8], rtol=0, atol=0)
    np.testing.assert_allclose(result['layer_fid_c'], [0.95, 0.75], rtol=0, atol=0)
    np.testing.assert_allclose(result['theta'], [0.11, 1.11], rtol=0, atol=0)
    np.testing.assert_allclose(result['zeta'], [0.22, 1.22], rtol=0, atol=0)
    np.testing.assert_allclose(result['chi'], [0.33, 1.33], rtol=0, atol=0)
    np.testing.assert_allclose(result['gamma'], [0.44, 1.44], rtol=0, atol=0)
    np.testing.assert_allclose(result['phi'], [0.55, 1.55], rtol=0, atol=0)
    assert result['characterized_angles'].tolist() == [final_params[pairs[0]], final_params[pairs[1]]]

def test_qsc_noobs_r2_parameterize_circuit_without_target_gate_family_s7_3():
    q0, q1 = cirq.LineQubit.range(2)
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=True, characterize_gamma=True, characterize_phi=True, theta_default=0.37, zeta_default=0.73, chi_default=-0.19, gamma_default=0.41, phi_default=-0.53)
    original_gate = cirq.PhasedFSimGate(theta=0.11, zeta=0.22, chi=0.33, gamma=0.44, phi=0.55)
    circuit = cirq.Circuit(cirq.Moment(original_gate.on(q0, q1)), cirq.Moment(cirq.X(q0), cirq.Y(q1)))
    parameterized = parameterize_circuit(circuit, options)
    expected_gate = options.get_parameterized_gate()
    assert parameterized[0].operations[0].gate == expected_gate
    assert parameterized[0].operations[0].qubits == (q0, q1)
    assert parameterized[1].operations[0].gate == cirq.X
    assert parameterized[1].operations[1].gate == cirq.Y
    assert isinstance(expected_gate.theta, sympy.Symbol)
    assert isinstance(expected_gate.zeta, sympy.Symbol)
    assert isinstance(expected_gate.chi, sympy.Symbol)
    assert isinstance(expected_gate.gamma, sympy.Symbol)
    assert isinstance(expected_gate.phi, sympy.Symbol)
    assert len(parameterized) == 2
    assert parameterized[0].operations[0].gate != original_gate
