from __future__ import annotations

# === Segment 0 ===
"""Deterministic pytest unit tests for ``cirq.experiments.xeb_fitting``.

These tests import exclusively from the real installed package
``cirq.experiments.xeb_fitting`` (never from the local read-only copy).
"""
import dataclasses
import cirq
import numpy as np
import pandas as pd
import pytest
from cirq.experiments import xeb_fitting as xf
from cirq.experiments.random_quantum_circuit_generation import random_rotations_between_two_qubit_circuit
from cirq.experiments.xeb_fitting import CHI_SYMBOL, GAMMA_SYMBOL, PHI_SYMBOL, THETA_SYMBOL, ZETA_SYMBOL, SqrtISwapXEBOptions, XEBCharacterizationOptions, XEBCharacterizationResult, XEBPhasedFSimCharacterizationOptions, benchmark_2q_xeb_fidelities, characterize_phased_fsim_parameters_with_xeb, characterize_phased_fsim_parameters_with_xeb_by_pair, exponential_decay, fit_exponential_decays, parameterize_circuit, phased_fsim_angles_from_gate
from cirq.experiments.xeb_fitting import _CharacterizePhasedFsimParametersWithXebClosure, _fit_exponential_decay, _try_defaults_from_unitary
from cirq.experiments.xeb_sampling import sample_2q_xeb_circuits
DEPTHS = (1, 2, 3, 4)
N_CIRCUITS = 6
REPETITIONS = 2000

def _make_circuits(qubits, n=N_CIRCUITS, depth=20, seed0=0):
    return [random_rotations_between_two_qubit_circuit(qubits[0], qubits[1], depth=depth, seed=seed0 + i) for i in range(n)]

@pytest.fixture(scope='module')
def single_pair():
    qubits = cirq.LineQubit.range(2)
    circuits = _make_circuits(qubits)
    sampler = cirq.Simulator(seed=1234)
    sampled_df = sample_2q_xeb_circuits(sampler, circuits, list(DEPTHS), repetitions=REPETITIONS, progress_bar=None, shuffle=7)
    return (qubits, circuits, sampled_df)

@pytest.fixture(scope='module')
def benchmarked(single_pair):
    qubits, circuits, sampled_df = single_pair
    return benchmark_2q_xeb_fidelities(sampled_df, circuits, cycle_depths=list(DEPTHS))

@pytest.fixture(scope='module')
def parameterized(single_pair):
    _, circuits, _ = single_pair
    opts = SqrtISwapXEBOptions()
    return [parameterize_circuit(c, opts) for c in circuits]

@pytest.fixture(scope='module')
def characterization(single_pair, parameterized):
    _, _, sampled_df = single_pair
    opts = SqrtISwapXEBOptions()
    return characterize_phased_fsim_parameters_with_xeb(sampled_df, parameterized, list(DEPTHS), opts, verbose=False, xatol=0.05, fatol=0.05)

@pytest.fixture(scope='module')
def two_pair_benchmarked():
    """A multi-pair benchmark dataframe exercising the ``layer_i``/``pair_i`` path."""
    qubits = cirq.LineQubit.range(4)
    sampler = cirq.Simulator(seed=99)
    circuits_a = _make_circuits(qubits[:2], n=3, depth=20, seed0=0)
    circuits_b = _make_circuits(qubits[2:], n=3, depth=20, seed0=50)
    circuits = circuits_a + circuits_b
    df_a = sample_2q_xeb_circuits(sampler, circuits_a, list(DEPTHS), repetitions=1000, progress_bar=None, shuffle=3)
    df_b = sample_2q_xeb_circuits(sampler, circuits_b, list(DEPTHS), repetitions=1000, progress_bar=None, shuffle=5)

    def relabel(df, offset, pair, pair_i):
        df = df.copy()
        idx = df.index.to_frame(index=False)
        idx['circuit_i'] = idx['circuit_i'] + offset
        df.index = pd.MultiIndex.from_frame(idx)
        df['pair'] = [pair] * len(df)
        df['layer_i'] = 0
        df['pair_i'] = pair_i
        return df
    multi = pd.concat([relabel(df_a, 0, (qubits[0], qubits[1]), 0), relabel(df_b, 3, (qubits[2], qubits[3]), 1)])
    result = benchmark_2q_xeb_fidelities(multi, circuits, cycle_depths=list(DEPTHS))
    return (multi, circuits, result)

def test_symbols_are_named_sympy_symbols_s0_1():
    expected = {THETA_SYMBOL: 'theta', ZETA_SYMBOL: 'zeta', CHI_SYMBOL: 'chi', GAMMA_SYMBOL: 'gamma', PHI_SYMBOL: 'phi'}
    for sym, name in expected.items():
        assert sym.name == name

def test_qpair_type_alias_present_s0_2():
    assert hasattr(xf, 'QPair_T')

def test_exponential_decay_exact_values_s0_3():
    depths = np.array([0, 1, 2, 3])
    out = exponential_decay(depths, 1.0, 0.9)
    np.testing.assert_allclose(out, [1.0, 0.9, 0.81, 0.729])
    np.testing.assert_allclose(exponential_decay(depths, 0.5, 0.3)[0], 0.5)

def test_exponential_decay_shape_and_type_s0_4():
    depths = np.arange(5)
    out = exponential_decay(depths, 0.8, 0.95)
    assert isinstance(out, np.ndarray)
    assert out.shape == (5,)
    np.testing.assert_allclose(out, 0.8 * 0.95 ** depths)

def test_fit_exponential_decay_recovers_known_parameters_s0_5():
    depths = np.array([1, 2, 3, 4, 5, 6])
    a_true, fid_true = (0.97, 0.9)
    fids = exponential_decay(depths, a_true, fid_true)
    a, layer_fid, a_std, layer_fid_std = _fit_exponential_decay(depths, fids)
    assert a == pytest.approx(a_true, abs=0.0001)
    assert layer_fid == pytest.approx(fid_true, abs=0.0001)
    assert a_std >= 0
    assert layer_fid_std >= 0
    assert np.isfinite(a_std) and np.isfinite(layer_fid_std)

def test_fit_exponential_decay_too_few_positives_returns_infinities_s0_6():
    depths = np.array([1, 2, 3])
    a, layer_fid, a_std, layer_fid_std = _fit_exponential_decay(depths, np.array([-0.1, -0.2, -0.3]))
    assert (a, layer_fid) == (0, 0)
    assert np.isinf(a_std) and np.isinf(layer_fid_std)

def test_fit_exponential_decay_single_positive_returns_infinities_s0_7():
    depths = np.array([1, 2, 3])
    a, layer_fid, a_std, layer_fid_std = _fit_exponential_decay(depths, np.array([0.5, -0.2, -0.3]))
    assert (a, layer_fid) == (0, 0)
    assert np.isinf(a_std) and np.isinf(layer_fid_std)

def test_phased_fsim_angles_sqrt_iswap_s0_8():
    angles = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP)
    assert angles['theta_default'] == pytest.approx(-np.pi / 4)
    for key in ('zeta_default', 'chi_default', 'gamma_default', 'phi_default'):
        assert angles[key] == pytest.approx(0.0)

def test_phased_fsim_angles_sqrt_iswap_inv_s0_9():
    angles = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP_INV)
    assert angles['theta_default'] == pytest.approx(np.pi / 4)

def test_phased_fsim_angles_fsim_gate_s0_10():
    gate = cirq.FSimGate(theta=0.31, phi=0.22)
    angles = phased_fsim_angles_from_gate(gate)
    assert angles['theta_default'] == pytest.approx(0.31)
    assert angles['phi_default'] == pytest.approx(0.22)
    assert angles['zeta_default'] == pytest.approx(0.0)

def test_phased_fsim_angles_phased_fsim_gate_s0_11():
    gate = cirq.PhasedFSimGate(theta=0.1, zeta=0.2, chi=0.3, gamma=0.4, phi=0.5)
    angles = phased_fsim_angles_from_gate(gate)
    assert angles == {'theta_default': pytest.approx(0.1), 'zeta_default': pytest.approx(0.2), 'chi_default': pytest.approx(0.3), 'gamma_default': pytest.approx(0.4), 'phi_default': pytest.approx(0.5)}

def test_phased_fsim_angles_inferred_from_unitary_s0_12():
    angles = phased_fsim_angles_from_gate(cirq.ISWAP)
    assert angles['theta_default'] == pytest.approx(-np.pi / 2, abs=1e-06)

def test_phased_fsim_angles_unknown_gate_raises_s0_13():
    with pytest.raises(ValueError, match='Unknown default angles'):
        phased_fsim_angles_from_gate(cirq.CNOT)

def test_try_defaults_from_unitary_roundtrip_s0_14():
    gate = cirq.PhasedFSimGate(theta=0.2, zeta=0.1, chi=0.05, gamma=0.03, phi=0.15)
    defaults = _try_defaults_from_unitary(gate)
    assert defaults is not None
    for key, val in {'theta_default': 0.2, 'zeta_default': 0.1, 'chi_default': 0.05, 'gamma_default': 0.03, 'phi_default': 0.15}.items():
        assert defaults[key] == pytest.approx(val, abs=1e-06)

def test_try_defaults_from_unitary_none_when_not_phased_fsim_s0_15():
    assert _try_defaults_from_unitary(cirq.CNOT) is None

def test_try_defaults_from_unitary_none_when_no_unitary_s0_16():
    assert _try_defaults_from_unitary(cirq.MeasurementGate(1, 'm')) is None

def test_options_defaults_set_false_when_none_set_s0_17():
    assert XEBPhasedFSimCharacterizationOptions().defaults_set() is False

def test_options_defaults_set_true_when_all_set_s0_18():
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    assert opts.defaults_set() is True

def test_options_defaults_set_partial_raises_s0_19():
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1)
    with pytest.raises(ValueError, match='Some angles are set'):
        opts.defaults_set()

def test_options_get_initial_simplex_and_names_full_s0_20():
    opts = SqrtISwapXEBOptions()
    simplex, names = opts.get_initial_simplex_and_names(initial_simplex_step_size=0.1)
    assert names == ['theta', 'zeta', 'chi', 'gamma', 'phi']
    assert simplex.shape == (6, 5)
    np.testing.assert_allclose(simplex[0], [-np.pi / 4, 0.0, 0.0, 0.0, 0.0])
    for i in range(5):
        delta = simplex[i + 1] - simplex[0]
        expected = np.zeros(5)
        expected[i] = 0.1
        np.testing.assert_allclose(delta, expected)

def test_options_get_initial_simplex_subset_of_angles_s0_21():
    opts = XEBPhasedFSimCharacterizationOptions(characterize_zeta=False, characterize_chi=False, characterize_gamma=False, characterize_phi=False, theta_default=0.2)
    simplex, names = opts.get_initial_simplex_and_names()
    assert names == ['theta']
    assert simplex.shape == (2, 1)
    np.testing.assert_allclose(simplex[:, 0], [0.2, 0.3])

def test_options_get_initial_simplex_missing_default_raises_s0_22():
    opts = XEBPhasedFSimCharacterizationOptions()
    with pytest.raises(ValueError, match='theta_default was not set'):
        opts.get_initial_simplex_and_names()

def test_options_get_parameterized_gate_symbols_s0_23():
    opts = XEBPhasedFSimCharacterizationOptions()
    gate = opts.get_parameterized_gate()
    assert isinstance(gate, cirq.PhasedFSimGate)
    assert gate.theta == THETA_SYMBOL
    assert gate.zeta == ZETA_SYMBOL
    assert gate.chi == CHI_SYMBOL
    assert gate.gamma == GAMMA_SYMBOL
    assert gate.phi == PHI_SYMBOL

def test_options_get_parameterized_gate_frozen_angles_s0_24():
    opts = SqrtISwapXEBOptions(characterize_chi=False, chi_default=0.0)
    gate = opts.get_parameterized_gate()
    assert gate.theta == THETA_SYMBOL
    assert gate.chi == 0.0

def test_options_get_parameterized_gate_missing_frozen_default_raises_s0_25():
    opts = XEBPhasedFSimCharacterizationOptions(characterize_zeta=False)
    with pytest.raises(TypeError):
        opts.get_parameterized_gate()

def test_options_should_parameterize_s0_26():
    opts = SqrtISwapXEBOptions()
    q0, q1 = cirq.LineQubit.range(2)
    assert opts.should_parameterize(cirq.Moment([cirq.SQRT_ISWAP(q0, q1)]).operations[0])
    assert opts.should_parameterize(cirq.Moment([cirq.FSimGate(0.1, 0.2)(q0, q1)]).operations[0])
    assert opts.should_parameterize(cirq.Moment([cirq.PhasedFSimGate(theta=0.1)(q0, q1)]).operations[0])
    assert not opts.should_parameterize(cirq.Moment([cirq.CZ(q0, q1)]).operations[0])

def test_options_with_defaults_from_gate_s0_27():
    opts = XEBPhasedFSimCharacterizationOptions(characterize_chi=False, characterize_zeta=False)
    new_opts = opts.with_defaults_from_gate(cirq.SQRT_ISWAP)
    assert isinstance(new_opts, XEBPhasedFSimCharacterizationOptions)
    assert new_opts.theta_default == pytest.approx(-np.pi / 4)
    assert new_opts.characterize_chi is False
    assert new_opts.characterize_zeta is False

def test_options_is_frozen_dataclass_s0_28():
    opts = SqrtISwapXEBOptions()
    with pytest.raises(dataclasses.FrozenInstanceError):
        opts.theta_default = 0.5

def test_options_json_roundtrip_s0_29():
    opts = SqrtISwapXEBOptions()
    json_text = cirq.to_json(opts)
    restored = cirq.read_json(json_text=json_text)
    assert restored == opts
    assert isinstance(restored, XEBPhasedFSimCharacterizationOptions)

def test_options_json_dict_uses_dataclass_json_dict_s0_30():
    opts = SqrtISwapXEBOptions()
    d = opts._json_dict_()
    expected_fields = {f.name for f in dataclasses.fields(opts)}
    assert expected_fields <= set(d)
    assert d['theta_default'] == pytest.approx(-np.pi / 4)
    assert d['characterize_theta'] is True

def test_sqrt_iswap_options_defaults_s0_31():
    opts = SqrtISwapXEBOptions()
    assert opts.theta_default == pytest.approx(-np.pi / 4)
    assert opts.zeta_default == pytest.approx(0.0)
    assert opts.chi_default == pytest.approx(0.0)
    assert opts.gamma_default == pytest.approx(0.0)
    assert opts.phi_default == pytest.approx(0.0)

def test_sqrt_iswap_options_forwards_kwargs_s0_32():
    opts = SqrtISwapXEBOptions(characterize_phi=False)
    assert opts.characterize_phi is False
    assert opts.phi_default == pytest.approx(0.0)

def test_characterization_options_is_abstract_s0_33():
    with pytest.raises(TypeError):
        XEBCharacterizationOptions()

def test_characterization_options_subclass_must_implement_all_s0_34():

    class Incomplete(XEBCharacterizationOptions):

        @staticmethod
        def should_parameterize(op):
            return False
    with pytest.raises(TypeError):
        Incomplete()

def test_parameterize_circuit_replaces_target_gates_s0_35():
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit([cirq.Moment([cirq.SQRT_ISWAP(q0, q1)]), cirq.Moment([cirq.X(q0)]), cirq.Moment([cirq.SQRT_ISWAP(q0, q1)])])
    opts = SqrtISwapXEBOptions()
    out = parameterize_circuit(circuit, opts)
    assert out.all_qubits() == circuit.all_qubits()
    assert len(out.moments) == len(circuit.moments)
    two_qubit_gates = [op.gate for op in out.all_operations() if len(op.qubits) == 2]
    assert all((isinstance(g, cirq.PhasedFSimGate) for g in two_qubit_gates))
    assert len(two_qubit_gates) == 2

def test_parameterize_circuit_respects_target_gatefamily_s0_36():
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit([cirq.Moment([cirq.CZ(q0, q1)])])
    target = cirq.GateFamily(cirq.CZ)
    out = parameterize_circuit(circuit, XEBPhasedFSimCharacterizationOptions(), target_gatefamily=target)
    op, = list(out.all_operations())
    assert isinstance(op.gate, cirq.PhasedFSimGate)

def test_parameterize_circuit_leaves_non_target_gates_s0_37():
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit([cirq.Moment([cirq.CZ(q0, q1)])])
    out = parameterize_circuit(circuit, XEBPhasedFSimCharacterizationOptions())
    assert out == circuit

def test_benchmark_returns_expected_columns_s0_38(benchmarked):
    for col in ('cycle_depth', 'fidelity', 'fidelity_variance', 'pair'):
        assert col in benchmarked.columns
    assert set(benchmarked['cycle_depth']) == set(DEPTHS)

def test_benchmark_noiseless_fidelity_is_near_one_s0_39(benchmarked):
    assert benchmarked['fidelity'].mean() > 0.9
    assert (benchmarked['fidelity_variance'] >= 0).all()

def test_benchmark_subset_of_cycle_depths_s0_40(single_pair):
    _, circuits, sampled_df = single_pair
    subset = [1, 2]
    out = benchmark_2q_xeb_fidelities(sampled_df, circuits, cycle_depths=subset)
    assert set(out['cycle_depth']) == {1, 2}

def test_benchmark_empty_cycle_depths_raises_s0_41(single_pair):
    _, circuits, sampled_df = single_pair
    with pytest.raises(ValueError, match='non-empty'):
        benchmark_2q_xeb_fidelities(sampled_df, circuits, cycle_depths=[])

def test_benchmark_cycle_depths_not_in_sampled_raises_s0_42(single_pair):
    _, circuits, sampled_df = single_pair
    with pytest.raises(ValueError, match='not .*available in `sampled_df`'):
        benchmark_2q_xeb_fidelities(sampled_df, circuits, cycle_depths=[1, 999])

def test_benchmark_defaults_to_sampled_cycle_depths_s0_43(single_pair):
    _, circuits, sampled_df = single_pair
    out = benchmark_2q_xeb_fidelities(sampled_df, circuits)
    assert set(out['cycle_depth']) == set(DEPTHS)

def test_benchmark_multi_pair_uses_layer_and_pair_index_s0_44(two_pair_benchmarked):
    _, _, result = two_pair_benchmarked
    for col in ('layer_i', 'pair_i', 'cycle_depth', 'fidelity', 'pair'):
        assert col in result.columns
    assert result['pair'].nunique() == 2
    assert result['pair_i'].nunique() == 2

def test_benchmark_with_param_resolver_s0_45(single_pair, parameterized):
    _, _, sampled_df = single_pair
    resolver = cirq.ParamResolver({'theta': -np.pi / 4, 'zeta': 0.0, 'chi': 0.0, 'gamma': 0.0, 'phi': 0.0})
    out = benchmark_2q_xeb_fidelities(sampled_df, parameterized, cycle_depths=list(DEPTHS), param_resolver=resolver)
    assert set(out['cycle_depth']) == set(DEPTHS)
    assert out['fidelity'].mean() > 0.8

def test_fit_exponential_decays_single_pair_s0_46(benchmarked):
    fit = fit_exponential_decays(benchmarked)
    assert fit.index.names == ['pair']
    for col in ('a', 'layer_fid', 'cycle_depths', 'fidelities', 'a_std', 'layer_fid_std'):
        assert col in fit.columns
    assert fit['layer_fid'].iloc[0] > 0.9
    assert len(fit['cycle_depths'].iloc[0]) == len(DEPTHS)

def test_fit_exponential_decays_grouped_index_s0_47(two_pair_benchmarked):
    _, _, result = two_pair_benchmarked
    fit = fit_exponential_decays(result)
    assert fit.index.names == ['layer_i', 'pair_i', 'pair']
    assert len(fit) == 2

def test_fit_exponential_decays_in_corporates_variance_s0_48():
    df = pd.DataFrame({'cycle_depth': [1, 2, 3, 4], 'fidelity': [0.9, 0.81, 0.729, 0.6561], 'pair': [(cirq.LineQubit(0), cirq.LineQubit(1))] * 4, 'fidelity_variance': [0.01, 0.01, 0.01, 0.01]})
    fit = fit_exponential_decays(df)
    stds = np.asarray(fit['layer_fid_std'].iloc[0], dtype=float)
    assert np.all(stds >= np.sqrt(0.01) - 1e-09)

def test_before_and_after_characterization_s0_49(benchmarked, characterization):
    joined = xf.before_and_after_characterization(benchmarked, characterization)
    assert joined.index.name == 'pair'
    for suffix in ('_0', '_c'):
        assert f'a{suffix}' in joined.columns
        assert f'layer_fid{suffix}' in joined.columns
    assert 'characterized_angles' in joined.columns
    for angle_name in ('theta', 'zeta', 'chi', 'gamma', 'phi'):
        assert angle_name in joined.columns
    pair = joined.index[0]
    assert joined['theta'].iloc[0] == pytest.approx(characterization.final_params[pair]['theta'])
    assert joined['characterized_angles'].iloc[0] == characterization.final_params[pair]

def test_characterize_returns_result_s0_50(characterization):
    assert isinstance(characterization, XEBCharacterizationResult)
    assert len(characterization.final_params) == 1
    (pair, params), = characterization.final_params.items()
    assert set(params.keys()) == {'theta', 'zeta', 'chi', 'gamma', 'phi'}
    assert pair in characterization.optimization_results
    optimize_result = characterization.optimization_results[pair]
    assert len(optimize_result.x) == 5

def test_characterize_fidelities_df_columns_s0_51(characterization):
    for col in ('cycle_depth', 'fidelity', 'fidelity_variance', 'pair'):
        assert col in characterization.fidelities_df.columns

def test_characterize_verbose_prints_s0_52(single_pair, parameterized, capsys):
    _, _, sampled_df = single_pair
    opts = SqrtISwapXEBOptions()
    characterize_phased_fsim_parameters_with_xeb(sampled_df, parameterized, [1, 2], opts, verbose=True, xatol=0.2, fatol=0.2)
    captured = capsys.readouterr()
    assert 'Loss:' in captured.out

def test_characterize_multiple_pairs_raises_s0_53(single_pair, parameterized):
    _, _, sampled_df = single_pair
    other = sampled_df.copy()
    other['pair'] = [(cirq.LineQubit(5), cirq.LineQubit(6))] * len(other)
    multi = pd.concat([sampled_df, other])
    with pytest.raises(ValueError):
        characterize_phased_fsim_parameters_with_xeb(multi, parameterized, [1, 2, 3], SqrtISwapXEBOptions(), verbose=False)

def test_characterize_by_pair_s0_54(single_pair, parameterized):
    _, _, sampled_df = single_pair
    other = sampled_df.copy()
    other['pair'] = [(cirq.LineQubit(5), cirq.LineQubit(6))] * len(other)
    multi = pd.concat([sampled_df, other])
    result = characterize_phased_fsim_parameters_with_xeb_by_pair(multi, parameterized, [1, 2, 3], SqrtISwapXEBOptions(), xatol=0.05, fatol=0.05)
    assert len(result.final_params) == 2
    assert set(result.optimization_results.keys()) == set(result.final_params.keys())
    assert result.fidelities_df['pair'].nunique() == 2

def test_characterize_by_pair_with_pool_s0_55(single_pair, parameterized):
    from concurrent import futures
    _, _, sampled_df = single_pair
    other = sampled_df.copy()
    other['pair'] = [(cirq.LineQubit(5), cirq.LineQubit(6))] * len(other)
    multi = pd.concat([sampled_df, other])
    with futures.ThreadPoolExecutor(max_workers=2) as pool:
        result = characterize_phased_fsim_parameters_with_xeb_by_pair(multi, parameterized, [1, 2, 3], SqrtISwapXEBOptions(), xatol=0.05, fatol=0.05, pool=pool)
    assert len(result.final_params) == 2

def test_closure_call_returns_result_s0_56(single_pair, parameterized):
    _, _, sampled_df = single_pair
    closure = _CharacterizePhasedFsimParametersWithXebClosure(parameterized_circuits=parameterized, cycle_depths=[1, 2, 3], options=SqrtISwapXEBOptions(), xatol=0.05, fatol=0.05)
    result = closure(sampled_df)
    assert isinstance(result, XEBCharacterizationResult)
    assert len(result.final_params) == 1

def test_closure_is_frozen_dataclass_s0_57():
    closure = _CharacterizePhasedFsimParametersWithXebClosure(parameterized_circuits=[], cycle_depths=[1], options=SqrtISwapXEBOptions())
    with pytest.raises(dataclasses.FrozenInstanceError):
        closure.xatol = 1.0
    assert closure.xatol == 0.001

def test_result_dataclass_fields_s0_58():
    result = XEBCharacterizationResult(optimization_results={}, final_params={}, fidelities_df=pd.DataFrame())
    assert result.optimization_results == {}
    assert result.final_params == {}
    assert result.fidelities_df.empty

def test_defaults_set_raises_for_unset_noncharacterized_angle_s0_59():
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=False, characterize_gamma=False, characterize_phi=False, theta_default=0.2, zeta_default=None, chi_default=None, gamma_default=None, phi_default=None)
    with pytest.raises(ValueError, match='Some angles are set'):
        opts.defaults_set()

def test_get_initial_simplex_ignores_noncharacterized_none_default_s0_60():
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=False, characterize_gamma=False, characterize_phi=False, theta_default=0.2)
    simplex, names = opts.get_initial_simplex_and_names(initial_simplex_step_size=0.25)
    assert names == ['theta']
    assert simplex.shape == (2, 1)
    np.testing.assert_allclose(simplex[:, 0], [0.2, 0.45])

def test_exponential_decay_requires_ndarray_depths_s0_61():
    with pytest.raises(TypeError):
        exponential_decay([0, 1, 2], 2.0, 0.5)
    out = exponential_decay(np.array([0, 1, 2]), 2.0, 0.5)
    np.testing.assert_allclose(out, [2.0, 1.0, 0.5])

def test_fit_exponential_decays_without_variance_column_sets_finite_std_s0_62():
    df = pd.DataFrame({'cycle_depth': [1, 2, 3, 4, 5], 'fidelity': [0.95, 0.9025, 0.857375, 0.81450625, 0.7737809375], 'pair': [(cirq.LineQubit(0), cirq.LineQubit(1))] * 5})
    fit = fit_exponential_decays(df)
    assert fit.index.names == ['pair']
    assert np.isfinite(fit['a_std'].iloc[0])
    assert np.isfinite(fit['layer_fid_std'].iloc[0])
    assert fit['layer_fid'].iloc[0] == pytest.approx(0.95, abs=0.0001)

def test_benchmark_with_pool_matches_serial_s0_63(single_pair):
    from concurrent import futures
    _, circuits, sampled_df = single_pair
    serial = benchmark_2q_xeb_fidelities(sampled_df, circuits, cycle_depths=[1, 2, 3])
    with futures.ThreadPoolExecutor(max_workers=2) as pool:
        pooled = benchmark_2q_xeb_fidelities(sampled_df, circuits, cycle_depths=[1, 2, 3], pool=pool)
    pd.testing.assert_frame_equal(serial.sort_values('cycle_depth').reset_index(drop=True), pooled.sort_values('cycle_depth').reset_index(drop=True))

def test_phased_fsim_angles_from_iswap_pow_gate_s0_64():
    angles = phased_fsim_angles_from_gate(cirq.ISWAP)
    assert angles['theta_default'] == pytest.approx(-np.pi / 2, abs=1e-06)
    assert angles['zeta_default'] == pytest.approx(0.0, abs=1e-06)

# === Segment 1 ===
import cirq
import numpy as np
import pandas as pd
import pytest
import sympy
from cirq.experiments import xeb_fitting as xf
from cirq.experiments.xeb_fitting import CHI_SYMBOL, GAMMA_SYMBOL, PHI_SYMBOL, THETA_SYMBOL, ZETA_SYMBOL, SqrtISwapXEBOptions, XEBCharacterizationOptions, XEBCharacterizationResult, XEBPhasedFSimCharacterizationOptions, benchmark_2q_xeb_fidelities, characterize_phased_fsim_parameters_with_xeb, characterize_phased_fsim_parameters_with_xeb_by_pair, exponential_decay, fit_exponential_decays, parameterize_circuit, phased_fsim_angles_from_gate
from cirq.experiments.xeb_fitting import _CharacterizePhasedFsimParametersWithXebClosure, _fit_exponential_decay

def _random_unitary(d: int, seed: int=42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _random_density(d: int, seed: int=42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    return rho / np.trace(rho)

def _make_sampled_df(circuits, cycle_depths, seed=42):
    """Build a sampled_df matching the schema expected by benchmark_2q_xeb_fidelities."""
    rng = np.random.default_rng(seed)
    rows = []
    for i, c in enumerate(circuits):
        for cd in cycle_depths:
            p = rng.random(4)
            p = p / p.sum()
            rows.append({'layer_i': 0, 'pair_i': 0, 'pair': (cirq.GridQubit(0, 0), cirq.GridQubit(0, 1)), 'cycle_depth': cd, 'sampled_probs': p})
    df = pd.DataFrame(rows)
    df = df.set_index(['layer_i', 'pair_i', 'pair', 'cycle_depth'])
    return df

def test_qsc_noobs_r1_phased_fsim_angles_from_gate_all_keys_s1_1():
    d = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP)
    assert d['theta_default'] == pytest.approx(-np.pi / 4)
    assert d['zeta_default'] == 0.0
    assert d['chi_default'] == 0.0
    assert d['gamma_default'] == 0.0
    assert d['phi_default'] == 0.0
    d = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP_INV)
    assert d['theta_default'] == pytest.approx(np.pi / 4)
    assert d['zeta_default'] == 0.0
    fsim = cirq.FSimGate(theta=0.37, phi=0.73)
    d = phased_fsim_angles_from_gate(fsim)
    assert d['theta_default'] == pytest.approx(0.37)
    assert d['phi_default'] == pytest.approx(0.73)
    assert d['zeta_default'] == 0.0
    assert d['chi_default'] == 0.0
    assert d['gamma_default'] == 0.0
    pfsim = cirq.PhasedFSimGate(theta=0.11, zeta=0.22, chi=0.33, gamma=0.44, phi=0.55)
    d = phased_fsim_angles_from_gate(pfsim)
    assert d['theta_default'] == pytest.approx(0.11)
    assert d['zeta_default'] == pytest.approx(0.22)
    assert d['chi_default'] == pytest.approx(0.33)
    assert d['gamma_default'] == pytest.approx(0.44)
    assert d['phi_default'] == pytest.approx(0.55)

def test_qsc_noobs_r1_phased_fsim_angles_from_gate_unitary_inference_s1_2():
    gate = cirq.PhasedFSimGate(theta=0.37, zeta=0.21, chi=-0.13, gamma=0.29, phi=0.41)
    u = cirq.unitary(gate)

    class _Wrapped(cirq.Gate):

        def _num_qubits_(self):
            return 2

        def _unitary_(self):
            return u
    d = phased_fsim_angles_from_gate(_Wrapped())
    reconstructed = cirq.PhasedFSimGate(theta=d['theta_default'], zeta=d['zeta_default'], chi=d['chi_default'], gamma=d['gamma_default'], phi=d['phi_default'])
    np.testing.assert_allclose(cirq.unitary(reconstructed), u, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_options_simplex_and_names_s1_3():
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    simplex, names = opts.get_initial_simplex_and_names(initial_simplex_step_size=0.25)
    assert names == ['theta', 'zeta', 'chi', 'gamma', 'phi']
    assert simplex.shape == (6, 5)
    np.testing.assert_allclose(simplex[0], [0.1, 0.2, 0.3, 0.4, 0.5])
    for i in range(5):
        expected = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
        expected[i] += 0.25
        np.testing.assert_allclose(simplex[i + 1], expected)

def test_qsc_noobs_r1_options_simplex_missing_default_raises_s1_4():
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1)
    with pytest.raises(ValueError, match='zeta_default was not set'):
        opts.get_initial_simplex_and_names()

def test_qsc_noobs_r1_options_parameterized_gate_symbols_s1_5():
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=True, characterize_gamma=False, characterize_phi=True, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    gate = opts.get_parameterized_gate()
    assert isinstance(gate, cirq.PhasedFSimGate)
    assert gate.theta == THETA_SYMBOL
    assert gate.zeta == 0.2
    assert gate.chi == CHI_SYMBOL
    assert gate.gamma == 0.4
    assert gate.phi == PHI_SYMBOL

def test_qsc_noobs_r1_options_defaults_set_partial_raises_s1_6():
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2)
    with pytest.raises(ValueError, match='Some angles are set'):
        opts.defaults_set()

def test_qsc_noobs_r1_options_defaults_set_all_or_none_s1_7():
    none_opts = XEBPhasedFSimCharacterizationOptions()
    assert none_opts.defaults_set() is False
    all_opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    assert all_opts.defaults_set() is True

def test_qsc_noobs_r1_options_with_defaults_from_gate_s1_8():
    opts = XEBPhasedFSimCharacterizationOptions()
    new_opts = opts.with_defaults_from_gate(cirq.SQRT_ISWAP)
    assert new_opts.theta_default == pytest.approx(-np.pi / 4)
    assert new_opts.zeta_default == 0.0
    assert new_opts.chi_default == 0.0
    assert new_opts.gamma_default == 0.0
    assert new_opts.phi_default == 0.0
    assert opts.theta_default is None

def test_qsc_noobs_r1_sqrt_iswap_options_factory_s1_9():
    opts = SqrtISwapXEBOptions()
    assert isinstance(opts, XEBPhasedFSimCharacterizationOptions)
    assert opts.theta_default == pytest.approx(-np.pi / 4)
    assert opts.defaults_set() is True

def test_qsc_noobs_r1_exponential_decay_exact_values_s1_10():
    depths = np.array([0, 1, 2, 3, 4])
    a = 0.9
    layer_fid = 0.85
    out = exponential_decay(depths, a, layer_fid)
    expected = a * layer_fid ** depths
    np.testing.assert_allclose(out, expected, rtol=1e-12, atol=1e-12)
    assert out[0] == pytest.approx(0.9)
    assert out[1] == pytest.approx(0.9 * 0.85)
    assert out[4] == pytest.approx(0.9 * 0.85 ** 4)

def test_qsc_noobs_r1_fit_exponential_decay_recovers_parameters_s1_11():
    depths = np.array([0, 1, 2, 3, 4, 5], dtype=float)
    a_true = 0.95
    lf_true = 0.88
    fids = exponential_decay(depths, a_true, lf_true)
    a, lf, a_std, lf_std = _fit_exponential_decay(depths, fids)
    assert a == pytest.approx(a_true, rel=0.0001)
    assert lf == pytest.approx(lf_true, rel=0.0001)
    assert a_std >= 0
    assert lf_std >= 0

def test_qsc_noobs_r1_fit_exponential_decay_insufficient_positives_s1_12():
    depths = np.array([0, 1, 2, 3], dtype=float)
    fids = np.array([0.0, 0.0, 0.0, 0.5])
    a, lf, a_std, lf_std = _fit_exponential_decay(depths, fids)
    assert a == 0
    assert lf == 0
    assert np.isinf(a_std)
    assert np.isinf(lf_std)

def test_qsc_noobs_r1_benchmark_2q_xeb_fidelities_empty_cycle_depths_raises_s1_13():
    q0, q1 = (cirq.GridQubit(0, 0), cirq.GridQubit(0, 1))
    circuit = cirq.Circuit(cirq.PhasedFSimGate(theta=0.37).on(q0, q1))
    sampled_df = _make_sampled_df([circuit], [1], seed=42)
    with pytest.raises(ValueError, match='non-empty'):
        benchmark_2q_xeb_fidelities(sampled_df, [circuit], cycle_depths=[])

def test_qsc_noobs_r1_benchmark_2q_xeb_fidelities_missing_cycle_depth_raises_s1_14():
    q0, q1 = (cirq.GridQubit(0, 0), cirq.GridQubit(0, 1))
    circuit = cirq.Circuit(cirq.PhasedFSimGate(theta=0.37).on(q0, q1))
    sampled_df = _make_sampled_df([circuit], [1], seed=42)
    with pytest.raises(ValueError, match='not available in `sampled_df`'):
        benchmark_2q_xeb_fidelities(sampled_df, [circuit], cycle_depths=[1, 2])

def test_qsc_noobs_r1_xeb_characterization_options_is_abstract_s1_15():
    with pytest.raises(TypeError):
        XEBCharacterizationOptions()

def test_qsc_noobs_r1_try_defaults_from_unitary_non_unitary_returns_none_s1_16():

    class _NonUnitary(cirq.Gate):

        def _num_qubits_(self):
            return 2

        def _unitary_(self):
            return None
    assert xf._try_defaults_from_unitary(_NonUnitary()) is None

def test_qsc_noobs_r1_try_defaults_from_unitary_zero_offdiag_branches_s1_17():
    gate = cirq.PhasedFSimGate(theta=0.0, zeta=0.3, chi=0.0, gamma=0.2, phi=0.1)
    u = cirq.unitary(gate)

    class _Wrapped(cirq.Gate):

        def _num_qubits_(self):
            return 2

        def _unitary_(self):
            return u
    d = xf._try_defaults_from_unitary(_Wrapped())
    assert d is not None
    reconstructed = cirq.PhasedFSimGate(theta=d['theta_default'], zeta=d['zeta_default'], chi=d['chi_default'], gamma=d['gamma_default'], phi=d['phi_default'])
    np.testing.assert_allclose(cirq.unitary(reconstructed), u, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_phased_fsim_angles_from_gate_complex_phase_roundtrip_s1_18():
    gate = cirq.PhasedFSimGate(theta=0.37, zeta=0.73, chi=-0.19, gamma=0.53, phi=0.11)
    u = cirq.unitary(gate)
    assert np.max(np.abs(u.imag)) > 0.001

    class _Wrapped(cirq.Gate):

        def _num_qubits_(self):
            return 2

        def _unitary_(self):
            return u
    d = phased_fsim_angles_from_gate(_Wrapped())
    reconstructed = cirq.PhasedFSimGate(theta=d['theta_default'], zeta=d['zeta_default'], chi=d['chi_default'], gamma=d['gamma_default'], phi=d['phi_default'])
    np.testing.assert_allclose(cirq.unitary(reconstructed), u, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_fit_exponential_decays_with_layer_and_pair_i_s1_19():
    depths = np.array([0, 1, 2, 3, 4], dtype=float)
    fids = exponential_decay(depths, 0.9, 0.85)
    df = pd.DataFrame({'layer_i': [0] * len(depths), 'pair_i': [0] * len(depths), 'pair': ['p0'] * len(depths), 'cycle_depth': depths, 'fidelity': fids})
    out = fit_exponential_decays(df)
    assert 'a' in out.columns
    assert 'layer_fid' in out.columns
    assert out.index.names == ['layer_i', 'pair_i', 'pair']
    row = out.iloc[0]
    assert row['a'] == pytest.approx(0.9, rel=0.001)
    assert row['layer_fid'] == pytest.approx(0.85, rel=0.001)

# === Segment 2 ===
import cirq
import numpy as np
import pandas as pd
import pytest
import sympy
from cirq.experiments import xeb_fitting as xf
from cirq.experiments.xeb_fitting import CHI_SYMBOL, GAMMA_SYMBOL, PHI_SYMBOL, THETA_SYMBOL, ZETA_SYMBOL, SqrtISwapXEBOptions, XEBCharacterizationOptions, XEBCharacterizationResult, XEBPhasedFSimCharacterizationOptions, benchmark_2q_xeb_fidelities, characterize_phased_fsim_parameters_with_xeb, characterize_phased_fsim_parameters_with_xeb_by_pair, exponential_decay, fit_exponential_decays, parameterize_circuit, phased_fsim_angles_from_gate
from cirq.experiments.xeb_fitting import _CharacterizePhasedFsimParametersWithXebClosure, _fit_exponential_decay

def _make_sampled_df_s2(circuits, cycle_depths, seed=42):
    """Build a sampled_df matching the schema expected by benchmark_2q_xeb_fidelities."""
    rng = np.random.default_rng(seed)
    rows = []
    for i, c in enumerate(circuits):
        for cd in cycle_depths:
            p = rng.random(4)
            p = p / p.sum()
            rows.append({'layer_i': 0, 'pair_i': 0, 'pair': (cirq.GridQubit(0, 0), cirq.GridQubit(0, 1)), 'cycle_depth': cd, 'sampled_probs': p})
    df = pd.DataFrame(rows)
    df = df.set_index(['layer_i', 'pair_i', 'pair', 'cycle_depth'])
    return df

def test_qsc_noobs_r1_fit_exponential_decays_dataframe_s2_1():
    depths = np.array([0, 1, 2, 3, 4], dtype=float)
    a_true = 0.9
    lf_true = 0.85
    fids = exponential_decay(depths, a_true, lf_true)
    df = pd.DataFrame({'pair': ['p0'] * len(depths), 'cycle_depth': depths, 'fidelity': fids, 'fidelity_variance': np.full(len(depths), 1e-06)})
    out = fit_exponential_decays(df)
    assert 'a' in out.columns
    assert 'layer_fid' in out.columns
    assert 'layer_fid_std' in out.columns
    row = out.loc['p0']
    assert row['a'] == pytest.approx(a_true, rel=0.0001)
    assert row['layer_fid'] == pytest.approx(lf_true, rel=0.0001)
    std_val = np.asarray(row['layer_fid_std'], dtype=float)
    assert np.all(std_val >= 0)

# === Segment 3 ===
import cirq
import numpy as np
import pandas as pd
import pytest
from cirq.experiments import xeb_fitting as xf
from cirq.experiments.xeb_fitting import benchmark_2q_xeb_fidelities, _fit_exponential_decay, exponential_decay, fit_exponential_decays

def _make_sampled_df_s3(circuits, cycle_depths, seed=42):
    """Build a deterministic sampled_df matching the schema expected by benchmark_2q_xeb_fidelities."""
    rng = np.random.default_rng(seed)
    rows = []
    for depth in cycle_depths:
        for i, _ in enumerate(circuits):
            probs = rng.random(4)
            probs = probs / probs.sum()
            rows.append({'cycle_depth': depth, 'circuit_i': i, 'sampled_probs': probs})
    df = pd.DataFrame(rows)
    df = df.set_index(['cycle_depth', 'circuit_i'])
    return df

def _make_circuits_s3(n=3, depth=2):
    qubits = cirq.LineQubit.range(2)
    circuits = []
    for i in range(n):
        c = cirq.Circuit()
        for d in range(depth):
            c.append(cirq.Moment([cirq.X(qubits[0]) ** (0.1 * (i + 1) + 0.2 * d)]))
            c.append(cirq.Moment([cirq.CZ(*qubits)]))
        circuits.append(c)
    return circuits

def test_qsc_noobs_r2_benchmark_2q_xeb_fidelities_cycle_depths_validation_s3_1():
    """Verify documented exception contracts for invalid cycle_depths."""
    circuits = _make_circuits_s3(n=2, depth=2)
    cycle_depths = [1, 2]
    sampled_df = _make_sampled_df_s3(circuits, cycle_depths, seed=17)
    with pytest.raises(ValueError, match='non-empty'):
        benchmark_2q_xeb_fidelities(sampled_df, circuits, cycle_depths=[])
    with pytest.raises(ValueError, match='not available'):
        benchmark_2q_xeb_fidelities(sampled_df, circuits, cycle_depths=[1, 2, 99])

def test_qsc_noobs_r2_fit_exponential_decay_exact_recovery_s3_2():
    """Verify _fit_exponential_decay recovers exact parameters from noiseless data."""
    cycle_depths = np.arange(1, 8, dtype=float)
    a_true = 0.9
    layer_fid_true = 0.95
    fidelities = exponential_decay(cycle_depths, a_true, layer_fid_true)
    a, layer_fid, a_std, layer_fid_std = _fit_exponential_decay(cycle_depths, fidelities)
    np.testing.assert_allclose(a, a_true, rtol=0.0001, atol=1e-05)
    np.testing.assert_allclose(layer_fid, layer_fid_true, rtol=0.0001, atol=1e-05)
    assert np.isfinite(a_std)
    assert np.isfinite(layer_fid_std)
    assert a_std >= 0
    assert layer_fid_std >= 0

def test_qsc_noobs_r2_fit_exponential_decay_insufficient_positives_s3_3():
    """Verify the early-return branch when <= 1 fidelity is positive."""
    cycle_depths = np.array([1.0, 2.0, 3.0])
    fidelities = np.array([0.0, 0.0, 0.5])
    a, layer_fid, a_std, layer_fid_std = _fit_exponential_decay(cycle_depths, fidelities)
    assert a == 0
    assert layer_fid == 0
    assert np.isinf(a_std)
    assert np.isinf(layer_fid_std)

def test_qsc_noobs_r2_fit_exponential_decay_curve_fit_value_error_branch_s3_4(monkeypatch):
    """Exercise the ValueError branch of curve_fit (line 669) via monkeypatching.

    The branch returns the sentinel (0, 0, inf, inf) when scipy.optimize.curve_fit
    raises ValueError.
    """
    cycle_depths = np.array([1.0, 2.0, 3.0, 4.0])
    fidelities = np.array([0.8, 0.6, 0.45, 0.3])

    def _raise_value_error(*args, **kwargs):
        raise ValueError('simulated curve_fit failure')
    monkeypatch.setattr(xf.optimize, 'curve_fit', _raise_value_error)
    a, layer_fid, a_std, layer_fid_std = _fit_exponential_decay(cycle_depths, fidelities)
    assert a == 0
    assert layer_fid == 0
    assert np.isinf(a_std)
    assert np.isinf(layer_fid_std)

# === Segment 4 ===
import cirq
import numpy as np
import pandas as pd
import pytest
from cirq.experiments.xeb_fitting import benchmark_2q_xeb_fidelities, exponential_decay, fit_exponential_decays

def _make_sampled_df_s4(circuits, cycle_depths, seed=42):
    """Build a deterministic sampled_df matching the schema expected by benchmark_2q_xeb_fidelities."""
    rng = np.random.default_rng(seed)
    rows = []
    for depth in cycle_depths:
        for i, _ in enumerate(circuits):
            probs = rng.random(4)
            probs = probs / probs.sum()
            rows.append({'cycle_depth': depth, 'circuit_i': i, 'sampled_probs': probs})
    df = pd.DataFrame(rows)
    df = df.set_index(['cycle_depth', 'circuit_i'])
    return df

def _make_circuits_s4(n=3, depth=2):
    """Build circuits long enough to support all requested cycle_depths.

    Each cycle depth corresponds to a number of two-qubit layers, so the
    circuit must contain at least ``max(cycle_depths)`` layers.
    """
    qubits = cirq.LineQubit.range(2)
    circuits = []
    for i in range(n):
        c = cirq.Circuit()
        for d in range(depth):
            c.append(cirq.Moment([cirq.X(qubits[0]) ** (0.1 * (i + 1) + 0.2 * d)]))
            c.append(cirq.Moment([cirq.CZ(*qubits)]))
        circuits.append(c)
    return circuits

def test_qsc_noobs_r2_fit_exponential_decays_dataframe_quantitative_s4_1():
    """Verify fit_exponential_decays produces exact fitted parameters per pair."""
    cycle_depths = np.arange(1, 7, dtype=float)
    a_true = 0.85
    layer_fid_true = 0.92
    fidelities = exponential_decay(cycle_depths, a_true, layer_fid_true)
    df = pd.DataFrame({'pair': ['q0_q1'] * len(cycle_depths), 'cycle_depth': cycle_depths, 'fidelity': fidelities, 'fidelity_variance': np.full(len(cycle_depths), 1e-06)})
    result = fit_exponential_decays(df)
    assert 'a' in result.columns
    assert 'layer_fid' in result.columns
    assert 'a_std' in result.columns
    assert 'layer_fid_std' in result.columns
    row = result.loc['q0_q1']
    np.testing.assert_allclose(row['a'], a_true, rtol=0.0001, atol=1e-05)
    np.testing.assert_allclose(row['layer_fid'], layer_fid_true, rtol=0.0001, atol=1e-05)
    layer_fid_std = np.asarray(row['layer_fid_std'], dtype=float).ravel()
    assert layer_fid_std.size >= 1
    assert np.all(layer_fid_std >= np.sqrt(1e-06) - 1e-09)
