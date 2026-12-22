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
import dataclasses
import cirq
import numpy as np
import pandas as pd
import pytest
from cirq.experiments import xeb_fitting as xf
from cirq.experiments.random_quantum_circuit_generation import random_rotations_between_two_qubit_circuit
from cirq.experiments.xeb_fitting import CHI_SYMBOL, GAMMA_SYMBOL, PHI_SYMBOL, THETA_SYMBOL, ZETA_SYMBOL, SqrtISwapXEBOptions, XEBCharacterizationOptions, XEBCharacterizationResult, XEBPhasedFSimCharacterizationOptions, benchmark_2q_xeb_fidelities, characterize_phased_fsim_parameters_with_xeb, characterize_phased_fsim_parameters_with_xeb_by_pair, exponential_decay, fit_exponential_decays, parameterize_circuit, phased_fsim_angles_from_gate
from cirq.experiments.xeb_fitting import _CharacterizePhasedFsimParametersWithXebClosure, _fit_exponential_decay, _try_defaults_from_unitary

def _phased_fsim_unitary(theta, zeta, chi, gamma, phi):
    return cirq.unitary(cirq.PhasedFSimGate(theta=theta, zeta=zeta, chi=chi, gamma=gamma, phi=phi))

def _make_sampled_df(circuits, cycle_depths, param_resolver=None, seed=42):
    """Build a sampled_df compatible with benchmark_2q_xeb_fidelities."""
    rng = np.random.default_rng(seed)
    rows = []
    for i, c in enumerate(circuits):
        for d in cycle_depths:
            sim = cirq.Simulator(seed=seed + i)
            res = sim.simulate(c, param_resolver=param_resolver)
            probs = np.abs(res.final_state_vector) ** 2
            probs = probs / probs.sum()
            samples = rng.choice(4, size=200, p=probs)
            counts = np.bincount(samples, minlength=4)
            sampled_probs = counts / counts.sum()
            rows.append({'cycle_depth': d, 'circuit_i': i, 'sampled_probs': sampled_probs})
    df = pd.DataFrame(rows)
    df = df.set_index(['cycle_depth', 'circuit_i'])
    return df

def test_qsc_r1_try_defaults_from_unitary_all_five_keys_exact_s1_1():
    """Exercise every key returned by _try_defaults_from_unitary and verify exact
    PhasedFSim angle semantics via the reconstructed unitary."""
    theta = 0.37
    zeta = 0.23
    chi = -0.41
    gamma = 0.19
    phi = -0.27
    gate = cirq.PhasedFSimGate(theta=theta, zeta=zeta, chi=chi, gamma=gamma, phi=phi)
    defaults = _try_defaults_from_unitary(gate)
    assert defaults is not None
    for key in ('theta_default', 'phi_default', 'gamma_default', 'zeta_default', 'chi_default'):
        assert key in defaults
        assert isinstance(defaults[key], float)
    reconstructed = cirq.PhasedFSimGate(theta=defaults['theta_default'], zeta=defaults['zeta_default'], chi=defaults['chi_default'], gamma=defaults['gamma_default'], phi=defaults['phi_default'])
    np.testing.assert_allclose(cirq.unitary(reconstructed), cirq.unitary(gate), rtol=1e-06, atol=1e-07)
    u_ref = _phased_fsim_unitary(theta, zeta, chi, gamma, phi)
    u_rec = _phased_fsim_unitary(defaults['theta_default'], defaults['zeta_default'], defaults['chi_default'], defaults['gamma_default'], defaults['phi_default'])
    np.testing.assert_allclose(u_rec, u_ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_try_defaults_from_unitary_returns_none_for_non_phased_fsim_s1_2():
    """A gate whose unitary is not a PhasedFSim must return None."""
    rng = np.random.default_rng(7)
    Z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    gate = cirq.MatrixGate(U)
    assert _try_defaults_from_unitary(gate) is None

def test_qsc_r1_phased_fsim_angles_from_gate_defaults_dict_all_keys_s1_3():
    """Exercise the default dict (L233) and the PhasedFSimGate branch (L251) and
    verify every key's exact value."""
    d = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP)
    assert set(d.keys()) == {'theta_default', 'zeta_default', 'chi_default', 'gamma_default', 'phi_default'}
    assert d['theta_default'] == pytest.approx(-np.pi / 4)
    assert d['zeta_default'] == 0.0
    assert d['chi_default'] == 0.0
    assert d['gamma_default'] == 0.0
    assert d['phi_default'] == 0.0
    d_inv = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP_INV)
    assert d_inv['theta_default'] == pytest.approx(np.pi / 4)
    assert d_inv['zeta_default'] == 0.0
    assert d_inv['chi_default'] == 0.0
    assert d_inv['gamma_default'] == 0.0
    assert d_inv['phi_default'] == 0.0
    fsim = cirq.FSimGate(theta=0.31, phi=-0.17)
    d_fsim = phased_fsim_angles_from_gate(fsim)
    assert d_fsim['theta_default'] == pytest.approx(0.31)
    assert d_fsim['phi_default'] == pytest.approx(-0.17)
    assert d_fsim['zeta_default'] == 0.0
    assert d_fsim['chi_default'] == 0.0
    assert d_fsim['gamma_default'] == 0.0
    theta, zeta, chi, gamma, phi = (0.37, 0.23, -0.41, 0.19, -0.27)
    pfsim = cirq.PhasedFSimGate(theta=theta, zeta=zeta, chi=chi, gamma=gamma, phi=phi)
    d_pf = phased_fsim_angles_from_gate(pfsim)
    assert d_pf['theta_default'] == pytest.approx(theta)
    assert d_pf['zeta_default'] == pytest.approx(zeta)
    assert d_pf['chi_default'] == pytest.approx(chi)
    assert d_pf['gamma_default'] == pytest.approx(gamma)
    assert d_pf['phi_default'] == pytest.approx(phi)
    u_rec = _phased_fsim_unitary(d_pf['theta_default'], d_pf['zeta_default'], d_pf['chi_default'], d_pf['gamma_default'], d_pf['phi_default'])
    np.testing.assert_allclose(u_rec, cirq.unitary(pfsim), rtol=1e-06, atol=1e-07)

def test_qsc_r1_fit_exponential_decays_with_layer_i_groupby_s1_4():
    """Exercise the layer_i/pair_i/pair groupby branch."""
    cycle_depths = np.array([1, 2, 3, 4])
    a_true, layer_fid_true = (0.9, 0.8)
    fids = a_true * layer_fid_true ** cycle_depths
    df = pd.DataFrame({'layer_i': [0] * 4, 'pair_i': [0] * 4, 'pair': ['p0'] * 4, 'cycle_depth': cycle_depths, 'fidelity': fids})
    result = fit_exponential_decays(df)
    assert len(result) == 1
    row = result.iloc[0]
    assert row['a'] == pytest.approx(a_true, rel=0.001)
    assert row['layer_fid'] == pytest.approx(layer_fid_true, rel=0.001)

def test_qsc_r1_exponential_decay_exact_values_s1_5():
    """Verify exponential_decay exact formula."""
    cycle_depths = np.array([0, 1, 2, 3])
    a, layer_fid = (0.9, 0.8)
    out = exponential_decay(cycle_depths, a, layer_fid)
    expected = a * layer_fid ** cycle_depths
    np.testing.assert_allclose(out, expected, rtol=1e-12, atol=1e-12)
    assert out[0] == pytest.approx(a)

def test_qsc_r1_fit_exponential_decay_insufficient_positives_s1_6():
    """_fit_exponential_decay returns sentinel values when <= 1 positive fidelity."""
    cycle_depths = np.array([1, 2, 3])
    fidelities = np.array([0.0, 0.0, 0.5])
    a, layer_fid, a_std, layer_fid_std = _fit_exponential_decay(cycle_depths, fidelities)
    assert a == 0
    assert layer_fid == 0
    assert a_std == np.inf
    assert layer_fid_std == np.inf

def test_qsc_r1_xeb_phased_fsim_options_simplex_and_names_s1_7():
    """Verify get_initial_simplex_and_names exact structure and values."""
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=False, characterize_gamma=False, characterize_phi=True, theta_default=0.1, zeta_default=0.2, chi_default=0.0, gamma_default=0.0, phi_default=0.3)
    simplex, names = options.get_initial_simplex_and_names(initial_simplex_step_size=0.05)
    assert names == ['theta', 'zeta', 'phi']
    assert simplex.shape == (4, 3)
    np.testing.assert_allclose(simplex[0], [0.1, 0.2, 0.3])
    np.testing.assert_allclose(simplex[1], [0.15, 0.2, 0.3])
    np.testing.assert_allclose(simplex[2], [0.1, 0.25, 0.3])
    np.testing.assert_allclose(simplex[3], [0.1, 0.2, 0.35])

def test_qsc_r1_xeb_phased_fsim_options_missing_default_raises_s1_8():
    """get_initial_simplex_and_names raises when a characterized default is None."""
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, theta_default=None)
    with pytest.raises(ValueError, match='theta_default was not set'):
        options.get_initial_simplex_and_names()

def test_qsc_r1_xeb_phased_fsim_options_defaults_set_s1_9():
    """defaults_set returns True when all set, False when none set, raises when partial."""
    all_set = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    assert all_set.defaults_set() is True
    none_set = XEBPhasedFSimCharacterizationOptions()
    assert none_set.defaults_set() is False
    partial = XEBPhasedFSimCharacterizationOptions(theta_default=0.1)
    with pytest.raises(ValueError, match='Some angles are set'):
        partial.defaults_set()

def test_qsc_r1_xeb_phased_fsim_options_get_parameterized_gate_s1_10():
    """Verify get_parameterized_gate substitutes symbols and defaults correctly."""
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=True, characterize_gamma=False, characterize_phi=True, theta_default=0.0, zeta_default=0.23, chi_default=0.0, gamma_default=0.19, phi_default=0.0)
    gate = options.get_parameterized_gate()
    assert isinstance(gate, cirq.PhasedFSimGate)
    assert gate.theta == THETA_SYMBOL
    assert gate.zeta == 0.23
    assert gate.chi == CHI_SYMBOL
    assert gate.gamma == 0.19
    assert gate.phi == PHI_SYMBOL

def test_qsc_r1_sqrt_iswap_xeb_options_s1_11():
    """SqrtISwapXEBOptions sets theta_default to -pi/4 and others to 0."""
    options = SqrtISwapXEBOptions()
    assert options.theta_default == pytest.approx(-np.pi / 4)
    assert options.zeta_default == 0.0
    assert options.chi_default == 0.0
    assert options.gamma_default == 0.0
    assert options.phi_default == 0.0

def test_qsc_r1_parameterize_circuit_replaces_gates_s1_12():
    """parameterize_circuit replaces PhasedFSim-like gates with the parameterized gate."""
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.Moment([cirq.SQRT_ISWAP.on(q0, q1)]), cirq.Moment([cirq.X(q0)]), cirq.Moment([cirq.FSimGate(theta=0.1, phi=0.2).on(q0, q1)]))
    options = SqrtISwapXEBOptions()
    parameterized = parameterize_circuit(circuit, options)
    x_ops = [op for op in parameterized.all_operations() if isinstance(op.gate, cirq.XPowGate)]
    assert len(x_ops) == 1
    pfsim_ops = [op for op in parameterized.all_operations() if isinstance(op.gate, cirq.PhasedFSimGate)]
    assert len(pfsim_ops) == 2
    for op in pfsim_ops:
        assert op.gate.theta == THETA_SYMBOL

def test_qsc_r1_parameterize_circuit_with_target_gatefamily_s1_13():
    """target_gatefamily forces parameterization of matching ops."""
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.Moment([cirq.CZ.on(q0, q1)]), cirq.Moment([cirq.SQRT_ISWAP.on(q0, q1)]))
    options = SqrtISwapXEBOptions()
    gf = cirq.GateFamily(cirq.CZ)
    parameterized = parameterize_circuit(circuit, options, target_gatefamily=gf)
    pfsim_ops = [op for op in parameterized.all_operations() if isinstance(op.gate, cirq.PhasedFSimGate)]
    assert len(pfsim_ops) == 2

def test_qsc_r1_benchmark_2q_xeb_fidelities_empty_cycle_depths_raises_s1_14():
    """Empty cycle_depths raises ValueError."""
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.Moment([cirq.SQRT_ISWAP.on(q0, q1)]))
    sampled_df = _make_sampled_df([circuit], [1], seed=42)
    with pytest.raises(ValueError, match='non-empty'):
        benchmark_2q_xeb_fidelities(sampled_df, [circuit], cycle_depths=[])

def test_qsc_r1_benchmark_2q_xeb_fidelities_missing_cycle_depth_raises_s1_15():
    """cycle_depths not in sampled_df raises ValueError."""
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.Moment([cirq.SQRT_ISWAP.on(q0, q1)]))
    sampled_df = _make_sampled_df([circuit], [1], seed=42)
    with pytest.raises(ValueError, match='not available'):
        benchmark_2q_xeb_fidelities(sampled_df, [circuit], cycle_depths=[1, 5])

# === Segment 2 ===
import dataclasses
import cirq
import numpy as np
import pandas as pd
import pytest
from cirq.experiments import xeb_fitting as xf
from cirq.experiments.random_quantum_circuit_generation import random_rotations_between_two_qubit_circuit
from cirq.experiments.xeb_fitting import CHI_SYMBOL, GAMMA_SYMBOL, PHI_SYMBOL, THETA_SYMBOL, ZETA_SYMBOL, SqrtISwapXEBOptions, XEBCharacterizationOptions, XEBCharacterizationResult, XEBPhasedFSimCharacterizationOptions, benchmark_2q_xeb_fidelities, characterize_phased_fsim_parameters_with_xeb, characterize_phased_fsim_parameters_with_xeb_by_pair, exponential_decay, fit_exponential_decays, parameterize_circuit, phased_fsim_angles_from_gate
from cirq.experiments.xeb_fitting import _CharacterizePhasedFsimParametersWithXebClosure, _fit_exponential_decay, _try_defaults_from_unitary

def _phased_fsim_unitary_s2(theta, zeta, chi, gamma, phi):
    return cirq.unitary(cirq.PhasedFSimGate(theta=theta, zeta=zeta, chi=chi, gamma=gamma, phi=phi))

def _make_sampled_df_s2(circuits, cycle_depths, param_resolver=None, seed=42):
    """Build a sampled_df compatible with benchmark_2q_xeb_fidelities.

    The circuits must be long enough to support all requested cycle_depths
    (i.e. at least max(cycle_depths) two-qubit layers).
    """
    rng = np.random.default_rng(seed)
    rows = []
    for i, c in enumerate(circuits):
        for d in cycle_depths:
            sim = cirq.Simulator(seed=seed + i)
            res = sim.simulate(c, param_resolver=param_resolver)
            probs = np.abs(res.final_state_vector) ** 2
            probs = probs / probs.sum()
            samples = rng.choice(4, size=200, p=probs)
            counts = np.bincount(samples, minlength=4)
            sampled_probs = counts / counts.sum()
            rows.append({'cycle_depth': d, 'circuit_i': i, 'sampled_probs': sampled_probs})
    df = pd.DataFrame(rows)
    df = df.set_index(['cycle_depth', 'circuit_i'])
    return df

def _make_layered_circuit(gate, q0, q1, n_layers):
    """Build a circuit with n_layers two-qubit gate layers interleaved with
    single-qubit rotations so that cycle_depths up to n_layers are valid."""
    moments = []
    for k in range(n_layers):
        moments.append(cirq.Moment([gate.on(q0, q1)]))
        moments.append(cirq.Moment([cirq.X(q0) ** (0.25 + 0.1 * k), cirq.Y(q1) ** (0.3 + 0.05 * k)]))
    return cirq.Circuit(moments)

def test_qsc_r1_phased_fsim_angles_from_gate_exercises_all_keys_s2_1():
    """Exercise every key returned by phased_fsim_angles_from_gate and verify
    exact gate semantics for each angle."""
    iswap = cirq.ISwapPowGate(exponent=1.0)
    angles = phased_fsim_angles_from_gate(iswap)
    for key in ('theta_default', 'zeta_default', 'chi_default', 'gamma_default'):
        assert key in angles
    u_iswap = cirq.unitary(iswap)
    u_from_angles = _phased_fsim_unitary_s2(angles['theta_default'], angles['zeta_default'], angles['chi_default'], angles['gamma_default'], angles.get('phi_default', 0.0))
    overlap = abs(np.trace(u_iswap.conj().T @ u_from_angles)) / 4
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)
    sqrt_iswap = cirq.SQRT_ISWAP
    angles2 = phased_fsim_angles_from_gate(sqrt_iswap)
    for key in ('theta_default', 'zeta_default', 'chi_default', 'gamma_default'):
        assert key in angles2
    u_sqrt = cirq.unitary(sqrt_iswap)
    u_from_angles2 = _phased_fsim_unitary_s2(angles2['theta_default'], angles2['zeta_default'], angles2['chi_default'], angles2['gamma_default'], angles2.get('phi_default', 0.0))
    overlap2 = abs(np.trace(u_sqrt.conj().T @ u_from_angles2)) / 4
    np.testing.assert_allclose(overlap2, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_try_defaults_from_unitary_exercises_all_keys_s2_2():
    """Exercise every key returned by _try_defaults_from_unitary and verify
    exact gate semantics."""
    gate = cirq.PhasedFSimGate(theta=0.37, zeta=0.23, chi=-0.41, gamma=0.19, phi=-0.27)
    defaults = _try_defaults_from_unitary(gate)
    for key in ('theta_default', 'phi_default', 'gamma_default', 'zeta_default', 'chi_default'):
        assert key in defaults
    u_gate = cirq.unitary(gate)
    u_from_defaults = _phased_fsim_unitary_s2(defaults['theta_default'], defaults['zeta_default'], defaults['chi_default'], defaults['gamma_default'], defaults['phi_default'])
    overlap = abs(np.trace(u_gate.conj().T @ u_from_defaults)) / 4
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_fit_exponential_decays_per_pair_all_keys_s2_3():
    """Exercise every key in the _per_pair record dict and verify exact values."""
    a_true = 0.95
    layer_fid_true = 0.87
    cycle_depths = np.array([1, 2, 3, 4, 5])
    fidelities = a_true * layer_fid_true ** cycle_depths
    fidelity_variance = np.full_like(fidelities, 0.0001)
    df = pd.DataFrame({'pair': ['p0'] * len(cycle_depths), 'cycle_depth': cycle_depths, 'fidelity': fidelities, 'fidelity_variance': fidelity_variance})
    result = fit_exponential_decays(df)
    assert 'p0' in result.index
    row = result.loc['p0']
    for key in ('a', 'layer_fid', 'cycle_depths', 'fidelities', 'a_std', 'layer_fid_std'):
        assert key in row.index
    assert row['a'] == pytest.approx(a_true, rel=0.001)
    assert row['layer_fid'] == pytest.approx(layer_fid_true, rel=0.001)
    np.testing.assert_allclose(row['cycle_depths'], cycle_depths)
    np.testing.assert_allclose(row['fidelities'], fidelities)
    a_std = np.asarray(row['a_std'], dtype=float)
    layer_fid_std = np.asarray(row['layer_fid_std'], dtype=float)
    assert np.all(np.isfinite(a_std))
    assert np.all(np.isfinite(layer_fid_std))
    assert np.all(a_std >= 0)
    assert np.all(layer_fid_std >= 0)
    df_no_var = df.drop(columns=['fidelity_variance'])
    result_no_var = fit_exponential_decays(df_no_var)
    row_no_var = result_no_var.loc['p0']
    base_std = np.asarray(row_no_var['layer_fid_std'], dtype=float)
    expected_layer_fid_std = np.sqrt(base_std ** 2 + fidelity_variance)
    np.testing.assert_allclose(layer_fid_std, expected_layer_fid_std, rtol=1e-06, atol=1e-12)

# === Segment 3 ===
import cirq
import numpy as np
import pandas as pd
import pytest
import sympy
from cirq.experiments import xeb_fitting as xf
from cirq.experiments.xeb_fitting import CHI_SYMBOL, GAMMA_SYMBOL, PHI_SYMBOL, THETA_SYMBOL, ZETA_SYMBOL, SqrtISwapXEBOptions, XEBCharacterizationOptions, XEBCharacterizationResult, XEBPhasedFSimCharacterizationOptions, _fit_exponential_decay, _try_defaults_from_unitary, benchmark_2q_xeb_fidelities, characterize_phased_fsim_parameters_with_xeb, characterize_phased_fsim_parameters_with_xeb_by_pair, exponential_decay, fit_exponential_decays, parameterize_circuit, phased_fsim_angles_from_gate
from cirq.experiments.xeb_fitting import _CharacterizePhasedFsimParametersWithXebClosure

def _phased_fsim_unitary_s3(theta, zeta, chi, gamma, phi):
    return cirq.unitary(cirq.PhasedFSimGate(theta=theta, zeta=zeta, chi=chi, gamma=gamma, phi=phi))

def _make_sampled_df_s3(circuits, cycle_depths, param_resolver=None, seed=42):
    """Build a synthetic sampled_df compatible with benchmark_2q_xeb_fidelities."""
    rng = np.random.default_rng(seed)
    rows = []
    for layer_i, circuit in enumerate(circuits):
        for cycle_depth in cycle_depths:
            sub = cirq.Circuit(circuit.moments[:cycle_depth])
            if param_resolver is not None:
                sub = cirq.resolve_parameters(sub, param_resolver)
            state = sub.final_state_vector(qubit_order=sorted(sub.all_qubits()))
            probs = np.abs(state) ** 2
            probs = probs / probs.sum()
            counts = rng.multinomial(2000, probs)
            sampled_probs = counts / counts.sum()
            rows.append({'layer_i': layer_i, 'pair_i': 0, 'pair': (cirq.GridQubit(0, 0), cirq.GridQubit(0, 1)), 'cycle_depth': cycle_depth, 'pure_probs': probs, 'sampled_probs': sampled_probs})
    df = pd.DataFrame(rows)
    df = df.set_index(['layer_i', 'pair_i', 'cycle_depth'])
    return df

def _make_xeb_circuits(n_layers=2, max_depth=4, seed=42):
    qubits = [cirq.GridQubit(0, 0), cirq.GridQubit(0, 1)]
    rng = np.random.default_rng(seed)
    circuits = []
    for _ in range(n_layers):
        moments = []
        for _ in range(max_depth):
            a = rng.uniform(-np.pi, np.pi)
            b = rng.uniform(-np.pi, np.pi)
            moments.append(cirq.Moment([cirq.PhasedFSimGate(theta=a, zeta=b, chi=0.1, gamma=0.2, phi=0.3).on(*qubits)]))
        circuits.append(cirq.Circuit(moments))
    return circuits

def test_qsc_r2_try_defaults_from_unitary_all_five_keys_exact_s3_1():
    """Exercise all 5 keys returned by _try_defaults_from_unitary and verify exact semantics."""
    theta = 0.37
    zeta = -0.23
    chi = 0.41
    gamma = 0.19
    phi = -0.31
    gate = cirq.PhasedFSimGate(theta=theta, zeta=zeta, chi=chi, gamma=gamma, phi=phi)
    defaults = _try_defaults_from_unitary(gate)
    assert defaults is not None
    for key in ('theta_default', 'phi_default', 'gamma_default', 'zeta_default', 'chi_default'):
        assert key in defaults
    reconstructed = _phased_fsim_unitary_s3(defaults['theta_default'], defaults['zeta_default'], defaults['chi_default'], defaults['gamma_default'], defaults['phi_default'])
    np.testing.assert_allclose(reconstructed, cirq.unitary(gate), rtol=1e-06, atol=1e-07)
    for key in defaults:
        assert np.isfinite(defaults[key])

def test_qsc_r2_try_defaults_from_unitary_returns_none_for_non_phased_fsim_s3_2():
    """A gate whose unitary is not a PhasedFSimGate must return None."""
    assert _try_defaults_from_unitary(cirq.CNOT) is None
    assert _try_defaults_from_unitary(cirq.measure(cirq.LineQubit(0)).gate) is None

def test_qsc_r2_phased_fsim_angles_from_gate_phased_fsim_all_keys_s3_3():
    """Exercise all 5 keys of phased_fsim_angles_from_gate for a PhasedFSimGate."""
    theta = 0.37
    zeta = -0.23
    chi = 0.41
    gamma = 0.19
    phi = -0.31
    gate = cirq.PhasedFSimGate(theta=theta, zeta=zeta, chi=chi, gamma=gamma, phi=phi)
    angles = phased_fsim_angles_from_gate(gate)
    assert angles['theta_default'] == pytest.approx(theta)
    assert angles['zeta_default'] == pytest.approx(zeta)
    assert angles['chi_default'] == pytest.approx(chi)
    assert angles['gamma_default'] == pytest.approx(gamma)
    assert angles['phi_default'] == pytest.approx(phi)
    reconstructed = _phased_fsim_unitary_s3(angles['theta_default'], angles['zeta_default'], angles['chi_default'], angles['gamma_default'], angles['phi_default'])
    np.testing.assert_allclose(reconstructed, cirq.unitary(gate), rtol=1e-06, atol=1e-07)

def test_qsc_r2_phased_fsim_angles_from_gate_defaults_dict_all_keys_s3_4():
    """Exercise the default dict (L233) for SQRT_ISWAP and FSimGate."""
    angles = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP)
    assert angles['theta_default'] == pytest.approx(-np.pi / 4)
    assert angles['zeta_default'] == 0.0
    assert angles['chi_default'] == 0.0
    assert angles['gamma_default'] == 0.0
    assert angles['phi_default'] == 0.0
    angles_inv = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP_INV)
    assert angles_inv['theta_default'] == pytest.approx(np.pi / 4)
    assert angles_inv['zeta_default'] == 0.0
    assert angles_inv['chi_default'] == 0.0
    assert angles_inv['gamma_default'] == 0.0
    assert angles_inv['phi_default'] == 0.0
    fsim = cirq.FSimGate(theta=0.5, phi=0.25)
    angles_fsim = phased_fsim_angles_from_gate(fsim)
    assert angles_fsim['theta_default'] == pytest.approx(0.5)
    assert angles_fsim['phi_default'] == pytest.approx(0.25)
    assert angles_fsim['zeta_default'] == 0.0
    assert angles_fsim['chi_default'] == 0.0
    assert angles_fsim['gamma_default'] == 0.0
    with pytest.raises(ValueError, match='Unknown default angles'):
        phased_fsim_angles_from_gate(cirq.CNOT)

def test_qsc_r2_fit_exponential_decays_without_variance_column_s3_5():
    """When fidelity_variance is absent, layer_fid_std equals the fit std."""
    a_true = 0.9
    layer_fid_true = 0.8
    cycle_depths = np.array([1, 2, 3, 4], dtype=float)
    fidelities = a_true * layer_fid_true ** cycle_depths
    df = pd.DataFrame({'pair': ['p0'] * len(cycle_depths), 'cycle_depth': cycle_depths, 'fidelity': fidelities})
    result = fit_exponential_decays(df)
    row = result.loc['p0']
    assert row['a'] == pytest.approx(a_true, rel=0.001, abs=0.0001)
    assert row['layer_fid'] == pytest.approx(layer_fid_true, rel=0.001, abs=0.0001)
    assert np.isfinite(row['layer_fid_std'])
    assert row['layer_fid_std'] >= 0

def test_qsc_r2_fit_exponential_decay_insufficient_positives_s3_6():
    """Exercise the branch where <= 1 fidelity is positive (L647-651)."""
    cycle_depths = np.array([1, 2, 3, 4], dtype=float)
    fidelities = np.array([0.0, 0.0, 0.0, 0.0])
    a, layer_fid, a_std, layer_fid_std = _fit_exponential_decay(cycle_depths, fidelities)
    assert a == 0
    assert layer_fid == 0
    assert a_std == np.inf
    assert layer_fid_std == np.inf
    fidelities_one = np.array([0.0, 0.5, 0.0, 0.0])
    a, layer_fid, a_std, layer_fid_std = _fit_exponential_decay(cycle_depths, fidelities_one)
    assert a == 0
    assert layer_fid == 0
    assert a_std == np.inf
    assert layer_fid_std == np.inf

def test_qsc_r2_fit_exponential_decay_curve_fit_value_error_s3_7(monkeypatch):
    """Exercise the ValueError branch in _fit_exponential_decay (L668-669)."""
    cycle_depths = np.array([1, 2, 3, 4], dtype=float)
    fidelities = np.array([0.9, 0.8, 0.7, 0.6])

    def raising_curve_fit(*args, **kwargs):
        raise ValueError('simulated curve_fit failure')
    monkeypatch.setattr(xf.optimize, 'curve_fit', raising_curve_fit)
    a, layer_fid, a_std, layer_fid_std = _fit_exponential_decay(cycle_depths, fidelities)
    assert a == 0
    assert layer_fid == 0
    assert a_std == np.inf
    assert layer_fid_std == np.inf

def test_qsc_r2_exponential_decay_exact_values_s3_8():
    """Verify exponential_decay against the explicit formula a * layer_fid**x."""
    cycle_depths = np.array([0, 1, 2, 3, 4], dtype=float)
    a = 0.95
    layer_fid = 0.87
    result = exponential_decay(cycle_depths, a, layer_fid)
    expected = a * layer_fid ** cycle_depths
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)
    assert result[0] == pytest.approx(a, abs=1e-12)
    assert np.all(np.diff(result) < 0)

def test_qsc_r2_phased_fsim_options_simplex_and_names_s3_9():
    """Verify get_initial_simplex_and_names exact structure and values."""
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=False, characterize_gamma=False, characterize_phi=False, theta_default=0.1, zeta_default=0.2, chi_default=0.0, gamma_default=0.0, phi_default=0.0)
    simplex, names = options.get_initial_simplex_and_names(initial_simplex_step_size=0.05)
    assert names == ['theta', 'zeta']
    assert simplex.shape == (3, 2)
    np.testing.assert_allclose(simplex[0], [0.1, 0.2], atol=1e-12)
    np.testing.assert_allclose(simplex[1], [0.15, 0.2], atol=1e-12)
    np.testing.assert_allclose(simplex[2], [0.1, 0.25], atol=1e-12)

def test_qsc_r2_phased_fsim_options_missing_default_raises_s3_10():
    """get_initial_simplex_and_names raises when a characterized default is None."""
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=False, characterize_gamma=False, characterize_phi=False, theta_default=None, zeta_default=0.0, chi_default=0.0, gamma_default=0.0, phi_default=0.0)
    with pytest.raises(ValueError, match='theta_default was not set'):
        options.get_initial_simplex_and_names()

def test_qsc_r2_phased_fsim_options_defaults_set_partial_raises_s3_11():
    """defaults_set raises when only some defaults are set."""
    options = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=None, chi_default=None, gamma_default=None, phi_default=None)
    with pytest.raises(ValueError, match='Some angles are set'):
        options.defaults_set()
    options_all = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    assert options_all.defaults_set() is True
    options_none = XEBPhasedFSimCharacterizationOptions()
    assert options_none.defaults_set() is False

def test_qsc_r2_phased_fsim_options_get_parameterized_gate_symbols_s3_12():
    """Verify get_parameterized_gate uses symbols for characterized angles
    and defaults for non-characterized angles."""
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=True, characterize_gamma=False, characterize_phi=True, theta_default=0.0, zeta_default=0.23, chi_default=0.0, gamma_default=-0.41, phi_default=0.0)
    gate = options.get_parameterized_gate()
    assert isinstance(gate, cirq.PhasedFSimGate)
    assert gate.theta == THETA_SYMBOL
    assert gate.zeta == pytest.approx(0.23)
    assert gate.chi == CHI_SYMBOL
    assert gate.gamma == pytest.approx(-0.41)
    assert gate.phi == PHI_SYMBOL

def test_qsc_r2_parameterize_circuit_replaces_gates_s3_13():
    """Verify parameterize_circuit replaces PhasedFSim-like gates with the
    parameterized gate while leaving other gates untouched."""
    q0, q1 = (cirq.GridQubit(0, 0), cirq.GridQubit(0, 1))
    circuit = cirq.Circuit([cirq.Moment([cirq.PhasedFSimGate(theta=0.1, zeta=0.2).on(q0, q1)]), cirq.Moment([cirq.X(q0)]), cirq.Moment([cirq.FSimGate(theta=0.3, phi=0.4).on(q0, q1)])])
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=False, characterize_gamma=False, characterize_phi=False, theta_default=0.0, zeta_default=0.2, chi_default=0.0, gamma_default=0.0, phi_default=0.0)
    parameterized = parameterize_circuit(circuit, options)
    assert any((isinstance(op.gate, cirq.XPowGate) for op in parameterized.all_operations()))
    phased_ops = [op for op in parameterized.all_operations() if isinstance(op.gate, cirq.PhasedFSimGate)]
    assert len(phased_ops) == 2
    for op in phased_ops:
        assert op.gate.theta == THETA_SYMBOL
        assert op.gate.zeta == pytest.approx(0.2)

def test_qsc_r2_sqrt_iswap_options_defaults_s3_14():
    """Verify SqrtISwapXEBOptions sets theta_default = -pi/4."""
    options = SqrtISwapXEBOptions()
    assert options.theta_default == pytest.approx(-np.pi / 4)
    assert options.zeta_default == 0.0
    assert options.chi_default == 0.0
    assert options.gamma_default == 0.0
    assert options.phi_default == 0.0
    assert options.defaults_set() is True

def test_qsc_r2_phased_fsim_angles_from_gate_roundtrip_unitary_s3_15():
    """Round-trip: phased_fsim_angles_from_gate -> PhasedFSimGate -> unitary
    must match the original gate's unitary for a generic PhasedFSimGate."""
    theta = 0.37
    zeta = -0.23
    chi = 0.41
    gamma = 0.19
    phi = -0.31
    gate = cirq.PhasedFSimGate(theta=theta, zeta=zeta, chi=chi, gamma=gamma, phi=phi)
    angles = phased_fsim_angles_from_gate(gate)
    reconstructed = cirq.PhasedFSimGate(theta=angles['theta_default'], zeta=angles['zeta_default'], chi=angles['chi_default'], gamma=angles['gamma_default'], phi=angles['phi_default'])
    np.testing.assert_allclose(cirq.unitary(reconstructed), cirq.unitary(gate), rtol=1e-06, atol=1e-07)

def test_qsc_r2_phased_fsim_angles_from_gate_fsim_roundtrip_s3_16():
    """Round-trip for FSimGate: angles -> PhasedFSimGate -> unitary matches."""
    fsim = cirq.FSimGate(theta=0.5, phi=0.25)
    angles = phased_fsim_angles_from_gate(fsim)
    reconstructed = cirq.PhasedFSimGate(theta=angles['theta_default'], zeta=angles['zeta_default'], chi=angles['chi_default'], gamma=angles['gamma_default'], phi=angles['phi_default'])
    np.testing.assert_allclose(cirq.unitary(reconstructed), cirq.unitary(fsim), rtol=1e-06, atol=1e-07)

def test_qsc_r2_phased_fsim_angles_from_gate_sqrt_iswap_roundtrip_s3_17():
    """Round-trip for SQRT_ISWAP: angles -> PhasedFSimGate -> unitary matches."""
    angles = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP)
    reconstructed = cirq.PhasedFSimGate(theta=angles['theta_default'], zeta=angles['zeta_default'], chi=angles['chi_default'], gamma=angles['gamma_default'], phi=angles['phi_default'])
    np.testing.assert_allclose(cirq.unitary(reconstructed), cirq.unitary(cirq.SQRT_ISWAP), rtol=1e-06, atol=1e-07)

# === Segment 4 ===
import cirq
import numpy as np
import pandas as pd
import pytest
import sympy
from cirq.experiments import xeb_fitting as xf
from cirq.experiments.xeb_fitting import CHI_SYMBOL, GAMMA_SYMBOL, PHI_SYMBOL, THETA_SYMBOL, ZETA_SYMBOL, SqrtISwapXEBOptions, XEBCharacterizationOptions, XEBCharacterizationResult, XEBPhasedFSimCharacterizationOptions, _fit_exponential_decay, _try_defaults_from_unitary, benchmark_2q_xeb_fidelities, characterize_phased_fsim_parameters_with_xeb, characterize_phased_fsim_parameters_with_xeb_by_pair, exponential_decay, fit_exponential_decays, parameterize_circuit, phased_fsim_angles_from_gate
from cirq.experiments.xeb_fitting import _CharacterizePhasedFsimParametersWithXebClosure

def _phased_fsim_unitary_s4(theta, zeta, chi, gamma, phi):
    return cirq.unitary(cirq.PhasedFSimGate(theta=theta, zeta=zeta, chi=chi, gamma=gamma, phi=phi))

def _make_sampled_df_s4(circuits, cycle_depths, param_resolver=None, seed=42):
    """Build a synthetic sampled_df compatible with benchmark_2q_xeb_fidelities."""
    rng = np.random.default_rng(seed)
    rows = []
    for layer_i, circuit in enumerate(circuits):
        for cycle_depth in cycle_depths:
            sub = cirq.Circuit(circuit.moments[:cycle_depth])
            if param_resolver is not None:
                sub = cirq.resolve_parameters(sub, param_resolver)
            state = sub.final_state_vector(qubit_order=sorted(sub.all_qubits()))
            probs = np.abs(state) ** 2
            probs = probs / probs.sum()
            counts = rng.multinomial(2000, probs)
            sampled_probs = counts / counts.sum()
            rows.append({'layer_i': layer_i, 'pair_i': 0, 'pair': (cirq.GridQubit(0, 0), cirq.GridQubit(0, 1)), 'cycle_depth': cycle_depth, 'pure_probs': probs, 'sampled_probs': sampled_probs})
    df = pd.DataFrame(rows)
    df = df.set_index(['layer_i', 'pair_i', 'cycle_depth'])
    return df

def _make_xeb_circuits_s4(n_layers=2, max_depth=4, seed=42):
    qubits = [cirq.GridQubit(0, 0), cirq.GridQubit(0, 1)]
    rng = np.random.default_rng(seed)
    circuits = []
    for _ in range(n_layers):
        moments = []
        for _ in range(max_depth):
            a = rng.uniform(-np.pi, np.pi)
            b = rng.uniform(-np.pi, np.pi)
            moments.append(cirq.Moment([cirq.PhasedFSimGate(theta=a, zeta=b, chi=0.1, gamma=0.2, phi=0.3).on(*qubits)]))
        circuits.append(cirq.Circuit(moments))
    return circuits

def test_qsc_r2_fit_exponential_decays_per_pair_all_keys_s4_1():
    """Exercise all 6 keys of the _per_pair record and verify exact semantics."""
    a_true = 0.95
    layer_fid_true = 0.87
    cycle_depths = np.array([1, 2, 3, 4, 5], dtype=float)
    fidelities = a_true * layer_fid_true ** cycle_depths
    variances = np.full_like(fidelities, 0.0001)
    df = pd.DataFrame({'pair': ['p0'] * len(cycle_depths), 'cycle_depth': cycle_depths, 'fidelity': fidelities, 'fidelity_variance': variances})
    result = fit_exponential_decays(df)
    assert 'p0' in result.index
    row = result.loc['p0']
    for key in ('a', 'layer_fid', 'cycle_depths', 'fidelities', 'a_std', 'layer_fid_std'):
        assert key in row.index
    assert row['a'] == pytest.approx(a_true, rel=0.001, abs=0.0001)
    assert row['layer_fid'] == pytest.approx(layer_fid_true, rel=0.001, abs=0.0001)
    np.testing.assert_allclose(row['cycle_depths'], cycle_depths, atol=1e-12)
    np.testing.assert_allclose(row['fidelities'], fidelities, atol=1e-12)
    a_std = np.asarray(row['a_std'], dtype=float)
    layer_fid_std = np.asarray(row['layer_fid_std'], dtype=float)
    assert np.all(np.isfinite(a_std))
    assert np.all(np.isfinite(layer_fid_std))
    assert np.all(a_std >= 0)
    assert np.all(layer_fid_std >= 0)
    np.testing.assert_allclose(layer_fid_std, 0.01, rtol=0.01, atol=0.001)

def test_qsc_tds_try_defaults_from_unitary_all_five_keys_s4_2():
    """Exercise every key of _try_defaults_from_unitary and verify exact
    matrix/phase semantics of the recovered PhasedFSim angles."""
    theta, zeta, chi, gamma, phi = (0.31, -0.17, 0.23, 0.11, -0.29)
    gate = cirq.PhasedFSimGate(theta=theta, zeta=zeta, chi=chi, gamma=gamma, phi=phi)
    u = cirq.unitary(gate)
    defaults = _try_defaults_from_unitary(u)
    for key in ('theta_default', 'phi_default', 'gamma_default', 'zeta_default', 'chi_default'):
        assert key in defaults, f'missing key {key}'
    reconstructed = cirq.PhasedFSimGate(theta=defaults['theta_default'], zeta=defaults['zeta_default'], chi=defaults['chi_default'], gamma=defaults['gamma_default'], phi=defaults['phi_default'])
    u_rec = cirq.unitary(reconstructed)
    np.testing.assert_allclose(u_rec, u, rtol=1e-06, atol=1e-07)
    assert defaults['theta_default'] == pytest.approx(theta, abs=1e-06)
    assert defaults['chi_default'] == pytest.approx(chi, abs=1e-06)
    for key, true_val in (('zeta_default', zeta), ('gamma_default', gamma), ('phi_default', phi)):
        diff = (defaults[key] - true_val) % np.pi
        assert min(diff, np.pi - diff) == pytest.approx(0.0, abs=1e-06)

def test_qsc_tds_phased_fsim_angles_from_gate_all_five_keys_s4_3():
    """Exercise every key of phased_fsim_angles_from_gate and verify exact
    matrix/phase semantics."""
    theta, zeta, chi, gamma, phi = (0.27, 0.19, -0.33, 0.07, 0.41)
    gate = cirq.PhasedFSimGate(theta=theta, zeta=zeta, chi=chi, gamma=gamma, phi=phi)
    angles = phased_fsim_angles_from_gate(gate)
    for key in ('theta_default', 'zeta_default', 'chi_default', 'gamma_default', 'phi_default'):
        assert key in angles, f'missing key {key}'
    reconstructed = cirq.PhasedFSimGate(theta=angles['theta_default'], zeta=angles['zeta_default'], chi=angles['chi_default'], gamma=angles['gamma_default'], phi=angles['phi_default'])
    np.testing.assert_allclose(cirq.unitary(reconstructed), cirq.unitary(gate), rtol=1e-06, atol=1e-07)
    assert angles['theta_default'] == pytest.approx(theta, abs=1e-06)
    assert angles['chi_default'] == pytest.approx(chi, abs=1e-06)
    for key, true_val in (('zeta_default', zeta), ('gamma_default', gamma), ('phi_default', phi)):
        diff = (angles[key] - true_val) % np.pi
        assert min(diff, np.pi - diff) == pytest.approx(0.0, abs=1e-06)

def test_qsc_tds_fit_exponential_decays_per_pair_all_keys_s4_4():
    """Exercise all 6 keys of the _per_pair record and verify exact semantics."""
    a_true = 0.95
    layer_fid_true = 0.87
    cycle_depths = np.array([1, 2, 3, 4, 5], dtype=float)
    fidelities = a_true * layer_fid_true ** cycle_depths
    variances = np.full_like(fidelities, 0.0001)
    df = pd.DataFrame({'pair': ['p0'] * len(cycle_depths), 'cycle_depth': cycle_depths, 'fidelity': fidelities, 'fidelity_variance': variances})
    result = fit_exponential_decays(df)
    assert 'p0' in result.index
    row = result.loc['p0']
    for key in ('a', 'layer_fid', 'cycle_depths', 'fidelities', 'a_std', 'layer_fid_std'):
        assert key in row.index
    assert row['a'] == pytest.approx(a_true, rel=0.001, abs=0.0001)
    assert row['layer_fid'] == pytest.approx(layer_fid_true, rel=0.001, abs=0.0001)
    np.testing.assert_allclose(row['cycle_depths'], cycle_depths, atol=1e-12)
    np.testing.assert_allclose(row['fidelities'], fidelities, atol=1e-12)
    a_std = np.asarray(row['a_std'], dtype=float)
    layer_fid_std = np.asarray(row['layer_fid_std'], dtype=float)
    assert np.all(np.isfinite(a_std))
    assert np.all(np.isfinite(layer_fid_std))
    assert np.all(a_std >= 0)
    assert np.all(layer_fid_std >= 0)
    np.testing.assert_allclose(layer_fid_std, 0.01, rtol=0.01, atol=0.001)
