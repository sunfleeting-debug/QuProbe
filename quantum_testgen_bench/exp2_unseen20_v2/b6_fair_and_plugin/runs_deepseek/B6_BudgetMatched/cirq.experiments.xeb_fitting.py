"""Deterministic pytest suite for cirq.experiments.xeb_fitting."""

from __future__ import annotations

import dataclasses
from concurrent import futures

import numpy as np
import pandas as pd
import pytest

import cirq
from cirq.experiments.xeb_fitting import (
    CHI_SYMBOL,
    GAMMA_SYMBOL,
    PHI_SYMBOL,
    THETA_SYMBOL,
    ZETA_SYMBOL,
    SqrtISwapXEBOptions,
    XEBCharacterizationOptions,
    XEBCharacterizationResult,
    XEBPhasedFSimCharacterizationOptions,
    _fit_exponential_decay,
    _try_defaults_from_unitary,
    before_and_after_characterization,
    benchmark_2q_xeb_fidelities,
    characterize_phased_fsim_parameters_with_xeb,
    characterize_phased_fsim_parameters_with_xeb_by_pair,
    exponential_decay,
    fit_exponential_decays,
    parameterize_circuit,
    phased_fsim_angles_from_gate,
)
from cirq.experiments.xeb_sampling import sample_2q_xeb_circuits

Q0, Q1 = cirq.LineQubit.range(2)
PAIR = (Q0, Q1)

ALL_DEFAULTS = {
    'theta_default': 0.1,
    'zeta_default': 0.2,
    'chi_default': 0.3,
    'gamma_default': 0.4,
    'phi_default': 0.5,
}


def _make_circuit(n_layers: int = 8, seed: int = 0) -> cirq.Circuit:
    rng = np.random.RandomState(seed)
    moments = []
    for _ in range(n_layers):
        moments.append(cirq.Moment([cirq.SQRT_ISWAP(Q0, Q1)]))
        moments.append(
            cirq.Moment([cirq.X(Q0) ** rng.uniform(0.1, 0.9), cirq.Y(Q1) ** rng.uniform(0.1, 0.9)])
        )
    return cirq.Circuit(moments)


def _theta_only_options(theta_default: float = -0.6) -> XEBPhasedFSimCharacterizationOptions:
    return XEBPhasedFSimCharacterizationOptions(
        characterize_theta=True,
        characterize_zeta=False,
        characterize_chi=False,
        characterize_gamma=False,
        characterize_phi=False,
        theta_default=theta_default,
        zeta_default=0.0,
        chi_default=0.0,
        gamma_default=0.0,
        phi_default=0.0,
    )


class _MinimalOptions(XEBCharacterizationOptions):
    """Options that never parameterize on their own, for exercising target_gatefamily."""

    @staticmethod
    def should_parameterize(op: cirq.Operation) -> bool:
        return False

    def get_parameterized_gate(self) -> cirq.Gate:
        return cirq.PhasedFSimGate(theta=THETA_SYMBOL, zeta=0.0, chi=0.0, gamma=0.0, phi=0.0)

    def get_initial_simplex_and_names(self, initial_simplex_step_size: float = 0.1):
        return np.asarray([[0.0], [initial_simplex_step_size]]), ['theta']


@pytest.fixture(scope='module')
def xeb_setup():
    np.random.seed(1234)
    circs = [_make_circuit(8, seed=0), _make_circuit(8, seed=1)]
    sampled_df = sample_2q_xeb_circuits(
        cirq.Simulator(),
        circs,
        [1, 2, 3, 4],
        repetitions=500,
        progress_bar=None,
        shuffle=2,
    )
    return circs, sampled_df


# ---------------------------------------------------------------------------
# symbol constants
# ---------------------------------------------------------------------------


def test_symbols_have_expected_names():
    assert [s.name for s in (THETA_SYMBOL, ZETA_SYMBOL, CHI_SYMBOL, GAMMA_SYMBOL, PHI_SYMBOL)] == [
        'theta',
        'zeta',
        'chi',
        'gamma',
        'phi',
    ]


# ---------------------------------------------------------------------------
# exponential_decay / _fit_exponential_decay / fit_exponential_decays
# ---------------------------------------------------------------------------


def test_exponential_decay_values():
    depths = np.array([0, 1, 2, 3])
    np.testing.assert_allclose(exponential_decay(depths, 0.5, 0.9), 0.5 * 0.9**depths)
    np.testing.assert_allclose(exponential_decay(depths, 1.0, 1.0), np.ones(4))
    # Vectorized / scalar broadcasting.
    np.testing.assert_allclose(exponential_decay(0, 0.25, 0.5), 0.25)


def test_fit_exponential_decay_recovers_exact_data():
    depths = np.arange(1, 7)
    fids = 0.97**depths
    a, layer_fid, a_std, layer_fid_std = _fit_exponential_decay(depths, fids)
    assert a == pytest.approx(1.0, abs=1e-3)
    assert layer_fid == pytest.approx(0.97, abs=1e-3)
    assert np.isfinite(a_std)
    assert np.isfinite(layer_fid_std)


def test_fit_exponential_decay_accepts_lists_and_arrays():
    a, layer_fid, _, _ = _fit_exponential_decay([1, 2, 3, 4], [0.8, 0.64, 0.512, 0.4096])
    assert a == pytest.approx(1.0, abs=1e-6)
    assert layer_fid == pytest.approx(0.8, abs=1e-6)


def test_fit_exponential_decay_too_few_positive_values():
    depths = np.array([1, 2, 3])
    assert _fit_exponential_decay(depths, np.array([0.0, 0.0, 0.0])) == (0, 0, np.inf, np.inf)
    assert _fit_exponential_decay(depths, np.array([0.0, 0.0, 0.5])) == (0, 0, np.inf, np.inf)
    assert _fit_exponential_decay(depths, np.array([-1.0, -2.0, -3.0])) == (0, 0, np.inf, np.inf)


def test_fit_exponential_decay_ignores_non_positive_for_initial_guess():
    depths = np.array([1, 2, 3, 4])
    fids = np.array([-0.1, 0.7, 0.49, 0.343])
    a, layer_fid, a_std, layer_fid_std = _fit_exponential_decay(depths, fids)
    assert np.isfinite(a)
    assert np.isfinite(layer_fid)
    assert 0.0 <= a <= 1.0
    assert 0.0 <= layer_fid <= 1.0


def test_fit_exponential_decays_with_layer_and_pair():
    depths = np.arange(1, 6)
    fids = 0.9**depths
    df = pd.DataFrame(
        {
            'layer_i': [0] * 5,
            'pair_i': [0] * 5,
            'pair': [PAIR] * 5,
            'cycle_depth': depths,
            'fidelity': fids,
        }
    )
    out = fit_exponential_decays(df)
    assert out.index.names == ['layer_i', 'pair_i', 'pair']
    row = out.iloc[0]
    assert row['a'] == pytest.approx(1.0, abs=1e-3)
    assert row['layer_fid'] == pytest.approx(0.9, abs=1e-3)
    np.testing.assert_allclose(row['cycle_depths'], depths)
    np.testing.assert_allclose(row['fidelities'], fids)
    assert set(['a', 'layer_fid', 'cycle_depths', 'fidelities', 'a_std', 'layer_fid_std']).issubset(
        out.columns
    )


def test_fit_exponential_decays_pair_only_index():
    depths = np.arange(1, 6)
    df = pd.DataFrame(
        {'pair': [PAIR] * 5, 'cycle_depth': depths, 'fidelity': 0.85**depths}
    )
    out = fit_exponential_decays(df)
    assert out.index.names == ['pair']
    assert list(out.index) == [PAIR]
    assert out['layer_fid'].iloc[0] == pytest.approx(0.85, abs=1e-3)


def test_fit_exponential_decays_uses_fidelity_variance():
    depths = np.arange(1, 6)
    df = pd.DataFrame(
        {
            'pair': [PAIR] * 5,
            'cycle_depth': depths,
            'fidelity': 0.9**depths,
            'fidelity_variance': [0.01] * 5,
        }
    )
    out = fit_exponential_decays(df)
    var_contrib = out['layer_fid_std'].iloc[0]
    assert np.all(np.asarray(var_contrib) >= 0.09)


# ---------------------------------------------------------------------------
# phased_fsim_angles_from_gate / _try_defaults_from_unitary
# ---------------------------------------------------------------------------


def test_phased_fsim_angles_sqrt_iswap():
    d = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP)
    assert d['theta_default'] == pytest.approx(-np.pi / 4)
    for key in ('zeta_default', 'chi_default', 'gamma_default', 'phi_default'):
        assert d[key] == 0.0
    assert set(d) == {
        'theta_default',
        'zeta_default',
        'chi_default',
        'gamma_default',
        'phi_default',
    }


def test_phased_fsim_angles_sqrt_iswap_inv():
    d = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP_INV)
    assert d['theta_default'] == pytest.approx(np.pi / 4)
    for key in ('zeta_default', 'chi_default', 'gamma_default', 'phi_default'):
        assert d[key] == 0.0


def test_phased_fsim_angles_fsim_gate():
    d = phased_fsim_angles_from_gate(cirq.FSimGate(theta=0.3, phi=0.7))
    assert d['theta_default'] == pytest.approx(0.3)
    assert d['phi_default'] == pytest.approx(0.7)
    assert d['zeta_default'] == 0.0
    assert d['chi_default'] == 0.0
    assert d['gamma_default'] == 0.0


def test_phased_fsim_angles_phased_fsim_gate():
    gate = cirq.PhasedFSimGate(theta=0.1, zeta=0.2, chi=0.3, gamma=0.4, phi=0.5)
    d = phased_fsim_angles_from_gate(gate)
    assert d == {
        'theta_default': 0.1,
        'zeta_default': 0.2,
        'chi_default': 0.3,
        'gamma_default': 0.4,
        'phi_default': 0.5,
    }


def test_phased_fsim_angles_from_unitary_gate():
    gate = cirq.PhasedFSimGate(theta=0.1, zeta=0.2, chi=0.3, gamma=0.4, phi=0.5)
    u = cirq.unitary(gate)
    matrix_gate = cirq.MatrixGate(u)
    d = phased_fsim_angles_from_gate(matrix_gate)
    recon = cirq.PhasedFSimGate(
        theta=d['theta_default'],
        zeta=d['zeta_default'],
        chi=d['chi_default'],
        gamma=d['gamma_default'],
        phi=d['phi_default'],
    )
    np.testing.assert_allclose(cirq.unitary(recon), u, atol=1e-6)


def test_phased_fsim_angles_from_sqrt_iswap_unitary():
    d = phased_fsim_angles_from_gate(cirq.MatrixGate(cirq.unitary(cirq.SQRT_ISWAP)))
    assert d['theta_default'] == pytest.approx(-np.pi / 4, abs=1e-6)


def test_phased_fsim_angles_unknown_gate_raises():
    with pytest.raises(ValueError, match='Unknown default angles'):
        phased_fsim_angles_from_gate(cirq.CZ)
    with pytest.raises(ValueError, match='Unknown default angles'):
        phased_fsim_angles_from_gate(cirq.MeasurementGate(1))


def test_phased_fsim_angles_single_qubit_gate_raises_index_error():
    # The unitary-based fallback indexes the 4x4 two-qubit submatrix, so a 1-qubit
    # gate with a unitary surfaces an IndexError rather than a ValueError.
    with pytest.raises(IndexError):
        phased_fsim_angles_from_gate(cirq.X)


def test_try_defaults_from_unitary():
    assert _try_defaults_from_unitary(cirq.MeasurementGate(1)) is None
    assert _try_defaults_from_unitary(cirq.CZ) is None
    d = _try_defaults_from_unitary(cirq.SQRT_ISWAP)
    assert d is not None
    assert d['theta_default'] == pytest.approx(-np.pi / 4)


# ---------------------------------------------------------------------------
# XEBCharacterizationOptions / XEBPhasedFSimCharacterizationOptions
# ---------------------------------------------------------------------------


def test_xeb_characterization_options_is_abstract():
    with pytest.raises(TypeError):
        XEBCharacterizationOptions()


def test_iter_angles_order_and_flags():
    opts = XEBPhasedFSimCharacterizationOptions(**ALL_DEFAULTS)
    angles = list(opts._iter_angles())
    assert [(c, d, s) for c, d, s in angles] == [
        (True, 0.1, THETA_SYMBOL),
        (True, 0.2, ZETA_SYMBOL),
        (True, 0.3, CHI_SYMBOL),
        (True, 0.4, GAMMA_SYMBOL),
        (True, 0.5, PHI_SYMBOL),
    ]
    assert len(list(opts._iter_angles_for_characterization())) == 5


def test_iter_angles_for_characterization_filters():
    opts = _theta_only_options(theta_default=0.25)
    assert list(opts._iter_angles_for_characterization()) == [(0.25, THETA_SYMBOL)]


def test_defaults_set_none():
    assert XEBPhasedFSimCharacterizationOptions().defaults_set() is False


def test_defaults_set_all():
    assert XEBPhasedFSimCharacterizationOptions(**ALL_DEFAULTS).defaults_set() is True


def test_defaults_set_partial_raises():
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1)
    with pytest.raises(ValueError, match='Some angles are set'):
        opts.defaults_set()


def test_get_initial_simplex_single_angle():
    opts = _theta_only_options(theta_default=0.5)
    simplex, names = opts.get_initial_simplex_and_names(initial_simplex_step_size=0.1)
    assert names == ['theta']
    np.testing.assert_allclose(simplex, [[0.5], [0.6]])


def test_get_initial_simplex_all_angles():
    opts = XEBPhasedFSimCharacterizationOptions(**ALL_DEFAULTS)
    simplex, names = opts.get_initial_simplex_and_names(initial_simplex_step_size=0.2)
    assert names == ['theta', 'zeta', 'chi', 'gamma', 'phi']
    assert simplex.shape == (6, 5)
    np.testing.assert_allclose(simplex[0], [0.1, 0.2, 0.3, 0.4, 0.5])
    for i in range(5):
        step = simplex[i + 1] - simplex[0]
        expected = np.zeros(5)
        expected[i] = 0.2
        np.testing.assert_allclose(step, expected)


def test_get_initial_simplex_missing_default_raises():
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, theta_default=None)
    with pytest.raises(ValueError, match='theta_default was not set'):
        opts.get_initial_simplex_and_names()


def test_get_parameterized_gate_symbols_and_defaults():
    opts = _theta_only_options(theta_default=0.25)
    gate = opts.get_parameterized_gate()
    assert isinstance(gate, cirq.PhasedFSimGate)
    assert gate.theta is THETA_SYMBOL
    assert gate.zeta == 0.0
    assert gate.chi == 0.0
    assert gate.gamma == 0.0
    assert gate.phi == 0.0


def test_get_parameterized_gate_no_symbols():
    opts = XEBPhasedFSimCharacterizationOptions(
        characterize_theta=False,
        characterize_zeta=False,
        characterize_chi=False,
        characterize_gamma=False,
        characterize_phi=False,
        **ALL_DEFAULTS,
    )
    gate = opts.get_parameterized_gate()
    assert gate == cirq.PhasedFSimGate(0.1, 0.2, 0.3, 0.4, 0.5)


def test_should_parameterize():
    sp = XEBPhasedFSimCharacterizationOptions.should_parameterize
    assert sp(cirq.SQRT_ISWAP.on(Q0, Q1))
    assert sp(cirq.SQRT_ISWAP_INV.on(Q0, Q1))
    assert sp(cirq.FSimGate(0.1, 0.2).on(Q0, Q1))
    assert sp(cirq.PhasedFSimGate(theta=0.1).on(Q0, Q1))
    assert sp(cirq.ISWAP.on(Q0, Q1))
    assert not sp(cirq.X.on(Q0))
    assert not sp(cirq.CZ.on(Q0, Q1))


def test_with_defaults_from_gate():
    opts = XEBPhasedFSimCharacterizationOptions(
        characterize_theta=True,
        characterize_zeta=False,
        characterize_chi=True,
        characterize_gamma=False,
        characterize_phi=True,
    )
    new_opts = opts.with_defaults_from_gate(cirq.SQRT_ISWAP)
    assert isinstance(new_opts, XEBPhasedFSimCharacterizationOptions)
    assert new_opts.characterize_theta is True
    assert new_opts.characterize_zeta is False
    assert new_opts.characterize_chi is True
    assert new_opts.characterize_gamma is False
    assert new_opts.characterize_phi is True
    assert new_opts.theta_default == pytest.approx(-np.pi / 4)
    assert new_opts.zeta_default == 0.0
    assert new_opts.defaults_set() is True


def test_with_defaults_from_gate_custom_func():
    sentinel = {k: 1.0 for k in ALL_DEFAULTS}
    opts = XEBPhasedFSimCharacterizationOptions()
    new_opts = opts.with_defaults_from_gate(cirq.X, gate_to_angles_func=lambda gate: sentinel)
    assert new_opts.theta_default == 1.0
    assert new_opts.phi_default == 1.0


def test_json_dict_roundtrip_fields():
    opts = XEBPhasedFSimCharacterizationOptions(**ALL_DEFAULTS)
    d = opts._json_dict_()
    assert isinstance(d, dict)
    for key in ALL_DEFAULTS:
        assert d[key] == ALL_DEFAULTS[key]
    assert d['characterize_theta'] is True
    assert d['characterize_phi'] is True


def test_sqrt_iswap_xeb_options():
    opts = SqrtISwapXEBOptions()
    assert isinstance(opts, XEBPhasedFSimCharacterizationOptions)
    assert opts.defaults_set() is True
    assert opts.theta_default == pytest.approx(-np.pi / 4)
    assert opts.zeta_default == 0.0
    assert opts.chi_default == 0.0
    assert opts.gamma_default == 0.0
    assert opts.phi_default == 0.0


# ---------------------------------------------------------------------------
# parameterize_circuit
# ---------------------------------------------------------------------------


def test_parameterize_circuit_default():
    circuit = cirq.Circuit(
        [
            cirq.Moment([cirq.FSimGate(0.1, 0.2).on(Q0, Q1)]),
            cirq.Moment([cirq.X(Q0)]),
            cirq.Moment([cirq.SQRT_ISWAP(Q0, Q1)]),
        ]
    )
    out = parameterize_circuit(circuit, _theta_only_options())
    assert len(out.moments) == len(circuit.moments)
    assert set(out.all_qubits()) == {Q0, Q1}
    ops_out = list(out.all_operations())
    assert isinstance(ops_out[0].gate, cirq.PhasedFSimGate)
    assert ops_out[0].gate.theta is THETA_SYMBOL
    assert ops_out[0].qubits == (Q0, Q1)
    assert isinstance(ops_out[1].gate, cirq.XPowGate)
    assert isinstance(ops_out[2].gate, cirq.PhasedFSimGate)


def test_parameterize_circuit_target_gatefamily():
    circuit = cirq.Circuit(
        [
            cirq.Moment([cirq.FSimGate(0.1, 0.2).on(Q0, Q1)]),
            cirq.Moment([cirq.X(Q0)]),
        ]
    )
    opts = _MinimalOptions()
    unchanged = parameterize_circuit(circuit, opts)
    assert list(unchanged.all_operations()) == list(circuit.all_operations())

    changed = parameterize_circuit(circuit, opts, target_gatefamily=cirq.GateFamily(cirq.FSimGate))
    ops_changed = list(changed.all_operations())
    assert isinstance(ops_changed[0].gate, cirq.PhasedFSimGate)
    assert isinstance(ops_changed[1].gate, cirq.XPowGate)


# ---------------------------------------------------------------------------
# benchmark_2q_xeb_fidelities
# ---------------------------------------------------------------------------


def test_benchmark_2q_xeb_fidelities(xeb_setup):
    circs, sampled_df = xeb_setup
    out = benchmark_2q_xeb_fidelities(sampled_df, circs, cycle_depths=[1, 2, 3])
    assert isinstance(out, pd.DataFrame)
    assert set(['cycle_depth', 'fidelity', 'fidelity_variance', 'pair']).issubset(out.columns)
    assert sorted(out['cycle_depth']) == [1, 2, 3]
    assert np.all(np.isfinite(out['fidelity']))
    assert np.all(out['fidelity'] > 0.0)
    assert np.all(out['fidelity_variance'] >= 0.0)
    assert set(out['pair']) == set(sampled_df['pair'].unique())


def test_benchmark_2q_xeb_fidelities_default_depths(xeb_setup):
    circs, sampled_df = xeb_setup
    out = benchmark_2q_xeb_fidelities(sampled_df, circs)
    assert sorted(out['cycle_depth']) == [1, 2, 3, 4]


def test_benchmark_2q_xeb_fidelities_pair_i_grouping(xeb_setup):
    circs, sampled_df = xeb_setup
    tagged = sampled_df.copy()
    tagged['pair_i'] = 0
    tagged['layer_i'] = 1
    out = benchmark_2q_xeb_fidelities(tagged, circs, cycle_depths=[1, 2])
    assert {'layer_i', 'pair_i', 'cycle_depth'}.issubset(out.columns)
    assert set(out['layer_i']) == {1}
    assert set(out['pair_i']) == {0}
    assert sorted(out['cycle_depth']) == [1, 2]


def test_benchmark_2q_xeb_fidelities_with_pool(xeb_setup):
    circs, sampled_df = xeb_setup
    serial = benchmark_2q_xeb_fidelities(sampled_df, circs, cycle_depths=[1, 2, 3])
    with futures.ThreadPoolExecutor(max_workers=1) as pool:
        parallel = benchmark_2q_xeb_fidelities(sampled_df, circs, cycle_depths=[1, 2, 3], pool=pool)
    np.testing.assert_allclose(parallel['fidelity'].values, serial['fidelity'].values)


def test_benchmark_2q_xeb_fidelities_empty_cycle_depths_raises(xeb_setup):
    circs, sampled_df = xeb_setup
    with pytest.raises(ValueError, match='non-empty'):
        benchmark_2q_xeb_fidelities(sampled_df, circs, cycle_depths=[])


def test_benchmark_2q_xeb_fidelities_unknown_depth_raises(xeb_setup):
    circs, sampled_df = xeb_setup
    with pytest.raises(ValueError, match='not'):
        benchmark_2q_xeb_fidelities(sampled_df, circs, cycle_depths=[1, 99])


# ---------------------------------------------------------------------------
# characterization
# ---------------------------------------------------------------------------


def test_characterize_phased_fsim_parameters_with_xeb(xeb_setup, capsys):
    circs, sampled_df = xeb_setup
    options = _theta_only_options()
    parameterized_circuits = [parameterize_circuit(c, options) for c in circs]
    result = characterize_phased_fsim_parameters_with_xeb(
        sampled_df,
        parameterized_circuits,
        [1, 2, 3],
        options,
        xatol=1e-2,
        fatol=1e-2,
        verbose=True,
    )
    assert isinstance(result, XEBCharacterizationResult)
    assert set(result.final_params) == {PAIR}
    assert set(result.optimization_results) == {PAIR}
    theta = result.final_params[PAIR]['theta']
    assert np.isfinite(theta)
    assert abs(theta - (-np.pi / 4)) < 0.3
    assert 'cycle_depth' in result.fidelities_df.columns
    assert 'fidelity' in result.fidelities_df.columns
    assert len(result.fidelities_df) == 3
    assert result.fidelities_df['fidelity'].mean() > 0.8
    captured = capsys.readouterr()
    assert 'Simulating with' in captured.out
    assert 'Loss:' in captured.out


def test_characterize_by_pair_no_pool(xeb_setup, capsys):
    circs, sampled_df = xeb_setup
    options = _theta_only_options()
    parameterized_circuits = [parameterize_circuit(c, options) for c in circs]
    result = characterize_phased_fsim_parameters_with_xeb_by_pair(
        sampled_df,
        parameterized_circuits,
        [1, 2, 3],
        options,
        xatol=1e-2,
        fatol=1e-2,
    )
    assert isinstance(result, XEBCharacterizationResult)
    assert set(result.final_params) == {PAIR}
    assert 'pair' in result.fidelities_df.columns
    # verbose is force-disabled inside the closure.
    assert capsys.readouterr().out == ''


def test_characterize_by_pair_with_pool_multiple_pairs(xeb_setup):
    circs, sampled_df = xeb_setup
    options = _theta_only_options()
    parameterized_circuits = [parameterize_circuit(c, options) for c in circs]

    pair2 = (cirq.LineQubit(2), cirq.LineQubit(3))
    other = sampled_df.copy()
    other['pair'] = [pair2] * len(other)
    combined = pd.concat([sampled_df, other])

    with futures.ThreadPoolExecutor(max_workers=2) as pool:
        result = characterize_phased_fsim_parameters_with_xeb_by_pair(
            combined,
            parameterized_circuits,
            [1, 2, 3],
            options,
            xatol=1e-2,
            fatol=1e-2,
            pool=pool,
        )
    assert set(result.final_params) == {PAIR, pair2}
    assert set(result.optimization_results) == {PAIR, pair2}
    assert set(result.fidelities_df['pair']) == {PAIR, pair2}


# ---------------------------------------------------------------------------
# XEBCharacterizationResult / before_and_after_characterization
# ---------------------------------------------------------------------------


def test_characterization_result_is_frozen():
    result = XEBCharacterizationResult(
        optimization_results={}, final_params={}, fidelities_df=pd.DataFrame()
    )
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.final_params = {}


def test_before_and_after_characterization():
    depths = np.array([1, 2, 3, 4, 5])
    df_0 = pd.DataFrame(
        {
            'pair': [PAIR] * 5,
            'cycle_depth': depths,
            'fidelity': 0.9**depths,
            'fidelity_variance': [0.0] * 5,
        }
    )
    df_c = pd.DataFrame(
        {
            'pair': [PAIR] * 5,
            'cycle_depth': depths,
            'fidelity': 0.98**depths,
            'fidelity_variance': [0.0] * 5,
        }
    )
    final_params = {PAIR: {'theta': -0.7, 'zeta': 0.0}}
    char_result = XEBCharacterizationResult(
        optimization_results={PAIR: None}, final_params=final_params, fidelities_df=df_c
    )
    out = before_and_after_characterization(df_0, char_result)
    assert out.index.name == 'pair'
    assert list(out.index) == [PAIR]
    for col in ('a_0', 'layer_fid_0', 'a_c', 'layer_fid_c', 'characterized_angles', 'theta', 'zeta'):
        assert col in out.columns
    assert out['theta'].iloc[0] == -0.7
    assert out['zeta'].iloc[0] == 0.0
    assert out['characterized_angles'].iloc[0] == final_params[PAIR]
    assert out['layer_fid_0'].iloc[0] == pytest.approx(0.9, abs=1e-3)
    assert out['layer_fid_c'].iloc[0] == pytest.approx(0.98, abs=1e-3)
