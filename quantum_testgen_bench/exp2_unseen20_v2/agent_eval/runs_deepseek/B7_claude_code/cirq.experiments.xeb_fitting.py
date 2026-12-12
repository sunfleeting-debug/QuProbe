# Copyright 2024 The Cirq Developers
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Deterministic unit tests for `cirq.experiments.xeb_fitting`."""

from __future__ import annotations

import dataclasses
from concurrent import futures

import numpy as np
import pandas as pd
import pytest
import sympy

import cirq
import cirq.experiments.random_quantum_circuit_generation as rqcg
from cirq import ops
from cirq.experiments import xeb_fitting, xeb_sampling, xeb_simulation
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
    _CharacterizePhasedFsimParametersWithXebClosure,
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

Q0, Q1, Q2 = cirq.LineQubit.range(3)
PAIR = (Q0, Q1)

SINGLE_QUBIT_GATES = (cirq.X**0.5, cirq.Y**0.5, cirq.Z**0.5)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _random_circuit(seed: int, depth: int = 8, q0=Q0, q1=Q1) -> cirq.Circuit:
    """Deterministic two-qubit XEB-style circuit."""
    return cirq.Circuit(
        rqcg.random_rotations_between_two_qubit_circuit(
            q0=q0,
            q1=q1,
            depth=depth,
            two_qubit_op_factory=lambda a, b, _: cirq.SQRT_ISWAP(a, b),
            single_qubit_gates=SINGLE_QUBIT_GATES,
            seed=seed,
        )
    )


def _random_circuits(n: int = 2, depth: int = 8) -> list[cirq.Circuit]:
    return [_random_circuit(seed=s, depth=depth) for s in range(n)]


CYCLE_DEPTHS = [1, 2, 3]


def _sampled_df(n_circuits: int = 2, repetitions: int = 300, cycle_depths=CYCLE_DEPTHS):
    circuits = _random_circuits(n_circuits)
    sampler = cirq.Simulator(seed=1234)
    return xeb_sampling.sample_2q_xeb_circuits(
        sampler, circuits, cycle_depths, repetitions=repetitions, progress_bar=None
    )


def _small_sampled_df_for_bench(cycle_depths=(1, 2, 3)) -> tuple[pd.DataFrame, list[cirq.Circuit]]:
    """Build a small, deterministic `sampled_df` and matching circuit library."""
    circuits = _random_circuits(2, depth=8)
    sim_df = xeb_simulation.simulate_2q_xeb_circuits(circuits, cycle_depths)
    rows = []
    for circuit_i in range(len(circuits)):
        for depth in cycle_depths:
            rows.append(
                {
                    'circuit_i': circuit_i,
                    'cycle_depth': depth,
                    'pair': PAIR,
                    'sampled_probs': np.asarray(sim_df.loc[(circuit_i, depth), 'pure_probs']),
                }
            )
    df = pd.DataFrame(rows).set_index(['circuit_i', 'cycle_depth'])
    return df, circuits


# ---------------------------------------------------------------------------
# Symbol vocabulary and module surface
# ---------------------------------------------------------------------------


def test_symbols_are_distinct_sympy_symbols():
    syms = [THETA_SYMBOL, ZETA_SYMBOL, CHI_SYMBOL, GAMMA_SYMBOL, PHI_SYMBOL]
    assert all(isinstance(s, sympy.Symbol) for s in syms)
    assert [s.name for s in syms] == ['theta', 'zeta', 'chi', 'gamma', 'phi']
    assert len(set(syms)) == 5


def test_abstract_base_cannot_be_instantiated():
    with pytest.raises(TypeError):
        XEBCharacterizationOptions()  # type: ignore[abstract]


# ---------------------------------------------------------------------------
# _try_defaults_from_unitary
# ---------------------------------------------------------------------------


def test_try_defaults_from_unitary_recovers_phased_fsim_angles():
    gate = ops.PhasedFSimGate(theta=0.3, phi=0.2, chi=0.1, zeta=0.05, gamma=0.07)
    matrix_gate = cirq.MatrixGate(cirq.unitary(gate))
    defaults = _try_defaults_from_unitary(matrix_gate)
    assert defaults is not None
    assert defaults['theta_default'] == pytest.approx(0.3, abs=1e-6)
    assert defaults['phi_default'] == pytest.approx(0.2, abs=1e-6)
    assert defaults['chi_default'] == pytest.approx(0.1, abs=1e-6)
    assert defaults['zeta_default'] == pytest.approx(0.05, abs=1e-6)
    assert defaults['gamma_default'] == pytest.approx(0.07, abs=1e-6)


def test_try_defaults_from_unitary_identity_gate():
    defaults = _try_defaults_from_unitary(cirq.MatrixGate(np.eye(4)))
    assert defaults is not None
    for key in ['theta_default', 'phi_default', 'chi_default', 'zeta_default', 'gamma_default']:
        assert defaults[key] == pytest.approx(0.0, abs=1e-6)


def test_try_defaults_from_unitary_returns_none_for_non_unitary():
    class NoUnitary(cirq.Gate):
        def _num_qubits_(self):
            return 2

    assert _try_defaults_from_unitary(NoUnitary()) is None


def test_try_defaults_from_unitary_returns_none_for_random_unitary():
    rng = np.random.default_rng(42)
    random_u = cirq.testing.random_unitary(4, random_state=42)
    gate = cirq.MatrixGate(random_u)
    assert _try_defaults_from_unitary(gate) is None


# ---------------------------------------------------------------------------
# phased_fsim_angles_from_gate
# ---------------------------------------------------------------------------


def test_phased_fsim_angles_sqrt_iswap():
    defaults = phased_fsim_angles_from_gate(ops.SQRT_ISWAP)
    assert defaults['theta_default'] == pytest.approx(-np.pi / 4)
    assert defaults['zeta_default'] == 0.0
    assert defaults['chi_default'] == 0.0
    assert defaults['gamma_default'] == 0.0
    assert defaults['phi_default'] == 0.0


def test_phased_fsim_angles_sqrt_iswap_inv():
    defaults = phased_fsim_angles_from_gate(ops.SQRT_ISWAP_INV)
    assert defaults['theta_default'] == pytest.approx(np.pi / 4)
    assert defaults['phi_default'] == 0.0


def test_phased_fsim_angles_fsim_gate():
    gate = ops.FSimGate(theta=0.123, phi=0.456)
    defaults = phased_fsim_angles_from_gate(gate)
    assert defaults['theta_default'] == pytest.approx(0.123)
    assert defaults['phi_default'] == pytest.approx(0.456)
    assert defaults['zeta_default'] == 0.0


def test_phased_fsim_angles_phased_fsim_gate():
    gate = ops.PhasedFSimGate(theta=0.1, phi=0.2, chi=0.3, zeta=0.4, gamma=0.5)
    defaults = phased_fsim_angles_from_gate(gate)
    assert defaults == {
        'theta_default': pytest.approx(0.1),
        'zeta_default': pytest.approx(0.4),
        'chi_default': pytest.approx(0.3),
        'gamma_default': pytest.approx(0.5),
        'phi_default': pytest.approx(0.2),
    }


def test_phased_fsim_angles_from_iswap_unitary_fallback():
    """`cirq.ISWAP` is not an FSimGate but has a matching unitary."""
    defaults = phased_fsim_angles_from_gate(ops.ISWAP)
    assert defaults['theta_default'] == pytest.approx(-np.pi / 2)


def test_phased_fsim_angles_unknown_gate_raises():
    gate = cirq.MatrixGate(cirq.testing.random_unitary(4, random_state=7))
    with pytest.raises(ValueError, match='Unknown default angles'):
        phased_fsim_angles_from_gate(gate)


# ---------------------------------------------------------------------------
# XEBPhasedFSimCharacterizationOptions
# ---------------------------------------------------------------------------


def test_options_defaults_all_none():
    options = XEBPhasedFSimCharacterizationOptions()
    assert options.characterize_theta
    assert options.characterize_zeta
    assert options.characterize_chi
    assert options.characterize_gamma
    assert options.characterize_phi
    for name in ['theta', 'zeta', 'chi', 'gamma', 'phi']:
        assert getattr(options, f'{name}_default') is None


def test_options_is_frozen_dataclass():
    options = XEBPhasedFSimCharacterizationOptions()
    with pytest.raises(dataclasses.FrozenInstanceError):
        options.characterize_theta = False  # type: ignore[misc]


def test_options_iter_angles_order():
    options = SqrtISwapXEBOptions()
    it = list(options._iter_angles())
    assert len(it) == 5
    assert [sym for _, _, sym in it] == [
        THETA_SYMBOL,
        ZETA_SYMBOL,
        CHI_SYMBOL,
        GAMMA_SYMBOL,
        PHI_SYMBOL,
    ]


def test_options_iter_angles_for_characterization_filters():
    options = XEBPhasedFSimCharacterizationOptions(
        characterize_zeta=False, characterize_phi=False, theta_default=0.1, chi_default=0.2, gamma_default=0.3
    )
    syms = [sym for _, sym in options._iter_angles_for_characterization()]
    assert syms == [THETA_SYMBOL, CHI_SYMBOL, GAMMA_SYMBOL]


def test_defaults_set_all_set_returns_true():
    options = SqrtISwapXEBOptions()
    assert options.defaults_set() is True


def test_defaults_set_none_set_returns_false():
    options = XEBPhasedFSimCharacterizationOptions()
    assert options.defaults_set() is False


def test_defaults_set_partial_raises_with_missing_names():
    options = XEBPhasedFSimCharacterizationOptions(theta_default=0.1)
    with pytest.raises(ValueError, match=r"values for \['zeta', 'chi', 'gamma', 'phi'\]"):
        options.defaults_set()


def test_defaults_set_ignores_disabled_angles():
    # All characterize flags False => zero relevant defaults => False.
    options = XEBPhasedFSimCharacterizationOptions(
        characterize_theta=False,
        characterize_zeta=False,
        characterize_chi=False,
        characterize_gamma=False,
        characterize_phi=False,
    )
    assert options.defaults_set() is False


def test_get_initial_simplex_and_names_full():
    options = SqrtISwapXEBOptions()
    simplex, names = options.get_initial_simplex_and_names(initial_simplex_step_size=0.1)
    assert names == ['theta', 'zeta', 'chi', 'gamma', 'phi']
    assert simplex.shape == (6, 5)
    np.testing.assert_allclose(simplex[0], [-np.pi / 4, 0, 0, 0, 0])
    # Each subsequent row perturbs exactly one coordinate by the step size.
    for i in range(5):
        expected = simplex[0].copy()
        expected[i] += 0.1
        np.testing.assert_allclose(simplex[i + 1], expected)


def test_get_initial_simplex_custom_step_size():
    options = SqrtISwapXEBOptions()
    simplex, names = options.get_initial_simplex_and_names(initial_simplex_step_size=0.25)
    assert names == ['theta', 'zeta', 'chi', 'gamma', 'phi']
    np.testing.assert_allclose(simplex[1] - simplex[0], [0.25, 0, 0, 0, 0])


def test_get_initial_simplex_respects_characterize_flags():
    options = XEBPhasedFSimCharacterizationOptions(
        characterize_chi=False,
        theta_default=0.1,
        zeta_default=0.2,
        chi_default=0.3,
        gamma_default=0.4,
        phi_default=0.5,
    )
    simplex, names = options.get_initial_simplex_and_names()
    assert names == ['theta', 'zeta', 'gamma', 'phi']
    assert simplex.shape == (5, 4)
    np.testing.assert_allclose(simplex[0], [0.1, 0.2, 0.4, 0.5])


def test_get_initial_simplex_no_characterized_angles():
    options = XEBPhasedFSimCharacterizationOptions(
        characterize_theta=False,
        characterize_zeta=False,
        characterize_chi=False,
        characterize_gamma=False,
        characterize_phi=False,
    )
    simplex, names = options.get_initial_simplex_and_names()
    assert names == []
    assert simplex.shape == (1, 0)


def test_get_initial_simplex_missing_default_raises():
    options = XEBPhasedFSimCharacterizationOptions()
    with pytest.raises(ValueError, match='theta_default was not set'):
        options.get_initial_simplex_and_names()


def test_get_parameterized_gate_all_symbols():
    options = XEBPhasedFSimCharacterizationOptions()
    gate = options.get_parameterized_gate()
    assert isinstance(gate, ops.PhasedFSimGate)
    assert gate.theta is THETA_SYMBOL
    assert gate.zeta is ZETA_SYMBOL
    assert gate.chi is CHI_SYMBOL
    assert gate.gamma is GAMMA_SYMBOL
    assert gate.phi is PHI_SYMBOL


def test_get_parameterized_gate_mixes_symbols_and_defaults():
    options = XEBPhasedFSimCharacterizationOptions(
        characterize_chi=False, chi_default=0.3, theta_default=0.1
    )
    gate = options.get_parameterized_gate()
    assert gate.chi == 0.3
    assert gate.theta is THETA_SYMBOL


@pytest.mark.parametrize(
    'op,expected',
    [
        (ops.SQRT_ISWAP.on(Q0, Q1), True),
        (ops.SQRT_ISWAP_INV.on(Q0, Q1), True),
        (ops.ISWAP.on(Q0, Q1), True),
        (ops.PhasedFSimGate(theta=0.1).on(Q0, Q1), True),
        (ops.FSimGate(theta=0.1, phi=0.2).on(Q0, Q1), True),
        (cirq.X.on(Q0), False),
        (cirq.CZ.on(Q0, Q1), False),
    ],
)
def test_should_parameterize(op, expected):
    assert XEBPhasedFSimCharacterizationOptions.should_parameterize(op) is expected


def test_with_defaults_from_gate_keeps_characterize_flags():
    options = XEBPhasedFSimCharacterizationOptions(
        characterize_chi=False,
        theta_default=0.5,
        zeta_default=0.5,
        chi_default=0.5,
        gamma_default=0.5,
        phi_default=0.5,
    )
    new_options = options.with_defaults_from_gate(ops.SQRT_ISWAP)
    assert new_options.characterize_chi is False
    assert new_options.characterize_theta is True
    # defaults were replaced by gate-derived ones.
    assert new_options.theta_default == pytest.approx(-np.pi / 4)
    assert new_options.chi_default == 0.0


def test_with_defaults_from_gate_custom_func():
    called = {}

    def custom(gate):
        called['gate'] = gate
        return {
            'theta_default': 1.0,
            'zeta_default': 2.0,
            'chi_default': 3.0,
            'gamma_default': 4.0,
            'phi_default': 5.0,
        }

    options = XEBPhasedFSimCharacterizationOptions()
    new_options = options.with_defaults_from_gate(ops.SQRT_ISWAP, gate_to_angles_func=custom)
    assert called['gate'] is ops.SQRT_ISWAP
    assert new_options.theta_default == 1.0
    assert new_options.phi_default == 5.0


def test_sqrt_iswap_options_constructor():
    options = SqrtISwapXEBOptions()
    assert isinstance(options, XEBPhasedFSimCharacterizationOptions)
    assert options.theta_default == pytest.approx(-np.pi / 4)
    assert options.defaults_set() is True


def test_options_json_roundtrip():
    options = SqrtISwapXEBOptions()
    json_str = cirq.to_json(options)
    restored = cirq.read_json(json_text=json_str)
    assert isinstance(restored, XEBPhasedFSimCharacterizationOptions)
    assert restored == options


def test_options_json_dict_contents():
    options = SqrtISwapXEBOptions()
    d = options._json_dict_()
    assert d['characterize_theta'] is True
    assert d['theta_default'] == pytest.approx(-np.pi / 4)


# ---------------------------------------------------------------------------
# parameterize_circuit
# ---------------------------------------------------------------------------


def test_parameterize_circuit_parameterizes_phased_fsim_like_gates():
    circuit = cirq.Circuit(
        [cirq.X(Q0) ** 0.5, cirq.SQRT_ISWAP(Q0, Q1), cirq.Y(Q1) ** 0.5, cirq.SQRT_ISWAP(Q0, Q1)]
    )
    options = SqrtISwapXEBOptions()
    parameterized = parameterize_circuit(circuit, options)
    gates = [op.gate for m in parameterized.moments for op in m.operations]
    phased = [g for g in gates if isinstance(g, ops.PhasedFSimGate)]
    assert len(phased) == 2
    assert all(g.theta is THETA_SYMBOL for g in phased)
    # Single-qubit gates remain untouched.
    assert cirq.X(Q0) ** 0.5 in gates


def test_parameterize_circuit_preserves_qubits_and_moment_count():
    circuit = cirq.Circuit([cirq.SQRT_ISWAP(Q0, Q1), cirq.X(Q0)])
    parameterized = parameterize_circuit(circuit, SqrtISwapXEBOptions())
    assert parameterized.all_qubits() == circuit.all_qubits()
    assert len(parameterized.moments) == len(circuit.moments)


def test_parameterize_circuit_with_target_gatefamily():
    circuit = cirq.Circuit([cirq.X(Q0), cirq.Y(Q1)])
    options = SqrtISwapXEBOptions()
    gate_family = ops.GateFamily(cirq.X)
    parameterized = parameterize_circuit(circuit, options, target_gatefamily=gate_family)
    ops_list = list(parameterized.all_operations())
    assert len(ops_list) == 2
    assert isinstance(ops_list[0].gate, ops.PhasedFSimGate)
    assert ops_list[1].gate == cirq.Y


def test_parameterize_circuit_without_target_gatefamily_only_parameterizes_fsim_like():
    circuit = cirq.Circuit([cirq.X(Q0)])
    parameterized = parameterize_circuit(circuit, SqrtISwapXEBOptions())
    assert list(parameterized.all_operations()) == list(circuit.all_operations())


# ---------------------------------------------------------------------------
# benchmark_2q_xeb_fidelities
# ---------------------------------------------------------------------------


def test_benchmark_basic_schema_and_values():
    sampled_df, circuits = _small_sampled_df_for_bench()
    result = benchmark_2q_xeb_fidelities(sampled_df, circuits, CYCLE_DEPTHS)
    assert list(result.columns) == ['cycle_depth', 'fidelity', 'fidelity_variance', 'pair']
    assert list(result['cycle_depth']) == CYCLE_DEPTHS
    # Sampled probs equal the ideal probs => fidelity == 1 exactly.
    np.testing.assert_allclose(result['fidelity'].values, 1.0, atol=1e-9)
    assert (result['fidelity_variance'] >= 0).all()


def test_benchmark_default_cycle_depths_from_sampled_df():
    sampled_df, circuits = _small_sampled_df_for_bench()
    result = benchmark_2q_xeb_fidelities(sampled_df, circuits)
    assert list(result['cycle_depth']) == CYCLE_DEPTHS


def test_benchmark_subset_cycle_depths():
    sampled_df, circuits = _small_sampled_df_for_bench()
    result = benchmark_2q_xeb_fidelities(sampled_df, circuits, [1, 3])
    assert list(result['cycle_depth']) == [1, 3]


def test_benchmark_empty_cycle_depths_raises():
    sampled_df, circuits = _small_sampled_df_for_bench()
    with pytest.raises(ValueError, match='non-empty array_like'):
        benchmark_2q_xeb_fidelities(sampled_df, circuits, [])


def test_benchmark_cycle_depths_not_in_sampled_raises():
    sampled_df, circuits = _small_sampled_df_for_bench()
    with pytest.raises(ValueError, match='not.*available in `sampled_df`'):
        benchmark_2q_xeb_fidelities(sampled_df, circuits, [1, 99])


def test_benchmark_with_pair_i_columns():
    circuits = _random_circuits(2, depth=8)
    sim_df = xeb_simulation.simulate_2q_xeb_circuits(circuits, CYCLE_DEPTHS)
    rows = []
    pairs = [PAIR, (Q1, Q2)]
    for circuit_i in range(len(circuits)):
        for depth in CYCLE_DEPTHS:
            pure_probs = np.asarray(sim_df.loc[(circuit_i, depth), 'pure_probs'])
            for pair_i, pair in enumerate(pairs):
                rows.append(
                    {
                        'circuit_i': circuit_i,
                        'cycle_depth': depth,
                        'layer_i': circuit_i,
                        'pair_i': pair_i,
                        'pair': pair,
                        'sampled_probs': pure_probs,
                    }
                )
    sampled_df = pd.DataFrame(rows).set_index(['circuit_i', 'cycle_depth'])
    result = benchmark_2q_xeb_fidelities(sampled_df, circuits, CYCLE_DEPTHS)
    assert list(result.columns) == [
        'layer_i',
        'pair_i',
        'cycle_depth',
        'fidelity',
        'fidelity_variance',
        'pair',
    ]
    assert set(result['pair_i'].unique()) == {0, 1}
    np.testing.assert_allclose(result['fidelity'].values, 1.0, atol=1e-9)


def test_benchmark_with_param_resolver():
    circuits = _random_circuits(2, depth=8)
    options = SqrtISwapXEBOptions()
    parameterized = [parameterize_circuit(c, options) for c in circuits]
    sim_df = xeb_simulation.simulate_2q_xeb_circuits(
        circuits, CYCLE_DEPTHS, param_resolver={'theta': -np.pi / 4, 'zeta': 0, 'chi': 0, 'gamma': 0, 'phi': 0}
    )
    rows = []
    for circuit_i in range(len(circuits)):
        for depth in CYCLE_DEPTHS:
            rows.append(
                {
                    'circuit_i': circuit_i,
                    'cycle_depth': depth,
                    'pair': PAIR,
                    'sampled_probs': np.asarray(sim_df.loc[(circuit_i, depth), 'pure_probs']),
                }
            )
    sampled_df = pd.DataFrame(rows).set_index(['circuit_i', 'cycle_depth'])
    result = benchmark_2q_xeb_fidelities(
        sampled_df,
        parameterized,
        CYCLE_DEPTHS,
        param_resolver={'theta': -np.pi / 4, 'zeta': 0, 'chi': 0, 'gamma': 0, 'phi': 0},
    )
    np.testing.assert_allclose(result['fidelity'].values, 1.0, atol=1e-6)


def test_benchmark_with_thread_pool_matches_serial():
    sampled_df, circuits = _small_sampled_df_for_bench()
    serial = benchmark_2q_xeb_fidelities(sampled_df, circuits, CYCLE_DEPTHS)
    with futures.ThreadPoolExecutor(max_workers=2) as pool:
        parallel = benchmark_2q_xeb_fidelities(sampled_df, circuits, CYCLE_DEPTHS, pool=pool)
    pd.testing.assert_frame_equal(serial, parallel)


def test_benchmark_fidelity_below_one_with_noise():
    """With sampled (noisy) data, fidelity should be <= 1 and finite."""
    circuits = _random_circuits(1, depth=8)
    sampler = cirq.Simulator(seed=99)
    sampled_df = xeb_sampling.sample_2q_xeb_circuits(
        sampler, circuits, CYCLE_DEPTHS, repetitions=2000, progress_bar=None
    )
    result = benchmark_2q_xeb_fidelities(sampled_df, circuits, CYCLE_DEPTHS)
    assert np.isfinite(result['fidelity']).all()
    assert (result['fidelity_variance'] >= 0).all()


# ---------------------------------------------------------------------------
# characterize_phased_fsim_parameters_with_xeb
# ---------------------------------------------------------------------------


def test_characterize_single_pair_returns_result():
    sampled_df = _sampled_df()
    circuits = _random_circuits(2)
    result = characterize_phased_fsim_parameters_with_xeb(
        sampled_df, circuits, CYCLE_DEPTHS, SqrtISwapXEBOptions(), verbose=False
    )
    assert isinstance(result, XEBCharacterizationResult)
    assert set(result.final_params.keys()) == {PAIR}
    assert set(result.optimization_results.keys()) == {PAIR}
    assert set(result.final_params[PAIR].keys()) == {'theta', 'zeta', 'chi', 'gamma', 'phi'}
    assert list(result.fidelities_df.columns) == [
        'cycle_depth',
        'fidelity',
        'fidelity_variance',
        'pair',
    ]


def test_characterize_verbose_prints(capfd):
    sampled_df = _sampled_df(n_circuits=1, repetitions=100)
    circuits = _random_circuits(1)
    characterize_phased_fsim_parameters_with_xeb(
        sampled_df,
        circuits,
        CYCLE_DEPTHS,
        SqrtISwapXEBOptions(),
        verbose=True,
        xatol=1.0,
        fatol=1.0,
    )
    out = capfd.readouterr().out
    assert 'Simulating with' in out
    assert 'Loss:' in out


def test_characterize_recovers_near_identity_noise_free_parameters():
    """With sampled == pure probabilities, best-fit params match the gate defaults."""
    sampled_df, circuits = _small_sampled_df_for_bench()
    result = characterize_phased_fsim_parameters_with_xeb(
        sampled_df,
        circuits,
        CYCLE_DEPTHS,
        SqrtISwapXEBOptions(),
        verbose=False,
        xatol=1e-6,
        fatol=1e-9,
    )
    params = result.final_params[PAIR]
    assert params['theta'] == pytest.approx(-np.pi / 4, abs=0.2)
    assert abs(params['zeta']) < 0.2
    assert abs(params['chi']) < 0.2
    assert abs(params['gamma']) < 0.2
    assert abs(params['phi']) < 0.2


def test_characterize_by_pair_multiple_pairs():
    circuits = _random_circuits(2, depth=8)
    sim_df = xeb_simulation.simulate_2q_xeb_circuits(circuits, CYCLE_DEPTHS)
    rows = []
    pairs = [PAIR, (Q1, Q2)]
    for circuit_i in range(len(circuits)):
        for depth in CYCLE_DEPTHS:
            pure_probs = np.asarray(sim_df.loc[(circuit_i, depth), 'pure_probs'])
            for pair in pairs:
                rows.append(
                    {
                        'circuit_i': circuit_i,
                        'cycle_depth': depth,
                        'pair': pair,
                        'sampled_probs': pure_probs,
                    }
                )
    sampled_df = pd.DataFrame(rows).set_index(['circuit_i', 'cycle_depth'])
    result = characterize_phased_fsim_parameters_with_xeb_by_pair(
        sampled_df, circuits, CYCLE_DEPTHS, SqrtISwapXEBOptions(), xatol=1.0, fatol=1.0
    )
    assert set(result.final_params.keys()) == {PAIR, (Q1, Q2)}
    assert set(result.optimization_results.keys()) == {PAIR, (Q1, Q2)}
    assert len(result.fidelities_df) == len(CYCLE_DEPTHS) * len(pairs)


def test_characterize_by_pair_with_pool():
    sampled_df = _sampled_df(1, repetitions=100)
    circuits = _random_circuits(1)
    with futures.ThreadPoolExecutor(max_workers=2) as pool:
        result = characterize_phased_fsim_parameters_with_xeb_by_pair(
            sampled_df,
            circuits,
            CYCLE_DEPTHS,
            SqrtISwapXEBOptions(),
            pool=pool,
            xatol=1.0,
            fatol=1.0,
        )
    assert set(result.final_params.keys()) == {PAIR}


def test_closure_call_delegates():
    sampled_df = _sampled_df(1, repetitions=100)
    circuits = _random_circuits(1)
    closure = _CharacterizePhasedFsimParametersWithXebClosure(
        parameterized_circuits=circuits,
        cycle_depths=CYCLE_DEPTHS,
        options=SqrtISwapXEBOptions(),
        xatol=1.0,
        fatol=1.0,
    )
    result = closure(sampled_df)
    assert isinstance(result, XEBCharacterizationResult)
    assert set(result.final_params.keys()) == {PAIR}


def test_closure_is_frozen_dataclass():
    closure = _CharacterizePhasedFsimParametersWithXebClosure(
        parameterized_circuits=[], cycle_depths=[1], options=SqrtISwapXEBOptions()
    )
    with pytest.raises(dataclasses.FrozenInstanceError):
        closure.xatol = 1.0  # type: ignore[misc]


def test_characterization_result_is_frozen():
    result = XEBCharacterizationResult(
        optimization_results={}, final_params={}, fidelities_df=pd.DataFrame()
    )
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.final_params = {}  # type: ignore[misc]


# ---------------------------------------------------------------------------
# exponential_decay / _fit_exponential_decay
# ---------------------------------------------------------------------------


def test_exponential_decay_values():
    depths = np.array([0, 1, 2, 3])
    result = exponential_decay(depths, a=0.95, layer_fid=0.9)
    np.testing.assert_allclose(result, [0.95, 0.855, 0.7695, 0.69255], rtol=1e-12)


def test_exponential_decay_scalar_like_input():
    assert exponential_decay(np.array([0]), 2.0, 0.5) == pytest.approx([2.0])


def test_fit_exponential_decay_recovers_parameters():
    depths = np.arange(0, 8)
    a_true, fid_true = 0.97, 0.93
    fidelities = exponential_decay(depths, a_true, fid_true)
    a, layer_fid, a_std, layer_fid_std = _fit_exponential_decay(depths, fidelities)
    assert a == pytest.approx(a_true, abs=1e-4)
    assert layer_fid == pytest.approx(fid_true, abs=1e-4)
    assert a_std >= 0
    assert np.isfinite(layer_fid_std)


def test_fit_exponential_decay_insufficient_positives():
    result = _fit_exponential_decay(np.array([1, 2, 3]), np.array([0.0, -1.0, 0.5]))
    assert result == (0, 0, np.inf, np.inf)


def test_fit_exponential_decay_all_nonpositive():
    result = _fit_exponential_decay(np.array([1, 2, 3]), np.array([0.0, -1.0, -0.5]))
    assert result[0] == 0
    assert result[1] == 0
    assert result[2] == np.inf
    assert result[3] == np.inf


def test_fit_exponential_decay_single_positive_returns_sentinel():
    result = _fit_exponential_decay(np.array([1, 2]), np.array([0.5, -0.1]))
    assert result[2] == np.inf


# ---------------------------------------------------------------------------
# fit_exponential_decays
# ---------------------------------------------------------------------------


def test_fit_exponential_decays_single_pair():
    fid_df = pd.DataFrame(
        {
            'cycle_depth': [1, 2, 3, 4],
            'fidelity': [0.9, 0.81, 0.729, 0.6561],
            'pair': [PAIR] * 4,
        }
    )
    result = fit_exponential_decays(fid_df)
    assert result.index.names == ['pair']
    assert result.loc[PAIR, 'layer_fid'] == pytest.approx(0.9, abs=1e-6)
    assert result.loc[PAIR, 'a'] == pytest.approx(1.0, abs=1e-4)
    assert list(result.loc[PAIR, 'cycle_depths']) == [1, 2, 3, 4]
    assert set(result.columns) == {
        'a',
        'layer_fid',
        'cycle_depths',
        'fidelities',
        'a_std',
        'layer_fid_std',
    }


def test_fit_exponential_decays_multiple_pairs():
    fid_df = pd.DataFrame(
        {
            'cycle_depth': [1, 2, 3, 4] * 2,
            'fidelity': [0.9, 0.81, 0.729, 0.6561, 0.8, 0.64, 0.512, 0.4096],
            'pair': [PAIR] * 4 + [(Q1, Q2)] * 4,
        }
    )
    result = fit_exponential_decays(fid_df)
    assert set(result.index) == {PAIR, (Q1, Q2)}
    assert result.loc[PAIR, 'layer_fid'] == pytest.approx(0.9, abs=1e-6)
    assert result.loc[(Q1, Q2), 'layer_fid'] == pytest.approx(0.8, abs=1e-6)


def test_fit_exponential_decays_with_layer_i_uses_full_groupby():
    fid_df = pd.DataFrame(
        {
            'cycle_depth': [1, 2, 3, 4] * 2,
            'fidelity': [0.9, 0.81, 0.729, 0.6561, 0.8, 0.64, 0.512, 0.4096],
            'layer_i': [0, 0, 0, 0, 1, 1, 1, 1],
            'pair_i': [0, 0, 0, 0, 0, 0, 0, 0],
            'pair': [PAIR] * 8,
        }
    )
    result = fit_exponential_decays(fid_df)
    assert result.index.names == ['layer_i', 'pair_i', 'pair']
    assert len(result) == 2


def test_fit_exponential_decays_incorporates_fidelity_variance():
    base = {
        'cycle_depth': [1, 2, 3, 4],
        'fidelity': [0.9, 0.81, 0.729, 0.6561],
        'pair': [PAIR] * 4,
    }
    without_var = fit_exponential_decays(pd.DataFrame(base))
    with_var = fit_exponential_decays(pd.DataFrame({**base, 'fidelity_variance': [0.1] * 4}))
    # Adding variance increases the reported layer_fid_std.
    assert (
        with_var.loc[PAIR, 'layer_fid_std'] > without_var.loc[PAIR, 'layer_fid_std']
    )


# ---------------------------------------------------------------------------
# before_and_after_characterization
# ---------------------------------------------------------------------------


def test_before_and_after_characterization_columns_and_index():
    sampled_df, circuits = _small_sampled_df_for_bench()
    fid_df_0 = benchmark_2q_xeb_fidelities(sampled_df, circuits, CYCLE_DEPTHS)
    result = characterize_phased_fsim_parameters_with_xeb(
        sampled_df, circuits, CYCLE_DEPTHS, SqrtISwapXEBOptions(), verbose=False, xatol=1.0, fatol=1.0
    )
    joined = before_and_after_characterization(fid_df_0, result)
    assert joined.index.names == ['pair']
    for col in ['a_0', 'layer_fid_0', 'a_c', 'layer_fid_c', 'characterized_angles']:
        assert col in joined.columns
    for angle_name in ['theta', 'zeta', 'chi', 'gamma', 'phi']:
        assert angle_name in joined.columns
    assert joined.loc[PAIR, 'characterized_angles'] == result.final_params[PAIR]


def test_before_and_after_characterization_angle_columns_match_params():
    sampled_df, circuits = _small_sampled_df_for_bench()
    fid_df_0 = benchmark_2q_xeb_fidelities(sampled_df, circuits, CYCLE_DEPTHS)
    result = characterize_phased_fsim_parameters_with_xeb(
        sampled_df, circuits, CYCLE_DEPTHS, SqrtISwapXEBOptions(), verbose=False, xatol=1.0, fatol=1.0
    )
    joined = before_and_after_characterization(fid_df_0, result)
    for angle_name, value in result.final_params[PAIR].items():
        assert joined.loc[PAIR, angle_name] == pytest.approx(value)


# ---------------------------------------------------------------------------
# Integration smoke test
# ---------------------------------------------------------------------------


def test_full_pipeline_smoke():
    circuits = _random_circuits(2, depth=10)
    sampler = cirq.Simulator(seed=7)
    sampled_df = xeb_sampling.sample_2q_xeb_circuits(
        sampler, circuits, CYCLE_DEPTHS, repetitions=500, progress_bar=None
    )
    options = SqrtISwapXEBOptions()
    parameterized = [parameterize_circuit(c, options) for c in circuits]
    benchmark_df = benchmark_2q_xeb_fidelities(sampled_df, parameterized, CYCLE_DEPTHS)
    assert len(benchmark_df) == len(CYCLE_DEPTHS)
    characterized = characterize_phased_fsim_parameters_with_xeb(
        sampled_df, parameterized, CYCLE_DEPTHS, options, verbose=False, xatol=1.0, fatol=1.0
    )
    joined = before_and_after_characterization(benchmark_df, characterized)
    assert len(joined) == 1
    assert 'layer_fid_c' in joined.columns
