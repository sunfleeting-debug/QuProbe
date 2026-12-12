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

"""Deterministic unit tests for ``cirq.experiments.xeb_fitting``.

All symbols are imported from the installed ``cirq.experiments.xeb_fitting``
package (never from ``target_source_readonly``).
"""

from __future__ import annotations

import dataclasses
import types

import numpy as np
import pandas as pd
import pytest
import sympy

import cirq
from cirq.experiments import xeb_fitting as xf
from cirq.experiments.random_quantum_circuit_generation import (
    random_rotations_between_two_qubit_circuit,
)

Q0, Q1 = cirq.LineQubit.range(2)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _multindex(n_circuits: int, cycle_depths):
    return pd.MultiIndex.from_product(
        [range(n_circuits), list(cycle_depths)], names=['circuit_i', 'cycle_depth']
    )


def _make_sampled_and_simulated(
    n_circuits: int,
    cycle_depths,
    pure_probs_by_depth,
    *,
    sampled_probs_by_depth=None,
    with_pair_columns: bool = True,
):
    """Build a deterministic (sampled_df, simulated_df) pair for benchmarking."""
    index = _multindex(n_circuits, cycle_depths)

    def _probs(depth):
        return list(np.asarray(pure_probs_by_depth[depth], dtype=float))

    pure = [_probs(cd) for _, cd in index]

    if sampled_probs_by_depth is None:
        sampled = [list(p) for p in pure]
    else:
        sampled = [list(np.asarray(sampled_probs_by_depth[cd], dtype=float)) for _, cd in index]

    sampled_df = pd.DataFrame({'sampled_probs': sampled}, index=index)
    if with_pair_columns:
        sampled_df['pair'] = 'q0_q1'
        sampled_df['layer_i'] = 0
        sampled_df['pair_i'] = 0

    simulated_df = pd.DataFrame({'pure_probs': pure}, index=index.copy())
    return sampled_df, simulated_df


def _single_gate_circuits(gate, depths, length=None):
    length = length if length is not None else max(depths) + 2
    return [cirq.Circuit([gate.on(Q0, Q1)] * length) for _ in depths]


# ---------------------------------------------------------------------------
# Module level constants
# ---------------------------------------------------------------------------


def test_symbols_are_named_correctly():
    assert xf.THETA_SYMBOL == sympy.Symbol('theta')
    assert xf.ZETA_SYMBOL == sympy.Symbol('zeta')
    assert xf.CHI_SYMBOL == sympy.Symbol('chi')
    assert xf.GAMMA_SYMBOL == sympy.Symbol('gamma')
    assert xf.PHI_SYMBOL == sympy.Symbol('phi')


# ---------------------------------------------------------------------------
# _try_defaults_from_unitary / phased_fsim_angles_from_gate
# ---------------------------------------------------------------------------


def test_try_defaults_from_unitary_returns_none_for_non_unitary_gate():
    assert xf._try_defaults_from_unitary(cirq.MeasurementGate(1)) is None


def test_try_defaults_from_unitary_returns_none_for_non_phased_fsim():
    # CNOT cannot be written as a PhasedFSimGate.
    assert xf._try_defaults_from_unitary(cirq.CNOT) is None


def test_try_defaults_from_unitary_recovers_phased_fsim_angles():
    gate = cirq.PhasedFSimGate(theta=0.31, zeta=-0.22, chi=0.13, gamma=0.07, phi=-0.4)
    defaults = xf._try_defaults_from_unitary(gate)
    assert defaults is not None
    assert set(defaults) == {
        'theta_default',
        'zeta_default',
        'chi_default',
        'gamma_default',
        'phi_default',
    }
    for name, value in defaults.items():
        assert np.isclose(value, getattr(gate, name.replace('_default', '')), atol=1e-6)


def test_try_defaults_from_unitary_handles_zero_sin_theta():
    # theta = 0 -> sin(theta) == 0 exactly -> the chi branch defaults chi to zero.
    gate = cirq.PhasedFSimGate(theta=0.0, zeta=0.25, chi=0.9, gamma=0.1, phi=0.2)
    defaults = xf._try_defaults_from_unitary(gate)
    assert defaults is not None
    assert defaults['chi_default'] == 0.0
    assert np.isclose(defaults['zeta_default'], 0.25)


def test_try_defaults_from_unitary_handles_zero_cos_theta():
    # ISWAP has an exactly-zero cos(theta) block entry -> the zeta branch defaults to zero.
    defaults = xf._try_defaults_from_unitary(cirq.ISWAP)
    assert defaults is not None
    assert defaults['zeta_default'] == 0.0
    assert np.isclose(defaults['theta_default'], -np.pi / 2)


def test_try_defaults_from_unitary_identity():
    defaults = xf._try_defaults_from_unitary(cirq.IdentityGate(2))
    assert defaults is not None
    for value in defaults.values():
        assert np.isclose(value, 0.0)


def test_phased_fsim_angles_from_gate_sqrt_iswap():
    expected = {
        'theta_default': -np.pi / 4,
        'zeta_default': 0.0,
        'chi_default': 0.0,
        'gamma_default': 0.0,
        'phi_default': 0.0,
    }
    assert xf.phased_fsim_angles_from_gate(cirq.SQRT_ISWAP) == expected


def test_phased_fsim_angles_from_gate_sqrt_iswap_inv():
    angles = xf.phased_fsim_angles_from_gate(cirq.SQRT_ISWAP_INV)
    assert np.isclose(angles['theta_default'], np.pi / 4)
    assert angles['zeta_default'] == 0.0
    assert angles['chi_default'] == 0.0
    assert angles['gamma_default'] == 0.0
    assert angles['phi_default'] == 0.0


def test_phased_fsim_angles_from_gate_fsim():
    angles = xf.phased_fsim_angles_from_gate(cirq.FSimGate(theta=0.4, phi=-0.3))
    assert np.isclose(angles['theta_default'], 0.4)
    assert np.isclose(angles['phi_default'], -0.3)
    assert angles['zeta_default'] == 0.0
    assert angles['chi_default'] == 0.0
    assert angles['gamma_default'] == 0.0


def test_phased_fsim_angles_from_gate_phased_fsim():
    gate = cirq.PhasedFSimGate(theta=0.1, zeta=0.2, chi=-0.3, gamma=0.4, phi=-0.5)
    assert xf.phased_fsim_angles_from_gate(gate) == {
        'theta_default': gate.theta,
        'zeta_default': gate.zeta,
        'chi_default': gate.chi,
        'gamma_default': gate.gamma,
        'phi_default': gate.phi,
    }


def test_phased_fsim_angles_from_gate_phased_fsim_normalizes_angles():
    # PhasedFSimGate wraps gamma/phi, and the returned defaults reflect the wrapped values.
    gate = cirq.PhasedFSimGate(theta=1.0, zeta=2.0, chi=3.0, gamma=4.0, phi=5.0)
    angles = xf.phased_fsim_angles_from_gate(gate)
    assert np.isclose(angles['gamma_default'], 4.0 - 2 * np.pi)
    assert np.isclose(angles['phi_default'], 5.0 - 2 * np.pi)


def test_phased_fsim_angles_from_gate_via_unitary():
    # ISWAP is an ISwapPowGate, so it must be recovered from its unitary.
    angles = xf.phased_fsim_angles_from_gate(cirq.ISWAP)
    assert np.isclose(angles['theta_default'], -np.pi / 2)
    for name in ('zeta_default', 'chi_default', 'gamma_default', 'phi_default'):
        assert np.isclose(angles[name], 0.0, atol=1e-6)


def test_phased_fsim_angles_from_gate_unknown_raises():
    with pytest.raises(ValueError, match='Unknown default angles'):
        xf.phased_fsim_angles_from_gate(cirq.CNOT)


# ---------------------------------------------------------------------------
# XEBCharacterizationOptions / XEBPhasedFSimCharacterizationOptions
# ---------------------------------------------------------------------------


def test_abstract_base_cannot_be_instantiated():
    with pytest.raises(TypeError):
        xf.XEBCharacterizationOptions()  # type: ignore[abstract]


def test_options_is_frozen_dataclass():
    options = xf.XEBPhasedFSimCharacterizationOptions()
    assert dataclasses.is_dataclass(options)
    with pytest.raises(dataclasses.FrozenInstanceError):
        options.characterize_theta = False  # type: ignore[misc]


def test_options_defaults_are_none_and_all_characterized():
    options = xf.XEBPhasedFSimCharacterizationOptions()
    assert options.characterize_theta
    assert options.characterize_zeta
    assert options.characterize_chi
    assert options.characterize_gamma
    assert options.characterize_phi
    for symbol_name in ('theta', 'zeta', 'chi', 'gamma', 'phi'):
        assert getattr(options, f'{symbol_name}_default') is None


def test_iter_angles_order_and_content():
    options = xf.XEBPhasedFSimCharacterizationOptions(
        theta_default=0.1,
        zeta_default=0.2,
        chi_default=0.3,
        gamma_default=0.4,
        phi_default=0.5,
        characterize_chi=False,
    )
    angles = list(options._iter_angles())
    assert [s.name for _, _, s in angles] == ['theta', 'zeta', 'chi', 'gamma', 'phi']
    assert [d for _, d, _ in angles] == [0.1, 0.2, 0.3, 0.4, 0.5]
    characterized = list(options._iter_angles_for_characterization())
    assert [s.name for _, s in characterized] == ['theta', 'zeta', 'gamma', 'phi']
    assert [d for d, _ in characterized] == [0.1, 0.2, 0.4, 0.5]


def test_get_initial_simplex_and_names_standard():
    options = xf.XEBPhasedFSimCharacterizationOptions(
        theta_default=0.1,
        zeta_default=0.2,
        chi_default=0.3,
        gamma_default=0.4,
        phi_default=0.5,
    )
    simplex, names = options.get_initial_simplex_and_names(initial_simplex_step_size=0.25)
    assert names == ['theta', 'zeta', 'chi', 'gamma', 'phi']
    assert simplex.shape == (6, 5)
    np.testing.assert_allclose(simplex[0], [0.1, 0.2, 0.3, 0.4, 0.5])
    # Each following row perturbs exactly one parameter by the step size.
    for i in range(5):
        expected = simplex[0].copy()
        expected[i] += 0.25
        np.testing.assert_allclose(simplex[i + 1], expected)


def test_get_initial_simplex_respects_characterize_flags():
    options = xf.XEBPhasedFSimCharacterizationOptions(
        characterize_theta=False,
        characterize_zeta=True,
        characterize_chi=False,
        characterize_gamma=True,
        characterize_phi=False,
        zeta_default=0.2,
        gamma_default=0.4,
    )
    simplex, names = options.get_initial_simplex_and_names()
    assert names == ['zeta', 'gamma']
    assert simplex.shape == (3, 2)
    np.testing.assert_allclose(simplex, [[0.2, 0.4], [0.3, 0.4], [0.2, 0.5]], atol=1e-12)


def test_get_initial_simplex_default_step_size():
    options = xf.XEBPhasedFSimCharacterizationOptions(
        theta_default=0.0, zeta_default=0.0, chi_default=0.0, gamma_default=0.0, phi_default=0.0
    )
    assert xf.XEBPhasedFSimCharacterizationOptions.get_initial_simplex_and_names.__defaults__ == (
        0.1,
    )
    simplex, _ = options.get_initial_simplex_and_names()
    np.testing.assert_allclose(simplex[1] - simplex[0], [0.1, 0, 0, 0, 0])


def test_get_initial_simplex_missing_default_raises():
    options = xf.XEBPhasedFSimCharacterizationOptions(theta_default=0.1)
    with pytest.raises(ValueError, match='zeta_default was not set'):
        options.get_initial_simplex_and_names()


def test_get_initial_simplex_all_flags_false_gives_single_row():
    options = xf.XEBPhasedFSimCharacterizationOptions(
        characterize_theta=False,
        characterize_zeta=False,
        characterize_chi=False,
        characterize_gamma=False,
        characterize_phi=False,
    )
    simplex, names = options.get_initial_simplex_and_names()
    assert names == []
    assert simplex.shape == (1, 0)


def test_get_parameterized_gate_all_characterized():
    options = xf.XEBPhasedFSimCharacterizationOptions(
        theta_default=1, zeta_default=2, chi_default=3, gamma_default=4, phi_default=5
    )
    gate = options.get_parameterized_gate()
    assert gate == cirq.PhasedFSimGate(theta=sympy.Symbol('theta'), zeta=sympy.Symbol('zeta'), chi=sympy.Symbol('chi'), gamma=sympy.Symbol('gamma'), phi=sympy.Symbol('phi'))


def test_get_parameterized_gate_with_fixed_angles():
    options = xf.XEBPhasedFSimCharacterizationOptions(
        characterize_theta=True,
        characterize_zeta=False,
        characterize_chi=False,
        characterize_gamma=True,
        characterize_phi=False,
        theta_default=0.0,
        zeta_default=0.2,
        chi_default=0.3,
        gamma_default=0.4,
        phi_default=0.5,
    )
    gate = options.get_parameterized_gate()
    assert isinstance(gate, cirq.PhasedFSimGate)
    assert gate.theta == sympy.Symbol('theta')
    assert gate.gamma == sympy.Symbol('gamma')
    assert gate.zeta == 0.2
    assert gate.chi == 0.3
    assert gate.phi == 0.5


def test_get_parameterized_gate_missing_non_characterized_default_raises():
    options = xf.XEBPhasedFSimCharacterizationOptions(
        characterize_theta=True,
        characterize_zeta=False,
        characterize_chi=False,
        characterize_gamma=False,
        characterize_phi=False,
        theta_default=0.0,
    )
    with pytest.raises(TypeError):
        options.get_parameterized_gate()


@pytest.mark.parametrize(
    'op, expected',
    [
        (cirq.PhasedFSimGate(theta=0.1).on(Q0, Q1), True),
        (cirq.ISWAP.on(Q0, Q1), True),
        ((cirq.ISWAP ** 0.3).on(Q0, Q1), True),
        (cirq.FSimGate(theta=0.1, phi=0.2).on(Q0, Q1), True),
        (cirq.SQRT_ISWAP.on(Q0, Q1), True),
        (cirq.X(Q0), False),
        (cirq.CZ(Q0, Q1), False),
        (cirq.CNOT(Q0, Q1), False),
    ],
)
def test_should_parameterize(op, expected):
    assert xf.XEBPhasedFSimCharacterizationOptions.should_parameterize(op) is expected


def test_defaults_set_all_set():
    options = xf.XEBPhasedFSimCharacterizationOptions(
        theta_default=0.1,
        zeta_default=0.2,
        chi_default=0.3,
        gamma_default=0.4,
        phi_default=0.5,
    )
    assert options.defaults_set() is True


def test_defaults_set_none_set():
    options = xf.XEBPhasedFSimCharacterizationOptions()
    assert options.defaults_set() is False


def test_defaults_set_partial_raises():
    options = xf.XEBPhasedFSimCharacterizationOptions(theta_default=0.1, chi_default=0.3)
    with pytest.raises(ValueError, match='Some angles are set'):
        options.defaults_set()


def test_defaults_set_requires_every_angle_even_if_not_characterized():
    # `defaults_set` inspects all five angles, regardless of the characterize_* flags.
    options = xf.XEBPhasedFSimCharacterizationOptions(
        characterize_theta=True,
        characterize_zeta=False,
        characterize_chi=False,
        characterize_gamma=False,
        characterize_phi=False,
        theta_default=0.1,
    )
    with pytest.raises(ValueError, match='Some angles are set'):
        options.defaults_set()


def test_defaults_set_all_set_even_if_not_all_characterized():
    options = xf.XEBPhasedFSimCharacterizationOptions(
        characterize_theta=True,
        characterize_zeta=False,
        characterize_chi=False,
        characterize_gamma=False,
        characterize_phi=False,
        theta_default=0.1,
        zeta_default=0.2,
        chi_default=0.3,
        gamma_default=0.4,
        phi_default=0.5,
    )
    assert options.defaults_set() is True


def test_with_defaults_from_gate_preserves_characterize_flags():
    options = xf.XEBPhasedFSimCharacterizationOptions(
        characterize_theta=False,
        characterize_zeta=True,
        characterize_chi=False,
        characterize_gamma=True,
        characterize_phi=False,
    )
    updated = options.with_defaults_from_gate(cirq.SQRT_ISWAP)
    assert updated.characterize_theta is False
    assert updated.characterize_zeta is True
    assert updated.characterize_chi is False
    assert updated.characterize_gamma is True
    assert updated.characterize_phi is False
    assert np.isclose(updated.theta_default, -np.pi / 4)
    assert updated.zeta_default == 0.0
    assert updated.chi_default == 0.0
    assert updated.gamma_default == 0.0
    assert updated.phi_default == 0.0


def test_with_defaults_from_gate_custom_func():
    def custom(gate):
        return {
            'theta_default': 0.11,
            'zeta_default': 0.22,
            'chi_default': 0.33,
            'gamma_default': 0.44,
            'phi_default': 0.55,
        }

    options = xf.XEBPhasedFSimCharacterizationOptions()
    updated = options.with_defaults_from_gate(cirq.X, gate_to_angles_func=custom)
    assert updated.defaults_set()
    assert updated.theta_default == 0.11
    assert updated.phi_default == 0.55


def test_with_defaults_from_gate_does_not_mutate_original():
    options = xf.XEBPhasedFSimCharacterizationOptions()
    updated = options.with_defaults_from_gate(cirq.SQRT_ISWAP)
    assert updated is not options
    assert options.theta_default is None
    assert np.isclose(updated.theta_default, -np.pi / 4)


def test_sqrt_iswap_xeb_options():
    options = xf.SqrtISwapXEBOptions()
    assert isinstance(options, xf.XEBPhasedFSimCharacterizationOptions)
    assert np.isclose(options.theta_default, -np.pi / 4)
    assert options.zeta_default == 0.0
    assert options.chi_default == 0.0
    assert options.gamma_default == 0.0
    assert options.phi_default == 0.0


def test_sqrt_iswap_xeb_options_passthrough_kwargs():
    options = xf.SqrtISwapXEBOptions(characterize_zeta=False)
    assert options.characterize_zeta is False
    assert np.isclose(options.theta_default, -np.pi / 4)


def test_options_json_roundtrip():
    options = xf.XEBPhasedFSimCharacterizationOptions(
        characterize_chi=False, theta_default=0.1, zeta_default=0.2, gamma_default=0.4
    )
    json_str = cirq.to_json(options)
    restored = cirq.read_json(json_text=json_str)
    assert restored == options


# ---------------------------------------------------------------------------
# parameterize_circuit
# ---------------------------------------------------------------------------


def test_parameterize_circuit_replaces_phased_fsim_gates():
    options = xf.XEBPhasedFSimCharacterizationOptions(
        theta_default=0.0, zeta_default=0.0, chi_default=0.0, gamma_default=0.0, phi_default=0.0
    )
    circuit = cirq.Circuit(
        [
            cirq.PhasedFSimGate(theta=0.5).on(Q0, Q1),
            cirq.X(Q0),
            cirq.FSimGate(theta=0.1, phi=0.2).on(Q0, Q1),
        ]
    )
    parameterized = xf.parameterize_circuit(circuit, options)
    gates = [op.gate for op in parameterized.all_operations()]
    assert isinstance(gates[0], cirq.PhasedFSimGate)
    assert gates[0].theta == sympy.Symbol('theta')
    assert isinstance(gates[1], cirq.XPowGate)
    assert isinstance(gates[2], cirq.PhasedFSimGate)
    # qubits and moment structure are preserved
    assert parameterized.all_qubits() == circuit.all_qubits()
    assert len(parameterized.moments) == len(circuit.moments)
    for original, new in zip(circuit.all_operations(), parameterized.all_operations()):
        assert original.qubits == new.qubits


def test_parameterize_circuit_preserves_non_target_operations_identity():
    options = xf.XEBPhasedFSimCharacterizationOptions(
        theta_default=0.0, zeta_default=0.0, chi_default=0.0, gamma_default=0.0, phi_default=0.0
    )
    circuit = cirq.Circuit([cirq.Y(Q1), cirq.CZ(Q0, Q1)])
    parameterized = xf.parameterize_circuit(circuit, options)
    ops = list(parameterized.all_operations())
    assert ops[0] == cirq.Y(Q1)
    assert ops[1] == cirq.CZ(Q0, Q1)


def test_parameterize_circuit_with_target_gatefamily():
    options = xf.XEBPhasedFSimCharacterizationOptions(
        theta_default=0.0, zeta_default=0.0, chi_default=0.0, gamma_default=0.0, phi_default=0.0
    )
    circuit = cirq.Circuit([cirq.CZ(Q0, Q1), cirq.PhasedFSimGate(theta=0.3).on(Q0, Q1)])
    gate_family = cirq.GateFamily(cirq.CZPowGate)
    parameterized = xf.parameterize_circuit(circuit, options, target_gatefamily=gate_family)
    ops = list(parameterized.all_operations())
    # CZ is only replaced because of the target gate family.
    assert isinstance(ops[0].gate, cirq.PhasedFSimGate)
    assert ops[0].gate.theta == sympy.Symbol('theta')
    assert isinstance(ops[1].gate, cirq.PhasedFSimGate)
    assert ops[1].gate.theta == sympy.Symbol('theta')


def test_parameterize_circuit_resolves_parameters():
    options = xf.XEBPhasedFSimCharacterizationOptions(
        theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5
    )
    circuit = cirq.Circuit([cirq.PhasedFSimGate(theta=0.5).on(Q0, Q1)])
    parameterized = xf.parameterize_circuit(circuit, options)
    resolved = cirq.resolve_parameters(
        parameterized, {'theta': 0.9, 'zeta': 0.2, 'chi': 0.3, 'gamma': 0.4, 'phi': 0.5}
    )
    gate = list(resolved.all_operations())[0].gate
    assert isinstance(gate, cirq.PhasedFSimGate)
    assert np.isclose(gate.theta, 0.9)


# ---------------------------------------------------------------------------
# benchmark_2q_xeb_fidelities
# ---------------------------------------------------------------------------


def test_benchmark_rejects_empty_cycle_depths():
    sampled_df, _ = _make_sampled_and_simulated(1, [1, 2], {1: [0.5, 0.2, 0.2, 0.1], 2: [0.4] * 4})
    with pytest.raises(ValueError, match='non-empty array_like'):
        xf.benchmark_2q_xeb_fidelities(sampled_df, [], cycle_depths=[])


def test_benchmark_rejects_unknown_cycle_depths(monkeypatch):
    sampled_df, _ = _make_sampled_and_simulated(1, [1, 2], {1: [0.5, 0.2, 0.2, 0.1], 2: [0.4] * 4})
    with pytest.raises(ValueError, match='not.*available in `sampled_df`'):
        xf.benchmark_2q_xeb_fidelities(sampled_df, [], cycle_depths=[1, 5])


def test_benchmark_default_uses_sampled_cycle_depths(monkeypatch):
    pure = {1: [0.5, 0.2, 0.2, 0.1], 2: [0.4, 0.3, 0.2, 0.1], 3: [0.7, 0.1, 0.1, 0.1]}
    sampled_df, simulated_df = _make_sampled_and_simulated(2, [1, 2, 3], pure)
    captured = {}

    def fake_simulate(circuits, cycle_depths, param_resolver=None, pool=None):
        captured['cycle_depths'] = list(cycle_depths)
        captured['param_resolver'] = param_resolver
        captured['pool'] = pool
        return simulated_df

    monkeypatch.setattr(xf, 'simulate_2q_xeb_circuits', fake_simulate)
    result = xf.benchmark_2q_xeb_fidelities(sampled_df, ['circuit'])

    assert captured['cycle_depths'] == [1, 2, 3]
    assert captured['param_resolver'] is None
    assert set(result.columns) >= {
        'cycle_depth',
        'fidelity',
        'fidelity_variance',
        'pair',
    }
    assert list(result['cycle_depth']) == [1, 2, 3]
    # sampled_probs == pure_probs, so the estimator returns exactly 1.
    np.testing.assert_allclose(result['fidelity'].values, 1.0, atol=1e-12)
    assert (result['fidelity_variance'].values >= 0).all()


def test_benchmark_matches_hand_computed_estimator(monkeypatch):
    pure = {1: [0.6, 0.2, 0.15, 0.05], 2: [0.4, 0.3, 0.2, 0.1]}
    sampled = {1: [0.5, 0.25, 0.2, 0.05], 2: [0.1, 0.2, 0.3, 0.4]}
    sampled_df, simulated_df = _make_sampled_and_simulated(
        2, [1, 2], pure, sampled_probs_by_depth=sampled
    )
    monkeypatch.setattr(
        xf, 'simulate_2q_xeb_circuits', lambda *a, **k: simulated_df
    )
    result = xf.benchmark_2q_xeb_fidelities(sampled_df, [])

    D = 4
    for depth in (1, 2):
        p = np.asarray(pure[depth])
        s = np.asarray(sampled[depth])
        e_u = np.sum(p**2)
        u_u = np.sum(p) / D
        m_u = np.sum(p * s)
        var_m_u = np.sum(p**3 * (1 - p))
        x = e_u - u_u
        y = m_u - u_u
        # two circuits contribute identically
        expected_fid = (2 * x * y) / (2 * x**2)
        expected_var = (2 * var_m_u * x**2) / (2 * x**2) ** 2
        row = result[result['cycle_depth'] == depth].iloc[0]
        assert np.isclose(row['fidelity'], expected_fid)
        assert np.isclose(row['fidelity_variance'], expected_var)


def test_benchmark_forwards_param_resolver_and_pool(monkeypatch):
    pure = {1: [0.6, 0.2, 0.15, 0.05]}
    sampled_df, simulated_df = _make_sampled_and_simulated(1, [1], pure)
    captured = {}
    pool = object()

    def fake_simulate(circuits, cycle_depths, param_resolver=None, pool=None):
        captured['param_resolver'] = param_resolver
        captured['pool'] = pool
        return simulated_df

    monkeypatch.setattr(xf, 'simulate_2q_xeb_circuits', fake_simulate)
    xf.benchmark_2q_xeb_fidelities(
        sampled_df, [], cycle_depths=[1], param_resolver={'theta': 0.1}, pool=pool
    )
    assert captured['param_resolver'] == {'theta': 0.1}
    assert captured['pool'] is pool


def test_benchmark_subsets_cycle_depths(monkeypatch):
    pure = {1: [0.6, 0.2, 0.15, 0.05], 2: [0.4, 0.3, 0.2, 0.1], 3: [0.7, 0.1, 0.1, 0.1]}
    sampled_df, simulated_df = _make_sampled_and_simulated(1, [1, 2, 3], pure)

    def fake_simulate(circuits, cycle_depths, param_resolver=None, pool=None):
        return simulated_df.loc[(slice(None), list(cycle_depths)), :]

    monkeypatch.setattr(xf, 'simulate_2q_xeb_circuits', fake_simulate)
    result = xf.benchmark_2q_xeb_fidelities(sampled_df, [], cycle_depths=[1, 3])
    assert list(result['cycle_depth']) == [1, 3]


def test_benchmark_without_pair_columns_groups_by_cycle_depth_only(monkeypatch):
    pure = {1: [0.6, 0.2, 0.15, 0.05], 2: [0.4, 0.3, 0.2, 0.1]}
    sampled_df, simulated_df = _make_sampled_and_simulated(
        2, [1, 2], pure, with_pair_columns=False
    )
    monkeypatch.setattr(xf, 'simulate_2q_xeb_circuits', lambda *a, **k: simulated_df)
    result = xf.benchmark_2q_xeb_fidelities(sampled_df, [])
    assert 'pair_i' not in result.columns
    assert list(result['cycle_depth']) == [1, 2]
    np.testing.assert_allclose(result['fidelity'].values, 1.0, atol=1e-12)


def test_benchmark_multiple_pairs_are_kept_separate(monkeypatch):
    pure = {1: [0.6, 0.2, 0.15, 0.05]}
    sampled_df, simulated_df = _make_sampled_and_simulated(1, [1], pure)
    sampled_df['pair'] = 'q0_q1'
    second = sampled_df.copy()
    second['pair'] = 'q2_q3'
    second['pair_i'] = 1
    combined = pd.concat([sampled_df, second])
    combined.index = pd.MultiIndex.from_arrays(
        [combined.index.get_level_values('circuit_i'), combined.index.get_level_values('cycle_depth')],
        names=['circuit_i', 'cycle_depth'],
    )
    sim = pd.concat([simulated_df, simulated_df])
    sim.index = combined.index
    monkeypatch.setattr(xf, 'simulate_2q_xeb_circuits', lambda *a, **k: sim)
    result = xf.benchmark_2q_xeb_fidelities(combined, [])
    assert set(result['pair']) == {'q0_q1', 'q2_q3'}
    assert len(result) == 2


def test_benchmark_conflicting_pair_in_group_raises(monkeypatch):
    pure = {1: [0.6, 0.2, 0.15, 0.05]}
    sampled_df, simulated_df = _make_sampled_and_simulated(1, [1], pure)
    sampled_df['pair'] = 'q0_q1'
    second = sampled_df.copy()
    second['pair'] = 'q2_q3'
    combined = pd.concat([sampled_df, second])
    combined.index = pd.MultiIndex.from_arrays(
        [combined.index.get_level_values('circuit_i'), combined.index.get_level_values('cycle_depth')],
        names=['circuit_i', 'cycle_depth'],
    )
    sim = pd.concat([simulated_df, simulated_df])
    sim.index = combined.index
    monkeypatch.setattr(xf, 'simulate_2q_xeb_circuits', lambda *a, **k: sim)
    with pytest.raises(AssertionError, match='multiple'):
        xf.benchmark_2q_xeb_fidelities(combined, [])


def test_benchmark_accepts_numpy_cycle_depths(monkeypatch):
    pure = {1: [0.6, 0.2, 0.15, 0.05], 2: [0.4, 0.3, 0.2, 0.1], 3: [0.7, 0.1, 0.1, 0.1]}
    sampled_df, simulated_df = _make_sampled_and_simulated(1, [1, 2, 3], pure)
    requested = []

    def fake_simulate(circuits, cycle_depths, param_resolver=None, pool=None):
        requested.append(list(cycle_depths))
        return simulated_df.loc[(slice(None), list(cycle_depths)), :]

    monkeypatch.setattr(xf, 'simulate_2q_xeb_circuits', fake_simulate)
    result = xf.benchmark_2q_xeb_fidelities(sampled_df, [], cycle_depths=np.array([1, 3]))
    assert requested == [[1, 3]]
    assert list(result['cycle_depth']) == [1, 3]


def test_simulate_2q_xeb_circuits_truncates_to_cycle_depths():
    circuit = random_rotations_between_two_qubit_circuit(
        Q0,
        Q1,
        depth=3,
        two_qubit_op_factory=lambda a, b, prng: cirq.PhasedFSimGate(theta=-np.pi / 4).on(a, b),
        seed=3,
    )
    cycle_depths = [1, 2, 3]
    simulated = xf.simulate_2q_xeb_circuits([circuit], cycle_depths)

    assert simulated.index.names == ['circuit_i', 'cycle_depth']
    assert list(simulated.index.get_level_values('cycle_depth')) == cycle_depths
    for cd in cycle_depths:
        probs = np.asarray(simulated.loc[(0, cd), 'pure_probs'], dtype=float)
        assert probs.shape == (4,)
        assert np.all(probs >= 0)
        assert np.isclose(probs.sum(), 1.0)
        # Each cycle in this circuit family is two moments, plus the leading layer.
        expected = np.abs(circuit[: 2 * cd + 1].final_state_vector(qubit_order=[Q0, Q1])) ** 2
        np.testing.assert_allclose(probs, expected, atol=1e-8)

    # Simulation is deterministic and each requested depth is independent.
    again = xf.simulate_2q_xeb_circuits([circuit], cycle_depths)
    pd.testing.assert_frame_equal(simulated, again)


def test_benchmark_with_real_simulation():
    """Integration test using the real circuit simulator (no monkeypatching)."""
    cycle_depths = [1, 2, 3]
    gate = cirq.PhasedFSimGate(theta=-np.pi / 4)
    circuits = [
        random_rotations_between_two_qubit_circuit(
            Q0,
            Q1,
            depth=max(cycle_depths) + 2,
            two_qubit_op_factory=lambda a, b, prng: gate.on(a, b),
            seed=100 + i,
        )
        for i in range(2)
    ]
    simulated_df = xf.simulate_2q_xeb_circuits(circuits, cycle_depths)
    index = pd.MultiIndex.from_product([range(2), cycle_depths], names=['circuit_i', 'cycle_depth'])
    rng = np.random.default_rng(1234)
    sampled_probs = []
    for circuit_i, cd in index:
        p = np.asarray(simulated_df.loc[(circuit_i, cd), 'pure_probs'])
        p = p / p.sum()
        counts = rng.multinomial(2000, p)
        sampled_probs.append(list(counts / counts.sum()))
    sampled_df = pd.DataFrame({'sampled_probs': sampled_probs}, index=index)
    sampled_df['pair'] = 'q0_q1'
    sampled_df['layer_i'] = 0
    sampled_df['pair_i'] = 0

    result = xf.benchmark_2q_xeb_fidelities(sampled_df, circuits)
    assert list(result['cycle_depth']) == cycle_depths
    assert np.all(np.isfinite(result['fidelity'].values))
    # Fidelity should be near 1 for noiseless data sampled many times.
    assert np.all(result['fidelity'].values > 0.8)
    assert np.all(result['fidelity_variance'].values >= 0)


# ---------------------------------------------------------------------------
# exponential decay fitting
# ---------------------------------------------------------------------------


def test_exponential_decay_values():
    depths = np.array([0, 1, 2, 3])
    np.testing.assert_allclose(xf.exponential_decay(depths, 0.9, 0.5), [0.9, 0.45, 0.225, 0.1125])


def test_exponential_decay_scalar_input():
    assert np.isclose(xf.exponential_decay(0, 0.7, 0.9), 0.7)


@pytest.mark.parametrize('fidelities', [[0.0, 0.0], [-0.5, 0.2], [0.0]])
def test_fit_exponential_decay_one_or_fewer_positives(fidelities):
    depths = np.arange(len(fidelities))
    a, layer_fid, a_std, layer_fid_std = xf._fit_exponential_decay(depths, fidelities)
    assert (a, layer_fid) == (0, 0)
    assert a_std == np.inf
    assert layer_fid_std == np.inf


def test_fit_exponential_decay_perfect_data():
    true_a, true_layer_fid = 0.95, 0.9
    depths = np.arange(1, 8)
    fidelities = xf.exponential_decay(depths, true_a, true_layer_fid)
    a, layer_fid, a_std, layer_fid_std = xf._fit_exponential_decay(depths, fidelities)
    assert np.isclose(a, true_a, atol=1e-3)
    assert np.isclose(layer_fid, true_layer_fid, atol=1e-3)
    assert a_std >= 0
    assert layer_fid_std >= 0


def test_fit_exponential_decay_accepts_lists():
    # fidelities = 0.8**depth => a == 1, layer_fid == 0.8.
    a, layer_fid, _, _ = xf._fit_exponential_decay([1, 2, 3], [0.8, 0.64, 0.512])
    assert np.isclose(a, 1.0, atol=1e-4)
    assert np.isclose(layer_fid, 0.8, atol=1e-4)


def _fidelity_df(include_variance=True, include_indices=False):
    rows = []
    for layer_i, pair_i, pair, a, layer_fid in [
        (0, 0, 'q0_q1', 0.95, 0.9),
        (0, 1, 'q2_q3', 0.9, 0.8),
    ]:
        for cd in [1, 2, 3, 4, 5]:
            fidelity = a * layer_fid**cd
            row = {
                'pair': pair,
                'cycle_depth': cd,
                'fidelity': fidelity,
            }
            if include_variance:
                row['fidelity_variance'] = 1e-6
            if include_indices:
                row['layer_i'] = layer_i
                row['pair_i'] = pair_i
            rows.append(row)
    return pd.DataFrame(rows)


def test_fit_exponential_decays_by_pair():
    df = _fidelity_df()
    result = xf.fit_exponential_decays(df)
    assert isinstance(result, pd.DataFrame)
    assert set(result.columns) == {
        'a',
        'layer_fid',
        'cycle_depths',
        'fidelities',
        'a_std',
        'layer_fid_std',
    }
    assert list(result.index) == ['q0_q1', 'q2_q3']
    assert np.isclose(result.loc['q0_q1', 'a'], 0.95, atol=1e-2)
    assert np.isclose(result.loc['q0_q1', 'layer_fid'], 0.9, atol=1e-2)
    assert np.isclose(result.loc['q2_q3', 'layer_fid'], 0.8, atol=1e-2)
    np.testing.assert_allclose(result.loc['q0_q1', 'cycle_depths'], [1, 2, 3, 4, 5])
    # layer_fid_std combines the fit uncertainty with the reported fidelity variance.
    _, _, _, raw_layer_fid_std = xf._fit_exponential_decay(
        np.array([1, 2, 3, 4, 5]), 0.95 * 0.9 ** np.array([1, 2, 3, 4, 5])
    )
    expected = np.sqrt(raw_layer_fid_std**2 + 1e-6)
    np.testing.assert_allclose(
        np.asarray(result.loc['q0_q1', 'layer_fid_std'], dtype=float), expected
    )


def test_fit_exponential_decays_without_variance_column():
    df = _fidelity_df(include_variance=False)
    result = xf.fit_exponential_decays(df)
    layer_fid_std = np.asarray(result.loc['q0_q1', 'layer_fid_std'], dtype=float)
    _, _, _, raw_layer_fid_std = xf._fit_exponential_decay(
        np.array([1, 2, 3, 4, 5]), 0.95 * 0.9 ** np.array([1, 2, 3, 4, 5])
    )
    np.testing.assert_allclose(layer_fid_std, raw_layer_fid_std)


def test_fit_exponential_decays_with_layer_and_pair_indices():
    df = _fidelity_df(include_indices=True)
    result = xf.fit_exponential_decays(df)
    assert result.index.names == ['layer_i', 'pair_i', 'pair']
    assert len(result) == 2
    assert set(result.index.get_level_values('pair')) == {'q0_q1', 'q2_q3'}


def test_fit_exponential_decays_no_positive_fidelity():
    df = _fidelity_df()
    df['fidelity'] = 0.0
    result = xf.fit_exponential_decays(df)
    assert (result['a'] == 0).all()
    assert (result['layer_fid'] == 0).all()
    assert all(np.all(np.isinf(np.asarray(v, dtype=float))) for v in result['layer_fid_std'])


def test_fit_exponential_decays_negative_fidelities_still_fit():
    df = _fidelity_df()
    df.loc[df.index[:2], 'fidelity'] = -0.1
    result = xf.fit_exponential_decays(df)
    assert np.isfinite(result.loc['q0_q1', 'layer_fid'])


# ---------------------------------------------------------------------------
# characterization
# ---------------------------------------------------------------------------


def _quadratic_options(target, characterize=('theta', 'zeta', 'chi', 'gamma', 'phi')):
    defaults = {name: target.get(name, 0.0) for name in ('theta', 'zeta', 'chi', 'gamma', 'phi')}
    kwargs = {f'{name}_default': defaults[name] for name in defaults}
    for name in ('theta', 'zeta', 'chi', 'gamma', 'phi'):
        kwargs[f'characterize_{name}'] = name in characterize
    return xf.XEBPhasedFSimCharacterizationOptions(**kwargs)


def _quadratic_benchmark(target):
    """Deterministic stand-in for benchmark_2q_xeb_fidelities with a known optimum."""

    def fake(sampled_df, circuits, cycle_depths=None, param_resolver=None, pool=None):
        names = list(param_resolver)
        angles = np.array([param_resolver[name] for name in names], dtype=float)
        target_arr = np.array([target[name] for name in names], dtype=float)
        fidelity = 1.0 - float(np.sum((angles - target_arr) ** 2))
        depths = (
            list(cycle_depths)
            if cycle_depths is not None
            else sorted(sampled_df.index.get_level_values('cycle_depth').unique())
        )
        return pd.DataFrame({'cycle_depth': depths, 'fidelity': [fidelity] * len(depths)})

    return fake


def _char_sampled_df(pair='q0_q1'):
    index = pd.MultiIndex.from_product([[0], [1, 2]], names=['circuit_i', 'cycle_depth'])
    return pd.DataFrame({'pair': [pair] * 2, 'sampled_probs': [[0.25] * 4] * 2}, index=index)


def test_characterize_phased_fsim_parameters_with_xeb(monkeypatch):
    target = {'theta': 0.3, 'zeta': -0.2, 'chi': 0.1, 'gamma': 0.05, 'phi': -0.15}
    options = _quadratic_options(target)
    monkeypatch.setattr(xf, 'benchmark_2q_xeb_fidelities', _quadratic_benchmark(target))

    result = xf.characterize_phased_fsim_parameters_with_xeb(
        _char_sampled_df(), ['circuit'], [1, 2], options, verbose=False
    )

    assert isinstance(result, xf.XEBCharacterizationResult)
    assert list(result.optimization_results) == ['q0_q1']
    assert list(result.final_params) == ['q0_q1']
    fitted = result.final_params['q0_q1']
    assert set(fitted) == {'theta', 'zeta', 'chi', 'gamma', 'phi'}
    for name, value in target.items():
        assert np.isclose(fitted[name], value, atol=1e-3)
    assert set(result.fidelities_df.columns) >= {'cycle_depth', 'fidelity'}
    assert len(result.fidelities_df) == 2


def test_characterize_only_some_angles(monkeypatch):
    target = {'theta': 0.3, 'zeta': -0.2, 'chi': 0.1, 'gamma': 0.05, 'phi': -0.15}
    options = _quadratic_options(target, characterize=('theta', 'gamma'))
    seen_resolvers = []

    def fake(sampled_df, circuits, cycle_depths=None, param_resolver=None, pool=None):
        seen_resolvers.append(dict(param_resolver))
        return pd.DataFrame({'cycle_depth': [1], 'fidelity': [0.5]})

    monkeypatch.setattr(xf, 'benchmark_2q_xeb_fidelities', fake)
    result = xf.characterize_phased_fsim_parameters_with_xeb(
        _char_sampled_df(), [], [1], options, verbose=False
    )
    assert set(result.final_params['q0_q1']) == {'theta', 'gamma'}
    for resolver in seen_resolvers:
        assert set(resolver) == {'theta', 'gamma'}


def test_characterize_verbose_prints(monkeypatch, capsys):
    target = {'theta': 0.3, 'zeta': -0.2, 'chi': 0.1, 'gamma': 0.05, 'phi': -0.15}
    options = _quadratic_options(target, characterize=('theta',))
    monkeypatch.setattr(xf, 'benchmark_2q_xeb_fidelities', _quadratic_benchmark(target))
    xf.characterize_phased_fsim_parameters_with_xeb(
        _char_sampled_df(), [], [1], options, verbose=True, xatol=1e-6, fatol=1e-6
    )
    captured = capsys.readouterr()
    assert 'Simulating with' in captured.out
    assert 'theta' in captured.out
    assert 'Loss:' in captured.out


def test_characterize_forwards_pool(monkeypatch):
    target = {'theta': 0.3, 'zeta': -0.2, 'chi': 0.1, 'gamma': 0.05, 'phi': -0.15}
    options = _quadratic_options(target, characterize=('theta',))
    pools = []
    sentinel = object()

    def fake(sampled_df, circuits, cycle_depths=None, param_resolver=None, pool=None):
        pools.append(pool)
        return pd.DataFrame({'cycle_depth': [1], 'fidelity': [0.5]})

    monkeypatch.setattr(xf, 'benchmark_2q_xeb_fidelities', fake)
    xf.characterize_phased_fsim_parameters_with_xeb(
        _char_sampled_df(), [], [1], options, verbose=False, pool=sentinel
    )
    assert pools
    # Every objective evaluation forwards the pool; the final (best-parameter)
    # benchmarking call intentionally does not.
    assert all(p is sentinel for p in pools[:-1])
    assert pools[-1] is None


def test_characterize_result_is_frozen():
    result = xf.XEBCharacterizationResult(
        optimization_results={}, final_params={}, fidelities_df=pd.DataFrame()
    )
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.final_params = {}  # type: ignore[misc]


def test_characterize_by_pair_runs_each_pair(monkeypatch):
    target = {'theta': 0.3, 'zeta': -0.2, 'chi': 0.1, 'gamma': 0.05, 'phi': -0.15}
    options = _quadratic_options(target, characterize=('theta',))

    index = pd.MultiIndex.from_product([[0, 1], [1, 2]], names=['circuit_i', 'cycle_depth'])
    sampled_df = pd.DataFrame(
        {'pair': ['q0_q1', 'q0_q1', 'q2_q3', 'q2_q3'], 'sampled_probs': [[0.25] * 4] * 4},
        index=index,
    )

    def fake(sampled_df, circuits, cycle_depths=None, param_resolver=None, pool=None):
        return pd.DataFrame({'cycle_depth': [1], 'fidelity': [0.5]})

    monkeypatch.setattr(xf, 'benchmark_2q_xeb_fidelities', fake)
    result = xf.characterize_phased_fsim_parameters_with_xeb_by_pair(
        sampled_df, [], [1], options
    )
    assert set(result.final_params) == {'q0_q1', 'q2_q3'}
    assert set(result.optimization_results) == {'q0_q1', 'q2_q3'}
    assert len(result.fidelities_df) == 2


def test_characterize_by_pair_uses_pool(monkeypatch):
    target = {'theta': 0.3, 'zeta': -0.2, 'chi': 0.1, 'gamma': 0.05, 'phi': -0.15}
    options = _quadratic_options(target, characterize=('theta',))
    index = pd.MultiIndex.from_product([[0, 1], [1]], names=['circuit_i', 'cycle_depth'])
    sampled_df = pd.DataFrame(
        {'pair': ['q0_q1', 'q2_q3'], 'sampled_probs': [[0.25] * 4] * 2}, index=index
    )

    class FakePool:
        def __init__(self):
            self.calls = 0

        def map(self, func, items):
            self.calls += 1
            return [func(item) for item in items]

    monkeypatch.setattr(
        xf,
        'benchmark_2q_xeb_fidelities',
        lambda *a, **k: pd.DataFrame({'cycle_depth': [1], 'fidelity': [0.5]}),
    )
    pool = FakePool()
    result = xf.characterize_phased_fsim_parameters_with_xeb_by_pair(
        sampled_df, [], [1], options, pool=pool
    )
    assert pool.calls == 1
    assert set(result.final_params) == {'q0_q1', 'q2_q3'}


def test_closure_calls_characterize_serially(monkeypatch):
    target = {'theta': 0.3, 'zeta': -0.2, 'chi': 0.1, 'gamma': 0.05, 'phi': -0.15}
    options = _quadratic_options(target, characterize=('theta',))
    captured = {}

    def fake_characterize(**kwargs):
        captured.update(kwargs)
        return xf.XEBCharacterizationResult({}, {}, pd.DataFrame())

    monkeypatch.setattr(xf, 'characterize_phased_fsim_parameters_with_xeb', fake_characterize)
    closure = xf._CharacterizePhasedFsimParametersWithXebClosure(
        parameterized_circuits=[],
        cycle_depths=[1],
        options=options,
        initial_simplex_step_size=0.2,
        xatol=1e-4,
        fatol=1e-5,
    )
    result = closure(_char_sampled_df())
    assert isinstance(result, xf.XEBCharacterizationResult)
    assert captured['verbose'] is False
    assert captured['pool'] is None
    assert captured['initial_simplex_step_size'] == 0.2
    assert captured['xatol'] == 1e-4
    assert captured['fatol'] == 1e-5
    assert captured['options'] is options


# ---------------------------------------------------------------------------
# before_and_after_characterization
# ---------------------------------------------------------------------------


def test_before_and_after_characterization():
    fidelities_df_0 = _fidelity_df()
    final_params = {
        'q0_q1': {'theta': 0.1, 'zeta': 0.2},
        'q2_q3': {'theta': 0.3, 'zeta': 0.4},
    }
    characterization_result = xf.XEBCharacterizationResult(
        optimization_results={},
        final_params=final_params,
        fidelities_df=fidelities_df_0,
    )
    result = xf.before_and_after_characterization(fidelities_df_0, characterization_result)
    assert result.index.name == 'pair'
    for column in ('a_0', 'layer_fid_0', 'a_c', 'layer_fid_c'):
        assert column in result.columns
    assert 'characterized_angles' in result.columns
    assert 'theta' in result.columns
    assert 'zeta' in result.columns
    assert result.loc['q0_q1', 'theta'] == 0.1
    assert result.loc['q2_q3', 'theta'] == 0.3
    assert result.loc['q0_q1', 'characterized_angles'] == {'theta': 0.1, 'zeta': 0.2}


def test_before_and_after_characterization_uses_only_characterized_angles():
    fidelities_df_0 = _fidelity_df()
    final_params = {'q0_q1': {'theta': 0.1}, 'q2_q3': {'theta': 0.3}}
    characterization_result = xf.XEBCharacterizationResult(
        optimization_results={}, final_params=final_params, fidelities_df=fidelities_df_0
    )
    result = xf.before_and_after_characterization(fidelities_df_0, characterization_result)
    assert 'theta' in result.columns
    assert 'zeta' not in result.columns


def test_before_and_after_characterization_joins_distinct_frames():
    fidelities_df_0 = _fidelity_df()
    fidelities_df_c = _fidelity_df().copy()
    fidelities_df_c['fidelity'] = fidelities_df_c['fidelity'] * 0.5
    final_params = {'q0_q1': {'theta': 0.1}, 'q2_q3': {'theta': 0.3}}
    characterization_result = xf.XEBCharacterizationResult(
        optimization_results={}, final_params=final_params, fidelities_df=fidelities_df_c
    )
    result = xf.before_and_after_characterization(fidelities_df_0, characterization_result)
    assert result.index.name == 'pair'
    for pair in ('q0_q1', 'q2_q3'):
        before = np.asarray(result.loc[pair, 'fidelities_0'], dtype=float)
        after = np.asarray(result.loc[pair, 'fidelities_c'], dtype=float)
        np.testing.assert_allclose(after, before * 0.5)
        # Scaling every fidelity by a constant preserves the fitted layer fidelity.
        np.testing.assert_allclose(
            np.asarray(result.loc[pair, 'layer_fid_c'], dtype=float),
            np.asarray(result.loc[pair, 'layer_fid_0'], dtype=float),
            rtol=1e-6,
        )


# ---------------------------------------------------------------------------
# Real end-to-end characterization (no mocking of the optimizer or simulator)
# ---------------------------------------------------------------------------


def test_real_characterization_end_to_end():
    cycle_depths = [1, 2, 3]
    true_gate = cirq.PhasedFSimGate(theta=-np.pi / 4, zeta=0.05)
    circuits = [
        random_rotations_between_two_qubit_circuit(
            Q0,
            Q1,
            depth=max(cycle_depths) + 2,
            two_qubit_op_factory=lambda a, b, prng: true_gate.on(a, b),
            seed=7 + i,
        )
        for i in range(2)
    ]
    simulated_df = xf.simulate_2q_xeb_circuits(circuits, cycle_depths)
    index = pd.MultiIndex.from_product([range(2), cycle_depths], names=['circuit_i', 'cycle_depth'])
    rng = np.random.default_rng(11)
    sampled_probs = []
    for circuit_i, cd in index:
        p = np.asarray(simulated_df.loc[(circuit_i, cd), 'pure_probs'])
        p = p / p.sum()
        counts = rng.multinomial(4000, p)
        sampled_probs.append(list(counts / counts.sum()))
    sampled_df = pd.DataFrame({'sampled_probs': sampled_probs}, index=index)
    sampled_df['pair'] = 'q0_q1'
    sampled_df['layer_i'] = 0
    sampled_df['pair_i'] = 0

    options = xf.XEBPhasedFSimCharacterizationOptions(
        characterize_theta=True,
        characterize_zeta=True,
        characterize_chi=False,
        characterize_gamma=False,
        characterize_phi=False,
        theta_default=-0.6,
        zeta_default=0.0,
        chi_default=0.0,
        gamma_default=0.0,
        phi_default=0.0,
    )
    parameterized_circuits = [xf.parameterize_circuit(c, options) for c in circuits]

    result = xf.characterize_phased_fsim_parameters_with_xeb(
        sampled_df, parameterized_circuits, cycle_depths, options, verbose=False, xatol=1e-3, fatol=1e-4
    )

    assert isinstance(result, xf.XEBCharacterizationResult)
    assert set(result.final_params) == {'q0_q1'}
    fitted = result.final_params['q0_q1']
    assert set(fitted) == {'theta', 'zeta'}
    assert all(np.isfinite(v) for v in fitted.values())
    # The optimizer starts at -0.6 and the true value is -pi/4 ~ -0.785, so a
    # successful fit must have moved towards the true value.
    assert abs(fitted['theta'] - (-np.pi / 4)) < abs(-0.6 - (-np.pi / 4))

    assert list(result.fidelities_df['cycle_depth']) == cycle_depths
    assert np.all(np.isfinite(result.fidelities_df['fidelity'].values))
    # The produced fidelities frame can be fed straight into the decay fitter.
    decay = xf.fit_exponential_decays(result.fidelities_df)
    assert len(decay) == 1
    assert np.isfinite(decay.iloc[0]['layer_fid'])
