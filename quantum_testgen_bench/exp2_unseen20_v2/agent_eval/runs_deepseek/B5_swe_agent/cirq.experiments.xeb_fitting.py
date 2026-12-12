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

import numpy as np
import pandas as pd
import pytest
import sympy

import cirq
import cirq.experiments.xeb_fitting as xeb_fitting
from cirq import ops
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
from cirq.experiments.xeb_sampling import sample_2q_xeb_circuits


# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------

Q0, Q1 = cirq.LineQubit.range(2)
PAIR = (Q0, Q1)


def _make_sampled_df(seed: int = 0, repetitions: int = 2000, n_circuits: int = 3):
    """Build a small deterministic sampled_df using the simulator."""
    circuits = [cirq.Circuit([ops.SQRT_ISWAP(Q0, Q1)] * 7) for _ in range(n_circuits)]
    cycle_depths = [1, 2, 3]
    np.random.seed(seed)
    sampled_df = sample_2q_xeb_circuits(
        cirq.Simulator(),
        circuits,
        cycle_depths,
        repetitions=repetitions,
        progress_bar=None,
    )
    return sampled_df, circuits, cycle_depths


@pytest.fixture(scope="module")
def sampled_setup():
    return _make_sampled_df()


# ---------------------------------------------------------------------------
# Symbol constants
# ---------------------------------------------------------------------------


def test_symbols_are_sympy_symbols():
    for sym, name in [
        (THETA_SYMBOL, "theta"),
        (ZETA_SYMBOL, "zeta"),
        (CHI_SYMBOL, "chi"),
        (GAMMA_SYMBOL, "gamma"),
        (PHI_SYMBOL, "phi"),
    ]:
        assert isinstance(sym, sympy.Symbol)
        assert sym.name == name


# ---------------------------------------------------------------------------
# phased_fsim_angles_from_gate
# ---------------------------------------------------------------------------


def test_phased_fsim_angles_from_sqrt_iswap():
    angles = phased_fsim_angles_from_gate(ops.SQRT_ISWAP)
    assert angles["theta_default"] == pytest.approx(-np.pi / 4)
    assert angles["zeta_default"] == 0.0
    assert angles["chi_default"] == 0.0
    assert angles["gamma_default"] == 0.0
    assert angles["phi_default"] == 0.0


def test_phased_fsim_angles_from_sqrt_iswap_inv():
    angles = phased_fsim_angles_from_gate(ops.SQRT_ISWAP_INV)
    assert angles["theta_default"] == pytest.approx(np.pi / 4)
    assert angles["zeta_default"] == 0.0
    assert angles["chi_default"] == 0.0
    assert angles["gamma_default"] == 0.0
    assert angles["phi_default"] == 0.0


def test_phased_fsim_angles_from_fsim_gate():
    gate = ops.FSimGate(theta=0.1, phi=0.2)
    angles = phased_fsim_angles_from_gate(gate)
    assert angles["theta_default"] == pytest.approx(0.1)
    assert angles["phi_default"] == pytest.approx(0.2)
    assert angles["zeta_default"] == 0.0
    assert angles["chi_default"] == 0.0
    assert angles["gamma_default"] == 0.0


def test_phased_fsim_angles_from_phased_fsim_gate():
    gate = ops.PhasedFSimGate(theta=0.1, phi=0.2, chi=0.3, zeta=0.4, gamma=0.5)
    angles = phased_fsim_angles_from_gate(gate)
    assert angles["theta_default"] == pytest.approx(0.1)
    assert angles["phi_default"] == pytest.approx(0.2)
    assert angles["chi_default"] == pytest.approx(0.3)
    assert angles["zeta_default"] == pytest.approx(0.4)
    assert angles["gamma_default"] == pytest.approx(0.5)


def test_phased_fsim_angles_from_iswap_via_unitary():
    # ISWAP is not one of the special-cased gates, so it goes through the unitary path.
    angles = phased_fsim_angles_from_gate(ops.ISWAP)
    assert angles["theta_default"] == pytest.approx(-np.pi / 2)
    assert angles["phi_default"] == pytest.approx(0.0)
    assert angles["zeta_default"] == pytest.approx(0.0)
    assert angles["chi_default"] == pytest.approx(0.0)
    assert angles["gamma_default"] == pytest.approx(0.0)


def test_phased_fsim_angles_unknown_gate_raises():
    with pytest.raises(ValueError, match="Unknown default angles"):
        phased_fsim_angles_from_gate(ops.X)


# ---------------------------------------------------------------------------
# _try_defaults_from_unitary
# ---------------------------------------------------------------------------


def test_try_defaults_from_unitary_no_unitary_returns_none():
    class NoUnitary(cirq.Gate):
        def num_qubits(self) -> int:
            return 2

    assert _try_defaults_from_unitary(NoUnitary()) is None


def test_try_defaults_from_unitary_roundtrip_phased_fsim():
    gate = ops.PhasedFSimGate(theta=0.1, phi=0.2, chi=0.3, zeta=0.4, gamma=0.5)
    angles = _try_defaults_from_unitary(gate)
    assert angles is not None
    assert angles["theta_default"] == pytest.approx(0.1)
    assert angles["phi_default"] == pytest.approx(0.2)
    assert angles["chi_default"] == pytest.approx(0.3)
    assert angles["zeta_default"] == pytest.approx(0.4)
    assert angles["gamma_default"] == pytest.approx(0.5)


def test_try_defaults_from_unitary_identity():
    angles = _try_defaults_from_unitary(ops.MatrixGate(np.eye(4, dtype=complex)))
    assert angles is not None
    for key in ("theta_default", "phi_default", "chi_default", "zeta_default", "gamma_default"):
        assert angles[key] == pytest.approx(0.0)


def test_try_defaults_from_unitary_not_representable_returns_none():
    u = np.eye(4, dtype=complex)
    u[0, 1] = 0.5
    u[1, 0] = 0.5
    q, _ = np.linalg.qr(u)
    assert _try_defaults_from_unitary(ops.MatrixGate(q)) is None


# ---------------------------------------------------------------------------
# XEBCharacterizationOptions abstract base
# ---------------------------------------------------------------------------


def test_abstract_options_cannot_be_instantiated():
    with pytest.raises(TypeError):
        XEBCharacterizationOptions()  # type: ignore[abstract]


# ---------------------------------------------------------------------------
# XEBPhasedFSimCharacterizationOptions
# ---------------------------------------------------------------------------


def test_options_defaults_are_all_true_and_none():
    options = XEBPhasedFSimCharacterizationOptions()
    assert options.characterize_theta
    assert options.characterize_zeta
    assert options.characterize_chi
    assert options.characterize_gamma
    assert options.characterize_phi
    assert options.theta_default is None
    assert options.zeta_default is None
    assert options.chi_default is None
    assert options.gamma_default is None
    assert options.phi_default is None


def test_options_is_frozen_dataclass():
    options = XEBPhasedFSimCharacterizationOptions()
    with pytest.raises(Exception):
        options.characterize_theta = False  # type: ignore[misc]


def test_iter_angles_order_and_content():
    options = XEBPhasedFSimCharacterizationOptions(
        theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5
    )
    angles = list(options._iter_angles())
    assert [a[2] for a in angles] == [
        THETA_SYMBOL,
        ZETA_SYMBOL,
        CHI_SYMBOL,
        GAMMA_SYMBOL,
        PHI_SYMBOL,
    ]
    assert [a[1] for a in angles] == [0.1, 0.2, 0.3, 0.4, 0.5]
    assert all(a[0] for a in angles)


def test_iter_angles_for_characterization_filters():
    options = XEBPhasedFSimCharacterizationOptions(
        characterize_theta=True,
        characterize_zeta=False,
        characterize_chi=True,
        characterize_gamma=False,
        characterize_phi=True,
        theta_default=0.1,
        zeta_default=0.2,
        chi_default=0.3,
        gamma_default=0.4,
        phi_default=0.5,
    )
    result = list(options._iter_angles_for_characterization())
    assert [r[1] for r in result] == [THETA_SYMBOL, CHI_SYMBOL, PHI_SYMBOL]
    assert [r[0] for r in result] == [0.1, 0.3, 0.5]


def test_get_initial_simplex_and_names_full():
    options = XEBPhasedFSimCharacterizationOptions(
        theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5
    )
    simplex, names = options.get_initial_simplex_and_names(initial_simplex_step_size=0.1)
    assert names == ["theta", "zeta", "chi", "gamma", "phi"]
    assert simplex.shape == (6, 5)
    np.testing.assert_allclose(simplex[0], [0.1, 0.2, 0.3, 0.4, 0.5])
    # Each subsequent row is x0 + step * e_i
    for i in range(5):
        expected = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
        expected[i] += 0.1
        np.testing.assert_allclose(simplex[i + 1], expected)


def test_get_initial_simplex_custom_step_size():
    options = XEBPhasedFSimCharacterizationOptions(
        characterize_theta=True,
        characterize_zeta=False,
        characterize_chi=False,
        characterize_gamma=False,
        characterize_phi=False,
        theta_default=0.0,
        zeta_default=0.0,
        chi_default=0.0,
        gamma_default=0.0,
        phi_default=0.0,
    )
    simplex, names = options.get_initial_simplex_and_names(initial_simplex_step_size=0.25)
    assert names == ["theta"]
    assert simplex.shape == (2, 1)
    np.testing.assert_allclose(simplex, [[0.0], [0.25]])


def test_get_initial_simplex_missing_default_raises():
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True)
    with pytest.raises(ValueError, match="theta_default was not set"):
        options.get_initial_simplex_and_names()


def test_get_parameterized_gate_all_symbols():
    options = XEBPhasedFSimCharacterizationOptions()
    gate = options.get_parameterized_gate()
    assert isinstance(gate, ops.PhasedFSimGate)
    assert gate.theta == THETA_SYMBOL
    assert gate.zeta == ZETA_SYMBOL
    assert gate.chi == CHI_SYMBOL
    assert gate.gamma == GAMMA_SYMBOL
    assert gate.phi == PHI_SYMBOL


def test_get_parameterized_gate_mixed():
    options = XEBPhasedFSimCharacterizationOptions(
        characterize_theta=True,
        characterize_zeta=False,
        characterize_chi=False,
        characterize_gamma=False,
        characterize_phi=False,
        theta_default=0.0,
        zeta_default=0.1,
        chi_default=0.2,
        gamma_default=0.3,
        phi_default=0.4,
    )
    gate = options.get_parameterized_gate()
    assert gate.theta == THETA_SYMBOL
    assert gate.zeta == 0.1
    assert gate.chi == 0.2
    assert gate.gamma == 0.3
    assert gate.phi == 0.4


@pytest.mark.parametrize(
    "gate,expected",
    [
        (ops.PhasedFSimGate(theta=0.1), True),
        (ops.ISwapPowGate(), True),
        (ops.FSimGate(theta=0.1, phi=0.2), True),
        (ops.X, False),
        (ops.CZ, False),
        (ops.SQRT_ISWAP, False),
    ],
)
def test_should_parameterize(gate, expected):
    op = gate.on(Q0, Q1) if gate.num_qubits() == 2 else gate.on(Q0)
    assert XEBPhasedFSimCharacterizationOptions.should_parameterize(op) is expected


def test_defaults_set_all_none():
    options = XEBPhasedFSimCharacterizationOptions()
    assert options.defaults_set() is False


def test_defaults_set_all_set():
    options = XEBPhasedFSimCharacterizationOptions(
        theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5
    )
    assert options.defaults_set() is True


def test_defaults_set_partial_raises():
    options = XEBPhasedFSimCharacterizationOptions(theta_default=0.1)
    with pytest.raises(ValueError, match="Some angles are set"):
        options.defaults_set()


def test_defaults_set_ignores_unset_uncharacterized():
    # Only theta is characterized and it is set -> True even though others are None.
    options = XEBPhasedFSimCharacterizationOptions(
        characterize_theta=True,
        characterize_zeta=False,
        characterize_chi=False,
        characterize_gamma=False,
        characterize_phi=False,
        theta_default=0.1,
    )
    assert options.defaults_set() is True


def test_with_defaults_from_gate():
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=False)
    new_options = options.with_defaults_from_gate(ops.SQRT_ISWAP)
    assert new_options.characterize_theta is False
    assert new_options.characterize_zeta is True
    assert new_options.theta_default == pytest.approx(-np.pi / 4)
    assert new_options.zeta_default == 0.0
    # Original is unchanged.
    assert options.theta_default is None


def test_with_defaults_from_gate_custom_func():
    def fake_func(gate):
        return {
            "theta_default": 1.0,
            "zeta_default": 2.0,
            "chi_default": 3.0,
            "gamma_default": 4.0,
            "phi_default": 5.0,
        }

    options = XEBPhasedFSimCharacterizationOptions()
    new_options = options.with_defaults_from_gate(ops.X, gate_to_angles_func=fake_func)
    assert new_options.theta_default == 1.0
    assert new_options.phi_default == 5.0


def test_json_dict_roundtrip():
    options = SqrtISwapXEBOptions()
    json_dict = options._json_dict_()
    assert json_dict["characterize_theta"] is True
    assert json_dict["theta_default"] == pytest.approx(-np.pi / 4)
    restored = cirq.read_json(json_text=cirq.to_json(options))
    assert restored == options


# ---------------------------------------------------------------------------
# SqrtISwapXEBOptions
# ---------------------------------------------------------------------------


def test_sqrt_iswap_options_defaults():
    options = SqrtISwapXEBOptions()
    assert isinstance(options, XEBPhasedFSimCharacterizationOptions)
    assert options.theta_default == pytest.approx(-np.pi / 4)
    assert options.zeta_default == 0.0
    assert options.chi_default == 0.0
    assert options.gamma_default == 0.0
    assert options.phi_default == 0.0
    assert options.defaults_set() is True


def test_sqrt_iswap_options_kwargs():
    options = SqrtISwapXEBOptions(characterize_theta=False)
    assert options.characterize_theta is False
    assert options.theta_default == pytest.approx(-np.pi / 4)


# ---------------------------------------------------------------------------
# parameterize_circuit
# ---------------------------------------------------------------------------


def test_parameterize_circuit_basic():
    circuit = cirq.Circuit([ops.SQRT_ISWAP(Q0, Q1), ops.X(Q0)])
    options = SqrtISwapXEBOptions()
    parameterized = parameterize_circuit(circuit, options)
    # The sqrt-iswap should be replaced by a parameterized PhasedFSimGate.
    assert len(parameterized) == len(circuit)
    ops_list = list(parameterized.all_operations())
    assert any(isinstance(op.gate, ops.PhasedFSimGate) for op in ops_list)
    # The X gate is untouched.
    assert any(op.gate == ops.X for op in ops_list)


def test_parameterize_circuit_leaves_non_matching():
    circuit = cirq.Circuit([ops.CZ(Q0, Q1)])
    options = SqrtISwapXEBOptions()
    parameterized = parameterize_circuit(circuit, options)
    assert parameterized == circuit


def test_parameterize_circuit_with_target_gatefamily():
    circuit = cirq.Circuit([ops.SQRT_ISWAP(Q0, Q1), ops.ISWAP(Q0, Q1)])
    options = XEBPhasedFSimCharacterizationOptions(
        characterize_theta=False,
        characterize_zeta=False,
        characterize_chi=False,
        characterize_gamma=False,
        characterize_phi=False,
        theta_default=0.0,
        zeta_default=0.0,
        chi_default=0.0,
        gamma_default=0.0,
        phi_default=0.0,
    )
    gate_family = ops.GateFamily(ops.ISWAP)
    parameterized = parameterize_circuit(circuit, options, target_gatefamily=gate_family)
    # Both gates should be parameterized (sqrt-iswap by options, iswap by gate family).
    assert all(isinstance(op.gate, ops.PhasedFSimGate) for op in parameterized.all_operations())


# ---------------------------------------------------------------------------
# exponential_decay / _fit_exponential_decay
# ---------------------------------------------------------------------------


def test_exponential_decay_values():
    cycle_depths = np.array([0, 1, 2, 3])
    result = exponential_decay(cycle_depths, 0.9, 0.5)
    np.testing.assert_allclose(result, [0.9, 0.45, 0.225, 0.1125])


def test_exponential_decay_scalar_depth():
    assert exponential_decay(np.array([2]), 1.0, 0.5) == pytest.approx(0.25)


def test_fit_exponential_decay_recovers_parameters():
    cycle_depths = np.array([1, 2, 3, 4, 5])
    fidelities = exponential_decay(cycle_depths, 0.9, 0.95)
    a, layer_fid, a_std, layer_fid_std = _fit_exponential_decay(cycle_depths, fidelities)
    assert a == pytest.approx(0.9, abs=1e-3)
    assert layer_fid == pytest.approx(0.95, abs=1e-3)
    assert a_std >= 0
    assert layer_fid_std >= 0


def test_fit_exponential_decay_all_nonpositive():
    cycle_depths = np.array([1, 2, 3, 4])
    a, layer_fid, a_std, layer_fid_std = _fit_exponential_decay(
        cycle_depths, np.array([-1.0, -2.0, -3.0, -4.0])
    )
    assert a == 0
    assert layer_fid == 0
    assert a_std == np.inf
    assert layer_fid_std == np.inf


def test_fit_exponential_decay_single_positive():
    cycle_depths = np.array([1, 2, 3, 4])
    a, layer_fid, a_std, layer_fid_std = _fit_exponential_decay(
        cycle_depths, np.array([0.5, 0.0, 0.0, 0.0])
    )
    assert a == 0
    assert layer_fid == 0
    assert a_std == np.inf
    assert layer_fid_std == np.inf


def test_fit_exponential_decay_accepts_lists():
    cycle_depths = [1, 2, 3, 4, 5]
    fidelities = list(exponential_decay(np.array(cycle_depths), 0.8, 0.9))
    a, layer_fid, _, _ = _fit_exponential_decay(cycle_depths, fidelities)
    assert a == pytest.approx(0.8, abs=1e-3)
    assert layer_fid == pytest.approx(0.9, abs=1e-3)


# ---------------------------------------------------------------------------
# fit_exponential_decays
# ---------------------------------------------------------------------------


def test_fit_exponential_decays_single_pair():
    cycle_depths = np.array([1, 2, 3, 4, 5])
    fidelities = exponential_decay(cycle_depths, 0.9, 0.95)
    df = pd.DataFrame(
        {
            "cycle_depth": cycle_depths,
            "fidelity": fidelities,
            "pair": [PAIR] * len(cycle_depths),
        }
    )
    result = fit_exponential_decays(df)
    assert "a" in result.columns
    assert "layer_fid" in result.columns
    assert "a_std" in result.columns
    assert "layer_fid_std" in result.columns
    assert "cycle_depths" in result.columns
    assert "fidelities" in result.columns
    row = result.loc[PAIR]
    assert row["a"] == pytest.approx(0.9, abs=1e-3)
    assert row["layer_fid"] == pytest.approx(0.95, abs=1e-3)


def test_fit_exponential_decays_with_layer_and_pair_i():
    cycle_depths = np.array([1, 2, 3, 4, 5])
    fidelities = exponential_decay(cycle_depths, 0.9, 0.95)
    df = pd.DataFrame(
        {
            "cycle_depth": cycle_depths,
            "fidelity": fidelities,
            "pair": [PAIR] * len(cycle_depths),
            "layer_i": [0] * len(cycle_depths),
            "pair_i": [0] * len(cycle_depths),
        }
    )
    result = fit_exponential_decays(df)
    assert result.index.names == ["layer_i", "pair_i", "pair"]
    assert len(result) == 1


def test_fit_exponential_decays_uses_fidelity_variance():
    cycle_depths = np.array([1, 2, 3, 4, 5])
    fidelities = exponential_decay(cycle_depths, 0.9, 0.95)
    df = pd.DataFrame(
        {
            "cycle_depth": cycle_depths,
            "fidelity": fidelities,
            "pair": [PAIR] * len(cycle_depths),
            "fidelity_variance": [0.01] * len(cycle_depths),
        }
    )
    result = fit_exponential_decays(df)
    row = result.loc[PAIR]
    # layer_fid_std should incorporate the variance.
    assert row["layer_fid_std"] >= 0.1


def test_fit_exponential_decays_multiple_pairs():
    cycle_depths = np.array([1, 2, 3, 4, 5])
    pair_a = (Q0, Q1)
    pair_b = (Q1, cirq.LineQubit(2))
    rows = []
    for pair, a, lf in [(pair_a, 0.9, 0.95), (pair_b, 0.8, 0.9)]:
        fids = exponential_decay(cycle_depths, a, lf)
        for cd, f in zip(cycle_depths, fids):
            rows.append({"cycle_depth": cd, "fidelity": f, "pair": pair})
    df = pd.DataFrame(rows)
    result = fit_exponential_decays(df)
    assert len(result) == 2
    assert result.loc[pair_a, "layer_fid"] == pytest.approx(0.95, abs=1e-3)
    assert result.loc[pair_b, "layer_fid"] == pytest.approx(0.9, abs=1e-3)


# ---------------------------------------------------------------------------
# benchmark_2q_xeb_fidelities
# ---------------------------------------------------------------------------


def test_benchmark_2q_xeb_fidelities_basic(sampled_setup):
    sampled_df, circuits, cycle_depths = sampled_setup
    result = benchmark_2q_xeb_fidelities(sampled_df, circuits, cycle_depths)
    assert set(result.columns) >= {"cycle_depth", "fidelity", "fidelity_variance", "pair"}
    assert sorted(result["cycle_depth"].unique()) == cycle_depths
    # Noiseless simulation -> fidelity should be ~1.
    assert np.allclose(result["fidelity"], 1.0, atol=1e-6)
    assert np.all(result["fidelity_variance"] >= 0)


def test_benchmark_2q_xeb_fidelities_default_cycle_depths(sampled_setup):
    sampled_df, circuits, _ = sampled_setup
    result = benchmark_2q_xeb_fidelities(sampled_df, circuits)
    assert sorted(result["cycle_depth"].unique()) == [1, 2, 3]


def test_benchmark_2q_xeb_fidelities_subset_cycle_depths(sampled_setup):
    sampled_df, circuits, _ = sampled_setup
    result = benchmark_2q_xeb_fidelities(sampled_df, circuits, [1, 2])
    assert sorted(result["cycle_depth"].unique()) == [1, 2]


def test_benchmark_2q_xeb_fidelities_empty_cycle_depths_raises(sampled_setup):
    sampled_df, circuits, _ = sampled_setup
    with pytest.raises(ValueError, match="non-empty"):
        benchmark_2q_xeb_fidelities(sampled_df, circuits, [])


def test_benchmark_2q_xeb_fidelities_missing_cycle_depths_raises(sampled_setup):
    sampled_df, circuits, _ = sampled_setup
    with pytest.raises(ValueError, match="not.*available"):
        benchmark_2q_xeb_fidelities(sampled_df, circuits, [1, 2, 3, 99])


# ---------------------------------------------------------------------------
# characterize_phased_fsim_parameters_with_xeb
# ---------------------------------------------------------------------------


def test_characterize_with_xeb(sampled_setup):
    sampled_df, circuits, cycle_depths = sampled_setup
    options = SqrtISwapXEBOptions()
    parameterized = [parameterize_circuit(c, options) for c in circuits]
    result = characterize_phased_fsim_parameters_with_xeb(
        sampled_df, parameterized, cycle_depths, options, verbose=False
    )
    assert isinstance(result, XEBCharacterizationResult)
    assert set(result.final_params.keys()) == {PAIR}
    assert set(result.optimization_results.keys()) == {PAIR}
    assert set(result.final_params[PAIR].keys()) == {"theta", "zeta", "chi", "gamma", "phi"}
    # Noiseless -> theta should be close to -pi/4.
    assert result.final_params[PAIR]["theta"] == pytest.approx(-np.pi / 4, abs=1e-2)
    assert "fidelity" in result.fidelities_df.columns


def test_characterize_with_xeb_verbose(sampled_setup, capsys):
    sampled_df, circuits, cycle_depths = sampled_setup
    options = SqrtISwapXEBOptions()
    parameterized = [parameterize_circuit(c, options) for c in circuits]
    characterize_phased_fsim_parameters_with_xeb(
        sampled_df, parameterized, cycle_depths, options, verbose=True
    )
    captured = capsys.readouterr()
    assert "Simulating with" in captured.out
    assert "Loss:" in captured.out


def test_characterize_with_xeb_subset_angles(sampled_setup):
    sampled_df, circuits, cycle_depths = sampled_setup
    options = XEBPhasedFSimCharacterizationOptions(
        characterize_theta=True,
        characterize_zeta=False,
        characterize_chi=False,
        characterize_gamma=False,
        characterize_phi=False,
        theta_default=0.0,
        zeta_default=0.0,
        chi_default=0.0,
        gamma_default=0.0,
        phi_default=0.0,
    )
    parameterized = [parameterize_circuit(c, options) for c in circuits]
    result = characterize_phased_fsim_parameters_with_xeb(
        sampled_df, parameterized, cycle_depths, options, verbose=False
    )
    assert set(result.final_params[PAIR].keys()) == {"theta"}


# ---------------------------------------------------------------------------
# characterize_phased_fsim_parameters_with_xeb_by_pair
# ---------------------------------------------------------------------------


def test_characterize_by_pair(sampled_setup):
    sampled_df, circuits, cycle_depths = sampled_setup
    options = SqrtISwapXEBOptions()
    parameterized = [parameterize_circuit(c, options) for c in circuits]
    result = characterize_phased_fsim_parameters_with_xeb_by_pair(
        sampled_df, parameterized, cycle_depths, options
    )
    assert isinstance(result, XEBCharacterizationResult)
    assert set(result.final_params.keys()) == {PAIR}
    assert result.final_params[PAIR]["theta"] == pytest.approx(-np.pi / 4, abs=1e-2)
    assert "fidelity" in result.fidelities_df.columns


def test_characterize_by_pair_with_pool(sampled_setup):
    from concurrent.futures import ThreadPoolExecutor

    sampled_df, circuits, cycle_depths = sampled_setup
    options = SqrtISwapXEBOptions()
    parameterized = [parameterize_circuit(c, options) for c in circuits]
    with ThreadPoolExecutor(max_workers=1) as pool:
        result = characterize_phased_fsim_parameters_with_xeb_by_pair(
            sampled_df, parameterized, cycle_depths, options, pool=pool
        )
    assert set(result.final_params.keys()) == {PAIR}


# ---------------------------------------------------------------------------
# _CharacterizePhasedFsimParametersWithXebClosure
# ---------------------------------------------------------------------------


def test_closure_defaults():
    options = SqrtISwapXEBOptions()
    closure = _CharacterizePhasedFsimParametersWithXebClosure(
        parameterized_circuits=[], cycle_depths=[1], options=options
    )
    assert closure.initial_simplex_step_size == 0.1
    assert closure.xatol == 1e-3
    assert closure.fatol == 1e-3


def test_closure_call(sampled_setup):
    sampled_df, circuits, cycle_depths = sampled_setup
    options = SqrtISwapXEBOptions()
    parameterized = [parameterize_circuit(c, options) for c in circuits]
    closure = _CharacterizePhasedFsimParametersWithXebClosure(
        parameterized_circuits=parameterized, cycle_depths=cycle_depths, options=options
    )
    result = closure(sampled_df)
    assert isinstance(result, XEBCharacterizationResult)
    assert set(result.final_params.keys()) == {PAIR}


# ---------------------------------------------------------------------------
# before_and_after_characterization
# ---------------------------------------------------------------------------


def test_before_and_after_characterization(sampled_setup):
    sampled_df, circuits, cycle_depths = sampled_setup
    options = SqrtISwapXEBOptions()
    parameterized = [parameterize_circuit(c, options) for c in circuits]
    fidelities_df_0 = benchmark_2q_xeb_fidelities(sampled_df, circuits, cycle_depths)
    result = characterize_phased_fsim_parameters_with_xeb(
        sampled_df, parameterized, cycle_depths, options, verbose=False
    )
    joined = before_and_after_characterization(fidelities_df_0, result)
    assert joined.index.name == "pair"
    assert PAIR in joined.index
    # Suffixed columns from both dataframes.
    assert "a_0" in joined.columns
    assert "a_c" in joined.columns
    assert "layer_fid_0" in joined.columns
    assert "layer_fid_c" in joined.columns
    # Angle columns from final_params.
    for angle in ("theta", "zeta", "chi", "gamma", "phi"):
        assert angle in joined.columns
    assert "characterized_angles" in joined.columns
    assert joined.loc[PAIR, "characterized_angles"] == result.final_params[PAIR]
