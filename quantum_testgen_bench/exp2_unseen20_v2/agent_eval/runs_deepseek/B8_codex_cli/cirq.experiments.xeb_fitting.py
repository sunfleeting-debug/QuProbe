"""Deterministic pytest unit tests for ``cirq.experiments.xeb_fitting``.

These tests import exclusively from the real installed package
``cirq.experiments.xeb_fitting`` (never from the local read-only copy).
"""

from __future__ import annotations

import dataclasses

import cirq
import numpy as np
import pandas as pd
import pytest

from cirq.experiments import xeb_fitting as xf
from cirq.experiments.random_quantum_circuit_generation import (
    random_rotations_between_two_qubit_circuit,
)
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
    benchmark_2q_xeb_fidelities,
    characterize_phased_fsim_parameters_with_xeb,
    characterize_phased_fsim_parameters_with_xeb_by_pair,
    exponential_decay,
    fit_exponential_decays,
    parameterize_circuit,
    phased_fsim_angles_from_gate,
)
from cirq.experiments.xeb_fitting import (
    _CharacterizePhasedFsimParametersWithXebClosure,
    _fit_exponential_decay,
    _try_defaults_from_unitary,
)
from cirq.experiments.xeb_sampling import sample_2q_xeb_circuits

DEPTHS = (1, 2, 3, 4)
N_CIRCUITS = 6
REPETITIONS = 2000


# --------------------------------------------------------------------------- #
# Fixtures (module scoped to keep the suite fast)                             #
# --------------------------------------------------------------------------- #
def _make_circuits(qubits, n=N_CIRCUITS, depth=20, seed0=0):
    return [
        random_rotations_between_two_qubit_circuit(
            qubits[0], qubits[1], depth=depth, seed=seed0 + i
        )
        for i in range(n)
    ]


@pytest.fixture(scope="module")
def single_pair():
    qubits = cirq.LineQubit.range(2)
    circuits = _make_circuits(qubits)
    sampler = cirq.Simulator(seed=1234)
    sampled_df = sample_2q_xeb_circuits(
        sampler,
        circuits,
        list(DEPTHS),
        repetitions=REPETITIONS,
        progress_bar=None,
        shuffle=7,
    )
    return qubits, circuits, sampled_df


@pytest.fixture(scope="module")
def benchmarked(single_pair):
    qubits, circuits, sampled_df = single_pair
    return benchmark_2q_xeb_fidelities(sampled_df, circuits, cycle_depths=list(DEPTHS))


@pytest.fixture(scope="module")
def parameterized(single_pair):
    _, circuits, _ = single_pair
    opts = SqrtISwapXEBOptions()
    return [parameterize_circuit(c, opts) for c in circuits]


@pytest.fixture(scope="module")
def characterization(single_pair, parameterized):
    _, _, sampled_df = single_pair
    opts = SqrtISwapXEBOptions()
    return characterize_phased_fsim_parameters_with_xeb(
        sampled_df,
        parameterized,
        list(DEPTHS),
        opts,
        verbose=False,
        xatol=0.05,
        fatol=0.05,
    )


@pytest.fixture(scope="module")
def two_pair_benchmarked():
    """A multi-pair benchmark dataframe exercising the ``layer_i``/``pair_i`` path."""
    qubits = cirq.LineQubit.range(4)
    sampler = cirq.Simulator(seed=99)
    circuits_a = _make_circuits(qubits[:2], n=3, depth=20, seed0=0)
    circuits_b = _make_circuits(qubits[2:], n=3, depth=20, seed0=50)
    circuits = circuits_a + circuits_b
    df_a = sample_2q_xeb_circuits(
        sampler, circuits_a, list(DEPTHS), repetitions=1000, progress_bar=None, shuffle=3
    )
    df_b = sample_2q_xeb_circuits(
        sampler, circuits_b, list(DEPTHS), repetitions=1000, progress_bar=None, shuffle=5
    )

    def relabel(df, offset, pair, pair_i):
        df = df.copy()
        idx = df.index.to_frame(index=False)
        idx["circuit_i"] = idx["circuit_i"] + offset
        df.index = pd.MultiIndex.from_frame(idx)
        df["pair"] = [pair] * len(df)
        df["layer_i"] = 0
        df["pair_i"] = pair_i
        return df

    multi = pd.concat(
        [
            relabel(df_a, 0, (qubits[0], qubits[1]), 0),
            relabel(df_b, 3, (qubits[2], qubits[3]), 1),
        ]
    )
    result = benchmark_2q_xeb_fidelities(multi, circuits, cycle_depths=list(DEPTHS))
    return multi, circuits, result


# --------------------------------------------------------------------------- #
# Module-level constants / symbols                                            #
# --------------------------------------------------------------------------- #
def test_symbols_are_named_sympy_symbols():
    expected = {
        THETA_SYMBOL: "theta",
        ZETA_SYMBOL: "zeta",
        CHI_SYMBOL: "chi",
        GAMMA_SYMBOL: "gamma",
        PHI_SYMBOL: "phi",
    }
    for sym, name in expected.items():
        assert sym.name == name


def test_qpair_type_alias_present():
    assert hasattr(xf, "QPair_T")


# --------------------------------------------------------------------------- #
# exponential_decay                                                           #
# --------------------------------------------------------------------------- #
def test_exponential_decay_exact_values():
    depths = np.array([0, 1, 2, 3])
    out = exponential_decay(depths, 1.0, 0.9)
    np.testing.assert_allclose(out, [1.0, 0.9, 0.81, 0.729])
    # depth 0 always yields the scale parameter `a`
    np.testing.assert_allclose(exponential_decay(depths, 0.5, 0.3)[0], 0.5)


def test_exponential_decay_shape_and_type():
    depths = np.arange(5)
    out = exponential_decay(depths, 0.8, 0.95)
    assert isinstance(out, np.ndarray)
    assert out.shape == (5,)
    np.testing.assert_allclose(out, 0.8 * 0.95 ** depths)


# --------------------------------------------------------------------------- #
# _fit_exponential_decay                                                      #
# --------------------------------------------------------------------------- #
def test_fit_exponential_decay_recovers_known_parameters():
    depths = np.array([1, 2, 3, 4, 5, 6])
    a_true, fid_true = 0.97, 0.9
    fids = exponential_decay(depths, a_true, fid_true)
    a, layer_fid, a_std, layer_fid_std = _fit_exponential_decay(depths, fids)
    assert a == pytest.approx(a_true, abs=1e-4)
    assert layer_fid == pytest.approx(fid_true, abs=1e-4)
    assert a_std >= 0
    assert layer_fid_std >= 0
    assert np.isfinite(a_std) and np.isfinite(layer_fid_std)


def test_fit_exponential_decay_too_few_positives_returns_infinities():
    depths = np.array([1, 2, 3])
    # no positive values
    a, layer_fid, a_std, layer_fid_std = _fit_exponential_decay(
        depths, np.array([-0.1, -0.2, -0.3])
    )
    assert (a, layer_fid) == (0, 0)
    assert np.isinf(a_std) and np.isinf(layer_fid_std)


def test_fit_exponential_decay_single_positive_returns_infinities():
    depths = np.array([1, 2, 3])
    a, layer_fid, a_std, layer_fid_std = _fit_exponential_decay(
        depths, np.array([0.5, -0.2, -0.3])
    )
    assert (a, layer_fid) == (0, 0)
    assert np.isinf(a_std) and np.isinf(layer_fid_std)


# --------------------------------------------------------------------------- #
# phased_fsim_angles_from_gate / _try_defaults_from_unitary                   #
# --------------------------------------------------------------------------- #
def test_phased_fsim_angles_sqrt_iswap():
    angles = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP)
    assert angles["theta_default"] == pytest.approx(-np.pi / 4)
    for key in ("zeta_default", "chi_default", "gamma_default", "phi_default"):
        assert angles[key] == pytest.approx(0.0)


def test_phased_fsim_angles_sqrt_iswap_inv():
    angles = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP_INV)
    assert angles["theta_default"] == pytest.approx(np.pi / 4)


def test_phased_fsim_angles_fsim_gate():
    gate = cirq.FSimGate(theta=0.31, phi=0.22)
    angles = phased_fsim_angles_from_gate(gate)
    assert angles["theta_default"] == pytest.approx(0.31)
    assert angles["phi_default"] == pytest.approx(0.22)
    assert angles["zeta_default"] == pytest.approx(0.0)


def test_phased_fsim_angles_phased_fsim_gate():
    gate = cirq.PhasedFSimGate(theta=0.1, zeta=0.2, chi=0.3, gamma=0.4, phi=0.5)
    angles = phased_fsim_angles_from_gate(gate)
    assert angles == {
        "theta_default": pytest.approx(0.1),
        "zeta_default": pytest.approx(0.2),
        "chi_default": pytest.approx(0.3),
        "gamma_default": pytest.approx(0.4),
        "phi_default": pytest.approx(0.5),
    }


def test_phased_fsim_angles_inferred_from_unitary():
    # ISWAP is not a PhasedFSimGate/FSimGate, so it is inferred from its unitary.
    angles = phased_fsim_angles_from_gate(cirq.ISWAP)
    assert angles["theta_default"] == pytest.approx(-np.pi / 2, abs=1e-6)


def test_phased_fsim_angles_unknown_gate_raises():
    with pytest.raises(ValueError, match="Unknown default angles"):
        phased_fsim_angles_from_gate(cirq.CNOT)


def test_try_defaults_from_unitary_roundtrip():
    gate = cirq.PhasedFSimGate(theta=0.2, zeta=0.1, chi=0.05, gamma=0.03, phi=0.15)
    defaults = _try_defaults_from_unitary(gate)
    assert defaults is not None
    for key, val in {
        "theta_default": 0.2,
        "zeta_default": 0.1,
        "chi_default": 0.05,
        "gamma_default": 0.03,
        "phi_default": 0.15,
    }.items():
        assert defaults[key] == pytest.approx(val, abs=1e-6)


def test_try_defaults_from_unitary_none_when_not_phased_fsim():
    # CNOT has a unitary but cannot be represented as a PhasedFSimGate.
    assert _try_defaults_from_unitary(cirq.CNOT) is None


def test_try_defaults_from_unitary_none_when_no_unitary():
    assert _try_defaults_from_unitary(cirq.MeasurementGate(1, "m")) is None


# --------------------------------------------------------------------------- #
# XEBPhasedFSimCharacterizationOptions                                        #
# --------------------------------------------------------------------------- #
def test_options_defaults_set_false_when_none_set():
    assert XEBPhasedFSimCharacterizationOptions().defaults_set() is False


def test_options_defaults_set_true_when_all_set():
    opts = XEBPhasedFSimCharacterizationOptions(
        theta_default=0.1,
        zeta_default=0.2,
        chi_default=0.3,
        gamma_default=0.4,
        phi_default=0.5,
    )
    assert opts.defaults_set() is True


def test_options_defaults_set_partial_raises():
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1)
    with pytest.raises(ValueError, match="Some angles are set"):
        opts.defaults_set()


def test_options_get_initial_simplex_and_names_full():
    opts = SqrtISwapXEBOptions()
    simplex, names = opts.get_initial_simplex_and_names(initial_simplex_step_size=0.1)
    assert names == ["theta", "zeta", "chi", "gamma", "phi"]
    assert simplex.shape == (6, 5)
    # simplex[0] is x0 == the defaults
    np.testing.assert_allclose(simplex[0], [-np.pi / 4, 0.0, 0.0, 0.0, 0.0])
    # simplex[i+1] perturbs only dimension i by the step size
    for i in range(5):
        delta = simplex[i + 1] - simplex[0]
        expected = np.zeros(5)
        expected[i] = 0.1
        np.testing.assert_allclose(delta, expected)


def test_options_get_initial_simplex_subset_of_angles():
    opts = XEBPhasedFSimCharacterizationOptions(
        characterize_zeta=False,
        characterize_chi=False,
        characterize_gamma=False,
        characterize_phi=False,
        theta_default=0.2,
    )
    simplex, names = opts.get_initial_simplex_and_names()
    assert names == ["theta"]
    assert simplex.shape == (2, 1)
    np.testing.assert_allclose(simplex[:, 0], [0.2, 0.3])


def test_options_get_initial_simplex_missing_default_raises():
    opts = XEBPhasedFSimCharacterizationOptions()
    with pytest.raises(ValueError, match="theta_default was not set"):
        opts.get_initial_simplex_and_names()


def test_options_get_parameterized_gate_symbols():
    opts = XEBPhasedFSimCharacterizationOptions()
    gate = opts.get_parameterized_gate()
    assert isinstance(gate, cirq.PhasedFSimGate)
    assert gate.theta == THETA_SYMBOL
    assert gate.zeta == ZETA_SYMBOL
    assert gate.chi == CHI_SYMBOL
    assert gate.gamma == GAMMA_SYMBOL
    assert gate.phi == PHI_SYMBOL


def test_options_get_parameterized_gate_frozen_angles():
    opts = SqrtISwapXEBOptions(characterize_chi=False, chi_default=0.0)
    gate = opts.get_parameterized_gate()
    assert gate.theta == THETA_SYMBOL
    assert gate.chi == 0.0


def test_options_get_parameterized_gate_missing_frozen_default_raises():
    opts = XEBPhasedFSimCharacterizationOptions(characterize_zeta=False)
    with pytest.raises(TypeError):
        opts.get_parameterized_gate()


def test_options_should_parameterize():
    opts = SqrtISwapXEBOptions()
    q0, q1 = cirq.LineQubit.range(2)
    assert opts.should_parameterize(cirq.Moment([cirq.SQRT_ISWAP(q0, q1)]).operations[0])
    assert opts.should_parameterize(cirq.Moment([cirq.FSimGate(0.1, 0.2)(q0, q1)]).operations[0])
    assert opts.should_parameterize(
        cirq.Moment([cirq.PhasedFSimGate(theta=0.1)(q0, q1)]).operations[0]
    )
    # A CZ is not a target gate.
    assert not opts.should_parameterize(cirq.Moment([cirq.CZ(q0, q1)]).operations[0])


def test_options_with_defaults_from_gate():
    opts = XEBPhasedFSimCharacterizationOptions(
        characterize_chi=False, characterize_zeta=False
    )
    new_opts = opts.with_defaults_from_gate(cirq.SQRT_ISWAP)
    assert isinstance(new_opts, XEBPhasedFSimCharacterizationOptions)
    assert new_opts.theta_default == pytest.approx(-np.pi / 4)
    # characterize flags preserved
    assert new_opts.characterize_chi is False
    assert new_opts.characterize_zeta is False


def test_options_is_frozen_dataclass():
    opts = SqrtISwapXEBOptions()
    with pytest.raises(dataclasses.FrozenInstanceError):
        opts.theta_default = 0.5  # type: ignore[misc]


def test_options_json_roundtrip():
    opts = SqrtISwapXEBOptions()
    json_text = cirq.to_json(opts)
    restored = cirq.read_json(json_text=json_text)
    assert restored == opts
    assert isinstance(restored, XEBPhasedFSimCharacterizationOptions)


def test_options_json_dict_uses_dataclass_json_dict():
    opts = SqrtISwapXEBOptions()
    d = opts._json_dict_()
    # `dataclass_json_dict` exposes every dataclass field.
    expected_fields = {f.name for f in dataclasses.fields(opts)}
    assert expected_fields <= set(d)
    assert d["theta_default"] == pytest.approx(-np.pi / 4)
    assert d["characterize_theta"] is True


# --------------------------------------------------------------------------- #
# SqrtISwapXEBOptions                                                         #
# --------------------------------------------------------------------------- #
def test_sqrt_iswap_options_defaults():
    opts = SqrtISwapXEBOptions()
    assert opts.theta_default == pytest.approx(-np.pi / 4)
    assert opts.zeta_default == pytest.approx(0.0)
    assert opts.chi_default == pytest.approx(0.0)
    assert opts.gamma_default == pytest.approx(0.0)
    assert opts.phi_default == pytest.approx(0.0)


def test_sqrt_iswap_options_forwards_kwargs():
    opts = SqrtISwapXEBOptions(characterize_phi=False)
    assert opts.characterize_phi is False
    assert opts.phi_default == pytest.approx(0.0)


# --------------------------------------------------------------------------- #
# XEBCharacterizationOptions (ABC)                                            #
# --------------------------------------------------------------------------- #
def test_characterization_options_is_abstract():
    with pytest.raises(TypeError):
        XEBCharacterizationOptions()  # type: ignore[abstract]


def test_characterization_options_subclass_must_implement_all():
    class Incomplete(XEBCharacterizationOptions):  # pragma: no cover - abstract
        @staticmethod
        def should_parameterize(op):  # type: ignore[override]
            return False

    with pytest.raises(TypeError):
        Incomplete()  # type: ignore[abstract]


# --------------------------------------------------------------------------- #
# parameterize_circuit                                                        #
# --------------------------------------------------------------------------- #
def test_parameterize_circuit_replaces_target_gates():
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(
        [
            cirq.Moment([cirq.SQRT_ISWAP(q0, q1)]),
            cirq.Moment([cirq.X(q0)]),
            cirq.Moment([cirq.SQRT_ISWAP(q0, q1)]),
        ]
    )
    opts = SqrtISwapXEBOptions()
    out = parameterize_circuit(circuit, opts)
    # same structure and qubits
    assert out.all_qubits() == circuit.all_qubits()
    assert len(out.moments) == len(circuit.moments)
    # both SQRT_ISWAP gates become parameterized PhasedFSimGate ops
    two_qubit_gates = [op.gate for op in out.all_operations() if len(op.qubits) == 2]
    assert all(isinstance(g, cirq.PhasedFSimGate) for g in two_qubit_gates)
    assert len(two_qubit_gates) == 2


def test_parameterize_circuit_respects_target_gatefamily():
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit([cirq.Moment([cirq.CZ(q0, q1)])])
    target = cirq.GateFamily(cirq.CZ)
    out = parameterize_circuit(
        circuit, XEBPhasedFSimCharacterizationOptions(), target_gatefamily=target
    )
    (op,) = list(out.all_operations())
    assert isinstance(op.gate, cirq.PhasedFSimGate)


def test_parameterize_circuit_leaves_non_target_gates():
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit([cirq.Moment([cirq.CZ(q0, q1)])])
    out = parameterize_circuit(circuit, XEBPhasedFSimCharacterizationOptions())
    assert out == circuit


# --------------------------------------------------------------------------- #
# benchmark_2q_xeb_fidelities                                                 #
# --------------------------------------------------------------------------- #
def test_benchmark_returns_expected_columns(benchmarked):
    for col in ("cycle_depth", "fidelity", "fidelity_variance", "pair"):
        assert col in benchmarked.columns
    assert set(benchmarked["cycle_depth"]) == set(DEPTHS)


def test_benchmark_noiseless_fidelity_is_near_one(benchmarked):
    # Simulated (noiseless) sqrt-iswap circuits should report fidelity ~ 1.
    assert benchmarked["fidelity"].mean() > 0.9
    assert (benchmarked["fidelity_variance"] >= 0).all()


def test_benchmark_subset_of_cycle_depths(single_pair):
    _, circuits, sampled_df = single_pair
    subset = [1, 2]
    out = benchmark_2q_xeb_fidelities(sampled_df, circuits, cycle_depths=subset)
    assert set(out["cycle_depth"]) == {1, 2}


def test_benchmark_empty_cycle_depths_raises(single_pair):
    _, circuits, sampled_df = single_pair
    with pytest.raises(ValueError, match="non-empty"):
        benchmark_2q_xeb_fidelities(sampled_df, circuits, cycle_depths=[])


def test_benchmark_cycle_depths_not_in_sampled_raises(single_pair):
    _, circuits, sampled_df = single_pair
    with pytest.raises(ValueError, match="not .*available in `sampled_df`"):
        benchmark_2q_xeb_fidelities(sampled_df, circuits, cycle_depths=[1, 999])


def test_benchmark_defaults_to_sampled_cycle_depths(single_pair):
    _, circuits, sampled_df = single_pair
    out = benchmark_2q_xeb_fidelities(sampled_df, circuits)
    assert set(out["cycle_depth"]) == set(DEPTHS)


def test_benchmark_multi_pair_uses_layer_and_pair_index(two_pair_benchmarked):
    _, _, result = two_pair_benchmarked
    for col in ("layer_i", "pair_i", "cycle_depth", "fidelity", "pair"):
        assert col in result.columns
    assert result["pair"].nunique() == 2
    assert result["pair_i"].nunique() == 2


def test_benchmark_with_param_resolver(single_pair, parameterized):
    _, _, sampled_df = single_pair
    resolver = cirq.ParamResolver({"theta": -np.pi / 4, "zeta": 0.0, "chi": 0.0,
                                   "gamma": 0.0, "phi": 0.0})
    out = benchmark_2q_xeb_fidelities(
        sampled_df, parameterized, cycle_depths=list(DEPTHS), param_resolver=resolver
    )
    assert set(out["cycle_depth"]) == set(DEPTHS)
    assert out["fidelity"].mean() > 0.8


# --------------------------------------------------------------------------- #
# fit_exponential_decays / before_and_after_characterization                  #
# --------------------------------------------------------------------------- #
def test_fit_exponential_decays_single_pair(benchmarked):
    fit = fit_exponential_decays(benchmarked)
    assert fit.index.names == ["pair"]
    for col in ("a", "layer_fid", "cycle_depths", "fidelities", "a_std", "layer_fid_std"):
        assert col in fit.columns
    # near-noiseless data -> layer_fid close to 1
    assert fit["layer_fid"].iloc[0] > 0.9
    assert len(fit["cycle_depths"].iloc[0]) == len(DEPTHS)


def test_fit_exponential_decays_grouped_index(two_pair_benchmarked):
    _, _, result = two_pair_benchmarked
    fit = fit_exponential_decays(result)
    assert fit.index.names == ["layer_i", "pair_i", "pair"]
    assert len(fit) == 2


def test_fit_exponential_decays_in_corporates_variance():
    df = pd.DataFrame(
        {
            "cycle_depth": [1, 2, 3, 4],
            "fidelity": [0.9, 0.81, 0.729, 0.6561],
            "pair": [(cirq.LineQubit(0), cirq.LineQubit(1))] * 4,
            "fidelity_variance": [0.01, 0.01, 0.01, 0.01],
        }
    )
    fit = fit_exponential_decays(df)
    # layer_fid_std must include the (positive) variance contribution.
    stds = np.asarray(fit["layer_fid_std"].iloc[0], dtype=float)
    assert np.all(stds >= np.sqrt(0.01) - 1e-9)


def test_before_and_after_characterization(benchmarked, characterization):
    joined = xf.before_and_after_characterization(benchmarked, characterization)
    assert joined.index.name == "pair"
    for suffix in ("_0", "_c"):
        assert f"a{suffix}" in joined.columns
        assert f"layer_fid{suffix}" in joined.columns
    assert "characterized_angles" in joined.columns
    for angle_name in ("theta", "zeta", "chi", "gamma", "phi"):
        assert angle_name in joined.columns
    # angle columns mirror the final params for the pair
    pair = joined.index[0]
    assert joined["theta"].iloc[0] == pytest.approx(
        characterization.final_params[pair]["theta"]
    )
    assert joined["characterized_angles"].iloc[0] == characterization.final_params[pair]


# --------------------------------------------------------------------------- #
# characterize_phased_fsim_parameters_with_xeb                                #
# --------------------------------------------------------------------------- #
def test_characterize_returns_result(characterization):
    assert isinstance(characterization, XEBCharacterizationResult)
    assert len(characterization.final_params) == 1
    (pair, params), = characterization.final_params.items()
    assert set(params.keys()) == {"theta", "zeta", "chi", "gamma", "phi"}
    assert pair in characterization.optimization_results
    optimize_result = characterization.optimization_results[pair]
    assert len(optimize_result.x) == 5


def test_characterize_fidelities_df_columns(characterization):
    for col in ("cycle_depth", "fidelity", "fidelity_variance", "pair"):
        assert col in characterization.fidelities_df.columns


def test_characterize_verbose_prints(single_pair, parameterized, capsys):
    _, _, sampled_df = single_pair
    opts = SqrtISwapXEBOptions()
    characterize_phased_fsim_parameters_with_xeb(
        sampled_df,
        parameterized,
        [1, 2],
        opts,
        verbose=True,
        xatol=0.2,
        fatol=0.2,
    )
    captured = capsys.readouterr()
    assert "Loss:" in captured.out


def test_characterize_multiple_pairs_raises(single_pair, parameterized):
    _, _, sampled_df = single_pair
    other = sampled_df.copy()
    other["pair"] = [(cirq.LineQubit(5), cirq.LineQubit(6))] * len(other)
    multi = pd.concat([sampled_df, other])
    with pytest.raises(ValueError):
        characterize_phased_fsim_parameters_with_xeb(
            multi, parameterized, [1, 2, 3], SqrtISwapXEBOptions(), verbose=False
        )


# --------------------------------------------------------------------------- #
# characterize_phased_fsim_parameters_with_xeb_by_pair                        #
# --------------------------------------------------------------------------- #
def test_characterize_by_pair(single_pair, parameterized):
    _, _, sampled_df = single_pair
    other = sampled_df.copy()
    other["pair"] = [(cirq.LineQubit(5), cirq.LineQubit(6))] * len(other)
    multi = pd.concat([sampled_df, other])
    result = characterize_phased_fsim_parameters_with_xeb_by_pair(
        multi, parameterized, [1, 2, 3], SqrtISwapXEBOptions(), xatol=0.05, fatol=0.05
    )
    assert len(result.final_params) == 2
    assert set(result.optimization_results.keys()) == set(result.final_params.keys())
    # concatenated fidelities for both pairs
    assert result.fidelities_df["pair"].nunique() == 2


def test_characterize_by_pair_with_pool(single_pair, parameterized):
    from concurrent import futures

    _, _, sampled_df = single_pair
    other = sampled_df.copy()
    other["pair"] = [(cirq.LineQubit(5), cirq.LineQubit(6))] * len(other)
    multi = pd.concat([sampled_df, other])
    with futures.ThreadPoolExecutor(max_workers=2) as pool:
        result = characterize_phased_fsim_parameters_with_xeb_by_pair(
            multi,
            parameterized,
            [1, 2, 3],
            SqrtISwapXEBOptions(),
            xatol=0.05,
            fatol=0.05,
            pool=pool,
        )
    assert len(result.final_params) == 2


# --------------------------------------------------------------------------- #
# _CharacterizePhasedFsimParametersWithXebClosure                             #
# --------------------------------------------------------------------------- #
def test_closure_call_returns_result(single_pair, parameterized):
    _, _, sampled_df = single_pair
    closure = _CharacterizePhasedFsimParametersWithXebClosure(
        parameterized_circuits=parameterized,
        cycle_depths=[1, 2, 3],
        options=SqrtISwapXEBOptions(),
        xatol=0.05,
        fatol=0.05,
    )
    result = closure(sampled_df)
    assert isinstance(result, XEBCharacterizationResult)
    assert len(result.final_params) == 1


def test_closure_is_frozen_dataclass():
    closure = _CharacterizePhasedFsimParametersWithXebClosure(
        parameterized_circuits=[],
        cycle_depths=[1],
        options=SqrtISwapXEBOptions(),
    )
    with pytest.raises(dataclasses.FrozenInstanceError):
        closure.xatol = 1.0  # type: ignore[misc]
    assert closure.xatol == 1e-3


# --------------------------------------------------------------------------- #
# XEBCharacterizationResult dataclass                                          #
# --------------------------------------------------------------------------- #
def test_result_dataclass_fields():
    result = XEBCharacterizationResult(
        optimization_results={},
        final_params={},
        fidelities_df=pd.DataFrame(),
    )
    assert result.optimization_results == {}
    assert result.final_params == {}
    assert result.fidelities_df.empty


# --------------------------------------------------------------------------- #
# Additional edge cases / stronger invariants                                 #
# --------------------------------------------------------------------------- #
def test_defaults_set_raises_for_unset_noncharacterized_angle():
    # `defaults_set` inspects all five angles, so a None default on a
    # non-characterized angle still counts as "partially set".
    opts = XEBPhasedFSimCharacterizationOptions(
        characterize_theta=True,
        characterize_zeta=False,
        characterize_chi=False,
        characterize_gamma=False,
        characterize_phi=False,
        theta_default=0.2,
        zeta_default=None,
        chi_default=None,
        gamma_default=None,
        phi_default=None,
    )
    with pytest.raises(ValueError, match="Some angles are set"):
        opts.defaults_set()


def test_get_initial_simplex_ignores_noncharacterized_none_default():
    # Only characterized angles participate; unset defaults for ignored angles
    # must not raise.
    opts = XEBPhasedFSimCharacterizationOptions(
        characterize_theta=True,
        characterize_zeta=False,
        characterize_chi=False,
        characterize_gamma=False,
        characterize_phi=False,
        theta_default=0.2,
    )
    simplex, names = opts.get_initial_simplex_and_names(initial_simplex_step_size=0.25)
    assert names == ["theta"]
    assert simplex.shape == (2, 1)
    np.testing.assert_allclose(simplex[:, 0], [0.2, 0.45])


def test_exponential_decay_requires_ndarray_depths():
    # The function computes `a * layer_fid**cycle_depths`, which requires an
    # ndarray rather than a plain Python list.
    with pytest.raises(TypeError):
        exponential_decay([0, 1, 2], 2.0, 0.5)
    out = exponential_decay(np.array([0, 1, 2]), 2.0, 0.5)
    np.testing.assert_allclose(out, [2.0, 1.0, 0.5])


def test_fit_exponential_decays_without_variance_column_sets_finite_std():
    df = pd.DataFrame(
        {
            "cycle_depth": [1, 2, 3, 4, 5],
            "fidelity": [0.95, 0.9025, 0.857375, 0.81450625, 0.7737809375],
            "pair": [(cirq.LineQubit(0), cirq.LineQubit(1))] * 5,
        }
    )
    fit = fit_exponential_decays(df)
    assert fit.index.names == ["pair"]
    assert np.isfinite(fit["a_std"].iloc[0])
    assert np.isfinite(fit["layer_fid_std"].iloc[0])
    assert fit["layer_fid"].iloc[0] == pytest.approx(0.95, abs=1e-4)


def test_benchmark_with_pool_matches_serial(single_pair):
    from concurrent import futures

    _, circuits, sampled_df = single_pair
    serial = benchmark_2q_xeb_fidelities(sampled_df, circuits, cycle_depths=[1, 2, 3])
    with futures.ThreadPoolExecutor(max_workers=2) as pool:
        pooled = benchmark_2q_xeb_fidelities(
            sampled_df, circuits, cycle_depths=[1, 2, 3], pool=pool
        )
    pd.testing.assert_frame_equal(
        serial.sort_values("cycle_depth").reset_index(drop=True),
        pooled.sort_values("cycle_depth").reset_index(drop=True),
    )


def test_phased_fsim_angles_from_iswap_pow_gate():
    # cirq.ISWAP is an ISwapPowGate; it is inferred from its unitary.
    angles = phased_fsim_angles_from_gate(cirq.ISWAP)
    assert angles["theta_default"] == pytest.approx(-np.pi / 2, abs=1e-6)
    assert angles["zeta_default"] == pytest.approx(0.0, abs=1e-6)
