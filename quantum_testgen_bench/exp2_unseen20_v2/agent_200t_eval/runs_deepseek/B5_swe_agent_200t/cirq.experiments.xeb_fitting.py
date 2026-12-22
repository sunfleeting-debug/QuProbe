"""Unit tests for cirq.experiments.xeb_fitting."""

from __future__ import annotations

import dataclasses
import warnings
from concurrent import futures

import numpy as np
import pandas as pd
import pytest
import sympy

import cirq
from cirq.experiments import random_quantum_circuit_generation as rqcg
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
from cirq.experiments.xeb_simulation import simulate_2q_xeb_circuits

Q0, Q1 = cirq.LineQubit.range(2)
Q2, Q3 = cirq.LineQubit.range(2, 4)
PAIR01 = (Q0, Q1)
PAIR23 = (Q2, Q3)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_circuits(
    n_circuits: int = 2,
    depth: int = 8,
    theta: float | None = None,
    seed_offset: int = 0,
) -> list[cirq.Circuit]:
    """Build deterministic two-qubit XEB circuits on (Q0, Q1)."""
    if theta is None:
        factory = lambda a, b, _: cirq.SQRT_ISWAP(a, b)
    else:
        factory = lambda a, b, _: cirq.FSimGate(theta, 0.0)(a, b)
    return [
        rqcg.random_rotations_between_two_qubit_circuit(
            Q0, Q1, depth=depth, two_qubit_op_factory=factory, seed=seed_offset + i
        )
        for i in range(n_circuits)
    ]


def _sampled_df_from_simulation(
    circuits: list[cirq.Circuit],
    cycle_depths: list[int],
    pair=PAIR01,
    repetitions: int | None = None,
    seed: int = 0,
) -> pd.DataFrame:
    """Simulate circuits and produce a `sampled_df`-shaped DataFrame.

    If `repetitions` is None, the exact pure probabilities are used as the sampled
    probabilities (i.e. a noiseless, infinite-shot experiment).
    """
    sim_df = simulate_2q_xeb_circuits(circuits, cycle_depths)
    rng = np.random.RandomState(seed)
    sampled = []
    for pure in sim_df['pure_probs']:
        p = np.asarray(pure, dtype=float)
        if repetitions is None:
            sampled.append(p)
        else:
            sampled.append(rng.multinomial(repetitions, p) / repetitions)
    df = sim_df.copy()
    df['sampled_probs'] = sampled
    df['pair'] = [pair] * len(df)
    return df[['sampled_probs', 'pair']]


def _fidelity_df(
    pair=PAIR01,
    cycle_depths=(1, 2, 3, 4),
    fidelities=(0.9, 0.81, 0.729, 0.6561),
    layer_i: int | None = None,
    pair_i: int | None = None,
    fidelity_variance=None,
) -> pd.DataFrame:
    data: dict = {
        'cycle_depth': list(cycle_depths),
        'fidelity': list(fidelities),
        'pair': [pair] * len(cycle_depths),
    }
    if layer_i is not None:
        data['layer_i'] = [layer_i] * len(cycle_depths)
    if pair_i is not None:
        data['pair_i'] = [pair_i] * len(cycle_depths)
    if fidelity_variance is not None:
        data['fidelity_variance'] = list(fidelity_variance)
    return pd.DataFrame(data)


# ---------------------------------------------------------------------------
# Module-level symbols
# ---------------------------------------------------------------------------


def test_angle_symbols():
    assert THETA_SYMBOL.name == 'theta'
    assert ZETA_SYMBOL.name == 'zeta'
    assert CHI_SYMBOL.name == 'chi'
    assert GAMMA_SYMBOL.name == 'gamma'
    assert PHI_SYMBOL.name == 'phi'
    assert all(
        isinstance(s, sympy.Symbol)
        for s in (THETA_SYMBOL, ZETA_SYMBOL, CHI_SYMBOL, GAMMA_SYMBOL, PHI_SYMBOL)
    )


# ---------------------------------------------------------------------------
# phased_fsim_angles_from_gate / _try_defaults_from_unitary
# ---------------------------------------------------------------------------


def test_phased_fsim_angles_from_sqrt_iswap():
    angles = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP)
    assert angles['theta_default'] == pytest.approx(-np.pi / 4)
    for key in ('zeta_default', 'chi_default', 'gamma_default', 'phi_default'):
        assert angles[key] == 0.0
    assert set(angles) == {
        'theta_default',
        'zeta_default',
        'chi_default',
        'gamma_default',
        'phi_default',
    }


def test_phased_fsim_angles_from_sqrt_iswap_inv():
    angles = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP_INV)
    assert angles['theta_default'] == pytest.approx(np.pi / 4)
    assert angles['phi_default'] == 0.0


def test_phased_fsim_angles_from_fsim_gate():
    gate = cirq.FSimGate(theta=0.3, phi=0.4)
    angles = phased_fsim_angles_from_gate(gate)
    assert angles['theta_default'] == pytest.approx(0.3)
    assert angles['phi_default'] == pytest.approx(0.4)
    assert angles['zeta_default'] == 0.0
    assert angles['chi_default'] == 0.0
    assert angles['gamma_default'] == 0.0


def test_phased_fsim_angles_from_phased_fsim_gate():
    gate = cirq.PhasedFSimGate(theta=0.1, zeta=0.2, chi=0.3, gamma=0.4, phi=0.5)
    angles = phased_fsim_angles_from_gate(gate)
    assert angles == {
        'theta_default': pytest.approx(0.1),
        'zeta_default': pytest.approx(0.2),
        'chi_default': pytest.approx(0.3),
        'gamma_default': pytest.approx(0.4),
        'phi_default': pytest.approx(0.5),
    }


@pytest.mark.parametrize('gate', [cirq.CZ, cirq.ISWAP, cirq.SWAP])
def test_phased_fsim_angles_from_unitary_representable_gates(gate):
    angles = phased_fsim_angles_from_gate(gate)
    assert set(angles) == {
        'theta_default',
        'zeta_default',
        'chi_default',
        'gamma_default',
        'phi_default',
    }
    reconstructed = cirq.PhasedFSimGate(
        theta=angles['theta_default'],
        zeta=angles['zeta_default'],
        chi=angles['chi_default'],
        gamma=angles['gamma_default'],
        phi=angles['phi_default'],
    )
    assert np.allclose(cirq.unitary(reconstructed), cirq.unitary(gate), atol=1e-8)


def test_phased_fsim_angles_from_gate_unknown_raises():
    with pytest.raises(ValueError, match='Unknown default angles'):
        phased_fsim_angles_from_gate(cirq.CNOT)


def test_phased_fsim_angles_from_gate_no_unitary_raises():
    with pytest.raises(ValueError, match='Unknown default angles'):
        phased_fsim_angles_from_gate(cirq.MeasurementGate(1, 'm'))


def test_phased_fsim_angles_from_gate_random_unitary_raises():
    rng = np.random.RandomState(1234)
    gate = cirq.MatrixGate(cirq.testing.random_unitary(4, random_state=rng))
    with pytest.raises(ValueError, match='Unknown default angles'):
        phased_fsim_angles_from_gate(gate)


def test_try_defaults_from_unitary_none_for_no_unitary():
    assert _try_defaults_from_unitary(cirq.MeasurementGate(1, 'm')) is None


def test_try_defaults_from_unitary_none_for_non_phased_fsim():
    rng = np.random.RandomState(7)
    gate = cirq.MatrixGate(cirq.testing.random_unitary(4, random_state=rng))
    assert _try_defaults_from_unitary(gate) is None


@pytest.mark.parametrize('seed', [0, 1, 2, 3, 4])
def test_try_defaults_from_unitary_roundtrip_random_phased_fsim(seed):
    rng = np.random.RandomState(seed)
    angles = rng.uniform(-np.pi, np.pi, 5)
    gate = cirq.PhasedFSimGate(*angles)
    defaults = _try_defaults_from_unitary(gate)
    assert defaults is not None
    reconstructed = cirq.PhasedFSimGate(
        theta=defaults['theta_default'],
        phi=defaults['phi_default'],
        chi=defaults['chi_default'],
        zeta=defaults['zeta_default'],
        gamma=defaults['gamma_default'],
    )
    assert np.allclose(cirq.unitary(reconstructed), cirq.unitary(gate), atol=1e-8)


def test_try_defaults_from_unitary_zero_theta_sets_zeta_zero():
    # theta == 0 => cos(theta) == 0 => zeta is unconstrained and defaults to 0.
    gate = cirq.PhasedFSimGate(theta=0.0, phi=0.1, chi=0.2, zeta=0.3, gamma=0.4)
    defaults = _try_defaults_from_unitary(gate)
    assert defaults is not None
    assert defaults['zeta_default'] == 0
    assert defaults['theta_default'] == pytest.approx(0.0, abs=1e-8)
    assert defaults['phi_default'] == pytest.approx(0.1)
    assert defaults['gamma_default'] == pytest.approx(0.4)


def test_try_defaults_from_unitary_half_pi_theta_sets_chi_zero():
    # theta == pi/2 => sin(theta) == 0 => chi is unconstrained and defaults to 0.
    gate = cirq.PhasedFSimGate(theta=np.pi / 2, phi=0.1, chi=0.2, zeta=0.3, gamma=0.4)
    defaults = _try_defaults_from_unitary(gate)
    assert defaults is not None
    assert defaults['chi_default'] == 0
    assert defaults['theta_default'] == pytest.approx(np.pi / 2)
    assert defaults['zeta_default'] == pytest.approx(0.3)
    assert defaults['gamma_default'] == pytest.approx(0.4)
    assert defaults['phi_default'] == pytest.approx(0.1)


# ---------------------------------------------------------------------------
# XEBCharacterizationOptions abstract base class
# ---------------------------------------------------------------------------


def test_xeb_characterization_options_is_abstract():
    with pytest.raises(TypeError):
        XEBCharacterizationOptions()  # type: ignore[abstract]


def test_xeb_characterization_options_abstract_methods():
    assert XEBCharacterizationOptions.__abstractmethods__ == frozenset(
        {'should_parameterize', 'get_parameterized_gate', 'get_initial_simplex_and_names'}
    )


# ---------------------------------------------------------------------------
# XEBPhasedFSimCharacterizationOptions
# ---------------------------------------------------------------------------


def test_options_default_values():
    opts = XEBPhasedFSimCharacterizationOptions()
    assert opts.characterize_theta
    assert opts.characterize_zeta
    assert opts.characterize_chi
    assert opts.characterize_gamma
    assert opts.characterize_phi
    assert opts.theta_default is None
    assert opts.zeta_default is None
    assert opts.chi_default is None
    assert opts.gamma_default is None
    assert opts.phi_default is None


def test_options_is_frozen_dataclass():
    opts = XEBPhasedFSimCharacterizationOptions()
    assert dataclasses.is_dataclass(opts)
    with pytest.raises(dataclasses.FrozenInstanceError):
        opts.theta_default = 0.5  # type: ignore[misc]


def test_options_equality_and_hash():
    a = XEBPhasedFSimCharacterizationOptions(theta_default=0.1)
    b = XEBPhasedFSimCharacterizationOptions(theta_default=0.1)
    c = XEBPhasedFSimCharacterizationOptions(theta_default=0.2)
    assert a == b
    assert hash(a) == hash(b)
    assert a != c


def test_options_iter_angles_order():
    opts = XEBPhasedFSimCharacterizationOptions(
        theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5
    )
    assert list(opts._iter_angles()) == [
        (True, 0.1, THETA_SYMBOL),
        (True, 0.2, ZETA_SYMBOL),
        (True, 0.3, CHI_SYMBOL),
        (True, 0.4, GAMMA_SYMBOL),
        (True, 0.5, PHI_SYMBOL),
    ]


def test_options_iter_angles_for_characterization_filters():
    opts = XEBPhasedFSimCharacterizationOptions(
        characterize_theta=False,
        characterize_zeta=True,
        characterize_chi=False,
        characterize_gamma=True,
        characterize_phi=False,
        theta_default=0.1,
        zeta_default=0.2,
        chi_default=0.3,
        gamma_default=0.4,
        phi_default=0.5,
    )
    assert list(opts._iter_angles_for_characterization()) == [
        (0.2, ZETA_SYMBOL),
        (0.4, GAMMA_SYMBOL),
    ]


def test_options_defaults_set_false_when_none_set():
    assert XEBPhasedFSimCharacterizationOptions().defaults_set() is False


def test_options_defaults_set_true_when_all_set():
    opts = XEBPhasedFSimCharacterizationOptions(
        theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5
    )
    assert opts.defaults_set() is True


def test_options_defaults_set_partial_raises():
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1)
    with pytest.raises(ValueError, match=r"zeta.*chi.*gamma.*phi"):
        opts.defaults_set()


def test_options_defaults_set_partial_raises_even_when_uncharacterized():
    # `defaults_set` inspects all five angles, regardless of characterize_* flags.
    opts = XEBPhasedFSimCharacterizationOptions(
        characterize_zeta=False,
        characterize_chi=False,
        characterize_gamma=False,
        characterize_phi=False,
        theta_default=0.1,
    )
    with pytest.raises(ValueError, match='Some angles are set'):
        opts.defaults_set()


def test_options_get_initial_simplex_and_names():
    opts = XEBPhasedFSimCharacterizationOptions(
        theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5
    )
    simplex, names = opts.get_initial_simplex_and_names(initial_simplex_step_size=0.25)
    assert names == ['theta', 'zeta', 'chi', 'gamma', 'phi']
    assert simplex.shape == (6, 5)
    expected = np.array(
        [
            [0.1, 0.2, 0.3, 0.4, 0.5],
            [0.35, 0.2, 0.3, 0.4, 0.5],
            [0.1, 0.45, 0.3, 0.4, 0.5],
            [0.1, 0.2, 0.55, 0.4, 0.5],
            [0.1, 0.2, 0.3, 0.65, 0.5],
            [0.1, 0.2, 0.3, 0.4, 0.75],
        ]
    )
    assert np.allclose(simplex, expected)


def test_options_get_initial_simplex_default_step_size():
    opts = SqrtISwapXEBOptions()
    simplex, names = opts.get_initial_simplex_and_names()
    assert names == ['theta', 'zeta', 'chi', 'gamma', 'phi']
    assert simplex.shape == (6, 5)
    assert np.allclose(simplex[0], [-np.pi / 4, 0, 0, 0, 0])
    for i in range(1, 6):
        expected = simplex[0].copy()
        expected[i - 1] += 0.1
        assert np.allclose(simplex[i], expected)


def test_options_get_initial_simplex_subset_of_angles():
    opts = XEBPhasedFSimCharacterizationOptions(
        characterize_theta=False,
        characterize_zeta=True,
        characterize_chi=False,
        characterize_gamma=False,
        characterize_phi=True,
        theta_default=0.1,
        zeta_default=0.2,
        chi_default=0.3,
        gamma_default=0.4,
        phi_default=0.5,
    )
    simplex, names = opts.get_initial_simplex_and_names(initial_simplex_step_size=1.0)
    assert names == ['zeta', 'phi']
    assert np.allclose(simplex, [[0.2, 0.5], [1.2, 0.5], [0.2, 1.5]])


def test_options_get_initial_simplex_no_characterized_angles():
    opts = XEBPhasedFSimCharacterizationOptions(
        characterize_theta=False,
        characterize_zeta=False,
        characterize_chi=False,
        characterize_gamma=False,
        characterize_phi=False,
    )
    simplex, names = opts.get_initial_simplex_and_names()
    assert names == []
    assert simplex.shape == (1, 0)


def test_options_get_initial_simplex_missing_default_raises():
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1)
    with pytest.raises(ValueError, match='zeta_default was not set'):
        opts.get_initial_simplex_and_names()


def test_options_get_initial_simplex_ignores_missing_uncharacterized_default():
    opts = XEBPhasedFSimCharacterizationOptions(
        characterize_zeta=False,
        characterize_chi=False,
        characterize_gamma=False,
        characterize_phi=False,
        theta_default=0.1,
    )
    simplex, names = opts.get_initial_simplex_and_names()
    assert names == ['theta']
    assert np.allclose(simplex, [[0.1], [0.2]])


def test_options_get_parameterized_gate_all_symbols():
    opts = XEBPhasedFSimCharacterizationOptions()
    gate = opts.get_parameterized_gate()
    assert isinstance(gate, cirq.PhasedFSimGate)
    assert gate.theta == THETA_SYMBOL
    assert gate.zeta == ZETA_SYMBOL
    assert gate.chi == CHI_SYMBOL
    assert gate.gamma == GAMMA_SYMBOL
    assert gate.phi == PHI_SYMBOL


def test_options_get_parameterized_gate_mixed():
    opts = XEBPhasedFSimCharacterizationOptions(
        characterize_theta=False,
        characterize_zeta=True,
        characterize_chi=False,
        characterize_gamma=True,
        characterize_phi=False,
        theta_default=0.1,
        zeta_default=0.2,
        chi_default=0.3,
        gamma_default=0.4,
        phi_default=0.5,
    )
    gate = opts.get_parameterized_gate()
    assert gate.theta == 0.1
    assert gate.zeta == ZETA_SYMBOL
    assert gate.chi == 0.3
    assert gate.gamma == GAMMA_SYMBOL
    assert gate.phi == 0.5


def test_options_get_parameterized_gate_unset_default_raises():
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=False)
    with pytest.raises(TypeError):
        opts.get_parameterized_gate()


@pytest.mark.parametrize(
    'gate,expected',
    [
        (cirq.PhasedFSimGate(theta=0.1), True),
        (cirq.SQRT_ISWAP, True),
        (cirq.SQRT_ISWAP_INV, True),
        (cirq.ISWAP, True),
        (cirq.FSimGate(theta=0.1, phi=0.2), True),
        (cirq.CZ, False),
        (cirq.CNOT, False),
        (cirq.X, False),
        (cirq.MeasurementGate(1, 'm'), False),
    ],
)
def test_options_should_parameterize(gate, expected):
    op = gate.on(Q0, Q1) if gate.num_qubits() == 2 else gate.on(Q0)
    assert XEBPhasedFSimCharacterizationOptions.should_parameterize(op) is expected


def test_options_should_parameterize_is_static():
    # Callable on the class without an instance.
    assert XEBPhasedFSimCharacterizationOptions.should_parameterize(cirq.SQRT_ISWAP(Q0, Q1))


def test_options_with_defaults_from_gate_preserves_characterize_flags():
    opts = XEBPhasedFSimCharacterizationOptions(
        characterize_theta=False,
        characterize_zeta=True,
        characterize_chi=False,
        characterize_gamma=True,
        characterize_phi=False,
    )
    new_opts = opts.with_defaults_from_gate(cirq.SQRT_ISWAP)
    assert new_opts.characterize_theta is False
    assert new_opts.characterize_zeta is True
    assert new_opts.characterize_chi is False
    assert new_opts.characterize_gamma is True
    assert new_opts.characterize_phi is False
    assert new_opts.theta_default == pytest.approx(-np.pi / 4)
    assert new_opts.zeta_default == 0.0
    assert new_opts.chi_default == 0.0
    assert new_opts.gamma_default == 0.0
    assert new_opts.phi_default == 0.0


def test_options_with_defaults_from_gate_disregards_existing_defaults():
    opts = XEBPhasedFSimCharacterizationOptions(
        theta_default=9.9, zeta_default=9.9, chi_default=9.9, gamma_default=9.9, phi_default=9.9
    )
    new_opts = opts.with_defaults_from_gate(cirq.FSimGate(0.3, 0.4))
    assert new_opts.theta_default == pytest.approx(0.3)
    assert new_opts.phi_default == pytest.approx(0.4)
    assert new_opts.zeta_default == 0.0


def test_options_with_defaults_from_gate_custom_func():
    calls = []

    def custom(gate):
        calls.append(gate)
        return {
            'theta_default': 1.0,
            'zeta_default': 2.0,
            'chi_default': 3.0,
            'gamma_default': 4.0,
            'phi_default': 5.0,
        }

    opts = XEBPhasedFSimCharacterizationOptions()
    new_opts = opts.with_defaults_from_gate(cirq.CZ, gate_to_angles_func=custom)
    assert calls == [cirq.CZ]
    assert new_opts.theta_default == 1.0
    assert new_opts.phi_default == 5.0


def test_options_json_roundtrip():
    opts = SqrtISwapXEBOptions(characterize_chi=False)
    json_text = cirq.to_json(opts)
    assert 'XEBPhasedFSimCharacterizationOptions' in json_text
    roundtripped = cirq.read_json(json_text=json_text)
    assert roundtripped == opts


def test_options_json_dict_contents():
    opts = SqrtISwapXEBOptions()
    d = opts._json_dict_()
    assert d['characterize_theta'] is True
    assert d['theta_default'] == pytest.approx(-np.pi / 4)
    assert set(d) == {
        'characterize_theta',
        'characterize_zeta',
        'characterize_chi',
        'characterize_gamma',
        'characterize_phi',
        'theta_default',
        'zeta_default',
        'chi_default',
        'gamma_default',
        'phi_default',
    }


def test_sqrt_iswap_xeb_options():
    opts = SqrtISwapXEBOptions()
    assert isinstance(opts, XEBPhasedFSimCharacterizationOptions)
    assert opts.theta_default == pytest.approx(-np.pi / 4)
    assert opts.zeta_default == 0.0
    assert opts.chi_default == 0.0
    assert opts.gamma_default == 0.0
    assert opts.phi_default == 0.0
    assert opts.defaults_set() is True


def test_sqrt_iswap_xeb_options_kwargs_forwarded():
    opts = SqrtISwapXEBOptions(characterize_theta=False)
    assert opts.characterize_theta is False
    assert opts.characterize_zeta is True
    assert opts.theta_default == pytest.approx(-np.pi / 4)


# ---------------------------------------------------------------------------
# parameterize_circuit
# ---------------------------------------------------------------------------


def test_parameterize_circuit_replaces_two_qubit_gates():
    circuit = cirq.Circuit(
        [
            cirq.Moment([cirq.X(Q0), cirq.Y(Q1)]),
            cirq.Moment([cirq.SQRT_ISWAP(Q0, Q1)]),
            cirq.Moment([cirq.CZ(Q0, Q1)]),
            cirq.Moment([cirq.measure(Q0, Q1, key='m')]),
        ]
    )
    opts = SqrtISwapXEBOptions()
    out = parameterize_circuit(circuit, opts)
    assert len(out.moments) == len(circuit.moments)
    gates = [op.gate for op in out.all_operations()]
    assert gates[0] == cirq.X
    assert gates[1] == cirq.Y
    assert gates[2] == opts.get_parameterized_gate()
    assert gates[3] == cirq.CZ  # not a PhasedFSim-like gate
    assert isinstance(gates[4], cirq.MeasurementGate)


def test_parameterize_circuit_preserves_qubits_and_moment_structure():
    circuit = cirq.Circuit(
        [
            cirq.Moment([cirq.SQRT_ISWAP(Q0, Q1)]),
            cirq.Moment([cirq.X(Q0)]),
            cirq.Moment([cirq.SQRT_ISWAP(Q0, Q1)]),
        ]
    )
    opts = SqrtISwapXEBOptions()
    out = parameterize_circuit(circuit, opts)
    assert out.all_qubits() == circuit.all_qubits()
    assert [len(m.operations) for m in out.moments] == [1, 1, 1]
    assert out.moments[1].operations == circuit.moments[1].operations


def test_parameterize_circuit_empty_circuit():
    opts = SqrtISwapXEBOptions()
    out = parameterize_circuit(cirq.Circuit(), opts)
    assert out == cirq.Circuit()


def test_parameterize_circuit_with_target_gatefamily():
    circuit = cirq.Circuit(
        [
            cirq.Moment([cirq.CZ(Q0, Q1)]),
            cirq.Moment([cirq.SQRT_ISWAP(Q0, Q1)]),
            cirq.Moment([cirq.X(Q0)]),
        ]
    )
    opts = SqrtISwapXEBOptions()
    gf = cirq.GateFamily(cirq.CZ)
    out = parameterize_circuit(circuit, opts, target_gatefamily=gf)
    gates = [op.gate for op in out.all_operations()]
    assert gates[0] == opts.get_parameterized_gate()
    assert gates[1] == opts.get_parameterized_gate()
    assert gates[2] == cirq.X


def test_parameterize_circuit_with_target_gatefamily_union():
    circuit = cirq.Circuit(
        [
            cirq.Moment([cirq.CZ(Q0, Q1)]),
            cirq.Moment([cirq.SQRT_ISWAP(Q0, Q1)]),
            cirq.Moment([cirq.CNOT(Q0, Q1)]),
        ]
    )
    opts = SqrtISwapXEBOptions()
    gf = cirq.GateFamily(cirq.CZ) | cirq.GateFamily(cirq.CNOT)
    out = parameterize_circuit(circuit, opts, target_gatefamily=gf)
    gates = [op.gate for op in out.all_operations()]
    assert gates[0] == opts.get_parameterized_gate()
    assert gates[1] == opts.get_parameterized_gate()
    assert gates[2] == opts.get_parameterized_gate()


def test_parameterize_circuit_with_custom_options():
    class CustomOptions(XEBCharacterizationOptions):
        @staticmethod
        def should_parameterize(op: cirq.Operation) -> bool:
            return isinstance(op.gate, cirq.CZPowGate)

        def get_parameterized_gate(self) -> cirq.Gate:
            return cirq.PhasedFSimGate(theta=0.1)

        def get_initial_simplex_and_names(self, initial_simplex_step_size: float = 0.1):
            return np.array([[0.1], [0.1 + initial_simplex_step_size]]), ['theta']

    circuit = cirq.Circuit(
        [
            cirq.Moment([cirq.CZ(Q0, Q1)]),
            cirq.Moment([cirq.SQRT_ISWAP(Q0, Q1)]),
        ]
    )
    out = parameterize_circuit(circuit, CustomOptions())
    gates = [op.gate for op in out.all_operations()]
    assert gates[0] == cirq.PhasedFSimGate(theta=0.1)
    assert gates[1] == cirq.SQRT_ISWAP


# ---------------------------------------------------------------------------
# benchmark_2q_xeb_fidelities
# ---------------------------------------------------------------------------


def test_benchmark_perfect_fidelity_with_exact_probabilities():
    circuits = _make_circuits(n_circuits=2, depth=6)
    cycle_depths = [1, 2, 3]
    sampled_df = _sampled_df_from_simulation(circuits, cycle_depths)
    result = benchmark_2q_xeb_fidelities(sampled_df, circuits, cycle_depths)
    assert list(result.columns) == ['cycle_depth', 'fidelity', 'fidelity_variance', 'pair']
    assert list(result['cycle_depth']) == cycle_depths
    assert np.allclose(result['fidelity'].to_numpy(), 1.0, atol=1e-8)
    assert (result['fidelity_variance'].to_numpy() >= 0).all()


def test_benchmark_matches_manual_least_squares_estimate():
    circuits = _make_circuits(n_circuits=2, depth=6)
    cycle_depths = [1, 2]
    sim_df = simulate_2q_xeb_circuits(circuits, cycle_depths)
    sampled = [
        np.array([0.1, 0.2, 0.3, 0.4]),
        np.array([0.4, 0.3, 0.2, 0.1]),
        np.array([0.25, 0.25, 0.25, 0.25]),
        np.array([0.7, 0.1, 0.1, 0.1]),
    ]
    sampled_df = sim_df.copy()
    sampled_df['sampled_probs'] = sampled
    sampled_df['pair'] = [PAIR01] * len(sampled_df)
    sampled_df = sampled_df[['sampled_probs', 'pair']]

    result = benchmark_2q_xeb_fidelities(sampled_df, circuits, cycle_depths)

    pure = np.array([np.asarray(p, dtype=float) for p in sim_df['pure_probs']])
    samp = np.array(sampled)
    e_u = np.sum(pure**2, axis=1)
    u_u = np.sum(pure, axis=1) / 4
    m_u = np.sum(pure * samp, axis=1)
    var_m_u = np.sum(pure**3 * (1 - pure), axis=1)
    x = e_u - u_u
    y = m_u - u_u

    depths = sim_df.index.get_level_values('cycle_depth')
    for idx, depth in enumerate(cycle_depths):
        mask = depths == depth
        expected_fid = (x[mask] * y[mask]).sum() / (x[mask] ** 2).sum()
        expected_var = (var_m_u[mask] * x[mask] ** 2).sum() / (x[mask] ** 2).sum() ** 2
        assert result['fidelity'].iloc[idx] == pytest.approx(expected_fid)
        assert result['fidelity_variance'].iloc[idx] == pytest.approx(expected_var)


def test_benchmark_defaults_to_all_cycle_depths_in_sampled_df():
    circuits = _make_circuits(n_circuits=2, depth=6)
    cycle_depths = [1, 2, 3]
    sampled_df = _sampled_df_from_simulation(circuits, cycle_depths)
    result = benchmark_2q_xeb_fidelities(sampled_df, circuits)
    assert list(result['cycle_depth']) == cycle_depths


def test_benchmark_subset_of_cycle_depths():
    circuits = _make_circuits(n_circuits=2, depth=6)
    cycle_depths = [1, 2, 3]
    sampled_df = _sampled_df_from_simulation(circuits, cycle_depths)
    result = benchmark_2q_xeb_fidelities(sampled_df, circuits, cycle_depths=[1, 3])
    assert list(result['cycle_depth']) == [1, 3]


def test_benchmark_empty_cycle_depths_raises():
    circuits = _make_circuits(n_circuits=2, depth=6)
    sampled_df = _sampled_df_from_simulation(circuits, [1, 2])
    with pytest.raises(ValueError, match='non-empty array_like'):
        benchmark_2q_xeb_fidelities(sampled_df, circuits, cycle_depths=[])


def test_benchmark_missing_cycle_depths_raises():
    circuits = _make_circuits(n_circuits=2, depth=6)
    sampled_df = _sampled_df_from_simulation(circuits, [1, 2])
    with pytest.raises(ValueError, match='not available in `sampled_df`'):
        benchmark_2q_xeb_fidelities(sampled_df, circuits, cycle_depths=[1, 100])


def test_benchmark_pair_must_be_unique_within_group():
    circuits = _make_circuits(n_circuits=2, depth=6)
    cycle_depths = [1, 2]
    sampled_df = _sampled_df_from_simulation(circuits, cycle_depths)
    sampled_df = sampled_df.copy()
    sampled_df['pair'] = [PAIR01 if i % 2 == 0 else (Q1, Q0) for i in range(len(sampled_df))]
    with pytest.raises(AssertionError, match='multiple'):
        benchmark_2q_xeb_fidelities(sampled_df, circuits, cycle_depths)


def test_benchmark_without_pair_column():
    circuits = _make_circuits(n_circuits=2, depth=6)
    cycle_depths = [1, 2]
    sampled_df = _sampled_df_from_simulation(circuits, cycle_depths).drop(columns=['pair'])
    result = benchmark_2q_xeb_fidelities(sampled_df, circuits, cycle_depths)
    assert list(result.columns) == ['cycle_depth', 'fidelity', 'fidelity_variance']


def test_benchmark_groups_by_layer_and_pair_i():
    circuits = _make_circuits(n_circuits=2, depth=6)
    cycle_depths = [1, 2]
    sampled_df = _sampled_df_from_simulation(circuits, cycle_depths)
    sampled_df = sampled_df.copy()
    sampled_df['layer_i'] = 0
    sampled_df['pair_i'] = 0
    result = benchmark_2q_xeb_fidelities(sampled_df, circuits, cycle_depths)
    assert list(result.columns) == [
        'layer_i',
        'pair_i',
        'cycle_depth',
        'fidelity',
        'fidelity_variance',
        'pair',
    ]
    assert list(result['layer_i']) == [0, 0]
    assert list(result['pair_i']) == [0, 0]


def test_benchmark_with_param_resolver():
    theta_true = -np.pi / 4 + 0.1
    circuits = _make_circuits(n_circuits=2, depth=8, theta=theta_true)
    cycle_depths = [2, 4]
    sampled_df = _sampled_df_from_simulation(circuits, cycle_depths)
    opts = SqrtISwapXEBOptions()
    param_circuits = [parameterize_circuit(c, opts) for c in circuits]

    matched = benchmark_2q_xeb_fidelities(
        sampled_df,
        param_circuits,
        cycle_depths,
        param_resolver={'theta': theta_true, 'zeta': 0, 'chi': 0, 'gamma': 0, 'phi': 0},
    )
    assert np.allclose(matched['fidelity'].to_numpy(), 1.0, atol=1e-8)

    mismatched = benchmark_2q_xeb_fidelities(
        sampled_df,
        param_circuits,
        cycle_depths,
        param_resolver={'theta': theta_true + 0.5, 'zeta': 0, 'chi': 0, 'gamma': 0, 'phi': 0},
    )
    assert (mismatched['fidelity'].to_numpy() < 0.99).all()


def test_benchmark_with_pool_matches_serial():
    circuits = _make_circuits(n_circuits=2, depth=6)
    cycle_depths = [1, 2]
    sampled_df = _sampled_df_from_simulation(circuits, cycle_depths, repetitions=200, seed=11)
    serial = benchmark_2q_xeb_fidelities(sampled_df, circuits, cycle_depths)
    with futures.ThreadPoolExecutor(max_workers=2) as pool:
        parallel = benchmark_2q_xeb_fidelities(sampled_df, circuits, cycle_depths, pool=pool)
    assert np.allclose(serial['fidelity'], parallel['fidelity'])
    assert np.allclose(serial['fidelity_variance'], parallel['fidelity_variance'])


# ---------------------------------------------------------------------------
# characterize_phased_fsim_parameters_with_xeb
# ---------------------------------------------------------------------------


def _theta_only_options() -> XEBPhasedFSimCharacterizationOptions:
    return SqrtISwapXEBOptions(
        characterize_zeta=False,
        characterize_chi=False,
        characterize_gamma=False,
        characterize_phi=False,
    )


def test_characterize_recovers_theta_from_noiseless_data():
    theta_true = -np.pi / 4 + 0.1
    circuits = _make_circuits(n_circuits=2, depth=8, theta=theta_true)
    cycle_depths = [2, 4]
    sampled_df = _sampled_df_from_simulation(circuits, cycle_depths)
    opts = _theta_only_options()
    param_circuits = [parameterize_circuit(c, opts) for c in circuits]

    result = characterize_phased_fsim_parameters_with_xeb(
        sampled_df, param_circuits, cycle_depths, opts, xatol=1e-3, fatol=1e-3, verbose=False
    )
    assert isinstance(result, XEBCharacterizationResult)
    assert set(result.optimization_results) == {PAIR01}
    assert set(result.final_params) == {PAIR01}
    assert set(result.final_params[PAIR01]) == {'theta'}
    assert result.final_params[PAIR01]['theta'] == pytest.approx(theta_true, abs=1e-2)
    assert list(result.fidelities_df.columns) == [
        'cycle_depth',
        'fidelity',
        'fidelity_variance',
        'pair',
    ]
    assert list(result.fidelities_df['cycle_depth']) == cycle_depths


def test_characterize_optimization_result_consistent_with_fidelities():
    theta_true = -np.pi / 4 + 0.1
    circuits = _make_circuits(n_circuits=2, depth=8, theta=theta_true)
    cycle_depths = [2, 4]
    sampled_df = _sampled_df_from_simulation(circuits, cycle_depths)
    opts = _theta_only_options()
    param_circuits = [parameterize_circuit(c, opts) for c in circuits]

    result = characterize_phased_fsim_parameters_with_xeb(
        sampled_df, param_circuits, cycle_depths, opts, xatol=1e-3, fatol=1e-3, verbose=False
    )
    opt_result = result.optimization_results[PAIR01]
    assert opt_result.success
    # Loss is `1 - mean fidelity` at the final parameters.
    assert opt_result.fun == pytest.approx(
        1.0 - result.fidelities_df['fidelity'].mean(), abs=1e-8
    )
    assert np.allclose(opt_result.x, [result.final_params[PAIR01]['theta']])


def test_characterize_improves_over_initial_default():
    theta_true = -np.pi / 4 + 0.1
    circuits = _make_circuits(n_circuits=2, depth=8, theta=theta_true)
    cycle_depths = [2, 4]
    sampled_df = _sampled_df_from_simulation(circuits, cycle_depths)
    opts = _theta_only_options()
    param_circuits = [parameterize_circuit(c, opts) for c in circuits]

    result = characterize_phased_fsim_parameters_with_xeb(
        sampled_df, param_circuits, cycle_depths, opts, xatol=1e-3, fatol=1e-3, verbose=False
    )
    initial = benchmark_2q_xeb_fidelities(
        sampled_df, param_circuits, cycle_depths, param_resolver={'theta': -np.pi / 4}
    )
    assert result.fidelities_df['fidelity'].mean() > initial['fidelity'].mean()


def test_characterize_verbose_prints_progress(capsys):
    theta_true = -np.pi / 4 + 0.1
    circuits = _make_circuits(n_circuits=2, depth=8, theta=theta_true)
    cycle_depths = [2, 4]
    sampled_df = _sampled_df_from_simulation(circuits, cycle_depths)
    opts = _theta_only_options()
    param_circuits = [parameterize_circuit(c, opts) for c in circuits]

    characterize_phased_fsim_parameters_with_xeb(
        sampled_df, param_circuits, cycle_depths, opts, xatol=1e-2, fatol=1e-2, verbose=True
    )
    captured = capsys.readouterr()
    assert 'Simulating with theta' in captured.out
    assert 'Loss:' in captured.out


def test_characterize_requires_single_pair():
    circuits = _make_circuits(n_circuits=2, depth=8)
    cycle_depths = [2, 4]
    sampled_df = _sampled_df_from_simulation(circuits, cycle_depths)
    sampled_df = sampled_df.copy()
    sampled_df['pair'] = [PAIR01] * 2 + [PAIR23] * 2
    opts = _theta_only_options()
    param_circuits = [parameterize_circuit(c, opts) for c in circuits]
    with pytest.raises(ValueError, match='too many values to unpack'):
        characterize_phased_fsim_parameters_with_xeb(
            sampled_df, param_circuits, cycle_depths, opts, verbose=False
        )


def test_characterize_with_pool_matches_serial():
    theta_true = -np.pi / 4 + 0.1
    circuits = _make_circuits(n_circuits=2, depth=8, theta=theta_true)
    cycle_depths = [2, 4]
    sampled_df = _sampled_df_from_simulation(circuits, cycle_depths)
    opts = _theta_only_options()
    param_circuits = [parameterize_circuit(c, opts) for c in circuits]

    serial = characterize_phased_fsim_parameters_with_xeb(
        sampled_df, param_circuits, cycle_depths, opts, xatol=1e-3, fatol=1e-3, verbose=False
    )
    with futures.ThreadPoolExecutor(max_workers=2) as pool:
        parallel = characterize_phased_fsim_parameters_with_xeb(
            sampled_df,
            param_circuits,
            cycle_depths,
            opts,
            xatol=1e-3,
            fatol=1e-3,
            verbose=False,
            pool=pool,
        )
    assert parallel.final_params[PAIR01]['theta'] == pytest.approx(
        serial.final_params[PAIR01]['theta']
    )


def test_characterize_multiple_parameters():
    theta_true = -np.pi / 4 + 0.05
    circuits = _make_circuits(n_circuits=2, depth=8, theta=theta_true)
    cycle_depths = [2, 4]
    sampled_df = _sampled_df_from_simulation(circuits, cycle_depths)
    opts = dataclasses.replace(_theta_only_options(), characterize_phi=True)
    param_circuits = [parameterize_circuit(c, opts) for c in circuits]

    result = characterize_phased_fsim_parameters_with_xeb(
        sampled_df, param_circuits, cycle_depths, opts, xatol=1e-2, fatol=1e-2, verbose=False
    )
    assert set(result.final_params[PAIR01]) == {'theta', 'phi'}
    assert result.final_params[PAIR01]['theta'] == pytest.approx(theta_true, abs=5e-2)


# ---------------------------------------------------------------------------
# _CharacterizePhasedFsimParametersWithXebClosure
# ---------------------------------------------------------------------------


def test_closure_is_frozen_dataclass():
    opts = _theta_only_options()
    closure = _CharacterizePhasedFsimParametersWithXebClosure(
        parameterized_circuits=[], cycle_depths=[1], options=opts
    )
    assert dataclasses.is_dataclass(closure)
    assert closure.initial_simplex_step_size == 0.1
    assert closure.xatol == 1e-3
    assert closure.fatol == 1e-3
    with pytest.raises(dataclasses.FrozenInstanceError):
        closure.xatol = 1.0  # type: ignore[misc]


def test_closure_call_returns_characterization_result():
    theta_true = -np.pi / 4 + 0.1
    circuits = _make_circuits(n_circuits=2, depth=8, theta=theta_true)
    cycle_depths = [2, 4]
    sampled_df = _sampled_df_from_simulation(circuits, cycle_depths)
    opts = _theta_only_options()
    param_circuits = [parameterize_circuit(c, opts) for c in circuits]
    closure = _CharacterizePhasedFsimParametersWithXebClosure(
        parameterized_circuits=param_circuits,
        cycle_depths=cycle_depths,
        options=opts,
        xatol=1e-3,
        fatol=1e-3,
    )
    result = closure(sampled_df)
    assert isinstance(result, XEBCharacterizationResult)
    assert set(result.final_params) == {PAIR01}
    assert result.final_params[PAIR01]['theta'] == pytest.approx(theta_true, abs=1e-2)


# ---------------------------------------------------------------------------
# characterize_phased_fsim_parameters_with_xeb_by_pair
# ---------------------------------------------------------------------------


def _two_pair_sampled_df(circuits, cycle_depths, repetitions=None):
    df01 = _sampled_df_from_simulation(circuits, cycle_depths, pair=PAIR01, repetitions=repetitions)
    df23 = _sampled_df_from_simulation(circuits, cycle_depths, pair=PAIR23, repetitions=repetitions)
    return pd.concat([df01, df23])


def test_characterize_by_pair_handles_multiple_pairs():
    theta_true = -np.pi / 4 + 0.1
    circuits = _make_circuits(n_circuits=2, depth=8, theta=theta_true)
    cycle_depths = [2, 4]
    sampled_df = _two_pair_sampled_df(circuits, cycle_depths)
    opts = _theta_only_options()
    param_circuits = [parameterize_circuit(c, opts) for c in circuits]

    result = characterize_phased_fsim_parameters_with_xeb_by_pair(
        sampled_df, param_circuits, cycle_depths, opts, xatol=1e-3, fatol=1e-3
    )
    assert set(result.optimization_results) == {PAIR01, PAIR23}
    assert set(result.final_params) == {PAIR01, PAIR23}
    for pair in (PAIR01, PAIR23):
        assert result.final_params[pair]['theta'] == pytest.approx(theta_true, abs=1e-2)
    assert len(result.fidelities_df) == 4
    assert set(result.fidelities_df['pair']) == {PAIR01, PAIR23}
    assert list(result.fidelities_df['cycle_depth']) == [2, 4, 2, 4]


def test_characterize_by_pair_with_pool_matches_serial():
    theta_true = -np.pi / 4 + 0.1
    circuits = _make_circuits(n_circuits=2, depth=8, theta=theta_true)
    cycle_depths = [2, 4]
    sampled_df = _two_pair_sampled_df(circuits, cycle_depths)
    opts = _theta_only_options()
    param_circuits = [parameterize_circuit(c, opts) for c in circuits]

    serial = characterize_phased_fsim_parameters_with_xeb_by_pair(
        sampled_df, param_circuits, cycle_depths, opts, xatol=1e-3, fatol=1e-3
    )
    with futures.ThreadPoolExecutor(max_workers=2) as pool:
        parallel = characterize_phased_fsim_parameters_with_xeb_by_pair(
            sampled_df, param_circuits, cycle_depths, opts, xatol=1e-3, fatol=1e-3, pool=pool
        )
    for pair in (PAIR01, PAIR23):
        assert parallel.final_params[pair]['theta'] == pytest.approx(
            serial.final_params[pair]['theta']
        )
    assert np.allclose(parallel.fidelities_df['fidelity'], serial.fidelities_df['fidelity'])


def test_characterize_by_pair_single_pair():
    theta_true = -np.pi / 4 + 0.1
    circuits = _make_circuits(n_circuits=2, depth=8, theta=theta_true)
    cycle_depths = [2, 4]
    sampled_df = _sampled_df_from_simulation(circuits, cycle_depths)
    opts = _theta_only_options()
    param_circuits = [parameterize_circuit(c, opts) for c in circuits]

    result = characterize_phased_fsim_parameters_with_xeb_by_pair(
        sampled_df, param_circuits, cycle_depths, opts, xatol=1e-3, fatol=1e-3
    )
    assert set(result.final_params) == {PAIR01}


# ---------------------------------------------------------------------------
# XEBCharacterizationResult
# ---------------------------------------------------------------------------


def test_characterization_result_is_frozen_dataclass():
    result = XEBCharacterizationResult(
        optimization_results={}, final_params={}, fidelities_df=pd.DataFrame()
    )
    assert dataclasses.is_dataclass(result)
    assert result.optimization_results == {}
    assert result.final_params == {}
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.final_params = {}  # type: ignore[misc]


# ---------------------------------------------------------------------------
# exponential_decay / _fit_exponential_decay
# ---------------------------------------------------------------------------


def test_exponential_decay_scalar():
    assert exponential_decay(3, 0.5, 0.9) == pytest.approx(0.5 * 0.9**3)


def test_exponential_decay_array():
    depths = np.array([0, 1, 2, 3])
    result = exponential_decay(depths, 0.5, 0.9)
    assert np.allclose(result, 0.5 * 0.9**depths)


def test_exponential_decay_zero_depth_is_scale():
    assert exponential_decay(0, 0.7, 0.3) == pytest.approx(0.7)


def test_fit_exponential_decay_exact_recovery():
    depths = np.array([1, 2, 3, 4])
    fids = 0.99 * 0.9**depths
    a, layer_fid, a_std, layer_fid_std = _fit_exponential_decay(depths, fids)
    assert a == pytest.approx(0.99, abs=1e-5)
    assert layer_fid == pytest.approx(0.9, abs=1e-5)
    assert a_std < 1e-3
    assert layer_fid_std < 1e-3


def test_fit_exponential_decay_returns_four_values():
    result = _fit_exponential_decay(np.array([1, 2, 3]), np.array([0.9, 0.81, 0.729]))
    assert len(result) == 4
    assert all(np.isscalar(v) for v in result)


def test_fit_exponential_decay_no_positive_values():
    a, layer_fid, a_std, layer_fid_std = _fit_exponential_decay(
        np.array([1, 2, 3]), np.array([0.0, 0.0, 0.0])
    )
    assert (a, layer_fid) == (0, 0)
    assert a_std == np.inf
    assert layer_fid_std == np.inf


def test_fit_exponential_decay_single_positive_value():
    a, layer_fid, a_std, layer_fid_std = _fit_exponential_decay(
        np.array([1, 2, 3]), np.array([0.5, 0.0, -0.2])
    )
    assert (a, layer_fid) == (0, 0)
    assert a_std == np.inf
    assert layer_fid_std == np.inf


def test_fit_exponential_decay_handles_negative_fidelities():
    depths = np.array([1, 2, 3, 4])
    fids = np.array([0.9, 0.81, 0.0, -0.1])
    a, layer_fid, a_std, layer_fid_std = _fit_exponential_decay(depths, fids)
    assert 0 <= a <= 1
    assert 0 <= layer_fid <= 1
    assert np.isfinite(a_std)
    assert np.isfinite(layer_fid_std)


def test_fit_exponential_decay_accepts_lists():
    a, layer_fid, _, _ = _fit_exponential_decay([1, 2, 3, 4], [0.9, 0.81, 0.729, 0.6561])
    assert layer_fid == pytest.approx(0.9, abs=1e-5)


def test_fit_exponential_decay_two_points():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        a, layer_fid, a_std, layer_fid_std = _fit_exponential_decay(
            np.array([1, 2]), np.array([0.9, 0.81])
        )
    assert layer_fid == pytest.approx(0.9, abs=1e-5)
    assert np.isinf(a_std) or a_std > 1e-3


# ---------------------------------------------------------------------------
# fit_exponential_decays
# ---------------------------------------------------------------------------


def test_fit_exponential_decays_single_pair():
    df = _fidelity_df()
    fit = fit_exponential_decays(df)
    assert list(fit.columns) == [
        'a',
        'layer_fid',
        'cycle_depths',
        'fidelities',
        'a_std',
        'layer_fid_std',
    ]
    assert list(fit.index) == [PAIR01]
    assert fit.index.name == 'pair'
    row = fit.iloc[0]
    assert row['a'] == pytest.approx(1.0, abs=1e-4)
    assert row['layer_fid'] == pytest.approx(0.9, abs=1e-4)
    assert np.allclose(row['cycle_depths'], [1, 2, 3, 4])
    assert np.allclose(row['fidelities'], [0.9, 0.81, 0.729, 0.6561])


def test_fit_exponential_decays_multiple_pairs():
    df = pd.concat(
        [
            _fidelity_df(pair=PAIR01, fidelities=(0.9, 0.81, 0.729, 0.6561)),
            _fidelity_df(pair=PAIR23, fidelities=(0.8, 0.64, 0.512, 0.4096)),
        ],
        ignore_index=True,
    )
    fit = fit_exponential_decays(df)
    assert set(fit.index) == {PAIR01, PAIR23}
    assert fit.loc[PAIR01, 'layer_fid'] == pytest.approx(0.9, abs=1e-4)
    assert fit.loc[PAIR23, 'layer_fid'] == pytest.approx(0.8, abs=1e-4)


def test_fit_exponential_decays_with_layer_and_pair_i():
    df = pd.concat(
        [
            _fidelity_df(pair=PAIR01, layer_i=0, pair_i=0),
            _fidelity_df(pair=PAIR23, layer_i=0, pair_i=1),
        ],
        ignore_index=True,
    )
    fit = fit_exponential_decays(df)
    assert list(fit.index.names) == ['layer_i', 'pair_i', 'pair']
    assert len(fit) == 2
    assert fit.loc[(0, 0, PAIR01), 'layer_fid'] == pytest.approx(0.9, abs=1e-4)
    assert fit.loc[(0, 1, PAIR23), 'layer_fid'] == pytest.approx(0.9, abs=1e-4)


def test_fit_exponential_decays_without_fidelity_variance():
    df = _fidelity_df()
    fit = fit_exponential_decays(df)
    a_std = fit.iloc[0]['a_std']
    layer_fid_std = fit.iloc[0]['layer_fid_std']
    assert np.ndim(layer_fid_std) == 0
    assert np.isfinite(layer_fid_std)
    assert np.isfinite(a_std)


def test_fit_exponential_decays_includes_fidelity_variance():
    variances = [0.01, 0.02, 0.03, 0.04]
    df = _fidelity_df(fidelity_variance=variances)
    fit = fit_exponential_decays(df)
    row = fit.iloc[0]
    assert np.allclose(row['layer_fid_std'], np.sqrt(np.array(variances)), atol=1e-3)


def test_fit_exponential_decays_all_nonpositive_fidelities():
    df = _fidelity_df(fidelities=(0.0, 0.0, 0.0, 0.0))
    fit = fit_exponential_decays(df)
    row = fit.iloc[0]
    assert row['a'] == 0
    assert row['layer_fid'] == 0
    assert row['a_std'] == np.inf
    assert row['layer_fid_std'] == np.inf


# ---------------------------------------------------------------------------
# before_and_after_characterization
# ---------------------------------------------------------------------------


def test_before_and_after_characterization_columns_and_index():
    fids_0 = _fidelity_df(pair=PAIR01)
    fids_c = _fidelity_df(pair=PAIR01, fidelities=(0.95, 0.9025, 0.857375, 0.81450625))
    result = XEBCharacterizationResult(
        optimization_results={},
        final_params={PAIR01: {'theta': 0.1, 'phi': 0.2}},
        fidelities_df=fids_c,
    )
    joined = before_and_after_characterization(fids_0, result)
    assert list(joined.index) == [PAIR01]
    assert joined.index.name == 'pair'
    for col in ('a_0', 'layer_fid_0', 'a_c', 'layer_fid_c', 'characterized_angles'):
        assert col in joined.columns
    assert joined.loc[PAIR01, 'layer_fid_0'] == pytest.approx(0.9, abs=1e-4)
    assert joined.loc[PAIR01, 'layer_fid_c'] == pytest.approx(0.95, abs=1e-4)
    assert joined.loc[PAIR01, 'characterized_angles'] == {'theta': 0.1, 'phi': 0.2}
    assert joined.loc[PAIR01, 'theta'] == pytest.approx(0.1)
    assert joined.loc[PAIR01, 'phi'] == pytest.approx(0.2)


def test_before_and_after_characterization_multiple_pairs():
    fids_0 = pd.concat(
        [
            _fidelity_df(pair=PAIR01, layer_i=0, pair_i=0),
            _fidelity_df(pair=PAIR23, layer_i=0, pair_i=1),
        ],
        ignore_index=True,
    )
    fids_c = pd.concat(
        [
            _fidelity_df(pair=PAIR01, layer_i=0, pair_i=0),
            _fidelity_df(pair=PAIR23, layer_i=0, pair_i=1),
        ],
        ignore_index=True,
    )
    result = XEBCharacterizationResult(
        optimization_results={},
        final_params={PAIR01: {'theta': 0.1}, PAIR23: {'theta': 0.2}},
        fidelities_df=fids_c,
    )
    joined = before_and_after_characterization(fids_0, result)
    assert set(joined.index) == {PAIR01, PAIR23}
    assert joined.loc[PAIR01, 'theta'] == pytest.approx(0.1)
    assert joined.loc[PAIR23, 'theta'] == pytest.approx(0.2)
    assert 'layer_i' in joined.columns
    assert 'pair_i' in joined.columns


def test_before_and_after_characterization_missing_pair_raises():
    fids_0 = pd.concat(
        [_fidelity_df(pair=PAIR01), _fidelity_df(pair=PAIR23)], ignore_index=True
    )
    result = XEBCharacterizationResult(
        optimization_results={},
        final_params={PAIR01: {'theta': 0.1}},
        fidelities_df=_fidelity_df(pair=PAIR01),
    )
    with pytest.raises(KeyError):
        before_and_after_characterization(fids_0, result)


def test_before_and_after_characterization_end_to_end():
    theta_true = -np.pi / 4 + 0.1
    circuits = _make_circuits(n_circuits=2, depth=8, theta=theta_true)
    cycle_depths = [2, 4]
    sampled_df = _sampled_df_from_simulation(circuits, cycle_depths)
    opts = _theta_only_options()
    param_circuits = [parameterize_circuit(c, opts) for c in circuits]

    fids_0 = benchmark_2q_xeb_fidelities(sampled_df, circuits, cycle_depths)
    result = characterize_phased_fsim_parameters_with_xeb(
        sampled_df, param_circuits, cycle_depths, opts, xatol=1e-3, fatol=1e-3, verbose=False
    )
    joined = before_and_after_characterization(fids_0, result)
    assert list(joined.index) == [PAIR01]
    assert joined.loc[PAIR01, 'theta'] == pytest.approx(theta_true, abs=1e-2)
    assert joined.loc[PAIR01, 'layer_fid_c'] >= joined.loc[PAIR01, 'layer_fid_0'] - 1e-6
