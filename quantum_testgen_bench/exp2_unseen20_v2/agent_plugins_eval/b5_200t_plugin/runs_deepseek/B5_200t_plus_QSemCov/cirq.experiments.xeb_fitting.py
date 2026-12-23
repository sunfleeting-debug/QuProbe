from __future__ import annotations

# === Segment 0 ===
"""Unit tests for cirq.experiments.xeb_fitting."""
import dataclasses
import warnings
from concurrent import futures
import numpy as np
import pandas as pd
import pytest
import sympy
import cirq
from cirq.experiments import random_quantum_circuit_generation as rqcg
from cirq.experiments.xeb_fitting import CHI_SYMBOL, GAMMA_SYMBOL, PHI_SYMBOL, THETA_SYMBOL, ZETA_SYMBOL, SqrtISwapXEBOptions, XEBCharacterizationOptions, XEBCharacterizationResult, XEBPhasedFSimCharacterizationOptions, _CharacterizePhasedFsimParametersWithXebClosure, _fit_exponential_decay, _try_defaults_from_unitary, before_and_after_characterization, benchmark_2q_xeb_fidelities, characterize_phased_fsim_parameters_with_xeb, characterize_phased_fsim_parameters_with_xeb_by_pair, exponential_decay, fit_exponential_decays, parameterize_circuit, phased_fsim_angles_from_gate
from cirq.experiments.xeb_simulation import simulate_2q_xeb_circuits
Q0, Q1 = cirq.LineQubit.range(2)
Q2, Q3 = cirq.LineQubit.range(2, 4)
PAIR01 = (Q0, Q1)
PAIR23 = (Q2, Q3)

def _make_circuits(n_circuits: int=2, depth: int=8, theta: float | None=None, seed_offset: int=0) -> list[cirq.Circuit]:
    """Build deterministic two-qubit XEB circuits on (Q0, Q1)."""
    if theta is None:
        factory = lambda a, b, _: cirq.SQRT_ISWAP(a, b)
    else:
        factory = lambda a, b, _: cirq.FSimGate(theta, 0.0)(a, b)
    return [rqcg.random_rotations_between_two_qubit_circuit(Q0, Q1, depth=depth, two_qubit_op_factory=factory, seed=seed_offset + i) for i in range(n_circuits)]

def _sampled_df_from_simulation(circuits: list[cirq.Circuit], cycle_depths: list[int], pair=PAIR01, repetitions: int | None=None, seed: int=0) -> pd.DataFrame:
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

def _fidelity_df(pair=PAIR01, cycle_depths=(1, 2, 3, 4), fidelities=(0.9, 0.81, 0.729, 0.6561), layer_i: int | None=None, pair_i: int | None=None, fidelity_variance=None) -> pd.DataFrame:
    data: dict = {'cycle_depth': list(cycle_depths), 'fidelity': list(fidelities), 'pair': [pair] * len(cycle_depths)}
    if layer_i is not None:
        data['layer_i'] = [layer_i] * len(cycle_depths)
    if pair_i is not None:
        data['pair_i'] = [pair_i] * len(cycle_depths)
    if fidelity_variance is not None:
        data['fidelity_variance'] = list(fidelity_variance)
    return pd.DataFrame(data)

def _theta_only_options() -> XEBPhasedFSimCharacterizationOptions:
    return SqrtISwapXEBOptions(characterize_zeta=False, characterize_chi=False, characterize_gamma=False, characterize_phi=False)

def _two_pair_sampled_df(circuits, cycle_depths, repetitions=None):
    df01 = _sampled_df_from_simulation(circuits, cycle_depths, pair=PAIR01, repetitions=repetitions)
    df23 = _sampled_df_from_simulation(circuits, cycle_depths, pair=PAIR23, repetitions=repetitions)
    return pd.concat([df01, df23])

def test_angle_symbols_s0_1():
    assert THETA_SYMBOL.name == 'theta'
    assert ZETA_SYMBOL.name == 'zeta'
    assert CHI_SYMBOL.name == 'chi'
    assert GAMMA_SYMBOL.name == 'gamma'
    assert PHI_SYMBOL.name == 'phi'
    assert all((isinstance(s, sympy.Symbol) for s in (THETA_SYMBOL, ZETA_SYMBOL, CHI_SYMBOL, GAMMA_SYMBOL, PHI_SYMBOL)))

def test_phased_fsim_angles_from_sqrt_iswap_s0_2():
    angles = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP)
    assert angles['theta_default'] == pytest.approx(-np.pi / 4)
    for key in ('zeta_default', 'chi_default', 'gamma_default', 'phi_default'):
        assert angles[key] == 0.0
    assert set(angles) == {'theta_default', 'zeta_default', 'chi_default', 'gamma_default', 'phi_default'}

def test_phased_fsim_angles_from_sqrt_iswap_inv_s0_3():
    angles = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP_INV)
    assert angles['theta_default'] == pytest.approx(np.pi / 4)
    assert angles['phi_default'] == 0.0

def test_phased_fsim_angles_from_fsim_gate_s0_4():
    gate = cirq.FSimGate(theta=0.3, phi=0.4)
    angles = phased_fsim_angles_from_gate(gate)
    assert angles['theta_default'] == pytest.approx(0.3)
    assert angles['phi_default'] == pytest.approx(0.4)
    assert angles['zeta_default'] == 0.0
    assert angles['chi_default'] == 0.0
    assert angles['gamma_default'] == 0.0

def test_phased_fsim_angles_from_phased_fsim_gate_s0_5():
    gate = cirq.PhasedFSimGate(theta=0.1, zeta=0.2, chi=0.3, gamma=0.4, phi=0.5)
    angles = phased_fsim_angles_from_gate(gate)
    assert angles == {'theta_default': pytest.approx(0.1), 'zeta_default': pytest.approx(0.2), 'chi_default': pytest.approx(0.3), 'gamma_default': pytest.approx(0.4), 'phi_default': pytest.approx(0.5)}

@pytest.mark.parametrize('gate', [cirq.CZ, cirq.ISWAP, cirq.SWAP])
def test_phased_fsim_angles_from_unitary_representable_gates_s0_6(gate):
    angles = phased_fsim_angles_from_gate(gate)
    assert set(angles) == {'theta_default', 'zeta_default', 'chi_default', 'gamma_default', 'phi_default'}
    reconstructed = cirq.PhasedFSimGate(theta=angles['theta_default'], zeta=angles['zeta_default'], chi=angles['chi_default'], gamma=angles['gamma_default'], phi=angles['phi_default'])
    assert np.allclose(cirq.unitary(reconstructed), cirq.unitary(gate), atol=1e-08)

def test_phased_fsim_angles_from_gate_unknown_raises_s0_7():
    with pytest.raises(ValueError, match='Unknown default angles'):
        phased_fsim_angles_from_gate(cirq.CNOT)

def test_phased_fsim_angles_from_gate_no_unitary_raises_s0_8():
    with pytest.raises(ValueError, match='Unknown default angles'):
        phased_fsim_angles_from_gate(cirq.MeasurementGate(1, 'm'))

def test_phased_fsim_angles_from_gate_random_unitary_raises_s0_9():
    rng = np.random.RandomState(1234)
    gate = cirq.MatrixGate(cirq.testing.random_unitary(4, random_state=rng))
    with pytest.raises(ValueError, match='Unknown default angles'):
        phased_fsim_angles_from_gate(gate)

def test_try_defaults_from_unitary_none_for_no_unitary_s0_10():
    assert _try_defaults_from_unitary(cirq.MeasurementGate(1, 'm')) is None

def test_try_defaults_from_unitary_none_for_non_phased_fsim_s0_11():
    rng = np.random.RandomState(7)
    gate = cirq.MatrixGate(cirq.testing.random_unitary(4, random_state=rng))
    assert _try_defaults_from_unitary(gate) is None

@pytest.mark.parametrize('seed', [0, 1, 2, 3, 4])
def test_try_defaults_from_unitary_roundtrip_random_phased_fsim_s0_12(seed):
    rng = np.random.RandomState(seed)
    angles = rng.uniform(-np.pi, np.pi, 5)
    gate = cirq.PhasedFSimGate(*angles)
    defaults = _try_defaults_from_unitary(gate)
    assert defaults is not None
    reconstructed = cirq.PhasedFSimGate(theta=defaults['theta_default'], phi=defaults['phi_default'], chi=defaults['chi_default'], zeta=defaults['zeta_default'], gamma=defaults['gamma_default'])
    assert np.allclose(cirq.unitary(reconstructed), cirq.unitary(gate), atol=1e-08)

def test_xeb_characterization_options_is_abstract_s0_13():
    with pytest.raises(TypeError):
        XEBCharacterizationOptions()

def test_xeb_characterization_options_abstract_methods_s0_14():
    assert XEBCharacterizationOptions.__abstractmethods__ == frozenset({'should_parameterize', 'get_parameterized_gate', 'get_initial_simplex_and_names'})

def test_options_default_values_s0_15():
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

def test_options_is_frozen_dataclass_s0_16():
    opts = XEBPhasedFSimCharacterizationOptions()
    assert dataclasses.is_dataclass(opts)
    with pytest.raises(dataclasses.FrozenInstanceError):
        opts.theta_default = 0.5

def test_options_equality_and_hash_s0_17():
    a = XEBPhasedFSimCharacterizationOptions(theta_default=0.1)
    b = XEBPhasedFSimCharacterizationOptions(theta_default=0.1)
    c = XEBPhasedFSimCharacterizationOptions(theta_default=0.2)
    assert a == b
    assert hash(a) == hash(b)
    assert a != c

def test_options_iter_angles_order_s0_18():
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    assert list(opts._iter_angles()) == [(True, 0.1, THETA_SYMBOL), (True, 0.2, ZETA_SYMBOL), (True, 0.3, CHI_SYMBOL), (True, 0.4, GAMMA_SYMBOL), (True, 0.5, PHI_SYMBOL)]

def test_options_iter_angles_for_characterization_filters_s0_19():
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=False, characterize_zeta=True, characterize_chi=False, characterize_gamma=True, characterize_phi=False, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    assert list(opts._iter_angles_for_characterization()) == [(0.2, ZETA_SYMBOL), (0.4, GAMMA_SYMBOL)]

def test_options_defaults_set_false_when_none_set_s0_20():
    assert XEBPhasedFSimCharacterizationOptions().defaults_set() is False

def test_options_defaults_set_true_when_all_set_s0_21():
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    assert opts.defaults_set() is True

def test_options_defaults_set_partial_raises_s0_22():
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1)
    with pytest.raises(ValueError, match='zeta.*chi.*gamma.*phi'):
        opts.defaults_set()

def test_options_defaults_set_partial_raises_even_when_uncharacterized_s0_23():
    opts = XEBPhasedFSimCharacterizationOptions(characterize_zeta=False, characterize_chi=False, characterize_gamma=False, characterize_phi=False, theta_default=0.1)
    with pytest.raises(ValueError, match='Some angles are set'):
        opts.defaults_set()

def test_options_get_initial_simplex_and_names_s0_24():
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    simplex, names = opts.get_initial_simplex_and_names(initial_simplex_step_size=0.25)
    assert names == ['theta', 'zeta', 'chi', 'gamma', 'phi']
    assert simplex.shape == (6, 5)
    expected = np.array([[0.1, 0.2, 0.3, 0.4, 0.5], [0.35, 0.2, 0.3, 0.4, 0.5], [0.1, 0.45, 0.3, 0.4, 0.5], [0.1, 0.2, 0.55, 0.4, 0.5], [0.1, 0.2, 0.3, 0.65, 0.5], [0.1, 0.2, 0.3, 0.4, 0.75]])
    assert np.allclose(simplex, expected)

def test_options_get_initial_simplex_default_step_size_s0_25():
    opts = SqrtISwapXEBOptions()
    simplex, names = opts.get_initial_simplex_and_names()
    assert names == ['theta', 'zeta', 'chi', 'gamma', 'phi']
    assert simplex.shape == (6, 5)
    assert np.allclose(simplex[0], [-np.pi / 4, 0, 0, 0, 0])
    for i in range(1, 6):
        expected = simplex[0].copy()
        expected[i - 1] += 0.1
        assert np.allclose(simplex[i], expected)

def test_options_get_initial_simplex_subset_of_angles_s0_26():
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=False, characterize_zeta=True, characterize_chi=False, characterize_gamma=False, characterize_phi=True, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    simplex, names = opts.get_initial_simplex_and_names(initial_simplex_step_size=1.0)
    assert names == ['zeta', 'phi']
    assert np.allclose(simplex, [[0.2, 0.5], [1.2, 0.5], [0.2, 1.5]])

def test_options_get_initial_simplex_no_characterized_angles_s0_27():
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=False, characterize_zeta=False, characterize_chi=False, characterize_gamma=False, characterize_phi=False)
    simplex, names = opts.get_initial_simplex_and_names()
    assert names == []
    assert simplex.shape == (1, 0)

def test_options_get_initial_simplex_missing_default_raises_s0_28():
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1)
    with pytest.raises(ValueError, match='zeta_default was not set'):
        opts.get_initial_simplex_and_names()

def test_options_get_initial_simplex_ignores_missing_uncharacterized_default_s0_29():
    opts = XEBPhasedFSimCharacterizationOptions(characterize_zeta=False, characterize_chi=False, characterize_gamma=False, characterize_phi=False, theta_default=0.1)
    simplex, names = opts.get_initial_simplex_and_names()
    assert names == ['theta']
    assert np.allclose(simplex, [[0.1], [0.2]])

def test_options_get_parameterized_gate_all_symbols_s0_30():
    opts = XEBPhasedFSimCharacterizationOptions()
    gate = opts.get_parameterized_gate()
    assert isinstance(gate, cirq.PhasedFSimGate)
    assert gate.theta == THETA_SYMBOL
    assert gate.zeta == ZETA_SYMBOL
    assert gate.chi == CHI_SYMBOL
    assert gate.gamma == GAMMA_SYMBOL
    assert gate.phi == PHI_SYMBOL

def test_options_get_parameterized_gate_mixed_s0_31():
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=False, characterize_zeta=True, characterize_chi=False, characterize_gamma=True, characterize_phi=False, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    gate = opts.get_parameterized_gate()
    assert gate.theta == 0.1
    assert gate.zeta == ZETA_SYMBOL
    assert gate.chi == 0.3
    assert gate.gamma == GAMMA_SYMBOL
    assert gate.phi == 0.5

def test_options_get_parameterized_gate_unset_default_raises_s0_32():
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=False)
    with pytest.raises(TypeError):
        opts.get_parameterized_gate()

@pytest.mark.parametrize('gate,expected', [(cirq.PhasedFSimGate(theta=0.1), True), (cirq.SQRT_ISWAP, True), (cirq.SQRT_ISWAP_INV, True), (cirq.ISWAP, True), (cirq.FSimGate(theta=0.1, phi=0.2), True), (cirq.CZ, False), (cirq.CNOT, False), (cirq.X, False), (cirq.MeasurementGate(1, 'm'), False)])
def test_options_should_parameterize_s0_33(gate, expected):
    op = gate.on(Q0, Q1) if gate.num_qubits() == 2 else gate.on(Q0)
    assert XEBPhasedFSimCharacterizationOptions.should_parameterize(op) is expected

def test_options_should_parameterize_is_static_s0_34():
    assert XEBPhasedFSimCharacterizationOptions.should_parameterize(cirq.SQRT_ISWAP(Q0, Q1))

def test_options_with_defaults_from_gate_preserves_characterize_flags_s0_35():
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=False, characterize_zeta=True, characterize_chi=False, characterize_gamma=True, characterize_phi=False)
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

def test_options_with_defaults_from_gate_disregards_existing_defaults_s0_36():
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=9.9, zeta_default=9.9, chi_default=9.9, gamma_default=9.9, phi_default=9.9)
    new_opts = opts.with_defaults_from_gate(cirq.FSimGate(0.3, 0.4))
    assert new_opts.theta_default == pytest.approx(0.3)
    assert new_opts.phi_default == pytest.approx(0.4)
    assert new_opts.zeta_default == 0.0

def test_options_with_defaults_from_gate_custom_func_s0_37():
    calls = []

    def custom(gate):
        calls.append(gate)
        return {'theta_default': 1.0, 'zeta_default': 2.0, 'chi_default': 3.0, 'gamma_default': 4.0, 'phi_default': 5.0}
    opts = XEBPhasedFSimCharacterizationOptions()
    new_opts = opts.with_defaults_from_gate(cirq.CZ, gate_to_angles_func=custom)
    assert calls == [cirq.CZ]
    assert new_opts.theta_default == 1.0
    assert new_opts.phi_default == 5.0

def test_options_json_roundtrip_s0_38():
    opts = SqrtISwapXEBOptions(characterize_chi=False)
    json_text = cirq.to_json(opts)
    assert 'XEBPhasedFSimCharacterizationOptions' in json_text
    roundtripped = cirq.read_json(json_text=json_text)
    assert roundtripped == opts

def test_options_json_dict_contents_s0_39():
    opts = SqrtISwapXEBOptions()
    d = opts._json_dict_()
    assert d['characterize_theta'] is True
    assert d['theta_default'] == pytest.approx(-np.pi / 4)
    assert set(d) == {'characterize_theta', 'characterize_zeta', 'characterize_chi', 'characterize_gamma', 'characterize_phi', 'theta_default', 'zeta_default', 'chi_default', 'gamma_default', 'phi_default'}

def test_sqrt_iswap_xeb_options_s0_40():
    opts = SqrtISwapXEBOptions()
    assert isinstance(opts, XEBPhasedFSimCharacterizationOptions)
    assert opts.theta_default == pytest.approx(-np.pi / 4)
    assert opts.zeta_default == 0.0
    assert opts.chi_default == 0.0
    assert opts.gamma_default == 0.0
    assert opts.phi_default == 0.0
    assert opts.defaults_set() is True

def test_sqrt_iswap_xeb_options_kwargs_forwarded_s0_41():
    opts = SqrtISwapXEBOptions(characterize_theta=False)
    assert opts.characterize_theta is False
    assert opts.characterize_zeta is True
    assert opts.theta_default == pytest.approx(-np.pi / 4)

def test_parameterize_circuit_replaces_two_qubit_gates_s0_42():
    circuit = cirq.Circuit([cirq.Moment([cirq.X(Q0), cirq.Y(Q1)]), cirq.Moment([cirq.SQRT_ISWAP(Q0, Q1)]), cirq.Moment([cirq.CZ(Q0, Q1)]), cirq.Moment([cirq.measure(Q0, Q1, key='m')])])
    opts = SqrtISwapXEBOptions()
    out = parameterize_circuit(circuit, opts)
    assert len(out.moments) == len(circuit.moments)
    gates = [op.gate for op in out.all_operations()]
    assert gates[0] == cirq.X
    assert gates[1] == cirq.Y
    assert gates[2] == opts.get_parameterized_gate()
    assert gates[3] == cirq.CZ
    assert isinstance(gates[4], cirq.MeasurementGate)

def test_parameterize_circuit_preserves_qubits_and_moment_structure_s0_43():
    circuit = cirq.Circuit([cirq.Moment([cirq.SQRT_ISWAP(Q0, Q1)]), cirq.Moment([cirq.X(Q0)]), cirq.Moment([cirq.SQRT_ISWAP(Q0, Q1)])])
    opts = SqrtISwapXEBOptions()
    out = parameterize_circuit(circuit, opts)
    assert out.all_qubits() == circuit.all_qubits()
    assert [len(m.operations) for m in out.moments] == [1, 1, 1]
    assert out.moments[1].operations == circuit.moments[1].operations

def test_parameterize_circuit_empty_circuit_s0_44():
    opts = SqrtISwapXEBOptions()
    out = parameterize_circuit(cirq.Circuit(), opts)
    assert out == cirq.Circuit()

def test_parameterize_circuit_with_target_gatefamily_s0_45():
    circuit = cirq.Circuit([cirq.Moment([cirq.CZ(Q0, Q1)]), cirq.Moment([cirq.SQRT_ISWAP(Q0, Q1)]), cirq.Moment([cirq.X(Q0)])])
    opts = SqrtISwapXEBOptions()
    gf = cirq.GateFamily(cirq.CZ)
    out = parameterize_circuit(circuit, opts, target_gatefamily=gf)
    gates = [op.gate for op in out.all_operations()]
    assert gates[0] == opts.get_parameterized_gate()
    assert gates[1] == opts.get_parameterized_gate()
    assert gates[2] == cirq.X

def test_parameterize_circuit_with_custom_options_s0_46():

    class CustomOptions(XEBCharacterizationOptions):

        @staticmethod
        def should_parameterize(op: cirq.Operation) -> bool:
            return isinstance(op.gate, cirq.CZPowGate)

        def get_parameterized_gate(self) -> cirq.Gate:
            return cirq.PhasedFSimGate(theta=0.1)

        def get_initial_simplex_and_names(self, initial_simplex_step_size: float=0.1):
            return (np.array([[0.1], [0.1 + initial_simplex_step_size]]), ['theta'])
    circuit = cirq.Circuit([cirq.Moment([cirq.CZ(Q0, Q1)]), cirq.Moment([cirq.SQRT_ISWAP(Q0, Q1)])])
    out = parameterize_circuit(circuit, CustomOptions())
    gates = [op.gate for op in out.all_operations()]
    assert gates[0] == cirq.PhasedFSimGate(theta=0.1)
    assert gates[1] == cirq.SQRT_ISWAP

def test_benchmark_perfect_fidelity_with_exact_probabilities_s0_47():
    circuits = _make_circuits(n_circuits=2, depth=6)
    cycle_depths = [1, 2, 3]
    sampled_df = _sampled_df_from_simulation(circuits, cycle_depths)
    result = benchmark_2q_xeb_fidelities(sampled_df, circuits, cycle_depths)
    assert list(result.columns) == ['cycle_depth', 'fidelity', 'fidelity_variance', 'pair']
    assert list(result['cycle_depth']) == cycle_depths
    assert np.allclose(result['fidelity'].to_numpy(), 1.0, atol=1e-08)
    assert (result['fidelity_variance'].to_numpy() >= 0).all()

def test_benchmark_matches_manual_least_squares_estimate_s0_48():
    circuits = _make_circuits(n_circuits=2, depth=6)
    cycle_depths = [1, 2]
    sim_df = simulate_2q_xeb_circuits(circuits, cycle_depths)
    sampled = [np.array([0.1, 0.2, 0.3, 0.4]), np.array([0.4, 0.3, 0.2, 0.1]), np.array([0.25, 0.25, 0.25, 0.25]), np.array([0.7, 0.1, 0.1, 0.1])]
    sampled_df = sim_df.copy()
    sampled_df['sampled_probs'] = sampled
    sampled_df['pair'] = [PAIR01] * len(sampled_df)
    sampled_df = sampled_df[['sampled_probs', 'pair']]
    result = benchmark_2q_xeb_fidelities(sampled_df, circuits, cycle_depths)
    pure = np.array([np.asarray(p, dtype=float) for p in sim_df['pure_probs']])
    samp = np.array(sampled)
    e_u = np.sum(pure ** 2, axis=1)
    u_u = np.sum(pure, axis=1) / 4
    m_u = np.sum(pure * samp, axis=1)
    var_m_u = np.sum(pure ** 3 * (1 - pure), axis=1)
    x = e_u - u_u
    y = m_u - u_u
    depths = sim_df.index.get_level_values('cycle_depth')
    for idx, depth in enumerate(cycle_depths):
        mask = depths == depth
        expected_fid = (x[mask] * y[mask]).sum() / (x[mask] ** 2).sum()
        expected_var = (var_m_u[mask] * x[mask] ** 2).sum() / (x[mask] ** 2).sum() ** 2
        assert result['fidelity'].iloc[idx] == pytest.approx(expected_fid)
        assert result['fidelity_variance'].iloc[idx] == pytest.approx(expected_var)

def test_benchmark_defaults_to_all_cycle_depths_in_sampled_df_s0_49():
    circuits = _make_circuits(n_circuits=2, depth=6)
    cycle_depths = [1, 2, 3]
    sampled_df = _sampled_df_from_simulation(circuits, cycle_depths)
    result = benchmark_2q_xeb_fidelities(sampled_df, circuits)
    assert list(result['cycle_depth']) == cycle_depths

def test_benchmark_subset_of_cycle_depths_s0_50():
    circuits = _make_circuits(n_circuits=2, depth=6)
    cycle_depths = [1, 2, 3]
    sampled_df = _sampled_df_from_simulation(circuits, cycle_depths)
    result = benchmark_2q_xeb_fidelities(sampled_df, circuits, cycle_depths=[1, 3])
    assert list(result['cycle_depth']) == [1, 3]

def test_benchmark_empty_cycle_depths_raises_s0_51():
    circuits = _make_circuits(n_circuits=2, depth=6)
    sampled_df = _sampled_df_from_simulation(circuits, [1, 2])
    with pytest.raises(ValueError, match='non-empty array_like'):
        benchmark_2q_xeb_fidelities(sampled_df, circuits, cycle_depths=[])

def test_benchmark_missing_cycle_depths_raises_s0_52():
    circuits = _make_circuits(n_circuits=2, depth=6)
    sampled_df = _sampled_df_from_simulation(circuits, [1, 2])
    with pytest.raises(ValueError, match='not available in `sampled_df`'):
        benchmark_2q_xeb_fidelities(sampled_df, circuits, cycle_depths=[1, 100])

def test_benchmark_without_pair_column_s0_53():
    circuits = _make_circuits(n_circuits=2, depth=6)
    cycle_depths = [1, 2]
    sampled_df = _sampled_df_from_simulation(circuits, cycle_depths).drop(columns=['pair'])
    result = benchmark_2q_xeb_fidelities(sampled_df, circuits, cycle_depths)
    assert list(result.columns) == ['cycle_depth', 'fidelity', 'fidelity_variance']

def test_benchmark_groups_by_layer_and_pair_i_s0_54():
    circuits = _make_circuits(n_circuits=2, depth=6)
    cycle_depths = [1, 2]
    sampled_df = _sampled_df_from_simulation(circuits, cycle_depths)
    sampled_df = sampled_df.copy()
    sampled_df['layer_i'] = 0
    sampled_df['pair_i'] = 0
    result = benchmark_2q_xeb_fidelities(sampled_df, circuits, cycle_depths)
    assert list(result.columns) == ['layer_i', 'pair_i', 'cycle_depth', 'fidelity', 'fidelity_variance', 'pair']
    assert list(result['layer_i']) == [0, 0]
    assert list(result['pair_i']) == [0, 0]

def test_benchmark_with_param_resolver_s0_55():
    theta_true = -np.pi / 4 + 0.1
    circuits = _make_circuits(n_circuits=2, depth=8, theta=theta_true)
    cycle_depths = [2, 4]
    sampled_df = _sampled_df_from_simulation(circuits, cycle_depths)
    opts = SqrtISwapXEBOptions()
    param_circuits = [parameterize_circuit(c, opts) for c in circuits]
    matched = benchmark_2q_xeb_fidelities(sampled_df, param_circuits, cycle_depths, param_resolver={'theta': theta_true, 'zeta': 0, 'chi': 0, 'gamma': 0, 'phi': 0})
    assert np.allclose(matched['fidelity'].to_numpy(), 1.0, atol=1e-08)
    mismatched = benchmark_2q_xeb_fidelities(sampled_df, param_circuits, cycle_depths, param_resolver={'theta': theta_true + 0.5, 'zeta': 0, 'chi': 0, 'gamma': 0, 'phi': 0})
    assert (mismatched['fidelity'].to_numpy() < 0.99).all()

def test_benchmark_with_pool_matches_serial_s0_56():
    circuits = _make_circuits(n_circuits=2, depth=6)
    cycle_depths = [1, 2]
    sampled_df = _sampled_df_from_simulation(circuits, cycle_depths, repetitions=200, seed=11)
    serial = benchmark_2q_xeb_fidelities(sampled_df, circuits, cycle_depths)
    with futures.ThreadPoolExecutor(max_workers=2) as pool:
        parallel = benchmark_2q_xeb_fidelities(sampled_df, circuits, cycle_depths, pool=pool)
    assert np.allclose(serial['fidelity'], parallel['fidelity'])
    assert np.allclose(serial['fidelity_variance'], parallel['fidelity_variance'])

def test_characterize_optimization_result_consistent_with_fidelities_s0_57():
    theta_true = -np.pi / 4 + 0.1
    circuits = _make_circuits(n_circuits=2, depth=8, theta=theta_true)
    cycle_depths = [2, 4]
    sampled_df = _sampled_df_from_simulation(circuits, cycle_depths)
    opts = _theta_only_options()
    param_circuits = [parameterize_circuit(c, opts) for c in circuits]
    result = characterize_phased_fsim_parameters_with_xeb(sampled_df, param_circuits, cycle_depths, opts, xatol=0.001, fatol=0.001, verbose=False)
    opt_result = result.optimization_results[PAIR01]
    assert opt_result.success
    assert opt_result.fun == pytest.approx(1.0 - result.fidelities_df['fidelity'].mean(), abs=1e-08)
    assert np.allclose(opt_result.x, [result.final_params[PAIR01]['theta']])

def test_characterize_improves_over_initial_default_s0_58():
    theta_true = -np.pi / 4 + 0.1
    circuits = _make_circuits(n_circuits=2, depth=8, theta=theta_true)
    cycle_depths = [2, 4]
    sampled_df = _sampled_df_from_simulation(circuits, cycle_depths)
    opts = _theta_only_options()
    param_circuits = [parameterize_circuit(c, opts) for c in circuits]
    result = characterize_phased_fsim_parameters_with_xeb(sampled_df, param_circuits, cycle_depths, opts, xatol=0.001, fatol=0.001, verbose=False)
    initial = benchmark_2q_xeb_fidelities(sampled_df, param_circuits, cycle_depths, param_resolver={'theta': -np.pi / 4})
    assert result.fidelities_df['fidelity'].mean() > initial['fidelity'].mean()

def test_characterize_verbose_prints_progress_s0_59(capsys):
    theta_true = -np.pi / 4 + 0.1
    circuits = _make_circuits(n_circuits=2, depth=8, theta=theta_true)
    cycle_depths = [2, 4]
    sampled_df = _sampled_df_from_simulation(circuits, cycle_depths)
    opts = _theta_only_options()
    param_circuits = [parameterize_circuit(c, opts) for c in circuits]
    characterize_phased_fsim_parameters_with_xeb(sampled_df, param_circuits, cycle_depths, opts, xatol=0.01, fatol=0.01, verbose=True)
    captured = capsys.readouterr()
    assert 'Simulating with theta' in captured.out
    assert 'Loss:' in captured.out

def test_characterize_requires_single_pair_s0_60():
    circuits = _make_circuits(n_circuits=2, depth=8)
    cycle_depths = [2, 4]
    sampled_df = _sampled_df_from_simulation(circuits, cycle_depths)
    sampled_df = sampled_df.copy()
    sampled_df['pair'] = [PAIR01] * 2 + [PAIR23] * 2
    opts = _theta_only_options()
    param_circuits = [parameterize_circuit(c, opts) for c in circuits]
    with pytest.raises(ValueError, match='too many values to unpack'):
        characterize_phased_fsim_parameters_with_xeb(sampled_df, param_circuits, cycle_depths, opts, verbose=False)

def test_characterize_with_pool_matches_serial_s0_61():
    theta_true = -np.pi / 4 + 0.1
    circuits = _make_circuits(n_circuits=2, depth=8, theta=theta_true)
    cycle_depths = [2, 4]
    sampled_df = _sampled_df_from_simulation(circuits, cycle_depths)
    opts = _theta_only_options()
    param_circuits = [parameterize_circuit(c, opts) for c in circuits]
    serial = characterize_phased_fsim_parameters_with_xeb(sampled_df, param_circuits, cycle_depths, opts, xatol=0.001, fatol=0.001, verbose=False)
    with futures.ThreadPoolExecutor(max_workers=2) as pool:
        parallel = characterize_phased_fsim_parameters_with_xeb(sampled_df, param_circuits, cycle_depths, opts, xatol=0.001, fatol=0.001, verbose=False, pool=pool)
    assert parallel.final_params[PAIR01]['theta'] == pytest.approx(serial.final_params[PAIR01]['theta'])

def test_closure_is_frozen_dataclass_s0_62():
    opts = _theta_only_options()
    closure = _CharacterizePhasedFsimParametersWithXebClosure(parameterized_circuits=[], cycle_depths=[1], options=opts)
    assert dataclasses.is_dataclass(closure)
    assert closure.initial_simplex_step_size == 0.1
    assert closure.xatol == 0.001
    assert closure.fatol == 0.001
    with pytest.raises(dataclasses.FrozenInstanceError):
        closure.xatol = 1.0

def test_characterize_by_pair_with_pool_matches_serial_s0_63():
    theta_true = -np.pi / 4 + 0.1
    circuits = _make_circuits(n_circuits=2, depth=8, theta=theta_true)
    cycle_depths = [2, 4]
    sampled_df = _two_pair_sampled_df(circuits, cycle_depths)
    opts = _theta_only_options()
    param_circuits = [parameterize_circuit(c, opts) for c in circuits]
    serial = characterize_phased_fsim_parameters_with_xeb_by_pair(sampled_df, param_circuits, cycle_depths, opts, xatol=0.001, fatol=0.001)
    with futures.ThreadPoolExecutor(max_workers=2) as pool:
        parallel = characterize_phased_fsim_parameters_with_xeb_by_pair(sampled_df, param_circuits, cycle_depths, opts, xatol=0.001, fatol=0.001, pool=pool)
    for pair in (PAIR01, PAIR23):
        assert parallel.final_params[pair]['theta'] == pytest.approx(serial.final_params[pair]['theta'])
    assert np.allclose(parallel.fidelities_df['fidelity'], serial.fidelities_df['fidelity'])

def test_characterize_by_pair_single_pair_s0_64():
    theta_true = -np.pi / 4 + 0.1
    circuits = _make_circuits(n_circuits=2, depth=8, theta=theta_true)
    cycle_depths = [2, 4]
    sampled_df = _sampled_df_from_simulation(circuits, cycle_depths)
    opts = _theta_only_options()
    param_circuits = [parameterize_circuit(c, opts) for c in circuits]
    result = characterize_phased_fsim_parameters_with_xeb_by_pair(sampled_df, param_circuits, cycle_depths, opts, xatol=0.001, fatol=0.001)
    assert set(result.final_params) == {PAIR01}

def test_characterization_result_is_frozen_dataclass_s0_65():
    result = XEBCharacterizationResult(optimization_results={}, final_params={}, fidelities_df=pd.DataFrame())
    assert dataclasses.is_dataclass(result)
    assert result.optimization_results == {}
    assert result.final_params == {}
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.final_params = {}

def test_exponential_decay_scalar_s0_66():
    assert exponential_decay(3, 0.5, 0.9) == pytest.approx(0.5 * 0.9 ** 3)

def test_exponential_decay_array_s0_67():
    depths = np.array([0, 1, 2, 3])
    result = exponential_decay(depths, 0.5, 0.9)
    assert np.allclose(result, 0.5 * 0.9 ** depths)

def test_exponential_decay_zero_depth_is_scale_s0_68():
    assert exponential_decay(0, 0.7, 0.3) == pytest.approx(0.7)

def test_fit_exponential_decay_exact_recovery_s0_69():
    depths = np.array([1, 2, 3, 4])
    fids = 0.99 * 0.9 ** depths
    a, layer_fid, a_std, layer_fid_std = _fit_exponential_decay(depths, fids)
    assert a == pytest.approx(0.99, abs=1e-05)
    assert layer_fid == pytest.approx(0.9, abs=1e-05)
    assert a_std < 0.001
    assert layer_fid_std < 0.001

def test_fit_exponential_decay_returns_four_values_s0_70():
    result = _fit_exponential_decay(np.array([1, 2, 3]), np.array([0.9, 0.81, 0.729]))
    assert len(result) == 4
    assert all((np.isscalar(v) for v in result))

def test_fit_exponential_decay_no_positive_values_s0_71():
    a, layer_fid, a_std, layer_fid_std = _fit_exponential_decay(np.array([1, 2, 3]), np.array([0.0, 0.0, 0.0]))
    assert (a, layer_fid) == (0, 0)
    assert a_std == np.inf
    assert layer_fid_std == np.inf

def test_fit_exponential_decay_single_positive_value_s0_72():
    a, layer_fid, a_std, layer_fid_std = _fit_exponential_decay(np.array([1, 2, 3]), np.array([0.5, 0.0, -0.2]))
    assert (a, layer_fid) == (0, 0)
    assert a_std == np.inf
    assert layer_fid_std == np.inf

def test_fit_exponential_decay_handles_negative_fidelities_s0_73():
    depths = np.array([1, 2, 3, 4])
    fids = np.array([0.9, 0.81, 0.0, -0.1])
    a, layer_fid, a_std, layer_fid_std = _fit_exponential_decay(depths, fids)
    assert 0 <= a <= 1
    assert 0 <= layer_fid <= 1
    assert np.isfinite(a_std)
    assert np.isfinite(layer_fid_std)

def test_fit_exponential_decay_accepts_lists_s0_74():
    a, layer_fid, _, _ = _fit_exponential_decay([1, 2, 3, 4], [0.9, 0.81, 0.729, 0.6561])
    assert layer_fid == pytest.approx(0.9, abs=1e-05)

def test_fit_exponential_decay_two_points_s0_75():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        a, layer_fid, a_std, layer_fid_std = _fit_exponential_decay(np.array([1, 2]), np.array([0.9, 0.81]))
    assert layer_fid == pytest.approx(0.9, abs=1e-05)
    assert np.isinf(a_std) or a_std > 0.001

def test_fit_exponential_decays_single_pair_s0_76():
    df = _fidelity_df()
    fit = fit_exponential_decays(df)
    assert list(fit.columns) == ['a', 'layer_fid', 'cycle_depths', 'fidelities', 'a_std', 'layer_fid_std']
    assert list(fit.index) == [PAIR01]
    assert fit.index.name == 'pair'
    row = fit.iloc[0]
    assert row['a'] == pytest.approx(1.0, abs=0.0001)
    assert row['layer_fid'] == pytest.approx(0.9, abs=0.0001)
    assert np.allclose(row['cycle_depths'], [1, 2, 3, 4])
    assert np.allclose(row['fidelities'], [0.9, 0.81, 0.729, 0.6561])

def test_fit_exponential_decays_without_fidelity_variance_s0_77():
    df = _fidelity_df()
    fit = fit_exponential_decays(df)
    a_std = fit.iloc[0]['a_std']
    layer_fid_std = fit.iloc[0]['layer_fid_std']
    assert np.ndim(layer_fid_std) == 0
    assert np.isfinite(layer_fid_std)
    assert np.isfinite(a_std)

def test_fit_exponential_decays_includes_fidelity_variance_s0_78():
    variances = [0.01, 0.02, 0.03, 0.04]
    df = _fidelity_df(fidelity_variance=variances)
    fit = fit_exponential_decays(df)
    row = fit.iloc[0]
    assert np.allclose(row['layer_fid_std'], np.sqrt(np.array(variances)), atol=0.001)

def test_fit_exponential_decays_all_nonpositive_fidelities_s0_79():
    df = _fidelity_df(fidelities=(0.0, 0.0, 0.0, 0.0))
    fit = fit_exponential_decays(df)
    row = fit.iloc[0]
    assert row['a'] == 0
    assert row['layer_fid'] == 0
    assert row['a_std'] == np.inf
    assert row['layer_fid_std'] == np.inf

def test_before_and_after_characterization_missing_pair_raises_s0_80():
    fids_0 = pd.concat([_fidelity_df(pair=PAIR01), _fidelity_df(pair=PAIR23)], ignore_index=True)
    result = XEBCharacterizationResult(optimization_results={}, final_params={PAIR01: {'theta': 0.1}}, fidelities_df=_fidelity_df(pair=PAIR01))
    with pytest.raises(KeyError):
        before_and_after_characterization(fids_0, result)

# === Segment 1 ===
import numpy as np
import pandas as pd
import pytest
import sympy
import cirq
from cirq.experiments.xeb_fitting import CHI_SYMBOL, GAMMA_SYMBOL, PHI_SYMBOL, THETA_SYMBOL, ZETA_SYMBOL, SqrtISwapXEBOptions, XEBCharacterizationOptions, XEBCharacterizationResult, XEBPhasedFSimCharacterizationOptions, _CharacterizePhasedFsimParametersWithXebClosure, _fit_exponential_decay, _try_defaults_from_unitary, before_and_after_characterization, benchmark_2q_xeb_fidelities, characterize_phased_fsim_parameters_with_xeb, characterize_phased_fsim_parameters_with_xeb_by_pair, exponential_decay, fit_exponential_decays, parameterize_circuit, phased_fsim_angles_from_gate

def _phased_fsim_unitary(theta, zeta, chi, gamma, phi):
    return cirq.unitary(cirq.PhasedFSimGate(theta=theta, zeta=zeta, chi=chi, gamma=gamma, phi=phi))

def test_qsc_r1_try_defaults_from_unitary_all_five_keys_s1_1():
    """Exercise all 5 keys returned by _try_defaults_from_unitary with exact semantics."""
    theta = 0.37
    zeta = 0.73
    chi = -0.41
    gamma = 0.29
    phi = -0.53
    gate = cirq.PhasedFSimGate(theta=theta, zeta=zeta, chi=chi, gamma=gamma, phi=phi)
    defaults = _try_defaults_from_unitary(gate)
    assert defaults is not None
    for key in ('theta_default', 'phi_default', 'gamma_default', 'zeta_default', 'chi_default'):
        assert key in defaults
    reconstructed = cirq.PhasedFSimGate(theta=defaults['theta_default'], zeta=defaults['zeta_default'], chi=defaults['chi_default'], gamma=defaults['gamma_default'], phi=defaults['phi_default'])
    np.testing.assert_allclose(cirq.unitary(reconstructed), cirq.unitary(gate), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(defaults['theta_default'], theta, atol=1e-06)
    np.testing.assert_allclose(defaults['zeta_default'], zeta, atol=1e-06)
    np.testing.assert_allclose(defaults['chi_default'], chi, atol=1e-06)
    np.testing.assert_allclose(defaults['gamma_default'], gamma, atol=1e-06)
    np.testing.assert_allclose(defaults['phi_default'], phi, atol=1e-06)

def test_qsc_r1_try_defaults_from_unitary_returns_none_for_non_phased_fsim_s1_2():
    """A generic non-PhasedFSim unitary should return None."""
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph

    class _CustomGate(cirq.Gate):

        def _num_qubits_(self):
            return 2

        def _unitary_(self):
            return U
    assert _try_defaults_from_unitary(_CustomGate()) is None

def test_qsc_r1_phased_fsim_angles_from_gate_phased_fsim_all_keys_s1_3():
    """Exercise all 5 keys of phased_fsim_angles_from_gate for PhasedFSimGate."""
    theta, zeta, chi, gamma, phi = (0.37, 0.73, -0.41, 0.29, -0.53)
    gate = cirq.PhasedFSimGate(theta=theta, zeta=zeta, chi=chi, gamma=gamma, phi=phi)
    defaults = phased_fsim_angles_from_gate(gate)
    assert defaults == {'theta_default': theta, 'zeta_default': zeta, 'chi_default': chi, 'gamma_default': gamma, 'phi_default': phi}
    reconstructed = cirq.PhasedFSimGate(theta=defaults['theta_default'], zeta=defaults['zeta_default'], chi=defaults['chi_default'], gamma=defaults['gamma_default'], phi=defaults['phi_default'])
    np.testing.assert_allclose(cirq.unitary(reconstructed), cirq.unitary(gate), rtol=1e-06, atol=1e-07)

def test_qsc_r1_phased_fsim_angles_from_gate_fsim_and_sqrt_iswap_s1_4():
    """Exercise FSimGate, SQRT_ISWAP, SQRT_ISWAP_INV branches."""
    fsim = cirq.FSimGate(theta=0.37, phi=0.73)
    defaults = phased_fsim_angles_from_gate(fsim)
    assert defaults['theta_default'] == 0.37
    assert defaults['phi_default'] == 0.73
    assert defaults['zeta_default'] == 0.0
    assert defaults['chi_default'] == 0.0
    assert defaults['gamma_default'] == 0.0
    defaults = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP)
    assert defaults['theta_default'] == -np.pi / 4
    assert defaults['phi_default'] == 0.0
    defaults = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP_INV)
    assert defaults['theta_default'] == np.pi / 4

def test_qsc_r1_characterize_options_initial_simplex_and_names_s1_5():
    """Exercise get_initial_simplex_and_names and all 5 angle defaults."""
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    simplex, names = opts.get_initial_simplex_and_names(initial_simplex_step_size=0.1)
    assert names == ['theta', 'zeta', 'chi', 'gamma', 'phi']
    assert simplex.shape == (6, 5)
    np.testing.assert_allclose(simplex[0], [0.1, 0.2, 0.3, 0.4, 0.5])
    for i in range(5):
        expected = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
        expected[i] += 0.1
        np.testing.assert_allclose(simplex[i + 1], expected)

def test_qsc_r1_characterize_options_partial_characterization_s1_6():
    """Only characterize theta and phi; others fixed."""
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=False, characterize_gamma=False, characterize_phi=True, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    simplex, names = opts.get_initial_simplex_and_names()
    assert names == ['theta', 'phi']
    assert simplex.shape == (3, 2)
    np.testing.assert_allclose(simplex[0], [0.1, 0.5])
    gate = opts.get_parameterized_gate()
    assert isinstance(gate, cirq.PhasedFSimGate)
    assert gate.theta == THETA_SYMBOL
    assert gate.phi == PHI_SYMBOL
    assert gate.zeta == 0.2
    assert gate.chi == 0.3
    assert gate.gamma == 0.4

def test_qsc_r1_characterize_options_defaults_set_contract_s1_7():
    """defaults_set returns False when none set, True when all set, raises when partial."""
    opts_none = XEBPhasedFSimCharacterizationOptions()
    assert opts_none.defaults_set() is False
    opts_all = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    assert opts_all.defaults_set() is True
    opts_partial = XEBPhasedFSimCharacterizationOptions(theta_default=0.1)
    with pytest.raises(ValueError, match='Some angles are set'):
        opts_partial.defaults_set()

def test_qsc_r1_characterize_options_with_defaults_from_gate_s1_8():
    """with_defaults_from_gate populates all 5 defaults from a PhasedFSimGate."""
    gate = cirq.PhasedFSimGate(theta=0.37, zeta=0.73, chi=-0.41, gamma=0.29, phi=-0.53)
    opts = XEBPhasedFSimCharacterizationOptions().with_defaults_from_gate(gate)
    assert opts.theta_default == 0.37
    assert opts.zeta_default == 0.73
    assert opts.chi_default == -0.41
    assert opts.gamma_default == 0.29
    assert opts.phi_default == -0.53
    assert opts.defaults_set() is True

def test_qsc_r1_sqrt_iswap_xeb_options_s1_9():
    """SqrtISwapXEBOptions sets theta_default = -pi/4 and others to 0."""
    opts = SqrtISwapXEBOptions()
    assert opts.theta_default == -np.pi / 4
    assert opts.zeta_default == 0.0
    assert opts.chi_default == 0.0
    assert opts.gamma_default == 0.0
    assert opts.phi_default == 0.0

def test_qsc_r1_fit_exponential_decays_with_layer_and_pair_i_s1_10():
    """Exercise the layer_i/pair_i grouping branch."""
    cycle_depths = np.array([1, 2, 3, 4])
    rows = []
    for layer_i in [0, 1]:
        for pair_i in [0, 1]:
            a_true = 0.9 + 0.02 * layer_i
            fid_true = 0.85 + 0.01 * pair_i
            for d in cycle_depths:
                rows.append({'layer_i': layer_i, 'pair_i': pair_i, 'pair': f'p{layer_i}_{pair_i}', 'cycle_depth': d, 'fidelity': a_true * fid_true ** d, 'fidelity_variance': 1e-05})
    df = pd.DataFrame(rows)
    result = fit_exponential_decays(df)
    assert len(result) == 4
    for (layer_i, pair_i, pair), row in result.iterrows():
        a_true = 0.9 + 0.02 * layer_i
        fid_true = 0.85 + 0.01 * pair_i
        np.testing.assert_allclose(row['a'], a_true, rtol=0.01, atol=0.001)
        np.testing.assert_allclose(row['layer_fid'], fid_true, rtol=0.01, atol=0.001)

def test_qsc_r1_exponential_decay_exact_s1_11():
    """exponential_decay returns a * layer_fid**cycle_depths exactly."""
    depths = np.array([0, 1, 2, 3])
    out = exponential_decay(depths, 0.8, 0.5)
    np.testing.assert_allclose(out, [0.8, 0.4, 0.2, 0.1])

def test_qsc_r1_fit_exponential_decay_insufficient_positives_s1_12():
    """_fit_exponential_decay returns (0, 0, inf, inf) when <=1 positive fidelity."""
    depths = np.array([1, 2, 3])
    fids = np.array([0.0, 0.0, 0.5])
    a, lf, a_std, lf_std = _fit_exponential_decay(depths, fids)
    assert a == 0
    assert lf == 0
    assert np.isinf(a_std)
    assert np.isinf(lf_std)

def test_qsc_r1_parameterize_circuit_replaces_phased_fsim_s1_13():
    """parameterize_circuit replaces PhasedFSimGate with parameterized gate."""
    q0, q1 = cirq.LineQubit.range(2)
    gate = cirq.PhasedFSimGate(theta=0.37, zeta=0.73, chi=-0.41, gamma=0.29, phi=-0.53)
    circuit = cirq.Circuit([gate.on(q0, q1), cirq.X(q0)])
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.37, zeta_default=0.73, chi_default=-0.41, gamma_default=0.29, phi_default=-0.53)
    param_circuit = parameterize_circuit(circuit, opts)
    ops_list = list(param_circuit.all_operations())
    phased_ops = [op for op in ops_list if isinstance(op.gate, cirq.PhasedFSimGate)]
    assert len(phased_ops) == 1
    assert phased_ops[0].gate.theta == THETA_SYMBOL
    assert phased_ops[0].gate.zeta == ZETA_SYMBOL
    assert phased_ops[0].gate.chi == CHI_SYMBOL
    assert phased_ops[0].gate.gamma == GAMMA_SYMBOL
    assert phased_ops[0].gate.phi == PHI_SYMBOL
    x_ops = [op for op in ops_list if op.gate == cirq.X]
    assert len(x_ops) == 1

def test_qsc_r1_benchmark_2q_xeb_fidelities_empty_cycle_depths_raises_s1_14():
    """Empty cycle_depths raises ValueError."""
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit([cirq.CZ(q0, q1)])
    sampled_df = pd.DataFrame({'cycle_depth': [1], 'circuit_i': [0], 'pure_probs': [np.ones(4) / 4], 'sampled_probs': [np.ones(4) / 4]}).set_index(['cycle_depth', 'circuit_i'])
    with pytest.raises(ValueError, match='non-empty'):
        benchmark_2q_xeb_fidelities(sampled_df, [circuit], cycle_depths=[])

def test_qsc_r1_benchmark_2q_xeb_fidelities_missing_depth_raises_s1_15():
    """cycle_depths not in sampled_df raises ValueError."""
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit([cirq.CZ(q0, q1)])
    sampled_df = pd.DataFrame({'cycle_depth': [1], 'circuit_i': [0], 'pure_probs': [np.ones(4) / 4], 'sampled_probs': [np.ones(4) / 4]}).set_index(['cycle_depth', 'circuit_i'])
    with pytest.raises(ValueError, match='not available'):
        benchmark_2q_xeb_fidelities(sampled_df, [circuit], cycle_depths=[1, 2])

def test_qsc_r1_before_and_after_characterization_s1_16():
    """before_and_after_characterization joins pre/post fits and adds angle columns."""
    cycle_depths = np.array([1, 2, 3, 4])
    a_true, fid_true = (0.95, 0.9)
    fids = a_true * fid_true ** cycle_depths
    df_0 = pd.DataFrame({'pair': ['p0'] * len(cycle_depths), 'cycle_depth': cycle_depths, 'fidelity': fids, 'fidelity_variance': np.full(len(cycle_depths), 0.0001)})
    df_c = pd.DataFrame({'pair': ['p0'] * len(cycle_depths), 'cycle_depth': cycle_depths, 'fidelity': fids * 1.01, 'fidelity_variance': np.full(len(cycle_depths), 0.0001)})
    result = XEBCharacterizationResult(optimization_results={}, final_params={'p0': {'theta': 0.37, 'phi': -0.53}}, fidelities_df=df_c)
    joined = before_and_after_characterization(df_0, result)
    assert 'p0' in joined.index
    row = joined.loc['p0']
    assert 'a_0' in row.index
    assert 'a_c' in row.index
    assert 'layer_fid_0' in row.index
    assert 'layer_fid_c' in row.index
    assert 'characterized_angles' in row.index
    assert 'theta' in row.index
    assert 'phi' in row.index
    assert row['theta'] == 0.37
    assert row['phi'] == -0.53
    np.testing.assert_allclose(row['a_0'], a_true, rtol=0.01, atol=0.001)
    np.testing.assert_allclose(row['layer_fid_0'], fid_true, rtol=0.01, atol=0.001)

def test_qsc_r1_phased_fsim_angles_roundtrip_from_unitary_s1_17():
    """Round-trip: gate -> _try_defaults_from_unitary -> gate reproduces unitary."""
    rng = np.random.default_rng(42)
    for _ in range(5):
        theta = rng.uniform(-np.pi, np.pi)
        zeta = rng.uniform(-np.pi, np.pi)
        chi = rng.uniform(-np.pi, np.pi)
        gamma = rng.uniform(-np.pi, np.pi)
        phi = rng.uniform(-np.pi, np.pi)
        gate = cirq.PhasedFSimGate(theta=theta, zeta=zeta, chi=chi, gamma=gamma, phi=phi)
        defaults = _try_defaults_from_unitary(gate)
        assert defaults is not None
        reconstructed = cirq.PhasedFSimGate(theta=defaults['theta_default'], zeta=defaults['zeta_default'], chi=defaults['chi_default'], gamma=defaults['gamma_default'], phi=defaults['phi_default'])
        np.testing.assert_allclose(cirq.unitary(reconstructed), cirq.unitary(gate), rtol=1e-05, atol=1e-06)

# === Segment 2 ===
import numpy as np
import pandas as pd
import pytest
import sympy
import cirq
from cirq.experiments import random_quantum_circuit_generation as rqcg
from cirq.experiments.xeb_fitting import CHI_SYMBOL, GAMMA_SYMBOL, PHI_SYMBOL, THETA_SYMBOL, ZETA_SYMBOL, SqrtISwapXEBOptions, XEBCharacterizationOptions, XEBCharacterizationResult, XEBPhasedFSimCharacterizationOptions, _CharacterizePhasedFsimParametersWithXebClosure, _fit_exponential_decay, _try_defaults_from_unitary, before_and_after_characterization, benchmark_2q_xeb_fidelities, characterize_phased_fsim_parameters_with_xeb, characterize_phased_fsim_parameters_with_xeb_by_pair, exponential_decay, fit_exponential_decays, parameterize_circuit, phased_fsim_angles_from_gate

def _random_unitary(d: int, seed: int=42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    q, r = np.linalg.qr(z)
    ph = np.diag(r) / np.abs(np.diag(r))
    return q * ph

def _phased_fsim_unitary_s2(theta, zeta, chi, gamma, phi) -> np.ndarray:
    return cirq.unitary(cirq.PhasedFSimGate(theta=theta, zeta=zeta, chi=chi, gamma=gamma, phi=phi))

def _make_sampled_df_for_circuits(circuits, cycle_depths, pairs, seed: int=42) -> pd.DataFrame:
    """Build a synthetic sampled_df matching the structure expected by
    benchmark_2q_xeb_fidelities: MultiIndex (cycle_depth, circuit_i) with
    columns 'pure_probs', 'sampled_probs', 'pair'."""
    rng = np.random.default_rng(seed)
    rows = []
    index = []
    for cd in cycle_depths:
        for ci, _ in enumerate(circuits):
            pure = rng.random(4)
            pure = pure / pure.sum()
            sampled = rng.random(4)
            sampled = sampled / sampled.sum()
            rows.append({'pure_probs': pure, 'sampled_probs': sampled, 'pair': pairs[ci % len(pairs)]})
            index.append((cd, ci))
    idx = pd.MultiIndex.from_tuples(index, names=['cycle_depth', 'circuit_i'])
    return pd.DataFrame(rows, index=idx)

def test_qsc_r2_try_defaults_from_unitary_all_five_keys_exact_s2_1():
    """Exercise all 5 keys of _try_defaults_from_unitary and verify exact
    PhasedFSimGate semantics (matrix equality)."""
    theta, zeta, chi, gamma, phi = (0.37, -0.21, 0.13, 0.29, -0.17)
    gate = cirq.PhasedFSimGate(theta=theta, zeta=zeta, chi=chi, gamma=gamma, phi=phi)
    u = cirq.unitary(gate)

    class _UnitaryGate(cirq.Gate):

        def _num_qubits_(self):
            return 2

        def _unitary_(self):
            return u
    defaults = _try_defaults_from_unitary(_UnitaryGate())
    assert defaults is not None
    assert set(defaults.keys()) == {'theta_default', 'phi_default', 'gamma_default', 'zeta_default', 'chi_default'}
    reconstructed = cirq.PhasedFSimGate(theta=defaults['theta_default'], zeta=defaults['zeta_default'], chi=defaults['chi_default'], gamma=defaults['gamma_default'], phi=defaults['phi_default'])
    np.testing.assert_allclose(cirq.unitary(reconstructed), u, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(defaults['theta_default'], theta, atol=1e-06)
    np.testing.assert_allclose(defaults['zeta_default'], zeta, atol=1e-06)
    np.testing.assert_allclose(defaults['chi_default'], chi, atol=1e-06)
    np.testing.assert_allclose(defaults['gamma_default'], gamma, atol=1e-06)
    np.testing.assert_allclose(defaults['phi_default'], phi, atol=1e-06)

def test_qsc_r2_try_defaults_from_unitary_returns_none_for_non_fsim_s2_2():
    """A generic complex unitary that is not a PhasedFSimGate must return None."""
    u = _random_unitary(4, seed=7)

    class _GenericGate(cirq.Gate):

        def _num_qubits_(self):
            return 2

        def _unitary_(self):
            return u
    assert _try_defaults_from_unitary(_GenericGate()) is None

def test_qsc_r2_phased_fsim_angles_from_gate_all_five_keys_s2_3():
    """Exercise all 5 keys of phased_fsim_angles_from_gate for a PhasedFSimGate."""
    theta, zeta, chi, gamma, phi = (0.37, -0.21, 0.13, 0.29, -0.17)
    gate = cirq.PhasedFSimGate(theta=theta, zeta=zeta, chi=chi, gamma=gamma, phi=phi)
    angles = phased_fsim_angles_from_gate(gate)
    assert set(angles.keys()) == {'theta_default', 'zeta_default', 'chi_default', 'gamma_default', 'phi_default'}
    np.testing.assert_allclose(angles['theta_default'], theta, atol=1e-12)
    np.testing.assert_allclose(angles['zeta_default'], zeta, atol=1e-12)
    np.testing.assert_allclose(angles['chi_default'], chi, atol=1e-12)
    np.testing.assert_allclose(angles['gamma_default'], gamma, atol=1e-12)
    np.testing.assert_allclose(angles['phi_default'], phi, atol=1e-12)
    reconstructed = cirq.PhasedFSimGate(theta=angles['theta_default'], zeta=angles['zeta_default'], chi=angles['chi_default'], gamma=angles['gamma_default'], phi=angles['phi_default'])
    np.testing.assert_allclose(cirq.unitary(reconstructed), cirq.unitary(gate), rtol=1e-06, atol=1e-07)

def test_qsc_r2_phased_fsim_angles_from_gate_sqrt_iswap_and_fsim_s2_4():
    """Exercise the SQRT_ISWAP, SQRT_ISWAP_INV, and FSimGate branches."""
    a = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP)
    assert set(a.keys()) == {'theta_default', 'zeta_default', 'chi_default', 'gamma_default', 'phi_default'}
    np.testing.assert_allclose(a['theta_default'], -np.pi / 4, atol=1e-12)
    for k in ('zeta_default', 'chi_default', 'gamma_default', 'phi_default'):
        np.testing.assert_allclose(a[k], 0.0, atol=1e-12)
    b = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP_INV)
    np.testing.assert_allclose(b['theta_default'], np.pi / 4, atol=1e-12)
    for k in ('zeta_default', 'chi_default', 'gamma_default', 'phi_default'):
        np.testing.assert_allclose(b[k], 0.0, atol=1e-12)
    fsim = cirq.FSimGate(theta=0.31, phi=-0.42)
    c = phased_fsim_angles_from_gate(fsim)
    np.testing.assert_allclose(c['theta_default'], 0.31, atol=1e-12)
    np.testing.assert_allclose(c['phi_default'], -0.42, atol=1e-12)
    for k in ('zeta_default', 'chi_default', 'gamma_default'):
        np.testing.assert_allclose(c[k], 0.0, atol=1e-12)

def test_qsc_r2_characterize_options_initial_simplex_and_names_s2_5():
    """Exercise get_initial_simplex_and_names and verify exact simplex geometry."""
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    simplex, names = opts.get_initial_simplex_and_names(initial_simplex_step_size=0.25)
    assert names == ['theta', 'zeta', 'chi', 'gamma', 'phi']
    assert simplex.shape == (6, 5)
    np.testing.assert_allclose(simplex[0], [0.1, 0.2, 0.3, 0.4, 0.5], atol=1e-12)
    for i in range(5):
        expected = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
        expected[i] += 0.25
        np.testing.assert_allclose(simplex[i + 1], expected, atol=1e-12)

def test_qsc_r2_characterize_options_missing_default_raises_s2_6():
    """get_initial_simplex_and_names must raise if a characterized default is None."""
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1)
    with pytest.raises(ValueError, match='zeta_default was not set'):
        opts.get_initial_simplex_and_names()

def test_qsc_r2_characterize_options_defaults_set_partial_raises_s2_7():
    """defaults_set must raise when only some defaults are set."""
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1)
    with pytest.raises(ValueError, match='Some angles are set'):
        opts.defaults_set()

def test_qsc_r2_characterize_options_defaults_set_all_and_none_s2_8():
    opts_none = XEBPhasedFSimCharacterizationOptions()
    assert opts_none.defaults_set() is False
    opts_all = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    assert opts_all.defaults_set() is True

def test_qsc_r2_characterize_options_iter_angles_and_parameterized_gate_s2_9():
    """Exercise _iter_angles, _iter_angles_for_characterization, and
    get_parameterized_gate with a mix of characterized and fixed angles."""
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=True, characterize_gamma=False, characterize_phi=True, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    all_angles = list(opts._iter_angles())
    assert len(all_angles) == 5
    assert [s.name for _, _, s in all_angles] == ['theta', 'zeta', 'chi', 'gamma', 'phi']
    assert [c for c, _, _ in all_angles] == [True, False, True, False, True]
    char_angles = list(opts._iter_angles_for_characterization())
    assert [s.name for _, s in char_angles] == ['theta', 'chi', 'phi']
    assert [d for d, _ in char_angles] == [0.1, 0.3, 0.5]
    gate = opts.get_parameterized_gate()
    assert isinstance(gate, cirq.PhasedFSimGate)
    assert gate.theta == THETA_SYMBOL
    assert gate.zeta == 0.2
    assert gate.chi == CHI_SYMBOL
    assert gate.gamma == 0.4
    assert gate.phi == PHI_SYMBOL

def test_qsc_r2_characterize_options_with_defaults_from_gate_s2_10():
    """with_defaults_from_gate must populate all five defaults from a gate."""
    gate = cirq.PhasedFSimGate(theta=0.11, zeta=0.22, chi=0.33, gamma=0.44, phi=0.55)
    opts = XEBPhasedFSimCharacterizationOptions().with_defaults_from_gate(gate)
    assert opts.theta_default == pytest.approx(0.11)
    assert opts.zeta_default == pytest.approx(0.22)
    assert opts.chi_default == pytest.approx(0.33)
    assert opts.gamma_default == pytest.approx(0.44)
    assert opts.phi_default == pytest.approx(0.55)
    assert opts.defaults_set() is True

def test_qsc_r2_sqrt_iswap_xeb_options_s2_11():
    opts = SqrtISwapXEBOptions()
    assert opts.theta_default == pytest.approx(-np.pi / 4)
    assert opts.zeta_default == pytest.approx(0.0)
    assert opts.chi_default == pytest.approx(0.0)
    assert opts.gamma_default == pytest.approx(0.0)
    assert opts.phi_default == pytest.approx(0.0)

def test_qsc_r2_fit_exponential_decays_without_variance_column_s2_12():
    """When fidelity_variance is absent, layer_fid_std must equal the fit std."""
    cycle_depths = np.array([1, 2, 3, 4, 5])
    fidelities = 0.9 * 0.85 ** cycle_depths
    df = pd.DataFrame({'pair': ['p0'] * 5, 'cycle_depth': cycle_depths, 'fidelity': fidelities})
    result = fit_exponential_decays(df)
    row = result.iloc[0]
    assert 'layer_fid_std' in result.columns
    assert row['layer_fid_std'] >= 0.0
    np.testing.assert_allclose(row['a'], 0.9, rtol=0.001, atol=0.0001)
    np.testing.assert_allclose(row['layer_fid'], 0.85, rtol=0.001, atol=0.0001)

def test_qsc_r2_fit_exponential_decays_with_layer_and_pair_i_s2_13():
    """Exercise the layer_i/pair_i grouping branch."""
    cycle_depths = np.array([1, 2, 3, 4])
    fidelities = 0.9 * 0.8 ** cycle_depths
    df = pd.DataFrame({'layer_i': [0] * 4, 'pair_i': [0] * 4, 'pair': ['p0'] * 4, 'cycle_depth': cycle_depths, 'fidelity': fidelities})
    result = fit_exponential_decays(df)
    assert len(result) == 1
    row = result.iloc[0]
    np.testing.assert_allclose(row['a'], 0.9, rtol=0.001, atol=0.0001)
    np.testing.assert_allclose(row['layer_fid'], 0.8, rtol=0.001, atol=0.0001)

def test_qsc_r2_fit_exponential_decay_insufficient_positives_s2_14():
    """When <= 1 positive fidelity exists, return the sentinel tuple."""
    cycle_depths = np.array([1, 2, 3])
    fidelities = np.array([0.0, 0.0, 0.5])
    a, layer_fid, a_std, layer_fid_std = _fit_exponential_decay(cycle_depths, fidelities)
    assert a == 0
    assert layer_fid == 0
    assert np.isinf(a_std)
    assert np.isinf(layer_fid_std)

def test_qsc_r2_fit_exponential_decay_exact_recovery_s2_15():
    """Verify exact recovery of a and layer_fid from noiseless data."""
    cycle_depths = np.array([1, 2, 3, 4, 5, 6])
    a_true = 0.97
    layer_fid_true = 0.88
    fidelities = a_true * layer_fid_true ** cycle_depths
    a, layer_fid, a_std, layer_fid_std = _fit_exponential_decay(cycle_depths, fidelities)
    np.testing.assert_allclose(a, a_true, rtol=0.0001, atol=1e-05)
    np.testing.assert_allclose(layer_fid, layer_fid_true, rtol=0.0001, atol=1e-05)
    assert a_std >= 0.0
    assert layer_fid_std >= 0.0

def test_qsc_r2_exponential_decay_formula_s2_16():
    """exponential_decay must compute a * layer_fid**cycle_depths exactly."""
    cycle_depths = np.array([0, 1, 2, 3])
    out = exponential_decay(cycle_depths, 0.9, 0.8)
    expected = 0.9 * 0.8 ** cycle_depths
    np.testing.assert_allclose(out, expected, rtol=1e-12, atol=1e-12)

def test_qsc_r2_benchmark_2q_xeb_fidelities_empty_cycle_depths_raises_s2_17():
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.Moment([cirq.SQRT_ISWAP(q0, q1)]))
    sampled_df = _make_sampled_df_for_circuits([circuit], [1], pairs=[(q0, q1)], seed=19)
    with pytest.raises(ValueError, match='non-empty'):
        benchmark_2q_xeb_fidelities(sampled_df=sampled_df, circuits=[circuit], cycle_depths=[])

def test_qsc_r2_benchmark_2q_xeb_fidelities_missing_cycle_depth_raises_s2_18():
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.Moment([cirq.SQRT_ISWAP(q0, q1)]))
    sampled_df = _make_sampled_df_for_circuits([circuit], [1], pairs=[(q0, q1)], seed=23)
    with pytest.raises(ValueError, match='not available'):
        benchmark_2q_xeb_fidelities(sampled_df=sampled_df, circuits=[circuit], cycle_depths=[1, 99])

def test_qsc_r2_phased_fsim_angles_roundtrip_through_unitary_s2_19():
    """Differential: phased_fsim_angles_from_gate -> PhasedFSimGate -> unitary
    must reproduce the original unitary for a generic complex gate."""
    theta, zeta, chi, gamma, phi = (0.37, -0.21, 0.13, 0.29, -0.17)
    gate = cirq.PhasedFSimGate(theta=theta, zeta=zeta, chi=chi, gamma=gamma, phi=phi)
    angles = phased_fsim_angles_from_gate(gate)
    reconstructed = cirq.PhasedFSimGate(theta=angles['theta_default'], zeta=angles['zeta_default'], chi=angles['chi_default'], gamma=angles['gamma_default'], phi=angles['phi_default'])
    np.testing.assert_allclose(cirq.unitary(reconstructed), cirq.unitary(gate), rtol=1e-06, atol=1e-07)

def test_qsc_r2_try_defaults_from_unitary_roundtrip_generic_s2_20():
    """Differential: _try_defaults_from_unitary on a wrapped PhasedFSimGate
    must recover angles whose reconstructed unitary matches the original."""
    theta, zeta, chi, gamma, phi = (0.37, -0.21, 0.13, 0.29, -0.17)
    u = _phased_fsim_unitary_s2(theta, zeta, chi, gamma, phi)

    class _Wrapped(cirq.Gate):

        def _num_qubits_(self):
            return 2

        def _unitary_(self):
            return u
    defaults = _try_defaults_from_unitary(_Wrapped())
    assert defaults is not None
    reconstructed = cirq.PhasedFSimGate(theta=defaults['theta_default'], zeta=defaults['zeta_default'], chi=defaults['chi_default'], gamma=defaults['gamma_default'], phi=defaults['phi_default'])
    np.testing.assert_allclose(cirq.unitary(reconstructed), u, rtol=1e-06, atol=1e-07)

def test_qsc_r2_should_parameterize_gate_types_s2_21():
    """should_parameterize must accept PhasedFSimGate, ISwapPowGate, FSimGate
    and reject unrelated gates."""
    q0, q1 = cirq.LineQubit.range(2)
    assert XEBPhasedFSimCharacterizationOptions.should_parameterize(cirq.PhasedFSimGate(theta=0.1).on(q0, q1))
    assert XEBPhasedFSimCharacterizationOptions.should_parameterize(cirq.ISWAP(q0, q1))
    assert XEBPhasedFSimCharacterizationOptions.should_parameterize(cirq.FSimGate(theta=0.1, phi=0.2).on(q0, q1))
    assert not XEBPhasedFSimCharacterizationOptions.should_parameterize(cirq.CZ(q0, q1))
    assert not XEBPhasedFSimCharacterizationOptions.should_parameterize(cirq.X(q0))
