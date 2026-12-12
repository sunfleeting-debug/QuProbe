from __future__ import annotations

# === Segment 0 ===
"""Deterministic unit tests for ``cirq.experiments.xeb_fitting``.

All symbols are imported from the installed ``cirq.experiments.xeb_fitting``
package (never from ``target_source_readonly``).
"""
import dataclasses
import types
import numpy as np
import pandas as pd
import pytest
import sympy
import cirq
from cirq.experiments import xeb_fitting as xf
from cirq.experiments.random_quantum_circuit_generation import random_rotations_between_two_qubit_circuit
Q0, Q1 = cirq.LineQubit.range(2)

def _multindex(n_circuits: int, cycle_depths):
    return pd.MultiIndex.from_product([range(n_circuits), list(cycle_depths)], names=['circuit_i', 'cycle_depth'])

def _make_sampled_and_simulated(n_circuits: int, cycle_depths, pure_probs_by_depth, *, sampled_probs_by_depth=None, with_pair_columns: bool=True):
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
    return (sampled_df, simulated_df)

def _single_gate_circuits(gate, depths, length=None):
    length = length if length is not None else max(depths) + 2
    return [cirq.Circuit([gate.on(Q0, Q1)] * length) for _ in depths]

def test_symbols_are_named_correctly_s0_1():
    assert xf.THETA_SYMBOL == sympy.Symbol('theta')
    assert xf.ZETA_SYMBOL == sympy.Symbol('zeta')
    assert xf.CHI_SYMBOL == sympy.Symbol('chi')
    assert xf.GAMMA_SYMBOL == sympy.Symbol('gamma')
    assert xf.PHI_SYMBOL == sympy.Symbol('phi')

def test_try_defaults_from_unitary_returns_none_for_non_unitary_gate_s0_2():
    assert xf._try_defaults_from_unitary(cirq.MeasurementGate(1)) is None

def test_try_defaults_from_unitary_returns_none_for_non_phased_fsim_s0_3():
    assert xf._try_defaults_from_unitary(cirq.CNOT) is None

def test_try_defaults_from_unitary_recovers_phased_fsim_angles_s0_4():
    gate = cirq.PhasedFSimGate(theta=0.31, zeta=-0.22, chi=0.13, gamma=0.07, phi=-0.4)
    defaults = xf._try_defaults_from_unitary(gate)
    assert defaults is not None
    assert set(defaults) == {'theta_default', 'zeta_default', 'chi_default', 'gamma_default', 'phi_default'}
    for name, value in defaults.items():
        assert np.isclose(value, getattr(gate, name.replace('_default', '')), atol=1e-06)

def test_try_defaults_from_unitary_handles_zero_sin_theta_s0_5():
    gate = cirq.PhasedFSimGate(theta=0.0, zeta=0.25, chi=0.9, gamma=0.1, phi=0.2)
    defaults = xf._try_defaults_from_unitary(gate)
    assert defaults is not None
    assert defaults['chi_default'] == 0.0
    assert np.isclose(defaults['zeta_default'], 0.25)

def test_try_defaults_from_unitary_handles_zero_cos_theta_s0_6():
    defaults = xf._try_defaults_from_unitary(cirq.ISWAP)
    assert defaults is not None
    assert defaults['zeta_default'] == 0.0
    assert np.isclose(defaults['theta_default'], -np.pi / 2)

def test_try_defaults_from_unitary_identity_s0_7():
    defaults = xf._try_defaults_from_unitary(cirq.IdentityGate(2))
    assert defaults is not None
    for value in defaults.values():
        assert np.isclose(value, 0.0)

def test_phased_fsim_angles_from_gate_sqrt_iswap_s0_8():
    expected = {'theta_default': -np.pi / 4, 'zeta_default': 0.0, 'chi_default': 0.0, 'gamma_default': 0.0, 'phi_default': 0.0}
    assert xf.phased_fsim_angles_from_gate(cirq.SQRT_ISWAP) == expected

def test_phased_fsim_angles_from_gate_sqrt_iswap_inv_s0_9():
    angles = xf.phased_fsim_angles_from_gate(cirq.SQRT_ISWAP_INV)
    assert np.isclose(angles['theta_default'], np.pi / 4)
    assert angles['zeta_default'] == 0.0
    assert angles['chi_default'] == 0.0
    assert angles['gamma_default'] == 0.0
    assert angles['phi_default'] == 0.0

def test_phased_fsim_angles_from_gate_fsim_s0_10():
    angles = xf.phased_fsim_angles_from_gate(cirq.FSimGate(theta=0.4, phi=-0.3))
    assert np.isclose(angles['theta_default'], 0.4)
    assert np.isclose(angles['phi_default'], -0.3)
    assert angles['zeta_default'] == 0.0
    assert angles['chi_default'] == 0.0
    assert angles['gamma_default'] == 0.0

def test_phased_fsim_angles_from_gate_phased_fsim_s0_11():
    gate = cirq.PhasedFSimGate(theta=0.1, zeta=0.2, chi=-0.3, gamma=0.4, phi=-0.5)
    assert xf.phased_fsim_angles_from_gate(gate) == {'theta_default': gate.theta, 'zeta_default': gate.zeta, 'chi_default': gate.chi, 'gamma_default': gate.gamma, 'phi_default': gate.phi}

def test_phased_fsim_angles_from_gate_phased_fsim_normalizes_angles_s0_12():
    gate = cirq.PhasedFSimGate(theta=1.0, zeta=2.0, chi=3.0, gamma=4.0, phi=5.0)
    angles = xf.phased_fsim_angles_from_gate(gate)
    assert np.isclose(angles['gamma_default'], 4.0 - 2 * np.pi)
    assert np.isclose(angles['phi_default'], 5.0 - 2 * np.pi)

def test_phased_fsim_angles_from_gate_via_unitary_s0_13():
    angles = xf.phased_fsim_angles_from_gate(cirq.ISWAP)
    assert np.isclose(angles['theta_default'], -np.pi / 2)
    for name in ('zeta_default', 'chi_default', 'gamma_default', 'phi_default'):
        assert np.isclose(angles[name], 0.0, atol=1e-06)

def test_phased_fsim_angles_from_gate_unknown_raises_s0_14():
    with pytest.raises(ValueError, match='Unknown default angles'):
        xf.phased_fsim_angles_from_gate(cirq.CNOT)

def test_abstract_base_cannot_be_instantiated_s0_15():
    with pytest.raises(TypeError):
        xf.XEBCharacterizationOptions()

def test_options_is_frozen_dataclass_s0_16():
    options = xf.XEBPhasedFSimCharacterizationOptions()
    assert dataclasses.is_dataclass(options)
    with pytest.raises(dataclasses.FrozenInstanceError):
        options.characterize_theta = False

def test_options_defaults_are_none_and_all_characterized_s0_17():
    options = xf.XEBPhasedFSimCharacterizationOptions()
    assert options.characterize_theta
    assert options.characterize_zeta
    assert options.characterize_chi
    assert options.characterize_gamma
    assert options.characterize_phi
    for symbol_name in ('theta', 'zeta', 'chi', 'gamma', 'phi'):
        assert getattr(options, f'{symbol_name}_default') is None

def test_iter_angles_order_and_content_s0_18():
    options = xf.XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5, characterize_chi=False)
    angles = list(options._iter_angles())
    assert [s.name for _, _, s in angles] == ['theta', 'zeta', 'chi', 'gamma', 'phi']
    assert [d for _, d, _ in angles] == [0.1, 0.2, 0.3, 0.4, 0.5]
    characterized = list(options._iter_angles_for_characterization())
    assert [s.name for _, s in characterized] == ['theta', 'zeta', 'gamma', 'phi']
    assert [d for d, _ in characterized] == [0.1, 0.2, 0.4, 0.5]

def test_get_initial_simplex_and_names_standard_s0_19():
    options = xf.XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    simplex, names = options.get_initial_simplex_and_names(initial_simplex_step_size=0.25)
    assert names == ['theta', 'zeta', 'chi', 'gamma', 'phi']
    assert simplex.shape == (6, 5)
    np.testing.assert_allclose(simplex[0], [0.1, 0.2, 0.3, 0.4, 0.5])
    for i in range(5):
        expected = simplex[0].copy()
        expected[i] += 0.25
        np.testing.assert_allclose(simplex[i + 1], expected)

def test_get_initial_simplex_respects_characterize_flags_s0_20():
    options = xf.XEBPhasedFSimCharacterizationOptions(characterize_theta=False, characterize_zeta=True, characterize_chi=False, characterize_gamma=True, characterize_phi=False, zeta_default=0.2, gamma_default=0.4)
    simplex, names = options.get_initial_simplex_and_names()
    assert names == ['zeta', 'gamma']
    assert simplex.shape == (3, 2)
    np.testing.assert_allclose(simplex, [[0.2, 0.4], [0.3, 0.4], [0.2, 0.5]], atol=1e-12)

def test_get_initial_simplex_default_step_size_s0_21():
    options = xf.XEBPhasedFSimCharacterizationOptions(theta_default=0.0, zeta_default=0.0, chi_default=0.0, gamma_default=0.0, phi_default=0.0)
    assert xf.XEBPhasedFSimCharacterizationOptions.get_initial_simplex_and_names.__defaults__ == (0.1,)
    simplex, _ = options.get_initial_simplex_and_names()
    np.testing.assert_allclose(simplex[1] - simplex[0], [0.1, 0, 0, 0, 0])

def test_get_initial_simplex_missing_default_raises_s0_22():
    options = xf.XEBPhasedFSimCharacterizationOptions(theta_default=0.1)
    with pytest.raises(ValueError, match='zeta_default was not set'):
        options.get_initial_simplex_and_names()

def test_get_initial_simplex_all_flags_false_gives_single_row_s0_23():
    options = xf.XEBPhasedFSimCharacterizationOptions(characterize_theta=False, characterize_zeta=False, characterize_chi=False, characterize_gamma=False, characterize_phi=False)
    simplex, names = options.get_initial_simplex_and_names()
    assert names == []
    assert simplex.shape == (1, 0)

def test_get_parameterized_gate_all_characterized_s0_24():
    options = xf.XEBPhasedFSimCharacterizationOptions(theta_default=1, zeta_default=2, chi_default=3, gamma_default=4, phi_default=5)
    gate = options.get_parameterized_gate()
    assert gate == cirq.PhasedFSimGate(theta=sympy.Symbol('theta'), zeta=sympy.Symbol('zeta'), chi=sympy.Symbol('chi'), gamma=sympy.Symbol('gamma'), phi=sympy.Symbol('phi'))

def test_get_parameterized_gate_with_fixed_angles_s0_25():
    options = xf.XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=False, characterize_gamma=True, characterize_phi=False, theta_default=0.0, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    gate = options.get_parameterized_gate()
    assert isinstance(gate, cirq.PhasedFSimGate)
    assert gate.theta == sympy.Symbol('theta')
    assert gate.gamma == sympy.Symbol('gamma')
    assert gate.zeta == 0.2
    assert gate.chi == 0.3
    assert gate.phi == 0.5

def test_get_parameterized_gate_missing_non_characterized_default_raises_s0_26():
    options = xf.XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=False, characterize_gamma=False, characterize_phi=False, theta_default=0.0)
    with pytest.raises(TypeError):
        options.get_parameterized_gate()

@pytest.mark.parametrize('op, expected', [(cirq.PhasedFSimGate(theta=0.1).on(Q0, Q1), True), (cirq.ISWAP.on(Q0, Q1), True), ((cirq.ISWAP ** 0.3).on(Q0, Q1), True), (cirq.FSimGate(theta=0.1, phi=0.2).on(Q0, Q1), True), (cirq.SQRT_ISWAP.on(Q0, Q1), True), (cirq.X(Q0), False), (cirq.CZ(Q0, Q1), False), (cirq.CNOT(Q0, Q1), False)])
def test_should_parameterize_s0_27(op, expected):
    assert xf.XEBPhasedFSimCharacterizationOptions.should_parameterize(op) is expected

def test_defaults_set_all_set_s0_28():
    options = xf.XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    assert options.defaults_set() is True

def test_defaults_set_none_set_s0_29():
    options = xf.XEBPhasedFSimCharacterizationOptions()
    assert options.defaults_set() is False

def test_defaults_set_partial_raises_s0_30():
    options = xf.XEBPhasedFSimCharacterizationOptions(theta_default=0.1, chi_default=0.3)
    with pytest.raises(ValueError, match='Some angles are set'):
        options.defaults_set()

def test_defaults_set_requires_every_angle_even_if_not_characterized_s0_31():
    options = xf.XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=False, characterize_gamma=False, characterize_phi=False, theta_default=0.1)
    with pytest.raises(ValueError, match='Some angles are set'):
        options.defaults_set()

def test_defaults_set_all_set_even_if_not_all_characterized_s0_32():
    options = xf.XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=False, characterize_gamma=False, characterize_phi=False, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    assert options.defaults_set() is True

def test_with_defaults_from_gate_preserves_characterize_flags_s0_33():
    options = xf.XEBPhasedFSimCharacterizationOptions(characterize_theta=False, characterize_zeta=True, characterize_chi=False, characterize_gamma=True, characterize_phi=False)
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

def test_with_defaults_from_gate_custom_func_s0_34():

    def custom(gate):
        return {'theta_default': 0.11, 'zeta_default': 0.22, 'chi_default': 0.33, 'gamma_default': 0.44, 'phi_default': 0.55}
    options = xf.XEBPhasedFSimCharacterizationOptions()
    updated = options.with_defaults_from_gate(cirq.X, gate_to_angles_func=custom)
    assert updated.defaults_set()
    assert updated.theta_default == 0.11
    assert updated.phi_default == 0.55

def test_with_defaults_from_gate_does_not_mutate_original_s0_35():
    options = xf.XEBPhasedFSimCharacterizationOptions()
    updated = options.with_defaults_from_gate(cirq.SQRT_ISWAP)
    assert updated is not options
    assert options.theta_default is None
    assert np.isclose(updated.theta_default, -np.pi / 4)

def test_sqrt_iswap_xeb_options_s0_36():
    options = xf.SqrtISwapXEBOptions()
    assert isinstance(options, xf.XEBPhasedFSimCharacterizationOptions)
    assert np.isclose(options.theta_default, -np.pi / 4)
    assert options.zeta_default == 0.0
    assert options.chi_default == 0.0
    assert options.gamma_default == 0.0
    assert options.phi_default == 0.0

def test_sqrt_iswap_xeb_options_passthrough_kwargs_s0_37():
    options = xf.SqrtISwapXEBOptions(characterize_zeta=False)
    assert options.characterize_zeta is False
    assert np.isclose(options.theta_default, -np.pi / 4)

def test_options_json_roundtrip_s0_38():
    options = xf.XEBPhasedFSimCharacterizationOptions(characterize_chi=False, theta_default=0.1, zeta_default=0.2, gamma_default=0.4)
    json_str = cirq.to_json(options)
    restored = cirq.read_json(json_text=json_str)
    assert restored == options

def test_parameterize_circuit_replaces_phased_fsim_gates_s0_39():
    options = xf.XEBPhasedFSimCharacterizationOptions(theta_default=0.0, zeta_default=0.0, chi_default=0.0, gamma_default=0.0, phi_default=0.0)
    circuit = cirq.Circuit([cirq.PhasedFSimGate(theta=0.5).on(Q0, Q1), cirq.X(Q0), cirq.FSimGate(theta=0.1, phi=0.2).on(Q0, Q1)])
    parameterized = xf.parameterize_circuit(circuit, options)
    gates = [op.gate for op in parameterized.all_operations()]
    assert isinstance(gates[0], cirq.PhasedFSimGate)
    assert gates[0].theta == sympy.Symbol('theta')
    assert isinstance(gates[1], cirq.XPowGate)
    assert isinstance(gates[2], cirq.PhasedFSimGate)
    assert parameterized.all_qubits() == circuit.all_qubits()
    assert len(parameterized.moments) == len(circuit.moments)
    for original, new in zip(circuit.all_operations(), parameterized.all_operations()):
        assert original.qubits == new.qubits

def test_parameterize_circuit_preserves_non_target_operations_identity_s0_40():
    options = xf.XEBPhasedFSimCharacterizationOptions(theta_default=0.0, zeta_default=0.0, chi_default=0.0, gamma_default=0.0, phi_default=0.0)
    circuit = cirq.Circuit([cirq.Y(Q1), cirq.CZ(Q0, Q1)])
    parameterized = xf.parameterize_circuit(circuit, options)
    ops = list(parameterized.all_operations())
    assert ops[0] == cirq.Y(Q1)
    assert ops[1] == cirq.CZ(Q0, Q1)

def test_parameterize_circuit_with_target_gatefamily_s0_41():
    options = xf.XEBPhasedFSimCharacterizationOptions(theta_default=0.0, zeta_default=0.0, chi_default=0.0, gamma_default=0.0, phi_default=0.0)
    circuit = cirq.Circuit([cirq.CZ(Q0, Q1), cirq.PhasedFSimGate(theta=0.3).on(Q0, Q1)])
    gate_family = cirq.GateFamily(cirq.CZPowGate)
    parameterized = xf.parameterize_circuit(circuit, options, target_gatefamily=gate_family)
    ops = list(parameterized.all_operations())
    assert isinstance(ops[0].gate, cirq.PhasedFSimGate)
    assert ops[0].gate.theta == sympy.Symbol('theta')
    assert isinstance(ops[1].gate, cirq.PhasedFSimGate)
    assert ops[1].gate.theta == sympy.Symbol('theta')

def test_parameterize_circuit_resolves_parameters_s0_42():
    options = xf.XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    circuit = cirq.Circuit([cirq.PhasedFSimGate(theta=0.5).on(Q0, Q1)])
    parameterized = xf.parameterize_circuit(circuit, options)
    resolved = cirq.resolve_parameters(parameterized, {'theta': 0.9, 'zeta': 0.2, 'chi': 0.3, 'gamma': 0.4, 'phi': 0.5})
    gate = list(resolved.all_operations())[0].gate
    assert isinstance(gate, cirq.PhasedFSimGate)
    assert np.isclose(gate.theta, 0.9)

def test_benchmark_rejects_empty_cycle_depths_s0_43():
    sampled_df, _ = _make_sampled_and_simulated(1, [1, 2], {1: [0.5, 0.2, 0.2, 0.1], 2: [0.4] * 4})
    with pytest.raises(ValueError, match='non-empty array_like'):
        xf.benchmark_2q_xeb_fidelities(sampled_df, [], cycle_depths=[])

def test_benchmark_rejects_unknown_cycle_depths_s0_44(monkeypatch):
    sampled_df, _ = _make_sampled_and_simulated(1, [1, 2], {1: [0.5, 0.2, 0.2, 0.1], 2: [0.4] * 4})
    with pytest.raises(ValueError, match='not.*available in `sampled_df`'):
        xf.benchmark_2q_xeb_fidelities(sampled_df, [], cycle_depths=[1, 5])

def test_benchmark_default_uses_sampled_cycle_depths_s0_45(monkeypatch):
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
    assert set(result.columns) >= {'cycle_depth', 'fidelity', 'fidelity_variance', 'pair'}
    assert list(result['cycle_depth']) == [1, 2, 3]
    np.testing.assert_allclose(result['fidelity'].values, 1.0, atol=1e-12)
    assert (result['fidelity_variance'].values >= 0).all()

def test_benchmark_matches_hand_computed_estimator_s0_46(monkeypatch):
    pure = {1: [0.6, 0.2, 0.15, 0.05], 2: [0.4, 0.3, 0.2, 0.1]}
    sampled = {1: [0.5, 0.25, 0.2, 0.05], 2: [0.1, 0.2, 0.3, 0.4]}
    sampled_df, simulated_df = _make_sampled_and_simulated(2, [1, 2], pure, sampled_probs_by_depth=sampled)
    monkeypatch.setattr(xf, 'simulate_2q_xeb_circuits', lambda *a, **k: simulated_df)
    result = xf.benchmark_2q_xeb_fidelities(sampled_df, [])
    D = 4
    for depth in (1, 2):
        p = np.asarray(pure[depth])
        s = np.asarray(sampled[depth])
        e_u = np.sum(p ** 2)
        u_u = np.sum(p) / D
        m_u = np.sum(p * s)
        var_m_u = np.sum(p ** 3 * (1 - p))
        x = e_u - u_u
        y = m_u - u_u
        expected_fid = 2 * x * y / (2 * x ** 2)
        expected_var = 2 * var_m_u * x ** 2 / (2 * x ** 2) ** 2
        row = result[result['cycle_depth'] == depth].iloc[0]
        assert np.isclose(row['fidelity'], expected_fid)
        assert np.isclose(row['fidelity_variance'], expected_var)

def test_benchmark_forwards_param_resolver_and_pool_s0_47(monkeypatch):
    pure = {1: [0.6, 0.2, 0.15, 0.05]}
    sampled_df, simulated_df = _make_sampled_and_simulated(1, [1], pure)
    captured = {}
    pool = object()

    def fake_simulate(circuits, cycle_depths, param_resolver=None, pool=None):
        captured['param_resolver'] = param_resolver
        captured['pool'] = pool
        return simulated_df
    monkeypatch.setattr(xf, 'simulate_2q_xeb_circuits', fake_simulate)
    xf.benchmark_2q_xeb_fidelities(sampled_df, [], cycle_depths=[1], param_resolver={'theta': 0.1}, pool=pool)
    assert captured['param_resolver'] == {'theta': 0.1}
    assert captured['pool'] is pool

def test_benchmark_subsets_cycle_depths_s0_48(monkeypatch):
    pure = {1: [0.6, 0.2, 0.15, 0.05], 2: [0.4, 0.3, 0.2, 0.1], 3: [0.7, 0.1, 0.1, 0.1]}
    sampled_df, simulated_df = _make_sampled_and_simulated(1, [1, 2, 3], pure)

    def fake_simulate(circuits, cycle_depths, param_resolver=None, pool=None):
        return simulated_df.loc[(slice(None), list(cycle_depths)), :]
    monkeypatch.setattr(xf, 'simulate_2q_xeb_circuits', fake_simulate)
    result = xf.benchmark_2q_xeb_fidelities(sampled_df, [], cycle_depths=[1, 3])
    assert list(result['cycle_depth']) == [1, 3]

def test_benchmark_without_pair_columns_groups_by_cycle_depth_only_s0_49(monkeypatch):
    pure = {1: [0.6, 0.2, 0.15, 0.05], 2: [0.4, 0.3, 0.2, 0.1]}
    sampled_df, simulated_df = _make_sampled_and_simulated(2, [1, 2], pure, with_pair_columns=False)
    monkeypatch.setattr(xf, 'simulate_2q_xeb_circuits', lambda *a, **k: simulated_df)
    result = xf.benchmark_2q_xeb_fidelities(sampled_df, [])
    assert 'pair_i' not in result.columns
    assert list(result['cycle_depth']) == [1, 2]
    np.testing.assert_allclose(result['fidelity'].values, 1.0, atol=1e-12)

def test_benchmark_multiple_pairs_are_kept_separate_s0_50(monkeypatch):
    pure = {1: [0.6, 0.2, 0.15, 0.05]}
    sampled_df, simulated_df = _make_sampled_and_simulated(1, [1], pure)
    sampled_df['pair'] = 'q0_q1'
    second = sampled_df.copy()
    second['pair'] = 'q2_q3'
    second['pair_i'] = 1
    combined = pd.concat([sampled_df, second])
    combined.index = pd.MultiIndex.from_arrays([combined.index.get_level_values('circuit_i'), combined.index.get_level_values('cycle_depth')], names=['circuit_i', 'cycle_depth'])
    sim = pd.concat([simulated_df, simulated_df])
    sim.index = combined.index
    monkeypatch.setattr(xf, 'simulate_2q_xeb_circuits', lambda *a, **k: sim)
    result = xf.benchmark_2q_xeb_fidelities(combined, [])
    assert set(result['pair']) == {'q0_q1', 'q2_q3'}
    assert len(result) == 2

def test_benchmark_conflicting_pair_in_group_raises_s0_51(monkeypatch):
    pure = {1: [0.6, 0.2, 0.15, 0.05]}
    sampled_df, simulated_df = _make_sampled_and_simulated(1, [1], pure)
    sampled_df['pair'] = 'q0_q1'
    second = sampled_df.copy()
    second['pair'] = 'q2_q3'
    combined = pd.concat([sampled_df, second])
    combined.index = pd.MultiIndex.from_arrays([combined.index.get_level_values('circuit_i'), combined.index.get_level_values('cycle_depth')], names=['circuit_i', 'cycle_depth'])
    sim = pd.concat([simulated_df, simulated_df])
    sim.index = combined.index
    monkeypatch.setattr(xf, 'simulate_2q_xeb_circuits', lambda *a, **k: sim)
    with pytest.raises(AssertionError, match='multiple'):
        xf.benchmark_2q_xeb_fidelities(combined, [])

def test_benchmark_accepts_numpy_cycle_depths_s0_52(monkeypatch):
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

def test_simulate_2q_xeb_circuits_truncates_to_cycle_depths_s0_53():
    circuit = random_rotations_between_two_qubit_circuit(Q0, Q1, depth=3, two_qubit_op_factory=lambda a, b, prng: cirq.PhasedFSimGate(theta=-np.pi / 4).on(a, b), seed=3)
    cycle_depths = [1, 2, 3]
    simulated = xf.simulate_2q_xeb_circuits([circuit], cycle_depths)
    assert simulated.index.names == ['circuit_i', 'cycle_depth']
    assert list(simulated.index.get_level_values('cycle_depth')) == cycle_depths
    for cd in cycle_depths:
        probs = np.asarray(simulated.loc[(0, cd), 'pure_probs'], dtype=float)
        assert probs.shape == (4,)
        assert np.all(probs >= 0)
        assert np.isclose(probs.sum(), 1.0)
        expected = np.abs(circuit[:2 * cd + 1].final_state_vector(qubit_order=[Q0, Q1])) ** 2
        np.testing.assert_allclose(probs, expected, atol=1e-08)
    again = xf.simulate_2q_xeb_circuits([circuit], cycle_depths)
    pd.testing.assert_frame_equal(simulated, again)

def test_benchmark_with_real_simulation_s0_54():
    """Integration test using the real circuit simulator (no monkeypatching)."""
    cycle_depths = [1, 2, 3]
    gate = cirq.PhasedFSimGate(theta=-np.pi / 4)
    circuits = [random_rotations_between_two_qubit_circuit(Q0, Q1, depth=max(cycle_depths) + 2, two_qubit_op_factory=lambda a, b, prng: gate.on(a, b), seed=100 + i) for i in range(2)]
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
    assert np.all(result['fidelity'].values > 0.8)
    assert np.all(result['fidelity_variance'].values >= 0)

def test_exponential_decay_values_s0_55():
    depths = np.array([0, 1, 2, 3])
    np.testing.assert_allclose(xf.exponential_decay(depths, 0.9, 0.5), [0.9, 0.45, 0.225, 0.1125])

def test_exponential_decay_scalar_input_s0_56():
    assert np.isclose(xf.exponential_decay(0, 0.7, 0.9), 0.7)

@pytest.mark.parametrize('fidelities', [[0.0, 0.0], [-0.5, 0.2], [0.0]])
def test_fit_exponential_decay_one_or_fewer_positives_s0_57(fidelities):
    depths = np.arange(len(fidelities))
    a, layer_fid, a_std, layer_fid_std = xf._fit_exponential_decay(depths, fidelities)
    assert (a, layer_fid) == (0, 0)
    assert a_std == np.inf
    assert layer_fid_std == np.inf

def test_fit_exponential_decay_perfect_data_s0_58():
    true_a, true_layer_fid = (0.95, 0.9)
    depths = np.arange(1, 8)
    fidelities = xf.exponential_decay(depths, true_a, true_layer_fid)
    a, layer_fid, a_std, layer_fid_std = xf._fit_exponential_decay(depths, fidelities)
    assert np.isclose(a, true_a, atol=0.001)
    assert np.isclose(layer_fid, true_layer_fid, atol=0.001)
    assert a_std >= 0
    assert layer_fid_std >= 0

def test_fit_exponential_decay_accepts_lists_s0_59():
    a, layer_fid, _, _ = xf._fit_exponential_decay([1, 2, 3], [0.8, 0.64, 0.512])
    assert np.isclose(a, 1.0, atol=0.0001)
    assert np.isclose(layer_fid, 0.8, atol=0.0001)

def _fidelity_df(include_variance=True, include_indices=False):
    rows = []
    for layer_i, pair_i, pair, a, layer_fid in [(0, 0, 'q0_q1', 0.95, 0.9), (0, 1, 'q2_q3', 0.9, 0.8)]:
        for cd in [1, 2, 3, 4, 5]:
            fidelity = a * layer_fid ** cd
            row = {'pair': pair, 'cycle_depth': cd, 'fidelity': fidelity}
            if include_variance:
                row['fidelity_variance'] = 1e-06
            if include_indices:
                row['layer_i'] = layer_i
                row['pair_i'] = pair_i
            rows.append(row)
    return pd.DataFrame(rows)

def test_fit_exponential_decays_by_pair_s0_60():
    df = _fidelity_df()
    result = xf.fit_exponential_decays(df)
    assert isinstance(result, pd.DataFrame)
    assert set(result.columns) == {'a', 'layer_fid', 'cycle_depths', 'fidelities', 'a_std', 'layer_fid_std'}
    assert list(result.index) == ['q0_q1', 'q2_q3']
    assert np.isclose(result.loc['q0_q1', 'a'], 0.95, atol=0.01)
    assert np.isclose(result.loc['q0_q1', 'layer_fid'], 0.9, atol=0.01)
    assert np.isclose(result.loc['q2_q3', 'layer_fid'], 0.8, atol=0.01)
    np.testing.assert_allclose(result.loc['q0_q1', 'cycle_depths'], [1, 2, 3, 4, 5])
    _, _, _, raw_layer_fid_std = xf._fit_exponential_decay(np.array([1, 2, 3, 4, 5]), 0.95 * 0.9 ** np.array([1, 2, 3, 4, 5]))
    expected = np.sqrt(raw_layer_fid_std ** 2 + 1e-06)
    np.testing.assert_allclose(np.asarray(result.loc['q0_q1', 'layer_fid_std'], dtype=float), expected)

def test_fit_exponential_decays_without_variance_column_s0_61():
    df = _fidelity_df(include_variance=False)
    result = xf.fit_exponential_decays(df)
    layer_fid_std = np.asarray(result.loc['q0_q1', 'layer_fid_std'], dtype=float)
    _, _, _, raw_layer_fid_std = xf._fit_exponential_decay(np.array([1, 2, 3, 4, 5]), 0.95 * 0.9 ** np.array([1, 2, 3, 4, 5]))
    np.testing.assert_allclose(layer_fid_std, raw_layer_fid_std)

def test_fit_exponential_decays_with_layer_and_pair_indices_s0_62():
    df = _fidelity_df(include_indices=True)
    result = xf.fit_exponential_decays(df)
    assert result.index.names == ['layer_i', 'pair_i', 'pair']
    assert len(result) == 2
    assert set(result.index.get_level_values('pair')) == {'q0_q1', 'q2_q3'}

def test_fit_exponential_decays_no_positive_fidelity_s0_63():
    df = _fidelity_df()
    df['fidelity'] = 0.0
    result = xf.fit_exponential_decays(df)
    assert (result['a'] == 0).all()
    assert (result['layer_fid'] == 0).all()
    assert all((np.all(np.isinf(np.asarray(v, dtype=float))) for v in result['layer_fid_std']))

def test_fit_exponential_decays_negative_fidelities_still_fit_s0_64():
    df = _fidelity_df()
    df.loc[df.index[:2], 'fidelity'] = -0.1
    result = xf.fit_exponential_decays(df)
    assert np.isfinite(result.loc['q0_q1', 'layer_fid'])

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
        depths = list(cycle_depths) if cycle_depths is not None else sorted(sampled_df.index.get_level_values('cycle_depth').unique())
        return pd.DataFrame({'cycle_depth': depths, 'fidelity': [fidelity] * len(depths)})
    return fake

def _char_sampled_df(pair='q0_q1'):
    index = pd.MultiIndex.from_product([[0], [1, 2]], names=['circuit_i', 'cycle_depth'])
    return pd.DataFrame({'pair': [pair] * 2, 'sampled_probs': [[0.25] * 4] * 2}, index=index)

def test_characterize_phased_fsim_parameters_with_xeb_s0_65(monkeypatch):
    target = {'theta': 0.3, 'zeta': -0.2, 'chi': 0.1, 'gamma': 0.05, 'phi': -0.15}
    options = _quadratic_options(target)
    monkeypatch.setattr(xf, 'benchmark_2q_xeb_fidelities', _quadratic_benchmark(target))
    result = xf.characterize_phased_fsim_parameters_with_xeb(_char_sampled_df(), ['circuit'], [1, 2], options, verbose=False)
    assert isinstance(result, xf.XEBCharacterizationResult)
    assert list(result.optimization_results) == ['q0_q1']
    assert list(result.final_params) == ['q0_q1']
    fitted = result.final_params['q0_q1']
    assert set(fitted) == {'theta', 'zeta', 'chi', 'gamma', 'phi'}
    for name, value in target.items():
        assert np.isclose(fitted[name], value, atol=0.001)
    assert set(result.fidelities_df.columns) >= {'cycle_depth', 'fidelity'}
    assert len(result.fidelities_df) == 2

def test_characterize_only_some_angles_s0_66(monkeypatch):
    target = {'theta': 0.3, 'zeta': -0.2, 'chi': 0.1, 'gamma': 0.05, 'phi': -0.15}
    options = _quadratic_options(target, characterize=('theta', 'gamma'))
    seen_resolvers = []

    def fake(sampled_df, circuits, cycle_depths=None, param_resolver=None, pool=None):
        seen_resolvers.append(dict(param_resolver))
        return pd.DataFrame({'cycle_depth': [1], 'fidelity': [0.5]})
    monkeypatch.setattr(xf, 'benchmark_2q_xeb_fidelities', fake)
    result = xf.characterize_phased_fsim_parameters_with_xeb(_char_sampled_df(), [], [1], options, verbose=False)
    assert set(result.final_params['q0_q1']) == {'theta', 'gamma'}
    for resolver in seen_resolvers:
        assert set(resolver) == {'theta', 'gamma'}

def test_characterize_verbose_prints_s0_67(monkeypatch, capsys):
    target = {'theta': 0.3, 'zeta': -0.2, 'chi': 0.1, 'gamma': 0.05, 'phi': -0.15}
    options = _quadratic_options(target, characterize=('theta',))
    monkeypatch.setattr(xf, 'benchmark_2q_xeb_fidelities', _quadratic_benchmark(target))
    xf.characterize_phased_fsim_parameters_with_xeb(_char_sampled_df(), [], [1], options, verbose=True, xatol=1e-06, fatol=1e-06)
    captured = capsys.readouterr()
    assert 'Simulating with' in captured.out
    assert 'theta' in captured.out
    assert 'Loss:' in captured.out

def test_characterize_forwards_pool_s0_68(monkeypatch):
    target = {'theta': 0.3, 'zeta': -0.2, 'chi': 0.1, 'gamma': 0.05, 'phi': -0.15}
    options = _quadratic_options(target, characterize=('theta',))
    pools = []
    sentinel = object()

    def fake(sampled_df, circuits, cycle_depths=None, param_resolver=None, pool=None):
        pools.append(pool)
        return pd.DataFrame({'cycle_depth': [1], 'fidelity': [0.5]})
    monkeypatch.setattr(xf, 'benchmark_2q_xeb_fidelities', fake)
    xf.characterize_phased_fsim_parameters_with_xeb(_char_sampled_df(), [], [1], options, verbose=False, pool=sentinel)
    assert pools
    assert all((p is sentinel for p in pools[:-1]))
    assert pools[-1] is None

def test_characterize_result_is_frozen_s0_69():
    result = xf.XEBCharacterizationResult(optimization_results={}, final_params={}, fidelities_df=pd.DataFrame())
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.final_params = {}

def test_characterize_by_pair_runs_each_pair_s0_70(monkeypatch):
    target = {'theta': 0.3, 'zeta': -0.2, 'chi': 0.1, 'gamma': 0.05, 'phi': -0.15}
    options = _quadratic_options(target, characterize=('theta',))
    index = pd.MultiIndex.from_product([[0, 1], [1, 2]], names=['circuit_i', 'cycle_depth'])
    sampled_df = pd.DataFrame({'pair': ['q0_q1', 'q0_q1', 'q2_q3', 'q2_q3'], 'sampled_probs': [[0.25] * 4] * 4}, index=index)

    def fake(sampled_df, circuits, cycle_depths=None, param_resolver=None, pool=None):
        return pd.DataFrame({'cycle_depth': [1], 'fidelity': [0.5]})
    monkeypatch.setattr(xf, 'benchmark_2q_xeb_fidelities', fake)
    result = xf.characterize_phased_fsim_parameters_with_xeb_by_pair(sampled_df, [], [1], options)
    assert set(result.final_params) == {'q0_q1', 'q2_q3'}
    assert set(result.optimization_results) == {'q0_q1', 'q2_q3'}
    assert len(result.fidelities_df) == 2

def test_characterize_by_pair_uses_pool_s0_71(monkeypatch):
    target = {'theta': 0.3, 'zeta': -0.2, 'chi': 0.1, 'gamma': 0.05, 'phi': -0.15}
    options = _quadratic_options(target, characterize=('theta',))
    index = pd.MultiIndex.from_product([[0, 1], [1]], names=['circuit_i', 'cycle_depth'])
    sampled_df = pd.DataFrame({'pair': ['q0_q1', 'q2_q3'], 'sampled_probs': [[0.25] * 4] * 2}, index=index)

    class FakePool:

        def __init__(self):
            self.calls = 0

        def map(self, func, items):
            self.calls += 1
            return [func(item) for item in items]
    monkeypatch.setattr(xf, 'benchmark_2q_xeb_fidelities', lambda *a, **k: pd.DataFrame({'cycle_depth': [1], 'fidelity': [0.5]}))
    pool = FakePool()
    result = xf.characterize_phased_fsim_parameters_with_xeb_by_pair(sampled_df, [], [1], options, pool=pool)
    assert pool.calls == 1
    assert set(result.final_params) == {'q0_q1', 'q2_q3'}

def test_closure_calls_characterize_serially_s0_72(monkeypatch):
    target = {'theta': 0.3, 'zeta': -0.2, 'chi': 0.1, 'gamma': 0.05, 'phi': -0.15}
    options = _quadratic_options(target, characterize=('theta',))
    captured = {}

    def fake_characterize(**kwargs):
        captured.update(kwargs)
        return xf.XEBCharacterizationResult({}, {}, pd.DataFrame())
    monkeypatch.setattr(xf, 'characterize_phased_fsim_parameters_with_xeb', fake_characterize)
    closure = xf._CharacterizePhasedFsimParametersWithXebClosure(parameterized_circuits=[], cycle_depths=[1], options=options, initial_simplex_step_size=0.2, xatol=0.0001, fatol=1e-05)
    result = closure(_char_sampled_df())
    assert isinstance(result, xf.XEBCharacterizationResult)
    assert captured['verbose'] is False
    assert captured['pool'] is None
    assert captured['initial_simplex_step_size'] == 0.2
    assert captured['xatol'] == 0.0001
    assert captured['fatol'] == 1e-05
    assert captured['options'] is options

def test_before_and_after_characterization_s0_73():
    fidelities_df_0 = _fidelity_df()
    final_params = {'q0_q1': {'theta': 0.1, 'zeta': 0.2}, 'q2_q3': {'theta': 0.3, 'zeta': 0.4}}
    characterization_result = xf.XEBCharacterizationResult(optimization_results={}, final_params=final_params, fidelities_df=fidelities_df_0)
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

def test_before_and_after_characterization_uses_only_characterized_angles_s0_74():
    fidelities_df_0 = _fidelity_df()
    final_params = {'q0_q1': {'theta': 0.1}, 'q2_q3': {'theta': 0.3}}
    characterization_result = xf.XEBCharacterizationResult(optimization_results={}, final_params=final_params, fidelities_df=fidelities_df_0)
    result = xf.before_and_after_characterization(fidelities_df_0, characterization_result)
    assert 'theta' in result.columns
    assert 'zeta' not in result.columns

def test_before_and_after_characterization_joins_distinct_frames_s0_75():
    fidelities_df_0 = _fidelity_df()
    fidelities_df_c = _fidelity_df().copy()
    fidelities_df_c['fidelity'] = fidelities_df_c['fidelity'] * 0.5
    final_params = {'q0_q1': {'theta': 0.1}, 'q2_q3': {'theta': 0.3}}
    characterization_result = xf.XEBCharacterizationResult(optimization_results={}, final_params=final_params, fidelities_df=fidelities_df_c)
    result = xf.before_and_after_characterization(fidelities_df_0, characterization_result)
    assert result.index.name == 'pair'
    for pair in ('q0_q1', 'q2_q3'):
        before = np.asarray(result.loc[pair, 'fidelities_0'], dtype=float)
        after = np.asarray(result.loc[pair, 'fidelities_c'], dtype=float)
        np.testing.assert_allclose(after, before * 0.5)
        np.testing.assert_allclose(np.asarray(result.loc[pair, 'layer_fid_c'], dtype=float), np.asarray(result.loc[pair, 'layer_fid_0'], dtype=float), rtol=1e-06)

def test_real_characterization_end_to_end_s0_76():
    cycle_depths = [1, 2, 3]
    true_gate = cirq.PhasedFSimGate(theta=-np.pi / 4, zeta=0.05)
    circuits = [random_rotations_between_two_qubit_circuit(Q0, Q1, depth=max(cycle_depths) + 2, two_qubit_op_factory=lambda a, b, prng: true_gate.on(a, b), seed=7 + i) for i in range(2)]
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
    options = xf.XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=False, characterize_gamma=False, characterize_phi=False, theta_default=-0.6, zeta_default=0.0, chi_default=0.0, gamma_default=0.0, phi_default=0.0)
    parameterized_circuits = [xf.parameterize_circuit(c, options) for c in circuits]
    result = xf.characterize_phased_fsim_parameters_with_xeb(sampled_df, parameterized_circuits, cycle_depths, options, verbose=False, xatol=0.001, fatol=0.0001)
    assert isinstance(result, xf.XEBCharacterizationResult)
    assert set(result.final_params) == {'q0_q1'}
    fitted = result.final_params['q0_q1']
    assert set(fitted) == {'theta', 'zeta'}
    assert all((np.isfinite(v) for v in fitted.values()))
    assert abs(fitted['theta'] - -np.pi / 4) < abs(-0.6 - -np.pi / 4)
    assert list(result.fidelities_df['cycle_depth']) == cycle_depths
    assert np.all(np.isfinite(result.fidelities_df['fidelity'].values))
    decay = xf.fit_exponential_decays(result.fidelities_df)
    assert len(decay) == 1
    assert np.isfinite(decay.iloc[0]['layer_fid'])

# === Segment 1 ===
import dataclasses
import types
import numpy as np
import pandas as pd
import pytest
import sympy
import cirq
from cirq.experiments import xeb_fitting as xf
from cirq.experiments.random_quantum_circuit_generation import random_rotations_between_two_qubit_circuit

def _make_sampled_df_for_characterization(seed: int=42):
    """Build a small sampled_df suitable for characterization."""
    rng = np.random.default_rng(seed)
    qubits = cirq.LineQubit.range(2)
    circuits = []
    cycle_depths = [1, 2, 3]
    for depth in cycle_depths:
        c = cirq.Circuit()
        for _ in range(depth):
            c.append(cirq.PhasedFSimGate(theta=0.1, phi=0.2).on(*qubits))
        circuits.append(c)
    from cirq.experiments.xeb_simulation import simulate_2q_xeb_circuits
    sim_df = simulate_2q_xeb_circuits(circuits=circuits, cycle_depths=cycle_depths)
    rows = []
    for (circuit_i, cycle_depth), row in sim_df.iterrows():
        pure = np.asarray(row['pure_probs'])
        sampled = rng.multinomial(1000, pure) / 1000.0
        rows.append({'circuit_i': circuit_i, 'cycle_depth': cycle_depth, 'pure_probs': pure, 'sampled_probs': sampled, 'pair': (qubits[0], qubits[1])})
    df = pd.DataFrame(rows).set_index(['circuit_i', 'cycle_depth'])
    return (df, circuits, cycle_depths)

def test_qsc_r1_try_defaults_from_unitary_all_five_keys_s1_1():
    """Exercise every key returned by `_try_defaults_from_unitary` (L220)."""
    theta = 0.37
    zeta = 0.21
    chi = -0.13
    gamma = 0.09
    phi = 0.44
    gate = cirq.PhasedFSimGate(theta=theta, zeta=zeta, chi=chi, gamma=gamma, phi=phi)
    result = xf._try_defaults_from_unitary(gate)
    assert result is not None
    for k in ('theta_default', 'phi_default', 'gamma_default', 'zeta_default', 'chi_default'):
        assert k in result
    u_gate = cirq.unitary(gate)
    u_recon = cirq.unitary(cirq.PhasedFSimGate(theta=result['theta_default'], zeta=result['zeta_default'], chi=result['chi_default'], gamma=result['gamma_default'], phi=result['phi_default']))
    np.testing.assert_allclose(u_recon, u_gate, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(result['theta_default'], theta, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(result['zeta_default'], zeta, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(result['chi_default'], chi, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(result['gamma_default'], gamma, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(result['phi_default'], phi, rtol=1e-06, atol=1e-07)

def test_qsc_r1_try_defaults_from_unitary_returns_none_for_non_phased_fsim_s1_2():
    """A gate whose unitary is not a PhasedFSimGate must return None."""
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    gate = cirq.MatrixGate(U)
    assert xf._try_defaults_from_unitary(gate) is None

def test_qsc_r1_phased_fsim_angles_from_gate_phased_fsim_all_keys_s1_3():
    """Exercise L233 (defaults dict) and L251 (PhasedFSimGate branch) keys."""
    theta = 0.37
    zeta = 0.21
    chi = -0.13
    gamma = 0.09
    phi = 0.44
    gate = cirq.PhasedFSimGate(theta=theta, zeta=zeta, chi=chi, gamma=gamma, phi=phi)
    result = xf.phased_fsim_angles_from_gate(gate)
    assert set(result.keys()) == {'theta_default', 'zeta_default', 'chi_default', 'gamma_default', 'phi_default'}
    np.testing.assert_allclose(result['theta_default'], theta, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(result['zeta_default'], zeta, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(result['chi_default'], chi, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(result['gamma_default'], gamma, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(result['phi_default'], phi, rtol=1e-06, atol=1e-07)

def test_qsc_r1_phased_fsim_angles_from_gate_sqrt_iswap_s1_4():
    """SQRT_ISWAP branch: theta_default = -pi/4, others 0."""
    result = xf.phased_fsim_angles_from_gate(cirq.SQRT_ISWAP)
    assert set(result.keys()) == {'theta_default', 'zeta_default', 'chi_default', 'gamma_default', 'phi_default'}
    np.testing.assert_allclose(result['theta_default'], -np.pi / 4, rtol=1e-06, atol=1e-07)
    for k in ('zeta_default', 'chi_default', 'gamma_default', 'phi_default'):
        assert result[k] == 0.0

def test_qsc_r1_phased_fsim_angles_from_gate_sqrt_iswap_inv_s1_5():
    """SQRT_ISWAP_INV branch: theta_default = +pi/4, others 0."""
    result = xf.phased_fsim_angles_from_gate(cirq.SQRT_ISWAP_INV)
    np.testing.assert_allclose(result['theta_default'], np.pi / 4, rtol=1e-06, atol=1e-07)
    for k in ('zeta_default', 'chi_default', 'gamma_default', 'phi_default'):
        assert result[k] == 0.0

def test_qsc_r1_phased_fsim_angles_from_gate_fsim_s1_6():
    """FSimGate branch: theta/phi set, others 0."""
    gate = cirq.FSimGate(theta=0.37, phi=0.44)
    result = xf.phased_fsim_angles_from_gate(gate)
    np.testing.assert_allclose(result['theta_default'], 0.37, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(result['phi_default'], 0.44, rtol=1e-06, atol=1e-07)
    for k in ('zeta_default', 'chi_default', 'gamma_default'):
        assert result[k] == 0.0

def test_qsc_r1_exponential_decay_exact_values_s1_7():
    """exponential_decay: a * layer_fid**x."""
    x = np.array([0, 1, 2, 3])
    a = 0.8
    layer_fid = 0.5
    result = xf.exponential_decay(x, a, layer_fid)
    expected = a * layer_fid ** x
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)

def test_qsc_r1_fit_exponential_decay_insufficient_positives_s1_8():
    """_fit_exponential_decay returns (0,0,inf,inf) when <=1 positive fidelity."""
    cycle_depths = np.array([1, 2, 3])
    fidelities = np.array([0.0, 0.0, 0.5])
    a, layer_fid, a_std, layer_fid_std = xf._fit_exponential_decay(cycle_depths, fidelities)
    assert a == 0
    assert layer_fid == 0
    assert a_std == np.inf
    assert layer_fid_std == np.inf

def test_qsc_r1_phased_fsim_options_get_initial_simplex_and_names_s1_9():
    """get_initial_simplex_and_names: exact simplex structure."""
    options = xf.XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=False, characterize_gamma=False, characterize_phi=False, theta_default=0.1, zeta_default=0.2, chi_default=0.0, gamma_default=0.0, phi_default=0.0)
    simplex, names = options.get_initial_simplex_and_names(initial_simplex_step_size=0.1)
    assert names == ['theta', 'zeta']
    assert simplex.shape == (3, 2)
    np.testing.assert_allclose(simplex[0], [0.1, 0.2])
    np.testing.assert_allclose(simplex[1], [0.2, 0.2])
    np.testing.assert_allclose(simplex[2], [0.1, 0.3])

def test_qsc_r1_phased_fsim_options_get_initial_simplex_missing_default_raises_s1_10():
    """Missing default raises ValueError."""
    options = xf.XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=False, characterize_gamma=False, characterize_phi=False, theta_default=None)
    with pytest.raises(ValueError, match='theta_default was not set'):
        options.get_initial_simplex_and_names()

def test_qsc_r1_phased_fsim_options_get_parameterized_gate_s1_11():
    """get_parameterized_gate: characterized angles become symbols."""
    options = xf.XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=True, characterize_gamma=False, characterize_phi=True, theta_default=0.0, zeta_default=0.2, chi_default=0.0, gamma_default=0.3, phi_default=0.0)
    gate = options.get_parameterized_gate()
    assert isinstance(gate, cirq.PhasedFSimGate)
    assert gate.theta == xf.THETA_SYMBOL
    assert gate.zeta == 0.2
    assert gate.chi == xf.CHI_SYMBOL
    assert gate.gamma == 0.3
    assert gate.phi == xf.PHI_SYMBOL

def test_qsc_r1_phased_fsim_options_defaults_set_s1_12():
    """defaults_set: True when all set, False when none, raises when partial."""
    all_set = xf.XEBPhasedFSimCharacterizationOptions(theta_default=0.0, zeta_default=0.0, chi_default=0.0, gamma_default=0.0, phi_default=0.0)
    assert all_set.defaults_set() is True
    none_set = xf.XEBPhasedFSimCharacterizationOptions()
    assert none_set.defaults_set() is False
    partial = xf.XEBPhasedFSimCharacterizationOptions(theta_default=0.0)
    with pytest.raises(ValueError, match='Some angles are set'):
        partial.defaults_set()

def test_qsc_r1_phased_fsim_options_with_defaults_from_gate_s1_13():
    """with_defaults_from_gate: copies characterize flags and sets defaults."""
    options = xf.XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=True, characterize_gamma=False, characterize_phi=True)
    gate = cirq.PhasedFSimGate(theta=0.1, zeta=0.2, chi=0.3, gamma=0.4, phi=0.5)
    new_options = options.with_defaults_from_gate(gate)
    assert new_options.characterize_theta is True
    assert new_options.characterize_zeta is False
    assert new_options.characterize_chi is True
    assert new_options.characterize_gamma is False
    assert new_options.characterize_phi is True
    np.testing.assert_allclose(new_options.theta_default, 0.1)
    np.testing.assert_allclose(new_options.zeta_default, 0.2)
    np.testing.assert_allclose(new_options.chi_default, 0.3)
    np.testing.assert_allclose(new_options.gamma_default, 0.4)
    np.testing.assert_allclose(new_options.phi_default, 0.5)

def test_qsc_r1_sqrt_iswap_xeb_options_s1_14():
    """SqrtISwapXEBOptions: theta_default = -pi/4."""
    options = xf.SqrtISwapXEBOptions()
    np.testing.assert_allclose(options.theta_default, -np.pi / 4, rtol=1e-06, atol=1e-07)
    assert options.zeta_default == 0.0
    assert options.chi_default == 0.0
    assert options.gamma_default == 0.0
    assert options.phi_default == 0.0

def test_qsc_r1_parameterize_circuit_replaces_phased_fsim_s1_15():
    """parameterize_circuit: PhasedFSimGate replaced with parameterized gate."""
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit([cirq.PhasedFSimGate(theta=0.1, phi=0.2).on(q0, q1), cirq.X(q0)])
    options = xf.XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=False, characterize_gamma=False, characterize_phi=True, theta_default=0.0, zeta_default=0.0, chi_default=0.0, gamma_default=0.0, phi_default=0.0)
    new_circuit = xf.parameterize_circuit(circuit, options)
    ops_list = list(new_circuit.all_operations())
    phased_ops = [op for op in ops_list if isinstance(op.gate, cirq.PhasedFSimGate)]
    assert len(phased_ops) == 1
    gate = phased_ops[0].gate
    assert gate.theta == xf.THETA_SYMBOL
    assert gate.phi == xf.PHI_SYMBOL
    x_ops = [op for op in ops_list if op.gate == cirq.X]
    assert len(x_ops) == 1

def test_qsc_r1_parameterize_circuit_with_target_gatefamily_s1_16():
    """parameterize_circuit with target_gatefamily parameterizes matching ops."""
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit([cirq.PhasedFSimGate(theta=0.1, phi=0.2).on(q0, q1), cirq.ISWAP(q0, q1)])
    options = xf.XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=False, characterize_gamma=False, characterize_phi=False, theta_default=0.0, zeta_default=0.0, chi_default=0.0, gamma_default=0.0, phi_default=0.0)
    target = cirq.GateFamily(cirq.ISWAP)
    new_circuit = xf.parameterize_circuit(circuit, options, target_gatefamily=target)
    ops_list = list(new_circuit.all_operations())
    phased_ops = [op for op in ops_list if isinstance(op.gate, cirq.PhasedFSimGate)]
    assert len(phased_ops) == 2

def test_qsc_r1_benchmark_2q_xeb_fidelities_empty_cycle_depths_raises_s1_17():
    """Empty cycle_depths raises ValueError."""
    df = pd.DataFrame({'pure_probs': [np.ones(4) / 4], 'sampled_probs': [np.ones(4) / 4]}, index=pd.MultiIndex.from_tuples([(0, 1)], names=['circuit_i', 'cycle_depth']))
    with pytest.raises(ValueError, match='non-empty'):
        xf.benchmark_2q_xeb_fidelities(df, [], cycle_depths=[])

def test_qsc_r1_benchmark_2q_xeb_fidelities_missing_cycle_depths_raises_s1_18():
    """cycle_depths not in sampled_df raises ValueError."""
    df = pd.DataFrame({'pure_probs': [np.ones(4) / 4], 'sampled_probs': [np.ones(4) / 4]}, index=pd.MultiIndex.from_tuples([(0, 1)], names=['circuit_i', 'cycle_depth']))
    with pytest.raises(ValueError, match='not available'):
        xf.benchmark_2q_xeb_fidelities(df, [], cycle_depths=[1, 2, 3])

def test_qsc_r1_characterization_result_dataclass_s1_19():
    """XEBCharacterizationResult is a frozen dataclass with expected fields."""
    assert dataclasses.is_dataclass(xf.XEBCharacterizationResult)
    fields = {f.name for f in dataclasses.fields(xf.XEBCharacterizationResult)}
    assert fields == {'optimization_results', 'final_params', 'fidelities_df'}

def test_qsc_r1_closure_dataclass_s1_20():
    """_CharacterizePhasedFsimParametersWithXebClosure is a frozen dataclass."""
    assert dataclasses.is_dataclass(xf._CharacterizePhasedFsimParametersWithXebClosure)
    fields = {f.name for f in dataclasses.fields(xf._CharacterizePhasedFsimParametersWithXebClosure)}
    assert 'parameterized_circuits' in fields
    assert 'cycle_depths' in fields
    assert 'options' in fields
    assert 'initial_simplex_step_size' in fields
    assert 'xatol' in fields
    assert 'fatol' in fields

def test_qsc_r1_phased_fsim_options_json_dict_s1_21():
    """_json_dict_ returns a dict with all fields."""
    options = xf.XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=True, characterize_gamma=False, characterize_phi=True, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    d = options._json_dict_()
    assert d['characterize_theta'] is True
    assert d['characterize_zeta'] is False
    assert d['characterize_chi'] is True
    assert d['characterize_gamma'] is False
    assert d['characterize_phi'] is True
    np.testing.assert_allclose(d['theta_default'], 0.1)
    np.testing.assert_allclose(d['zeta_default'], 0.2)
    np.testing.assert_allclose(d['chi_default'], 0.3)
    np.testing.assert_allclose(d['gamma_default'], 0.4)
    np.testing.assert_allclose(d['phi_default'], 0.5)

def test_qsc_r1_should_parameterize_s1_22():
    """should_parameterize: True for PhasedFSimGate, ISwapPowGate, FSimGate."""
    q0, q1 = cirq.LineQubit.range(2)
    assert xf.XEBPhasedFSimCharacterizationOptions.should_parameterize(cirq.PhasedFSimGate(theta=0.1).on(q0, q1))
    assert xf.XEBPhasedFSimCharacterizationOptions.should_parameterize(cirq.ISWAP(q0, q1))
    assert xf.XEBPhasedFSimCharacterizationOptions.should_parameterize(cirq.FSimGate(theta=0.1, phi=0.2).on(q0, q1))
    assert not xf.XEBPhasedFSimCharacterizationOptions.should_parameterize(cirq.X(q0))

# === Segment 2 ===
import dataclasses
import types
import numpy as np
import pandas as pd
import pytest
import sympy
import cirq
from cirq.experiments import xeb_fitting as xf
from cirq.experiments.random_quantum_circuit_generation import random_rotations_between_two_qubit_circuit

def test_qsc_r2_try_defaults_from_unitary_all_keys_exact_s2_1():
    """Exercise all 5 keys of _try_defaults_from_unitary with exact value checks."""
    theta, zeta, chi, gamma, phi = (0.37, 0.21, -0.13, 0.29, -0.17)
    gate = cirq.PhasedFSimGate(theta=theta, zeta=zeta, chi=chi, gamma=gamma, phi=phi)
    result = xf._try_defaults_from_unitary(gate)
    assert result is not None
    assert set(result.keys()) == {'theta_default', 'phi_default', 'gamma_default', 'zeta_default', 'chi_default'}
    np.testing.assert_allclose(result['theta_default'], theta, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(result['zeta_default'], zeta, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(result['chi_default'], chi, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(result['gamma_default'], gamma, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(result['phi_default'], phi, rtol=1e-06, atol=1e-07)
    u_orig = cirq.unitary(gate)
    u_recon = cirq.unitary(cirq.PhasedFSimGate(theta=result['theta_default'], zeta=result['zeta_default'], chi=result['chi_default'], gamma=result['gamma_default'], phi=result['phi_default']))
    np.testing.assert_allclose(u_orig, u_recon, rtol=1e-06, atol=1e-07)

def test_qsc_r2_try_defaults_from_unitary_returns_none_for_non_unitary_s2_2():
    """A gate with no unitary should return None."""

    class NoUnitaryGate(cirq.Gate):

        def num_qubits(self):
            return 2

        def _unitary_(self):
            return NotImplemented
    assert xf._try_defaults_from_unitary(NoUnitaryGate()) is None

def test_qsc_r2_try_defaults_from_unitary_returns_none_for_mismatch_s2_3():
    """A gate whose unitary is not a PhasedFSimGate should return None."""
    assert xf._try_defaults_from_unitary(cirq.CNOT) is None

def test_qsc_r2_phased_fsim_angles_from_gate_phased_fsim_all_keys_s2_4():
    """Exercise all 5 keys of phased_fsim_angles_from_gate for PhasedFSimGate (L251)."""
    theta, zeta, chi, gamma, phi = (0.41, -0.22, 0.15, -0.33, 0.27)
    gate = cirq.PhasedFSimGate(theta=theta, zeta=zeta, chi=chi, gamma=gamma, phi=phi)
    result = xf.phased_fsim_angles_from_gate(gate)
    assert set(result.keys()) == {'theta_default', 'zeta_default', 'chi_default', 'gamma_default', 'phi_default'}
    np.testing.assert_allclose(result['theta_default'], theta, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(result['zeta_default'], zeta, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(result['chi_default'], chi, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(result['gamma_default'], gamma, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(result['phi_default'], phi, rtol=1e-06, atol=1e-07)

def test_qsc_r2_phased_fsim_angles_from_gate_sqrt_iswap_s2_5():
    """SQRT_ISWAP should give theta_default = -pi/4 and all others 0."""
    result = xf.phased_fsim_angles_from_gate(cirq.SQRT_ISWAP)
    assert set(result.keys()) == {'theta_default', 'zeta_default', 'chi_default', 'gamma_default', 'phi_default'}
    np.testing.assert_allclose(result['theta_default'], -np.pi / 4, rtol=1e-06, atol=1e-07)
    for k in ('zeta_default', 'chi_default', 'gamma_default', 'phi_default'):
        assert result[k] == 0.0

def test_qsc_r2_phased_fsim_angles_from_gate_sqrt_iswap_inv_s2_6():
    """SQRT_ISWAP_INV should give theta_default = +pi/4 and all others 0."""
    result = xf.phased_fsim_angles_from_gate(cirq.SQRT_ISWAP_INV)
    np.testing.assert_allclose(result['theta_default'], np.pi / 4, rtol=1e-06, atol=1e-07)
    for k in ('zeta_default', 'chi_default', 'gamma_default', 'phi_default'):
        assert result[k] == 0.0

def test_qsc_r2_phased_fsim_angles_from_gate_fsim_s2_7():
    """FSimGate should give theta_default=theta, phi_default=phi, others 0."""
    gate = cirq.FSimGate(theta=0.5, phi=0.3)
    result = xf.phased_fsim_angles_from_gate(gate)
    assert set(result.keys()) == {'theta_default', 'zeta_default', 'chi_default', 'gamma_default', 'phi_default'}
    np.testing.assert_allclose(result['theta_default'], 0.5, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(result['phi_default'], 0.3, rtol=1e-06, atol=1e-07)
    for k in ('zeta_default', 'chi_default', 'gamma_default'):
        assert result[k] == 0.0

def test_qsc_r2_phased_fsim_angles_from_gate_unknown_raises_s2_8():
    """An unknown gate should raise ValueError."""
    with pytest.raises(ValueError, match='Unknown default angles'):
        xf.phased_fsim_angles_from_gate(cirq.CNOT)

def test_qsc_r2_fit_exponential_decays_per_pair_without_variance_s2_9():
    """Exercise _per_pair when fidelity_variance is absent."""
    a_true, layer_fid_true = (0.9, 0.85)
    cycle_depths = np.array([1, 2, 3, 4])
    fidelities = a_true * layer_fid_true ** cycle_depths
    fidelities_df = pd.DataFrame({'pair': [('q0', 'q1')] * len(cycle_depths), 'cycle_depth': cycle_depths, 'fidelity': fidelities})
    result = xf.fit_exponential_decays(fidelities_df)
    row = result.iloc[0]
    np.testing.assert_allclose(row['a'], a_true, rtol=0.001, atol=0.0001)
    np.testing.assert_allclose(row['layer_fid'], layer_fid_true, rtol=0.001, atol=0.0001)
    assert np.isfinite(row['layer_fid_std'])

def test_qsc_r2_fit_exponential_decays_multiple_pairs_s2_10():
    """Exercise _per_pair with multiple pairs and layer_i/pair_i columns."""
    cycle_depths = np.array([1, 2, 3, 4])
    rows = []
    for pair, a, lf in [(('q0', 'q1'), 0.95, 0.9), (('q1', 'q2'), 0.9, 0.85)]:
        for cd in cycle_depths:
            rows.append({'layer_i': 0, 'pair_i': 0, 'pair': pair, 'cycle_depth': cd, 'fidelity': a * lf ** cd, 'fidelity_variance': 1e-06})
    fidelities_df = pd.DataFrame(rows)
    result = xf.fit_exponential_decays(fidelities_df)
    assert len(result) == 2
    for key in ('a', 'layer_fid', 'cycle_depths', 'fidelities', 'a_std', 'layer_fid_std'):
        assert key in result.columns

def test_qsc_r2_fit_exponential_decay_insufficient_positives_s2_11():
    """When <=1 positive fidelity, return (0, 0, inf, inf)."""
    cycle_depths = np.array([1, 2, 3])
    fidelities = np.array([0.0, 0.0, 0.5])
    a, layer_fid, a_std, layer_fid_std = xf._fit_exponential_decay(cycle_depths, fidelities)
    assert a == 0
    assert layer_fid == 0
    assert a_std == np.inf
    assert layer_fid_std == np.inf

def test_qsc_r2_fit_exponential_decay_all_zeros_s2_12():
    """All-zero fidelities should hit the insufficient-positives branch."""
    cycle_depths = np.array([1, 2, 3])
    fidelities = np.array([0.0, 0.0, 0.0])
    a, layer_fid, a_std, layer_fid_std = xf._fit_exponential_decay(cycle_depths, fidelities)
    assert a == 0
    assert layer_fid == 0
    assert a_std == np.inf
    assert layer_fid_std == np.inf

def test_qsc_r2_fit_exponential_decay_exact_recovery_s2_13():
    """Exact exponential data should be recovered precisely."""
    a_true, layer_fid_true = (0.95, 0.9)
    cycle_depths = np.array([1, 2, 3, 4, 5])
    fidelities = a_true * layer_fid_true ** cycle_depths
    a, layer_fid, a_std, layer_fid_std = xf._fit_exponential_decay(cycle_depths, fidelities)
    np.testing.assert_allclose(a, a_true, rtol=0.001, atol=0.0001)
    np.testing.assert_allclose(layer_fid, layer_fid_true, rtol=0.001, atol=0.0001)
    assert np.isfinite(a_std)
    assert np.isfinite(layer_fid_std)

def test_qsc_r2_exponential_decay_exact_formula_s2_14():
    """exponential_decay should compute a * layer_fid**cycle_depths exactly."""
    cycle_depths = np.array([0, 1, 2, 3, 4])
    a, layer_fid = (0.95, 0.9)
    result = xf.exponential_decay(cycle_depths, a, layer_fid)
    expected = a * layer_fid ** cycle_depths
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(result[0], a, rtol=1e-12, atol=1e-15)

def test_qsc_r2_iter_angles_all_five_s2_15():
    """_iter_angles should yield all 5 (characterize, default, symbol) tuples."""
    opts = xf.XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=True, characterize_gamma=False, characterize_phi=True, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    angles = list(opts._iter_angles())
    assert len(angles) == 5
    names = [sym.name for _, _, sym in angles]
    assert names == ['theta', 'zeta', 'chi', 'gamma', 'phi']
    characterizes = [c for c, _, _ in angles]
    assert characterizes == [True, False, True, False, True]
    defaults = [d for _, d, _ in angles]
    assert defaults == [0.1, 0.2, 0.3, 0.4, 0.5]

def test_qsc_r2_iter_angles_for_characterization_filters_s2_16():
    """_iter_angles_for_characterization should only yield characterized angles."""
    opts = xf.XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=True, characterize_gamma=False, characterize_phi=True, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    angles = list(opts._iter_angles_for_characterization())
    assert len(angles) == 3
    names = [sym.name for _, sym in angles]
    assert names == ['theta', 'chi', 'phi']
    defaults = [d for d, _ in angles]
    assert defaults == [0.1, 0.3, 0.5]

def test_qsc_r2_get_initial_simplex_and_names_exact_s2_17():
    """Verify the exact simplex structure: x0 plus step_size * basis vectors."""
    opts = xf.XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=False, characterize_gamma=False, characterize_phi=False, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    simplex, names = opts.get_initial_simplex_and_names(initial_simplex_step_size=0.1)
    assert names == ['theta', 'zeta']
    assert simplex.shape == (3, 2)
    np.testing.assert_allclose(simplex[0], [0.1, 0.2], rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(simplex[1], [0.2, 0.2], rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(simplex[2], [0.1, 0.3], rtol=1e-12, atol=1e-15)

def test_qsc_r2_get_initial_simplex_missing_default_raises_s2_18():
    """If a characterized angle has no default, raise ValueError."""
    opts = xf.XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=False, characterize_gamma=False, characterize_phi=False, theta_default=None)
    with pytest.raises(ValueError, match='theta_default was not set'):
        opts.get_initial_simplex_and_names()

def test_qsc_r2_get_parameterized_gate_symbols_and_defaults_s2_19():
    """Verify the parameterized gate uses symbols for characterized angles and defaults otherwise."""
    opts = xf.XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=True, characterize_gamma=False, characterize_phi=True, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    gate = opts.get_parameterized_gate()
    assert isinstance(gate, cirq.PhasedFSimGate)
    assert gate.theta == xf.THETA_SYMBOL
    assert gate.zeta == 0.2
    assert gate.chi == xf.CHI_SYMBOL
    assert gate.gamma == 0.4
    assert gate.phi == xf.PHI_SYMBOL

def test_qsc_r2_defaults_set_all_none_s2_20():
    """All None defaults -> False."""
    opts = xf.XEBPhasedFSimCharacterizationOptions()
    assert opts.defaults_set() is False

def test_qsc_r2_defaults_set_all_set_s2_21():
    """All defaults set -> True."""
    opts = xf.XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    assert opts.defaults_set() is True

def test_qsc_r2_defaults_set_partial_raises_s2_22():
    """Partial defaults -> ValueError listing missing angles."""
    opts = xf.XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=None, chi_default=0.3, gamma_default=None, phi_default=0.5)
    with pytest.raises(ValueError, match='zeta'):
        opts.defaults_set()

def test_qsc_r2_with_defaults_from_gate_sqrt_iswap_s2_23():
    """with_defaults_from_gate(SQRT_ISWAP) should set theta_default=-pi/4."""
    opts = xf.XEBPhasedFSimCharacterizationOptions()
    new_opts = opts.with_defaults_from_gate(cirq.SQRT_ISWAP)
    np.testing.assert_allclose(new_opts.theta_default, -np.pi / 4, rtol=1e-06, atol=1e-07)
    assert new_opts.zeta_default == 0.0
    assert new_opts.chi_default == 0.0
    assert new_opts.gamma_default == 0.0
    assert new_opts.phi_default == 0.0
    assert new_opts.defaults_set() is True

def test_qsc_r2_with_defaults_from_gate_phased_fsim_s2_24():
    """with_defaults_from_gate(PhasedFSimGate) should copy all 5 angles."""
    gate = cirq.PhasedFSimGate(theta=0.1, zeta=0.2, chi=0.3, gamma=0.4, phi=0.5)
    opts = xf.XEBPhasedFSimCharacterizationOptions()
    new_opts = opts.with_defaults_from_gate(gate)
    np.testing.assert_allclose(new_opts.theta_default, 0.1, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(new_opts.zeta_default, 0.2, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(new_opts.chi_default, 0.3, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(new_opts.gamma_default, 0.4, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(new_opts.phi_default, 0.5, rtol=1e-06, atol=1e-07)

def test_qsc_r2_should_parameterize_s2_25():
    """should_parameterize should return True for PhasedFSimGate, ISwapPowGate, FSimGate."""
    q = cirq.LineQubit.range(2)
    assert xf.XEBPhasedFSimCharacterizationOptions.should_parameterize(cirq.PhasedFSimGate(theta=0.1).on(*q))
    assert xf.XEBPhasedFSimCharacterizationOptions.should_parameterize(cirq.ISWAP.on(*q))
    assert xf.XEBPhasedFSimCharacterizationOptions.should_parameterize(cirq.FSimGate(theta=0.1, phi=0.2).on(*q))
    assert not xf.XEBPhasedFSimCharacterizationOptions.should_parameterize(cirq.CNOT.on(*q))

def test_qsc_r2_before_and_after_characterization_exact_s2_26():
    """before_and_after_characterization should join pre/post fits and add angle columns."""
    cycle_depths = np.array([1, 2, 3, 4])
    pair = ('q0', 'q1')
    fidelities_df_0 = pd.DataFrame({'pair': [pair] * len(cycle_depths), 'cycle_depth': cycle_depths, 'fidelity': 0.95 * 0.9 ** cycle_depths, 'fidelity_variance': 1e-06})
    fidelities_df_c = pd.DataFrame({'pair': [pair] * len(cycle_depths), 'cycle_depth': cycle_depths, 'fidelity': 0.98 * 0.95 ** cycle_depths, 'fidelity_variance': 1e-06})
    result = xf.XEBCharacterizationResult(optimization_results={pair: None}, final_params={pair: {'theta': 0.1, 'zeta': 0.2}}, fidelities_df=fidelities_df_c)
    joined = xf.before_and_after_characterization(fidelities_df_0, result)
    assert 'a_0' in joined.columns
    assert 'a_c' in joined.columns
    assert 'layer_fid_0' in joined.columns
    assert 'layer_fid_c' in joined.columns
    assert 'theta' in joined.columns
    assert 'zeta' in joined.columns
    assert 'characterized_angles' in joined.columns
    np.testing.assert_allclose(joined['theta'].iloc[0], 0.1, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(joined['zeta'].iloc[0], 0.2, rtol=1e-12, atol=1e-15)

def test_qsc_r2_sqrt_iswap_xeb_options_factory_s2_27():
    """SqrtISwapXEBOptions should set theta_default=-pi/4."""
    opts = xf.SqrtISwapXEBOptions(characterize_theta=True, characterize_zeta=True)
    np.testing.assert_allclose(opts.theta_default, -np.pi / 4, rtol=1e-06, atol=1e-07)
    assert opts.zeta_default == 0.0
    assert opts.chi_default == 0.0
    assert opts.gamma_default == 0.0
    assert opts.phi_default == 0.0
    assert opts.defaults_set() is True

def test_qsc_r2_json_dict_round_trip_s2_28():
    """_json_dict_ should produce a dict that can reconstruct the options."""
    opts = xf.XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=True, characterize_gamma=False, characterize_phi=True, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    d = opts._json_dict_()
    assert d['characterize_theta'] is True
    assert d['characterize_zeta'] is False
    assert d['characterize_chi'] is True
    assert d['characterize_gamma'] is False
    assert d['characterize_phi'] is True
    np.testing.assert_allclose(d['theta_default'], 0.1, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(d['zeta_default'], 0.2, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(d['chi_default'], 0.3, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(d['gamma_default'], 0.4, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(d['phi_default'], 0.5, rtol=1e-12, atol=1e-15)

# === Segment 3 ===
import dataclasses
import types
import numpy as np
import pandas as pd
import pytest
import sympy
import cirq
from cirq.experiments import xeb_fitting as xf
from cirq.experiments.random_quantum_circuit_generation import random_rotations_between_two_qubit_circuit

def _make_circuits(qubits, depth, rng, n=2):
    """Helper: build random 2q circuits using the actual API signature."""
    return [random_rotations_between_two_qubit_circuit(qubits[0], qubits[1], depth=depth, seed=rng) for _ in range(n)]

def test_qsc_r2_try_defaults_from_unitary_all_keys_s3_1():
    """Exercise every key of _try_defaults_from_unitary and check exact values."""
    gate = cirq.PhasedFSimGate(theta=0.1, zeta=0.2, chi=0.3, gamma=0.4, phi=0.5)
    defaults = xf._try_defaults_from_unitary(gate)
    assert defaults is not None
    for key in ('theta_default', 'phi_default', 'gamma_default', 'zeta_default', 'chi_default'):
        assert key in defaults, f'missing key {key}'
    np.testing.assert_allclose(defaults['theta_default'], 0.1, rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(defaults['zeta_default'], 0.2, rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(defaults['chi_default'], 0.3, rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(defaults['gamma_default'], 0.4, rtol=1e-09, atol=1e-12)
    np.testing.assert_allclose(defaults['phi_default'], 0.5, rtol=1e-09, atol=1e-12)

def test_qsc_r2_fit_exponential_decays_per_pair_all_keys_s3_2():
    """Exercise all 6 keys of _per_pair with exact value checks."""
    a_true, layer_fid_true = (0.95, 0.9)
    cycle_depths = np.array([1, 2, 3, 4, 5])
    fidelities = a_true * layer_fid_true ** cycle_depths
    fidelities_df = pd.DataFrame({'pair': [('q0', 'q1')] * len(cycle_depths), 'cycle_depth': cycle_depths, 'fidelity': fidelities, 'fidelity_variance': np.full(len(cycle_depths), 1e-06)})
    result = xf.fit_exponential_decays(fidelities_df)
    assert len(result) == 1
    row = result.iloc[0]
    for key in ('a', 'layer_fid', 'cycle_depths', 'fidelities', 'a_std', 'layer_fid_std'):
        assert key in result.columns, f'missing key {key}'
    np.testing.assert_allclose(row['a'], a_true, rtol=0.001, atol=0.0001)
    np.testing.assert_allclose(row['layer_fid'], layer_fid_true, rtol=0.001, atol=0.0001)
    np.testing.assert_array_equal(np.asarray(row['cycle_depths']), cycle_depths)
    np.testing.assert_allclose(np.asarray(row['fidelities']), fidelities, rtol=1e-06, atol=1e-07)
    a_std = np.asarray(row['a_std'])
    lf_std = np.asarray(row['layer_fid_std'])
    assert np.all(np.isfinite(a_std))
    assert np.all(np.isfinite(lf_std))
    assert np.all(a_std >= 0)
    assert np.all(lf_std >= 0)
