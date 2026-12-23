from __future__ import annotations

# === Segment 0 ===
"""Comprehensive tests for cirq.experiments.xeb_fitting module."""
import dataclasses
from unittest import mock
import numpy as np
import pandas as pd
import pytest
import sympy
import cirq
from cirq.experiments.xeb_fitting import CHI_SYMBOL, GAMMA_SYMBOL, PHI_SYMBOL, THETA_SYMBOL, ZETA_SYMBOL, XEBCharacterizationOptions, XEBCharacterizationResult, XEBPhasedFSimCharacterizationOptions, _fit_exponential_decay, _try_defaults_from_unitary, benchmark_2q_xeb_fidelities, characterize_phased_fsim_parameters_with_xeb, exponential_decay, fit_exponential_decays, parameterize_circuit, phased_fsim_angles_from_gate, SqrtISwapXEBOptions

def _make_simulated_df(sampled_df):
    """Build a simulated_df that mirrors sampled_df index and adds pure_probs."""
    idx = sampled_df.index
    n = len(idx)
    pure_probs = np.random.dirichlet(np.ones(4), size=n)
    sim_df = pd.DataFrame({'pure_probs': pure_probs.tolist()}, index=idx)
    return sim_df

def test_symbols_are_sympy_symbols_s0_1_s0_1_s0_1_s0_1():
    assert isinstance(THETA_SYMBOL, sympy.Symbol)
    assert isinstance(ZETA_SYMBOL, sympy.Symbol)
    assert isinstance(CHI_SYMBOL, sympy.Symbol)
    assert isinstance(GAMMA_SYMBOL, sympy.Symbol)
    assert isinstance(PHI_SYMBOL, sympy.Symbol)
    assert THETA_SYMBOL.name == 'theta'
    assert ZETA_SYMBOL.name == 'zeta'
    assert CHI_SYMBOL.name == 'chi'
    assert GAMMA_SYMBOL.name == 'gamma'
    assert PHI_SYMBOL.name == 'phi'

def test_phased_fsim_angles_from_gate_sqrt_iswap_s0_2_s0_2_s0_2_s0_2():
    result = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP)
    assert result['theta_default'] == pytest.approx(-np.pi / 4)
    assert result['zeta_default'] == 0.0
    assert result['chi_default'] == 0.0
    assert result['gamma_default'] == 0.0
    assert result['phi_default'] == 0.0

def test_phased_fsim_angles_from_gate_sqrt_iswap_inv_s0_3_s0_3_s0_3_s0_3():
    result = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP_INV)
    assert result['theta_default'] == pytest.approx(np.pi / 4)
    assert result['zeta_default'] == 0.0

def test_phased_fsim_angles_from_gate_fsim_gate_s0_4_s0_4_s0_4_s0_4():
    gate = cirq.FSimGate(theta=0.3, phi=0.4)
    result = phased_fsim_angles_from_gate(gate)
    assert result['theta_default'] == pytest.approx(0.3)
    assert result['phi_default'] == pytest.approx(0.4)
    assert result['zeta_default'] == 0.0
    assert result['chi_default'] == 0.0
    assert result['gamma_default'] == 0.0

def test_phased_fsim_angles_from_gate_phased_fsim_gate_s0_5_s0_5_s0_5_s0_5():
    gate = cirq.PhasedFSimGate(theta=0.1, zeta=0.2, chi=0.3, gamma=0.4, phi=0.5)
    result = phased_fsim_angles_from_gate(gate)
    assert result['theta_default'] == pytest.approx(0.1)
    assert result['zeta_default'] == pytest.approx(0.2)
    assert result['chi_default'] == pytest.approx(0.3)
    assert result['gamma_default'] == pytest.approx(0.4)
    assert result['phi_default'] == pytest.approx(0.5)

def test_phased_fsim_angles_from_gate_unknown_gate_raises_s0_6_s0_6_s0_6_s0_6():

    class FakeGate(cirq.Gate):

        def _num_qubits_(self):
            return 2

        def _unitary_(self):
            return None
    with pytest.raises(ValueError, match='Unknown default angles'):
        phased_fsim_angles_from_gate(FakeGate())

def test_try_defaults_from_unitary_roundtrip_s0_7_s0_7_s0_7_s0_7():
    gate = cirq.PhasedFSimGate(theta=0.3, zeta=0.1, chi=0.2, gamma=0.15, phi=0.25)
    result = _try_defaults_from_unitary(gate)
    assert result is not None
    assert result['theta_default'] == pytest.approx(0.3, abs=1e-06)
    assert result['zeta_default'] == pytest.approx(0.1, abs=1e-06)
    assert result['chi_default'] == pytest.approx(0.2, abs=1e-06)
    assert result['gamma_default'] == pytest.approx(0.15, abs=1e-06)
    assert result['phi_default'] == pytest.approx(0.25, abs=1e-06)

def test_try_defaults_from_unitary_no_unitary_s0_8_s0_8_s0_8_s0_8():

    class NoUnitaryGate(cirq.Gate):

        def _num_qubits_(self):
            return 2
    assert _try_defaults_from_unitary(NoUnitaryGate()) is None

def test_xeb_phasedsim_options_defaults_s0_9_s0_9_s0_9_s0_9():
    opts = XEBPhasedFSimCharacterizationOptions()
    assert opts.characterize_theta is True
    assert opts.characterize_zeta is True
    assert opts.characterize_chi is True
    assert opts.characterize_gamma is True
    assert opts.characterize_phi is True
    assert opts.theta_default is None
    assert opts.zeta_default is None

def test_xeb_phasedsim_options_should_parameterize_s0_10_s0_10_s0_10_s0_10():
    q0, q1 = cirq.LineQubit.range(2)
    assert XEBPhasedFSimCharacterizationOptions.should_parameterize(cirq.PhasedFSimGate(theta=0.0).on(q0, q1))
    assert XEBPhasedFSimCharacterizationOptions.should_parameterize(cirq.ISWAP.on(q0, q1))
    assert XEBPhasedFSimCharacterizationOptions.should_parameterize(cirq.FSimGate(theta=0.0, phi=0.0).on(q0, q1))
    assert not XEBPhasedFSimCharacterizationOptions.should_parameterize(cirq.X.on(q0))

def test_xeb_phasedsim_options_get_parameterized_gate_all_s0_11_s0_11_s0_11_s0_11():
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.0, zeta_default=0.0, chi_default=0.0, gamma_default=0.0, phi_default=0.0)
    gate = opts.get_parameterized_gate()
    assert isinstance(gate, cirq.PhasedFSimGate)
    assert gate.theta == THETA_SYMBOL
    assert gate.zeta == ZETA_SYMBOL
    assert gate.chi == CHI_SYMBOL
    assert gate.gamma == GAMMA_SYMBOL
    assert gate.phi == PHI_SYMBOL

def test_xeb_phasedsim_options_get_parameterized_gate_partial_s0_12_s0_12_s0_12_s0_12():
    opts = XEBPhasedFSimCharacterizationOptions(characterize_zeta=False, characterize_chi=False, characterize_gamma=False, characterize_phi=False, theta_default=0.5, zeta_default=0.1, chi_default=0.2, gamma_default=0.3, phi_default=0.4)
    gate = opts.get_parameterized_gate()
    assert gate.theta == THETA_SYMBOL
    assert gate.zeta == 0.1
    assert gate.chi == 0.2
    assert gate.gamma == 0.3
    assert gate.phi == 0.4

def test_xeb_phasedsim_options_get_initial_simplex_and_names_s0_13_s0_13_s0_13_s0_13():
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.0, zeta_default=0.0, chi_default=0.0, gamma_default=0.0, phi_default=0.0)
    simplex, names = opts.get_initial_simplex_and_names(initial_simplex_step_size=0.1)
    assert names == ['theta', 'zeta', 'chi', 'gamma', 'phi']
    assert simplex.shape == (6, 5)
    np.testing.assert_allclose(simplex[0], [0.0, 0.0, 0.0, 0.0, 0.0])
    for i in range(5):
        expected = simplex[0].copy()
        expected[i] += 0.1
        np.testing.assert_allclose(simplex[i + 1], expected)

def test_xeb_phasedsim_options_get_initial_simplex_missing_default_raises_s0_14_s0_14_s0_14_s0_14():
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=None, zeta_default=0.0, chi_default=0.0, gamma_default=0.0, phi_default=0.0)
    with pytest.raises(ValueError, match='theta_default was not set'):
        opts.get_initial_simplex_and_names()

def test_xeb_phasedsim_options_get_initial_simplex_subset_s0_15_s0_15_s0_15_s0_15():
    opts = XEBPhasedFSimCharacterizationOptions(characterize_zeta=False, characterize_chi=False, characterize_gamma=False, characterize_phi=False, theta_default=0.5, zeta_default=0.1, chi_default=0.2, gamma_default=0.3, phi_default=0.4)
    simplex, names = opts.get_initial_simplex_and_names()
    assert names == ['theta']
    assert simplex.shape == (2, 1)
    np.testing.assert_allclose(simplex[0], [0.5])

def test_xeb_phasedsim_options_defaults_set_all_none_s0_16_s0_16_s0_16_s0_16():
    opts = XEBPhasedFSimCharacterizationOptions()
    assert opts.defaults_set() is False

def test_xeb_phasedsim_options_defaults_set_all_set_s0_17_s0_17_s0_17_s0_17():
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.0, zeta_default=0.0, chi_default=0.0, gamma_default=0.0, phi_default=0.0)
    assert opts.defaults_set() is True

def test_xeb_phasedsim_options_defaults_set_partial_raises_s0_18_s0_18_s0_18_s0_18():
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.0, zeta_default=None, chi_default=0.0, gamma_default=0.0, phi_default=0.0)
    with pytest.raises(ValueError, match='zeta'):
        opts.defaults_set()

def test_xeb_phasedsim_options_with_defaults_from_gate_s0_19_s0_19_s0_19_s0_19():
    opts = XEBPhasedFSimCharacterizationOptions()
    new_opts = opts.with_defaults_from_gate(cirq.SQRT_ISWAP)
    assert new_opts.theta_default == pytest.approx(-np.pi / 4)
    assert new_opts.zeta_default == 0.0
    assert new_opts.chi_default == 0.0
    assert new_opts.gamma_default == 0.0
    assert new_opts.phi_default == 0.0

def test_xeb_phasedsim_options_with_defaults_from_gate_preserves_flags_s0_20_s0_20_s0_20_s0_20():
    opts = XEBPhasedFSimCharacterizationOptions(characterize_phi=False)
    new_opts = opts.with_defaults_from_gate(cirq.SQRT_ISWAP)
    assert new_opts.characterize_phi is False
    assert new_opts.characterize_theta is True

def test_xeb_phasedsim_options_json_dict_s0_21_s0_21_s0_21_s0_21():
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    d = opts._json_dict_()
    assert isinstance(d, dict)
    assert d['theta_default'] == pytest.approx(0.1)

def test_xeb_phasedsim_options_frozen_s0_22_s0_22_s0_22_s0_22():
    opts = XEBPhasedFSimCharacterizationOptions()
    with pytest.raises(dataclasses.FrozenInstanceError):
        opts.characterize_theta = False

def test_sqrt_iswap_xeb_options_s0_23_s0_23_s0_23_s0_23():
    opts = SqrtISwapXEBOptions()
    assert isinstance(opts, XEBPhasedFSimCharacterizationOptions)
    assert opts.theta_default == pytest.approx(-np.pi / 4)
    assert opts.zeta_default == 0.0
    assert opts.chi_default == 0.0
    assert opts.gamma_default == 0.0
    assert opts.phi_default == 0.0

def test_sqrt_iswap_xeb_options_with_kwargs_s0_24_s0_24_s0_24_s0_24():
    opts = SqrtISwapXEBOptions(characterize_phi=False)
    assert opts.characterize_phi is False
    assert opts.theta_default == pytest.approx(-np.pi / 4)

def test_parameterize_circuit_replaces_iswap_s0_25_s0_25_s0_25_s0_25():
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit([cirq.ISWAP.on(q0, q1)])
    opts = SqrtISwapXEBOptions()
    param_circuit = parameterize_circuit(circuit, opts)
    assert len(param_circuit) == 1
    ops = list(param_circuit.all_operations())
    assert len(ops) == 1
    op = ops[0]
    assert isinstance(op.gate, cirq.PhasedFSimGate)
    assert op.gate.theta == THETA_SYMBOL

def test_parameterize_circuit_preserves_non_target_gates_s0_26_s0_26_s0_26_s0_26():
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit([cirq.X.on(q0), cirq.ISWAP.on(q0, q1)])
    opts = SqrtISwapXEBOptions()
    param_circuit = parameterize_circuit(circuit, opts)
    ops_flat = list(param_circuit.all_operations())
    assert any((op.gate == cirq.X for op in ops_flat))
    assert any((isinstance(op.gate, cirq.PhasedFSimGate) for op in ops_flat))

def test_parameterize_circuit_with_gate_family_s0_27_s0_27_s0_27_s0_27():
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit([cirq.ISWAP.on(q0, q1)])
    opts = SqrtISwapXEBOptions()
    gate_family = cirq.GateFamily(cirq.ISWAP)
    param_circuit = parameterize_circuit(circuit, opts, target_gatefamily=gate_family)
    ops = list(param_circuit.all_operations())
    assert len(ops) == 1
    assert isinstance(ops[0].gate, cirq.PhasedFSimGate)

def test_parameterize_circuit_empty_s0_28_s0_28_s0_28_s0_28():
    circuit = cirq.Circuit()
    opts = SqrtISwapXEBOptions()
    param_circuit = parameterize_circuit(circuit, opts)
    assert len(param_circuit) == 0

def test_benchmark_2q_xeb_fidelities_basic_s0_29_s0_29_s0_29_s0_29():
    q0, q1 = cirq.LineQubit.range(2)
    circuits = [cirq.Circuit([cirq.ISWAP.on(q0, q1)]) for _ in range(5)]
    cycle_depths = [1]
    rows = []
    for cd in cycle_depths:
        for _ in range(5):
            probs = np.random.dirichlet(np.ones(4))
            rows.append({'cycle_depth': cd, 'pair': (q0, q1), 'sampled_probs': probs})
    sampled_df = pd.DataFrame(rows).set_index(['cycle_depth', 'pair'])

    def mock_simulate(circuits, cycle_depths, param_resolver=None, pool=None):
        idx_tuples = []
        for cd in cycle_depths:
            for _ in range(5):
                idx_tuples.append((cd, (q0, q1)))
        n = len(idx_tuples)
        pure_probs = np.random.dirichlet(np.ones(4), size=n)
        sim_df = pd.DataFrame({'pure_probs': pure_probs.tolist()}, index=pd.MultiIndex.from_tuples(idx_tuples, names=['cycle_depth', 'pair']))
        return sim_df
    with mock.patch('cirq.experiments.xeb_fitting.simulate_2q_xeb_circuits', side_effect=mock_simulate):
        result = benchmark_2q_xeb_fidelities(sampled_df, circuits, cycle_depths=cycle_depths)
    assert isinstance(result, pd.DataFrame)
    assert 'fidelity' in result.columns
    assert 'fidelity_variance' in result.columns
    assert len(result) >= 1

def test_benchmark_2q_xeb_fidelities_empty_cycle_depths_raises_s0_30_s0_30_s0_30_s0_30():
    q0, q1 = cirq.LineQubit.range(2)
    circuits = [cirq.Circuit([cirq.ISWAP.on(q0, q1)])]
    rows = [{'cycle_depth': 1, 'pair': (q0, q1), 'sampled_probs': np.array([0.25, 0.25, 0.25, 0.25])}]
    sampled_df = pd.DataFrame(rows).set_index(['cycle_depth', 'pair'])
    with pytest.raises(ValueError, match='non-empty'):
        benchmark_2q_xeb_fidelities(sampled_df, circuits, cycle_depths=[])

def test_benchmark_2q_xeb_fidelities_cycle_depths_not_in_sampled_raises_s0_31_s0_31_s0_31_s0_31():
    q0, q1 = cirq.LineQubit.range(2)
    circuits = [cirq.Circuit([cirq.ISWAP.on(q0, q1)])]
    rows = [{'cycle_depth': 1, 'pair': (q0, q1), 'sampled_probs': np.array([0.25, 0.25, 0.25, 0.25])}]
    sampled_df = pd.DataFrame(rows).set_index(['cycle_depth', 'pair'])
    with pytest.raises(ValueError, match='not available'):
        benchmark_2q_xeb_fidelities(sampled_df, circuits, cycle_depths=[99])

def test_exponential_decay_basic_s0_32_s0_32_s0_32_s0_32():
    cycle_depths = np.array([1, 2, 3, 4, 5])
    a = 0.9
    layer_fid = 0.95
    result = exponential_decay(cycle_depths, a, layer_fid)
    expected = a * layer_fid ** cycle_depths
    np.testing.assert_allclose(result, expected)

def test_exponential_decay_zero_depth_s0_33_s0_33_s0_33_s0_33():
    result = exponential_decay(np.array([0]), 0.8, 0.9)
    np.testing.assert_allclose(result, [0.8])

def test_exponential_decay_perfect_fidelity_s0_34_s0_34_s0_34_s0_34():
    result = exponential_decay(np.array([1, 2, 3]), 1.0, 1.0)
    np.testing.assert_allclose(result, [1.0, 1.0, 1.0])

def test_fit_exponential_decay_perfect_data_s0_35_s0_35_s0_35_s0_35():
    cycle_depths = np.array([1, 2, 3, 4, 5])
    a_true, fid_true = (0.95, 0.98)
    fidelities = a_true * fid_true ** cycle_depths
    a, layer_fid, a_std, layer_fid_std = _fit_exponential_decay(cycle_depths, fidelities)
    assert a == pytest.approx(a_true, abs=0.05)
    assert layer_fid == pytest.approx(fid_true, abs=0.05)
    assert a_std >= 0
    assert layer_fid_std >= 0

def test_fit_exponential_decay_all_zeros_s0_36_s0_36_s0_36_s0_36():
    cycle_depths = np.array([1, 2, 3])
    fidelities = np.array([0.0, 0.0, 0.0])
    a, layer_fid, a_std, layer_fid_std = _fit_exponential_decay(cycle_depths, fidelities)
    assert a == 0
    assert layer_fid == 0
    assert a_std == np.inf
    assert layer_fid_std == np.inf

def test_fit_exponential_decay_single_positive_s0_37_s0_37_s0_37_s0_37():
    cycle_depths = np.array([1, 2, 3])
    fidelities = np.array([0.0, 0.0, 0.5])
    a, layer_fid, a_std, layer_fid_std = _fit_exponential_decay(cycle_depths, fidelities)
    assert a == 0
    assert layer_fid == 0
    assert a_std == np.inf

def test_fit_exponential_decays_basic_s0_38_s0_38_s0_38_s0_38():
    cycle_depths = [1, 2, 3, 4]
    rows = []
    for cd in cycle_depths:
        rows.append({'cycle_depth': cd, 'pair': ('q0', 'q1'), 'fidelity': 0.98 ** cd, 'fidelity_variance': 0.001})
    df = pd.DataFrame(rows)
    result = fit_exponential_decays(df)
    assert isinstance(result, pd.DataFrame)
    assert 'a' in result.columns
    assert 'layer_fid' in result.columns
    assert 'a_std' in result.columns
    assert 'layer_fid_std' in result.columns
    assert len(result) == 1

def test_fit_exponential_decays_multiple_pairs_s0_39_s0_39_s0_39_s0_39():
    rows = []
    for pair in [('q0', 'q1'), ('q2', 'q3')]:
        for cd in [1, 2, 3]:
            rows.append({'cycle_depth': cd, 'pair': pair, 'fidelity': 0.97 ** cd, 'fidelity_variance': 0.001})
    df = pd.DataFrame(rows)
    result = fit_exponential_decays(df)
    assert len(result) == 2

def test_fit_exponential_decays_with_layer_i_s0_40_s0_40_s0_40_s0_40():
    rows = []
    for layer_i in [0, 1]:
        for cd in [1, 2, 3]:
            rows.append({'layer_i': layer_i, 'pair_i': 0, 'cycle_depth': cd, 'pair': ('q0', 'q1'), 'fidelity': 0.97 ** cd, 'fidelity_variance': 0.001})
    df = pd.DataFrame(rows)
    result = fit_exponential_decays(df)
    assert len(result) == 2

def test_xeb_characterization_result_dataclass_s0_41_s0_41_s0_41_s0_41():
    q0, q1 = cirq.LineQubit.range(2)
    result = XEBCharacterizationResult(optimization_results={(q0, q1): mock.MagicMock()}, final_params={(q0, q1): {'theta': 0.1, 'zeta': 0.2}}, fidelities_df=pd.DataFrame({'fidelity': [0.99]}))
    assert (q0, q1) in result.final_params
    assert result.final_params[q0, q1]['theta'] == pytest.approx(0.1)
    assert isinstance(result.fidelities_df, pd.DataFrame)

def test_xeb_characterization_options_is_abstract_s0_42_s0_42_s0_42_s0_42():
    with pytest.raises(TypeError):
        XEBCharacterizationOptions()

def test_closure_dataclass_s0_43_s0_43_s0_43_s0_43():
    from cirq.experiments.xeb_fitting import _CharacterizePhasedFsimParametersWithXebClosure
    opts = SqrtISwapXEBOptions()
    q0, q1 = cirq.LineQubit.range(2)
    circuits = [cirq.Circuit([cirq.ISWAP.on(q0, q1)])]
    closure = _CharacterizePhasedFsimParametersWithXebClosure(parameterized_circuits=circuits, cycle_depths=[1], options=opts)
    assert closure.parameterized_circuits == circuits
    assert closure.cycle_depths == [1]
    assert closure.options is opts
    assert closure.initial_simplex_step_size == 0.1
    assert closure.xatol == 0.001
    assert closure.fatol == 0.001

def test_iter_angles_all_s0_44_s0_44_s0_44_s0_44():
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    angles = list(opts._iter_angles())
    assert len(angles) == 5
    assert all((a[0] for a in angles))

def test_iter_angles_for_characterization_subset_s0_45_s0_45_s0_45_s0_45():
    opts = XEBPhasedFSimCharacterizationOptions(characterize_zeta=False, characterize_chi=False, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    angles = list(opts._iter_angles_for_characterization())
    assert len(angles) == 3
    symbols = [a[1] for a in angles]
    assert THETA_SYMBOL in symbols
    assert GAMMA_SYMBOL in symbols
    assert PHI_SYMBOL in symbols
    assert ZETA_SYMBOL not in symbols
    assert CHI_SYMBOL not in symbols

def test_benchmark_2q_xeb_fidelities_with_pair_i_s0_46_s0_46_s0_46_s0_46():
    q0, q1 = cirq.LineQubit.range(2)
    circuits = [cirq.Circuit([cirq.ISWAP.on(q0, q1)]) for _ in range(5)]
    cycle_depths = [1]
    rows = []
    for cd in cycle_depths:
        for pair_i in [0, 1]:
            for _ in range(3):
                rows.append({'cycle_depth': cd, 'layer_i': 0, 'pair_i': pair_i, 'pair': (q0, q1), 'sampled_probs': np.array([0.25, 0.25, 0.25, 0.25])})
    sampled_df = pd.DataFrame(rows).set_index(['cycle_depth', 'pair'])

    def mock_simulate(circuits, cycle_depths, param_resolver=None, pool=None):
        idx_tuples = []
        for cd in cycle_depths:
            for pair_i in [0, 1]:
                for _ in range(3):
                    idx_tuples.append((cd, (q0, q1)))
        n = len(idx_tuples)
        pure_probs = np.random.dirichlet(np.ones(4), size=n)
        sim_df = pd.DataFrame({'pure_probs': pure_probs.tolist()}, index=pd.MultiIndex.from_tuples(idx_tuples, names=['cycle_depth', 'pair']))
        return sim_df
    with mock.patch('cirq.experiments.xeb_fitting.simulate_2q_xeb_circuits', side_effect=mock_simulate):
        result = benchmark_2q_xeb_fidelities(sampled_df, circuits, cycle_depths=cycle_depths)
    assert isinstance(result, pd.DataFrame)
    assert 'fidelity' in result.columns
    assert len(result) >= 2
import dataclasses
import numpy as np
import pandas as pd
import pytest
import sympy
from unittest.mock import MagicMock, patch
import cirq
from cirq.experiments.xeb_fitting import benchmark_2q_xeb_fidelities, XEBPhasedFSimCharacterizationOptions, XEBCharacterizationOptions, phased_fsim_angles_from_gate, _try_defaults_from_unitary, parameterize_circuit, exponential_decay, _fit_exponential_decay, fit_exponential_decays, before_and_after_characterization, SqrtISwapXEBOptions, XEBCharacterizationResult, _CharacterizePhasedFsimParametersWithXebClosure, characterize_phased_fsim_parameters_with_xeb_by_pair, characterize_phased_fsim_parameters_with_xeb, THETA_SYMBOL, ZETA_SYMBOL, CHI_SYMBOL, GAMMA_SYMBOL, PHI_SYMBOL

def _make_sampled_df(cycle_depths=(1, 2), pairs=('q0_q1',)):
    """Build a minimal sampled_df with the columns benchmark_2q_xeb_fidelities expects."""
    rows = []
    for pair in pairs:
        for cd in cycle_depths:
            for _ in range(3):
                rows.append({'pair': pair, 'cycle_depth': cd, 'sampled_probs': np.random.rand(4)})
    df = pd.DataFrame(rows)
    df = df.set_index(['pair', 'cycle_depth'])
    return df

def _make_simple_circuits(n_qubits=2, depth=1):
    q0, q1 = cirq.LineQubit.range(n_qubits)
    circuit = cirq.Circuit([cirq.Moment([cirq.ISWAP.on(q0, q1)])])
    return [circuit]

def test_benchmark_2q_xeb_fidelities_empty_cycle_depths_raises_s1_1_s0_47_s0_47_s0_47():
    sampled_df = _make_sampled_df()
    circuits = _make_simple_circuits()
    with pytest.raises(ValueError, match='non-empty'):
        benchmark_2q_xeb_fidelities(sampled_df, circuits, cycle_depths=[])

def test_benchmark_2q_xeb_fidelities_cycle_depths_not_in_sampled_raises_s1_2_s0_48_s0_48_s0_48():
    sampled_df = _make_sampled_df(cycle_depths=(1, 2))
    circuits = _make_simple_circuits()
    with pytest.raises(ValueError, match='not'):
        benchmark_2q_xeb_fidelities(sampled_df, circuits, cycle_depths=[1, 99])

def test_benchmark_2q_xeb_fidelities_subset_cycle_depths_s1_3_s0_49_s0_49_s0_49():
    sampled_df = _make_sampled_df(cycle_depths=(1, 2, 3))
    circuits = _make_simple_circuits()
    with patch('cirq.experiments.xeb_fitting.simulate_2q_xeb_circuits') as mock_sim:
        sim_rows = []
        for cd in [1, 2]:
            for _ in range(3):
                sim_rows.append({'pair': 'q0_q1', 'cycle_depth': cd, 'pure_probs': np.random.rand(4)})
        simulated_df = pd.DataFrame(sim_rows).set_index(['pair', 'cycle_depth'])
        mock_sim.return_value = simulated_df
        result = benchmark_2q_xeb_fidelities(sampled_df, circuits, cycle_depths=[1, 2])
        assert set(result['cycle_depth'].unique()).issubset({1, 2})
        mock_sim.assert_called_once()

def test_phased_fsim_angles_sqrt_iswap_s1_4_s0_50_s0_50_s0_50():
    defaults = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP)
    assert defaults['theta_default'] == pytest.approx(-np.pi / 4)
    assert defaults['zeta_default'] == 0.0

def test_phased_fsim_angles_sqrt_iswap_inv_s1_5_s0_51_s0_51_s0_51():
    defaults = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP_INV)
    assert defaults['theta_default'] == pytest.approx(np.pi / 4)

def test_phased_fsim_angles_fsim_gate_s1_6_s0_52_s0_52_s0_52():
    gate = cirq.FSimGate(theta=0.3, phi=0.4)
    defaults = phased_fsim_angles_from_gate(gate)
    assert defaults['theta_default'] == 0.3
    assert defaults['phi_default'] == 0.4

def test_phased_fsim_angles_phased_fsim_gate_s1_7_s0_53_s0_53_s0_53():
    gate = cirq.PhasedFSimGate(theta=0.1, zeta=0.2, chi=0.3, gamma=0.4, phi=0.5)
    defaults = phased_fsim_angles_from_gate(gate)
    assert defaults['theta_default'] == 0.1
    assert defaults['zeta_default'] == 0.2
    assert defaults['chi_default'] == 0.3
    assert defaults['gamma_default'] == 0.4
    assert defaults['phi_default'] == 0.5

def test_phased_fsim_angles_unknown_gate_raises_s1_8_s0_54_s0_54_s0_54():

    class FakeGate(cirq.Gate):

        def _num_qubits_(self):
            return 2

        def _unitary_(self):
            return None
    with pytest.raises(ValueError, match='Unknown default angles'):
        phased_fsim_angles_from_gate(FakeGate())

def test_try_defaults_from_unitary_none_unitary_s1_9_s0_55_s0_55_s0_55():

    class NoUnitaryGate(cirq.Gate):

        def _num_qubits_(self):
            return 2
    assert _try_defaults_from_unitary(NoUnitaryGate()) is None

def test_try_defaults_from_unitary_identity_s1_10_s0_56_s0_56_s0_56():
    """Identity gate should succeed (all angles zero)."""
    u = np.eye(4, dtype=complex)

    class IdentityLike(cirq.Gate):

        def _num_qubits_(self):
            return 2

        def _unitary_(self):
            return u
    result = _try_defaults_from_unitary(IdentityLike())
    assert result is not None
    assert result['theta_default'] == pytest.approx(0.0, abs=1e-06)

def test_options_defaults_set_all_none_s1_11_s0_57_s0_57_s0_57():
    opts = XEBPhasedFSimCharacterizationOptions()
    assert opts.defaults_set() is False

def test_options_defaults_set_all_set_s1_12_s0_58_s0_58_s0_58():
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    assert opts.defaults_set() is True

def test_options_defaults_set_partial_raises_s1_13_s0_59_s0_59_s0_59():
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=None, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    with pytest.raises(ValueError, match='zeta'):
        opts.defaults_set()

def test_options_get_initial_simplex_missing_default_raises_s1_14_s0_60_s0_60_s0_60():
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=None, zeta_default=0.0, chi_default=0.0, gamma_default=0.0, phi_default=0.0)
    with pytest.raises(ValueError, match='theta_default was not set'):
        opts.get_initial_simplex_and_names()

def test_options_get_initial_simplex_shape_s1_15_s0_61_s0_61_s0_61():
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.0, zeta_default=0.0, chi_default=0.0, gamma_default=0.0, phi_default=0.0)
    simplex, names = opts.get_initial_simplex_and_names(initial_simplex_step_size=0.05)
    assert simplex.shape == (6, 5)
    assert names == ['theta', 'zeta', 'chi', 'gamma', 'phi']

def test_options_get_initial_simplex_subset_params_s1_16_s0_62_s0_62_s0_62():
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=False, characterize_gamma=False, characterize_phi=False, theta_default=0.1, zeta_default=0.0, chi_default=0.0, gamma_default=0.0, phi_default=0.0)
    simplex, names = opts.get_initial_simplex_and_names()
    assert names == ['theta']
    assert simplex.shape == (2, 1)

def test_options_get_parameterized_gate_all_characterized_s1_17_s0_63_s0_63_s0_63():
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.0, zeta_default=0.0, chi_default=0.0, gamma_default=0.0, phi_default=0.0)
    gate = opts.get_parameterized_gate()
    assert isinstance(gate, cirq.PhasedFSimGate)
    assert gate.theta == THETA_SYMBOL

def test_options_get_parameterized_gate_none_characterized_s1_18_s0_64_s0_64_s0_64():
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=False, characterize_zeta=False, characterize_chi=False, characterize_gamma=False, characterize_phi=False, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    gate = opts.get_parameterized_gate()
    assert isinstance(gate, cirq.PhasedFSimGate)
    assert gate.theta == 0.1

def test_options_should_parameterize_s1_19_s0_65_s0_65_s0_65():
    q0, q1 = cirq.LineQubit.range(2)
    assert XEBPhasedFSimCharacterizationOptions.should_parameterize(cirq.FSimGate(theta=0.3, phi=0.4).on(q0, q1))
    assert XEBPhasedFSimCharacterizationOptions.should_parameterize(cirq.ISWAP.on(q0, q1))
    assert not XEBPhasedFSimCharacterizationOptions.should_parameterize(cirq.X.on(q0))

def test_options_with_defaults_from_gate_s1_20_s0_66_s0_66_s0_66():
    opts = XEBPhasedFSimCharacterizationOptions()
    new_opts = opts.with_defaults_from_gate(cirq.SQRT_ISWAP)
    assert new_opts.theta_default == pytest.approx(-np.pi / 4)

def test_options_json_dict_s1_21_s0_67_s0_67_s0_67():
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    d = opts._json_dict_()
    assert isinstance(d, dict)

def test_sqrt_iswap_xeb_options_s1_22_s0_68_s0_68_s0_68():
    opts = SqrtISwapXEBOptions()
    assert isinstance(opts, XEBPhasedFSimCharacterizationOptions)
    assert opts.theta_default == pytest.approx(-np.pi / 4)

def test_parameterize_circuit_no_target_gatefamily_s1_23_s0_69_s0_69_s0_69():
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit([cirq.ISWAP.on(q0, q1), cirq.X.on(q0)])
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.0, zeta_default=0.0, chi_default=0.0, gamma_default=0.0, phi_default=0.0)
    result = parameterize_circuit(circuit, opts)
    ops_flat = list(result.all_operations())
    assert any((isinstance(op.gate, cirq.PhasedFSimGate) for op in ops_flat))

def test_parameterize_circuit_with_target_gatefamily_s1_24_s0_70_s0_70_s0_70():
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit([cirq.ISWAP.on(q0, q1)])
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.0, zeta_default=0.0, chi_default=0.0, gamma_default=0.0, phi_default=0.0)
    gf = cirq.GateFamily(cirq.ISWAP)
    result = parameterize_circuit(circuit, opts, target_gatefamily=gf)
    ops_flat = list(result.all_operations())
    assert any((isinstance(op.gate, cirq.PhasedFSimGate) for op in ops_flat))

def test_exponential_decay_basic_s1_25_s0_71_s0_71_s0_71():
    depths = np.array([1, 2, 3])
    result = exponential_decay(depths, a=0.9, layer_fid=0.95)
    expected = 0.9 * 0.95 ** depths
    np.testing.assert_allclose(result, expected)

def test_exponential_decay_zero_a_s1_26_s0_72_s0_72_s0_72():
    result = exponential_decay(np.array([1, 2]), a=0.0, layer_fid=0.99)
    np.testing.assert_allclose(result, [0.0, 0.0])

def test_exponential_decay_layer_fid_one_s1_27_s0_73_s0_73_s0_73():
    result = exponential_decay(np.array([1, 2, 3]), a=0.8, layer_fid=1.0)
    np.testing.assert_allclose(result, [0.8, 0.8, 0.8])

def test_fit_exponential_decay_all_nonpositive_s1_28_s0_74_s0_74_s0_74():
    depths = np.array([1, 2, 3])
    fidelities = np.array([-0.1, 0.0, -0.5])
    a, layer_fid, a_std, layer_fid_std = _fit_exponential_decay(depths, fidelities)
    assert a == 0
    assert layer_fid == 0
    assert a_std == np.inf
    assert layer_fid_std == np.inf

def test_fit_exponential_decay_single_positive_s1_29_s0_75_s0_75_s0_75():
    depths = np.array([1, 2, 3])
    fidelities = np.array([0.5, -0.1, -0.2])
    a, layer_fid, a_std, layer_fid_std = _fit_exponential_decay(depths, fidelities)
    assert a == 0
    assert layer_fid == 0

def test_fit_exponential_decay_good_data_s1_30_s0_76_s0_76_s0_76():
    depths = np.array([1, 2, 3, 4, 5])
    fidelities = 0.9 * 0.95 ** depths
    a, layer_fid, a_std, layer_fid_std = _fit_exponential_decay(depths, fidelities)
    assert a == pytest.approx(0.9, abs=0.05)
    assert layer_fid == pytest.approx(0.95, abs=0.05)

def test_fit_exponential_decays_basic_s1_31_s0_77_s0_77_s0_77():
    df = pd.DataFrame({'pair': ['q0_q1'] * 5, 'cycle_depth': [1, 2, 3, 4, 5], 'fidelity': [0.9 * 0.95 ** d for d in [1, 2, 3, 4, 5]]})
    result = fit_exponential_decays(df)
    assert 'a' in result.columns
    assert 'layer_fid' in result.columns

def test_fit_exponential_decays_with_layer_i_s1_32_s0_78_s0_78_s0_78():
    df = pd.DataFrame({'layer_i': [0, 0, 0, 1, 1, 1], 'pair_i': [0, 0, 0, 0, 0, 0], 'pair': ['q0_q1'] * 6, 'cycle_depth': [1, 2, 3, 1, 2, 3], 'fidelity': [0.9, 0.85, 0.8, 0.92, 0.87, 0.82]})
    result = fit_exponential_decays(df)
    assert len(result) == 2

def test_fit_exponential_decays_with_fidelity_variance_s1_33_s0_79_s0_79_s0_79():
    df = pd.DataFrame({'pair': ['q0_q1'] * 3, 'cycle_depth': [1, 2, 3], 'fidelity': [0.9, 0.85, 0.8], 'fidelity_variance': [0.01, 0.02, 0.03]})
    result = fit_exponential_decays(df)
    assert 'layer_fid_std' in result.columns

def test_xeb_characterization_options_is_abstract_s1_34_s0_80_s0_80_s0_80():
    with pytest.raises(TypeError):
        XEBCharacterizationOptions()

def test_closure_dataclass_fields_s1_35_s0_81_s0_81_s0_81():
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.0, zeta_default=0.0, chi_default=0.0, gamma_default=0.0, phi_default=0.0)
    closure = _CharacterizePhasedFsimParametersWithXebClosure(parameterized_circuits=[], cycle_depths=[1], options=opts, initial_simplex_step_size=0.2, xatol=0.0001, fatol=0.0001)
    assert closure.initial_simplex_step_size == 0.2
    assert closure.xatol == 0.0001
    assert closure.fatol == 0.0001

def test_characterize_by_pair_no_pool_s1_36_s0_82_s0_82_s0_82():
    """Test the by-pair function with a mocked closure to avoid heavy simulation."""
    fid_df = pd.DataFrame({'pair': ['q0_q1'] * 3, 'cycle_depth': [1, 2, 3], 'fidelity': [0.9, 0.85, 0.8]})
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.0, zeta_default=0.0, chi_default=0.0, gamma_default=0.0, phi_default=0.0)
    mock_result = XEBCharacterizationResult(optimization_results={('q0', 'q1'): MagicMock()}, final_params={('q0', 'q1'): {'theta': 0.1}}, fidelities_df=fid_df)
    with patch('cirq.experiments.xeb_fitting._CharacterizePhasedFsimParametersWithXebClosure.__call__', return_value=mock_result):
        result = characterize_phased_fsim_parameters_with_xeb_by_pair(fid_df, [], [1, 2, 3], opts, pool=None)
    assert isinstance(result, XEBCharacterizationResult)
    assert ('q0', 'q1') in result.final_params

def test_symbol_constants_s1_37_s0_83_s0_83_s0_83():
    assert THETA_SYMBOL == sympy.Symbol('theta')
    assert ZETA_SYMBOL == sympy.Symbol('zeta')
    assert CHI_SYMBOL == sympy.Symbol('chi')
    assert GAMMA_SYMBOL == sympy.Symbol('gamma')
    assert PHI_SYMBOL == sympy.Symbol('phi')

def test_xeb_characterization_result_is_frozen_s1_38_s0_84_s0_84_s0_84():
    result = XEBCharacterizationResult(optimization_results={}, final_params={}, fidelities_df=pd.DataFrame())
    with pytest.raises((AttributeError, TypeError, dataclasses.FrozenInstanceError)):
        result.final_params = {'new': 'val'}
import pytest
import numpy as np
import pandas as pd
from unittest.mock import patch

def test_benchmark_2q_xeb_fidelities_variance_s1_1_s0_85_s0_85():
    """Test that the fidelity_variance is computed correctly by checking the exact value."""
    from cirq.experiments.xeb_fitting import benchmark_2q_xeb_fidelities
    index = pd.MultiIndex.from_tuples([(1, 0), (1, 1)], names=['cycle_depth', 'circuit'])
    sampled_df = pd.DataFrame({'sampled_probs': [np.array([0.5, 0.25, 0.125, 0.125]), np.array([0.25, 0.25, 0.25, 0.25])]}, index=index)
    sim_index = pd.MultiIndex.from_tuples([(1, 0), (1, 1)], names=['cycle_depth', 'circuit'])
    simulated_df = pd.DataFrame({'pure_probs': [np.array([0.4, 0.3, 0.2, 0.1]), np.array([0.25, 0.25, 0.25, 0.25])]}, index=sim_index)
    circuits = [None, None]
    with patch('cirq.experiments.xeb_fitting.simulate_2q_xeb_circuits', return_value=simulated_df):
        result = benchmark_2q_xeb_fidelities(sampled_df, circuits, cycle_depths=[1])
    expected_fid = 0.003125 / 0.0025
    expected_var = 0.0646 * 0.0025 / 0.0025 ** 2
    assert len(result) == 1
    assert result.iloc[0]['fidelity'] == pytest.approx(expected_fid, rel=1e-09)
    assert result.iloc[0]['fidelity_variance'] == pytest.approx(expected_var, rel=1e-09)

def test_characterize_by_pair_final_params_vs_optimization_results_s1_1_s0_86():
    """Verify that all_final_params is populated from result.final_params, not result.optimization_results."""
    import pandas as pd
    from unittest.mock import patch
    from cirq.experiments.xeb_fitting import characterize_phased_fsim_parameters_with_xeb_by_pair, XEBCharacterizationResult, XEBPhasedFSimCharacterizationOptions
    fid_df = pd.DataFrame({'pair': ['q0_q1'] * 3, 'cycle_depth': [1, 2, 3], 'fidelity': [0.9, 0.85, 0.8]})
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.0, zeta_default=0.0, chi_default=0.0, gamma_default=0.0, phi_default=0.0)
    distinct_opt_results = {('q0', 'q1'): 'OPTIMIZATION_SENTINEL'}
    distinct_final_params = {('q0', 'q1'): 'FINAL_PARAMS_SENTINEL'}
    mock_result = XEBCharacterizationResult(optimization_results=distinct_opt_results, final_params=distinct_final_params, fidelities_df=fid_df)
    with patch('cirq.experiments.xeb_fitting._CharacterizePhasedFsimParametersWithXebClosure.__call__', return_value=mock_result):
        result = characterize_phased_fsim_parameters_with_xeb_by_pair(fid_df, [], [1, 2, 3], opts, pool=None)
    assert result.final_params['q0', 'q1'] == 'FINAL_PARAMS_SENTINEL'
    assert result.optimization_results['q0', 'q1'] == 'OPTIMIZATION_SENTINEL'

# === Segment 1 ===
def test_before_and_after_characterization_returns_joined_df_s1_1():
    """Verify that before_and_after_characterization returns the joined dataframe
    with characterization columns, not just the pre-characterization fit results."""
    import pandas as pd
    import numpy as np
    from unittest.mock import patch
    from cirq.experiments.xeb_fitting import before_and_after_characterization, XEBCharacterizationResult
    fidelities_df_0 = pd.DataFrame({'pair': ['q0_q1', 'q0_q1'], 'cycle_depth': [1, 2], 'fidelity': [0.9, 0.85]})
    fidelities_df_c = pd.DataFrame({'pair': ['q0_q1', 'q0_q1'], 'cycle_depth': [1, 2], 'fidelity': [0.92, 0.87]})
    final_params = {'q0_q1': {'theta': 0.1, 'zeta': 0.2, 'chi': 0.3, 'gamma': 0.4, 'phi': 0.5}}
    characterization_result = XEBCharacterizationResult(optimization_results={}, final_params=final_params, fidelities_df=fidelities_df_c)

    def mock_fit(df):
        return df.groupby('pair').agg({'fidelity': 'mean'}).rename(columns={'fidelity': 'fitted_fidelity'})
    with patch('cirq.experiments.xeb_fitting.fit_exponential_decays', side_effect=mock_fit):
        result = before_and_after_characterization(fidelities_df_0, characterization_result)
    assert 'characterized_angles' in result.columns
    for angle_name in final_params['q0_q1'].keys():
        assert angle_name in result.columns
    assert any((col.endswith('_0') for col in result.columns))
    assert any((col.endswith('_c') for col in result.columns))
    assert result.index.name == 'pair'
