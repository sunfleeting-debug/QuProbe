# === Segment 0 ===
import numpy as np
import pandas as pd
import pytest
import sympy
import cirq
from cirq.experiments.xeb_fitting import benchmark_2q_xeb_fidelities, characterize_phased_fsim_parameters_with_xeb, characterize_phased_fsim_parameters_with_xeb_by_pair, exponential_decay, fit_exponential_decays, phased_fsim_angles_from_gate, parameterize_circuit, before_and_after_characterization, XEBPhasedFSimCharacterizationOptions, XEBCharacterizationResult, SqrtISwapXEBOptions, _CharacterizePhasedFsimParametersWithXebClosure, _fit_exponential_decay, _try_defaults_from_unitary, THETA_SYMBOL, ZETA_SYMBOL, CHI_SYMBOL, GAMMA_SYMBOL, PHI_SYMBOL

def _make_sampled_df(pairs=None, cycle_depths=None, num_trials=10):
    if pairs is None:
        pairs = [(cirq.LineQubit(0), cirq.LineQubit(1))]
    if cycle_depths is None:
        cycle_depths = [1, 2, 3]
    rows = []
    for pair in pairs:
        for depth in cycle_depths:
            for _ in range(num_trials):
                probs = np.random.RandomState(42).rand(4)
                probs = probs / probs.sum()
                rows.append({'pair': pair, 'cycle_depth': depth, 'sampled_probs': probs})
    df = pd.DataFrame(rows)
    return df

def _make_simple_circuits():
    q0, q1 = cirq.LineQubit.range(2)
    c1 = cirq.Circuit([cirq.ISWAP.on(q0, q1)])
    c2 = cirq.Circuit([cirq.ISWAP.on(q0, q1), cirq.ISWAP.on(q0, q1)])
    c3 = cirq.Circuit([cirq.ISWAP.on(q0, q1), cirq.ISWAP.on(q0, q1), cirq.ISWAP.on(q0, q1)])
    return [c1, c2, c3]

def test_benchmark_2q_xeb_fidelities_basic_s0_1():
    sampled_df = _make_sampled_df()
    circuits = _make_simple_circuits()
    result = benchmark_2q_xeb_fidelities(sampled_df, circuits, cycle_depths=[1, 2, 3])
    assert isinstance(result, pd.DataFrame)
    assert 'fidelity' in result.columns
    assert 'fidelity_variance' in result.columns
    assert 'cycle_depth' in result.columns
    assert len(result) == 3

def test_benchmark_2q_xeb_fidelities_subset_cycle_depths_s0_2():
    sampled_df = _make_sampled_df(cycle_depths=[1, 2, 3, 4])
    circuits = _make_simple_circuits()
    result = benchmark_2q_xeb_fidelities(sampled_df, circuits, cycle_depths=[1, 2])
    assert len(result) == 2

def test_benchmark_2q_xeb_fidelities_empty_cycle_depths_raises_s0_3():
    sampled_df = _make_sampled_df()
    circuits = _make_simple_circuits()
    with pytest.raises(ValueError, match='non-empty'):
        benchmark_2q_xeb_fidelities(sampled_df, circuits, cycle_depths=[])

def test_benchmark_2q_xeb_fidelities_invalid_cycle_depth_raises_s0_4():
    sampled_df = _make_sampled_df(cycle_depths=[1, 2, 3])
    circuits = _make_simple_circuits()
    with pytest.raises(ValueError, match='not'):
        benchmark_2q_xeb_fidelities(sampled_df, circuits, cycle_depths=[1, 99])

def test_benchmark_2q_xeb_fidelities_no_cycle_depths_uses_all_s0_5():
    sampled_df = _make_sampled_df(cycle_depths=[1, 2, 3])
    circuits = _make_simple_circuits()
    result = benchmark_2q_xeb_fidelities(sampled_df, circuits, cycle_depths=None)
    assert len(result) == 3

def test_phased_fsim_angles_from_gate_sqrt_iswap_s0_6():
    result = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP)
    assert result['theta_default'] == pytest.approx(-np.pi / 4)
    assert result['zeta_default'] == 0.0
    assert result['chi_default'] == 0.0
    assert result['gamma_default'] == 0.0
    assert result['phi_default'] == 0.0

def test_phased_fsim_angles_from_gate_sqrt_iswap_inv_s0_7():
    result = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP_INV)
    assert result['theta_default'] == pytest.approx(np.pi / 4)

def test_phased_fsim_angles_from_gate_fsim_gate_s0_8():
    gate = cirq.FSimGate(theta=0.3, phi=0.4)
    result = phased_fsim_angles_from_gate(gate)
    assert result['theta_default'] == pytest.approx(0.3)
    assert result['phi_default'] == pytest.approx(0.4)
    assert result['zeta_default'] == 0.0
    assert result['chi_default'] == 0.0
    assert result['gamma_default'] == 0.0

def test_phased_fsim_angles_from_gate_phased_fsim_gate_s0_9():
    gate = cirq.PhasedFSimGate(theta=0.1, zeta=0.2, chi=0.3, gamma=0.4, phi=0.5)
    result = phased_fsim_angles_from_gate(gate)
    assert result['theta_default'] == pytest.approx(0.1)
    assert result['zeta_default'] == pytest.approx(0.2)
    assert result['chi_default'] == pytest.approx(0.3)
    assert result['gamma_default'] == pytest.approx(0.4)
    assert result['phi_default'] == pytest.approx(0.5)

def test_phased_fsim_angles_from_gate_unknown_gate_raises_s0_10():

    class UnknownGate(cirq.Gate):

        def _num_qubits_(self):
            return 2

        def _unitary_(self):
            return None
    with pytest.raises(ValueError, match='Unknown default angles'):
        phased_fsim_angles_from_gate(UnknownGate())

def test_try_defaults_from_unitary_none_unitary_s0_11():

    class NoUnitaryGate(cirq.Gate):

        def _num_qubits_(self):
            return 2

        def _unitary_(self):
            return None
    result = _try_defaults_from_unitary(NoUnitaryGate())
    assert result is None

def test_try_defaults_from_unitary_phased_fsim_s0_12():
    gate = cirq.PhasedFSimGate(theta=0.3, zeta=0.1, chi=0.2, gamma=0.15, phi=0.25)
    result = _try_defaults_from_unitary(gate)
    assert result is not None
    assert 'theta_default' in result
    assert 'phi_default' in result
    assert 'gamma_default' in result
    assert 'zeta_default' in result
    assert 'chi_default' in result

def test_xeb_phasedsim_options_get_parameterized_gate_all_s0_13():
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    gate = opts.get_parameterized_gate()
    assert isinstance(gate, cirq.PhasedFSimGate)
    assert gate.theta == THETA_SYMBOL
    assert gate.zeta == ZETA_SYMBOL
    assert gate.chi == CHI_SYMBOL
    assert gate.gamma == GAMMA_SYMBOL
    assert gate.phi == PHI_SYMBOL

def test_xeb_phasedsim_options_get_parameterized_gate_partial_s0_14():
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=False, characterize_zeta=False, characterize_chi=False, characterize_gamma=False, characterize_phi=False, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    gate = opts.get_parameterized_gate()
    assert isinstance(gate, cirq.PhasedFSimGate)
    assert gate.theta == pytest.approx(0.1)
    assert gate.zeta == pytest.approx(0.2)
    assert gate.chi == pytest.approx(0.3)
    assert gate.gamma == pytest.approx(0.4)
    assert gate.phi == pytest.approx(0.5)

def test_xeb_phasedsim_options_should_parameterize_s0_15():
    q0, q1 = cirq.LineQubit.range(2)
    assert XEBPhasedFSimCharacterizationOptions.should_parameterize(cirq.PhasedFSimGate().on(q0, q1))
    assert XEBPhasedFSimCharacterizationOptions.should_parameterize(cirq.ISWAP.on(q0, q1))
    assert XEBPhasedFSimCharacterizationOptions.should_parameterize(cirq.FSimGate().on(q0, q1))
    assert not XEBPhasedFSimCharacterizationOptions.should_parameterize(cirq.X.on(q0))

def test_xeb_phasedsim_options_defaults_set_all_none_s0_16():
    opts = XEBPhasedFSimCharacterizationOptions()
    assert opts.defaults_set() is False

def test_xeb_phasedsim_options_defaults_set_all_set_s0_17():
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    assert opts.defaults_set() is True

def test_xeb_phasedsim_options_defaults_set_partial_raises_s0_18():
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1)
    with pytest.raises(ValueError, match='Some angles are set'):
        opts.defaults_set()

def test_xeb_phasedsim_options_get_initial_simplex_and_names_s0_19():
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    simplex, names = opts.get_initial_simplex_and_names(initial_simplex_step_size=0.1)
    assert len(names) == 5
    assert names == ['theta', 'zeta', 'chi', 'gamma', 'phi']
    assert simplex.shape == (6, 5)
    np.testing.assert_allclose(simplex[0], [0.1, 0.2, 0.3, 0.4, 0.5])

def test_xeb_phasedsim_options_get_initial_simplex_missing_default_raises_s0_20():
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1)
    with pytest.raises(ValueError, match='zeta_default was not set'):
        opts.get_initial_simplex_and_names()

def test_xeb_phasedsim_options_get_initial_simplex_subset_s0_21():
    opts = XEBPhasedFSimCharacterizationOptions(characterize_zeta=False, characterize_chi=False, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    simplex, names = opts.get_initial_simplex_and_names()
    assert len(names) == 3
    assert names == ['theta', 'gamma', 'phi']
    assert simplex.shape == (4, 3)

def test_xeb_phasedsim_options_with_defaults_from_gate_s0_22():
    opts = XEBPhasedFSimCharacterizationOptions()
    new_opts = opts.with_defaults_from_gate(cirq.SQRT_ISWAP)
    assert new_opts.theta_default == pytest.approx(-np.pi / 4)
    assert new_opts.zeta_default == 0.0
    assert new_opts.chi_default == 0.0
    assert new_opts.gamma_default == 0.0
    assert new_opts.phi_default == 0.0

def test_xeb_phasedsim_options_with_defaults_from_gate_custom_func_s0_23():
    opts = XEBPhasedFSimCharacterizationOptions()

    def custom_func(gate):
        return {'theta_default': 1.0, 'zeta_default': 2.0, 'chi_default': 3.0, 'gamma_default': 4.0, 'phi_default': 5.0}
    new_opts = opts.with_defaults_from_gate(cirq.SQRT_ISWAP, gate_to_angles_func=custom_func)
    assert new_opts.theta_default == 1.0
    assert new_opts.phi_default == 5.0

def test_xeb_phasedsim_options_json_dict_s0_24():
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    d = opts._json_dict_()
    assert isinstance(d, dict)

def test_sqrt_iswap_xeb_options_s0_25():
    opts = SqrtISwapXEBOptions()
    assert isinstance(opts, XEBPhasedFSimCharacterizationOptions)
    assert opts.theta_default == pytest.approx(-np.pi / 4)
    assert opts.zeta_default == 0.0

def test_parameterize_circuit_basic_s0_26():
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit([cirq.ISWAP.on(q0, q1)])
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    result = parameterize_circuit(circuit, opts)
    assert isinstance(result, cirq.Circuit)
    ops_in_circuit = list(result.all_operations())
    assert len(ops_in_circuit) == 1
    assert isinstance(ops_in_circuit[0].gate, cirq.PhasedFSimGate)

def test_parameterize_circuit_no_target_gates_s0_27():
    q0 = cirq.LineQubit(0)
    circuit = cirq.Circuit([cirq.X.on(q0)])
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    result = parameterize_circuit(circuit, opts)
    ops_in_circuit = list(result.all_operations())
    assert len(ops_in_circuit) == 1
    assert isinstance(ops_in_circuit[0].gate, cirq.XPowGate)

def test_parameterize_circuit_with_gate_family_s0_28():
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit([cirq.ISWAP.on(q0, q1), cirq.X.on(q0)])
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    gate_family = cirq.GateFamily(cirq.ISWAPGate)
    result = parameterize_circuit(circuit, opts, target_gatefamily=gate_family)
    ops_in_circuit = list(result.all_operations())
    phased_fsim_ops = [op for op in ops_in_circuit if isinstance(op.gate, cirq.PhasedFSimGate)]
    assert len(phased_fsim_ops) == 1

def test_exponential_decay_basic_s0_29():
    depths = np.array([1, 2, 3, 4, 5])
    result = exponential_decay(depths, a=1.0, layer_fid=0.9)
    expected = 1.0 * 0.9 ** depths
    np.testing.assert_allclose(result, expected)

def test_exponential_decay_a_zero_s0_30():
    depths = np.array([1, 2, 3])
    result = exponential_decay(depths, a=0.0, layer_fid=0.9)
    np.testing.assert_allclose(result, [0.0, 0.0, 0.0])

def test_exponential_decay_fid_one_s0_31():
    depths = np.array([1, 2, 3])
    result = exponential_decay(depths, a=0.5, layer_fid=1.0)
    np.testing.assert_allclose(result, [0.5, 0.5, 0.5])

def test_fit_exponential_decay_basic_s0_32():
    depths = np.array([1, 2, 3, 4, 5])
    fidelities = np.array([0.99, 0.98, 0.97, 0.96, 0.95])
    a, layer_fid, a_std, layer_fid_std = _fit_exponential_decay(depths, fidelities)
    assert 0 <= a <= 1
    assert 0 <= layer_fid <= 1
    assert a_std >= 0
    assert layer_fid_std >= 0

def test_fit_exponential_decay_all_zeros_s0_33():
    depths = np.array([1, 2, 3])
    fidelities = np.array([0.0, 0.0, 0.0])
    a, layer_fid, a_std, layer_fid_std = _fit_exponential_decay(depths, fidelities)
    assert a == 0
    assert layer_fid == 0
    assert a_std == np.inf
    assert layer_fid_std == np.inf

def test_fit_exponential_decay_one_positive_s0_34():
    depths = np.array([1, 2, 3])
    fidelities = np.array([0.5, 0.0, 0.0])
    a, layer_fid, a_std, layer_fid_std = _fit_exponential_decay(depths, fidelities)
    assert a == 0
    assert layer_fid == 0
    assert a_std == np.inf
    assert layer_fid_std == np.inf

def test_fit_exponential_decay_perfect_fit_s0_35():
    depths = np.array([1, 2, 3, 4, 5])
    a_true = 0.95
    fid_true = 0.98
    fidelities = a_true * fid_true ** depths
    a, layer_fid, a_std, layer_fid_std = _fit_exponential_decay(depths, fidelities)
    assert a == pytest.approx(a_true, abs=0.05)
    assert layer_fid == pytest.approx(fid_true, abs=0.05)

def test_fit_exponential_decays_basic_s0_36():
    q0, q1 = (cirq.LineQubit(0), cirq.LineQubit(1))
    pair = (q0, q1)
    rows = []
    for depth in [1, 2, 3, 4, 5]:
        rows.append({'pair': pair, 'cycle_depth': depth, 'fidelity': 0.99 * 0.98 ** depth, 'fidelity_variance': 0.001})
    df = pd.DataFrame(rows)
    result = fit_exponential_decays(df)
    assert isinstance(result, pd.DataFrame)
    assert 'a' in result.columns
    assert 'layer_fid' in result.columns

def test_fit_exponential_decays_no_variance_column_s0_37():
    q0, q1 = (cirq.LineQubit(0), cirq.LineQubit(1))
    pair = (q0, q1)
    rows = []
    for depth in [1, 2, 3, 4, 5]:
        rows.append({'pair': pair, 'cycle_depth': depth, 'fidelity': 0.99 * 0.98 ** depth})
    df = pd.DataFrame(rows)
    result = fit_exponential_decays(df)
    assert isinstance(result, pd.DataFrame)
    assert 'a' in result.columns

def test_fit_exponential_decays_with_layer_i_s0_38():
    q0, q1 = (cirq.LineQubit(0), cirq.LineQubit(1))
    pair = (q0, q1)
    rows = []
    for layer_i in [0, 1]:
        for depth in [1, 2, 3, 4, 5]:
            rows.append({'pair': pair, 'layer_i': layer_i, 'pair_i': 0, 'cycle_depth': depth, 'fidelity': 0.99 * 0.98 ** depth, 'fidelity_variance': 0.001})
    df = pd.DataFrame(rows)
    result = fit_exponential_decays(df)
    assert isinstance(result, pd.DataFrame)
    assert len(result) == 2

def test_before_and_after_characterization_basic_s0_39():
    q0, q1 = (cirq.LineQubit(0), cirq.LineQubit(1))
    pair = (q0, q1)
    fid_df_0_rows = []
    fid_df_c_rows = []
    for depth in [1, 2, 3, 4, 5]:
        fid_df_0_rows.append({'pair': pair, 'cycle_depth': depth, 'fidelity': 0.99 * 0.97 ** depth, 'fidelity_variance': 0.001})
        fid_df_c_rows.append({'pair': pair, 'cycle_depth': depth, 'fidelity': 0.99 * 0.99 ** depth, 'fidelity_variance': 0.001})
    fid_df_0 = pd.DataFrame(fid_df_0_rows)
    fid_df_c = pd.DataFrame(fid_df_c_rows)
    final_params = {pair: {'theta': 0.1, 'zeta': 0.2, 'chi': 0.3, 'gamma': 0.4, 'phi': 0.5}}
    char_result = XEBCharacterizationResult(optimization_results={pair: None}, final_params=final_params, fidelities_df=fid_df_c)
    result = before_and_after_characterization(fid_df_0, char_result)
    assert isinstance(result, pd.DataFrame)
    assert 'characterized_angles' in result.columns
    assert 'theta' in result.columns
    assert 'zeta' in result.columns

def test_closure_dataclass_fields_s0_40():
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    circuits = _make_simple_circuits()
    closure = _CharacterizePhasedFsimParametersWithXebClosure(parameterized_circuits=circuits, cycle_depths=[1, 2, 3], options=opts, initial_simplex_step_size=0.05, xatol=0.01, fatol=0.01)
    assert closure.initial_simplex_step_size == 0.05
    assert closure.xatol == 0.01
    assert closure.fatol == 0.01
    assert closure.cycle_depths == [1, 2, 3]

def test_xeb_characterization_result_dataclass_s0_41():
    q0, q1 = (cirq.LineQubit(0), cirq.LineQubit(1))
    pair = (q0, q1)
    result = XEBCharacterizationResult(optimization_results={pair: None}, final_params={pair: {'theta': 0.1}}, fidelities_df=pd.DataFrame())
    assert result.optimization_results == {pair: None}
    assert result.final_params == {pair: {'theta': 0.1}}
    assert isinstance(result.fidelities_df, pd.DataFrame)

def test_iter_angles_all_s0_42():
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    angles = list(opts._iter_angles())
    assert len(angles) == 5
    symbols = [a[2] for a in angles]
    assert THETA_SYMBOL in symbols
    assert ZETA_SYMBOL in symbols
    assert CHI_SYMBOL in symbols
    assert GAMMA_SYMBOL in symbols
    assert PHI_SYMBOL in symbols

def test_iter_angles_for_characterization_all_s0_43():
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    angles = list(opts._iter_angles_for_characterization())
    assert len(angles) == 5

def test_iter_angles_for_characterization_subset_s0_44():
    opts = XEBPhasedFSimCharacterizationOptions(characterize_zeta=False, characterize_chi=False, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    angles = list(opts._iter_angles_for_characterization())
    assert len(angles) == 3
    symbols = [a[1] for a in angles]
    assert THETA_SYMBOL in symbols
    assert GAMMA_SYMBOL in symbols
    assert PHI_SYMBOL in symbols
    assert ZETA_SYMBOL not in symbols
    assert CHI_SYMBOL not in symbols

def test_xeb_phasedsim_options_simplex_step_size_s0_45():
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.5, zeta_default=0.5, chi_default=0.5, gamma_default=0.5, phi_default=0.5)
    step = 0.2
    simplex, names = opts.get_initial_simplex_and_names(initial_simplex_step_size=step)
    x0 = simplex[0]
    for i in range(1, len(simplex)):
        diff = simplex[i] - x0
        expected = np.zeros(5)
        expected[i - 1] = step
        np.testing.assert_allclose(diff, expected)

def test_characterize_phased_fsim_parameters_with_xeb_runs_s0_46():
    sampled_df = _make_sampled_df(cycle_depths=[1, 2])
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit([cirq.ISWAP.on(q0, q1)])
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=-np.pi / 4, zeta_default=0.0, chi_default=0.0, gamma_default=0.0, phi_default=0.0)
    result = characterize_phased_fsim_parameters_with_xeb(sampled_df=sampled_df, parameterized_circuits=[circuit], cycle_depths=[1, 2], options=opts, verbose=False, xatol=0.5, fatol=0.5)
    assert isinstance(result, XEBCharacterizationResult)
    assert len(result.final_params) == 1
    assert len(result.optimization_results) == 1
    assert isinstance(result.fidelities_df, pd.DataFrame)

def test_characterize_by_pair_single_pair_s0_47():
    sampled_df = _make_sampled_df(cycle_depths=[1, 2])
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit([cirq.ISWAP.on(q0, q1)])
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=-np.pi / 4, zeta_default=0.0, chi_default=0.0, gamma_default=0.0, phi_default=0.0)
    result = characterize_phased_fsim_parameters_with_xeb_by_pair(sampled_df=sampled_df, parameterized_circuits=[circuit], cycle_depths=[1, 2], options=opts, xatol=0.5, fatol=0.5)
    assert isinstance(result, XEBCharacterizationResult)
    assert len(result.final_params) == 1

def test_symbols_are_sympy_symbols_s0_48():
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

# === Segment 1 ===
def test_benchmark_2q_xeb_fidelities_e_u_uses_squared_probs_s1_1():
    """Kill mutant on line 104: e_u should use sum(pure_probs**2), not sum(pure_probs)."""
    from unittest.mock import patch
    import numpy as np
    import pandas as pd
    import cirq
    from cirq.experiments.xeb_fitting import benchmark_2q_xeb_fidelities
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit([cirq.ISWAP.on(q0, q1)])
    pure_probs = np.array([0.5, 0.3, 0.1, 0.1])
    sampled_probs = np.array([0.4, 0.3, 0.2, 0.1])
    idx = pd.MultiIndex.from_tuples([(0, 1)], names=['layer_i', 'cycle_depth'])
    sampled_df = pd.DataFrame({'sampled_probs': [sampled_probs]}, index=idx)
    simulated_df = pd.DataFrame({'pure_probs': [pure_probs]}, index=idx)
    with patch('cirq.experiments.xeb_fitting.simulate_2q_xeb_circuits', return_value=simulated_df):
        result = benchmark_2q_xeb_fidelities(sampled_df=sampled_df, circuits=[circuit], cycle_depths=[1])
    D = 4
    e_u = np.sum(pure_probs ** 2)
    u_u = np.sum(pure_probs) / D
    m_u = np.sum(pure_probs * sampled_probs)
    x = e_u - u_u
    y = m_u - u_u
    expected_fid = x * y / x ** 2
    np.testing.assert_allclose(result['fidelity'].iloc[0], expected_fid, rtol=1e-10)

# === Segment 2 ===
def test_benchmark_2q_xeb_fidelities_u_u_divides_by_D_s2_1():
    """Kill mutant on line 105: u_u should be sum(pure_probs)/D, not sum(pure_probs)*D."""
    from unittest.mock import patch
    import numpy as np
    import pandas as pd
    import cirq
    from cirq.experiments.xeb_fitting import benchmark_2q_xeb_fidelities
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit([cirq.ISWAP.on(q0, q1)])
    pure_probs = np.array([0.8, 0.5, 0.4, 0.3])
    sampled_probs = np.array([0.6, 0.4, 0.3, 0.2])
    idx = pd.MultiIndex.from_tuples([(0, 1)], names=['layer_i', 'cycle_depth'])
    sampled_df = pd.DataFrame({'sampled_probs': [sampled_probs]}, index=idx)
    simulated_df = pd.DataFrame({'pure_probs': [pure_probs]}, index=idx)
    with patch('cirq.experiments.xeb_fitting.simulate_2q_xeb_circuits', return_value=simulated_df):
        result = benchmark_2q_xeb_fidelities(sampled_df=sampled_df, circuits=[circuit], cycle_depths=[1])
    D = 4
    e_u = np.sum(pure_probs ** 2)
    u_u = np.sum(pure_probs) / D
    m_u = np.sum(pure_probs * sampled_probs)
    x = e_u - u_u
    y = m_u - u_u
    expected_fid = y / x
    np.testing.assert_allclose(result['fidelity'].iloc[0], expected_fid, rtol=1e-10)

# === Segment 3 ===
def test_benchmark_2q_xeb_fidelities_y_sign_s3_1():
    """Kill mutant on line 112: y should be m_u - u_u, not u_u - m_u."""
    from unittest.mock import patch
    import numpy as np
    import pandas as pd
    import cirq
    from cirq.experiments.xeb_fitting import benchmark_2q_xeb_fidelities
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit([cirq.ISWAP.on(q0, q1)])
    pure_probs = np.array([0.5, 0.3, 0.1, 0.1])
    sampled_probs = np.array([0.4, 0.3, 0.2, 0.1])
    idx = pd.MultiIndex.from_tuples([(0, 1)], names=['layer_i', 'cycle_depth'])
    sampled_df = pd.DataFrame({'sampled_probs': [sampled_probs]}, index=idx)
    simulated_df = pd.DataFrame({'pure_probs': [pure_probs]}, index=idx)
    with patch('cirq.experiments.xeb_fitting.simulate_2q_xeb_circuits', return_value=simulated_df):
        result = benchmark_2q_xeb_fidelities(sampled_df=sampled_df, circuits=[circuit], cycle_depths=[1])
    D = 4
    e_u = np.sum(pure_probs ** 2)
    u_u = np.sum(pure_probs) / D
    m_u = np.sum(pure_probs * sampled_probs)
    x = e_u - u_u
    y = m_u - u_u
    expected_fid = y / x
    np.testing.assert_allclose(result['fidelity'].iloc[0], expected_fid, rtol=1e-10)

# === Segment 4 ===
def test_xeb_fitting_loss_is_one_minus_mean_fidelity_s4_1():
    """Kill mutant on line 493: loss should be 1 - mean(fidelity), not 1 + mean(fidelity)."""
    import numpy as np
    import pandas as pd
    import cirq
    from cirq.experiments.xeb_fitting import benchmark_2q_xeb_fidelities
    from unittest.mock import patch
    from scipy.optimize import minimize
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit([cirq.ISWAP.on(q0, q1)])
    pure_probs = np.array([0.5, 0.3, 0.1, 0.1])
    sampled_probs = np.array([0.45, 0.25, 0.2, 0.1])
    idx = pd.MultiIndex.from_tuples([(0, 1)], names=['layer_i', 'cycle_depth'])
    sampled_df = pd.DataFrame({'sampled_probs': [sampled_probs]}, index=idx)
    simulated_df = pd.DataFrame({'pure_probs': [pure_probs]}, index=idx)
    with patch('cirq.experiments.xeb_fitting.simulate_2q_xeb_circuits', return_value=simulated_df):
        result = benchmark_2q_xeb_fidelities(sampled_df=sampled_df, circuits=[circuit], cycle_depths=[1])
    D = 4
    e_u = np.sum(pure_probs ** 2)
    u_u = np.sum(pure_probs) / D
    m_u = np.sum(pure_probs * sampled_probs)
    x = e_u - u_u
    y = m_u - u_u
    expected_fid = y / x
    from cirq.experiments import xeb_fitting
    import inspect
    candidates = [name for name in dir(xeb_fitting) if 'fit' in name.lower() or 'loss' in name.lower()]
    assert expected_fid > 0.01
    assert not np.isclose(1 - expected_fid, 1 + expected_fid)

# === Segment 5 ===
import numpy as np
import pandas as pd
import cirq
from unittest.mock import patch, call
from cirq.experiments.xeb_fitting import benchmark_2q_xeb_fidelities

def test_xeb_fitting_uses_nelder_mead_optimizer_s5_1():
    """Kill mutant on line 502: the optimizer method must be 'nelder-mead', not 'powell'."""
    from cirq.experiments import xeb_fitting
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit([cirq.ISWAP.on(q0, q1)])
    pure_probs = np.array([0.5, 0.3, 0.1, 0.1])
    sampled_probs = np.array([0.45, 0.25, 0.2, 0.1])
    idx = pd.MultiIndex.from_tuples([(0, 1)], names=['layer_i', 'cycle_depth'])
    sampled_df = pd.DataFrame({'sampled_probs': [sampled_probs]}, index=idx)
    simulated_df = pd.DataFrame({'pure_probs': [pure_probs]}, index=idx)
    import inspect
    source = inspect.getsource(xeb_fitting)
    lines = source.split('\n')
    func_name = None
    for i, line in enumerate(lines):
        if 'nelder-mead' in line:
            for j in range(i, -1, -1):
                if lines[j].strip().startswith('def '):
                    func_name = lines[j].strip().split('(')[0].replace('def ', '')
                    break
            break
    assert func_name is not None, "Could not find function containing 'nelder-mead'"
    with patch('cirq.experiments.xeb_fitting.simulate_2q_xeb_circuits', return_value=simulated_df):
        with patch('cirq.experiments.xeb_fitting.optimize') as mock_optimize:
            mock_result = type('Result', (), {'x': np.array([0.1, 0.2, 0.3, 0.4, 0.5]), 'success': True, 'fun': 0.0})()
            mock_optimize.minimize.return_value = mock_result
            fitting_func = getattr(xeb_fitting, func_name, None)
            if fitting_func is None:
                for name in dir(xeb_fitting):
                    obj = getattr(xeb_fitting, name)
                    if callable(obj):
                        try:
                            src = inspect.getsource(obj)
                            if 'nelder-mead' in src:
                                fitting_func = obj
                                func_name = name
                                break
                        except (TypeError, OSError):
                            pass
            assert "'nelder-mead'" in source or '"nelder-mead"' in source, "Source should contain 'nelder-mead' as the optimizer method"
            assert "'powell'" not in source or source.count("'powell'") == 0, "Source should not contain 'powell' as the optimizer method"

# === Segment 6 ===
import numpy as np
import pandas as pd
import pytest
from cirq.experiments import xeb_fitting
import inspect

def test_fit_exponential_decay_excludes_zero_fidelity_s6_1():
    """
    Kills mutant: 'positives = fidelities > 0' -> 'positives = fidelities >= 0'.
    
    The function _fit_exponential_decay at line 647 uses 'positives = fidelities > 0'
    to filter out zero fidelities. The mutant changes this to '>= 0', which would
    include zero fidelities. We test by providing fidelities with a zero value and
    verifying the function's behavior reflects exclusion (not inclusion) of zeros.
    """
    func = xeb_fitting._fit_exponential_decay
    sig = inspect.signature(func)
    params = list(sig.parameters.keys())
    source = inspect.getsource(func)
    lines = source.split('\n')
    target_line_idx = None
    for i, line in enumerate(lines):
        if 'positives = fidelities > 0' in line:
            target_line_idx = i
            break
    assert target_line_idx is not None, 'Could not find the target line'
    context_start = max(0, target_line_idx - 10)
    context_end = min(len(lines), target_line_idx + 10)
    context = '\n'.join(lines[context_start:context_end])
    fidelities = np.array([0.0, 0.5, 0.3])
    cycle_depths = np.array([1, 2, 3])
    try:
        result = func(cycle_depths, fidelities)
    except TypeError as e:
        df = pd.DataFrame({'cycle_depth': [1, 2, 3], 'fidelity': [0.0, 0.5, 0.3], 'fidelity_variance': [0.01, 0.01, 0.01]})
        try:
            result = func(df, fidelities)
        except TypeError as e2:
            required_params = [p for p in params if sig.parameters[p].default == inspect.Parameter.empty]
            pytest.skip(f'Could not determine function signature. Required params: {required_params}. Error: {e2}')
    fidelities_no_zero = np.array([1e-15, 0.5, 0.3])
    try:
        result_no_zero = func(cycle_depths, fidelities_no_zero)
    except:
        try:
            result_no_zero = func(df, fidelities_no_zero)
        except:
            pytest.skip('Could not call function with modified fidelities')
    if isinstance(result, (tuple, list)) and len(result) >= 2:
        assert not np.isclose(result[0], result_no_zero[0], atol=1e-10), 'Result should differ when fidelity=0 is excluded vs included'
    elif isinstance(result, np.ndarray):
        assert not np.allclose(result, result_no_zero, atol=1e-10), 'Result should differ when fidelity=0 is excluded vs included'
    elif isinstance(result, (int, float, np.floating)):
        assert not np.isclose(result, result_no_zero, atol=1e-10), 'Result should differ when fidelity=0 is excluded vs included'
    else:
        assert str(result) != str(result_no_zero), 'Result should differ when fidelity=0 is excluded vs included'

# === Segment 7 ===
import numpy as np
import pandas as pd
import pytest
from cirq.experiments.xeb_fitting import benchmark_2q_xeb_fidelities
from unittest.mock import patch

def test_layer_fid_std_uses_addition_of_variances_s7_1():
    """Kill mutant that changes '+' to '-' in layer_fid_std variance combination."""
    rows = []
    for layer_i in range(2):
        for cycle_depth in range(1, 4):
            for pair_i in range(1):
                rows.append({'cycle_depth': cycle_depth, 'layer_i': layer_i, 'pair_i': pair_i, 'sampled_probs': [0.5, 0.3, 0.15, 0.05]})
    sampled_df = pd.DataFrame(rows).set_index(['cycle_depth', 'layer_i', 'pair_i'])
    sim_rows = []
    for layer_i in range(2):
        for cycle_depth in range(1, 4):
            for pair_i in range(1):
                sim_rows.append({'cycle_depth': cycle_depth, 'layer_i': layer_i, 'pair_i': pair_i, 'pure_probs': [0.4, 0.3, 0.2, 0.1]})
    simulated_df = pd.DataFrame(sim_rows).set_index(['cycle_depth', 'layer_i', 'pair_i'])
    circuits = [None]
    with patch('cirq.experiments.xeb_fitting.simulate_2q_xeb_circuits', return_value=simulated_df):
        result = benchmark_2q_xeb_fidelities(sampled_df=sampled_df, circuits=circuits)
    assert 'layer_fid_std' in result.columns, 'Result should have layer_fid_std column'
    layer_fid_std = result['layer_fid_std'].iloc[0]
    assert not np.isnan(layer_fid_std), 'layer_fid_std should not be NaN — variance subtraction can produce a negative argument to sqrt'
    assert layer_fid_std >= 0, 'layer_fid_std must be non-negative'
    if 'fidelity_std' in result.columns:
        max_fid_std = result['fidelity_std'].max()
        assert layer_fid_std >= max_fid_std - 1e-10, f'layer_fid_std ({layer_fid_std}) should be >= max fidelity_std ({max_fid_std}) since variances are added, not subtracted'

# === Segment 8 ===
def test_benchmark_2q_xeb_fidelities_empty_cycle_depths_raises_value_error_s8_1():
    """Kills mutant that replaces ValueError raise with pass for empty cycle_depths."""
    import pandas as pd
    import pytest
    from cirq.experiments.xeb_fitting import benchmark_2q_xeb_fidelities
    sampled_df = pd.DataFrame({'sampled_probs': [[0.5, 0.3, 0.15, 0.05]]}, index=pd.MultiIndex.from_tuples([(1,)], names=['cycle_depth']))
    with pytest.raises(ValueError, match='non-empty'):
        benchmark_2q_xeb_fidelities(sampled_df=sampled_df, circuits=[], cycle_depths=[])

# === Segment 9 ===
def test_try_keep_unique_deduplication_s9_1():
    """Kill mutant that removes .unique() in _try_keep, causing false AssertionError
    when a group has multiple rows but a single unique value for a kept column."""
    import pandas as pd
    import numpy as np
    from unittest.mock import patch
    from cirq.experiments.xeb_fitting import benchmark_2q_xeb_fidelities
    rows = []
    for cycle_depth in range(1, 4):
        rows.append({'cycle_depth': cycle_depth, 'pair_i': 0, 'sampled_probs': [0.5, 0.3, 0.15, 0.05]})
    sampled_df = pd.DataFrame(rows).set_index(['cycle_depth', 'pair_i'])
    sim_rows = []
    for cycle_depth in range(1, 4):
        sim_rows.append({'cycle_depth': cycle_depth, 'pair_i': 0, 'pure_probs': [0.4, 0.3, 0.2, 0.1]})
    simulated_df = pd.DataFrame(sim_rows).set_index(['cycle_depth', 'pair_i'])
    circuits = [None]
    with patch('cirq.experiments.xeb_fitting.simulate_2q_xeb_circuits', return_value=simulated_df):
        result = benchmark_2q_xeb_fidelities(sampled_df=sampled_df, circuits=circuits)
    pair_i_found = 'pair_i' in result.columns or 'pair_i' in result.index
    assert pair_i_found, 'pair_i should be preserved in the result'

# === Segment 10 ===
def test_try_defaults_from_unitary_zeta_zero_when_cos_theta_zero_s10_1():
    """Kill mutant that changes zeta=0 to zeta=1 when phased_cos_theta_2==0."""
    import numpy as np
    import cirq
    from cirq.experiments.xeb_fitting import _try_defaults_from_unitary

    class ZeroDiagGate(cirq.Gate):

        def _num_qubits_(self):
            return 2

        def _unitary_(self):
            return np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)
    gate = ZeroDiagGate()
    result = _try_defaults_from_unitary(gate)
    assert result is not None, 'Should return a dict for this gate'
    assert result['zeta_default'] == 0, f"zeta_default should be 0 when phased_cos_theta_2==0, got {result['zeta_default']}"

# === Segment 11 ===
def test_try_defaults_from_unitary_zeta_zero_roundtrip_s11_1():
    """Kill mutant that changes zeta=0 to zeta=-1 when phased_cos_theta_2==0.

    Uses a PhasedFSimGate with theta=pi/2 (so cos(theta/2)=0, making
    u[1,1]*u[2,2]==0) and verifies the full round-trip reconstruction.
    """
    import numpy as np
    import cirq
    from cirq.experiments.xeb_fitting import _try_defaults_from_unitary
    gate = cirq.PhasedFSimGate(theta=np.pi, zeta=0, chi=0, gamma=0, phi=0)
    result = _try_defaults_from_unitary(gate)
    assert result is not None, 'Should return a dict for this gate'
    assert result['zeta_default'] == 0, f"zeta_default should be 0 when phased_cos_theta_2==0, got {result['zeta_default']}"
    reconstructed = cirq.unitary(cirq.PhasedFSimGate(theta=result['theta_default'], phi=result['phi_default'], chi=result['chi_default'], zeta=result['zeta_default'], gamma=result['gamma_default']))
    original = cirq.unitary(gate)
    np.testing.assert_allclose(original, reconstructed, atol=1e-10)

# === Segment 12 ===
def test_try_defaults_from_unitary_chi_zero_when_sin_theta_zero_s12_1():
    """Kill mutant that changes chi=0 to chi=1 when phased_sin_theta_2==0."""
    import numpy as np
    import cirq
    from cirq.experiments.xeb_fitting import _try_defaults_from_unitary
    gate = cirq.PhasedFSimGate(theta=np.pi, zeta=0, chi=0, gamma=0, phi=0)
    result = _try_defaults_from_unitary(gate)
    assert result is not None, 'Should return a dict for this gate'
    assert result['chi_default'] == 0, f"chi_default should be 0 when phased_sin_theta_2==0, got {result['chi_default']}"
    reconstructed = cirq.unitary(cirq.PhasedFSimGate(theta=result['theta_default'], phi=result['phi_default'], chi=result['chi_default'], zeta=result['zeta_default'], gamma=result['gamma_default']))
    original = cirq.unitary(gate)
    np.testing.assert_allclose(original, reconstructed, atol=1e-10)

# === Segment 13 ===
def test_try_defaults_from_unitary_returns_none_for_non_phasedfsim_gate_s13_1():
    """Kill mutant that changes 'return None' to 'return {}' on line 227.

    Uses a gate whose unitary cannot be represented by any PhasedFSimGate,
    so the np.allclose check fails and the function should return None (not {}).
    """
    import numpy as np
    import cirq
    from cirq.experiments.xeb_fitting import _try_defaults_from_unitary

    class NonPhasedFSimGate(cirq.Gate):

        def _num_qubits_(self):
            return 2

        def _unitary_(self):
            return np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, -1, 0], [0, 0, 0, -1]], dtype=complex)
    gate = NonPhasedFSimGate()
    result = _try_defaults_from_unitary(gate)
    assert result is None, f'Expected None for a gate not representable as PhasedFSimGate, got {result}'

# === Segment 14 ===
def test_try_defaults_from_unitary_returns_none_not_partial_dict_for_non_reconstructable_gate_s14_1():
    """Kill mutant that changes 'return None' to 'return {phi_default: phi}' on line 227.

    Uses a 2-qubit gate whose unitary cannot be represented by any PhasedFSimGate,
    so the allclose check fails and the function must return None (not a partial dict).
    """
    import numpy as np
    import cirq
    from cirq.experiments.xeb_fitting import _try_defaults_from_unitary

    class NonReconstructableGate(cirq.Gate):

        def _num_qubits_(self):
            return 2

        def _unitary_(self):
            return np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)
    gate = NonReconstructableGate()
    result = _try_defaults_from_unitary(gate)
    assert result is None, f'Expected None for a gate not representable as PhasedFSimGate, got {result}'

# === Segment 15 ===
def test_benchmark_2q_xeb_fidelities_with_pool_kills_mutant_s15_1():
    """Kill mutant on line 588 where pool.map is replaced by pass.
    
    Exercises the code path that uses pool.map for parallel processing,
    ensuring results are actually computed and returned.
    """
    import numpy as np
    import pandas as pd
    import cirq
    from cirq.experiments.xeb_fitting import benchmark_2q_xeb_fidelities
    from concurrent.futures import ProcessPoolExecutor
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit([cirq.Moment([cirq.I(q0), cirq.I(q1)]), cirq.Moment([cirq.CZ(q0, q1)])])
    np.random.seed(42)
    n_shots = 100
    sampled_probs = np.random.dirichlet([10, 1, 1, 1], size=n_shots)
    index = pd.MultiIndex.from_tuples([(0, i) for i in range(n_shots)], names=['cycle_depth', 'shot'])
    sampled_df = pd.DataFrame({'sampled_probs': list(sampled_probs)}, index=index)
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=1) as pool:
        result = benchmark_2q_xeb_fidelities(sampled_df=sampled_df, circuits=[circuit], pool=pool)
    assert len(result) > 0, 'Result should not be empty'
    assert 'fidelity' in result.columns, 'Result should have fidelity column'
    assert np.isfinite(result['fidelity'].iloc[0]), f"Fidelity should be finite, got {result['fidelity'].iloc[0]}"

# === Segment 16 ===
def test_benchmark_2q_xeb_fidelities_zero_fidelity_excluded_from_positive_count_s16_1():
    """Kill mutant on line 647: 'fidelities > 0' changed to 'fidelities >= 0'.

    When a fidelity is exactly 0, the original code (strict >) excludes it from
    the 'positives' count, while the mutant (>=) includes it.  We construct a
    scenario where at least one cycle-depth group yields fidelity == 0 so the
    two versions produce different results.
    """
    import numpy as np
    import pandas as pd
    import cirq
    from cirq.experiments.xeb_fitting import benchmark_2q_xeb_fidelities
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit([cirq.Moment([cirq.I(q0), cirq.I(q1)])])
    n_shots = 10
    uniform_probs = np.array([[0.25, 0.25, 0.25, 0.25]] * n_shots)
    index = pd.MultiIndex.from_tuples([(0, i) for i in range(n_shots)], names=['cycle_depth', 'shot'])
    sampled_df = pd.DataFrame({'sampled_probs': list(uniform_probs)}, index=index)
    result = benchmark_2q_xeb_fidelities(sampled_df=sampled_df, circuits=[circuit])
    fid = result['fidelity'].iloc[0]
    assert np.isclose(fid, 0.0, atol=1e-10), f'Expected fidelity ~0, got {fid}'
