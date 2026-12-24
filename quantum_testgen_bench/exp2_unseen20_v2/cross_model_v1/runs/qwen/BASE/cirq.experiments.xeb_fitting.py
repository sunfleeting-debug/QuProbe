# === Segment 0 ===
import numpy as np
import pandas as pd
import pytest
import sympy
import cirq
from cirq.experiments.xeb_fitting import THETA_SYMBOL, ZETA_SYMBOL, CHI_SYMBOL, GAMMA_SYMBOL, PHI_SYMBOL, XEBPhasedFSimCharacterizationOptions, XEBCharacterizationResult, SqrtISwapXEBOptions, parameterize_circuit, phased_fsim_angles_from_gate, exponential_decay, fit_exponential_decays, before_and_after_characterization, benchmark_2q_xeb_fidelities, characterize_phased_fsim_parameters_with_xeb, characterize_phased_fsim_parameters_with_xeb_by_pair, _fit_exponential_decay, _try_defaults_from_unitary

def _make_sampled_df(q0=cirq.LineQubit(0), q1=cirq.LineQubit(1), cycle_depths=(1, 2), n_samples=5, seed=42):
    rng = np.random.default_rng(seed)
    rows = []
    for cd in cycle_depths:
        for _ in range(n_samples):
            sampled_probs = rng.random(4)
            sampled_probs /= sampled_probs.sum()
            rows.append({('cycle_depth', cd), ('pair', (q0, q1)), ('sampled_probs', sampled_probs)})
    index = pd.MultiIndex.from_tuples([r[0] for r in rows], names=['cycle_depth', 'pair'])
    data = {'sampled_probs': [r[2] for r in rows]}
    return pd.DataFrame(data, index=index)

def _make_simple_circuits(qubits, cycle_depths):
    q0, q1 = qubits
    circuits = []
    for depth in cycle_depths:
        ops = []
        for _ in range(depth):
            ops.append(cirq.SQRT_ISWAP.on(q0, q1))
        circuits.append(cirq.Circuit(ops))
    return circuits

def test_symbol_constants_s0_1():
    assert THETA_SYMBOL == sympy.Symbol('theta')
    assert ZETA_SYMBOL == sympy.Symbol('zeta')
    assert CHI_SYMBOL == sympy.Symbol('chi')
    assert GAMMA_SYMBOL == sympy.Symbol('gamma')
    assert PHI_SYMBOL == sympy.Symbol('phi')

def test_phased_fsim_angles_sqrt_iswap_s0_2():
    d = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP)
    assert d['theta_default'] == pytest.approx(-np.pi / 4, abs=1e-12)
    assert d['zeta_default'] == 0.0
    assert d['chi_default'] == 0.0
    assert d['gamma_default'] == 0.0
    assert d['phi_default'] == 0.0

def test_phased_fsim_angles_sqrt_iswap_inv_s0_3():
    d = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP_INV)
    assert d['theta_default'] == pytest.approx(np.pi / 4, abs=1e-12)
    assert d['zeta_default'] == 0.0
    assert d['chi_default'] == 0.0

def test_phased_fsim_angles_fsim_gate_s0_4():
    gate = cirq.FSimGate(theta=0.3, phi=0.7)
    d = phased_fsim_angles_from_gate(gate)
    assert d['theta_default'] == pytest.approx(0.3, abs=1e-12)
    assert d['phi_default'] == pytest.approx(0.7, abs=1e-12)
    assert d['zeta_default'] == 0.0
    assert d['chi_default'] == 0.0
    assert d['gamma_default'] == 0.0

def test_phased_fsim_angles_phased_fsim_gate_s0_5():
    gate = cirq.PhasedFSimGate(theta=0.1, zeta=0.2, chi=0.3, gamma=0.4, phi=0.5)
    d = phased_fsim_angles_from_gate(gate)
    assert d['theta_default'] == pytest.approx(0.1, abs=1e-12)
    assert d['zeta_default'] == pytest.approx(0.2, abs=1e-12)
    assert d['chi_default'] == pytest.approx(0.3, abs=1e-12)
    assert d['gamma_default'] == pytest.approx(0.4, abs=1e-12)
    assert d['phi_default'] == pytest.approx(0.5, abs=1e-12)

def test_try_defaults_from_unitary_sqrt_iswap_s0_6():
    d = _try_defaults_from_unitary(cirq.SQRT_ISWAP)
    assert d is not None
    assert d['theta_default'] == pytest.approx(-np.pi / 4, abs=1e-06)
    assert d['zeta_default'] == pytest.approx(0.0, abs=1e-06)
    assert d['chi_default'] == pytest.approx(0.0, abs=1e-06)
    assert d['gamma_default'] == pytest.approx(0.0, abs=1e-06)
    assert d['phi_default'] == pytest.approx(0.0, abs=1e-06)

def test_try_defaults_from_unitary_non_unitary_gate_s0_7():
    d = _try_defaults_from_unitary(cirq.MeasurementGate(1))
    assert d is None

def test_options_defaults_all_none_s0_8():
    opts = XEBPhasedFSimCharacterizationOptions()
    assert opts.theta_default is None
    assert opts.zeta_default is None
    assert opts.chi_default is None
    assert opts.gamma_default is None
    assert opts.phi_default is None
    assert opts.characterize_theta is True
    assert opts.characterize_phi is True

def test_options_defaults_set_all_none_s0_9():
    opts = XEBPhasedFSimCharacterizationOptions()
    assert opts.defaults_set() is False

def test_options_defaults_set_all_set_s0_10():
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    assert opts.defaults_set() is True

def test_options_get_parameterized_gate_all_characterized_s0_11():
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    gate = opts.get_parameterized_gate()
    assert isinstance(gate, cirq.PhasedFSimGate)
    assert gate.theta == THETA_SYMBOL
    assert gate.zeta == ZETA_SYMBOL
    assert gate.chi == CHI_SYMBOL
    assert gate.gamma == GAMMA_SYMBOL
    assert gate.phi == PHI_SYMBOL

def test_options_get_parameterized_gate_partial_s0_12():
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=False, characterize_zeta=False, characterize_chi=False, characterize_gamma=False, characterize_phi=False, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    gate = opts.get_parameterized_gate()
    assert isinstance(gate, cirq.PhasedFSimGate)
    assert gate.theta == pytest.approx(0.1)
    assert gate.zeta == pytest.approx(0.2)
    assert gate.chi == pytest.approx(0.3)
    assert gate.gamma == pytest.approx(0.4)
    assert gate.phi == pytest.approx(0.5)

def test_options_should_parameterize_s0_13():
    opts = XEBPhasedFSimCharacterizationOptions()
    q0, q1 = cirq.LineQubit.range(2)
    assert opts.should_parameterize(cirq.SQRT_ISWAP.on(q0, q1)) is True
    assert opts.should_parameterize(cirq.FSimGate(0.3, 0.4).on(q0, q1)) is True
    assert opts.should_parameterize(cirq.PhasedFSimGate(0.1, 0.2, 0.3, 0.4, 0.5).on(q0, q1)) is True
    assert opts.should_parameterize(cirq.X.on(q0)) is False

def test_options_get_initial_simplex_and_names_s0_14():
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    simplex, names = opts.get_initial_simplex_and_names(initial_simplex_step_size=0.05)
    assert names == ['theta', 'zeta', 'chi', 'gamma', 'phi']
    assert simplex.shape == (6, 5)
    np.testing.assert_allclose(simplex[0], [0.1, 0.2, 0.3, 0.4, 0.5], atol=1e-12)
    for i in range(5):
        expected = simplex[0].copy()
        expected[i] += 0.05
        np.testing.assert_allclose(simplex[i + 1], expected, atol=1e-12)

def test_options_get_initial_simplex_missing_default_raises_s0_15():
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=None, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    with pytest.raises(ValueError, match='theta_default was not set'):
        opts.get_initial_simplex_and_names()

def test_options_with_defaults_from_gate_s0_16():
    opts = XEBPhasedFSimCharacterizationOptions()
    new_opts = opts.with_defaults_from_gate(cirq.SQRT_ISWAP)
    assert new_opts.theta_default == pytest.approx(-np.pi / 4, abs=1e-12)
    assert new_opts.zeta_default == 0.0
    assert new_opts.chi_default == 0.0
    assert new_opts.gamma_default == 0.0
    assert new_opts.phi_default == 0.0

def test_options_json_dict_s0_17():
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    d = opts._json_dict_()
    assert isinstance(d, dict)
    assert d['theta_default'] == pytest.approx(0.1)

def test_sqrt_iswap_xeb_options_s0_18():
    opts = SqrtISwapXEBOptions()
    assert isinstance(opts, XEBPhasedFSimCharacterizationOptions)
    assert opts.theta_default == pytest.approx(-np.pi / 4, abs=1e-12)
    assert opts.zeta_default == 0.0
    assert opts.chi_default == 0.0
    assert opts.gamma_default == 0.0
    assert opts.phi_default == 0.0

def test_parameterize_circuit_replaces_sqrt_iswap_s0_19():
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit([cirq.SQRT_ISWAP.on(q0, q1)])
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    param_circuit = parameterize_circuit(circuit, opts)
    ops = list(param_circuit.all_operations())
    assert len(ops) == 1
    assert isinstance(ops[0].gate, cirq.PhasedFSimGate)
    assert ops[0].gate.theta == THETA_SYMBOL

def test_parameterize_circuit_with_gate_family_s0_20():
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit([cirq.SQRT_ISWAP.on(q0, q1)])
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    gf = cirq.GateFamily(cirq.SQRT_ISWAP)
    param_circuit = parameterize_circuit(circuit, opts, target_gatefamily=gf)
    ops = list(param_circuit.all_operations())
    assert isinstance(ops[0].gate, cirq.PhasedFSimGate)

def test_exponential_decay_exact_s0_21():
    depths = np.array([1, 2, 3, 4])
    a = 0.9
    fid = 0.95
    result = exponential_decay(depths, a, fid)
    expected = a * fid ** depths
    np.testing.assert_allclose(result, expected, atol=1e-14)

def test_exponential_decay_zero_depth_s0_22():
    depths = np.array([0])
    result = exponential_decay(depths, 0.8, 0.9)
    assert result[0] == pytest.approx(0.8, abs=1e-14)

def test_exponential_decay_perfect_fidelity_s0_23():
    depths = np.array([1, 2, 3])
    result = exponential_decay(depths, 1.0, 1.0)
    np.testing.assert_allclose(result, [1.0, 1.0, 1.0], atol=1e-14)

def test_exponential_decay_monotone_decreasing_s0_24():
    depths = np.arange(1, 11)
    result = exponential_decay(depths, 0.9, 0.95)
    diffs = np.diff(result)
    assert np.all(diffs < 0), 'Fidelities should be monotonically decreasing'

def test_fit_exponential_decay_perfect_data_s0_25():
    depths = np.array([1, 2, 3, 4, 5])
    a_true, fid_true = (0.85, 0.95)
    fidelities = a_true * fid_true ** depths
    a, layer_fid, a_std, layer_fid_std = _fit_exponential_decay(depths, fidelities)
    assert a == pytest.approx(a_true, abs=0.05)
    assert layer_fid == pytest.approx(fid_true, abs=0.05)
    assert a_std >= 0
    assert layer_fid_std >= 0

def test_fit_exponential_decay_all_zeros_s0_26():
    depths = np.array([1, 2, 3])
    fidelities = np.array([0.0, 0.0, 0.0])
    a, layer_fid, a_std, layer_fid_std = _fit_exponential_decay(depths, fidelities)
    assert a == 0
    assert layer_fid == 0
    assert a_std == np.inf
    assert layer_fid_std == np.inf

def test_fit_exponential_decay_single_positive_s0_27():
    depths = np.array([1, 2, 3])
    fidelities = np.array([0.0, 0.0, 0.5])
    a, layer_fid, a_std, layer_fid_std = _fit_exponential_decay(depths, fidelities)
    assert a == 0
    assert layer_fid == 0
    assert a_std == np.inf

def test_fit_exponential_decay_noisy_data_s0_28():
    rng = np.random.default_rng(42)
    depths = np.array([1, 2, 3, 4, 5, 6])
    a_true, fid_true = (0.9, 0.92)
    clean = a_true * fid_true ** depths
    fidelities = clean + rng.normal(0, 0.005, size=len(depths))
    fidelities = np.clip(fidelities, 0.01, 1.0)
    a, layer_fid, a_std, layer_fid_std = _fit_exponential_decay(depths, fidelities)
    assert a == pytest.approx(a_true, abs=0.1)
    assert layer_fid == pytest.approx(fid_true, abs=0.1)

def test_fit_exponential_decays_single_pair_s0_29():
    depths = [1, 2, 3, 4]
    q0, q1 = cirq.LineQubit.range(2)
    rows = []
    for d in depths:
        fid = 0.9 * 0.95 ** d
        rows.append({'cycle_depth': d, 'fidelity': fid, 'pair': (q0, q1)})
    df = pd.DataFrame(rows)
    result = fit_exponential_decays(df)
    assert len(result) == 1
    rec = result.iloc[0]
    assert rec['a'] == pytest.approx(0.9, abs=0.05)
    assert rec['layer_fid'] == pytest.approx(0.95, abs=0.05)
    assert 'a_std' in result.columns
    assert 'layer_fid_std' in result.columns

def test_fit_exponential_decays_multiple_pairs_s0_30():
    q0, q1, q2 = cirq.LineQubit.range(3)
    rows = []
    for d in [1, 2, 3]:
        rows.append({'cycle_depth': d, 'fidelity': 0.9 * 0.95 ** d, 'pair': (q0, q1)})
        rows.append({'cycle_depth': d, 'fidelity': 0.8 * 0.9 ** d, 'pair': (q0, q2)})
    df = pd.DataFrame(rows)
    result = fit_exponential_decays(df)
    assert len(result) == 2

def test_fit_exponential_decays_with_layer_i_s0_31():
    q0, q1 = cirq.LineQubit.range(2)
    rows = []
    for layer in [0, 1]:
        for d in [1, 2, 3]:
            rows.append({'cycle_depth': d, 'fidelity': 0.9 * 0.95 ** d, 'pair': (q0, q1), 'layer_i': layer, 'pair_i': 0})
    df = pd.DataFrame(rows)
    result = fit_exponential_decays(df)
    assert len(result) == 2

def test_before_and_after_characterization_s0_32():
    q0, q1 = cirq.LineQubit.range(2)
    pair = (q0, q1)
    depths = [1, 2, 3]
    rows_0 = []
    for d in depths:
        rows_0.append({'cycle_depth': d, 'fidelity': 0.9 * 0.95 ** d, 'pair': pair})
    fidelities_df_0 = pd.DataFrame(rows_0)
    rows_c = []
    for d in depths:
        rows_c.append({'cycle_depth': d, 'fidelity': 0.92 * 0.96 ** d, 'pair': pair})
    fidelities_df_c = pd.DataFrame(rows_c)
    opt_result = {'success': True, 'x': np.array([-np.pi / 4])}
    final_params = {pair: {'theta': -np.pi / 4 + 0.01}}
    char_result = XEBCharacterizationResult(optimization_results={pair: opt_result}, final_params=final_params, fidelities_df=fidelities_df_c)
    joined = before_and_after_characterization(fidelities_df_0, char_result)
    assert 'a_0' in joined.columns
    assert 'a_c' in joined.columns
    assert 'layer_fid_0' in joined.columns
    assert 'layer_fid_c' in joined.columns
    assert 'theta' in joined.columns
    assert 'characterized_angles' in joined.columns
    assert len(joined) == 1
    assert joined['a_0'].iloc[0] == pytest.approx(0.9, abs=0.05)
    assert joined['a_c'].iloc[0] == pytest.approx(0.92, abs=0.05)
    assert joined['theta'].iloc[0] == pytest.approx(-np.pi / 4 + 0.01, abs=1e-10)

def test_xeb_characterization_result_dataclass_s0_33():
    q0, q1 = cirq.LineQubit.range(2)
    pair = (q0, q1)
    result = XEBCharacterizationResult(optimization_results={pair: {'success': True}}, final_params={pair: {'theta': 0.1}}, fidelities_df=pd.DataFrame({'fidelity': [0.99]}))
    assert result.final_params[pair]['theta'] == pytest.approx(0.1)
    assert len(result.fidelities_df) == 1

def test_closure_dataclass_fields_s0_34():
    from cirq.experiments.xeb_fitting import _CharacterizePhasedFsimParametersWithXebClosure
    q0, q1 = cirq.LineQubit.range(2)
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=-np.pi / 4, zeta_default=0.0, chi_default=0.0, gamma_default=0.0, phi_default=0.0)
    closure = _CharacterizePhasedFsimParametersWithXebClosure(parameterized_circuits=[], cycle_depths=[1], options=opts, initial_simplex_step_size=0.05, xatol=0.01, fatol=0.01)
    assert closure.initial_simplex_step_size == 0.05
    assert closure.xatol == pytest.approx(0.01)
    assert closure.fatol == pytest.approx(0.01)

def test_iter_angles_all_s0_35():
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    angles = list(opts._iter_angles())
    assert len(angles) == 5
    symbols = [a[2] for a in angles]
    assert THETA_SYMBOL in symbols
    assert ZETA_SYMBOL in symbols
    assert CHI_SYMBOL in symbols
    assert GAMMA_SYMBOL in symbols
    assert PHI_SYMBOL in symbols

def test_iter_angles_for_characterization_subset_s0_36():
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=True, characterize_gamma=False, characterize_phi=False, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    angles = list(opts._iter_angles_for_characterization())
    assert len(angles) == 2
    symbols = [a[1] for a in angles]
    assert THETA_SYMBOL in symbols
    assert CHI_SYMBOL in symbols
    assert ZETA_SYMBOL not in symbols

def test_simplex_size_matches_characterized_params_s0_37():
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=False, characterize_gamma=False, characterize_phi=True, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    simplex, names = opts.get_initial_simplex_and_names(initial_simplex_step_size=0.1)
    assert names == ['theta', 'phi']
    assert simplex.shape == (3, 2)
    np.testing.assert_allclose(simplex[0], [0.1, 0.5], atol=1e-12)

# === Segment 1 ===
import numpy as np
import pandas as pd
import pytest
import sympy
import cirq
from cirq.experiments.xeb_fitting import THETA_SYMBOL, ZETA_SYMBOL, CHI_SYMBOL, GAMMA_SYMBOL, PHI_SYMBOL, XEBPhasedFSimCharacterizationOptions, XEBCharacterizationResult, SqrtISwapXEBOptions, parameterize_circuit, phased_fsim_angles_from_gate, exponential_decay, fit_exponential_decays, before_and_after_characterization, benchmark_2q_xeb_fidelities, characterize_phased_fsim_parameters_with_xeb, characterize_phased_fsim_parameters_with_xeb_by_pair, _fit_exponential_decay, _try_defaults_from_unitary

def _make_sampled_df_s1(q0=cirq.LineQubit(0), q1=cirq.LineQubit(1), cycle_depths=(1, 2), n_samples=5, seed=42):
    rng = np.random.default_rng(seed)
    rows = []
    for cd in cycle_depths:
        for _ in range(n_samples):
            sampled_probs = rng.random(4)
            sampled_probs /= sampled_probs.sum()
            rows.append({'cycle_depth': cd, 'pair': (q0, q1), 'sampled_probs': sampled_probs})
    index = pd.MultiIndex.from_tuples([(r['cycle_depth'], r['pair']) for r in rows], names=['cycle_depth', 'pair'])
    data = {'sampled_probs': [r['sampled_probs'] for r in rows]}
    return pd.DataFrame(data, index=index)

def _make_simple_circuits_s1(qubits, cycle_depths):
    q0, q1 = qubits
    circuits = []
    for depth in cycle_depths:
        ops = []
        for _ in range(depth):
            ops.append(cirq.SQRT_ISWAP.on(q0, q1))
        circuits.append(cirq.Circuit(ops))
    return circuits

def test_phased_fsim_angles_unknown_gate_raises_s1_1():
    with pytest.raises((ValueError, IndexError)):
        phased_fsim_angles_from_gate(cirq.X)

def test_options_defaults_set_partial_raises_s1_2():
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=None, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    with pytest.raises(ValueError, match='zeta'):
        opts.defaults_set()

def test_fit_exponential_decays_with_variance_s1_3():
    q0, q1 = cirq.LineQubit.range(2)
    rows = []
    for d in [1, 2, 3, 4]:
        rows.append({'cycle_depth': d, 'fidelity': 0.9 * 0.95 ** d, 'fidelity_variance': 0.001, 'pair': (q0, q1)})
    df = pd.DataFrame(rows)
    result = fit_exponential_decays(df)
    assert len(result) == 1
    rec = result.iloc[0]
    assert np.all(rec['layer_fid_std'] > 0)
    assert np.all(np.isfinite(rec['layer_fid_std']))

# === Segment 2 ===
import numpy as np
import pandas as pd
import pytest
import sympy
import cirq
from cirq.experiments.xeb_fitting import THETA_SYMBOL, ZETA_SYMBOL, CHI_SYMBOL, GAMMA_SYMBOL, PHI_SYMBOL, XEBPhasedFSimCharacterizationOptions, XEBCharacterizationResult, SqrtISwapXEBOptions, parameterize_circuit, phased_fsim_angles_from_gate, exponential_decay, fit_exponential_decays, before_and_after_characterization, benchmark_2q_xeb_fidelities, characterize_phased_fsim_parameters_with_xeb, characterize_phased_fsim_parameters_with_xeb_by_pair, _fit_exponential_decay, _try_defaults_from_unitary
from cirq.experiments.xeb_simulation import simulate_2q_xeb_circuits

def _make_sampled_df_s2(q0=cirq.LineQubit(0), q1=cirq.LineQubit(1), cycle_depths=(1, 2), n_samples=5, seed=42):
    rng = np.random.default_rng(seed)
    rows = []
    for cd in cycle_depths:
        for _ in range(n_samples):
            sampled_probs = rng.random(4)
            sampled_probs /= sampled_probs.sum()
            rows.append({('cycle_depth', cd), ('pair', (q0, q1)), ('sampled_probs', sampled_probs)})
    return pd.DataFrame(rows).set_index([('cycle_depth', 'cycle_depth'), ('pair', 'pair')])

def _make_simple_circuits_s2(q0, q1, cycle_depths):
    """Create simple 2q circuits with ISwapPowGate for XEB benchmarking."""
    circuits = []
    for cd in cycle_depths:
        ops_list = []
        for _ in range(cd):
            ops_list.append(cirq.ISWAP.on(q0, q1))
        c = cirq.Circuit(ops_list)
        circuits.append(c)
    return circuits

def test_exponential_decay_known_values_s2_1():
    """Test exponential_decay with known parameters."""
    cycle_depths = np.array([1, 2, 3, 4, 5])
    a = 0.5
    layer_fid = 0.99
    result = exponential_decay(cycle_depths, a, layer_fid)
    expected = a * layer_fid ** cycle_depths
    np.testing.assert_allclose(result, expected, rtol=1e-10)

def test_exponential_decay_edge_cases_s2_2():
    """Test exponential_decay with edge case values."""
    cycle_depths = np.array([0, 1])
    a = 1.0
    layer_fid = 1.0
    result = exponential_decay(cycle_depths, a, layer_fid)
    np.testing.assert_allclose(result, [1.0, 1.0], rtol=1e-10)
    result2 = exponential_decay(cycle_depths, 0.5, 0.0)
    np.testing.assert_allclose(result2, [0.5, 0.0], rtol=1e-10)

def test_fit_exponential_decays_basic_s2_3():
    """Test fit_exponential_decays with synthetic data."""
    cycle_depths = np.array([1, 2, 3, 4, 5])
    true_a = 0.5
    true_fid = 0.98
    rng = np.random.default_rng(42)
    fidelities = []
    for cd in cycle_depths:
        base_fid = true_a * true_fid ** cd
        noisy_fid = base_fid + rng.normal(0, 0.001)
        fidelities.append(noisy_fid)
    df = pd.DataFrame({'cycle_depth': np.repeat(cycle_depths, 3), 'fidelity': fidelities * 3, 'pair': [(cirq.LineQubit(0), cirq.LineQubit(1))] * 15})
    result = fit_exponential_decays(df)
    assert isinstance(result, pd.DataFrame)
    assert 'a' in result.columns or 'layer_fid' in result.columns or len(result.columns) > 0

def test_sqrt_iswap_xeb_options_s2_4():
    """Test SqrtISwapXEBOptions factory function."""
    options = SqrtISwapXEBOptions()
    assert isinstance(options, XEBPhasedFSimCharacterizationOptions)
    assert options.characterize_theta is True

def test_sqrt_iswap_xeb_options_get_parameterized_gate_s2_5():
    """Test that SqrtISwapXEBOptions returns correct parameterized gate."""
    options = SqrtISwapXEBOptions()
    gate = options.get_parameterized_gate()
    assert isinstance(gate, cirq.PhasedFSimGate)
    assert isinstance(gate.theta, sympy.Symbol)

def test_phased_fsim_angles_from_gate_identity_s2_6():
    """Test extracting angles from identity gate."""
    gate = cirq.IdentityGate(2)
    angles = phased_fsim_angles_from_gate(gate)
    assert isinstance(angles, dict)
    np.testing.assert_allclose(float(angles['theta_default']), 0.0, atol=1e-10)

# === Segment 3 ===
import numpy as np
import pandas as pd
import pytest
import sympy
import cirq
from cirq.experiments.xeb_fitting import THETA_SYMBOL, ZETA_SYMBOL, CHI_SYMBOL, GAMMA_SYMBOL, PHI_SYMBOL, XEBPhasedFSimCharacterizationOptions, XEBCharacterizationResult, SqrtISwapXEBOptions, parameterize_circuit, phased_fsim_angles_from_gate, exponential_decay, fit_exponential_decays, before_and_after_characterization, benchmark_2q_xeb_fidelities, characterize_phased_fsim_parameters_with_xeb, characterize_phased_fsim_parameters_with_xeb_by_pair, _fit_exponential_decay, _try_defaults_from_unitary
from cirq.experiments.xeb_simulation import simulate_2q_xeb_circuits

def _make_sampled_df_s3(q0=cirq.LineQubit(0), q1=cirq.LineQubit(1), cycle_depths=(1, 2), n_samples=5, seed=42):
    rng = np.random.default_rng(seed)
    rows = []
    for cd in cycle_depths:
        for _ in range(n_samples):
            sampled_probs = rng.random(4)
            sampled_probs /= sampled_probs.sum()
            rows.append({'cycle_depth': cd, 'pair': (q0, q1), 'sampled_probs': sampled_probs})
    return pd.DataFrame(rows).set_index(['cycle_depth', 'pair'])

def _make_simple_circuits_s3(q0, q1, cycle_depths):
    """Create simple 2q circuits with ISwapPowGate for XEB benchmarking."""
    circuits = []
    for cd in cycle_depths:
        ops_list = []
        for _ in range(cd):
            ops_list.append(cirq.ISWAP.on(q0, q1))
        circuit = cirq.Circuit(ops_list)
        circuits.append(circuit)
    return circuits

def test_benchmark_2q_xeb_fidelities_empty_cycle_depths_raises_s3_1():
    """Test that empty cycle_depths raises ValueError."""
    q0, q1 = cirq.LineQubit.range(2)
    cycle_depths = [1, 2]
    sampled_df = _make_sampled_df_s3(q0, q1, cycle_depths=cycle_depths)
    circuits = _make_simple_circuits_s3(q0, q1, cycle_depths)
    with pytest.raises(ValueError, match='non-empty'):
        benchmark_2q_xeb_fidelities(sampled_df, circuits, cycle_depths=[])

def test_benchmark_2q_xeb_fidelities_invalid_cycle_depths_raises_s3_2():
    """Test that cycle_depths not in sampled_df raises ValueError."""
    q0, q1 = cirq.LineQubit.range(2)
    cycle_depths = [1, 2]
    sampled_df = _make_sampled_df_s3(q0, q1, cycle_depths=cycle_depths)
    circuits = _make_simple_circuits_s3(q0, q1, cycle_depths)
    with pytest.raises(ValueError, match='not available'):
        benchmark_2q_xeb_fidelities(sampled_df, circuits, cycle_depths=[1, 5])

def test_xeb_options_defaults_set_false_s3_3():
    """Test that defaults_set returns False when no defaults are set."""
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=True, characterize_gamma=True, characterize_phi=True)
    assert options.defaults_set() is False

def test_xeb_options_with_defaults_from_gate_s3_4():
    """Test with_defaults_from_gate populates defaults."""
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=True, characterize_gamma=True, characterize_phi=True)
    gate = cirq.ISWAP ** 0.5
    new_options = options.with_defaults_from_gate(gate)
    assert new_options.defaults_set() is True
    assert new_options.theta_default is not None

def test_xeb_options_get_parameterized_gate_s3_5():
    """Test that get_parameterized_gate returns a PhasedFSimGate with sympy symbols."""
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=True, characterize_gamma=True, characterize_phi=True)
    gate = options.get_parameterized_gate()
    assert isinstance(gate, cirq.PhasedFSimGate)
    assert isinstance(gate.theta, sympy.Symbol)
    assert isinstance(gate.zeta, sympy.Symbol)
    assert isinstance(gate.chi, sympy.Symbol)
    assert isinstance(gate.gamma, sympy.Symbol)
    assert isinstance(gate.phi, sympy.Symbol)

def test_xeb_options_should_parameterize_s3_6():
    """Test should_parameterize for matching and non-matching operations."""
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=True, characterize_gamma=True, characterize_phi=True)
    q0, q1 = cirq.LineQubit.range(2)
    op_iswap = cirq.ISWAP.on(q0, q1)
    assert options.should_parameterize(op_iswap) is True
    op_x = cirq.X.on(q0)
    assert options.should_parameterize(op_x) is False

def test_fit_exponential_decays_multiple_pairs_s3_7():
    """Test fitting with multiple qubit pairs."""
    q0, q1, q2, q3 = cirq.LineQubit.range(4)
    cycle_depths = np.array([1, 2, 3, 4])
    rows = []
    for cd in cycle_depths:
        fid1 = 0.5 * 0.97 ** cd + 0.5
        fid2 = 0.5 * 0.95 ** cd + 0.5
        rows.append({'cycle_depth': cd, 'fidelity': fid1, 'pair': (q0, q1)})
        rows.append({'cycle_depth': cd, 'fidelity': fid2, 'pair': (q2, q3)})
    fidelities_df = pd.DataFrame(rows)
    result = fit_exponential_decays(fidelities_df)
    assert isinstance(result, pd.DataFrame)
    assert len(result) >= 1

def test_phased_fsim_angles_from_gate_identity_s3_8():
    """Test extracting angles from identity gate."""
    gate = cirq.IdentityGate(2)
    angles = phased_fsim_angles_from_gate(gate)
    theta_val = float(angles['theta_default'])
    assert np.isclose(theta_val, 0.0, atol=1e-10)

def test_parameterize_circuit_basic_s3_9():
    """Test that parameterize_circuit replaces gates with parameterized versions."""
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit([cirq.ISWAP.on(q0, q1)])
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=True, characterize_gamma=True, characterize_phi=True)
    param_circuit = parameterize_circuit(circuit, options)
    has_symbol = False
    for op in param_circuit.all_operations():
        if isinstance(op.gate, cirq.PhasedFSimGate):
            if isinstance(op.gate.theta, sympy.Symbol):
                has_symbol = True
    assert has_symbol

def test_parameterize_circuit_no_matching_gates_s3_10():
    """Test parameterize_circuit when no gates match."""
    q0 = cirq.LineQubit(0)
    circuit = cirq.Circuit([cirq.X.on(q0)])
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=True, characterize_gamma=True, characterize_phi=True)
    param_circuit = parameterize_circuit(circuit, options)
    assert len(list(param_circuit.all_operations())) == 1
    assert isinstance(list(param_circuit.all_operations())[0].gate, cirq.XPowGate)
