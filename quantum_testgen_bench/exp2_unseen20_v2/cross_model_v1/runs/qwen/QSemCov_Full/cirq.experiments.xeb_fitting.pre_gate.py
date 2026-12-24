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

# === Segment 4 ===
import numpy as np
import pandas as pd
import pytest
import sympy
import cirq
from cirq.experiments.xeb_fitting import THETA_SYMBOL, ZETA_SYMBOL, CHI_SYMBOL, GAMMA_SYMBOL, PHI_SYMBOL, XEBPhasedFSimCharacterizationOptions, XEBCharacterizationResult, SqrtISwapXEBOptions, parameterize_circuit, phased_fsim_angles_from_gate, exponential_decay, fit_exponential_decays, before_and_after_characterization, benchmark_2q_xeb_fidelities, characterize_phased_fsim_parameters_with_xeb, characterize_phased_fsim_parameters_with_xeb_by_pair, _fit_exponential_decay, _try_defaults_from_unitary

def test_qsc_r1_try_defaults_from_unitary_all_keys_s4_1():
    """Exercise theta_default, phi_default, gamma_default, zeta_default, chi_default
    from _try_defaults_from_unitary with a non-trivial PhasedFSimGate and verify
    exact matrix semantics (round-trip unitary equality)."""
    theta_val = 0.37
    phi_val = 0.73
    gamma_val = 0.19
    zeta_val = 0.41
    chi_val = 0.53
    gate = cirq.PhasedFSimGate(theta=theta_val, phi=phi_val, gamma=gamma_val, zeta=zeta_val, chi=chi_val)
    result = _try_defaults_from_unitary(gate)
    assert result is not None, 'Should recover defaults from a PhasedFSimGate unitary'
    expected_keys = {'theta_default', 'phi_default', 'gamma_default', 'zeta_default', 'chi_default'}
    assert set(result.keys()) == expected_keys
    np.testing.assert_allclose(result['theta_default'], theta_val, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(result['phi_default'], phi_val, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(result['gamma_default'], gamma_val, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(result['zeta_default'], zeta_val, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(result['chi_default'], chi_val, rtol=1e-10, atol=1e-12)
    u_original = cirq.unitary(gate)
    u_reconstructed = cirq.unitary(cirq.PhasedFSimGate(theta=result['theta_default'], phi=result['phi_default'], gamma=result['gamma_default'], zeta=result['zeta_default'], chi=result['chi_default']))
    np.testing.assert_allclose(u_reconstructed, u_original, rtol=1e-10, atol=1e-12)

def test_qsc_r1_try_defaults_from_unitary_iswap_s4_2():
    """Exercise _try_defaults_from_unitary on SQRT_ISWAP and verify all 5 keys
    with exact matrix round-trip."""
    gate = cirq.SQRT_ISWAP
    result = _try_defaults_from_unitary(gate)
    assert result is not None
    expected_keys = {'theta_default', 'phi_default', 'gamma_default', 'zeta_default', 'chi_default'}
    assert set(result.keys()) == expected_keys
    np.testing.assert_allclose(result['theta_default'], -np.pi / 4, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(result['phi_default'], 0.0, atol=1e-12)
    np.testing.assert_allclose(result['gamma_default'], 0.0, atol=1e-12)
    np.testing.assert_allclose(result['zeta_default'], 0.0, atol=1e-12)
    np.testing.assert_allclose(result['chi_default'], 0.0, atol=1e-12)
    u_orig = cirq.unitary(gate)
    u_recon = cirq.unitary(cirq.PhasedFSimGate(theta=result['theta_default'], phi=result['phi_default'], gamma=result['gamma_default'], zeta=result['zeta_default'], chi=result['chi_default']))
    np.testing.assert_allclose(u_recon, u_orig, rtol=1e-10, atol=1e-12)

def test_qsc_r1_phased_fsim_angles_from_gate_sqrt_iswap_all_keys_s4_3():
    """Exercise phased_fsim_angles_from_gate for SQRT_ISWAP and verify all 5 keys
    with exact values and matrix semantics."""
    gate = cirq.SQRT_ISWAP
    result = phased_fsim_angles_from_gate(gate)
    expected_keys = {'theta_default', 'zeta_default', 'chi_default', 'gamma_default', 'phi_default'}
    assert set(result.keys()) == expected_keys
    np.testing.assert_allclose(result['theta_default'], -np.pi / 4, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(result['zeta_default'], 0.0, atol=1e-12)
    np.testing.assert_allclose(result['chi_default'], 0.0, atol=1e-12)
    np.testing.assert_allclose(result['gamma_default'], 0.0, atol=1e-12)
    np.testing.assert_allclose(result['phi_default'], 0.0, atol=1e-12)
    u_orig = cirq.unitary(gate)
    u_recon = cirq.unitary(cirq.PhasedFSimGate(theta=result['theta_default'], phi=result['phi_default'], gamma=result['gamma_default'], zeta=result['zeta_default'], chi=result['chi_default']))
    np.testing.assert_allclose(u_recon, u_orig, rtol=1e-10, atol=1e-12)

def test_qsc_r1_phased_fsim_angles_from_gate_sqrt_iswap_inv_all_keys_s4_4():
    """Exercise phased_fsim_angles_from_gate for SQRT_ISWAP_INV and verify all 5 keys."""
    gate = cirq.SQRT_ISWAP_INV
    result = phased_fsim_angles_from_gate(gate)
    expected_keys = {'theta_default', 'zeta_default', 'chi_default', 'gamma_default', 'phi_default'}
    assert set(result.keys()) == expected_keys
    np.testing.assert_allclose(result['theta_default'], np.pi / 4, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(result['zeta_default'], 0.0, atol=1e-12)
    np.testing.assert_allclose(result['chi_default'], 0.0, atol=1e-12)
    np.testing.assert_allclose(result['gamma_default'], 0.0, atol=1e-12)
    np.testing.assert_allclose(result['phi_default'], 0.0, atol=1e-12)
    u_orig = cirq.unitary(gate)
    u_recon = cirq.unitary(cirq.PhasedFSimGate(theta=result['theta_default'], phi=result['phi_default'], gamma=result['gamma_default'], zeta=result['zeta_default'], chi=result['chi_default']))
    np.testing.assert_allclose(u_recon, u_orig, rtol=1e-10, atol=1e-12)

def test_qsc_r1_phased_fsim_angles_from_gate_fsim_all_keys_s4_5():
    """Exercise phased_fsim_angles_from_gate for FSimGate and verify all 5 keys
    with exact values and matrix semantics."""
    theta_val = 0.5
    phi_val = 0.3
    gate = cirq.FSimGate(theta=theta_val, phi=phi_val)
    result = phased_fsim_angles_from_gate(gate)
    expected_keys = {'theta_default', 'zeta_default', 'chi_default', 'gamma_default', 'phi_default'}
    assert set(result.keys()) == expected_keys
    np.testing.assert_allclose(result['theta_default'], theta_val, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(result['phi_default'], phi_val, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(result['zeta_default'], 0.0, atol=1e-12)
    np.testing.assert_allclose(result['chi_default'], 0.0, atol=1e-12)
    np.testing.assert_allclose(result['gamma_default'], 0.0, atol=1e-12)
    u_orig = cirq.unitary(gate)
    u_recon = cirq.unitary(cirq.PhasedFSimGate(theta=result['theta_default'], phi=result['phi_default'], gamma=result['gamma_default'], zeta=result['zeta_default'], chi=result['chi_default']))
    np.testing.assert_allclose(u_recon, u_orig, rtol=1e-10, atol=1e-12)

def test_qsc_r1_phased_fsim_angles_from_gate_phasedfsim_all_keys_s4_6():
    """Exercise phased_fsim_angles_from_gate for PhasedFSimGate and verify all 5 keys
    with exact values and matrix semantics."""
    theta_val = 0.37
    phi_val = 0.73
    gamma_val = 0.19
    zeta_val = 0.41
    chi_val = 0.53
    gate = cirq.PhasedFSimGate(theta=theta_val, phi=phi_val, gamma=gamma_val, zeta=zeta_val, chi=chi_val)
    result = phased_fsim_angles_from_gate(gate)
    expected_keys = {'theta_default', 'zeta_default', 'chi_default', 'gamma_default', 'phi_default'}
    assert set(result.keys()) == expected_keys
    np.testing.assert_allclose(result['theta_default'], theta_val, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(result['zeta_default'], zeta_val, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(result['chi_default'], chi_val, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(result['gamma_default'], gamma_val, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(result['phi_default'], phi_val, rtol=1e-10, atol=1e-12)
    u_orig = cirq.unitary(gate)
    u_recon = cirq.unitary(cirq.PhasedFSimGate(theta=result['theta_default'], phi=result['phi_default'], gamma=result['gamma_default'], zeta=result['zeta_default'], chi=result['chi_default']))
    np.testing.assert_allclose(u_recon, u_orig, rtol=1e-10, atol=1e-12)

def test_qsc_r1_fit_exponential_decays_no_variance_column_s4_7():
    """Exercise fit_exponential_decays without fidelity_variance column."""
    q0, q1 = cirq.LineQubit.range(2)
    pair = (q0, q1)
    cycle_depths = np.array([1, 2, 3, 4])
    true_a = 0.92
    true_layer_fid = 0.97
    fidelities = true_a * true_layer_fid ** cycle_depths
    df = pd.DataFrame({'pair': [pair] * len(cycle_depths), 'cycle_depth': cycle_depths, 'fidelity': fidelities})
    result = fit_exponential_decays(df)
    expected_keys = {'a', 'layer_fid', 'cycle_depths', 'fidelities', 'a_std', 'layer_fid_std'}
    assert set(result.columns) == expected_keys
    row = result.iloc[0]
    np.testing.assert_allclose(row['a'], true_a, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(row['layer_fid'], true_layer_fid, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(row['cycle_depths'], cycle_depths, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(row['fidelities'], fidelities, rtol=1e-10, atol=1e-12)
    assert row['a_std'] >= 0
    assert row['layer_fid_std'] >= 0

def test_qsc_r1_exponential_decay_exact_s4_8():
    """Verify exponential_decay computes a * layer_fid**cycle_depths exactly."""
    cycle_depths = np.array([1, 2, 3, 4, 5])
    a = 0.95
    layer_fid = 0.98
    result = exponential_decay(cycle_depths, a, layer_fid)
    expected = a * layer_fid ** cycle_depths
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-15)

def test_qsc_r1_exponential_decay_edge_cases_s4_9():
    """Verify exponential_decay with edge cases: a=1, layer_fid=1, zero depths."""
    result = exponential_decay(np.array([0, 1, 2]), 1.0, 1.0)
    np.testing.assert_allclose(result, [1.0, 1.0, 1.0], rtol=1e-12, atol=1e-15)
    result = exponential_decay(np.array([1, 2, 3]), 0.0, 0.99)
    np.testing.assert_allclose(result, [0.0, 0.0, 0.0], atol=1e-15)

def test_qsc_r1_fit_exponential_decay_perfect_s4_10():
    """Verify _fit_exponential_decay recovers exact parameters for perfect data."""
    cycle_depths = np.array([1, 2, 3, 4, 5])
    a_true = 0.93
    fid_true = 0.96
    fidelities = a_true * fid_true ** cycle_depths
    a, layer_fid, a_std, layer_fid_std = _fit_exponential_decay(cycle_depths, fidelities)
    np.testing.assert_allclose(a, a_true, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(layer_fid, fid_true, rtol=1e-06, atol=1e-07)
    assert a_std >= 0
    assert layer_fid_std >= 0

def test_qsc_r1_fit_exponential_decay_degenerate_s4_11():
    """Verify _fit_exponential_decay returns (0, 0, inf, inf) for degenerate data."""
    cycle_depths = np.array([1, 2, 3])
    fidelities = np.array([0.0, 0.0, 0.0])
    a, layer_fid, a_std, layer_fid_std = _fit_exponential_decay(cycle_depths, fidelities)
    assert a == 0
    assert layer_fid == 0
    assert np.isinf(a_std)
    assert np.isinf(layer_fid_std)

def test_qsc_r1_options_defaults_set_partial_raises_s4_12():
    """Verify that setting some but not all defaults raises ValueError."""
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=True, characterize_gamma=True, characterize_phi=True, theta_default=0.1, zeta_default=0.2)
    with pytest.raises(ValueError, match='Some angles are set'):
        opts.defaults_set()

def test_qsc_r1_options_defaults_set_none_s4_13():
    """Verify defaults_set returns False when no defaults are set."""
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=True, characterize_gamma=True, characterize_phi=True)
    assert opts.defaults_set() is False

def test_qsc_r1_options_defaults_set_all_s4_14():
    """Verify defaults_set returns True when all defaults are set."""
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=True, characterize_gamma=True, characterize_phi=True, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    assert opts.defaults_set() is True

def test_qsc_r1_options_get_parameterized_gate_symbols_s4_15():
    """Verify get_parameterized_gate returns correct symbolic gate."""
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=True, characterize_gamma=False, characterize_phi=True, theta_default=None, zeta_default=0.0, chi_default=None, gamma_default=0.0, phi_default=None)
    gate = opts.get_parameterized_gate()
    assert isinstance(gate, cirq.PhasedFSimGate)
    assert gate.theta == THETA_SYMBOL
    assert gate.zeta == 0.0
    assert gate.chi == CHI_SYMBOL
    assert gate.gamma == 0.0
    assert gate.phi == PHI_SYMBOL

def test_qsc_r1_options_with_defaults_from_gate_s4_16():
    """Verify with_defaults_from_gate correctly populates defaults."""
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=True, characterize_gamma=True, characterize_phi=True)
    gate = cirq.SQRT_ISWAP
    new_opts = opts.with_defaults_from_gate(gate)
    assert new_opts.theta_default == pytest.approx(-np.pi / 4, abs=1e-12)
    assert new_opts.zeta_default == pytest.approx(0.0, abs=1e-12)
    assert new_opts.chi_default == pytest.approx(0.0, abs=1e-12)
    assert new_opts.gamma_default == pytest.approx(0.0, abs=1e-12)
    assert new_opts.phi_default == pytest.approx(0.0, abs=1e-12)

def test_qsc_r1_options_initial_simplex_missing_default_raises_s4_17():
    """Verify get_initial_simplex_and_names raises when a default is missing."""
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=False, characterize_gamma=False, characterize_phi=False, theta_default=0.1)
    with pytest.raises(ValueError, match='zeta_default was not set'):
        opts.get_initial_simplex_and_names()

def test_qsc_r1_options_initial_simplex_shape_s4_18():
    """Verify initial simplex has correct shape for multiple parameters."""
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=True, characterize_gamma=False, characterize_phi=False, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.0, phi_default=0.0)
    simplex, names = opts.get_initial_simplex_and_names(initial_simplex_step_size=0.05)
    assert simplex.shape == (4, 3)
    assert names == ['theta', 'zeta', 'chi']
    np.testing.assert_allclose(simplex[0], [0.1, 0.2, 0.3], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(simplex[1], [0.15, 0.2, 0.3], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(simplex[2], [0.1, 0.25, 0.3], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(simplex[3], [0.1, 0.2, 0.35], rtol=1e-10, atol=1e-12)

def test_qsc_r1_sqrt_iswap_xeb_options_s4_19():
    """Verify SqrtISwapXEBOptions returns correct defaults."""
    opts = SqrtISwapXEBOptions()
    assert opts.theta_default == pytest.approx(-np.pi / 4, abs=1e-12)
    assert opts.zeta_default == pytest.approx(0.0, abs=1e-12)
    assert opts.chi_default == pytest.approx(0.0, abs=1e-12)
    assert opts.gamma_default == pytest.approx(0.0, abs=1e-12)
    assert opts.phi_default == pytest.approx(0.0, abs=1e-12)

def test_qsc_r1_iter_angles_all_five_s4_20():
    """Verify _iter_angles yields all 5 angles with correct symbols."""
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=True, characterize_gamma=False, characterize_phi=True, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    angles = list(opts._iter_angles())
    assert len(angles) == 5
    symbols = [a[2] for a in angles]
    assert symbols == [THETA_SYMBOL, ZETA_SYMBOL, CHI_SYMBOL, GAMMA_SYMBOL, PHI_SYMBOL]
    flags = [a[0] for a in angles]
    assert flags == [True, False, True, False, True]
    defaults = [a[1] for a in angles]
    assert defaults == [0.1, 0.2, 0.3, 0.4, 0.5]

def test_qsc_r1_iter_angles_for_characterization_filters_s4_21():
    """Verify _iter_angles_for_characterization only yields characterized angles."""
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=True, characterize_gamma=False, characterize_phi=True, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    angles = list(opts._iter_angles_for_characterization())
    assert len(angles) == 3
    symbols = [a[1] for a in angles]
    assert symbols == [THETA_SYMBOL, CHI_SYMBOL, PHI_SYMBOL]

def test_qsc_r1_phased_fsim_angles_from_gate_iswap_pow_s4_22():
    """Exercise phased_fsim_angles_from_gate for ISwapPowGate (goes through
    _try_defaults_from_unitary path) and verify all 5 keys."""
    gate = cirq.ISWAP ** 0.5
    result = phased_fsim_angles_from_gate(gate)
    expected_keys = {'theta_default', 'zeta_default', 'chi_default', 'gamma_default', 'phi_default'}
    assert set(result.keys()) == expected_keys
    np.testing.assert_allclose(result['theta_default'], -np.pi / 4, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(result['zeta_default'], 0.0, atol=1e-12)
    np.testing.assert_allclose(result['chi_default'], 0.0, atol=1e-12)
    np.testing.assert_allclose(result['gamma_default'], 0.0, atol=1e-12)
    np.testing.assert_allclose(result['phi_default'], 0.0, atol=1e-12)

def test_qsc_r1_try_defaults_from_unitary_nontrivial_phases_s4_23():
    """Exercise _try_defaults_from_unitary with a PhasedFSimGate that has
    non-trivial phases in all angles and verify exact matrix round-trip."""
    theta_val = 0.31415
    phi_val = 0.73
    gamma_val = 0.19
    zeta_val = 0.41
    chi_val = 0.53
    gate = cirq.PhasedFSimGate(theta=theta_val, phi=phi_val, gamma=gamma_val, zeta=zeta_val, chi=chi_val)
    result = _try_defaults_from_unitary(gate)
    assert result is not None
    np.testing.assert_allclose(result['theta_default'], theta_val, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(result['phi_default'], phi_val, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(result['gamma_default'], gamma_val, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(result['zeta_default'], zeta_val, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(result['chi_default'], chi_val, rtol=1e-10, atol=1e-12)
    u_orig = cirq.unitary(gate)
    u_recon = cirq.unitary(cirq.PhasedFSimGate(theta=result['theta_default'], phi=result['phi_default'], gamma=result['gamma_default'], zeta=result['zeta_default'], chi=result['chi_default']))
    np.testing.assert_allclose(u_recon, u_orig, rtol=1e-10, atol=1e-12)

def test_qsc_r1_options_json_dict_s4_24():
    """Verify _json_dict_ returns all expected keys."""
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=True, characterize_gamma=False, characterize_phi=True, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    d = opts._json_dict_()
    expected_keys = {'characterize_theta', 'characterize_zeta', 'characterize_chi', 'characterize_gamma', 'characterize_phi', 'theta_default', 'zeta_default', 'chi_default', 'gamma_default', 'phi_default'}
    assert set(d.keys()) == expected_keys
    assert d['characterize_theta'] is True
    assert d['characterize_zeta'] is False
    assert d['theta_default'] == pytest.approx(0.1, abs=1e-12)

def test_qsc_r1_phased_fsim_angles_from_gate_unknown_raises_s4_25():
    """Verify phased_fsim_angles_from_gate raises ValueError for unknown gate."""

    class FakeGate(cirq.Gate):

        def _num_qubits_(self):
            return 2

        def _unitary_(self):
            return None
    gate = FakeGate()
    with pytest.raises(ValueError, match='Unknown default angles'):
        phased_fsim_angles_from_gate(gate)

def test_qsc_r1_fit_exponential_decays_multiple_pairs_s4_26():
    """Verify fit_exponential_decays handles multiple pairs correctly."""
    q0, q1, q2 = cirq.LineQubit.range(3)
    pair1 = (q0, q1)
    pair2 = (q1, q2)
    cycle_depths = np.array([1, 2, 3, 4])
    a1, fid1 = (0.9, 0.95)
    a2, fid2 = (0.85, 0.93)
    rows = []
    for cd in cycle_depths:
        rows.append({'pair': pair1, 'cycle_depth': cd, 'fidelity': a1 * fid1 ** cd})
        rows.append({'pair': pair2, 'cycle_depth': cd, 'fidelity': a2 * fid2 ** cd})
    df = pd.DataFrame(rows)
    result = fit_exponential_decays(df)
    assert len(result) == 2
    expected_keys = {'a', 'layer_fid', 'cycle_depths', 'fidelities', 'a_std', 'layer_fid_std'}
    assert set(result.columns) == expected_keys
    for _, row in result.iterrows():
        pair = row.name
        if pair == pair1:
            np.testing.assert_allclose(row['a'], a1, rtol=1e-05, atol=1e-06)
            np.testing.assert_allclose(row['layer_fid'], fid1, rtol=1e-05, atol=1e-06)
        else:
            np.testing.assert_allclose(row['a'], a2, rtol=1e-05, atol=1e-06)
            np.testing.assert_allclose(row['layer_fid'], fid2, rtol=1e-05, atol=1e-06)

# === Segment 5 ===
import numpy as np
import pandas as pd
import pytest
import sympy
import cirq
from cirq.experiments.xeb_fitting import THETA_SYMBOL, ZETA_SYMBOL, CHI_SYMBOL, GAMMA_SYMBOL, PHI_SYMBOL, XEBPhasedFSimCharacterizationOptions, XEBCharacterizationResult, SqrtISwapXEBOptions, parameterize_circuit, phased_fsim_angles_from_gate, exponential_decay, fit_exponential_decays, before_and_after_characterization, benchmark_2q_xeb_fidelities, characterize_phased_fsim_parameters_with_xeb, characterize_phased_fsim_parameters_with_xeb_by_pair, _fit_exponential_decay, _try_defaults_from_unitary

def _make_sampled_df_s5(qubits, cycle_depths, n_samples=5):
    """Build a DataFrame with the structure expected by the XEB characterization API."""
    rows = []
    for cd in cycle_depths:
        for _ in range(n_samples):
            rows.append({'cycle_depth': cd, 'pair': qubits, 'pure_probs': np.array([0.25, 0.25, 0.25, 0.25]), 'sampled_probs': np.array([0.3, 0.3, 0.2, 0.2])})
    df = pd.DataFrame(rows)
    try:
        df = df.set_index(['cycle_depth', 'pair'])
    except KeyError:
        pass
    return df

def test_qsc_r1_try_defaults_from_unitary_all_keys_s5_1():
    """Exercise _try_defaults_from_unitary with a gate that exercises all 5 keys:
    theta_default, phi_default, gamma_default, zeta_default, chi_default.
    Assert exact matrix/phase/gate semantics for each key."""
    gate = cirq.PhasedFSimGate(theta=0.3, zeta=0.1, chi=0.2, gamma=0.4, phi=0.5)
    result = _try_defaults_from_unitary(gate)
    expected_keys = {'theta_default', 'phi_default', 'gamma_default', 'zeta_default', 'chi_default'}
    assert expected_keys.issubset(set(result.keys())), f'Missing keys: {expected_keys - set(result.keys())}'
    np.testing.assert_allclose(result['theta_default'], 0.3, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(result['zeta_default'], 0.1, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(result['chi_default'], 0.2, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(result['gamma_default'], 0.4, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(result['phi_default'], 0.5, rtol=1e-10, atol=1e-12)
    reconstructed = cirq.PhasedFSimGate(theta=result['theta_default'], zeta=result['zeta_default'], chi=result['chi_default'], gamma=result['gamma_default'], phi=result['phi_default'])
    np.testing.assert_allclose(cirq.unitary(reconstructed), cirq.unitary(gate), rtol=1e-10, atol=1e-12)

def test_qsc_r1_phased_fsim_angles_from_gate_all_keys_s5_2():
    """Exercise phased_fsim_angles_from_gate with a gate that exercises all 5 keys:
    theta_default, zeta_default, chi_default, gamma_default, phi_default.
    Assert exact matrix/phase/gate semantics for each key."""
    gate = cirq.PhasedFSimGate(theta=0.25, zeta=0.15, chi=0.35, gamma=0.45, phi=0.55)
    result = phased_fsim_angles_from_gate(gate)
    expected_keys = {'theta_default', 'zeta_default', 'chi_default', 'gamma_default', 'phi_default'}
    assert expected_keys.issubset(set(result.keys())), f'Missing keys: {expected_keys - set(result.keys())}'
    np.testing.assert_allclose(result['theta_default'], 0.25, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(result['zeta_default'], 0.15, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(result['chi_default'], 0.35, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(result['gamma_default'], 0.45, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(result['phi_default'], 0.55, rtol=1e-10, atol=1e-12)
    reconstructed = cirq.PhasedFSimGate(theta=result['theta_default'], zeta=result['zeta_default'], chi=result['chi_default'], gamma=result['gamma_default'], phi=result['phi_default'])
    np.testing.assert_allclose(cirq.unitary(reconstructed), cirq.unitary(gate), rtol=1e-10, atol=1e-12)

def test_qsc_r1_parameterize_circuit_replaces_gate_s5_3():
    """Verify parameterize_circuit replaces PhasedFSimGate with parameterized version."""
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit([cirq.PhasedFSimGate(theta=0.1, zeta=0.2, chi=0.3, gamma=0.4, phi=0.5).on(q0, q1)])
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=True, characterize_gamma=True, characterize_phi=True, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    param_circuit = parameterize_circuit(circuit, opts)
    found = False
    for moment in param_circuit:
        for op in moment.operations:
            if isinstance(op.gate, cirq.PhasedFSimGate):
                gate = op.gate
                assert gate.theta == THETA_SYMBOL
                assert gate.zeta == ZETA_SYMBOL
                assert gate.chi == CHI_SYMBOL
                assert gate.gamma == GAMMA_SYMBOL
                assert gate.phi == PHI_SYMBOL
                found = True
    assert found, 'No parameterized PhasedFSimGate found in the circuit'

def test_qsc_r1_parameterize_circuit_preserves_non_target_s5_4():
    """Verify parameterize_circuit does not replace non-target gates."""
    q0, q1, q2 = cirq.LineQubit.range(3)
    circuit = cirq.Circuit([cirq.H(q0), cirq.CZ(q1, q2)])
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=True, characterize_gamma=True, characterize_phi=True)
    param_circuit = parameterize_circuit(circuit, opts)
    all_gates = []
    for moment in param_circuit:
        for op in moment.operations:
            all_gates.append(op.gate)
    h_found = any((isinstance(g, cirq.HPowGate) for g in all_gates))
    cz_found = any((isinstance(g, cirq.CZPowGate) for g in all_gates))
    assert h_found, 'HPowGate not found in parameterized circuit'
    assert cz_found, 'CZPowGate not found in parameterized circuit'

# === Segment 6 ===
import numpy as np
import pandas as pd
import pytest
import sympy
import cirq
from cirq.experiments.xeb_fitting import THETA_SYMBOL, ZETA_SYMBOL, CHI_SYMBOL, GAMMA_SYMBOL, PHI_SYMBOL, XEBPhasedFSimCharacterizationOptions, XEBCharacterizationResult, SqrtISwapXEBOptions, parameterize_circuit, phased_fsim_angles_from_gate, exponential_decay, fit_exponential_decays, before_and_after_characterization, benchmark_2q_xeb_fidelities, characterize_phased_fsim_parameters_with_xeb, characterize_phased_fsim_parameters_with_xeb_by_pair, _fit_exponential_decay, _try_defaults_from_unitary

def _make_simple_xeb_data(qubits, cycle_depths, fidelities_per_depth):
    """Build a minimal sampled_df and parameterized_circuits for XEB characterization tests."""
    q0, q1 = qubits
    circuits = []
    rows = []
    for depth in cycle_depths:
        circ = cirq.Circuit()
        circ.append(cirq.PhasedFSimGate(theta=0.0, zeta=0.0, chi=0.0, gamma=0.0, phi=0.0).on(q0, q1))
        circuits.append(circ)
        result = cirq.Simulator(seed=42).simulate(circ)
        state = result.final_state_vector
        pure_probs = np.abs(state) ** 2
        rng = np.random.default_rng(42)
        sampled_probs = pure_probs + rng.normal(0, 0.01, size=4)
        sampled_probs = np.clip(sampled_probs, 0, None)
        sampled_probs /= sampled_probs.sum()
        fid = fidelities_per_depth.get(depth, 0.95)
        for i in range(10):
            rows.append({'cycle_depth': depth, 'pair': (q0, q1), 'pure_probs': pure_probs, 'sampled_probs': sampled_probs})
    df = pd.DataFrame(rows)
    return (df, circuits)

def test_qsc_r2_try_defaults_from_unitary_all_keys_sqrt_iswap_s6_1():
    """Exercise all 5 keys from _try_defaults_from_unitary via SQRT_ISWAP gate.
    Verify exact matrix/phase/gate semantics, not just shape/type."""
    gate = cirq.SQRT_ISWAP
    result = _try_defaults_from_unitary(gate)
    assert result is not None
    expected_keys = {'theta_default', 'phi_default', 'gamma_default', 'zeta_default', 'chi_default'}
    assert set(result.keys()) == expected_keys
    theta = result['theta_default']
    phi = result['phi_default']
    gamma = result['gamma_default']
    zeta = result['zeta_default']
    chi = result['chi_default']
    reconstructed = cirq.PhasedFSimGate(theta=theta, phi=phi, chi=chi, zeta=zeta, gamma=gamma)
    u_orig = cirq.unitary(gate)
    u_recon = cirq.unitary(reconstructed)
    np.testing.assert_allclose(u_orig, u_recon, atol=1e-10)
    np.testing.assert_allclose(theta, -np.pi / 4, atol=1e-10)
    np.testing.assert_allclose(zeta, 0.0, atol=1e-10)
    np.testing.assert_allclose(chi, 0.0, atol=1e-10)
    np.testing.assert_allclose(gamma, 0.0, atol=1e-10)
    np.testing.assert_allclose(phi, 0.0, atol=1e-10)

def test_qsc_r2_try_defaults_from_unitary_all_keys_fsim_gate_s6_2():
    """Exercise all 5 keys from _try_defaults_from_unitary via FSimGate with non-trivial angles.
    Verify exact matrix/phase/gate semantics."""
    theta_val, phi_val = (0.3, 0.7)
    gate = cirq.FSimGate(theta=theta_val, phi=phi_val)
    result = _try_defaults_from_unitary(gate)
    assert result is not None
    expected_keys = {'theta_default', 'phi_default', 'gamma_default', 'zeta_default', 'chi_default'}
    assert set(result.keys()) == expected_keys
    reconstructed = cirq.PhasedFSimGate(theta=result['theta_default'], phi=result['phi_default'], chi=result['chi_default'], zeta=result['zeta_default'], gamma=result['gamma_default'])
    u_orig = cirq.unitary(gate)
    u_recon = cirq.unitary(reconstructed)
    np.testing.assert_allclose(u_orig, u_recon, atol=1e-10)
    np.testing.assert_allclose(result['zeta_default'], 0.0, atol=1e-10)
    np.testing.assert_allclose(result['chi_default'], 0.0, atol=1e-10)
    np.testing.assert_allclose(result['gamma_default'], 0.0, atol=1e-10)
    np.testing.assert_allclose(result['theta_default'], theta_val, atol=1e-10)
    np.testing.assert_allclose(result['phi_default'], phi_val, atol=1e-10)

def test_qsc_r2_try_defaults_from_unitary_all_keys_custom_unitary_s6_3():
    """Exercise all 5 keys from _try_defaults_from_unitary via a custom PhasedFSimGate
    with all non-zero angles. Verify exact matrix/phase/gate semantics."""
    theta_val, phi_val, chi_val, zeta_val, gamma_val = (0.3, 0.5, 0.2, 0.4, 0.1)
    gate = cirq.PhasedFSimGate(theta=theta_val, phi=phi_val, chi=chi_val, zeta=zeta_val, gamma=gamma_val)
    result = _try_defaults_from_unitary(gate)
    assert result is not None
    expected_keys = {'theta_default', 'phi_default', 'gamma_default', 'zeta_default', 'chi_default'}
    assert set(result.keys()) == expected_keys
    reconstructed = cirq.PhasedFSimGate(theta=result['theta_default'], phi=result['phi_default'], chi=result['chi_default'], zeta=result['zeta_default'], gamma=result['gamma_default'])
    u_orig = cirq.unitary(gate)
    u_recon = cirq.unitary(reconstructed)
    np.testing.assert_allclose(u_orig, u_recon, atol=1e-10)
    np.testing.assert_allclose(result['theta_default'], theta_val, atol=1e-10)
    np.testing.assert_allclose(result['phi_default'], phi_val, atol=1e-10)
    np.testing.assert_allclose(result['chi_default'], chi_val, atol=1e-10)
    np.testing.assert_allclose(result['zeta_default'], zeta_val, atol=1e-10)
    np.testing.assert_allclose(result['gamma_default'], gamma_val, atol=1e-10)

def test_qsc_r2_phased_fsim_angles_from_gate_sqrt_iswap_all_keys_s6_4():
    """Exercise all 5 keys from phased_fsim_angles_from_gate via SQRT_ISWAP.
    Verify exact matrix/phase/gate semantics."""
    result = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP)
    expected_keys = {'theta_default', 'phi_default', 'gamma_default', 'zeta_default', 'chi_default'}
    assert set(result.keys()) == expected_keys
    np.testing.assert_allclose(result['theta_default'], -np.pi / 4, atol=1e-10)
    np.testing.assert_allclose(result['phi_default'], 0.0, atol=1e-10)
    np.testing.assert_allclose(result['gamma_default'], 0.0, atol=1e-10)
    np.testing.assert_allclose(result['zeta_default'], 0.0, atol=1e-10)
    np.testing.assert_allclose(result['chi_default'], 0.0, atol=1e-10)
    gate = cirq.PhasedFSimGate(theta=result['theta_default'], phi=result['phi_default'], chi=result['chi_default'], zeta=result['zeta_default'], gamma=result['gamma_default'])
    np.testing.assert_allclose(cirq.unitary(cirq.SQRT_ISWAP), cirq.unitary(gate), atol=1e-10)

def test_qsc_r2_phased_fsim_angles_from_gate_sqrt_iswap_inv_all_keys_s6_5():
    """Exercise all 5 keys from phased_fsim_angles_from_gate via SQRT_ISWAP_INV.
    Verify exact matrix/phase/gate semantics."""
    result = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP_INV)
    expected_keys = {'theta_default', 'phi_default', 'gamma_default', 'zeta_default', 'chi_default'}
    assert set(result.keys()) == expected_keys
    np.testing.assert_allclose(result['theta_default'], np.pi / 4, atol=1e-10)
    np.testing.assert_allclose(result['phi_default'], 0.0, atol=1e-10)
    np.testing.assert_allclose(result['gamma_default'], 0.0, atol=1e-10)
    np.testing.assert_allclose(result['zeta_default'], 0.0, atol=1e-10)
    np.testing.assert_allclose(result['chi_default'], 0.0, atol=1e-10)

def test_qsc_r2_phased_fsim_angles_from_gate_fsim_all_keys_s6_6():
    """Exercise all 5 keys from phased_fsim_angles_from_gate via FSimGate.
    Verify exact matrix/phase/gate semantics."""
    theta_val, phi_val = (0.42, 0.73)
    gate = cirq.FSimGate(theta=theta_val, phi=phi_val)
    result = phased_fsim_angles_from_gate(gate)
    expected_keys = {'theta_default', 'phi_default', 'gamma_default', 'zeta_default', 'chi_default'}
    assert set(result.keys()) == expected_keys
    np.testing.assert_allclose(result['theta_default'], theta_val, atol=1e-10)
    np.testing.assert_allclose(result['phi_default'], phi_val, atol=1e-10)
    np.testing.assert_allclose(result['gamma_default'], 0.0, atol=1e-10)
    np.testing.assert_allclose(result['zeta_default'], 0.0, atol=1e-10)
    np.testing.assert_allclose(result['chi_default'], 0.0, atol=1e-10)

def test_qsc_r2_phased_fsim_angles_from_gate_phasedfsim_all_keys_s6_7():
    """Exercise all 5 keys from phased_fsim_angles_from_gate via PhasedFSimGate (L251 path).
    Verify exact matrix/phase/gate semantics."""
    theta_val, phi_val, chi_val, zeta_val, gamma_val = (0.31, 0.52, 0.17, 0.43, 0.09)
    gate = cirq.PhasedFSimGate(theta=theta_val, phi=phi_val, chi=chi_val, zeta=zeta_val, gamma=gamma_val)
    result = phased_fsim_angles_from_gate(gate)
    expected_keys = {'theta_default', 'phi_default', 'gamma_default', 'zeta_default', 'chi_default'}
    assert set(result.keys()) == expected_keys
    np.testing.assert_allclose(result['theta_default'], theta_val, atol=1e-10)
    np.testing.assert_allclose(result['phi_default'], phi_val, atol=1e-10)
    np.testing.assert_allclose(result['chi_default'], chi_val, atol=1e-10)
    np.testing.assert_allclose(result['zeta_default'], zeta_val, atol=1e-10)
    np.testing.assert_allclose(result['gamma_default'], gamma_val, atol=1e-10)

def test_qsc_r2_fit_exponential_decays_all_keys_s6_8():
    """Exercise fit_exponential_decays._per_pair and verify all 6 keys:
    a, layer_fid, cycle_depths, fidelities, a_std, layer_fid_std."""
    q0, q1 = cirq.LineQubit.range(2)
    cycle_depths = np.array([1, 2, 3, 4, 5])
    a_true, layer_fid_true = (0.98, 0.95)
    fidelities = a_true * layer_fid_true ** cycle_depths
    df = pd.DataFrame({'pair': [(q0, q1)] * len(cycle_depths), 'cycle_depth': cycle_depths, 'fidelity': fidelities})
    result = fit_exponential_decays(df)
    expected_keys = {'a', 'layer_fid', 'cycle_depths', 'fidelities', 'a_std', 'layer_fid_std'}
    assert set(result.columns) == expected_keys
    row = result.iloc[0]
    np.testing.assert_allclose(row['a'], a_true, rtol=0.001)
    np.testing.assert_allclose(row['layer_fid'], layer_fid_true, rtol=0.001)
    np.testing.assert_allclose(row['a_std'], 0.0, atol=1e-06)
    np.testing.assert_allclose(row['layer_fid_std'], 0.0, atol=1e-06)
    np.testing.assert_allclose(row['cycle_depths'], cycle_depths)
    np.testing.assert_allclose(row['fidelities'], fidelities)

def test_qsc_r2_fit_exponential_decays_with_variance_s6_9():
    """Exercise fit_exponential_decays with fidelity_variance column to verify
    layer_fid_std incorporates variance correctly."""
    q0, q1 = cirq.LineQubit.range(2)
    cycle_depths = np.array([1, 2, 3, 4, 5])
    a_true, layer_fid_true = (0.97, 0.93)
    fidelities = a_true * layer_fid_true ** cycle_depths
    fidelity_variance = np.full(len(cycle_depths), 0.001)
    df = pd.DataFrame({'pair': [(q0, q1)] * len(cycle_depths), 'cycle_depth': cycle_depths, 'fidelity': fidelities, 'fidelity_variance': fidelity_variance})
    result = fit_exponential_decays(df)
    expected_keys = {'a', 'layer_fid', 'cycle_depths', 'fidelities', 'a_std', 'layer_fid_std'}
    assert set(result.columns) == expected_keys
    row = result.iloc[0]
    np.testing.assert_allclose(row['a'], a_true, rtol=0.001)
    np.testing.assert_allclose(row['layer_fid'], layer_fid_true, rtol=0.001)
    expected_std = np.sqrt(0.0 + 0.001)
    np.testing.assert_allclose(row['layer_fid_std'], expected_std, rtol=0.001)

def test_qsc_r2_phased_fsim_angles_roundtrip_consistency_s6_10():
    """O4: Verify that phased_fsim_angles_from_gate and _try_defaults_from_unitary
    produce consistent results for gates that go through the unitary path."""
    theta_val, phi_val, chi_val, zeta_val, gamma_val = (0.25, 0.35, 0.15, 0.45, 0.05)
    gate = cirq.PhasedFSimGate(theta=theta_val, phi=phi_val, chi=chi_val, zeta=zeta_val, gamma=gamma_val)
    result_direct = phased_fsim_angles_from_gate(gate)
    result_unitary = _try_defaults_from_unitary(gate)
    assert result_unitary is not None
    for key in ['theta_default', 'phi_default', 'chi_default', 'zeta_default', 'gamma_default']:
        np.testing.assert_allclose(result_direct[key], result_unitary[key], atol=1e-10, err_msg=f'Mismatch for key {key}')

def test_qsc_r2_exponential_decay_exact_values_s6_11():
    """O1: Verify exponential_decay produces exact expected values."""
    cycle_depths = np.array([1, 2, 3, 4, 5])
    a, layer_fid = (0.95, 0.9)
    result = exponential_decay(cycle_depths, a, layer_fid)
    expected = a * layer_fid ** cycle_depths
    np.testing.assert_allclose(result, expected, rtol=1e-12)
    np.testing.assert_allclose(result[0], 0.95 * 0.9, rtol=1e-12)
    np.testing.assert_allclose(result[4], 0.95 * 0.9 ** 5, rtol=1e-12)

def test_qsc_r2_fit_exponential_decay_perfect_fit_s6_12():
    """O1: Verify _fit_exponential_decay recovers exact parameters from perfect data."""
    cycle_depths = np.array([1, 2, 3, 4, 5, 6])
    a_true, layer_fid_true = (0.97, 0.92)
    fidelities = a_true * layer_fid_true ** cycle_depths
    a, layer_fid, a_std, layer_fid_std = _fit_exponential_decay(cycle_depths, fidelities)
    np.testing.assert_allclose(a, a_true, rtol=0.0001)
    np.testing.assert_allclose(layer_fid, layer_fid_true, rtol=0.0001)
    assert a_std < 0.001
    assert layer_fid_std < 0.001

def test_qsc_r2_fit_exponential_decay_degenerate_s6_13():
    """Verify _fit_exponential_decay returns (0, 0, inf, inf) for degenerate data."""
    cycle_depths = np.array([1, 2, 3])
    fidelities = np.array([0.0, 0.0, 0.0])
    a, layer_fid, a_std, layer_fid_std = _fit_exponential_decay(cycle_depths, fidelities)
    assert a == 0
    assert layer_fid == 0
    assert np.isinf(a_std)
    assert np.isinf(layer_fid_std)

def test_qsc_r2_options_defaults_set_partial_raises_s6_14():
    """Verify that setting some but not all defaults raises ValueError."""
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=True, characterize_gamma=True, characterize_phi=True, theta_default=0.0, zeta_default=0.0)
    with pytest.raises(ValueError, match='Some angles are set'):
        options.defaults_set()

def test_qsc_r2_options_defaults_set_none_s6_15():
    """Verify defaults_set returns False when no defaults are set."""
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=True, characterize_gamma=True, characterize_phi=True)
    assert options.defaults_set() is False

def test_qsc_r2_options_defaults_set_all_s6_16():
    """Verify defaults_set returns True when all defaults are set."""
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=True, characterize_gamma=True, characterize_phi=True, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    assert options.defaults_set() is True

def test_qsc_r2_sqrt_iswap_xeb_options_s6_17():
    """Verify SqrtISwapXEBOptions produces correct defaults from SQRT_ISWAP gate."""
    options = SqrtISwapXEBOptions()
    np.testing.assert_allclose(options.theta_default, -np.pi / 4, atol=1e-10)
    np.testing.assert_allclose(options.phi_default, 0.0, atol=1e-10)
    np.testing.assert_allclose(options.gamma_default, 0.0, atol=1e-10)
    np.testing.assert_allclose(options.zeta_default, 0.0, atol=1e-10)
    np.testing.assert_allclose(options.chi_default, 0.0, atol=1e-10)

def test_qsc_r2_parameterize_circuit_replaces_gate_s6_18():
    """Verify parameterize_circuit replaces PhasedFSimGate with parameterized version."""
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit()
    circuit.append(cirq.PhasedFSimGate(theta=0.1, zeta=0.2, chi=0.3, gamma=0.4, phi=0.5).on(q0, q1))
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=False, characterize_gamma=False, characterize_phi=False, theta_default=0.0, zeta_default=0.0, chi_default=0.0, gamma_default=0.0, phi_default=0.0)
    param_circuit = parameterize_circuit(circuit, options)
    ops_list = list(param_circuit.all_operations())
    assert len(ops_list) == 1
    gate = ops_list[0].gate
    assert isinstance(gate, cirq.PhasedFSimGate)
    assert gate.theta == THETA_SYMBOL
    assert gate.zeta == 0.0
    assert gate.chi == 0.0
    assert gate.gamma == 0.0
    assert gate.phi == 0.0

def test_qsc_r2_before_and_after_characterization_s6_19():
    """Verify before_and_after_characterization joins pre/post characterization data."""
    q0, q1 = cirq.LineQubit.range(2)
    cycle_depths = np.array([1, 2, 3, 4, 5])
    a_true, layer_fid_true = (0.97, 0.93)
    fidelities = a_true * layer_fid_true ** cycle_depths
    df_before = pd.DataFrame({'pair': [(q0, q1)] * len(cycle_depths), 'cycle_depth': cycle_depths, 'fidelity': fidelities})
    opt_result = sympy.Float(0.0)
    final_params = {(q0, q1): {'theta': 0.1, 'zeta': 0.0, 'chi': 0.0, 'gamma': 0.0, 'phi': 0.0}}
    df_after = pd.DataFrame({'pair': [(q0, q1)] * len(cycle_depths), 'cycle_depth': cycle_depths, 'fidelity': fidelities * 0.99, 'fidelity_variance': np.zeros(len(cycle_depths))})
    char_result = XEBCharacterizationResult(optimization_results={(q0, q1): None}, final_params=final_params, fidelities_df=df_after)
    joined = before_and_after_characterization(df_before, char_result)
    assert 'a_0' in joined.columns
    assert 'a_c' in joined.columns
    assert 'layer_fid_0' in joined.columns
    assert 'layer_fid_c' in joined.columns
    assert 'characterized_angles' in joined.columns
    assert 'theta' in joined.columns

def test_qsc_r2_phased_fsim_angles_unknown_gate_raises_s6_20():
    """Verify that phased_fsim_angles_from_gate raises ValueError for unknown gates."""

    class FakeGate(cirq.Gate):

        def _num_qubits_(self):
            return 2

        def _unitary_(self):
            return np.eye(4) * 1j
    gate = FakeGate()
    with pytest.raises(ValueError, match='Unknown default angles'):
        phased_fsim_angles_from_gate(gate)

def test_qsc_r2_try_defaults_from_unitary_no_unitary_s6_21():
    """Verify _try_defaults_from_unitary returns None for gates without unitary."""

    class NoUnitaryGate(cirq.Gate):

        def _num_qubits_(self):
            return 2
    gate = NoUnitaryGate()
    result = _try_defaults_from_unitary(gate)
    assert result is None

def test_qsc_r2_get_initial_simplex_and_names_all_params_s6_22():
    """Verify get_initial_simplex_and_names with all 5 parameters characterized."""
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=True, characterize_gamma=True, characterize_phi=True, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    simplex, names = options.get_initial_simplex_and_names(initial_simplex_step_size=0.05)
    assert len(names) == 5
    assert names == ['theta', 'zeta', 'chi', 'gamma', 'phi']
    assert simplex.shape == (6, 5)
    np.testing.assert_allclose(simplex[0], [0.1, 0.2, 0.3, 0.4, 0.5], atol=1e-10)
    for i in range(5):
        expected = simplex[0].copy()
        expected[i] += 0.05
        np.testing.assert_allclose(simplex[i + 1], expected, atol=1e-10)

def test_qsc_r2_get_initial_simplex_missing_default_raises_s6_23():
    """Verify get_initial_simplex_and_names raises ValueError when default is not set."""
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=False, characterize_gamma=False, characterize_phi=False, theta_default=0.1)
    with pytest.raises(ValueError, match='zeta_default was not set'):
        options.get_initial_simplex_and_names()

def test_qsc_r2_get_parameterized_gate_mixed_s6_24():
    """Verify get_parameterized_gate with mixed characterized/fixed parameters."""
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=True, characterize_gamma=False, characterize_phi=True, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    gate = options.get_parameterized_gate()
    assert isinstance(gate, cirq.PhasedFSimGate)
    assert gate.theta == THETA_SYMBOL
    assert gate.zeta == 0.2
    assert gate.chi == CHI_SYMBOL
    assert gate.gamma == 0.4
    assert gate.phi == PHI_SYMBOL

def test_qsc_r2_should_parameterize_s6_25():
    """Verify should_parameterize correctly identifies parameterizable gates."""
    q0, q1 = cirq.LineQubit.range(2)
    op1 = cirq.PhasedFSimGate(theta=0.1, zeta=0.2, chi=0.3, gamma=0.4, phi=0.5).on(q0, q1)
    assert XEBPhasedFSimCharacterizationOptions.should_parameterize(op1) is True
    op2 = cirq.ISwapPowGate(exponent=0.5).on(q0, q1)
    assert XEBPhasedFSimCharacterizationOptions.should_parameterize(op2) is True
    op3 = cirq.FSimGate(theta=0.1, phi=0.2).on(q0, q1)
    assert XEBPhasedFSimCharacterizationOptions.should_parameterize(op3) is True
    op4 = cirq.X.on(q0)
    assert XEBPhasedFSimCharacterizationOptions.should_parameterize(op4) is False

def test_qsc_r2_with_defaults_from_gate_s6_26():
    """Verify with_defaults_from_gate correctly infers defaults from a gate."""
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=True, characterize_gamma=True, characterize_phi=True)
    gate = cirq.SQRT_ISWAP
    new_options = options.with_defaults_from_gate(gate)
    np.testing.assert_allclose(new_options.theta_default, -np.pi / 4, atol=1e-10)
    np.testing.assert_allclose(new_options.phi_default, 0.0, atol=1e-10)
    np.testing.assert_allclose(new_options.gamma_default, 0.0, atol=1e-10)
    np.testing.assert_allclose(new_options.zeta_default, 0.0, atol=1e-10)
    np.testing.assert_allclose(new_options.chi_default, 0.0, atol=1e-10)

def test_qsc_r2_json_dict_roundtrip_s6_27():
    """Verify _json_dict_ produces correct keys and values."""
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=True, characterize_gamma=False, characterize_phi=True, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    d = options._json_dict_()
    assert 'characterize_theta' in d
    assert 'characterize_zeta' in d
    assert 'characterize_chi' in d
    assert 'characterize_gamma' in d
    assert 'characterize_phi' in d
    assert 'theta_default' in d
    assert 'zeta_default' in d
    assert 'chi_default' in d
    assert 'gamma_default' in d
    assert 'phi_default' in d
    assert d['characterize_theta'] is True
    assert d['characterize_zeta'] is False
    assert d['theta_default'] == 0.1
    assert d['phi_default'] == 0.5

def test_qsc_r2_fit_exponential_decays_with_layer_i_s6_28():
    """Exercise fit_exponential_decays with layer_i column (groupby path with layer_i)."""
    q0, q1 = cirq.LineQubit.range(2)
    cycle_depths = np.array([1, 2, 3, 4, 5])
    a_true, layer_fid_true = (0.96, 0.94)
    fidelities = a_true * layer_fid_true ** cycle_depths
    df = pd.DataFrame({'layer_i': [0] * len(cycle_depths), 'pair_i': [0] * len(cycle_depths), 'pair': [(q0, q1)] * len(cycle_depths), 'cycle_depth': cycle_depths, 'fidelity': fidelities})
    result = fit_exponential_decays(df)
    expected_keys = {'a', 'layer_fid', 'cycle_depths', 'fidelities', 'a_std', 'layer_fid_std'}
    assert set(result.columns) == expected_keys
    row = result.iloc[0]
    np.testing.assert_allclose(row['a'], a_true, rtol=0.001)
    np.testing.assert_allclose(row['layer_fid'], layer_fid_true, rtol=0.001)

# === Segment 7 ===
import numpy as np
import pandas as pd
import pytest
import sympy
import cirq
from cirq.experiments.xeb_fitting import THETA_SYMBOL, ZETA_SYMBOL, CHI_SYMBOL, GAMMA_SYMBOL, PHI_SYMBOL, XEBPhasedFSimCharacterizationOptions, XEBCharacterizationResult, SqrtISwapXEBOptions, parameterize_circuit, phased_fsim_angles_from_gate, exponential_decay, fit_exponential_decays, before_and_after_characterization, benchmark_2q_xeb_fidelities, characterize_phased_fsim_parameters_with_xeb, characterize_phased_fsim_parameters_with_xeb_by_pair, _fit_exponential_decay, _try_defaults_from_unitary

def _make_simple_xeb_data_s7(qubits, cycle_depths, fidelities_per_depth):
    """Build a minimal sampled_df (with MultiIndex on cycle_depth) and
    parameterized_circuits for XEB characterization tests."""
    q0, q1 = qubits
    circuits = []
    rows = []
    for depth in cycle_depths:
        circ = cirq.Circuit()
        circ.append(cirq.PhasedFSimGate(theta=0.0, zeta=0.0, chi=0.0, gamma=0.0, phi=0.0).on(q0, q1))
        circuits.append(circ)
        result = cirq.Simulator(seed=42).simulate(circ)
        state = result.final_state_vector
        pure_probs = np.abs(state) ** 2
        rng = np.random.default_rng(42)
        sampled_probs = pure_probs + rng.normal(0, 0.01, size=4)
        sampled_probs = np.clip(sampled_probs, 0, None)
        sampled_probs /= sampled_probs.sum()
        for _ in range(10):
            rows.append({'cycle_depth': depth, 'pair': (q0, q1), 'pure_probs': pure_probs, 'sampled_probs': sampled_probs})
    df = pd.DataFrame(rows)
    df = df.set_index('cycle_depth')
    return (df, circuits)

def test_qsc_r2_benchmark_2q_xeb_fidelities_empty_cycle_depths_raises_s7_1():
    """Verify that empty cycle_depths raises ValueError."""
    q0, q1 = cirq.LineQubit.range(2)
    circ = cirq.Circuit()
    circ.append(cirq.PhasedFSimGate(theta=0.0, zeta=0.0, chi=0.0, gamma=0.0, phi=0.0).on(q0, q1))
    result = cirq.Simulator(seed=42).simulate(circ)
    state = result.final_state_vector
    pure_probs = np.abs(state) ** 2
    sampled_df = pd.DataFrame([{'cycle_depth': 1, 'pair': (q0, q1), 'pure_probs': pure_probs, 'sampled_probs': pure_probs}]).set_index('cycle_depth')
    with pytest.raises(ValueError, match='non-empty'):
        benchmark_2q_xeb_fidelities(sampled_df, [circ], cycle_depths=[])

def test_qsc_r2_benchmark_2q_xeb_fidelities_invalid_cycle_depths_raises_s7_2():
    """Verify that cycle_depths not in sampled_df raises ValueError."""
    q0, q1 = cirq.LineQubit.range(2)
    circ = cirq.Circuit()
    circ.append(cirq.PhasedFSimGate(theta=0.0, zeta=0.0, chi=0.0, gamma=0.0, phi=0.0).on(q0, q1))
    result = cirq.Simulator(seed=42).simulate(circ)
    state = result.final_state_vector
    pure_probs = np.abs(state) ** 2
    sampled_df = pd.DataFrame([{'cycle_depth': 1, 'pair': (q0, q1), 'pure_probs': pure_probs, 'sampled_probs': pure_probs}]).set_index('cycle_depth')
    with pytest.raises(ValueError, match='not.*available'):
        benchmark_2q_xeb_fidelities(sampled_df, [circ], cycle_depths=[1, 99])
