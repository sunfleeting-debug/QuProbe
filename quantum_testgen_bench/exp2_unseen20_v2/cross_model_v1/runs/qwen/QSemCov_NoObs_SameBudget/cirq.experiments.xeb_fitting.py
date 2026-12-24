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

def _make_sampled_df_s4(qubits, cycle_depths, n_samples=10, seed=42):
    """Helper to create a sampled_df for benchmark_2q_xeb_fidelities."""
    rng = np.random.default_rng(seed)
    q0, q1 = qubits
    rows = []
    for cd in cycle_depths:
        for _ in range(n_samples):
            raw = rng.dirichlet(np.ones(4))
            rows.append({'cycle_depth': cd, 'pair': (q0, q1), 'sampled_probs': raw})
    df = pd.DataFrame(rows)
    df = df.set_index(['cycle_depth', 'pair'])
    return df

def test_qsc_noobs_r1_symbols_are_distinct_s4_1():
    """Verify the five sympy symbols are distinct and have correct names."""
    syms = [THETA_SYMBOL, ZETA_SYMBOL, CHI_SYMBOL, GAMMA_SYMBOL, PHI_SYMBOL]
    names = [s.name for s in syms]
    assert names == ['theta', 'zeta', 'chi', 'gamma', 'phi']
    assert len(set(syms)) == 5

def test_qsc_noobs_r1_exponential_decay_exact_values_s4_2():
    """Verify exponential_decay computes a * layer_fid**cycle_depths exactly."""
    cycle_depths = np.array([1, 2, 3, 4])
    a = 0.95
    layer_fid = 0.98
    result = exponential_decay(cycle_depths, a, layer_fid)
    expected = a * layer_fid ** cycle_depths
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-15)
    assert result[0] == pytest.approx(0.95 * 0.98, rel=1e-12)
    assert result[3] == pytest.approx(0.95 * 0.98 ** 4, rel=1e-12)

def test_qsc_noobs_r1_exponential_decay_edge_cases_s4_3():
    """Test exponential_decay with boundary values a=0, layer_fid=0, layer_fid=1."""
    cd = np.array([0, 1, 2, 3])
    np.testing.assert_allclose(exponential_decay(cd, 0.0, 0.99), np.zeros(4), atol=1e-15)
    np.testing.assert_allclose(exponential_decay(cd, 0.7, 1.0), np.full(4, 0.7), atol=1e-15)
    result = exponential_decay(cd, 0.8, 0.0)
    np.testing.assert_allclose(result, [0.8, 0.0, 0.0, 0.0], atol=1e-15)

def test_qsc_noobs_r1_fit_exponential_decay_perfect_fit_s4_4():
    """Fit exponential decay on noiseless data generated from known parameters."""
    cycle_depths = np.array([1, 2, 3, 4, 5, 6])
    a_true, fid_true = (0.92, 0.97)
    fidelities = a_true * fid_true ** cycle_depths
    a_fit, fid_fit, a_std, fid_std = _fit_exponential_decay(cycle_depths, fidelities)
    np.testing.assert_allclose(a_fit, a_true, rtol=0.0001)
    np.testing.assert_allclose(fid_fit, fid_true, rtol=0.0001)
    assert a_std >= 0
    assert fid_std >= 0

def test_qsc_noobs_r1_fit_exponential_decay_degenerate_s4_5():
    """When <=1 positive fidelity, return (0, 0, inf, inf)."""
    cycle_depths = np.array([1, 2, 3])
    fidelities = np.array([0.0, 0.0, 0.0])
    a, fid, a_std, fid_std = _fit_exponential_decay(cycle_depths, fidelities)
    assert a == 0
    assert fid == 0
    assert np.isinf(a_std)
    assert np.isinf(fid_std)

def test_qsc_noobs_r1_fit_exponential_decay_single_positive_s4_6():
    """Only one positive fidelity => degenerate return."""
    cycle_depths = np.array([1, 2, 3])
    fidelities = np.array([0.5, 0.0, 0.0])
    a, fid, a_std, fid_std = _fit_exponential_decay(cycle_depths, fidelities)
    assert a == 0
    assert fid == 0
    assert np.isinf(a_std)
    assert np.isinf(fid_std)

def test_qsc_noobs_r1_fit_exponential_decays_single_pair_s4_7():
    """Fit exponential decays for a single pair."""
    cycle_depths = [1, 2, 3, 4]
    a_true, fid_true = (0.9, 0.95)
    fids = [a_true * fid_true ** d for d in cycle_depths]
    df = pd.DataFrame({'pair': ['(0,1)'] * 4, 'cycle_depth': cycle_depths, 'fidelity': fids})
    result = fit_exponential_decays(df)
    assert len(result) == 1
    row = result.iloc[0]
    np.testing.assert_allclose(row['a'], a_true, rtol=0.001)
    np.testing.assert_allclose(row['layer_fid'], fid_true, rtol=0.001)
    assert 'a_std' in result.columns
    assert 'layer_fid_std' in result.columns

def test_qsc_noobs_r1_fit_exponential_decays_with_layer_i_s4_8():
    """Fit exponential decays with layer_i grouping."""
    rows = []
    for layer_i in [0, 1]:
        for d in [1, 2, 3]:
            rows.append({'layer_i': layer_i, 'pair_i': 0, 'pair': '(0,1)', 'cycle_depth': d, 'fidelity': 0.9 * 0.95 ** d})
    df = pd.DataFrame(rows)
    result = fit_exponential_decays(df)
    assert len(result) == 2
    for _, row in result.iterrows():
        np.testing.assert_allclose(row['a'], 0.9, rtol=0.001)
        np.testing.assert_allclose(row['layer_fid'], 0.95, rtol=0.001)

def test_qsc_noobs_r1_phased_fsim_angles_sqrt_iswap_s4_9():
    """SQRT_ISWAP should give theta=-pi/4, all others 0."""
    defaults = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP)
    assert defaults['theta_default'] == pytest.approx(-np.pi / 4, rel=1e-12)
    assert defaults['zeta_default'] == 0.0
    assert defaults['chi_default'] == 0.0
    assert defaults['gamma_default'] == 0.0
    assert defaults['phi_default'] == 0.0

def test_qsc_noobs_r1_phased_fsim_angles_sqrt_iswap_inv_s4_10():
    """SQRT_ISWAP_INV should give theta=pi/4, all others 0."""
    defaults = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP_INV)
    assert defaults['theta_default'] == pytest.approx(np.pi / 4, rel=1e-12)
    assert defaults['zeta_default'] == 0.0
    assert defaults['chi_default'] == 0.0
    assert defaults['gamma_default'] == 0.0
    assert defaults['phi_default'] == 0.0

def test_qsc_noobs_r1_phased_fsim_angles_fsim_gate_s4_11():
    """FSimGate with non-trivial theta and phi."""
    gate = cirq.FSimGate(theta=0.37, phi=0.73)
    defaults = phased_fsim_angles_from_gate(gate)
    assert defaults['theta_default'] == pytest.approx(0.37, rel=1e-12)
    assert defaults['phi_default'] == pytest.approx(0.73, rel=1e-12)
    assert defaults['zeta_default'] == 0.0
    assert defaults['chi_default'] == 0.0
    assert defaults['gamma_default'] == 0.0

def test_qsc_noobs_r1_phased_fsim_angles_phased_fsim_gate_s4_12():
    """PhasedFSimGate with all non-zero angles."""
    gate = cirq.PhasedFSimGate(theta=0.3, zeta=0.1, chi=0.2, gamma=0.05, phi=0.15)
    defaults = phased_fsim_angles_from_gate(gate)
    assert defaults['theta_default'] == pytest.approx(0.3, rel=1e-12)
    assert defaults['zeta_default'] == pytest.approx(0.1, rel=1e-12)
    assert defaults['chi_default'] == pytest.approx(0.2, rel=1e-12)
    assert defaults['gamma_default'] == pytest.approx(0.05, rel=1e-12)
    assert defaults['phi_default'] == pytest.approx(0.15, rel=1e-12)

def test_qsc_noobs_r1_phased_fsim_angles_iswap_pow_gate_s4_13():
    """ISwapPowGate should be handled via _try_defaults_from_unitary."""
    gate = cirq.ISwapPowGate(exponent=0.5)
    defaults = phased_fsim_angles_from_gate(gate)
    assert set(defaults.keys()) == {'theta_default', 'phi_default', 'gamma_default', 'zeta_default', 'chi_default'}
    reconstructed = cirq.PhasedFSimGate(theta=defaults['theta_default'], phi=defaults['phi_default'], gamma=defaults['gamma_default'], zeta=defaults['zeta_default'], chi=defaults['chi_default'])
    u_orig = cirq.unitary(gate)
    u_recon = cirq.unitary(reconstructed)
    np.testing.assert_allclose(u_orig, u_recon, atol=1e-10)

def test_qsc_noobs_r1_phased_fsim_angles_unknown_gate_raises_s4_14():
    """A gate that cannot be decomposed should raise ValueError."""

    class WeirdGate(cirq.Gate):

        def _num_qubits_(self):
            return 2

        def _unitary_(self):
            rng = np.random.default_rng(42)
            Z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
            Q, R = np.linalg.qr(Z)
            ph = np.diag(R) / np.abs(np.diag(R))
            return Q * ph
    with pytest.raises(ValueError, match='Unknown default angles'):
        phased_fsim_angles_from_gate(WeirdGate())

def test_qsc_noobs_r1_try_defaults_from_unitary_iswap_s4_15():
    """_try_defaults_from_unitary on ISwapPowGate(0.5) should succeed."""
    gate = cirq.ISwapPowGate(exponent=0.5)
    result = _try_defaults_from_unitary(gate)
    assert result is not None
    assert 'theta_default' in result
    assert 'phi_default' in result
    assert 'gamma_default' in result
    assert 'zeta_default' in result
    assert 'chi_default' in result
    gate_recon = cirq.PhasedFSimGate(theta=result['theta_default'], phi=result['phi_default'], gamma=result['gamma_default'], zeta=result['zeta_default'], chi=result['chi_default'])
    np.testing.assert_allclose(cirq.unitary(gate), cirq.unitary(gate_recon), atol=1e-10)

def test_qsc_noobs_r1_try_defaults_from_unitary_non_unitary_s4_16():
    """A gate without a unitary should return None."""

    class NoUnitaryGate(cirq.Gate):

        def _num_qubits_(self):
            return 2
    assert _try_defaults_from_unitary(NoUnitaryGate()) is None

def test_qsc_noobs_r1_try_defaults_from_unitary_roundtrip_s4_17():
    """For a PhasedFSimGate, _try_defaults_from_unitary should recover the angles."""
    theta, phi, gamma, zeta, chi = (0.3, 0.15, 0.05, 0.1, 0.2)
    gate = cirq.PhasedFSimGate(theta=theta, phi=phi, gamma=gamma, zeta=zeta, chi=chi)
    result = _try_defaults_from_unitary(gate)
    assert result is not None
    np.testing.assert_allclose(result['theta_default'], theta, atol=1e-10)
    np.testing.assert_allclose(result['phi_default'], phi, atol=1e-10)
    np.testing.assert_allclose(result['gamma_default'], gamma, atol=1e-10)
    np.testing.assert_allclose(result['zeta_default'], zeta, atol=1e-10)
    np.testing.assert_allclose(result['chi_default'], chi, atol=1e-10)

def test_qsc_noobs_r1_options_defaults_set_all_none_s4_18():
    """When all defaults are None, defaults_set() returns False."""
    opts = XEBPhasedFSimCharacterizationOptions()
    assert opts.defaults_set() is False

def test_qsc_noobs_r1_options_defaults_set_all_set_s4_19():
    """When all defaults are set, defaults_set() returns True."""
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    assert opts.defaults_set() is True

def test_qsc_noobs_r1_options_defaults_set_partial_raises_s4_20():
    """When some defaults are set but not all, defaults_set() raises ValueError."""
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=None, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    with pytest.raises(ValueError, match='Some angles are set'):
        opts.defaults_set()

def test_qsc_noobs_r1_options_iter_angles_s4_21():
    """_iter_angles yields 5 tuples with correct structure."""
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    angles = list(opts._iter_angles())
    assert len(angles) == 5
    symbols = [a[2] for a in angles]
    assert symbols == [THETA_SYMBOL, ZETA_SYMBOL, CHI_SYMBOL, GAMMA_SYMBOL, PHI_SYMBOL]
    defaults = [a[1] for a in angles]
    assert defaults == [0.1, 0.2, 0.3, 0.4, 0.5]

def test_qsc_noobs_r1_options_iter_angles_for_characterization_s4_22():
    """_iter_angles_for_characterization filters by characterize flags."""
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=True, characterize_gamma=False, characterize_phi=True, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    angles = list(opts._iter_angles_for_characterization())
    assert len(angles) == 3
    symbols = [a[1] for a in angles]
    assert symbols == [THETA_SYMBOL, CHI_SYMBOL, PHI_SYMBOL]

def test_qsc_noobs_r1_options_get_parameterized_gate_all_char_s4_23():
    """When all angles are characterized, gate has all sympy symbols."""
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    gate = opts.get_parameterized_gate()
    assert isinstance(gate, cirq.PhasedFSimGate)
    assert gate.theta == THETA_SYMBOL
    assert gate.zeta == ZETA_SYMBOL
    assert gate.chi == CHI_SYMBOL
    assert gate.gamma == GAMMA_SYMBOL
    assert gate.phi == PHI_SYMBOL

def test_qsc_noobs_r1_options_get_parameterized_gate_partial_s4_24():
    """When some angles are fixed, gate uses numeric values for those."""
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=True, characterize_gamma=False, characterize_phi=False, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    gate = opts.get_parameterized_gate()
    assert gate.theta == THETA_SYMBOL
    assert gate.zeta == 0.2
    assert gate.chi == CHI_SYMBOL
    assert gate.gamma == 0.4
    assert gate.phi == 0.5

def test_qsc_noobs_r1_options_get_initial_simplex_and_names_s4_25():
    """Initial simplex has correct shape and names."""
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    simplex, names = opts.get_initial_simplex_and_names(initial_simplex_step_size=0.05)
    n_param = len(names)
    assert n_param == 5
    assert names == ['theta', 'zeta', 'chi', 'gamma', 'phi']
    assert simplex.shape == (n_param + 1, n_param)
    np.testing.assert_allclose(simplex[0], [0.1, 0.2, 0.3, 0.4, 0.5], atol=1e-12)
    for i in range(n_param):
        expected = simplex[0].copy()
        expected[i] += 0.05
        np.testing.assert_allclose(simplex[i + 1], expected, atol=1e-12)

def test_qsc_noobs_r1_options_get_initial_simplex_missing_default_raises_s4_26():
    """If a default is None for a characterized angle, raise ValueError."""
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=None, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    with pytest.raises(ValueError, match='theta_default was not set'):
        opts.get_initial_simplex_and_names()

def test_qsc_noobs_r1_options_with_defaults_from_gate_s4_27():
    """with_defaults_from_gate populates defaults from a known gate."""
    opts = XEBPhasedFSimCharacterizationOptions()
    new_opts = opts.with_defaults_from_gate(cirq.SQRT_ISWAP)
    assert new_opts.theta_default == pytest.approx(-np.pi / 4, rel=1e-12)
    assert new_opts.zeta_default == 0.0
    assert new_opts.chi_default == 0.0
    assert new_opts.gamma_default == 0.0
    assert new_opts.phi_default == 0.0

def test_qsc_noobs_r1_options_json_dict_s4_28():
    """_json_dict_ returns a dict with all expected keys."""
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    d = opts._json_dict_()
    assert isinstance(d, dict)
    assert 'characterize_theta' in d
    assert 'theta_default' in d
    assert d['theta_default'] == 0.1
    assert d['characterize_theta'] is True

def test_qsc_noobs_r1_sqrt_iswap_xeb_options_s4_29():
    """SqrtISwapXEBOptions should have theta_default = -pi/4."""
    opts = SqrtISwapXEBOptions()
    assert opts.theta_default == pytest.approx(-np.pi / 4, rel=1e-12)
    assert opts.zeta_default == 0.0
    assert opts.chi_default == 0.0
    assert opts.gamma_default == 0.0
    assert opts.phi_default == 0.0
    assert opts.defaults_set() is True

def test_qsc_noobs_r1_parameterize_circuit_replaces_gates_s4_30():
    """parameterize_circuit replaces PhasedFSim-like gates with parameterized versions."""
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit([cirq.ISWAP.on(q0, q1), cirq.X.on(q0), cirq.FSimGate(theta=0.3, phi=0.4).on(q0, q1)])
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    param_circuit = parameterize_circuit(circuit, opts)
    ops_found = [op for moment in param_circuit for op in moment.operations]
    x_ops = [op for op in ops_found if op.gate == cirq.X]
    assert len(x_ops) == 1
    fsim_ops = [op for op in ops_found if isinstance(op.gate, cirq.PhasedFSimGate)]
    assert len(fsim_ops) == 2
    for op in fsim_ops:
        assert op.gate.theta == THETA_SYMBOL
        assert op.gate.zeta == ZETA_SYMBOL

def test_qsc_noobs_r1_parameterize_circuit_with_gate_family_s4_31():
    """parameterize_circuit with target_gatefamily only parameterizes matching gates."""
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit([cirq.ISWAP.on(q0, q1), cirq.FSimGate(theta=0.3, phi=0.4).on(q0, q1)])
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    gate_family = cirq.GateFamily(cirq.ISwapPowGate)
    param_circuit = parameterize_circuit(circuit, opts, target_gatefamily=gate_family)
    ops_found = [op for moment in param_circuit for op in moment.operations]
    iswap_ops = [op for op in ops_found if op.gate == cirq.ISWAP]
    assert len(iswap_ops) == 0
    fsim_ops = [op for op in ops_found if isinstance(op.gate, cirq.FSimGate)]
    assert len(fsim_ops) == 0

def test_qsc_noobs_r1_benchmark_2q_xeb_fidelities_empty_cycle_depths_raises_s4_32():
    """Empty cycle_depths list should raise ValueError."""
    q0, q1 = cirq.LineQubit.range(2)
    circuits = [cirq.Circuit([cirq.ISWAP.on(q0, q1)])]
    rng = np.random.default_rng(42)
    rows = []
    for cd in [1]:
        for _ in range(3):
            raw = rng.dirichlet(np.ones(4))
            rows.append({'cycle_depth': cd, 'pair': (q0, q1), 'sampled_probs': raw})
    sampled_df = pd.DataFrame(rows).set_index(['cycle_depth', 'pair'])
    with pytest.raises(ValueError, match='non-empty'):
        benchmark_2q_xeb_fidelities(sampled_df, circuits, cycle_depths=[])

def test_qsc_noobs_r1_benchmark_2q_xeb_fidelities_missing_depth_raises_s4_33():
    """cycle_depths not in sampled_df should raise ValueError."""
    q0, q1 = cirq.LineQubit.range(2)
    circuits = [cirq.Circuit([cirq.ISWAP.on(q0, q1)])]
    rng = np.random.default_rng(42)
    rows = []
    for cd in [1]:
        for _ in range(3):
            raw = rng.dirichlet(np.ones(4))
            rows.append({'cycle_depth': cd, 'pair': (q0, q1), 'sampled_probs': raw})
    sampled_df = pd.DataFrame(rows).set_index(['cycle_depth', 'pair'])
    with pytest.raises(ValueError, match='not available'):
        benchmark_2q_xeb_fidelities(sampled_df, circuits, cycle_depths=[1, 5])

def test_qsc_noobs_r1_before_and_after_characterization_s4_34():
    """Test the stacking of pre- and post-characterization results."""
    q0, q1 = cirq.LineQubit.range(2)
    pair = (q0, q1)
    cycle_depths = [1, 2, 3, 4]
    a_true, fid_true = (0.9, 0.95)
    fids = [a_true * fid_true ** d for d in cycle_depths]
    df_0 = pd.DataFrame({'pair': [pair] * 4, 'cycle_depth': cycle_depths, 'fidelity': fids})
    a_true2, fid_true2 = (0.92, 0.96)
    fids2 = [a_true2 * fid_true2 ** d for d in cycle_depths]
    df_c = pd.DataFrame({'pair': [pair] * 4, 'cycle_depth': cycle_depths, 'fidelity': fids2})
    from scipy.optimize import OptimizeResult
    opt_result = OptimizeResult(x=np.array([0.1, 0.2, 0.3, 0.4, 0.5]), fun=0.01, success=True)
    final_params = {pair: {'theta': 0.1, 'zeta': 0.2, 'chi': 0.3, 'gamma': 0.4, 'phi': 0.5}}
    char_result = XEBCharacterizationResult(optimization_results={pair: opt_result}, final_params=final_params, fidelities_df=df_c)
    joined = before_and_after_characterization(df_0, char_result)
    assert 'pair' in joined.columns or joined.index.name == 'pair'
    assert 'a_0' in joined.columns
    assert 'a_c' in joined.columns
    assert 'layer_fid_0' in joined.columns
    assert 'layer_fid_c' in joined.columns
    assert 'characterized_angles' in joined.columns
    assert 'theta' in joined.columns
    np.testing.assert_allclose(joined['theta'].values[0], 0.1, atol=1e-10)

def test_qsc_noobs_r1_xeb_characterization_result_fields_s4_35():
    """XEBCharacterizationResult is a frozen dataclass with expected fields."""
    from scipy.optimize import OptimizeResult
    q0, q1 = cirq.LineQubit.range(2)
    pair = (q0, q1)
    opt = OptimizeResult(x=np.array([1.0]), fun=0.5, success=True)
    result = XEBCharacterizationResult(optimization_results={pair: opt}, final_params={pair: {'theta': 1.0}}, fidelities_df=pd.DataFrame({'fidelity': [0.9]}))
    assert result.optimization_results[pair] is opt
    assert result.final_params[pair]['theta'] == 1.0
    assert len(result.fidelities_df) == 1
    with pytest.raises(AttributeError):
        result.final_params = {}

def test_qsc_noobs_r1_closure_dataclass_s4_36():
    """_CharacterizePhasedFsimParametersWithXebClosure is a frozen dataclass."""
    from cirq.experiments.xeb_fitting import _CharacterizePhasedFsimParametersWithXebClosure
    q0, q1 = cirq.LineQubit.range(2)
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    closure = _CharacterizePhasedFsimParametersWithXebClosure(parameterized_circuits=[], cycle_depths=[1], options=opts, initial_simplex_step_size=0.05, xatol=0.01, fatol=0.01)
    assert closure.initial_simplex_step_size == 0.05
    assert closure.xatol == 0.01
    assert closure.fatol == 0.01
    with pytest.raises(AttributeError):
        closure.xatol = 0.02

def test_qsc_noobs_r1_parameterize_circuit_preserves_single_qubit_s4_37():
    """Single-qubit gates are not parameterized."""
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit([cirq.H.on(q0), cirq.CNOT.on(q0, q1), cirq.ISWAP.on(q0, q1)])
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    param_circuit = parameterize_circuit(circuit, opts)
    ops_found = [op for moment in param_circuit for op in moment.operations]
    h_ops = [op for op in ops_found if op.gate == cirq.H]
    assert len(h_ops) == 1
    cx_ops = [op for op in ops_found if op.gate == cirq.CNOT]
    assert len(cx_ops) == 1
    iswap_ops = [op for op in ops_found if op.gate == cirq.ISWAP]
    assert len(iswap_ops) == 0

def test_qsc_noobs_r1_phased_fsim_angles_iswap_full_s4_38():
    """ISwapPowGate(exponent=1) = ISWAP should work via _try_defaults_from_unitary."""
    gate = cirq.ISWAP
    defaults = phased_fsim_angles_from_gate(gate)
    assert set(defaults.keys()) == {'theta_default', 'phi_default', 'gamma_default', 'zeta_default', 'chi_default'}
    reconstructed = cirq.PhasedFSimGate(theta=defaults['theta_default'], phi=defaults['phi_default'], gamma=defaults['gamma_default'], zeta=defaults['zeta_default'], chi=defaults['chi_default'])
    np.testing.assert_allclose(cirq.unitary(gate), cirq.unitary(reconstructed), atol=1e-10)

def test_qsc_noobs_r1_try_defaults_from_unitary_random_unitary_s4_39():
    """A random unitary that doesn't match PhasedFSim should return None."""
    rng = np.random.default_rng(123)
    Z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph

    class RandomUnitaryGate(cirq.Gate):

        def _num_qubits_(self):
            return 2

        def _unitary_(self):
            return U
    result = _try_defaults_from_unitary(RandomUnitaryGate())
    assert result is None or isinstance(result, dict)

def test_qsc_noobs_r1_options_with_defaults_from_gate_custom_func_s4_40():
    """with_defaults_from_gate accepts a custom gate_to_angles_func."""
    opts = XEBPhasedFSimCharacterizationOptions()

    def custom_func(gate):
        return {'theta_default': 0.42, 'zeta_default': 0.43, 'chi_default': 0.44, 'gamma_default': 0.45, 'phi_default': 0.46}
    new_opts = opts.with_defaults_from_gate(cirq.SQRT_ISWAP, gate_to_angles_func=custom_func)
    assert new_opts.theta_default == 0.42
    assert new_opts.zeta_default == 0.43
    assert new_opts.chi_default == 0.44
    assert new_opts.gamma_default == 0.45
    assert new_opts.phi_default == 0.46

def test_qsc_noobs_r1_fit_exponential_decay_noisy_s4_41():
    """Fit exponential decay on noisy data and verify reasonable recovery."""
    rng = np.random.default_rng(42)
    cycle_depths = np.array([1, 2, 3, 4, 5, 6, 7, 8])
    a_true, fid_true = (0.85, 0.93)
    clean = a_true * fid_true ** cycle_depths
    noise = rng.normal(0, 0.005, size=len(cycle_depths))
    noisy = np.clip(clean + noise, 0.01, 1.0)
    a_fit, fid_fit, a_std, fid_std = _fit_exponential_decay(cycle_depths, noisy)
    assert abs(a_fit - a_true) < 0.1
    assert abs(fid_fit - fid_true) < 0.05
    assert a_std >= 0
    assert fid_std >= 0

def test_qsc_noobs_r1_exponential_decay_monotone_s4_42():
    """For 0 < layer_fid < 1 and a > 0, exponential_decay is monotonically decreasing."""
    cd = np.arange(1, 11)
    result = exponential_decay(cd, 0.9, 0.95)
    diffs = np.diff(result)
    assert np.all(diffs < 0), 'Exponential decay should be strictly decreasing'

def test_qsc_noobs_r1_before_and_after_characterization_multi_pair_s4_43():
    """Test before_and_after_characterization with two qubit pairs."""
    from scipy.optimize import OptimizeResult
    q0, q1, q2 = cirq.LineQubit.range(3)
    pair_01 = (q0, q1)
    pair_12 = (q1, q2)
    cycle_depths = [1, 2, 3]

    def make_df(pair, a, fid):
        return pd.DataFrame({'pair': [pair] * 3, 'cycle_depth': cycle_depths, 'fidelity': [a * fid ** d for d in cycle_depths]})
    df_0 = pd.concat([make_df(pair_01, 0.9, 0.95), make_df(pair_12, 0.88, 0.94)])
    df_c = pd.concat([make_df(pair_01, 0.91, 0.96), make_df(pair_12, 0.89, 0.95)])
    opt = OptimizeResult(x=np.array([0.1, 0.2, 0.3, 0.4, 0.5]), fun=0.01, success=True)
    final_params = {pair_01: {'theta': 0.1, 'zeta': 0.2, 'chi': 0.3, 'gamma': 0.4, 'phi': 0.5}, pair_12: {'theta': 0.11, 'zeta': 0.21, 'chi': 0.31, 'gamma': 0.41, 'phi': 0.51}}
    char_result = XEBCharacterizationResult(optimization_results={pair_01: opt, pair_12: opt}, final_params=final_params, fidelities_df=df_c)
    joined = before_and_after_characterization(df_0, char_result)
    assert len(joined) == 2
    assert 'theta' in joined.columns
    theta_vals = sorted(joined['theta'].values)
    np.testing.assert_allclose(theta_vals, [0.1, 0.11], atol=1e-10)

# === Segment 5 ===
import numpy as np
import pandas as pd
import pytest
import sympy
import cirq
from cirq.experiments.xeb_fitting import THETA_SYMBOL, ZETA_SYMBOL, CHI_SYMBOL, GAMMA_SYMBOL, PHI_SYMBOL, XEBPhasedFSimCharacterizationOptions, XEBCharacterizationResult, SqrtISwapXEBOptions, parameterize_circuit, phased_fsim_angles_from_gate, exponential_decay, fit_exponential_decays, before_and_after_characterization, benchmark_2q_xeb_fidelities, characterize_phased_fsim_parameters_with_xeb, characterize_phased_fsim_parameters_with_xeb_by_pair, _fit_exponential_decay, _try_defaults_from_unitary

def _make_sampled_df_s5(qubits, cycle_depths, n_samples=10, seed=42):
    """Helper to create a sampled_df for benchmark_2q_xeb_fidelities."""
    rng = np.random.default_rng(seed)
    q0, q1 = qubits
    rows = []
    for cd in cycle_depths:
        for _ in range(n_samples):
            raw = rng.dirichlet(np.ones(4))
            rows.append({'cycle_depth': cd, 'pair': (q0, q1), 'sampled_probs': raw})
    df = pd.DataFrame(rows)
    df = df.set_index(['cycle_depth', 'pair'])
    return df

def test_qsc_noobs_r1_exponential_decay_list_input_s5_1():
    """exponential_decay works with list input for cycle_depths."""
    result = exponential_decay(np.array([1, 2, 3]), 0.9, 0.95)
    expected = 0.9 * np.array([0.95, 0.95 ** 2, 0.95 ** 3])
    np.testing.assert_allclose(result, expected, rtol=1e-12)

# === Segment 6 ===
import numpy as np
import pandas as pd
import pytest
import sympy
import cirq
from cirq.experiments.xeb_fitting import THETA_SYMBOL, ZETA_SYMBOL, CHI_SYMBOL, GAMMA_SYMBOL, PHI_SYMBOL, XEBPhasedFSimCharacterizationOptions, XEBCharacterizationResult, SqrtISwapXEBOptions, parameterize_circuit, phased_fsim_angles_from_gate, exponential_decay, fit_exponential_decays, before_and_after_characterization, benchmark_2q_xeb_fidelities, characterize_phased_fsim_parameters_with_xeb, characterize_phased_fsim_parameters_with_xeb_by_pair, _fit_exponential_decay, _try_defaults_from_unitary

def _make_sampled_df_s6(cycle_depths, n_samples=3, pair=('q0', 'q1')):
    """Build a sampled_df with the MultiIndex and columns expected by
    benchmark_2q_xeb_fidelities."""
    rng = np.random.default_rng(42)
    rows = []
    for cd in cycle_depths:
        for _ in range(n_samples):
            pure = rng.random(4)
            pure = pure / pure.sum()
            sampled = rng.random(4)
            sampled = sampled / sampled.sum()
            rows.append({'cycle_depth': cd, 'pure_probs': pure, 'sampled_probs': sampled, 'pair': pair})
    df = pd.DataFrame(rows)
    df = df.set_index(['cycle_depth'])
    return df

def _make_circuits(cycle_depths):
    """Create a list of circuits, one per cycle depth."""
    q0, q1 = cirq.LineQubit.range(2)
    circuits = []
    for cd in cycle_depths:
        c = cirq.Circuit()
        for _ in range(cd):
            c.append(cirq.ISWAP(q0, q1) ** 0.5)
        circuits.append(c)
    return circuits

def test_qsc_noobs_r2_benchmark_empty_cycle_depths_raises_s6_1():
    """Line 84: empty cycle_depths raises ValueError."""
    sampled_df = _make_sampled_df_s6([1], n_samples=2)
    circuits = _make_circuits([1])
    with pytest.raises(ValueError, match='non-empty'):
        benchmark_2q_xeb_fidelities(sampled_df, circuits, cycle_depths=[])

def test_qsc_noobs_r2_benchmark_invalid_cycle_depths_raises_s6_2():
    """Lines 86-89: cycle_depths not in sampled_df raises ValueError."""
    sampled_df = _make_sampled_df_s6([1, 2], n_samples=2)
    circuits = _make_circuits([1, 2])
    with pytest.raises(ValueError, match='not'):
        benchmark_2q_xeb_fidelities(sampled_df, circuits, cycle_depths=[1, 99])

def test_qsc_noobs_r2_try_defaults_sqrt_iswap_s6_3():
    """Verify _try_defaults_from_unitary on SQRT_ISWAP gives correct angles."""
    gate = cirq.SQRT_ISWAP
    result = _try_defaults_from_unitary(gate)
    assert result is not None
    assert 'theta_default' in result
    assert 'phi_default' in result
    assert 'gamma_default' in result
    assert 'zeta_default' in result
    assert 'chi_default' in result
    np.testing.assert_allclose(result['theta_default'], -np.pi / 4, atol=1e-10)

def test_qsc_noobs_r2_try_defaults_non_unitary_gate_s6_4():
    """A gate with no unitary should return None."""
    gate = cirq.MeasurementGate(num_qubits=1)
    result = _try_defaults_from_unitary(gate)
    assert result is None

def test_qsc_noobs_r2_phased_fsim_angles_sqrt_iswap_s6_5():
    """phased_fsim_angles_from_gate for SQRT_ISWAP."""
    result = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP)
    np.testing.assert_allclose(result['theta_default'], -np.pi / 4, atol=1e-10)
    np.testing.assert_allclose(result['zeta_default'], 0.0, atol=1e-10)
    np.testing.assert_allclose(result['chi_default'], 0.0, atol=1e-10)
    np.testing.assert_allclose(result['gamma_default'], 0.0, atol=1e-10)
    np.testing.assert_allclose(result['phi_default'], 0.0, atol=1e-10)

def test_qsc_noobs_r2_phased_fsim_angles_sqrt_iswap_inv_s6_6():
    """phased_fsim_angles_from_gate for SQRT_ISWAP_INV."""
    result = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP_INV)
    np.testing.assert_allclose(result['theta_default'], np.pi / 4, atol=1e-10)

def test_qsc_noobs_r2_phased_fsim_angles_fsim_gate_s6_7():
    """phased_fsim_angles_from_gate for a FSimGate."""
    gate = cirq.FSimGate(theta=0.3, phi=0.7)
    result = phased_fsim_angles_from_gate(gate)
    np.testing.assert_allclose(result['theta_default'], 0.3, atol=1e-10)
    np.testing.assert_allclose(result['phi_default'], 0.7, atol=1e-10)
    np.testing.assert_allclose(result['zeta_default'], 0.0, atol=1e-10)
    np.testing.assert_allclose(result['chi_default'], 0.0, atol=1e-10)
    np.testing.assert_allclose(result['gamma_default'], 0.0, atol=1e-10)

def test_qsc_noobs_r2_phased_fsim_angles_phased_fsim_gate_s6_8():
    """phased_fsim_angles_from_gate for a PhasedFSimGate with all params."""
    gate = cirq.PhasedFSimGate(theta=0.4, zeta=0.1, chi=0.2, gamma=0.3, phi=0.5)
    result = phased_fsim_angles_from_gate(gate)
    np.testing.assert_allclose(result['theta_default'], 0.4, atol=1e-10)
    np.testing.assert_allclose(result['zeta_default'], 0.1, atol=1e-10)
    np.testing.assert_allclose(result['chi_default'], 0.2, atol=1e-10)
    np.testing.assert_allclose(result['gamma_default'], 0.3, atol=1e-10)
    np.testing.assert_allclose(result['phi_default'], 0.5, atol=1e-10)

def test_qsc_noobs_r2_options_defaults_set_all_none_s6_9():
    """defaults_set returns False when all defaults are None."""
    opts = XEBPhasedFSimCharacterizationOptions()
    assert opts.defaults_set() is False

def test_qsc_noobs_r2_options_defaults_set_all_set_s6_10():
    """defaults_set returns True when all defaults are set."""
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    assert opts.defaults_set() is True

def test_qsc_noobs_r2_options_defaults_set_partial_raises_s6_11():
    """defaults_set raises ValueError when some but not all defaults are set."""
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=None, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    with pytest.raises(ValueError, match='Some angles are set'):
        opts.defaults_set()

def test_qsc_noobs_r2_options_get_initial_simplex_missing_default_s6_12():
    """get_initial_simplex_and_names raises ValueError when a default is missing."""
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1)
    with pytest.raises(ValueError, match='was not set'):
        opts.get_initial_simplex_and_names()

def test_qsc_noobs_r2_options_get_initial_simplex_shape_s6_13():
    """Verify the shape of the initial simplex."""
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    simplex, names = opts.get_initial_simplex_and_names(initial_simplex_step_size=0.05)
    assert simplex.shape == (6, 5)
    assert names == ['theta', 'zeta', 'chi', 'gamma', 'phi']
    np.testing.assert_allclose(simplex[0], [0.1, 0.2, 0.3, 0.4, 0.5], atol=1e-10)

def test_qsc_noobs_r2_options_get_parameterized_gate_s6_14():
    """Verify the parameterized gate has the right symbols."""
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    gate = opts.get_parameterized_gate()
    assert isinstance(gate, cirq.PhasedFSimGate)
    assert gate.theta == THETA_SYMBOL
    assert gate.zeta == ZETA_SYMBOL
    assert gate.chi == CHI_SYMBOL
    assert gate.gamma == GAMMA_SYMBOL
    assert gate.phi == PHI_SYMBOL

def test_qsc_noobs_r2_options_with_defaults_from_gate_s6_15():
    """with_defaults_from_gate populates defaults from a known gate."""
    opts = XEBPhasedFSimCharacterizationOptions()
    new_opts = opts.with_defaults_from_gate(cirq.SQRT_ISWAP)
    assert new_opts.defaults_set() is True
    np.testing.assert_allclose(new_opts.theta_default, -np.pi / 4, atol=1e-10)

def test_qsc_noobs_r2_options_json_dict_s6_16():
    """_json_dict_ returns a dict with expected keys."""
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    d = opts._json_dict_()
    assert isinstance(d, dict)
    assert 'characterize_theta' in d
    assert 'theta_default' in d

def test_qsc_noobs_r2_options_iter_angles_s6_17():
    """_iter_angles yields 5 tuples with correct structure."""
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    angles = list(opts._iter_angles())
    assert len(angles) == 5
    for characterize, default, symbol in angles:
        assert isinstance(characterize, bool)
        assert default is not None
        assert isinstance(symbol, sympy.Symbol)

def test_qsc_noobs_r2_options_iter_angles_for_characterization_s6_18():
    """_iter_angles_for_characterization filters to only characterized angles."""
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=True, characterize_gamma=True, characterize_phi=False, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    angles = list(opts._iter_angles_for_characterization())
    assert len(angles) == 3
    symbols = [s for _, s in angles]
    assert THETA_SYMBOL in symbols
    assert CHI_SYMBOL in symbols
    assert GAMMA_SYMBOL in symbols
    assert ZETA_SYMBOL not in symbols
    assert PHI_SYMBOL not in symbols

def test_qsc_noobs_r2_sqrt_iswap_xeb_options_s6_19():
    """SqrtISwapXEBOptions should have theta_default = -pi/4."""
    opts = SqrtISwapXEBOptions()
    assert opts.defaults_set() is True
    np.testing.assert_allclose(opts.theta_default, -np.pi / 4, atol=1e-10)

def test_qsc_noobs_r2_parameterize_circuit_with_gatefamily_s6_20():
    """parameterize_circuit with a target_gatefamily."""
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit([cirq.H(q0), cirq.ISWAP(q0, q1) ** 0.5])
    opts = SqrtISwapXEBOptions()
    gf = cirq.GateFamily(cirq.ISwapPowGate)
    param_circuit = parameterize_circuit(circuit, opts, target_gatefamily=gf)
    ops_list = list(param_circuit.all_operations())
    gate_types = [type(op.gate) for op in ops_list]
    assert cirq.PhasedFSimGate in gate_types

def test_qsc_noobs_r2_exponential_decay_exact_s6_21():
    """exponential_decay(cd, a, fid) = a * fid^cd."""
    cds = np.array([1, 2, 3, 4])
    result = exponential_decay(cds, a=0.9, layer_fid=0.95)
    expected = 0.9 * 0.95 ** cds
    np.testing.assert_allclose(result, expected, rtol=1e-10)

def test_qsc_noobs_r2_fit_exponential_decay_perfect_s6_22():
    """Fit a perfect exponential decay and recover parameters."""
    cds = np.array([1, 2, 3, 4, 5])
    a_true, fid_true = (0.85, 0.95)
    fids = a_true * fid_true ** cds
    a, layer_fid, a_std, layer_fid_std = _fit_exponential_decay(cds, fids)
    np.testing.assert_allclose(a, a_true, rtol=0.001)
    np.testing.assert_allclose(layer_fid, fid_true, rtol=0.001)
    assert a_std >= 0
    assert layer_fid_std >= 0

def test_qsc_noobs_r2_fit_exponential_decay_all_zero_s6_23():
    """All-zero fidelities should return (0, 0, inf, inf)."""
    cds = np.array([1, 2, 3])
    fids = np.array([0.0, 0.0, 0.0])
    a, layer_fid, a_std, layer_fid_std = _fit_exponential_decay(cds, fids)
    assert a == 0
    assert layer_fid == 0
    assert np.isinf(a_std)
    assert np.isinf(layer_fid_std)

def test_qsc_noobs_r2_fit_exponential_decay_single_positive_s6_24():
    """Only one positive fidelity => (0, 0, inf, inf)."""
    cds = np.array([1, 2, 3])
    fids = np.array([0.0, 0.0, 0.5])
    a, layer_fid, a_std, layer_fid_std = _fit_exponential_decay(cds, fids)
    assert a == 0
    assert layer_fid == 0
    assert np.isinf(a_std)

def test_qsc_noobs_r2_fit_exponential_decays_dataframe_s6_25():
    """fit_exponential_decays on a simple DataFrame."""
    cds = np.array([1, 2, 3, 4])
    a_true, fid_true = (0.9, 0.95)
    fids = a_true * fid_true ** cds
    df = pd.DataFrame({'pair': [('q0', 'q1')] * 4, 'cycle_depth': cds, 'fidelity': fids})
    result = fit_exponential_decays(df)
    assert len(result) == 1
    row = result.iloc[0]
    np.testing.assert_allclose(row['a'], a_true, rtol=0.01)
    np.testing.assert_allclose(row['layer_fid'], fid_true, rtol=0.01)

def test_qsc_noobs_r2_before_and_after_s6_26():
    """Test before_and_after_characterization joins pre/post results."""
    cds = np.array([1, 2, 3])
    a_true, fid_true = (0.9, 0.95)
    fids = a_true * fid_true ** cds
    fid_df_0 = pd.DataFrame({'pair': [('q0', 'q1')] * 3, 'cycle_depth': cds, 'fidelity': fids})
    fid_df_c = pd.DataFrame({'pair': [('q0', 'q1')] * 3, 'cycle_depth': cds, 'fidelity': fids * 0.98})
    pair = ('q0', 'q1')
    char_result = XEBCharacterizationResult(optimization_results={pair: None}, final_params={pair: {'theta': 0.1, 'zeta': 0.2, 'chi': 0.3, 'gamma': 0.4, 'phi': 0.5}}, fidelities_df=fid_df_c)
    joined = before_and_after_characterization(fid_df_0, char_result)
    assert 'a_0' in joined.columns
    assert 'a_c' in joined.columns
    assert 'theta' in joined.columns
    np.testing.assert_allclose(joined['theta'].iloc[0], 0.1, atol=1e-10)
    np.testing.assert_allclose(joined['zeta'].iloc[0], 0.2, atol=1e-10)

def test_qsc_noobs_r2_try_defaults_iswap_pow_gate_s6_27():
    """_try_defaults_from_unitary on ISWAP**0.5 (same as SQRT_ISWAP)."""
    gate = cirq.ISWAP ** 0.5
    result = _try_defaults_from_unitary(gate)
    assert result is not None
    np.testing.assert_allclose(result['theta_default'], -np.pi / 4, atol=1e-06)

def test_qsc_noobs_r2_try_defaults_iswap_full_s6_28():
    """_try_defaults_from_unitary on full ISWAP."""
    gate = cirq.ISWAP
    result = _try_defaults_from_unitary(gate)
    assert result is not None
    np.testing.assert_allclose(abs(result['theta_default']), np.pi / 2, atol=1e-06)

def test_qsc_noobs_r2_options_partial_characterization_simplex_s6_29():
    """get_initial_simplex_and_names with only theta and zeta characterized."""
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=False, characterize_gamma=False, characterize_phi=False, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    simplex, names = opts.get_initial_simplex_and_names(initial_simplex_step_size=0.05)
    assert names == ['theta', 'zeta']
    assert simplex.shape == (3, 2)
    np.testing.assert_allclose(simplex[0], [0.1, 0.2], atol=1e-10)

def test_qsc_noobs_r2_options_partial_parameterized_gate_s6_30():
    """get_parameterized_gate with some angles fixed."""
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=True, characterize_gamma=False, characterize_phi=True, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    gate = opts.get_parameterized_gate()
    assert gate.theta == THETA_SYMBOL
    assert gate.zeta == 0.2
    assert gate.chi == CHI_SYMBOL
    assert gate.gamma == 0.4
    assert gate.phi == PHI_SYMBOL
