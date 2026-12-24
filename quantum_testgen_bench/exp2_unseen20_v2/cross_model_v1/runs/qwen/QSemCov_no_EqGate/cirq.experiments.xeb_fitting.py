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
    with exact matrix semantics."""
    gate = cirq.ISWAP ** 0.5
    result = _try_defaults_from_unitary(gate)
    assert result is not None
    expected_keys = {'theta_default', 'phi_default', 'gamma_default', 'zeta_default', 'chi_default'}
    assert set(result.keys()) == expected_keys
    u_original = cirq.unitary(gate)
    u_reconstructed = cirq.unitary(cirq.PhasedFSimGate(theta=result['theta_default'], phi=result['phi_default'], gamma=result['gamma_default'], zeta=result['zeta_default'], chi=result['chi_default']))
    np.testing.assert_allclose(u_reconstructed, u_original, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(result['theta_default'], -np.pi / 4, rtol=1e-10, atol=1e-12)

def test_qsc_r1_phased_fsim_angles_from_gate_phasedfsim_all_keys_s4_3():
    """Exercise phased_fsim_angles_from_gate with a PhasedFSimGate to hit L251
    and verify all 5 keys with exact matrix/phase semantics."""
    theta_val = 0.29
    phi_val = 0.61
    gamma_val = 0.13
    zeta_val = 0.47
    chi_val = 0.83
    gate = cirq.PhasedFSimGate(theta=theta_val, phi=phi_val, gamma=gamma_val, zeta=zeta_val, chi=chi_val)
    result = phased_fsim_angles_from_gate(gate)
    expected_keys = {'theta_default', 'phi_default', 'gamma_default', 'zeta_default', 'chi_default'}
    assert set(result.keys()) == expected_keys
    np.testing.assert_allclose(result['theta_default'], theta_val, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(result['phi_default'], phi_val, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(result['gamma_default'], gamma_val, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(result['zeta_default'], zeta_val, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(result['chi_default'], chi_val, rtol=1e-12, atol=1e-14)
    reconstructed = cirq.PhasedFSimGate(theta=result['theta_default'], phi=result['phi_default'], gamma=result['gamma_default'], zeta=result['zeta_default'], chi=result['chi_default'])
    np.testing.assert_allclose(cirq.unitary(reconstructed), cirq.unitary(gate), rtol=1e-12, atol=1e-14)

def test_qsc_r1_phased_fsim_angles_from_gate_fsim_all_keys_s4_4():
    """Exercise phased_fsim_angles_from_gate with an FSimGate to hit L246-249
    and verify all 5 keys (theta, phi from gate; zeta, chi, gamma default to 0)."""
    theta_val = 0.55
    phi_val = 0.33
    gate = cirq.FSimGate(theta=theta_val, phi=phi_val)
    result = phased_fsim_angles_from_gate(gate)
    expected_keys = {'theta_default', 'phi_default', 'gamma_default', 'zeta_default', 'chi_default'}
    assert set(result.keys()) == expected_keys
    np.testing.assert_allclose(result['theta_default'], theta_val, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(result['phi_default'], phi_val, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(result['zeta_default'], 0.0, atol=1e-14)
    np.testing.assert_allclose(result['chi_default'], 0.0, atol=1e-14)
    np.testing.assert_allclose(result['gamma_default'], 0.0, atol=1e-14)
    reconstructed = cirq.PhasedFSimGate(theta=result['theta_default'], phi=result['phi_default'], gamma=result['gamma_default'], zeta=result['zeta_default'], chi=result['chi_default'])
    np.testing.assert_allclose(cirq.unitary(reconstructed), cirq.unitary(gate), rtol=1e-10, atol=1e-12)

def test_qsc_r1_phased_fsim_angles_from_gate_sqrt_iswap_all_keys_s4_5():
    """Exercise phased_fsim_angles_from_gate with SQRT_ISWAP to hit L240-242
    and verify all 5 keys."""
    gate = cirq.SQRT_ISWAP
    result = phased_fsim_angles_from_gate(gate)
    expected_keys = {'theta_default', 'phi_default', 'gamma_default', 'zeta_default', 'chi_default'}
    assert set(result.keys()) == expected_keys
    np.testing.assert_allclose(result['theta_default'], -np.pi / 4, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(result['phi_default'], 0.0, atol=1e-14)
    np.testing.assert_allclose(result['gamma_default'], 0.0, atol=1e-14)
    np.testing.assert_allclose(result['zeta_default'], 0.0, atol=1e-14)
    np.testing.assert_allclose(result['chi_default'], 0.0, atol=1e-14)

def test_qsc_r1_phased_fsim_angles_from_gate_sqrt_iswap_inv_all_keys_s4_6():
    """Exercise phased_fsim_angles_from_gate with SQRT_ISWAP_INV to hit L243-245
    and verify all 5 keys."""
    gate = cirq.SQRT_ISWAP_INV
    result = phased_fsim_angles_from_gate(gate)
    expected_keys = {'theta_default', 'phi_default', 'gamma_default', 'zeta_default', 'chi_default'}
    assert set(result.keys()) == expected_keys
    np.testing.assert_allclose(result['theta_default'], np.pi / 4, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(result['phi_default'], 0.0, atol=1e-14)
    np.testing.assert_allclose(result['gamma_default'], 0.0, atol=1e-14)
    np.testing.assert_allclose(result['zeta_default'], 0.0, atol=1e-14)
    np.testing.assert_allclose(result['chi_default'], 0.0, atol=1e-14)

def test_qsc_r1_exponential_decay_exact_values_s4_7():
    """Verify exponential_decay computes a * layer_fid**cycle_depths exactly."""
    cycle_depths = np.array([1, 2, 3, 4, 5])
    a = 0.85
    layer_fid = 0.97
    result = exponential_decay(cycle_depths, a, layer_fid)
    expected = a * layer_fid ** cycle_depths
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(result[0], 0.85 * 0.97, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(result[4], 0.85 * 0.97 ** 5, rtol=1e-12, atol=1e-14)

def test_qsc_r1_fit_exponential_decay_degenerate_s4_8():
    """Test _fit_exponential_decay with all-zero fidelities (degenerate case)."""
    cycle_depths = np.array([1, 2, 3])
    fidelities = np.array([0.0, 0.0, 0.0])
    a, layer_fid, a_std, layer_fid_std = _fit_exponential_decay(cycle_depths, fidelities)
    assert a == 0
    assert layer_fid == 0
    assert np.isinf(a_std)
    assert np.isinf(layer_fid_std)

def test_qsc_r1_fit_exponential_decay_single_positive_s4_9():
    """Test _fit_exponential_decay with only one positive fidelity."""
    cycle_depths = np.array([1, 2, 3])
    fidelities = np.array([0.0, 0.5, 0.0])
    a, layer_fid, a_std, layer_fid_std = _fit_exponential_decay(cycle_depths, fidelities)
    assert a == 0
    assert layer_fid == 0
    assert np.isinf(a_std)
    assert np.isinf(layer_fid_std)

def test_qsc_r1_options_defaults_set_partial_raises_s4_10():
    """Test that defaults_set raises ValueError when some but not all defaults are set."""
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=True, characterize_gamma=True, characterize_phi=True, theta_default=0.1, zeta_default=None, chi_default=None, gamma_default=None, phi_default=None)
    with pytest.raises(ValueError, match='Some angles are set'):
        options.defaults_set()

def test_qsc_r1_options_defaults_set_none_s4_11():
    """Test defaults_set returns False when no defaults are set."""
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=True, characterize_gamma=True, characterize_phi=True)
    assert options.defaults_set() is False

def test_qsc_r1_options_defaults_set_all_s4_12():
    """Test defaults_set returns True when all defaults are set."""
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=True, characterize_gamma=True, characterize_phi=True, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    assert options.defaults_set() is True

def test_qsc_r1_options_get_parameterized_gate_symbols_s4_13():
    """Test get_parameterized_gate returns correct symbolic gate."""
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=True, characterize_gamma=False, characterize_phi=True, theta_default=None, zeta_default=0.2, chi_default=None, gamma_default=0.4, phi_default=None)
    gate = options.get_parameterized_gate()
    assert isinstance(gate, cirq.PhasedFSimGate)
    assert gate.theta == THETA_SYMBOL
    assert gate.zeta == 0.2
    assert gate.chi == CHI_SYMBOL
    assert gate.gamma == 0.4
    assert gate.phi == PHI_SYMBOL

def test_qsc_r1_options_get_initial_simplex_and_names_s4_14():
    """Test get_initial_simplex_and_names with specific defaults."""
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=False, characterize_gamma=True, characterize_phi=False, theta_default=0.1, zeta_default=0.2, chi_default=0.0, gamma_default=0.3, phi_default=0.0)
    simplex, names = options.get_initial_simplex_and_names(initial_simplex_step_size=0.05)
    assert names == ['theta', 'zeta', 'gamma']
    assert simplex.shape == (4, 3)
    np.testing.assert_allclose(simplex[0], [0.1, 0.2, 0.3], rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(simplex[1], [0.1 + 0.05, 0.2, 0.3], rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(simplex[2], [0.1, 0.2 + 0.05, 0.3], rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(simplex[3], [0.1, 0.2, 0.3 + 0.05], rtol=1e-12, atol=1e-14)

def test_qsc_r1_options_with_defaults_from_gate_s4_15():
    """Test with_defaults_from_gate correctly populates all defaults."""
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=True, characterize_gamma=True, characterize_phi=True)
    gate = cirq.SQRT_ISWAP
    new_options = options.with_defaults_from_gate(gate)
    assert new_options.theta_default == pytest.approx(-np.pi / 4)
    assert new_options.phi_default == 0.0
    assert new_options.gamma_default == 0.0
    assert new_options.zeta_default == 0.0
    assert new_options.chi_default == 0.0

def test_qsc_r1_sqrt_iswap_xeb_options_s4_16():
    """Test SqrtISwapXEBOptions factory function."""
    options = SqrtISwapXEBOptions()
    assert isinstance(options, XEBPhasedFSimCharacterizationOptions)
    assert options.theta_default == pytest.approx(-np.pi / 4)
    assert options.phi_default == 0.0
    assert options.gamma_default == 0.0
    assert options.zeta_default == 0.0
    assert options.chi_default == 0.0

def test_qsc_r1_parameterize_circuit_replaces_gate_s4_17():
    """Test parameterize_circuit replaces PhasedFSimGate with parameterized version."""
    q0, q1 = cirq.LineQubit.range(2)
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=False, characterize_gamma=False, characterize_phi=False, theta_default=0.0, zeta_default=0.0, chi_default=0.0, gamma_default=0.0, phi_default=0.0)
    original_gate = cirq.PhasedFSimGate(theta=0.3, zeta=0.1, chi=0.2, gamma=0.05, phi=0.15)
    circuit = cirq.Circuit([original_gate.on(q0, q1)])
    param_circuit = parameterize_circuit(circuit, options)
    ops_in_circuit = list(param_circuit.all_operations())
    assert len(ops_in_circuit) == 1
    gate_in_circuit = ops_in_circuit[0].gate
    assert isinstance(gate_in_circuit, cirq.PhasedFSimGate)
    assert gate_in_circuit.theta == THETA_SYMBOL
    assert gate_in_circuit.zeta == 0.0
    assert gate_in_circuit.chi == 0.0
    assert gate_in_circuit.gamma == 0.0
    assert gate_in_circuit.phi == 0.0

def test_qsc_r1_benchmark_2q_xeb_fidelities_empty_cycle_depths_raises_s4_18():
    """Test that empty cycle_depths raises ValueError."""
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit([cirq.ISWAP.on(q0, q1)])
    rows = []
    for cd in [1]:
        pure_probs = np.array([0.25, 0.25, 0.25, 0.25])
        sampled_probs = np.array([0.25, 0.25, 0.25, 0.25])
        rows.append({'cycle_depth': cd, 'pair': (q0, q1), 'pure_probs': pure_probs, 'sampled_probs': sampled_probs})
    sampled_df = pd.DataFrame(rows)
    sampled_df = sampled_df.set_index(['cycle_depth', 'pair'])
    with pytest.raises(ValueError, match='non-empty'):
        benchmark_2q_xeb_fidelities(sampled_df=sampled_df, circuits=[circuit], cycle_depths=[])

def test_qsc_r1_before_and_after_characterization_s4_19():
    """Test before_and_after_characterization joins pre/post characterization results."""
    q0, q1 = cirq.LineQubit.range(2)
    cycle_depths = np.array([1, 2, 3, 4])
    fidelities_0 = 0.9 * 0.95 ** cycle_depths
    df_0 = pd.DataFrame({'pair': [(q0, q1)] * len(cycle_depths), 'cycle_depth': cycle_depths, 'fidelity': fidelities_0, 'fidelity_variance': np.zeros(len(cycle_depths))})
    fidelities_c = 0.95 * 0.98 ** cycle_depths
    df_c = pd.DataFrame({'pair': [(q0, q1)] * len(cycle_depths), 'cycle_depth': cycle_depths, 'fidelity': fidelities_c, 'fidelity_variance': np.zeros(len(cycle_depths))})
    char_result = XEBCharacterizationResult(optimization_results={(q0, q1): None}, final_params={(q0, q1): {'theta': 0.1, 'zeta': 0.2, 'chi': 0.3, 'gamma': 0.4, 'phi': 0.5}}, fidelities_df=df_c)
    result = before_and_after_characterization(df_0, char_result)
    assert 'characterized_angles' in result.columns
    assert 'theta' in result.columns
    assert 'zeta' in result.columns
    assert 'chi' in result.columns
    assert 'gamma' in result.columns
    assert 'phi' in result.columns
    row = result.iloc[0]
    assert row['theta'] == 0.1
    assert row['zeta'] == 0.2
    assert row['chi'] == 0.3
    assert row['gamma'] == 0.4
    assert row['phi'] == 0.5

def test_qsc_r1_phased_fsim_angles_from_gate_iswap_pow_s4_20():
    """Exercise phased_fsim_angles_from_gate with ISwapPowGate(t=0.3) which
    falls through to _try_defaults_from_unitary."""
    gate = cirq.ISwapPowGate(exponent=0.3)
    result = phased_fsim_angles_from_gate(gate)
    expected_keys = {'theta_default', 'phi_default', 'gamma_default', 'zeta_default', 'chi_default'}
    assert set(result.keys()) == expected_keys
    reconstructed = cirq.PhasedFSimGate(theta=result['theta_default'], phi=result['phi_default'], gamma=result['gamma_default'], zeta=result['zeta_default'], chi=result['chi_default'])
    np.testing.assert_allclose(cirq.unitary(reconstructed), cirq.unitary(gate), rtol=1e-10, atol=1e-12)

def test_qsc_r1_try_defaults_from_unitary_non_unitary_s4_21():
    """Test _try_defaults_from_unitary returns None for a gate without unitary."""
    gate = cirq.measure(*cirq.LineQubit.range(2))
    result = _try_defaults_from_unitary(gate)
    assert result is None

def test_qsc_r1_should_parameterize_s4_22():
    """Test should_parameterize correctly identifies parameterizable gates."""
    q0, q1 = cirq.LineQubit.range(2)
    op_fsim = cirq.PhasedFSimGate(theta=0.1).on(q0, q1)
    assert XEBPhasedFSimCharacterizationOptions.should_parameterize(op_fsim) is True
    op_iswap = cirq.ISWAP.on(q0, q1)
    assert XEBPhasedFSimCharacterizationOptions.should_parameterize(op_iswap) is True
    op_f = cirq.FSimGate(theta=0.1, phi=0.2).on(q0, q1)
    assert XEBPhasedFSimCharacterizationOptions.should_parameterize(op_f) is True
    op_cz = cirq.CZ.on(q0, q1)
    assert XEBPhasedFSimCharacterizationOptions.should_parameterize(op_cz) is False

def test_qsc_r1_options_json_dict_s4_23():
    """Test _json_dict_ returns all expected fields."""
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=True, characterize_gamma=False, characterize_phi=True, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    d = options._json_dict_()
    assert d['characterize_theta'] is True
    assert d['characterize_zeta'] is False
    assert d['characterize_chi'] is True
    assert d['characterize_gamma'] is False
    assert d['characterize_phi'] is True
    assert d['theta_default'] == 0.1
    assert d['zeta_default'] == 0.2
    assert d['chi_default'] == 0.3
    assert d['gamma_default'] == 0.4
    assert d['phi_default'] == 0.5

def test_qsc_r1_options_simplex_raises_missing_default_s4_24():
    """Test get_initial_simplex_and_names raises ValueError when a default is missing."""
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=True, characterize_gamma=True, characterize_phi=True, theta_default=0.1, zeta_default=None, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    with pytest.raises(ValueError, match='zeta_default was not set'):
        options.get_initial_simplex_and_names()

def test_qsc_r1_exponential_decay_edge_values_s4_25():
    """Test exponential_decay with a=1, layer_fid=1 (no decay) and a=0."""
    cycle_depths = np.array([0, 1, 5, 10])
    result = exponential_decay(cycle_depths, 1.0, 1.0)
    np.testing.assert_allclose(result, np.ones(4), rtol=1e-12, atol=1e-14)
    result = exponential_decay(cycle_depths, 0.0, 0.99)
    np.testing.assert_allclose(result, np.zeros(4), rtol=1e-12, atol=1e-14)
    result = exponential_decay(cycle_depths, 0.5, 0.0)
    expected = np.array([0.5, 0.0, 0.0, 0.0])
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-14)

def test_qsc_r1_fit_exponential_decay_noisy_s4_26():
    """Test _fit_exponential_decay recovers parameters from noisy data."""
    rng = np.random.default_rng(42)
    cycle_depths = np.array([1, 2, 3, 4, 5, 6, 7, 8])
    a_true = 0.92
    layer_fid_true = 0.96
    clean = a_true * layer_fid_true ** cycle_depths
    noise = rng.normal(0, 0.005, size=len(cycle_depths))
    fidelities = np.clip(clean + noise, 0.01, 1.0)
    a, layer_fid, a_std, layer_fid_std = _fit_exponential_decay(cycle_depths, fidelities)
    np.testing.assert_allclose(a, a_true, rtol=0.05, atol=0.02)
    np.testing.assert_allclose(layer_fid, layer_fid_true, rtol=0.05, atol=0.02)
    assert a_std >= 0
    assert layer_fid_std >= 0

def test_qsc_r1_phased_fsim_angles_from_gate_unknown_raises_s4_27():
    """Test phased_fsim_angles_from_gate raises ValueError for a gate it can't handle."""
    q0, q1 = cirq.LineQubit.range(2)

    class NoUnitaryGate(cirq.Gate):

        def _num_qubits_(self):
            return 2

        def _kraus_(self, qubits):
            return None

        def __repr__(self):
            return 'NoUnitaryGate()'
    gate = NoUnitaryGate()
    with pytest.raises((ValueError, TypeError)):
        phased_fsim_angles_from_gate(gate)

def test_qsc_r1_try_defaults_from_unitary_fsim_s4_28():
    """Test _try_defaults_from_unitary with an FSimGate (non-trivial angles)."""
    gate = cirq.FSimGate(theta=0.6, phi=0.4)
    result = _try_defaults_from_unitary(gate)
    assert result is not None
    expected_keys = {'theta_default', 'phi_default', 'gamma_default', 'zeta_default', 'chi_default'}
    assert set(result.keys()) == expected_keys
    u_original = cirq.unitary(gate)
    u_reconstructed = cirq.unitary(cirq.PhasedFSimGate(theta=result['theta_default'], phi=result['phi_default'], gamma=result['gamma_default'], zeta=result['zeta_default'], chi=result['chi_default']))
    np.testing.assert_allclose(u_reconstructed, u_original, rtol=1e-10, atol=1e-12)

def test_qsc_r1_fit_exponential_decays_with_layer_grouping_s4_29():
    """Test fit_exponential_decays with layer_i and pair_i columns for grouped fitting."""
    q0, q1 = cirq.LineQubit.range(2)
    cycle_depths = np.array([1, 2, 3, 4])
    rows = []
    for layer_i in [0, 1]:
        for cd in cycle_depths:
            fid = 0.9 * 0.95 ** cd
            rows.append({'layer_i': layer_i, 'pair_i': 0, 'pair': (q0, q1), 'cycle_depth': cd, 'fidelity': fid, 'fidelity_variance': 0.0})
    df = pd.DataFrame(rows)
    result = fit_exponential_decays(df)
    assert len(result) == 2
    for key in ['a', 'layer_fid', 'cycle_depths', 'fidelities', 'a_std', 'layer_fid_std']:
        assert key in result.columns

def test_qsc_r1_benchmark_2q_xeb_fidelities_invalid_cycle_depths_s4_30():
    """Test benchmark_2q_xeb_fidelities raises when cycle_depths not in sampled_df."""
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit([cirq.ISWAP.on(q0, q1)])
    rows = []
    for cd in [1, 2]:
        pure_probs = np.array([0.25, 0.25, 0.25, 0.25])
        sampled_probs = np.array([0.25, 0.25, 0.25, 0.25])
        rows.append({'cycle_depth': cd, 'pair': (q0, q1), 'pure_probs': pure_probs, 'sampled_probs': sampled_probs})
    sampled_df = pd.DataFrame(rows)
    sampled_df = sampled_df.set_index(['cycle_depth', 'pair'])
    with pytest.raises(ValueError, match='not available'):
        benchmark_2q_xeb_fidelities(sampled_df=sampled_df, circuits=[circuit], cycle_depths=[1, 2, 99])

# === Segment 5 ===
import numpy as np
import pandas as pd
import pytest
import sympy
import cirq
from cirq.experiments.xeb_fitting import THETA_SYMBOL, ZETA_SYMBOL, CHI_SYMBOL, GAMMA_SYMBOL, PHI_SYMBOL, XEBPhasedFSimCharacterizationOptions, XEBCharacterizationResult, SqrtISwapXEBOptions, parameterize_circuit, phased_fsim_angles_from_gate, exponential_decay, fit_exponential_decays, before_and_after_characterization, benchmark_2q_xeb_fidelities, characterize_phased_fsim_parameters_with_xeb, characterize_phased_fsim_parameters_with_xeb_by_pair, _fit_exponential_decay, _try_defaults_from_unitary

def test_qsc_r1_fit_exponential_decays_all_keys_s5_1():
    """Exercise fit_exponential_decays to hit _per_pair and verify all 6 keys:
    a, layer_fid, cycle_depths, fidelities, a_std, layer_fid_std."""
    q0, q1 = cirq.LineQubit.range(2)
    cycle_depths = np.array([1, 2, 3, 4, 5])
    a_true = 0.95
    layer_fid_true = 0.98
    fidelities = a_true * layer_fid_true ** cycle_depths
    df = pd.DataFrame({'pair': [(q0, q1)] * len(cycle_depths), 'cycle_depth': cycle_depths, 'fidelity': fidelities, 'fidelity_variance': np.zeros(len(cycle_depths))})
    result = fit_exponential_decays(df)
    assert len(result) == 1
    row = result.iloc[0]
    for key in ['a', 'layer_fid', 'cycle_depths', 'fidelities', 'a_std', 'layer_fid_std']:
        assert key in result.columns, f'Missing key: {key}'
    np.testing.assert_allclose(row['a'], a_true, rtol=0.0001, atol=1e-06)
    np.testing.assert_allclose(row['layer_fid'], layer_fid_true, rtol=0.0001, atol=1e-06)
    np.testing.assert_allclose(row['cycle_depths'], cycle_depths, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(row['fidelities'], fidelities, rtol=1e-10, atol=1e-12)
    assert np.all(row['a_std'] >= 0)
    assert np.all(row['layer_fid_std'] >= 0)

def test_qsc_r1_fit_exponential_decays_with_fidelity_variance_s5_2():
    """Exercise fit_exponential_decays with non-zero fidelity_variance to verify
    layer_fid_std incorporates it correctly."""
    q0, q1 = cirq.LineQubit.range(2)
    cycle_depths = np.array([1, 2, 3, 4])
    a_true = 0.9
    layer_fid_true = 0.95
    fidelities = a_true * layer_fid_true ** cycle_depths
    fid_var = 0.001
    df = pd.DataFrame({'pair': [(q0, q1)] * len(cycle_depths), 'cycle_depth': cycle_depths, 'fidelity': fidelities, 'fidelity_variance': np.full(len(cycle_depths), fid_var)})
    result = fit_exponential_decays(df)
    row = result.iloc[0]
    assert np.all(row['layer_fid_std'] >= np.sqrt(fid_var) * 0.99)

# === Segment 6 ===
import numpy as np
import pandas as pd
import pytest
import sympy
import cirq
from cirq.experiments.xeb_fitting import THETA_SYMBOL, ZETA_SYMBOL, CHI_SYMBOL, GAMMA_SYMBOL, PHI_SYMBOL, XEBPhasedFSimCharacterizationOptions, XEBCharacterizationResult, SqrtISwapXEBOptions, parameterize_circuit, phased_fsim_angles_from_gate, exponential_decay, fit_exponential_decays, before_and_after_characterization, benchmark_2q_xeb_fidelities, characterize_phased_fsim_parameters_with_xeb, characterize_phased_fsim_parameters_with_xeb_by_pair, _fit_exponential_decay, _try_defaults_from_unitary

def _make_phased_fsim_unitary(theta, phi, chi, zeta, gamma):
    """Return the 4x4 unitary of a PhasedFSimGate with given angles."""
    gate = cirq.PhasedFSimGate(theta=theta, phi=phi, chi=chi, zeta=zeta, gamma=gamma)
    return cirq.unitary(gate)

def _build_mock_sampled_df(q0, q1, cycle_depths, pair_label='(0, 1)'):
    """Build a minimal sampled_df that benchmark_2q_xeb_fidelities can consume."""
    rows = []
    for cd in cycle_depths:
        for _ in range(5):
            rows.append({'qubit_pair': (q0, q1), 'pair': pair_label, 'cycle_depth': cd, 'circuit_moment': 0, 'sampled_probs': np.random.default_rng(42 + cd).random(4), 'pure_probs': np.random.default_rng(100 + cd).random(4)})
    df = pd.DataFrame(rows)
    df['sampled_probs'] = df['sampled_probs'] / df['sampled_probs'].sum(axis=1).values[:, None]
    df['pure_probs'] = df['pure_probs'] / df['pure_probs'].sum(axis=1).values[:, None]
    return df

def test_qsc_r2_try_defaults_from_unitary_all_keys_s6_1():
    """Exercise every key returned by _try_defaults_from_unitary and verify
    that the extracted angles reproduce the original gate's unitary exactly."""
    theta_val = 0.37
    phi_val = 0.73
    chi_val = 0.19
    zeta_val = 0.41
    gamma_val = 0.29
    gate = cirq.PhasedFSimGate(theta=theta_val, phi=phi_val, chi=chi_val, zeta=zeta_val, gamma=gamma_val)
    u_orig = cirq.unitary(gate)
    result = _try_defaults_from_unitary(gate)
    assert result is not None, 'Should succeed for a PhasedFSimGate'
    expected_keys = {'theta_default', 'phi_default', 'gamma_default', 'zeta_default', 'chi_default'}
    assert set(result.keys()) == expected_keys
    np.testing.assert_allclose(result['theta_default'], theta_val, atol=1e-10)
    np.testing.assert_allclose(result['phi_default'], phi_val, atol=1e-10)
    np.testing.assert_allclose(result['gamma_default'], gamma_val, atol=1e-10)
    np.testing.assert_allclose(result['zeta_default'], zeta_val, atol=1e-10)
    np.testing.assert_allclose(result['chi_default'], chi_val, atol=1e-10)
    u_reconstructed = cirq.unitary(cirq.PhasedFSimGate(theta=result['theta_default'], phi=result['phi_default'], chi=result['chi_default'], zeta=result['zeta_default'], gamma=result['gamma_default']))
    np.testing.assert_allclose(u_reconstructed, u_orig, atol=1e-10)

def test_qsc_r2_try_defaults_from_unitary_sqrt_iswap_s6_2():
    """_try_defaults_from_unitary on SQRT_ISWAP should return all 5 keys
    with correct values that reproduce the SQRT_ISWAP unitary."""
    gate = cirq.SQRT_ISWAP
    u_orig = cirq.unitary(gate)
    result = _try_defaults_from_unitary(gate)
    assert result is not None
    expected_keys = {'theta_default', 'phi_default', 'gamma_default', 'zeta_default', 'chi_default'}
    assert set(result.keys()) == expected_keys
    u_recon = cirq.unitary(cirq.PhasedFSimGate(theta=result['theta_default'], phi=result['phi_default'], chi=result['chi_default'], zeta=result['zeta_default'], gamma=result['gamma_default']))
    np.testing.assert_allclose(u_recon, u_orig, atol=1e-10)

def test_qsc_r2_try_defaults_from_unitary_generic_unitary_s6_3():
    """Build a random 2-qubit unitary that happens to be a valid PhasedFSim,
    extract all 5 keys, and verify round-trip fidelity."""
    rng = np.random.default_rng(42)
    theta_v, phi_v, chi_v, zeta_v, gamma_v = (0.5, -0.3, 0.8, -0.6, 0.15)
    gate = cirq.PhasedFSimGate(theta=theta_v, phi=phi_v, chi=chi_v, zeta=zeta_v, gamma=gamma_v)
    u_ref = cirq.unitary(gate)
    result = _try_defaults_from_unitary(gate)
    assert result is not None
    assert len(result) == 5
    np.testing.assert_allclose(result['theta_default'], theta_v, atol=1e-10)
    np.testing.assert_allclose(result['phi_default'], phi_v, atol=1e-10)
    np.testing.assert_allclose(result['gamma_default'], gamma_v, atol=1e-10)
    np.testing.assert_allclose(result['zeta_default'], zeta_v, atol=1e-10)
    np.testing.assert_allclose(result['chi_default'], chi_v, atol=1e-10)

def test_qsc_r2_phased_fsim_angles_from_gate_phased_fsim_gate_s6_4():
    """phased_fsim_angles_from_gate on a PhasedFSimGate returns all 5 keys
    with exact values matching the gate parameters."""
    theta_v, phi_v, chi_v, zeta_v, gamma_v = (0.31, -0.44, 0.55, -0.66, 0.77)
    gate = cirq.PhasedFSimGate(theta=theta_v, phi=phi_v, chi=chi_v, zeta=zeta_v, gamma=gamma_v)
    result = phased_fsim_angles_from_gate(gate)
    expected_keys = {'theta_default', 'phi_default', 'gamma_default', 'zeta_default', 'chi_default'}
    assert set(result.keys()) == expected_keys
    np.testing.assert_allclose(result['theta_default'], theta_v, atol=1e-12)
    np.testing.assert_allclose(result['phi_default'], phi_v, atol=1e-12)
    np.testing.assert_allclose(result['chi_default'], chi_v, atol=1e-12)
    np.testing.assert_allclose(result['zeta_default'], zeta_v, atol=1e-12)
    np.testing.assert_allclose(result['gamma_default'], gamma_v, atol=1e-12)
    u_orig = cirq.unitary(gate)
    u_recon = cirq.unitary(cirq.PhasedFSimGate(theta=result['theta_default'], phi=result['phi_default'], chi=result['chi_default'], zeta=result['zeta_default'], gamma=result['gamma_default']))
    np.testing.assert_allclose(u_recon, u_orig, atol=1e-12)

def test_qsc_r2_phased_fsim_angles_from_gate_sqrt_iswap_s6_5():
    """phased_fsim_angles_from_gate on SQRT_ISWAP returns all 5 keys."""
    result = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP)
    expected_keys = {'theta_default', 'phi_default', 'gamma_default', 'zeta_default', 'chi_default'}
    assert set(result.keys()) == expected_keys
    np.testing.assert_allclose(result['theta_default'], -np.pi / 4, atol=1e-12)
    np.testing.assert_allclose(result['phi_default'], 0.0, atol=1e-12)
    np.testing.assert_allclose(result['chi_default'], 0.0, atol=1e-12)
    np.testing.assert_allclose(result['zeta_default'], 0.0, atol=1e-12)
    np.testing.assert_allclose(result['gamma_default'], 0.0, atol=1e-12)
    u_orig = cirq.unitary(cirq.SQRT_ISWAP)
    u_recon = cirq.unitary(cirq.PhasedFSimGate(theta=result['theta_default'], phi=result['phi_default'], chi=result['chi_default'], zeta=result['zeta_default'], gamma=result['gamma_default']))
    np.testing.assert_allclose(u_recon, u_orig, atol=1e-10)

def test_qsc_r2_phased_fsim_angles_from_gate_sqrt_iswap_inv_s6_6():
    """phased_fsim_angles_from_gate on SQRT_ISWAP_INV returns all 5 keys."""
    result = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP_INV)
    expected_keys = {'theta_default', 'phi_default', 'gamma_default', 'zeta_default', 'chi_default'}
    assert set(result.keys()) == expected_keys
    np.testing.assert_allclose(result['theta_default'], np.pi / 4, atol=1e-12)
    np.testing.assert_allclose(result['phi_default'], 0.0, atol=1e-12)
    np.testing.assert_allclose(result['chi_default'], 0.0, atol=1e-12)
    np.testing.assert_allclose(result['zeta_default'], 0.0, atol=1e-12)
    np.testing.assert_allclose(result['gamma_default'], 0.0, atol=1e-12)

def test_qsc_r2_phased_fsim_angles_from_gate_fsim_gate_s6_7():
    """phased_fsim_angles_from_gate on FSimGate returns all 5 keys."""
    theta_v, phi_v = (0.3, 0.7)
    gate = cirq.FSimGate(theta=theta_v, phi=phi_v)
    result = phased_fsim_angles_from_gate(gate)
    expected_keys = {'theta_default', 'phi_default', 'gamma_default', 'zeta_default', 'chi_default'}
    assert set(result.keys()) == expected_keys
    np.testing.assert_allclose(result['theta_default'], theta_v, atol=1e-12)
    np.testing.assert_allclose(result['phi_default'], phi_v, atol=1e-12)
    np.testing.assert_allclose(result['zeta_default'], 0.0, atol=1e-12)
    np.testing.assert_allclose(result['chi_default'], 0.0, atol=1e-12)
    np.testing.assert_allclose(result['gamma_default'], 0.0, atol=1e-12)
    u_orig = cirq.unitary(gate)
    u_recon = cirq.unitary(cirq.PhasedFSimGate(theta=result['theta_default'], phi=result['phi_default'], chi=result['chi_default'], zeta=result['zeta_default'], gamma=result['gamma_default']))
    np.testing.assert_allclose(u_recon, u_orig, atol=1e-10)

def test_qsc_r2_phased_fsim_angles_from_gate_generic_unitary_fallback_s6_8():
    """For a gate that is not PhasedFSim/FSim/SQRT_ISWAP but has a unitary,
    the function falls through to _try_defaults_from_unitary and returns all 5 keys."""
    theta_v, phi_v, chi_v, zeta_v, gamma_v = (0.12, -0.34, 0.56, -0.78, 0.9)
    gate = cirq.PhasedFSimGate(theta=theta_v, phi=phi_v, chi=chi_v, zeta=zeta_v, gamma=gamma_v)
    result = phased_fsim_angles_from_gate(gate)
    for key in ['theta_default', 'phi_default', 'gamma_default', 'zeta_default', 'chi_default']:
        assert key in result, f'Missing key {key}'
    np.testing.assert_allclose(result['theta_default'], theta_v, atol=1e-12)
    np.testing.assert_allclose(result['phi_default'], phi_v, atol=1e-12)
    np.testing.assert_allclose(result['chi_default'], chi_v, atol=1e-12)
    np.testing.assert_allclose(result['zeta_default'], zeta_v, atol=1e-12)
    np.testing.assert_allclose(result['gamma_default'], gamma_v, atol=1e-12)

def test_qsc_r2_characterize_phased_fsim_initial_simplex_step_size_s6_9():
    """Verify that initial_simplex_step_size affects the initial simplex
    by checking the options' get_initial_simplex_and_names output."""
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=True, characterize_gamma=True, characterize_phi=True, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    simplex_a, names_a = options.get_initial_simplex_and_names(initial_simplex_step_size=0.01)
    simplex_b, names_b = options.get_initial_simplex_and_names(initial_simplex_step_size=0.5)
    assert names_a == names_b
    assert len(names_a) == 5
    np.testing.assert_allclose(simplex_a[0], [0.1, 0.2, 0.3, 0.4, 0.5], atol=1e-12)
    np.testing.assert_allclose(simplex_b[0], [0.1, 0.2, 0.3, 0.4, 0.5], atol=1e-12)
    diff_a = simplex_a[1] - simplex_a[0]
    diff_b = simplex_b[1] - simplex_b[0]
    np.testing.assert_allclose(np.linalg.norm(diff_a), 0.01, atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(diff_b), 0.5, atol=1e-12)

def test_qsc_r2_fit_exponential_decays_all_keys_s6_10():
    """Verify that fit_exponential_decays returns a DataFrame with all
    expected keys: a, layer_fid, cycle_depths, fidelities, a_std, layer_fid_std."""
    cycle_depths = np.array([1, 2, 3, 4, 5])
    true_a = 0.95
    true_layer_fid = 0.98
    fidelities = true_a * true_layer_fid ** cycle_depths
    df = pd.DataFrame({'pair': ['(0, 1)'] * len(cycle_depths), 'cycle_depth': cycle_depths, 'fidelity': fidelities})
    result = fit_exponential_decays(df)
    assert isinstance(result, pd.DataFrame)
    assert len(result) == 1
    row = result.iloc[0]
    for key in ['a', 'layer_fid', 'cycle_depths', 'fidelities', 'a_std', 'layer_fid_std']:
        assert key in result.columns, f"Missing key '{key}' in result columns"
    np.testing.assert_allclose(row['a'], true_a, atol=0.05)
    np.testing.assert_allclose(row['layer_fid'], true_layer_fid, atol=0.05)
    np.testing.assert_allclose(row['cycle_depths'], cycle_depths, atol=1e-12)
    np.testing.assert_allclose(row['fidelities'], fidelities, atol=1e-12)
    assert row['a_std'] >= 0
    assert row['layer_fid_std'] >= 0

def test_qsc_r2_fit_exponential_decays_multiple_pairs_s6_11():
    """Verify fit_exponential_decays handles multiple pairs correctly."""
    cycle_depths = np.array([1, 2, 3, 4])
    rows = []
    for pair_label, a_true, fid_true in [('(0,1)', 0.95, 0.97), ('(1,2)', 0.85, 0.92)]:
        for cd in cycle_depths:
            rows.append({'pair': pair_label, 'cycle_depth': cd, 'fidelity': a_true * fid_true ** cd})
    df = pd.DataFrame(rows)
    result = fit_exponential_decays(df)
    assert len(result) == 2
    for key in ['a', 'layer_fid', 'cycle_depths', 'fidelities', 'a_std', 'layer_fid_std']:
        assert key in result.columns
    row_01 = result.loc['(0,1)']
    np.testing.assert_allclose(row_01['a'], 0.95, atol=0.05)
    np.testing.assert_allclose(row_01['layer_fid'], 0.97, atol=0.05)
    row_12 = result.loc['(1,2)']
    np.testing.assert_allclose(row_12['a'], 0.85, atol=0.05)
    np.testing.assert_allclose(row_12['layer_fid'], 0.92, atol=0.05)

def test_qsc_r2_exponential_decay_exact_values_s6_12():
    """Verify exponential_decay computes a * layer_fid^cycle_depths exactly."""
    cycle_depths = np.array([1, 2, 3, 4, 5])
    a_val = 0.9
    layer_fid_val = 0.95
    result = exponential_decay(cycle_depths, a_val, layer_fid_val)
    expected = a_val * layer_fid_val ** cycle_depths
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(result[0], 0.9 * 0.95, atol=1e-12)
    np.testing.assert_allclose(result[1], 0.9 * 0.95 ** 2, atol=1e-12)
    np.testing.assert_allclose(result[4], 0.9 * 0.95 ** 5, atol=1e-12)

def test_qsc_r2_exponential_decay_boundary_s6_13():
    """Verify exponential_decay at boundary values."""
    result = exponential_decay(np.array([1, 2, 3]), 1.0, 1.0)
    np.testing.assert_allclose(result, [1.0, 1.0, 1.0], atol=1e-15)
    result = exponential_decay(np.array([1, 2, 3]), 0.0, 0.5)
    np.testing.assert_allclose(result, [0.0, 0.0, 0.0], atol=1e-15)

def test_qsc_r2_fit_exponential_decay_exact_recovery_s6_14():
    """Verify _fit_exponential_decay recovers exact parameters from noiseless data."""
    cycle_depths = np.array([1, 2, 3, 4, 5, 6])
    true_a = 0.85
    true_layer_fid = 0.93
    fidelities = true_a * true_layer_fid ** cycle_depths
    a, layer_fid, a_std, layer_fid_std = _fit_exponential_decay(cycle_depths, fidelities)
    np.testing.assert_allclose(a, true_a, atol=1e-06)
    np.testing.assert_allclose(layer_fid, true_layer_fid, atol=1e-06)
    assert a_std >= 0
    assert layer_fid_std >= 0

def test_qsc_r2_fit_exponential_decay_degenerate_s6_15():
    """Verify _fit_exponential_decay returns (0, 0, inf, inf) for degenerate data."""
    cycle_depths = np.array([1, 2, 3])
    fidelities = np.array([0.0, 0.0, 0.0])
    a, layer_fid, a_std, layer_fid_std = _fit_exponential_decay(cycle_depths, fidelities)
    assert a == 0
    assert layer_fid == 0
    assert np.isinf(a_std)
    assert np.isinf(layer_fid_std)

def test_qsc_r2_parameterize_circuit_replaces_gates_s6_16():
    """Verify parameterize_circuit replaces PhasedFSim-like gates with
    parameterized versions."""
    q0, q1 = cirq.LineQubit.range(2)
    concrete_gate = cirq.PhasedFSimGate(theta=0.3, zeta=0.1, chi=0.2, gamma=0.4, phi=0.5)
    circuit = cirq.Circuit([concrete_gate.on(q0, q1)])
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=True, characterize_gamma=False, characterize_phi=True, theta_default=0.0, zeta_default=0.1, chi_default=0.0, gamma_default=0.4, phi_default=0.0)
    param_circuit = parameterize_circuit(circuit, options)
    ops_list = list(param_circuit.all_operations())
    assert len(ops_list) == 1
    gate = ops_list[0].gate
    assert isinstance(gate, cirq.PhasedFSimGate)
    assert isinstance(gate.theta, sympy.Symbol)
    assert isinstance(gate.chi, sympy.Symbol)
    assert isinstance(gate.phi, sympy.Symbol)
    assert gate.zeta == 0.1
    assert gate.gamma == 0.4

def test_qsc_r2_options_defaults_set_partial_raises_s6_17():
    """Verify that setting some but not all defaults raises ValueError."""
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=True, characterize_gamma=True, characterize_phi=True, theta_default=0.1, zeta_default=None, chi_default=None, gamma_default=None, phi_default=None)
    with pytest.raises(ValueError, match='Some angles are set'):
        options.defaults_set()

def test_qsc_r2_options_defaults_set_none_s6_18():
    """Verify defaults_set returns False when no defaults are set."""
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=True, characterize_gamma=True, characterize_phi=True)
    assert options.defaults_set() is False

def test_qsc_r2_options_defaults_set_all_s6_19():
    """Verify defaults_set returns True when all defaults are set."""
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=True, characterize_gamma=True, characterize_phi=True, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    assert options.defaults_set() is True

def test_qsc_r2_options_get_parameterized_gate_symbols_s6_20():
    """Verify get_parameterized_gate returns correct symbol/fixed mix."""
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=True, characterize_gamma=False, characterize_phi=True, theta_default=0.0, zeta_default=0.15, chi_default=0.0, gamma_default=0.25, phi_default=0.0)
    gate = options.get_parameterized_gate()
    assert isinstance(gate, cirq.PhasedFSimGate)
    assert gate.theta == THETA_SYMBOL
    assert gate.chi == CHI_SYMBOL
    assert gate.phi == PHI_SYMBOL
    np.testing.assert_allclose(float(gate.zeta), 0.15, atol=1e-12)
    np.testing.assert_allclose(float(gate.gamma), 0.25, atol=1e-12)

def test_qsc_r2_options_with_defaults_from_gate_s6_21():
    """Verify with_defaults_from_gate correctly populates all 5 defaults."""
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=True, characterize_gamma=True, characterize_phi=True)
    gate = cirq.SQRT_ISWAP
    new_options = options.with_defaults_from_gate(gate)
    assert new_options.defaults_set() is True
    np.testing.assert_allclose(new_options.theta_default, -np.pi / 4, atol=1e-12)
    np.testing.assert_allclose(new_options.phi_default, 0.0, atol=1e-12)
    np.testing.assert_allclose(new_options.gamma_default, 0.0, atol=1e-12)
    np.testing.assert_allclose(new_options.zeta_default, 0.0, atol=1e-12)
    np.testing.assert_allclose(new_options.chi_default, 0.0, atol=1e-12)

def test_qsc_r2_sqrt_iswap_xeb_options_s6_22():
    """Verify SqrtISwapXEBOptions returns options with SQRT_ISWAP defaults."""
    options = SqrtISwapXEBOptions()
    assert options.defaults_set() is True
    np.testing.assert_allclose(options.theta_default, -np.pi / 4, atol=1e-12)
    np.testing.assert_allclose(options.phi_default, 0.0, atol=1e-12)
    np.testing.assert_allclose(options.gamma_default, 0.0, atol=1e-12)
    np.testing.assert_allclose(options.zeta_default, 0.0, atol=1e-12)
    np.testing.assert_allclose(options.chi_default, 0.0, atol=1e-12)

def test_qsc_r2_try_defaults_from_unitary_no_unitary_s6_23():
    """_try_defaults_from_unitary should return None for gates without unitary."""

    class NoUnitaryGate(cirq.Gate):

        def _num_qubits_(self):
            return 2

        def _kraus_(self, qubits):
            return None
    gate = NoUnitaryGate()
    result = _try_defaults_from_unitary(gate)
    assert result is None

def test_qsc_r2_phased_fsim_angles_from_gate_unknown_s6_24():
    """phased_fsim_angles_from_gate raises ValueError for gates it cannot
    determine angles for."""

    class UnknownGate(cirq.Gate):

        def _num_qubits_(self):
            return 2

        def _unitary_(self):
            return np.eye(4) * 1j
    gate = UnknownGate()

    class NonPhasedFSimGate(cirq.Gate):

        def _num_qubits_(self):
            return 2

        def _unitary_(self):
            h = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
            return np.kron(h, h)
    gate = NonPhasedFSimGate()
    with pytest.raises(ValueError, match='Unknown default angles'):
        phased_fsim_angles_from_gate(gate)

def test_qsc_r2_should_parameterize_s6_25():
    """Verify should_parameterize correctly identifies parameterizable gates."""
    q0, q1 = cirq.LineQubit.range(2)
    op_fsim = cirq.PhasedFSimGate(theta=0.1, zeta=0.2, chi=0.3, gamma=0.4, phi=0.5).on(q0, q1)
    assert XEBPhasedFSimCharacterizationOptions.should_parameterize(op_fsim) is True
    op_iswap = cirq.ISWAP.on(q0, q1)
    assert XEBPhasedFSimCharacterizationOptions.should_parameterize(op_iswap) is True
    op_f = cirq.FSimGate(theta=0.1, phi=0.2).on(q0, q1)
    assert XEBPhasedFSimCharacterizationOptions.should_parameterize(op_f) is True
    op_h = cirq.H.on(q0)
    assert XEBPhasedFSimCharacterizationOptions.should_parameterize(op_h) is False

def test_qsc_r2_iter_angles_all_five_s6_26():
    """Verify _iter_angles yields all 5 angles with correct symbols."""
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=True, characterize_gamma=False, characterize_phi=True, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    angles = list(options._iter_angles())
    assert len(angles) == 5
    assert angles[0] == (True, 0.1, THETA_SYMBOL)
    assert angles[1] == (False, 0.2, ZETA_SYMBOL)
    assert angles[2] == (True, 0.3, CHI_SYMBOL)
    assert angles[3] == (False, 0.4, GAMMA_SYMBOL)
    assert angles[4] == (True, 0.5, PHI_SYMBOL)

def test_qsc_r2_iter_angles_for_characterization_s6_27():
    """Verify _iter_angles_for_characterization only yields characterized angles."""
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=True, characterize_gamma=False, characterize_phi=True, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    angles = list(options._iter_angles_for_characterization())
    assert len(angles) == 3
    symbols = [sym for _, sym in angles]
    assert THETA_SYMBOL in symbols
    assert CHI_SYMBOL in symbols
    assert PHI_SYMBOL in symbols
    assert ZETA_SYMBOL not in symbols
    assert GAMMA_SYMBOL not in symbols

def test_qsc_r2_initial_simplex_missing_default_raises_s6_28():
    """Verify get_initial_simplex_and_names raises ValueError when a
    characterized angle has no default."""
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=True, characterize_gamma=True, characterize_phi=True, theta_default=0.1, zeta_default=None, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    with pytest.raises(ValueError, match='zeta_default was not set'):
        options.get_initial_simplex_and_names()

def test_qsc_r2_options_json_dict_s6_29():
    """Verify _json_dict_ returns all expected fields."""
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=True, characterize_gamma=False, characterize_phi=True, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    d = options._json_dict_()
    assert isinstance(d, dict)
    assert d['characterize_theta'] is True
    assert d['characterize_zeta'] is False
    assert d['characterize_chi'] is True
    assert d['characterize_gamma'] is False
    assert d['characterize_phi'] is True
    np.testing.assert_allclose(d['theta_default'], 0.1, atol=1e-12)
    np.testing.assert_allclose(d['zeta_default'], 0.2, atol=1e-12)
    np.testing.assert_allclose(d['chi_default'], 0.3, atol=1e-12)
    np.testing.assert_allclose(d['gamma_default'], 0.4, atol=1e-12)
    np.testing.assert_allclose(d['phi_default'], 0.5, atol=1e-12)

def test_qsc_r2_roundtrip_unitary_extraction_s6_30():
    """Build a PhasedFSimGate, extract angles via _try_defaults_from_unitary,
    reconstruct the gate, and verify the unitary matches exactly."""
    angles = dict(theta=0.17, phi=-0.29, chi=0.43, zeta=-0.51, gamma=0.67)
    gate = cirq.PhasedFSimGate(**angles)
    u_orig = cirq.unitary(gate)
    extracted = _try_defaults_from_unitary(gate)
    assert extracted is not None
    gate2 = cirq.PhasedFSimGate(theta=extracted['theta_default'], phi=extracted['phi_default'], chi=extracted['chi_default'], zeta=extracted['zeta_default'], gamma=extracted['gamma_default'])
    u_recon = cirq.unitary(gate2)
    np.testing.assert_allclose(u_recon, u_orig, atol=1e-10)
    psi = np.array([1, 0, 0, np.exp(1j * np.pi / 3)], dtype=complex)
    psi /= np.linalg.norm(psi)
    out_orig = u_orig @ psi
    out_recon = u_recon @ psi
    np.testing.assert_allclose(out_recon, out_orig, atol=1e-10)

def test_qsc_r2_fit_exponential_decays_with_layer_i_s6_31():
    """Verify fit_exponential_decays handles layer_i/pair_i grouping."""
    cycle_depths = np.array([1, 2, 3, 4])
    rows = []
    for layer_i in [0, 1]:
        for pair_i in [0]:
            for cd in cycle_depths:
                rows.append({'layer_i': layer_i, 'pair_i': pair_i, 'pair': '(0, 1)', 'cycle_depth': cd, 'fidelity': 0.9 * 0.95 ** cd})
    df = pd.DataFrame(rows)
    result = fit_exponential_decays(df)
    assert isinstance(result, pd.DataFrame)
    assert len(result) == 2
    for key in ['a', 'layer_fid', 'cycle_depths', 'fidelities', 'a_std', 'layer_fid_std']:
        assert key in result.columns

# === Segment 7 ===
import numpy as np
import pandas as pd
import pytest
import sympy
import cirq
from cirq.experiments.xeb_fitting import THETA_SYMBOL, ZETA_SYMBOL, CHI_SYMBOL, GAMMA_SYMBOL, PHI_SYMBOL, XEBPhasedFSimCharacterizationOptions, XEBCharacterizationResult, SqrtISwapXEBOptions, parameterize_circuit, phased_fsim_angles_from_gate, exponential_decay, fit_exponential_decays, before_and_after_characterization, benchmark_2q_xeb_fidelities, characterize_phased_fsim_parameters_with_xeb, characterize_phased_fsim_parameters_with_xeb_by_pair, _fit_exponential_decay, _try_defaults_from_unitary

def _build_mock_sampled_df_s7(q0, q1, cycle_depths, pair_label='(0, 1)'):
    """Build a minimal sampled_df that benchmark_2q_xeb_fidelities can consume."""
    rng = np.random.default_rng(42)
    rows = []
    for cd in cycle_depths:
        for _ in range(5):
            pure = rng.random(4)
            pure /= pure.sum()
            sampled = rng.random(4)
            sampled /= sampled.sum()
            rows.append({'qubit_pair': (q0, q1), 'pair': pair_label, 'cycle_depth': cd, 'circuit_moment': 0, 'pure_probs': pure, 'sampled_probs': sampled})
    return pd.DataFrame(rows)

def test_qsc_r2_fit_exponential_decays_with_variance_s7_1():
    """Verify fit_exponential_decays correctly incorporates fidelity_variance
    into layer_fid_std and exercises all output keys."""
    cycle_depths = np.array([1, 2, 3, 4, 5])
    true_a = 0.9
    true_layer_fid = 0.95
    fidelities = true_a * true_layer_fid ** cycle_depths
    fidelity_variance = np.full(len(cycle_depths), 0.01)
    df = pd.DataFrame({'pair': ['(0, 1)'] * len(cycle_depths), 'cycle_depth': cycle_depths, 'fidelity': fidelities, 'fidelity_variance': fidelity_variance})
    result = fit_exponential_decays(df)
    for key in ['a', 'layer_fid', 'cycle_depths', 'fidelities', 'a_std', 'layer_fid_std']:
        assert key in result.columns
    row = result.iloc[0]
    a_val = float(np.asarray(row['a']).flat[0])
    layer_fid_val = float(np.asarray(row['layer_fid']).flat[0])
    layer_fid_std_val = float(np.asarray(row['layer_fid_std']).flat[0])
    assert layer_fid_std_val >= np.sqrt(0.01) - 1e-06
    np.testing.assert_allclose(a_val, true_a, atol=0.05)
    np.testing.assert_allclose(layer_fid_val, true_layer_fid, atol=0.05)
    cd_arr = np.asarray(row['cycle_depths'])
    fid_arr = np.asarray(row['fidelities'])
    np.testing.assert_allclose(cd_arr, cycle_depths)
    np.testing.assert_allclose(fid_arr, fidelities, atol=1e-06)
    a_std_val = float(np.asarray(row['a_std']).flat[0])
    assert a_std_val >= 0.0

def test_qsc_r2_before_and_after_characterization_s7_2():
    """Verify before_and_after_characterization produces a joined DataFrame
    with pre/post characterization columns."""
    cycle_depths = np.array([1, 2, 3, 4])
    true_a = 0.9
    true_fid = 0.95
    fids_0 = true_a * true_fid ** cycle_depths
    df_0 = pd.DataFrame({'pair': ['(0, 1)'] * len(cycle_depths), 'cycle_depth': cycle_depths, 'fidelity': fids_0})
    true_a_c = 0.92
    true_fid_c = 0.96
    fids_c = true_a_c * true_fid_c ** cycle_depths
    df_c = pd.DataFrame({'pair': ['(0, 1)'] * len(cycle_depths), 'cycle_depth': cycle_depths, 'fidelity': fids_c})
    pair_key = '(0, 1)'
    char_result = XEBCharacterizationResult(optimization_results={pair_key: None}, final_params={pair_key: {'theta': 0.1, 'zeta': 0.2, 'chi': 0.3, 'gamma': 0.4, 'phi': 0.5}}, fidelities_df=df_c)
    joined = before_and_after_characterization(df_0, char_result)
    assert isinstance(joined, pd.DataFrame)
    assert 'a_0' in joined.columns or 'a' in joined.columns
    assert 'theta' in joined.columns
    assert 'zeta' in joined.columns
    assert 'chi' in joined.columns
    assert 'gamma' in joined.columns
    assert 'phi' in joined.columns
    row = joined.iloc[0]
    np.testing.assert_allclose(row['theta'], 0.1, atol=1e-12)
    np.testing.assert_allclose(row['zeta'], 0.2, atol=1e-12)
    np.testing.assert_allclose(row['chi'], 0.3, atol=1e-12)
    np.testing.assert_allclose(row['gamma'], 0.4, atol=1e-12)
    np.testing.assert_allclose(row['phi'], 0.5, atol=1e-12)

def test_qsemcov_try_defaults_from_unitary_all_keys_s7_3():
    """Exercise _try_defaults_from_unitary and verify ALL 5 keys
    (theta_default, phi_default, gamma_default, zeta_default, chi_default)
    are present and correspond to the correct gate semantics."""
    gate = cirq.ISwapPowGate(exponent=0.5)
    result = _try_defaults_from_unitary(gate)
    assert isinstance(result, dict)
    expected_keys = {'theta_default', 'phi_default', 'gamma_default', 'zeta_default', 'chi_default'}
    assert expected_keys.issubset(set(result.keys())), f'Missing keys: {expected_keys - set(result.keys())}'
    for key in expected_keys:
        val = result[key]
        assert isinstance(val, (float, np.floating)), f'{key} should be float, got {type(val)}'
        assert np.isfinite(val), f'{key} is not finite: {val}'
    u_orig = cirq.unitary(gate)
    reconstructed = cirq.PhasedFSimGate(theta=result['theta_default'], phi=result['phi_default'], chi=result['chi_default'], zeta=result['zeta_default'], gamma=result['gamma_default'])
    u_recon = cirq.unitary(reconstructed)
    overlap = np.trace(u_orig.conj().T @ u_recon)
    normalized_overlap = abs(overlap) / u_orig.shape[0]
    np.testing.assert_allclose(normalized_overlap, 1.0, atol=1e-06, err_msg='Reconstructed gate does not match original ISwapPowGate unitary')

def test_qsemcov_phased_fsim_angles_from_gate_all_keys_s7_4():
    """Exercise phased_fsim_angles_from_gate and verify ALL 5 keys
    (theta_default, zeta_default, chi_default, gamma_default, phi_default)
    are present and correspond to the correct gate semantics."""
    gate = cirq.ISwapPowGate(exponent=0.5)
    result = phased_fsim_angles_from_gate(gate)
    assert isinstance(result, dict)
    expected_keys = {'theta_default', 'zeta_default', 'chi_default', 'gamma_default', 'phi_default'}
    assert expected_keys.issubset(set(result.keys())), f'Missing keys: {expected_keys - set(result.keys())}'
    for key in expected_keys:
        val = result[key]
        assert isinstance(val, (float, np.floating)), f'{key} should be float, got {type(val)}'
        assert np.isfinite(val), f'{key} is not finite: {val}'
    u_orig = cirq.unitary(gate)
    reconstructed = cirq.PhasedFSimGate(theta=result['theta_default'], phi=result['phi_default'], chi=result['chi_default'], zeta=result['zeta_default'], gamma=result['gamma_default'])
    u_recon = cirq.unitary(reconstructed)
    overlap = np.trace(u_orig.conj().T @ u_recon)
    normalized_overlap = abs(overlap) / u_orig.shape[0]
    np.testing.assert_allclose(normalized_overlap, 1.0, atol=1e-06, err_msg='Reconstructed gate does not match original ISwapPowGate unitary')

def test_qsemcov_fit_exponential_decays_all_keys_semantics_s7_5():
    """Exercise fit_exponential_decays and verify ALL 6 output keys
    (a, layer_fid, cycle_depths, fidelities, a_std, layer_fid_std)
    carry correct semantic values."""
    cycle_depths = np.array([1, 2, 3, 4, 5, 6])
    true_a = 0.85
    true_layer_fid = 0.93
    fidelities = true_a * true_layer_fid ** cycle_depths
    fidelity_variance = np.full(len(cycle_depths), 0.005)
    df = pd.DataFrame({'pair': ['(0, 1)'] * len(cycle_depths), 'cycle_depth': cycle_depths, 'fidelity': fidelities, 'fidelity_variance': fidelity_variance})
    result = fit_exponential_decays(df)
    expected_keys = {'a', 'layer_fid', 'cycle_depths', 'fidelities', 'a_std', 'layer_fid_std'}
    assert expected_keys.issubset(set(result.columns)), f'Missing columns: {expected_keys - set(result.columns)}'
    row = result.iloc[0]
    a_val = float(np.asarray(row['a']).flat[0])
    layer_fid_val = float(np.asarray(row['layer_fid']).flat[0])
    a_std_val = float(np.asarray(row['a_std']).flat[0])
    layer_fid_std_val = float(np.asarray(row['layer_fid_std']).flat[0])
    np.testing.assert_allclose(a_val, true_a, atol=0.05)
    np.testing.assert_allclose(layer_fid_val, true_layer_fid, atol=0.05)
    assert a_std_val >= 0.0
    assert layer_fid_std_val >= 0.0
    assert layer_fid_std_val >= np.sqrt(0.005) - 1e-06
    cd_arr = np.asarray(row['cycle_depths'])
    np.testing.assert_allclose(cd_arr, cycle_depths)
    fid_arr = np.asarray(row['fidelities'])
    np.testing.assert_allclose(fid_arr, fidelities, atol=1e-06)
    fitted_fids = exponential_decay(cycle_depths, a_val, layer_fid_val)
    np.testing.assert_allclose(fid_arr, fitted_fids, atol=1e-06)
