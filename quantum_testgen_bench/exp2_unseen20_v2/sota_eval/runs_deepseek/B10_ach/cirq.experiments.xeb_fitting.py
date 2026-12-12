# === Segment 0 ===
import numpy as np
import pandas as pd
import pytest
import sympy
import cirq
from cirq.experiments import xeb_fitting
from cirq.experiments.xeb_simulation import simulate_2q_xeb_circuits

def _make_sampled_df_from_simulation(circuits, cycle_depths, param_resolver, pairs, seed=0):
    """Build a sampled_df by simulating circuits and sampling from the output."""
    rng = np.random.RandomState(seed)
    simulated_df = simulate_2q_xeb_circuits(circuits=circuits, cycle_depths=cycle_depths, param_resolver=param_resolver)
    rows = []
    for (pair, cd), row in simulated_df.iterrows():
        pure_probs = np.asarray(row['pure_probs'])
        for _ in range(3):
            sampled = rng.multinomial(1, pure_probs)
            rows.append({'pair': pair, 'cycle_depth': cd, 'sampled_probs': sampled.astype(float)})
    df = pd.DataFrame(rows).set_index(['pair', 'cycle_depth'])
    return df

def _default_param_resolver():
    return {'theta': -np.pi / 4, 'zeta': 0.0, 'chi': 0.0, 'gamma': 0.0, 'phi': 0.0}

def test_phased_fsim_angles_from_gate_sqrt_iswap_s0_1_s0_1_s0_1_s0_1_s0_1():
    angles = xeb_fitting.phased_fsim_angles_from_gate(cirq.SQRT_ISWAP)
    assert angles['theta_default'] == pytest.approx(-np.pi / 4)
    assert angles['zeta_default'] == 0.0
    assert angles['chi_default'] == 0.0
    assert angles['gamma_default'] == 0.0
    assert angles['phi_default'] == 0.0

def test_phased_fsim_angles_from_gate_sqrt_iswap_inv_s0_2_s0_2_s0_2_s0_2_s0_2():
    angles = xeb_fitting.phased_fsim_angles_from_gate(cirq.SQRT_ISWAP_INV)
    assert angles['theta_default'] == pytest.approx(np.pi / 4)

def test_phased_fsim_angles_from_gate_fsim_s0_3_s0_3_s0_3_s0_3_s0_3():
    gate = cirq.FSimGate(theta=0.3, phi=0.4)
    angles = xeb_fitting.phased_fsim_angles_from_gate(gate)
    assert angles['theta_default'] == pytest.approx(0.3)
    assert angles['phi_default'] == pytest.approx(0.4)

def test_phased_fsim_angles_from_gate_phased_fsim_s0_4_s0_4_s0_4_s0_4_s0_4():
    gate = cirq.PhasedFSimGate(theta=0.1, zeta=0.2, chi=0.3, gamma=0.4, phi=0.5)
    angles = xeb_fitting.phased_fsim_angles_from_gate(gate)
    assert angles['theta_default'] == pytest.approx(0.1)
    assert angles['zeta_default'] == pytest.approx(0.2)
    assert angles['chi_default'] == pytest.approx(0.3)
    assert angles['gamma_default'] == pytest.approx(0.4)
    assert angles['phi_default'] == pytest.approx(0.5)

def test_phased_fsim_angles_from_gate_unknown_raises_s0_5_s0_5_s0_5_s0_5_s0_5():

    class _UnknownGate(cirq.Gate):

        def num_qubits(self):
            return 2

        def _unitary_(self):
            return None
    with pytest.raises(ValueError, match='Unknown default angles'):
        xeb_fitting.phased_fsim_angles_from_gate(_UnknownGate())

def test_phased_fsim_angles_from_gate_from_unitary_s0_6_s0_6_s0_6_s0_6_s0_6():
    gate = cirq.PhasedFSimGate(theta=0.1, zeta=0.2, chi=0.3, gamma=0.4, phi=0.5)
    u = cirq.unitary(gate)

    class _UnitaryGate(cirq.Gate):

        def num_qubits(self):
            return 2

        def _unitary_(self):
            return u
    angles = xeb_fitting.phased_fsim_angles_from_gate(_UnitaryGate())
    assert angles['theta_default'] == pytest.approx(0.1, abs=1e-06)
    assert angles['zeta_default'] == pytest.approx(0.2, abs=1e-06)
    assert angles['chi_default'] == pytest.approx(0.3, abs=1e-06)
    assert angles['gamma_default'] == pytest.approx(0.4, abs=1e-06)
    assert angles['phi_default'] == pytest.approx(0.5, abs=1e-06)

def test_options_defaults_set_false_s0_7_s0_7_s0_7_s0_7_s0_7():
    opts = xeb_fitting.XEBPhasedFSimCharacterizationOptions()
    assert opts.defaults_set() is False

def test_options_defaults_set_true_s0_8_s0_8_s0_8_s0_8_s0_8():
    opts = xeb_fitting.XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    assert opts.defaults_set() is True

def test_options_defaults_set_partial_raises_s0_9_s0_9_s0_9_s0_9_s0_9():
    opts = xeb_fitting.XEBPhasedFSimCharacterizationOptions(theta_default=0.1)
    with pytest.raises(ValueError, match='Some angles are set'):
        opts.defaults_set()

def test_options_get_initial_simplex_and_names_s0_10_s0_10_s0_10_s0_10_s0_10():
    opts = xeb_fitting.XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    simplex, names = opts.get_initial_simplex_and_names(initial_simplex_step_size=0.1)
    assert names == ['theta', 'zeta', 'chi', 'gamma', 'phi']
    assert simplex.shape == (6, 5)
    np.testing.assert_allclose(simplex[0], [0.1, 0.2, 0.3, 0.4, 0.5])
    for i in range(5):
        expected = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
        expected[i] += 0.1
        np.testing.assert_allclose(simplex[i + 1], expected)

def test_options_get_initial_simplex_missing_default_raises_s0_11_s0_11_s0_11_s0_11_s0_11():
    opts = xeb_fitting.XEBPhasedFSimCharacterizationOptions()
    with pytest.raises(ValueError, match='theta_default was not set'):
        opts.get_initial_simplex_and_names()

def test_options_get_parameterized_gate_s0_12_s0_12_s0_12_s0_12_s0_12():
    opts = xeb_fitting.XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    gate = opts.get_parameterized_gate()
    assert isinstance(gate, cirq.PhasedFSimGate)
    assert gate.theta == xeb_fitting.THETA_SYMBOL
    assert gate.zeta == xeb_fitting.ZETA_SYMBOL
    assert gate.chi == xeb_fitting.CHI_SYMBOL
    assert gate.gamma == xeb_fitting.GAMMA_SYMBOL
    assert gate.phi == xeb_fitting.PHI_SYMBOL

def test_options_should_parameterize_s0_13_s0_13_s0_13_s0_13_s0_13():
    q = cirq.LineQubit.range(2)
    assert xeb_fitting.XEBPhasedFSimCharacterizationOptions.should_parameterize(cirq.SQRT_ISWAP.on(*q))
    assert xeb_fitting.XEBPhasedFSimCharacterizationOptions.should_parameterize(cirq.FSimGate(theta=0.1, phi=0.2).on(*q))
    assert xeb_fitting.XEBPhasedFSimCharacterizationOptions.should_parameterize(cirq.PhasedFSimGate(theta=0.1).on(*q))
    assert not xeb_fitting.XEBPhasedFSimCharacterizationOptions.should_parameterize(cirq.X.on(q[0]))

def test_options_with_defaults_from_gate_s0_14_s0_14_s0_14_s0_14_s0_14():
    opts = xeb_fitting.XEBPhasedFSimCharacterizationOptions()
    new_opts = opts.with_defaults_from_gate(cirq.SQRT_ISWAP)
    assert new_opts.theta_default == pytest.approx(-np.pi / 4)
    assert new_opts.zeta_default == 0.0

def test_sqrt_iswap_xeb_options_s0_15_s0_15_s0_15_s0_15_s0_15():
    opts = xeb_fitting.SqrtISwapXEBOptions()
    assert isinstance(opts, xeb_fitting.XEBPhasedFSimCharacterizationOptions)
    assert opts.theta_default == pytest.approx(-np.pi / 4)

def test_parameterize_circuit_s0_16_s0_16_s0_16_s0_16_s0_16():
    q = cirq.LineQubit.range(2)
    circuit = cirq.Circuit([cirq.SQRT_ISWAP.on(*q), cirq.X.on(q[0])])
    opts = xeb_fitting.SqrtISwapXEBOptions()
    parameterized = xeb_fitting.parameterize_circuit(circuit, opts)
    ops_list = list(parameterized.all_operations())
    assert len(ops_list) == 2
    assert isinstance(ops_list[0].gate, cirq.PhasedFSimGate)
    assert ops_list[0].gate.theta == xeb_fitting.THETA_SYMBOL
    assert ops_list[1].gate == cirq.X

def test_parameterize_circuit_with_gate_family_s0_17_s0_17_s0_17_s0_17_s0_17():
    q = cirq.LineQubit.range(2)
    circuit = cirq.Circuit([cirq.SQRT_ISWAP.on(*q), cirq.CZ.on(*q)])
    opts = xeb_fitting.SqrtISwapXEBOptions()
    gate_family = cirq.GateFamily(cirq.CZ)
    parameterized = xeb_fitting.parameterize_circuit(circuit, opts, target_gatefamily=gate_family)
    ops_list = list(parameterized.all_operations())
    assert isinstance(ops_list[0].gate, cirq.PhasedFSimGate)
    assert isinstance(ops_list[1].gate, cirq.PhasedFSimGate)

def test_exponential_decay_s0_18_s0_18_s0_18_s0_18_s0_18():
    cycle_depths = np.array([0, 1, 2, 3])
    result = xeb_fitting.exponential_decay(cycle_depths, 0.9, 0.95)
    np.testing.assert_allclose(result, 0.9 * 0.95 ** cycle_depths)

def test_fit_exponential_decays_s0_19_s0_19_s0_19_s0_19_s0_19():
    cycle_depths = np.array([1, 2, 3, 4, 5])
    a_true = 0.95
    layer_fid_true = 0.98
    fidelities = a_true * layer_fid_true ** cycle_depths
    df = pd.DataFrame({'pair': [(cirq.LineQubit(0), cirq.LineQubit(1))] * len(cycle_depths), 'cycle_depth': cycle_depths, 'fidelity': fidelities})
    result = xeb_fitting.fit_exponential_decays(df)
    assert 'a' in result.columns
    assert 'layer_fid' in result.columns
    assert 'a_std' in result.columns
    assert 'layer_fid_std' in result.columns
    assert result['a'].iloc[0] == pytest.approx(a_true, abs=0.001)
    assert result['layer_fid'].iloc[0] == pytest.approx(layer_fid_true, abs=0.001)

def test_fit_exponential_decays_with_layer_i_s0_20_s0_20_s0_20_s0_20_s0_20():
    cycle_depths = np.array([1, 2, 3, 4, 5])
    fidelities = 0.95 * 0.98 ** cycle_depths
    df = pd.DataFrame({'layer_i': [0] * len(cycle_depths), 'pair_i': [0] * len(cycle_depths), 'pair': [(cirq.LineQubit(0), cirq.LineQubit(1))] * len(cycle_depths), 'cycle_depth': cycle_depths, 'fidelity': fidelities})
    result = xeb_fitting.fit_exponential_decays(df)
    assert 'a' in result.columns
    assert 'layer_fid' in result.columns

def test_xeb_characterization_result_dataclass_s0_21_s0_21_s0_21_s0_21_s0_21():
    result = xeb_fitting.XEBCharacterizationResult(optimization_results={}, final_params={}, fidelities_df=pd.DataFrame())
    assert result.optimization_results == {}
    assert result.final_params == {}
    assert isinstance(result.fidelities_df, pd.DataFrame)
import numpy as np
import pandas as pd
import cirq
import cirq.experiments.xeb_fitting as xeb_fitting

def test_benchmark_2q_xeb_fidelities_variance_uses_x_squared_s1_1_s0_22_s0_22_s0_22():
    """The fidelity variance must weight var_m_u by x**2, not x.

    We construct a scenario where x != x**2 (i.e. x not in {0, 1}) and where
    var_m_u is nonzero, so the two formulas give different results.
    """
    q0, q1 = cirq.LineQubit.range(2)
    qubits = [q0, q1]
    cycle_depth = 1
    n_circuits = 3
    circuits = []
    for _ in range(n_circuits):
        circuits.append(cirq.Circuit(cirq.SQRT_ISWAP(q0, q1)))
    index = pd.MultiIndex.from_product([[cycle_depth], range(n_circuits)], names=['cycle_depth', 'circuit_i'])
    sampled_probs = [np.array([0.25, 0.25, 0.25, 0.25]), np.array([0.4, 0.3, 0.2, 0.1]), np.array([0.1, 0.2, 0.3, 0.4])]
    sampled_df = pd.DataFrame({'sampled_probs': sampled_probs}, index=index)
    pure_probs = [np.array([0.5, 0.2, 0.2, 0.1]), np.array([0.4, 0.4, 0.1, 0.1]), np.array([0.6, 0.2, 0.1, 0.1])]

    def fake_simulate_2q_xeb_circuits(circuits, cycle_depths, param_resolver=None, pool=None):
        idx = pd.MultiIndex.from_product([list(cycle_depths), range(len(circuits))], names=['cycle_depth', 'circuit_i'])
        return pd.DataFrame({'pure_probs': pure_probs}, index=idx)
    original_simulate = xeb_fitting.simulate_2q_xeb_circuits
    xeb_fitting.simulate_2q_xeb_circuits = fake_simulate_2q_xeb_circuits
    try:
        result = xeb_fitting.benchmark_2q_xeb_fidelities(sampled_df=sampled_df, circuits=circuits, cycle_depths=[cycle_depth])
    finally:
        xeb_fitting.simulate_2q_xeb_circuits = original_simulate
    pp = np.array(pure_probs)
    sp = np.array(sampled_probs)
    D = 4
    e_u = np.sum(pp ** 2, axis=1)
    u_u = np.sum(pp, axis=1) / D
    m_u = np.sum(pp * sp, axis=1)
    var_m_u = np.sum(pp ** 3 * (1 - pp), axis=1)
    x = e_u - u_u
    y = m_u - u_u
    numerator = x * y
    denominator = x ** 2
    expected_fid = numerator.sum() / denominator.sum()
    expected_var = (var_m_u * x ** 2).sum() / denominator.sum() ** 2
    assert np.any((x != 0) & (x != 1)), 'test setup must have x not in {0,1}'
    assert np.any(var_m_u > 0), 'test setup must have nonzero var_m_u'
    mutated_var = (var_m_u * x).sum() / denominator.sum() ** 2
    assert not np.isclose(expected_var, mutated_var), 'test setup must distinguish the two formulas'
    row = result.iloc[0]
    assert row['cycle_depth'] == cycle_depth
    assert np.isclose(row['fidelity'], expected_fid)
    assert np.isclose(row['fidelity_variance'], expected_var)
import numpy as np
import pandas as pd
import cirq.experiments.xeb_fitting as xeb_fitting

def test_fit_exponential_decays_layer_fid_std_combines_variance_linearly_s1_1_s0_23_s0_23():
    """The layer_fid_std must combine layer_fid_std**2 + fidelity_variance (not squared).

    We construct a fidelities_df with a nonzero fidelity_variance and a nonzero
    layer_fid_std so that the two formulas give different results.
    """
    cycle_depths = np.array([1, 2, 3, 4, 5], dtype=float)
    a_true = 1.0
    layer_fid_true = 0.9
    fidelities = a_true * layer_fid_true ** cycle_depths
    fidelity_variance = np.full_like(cycle_depths, 0.01)
    fidelities_df = pd.DataFrame({'cycle_depth': cycle_depths, 'fidelity': fidelities, 'fidelity_variance': fidelity_variance, 'pair': ['q0_q1'] * len(cycle_depths)})
    result = xeb_fitting.fit_exponential_decays(fidelities_df)
    row = result.iloc[0]
    _, _, _, layer_fid_std = xeb_fitting._fit_exponential_decay(fidelities_df['cycle_depth'], fidelities_df['fidelity'])
    expected = np.sqrt(layer_fid_std ** 2 + fidelity_variance)
    mutated = np.sqrt(layer_fid_std ** 2 + fidelity_variance ** 2)
    assert not np.allclose(expected, mutated), 'test setup must distinguish the two formulas'
    assert np.allclose(row['layer_fid_std'], expected)
    assert not np.allclose(row['layer_fid_std'], mutated)
import numpy as np
import pandas as pd
import cirq.experiments.xeb_fitting as xeb_fitting

def test_before_and_after_characterization_uses_joined_index_not_fp_keys_s1_1_s0_24():
    """The per-angle columns must be built by iterating over joined_df.index (the pairs
    present in the joined dataframe), not over fp.keys() (the angle names).

    We construct a scenario where the set of pairs in joined_df.index differs from the
    set of keys in final_params, so the two implementations produce different results.
    """
    cycle_depths = np.array([1, 2, 3, 4, 5], dtype=float)
    rows = []
    for pair in ['q0_q1', 'q2_q3']:
        for cd in cycle_depths:
            rows.append({'cycle_depth': cd, 'fidelity': 0.9 ** cd, 'pair': pair})
    fidelities_df_0 = pd.DataFrame(rows)
    rows_c = []
    for pair in ['q0_q1', 'q2_q3']:
        for cd in cycle_depths:
            rows_c.append({'cycle_depth': cd, 'fidelity': 0.95 ** cd, 'pair': pair})
    fidelities_df_c = pd.DataFrame(rows_c)
    final_params = {'q0_q1': {'theta': 0.1, 'phi': 0.2}, 'q2_q3': {'theta': 0.3, 'phi': 0.4}}

    class FakeResult:
        pass
    result = FakeResult()
    result.fidelities_df = fidelities_df_c
    result.final_params = final_params
    out = xeb_fitting.before_and_after_characterization(fidelities_df_0, result)
    assert out.loc['q0_q1', 'theta'] == 0.1
    assert out.loc['q2_q3', 'theta'] == 0.3
    assert out.loc['q0_q1', 'phi'] == 0.2
    assert out.loc['q2_q3', 'phi'] == 0.4
    assert out.loc['q0_q1', 'characterized_angles'] == {'theta': 0.1, 'phi': 0.2}
    assert out.loc['q2_q3', 'characterized_angles'] == {'theta': 0.3, 'phi': 0.4}

# === Segment 1 ===
import cirq
import cirq.experiments.xeb_fitting as xeb_fitting

def test_get_parameterized_gate_uses_characterize_phi_for_phi_s1_1():
    """The phi parameter must be selected using characterize_phi, not characterize_gamma.

    We set characterize_phi=True and characterize_gamma=False, so the correct
    implementation uses PHI_SYMBOL for phi while the mutant uses phi_default.
    """
    opts = xeb_fitting.XEBPhasedFSimCharacterizationOptions(characterize_theta=False, characterize_zeta=False, characterize_chi=False, characterize_gamma=False, characterize_phi=True, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    gate = opts.get_parameterized_gate()
    assert isinstance(gate, cirq.PhasedFSimGate)
    assert gate.phi == xeb_fitting.PHI_SYMBOL
    assert gate.phi != 0.5
    assert gate.gamma == 0.4

def test_get_parameterized_gate_phi_default_when_characterize_phi_false_s1_2():
    """When characterize_phi=False but characterize_gamma=True, phi must be the default.

    The mutant would incorrectly use PHI_SYMBOL for phi in this case.
    """
    opts = xeb_fitting.XEBPhasedFSimCharacterizationOptions(characterize_theta=False, characterize_zeta=False, characterize_chi=False, characterize_gamma=True, characterize_phi=False, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    gate = opts.get_parameterized_gate()
    assert gate.phi == 0.5
    assert gate.phi != xeb_fitting.PHI_SYMBOL
    assert gate.gamma == xeb_fitting.GAMMA_SYMBOL
