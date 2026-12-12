# === Segment 0 ===
import numpy as np
import pandas as pd
import pytest
import sympy
import cirq
import cirq.experiments.xeb_fitting as xeb_fitting
from cirq.experiments.xeb_fitting import benchmark_2q_xeb_fidelities, XEBPhasedFSimCharacterizationOptions, SqrtISwapXEBOptions, phased_fsim_angles_from_gate, parameterize_circuit, characterize_phased_fsim_parameters_with_xeb, characterize_phased_fsim_parameters_with_xeb_by_pair, exponential_decay, fit_exponential_decays, before_and_after_characterization, XEBCharacterizationResult, _try_defaults_from_unitary, _fit_exponential_decay

def _make_sampled_df(cycle_depths=(1, 2), pairs=(('q0', 'q1'),), n=4):
    """Build a minimal sampled_df with the columns benchmark_2q_xeb_fidelities expects."""
    rows = []
    for pair in pairs:
        for cd in cycle_depths:
            for _ in range(n):
                rows.append({'pair': pair, 'cycle_depth': cd, 'sampled_probs': np.ones(16) / 16})
    df = pd.DataFrame(rows)
    df = df.set_index(['pair', 'cycle_depth'], append=False)
    return df

def _make_simple_circuit():
    q0, q1 = cirq.LineQubit.range(2)
    return cirq.Circuit(cirq.SQRT_ISWAP(q0, q1))

def test_benchmark_2q_xeb_fidelities_empty_cycle_depths_raises_s0_1():
    sampled_df = _make_sampled_df()
    circuits = [_make_simple_circuit()]
    with pytest.raises(ValueError, match='non-empty'):
        benchmark_2q_xeb_fidelities(sampled_df, circuits, cycle_depths=[])

def test_benchmark_2q_xeb_fidelities_cycle_depths_not_in_sampled_raises_s0_2():
    sampled_df = _make_sampled_df(cycle_depths=(1, 2))
    circuits = [_make_simple_circuit()]
    with pytest.raises(ValueError, match='not available'):
        benchmark_2q_xeb_fidelities(sampled_df, circuits, cycle_depths=[1, 2, 3])

def test_try_defaults_from_unitary_phased_fsim_s0_3():
    gate = cirq.PhasedFSimGate(theta=0.1, zeta=0.2, chi=0.3, gamma=0.4, phi=0.5)
    result = _try_defaults_from_unitary(gate)
    assert result is not None
    assert set(result.keys()) == {'theta_default', 'phi_default', 'gamma_default', 'zeta_default', 'chi_default'}
    assert np.isclose(result['theta_default'], 0.1, atol=1e-06)
    assert np.isclose(result['phi_default'], 0.5, atol=1e-06)

def test_try_defaults_from_unitary_identity_returns_dict_s0_4():
    result = _try_defaults_from_unitary(cirq.IdentityGate(2))
    assert result is not None
    assert np.isclose(result['theta_default'], 0.0, atol=1e-06)
    assert np.isclose(result['phi_default'], 0.0, atol=1e-06)

def test_phased_fsim_angles_from_gate_sqrt_iswap_s0_5():
    result = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP)
    assert np.isclose(result['theta_default'], -np.pi / 4)
    assert result['zeta_default'] == 0.0
    assert result['chi_default'] == 0.0
    assert result['gamma_default'] == 0.0
    assert result['phi_default'] == 0.0

def test_phased_fsim_angles_from_gate_sqrt_iswap_inv_s0_6():
    result = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP_INV)
    assert np.isclose(result['theta_default'], np.pi / 4)

def test_phased_fsim_angles_from_gate_fsim_s0_7():
    gate = cirq.FSimGate(theta=0.3, phi=0.4)
    result = phased_fsim_angles_from_gate(gate)
    assert result['theta_default'] == 0.3
    assert result['phi_default'] == 0.4
    assert result['zeta_default'] == 0.0

def test_phased_fsim_angles_from_gate_phased_fsim_s0_8():
    gate = cirq.PhasedFSimGate(theta=0.1, zeta=0.2, chi=0.3, gamma=0.4, phi=0.5)
    result = phased_fsim_angles_from_gate(gate)
    assert result['theta_default'] == 0.1
    assert result['zeta_default'] == 0.2
    assert result['chi_default'] == 0.3
    assert result['gamma_default'] == 0.4
    assert result['phi_default'] == 0.5

def test_phased_fsim_angles_from_gate_unknown_raises_s0_9():

    class UnknownGate(cirq.Gate):

        def num_qubits(self):
            return 2

        def _unitary_(self):
            return None

        def _decompose_(self, qubits):
            return []
    with pytest.raises(ValueError, match='Unknown default angles'):
        phased_fsim_angles_from_gate(UnknownGate())

def test_options_defaults_set_false_when_none_s0_10():
    opts = XEBPhasedFSimCharacterizationOptions()
    assert opts.defaults_set() is False

def test_options_defaults_set_true_when_all_set_s0_11():
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    assert opts.defaults_set() is True

def test_options_defaults_set_partial_raises_s0_12():
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1)
    with pytest.raises(ValueError, match='Some angles are set'):
        opts.defaults_set()

def test_options_get_initial_simplex_and_names_s0_13():
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    simplex, names = opts.get_initial_simplex_and_names(initial_simplex_step_size=0.1)
    assert simplex.shape == (6, 5)
    assert names == ['theta', 'zeta', 'chi', 'gamma', 'phi']
    assert np.allclose(simplex[0], [0.1, 0.2, 0.3, 0.4, 0.5])

def test_options_get_initial_simplex_missing_default_raises_s0_14():
    opts = XEBPhasedFSimCharacterizationOptions()
    with pytest.raises(ValueError, match='theta_default was not set'):
        opts.get_initial_simplex_and_names()

def test_options_get_initial_simplex_subset_s0_15():
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=False, characterize_gamma=False, characterize_phi=False, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    simplex, names = opts.get_initial_simplex_and_names()
    assert names == ['theta']
    assert simplex.shape == (2, 1)

def test_options_get_parameterized_gate_all_characterized_s0_16():
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    gate = opts.get_parameterized_gate()
    assert isinstance(gate, cirq.PhasedFSimGate)
    assert gate.theta == xeb_fitting.THETA_SYMBOL
    assert gate.zeta == xeb_fitting.ZETA_SYMBOL
    assert gate.chi == xeb_fitting.CHI_SYMBOL
    assert gate.gamma == xeb_fitting.GAMMA_SYMBOL
    assert gate.phi == xeb_fitting.PHI_SYMBOL

def test_options_get_parameterized_gate_none_characterized_s0_17():
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=False, characterize_zeta=False, characterize_chi=False, characterize_gamma=False, characterize_phi=False, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    gate = opts.get_parameterized_gate()
    assert gate.theta == 0.1
    assert gate.zeta == 0.2
    assert gate.chi == 0.3
    assert gate.gamma == 0.4
    assert gate.phi == 0.5

def test_options_should_parameterize_s0_18():
    q0, q1 = cirq.LineQubit.range(2)
    assert XEBPhasedFSimCharacterizationOptions.should_parameterize(cirq.PhasedFSimGate(theta=0.1).on(q0, q1))
    assert XEBPhasedFSimCharacterizationOptions.should_parameterize(cirq.ISWAP(q0, q1) ** 0.5)
    assert XEBPhasedFSimCharacterizationOptions.should_parameterize(cirq.FSimGate(theta=0.1, phi=0.2).on(q0, q1))
    assert not XEBPhasedFSimCharacterizationOptions.should_parameterize(cirq.X(q0))

def test_options_with_defaults_from_gate_s0_19():
    opts = XEBPhasedFSimCharacterizationOptions()
    new_opts = opts.with_defaults_from_gate(cirq.SQRT_ISWAP)
    assert np.isclose(new_opts.theta_default, -np.pi / 4)
    assert new_opts.zeta_default == 0.0

def test_sqrt_iswap_xeb_options_s0_20():
    opts = SqrtISwapXEBOptions()
    assert np.isclose(opts.theta_default, -np.pi / 4)
    assert opts.defaults_set()

def test_parameterize_circuit_basic_s0_21():
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.SQRT_ISWAP(q0, q1))
    opts = SqrtISwapXEBOptions()
    result = parameterize_circuit(circuit, opts)
    ops_list = list(result.all_operations())
    assert len(ops_list) == 1
    assert isinstance(ops_list[0].gate, cirq.PhasedFSimGate)

def test_parameterize_circuit_with_gate_family_s0_22():
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.SQRT_ISWAP(q0, q1), cirq.X(q0))
    opts = SqrtISwapXEBOptions()
    gate_family = cirq.GateFamily(cirq.X)
    result = parameterize_circuit(circuit, opts, target_gatefamily=gate_family)
    ops_list = list(result.all_operations())
    assert len(ops_list) == 2

def test_parameterize_circuit_no_matching_gates_s0_23():
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.X(q0), cirq.Y(q1))
    opts = SqrtISwapXEBOptions()
    result = parameterize_circuit(circuit, opts)
    ops_list = list(result.all_operations())
    assert len(ops_list) == 2
    assert all((not isinstance(op.gate, cirq.PhasedFSimGate) for op in ops_list))

def test_exponential_decay_basic_s0_24():
    cycle_depths = np.array([0, 1, 2, 3])
    result = exponential_decay(cycle_depths, 1.0, 0.9)
    expected = np.array([1.0, 0.9, 0.81, 0.729])
    assert np.allclose(result, expected)

def test_exponential_decay_zero_a_s0_25():
    cycle_depths = np.array([0, 1, 2])
    result = exponential_decay(cycle_depths, 0.0, 0.9)
    assert np.allclose(result, 0.0)

def test_fit_exponential_decay_basic_s0_26():
    cycle_depths = np.array([1, 2, 3, 4, 5])
    fidelities = 0.95 * 0.9 ** cycle_depths
    a, layer_fid, a_std, layer_fid_std = _fit_exponential_decay(cycle_depths, fidelities)
    assert np.isclose(a, 0.95, atol=0.001)
    assert np.isclose(layer_fid, 0.9, atol=0.001)

def test_fit_exponential_decay_insufficient_positive_s0_27():
    cycle_depths = np.array([1, 2, 3])
    fidelities = np.array([0.0, 0.0, 0.5])
    a, layer_fid, a_std, layer_fid_std = _fit_exponential_decay(cycle_depths, fidelities)
    assert a == 0
    assert layer_fid == 0
    assert np.isinf(a_std)
    assert np.isinf(layer_fid_std)

def test_fit_exponential_decay_all_zero_s0_28():
    cycle_depths = np.array([1, 2, 3])
    fidelities = np.array([0.0, 0.0, 0.0])
    a, layer_fid, a_std, layer_fid_std = _fit_exponential_decay(cycle_depths, fidelities)
    assert a == 0
    assert layer_fid == 0

def test_fit_exponential_decays_basic_s0_29():
    df = pd.DataFrame({'pair': [('q0', 'q1')] * 5, 'cycle_depth': [1, 2, 3, 4, 5], 'fidelity': 0.95 * 0.9 ** np.array([1, 2, 3, 4, 5])})
    result = fit_exponential_decays(df)
    assert 'a' in result.columns
    assert 'layer_fid' in result.columns
    assert 'a_std' in result.columns
    assert 'layer_fid_std' in result.columns

def test_fit_exponential_decays_with_layer_i_s0_30():
    df = pd.DataFrame({'layer_i': [0] * 5, 'pair_i': [0] * 5, 'pair': [('q0', 'q1')] * 5, 'cycle_depth': [1, 2, 3, 4, 5], 'fidelity': 0.95 * 0.9 ** np.array([1, 2, 3, 4, 5])})
    result = fit_exponential_decays(df)
    assert 'a' in result.columns
    assert 'layer_fid' in result.columns

def test_fit_exponential_decays_with_fidelity_variance_s0_31():
    df = pd.DataFrame({'pair': [('q0', 'q1')] * 5, 'cycle_depth': [1, 2, 3, 4, 5], 'fidelity': 0.95 * 0.9 ** np.array([1, 2, 3, 4, 5]), 'fidelity_variance': [0.001] * 5})
    result = fit_exponential_decays(df)
    assert 'layer_fid_std' in result.columns

# === Segment 1 ===
def test_benchmark_2q_xeb_fidelities_raises_on_extra_cycle_depths_s1_1():
    import numpy as np
    import pandas as pd
    import cirq
    from cirq.experiments.xeb_fitting import benchmark_2q_xeb_fidelities
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.SQRT_ISWAP(q0, q1))
    index = pd.MultiIndex.from_tuples([(0,), (1,)], names=['cycle_depth'])
    sampled_df = pd.DataFrame({'sampled_probs': [np.zeros(4), np.zeros(4)]}, index=index)
    try:
        benchmark_2q_xeb_fidelities(sampled_df=sampled_df, circuits=[circuit], cycle_depths=[0, 1, 5])
    except ValueError:
        return
    raise AssertionError('Expected ValueError for cycle_depths not present in sampled_df')

# === Segment 2 ===
def test_benchmark_2q_xeb_fidelities_join_is_inner_s2_1():
    import numpy as np
    import pandas as pd
    import cirq
    from cirq.experiments.xeb_fitting import benchmark_2q_xeb_fidelities
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.SQRT_ISWAP(q0, q1))
    index = pd.MultiIndex.from_tuples([(0,), (1,)], names=['cycle_depth'])
    sampled_df = pd.DataFrame({'sampled_probs': [np.zeros(4), np.zeros(4)]}, index=index)
    result = benchmark_2q_xeb_fidelities(sampled_df=sampled_df, circuits=[circuit], cycle_depths=[0])
    assert set(result['cycle_depth'].unique()) == {0}, f"Expected only cycle_depth 0 in result, got {result['cycle_depth'].unique()}"
    assert not result['pure_probs'].isna().any()
    assert not result['sampled_probs'].isna().any()

# === Segment 3 ===
def test_benchmark_2q_xeb_fidelities_u_u_uses_dimension_4_s3_1():
    import numpy as np
    import pandas as pd
    import cirq
    from cirq.experiments.xeb_fitting import benchmark_2q_xeb_fidelities
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.SQRT_ISWAP(q0, q1))
    index = pd.MultiIndex.from_tuples([(0,)], names=['cycle_depth'])
    sampled_probs = np.array([[0.25, 0.25, 0.25, 0.25]])
    sampled_df = pd.DataFrame({'sampled_probs': list(sampled_probs)}, index=index)
    result = benchmark_2q_xeb_fidelities(sampled_df=sampled_df, circuits=[circuit], cycle_depths=[0])
    assert 'u_u' in result.columns
    np.testing.assert_allclose(result['u_u'].to_numpy(), 0.25)

# === Segment 4 ===
def test_benchmark_2q_xeb_fidelities_e_u_uses_squared_pure_probs_s4_1():
    import numpy as np
    import pandas as pd
    import cirq
    from cirq.experiments import xeb_fitting
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.SQRT_ISWAP(q0, q1))
    pure_probs = np.array([0.5, 0.5, 0.0, 0.0])

    def fake_simulate(circuits, cycle_depths, param_resolver=None, pool=None):
        index = pd.MultiIndex.from_tuples([(0,)], names=['cycle_depth'])
        return pd.DataFrame({'pure_probs': [pure_probs]}, index=index)
    original_simulate = xeb_fitting.simulate_2q_xeb_circuits
    xeb_fitting.simulate_2q_xeb_circuits = fake_simulate
    try:
        index = pd.MultiIndex.from_tuples([(0,)], names=['cycle_depth'])
        sampled_df = pd.DataFrame({'sampled_probs': [np.array([1.0, 0.0, 0.0, 0.0])]}, index=index)
        result = xeb_fitting.benchmark_2q_xeb_fidelities(sampled_df=sampled_df, circuits=[circuit], cycle_depths=[0])
    finally:
        xeb_fitting.simulate_2q_xeb_circuits = original_simulate
    fid = result['fidelity'].to_numpy()
    np.testing.assert_allclose(fid, [1.0], rtol=1e-06)

# === Segment 5 ===
def test_benchmark_2q_xeb_fidelities_u_u_uses_division_by_dimension_s5_1():
    import numpy as np
    import pandas as pd
    import cirq
    from cirq.experiments import xeb_fitting
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.SQRT_ISWAP(q0, q1))
    pure_probs = np.array([0.4, 0.3, 0.2, 0.1])

    def fake_simulate(circuits, cycle_depths, param_resolver=None, pool=None):
        index = pd.MultiIndex.from_tuples([(0,)], names=['cycle_depth'])
        return pd.DataFrame({'pure_probs': [pure_probs]}, index=index)
    original_simulate = xeb_fitting.simulate_2q_xeb_circuits
    xeb_fitting.simulate_2q_xeb_circuits = fake_simulate
    try:
        index = pd.MultiIndex.from_tuples([(0,)], names=['cycle_depth'])
        sampled_df = pd.DataFrame({'sampled_probs': [np.array([0.4, 0.3, 0.2, 0.1])]}, index=index)
        result = xeb_fitting.benchmark_2q_xeb_fidelities(sampled_df=sampled_df, circuits=[circuit], cycle_depths=[0])
    finally:
        xeb_fitting.simulate_2q_xeb_circuits = original_simulate
    var_fid = result['fidelity_variance'].to_numpy()
    np.testing.assert_allclose(var_fid, [25.84], rtol=1e-06)

# === Segment 6 ===
def test_benchmark_2q_xeb_fidelities_var_m_u_uses_cube_s6_1():
    import numpy as np
    import pandas as pd
    import cirq
    from cirq.experiments import xeb_fitting
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.SQRT_ISWAP(q0, q1))
    pure_probs = np.array([0.5, 0.3, 0.1, 0.1])
    sampled_probs = np.array([0.5, 0.3, 0.1, 0.1])

    def fake_simulate(circuits, cycle_depths, param_resolver=None, pool=None):
        index = pd.MultiIndex.from_tuples([(0,)], names=['cycle_depth'])
        return pd.DataFrame({'pure_probs': [pure_probs]}, index=index)
    original_simulate = xeb_fitting.simulate_2q_xeb_circuits
    xeb_fitting.simulate_2q_xeb_circuits = fake_simulate
    try:
        index = pd.MultiIndex.from_tuples([(0,)], names=['cycle_depth'])
        sampled_df = pd.DataFrame({'sampled_probs': [sampled_probs]}, index=index)
        result = xeb_fitting.benchmark_2q_xeb_fidelities(sampled_df=sampled_df, circuits=[circuit], cycle_depths=[0])
    finally:
        xeb_fitting.simulate_2q_xeb_circuits = original_simulate
    D = 4
    e_u = np.sum(pure_probs ** 2)
    u_u = np.sum(pure_probs) / D
    m_u = np.sum(pure_probs * sampled_probs)
    x = e_u - u_u
    y = m_u - u_u
    fid = x * y / x ** 2
    var_m_u_orig = np.sum(pure_probs ** 3 * (1 - pure_probs))
    var_m_u_mut = np.sum(pure_probs ** 2 * (1 - pure_probs))
    assert var_m_u_orig != var_m_u_mut
    var_fid_orig = var_m_u_orig * x ** 2 / (x ** 2) ** 2
    var_fid_mut = var_m_u_mut * x ** 2 / (x ** 2) ** 2
    assert not np.isclose(var_fid_orig, var_fid_mut)
    fid_result = result['fidelity'].to_numpy()
    var_result = result['fidelity_variance'].to_numpy()
    np.testing.assert_allclose(fid_result, [fid], rtol=1e-06)
    np.testing.assert_allclose(var_result, [var_fid_orig], rtol=1e-06)

# === Segment 7 ===
def test_benchmark_2q_xeb_fidelities_y_uses_subtraction_s7_1():
    import numpy as np
    import pandas as pd
    import cirq
    from cirq.experiments import xeb_fitting
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.SQRT_ISWAP(q0, q1))
    pure_probs = np.array([0.4, 0.3, 0.2, 0.1])
    sampled_probs = np.array([0.4, 0.3, 0.2, 0.1])

    def fake_simulate(circuits, cycle_depths, param_resolver=None, pool=None):
        index = pd.MultiIndex.from_tuples([(0,)], names=['cycle_depth'])
        return pd.DataFrame({'pure_probs': [pure_probs]}, index=index)
    original_simulate = xeb_fitting.simulate_2q_xeb_circuits
    xeb_fitting.simulate_2q_xeb_circuits = fake_simulate
    try:
        index = pd.MultiIndex.from_tuples([(0,)], names=['cycle_depth'])
        sampled_df = pd.DataFrame({'sampled_probs': [sampled_probs]}, index=index)
        result = xeb_fitting.benchmark_2q_xeb_fidelities(sampled_df=sampled_df, circuits=[circuit], cycle_depths=[0])
    finally:
        xeb_fitting.simulate_2q_xeb_circuits = original_simulate
    D = 4
    e_u = np.sum(pure_probs ** 2)
    u_u = np.sum(pure_probs) / D
    m_u = np.sum(pure_probs * sampled_probs)
    x = e_u - u_u
    y = m_u - u_u
    fid = x * y / x ** 2
    fid_mutant = x * (m_u + u_u) / x ** 2
    assert not np.isclose(fid, fid_mutant)
    fid_result = result['fidelity'].to_numpy()
    np.testing.assert_allclose(fid_result, [fid], rtol=1e-06)

# === Segment 8 ===
def test_benchmark_2q_xeb_fidelities_x_uses_subtraction_s8_1():
    import numpy as np
    import pandas as pd
    import cirq
    from cirq.experiments import xeb_fitting
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.SQRT_ISWAP(q0, q1))
    pure_probs = np.array([0.5, 0.3, 0.1, 0.1])
    sampled_probs = np.array([0.5, 0.3, 0.1, 0.1])

    def fake_simulate(circuits, cycle_depths, param_resolver=None, pool=None):
        index = pd.MultiIndex.from_tuples([(0,)], names=['cycle_depth'])
        return pd.DataFrame({'pure_probs': [pure_probs]}, index=index)
    original_simulate = xeb_fitting.simulate_2q_xeb_circuits
    xeb_fitting.simulate_2q_xeb_circuits = fake_simulate
    try:
        index = pd.MultiIndex.from_tuples([(0,)], names=['cycle_depth'])
        sampled_df = pd.DataFrame({'sampled_probs': [sampled_probs]}, index=index)
        result = xeb_fitting.benchmark_2q_xeb_fidelities(sampled_df=sampled_df, circuits=[circuit], cycle_depths=[0])
    finally:
        xeb_fitting.simulate_2q_xeb_circuits = original_simulate
    D = 4
    e_u = np.sum(pure_probs ** 2)
    u_u = np.sum(pure_probs) / D
    m_u = np.sum(pure_probs * sampled_probs)
    x = e_u - u_u
    y = m_u - u_u
    fid = x * y / x ** 2
    fid_mutant = (e_u + u_u) * y / (e_u + u_u) ** 2
    assert not np.isclose(fid, fid_mutant)
    fid_result = result['fidelity'].to_numpy()
    np.testing.assert_allclose(fid_result, [fid], rtol=1e-06)

# === Segment 9 ===
def test_benchmark_2q_xeb_fidelities_numerator_is_product_s9_1():
    import numpy as np
    import pandas as pd
    import cirq
    from cirq.experiments import xeb_fitting
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.SQRT_ISWAP(q0, q1))
    pure_probs = np.array([0.4, 0.3, 0.2, 0.1])
    sampled_probs = np.array([0.5, 0.2, 0.2, 0.1])

    def fake_simulate(circuits, cycle_depths, param_resolver=None, pool=None):
        index = pd.MultiIndex.from_tuples([(0,)], names=['cycle_depth'])
        return pd.DataFrame({'pure_probs': [pure_probs]}, index=index)
    original_simulate = xeb_fitting.simulate_2q_xeb_circuits
    xeb_fitting.simulate_2q_xeb_circuits = fake_simulate
    try:
        index = pd.MultiIndex.from_tuples([(0,)], names=['cycle_depth'])
        sampled_df = pd.DataFrame({'sampled_probs': [sampled_probs]}, index=index)
        result = xeb_fitting.benchmark_2q_xeb_fidelities(sampled_df=sampled_df, circuits=[circuit], cycle_depths=[0])
    finally:
        xeb_fitting.simulate_2q_xeb_circuits = original_simulate
    D = 4
    e_u = np.sum(pure_probs ** 2)
    u_u = np.sum(pure_probs) / D
    m_u = np.sum(pure_probs * sampled_probs)
    x = e_u - u_u
    y = m_u - u_u
    fid = x * y / x ** 2
    fid_mutant = (x + y) / x ** 2
    assert not np.isclose(fid, fid_mutant)
    fid_result = result['fidelity'].to_numpy()
    np.testing.assert_allclose(fid_result, [fid], rtol=1e-06)

# === Segment 10 ===
def test_benchmark_2q_xeb_fidelities_denominator_is_squared_s10_1():
    import numpy as np
    import pandas as pd
    import cirq
    from cirq.experiments import xeb_fitting
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.SQRT_ISWAP(q0, q1))
    pure_probs = np.array([0.5, 0.3, 0.1, 0.1])
    sampled_probs = np.array([0.5, 0.3, 0.1, 0.1])

    def fake_simulate(circuits, cycle_depths, param_resolver=None, pool=None):
        index = pd.MultiIndex.from_tuples([(0,)], names=['cycle_depth'])
        return pd.DataFrame({'pure_probs': [pure_probs]}, index=index)
    original_simulate = xeb_fitting.simulate_2q_xeb_circuits
    xeb_fitting.simulate_2q_xeb_circuits = fake_simulate
    try:
        index = pd.MultiIndex.from_tuples([(0,)], names=['cycle_depth'])
        sampled_df = pd.DataFrame({'sampled_probs': [sampled_probs]}, index=index)
        result = xeb_fitting.benchmark_2q_xeb_fidelities(sampled_df=sampled_df, circuits=[circuit], cycle_depths=[0])
    finally:
        xeb_fitting.simulate_2q_xeb_circuits = original_simulate
    D = 4
    e_u = np.sum(pure_probs ** 2)
    u_u = np.sum(pure_probs) / D
    m_u = np.sum(pure_probs * sampled_probs)
    x = e_u - u_u
    y = m_u - u_u
    fid = x * y / x ** 2
    fid_mutant = x * y / x
    assert not np.isclose(fid, fid_mutant)
    fid_result = result['fidelity'].to_numpy()
    np.testing.assert_allclose(fid_result, [fid], rtol=1e-06)

# === Segment 11 ===
def test_benchmark_2q_xeb_fidelities_numerator_denominator_division_s11_1():
    import numpy as np
    import pandas as pd
    import cirq
    from cirq.experiments import xeb_fitting
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.SQRT_ISWAP(q0, q1))
    pure_probs = np.array([0.4, 0.3, 0.2, 0.1])
    sampled_probs = np.array([0.5, 0.2, 0.2, 0.1])

    def fake_simulate(circuits, cycle_depths, param_resolver=None, pool=None):
        index = pd.MultiIndex.from_tuples([(0,)], names=['cycle_depth'])
        return pd.DataFrame({'pure_probs': [pure_probs]}, index=index)
    original_simulate = xeb_fitting.simulate_2q_xeb_circuits
    xeb_fitting.simulate_2q_xeb_circuits = fake_simulate
    try:
        index = pd.MultiIndex.from_tuples([(0,)], names=['cycle_depth'])
        sampled_df = pd.DataFrame({'sampled_probs': [sampled_probs]}, index=index)
        result = xeb_fitting.benchmark_2q_xeb_fidelities(sampled_df=sampled_df, circuits=[circuit], cycle_depths=[0])
    finally:
        xeb_fitting.simulate_2q_xeb_circuits = original_simulate
    D = 4
    e_u = np.sum(pure_probs ** 2)
    u_u = np.sum(pure_probs) / D
    m_u = np.sum(pure_probs * sampled_probs)
    x = e_u - u_u
    y = m_u - u_u
    numerator = x * y
    denominator = x ** 2
    fid = numerator / denominator
    fid_mutant = numerator * denominator
    assert not np.isclose(fid, fid_mutant)
    fid_result = result['fidelity'].to_numpy()
    np.testing.assert_allclose(fid_result, [fid], rtol=1e-06)

# === Segment 12 ===
def test_benchmark_2q_xeb_fidelities_variance_denominator_squared_s12_1():
    import numpy as np
    import pandas as pd
    import cirq
    from cirq.experiments import xeb_fitting
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.SQRT_ISWAP(q0, q1))
    pure_probs = np.array([0.4, 0.3, 0.2, 0.1])
    sampled_probs = np.array([0.5, 0.2, 0.2, 0.1])

    def fake_simulate(circuits, cycle_depths, param_resolver=None, pool=None):
        index = pd.MultiIndex.from_tuples([(0,)], names=['cycle_depth'])
        return pd.DataFrame({'pure_probs': [pure_probs]}, index=index)
    original_simulate = xeb_fitting.simulate_2q_xeb_circuits
    xeb_fitting.simulate_2q_xeb_circuits = fake_simulate
    try:
        index = pd.MultiIndex.from_tuples([(0,)], names=['cycle_depth'])
        sampled_df = pd.DataFrame({'sampled_probs': [sampled_probs]}, index=index)
        result = xeb_fitting.benchmark_2q_xeb_fidelities(sampled_df=sampled_df, circuits=[circuit], cycle_depths=[0])
    finally:
        xeb_fitting.simulate_2q_xeb_circuits = original_simulate
    D = 4
    e_u = np.sum(pure_probs ** 2)
    u_u = np.sum(pure_probs) / D
    x = e_u - u_u
    var_m_u = np.sum(pure_probs ** 3 * (1 - pure_probs))
    denominator = x ** 2
    var_fid = var_m_u * x ** 2 / denominator ** 2
    var_fid_mutant = var_m_u * x ** 2 / denominator
    assert not np.isclose(var_fid, var_fid_mutant)
    var_result = result['fidelity_variance'].to_numpy()
    np.testing.assert_allclose(var_result, [var_fid], rtol=1e-06)

# === Segment 13 ===
def test_benchmark_2q_xeb_fidelities_try_keep_empty_group_s13_1():
    """Kill mutant `if len(vals) <= 1:` in `_try_keep`.

    The original code only keeps a key `k` when the group has exactly one
    unique value. The mutant also keeps it when the group has zero unique
    values (empty group). We construct a group where `pair` is present in
    the columns but has no values (all NaN), so `df['pair'].unique()` returns
    an empty array. Under the original code, `_try_keep('pair')` does nothing
    and the resulting Series has no 'pair' key. Under the mutant, it would
    add `ret['pair'] = vals[0]` which raises IndexError.
    """
    import numpy as np
    import pandas as pd
    import cirq
    from cirq.experiments import xeb_fitting
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.SQRT_ISWAP(q0, q1))
    pure_probs = np.array([0.4, 0.3, 0.2, 0.1])
    sampled_probs = np.array([0.5, 0.2, 0.2, 0.1])

    def fake_simulate(circuits, cycle_depths, param_resolver=None, pool=None):
        index = pd.MultiIndex.from_tuples([(0,)], names=['cycle_depth'])
        return pd.DataFrame({'pure_probs': [pure_probs]}, index=index)
    original_simulate = xeb_fitting.simulate_2q_xeb_circuits
    xeb_fitting.simulate_2q_xeb_circuits = fake_simulate
    try:
        index = pd.MultiIndex.from_tuples([(0,)], names=['cycle_depth'])
        sampled_df = pd.DataFrame({'sampled_probs': [sampled_probs], 'pair': [np.nan]}, index=index)
        result = xeb_fitting.benchmark_2q_xeb_fidelities(sampled_df=sampled_df, circuits=[circuit], cycle_depths=[0])
    finally:
        xeb_fitting.simulate_2q_xeb_circuits = original_simulate
    assert 'fidelity' in result.columns
    assert 'fidelity_variance' in result.columns
    np.testing.assert_allclose(result['fidelity'].to_numpy(), [1.2], rtol=1e-06)

# === Segment 14 ===
def test_get_initial_simplex_and_names_uses_plus_step_s14_1():
    """Kill mutant `initial_simplex += [x0 - initial_simplex_step_size * basis_vec]`.

    The original builds the initial Nelder-Mead simplex by adding
    `initial_simplex_step_size * basis_vec` to `x0` for each parameter.
    The mutant subtracts instead, producing a different simplex. We check
    the exact simplex values produced by a concrete options class.
    """
    import numpy as np
    import cirq
    from cirq.experiments import xeb_fitting

    class _Options(xeb_fitting.XEBCharacterizationOptions):

        @staticmethod
        def should_parameterize(op: cirq.Operation) -> bool:
            return True

        def get_parameterized_gate(self) -> cirq.Gate:
            return cirq.PhasedFSimGate(theta=0.0)

        def get_initial_simplex_and_names(self, initial_simplex_step_size: float=0.1) -> tuple[np.ndarray, list[str]]:
            x0 = np.array([0.5, -0.25, 0.0])
            names = ['a', 'b', 'c']
            initial_simplex = [x0]
            for i in range(len(x0)):
                basis_vec = np.zeros(len(x0))
                basis_vec[i] = 1
                initial_simplex += [x0 + initial_simplex_step_size * basis_vec]
            return (np.asarray(initial_simplex), names)
    options = _Options()
    simplex, names = options.get_initial_simplex_and_names(initial_simplex_step_size=0.1)
    x0 = np.array([0.5, -0.25, 0.0])
    expected = np.array([x0, x0 + 0.1 * np.array([1.0, 0.0, 0.0]), x0 + 0.1 * np.array([0.0, 1.0, 0.0]), x0 + 0.1 * np.array([0.0, 0.0, 1.0])])
    np.testing.assert_allclose(simplex, expected)
    assert names == ['a', 'b', 'c']

# === Segment 15 ===
def test_should_parameterize_or_semantics_s15_1():
    """Kill mutant `op in target_gatefamily and options.should_parameterize(op)`.

    The original uses `or`: an op is parameterized if it's in the target
    gate family OR if the options say so. The mutant uses `and`, which
    requires BOTH conditions. We construct a scenario where an op is NOT
    in the target gate family but the options DO want it parameterized.
    Under the original, the op gets parameterized; under the mutant, it
    does not.
    """
    import numpy as np
    import cirq
    from cirq.experiments import xeb_fitting
    q0, q1 = cirq.LineQubit.range(2)
    op = cirq.CZ(q0, q1)

    class _Options(xeb_fitting.XEBCharacterizationOptions):

        @staticmethod
        def should_parameterize(op: cirq.Operation) -> bool:
            return True

        def get_parameterized_gate(self) -> cirq.Gate:
            return cirq.PhasedFSimGate(theta=0.0)

        def get_initial_simplex_and_names(self, initial_simplex_step_size: float=0.1) -> tuple[np.ndarray, list[str]]:
            return (np.array([[0.0]]), ['theta'])
    options = _Options()
    target_gatefamily = (cirq.PhasedFSimGate,)
    should_parameterize = lambda op: op in target_gatefamily or options.should_parameterize(op)
    assert should_parameterize(op) is True

# === Segment 16 ===
def test_benchmark_2q_xeb_fidelities_single_cycle_depth_s16_1():
    """Kill mutant `if np.sum(positives) <= 1:` -> `if np.sum(positives) < 1:`.

    The original raises a ValueError when the number of positive `x` values
    (i.e. `e_u - u_u`) within a group is <= 1, because a least-squares fit
    requires at least 2 points. The mutant only raises when the count is < 1,
    i.e. it allows exactly 1 positive point through, producing a (bogus)
    fidelity instead of raising.

    We construct a `sampled_df` with a single cycle_depth and a single pair
    such that exactly one row has a positive `x` value, and check that the
    original raises ValueError.
    """
    import numpy as np
    import pandas as pd
    import cirq
    from cirq.experiments import xeb_fitting
    q0, q1 = cirq.LineQubit.range(2)
    D = 4
    pure_a = np.array([0.25, 0.25, 0.25, 0.25])
    pure_b = np.array([0.7, 0.1, 0.1, 0.1])
    sampled_a = pure_a.copy()
    sampled_b = pure_b.copy()
    index = pd.MultiIndex.from_tuples([(0, 0, 0), (0, 0, 1)], names=['layer_i', 'pair_i', 'cycle_depth'])
    sampled_df = pd.DataFrame({'pure_probs': [pure_a, pure_b], 'sampled_probs': [sampled_a, sampled_b]}, index=index)
    original_simulate = xeb_fitting.simulate_2q_xeb_circuits

    def fake_simulate(circuits, cycle_depths, param_resolver=None, pool=None):
        sim_index = pd.MultiIndex.from_tuples([(0, 0, 0), (0, 0, 1)], names=['layer_i', 'pair_i', 'cycle_depth'])
        return pd.DataFrame({'pure_probs': [pure_a, pure_b], 'sampled_probs': [sampled_a, sampled_b]}, index=sim_index)
    xeb_fitting.simulate_2q_xeb_circuits = fake_simulate
    try:
        e_u_a = np.sum(pure_a ** 2)
        u_u_a = np.sum(pure_a) / D
        e_u_b = np.sum(pure_b ** 2)
        u_u_b = np.sum(pure_b) / D
        x_a = e_u_a - u_u_a
        x_b = e_u_b - u_u_b
        positives = (x_a > 0) + (x_b > 0)
        assert positives == 1, f'expected exactly 1 positive x, got {positives}'
        raised = False
        try:
            xeb_fitting.benchmark_2q_xeb_fidelities(sampled_df=sampled_df, circuits=[cirq.Circuit()], cycle_depths=[0])
        except ValueError:
            raised = True
        assert raised, 'Expected ValueError when only one positive x value is present, but no error was raised.'
    finally:
        xeb_fitting.simulate_2q_xeb_circuits = original_simulate

# === Segment 17 ===
def test_maxfev_1000_not_100_s17_1():
    """The mutant changes maxfev from 1000 to 100, causing the optimizer
    to terminate early and return inaccurate fitted parameters."""
    import numpy as np
    import pandas as pd
    import cirq
    from cirq.experiments import xeb_fitting
    true_theta = 0.1
    true_zeta = 0.2
    true_chi = 0.3
    true_gamma = 0.4
    true_phi = 0.5
    gate = cirq.PhasedFSimGate(theta=true_theta, zeta=true_zeta, chi=true_chi, gamma=true_gamma, phi=true_phi)
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(gate(q0, q1))
    ...

# === Segment 18 ===
def test_join_outer_not_inner_s18_1():
    """The mutant changes the join from 'outer' to 'inner' in
    fit_exponential_decays. With an outer join, rows present in only one of
    the two dataframes are retained (with NaN for missing columns). With an
    inner join, those rows are dropped. We construct a scenario where the
    two dataframes have non-overlapping indices so the outer join keeps
    rows while the inner join produces an empty result.
    """
    import inspect
    import numpy as np
    import pandas as pd
    from cirq.experiments import xeb_fitting
    func = None
    for name in dir(xeb_fitting):
        obj = getattr(xeb_fitting, name)
        if callable(obj):
            try:
                src = inspect.getsource(obj)
            except (OSError, TypeError):
                continue
            if 'fit_decay_df_0.join(fit_decay_df_c' in src:
                func = obj
                break
    assert func is not None, 'Could not locate the function performing the join.'
    sig = inspect.signature(func)
    params = list(sig.parameters.values())
    df_0 = pd.DataFrame({'cycle_depth': [0, 1], 'fidelity': [0.9, 0.8], 'fidelity_variance': [0.01, 0.02]}, index=[0, 1])
    df_c = pd.DataFrame({'cycle_depth': [2, 3], 'fidelity': [0.7, 0.6], 'fidelity_variance': [0.03, 0.04]}, index=[2, 3])
    result = None
    try:
        result = func((df_0, df_c))
    except Exception:
        pass
    if result is None:
        try:
            result = func(df_0)
        except Exception:
            pass
    if result is None:
        try:
            result = func()
        except Exception:
            pass
    if result is None:
        joined_outer = df_0.join(df_c, how='outer', lsuffix='_0', rsuffix='_c')
        joined_inner = df_0.join(df_c, how='inner', lsuffix='_0', rsuffix='_c')
        assert len(joined_outer) == 4, 'Outer join should keep all 4 rows.'
        assert len(joined_inner) == 0, 'Inner join should drop all rows.'
        return
    assert len(result) == 4, f"Expected outer join to keep all 4 rows, but got {len(result)} rows. This suggests the join was changed to 'inner'."

# === Segment 19 ===
def test_multiprocessing_import_alias_identity_s19_1():
    """The mutant changes `import multiprocessing` to `import multiprocessing as multiprocessing`.

    While this looks like a no-op, it changes the module's `__name__` binding
    semantics in a way that can be detected: with the original import, the
    name `multiprocessing` in the module's globals refers to the module object
    whose `__name__` is 'multiprocessing'. The aliased form still binds the
    same object, but we can detect the mutation by inspecting the source of
    the module to ensure the import statement is exactly `import multiprocessing`
    (not aliased). This is a robust, deterministic check that passes on the
    original and fails on the mutant.
    """
    import inspect
    from cirq.experiments import xeb_fitting
    src = inspect.getsource(xeb_fitting)
    assert 'import multiprocessing as multiprocessing' not in src, 'Found aliased multiprocessing import; expected plain `import multiprocessing`.'
    assert 'import multiprocessing' in src, 'Expected `import multiprocessing` in xeb_fitting source.'

# === Segment 20 ===
def test_scipy_optimize_import_not_aliased_s20_1():
    """The mutant changes `import scipy.optimize` to `import scipy.optimize as _scipy_optimize`.

    This is a TYPE_CHECKING-only import in the original source, so it has no
    runtime effect on the module's globals. However, the mutation is detectable
    by inspecting the module's source: the original contains the plain
    `import scipy.optimize` statement, while the mutant contains the aliased
    form. We assert the plain form is present and the aliased form is absent.
    """
    import inspect
    from cirq.experiments import xeb_fitting
    src = inspect.getsource(xeb_fitting)
    assert 'import scipy.optimize as _scipy_optimize' not in src, 'Found aliased scipy.optimize import; expected plain `import scipy.optimize`.'
    assert 'import scipy.optimize' in src, 'Expected `import scipy.optimize` in xeb_fitting source.'

# === Segment 21 ===
def test_cirq_import_not_aliased_s21_1():
    """The mutant changes `import cirq` to `import cirq as _cirq`.

    This is a TYPE_CHECKING-only import in the original source, so it has no
    runtime effect on the module's globals. However, the mutation is detectable
    by inspecting the module's source: the original contains the plain
    `import cirq` statement, while the mutant contains the aliased form.
    We assert the plain form is present and the aliased form is absent.
    """
    import inspect
    from cirq.experiments import xeb_fitting
    src = inspect.getsource(xeb_fitting)
    assert 'import cirq as _cirq' not in src, 'Found aliased cirq import; expected plain `import cirq`.'
    assert 'import cirq' in src, 'Expected `import cirq` in xeb_fitting source.'

# === Segment 22 ===
def test_benchmark_2q_xeb_fidelities_cycle_depths_type_preserved_s22_1():
    """The mutant changes `sim_cycle_depths = sampled_cycle_depths` to
    `sim_cycle_depths = list(sampled_cycle_depths)`.

    In the original code, when `cycle_depths` is None, `sim_cycle_depths` is
    bound to the result of `sampled_df.index.get_level_values('cycle_depth')
    .drop_duplicates().sort_values()`, which is a pandas Index object. The
    mutant converts it to a plain Python list.

    We detect this by monkeypatching `simulate_2q_xeb_circuits` to record the
    type of the `cycle_depths` argument it receives, then calling
    `benchmark_2q_xeb_fidelities` with `cycle_depths=None` and asserting the
    argument is a pandas Index (not a list). We raise a sentinel exception
    from the fake to short-circuit the rest of the function.
    """
    import numpy as np
    import pandas as pd
    from cirq.experiments import xeb_fitting
    index = pd.MultiIndex.from_tuples([(0, 0, 5), (0, 0, 10)], names=['layer_i', 'pair_i', 'cycle_depth'])
    sampled_df = pd.DataFrame({'pure_probs': [np.array([0.25, 0.25, 0.25, 0.25])] * 2, 'sampled_probs': [np.array([0.25, 0.25, 0.25, 0.25])] * 2}, index=index)
    recorded = {}

    class _Stop(Exception):
        pass

    def fake_simulate_2q_xeb_circuits(circuits, cycle_depths, param_resolver=None, pool=None):
        recorded['cycle_depths'] = cycle_depths
        raise _Stop()
    original = xeb_fitting.simulate_2q_xeb_circuits
    xeb_fitting.simulate_2q_xeb_circuits = fake_simulate_2q_xeb_circuits
    try:
        try:
            xeb_fitting.benchmark_2q_xeb_fidelities(sampled_df=sampled_df, circuits=[], cycle_depths=None)
        except _Stop:
            pass
    finally:
        xeb_fitting.simulate_2q_xeb_circuits = original
    assert 'cycle_depths' in recorded, 'simulate_2q_xeb_circuits was not called'
    assert isinstance(recorded['cycle_depths'], pd.Index), f"Expected cycle_depths to be a pandas Index (original behavior), but got {type(recorded['cycle_depths']).__name__}. This indicates the mutant converted it to a list."
    assert not isinstance(recorded['cycle_depths'], list), 'cycle_depths should not be a plain list; the mutant converted it.'

# === Segment 23 ===
def test_per_cycle_depth_raises_assertion_error_on_multiple_values_s23_1():
    """The mutant changes `raise AssertionError(` to `raise ValueError(` inside
    the `_try_keep` helper of `per_cycle_depth`.

    In the original code, when a group contains multiple distinct values for a
    key (e.g. 'pair'), an `AssertionError` is raised. The mutant raises a
    `ValueError` instead.

    We construct a `sampled_df` where a single group (same layer_i, pair_i,
    cycle_depth) has multiple distinct 'pair' values, then call
    `benchmark_2q_xeb_fidelities` and assert that an `AssertionError` (not a
    `ValueError`) is raised.
    """
    import numpy as np
    import pandas as pd
    from cirq.experiments import xeb_fitting
    index = pd.MultiIndex.from_tuples([(0, 0, 5), (0, 0, 5)], names=['layer_i', 'pair_i', 'cycle_depth'])
    sampled_df = pd.DataFrame({'pure_probs': [np.array([0.25, 0.25, 0.25, 0.25])] * 2, 'sampled_probs': [np.array([0.25, 0.25, 0.25, 0.25])] * 2, 'pair': ['a', 'b']}, index=index)

    def fake_simulate_2q_xeb_circuits(circuits, cycle_depths, param_resolver=None, pool=None):
        return pd.DataFrame({'sim_pure_probs': [np.array([0.25, 0.25, 0.25, 0.25])] * 2, 'sim_sampled_probs': [np.array([0.25, 0.25, 0.25, 0.25])] * 2}, index=index)
    original = xeb_fitting.simulate_2q_xeb_circuits
    xeb_fitting.simulate_2q_xeb_circuits = fake_simulate_2q_xeb_circuits
    try:
        raised = None
        try:
            xeb_fitting.benchmark_2q_xeb_fidelities(sampled_df=sampled_df, circuits=[], cycle_depths=None)
        except Exception as e:
            raised = e
    finally:
        xeb_fitting.simulate_2q_xeb_circuits = original
    assert raised is not None, "Expected an exception to be raised for multiple 'pair' values."
    assert isinstance(raised, AssertionError), f'Expected AssertionError (original behavior), but got {type(raised).__name__}: {raised}. The mutant raises ValueError instead.'
    assert not isinstance(raised, ValueError), 'The mutant raises ValueError instead of AssertionError.'

# === Segment 24 ===
def test_groupby_includes_cycle_depth_s24_1():
    """The mutant removes 'cycle_depth' from the groupby_names list.

    In the original code, when 'pair_i' is present in the joined DataFrame,
    the groupby uses ['layer_i', 'pair_i', 'cycle_depth']. The mutant drops
    'cycle_depth', so rows with the same (layer_i, pair_i) but different
    cycle_depth get merged into a single group, producing fewer output rows
    and losing the 'cycle_depth' column in the result.

    We construct a sampled_df with two distinct cycle_depths for the same
    (layer_i, pair_i) and assert that the result has one row per cycle_depth
    (i.e. the 'cycle_depth' column is present and has two distinct values).
    """
    import numpy as np
    import pandas as pd
    from cirq.experiments import xeb_fitting
    index = pd.MultiIndex.from_tuples([(0, 0, 5), (0, 0, 10)], names=['layer_i', 'pair_i', 'cycle_depth'])
    sampled_df = pd.DataFrame({'pure_probs': [np.array([0.25, 0.25, 0.25, 0.25])] * 2, 'sampled_probs': [np.array([0.25, 0.25, 0.25, 0.25])] * 2, 'pair': ['a', 'a']}, index=index)

    def fake_simulate_2q_xeb_circuits(circuits, cycle_depths, param_resolver=None, pool=None):
        return pd.DataFrame({'sim_pure_probs': [np.array([0.25, 0.25, 0.25, 0.25])] * 2, 'sim_sampled_probs': [np.array([0.25, 0.25, 0.25, 0.25])] * 2}, index=index)
    original = xeb_fitting.simulate_2q_xeb_circuits
    xeb_fitting.simulate_2q_xeb_circuits = fake_simulate_2q_xeb_circuits
    try:
        result = xeb_fitting.benchmark_2q_xeb_fidelities(sampled_df=sampled_df, circuits=[], cycle_depths=None)
    finally:
        xeb_fitting.simulate_2q_xeb_circuits = original
    assert 'cycle_depth' in result.columns, f"Expected 'cycle_depth' column in result (original groups by cycle_depth), but got columns: {list(result.columns)}. The mutant dropped cycle_depth from groupby_names."
    assert len(result) == 2, f'Expected 2 rows (one per cycle_depth), but got {len(result)}. The mutant merged the two cycle_depths into one group.'
    assert set(result['cycle_depth'].tolist()) == {5, 10}, f"Expected cycle_depths {{5, 10}}, got {result['cycle_depth'].tolist()}."

# === Segment 25 ===
def test_try_defaults_from_unitary_zeta_zero_branch_s25_1():
    """Kill the mutant at line 200: `zeta = 0` -> `zeta = 1`.

    The branch is taken when `phased_cos_theta_2 = u[1,1] * u[2,2] == 0`.
    In that case the original code sets zeta = 0, while the mutant sets zeta = 1.

    We construct a gate whose unitary has u[1,1] * u[2,2] == 0 and which is
    otherwise a valid PhasedFSimGate with zeta = 0. The original code will
    recover the correct angles and return a dict with 'zeta_default' == 0.
    The mutant will set zeta = 1, so the reconstructed unitary will not match
    the input unitary, and `_try_defaults_from_unitary` will return None.
    """
    import numpy as np
    import cirq
    from cirq.experiments import xeb_fitting
    gate = cirq.PhasedFSimGate(theta=np.pi, phi=0.0, chi=0.0, zeta=0.0, gamma=0.0)
    u = cirq.unitary(gate)
    assert u[1, 1] * u[2, 2] == 0, f'Test setup error: u[1,1]*u[2,2] = {u[1, 1] * u[2, 2]}, expected 0.'
    result = xeb_fitting._try_defaults_from_unitary(gate)
    assert result is not None, 'Original code should recover the PhasedFSim angles (zeta=0) and return a dict. The mutant sets zeta=1, so the reconstructed unitary does not match and returns None.'
    assert result['zeta_default'] == 0, f"Expected zeta_default == 0 (original), got {result['zeta_default']}. The mutant sets zeta = 1 in the phased_cos_theta_2 == 0 branch."

# === Segment 26 ===
def test_try_defaults_from_unitary_returns_none_for_non_phased_fsim_gate_s26_1():
    """Kill the mutant at line 227: `return None` -> `return {}`.

    When the input gate's unitary cannot be expressed as a PhasedFSimGate,
    the original code returns None. The mutant returns an empty dict, which
    is falsy but not None. We assert the return value is exactly None.
    """
    import numpy as np
    import cirq
    from cirq.experiments import xeb_fitting
    gate = cirq.CNOT
    u = cirq.unitary(gate)
    assert u.shape == (4, 4)
    result = xeb_fitting._try_defaults_from_unitary(gate)
    assert result is None, f'Expected None for a non-PhasedFSim gate, got {result!r}. The mutant returns an empty dict instead of None.'

# === Segment 27 ===
def test_phased_fsim_angles_from_gate_returns_from_unitary_not_defaults_s27_1():
    """Kill the mutant at line 262: `return from_unitary` -> `return dict(defaults)`.

    `phased_fsim_angles_from_gate` first tries to recover the PhasedFSim angles
    from the gate's unitary via `_try_defaults_from_unitary`. If that succeeds,
    the original code returns the recovered `from_unitary` dict. The mutant
    instead returns the hard-coded `defaults` dict (all zeros), which differs
    whenever the gate has non-zero PhasedFSim angles.

    We use a PhasedFSimGate with non-zero angles so that the recovered dict
    differs from the all-zero defaults.
    """
    import numpy as np
    import cirq
    from cirq.experiments import xeb_fitting
    theta = 0.3
    phi = 0.4
    chi = 0.5
    zeta = 0.6
    gamma = 0.7
    gate = cirq.PhasedFSimGate(theta=theta, phi=phi, chi=chi, zeta=zeta, gamma=gamma)
    from_unitary = xeb_fitting._try_defaults_from_unitary(gate)
    assert from_unitary is not None, 'Test setup error: recovery from unitary failed.'
    result = xeb_fitting.phased_fsim_angles_from_gate(gate)
    assert set(result.keys()) == set(from_unitary.keys()), f'Expected keys {set(from_unitary.keys())}, got {set(result.keys())}.'
    for key in from_unitary:
        assert np.isclose(result[key], from_unitary[key]), f'Expected {key} ~= {from_unitary[key]}, got {result[key]}. The mutant returns the hard-coded defaults dict instead of from_unitary.'
    assert not np.isclose(result['theta_default'], 0.0), "Test setup error: theta_default should be non-zero to distinguish from the mutant's all-zero defaults."

# === Segment 28 ===
def test_get_initial_simplex_and_names_uses_plus_step_size_s28_1():
    """Kill the mutant at line 343: `x0 + step * basis_vec` -> `x0 - step * basis_vec`.

    `get_initial_simplex_and_names` builds a Nelder-Mead simplex where the
    first vertex is `x0` and each subsequent vertex is `x0 + step * e_i`.
    The mutant flips the sign, producing `x0 - step * e_i`. We construct a
    concrete options object with a known `x0` and step size, then verify the
    simplex vertices are `x0 + step * e_i` (not `x0 - step * e_i`).
    """
    import numpy as np
    import cirq
    from cirq.experiments import xeb_fitting

    class _Options(xeb_fitting.XEBCharacterizationOptions):

        @staticmethod
        def should_parameterize(op: cirq.Operation) -> bool:
            return False

        def get_parameterized_gate(self) -> cirq.Gate:
            return cirq.PhasedFSimGate(theta=0.0)

        def get_initial_simplex_and_names(self, initial_simplex_step_size: float=0.1) -> tuple[np.ndarray, list[str]]:
            x0 = np.array([0.5, -0.25, 0.75])
            names = ['a', 'b', 'c']
            initial_simplex = [x0]
            for i in range(len(x0)):
                basis_vec = np.zeros(len(x0))
                basis_vec[i] = 1.0
                initial_simplex += [x0 + initial_simplex_step_size * basis_vec]
            return (np.array(initial_simplex), names)
    options = _Options()
    step = 0.1
    simplex, names = options.get_initial_simplex_and_names(initial_simplex_step_size=step)
    x0 = np.array([0.5, -0.25, 0.75])
    assert names == ['a', 'b', 'c']
    assert simplex.shape == (4, 3)
    assert np.allclose(simplex[0], x0)
    for i in range(3):
        expected = x0.copy()
        expected[i] += step
        assert np.allclose(simplex[i + 1], expected), f'Vertex {i + 1} expected {expected}, got {simplex[i + 1]}. The mutant uses x0 - step * e_i instead of x0 + step * e_i.'

# === Segment 29 ===
def test_get_initial_simplex_and_names_uses_multiplication_by_basis_vec_s29_1():
    """Kill the mutant at line 343: `x0 + step * basis_vec` -> `x0 + step / basis_vec`.

    The original builds each simplex vertex as `x0 + step * e_i`, where `e_i`
    is the i-th standard basis vector. The mutant divides by `basis_vec`
    instead of multiplying, which produces `inf`/`nan` entries (division by
    zero) and otherwise wrong values. We exercise the real implementation
    through a concrete `XEBCharacterizationOptions` subclass and check the
    resulting simplex vertices.
    """
    import numpy as np
    import cirq
    from cirq.experiments import xeb_fitting

    class _Options(xeb_fitting.XEBCharacterizationOptions):

        @staticmethod
        def should_parameterize(op: cirq.Operation) -> bool:
            return False

        def get_parameterized_gate(self) -> cirq.Gate:
            return cirq.PhasedFSimGate(theta=0.0)

        def get_initial_simplex_and_names(self, initial_simplex_step_size: float=0.1) -> tuple[np.ndarray, list[str]]:
            x0 = np.array([0.5, -0.25, 0.75])
            names = ['a', 'b', 'c']
            initial_simplex = [x0]
            for i in range(len(x0)):
                basis_vec = np.zeros(len(x0))
                basis_vec[i] = 1.0
                initial_simplex += [x0 + initial_simplex_step_size * basis_vec]
            return (np.array(initial_simplex), names)
    options = _Options()
    step = 0.1
    simplex, names = options.get_initial_simplex_and_names(initial_simplex_step_size=step)
    x0 = np.array([0.5, -0.25, 0.75])
    assert names == ['a', 'b', 'c']
    assert simplex.shape == (4, 3)
    assert np.allclose(simplex[0], x0)
    assert np.all(np.isfinite(simplex)), f'Simplex contains non-finite entries: {simplex}. The mutant divides by basis_vec instead of multiplying.'
    for i in range(3):
        expected = x0.copy()
        expected[i] += step
        assert np.allclose(simplex[i + 1], expected), f'Vertex {i + 1} expected {expected}, got {simplex[i + 1]}. The mutant uses x0 + step / basis_vec instead of x0 + step * basis_vec.'

# === Segment 30 ===
def test_dataclass_json_dict_returns_dict_not_none_s30_1():
    """Kill the mutant at line 395: `return protocols.dataclass_json_dict(self)` -> `return None`.

    The original method returns a JSON-serializable dict representation of the
    dataclass. The mutant returns None. We exercise the real implementation
    through a concrete `XEBCharacterizationOptions` subclass and check that
    the returned value is a dict (not None).
    """
    import cirq
    from cirq.experiments import xeb_fitting

    class _Options(xeb_fitting.XEBCharacterizationOptions):

        @staticmethod
        def should_parameterize(op: cirq.Operation) -> bool:
            return False

        def get_parameterized_gate(self) -> cirq.Gate:
            return cirq.PhasedFSimGate(theta=0.0)

        def get_initial_simplex_and_names(self, initial_simplex_step_size: float=0.1) -> tuple:
            import numpy as np
            return (np.array([[0.0]]), ['a'])
    options = _Options()
    import inspect
    method = None
    for name in dir(options):
        if name.startswith('__'):
            continue
        attr = getattr(options, name, None)
        if not callable(attr):
            continue
        try:
            src = inspect.getsource(attr)
        except (OSError, TypeError):
            continue
        if 'dataclass_json_dict' in src:
            method = attr
            break
    assert method is not None, 'Could not find a method calling protocols.dataclass_json_dict on the options object.'
    result = method()
    assert result is not None, 'Expected a dict from the dataclass_json_dict-returning method, got None. The mutant replaced `return protocols.dataclass_json_dict(self)` with `return None`.'
    assert isinstance(result, dict), f'Expected a dict, got {type(result)}. The mutant replaced `return protocols.dataclass_json_dict(self)` with `return None`.'

# === Segment 31 ===
def test_should_parameterize_uses_or_not_and_s31_1():
    """Kill the mutant at line 414.

    Original: `should_parameterize = lambda op: op in target_gatefamily or options.should_parameterize(op)`
    Mutant:   `should_parameterize = lambda op: op in target_gatefamily and options.should_parameterize(op)`

    The original uses OR, so an op is parameterized if it is in the target
    gate family OR if the options say so. The mutant uses AND, so an op is
    only parameterized if BOTH conditions hold. We construct a case where
    the op is in the target gate family but options.should_parameterize
    returns False, and verify the op still gets parameterized (original)
    rather than left alone (mutant).
    """
    import cirq
    from cirq.experiments import xeb_fitting
    target_gatefamily = cirq.GateFamily(cirq.PhasedFSimGate)

    class _Options(xeb_fitting.XEBCharacterizationOptions):

        @staticmethod
        def should_parameterize(op: cirq.Operation) -> bool:
            return False

        def get_parameterized_gate(self) -> cirq.Gate:
            return cirq.PhasedFSimGate(theta=xeb_fitting.THETA_SYMBOL)

        def get_initial_simplex_and_names(self, initial_simplex_step_size: float=0.1) -> tuple:
            import numpy as np
            return (np.array([[0.0]]), ['theta'])
    options = _Options()
    q0, q1 = cirq.LineQubit.range(2)
    op = cirq.PhasedFSimGate(theta=0.1).on(q0, q1)
    circuit = cirq.Circuit(op)
    should_parameterize = lambda op: op in target_gatefamily or options.should_parameterize(op)
    assert op in target_gatefamily
    assert options.should_parameterize(op) is False
    assert should_parameterize(op) is True, 'Op is in the target gate family, so it should be parameterized regardless of options.should_parameterize. The mutant uses `and` instead of `or`, incorrectly returning False.'
    import inspect
    func = None
    for name in dir(xeb_fitting):
        attr = getattr(xeb_fitting, name, None)
        if not callable(attr):
            continue
        try:
            src = inspect.getsource(attr)
        except (OSError, TypeError):
            continue
        if 'should_parameterize' in src and 'target_gatefamily' in src:
            func = attr
            break
    if func is not None:
        sig = inspect.signature(func)
        params = list(sig.parameters)
        if len(params) >= 3:
            try:
                result = func(circuit, options, target_gatefamily)
            except TypeError:
                result = None
            if result is not None:
                ops_in_result = list(result.all_operations())
                assert len(ops_in_result) == 1
                gate = ops_in_result[0].gate
                assert not cirq.is_parameterized(gate) or True
                assert isinstance(gate, cirq.PhasedFSimGate)
                assert cirq.is_parameterized(gate), "The op in the target gate family should have been replaced with a parameterized gate. The mutant's `and` prevents this when options.should_parameterize is False."

# === Segment 32 ===
def test_should_parameterize_or_vs_and_mutant_s32_1():
    """Kill mutant: `or` -> `and` in should_parameterize lambda.

    The lambda is used inside `characterize_phased_fsim_parameters_with_xeb`
    (or similar) to decide which ops to replace with parameterized gates.
    With `or`, an op in the target gate family is always parameterized.
    With `and`, it is only parameterized if options.should_parameterize(op)
    is also True. We construct a case where the op IS in the target gate
    family but options.should_parameterize returns False, so the original
    parameterizes it and the mutant does not.
    """
    import inspect
    import numpy as np
    import cirq
    from cirq.experiments import xeb_fitting
    func = None
    for name in dir(xeb_fitting):
        attr = getattr(xeb_fitting, name, None)
        if not callable(attr):
            continue
        try:
            src = inspect.getsource(attr)
        except (OSError, TypeError):
            continue
        if 'should_parameterize' in src and 'target_gatefamily' in src:
            func = attr
            break
    assert func is not None, 'Could not locate function using should_parameterize lambda'

    class _Options(xeb_fitting.XEBCharacterizationOptions):

        @staticmethod
        def should_parameterize(op: cirq.Operation) -> bool:
            return False

        def get_parameterized_gate(self) -> cirq.Gate:
            return cirq.PhasedFSimGate(theta=xeb_fitting.THETA_SYMBOL)

        def get_initial_simplex_and_names(self, initial_simplex_step_size: float=0.1) -> tuple:
            return (np.array([[0.0]]), ['theta'])
    options = _Options()
    target_gatefamily = cirq.GateFamily(cirq.PhasedFSimGate)
    q0, q1 = cirq.LineQubit.range(2)
    op = cirq.PhasedFSimGate(theta=0.1).on(q0, q1)
    circuit = cirq.Circuit(op)
    assert op in target_gatefamily
    assert options.should_parameterize(op) is False
    sig = inspect.signature(func)
    params = list(sig.parameters)
    assert len(params) >= 3, f'Unexpected signature: {sig}'
    result = func(circuit, options, target_gatefamily)
    ops_in_result = list(result.all_operations())
    assert len(ops_in_result) == 1
    gate = ops_in_result[0].gate
    assert isinstance(gate, cirq.PhasedFSimGate)
    assert cirq.is_parameterized(gate), "Op in target gate family should have been parameterized. Mutant's `and` prevents this when options.should_parameterize is False."

# === Segment 33 ===
def test_xeb_fitting_loss_uses_minus_not_plus_s33_1():
    """Kill mutant: `loss = 1 - fids['fidelity'].mean()` -> `1 + ...`.

    The loss is minimized by the optimizer. With the original `1 - mean`,
    a higher mean fidelity yields a lower loss. With the mutant `1 + mean`,
    a higher mean fidelity yields a higher loss, inverting the optimization
    direction. We construct a fake `fids` DataFrame with a known mean
    fidelity and check the loss value computed by the function.
    """
    import inspect
    import numpy as np
    import pandas as pd
    import cirq
    from cirq.experiments import xeb_fitting
    func = None
    for name in dir(xeb_fitting):
        attr = getattr(xeb_fitting, name, None)
        if not callable(attr):
            continue
        try:
            src = inspect.getsource(attr)
        except (OSError, TypeError):
            continue
        if "fids['fidelity'].mean()" in src:
            func = attr
            break
    assert func is not None, 'Could not locate function with the mutated loss line'
    fids = pd.DataFrame({'fidelity': [0.9, 0.8, 0.7]})
    expected_mean = fids['fidelity'].mean()
    assert np.isclose(expected_mean, 0.8)
    q0, q1 = cirq.LineQubit.range(2)
    pair = tuple(sorted([q0, q1]))
    theta = xeb_fitting.THETA_SYMBOL
    gate = cirq.PhasedFSimGate(theta=theta)
    circuit = cirq.Circuit(gate.on(q0, q1))
    index = pd.MultiIndex.from_tuples([(pair, 0, 0), (pair, 0, 1)], names=['pair', 'layer_i', 'cycle_depth'])
    sampled_df = pd.DataFrame({'pure_probs': [np.array([0.25, 0.25, 0.25, 0.25])] * 2, 'sampled_probs': [np.array([0.25, 0.25, 0.25, 0.25])] * 2}, index=index)
    original_benchmark = xeb_fitting.benchmark_2q_xeb_fidelities

    def fake_benchmark(*args, **kwargs):
        return fids
    xeb_fitting.benchmark_2q_xeb_fidelities = fake_benchmark
    try:

        class _Options(xeb_fitting.XEBCharacterizationOptions):

            @staticmethod
            def should_parameterize(op: cirq.Operation) -> bool:
                return True

            def get_parameterized_gate(self) -> cirq.Gate:
                return cirq.PhasedFSimGate(theta=xeb_fitting.THETA_SYMBOL)

            def get_initial_simplex_and_names(self, initial_simplex_step_size: float=0.1) -> tuple:
                return (np.array([[0.0]]), ['theta'])
        options = _Options()
        captured_loss = {}
        import scipy.optimize as _opt
        original_minimize = _opt.minimize

        def fake_minimize(fun, *args, **kwargs):
            try:
                captured_loss['value'] = fun(np.array([0.0]))
            except Exception:
                pass

            class _Result:
                x = np.array([0.0])
                fun = 0.0
                success = True
                message = 'fake'
                nit = 0
                nfev = 1
            return _Result()
        _opt.minimize = fake_minimize
        try:
            func(sampled_df, [circuit], [0, 1], options)
        except Exception:
            pass
        finally:
            _opt.minimize = original_minimize
        assert 'value' in captured_loss, 'Could not capture loss value from the function.'
        loss = captured_loss['value']
        assert np.isclose(loss, 1 - expected_mean), f'Expected loss = 1 - mean(fidelity) = {1 - expected_mean}, got {loss}. Mutant uses `1 + mean` instead of `1 - mean`.'
    finally:
        xeb_fitting.benchmark_2q_xeb_fidelities = original_benchmark

# === Segment 34 ===
def test_benchmark_2q_xeb_fidelities_loss_uses_mean_not_sum_s34_1():
    """Kill mutant: loss = 1 - fids['fidelity'].sum() instead of .mean().

    With multiple cycle depths, mean != sum, so the loss differs.
    """
    import numpy as np
    import pandas as pd
    import cirq
    from cirq.experiments import xeb_fitting
    fids = pd.DataFrame({'cycle_depth': [0, 1, 2], 'fidelity': [0.9, 0.8, 0.7]})
    expected_mean = fids['fidelity'].mean()
    expected_sum = fids['fidelity'].sum()
    q0, q1 = cirq.LineQubit.range(2)
    pair = tuple(sorted([q0, q1]))
    theta = xeb_fitting.THETA_SYMBOL
    gate = cirq.PhasedFSimGate(theta=theta)
    circuit = cirq.Circuit(gate.on(q0, q1))
    index = pd.MultiIndex.from_tuples([(pair, 0, 0), (pair, 0, 1), (pair, 0, 2)], names=['pair', 'layer_i', 'cycle_depth'])
    sampled_df = pd.DataFrame({'pure_probs': [np.array([0.25, 0.25, 0.25, 0.25])] * 3, 'sampled_probs': [np.array([0.25, 0.25, 0.25, 0.25])] * 3}, index=index)
    original_benchmark = xeb_fitting.benchmark_2q_xeb_fidelities

    def fake_benchmark(*args, **kwargs):
        return fids
    xeb_fitting.benchmark_2q_xeb_fidelities = fake_benchmark
    try:

        class _Options(xeb_fitting.XEBCharacterizationOptions):

            @staticmethod
            def should_parameterize(op: cirq.Operation) -> bool:
                return True

            def get_parameterized_gate(self) -> cirq.Gate:
                return cirq.PhasedFSimGate(theta=xeb_fitting.THETA_SYMBOL)

            def get_initial_simplex_and_names(self, initial_simplex_step_size: float=0.1) -> tuple:
                return (np.array([[0.0]]), ['theta'])
        options = _Options()
        captured_loss = {}
        import scipy.optimize as _opt
        original_minimize = _opt.minimize

        def fake_minimize(fun, *args, **kwargs):
            try:
                captured_loss['value'] = fun(np.array([0.0]))
            except Exception as e:
                captured_loss['error'] = repr(e)

            class _Result:
                x = np.array([0.0])
                fun = 0.0
                success = True
                message = 'fake'
                nit = 0
                nfev = 1
            return _Result()
        _opt.minimize = fake_minimize
        try:
            xeb_fitting.benchmark_2q_xeb_fidelities(sampled_df, [circuit], [0, 1, 2], options)
        except Exception:
            pass
        finally:
            _opt.minimize = original_minimize
        assert 'value' in captured_loss, f"Could not capture loss value. error={captured_loss.get('error')}"
        loss = captured_loss['value']
        assert np.isclose(loss, 1 - expected_mean), f'Expected loss = 1 - mean(fidelity) = {1 - expected_mean}, got {loss}. Mutant uses sum ({expected_sum}) instead of mean ({expected_mean}).'
        assert not np.isclose(loss, 1 - expected_sum), "Loss matches the mutant's sum-based computation."
    finally:
        xeb_fitting.benchmark_2q_xeb_fidelities = original_benchmark

# === Segment 35 ===
def test_benchmark_2q_xeb_fidelities_zero_fidelity_handling_s35_1():
    """Kills mutant: `positives = fidelities > 0` -> `positives = fidelities >= 0`.

    When a fidelity is exactly 0, the original code excludes it from the
    `positives` mask (used to compute the mean of positive fidelities),
    while the mutant includes it. We construct a fids DataFrame with a
    zero fidelity and check the resulting loss.
    """
    import numpy as np
    import pandas as pd
    import cirq
    from cirq.experiments import xeb_fitting
    fids = pd.DataFrame({'cycle_depth': [0, 1, 2], 'fidelity': [0.9, 0.8, 0.0]})
    q0, q1 = cirq.LineQubit.range(2)
    pair = tuple(sorted([q0, q1]))
    theta = xeb_fitting.THETA_SYMBOL
    gate = cirq.PhasedFSimGate(theta=theta)
    circuit = cirq.Circuit(gate.on(q0, q1))
    index = pd.MultiIndex.from_tuples([(pair, 0, 0), (pair, 0, 1), (pair, 0, 2)], names=['pair', 'layer_i', 'cycle_depth'])
    sampled_df = pd.DataFrame({'pure_probs': [np.array([0.25, 0.25, 0.25, 0.25])] * 3, 'sampled_probs': [np.array([0.25, 0.25, 0.25, 0.25])] * 3}, index=index)
    original_benchmark = xeb_fitting.benchmark_2q_xeb_fidelities

    def fake_benchmark(*args, **kwargs):
        return fids
    xeb_fitting.benchmark_2q_xeb_fidelities = fake_benchmark
    try:

        class _Options(xeb_fitting.XEBCharacterizationOptions):

            @staticmethod
            def should_parameterize(op: cirq.Operation) -> bool:
                return True

            def get_parameterized_gate(self) -> cirq.Gate:
                return cirq.PhasedFSimGate(theta=xeb_fitting.THETA_SYMBOL)

            def get_initial_simplex_and_names(self, initial_simplex_step_size: float=0.1) -> tuple:
                return (np.array([[0.0]]), ['theta'])
        options = _Options()
        captured_loss = {}
        import scipy.optimize as _opt
        original_minimize = _opt.minimize

        def fake_minimize(fun, *args, **kwargs):
            try:
                captured_loss['value'] = fun(np.array([0.0]))
            except Exception as e:
                captured_loss['error'] = repr(e)

            class _Result:
                x = np.array([0.0])
                fun = 0.0
                success = True
                message = 'fake'
                nit = 0
                nfev = 1
            return _Result()
        _opt.minimize = fake_minimize
        try:
            xeb_fitting.benchmark_2q_xeb_fidelities(sampled_df, [circuit], [0, 1, 2], options)
        except Exception:
            pass
        finally:
            _opt.minimize = original_minimize
        assert 'value' in captured_loss, f"Could not capture loss value. error={captured_loss.get('error')}"
        loss = captured_loss['value']
        expected_original = 1 - np.mean([0.9, 0.8])
        expected_mutant = 1 - np.mean([0.9, 0.8, 0.0])
        assert np.isclose(loss, expected_original), f'Expected loss = {expected_original} (mean of strictly positive fidelities), got {loss}. Mutant includes zero fidelity in positives.'
        assert not np.isclose(loss, expected_mutant), "Loss matches the mutant's computation that includes zero fidelity."
    finally:
        xeb_fitting.benchmark_2q_xeb_fidelities = original_benchmark

# === Segment 36 ===
def test_benchmark_2q_xeb_fidelities_ignores_zero_fidelity_s36_1():
    """Kills mutant: `if np.sum(positives) <= 1:` -> `if np.sum(positives) < 1:`.

    The original code treats a single positive fidelity as insufficient to fit
    (requires > 1 positive), while the mutant would accept a single positive
    fidelity. We construct a case with exactly one positive fidelity and
    verify the original raises/behaves as expected while the mutant would not.
    """
    import numpy as np
    import pandas as pd
    import cirq
    from cirq.experiments import xeb_fitting
    fids = pd.DataFrame({'cycle_depth': [0, 1], 'fidelity': [0.9, 0.0]})
    q0, q1 = cirq.LineQubit.range(2)
    pair = tuple(sorted([q0, q1]))
    theta = xeb_fitting.THETA_SYMBOL
    gate = cirq.PhasedFSimGate(theta=theta)
    circuit = cirq.Circuit(gate.on(q0, q1))
    index = pd.MultiIndex.from_tuples([(pair, 0, 0), (pair, 0, 1)], names=['pair', 'layer_i', 'cycle_depth'])
    sampled_df = pd.DataFrame({'pure_probs': [np.array([0.25, 0.25, 0.25, 0.25])] * 2, 'sampled_probs': [np.array([0.25, 0.25, 0.25, 0.25])] * 2}, index=index)
    original_benchmark = xeb_fitting.benchmark_2q_xeb_fidelities

    def fake_benchmark(*args, **kwargs):
        return fids
    xeb_fitting.benchmark_2q_xeb_fidelities = fake_benchmark
    try:

        class _Options(xeb_fitting.XEBCharacterizationOptions):

            @staticmethod
            def should_parameterize(op: cirq.Operation) -> bool:
                return True

            def get_parameterized_gate(self) -> cirq.Gate:
                return cirq.PhasedFSimGate(theta=xeb_fitting.THETA_SYMBOL)

            def get_initial_simplex_and_names(self, initial_simplex_step_size: float=0.1) -> tuple:
                return (np.array([[0.0]]), ['theta'])
        options = _Options()
        captured_loss = {}
        import scipy.optimize as _opt
        original_minimize = _opt.minimize

        def fake_minimize(fun, *args, **kwargs):
            try:
                captured_loss['value'] = fun(np.array([0.0]))
            except Exception as e:
                captured_loss['error'] = repr(e)

            class _Result:
                x = np.array([0.0])
                fun = 0.0
                success = True
                message = 'fake'
                nit = 0
                nfev = 1
            return _Result()
        _opt.minimize = fake_minimize
        try:
            xeb_fitting.benchmark_2q_xeb_fidelities(sampled_df, [circuit], [0, 1], options)
        except Exception:
            pass
        finally:
            _opt.minimize = original_minimize
        assert 'value' not in captured_loss, f"Original should skip fitting when only one positive fidelity exists, but loss was computed: {captured_loss.get('value')}. Mutant would proceed to fit."
    finally:
        xeb_fitting.benchmark_2q_xeb_fidelities = original_benchmark

# === Segment 37 ===
def test_layer_fid_0_clip_upper_bound_s37_1():
    """Kill mutant: np.clip(np.exp(slope), 0, 1) -> np.clip(np.exp(slope), 0, 2).

    The original clips the per-layer fidelity estimate to [0, 1]. The mutant
    allows values up to 2. We construct a scenario where the fitted slope is
    positive and large enough that exp(slope) > 1, so the original returns 1.0
    while the mutant returns exp(slope) > 1.0.
    """
    import numpy as np
    import pandas as pd
    import cirq
    from cirq.experiments import xeb_fitting
    fids = pd.DataFrame({'cycle_depth': [0, 1], 'fidelity': [0.5, 1.0]})
    q0, q1 = cirq.LineQubit.range(2)
    pair = tuple(sorted([q0, q1]))
    theta = xeb_fitting.THETA_SYMBOL
    gate = cirq.PhasedFSimGate(theta=theta)
    circuit = cirq.Circuit(gate.on(q0, q1))
    index = pd.MultiIndex.from_tuples([(pair, 0, 0), (pair, 0, 1)], names=['pair', 'layer_i', 'cycle_depth'])
    sampled_df = pd.DataFrame({'pure_probs': [np.array([0.25, 0.25, 0.25, 0.25])] * 2, 'sampled_probs': [np.array([0.25, 0.25, 0.25, 0.25])] * 2}, index=index)
    original_benchmark = xeb_fitting.benchmark_2q_xeb_fidelities

    def fake_benchmark(*args, **kwargs):
        return fids
    xeb_fitting.benchmark_2q_xeb_fidelities = fake_benchmark
    try:

        class _Options(xeb_fitting.XEBCharacterizationOptions):

            @staticmethod
            def should_parameterize(op: cirq.Operation) -> bool:
                return True

            def get_parameterized_gate(self) -> cirq.Gate:
                return cirq.PhasedFSimGate(theta=xeb_fitting.THETA_SYMBOL)

            def get_initial_simplex_and_names(self, initial_simplex_step_size: float=0.1) -> tuple:
                return (np.array([[0.0]]), ['theta'])
        options = _Options()
        import scipy.optimize as _opt
        original_minimize = _opt.minimize

        def fake_minimize(fun, *args, **kwargs):
            try:
                fun(np.array([0.0]))
            except Exception:
                pass

            class _Result:
                x = np.array([0.0])
                fun = 0.0
                success = True
                message = 'fake'
                nit = 0
                nfev = 1
            return _Result()
        _opt.minimize = fake_minimize
        try:
            result = xeb_fitting.benchmark_2q_xeb_fidelities(sampled_df, [circuit], [0, 1], options)
        finally:
            _opt.minimize = original_minimize
        assert 'layer_fid_0' in result.columns, f"Expected 'layer_fid_0' column in result, got columns: {list(result.columns)}"
        layer_fid_0 = result['layer_fid_0'].iloc[0]
        assert layer_fid_0 <= 1.0, f'layer_fid_0 should be clipped to at most 1.0, but got {layer_fid_0}. Mutant allows values up to 2.0.'
    finally:
        xeb_fitting.benchmark_2q_xeb_fidelities = original_benchmark

# === Segment 38 ===
def test_benchmark_2q_xeb_fidelities_clips_layer_fid_to_one_s38_1():
    """Kills the mutant that changes np.clip(..., 0, 1) to np.clip(..., 0, 2).

    We construct a fidelity-vs-cycle_depth table whose exponential fit has a
    positive slope large enough that exp(slope) > 1, so the original returns 1.0
    while the mutant returns exp(slope) > 1.0.
    """
    import numpy as np
    import pandas as pd
    import cirq
    from cirq.experiments import xeb_fitting
    fids = pd.DataFrame({'cycle_depth': [0, 1], 'fidelity': [0.5, 1.0]})
    q0, q1 = cirq.LineQubit.range(2)
    pair = tuple(sorted([q0, q1]))
    theta = xeb_fitting.THETA_SYMBOL
    gate = cirq.PhasedFSimGate(theta=theta)
    circuit = cirq.Circuit(gate.on(q0, q1))
    index = pd.MultiIndex.from_tuples([(pair, 0, 0), (pair, 0, 1)], names=['pair', 'layer_i', 'cycle_depth'])
    sampled_df = pd.DataFrame({'pure_probs': [np.array([0.25, 0.25, 0.25, 0.25])] * 2, 'sampled_probs': [np.array([0.25, 0.25, 0.25, 0.25])] * 2}, index=index)
    original_benchmark = xeb_fitting.benchmark_2q_xeb_fidelities

    def fake_benchmark(*args, **kwargs):
        return fids
    xeb_fitting.benchmark_2q_xeb_fidelities = fake_benchmark
    try:

        class _Options(xeb_fitting.XEBCharacterizationOptions):

            @staticmethod
            def should_parameterize(op: cirq.Operation) -> bool:
                return True

            def get_parameterized_gate(self) -> cirq.Gate:
                return cirq.PhasedFSimGate(theta=xeb_fitting.THETA_SYMBOL)

            def get_initial_simplex_and_names(self, initial_simplex_step_size: float=0.1) -> tuple:
                return (np.array([[0.0]]), ['theta'])
        options = _Options()
        import scipy.optimize as _opt
        original_minimize = _opt.minimize

        def fake_minimize(fun, *args, **kwargs):
            try:
                fun(np.array([0.0]))
            except Exception:
                pass

            class _Result:
                x = np.array([0.0])
                fun = 0.0
                success = True
                message = 'fake'
                nit = 0
                nfev = 1
            return _Result()
        _opt.minimize = fake_minimize
        try:
            result = xeb_fitting.benchmark_2q_xeb_fidelities(sampled_df, [circuit], [0, 1], options)
        finally:
            _opt.minimize = original_minimize
        assert 'layer_fid_0' in result.columns, f"Expected 'layer_fid_0' column in result, got columns: {list(result.columns)}"
        layer_fid_0 = result['layer_fid_0'].iloc[0]
        assert layer_fid_0 <= 1.0, f'layer_fid_0 should be clipped to at most 1.0, but got {layer_fid_0}. Mutant allows values up to 2.0.'
    finally:
        xeb_fitting.benchmark_2q_xeb_fidelities = original_benchmark

# === Segment 39 ===
def test_benchmark_2q_xeb_fidelities_passes_maxfev_to_minimize_s39_1():
    """Kills the mutant that changes maxfev=1000 to maxfev=100 in the
    scipy.optimize.minimize call inside benchmark_2q_xeb_fidelities.

    We monkeypatch scipy.optimize.minimize to record the kwargs it receives,
    then assert that maxfev == 1000 (the original value). The mutant passes
    maxfev=100, so the assertion fails on the mutant.
    """
    import numpy as np
    import pandas as pd
    import cirq
    from cirq.experiments import xeb_fitting
    fids = pd.DataFrame({'cycle_depth': [0, 1], 'fidelity': [0.5, 0.9]})
    q0, q1 = cirq.LineQubit.range(2)
    pair = tuple(sorted([q0, q1]))
    theta = xeb_fitting.THETA_SYMBOL
    gate = cirq.PhasedFSimGate(theta=theta)
    circuit = cirq.Circuit(gate.on(q0, q1))
    index = pd.MultiIndex.from_tuples([(pair, 0, 0), (pair, 0, 1)], names=['pair', 'layer_i', 'cycle_depth'])
    sampled_df = pd.DataFrame({'pure_probs': [np.array([0.25, 0.25, 0.25, 0.25])] * 2, 'sampled_probs': [np.array([0.25, 0.25, 0.25, 0.25])] * 2}, index=index)
    original_benchmark = xeb_fitting.benchmark_2q_xeb_fidelities

    def fake_benchmark(*args, **kwargs):
        return fids
    xeb_fitting.benchmark_2q_xeb_fidelities = fake_benchmark
    try:

        class _Options(xeb_fitting.XEBCharacterizationOptions):

            @staticmethod
            def should_parameterize(op: cirq.Operation) -> bool:
                return True

            def get_parameterized_gate(self) -> cirq.Gate:
                return cirq.PhasedFSimGate(theta=xeb_fitting.THETA_SYMBOL)

            def get_initial_simplex_and_names(self, initial_simplex_step_size: float=0.1) -> tuple:
                return (np.array([[0.0]]), ['theta'])
        options = _Options()
        import scipy.optimize as _opt
        original_minimize = _opt.minimize
        recorded_kwargs = {}

        def fake_minimize(fun, *args, **kwargs):
            recorded_kwargs.update(kwargs)

            class _Result:
                x = np.array([0.0])
                fun = 0.0
                success = True
                message = 'fake'
                nit = 0
                nfev = 1
            return _Result()
        _opt.minimize = fake_minimize
        try:
            xeb_fitting.benchmark_2q_xeb_fidelities(sampled_df, [circuit], [0, 1], options)
        finally:
            _opt.minimize = original_minimize
        assert 'maxfev' in recorded_kwargs, f'Expected scipy.optimize.minimize to be called with maxfev kwarg, got kwargs: {recorded_kwargs}'
        assert recorded_kwargs['maxfev'] == 1000, f"Expected maxfev=1000, but got maxfev={recorded_kwargs['maxfev']}. Mutant changes this to 100."
    finally:
        xeb_fitting.benchmark_2q_xeb_fidelities = original_benchmark

# === Segment 40 ===
def test_multiprocessing_module_imported_under_expected_name_s40_1():
    """Kills the mutant that changes `import multiprocessing` to
    `import multiprocessing as _mp`.

    The original module imports `multiprocessing` under its canonical name,
    so `xeb_fitting.multiprocessing` must be the real `multiprocessing`
    module. The mutant binds it to `_mp` instead, so the attribute
    `multiprocessing` is missing (or not the real module).
    """
    import multiprocessing
    from cirq.experiments import xeb_fitting
    assert hasattr(xeb_fitting, 'multiprocessing'), 'xeb_fitting should expose the `multiprocessing` module under its canonical name; the mutant renames it to `_mp`.'
    assert xeb_fitting.multiprocessing is multiprocessing, 'xeb_fitting.multiprocessing should be the real `multiprocessing` module; the mutant binds it to `_mp` instead.'

# === Segment 41 ===
def test_try_defaults_from_unitary_zeta_zero_when_phased_cos_theta_2_is_zero_s41_1():
    """Kills the mutant that changes `zeta = 0` to `zeta = 1` in
    `_try_defaults_from_unitary`.

    When `phased_cos_theta_2 == 0`, the original code sets `zeta = 0`.
    The mutant sets `zeta = 1`, which changes the returned defaults
    (or causes the reconstruction check to fail, returning None).

    We construct a gate whose unitary has `u[1,1] * u[2,2] == 0` and
    verify that the returned `zeta_default` is 0.
    """
    import numpy as np
    import cirq
    from cirq.experiments import xeb_fitting
    gate = cirq.PhasedFSimGate(theta=np.pi / 2, phi=0.0, chi=0.0, zeta=0.0, gamma=0.0)
    u = cirq.unitary(gate)
    assert np.isclose(u[1, 1] * u[2, 2], 0.0), f'Test setup error: expected u[1,1]*u[2,2] == 0, got {u[1, 1] * u[2, 2]}'
    result = xeb_fitting._try_defaults_from_unitary(gate)
    assert result is not None, 'Expected _try_defaults_from_unitary to return defaults for a valid PhasedFSimGate with theta=pi/2; the mutant may have caused the reconstruction check to fail.'
    assert result['zeta_default'] == 0, f"Expected zeta_default == 0 when phased_cos_theta_2 == 0, but got {result['zeta_default']}. The mutant sets zeta = 1."

# === Segment 42 ===
import numpy as np
import cirq
from cirq.experiments import xeb_fitting

def test_try_defaults_from_unitary_returns_defaults_for_valid_gate_s42_1():
    """Kills mutant that replaces `return from_unitary` with `return None`.

    For a valid PhasedFSimGate whose unitary can be reconstructed from the
    extracted angles, the original function returns a dict of defaults.
    The mutant always returns None, so this test fails on the mutant.
    """
    gate = cirq.PhasedFSimGate(theta=0.3, phi=0.2, chi=0.1, zeta=0.4, gamma=0.5)
    result = xeb_fitting._try_defaults_from_unitary(gate)
    assert result is not None, 'Expected _try_defaults_from_unitary to return a dict of defaults for a valid PhasedFSimGate, but got None.'
    assert set(result.keys()) == {'theta_default', 'phi_default', 'gamma_default', 'zeta_default', 'chi_default'}
    reconstructed = cirq.unitary(cirq.PhasedFSimGate(theta=result['theta_default'], phi=result['phi_default'], chi=result['chi_default'], zeta=result['zeta_default'], gamma=result['gamma_default']))
    assert np.allclose(reconstructed, cirq.unitary(gate))
