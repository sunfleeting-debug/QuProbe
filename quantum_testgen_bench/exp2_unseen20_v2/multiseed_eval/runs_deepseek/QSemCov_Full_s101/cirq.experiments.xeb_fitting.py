# === Segment 0 ===
import numpy as np
import pandas as pd
import pytest
import sympy
import cirq
from cirq.experiments.xeb_fitting import benchmark_2q_xeb_fidelities, phased_fsim_angles_from_gate, XEBPhasedFSimCharacterizationOptions, SqrtISwapXEBOptions, parameterize_circuit, XEBCharacterizationResult, characterize_phased_fsim_parameters_with_xeb, characterize_phased_fsim_parameters_with_xeb_by_pair, exponential_decay, fit_exponential_decays, before_and_after_characterization, THETA_SYMBOL, ZETA_SYMBOL, CHI_SYMBOL, GAMMA_SYMBOL, PHI_SYMBOL

def _make_sampled_df(cycle_depths=(1, 2, 3), n=4, seed=42):
    rng = np.random.default_rng(seed)
    rows = []
    for cd in cycle_depths:
        for i in range(n):
            pure = rng.random(4)
            pure = pure / pure.sum()
            sampled = rng.random(4)
            sampled = sampled / sampled.sum()
            rows.append({'cycle_depth': cd, 'pure_probs': pure, 'sampled_probs': sampled})
    df = pd.DataFrame(rows)
    df = df.set_index(['cycle_depth'])
    return df

def _make_circuits(cycle_depths=(1, 2, 3)):
    q0, q1 = cirq.LineQubit.range(2)
    circuits = []
    for cd in cycle_depths:
        moments = []
        for _ in range(cd):
            moments.append(cirq.Moment(cirq.PhasedFSimGate(theta=0.1, phi=0.2).on(q0, q1)))
        circuits.append(cirq.Circuit(moments))
    return circuits

def test_phased_fsim_angles_from_gate_sqrt_iswap_s0_1():
    angles = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP)
    assert angles['theta_default'] == pytest.approx(-np.pi / 4)
    assert angles['zeta_default'] == 0.0
    assert angles['chi_default'] == 0.0
    assert angles['gamma_default'] == 0.0
    assert angles['phi_default'] == 0.0

def test_phased_fsim_angles_from_gate_sqrt_iswap_inv_s0_2():
    angles = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP_INV)
    assert angles['theta_default'] == pytest.approx(np.pi / 4)

def test_phased_fsim_angles_from_gate_fsim_s0_3():
    gate = cirq.FSimGate(theta=0.3, phi=0.7)
    angles = phased_fsim_angles_from_gate(gate)
    assert angles['theta_default'] == pytest.approx(0.3)
    assert angles['phi_default'] == pytest.approx(0.7)
    assert angles['zeta_default'] == 0.0

def test_phased_fsim_angles_from_gate_phased_fsim_s0_4():
    gate = cirq.PhasedFSimGate(theta=0.1, zeta=0.2, chi=0.3, gamma=0.4, phi=0.5)
    angles = phased_fsim_angles_from_gate(gate)
    assert angles['theta_default'] == pytest.approx(0.1)
    assert angles['zeta_default'] == pytest.approx(0.2)
    assert angles['chi_default'] == pytest.approx(0.3)
    assert angles['gamma_default'] == pytest.approx(0.4)
    assert angles['phi_default'] == pytest.approx(0.5)

def test_phased_fsim_angles_from_gate_from_unitary_s0_5():
    gate = cirq.PhasedFSimGate(theta=0.2, zeta=0.1, chi=0.05, gamma=0.03, phi=0.07)
    angles = phased_fsim_angles_from_gate(gate)
    assert angles['theta_default'] == pytest.approx(0.2, abs=1e-06)
    assert angles['zeta_default'] == pytest.approx(0.1, abs=1e-06)
    assert angles['chi_default'] == pytest.approx(0.05, abs=1e-06)
    assert angles['gamma_default'] == pytest.approx(0.03, abs=1e-06)
    assert angles['phi_default'] == pytest.approx(0.07, abs=1e-06)

def test_phased_fsim_angles_from_gate_unknown_raises_s0_6():

    class WeirdGate(cirq.Gate):

        def num_qubits(self):
            return 2

        def _unitary_(self):
            return None
    with pytest.raises(ValueError, match='Unknown default angles'):
        phased_fsim_angles_from_gate(WeirdGate())

def test_options_should_parameterize_s0_7():
    assert XEBPhasedFSimCharacterizationOptions.should_parameterize(cirq.PhasedFSimGate(theta=0.1).on(*cirq.LineQubit.range(2)))
    assert XEBPhasedFSimCharacterizationOptions.should_parameterize(cirq.ISWAP.on(*cirq.LineQubit.range(2)))
    assert XEBPhasedFSimCharacterizationOptions.should_parameterize(cirq.FSimGate(theta=0.1, phi=0.2).on(*cirq.LineQubit.range(2)))
    assert not XEBPhasedFSimCharacterizationOptions.should_parameterize(cirq.X.on(cirq.LineQubit(0)))

def test_options_get_initial_simplex_and_names_s0_8():
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    simplex, names = opts.get_initial_simplex_and_names(initial_simplex_step_size=0.1)
    assert names == ['theta', 'zeta', 'chi', 'gamma', 'phi']
    assert simplex.shape == (6, 5)
    np.testing.assert_allclose(simplex[0], [0.1, 0.2, 0.3, 0.4, 0.5])
    for i in range(5):
        expected = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
        expected[i] += 0.1
        np.testing.assert_allclose(simplex[i + 1], expected)

def test_options_get_initial_simplex_missing_default_raises_s0_9():
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1)
    with pytest.raises(ValueError, match='zeta_default was not set'):
        opts.get_initial_simplex_and_names()

def test_options_get_parameterized_gate_s0_10():
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=True, characterize_gamma=False, characterize_phi=True, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    gate = opts.get_parameterized_gate()
    assert isinstance(gate, cirq.PhasedFSimGate)
    assert gate.theta == THETA_SYMBOL
    assert gate.zeta == 0.2
    assert gate.chi == CHI_SYMBOL
    assert gate.gamma == 0.4
    assert gate.phi == PHI_SYMBOL

def test_options_defaults_set_s0_11():
    opts = XEBPhasedFSimCharacterizationOptions()
    assert opts.defaults_set() is False
    opts2 = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    assert opts2.defaults_set() is True
    opts3 = XEBPhasedFSimCharacterizationOptions(theta_default=0.1)
    with pytest.raises(ValueError, match='Some angles are set'):
        opts3.defaults_set()

def test_options_with_defaults_from_gate_s0_12():
    opts = XEBPhasedFSimCharacterizationOptions()
    new_opts = opts.with_defaults_from_gate(cirq.SQRT_ISWAP)
    assert new_opts.theta_default == pytest.approx(-np.pi / 4)
    assert new_opts.zeta_default == 0.0
    assert new_opts.chi_default == 0.0
    assert new_opts.gamma_default == 0.0
    assert new_opts.phi_default == 0.0

def test_sqrt_iswap_xeb_options_s0_13():
    opts = SqrtISwapXEBOptions()
    assert opts.theta_default == pytest.approx(-np.pi / 4)
    assert opts.defaults_set() is True

def test_parameterize_circuit_basic_s0_14():
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.PhasedFSimGate(theta=0.1, phi=0.2).on(q0, q1), cirq.X.on(q0))
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.0, chi_default=0.0, gamma_default=0.0, phi_default=0.2)
    new_circuit = parameterize_circuit(circuit, opts)
    ops_list = list(new_circuit.all_operations())
    assert len(ops_list) == 2
    assert isinstance(ops_list[0].gate, cirq.PhasedFSimGate)
    assert ops_list[0].gate.theta == THETA_SYMBOL
    assert ops_list[0].gate.phi == PHI_SYMBOL
    assert ops_list[1] == cirq.X.on(q0)

def test_benchmark_2q_xeb_fidelities_empty_cycle_depths_raises_s0_15():
    sampled_df = _make_sampled_df(cycle_depths=(1, 2, 3))
    circuits = _make_circuits(cycle_depths=(1, 2, 3))
    with pytest.raises(ValueError, match='non-empty'):
        benchmark_2q_xeb_fidelities(sampled_df, circuits, cycle_depths=[])

def test_benchmark_2q_xeb_fidelities_missing_cycle_depths_raises_s0_16():
    sampled_df = _make_sampled_df(cycle_depths=(1, 2, 3))
    circuits = _make_circuits(cycle_depths=(1, 2, 3))
    with pytest.raises(ValueError, match='not available'):
        benchmark_2q_xeb_fidelities(sampled_df, circuits, cycle_depths=[1, 2, 3, 4])

def test_exponential_decay_s0_17():
    x = np.array([0, 1, 2, 3])
    y = exponential_decay(x, 0.9, 0.95)
    np.testing.assert_allclose(y, 0.9 * 0.95 ** x)

def test_fit_exponential_decays_s0_18():
    cycle_depths = np.array([1, 2, 3, 4, 5])
    a_true = 0.95
    layer_fid_true = 0.9
    fidelities = a_true * layer_fid_true ** cycle_depths
    df = pd.DataFrame({'pair': ['q0_q1'] * len(cycle_depths), 'cycle_depth': cycle_depths, 'fidelity': fidelities})
    result = fit_exponential_decays(df)
    assert 'a' in result.columns
    assert 'layer_fid' in result.columns
    assert 'a_std' in result.columns
    assert 'layer_fid_std' in result.columns
    row = result.loc['q0_q1']
    assert row['a'] == pytest.approx(a_true, abs=0.001)
    assert row['layer_fid'] == pytest.approx(layer_fid_true, abs=0.001)

def test_fit_exponential_decays_insufficient_positive_s0_19():
    df = pd.DataFrame({'pair': ['q0_q1', 'q0_q1'], 'cycle_depth': [1, 2], 'fidelity': [-0.1, -0.2]})
    result = fit_exponential_decays(df)
    row = result.loc['q0_q1']
    assert row['a'] == 0
    assert row['layer_fid'] == 0
    assert np.isinf(row['a_std'])
    assert np.isinf(row['layer_fid_std'])

def test_before_and_after_characterization_s0_20():
    cycle_depths = np.array([1, 2, 3, 4, 5])
    fidelities_0 = 0.95 * 0.9 ** cycle_depths
    fidelities_c = 0.98 * 0.95 ** cycle_depths
    df_0 = pd.DataFrame({'pair': ['q0_q1'] * len(cycle_depths), 'cycle_depth': cycle_depths, 'fidelity': fidelities_0})
    df_c = pd.DataFrame({'pair': ['q0_q1'] * len(cycle_depths), 'cycle_depth': cycle_depths, 'fidelity': fidelities_c})
    result = XEBCharacterizationResult(optimization_results={}, final_params={'q0_q1': {'theta': 0.1}}, fidelities_df=df_c)
    joined = before_and_after_characterization(df_0, result)
    assert 'a_0' in joined.columns
    assert 'a_c' in joined.columns
    assert 'layer_fid_0' in joined.columns
    assert 'layer_fid_c' in joined.columns
    assert 'characterized_angles' in joined.columns
    assert 'theta' in joined.columns
    assert joined.loc['q0_q1', 'theta'] == pytest.approx(0.1)
    assert joined.loc['q0_q1', 'layer_fid_c'] > joined.loc['q0_q1', 'layer_fid_0']

# === Segment 1 ===
import numpy as np
import pandas as pd
import pytest
import sympy
import cirq
from cirq.experiments.xeb_fitting import benchmark_2q_xeb_fidelities, phased_fsim_angles_from_gate, XEBPhasedFSimCharacterizationOptions, SqrtISwapXEBOptions, parameterize_circuit, XEBCharacterizationResult, characterize_phased_fsim_parameters_with_xeb, characterize_phased_fsim_parameters_with_xeb_by_pair, exponential_decay, fit_exponential_decays, before_and_after_characterization, THETA_SYMBOL, ZETA_SYMBOL, CHI_SYMBOL, GAMMA_SYMBOL, PHI_SYMBOL

def _make_sampled_df_s1(cycle_depths=(1, 2, 3), n=4, seed=42):
    rng = np.random.default_rng(seed)
    rows = []
    for cd in cycle_depths:
        for i in range(n):
            pure = rng.random(4)
            pure = pure / pure.sum()
            sampled = rng.random(4)
            sampled = sampled / sampled.sum()
            rows.append({'cycle_depth': cd, 'pure_probs': pure, 'sampled_probs': sampled})
    df = pd.DataFrame(rows)
    df = df.set_index(['cycle_depth'])
    return df

def _make_circuits_s1(cycle_depths=(1, 2, 3)):
    q0, q1 = cirq.LineQubit.range(2)
    circuits = []
    max_cd = max(cycle_depths)
    for cd in cycle_depths:
        moments = []
        for _ in range(max_cd + 2):
            moments.append(cirq.Moment(cirq.PhasedFSimGate(theta=0.1, phi=0.2).on(q0, q1)))
        circuits.append(cirq.Circuit(moments))
    return circuits

def test_parameterize_circuit_with_gate_family_s1_1():
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.PhasedFSimGate(theta=0.1, phi=0.2).on(q0, q1), cirq.X.on(q0))
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.0, chi_default=0.0, gamma_default=0.0, phi_default=0.2)
    family = cirq.GateFamily(cirq.PhasedFSimGate)
    new_circuit = parameterize_circuit(circuit, opts, target_gatefamily=family)
    ops_list = list(new_circuit.all_operations())
    assert isinstance(ops_list[0].gate, cirq.PhasedFSimGate)
    assert isinstance(ops_list[1].gate, cirq.XPowGate)

def test_fit_exponential_decays_with_variance_s1_2():
    cycle_depths = np.array([1, 2, 3, 4, 5])
    fidelities = 0.95 * 0.9 ** cycle_depths
    df = pd.DataFrame({'pair': ['q0_q1'] * len(cycle_depths), 'cycle_depth': cycle_depths, 'fidelity': fidelities, 'fidelity_variance': np.full(len(cycle_depths), 1e-06)})
    result = fit_exponential_decays(df)
    row = result.loc['q0_q1']
    assert np.all(np.asarray(row['layer_fid_std']) >= 0)

# === Segment 2 ===
import numpy as np
import pandas as pd
import pytest
import sympy
import cirq
from cirq.experiments.xeb_fitting import phased_fsim_angles_from_gate, XEBPhasedFSimCharacterizationOptions, SqrtISwapXEBOptions, parameterize_circuit, XEBCharacterizationResult, characterize_phased_fsim_parameters_with_xeb, characterize_phased_fsim_parameters_with_xeb_by_pair, exponential_decay, fit_exponential_decays, before_and_after_characterization, THETA_SYMBOL, ZETA_SYMBOL, CHI_SYMBOL, GAMMA_SYMBOL, PHI_SYMBOL
from cirq.experiments.xeb_fitting import _try_defaults_from_unitary

def test_phased_fsim_angles_from_gate_phased_fsim_gate_s2_1():
    gate = cirq.PhasedFSimGate(theta=0.1, zeta=0.2, chi=0.3, gamma=0.4, phi=0.5)
    angles = phased_fsim_angles_from_gate(gate)
    assert angles['theta_default'] == 0.1
    assert angles['zeta_default'] == 0.2
    assert angles['chi_default'] == 0.3
    assert angles['gamma_default'] == 0.4
    assert angles['phi_default'] == 0.5

def test_phased_fsim_angles_from_gate_sqrt_iswap_s2_2():
    angles = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP)
    assert angles['theta_default'] == pytest.approx(-np.pi / 4)
    assert angles['zeta_default'] == 0.0
    assert angles['chi_default'] == 0.0
    assert angles['gamma_default'] == 0.0
    assert angles['phi_default'] == 0.0

def test_phased_fsim_angles_from_gate_sqrt_iswap_inv_s2_3():
    angles = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP_INV)
    assert angles['theta_default'] == pytest.approx(np.pi / 4)

def test_phased_fsim_angles_from_gate_fsim_gate_s2_4():
    gate = cirq.FSimGate(theta=0.7, phi=0.3)
    angles = phased_fsim_angles_from_gate(gate)
    assert angles['theta_default'] == 0.7
    assert angles['phi_default'] == 0.3
    assert angles['zeta_default'] == 0.0

def test_phased_fsim_angles_from_gate_unknown_raises_s2_5():

    class WeirdGate(cirq.Gate):

        def num_qubits(self):
            return 2

        def _unitary_(self):
            return None
    with pytest.raises(ValueError, match='Unknown default angles'):
        phased_fsim_angles_from_gate(WeirdGate())

def test_try_defaults_from_unitary_none_for_no_unitary_s2_6():

    class NoUnitary(cirq.Gate):

        def num_qubits(self):
            return 2
    assert _try_defaults_from_unitary(NoUnitary()) is None

def test_try_defaults_from_unitary_roundtrip_phased_fsim_s2_7():
    gate = cirq.PhasedFSimGate(theta=0.3, zeta=0.2, chi=0.1, gamma=0.4, phi=0.5)
    result = _try_defaults_from_unitary(gate)
    assert result is not None
    assert result['theta_default'] == pytest.approx(0.3, abs=1e-06)
    assert result['zeta_default'] == pytest.approx(0.2, abs=1e-06)
    assert result['chi_default'] == pytest.approx(0.1, abs=1e-06)
    assert result['gamma_default'] == pytest.approx(0.4, abs=1e-06)
    assert result['phi_default'] == pytest.approx(0.5, abs=1e-06)

def test_try_defaults_from_unitary_roundtrip_fsim_s2_8():
    gate = cirq.FSimGate(theta=0.6, phi=0.2)
    result = _try_defaults_from_unitary(gate)
    assert result is not None
    assert result['theta_default'] == pytest.approx(0.6, abs=1e-06)
    assert result['phi_default'] == pytest.approx(0.2, abs=1e-06)

def test_try_defaults_from_unitary_zero_cos_theta_branch_s2_9():
    gate = cirq.PhasedFSimGate(theta=np.pi / 2, zeta=0.0, chi=0.0, gamma=0.0, phi=0.0)
    result = _try_defaults_from_unitary(gate)
    assert result is not None
    assert result['zeta_default'] == 0.0
    assert result['theta_default'] == pytest.approx(np.pi / 2, abs=1e-06)

def test_try_defaults_from_unitary_zero_sin_theta_branch_s2_10():
    gate = cirq.PhasedFSimGate(theta=0.0, zeta=0.0, chi=0.0, gamma=0.0, phi=0.0)
    result = _try_defaults_from_unitary(gate)
    assert result is not None
    assert result['chi_default'] == 0.0
    assert result['theta_default'] == pytest.approx(0.0, abs=1e-06)

def test_fit_exponential_decays_with_layer_i_s2_11():
    rng = np.random.default_rng(42)
    rows = []
    for layer_i in range(2):
        for pair_i in range(2):
            for cd in (1, 2, 3, 4):
                fid = 0.99 ** cd
                rows.append({'layer_i': layer_i, 'pair_i': pair_i, 'pair': (0, 1), 'cycle_depth': cd, 'fidelity': fid})
    df = pd.DataFrame(rows)
    result = fit_exponential_decays(df)
    assert 'a' in result.columns
    assert 'layer_fid' in result.columns
    assert len(result) == 4
    for _, row in result.iterrows():
        assert row['layer_fid'] == pytest.approx(0.99, abs=0.001)

def test_fit_exponential_decays_without_layer_i_s2_12():
    rows = []
    for cd in (1, 2, 3, 4):
        rows.append({'pair': (0, 1), 'cycle_depth': cd, 'fidelity': 0.95 ** cd})
    df = pd.DataFrame(rows)
    result = fit_exponential_decays(df)
    assert len(result) == 1
    assert result.iloc[0]['layer_fid'] == pytest.approx(0.95, abs=0.001)

def test_exponential_decay_values_s2_13():
    depths = np.array([1, 2, 3, 4])
    out = exponential_decay(depths, a=0.5, layer_fid=0.9)
    expected = 0.5 * 0.9 ** depths
    np.testing.assert_allclose(out, expected)

def test_phased_fsim_options_defaults_and_simplex_s2_14():
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=True, characterize_gamma=False, characterize_phi=False, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.0, phi_default=0.0)
    assert opts.defaults_set()
    simplex, names = opts.get_initial_simplex_and_names(initial_simplex_step_size=0.1)
    assert names == ['theta', 'zeta', 'chi']
    assert simplex.shape == (4, 3)
    gate = opts.get_parameterized_gate()
    assert isinstance(gate, cirq.PhasedFSimGate)
    assert gate.theta == THETA_SYMBOL
    assert gate.zeta == ZETA_SYMBOL
    assert gate.chi == CHI_SYMBOL

def test_phased_fsim_options_with_defaults_from_gate_s2_15():
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=True, characterize_gamma=True, characterize_phi=True)
    assert not opts.defaults_set()
    new_opts = opts.with_defaults_from_gate(cirq.SQRT_ISWAP)
    assert new_opts.defaults_set()
    assert new_opts.theta_default == pytest.approx(-np.pi / 4)

def test_sqrt_iswap_xeb_options_s2_16():
    opts = SqrtISwapXEBOptions()
    assert opts.defaults_set()
    assert opts.theta_default == pytest.approx(-np.pi / 4)

def test_parameterize_circuit_replaces_gate_s2_17():
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.SQRT_ISWAP(q0, q1))
    opts = SqrtISwapXEBOptions()
    parameterized = parameterize_circuit(circuit, opts)
    assert len(parameterized) == 1
    op = list(parameterized.all_operations())[0]
    assert isinstance(op.gate, cirq.PhasedFSimGate)
    assert op.gate.theta == THETA_SYMBOL

# === Segment 3 ===
import numpy as np
import pandas as pd
import pytest
import sympy
import cirq
from cirq.experiments.xeb_fitting import phased_fsim_angles_from_gate, XEBPhasedFSimCharacterizationOptions, SqrtISwapXEBOptions, parameterize_circuit, XEBCharacterizationResult, characterize_phased_fsim_parameters_with_xeb, characterize_phased_fsim_parameters_with_xeb_by_pair, exponential_decay, fit_exponential_decays, before_and_after_characterization, THETA_SYMBOL, ZETA_SYMBOL, CHI_SYMBOL, GAMMA_SYMBOL, PHI_SYMBOL
from cirq.experiments.xeb_fitting import _try_defaults_from_unitary

def test_phased_fsim_angles_from_gate_phased_fsim_gate_s3_1():
    gate = cirq.PhasedFSimGate(theta=0.1, zeta=0.2, chi=0.3, gamma=0.4, phi=0.5)
    angles = phased_fsim_angles_from_gate(gate)
    assert angles['theta_default'] == 0.1
    assert angles['zeta_default'] == 0.2
    assert angles['chi_default'] == 0.3
    assert angles['gamma_default'] == 0.4
    assert angles['phi_default'] == 0.5

def test_phased_fsim_angles_from_gate_sqrt_iswap_s3_2():
    angles = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP)
    assert angles['theta_default'] == pytest.approx(-np.pi / 4)
    assert angles['zeta_default'] == 0.0
    assert angles['chi_default'] == 0.0
    assert angles['gamma_default'] == 0.0
    assert angles['phi_default'] == 0.0

def test_phased_fsim_angles_from_gate_sqrt_iswap_inv_s3_3():
    angles = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP_INV)
    assert angles['theta_default'] == pytest.approx(np.pi / 4)

def test_phased_fsim_angles_from_gate_fsim_gate_s3_4():
    gate = cirq.FSimGate(theta=0.7, phi=0.3)
    angles = phased_fsim_angles_from_gate(gate)
    assert angles['theta_default'] == 0.7
    assert angles['phi_default'] == 0.3
    assert angles['zeta_default'] == 0.0

def test_phased_fsim_angles_from_gate_unknown_raises_s3_5():

    class WeirdGate(cirq.Gate):

        def num_qubits(self):
            return 2

        def _unitary_(self):
            return None
    with pytest.raises(ValueError, match='Unknown default angles'):
        phased_fsim_angles_from_gate(WeirdGate())

def test_try_defaults_from_unitary_none_for_no_unitary_s3_6():

    class NoUnitary(cirq.Gate):

        def num_qubits(self):
            return 2
    assert _try_defaults_from_unitary(NoUnitary()) is None

def test_try_defaults_from_unitary_roundtrip_phased_fsim_s3_7():
    gate = cirq.PhasedFSimGate(theta=0.3, zeta=0.2, chi=0.1, gamma=0.4, phi=0.5)
    result = _try_defaults_from_unitary(gate)
    assert result is not None
    assert result['theta_default'] == pytest.approx(0.3, abs=1e-06)
    assert result['zeta_default'] == pytest.approx(0.2, abs=1e-06)
    assert result['chi_default'] == pytest.approx(0.1, abs=1e-06)
    assert result['gamma_default'] == pytest.approx(0.4, abs=1e-06)
    assert result['phi_default'] == pytest.approx(0.5, abs=1e-06)

def test_try_defaults_from_unitary_roundtrip_fsim_s3_8():
    gate = cirq.FSimGate(theta=0.6, phi=0.2)
    result = _try_defaults_from_unitary(gate)
    assert result is not None
    assert result['theta_default'] == pytest.approx(0.6, abs=1e-06)
    assert result['phi_default'] == pytest.approx(0.2, abs=1e-06)

def test_try_defaults_from_unitary_returns_none_for_non_fsim_s3_9():

    class NonFSimGate(cirq.Gate):

        def num_qubits(self):
            return 2

        def _unitary_(self):
            return np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)
    result = _try_defaults_from_unitary(NonFSimGate())
    assert result is None

def test_try_defaults_from_unitary_zero_cos_theta_branch_s3_10():
    gate = cirq.PhasedFSimGate(theta=np.pi / 2, zeta=0.0, chi=0.0, gamma=0.0, phi=0.0)
    result = _try_defaults_from_unitary(gate)
    assert result is not None
    assert result['zeta_default'] == 0.0
    assert result['theta_default'] == pytest.approx(np.pi / 2, abs=1e-06)

def test_try_defaults_from_unitary_zero_sin_theta_branch_s3_11():
    gate = cirq.PhasedFSimGate(theta=0.0, zeta=0.0, chi=0.0, gamma=0.0, phi=0.0)
    result = _try_defaults_from_unitary(gate)
    assert result is not None
    assert result['chi_default'] == 0.0
    assert result['theta_default'] == pytest.approx(0.0, abs=1e-06)

def test_fit_exponential_decays_with_layer_i_s3_12():
    rows = []
    for layer_i in range(2):
        for pair_i in range(2):
            for cd in (1, 2, 3, 4):
                fid = 0.99 ** cd
                rows.append({'layer_i': layer_i, 'pair_i': pair_i, 'pair': (0, 1), 'cycle_depth': cd, 'fidelity': fid})
    df = pd.DataFrame(rows)
    result = fit_exponential_decays(df)
    assert 'a' in result.columns
    assert 'layer_fid' in result.columns
    assert len(result) == 4
    for _, row in result.iterrows():
        assert row['layer_fid'] == pytest.approx(0.99, abs=0.001)

def test_fit_exponential_decays_without_layer_i_s3_13():
    rows = []
    for cd in (1, 2, 3, 4):
        rows.append({'pair': (0, 1), 'cycle_depth': cd, 'fidelity': 0.95 ** cd})
    df = pd.DataFrame(rows)
    result = fit_exponential_decays(df)
    assert len(result) == 1
    assert result.iloc[0]['layer_fid'] == pytest.approx(0.95, abs=0.001)

def test_fit_exponential_decays_with_fidelity_variance_s3_14():
    rows = []
    for cd in (1, 2, 3, 4):
        rows.append({'pair': (0, 1), 'cycle_depth': cd, 'fidelity': 0.9 ** cd, 'fidelity_variance': 1e-06})
    df = pd.DataFrame(rows)
    result = fit_exponential_decays(df)
    assert len(result) == 1
    std = result.iloc[0]['layer_fid_std']
    assert np.all(np.asarray(std) >= 0)

def test_exponential_decay_values_s3_15():
    depths = np.array([1, 2, 3, 4])
    out = exponential_decay(depths, a=0.5, layer_fid=0.9)
    expected = 0.5 * 0.9 ** depths
    np.testing.assert_allclose(out, expected)

def test_phased_fsim_options_defaults_and_simplex_s3_16():
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=True, characterize_gamma=False, characterize_phi=False, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.0, phi_default=0.0)
    assert opts.defaults_set()
    simplex, names = opts.get_initial_simplex_and_names(initial_simplex_step_size=0.1)
    assert names == ['theta', 'zeta', 'chi']
    assert simplex.shape == (4, 3)
    gate = opts.get_parameterized_gate()
    assert isinstance(gate, cirq.PhasedFSimGate)
    assert gate.theta == THETA_SYMBOL
    assert gate.zeta == ZETA_SYMBOL
    assert gate.chi == CHI_SYMBOL

def test_phased_fsim_options_with_defaults_from_gate_s3_17():
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=True, characterize_gamma=True, characterize_phi=True)
    assert not opts.defaults_set()
    new_opts = opts.with_defaults_from_gate(cirq.SQRT_ISWAP)
    assert new_opts.defaults_set()
    assert new_opts.theta_default == pytest.approx(-np.pi / 4)

def test_sqrt_iswap_xeb_options_s3_18():
    opts = SqrtISwapXEBOptions()
    assert opts.defaults_set()
    assert opts.theta_default == pytest.approx(-np.pi / 4)

def test_parameterize_circuit_replaces_gate_s3_19():
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.SQRT_ISWAP(q0, q1))
    opts = SqrtISwapXEBOptions()
    parameterized = parameterize_circuit(circuit, opts)
    assert len(parameterized) == 1
    op = list(parameterized.all_operations())[0]
    assert isinstance(op.gate, cirq.PhasedFSimGate)
    assert op.gate.theta == THETA_SYMBOL

# === Segment 4 ===
import numpy as np
import pandas as pd
import pytest
import sympy
import cirq
from cirq.experiments.xeb_fitting import phased_fsim_angles_from_gate, XEBPhasedFSimCharacterizationOptions, SqrtISwapXEBOptions, parameterize_circuit, XEBCharacterizationResult, characterize_phased_fsim_parameters_with_xeb, characterize_phased_fsim_parameters_with_xeb_by_pair, exponential_decay, fit_exponential_decays, before_and_after_characterization, THETA_SYMBOL, ZETA_SYMBOL, CHI_SYMBOL, GAMMA_SYMBOL, PHI_SYMBOL
from cirq.experiments.xeb_fitting import _CharacterizePhasedFsimParametersWithXebClosure

def _make_sampled_df_s4(cycle_depths=(1, 2, 3), n=4, seed=42):
    rng = np.random.default_rng(seed)
    rows = []
    for cd in cycle_depths:
        for i in range(n):
            pure = rng.random(4)
            pure = pure / pure.sum()
            sampled = rng.random(4)
            sampled = sampled / sampled.sum()
            rows.append({'cycle_depth': cd, 'pure_probs': pure, 'sampled_probs': sampled})
    df = pd.DataFrame(rows)
    df = df.set_index(['cycle_depth'])
    return df

def test_phased_fsim_angles_from_gate_sqrt_iswap_s4_1():
    angles = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP)
    assert set(angles.keys()) == {'theta_default', 'zeta_default', 'chi_default', 'gamma_default', 'phi_default'}
    assert angles['theta_default'] == pytest.approx(-np.pi / 4)
    assert angles['zeta_default'] == 0.0
    assert angles['chi_default'] == 0.0
    assert angles['gamma_default'] == 0.0
    assert angles['phi_default'] == 0.0

def test_phased_fsim_angles_from_gate_sqrt_iswap_inv_s4_2():
    angles = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP_INV)
    assert angles['theta_default'] == pytest.approx(np.pi / 4)
    assert angles['phi_default'] == 0.0

def test_phased_fsim_angles_from_gate_fsim_s4_3():
    gate = cirq.FSimGate(theta=0.3, phi=0.7)
    angles = phased_fsim_angles_from_gate(gate)
    assert angles['theta_default'] == pytest.approx(0.3)
    assert angles['phi_default'] == pytest.approx(0.7)
    assert angles['zeta_default'] == 0.0
    assert angles['chi_default'] == 0.0
    assert angles['gamma_default'] == 0.0

def test_phased_fsim_angles_from_gate_phased_fsim_s4_4():
    gate = cirq.PhasedFSimGate(theta=0.1, zeta=0.2, chi=0.3, gamma=0.4, phi=0.5)
    angles = phased_fsim_angles_from_gate(gate)
    assert angles['theta_default'] == pytest.approx(0.1)
    assert angles['zeta_default'] == pytest.approx(0.2)
    assert angles['chi_default'] == pytest.approx(0.3)
    assert angles['gamma_default'] == pytest.approx(0.4)
    assert angles['phi_default'] == pytest.approx(0.5)

def test_phased_fsim_angles_from_gate_from_unitary_s4_5():
    gate = cirq.ISwapPowGate(exponent=0.5)
    angles = phased_fsim_angles_from_gate(gate)
    assert set(angles.keys()) == {'theta_default', 'zeta_default', 'chi_default', 'gamma_default', 'phi_default'}
    assert angles['theta_default'] == pytest.approx(-np.pi / 4, abs=1e-06)
    assert angles['zeta_default'] == pytest.approx(0.0, abs=1e-06)
    assert angles['chi_default'] == pytest.approx(0.0, abs=1e-06)
    assert angles['gamma_default'] == pytest.approx(0.0, abs=1e-06)
    assert angles['phi_default'] == pytest.approx(0.0, abs=1e-06)

def test_phased_fsim_angles_from_gate_unknown_raises_s4_6():

    class WeirdGate(cirq.Gate):

        def _num_qubits_(self):
            return 2

        def _unitary_(self):
            return None
    with pytest.raises(ValueError, match='Unknown default angles'):
        phased_fsim_angles_from_gate(WeirdGate())

def test_xeb_phased_fsim_options_json_dict_roundtrip_s4_7():
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=False, characterize_gamma=False, characterize_phi=True, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    d = opts._json_dict_()
    assert isinstance(d, dict)
    assert d['characterize_theta'] is True
    assert d['characterize_zeta'] is True
    assert d['characterize_chi'] is False
    assert d['characterize_gamma'] is False
    assert d['characterize_phi'] is True
    assert d['theta_default'] == pytest.approx(0.1)
    assert d['zeta_default'] == pytest.approx(0.2)
    assert d['chi_default'] == pytest.approx(0.3)
    assert d['gamma_default'] == pytest.approx(0.4)
    assert d['phi_default'] == pytest.approx(0.5)
    restored = cirq.read_json(json_text=cirq.to_json(opts))
    assert restored == opts

def test_sqrt_iswap_xeb_options_json_dict_s4_8():
    opts = SqrtISwapXEBOptions()
    d = opts._json_dict_()
    assert d['characterize_theta'] is True
    assert d['characterize_zeta'] is True
    assert d['characterize_chi'] is True
    assert d['characterize_gamma'] is True
    assert d['characterize_phi'] is True
    assert d['theta_default'] == pytest.approx(-np.pi / 4)

# === Segment 5 ===
import numpy as np
import pandas as pd
import pytest
import sympy
import cirq
from cirq.experiments.xeb_fitting import benchmark_2q_xeb_fidelities, phased_fsim_angles_from_gate, XEBPhasedFSimCharacterizationOptions, SqrtISwapXEBOptions, parameterize_circuit, XEBCharacterizationResult, characterize_phased_fsim_parameters_with_xeb, characterize_phased_fsim_parameters_with_xeb_by_pair, exponential_decay, fit_exponential_decays, before_and_after_characterization, THETA_SYMBOL, ZETA_SYMBOL, CHI_SYMBOL, GAMMA_SYMBOL, PHI_SYMBOL
from cirq.experiments.xeb_fitting import _try_defaults_from_unitary

def _make_sampled_df_and_circuits():
    """Build a tiny deterministic sampled_df + parameterized circuits for XEB."""
    qubits = cirq.LineQubit.range(2)
    gate = cirq.PhasedFSimGate(theta=0.37, zeta=-0.21, chi=0.13, gamma=0.29, phi=-0.17)
    circuit = cirq.Circuit(cirq.Moment([gate.on(*qubits)]), cirq.Moment([cirq.X(qubits[0])]), cirq.Moment([gate.on(*qubits)]))
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=False, characterize_gamma=False, characterize_phi=False, theta_default=0.37, zeta_default=-0.21, chi_default=0.13, gamma_default=0.29, phi_default=-0.17)
    parameterized = [parameterize_circuit(circuit, options)]
    cycle_depths = [1, 2]
    from cirq.experiments.xeb_simulation import simulate_2q_xeb_circuits
    sim_df = simulate_2q_xeb_circuits(circuits=parameterized, cycle_depths=cycle_depths, param_resolver={'theta': 0.37})
    rows = []
    for _, row in sim_df.iterrows():
        pure = np.asarray(row['pure_probs'])
        sampled = pure.copy()
        rows.append({'cycle_depth': row['cycle_depth'], 'circuit_i': row['circuit_i'], 'pair': (qubits[0], qubits[1]), 'sampled_probs': sampled})
    sampled_df = pd.DataFrame(rows)
    return (sampled_df, parameterized, cycle_depths, options)

def test_qsc_r1_try_defaults_from_unitary_all_five_keys_exact_s5_1():
    theta, zeta, chi, gamma, phi = (0.37, -0.21, 0.13, 0.29, -0.17)
    gate = cirq.PhasedFSimGate(theta=theta, zeta=zeta, chi=chi, gamma=gamma, phi=phi)
    defaults = _try_defaults_from_unitary(gate)
    assert defaults is not None
    for key in ('theta_default', 'phi_default', 'gamma_default', 'zeta_default', 'chi_default'):
        assert key in defaults
    u_ref = cirq.unitary(gate)
    u_rec = cirq.unitary(cirq.PhasedFSimGate(theta=defaults['theta_default'], zeta=defaults['zeta_default'], chi=defaults['chi_default'], gamma=defaults['gamma_default'], phi=defaults['phi_default']))
    np.testing.assert_allclose(u_rec, u_ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.exp(1j * defaults['theta_default']), np.exp(1j * theta), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.exp(1j * defaults['zeta_default']), np.exp(1j * zeta), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.exp(1j * defaults['chi_default']), np.exp(1j * chi), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.exp(1j * defaults['gamma_default']), np.exp(1j * gamma), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.exp(1j * defaults['phi_default']), np.exp(1j * phi), rtol=1e-06, atol=1e-07)

def test_qsc_r1_phased_fsim_angles_from_gate_sqrt_iswap_and_inv_s5_2():
    d = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP)
    assert d['theta_default'] == pytest.approx(-np.pi / 4)
    assert d['zeta_default'] == 0.0
    assert d['chi_default'] == 0.0
    assert d['gamma_default'] == 0.0
    assert d['phi_default'] == 0.0
    u = cirq.unitary(cirq.PhasedFSimGate(theta=d['theta_default']))
    np.testing.assert_allclose(u, cirq.unitary(cirq.SQRT_ISWAP), rtol=1e-06, atol=1e-07)
    d_inv = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP_INV)
    assert d_inv['theta_default'] == pytest.approx(np.pi / 4)
    u_inv = cirq.unitary(cirq.PhasedFSimGate(theta=d_inv['theta_default']))
    np.testing.assert_allclose(u_inv, cirq.unitary(cirq.SQRT_ISWAP_INV), rtol=1e-06, atol=1e-07)

def test_qsc_r1_phased_fsim_angles_from_gate_fsim_s5_3():
    theta, phi = (0.31, -0.44)
    gate = cirq.FSimGate(theta=theta, phi=phi)
    d = phased_fsim_angles_from_gate(gate)
    assert d['theta_default'] == pytest.approx(theta)
    assert d['phi_default'] == pytest.approx(phi)
    assert d['zeta_default'] == 0.0
    assert d['chi_default'] == 0.0
    assert d['gamma_default'] == 0.0
    u = cirq.unitary(cirq.PhasedFSimGate(theta=d['theta_default'], phi=d['phi_default']))
    np.testing.assert_allclose(u, cirq.unitary(gate), rtol=1e-06, atol=1e-07)

def test_qsc_r1_phased_fsim_angles_from_gate_phased_fsim_all_keys_s5_4():
    theta, zeta, chi, gamma, phi = (0.37, -0.21, 0.13, 0.29, -0.17)
    gate = cirq.PhasedFSimGate(theta=theta, zeta=zeta, chi=chi, gamma=gamma, phi=phi)
    d = phased_fsim_angles_from_gate(gate)
    assert d['theta_default'] == pytest.approx(theta)
    assert d['zeta_default'] == pytest.approx(zeta)
    assert d['chi_default'] == pytest.approx(chi)
    assert d['gamma_default'] == pytest.approx(gamma)
    assert d['phi_default'] == pytest.approx(phi)
    u = cirq.unitary(cirq.PhasedFSimGate(theta=d['theta_default'], zeta=d['zeta_default'], chi=d['chi_default'], gamma=d['gamma_default'], phi=d['phi_default']))
    np.testing.assert_allclose(u, cirq.unitary(gate), rtol=1e-06, atol=1e-07)

def test_qsc_r1_fit_exponential_decays_with_layer_and_pair_columns_s5_5():
    a_true, layer_fid_true = (0.9, 0.85)
    cycle_depths = np.array([1, 2, 3, 4], dtype=float)
    fidelities = a_true * layer_fid_true ** cycle_depths
    df = pd.DataFrame({'layer_i': [0] * len(cycle_depths), 'pair_i': [0] * len(cycle_depths), 'pair': ['p0'] * len(cycle_depths), 'cycle_depth': cycle_depths, 'fidelity': fidelities})
    out = fit_exponential_decays(df)
    assert len(out) == 1
    row = out.iloc[0]
    assert row['a'] == pytest.approx(a_true, rel=0.001, abs=0.0001)
    assert row['layer_fid'] == pytest.approx(layer_fid_true, rel=0.001, abs=0.0001)
    np.testing.assert_allclose(row['cycle_depths'], cycle_depths)
    np.testing.assert_allclose(row['fidelities'], fidelities)

def test_qsc_r1_exponential_decay_exact_values_s5_6():
    depths = np.array([0, 1, 2, 3], dtype=float)
    a, layer_fid = (0.8, 0.9)
    out = exponential_decay(depths, a, layer_fid)
    expected = a * layer_fid ** depths
    np.testing.assert_allclose(out, expected, rtol=1e-12, atol=1e-12)
    assert out[0] == pytest.approx(a)

def test_qsc_r1_options_simplex_and_names_exact_s5_7():
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=False, characterize_gamma=False, characterize_phi=False, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    simplex, names = opts.get_initial_simplex_and_names(initial_simplex_step_size=0.25)
    assert names == ['theta', 'zeta']
    assert simplex.shape == (3, 2)
    np.testing.assert_allclose(simplex[0], [0.1, 0.2])
    np.testing.assert_allclose(simplex[1], [0.35, 0.2])
    np.testing.assert_allclose(simplex[2], [0.1, 0.45])

def test_qsc_r1_options_get_parameterized_gate_symbols_s5_8():
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=True, characterize_gamma=False, characterize_phi=True, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    gate = opts.get_parameterized_gate()
    assert isinstance(gate, cirq.PhasedFSimGate)
    assert gate.theta == THETA_SYMBOL
    assert gate.zeta == 0.2
    assert gate.chi == CHI_SYMBOL
    assert gate.gamma == 0.4
    assert gate.phi == PHI_SYMBOL

def test_qsc_r1_options_defaults_set_and_partial_raises_s5_9():
    opts_none = XEBPhasedFSimCharacterizationOptions()
    assert opts_none.defaults_set() is False
    opts_all = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    assert opts_all.defaults_set() is True
    opts_partial = XEBPhasedFSimCharacterizationOptions(theta_default=0.1)
    with pytest.raises(ValueError, match='zeta'):
        opts_partial.defaults_set()

def test_qsc_r1_options_with_defaults_from_gate_and_sqrt_iswap_s5_10():
    opts = XEBPhasedFSimCharacterizationOptions()
    gate = cirq.PhasedFSimGate(theta=0.37, zeta=-0.21, chi=0.13, gamma=0.29, phi=-0.17)
    new_opts = opts.with_defaults_from_gate(gate)
    assert new_opts.theta_default == pytest.approx(0.37)
    assert new_opts.zeta_default == pytest.approx(-0.21)
    assert new_opts.chi_default == pytest.approx(0.13)
    assert new_opts.gamma_default == pytest.approx(0.29)
    assert new_opts.phi_default == pytest.approx(-0.17)
    sqrt_opts = SqrtISwapXEBOptions()
    assert sqrt_opts.theta_default == pytest.approx(-np.pi / 4)
    assert sqrt_opts.zeta_default == 0.0
    assert sqrt_opts.chi_default == 0.0
    assert sqrt_opts.gamma_default == 0.0
    assert sqrt_opts.phi_default == 0.0

def test_qsc_r1_options_should_parameterize_s5_11():
    assert XEBPhasedFSimCharacterizationOptions.should_parameterize(cirq.PhasedFSimGate(theta=0.1).on(cirq.LineQubit(0), cirq.LineQubit(1)))
    assert XEBPhasedFSimCharacterizationOptions.should_parameterize(cirq.ISwapPowGate().on(cirq.LineQubit(0), cirq.LineQubit(1)))
    assert XEBPhasedFSimCharacterizationOptions.should_parameterize(cirq.FSimGate(theta=0.1, phi=0.2).on(cirq.LineQubit(0), cirq.LineQubit(1)))
    assert not XEBPhasedFSimCharacterizationOptions.should_parameterize(cirq.CZ.on(cirq.LineQubit(0), cirq.LineQubit(1)))

# === Segment 6 ===
import numpy as np
import pandas as pd
import pytest
import sympy
import cirq
from cirq.experiments.xeb_fitting import benchmark_2q_xeb_fidelities, phased_fsim_angles_from_gate, XEBPhasedFSimCharacterizationOptions, SqrtISwapXEBOptions, parameterize_circuit, XEBCharacterizationResult, characterize_phased_fsim_parameters_with_xeb, characterize_phased_fsim_parameters_with_xeb_by_pair, exponential_decay, fit_exponential_decays, before_and_after_characterization, THETA_SYMBOL, ZETA_SYMBOL, CHI_SYMBOL, GAMMA_SYMBOL, PHI_SYMBOL
from cirq.experiments.xeb_fitting import _try_defaults_from_unitary
from cirq.experiments.xeb_simulation import simulate_2q_xeb_circuits

def _make_sampled_df_and_circuits_s6():
    """Build a tiny deterministic sampled_df + parameterized circuits for XEB."""
    qubits = cirq.LineQubit.range(2)
    gate = cirq.PhasedFSimGate(theta=0.37, zeta=-0.21, chi=0.13, gamma=0.29, phi=-0.17)
    circuit = cirq.Circuit(cirq.Moment([gate.on(*qubits)]), cirq.Moment([cirq.X(qubits[0])]), cirq.Moment([gate.on(*qubits)]))
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=False, characterize_gamma=False, characterize_phi=False, theta_default=0.37, zeta_default=-0.21, chi_default=0.13, gamma_default=0.29, phi_default=-0.17)
    parameterized = [parameterize_circuit(circuit, options)]
    cycle_depths = [1, 2]
    sim_df = simulate_2q_xeb_circuits(circuits=parameterized, cycle_depths=cycle_depths, param_resolver={'theta': 0.37})
    rows = []
    for _, row in sim_df.iterrows():
        pure = np.asarray(row['pure_probs'])
        rows.append({'cycle_depth': row['cycle_depth'], 'circuit_i': row['circuit_i'], 'pair': (qubits[0], qubits[1]), 'sampled_probs': pure.copy()})
    sampled_df = pd.DataFrame(rows)
    return (sampled_df, parameterized, cycle_depths, options)

def test_qsc_r1_try_defaults_from_unitary_exercises_all_keys_s6_1():
    gate = cirq.PhasedFSimGate(theta=0.37, zeta=-0.21, chi=0.13, gamma=0.29, phi=-0.17)
    defaults = _try_defaults_from_unitary(gate)
    assert defaults is not None
    for key in ('theta_default', 'phi_default', 'gamma_default', 'zeta_default', 'chi_default'):
        assert key in defaults
    reconstructed = cirq.PhasedFSimGate(theta=defaults['theta_default'], zeta=defaults['zeta_default'], chi=defaults['chi_default'], gamma=defaults['gamma_default'], phi=defaults['phi_default'])
    np.testing.assert_allclose(cirq.unitary(reconstructed), cirq.unitary(gate), rtol=1e-06, atol=1e-07)
    cz_defaults = _try_defaults_from_unitary(cirq.CZ)
    assert cz_defaults is not None
    for key in ('theta_default', 'phi_default', 'gamma_default', 'zeta_default', 'chi_default'):
        assert key in cz_defaults
    cz_reconstructed = cirq.PhasedFSimGate(theta=cz_defaults['theta_default'], zeta=cz_defaults['zeta_default'], chi=cz_defaults['chi_default'], gamma=cz_defaults['gamma_default'], phi=cz_defaults['phi_default'])
    np.testing.assert_allclose(cirq.unitary(cz_reconstructed), cirq.unitary(cirq.CZ), rtol=1e-06, atol=1e-07)

def test_qsc_r1_phased_fsim_angles_from_gate_exercises_all_keys_s6_2():
    gate = cirq.PhasedFSimGate(theta=0.37, zeta=-0.21, chi=0.13, gamma=0.29, phi=-0.17)
    angles = phased_fsim_angles_from_gate(gate)
    for key in ('theta_default', 'zeta_default', 'chi_default', 'gamma_default', 'phi_default'):
        assert key in angles
    reconstructed = cirq.PhasedFSimGate(theta=angles['theta_default'], zeta=angles['zeta_default'], chi=angles['chi_default'], gamma=angles['gamma_default'], phi=angles['phi_default'])
    np.testing.assert_allclose(cirq.unitary(reconstructed), cirq.unitary(gate), rtol=1e-06, atol=1e-07)
    iswap = cirq.ISwapPowGate(exponent=0.5)
    iswap_angles = phased_fsim_angles_from_gate(iswap)
    for key in ('theta_default', 'zeta_default', 'chi_default', 'gamma_default', 'phi_default'):
        assert key in iswap_angles
    iswap_reconstructed = cirq.PhasedFSimGate(theta=iswap_angles['theta_default'], zeta=iswap_angles['zeta_default'], chi=iswap_angles['chi_default'], gamma=iswap_angles['gamma_default'], phi=iswap_angles['phi_default'])
    np.testing.assert_allclose(cirq.unitary(iswap_reconstructed), cirq.unitary(iswap), rtol=1e-06, atol=1e-07)

def test_qsc_r1_fit_exponential_decays_all_keys_exact_s6_3():
    a_true = 0.95
    layer_fid_true = 0.9
    cycle_depths = np.array([1, 2, 3, 4, 5], dtype=float)
    fidelities = a_true * layer_fid_true ** cycle_depths
    df = pd.DataFrame({'pair': ['p0'] * len(cycle_depths), 'cycle_depth': cycle_depths, 'fidelity': fidelities, 'fidelity_variance': np.full(len(cycle_depths), 1e-06)})
    out = fit_exponential_decays(df)
    assert 'p0' in out.index
    row = out.loc['p0']
    for key in ('a', 'layer_fid', 'cycle_depths', 'fidelities', 'a_std', 'layer_fid_std'):
        assert key in row.index
    assert row['a'] == pytest.approx(a_true, rel=0.001, abs=0.0001)
    assert row['layer_fid'] == pytest.approx(layer_fid_true, rel=0.001, abs=0.0001)
    np.testing.assert_allclose(row['cycle_depths'], cycle_depths)
    np.testing.assert_allclose(row['fidelities'], fidelities)
    a_std = np.asarray(row['a_std'])
    layer_fid_std = np.asarray(row['layer_fid_std'])
    assert np.all(np.isfinite(a_std)) and np.all(a_std >= 0)
    assert np.all(np.isfinite(layer_fid_std)) and np.all(layer_fid_std >= 0)
    assert np.all(layer_fid_std >= np.sqrt(1e-06) - 1e-09)

# === Segment 7 ===
import numpy as np
import pandas as pd
import pytest
import sympy
import cirq
from cirq.experiments.xeb_fitting import benchmark_2q_xeb_fidelities, phased_fsim_angles_from_gate, XEBPhasedFSimCharacterizationOptions, SqrtISwapXEBOptions, parameterize_circuit, XEBCharacterizationResult, characterize_phased_fsim_parameters_with_xeb, characterize_phased_fsim_parameters_with_xeb_by_pair, exponential_decay, fit_exponential_decays, before_and_after_characterization, THETA_SYMBOL, ZETA_SYMBOL, CHI_SYMBOL, GAMMA_SYMBOL, PHI_SYMBOL
from cirq.experiments.xeb_fitting import _try_defaults_from_unitary

def _make_phased_fsim_gate(theta, zeta, chi, gamma, phi):
    return cirq.PhasedFSimGate(theta=theta, zeta=zeta, chi=chi, gamma=gamma, phi=phi)

def _make_sampled_df_and_circuits_s7(seed=42, n_circuits=2, cycle_depths=(1, 2, 3)):
    """Build a small, deterministic sampled_df + parameterized circuits for XEB fitting."""
    rng = np.random.default_rng(seed)
    q0, q1 = (cirq.LineQubit(0), cirq.LineQubit(1))
    pair = (q0, q1)
    gate = cirq.PhasedFSimGate(theta=THETA_SYMBOL, zeta=ZETA_SYMBOL, chi=CHI_SYMBOL, gamma=GAMMA_SYMBOL, phi=PHI_SYMBOL)
    circuits = []
    for _ in range(n_circuits):
        c = cirq.Circuit()
        for _d in range(max(cycle_depths)):
            c.append(gate.on(q0, q1))
            c.append(cirq.X(q0) ** 0.37)
            c.append(cirq.Y(q1) ** 0.73)
        circuits.append(c)
    rows = []
    for ci in range(n_circuits):
        for cd in cycle_depths:
            p = rng.random(4)
            p = p / p.sum()
            rows.append({'cycle_depth': cd, 'circuit_i': ci, 'pair': pair, 'sampled_probs': p})
    df = pd.DataFrame(rows)
    df = df.set_index(['cycle_depth', 'circuit_i'])
    return (df, circuits, pair)

def test_qsc_r2_try_defaults_from_unitary_all_five_keys_s7_1():
    """Exercise all five keys returned by _try_defaults_from_unitary and verify exact semantics."""
    theta = 0.37
    zeta = 0.21
    chi = -0.13
    gamma = 0.29
    phi = -0.41
    gate = _make_phased_fsim_gate(theta, zeta, chi, gamma, phi)
    defaults = _try_defaults_from_unitary(gate)
    assert defaults is not None
    for key in ('theta_default', 'phi_default', 'gamma_default', 'zeta_default', 'chi_default'):
        assert key in defaults
    u_ref = cirq.unitary(gate)
    u_rec = cirq.unitary(cirq.PhasedFSimGate(theta=defaults['theta_default'], zeta=defaults['zeta_default'], chi=defaults['chi_default'], gamma=defaults['gamma_default'], phi=defaults['phi_default']))
    np.testing.assert_allclose(u_rec, u_ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(defaults['theta_default'], theta, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(defaults['zeta_default'], zeta, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(defaults['chi_default'], chi, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(defaults['gamma_default'], gamma, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(defaults['phi_default'], phi, rtol=1e-06, atol=1e-07)

def test_qsc_r2_phased_fsim_angles_from_gate_phased_fsim_branch_s7_2():
    """Exercise the PhasedFSimGate branch (L251) and verify all five keys."""
    theta, zeta, chi, gamma, phi = (0.37, 0.21, -0.13, 0.29, -0.41)
    gate = _make_phased_fsim_gate(theta, zeta, chi, gamma, phi)
    defaults = phased_fsim_angles_from_gate(gate)
    assert defaults == {'theta_default': theta, 'zeta_default': zeta, 'chi_default': chi, 'gamma_default': gamma, 'phi_default': phi}
    u_ref = cirq.unitary(gate)
    u_rec = cirq.unitary(cirq.PhasedFSimGate(theta=defaults['theta_default'], zeta=defaults['zeta_default'], chi=defaults['chi_default'], gamma=defaults['gamma_default'], phi=defaults['phi_default']))
    np.testing.assert_allclose(u_rec, u_ref, rtol=1e-06, atol=1e-07)

def test_qsc_r2_phased_fsim_angles_from_gate_fsim_branch_s7_3():
    """Exercise the FSimGate branch (L246-249) and verify theta/phi semantics."""
    theta, phi = (0.37, -0.41)
    gate = cirq.FSimGate(theta=theta, phi=phi)
    defaults = phased_fsim_angles_from_gate(gate)
    assert defaults['theta_default'] == theta
    assert defaults['phi_default'] == phi
    assert defaults['zeta_default'] == 0.0
    assert defaults['chi_default'] == 0.0
    assert defaults['gamma_default'] == 0.0
    u_ref = cirq.unitary(gate)
    u_rec = cirq.unitary(cirq.PhasedFSimGate(theta=defaults['theta_default'], zeta=defaults['zeta_default'], chi=defaults['chi_default'], gamma=defaults['gamma_default'], phi=defaults['phi_default']))
    np.testing.assert_allclose(u_rec, u_ref, rtol=1e-06, atol=1e-07)

def test_qsc_r2_phased_fsim_angles_from_gate_sqrt_iswap_branches_s7_4():
    """Exercise SQRT_ISWAP and SQRT_ISWAP_INV branches (L240-245)."""
    d = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP)
    assert d['theta_default'] == -np.pi / 4
    assert d['zeta_default'] == 0.0
    assert d['chi_default'] == 0.0
    assert d['gamma_default'] == 0.0
    assert d['phi_default'] == 0.0
    d_inv = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP_INV)
    assert d_inv['theta_default'] == np.pi / 4
    assert d_inv['zeta_default'] == 0.0
    assert d_inv['chi_default'] == 0.0
    assert d_inv['gamma_default'] == 0.0
    assert d_inv['phi_default'] == 0.0
    u_ref = cirq.unitary(cirq.SQRT_ISWAP)
    u_rec = cirq.unitary(cirq.PhasedFSimGate(theta=d['theta_default'], zeta=d['zeta_default'], chi=d['chi_default'], gamma=d['gamma_default'], phi=d['phi_default']))
    np.testing.assert_allclose(u_rec, u_ref, rtol=1e-06, atol=1e-07)

def test_qsc_r2_phased_fsim_angles_from_gate_unknown_raises_s7_5():
    """Unknown gate should raise ValueError."""

    class WeirdGate(cirq.Gate):

        def _num_qubits_(self):
            return 2

        def _unitary_(self):
            return None
    with pytest.raises(ValueError, match='Unknown default angles'):
        phased_fsim_angles_from_gate(WeirdGate())

def test_qsc_r2_benchmark_2q_xeb_fidelities_empty_cycle_depths_raises_s7_6():
    """Empty cycle_depths should raise ValueError (L83-84)."""
    sampled_df, circuits, pair = _make_sampled_df_and_circuits_s7(seed=42)
    with pytest.raises(ValueError, match='non-empty'):
        benchmark_2q_xeb_fidelities(sampled_df=sampled_df, circuits=circuits, cycle_depths=[])

def test_qsc_r2_benchmark_2q_xeb_fidelities_missing_cycle_depths_raises_s7_7():
    """cycle_depths not in sampled_df should raise ValueError (L85-90)."""
    sampled_df, circuits, pair = _make_sampled_df_and_circuits_s7(seed=42)
    with pytest.raises(ValueError, match='not available'):
        benchmark_2q_xeb_fidelities(sampled_df=sampled_df, circuits=circuits, cycle_depths=[1, 2, 99])

def test_qsc_r2_exponential_decay_exact_values_s7_8():
    """Verify exponential_decay exact mathematical semantics."""
    cycle_depths = np.array([0, 1, 2, 3, 4])
    a = 0.95
    layer_fid = 0.9
    result = exponential_decay(cycle_depths, a, layer_fid)
    expected = a * layer_fid ** cycle_depths
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)
    assert result[0] == a

def test_qsc_r2_fit_exponential_decays_with_layer_i_s7_9():
    """Exercise fit_exponential_decays with layer_i column (L707-708)."""
    a_true = 0.95
    layer_fid_true = 0.9
    cycle_depths = np.array([1, 2, 3, 4, 5])
    fidelities = a_true * layer_fid_true ** cycle_depths
    df = pd.DataFrame({'cycle_depth': cycle_depths, 'fidelity': fidelities, 'layer_i': [0] * len(cycle_depths), 'pair_i': [0] * len(cycle_depths), 'pair': [('q0', 'q1')] * len(cycle_depths)})
    result = fit_exponential_decays(df)
    assert (0, 0, ('q0', 'q1')) in result.index
    row = result.loc[0, 0, ('q0', 'q1')]
    np.testing.assert_allclose(row['a'], a_true, rtol=0.001, atol=0.0001)
    np.testing.assert_allclose(row['layer_fid'], layer_fid_true, rtol=0.001, atol=0.0001)

def test_qsc_r2_options_defaults_set_partial_raises_s7_10():
    """Partial defaults should raise ValueError in defaults_set (L371-374)."""
    options = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=None, chi_default=None, gamma_default=None, phi_default=None)
    with pytest.raises(ValueError, match='Some angles are set'):
        options.defaults_set()

def test_qsc_r2_options_defaults_set_all_set_s7_11():
    """All defaults set should return True."""
    options = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    assert options.defaults_set() is True

def test_qsc_r2_options_defaults_set_none_set_s7_12():
    """No defaults set should return False."""
    options = XEBPhasedFSimCharacterizationOptions()
    assert options.defaults_set() is False

def test_qsc_r2_options_get_initial_simplex_and_names_s7_13():
    """Verify get_initial_simplex_and_names exact structure and values."""
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=False, characterize_gamma=False, characterize_phi=False, theta_default=0.1, zeta_default=0.2, chi_default=0.0, gamma_default=0.0, phi_default=0.0)
    simplex, names = options.get_initial_simplex_and_names(initial_simplex_step_size=0.1)
    assert names == ['theta', 'zeta']
    assert simplex.shape == (3, 2)
    np.testing.assert_allclose(simplex[0], [0.1, 0.2])
    np.testing.assert_allclose(simplex[1], [0.2, 0.2])
    np.testing.assert_allclose(simplex[2], [0.1, 0.3])

def test_qsc_r2_options_get_initial_simplex_missing_default_raises_s7_14():
    """Missing default should raise ValueError in get_initial_simplex_and_names."""
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, theta_default=None)
    with pytest.raises(ValueError, match='theta_default was not set'):
        options.get_initial_simplex_and_names()

def test_qsc_r2_options_get_parameterized_gate_s7_15():
    """Verify get_parameterized_gate produces correct symbols/values."""
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=True, characterize_gamma=False, characterize_phi=True, theta_default=0.0, zeta_default=0.2, chi_default=0.0, gamma_default=0.3, phi_default=0.0)
    gate = options.get_parameterized_gate()
    assert isinstance(gate, cirq.PhasedFSimGate)
    assert gate.theta == THETA_SYMBOL
    assert gate.zeta == 0.2
    assert gate.chi == CHI_SYMBOL
    assert gate.gamma == 0.3
    assert gate.phi == PHI_SYMBOL

def test_qsc_r2_options_should_parameterize_s7_16():
    """Verify should_parameterize for various gate types."""
    q0, q1 = (cirq.LineQubit(0), cirq.LineQubit(1))
    assert XEBPhasedFSimCharacterizationOptions.should_parameterize(cirq.PhasedFSimGate(theta=0.1).on(q0, q1))
    assert XEBPhasedFSimCharacterizationOptions.should_parameterize(cirq.ISwapPowGate(exponent=0.5).on(q0, q1))
    assert XEBPhasedFSimCharacterizationOptions.should_parameterize(cirq.FSimGate(theta=0.1, phi=0.2).on(q0, q1))
    assert not XEBPhasedFSimCharacterizationOptions.should_parameterize(cirq.X(q0))

def test_qsc_r2_sqrt_iswap_xeb_options_s7_17():
    """Verify SqrtISwapXEBOptions produces correct defaults."""
    options = SqrtISwapXEBOptions()
    assert options.theta_default == -np.pi / 4
    assert options.zeta_default == 0.0
    assert options.chi_default == 0.0
    assert options.gamma_default == 0.0
    assert options.phi_default == 0.0
    assert options.defaults_set() is True

def test_qsc_r2_parameterize_circuit_s7_18():
    """Verify parameterize_circuit replaces gates correctly."""
    q0, q1 = (cirq.LineQubit(0), cirq.LineQubit(1))
    circuit = cirq.Circuit(cirq.SQRT_ISWAP.on(q0, q1), cirq.X(q0), cirq.FSimGate(theta=0.1, phi=0.2).on(q0, q1))
    options = SqrtISwapXEBOptions()
    param_circuit = parameterize_circuit(circuit, options)
    x_ops = [op for op in param_circuit.all_operations() if isinstance(op.gate, cirq.XPowGate)]
    assert len(x_ops) == 1
    pf_ops = [op for op in param_circuit.all_operations() if isinstance(op.gate, cirq.PhasedFSimGate)]
    assert len(pf_ops) == 2
    for op in pf_ops:
        assert op.gate.theta == THETA_SYMBOL

def test_qsc_r2_parameterize_circuit_with_target_gatefamily_s7_19():
    """Verify parameterize_circuit with target_gatefamily."""
    q0, q1 = (cirq.LineQubit(0), cirq.LineQubit(1))
    circuit = cirq.Circuit(cirq.SQRT_ISWAP.on(q0, q1), cirq.CZ.on(q0, q1))
    options = SqrtISwapXEBOptions()
    target = cirq.GateFamily(cirq.CZ)
    param_circuit = parameterize_circuit(circuit, options, target_gatefamily=target)
    pf_ops = [op for op in param_circuit.all_operations() if isinstance(op.gate, cirq.PhasedFSimGate)]
    assert len(pf_ops) == 2

def test_qsc_r2_with_defaults_from_gate_s7_20():
    """Verify with_defaults_from_gate propagates defaults correctly."""
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=False, characterize_gamma=False, characterize_phi=False)
    gate = cirq.PhasedFSimGate(theta=0.37, zeta=0.21, chi=-0.13, gamma=0.29, phi=-0.41)
    new_options = options.with_defaults_from_gate(gate)
    assert new_options.theta_default == 0.37
    assert new_options.zeta_default == 0.21
    assert new_options.chi_default == -0.13
    assert new_options.gamma_default == 0.29
    assert new_options.phi_default == -0.41
    assert new_options.characterize_theta is True
    assert new_options.characterize_zeta is False

# === Segment 8 ===
import numpy as np
import pandas as pd
import pytest
import sympy
import cirq
from cirq.experiments.xeb_fitting import benchmark_2q_xeb_fidelities, phased_fsim_angles_from_gate, XEBPhasedFSimCharacterizationOptions, SqrtISwapXEBOptions, parameterize_circuit, XEBCharacterizationResult, characterize_phased_fsim_parameters_with_xeb, characterize_phased_fsim_parameters_with_xeb_by_pair, exponential_decay, fit_exponential_decays, before_and_after_characterization, THETA_SYMBOL, ZETA_SYMBOL, CHI_SYMBOL, GAMMA_SYMBOL, PHI_SYMBOL
from cirq.experiments.xeb_fitting import _try_defaults_from_unitary

def _make_phased_fsim_gate_s8(theta, zeta, chi, gamma, phi):
    return cirq.PhasedFSimGate(theta=theta, zeta=zeta, chi=chi, gamma=gamma, phi=phi)

def _make_sampled_df_and_circuits_s8(seed=42, n_circuits=2, cycle_depths=(1, 2, 3)):
    """Build a small, deterministic sampled_df + parameterized circuits for XEB fitting.

    The circuits contain enough PhasedFSimGate layers so that every requested
    cycle depth can be simulated (the simulator requires the circuit to be at
    least as long as the maximum cycle depth).
    """
    rng = np.random.default_rng(seed)
    q0, q1 = (cirq.LineQubit(0), cirq.LineQubit(1))
    pair = (q0, q1)
    gate = cirq.PhasedFSimGate(theta=THETA_SYMBOL, zeta=ZETA_SYMBOL, chi=CHI_SYMBOL, gamma=GAMMA_SYMBOL, phi=PHI_SYMBOL)
    max_depth = max(cycle_depths)
    circuits = []
    for _ in range(n_circuits):
        c = cirq.Circuit()
        for _d in range(max_depth):
            c.append(gate.on(q0, q1))
            c.append(cirq.X(q0) ** 0.37)
            c.append(cirq.Y(q1) ** 0.73)
        circuits.append(c)
    rows = []
    for ci in range(n_circuits):
        for cd in cycle_depths:
            p = rng.random(4)
            p = p / p.sum()
            rows.append({'cycle_depth': cd, 'circuit_i': ci, 'pair': pair, 'sampled_probs': p})
    df = pd.DataFrame(rows)
    df = df.set_index(['cycle_depth', 'circuit_i'])
    return (df, circuits, pair)

def test_qsc_r2_try_defaults_from_unitary_all_keys_s8_1():
    """Exercise every key returned by _try_defaults_from_unitary and check exact semantics."""
    gate = cirq.ISwapPowGate(exponent=0.5)
    defaults = _try_defaults_from_unitary(gate)
    assert defaults is not None
    for key in ('theta_default', 'zeta_default', 'chi_default', 'gamma_default', 'phi_default'):
        assert key in defaults
        assert np.isfinite(defaults[key])
    reconstructed = cirq.PhasedFSimGate(theta=defaults['theta_default'], zeta=defaults['zeta_default'], chi=defaults['chi_default'], gamma=defaults['gamma_default'], phi=defaults['phi_default'])
    u_ref = cirq.unitary(gate)
    u_rec = cirq.unitary(reconstructed)
    overlap = abs(np.trace(u_ref.conj().T @ u_rec)) / u_ref.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_phased_fsim_angles_from_gate_all_keys_s8_2():
    """Exercise every key returned by phased_fsim_angles_from_gate and check exact semantics."""
    gate = cirq.PhasedFSimGate(theta=0.1, zeta=0.2, chi=0.3, gamma=0.4, phi=0.5)
    angles = phased_fsim_angles_from_gate(gate)
    for key in ('theta_default', 'zeta_default', 'chi_default', 'gamma_default', 'phi_default'):
        assert key in angles
    reconstructed = cirq.PhasedFSimGate(theta=angles['theta_default'], zeta=angles['zeta_default'], chi=angles['chi_default'], gamma=angles['gamma_default'], phi=angles['phi_default'])
    u_ref = cirq.unitary(gate)
    u_rec = cirq.unitary(reconstructed)
    overlap = abs(np.trace(u_ref.conj().T @ u_rec)) / u_ref.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)
