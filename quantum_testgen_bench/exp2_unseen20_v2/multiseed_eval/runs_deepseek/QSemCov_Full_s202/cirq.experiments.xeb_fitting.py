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

def test_qsc_r1_tds_try_defaults_from_unitary_all_five_keys_s5_1():
    """Exercise every key returned by _try_defaults_from_unitary and assert exact
    PhasedFSim angle semantics via the reconstructed unitary."""
    theta = 0.37
    zeta = 0.21
    chi = -0.13
    gamma = 0.29
    phi = -0.41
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

def test_qsc_r1_tds_try_defaults_from_unitary_returns_none_for_non_fsim_s5_2():
    """A gate whose unitary is not a PhasedFSimGate must return None."""
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    gate = cirq.MatrixGate(U)
    assert _try_defaults_from_unitary(gate) is None

def test_qsc_r1_tds_phased_fsim_angles_from_gate_phased_fsim_branch_s5_3():
    """Exercise the PhasedFSimGate branch (L251) and assert all five keys."""
    theta, zeta, chi, gamma, phi = (0.31, -0.17, 0.23, -0.09, 0.47)
    gate = cirq.PhasedFSimGate(theta=theta, zeta=zeta, chi=chi, gamma=gamma, phi=phi)
    defaults = phased_fsim_angles_from_gate(gate)
    assert defaults == {'theta_default': theta, 'zeta_default': zeta, 'chi_default': chi, 'gamma_default': gamma, 'phi_default': phi}
    u_ref = cirq.unitary(gate)
    u_rec = cirq.unitary(cirq.PhasedFSimGate(theta=defaults['theta_default'], zeta=defaults['zeta_default'], chi=defaults['chi_default'], gamma=defaults['gamma_default'], phi=defaults['phi_default']))
    np.testing.assert_allclose(u_rec, u_ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_tds_phased_fsim_angles_from_gate_fsim_branch_s5_4():
    """Exercise the FSimGate branch (L246-249) and assert theta/phi semantics."""
    theta, phi = (0.53, -0.27)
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

def test_qsc_r1_tds_phased_fsim_angles_from_gate_sqrt_iswap_branches_s5_5():
    """Exercise SQRT_ISWAP and SQRT_ISWAP_INV branches and assert exact theta."""
    d1 = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP)
    assert d1['theta_default'] == -np.pi / 4
    assert d1['phi_default'] == 0.0
    assert d1['zeta_default'] == 0.0
    assert d1['chi_default'] == 0.0
    assert d1['gamma_default'] == 0.0
    d2 = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP_INV)
    assert d2['theta_default'] == np.pi / 4
    for gate, defaults in ((cirq.SQRT_ISWAP, d1), (cirq.SQRT_ISWAP_INV, d2)):
        u_ref = cirq.unitary(gate)
        u_rec = cirq.unitary(cirq.PhasedFSimGate(theta=defaults['theta_default'], zeta=defaults['zeta_default'], chi=defaults['chi_default'], gamma=defaults['gamma_default'], phi=defaults['phi_default']))
        np.testing.assert_allclose(u_rec, u_ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_tds_phased_fsim_angles_from_gate_unitary_fallback_s5_6():
    """A gate that is not a known type but has a PhasedFSim unitary must be recovered."""
    theta, zeta, chi, gamma, phi = (0.19, 0.11, -0.07, 0.13, -0.23)
    gate = cirq.PhasedFSimGate(theta=theta, zeta=zeta, chi=chi, gamma=gamma, phi=phi)
    wrapped = cirq.MatrixGate(cirq.unitary(gate))
    defaults = phased_fsim_angles_from_gate(wrapped)
    u_ref = cirq.unitary(gate)
    u_rec = cirq.unitary(cirq.PhasedFSimGate(theta=defaults['theta_default'], zeta=defaults['zeta_default'], chi=defaults['chi_default'], gamma=defaults['gamma_default'], phi=defaults['phi_default']))
    np.testing.assert_allclose(u_rec, u_ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_tds_fit_exponential_decays_without_variance_column_s5_7():
    """When fidelity_variance is absent, layer_fid_std must equal the fit std."""
    cycle_depths = np.array([1, 2, 3, 4, 5])
    fidelities = 0.9 * 0.85 ** cycle_depths
    df = pd.DataFrame({'pair': [(cirq.LineQubit(0), cirq.LineQubit(1))] * len(cycle_depths), 'cycle_depth': cycle_depths, 'fidelity': fidelities})
    out = fit_exponential_decays(df)
    row = out.iloc[0]
    np.testing.assert_allclose(row['a'], 0.9, rtol=0.001, atol=0.0001)
    np.testing.assert_allclose(row['layer_fid'], 0.85, rtol=0.001, atol=0.0001)
    assert np.isfinite(row['layer_fid_std'])

def test_qsc_r1_exponential_decay_exact_values_s5_8():
    """exponential_decay must compute a * layer_fid**cycle_depths exactly."""
    depths = np.array([0, 1, 2, 3, 4])
    a = 0.97
    layer_fid = 0.93
    out = exponential_decay(depths, a, layer_fid)
    expected = a * layer_fid ** depths
    np.testing.assert_allclose(out, expected, rtol=1e-12, atol=1e-12)
    assert out[0] == pytest.approx(a)

def test_qsc_r1_options_iter_angles_and_characterization_s5_9():
    """_iter_angles and _iter_angles_for_characterization must yield the right tuples."""
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=True, characterize_gamma=False, characterize_phi=True, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    all_angles = list(opts._iter_angles())
    assert len(all_angles) == 5
    assert all_angles[0] == (True, 0.1, THETA_SYMBOL)
    assert all_angles[1] == (False, 0.2, ZETA_SYMBOL)
    assert all_angles[2] == (True, 0.3, CHI_SYMBOL)
    assert all_angles[3] == (False, 0.4, GAMMA_SYMBOL)
    assert all_angles[4] == (True, 0.5, PHI_SYMBOL)
    char_angles = list(opts._iter_angles_for_characterization())
    assert char_angles == [(0.1, THETA_SYMBOL), (0.3, CHI_SYMBOL), (0.5, PHI_SYMBOL)]

def test_qsc_r1_options_get_initial_simplex_and_names_s5_10():
    """get_initial_simplex_and_names must produce a valid simplex with exact step size."""
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=False, characterize_gamma=False, characterize_phi=False, theta_default=0.1, zeta_default=0.2, chi_default=0.0, gamma_default=0.0, phi_default=0.0)
    simplex, names = opts.get_initial_simplex_and_names(initial_simplex_step_size=0.25)
    assert names == ['theta', 'zeta']
    assert simplex.shape == (3, 2)
    np.testing.assert_allclose(simplex[0], [0.1, 0.2])
    np.testing.assert_allclose(simplex[1], [0.35, 0.2])
    np.testing.assert_allclose(simplex[2], [0.1, 0.45])

def test_qsc_r1_options_get_initial_simplex_missing_default_raises_s5_11():
    """Missing default for a characterized angle must raise ValueError."""
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=False, characterize_gamma=False, characterize_phi=False, theta_default=None, zeta_default=0.0, chi_default=0.0, gamma_default=0.0, phi_default=0.0)
    with pytest.raises(ValueError, match='theta_default was not set'):
        opts.get_initial_simplex_and_names()

def test_qsc_r1_options_get_parameterized_gate_symbols_s5_12():
    """get_parameterized_gate must substitute symbols only for characterized angles."""
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=True, characterize_gamma=False, characterize_phi=True, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    gate = opts.get_parameterized_gate()
    assert isinstance(gate, cirq.PhasedFSimGate)
    assert gate.theta == THETA_SYMBOL
    assert gate.zeta == 0.2
    assert gate.chi == CHI_SYMBOL
    assert gate.gamma == 0.4
    assert gate.phi == PHI_SYMBOL

def test_qsc_r1_options_defaults_set_partial_raises_s5_13():
    """defaults_set must raise when only some defaults are set."""
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=None, chi_default=None, gamma_default=None, phi_default=None)
    with pytest.raises(ValueError, match='Some angles are set'):
        opts.defaults_set()

def test_qsc_r1_options_defaults_set_all_or_none_s5_14():
    """defaults_set must return True when all set and False when none set."""
    all_set = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    assert all_set.defaults_set() is True
    none_set = XEBPhasedFSimCharacterizationOptions()
    assert none_set.defaults_set() is False

def test_qsc_r1_options_with_defaults_from_gate_s5_15():
    """with_defaults_from_gate must populate all five defaults from the gate."""
    opts = XEBPhasedFSimCharacterizationOptions()
    gate = cirq.PhasedFSimGate(theta=0.1, zeta=0.2, chi=0.3, gamma=0.4, phi=0.5)
    new_opts = opts.with_defaults_from_gate(gate)
    assert new_opts.theta_default == 0.1
    assert new_opts.zeta_default == 0.2
    assert new_opts.chi_default == 0.3
    assert new_opts.gamma_default == 0.4
    assert new_opts.phi_default == 0.5
    assert new_opts.defaults_set() is True

def test_qsc_r1_sqrt_iswap_options_defaults_s5_16():
    """SqrtISwapXEBOptions must set theta_default to -pi/4 and others to 0."""
    opts = SqrtISwapXEBOptions()
    assert opts.theta_default == pytest.approx(-np.pi / 4)
    assert opts.zeta_default == 0.0
    assert opts.chi_default == 0.0
    assert opts.gamma_default == 0.0
    assert opts.phi_default == 0.0

def test_qsc_r1_parameterize_circuit_replaces_gates_s5_17():
    """parameterize_circuit must replace PhasedFSim-like gates with the parameterized gate."""
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit([cirq.SQRT_ISWAP.on(q0, q1), cirq.X.on(q0), cirq.FSimGate(theta=0.1, phi=0.2).on(q0, q1)])
    opts = SqrtISwapXEBOptions()
    param_circuit = parameterize_circuit(circuit, opts)
    x_ops = [op for op in param_circuit.all_operations() if op.gate == cirq.X]
    assert len(x_ops) == 1
    param_gate = opts.get_parameterized_gate()
    two_q_ops = [op for op in param_circuit.all_operations() if len(op.qubits) == 2]
    assert len(two_q_ops) == 2
    for op in two_q_ops:
        assert op.gate == param_gate

def test_qsc_r1_parameterize_circuit_with_target_gatefamily_s5_18():
    """parameterize_circuit must also parameterize gates in target_gatefamily."""
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit([cirq.CZ.on(q0, q1), cirq.X.on(q0)])
    opts = SqrtISwapXEBOptions()
    target = cirq.GateFamily(cirq.CZ)
    param_circuit = parameterize_circuit(circuit, opts, target_gatefamily=target)
    param_gate = opts.get_parameterized_gate()
    two_q_ops = [op for op in param_circuit.all_operations() if len(op.qubits) == 2]
    assert len(two_q_ops) == 1
    assert two_q_ops[0].gate == param_gate

# === Segment 6 ===
import numpy as np
import pandas as pd
import pytest
import sympy
import cirq
from cirq.experiments.xeb_fitting import benchmark_2q_xeb_fidelities, phased_fsim_angles_from_gate, XEBPhasedFSimCharacterizationOptions, SqrtISwapXEBOptions, parameterize_circuit, XEBCharacterizationResult, characterize_phased_fsim_parameters_with_xeb, characterize_phased_fsim_parameters_with_xeb_by_pair, exponential_decay, fit_exponential_decays, before_and_after_characterization, THETA_SYMBOL, ZETA_SYMBOL, CHI_SYMBOL, GAMMA_SYMBOL, PHI_SYMBOL
from cirq.experiments.xeb_fitting import _try_defaults_from_unitary
from cirq.experiments.xeb_simulation import simulate_2q_xeb_circuits

def _make_sampled_df_s6(circuit, cycle_depths, pair=None):
    """Simulate a circuit and build a sampled_df with the columns
    benchmark_2q_xeb_fidelities expects."""
    sim_df = simulate_2q_xeb_circuits(circuits=[circuit], cycle_depths=cycle_depths)
    sampled_df = sim_df.copy()
    sampled_df['sampled_probs'] = sampled_df['pure_probs']
    if pair is not None:
        sampled_df['pair'] = [pair] * len(sampled_df)
    return sampled_df

def test_qsc_r1_tds_phased_fsim_angles_from_gate_all_five_keys_s6_1():
    """Exercise every key returned by phased_fsim_angles_from_gate and assert
    exact gate semantics for each angle."""
    gate = cirq.PhasedFSimGate(theta=0.3, zeta=0.1, chi=-0.05, gamma=0.07, phi=-0.11)
    angles = phased_fsim_angles_from_gate(gate)
    for key in ('theta_default', 'zeta_default', 'chi_default', 'gamma_default', 'phi_default'):
        assert key in angles
    np.testing.assert_allclose(angles['theta_default'], 0.3, atol=1e-08)
    np.testing.assert_allclose(angles['zeta_default'], 0.1, atol=1e-08)
    np.testing.assert_allclose(angles['chi_default'], -0.05, atol=1e-08)
    np.testing.assert_allclose(angles['gamma_default'], 0.07, atol=1e-08)
    np.testing.assert_allclose(angles['phi_default'], -0.11, atol=1e-08)
    rebuilt = cirq.PhasedFSimGate(theta=angles['theta_default'], zeta=angles['zeta_default'], chi=angles['chi_default'], gamma=angles['gamma_default'], phi=angles['phi_default'])
    np.testing.assert_allclose(cirq.unitary(rebuilt), cirq.unitary(gate), atol=1e-08)

def test_qsc_r1_tds_try_defaults_from_unitary_all_five_keys_s6_2():
    """Exercise every key in _try_defaults_from_unitary and assert exact
    matrix/phase semantics."""
    gate = cirq.PhasedFSimGate(theta=0.3, zeta=0.1, chi=-0.05, gamma=0.07, phi=-0.11)
    defaults = _try_defaults_from_unitary(gate)
    assert defaults is not None
    for key in ('theta_default', 'zeta_default', 'chi_default', 'gamma_default', 'phi_default'):
        assert key in defaults
    np.testing.assert_allclose(defaults['theta_default'], 0.3, atol=1e-08)
    np.testing.assert_allclose(defaults['zeta_default'], 0.1, atol=1e-08)
    np.testing.assert_allclose(defaults['chi_default'], -0.05, atol=1e-08)
    np.testing.assert_allclose(defaults['gamma_default'], 0.07, atol=1e-08)
    np.testing.assert_allclose(defaults['phi_default'], -0.11, atol=1e-08)
    rebuilt = cirq.PhasedFSimGate(theta=defaults['theta_default'], zeta=defaults['zeta_default'], chi=defaults['chi_default'], gamma=defaults['gamma_default'], phi=defaults['phi_default'])
    np.testing.assert_allclose(cirq.unitary(rebuilt), cirq.unitary(gate), atol=1e-08)

def test_qsc_r1_tds_fit_exponential_decays_all_six_keys_s6_3():
    """Exercise every key in _per_pair: a, layer_fid, cycle_depths, fidelities,
    a_std, layer_fid_std, and assert exact semantics."""
    cycle_depths = np.array([1, 2, 3, 4, 5, 6])
    a_true = 0.95
    layer_fid_true = 0.9
    fidelities = a_true * layer_fid_true ** cycle_depths
    df = pd.DataFrame({'pair': [(cirq.LineQubit(0), cirq.LineQubit(1))] * len(cycle_depths), 'cycle_depth': cycle_depths, 'fidelity': fidelities, 'fidelity_variance': np.full(len(cycle_depths), 0.0001)})
    out = fit_exponential_decays(df)
    for key in ('a', 'layer_fid', 'cycle_depths', 'fidelities', 'a_std', 'layer_fid_std'):
        assert key in out.columns
    row = out.iloc[0]
    np.testing.assert_allclose(row['a'], a_true, rtol=0.0001, atol=1e-05)
    np.testing.assert_allclose(row['layer_fid'], layer_fid_true, rtol=0.0001, atol=1e-05)
    np.testing.assert_allclose(row['cycle_depths'], cycle_depths)
    np.testing.assert_allclose(row['fidelities'], fidelities)
    a_std = np.asarray(row['a_std'])
    layer_fid_std = np.asarray(row['layer_fid_std'])
    assert np.all(np.isfinite(a_std)) and np.all(a_std >= 0)
    assert np.all(np.isfinite(layer_fid_std)) and np.all(layer_fid_std >= 0)
    assert np.all(layer_fid_std >= np.sqrt(0.0001) - 1e-09)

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

def _make_sampled_df_s7(circuits, cycle_depths, param_resolver=None, seed=42):
    """Build a synthetic sampled_df matching the schema expected by
    benchmark_2q_xeb_fidelities: index (cycle_depth, circuit_i) with columns
    'pure_probs' and 'sampled_probs'."""
    rng = np.random.default_rng(seed)
    rows = []
    for cd in cycle_depths:
        for ci in range(len(circuits)):
            p = rng.random(4)
            p = p / p.sum()
            s = rng.random(4)
            s = s / s.sum()
            rows.append((cd, ci, p, s))
    idx = pd.MultiIndex.from_tuples([(r[0], r[1]) for r in rows], names=['cycle_depth', 'circuit_i'])
    df = pd.DataFrame({'pure_probs': [r[2] for r in rows], 'sampled_probs': [r[3] for r in rows]}, index=idx)
    return df

def _make_xeb_circuits(n_circuits=2, n_cycles=2, seed=42):
    """Create small 2-qubit circuits with PhasedFSim-like gates."""
    rng = np.random.default_rng(seed)
    q0, q1 = (cirq.LineQubit(0), cirq.LineQubit(1))
    circuits = []
    for _ in range(n_circuits):
        moments = []
        for _ in range(n_cycles):
            for q in (q0, q1):
                moments.append(cirq.Moment([cirq.rz(rng.uniform(0, 2 * np.pi)).on(q), cirq.rx(rng.uniform(0, 2 * np.pi)).on(q)]))
            moments.append(cirq.Moment([cirq.PhasedFSimGate(theta=0.1, zeta=0.2, chi=0.3, gamma=0.4, phi=0.5).on(q0, q1)]))
        circuits.append(cirq.Circuit(moments))
    return circuits

def test_qsc_r2_try_defaults_from_unitary_all_five_keys_exact_s7_1():
    """Exercise all 5 keys returned by _try_defaults_from_unitary and verify
    exact PhasedFSimGate semantics (unitary reconstruction)."""
    theta = 0.37
    zeta = 0.73
    chi = 0.21
    gamma = 0.11
    phi = 0.53
    gate = _make_phased_fsim_gate(theta, zeta, chi, gamma, phi)
    u = cirq.unitary(gate)
    result = _try_defaults_from_unitary(gate)
    assert result is not None
    for key in ('theta_default', 'phi_default', 'gamma_default', 'zeta_default', 'chi_default'):
        assert key in result, f'missing key {key}'
    reconstructed = _make_phased_fsim_gate(result['theta_default'], result['zeta_default'], result['chi_default'], result['gamma_default'], result['phi_default'])
    np.testing.assert_allclose(cirq.unitary(reconstructed), u, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(result['theta_default'], theta, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(result['zeta_default'], zeta, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(result['chi_default'], chi, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(result['gamma_default'], gamma, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(result['phi_default'], phi, rtol=1e-06, atol=1e-07)

def test_qsc_r2_try_defaults_from_unitary_returns_none_for_non_phased_fsim_s7_2():
    """A gate whose unitary is not a PhasedFSimGate should return None."""
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph
    gate = cirq.MatrixGate(U)
    assert _try_defaults_from_unitary(gate) is None

def test_qsc_r2_phased_fsim_angles_from_gate_phased_fsim_all_keys_s7_3():
    """Exercise all 5 keys of the PhasedFSimGate branch (L251)."""
    theta, zeta, chi, gamma, phi = (0.37, 0.73, 0.21, 0.11, 0.53)
    gate = _make_phased_fsim_gate(theta, zeta, chi, gamma, phi)
    defaults = phased_fsim_angles_from_gate(gate)
    assert defaults == {'theta_default': theta, 'zeta_default': zeta, 'chi_default': chi, 'gamma_default': gamma, 'phi_default': phi}
    reconstructed = _make_phased_fsim_gate(defaults['theta_default'], defaults['zeta_default'], defaults['chi_default'], defaults['gamma_default'], defaults['phi_default'])
    np.testing.assert_allclose(cirq.unitary(reconstructed), cirq.unitary(gate), rtol=1e-06, atol=1e-07)

def test_qsc_r2_phased_fsim_angles_from_gate_fsim_and_sqrt_iswap_s7_4():
    """Exercise FSimGate and SQRT_ISWAP branches."""
    fsim = cirq.FSimGate(theta=0.37, phi=0.73)
    d = phased_fsim_angles_from_gate(fsim)
    assert d['theta_default'] == 0.37
    assert d['phi_default'] == 0.73
    assert d['zeta_default'] == 0.0
    assert d['chi_default'] == 0.0
    assert d['gamma_default'] == 0.0
    d_sqrt = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP)
    assert d_sqrt['theta_default'] == -np.pi / 4
    assert d_sqrt['phi_default'] == 0.0
    d_sqrt_inv = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP_INV)
    assert d_sqrt_inv['theta_default'] == np.pi / 4

def test_qsc_r2_phased_fsim_angles_from_gate_iswap_pow_s7_5():
    """ISwapPowGate goes through _try_defaults_from_unitary and returns all 5 keys."""
    gate = cirq.ISwapPowGate(exponent=0.5)
    defaults = phased_fsim_angles_from_gate(gate)
    for key in ('theta_default', 'phi_default', 'gamma_default', 'zeta_default', 'chi_default'):
        assert key in defaults
    reconstructed = _make_phased_fsim_gate(defaults['theta_default'], defaults['zeta_default'], defaults['chi_default'], defaults['gamma_default'], defaults['phi_default'])
    np.testing.assert_allclose(cirq.unitary(reconstructed), cirq.unitary(gate), rtol=1e-06, atol=1e-07)

def test_qsc_r2_characterize_options_iter_angles_and_simplex_s7_6():
    """Exercise _iter_angles, _iter_angles_for_characterization, and
    get_initial_simplex_and_names with all defaults set."""
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=True, characterize_gamma=True, characterize_phi=True, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    angles = list(opts._iter_angles())
    assert len(angles) == 5
    assert [a[2] for a in angles] == [THETA_SYMBOL, ZETA_SYMBOL, CHI_SYMBOL, GAMMA_SYMBOL, PHI_SYMBOL]
    assert [a[1] for a in angles] == [0.1, 0.2, 0.3, 0.4, 0.5]
    char_angles = list(opts._iter_angles_for_characterization())
    assert len(char_angles) == 5
    assert [a[1] for a in char_angles] == [THETA_SYMBOL, ZETA_SYMBOL, CHI_SYMBOL, GAMMA_SYMBOL, PHI_SYMBOL]
    simplex, names = opts.get_initial_simplex_and_names(initial_simplex_step_size=0.1)
    assert names == ['theta', 'zeta', 'chi', 'gamma', 'phi']
    assert simplex.shape == (6, 5)
    np.testing.assert_allclose(simplex[0], [0.1, 0.2, 0.3, 0.4, 0.5])
    for i in range(5):
        expected = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
        expected[i] += 0.1
        np.testing.assert_allclose(simplex[i + 1], expected)

def test_qsc_r2_characterize_options_missing_default_raises_s7_7():
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, theta_default=None)
    with pytest.raises(ValueError, match='theta_default was not set'):
        opts.get_initial_simplex_and_names()

def test_qsc_r2_characterize_options_defaults_set_partial_raises_s7_8():
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=None)
    with pytest.raises(ValueError, match='Some angles are set'):
        opts.defaults_set()

def test_qsc_r2_characterize_options_get_parameterized_gate_s7_9():
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=True, characterize_gamma=False, characterize_phi=True, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    gate = opts.get_parameterized_gate()
    assert isinstance(gate, cirq.PhasedFSimGate)
    assert gate.theta == THETA_SYMBOL
    assert gate.zeta == 0.2
    assert gate.chi == CHI_SYMBOL
    assert gate.gamma == 0.4
    assert gate.phi == PHI_SYMBOL

def test_qsc_r2_sqrt_iswap_options_defaults_s7_10():
    opts = SqrtISwapXEBOptions()
    assert opts.theta_default == -np.pi / 4
    assert opts.zeta_default == 0.0
    assert opts.chi_default == 0.0
    assert opts.gamma_default == 0.0
    assert opts.phi_default == 0.0
    assert opts.defaults_set() is True

def test_qsc_r2_parameterize_circuit_replaces_gates_s7_11():
    q0, q1 = (cirq.LineQubit(0), cirq.LineQubit(1))
    circuit = cirq.Circuit(cirq.Moment([cirq.SQRT_ISWAP.on(q0, q1)]), cirq.Moment([cirq.X.on(q0)]))
    opts = SqrtISwapXEBOptions()
    param_circuit = parameterize_circuit(circuit, opts)
    ops_list = list(param_circuit.all_operations())
    phased_ops = [op for op in ops_list if isinstance(op.gate, cirq.PhasedFSimGate)]
    assert len(phased_ops) == 1
    assert phased_ops[0].gate.theta == THETA_SYMBOL
    x_ops = [op for op in ops_list if op.gate == cirq.X]
    assert len(x_ops) == 1

def test_qsc_r2_fit_exponential_decays_with_layer_and_pair_i_s7_12():
    """Exercise the groupby with layer_i, pair_i, pair."""
    cycle_depths = np.array([1, 2, 3, 4])
    fidelities = 0.9 * 0.95 ** cycle_depths
    df = pd.DataFrame({'cycle_depth': cycle_depths, 'fidelity': fidelities, 'fidelity_variance': np.full_like(fidelities, 1e-06), 'layer_i': [0] * len(cycle_depths), 'pair_i': [0] * len(cycle_depths), 'pair': [('q0', 'q1')] * len(cycle_depths)})
    result = fit_exponential_decays(df)
    assert len(result) == 1
    row = result.iloc[0]
    np.testing.assert_allclose(row['a'], 0.9, rtol=0.001, atol=0.0001)
    np.testing.assert_allclose(row['layer_fid'], 0.95, rtol=0.001, atol=0.0001)

def test_qsc_r2_fit_exponential_decays_no_variance_column_s7_13():
    """Exercise the branch where fidelity_variance is absent."""
    cycle_depths = np.array([1, 2, 3, 4])
    fidelities = 0.9 * 0.95 ** cycle_depths
    df = pd.DataFrame({'cycle_depth': cycle_depths, 'fidelity': fidelities, 'pair': [('q0', 'q1')] * len(cycle_depths)})
    result = fit_exponential_decays(df)
    row = result.iloc[0]
    np.testing.assert_allclose(row['a'], 0.9, rtol=0.001, atol=0.0001)
    np.testing.assert_allclose(row['layer_fid'], 0.95, rtol=0.001, atol=0.0001)

def test_qsc_r2_exponential_decay_exact_s7_14():
    """Verify exponential_decay formula exactly."""
    depths = np.array([0, 1, 2, 3])
    out = exponential_decay(depths, a=0.8, layer_fid=0.9)
    expected = 0.8 * 0.9 ** depths
    np.testing.assert_allclose(out, expected, rtol=1e-12, atol=1e-12)

# === Segment 8 ===
import numpy as np
import pandas as pd
import pytest
import sympy
import cirq
from cirq.experiments.xeb_fitting import benchmark_2q_xeb_fidelities, phased_fsim_angles_from_gate, XEBPhasedFSimCharacterizationOptions, SqrtISwapXEBOptions, parameterize_circuit, XEBCharacterizationResult, characterize_phased_fsim_parameters_with_xeb, characterize_phased_fsim_parameters_with_xeb_by_pair, exponential_decay, fit_exponential_decays, before_and_after_characterization, THETA_SYMBOL, ZETA_SYMBOL, CHI_SYMBOL, GAMMA_SYMBOL, PHI_SYMBOL
from cirq.experiments.xeb_fitting import _try_defaults_from_unitary

def _make_xeb_circuits_s8(n_circuits=2, n_cycles=2, seed=42):
    """Create small 2-qubit circuits with PhasedFSim-like gates.

    Each cycle consists of a single-qubit rotation layer (one moment per
    qubit, so no overlapping operations) followed by a two-qubit gate.
    """
    rng = np.random.default_rng(seed)
    q0, q1 = (cirq.LineQubit(0), cirq.LineQubit(1))
    circuits = []
    for _ in range(n_circuits):
        moments = []
        for _ in range(n_cycles):
            moments.append(cirq.Moment([cirq.rz(rng.uniform(0, 2 * np.pi)).on(q0)]))
            moments.append(cirq.Moment([cirq.rx(rng.uniform(0, 2 * np.pi)).on(q0)]))
            moments.append(cirq.Moment([cirq.rz(rng.uniform(0, 2 * np.pi)).on(q1)]))
            moments.append(cirq.Moment([cirq.rx(rng.uniform(0, 2 * np.pi)).on(q1)]))
            moments.append(cirq.Moment([cirq.PhasedFSimGate(theta=0.1, zeta=0.2, chi=0.3, gamma=0.4, phi=0.5).on(q0, q1)]))
        circuits.append(cirq.Circuit(moments))
    return circuits

def _make_sampled_df_s8(circuits, cycle_depths, seed=42):
    """Build a synthetic sampled_df matching the schema expected by
    benchmark_2q_xeb_fidelities: index (cycle_depth, circuit_i) with columns
    'pure_probs' and 'sampled_probs'."""
    rng = np.random.default_rng(seed)
    rows = []
    for cd in cycle_depths:
        for ci in range(len(circuits)):
            p = rng.random(4)
            p = p / p.sum()
            s = rng.random(4)
            s = s / s.sum()
            rows.append((cd, ci, p, s))
    idx = pd.MultiIndex.from_tuples([(r[0], r[1]) for r in rows], names=['cycle_depth', 'circuit_i'])
    df = pd.DataFrame({'pure_probs': [r[2] for r in rows], 'sampled_probs': [r[3] for r in rows]}, index=idx)
    return df

def test_qsc_r2_benchmark_2q_xeb_fidelities_empty_cycle_depths_raises_s8_1():
    circuits = _make_xeb_circuits_s8(n_circuits=1, n_cycles=1, seed=42)
    sampled_df = _make_sampled_df_s8(circuits, [1], seed=42)
    with pytest.raises(ValueError, match='non-empty'):
        benchmark_2q_xeb_fidelities(sampled_df, circuits, cycle_depths=[])

def test_qsc_r2_benchmark_2q_xeb_fidelities_missing_cycle_depths_raises_s8_2():
    circuits = _make_xeb_circuits_s8(n_circuits=1, n_cycles=1, seed=42)
    sampled_df = _make_sampled_df_s8(circuits, [1], seed=42)
    with pytest.raises(ValueError, match='not available in `sampled_df`'):
        benchmark_2q_xeb_fidelities(sampled_df, circuits, cycle_depths=[1, 5])

def test_qsc_phased_fsim_angles_from_gate_all_keys_exact_s8_3():
    """Exercise every key returned by phased_fsim_angles_from_gate and assert
    exact numeric semantics (not just presence)."""
    gate = cirq.PhasedFSimGate(theta=0.11, zeta=0.22, chi=0.33, gamma=0.44, phi=0.55)
    angles = phased_fsim_angles_from_gate(gate)
    assert set(angles.keys()) == {'theta_default', 'zeta_default', 'chi_default', 'gamma_default', 'phi_default'}
    np.testing.assert_allclose(angles['theta_default'], 0.11, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(angles['zeta_default'], 0.22, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(angles['chi_default'], 0.33, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(angles['gamma_default'], 0.44, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(angles['phi_default'], 0.55, rtol=1e-12, atol=1e-12)

def test_qsc_try_defaults_from_unitary_all_keys_exact_s8_4():
    """Exercise _try_defaults_from_unitary on a known 4x4 unitary and assert
    every returned key's exact value."""
    theta, zeta, chi, gamma, phi = (0.13, 0.27, 0.31, 0.43, 0.59)
    gate = cirq.PhasedFSimGate(theta=theta, zeta=zeta, chi=chi, gamma=gamma, phi=phi)
    u = cirq.unitary(gate)
    defaults = _try_defaults_from_unitary(u)
    assert defaults is not None
    assert set(defaults.keys()) == {'theta_default', 'zeta_default', 'chi_default', 'gamma_default', 'phi_default'}
    recovered = cirq.PhasedFSimGate(theta=defaults['theta_default'], zeta=defaults['zeta_default'], chi=defaults['chi_default'], gamma=defaults['gamma_default'], phi=defaults['phi_default'])
    u_rec = cirq.unitary(recovered)
    overlap = abs(np.trace(u.conj().T @ u_rec)) / u.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(defaults['theta_default'], theta, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(defaults['zeta_default'], zeta, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(defaults['chi_default'], chi, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(defaults['gamma_default'], gamma, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(defaults['phi_default'], phi, rtol=1e-06, atol=1e-07)

def test_qsc_xeb_options_defaults_from_gate_all_keys_s8_5():
    """Exercise XEBPhasedFSimCharacterizationOptions.with_defaults_from_gate
    and assert every default angle key is populated with exact values."""
    gate = cirq.PhasedFSimGate(theta=0.11, zeta=0.22, chi=0.33, gamma=0.44, phi=0.55)
    opts = XEBPhasedFSimCharacterizationOptions()
    opts2 = opts.with_defaults_from_gate(gate)
    assert opts2.theta_default == pytest.approx(0.11, abs=1e-12)
    assert opts2.zeta_default == pytest.approx(0.22, abs=1e-12)
    assert opts2.chi_default == pytest.approx(0.33, abs=1e-12)
    assert opts2.gamma_default == pytest.approx(0.44, abs=1e-12)
    assert opts2.phi_default == pytest.approx(0.55, abs=1e-12)
    assert opts2.defaults_set()
