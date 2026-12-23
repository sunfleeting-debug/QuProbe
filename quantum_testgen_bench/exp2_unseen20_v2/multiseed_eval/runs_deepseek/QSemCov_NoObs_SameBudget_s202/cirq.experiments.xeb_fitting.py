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

def _random_unitary(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _phased_fsim_unitary(theta, zeta, chi, gamma, phi):
    return cirq.unitary(cirq.PhasedFSimGate(theta=theta, zeta=zeta, chi=chi, gamma=gamma, phi=phi))

def _make_sampled_df_s5(circuits, cycle_depths, seed=42):
    """Build a synthetic sampled_df matching simulate_2q_xeb_circuits output format."""
    rng = np.random.default_rng(seed)
    rows = []
    for depth in cycle_depths:
        for i, _ in enumerate(circuits):
            probs = rng.dirichlet(np.ones(4))
            rows.append({'cycle_depth': depth, 'circuit_i': i, 'sampled_probs': probs})
    df = pd.DataFrame(rows).set_index(['cycle_depth', 'circuit_i'])
    return df

def _make_characterization_setup():
    q0, q1 = cirq.LineQubit.range(2)
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=False, characterize_gamma=False, characterize_phi=False, theta_default=-np.pi / 4, zeta_default=0.0, chi_default=0.0, gamma_default=0.0, phi_default=0.0)
    circuits = [cirq.Circuit([cirq.Moment([cirq.SQRT_ISWAP(q0, q1)])]), cirq.Circuit([cirq.Moment([cirq.SQRT_ISWAP(q0, q1)]), cirq.Moment([cirq.SQRT_ISWAP(q0, q1)])])]
    param_circuits = [parameterize_circuit(c, opts) for c in circuits]
    cycle_depths = [1, 2]
    sampled_df = _make_sampled_df_s5(circuits, cycle_depths)
    sampled_df = sampled_df.reset_index()
    sampled_df['pair'] = 'q0_q1'
    return (sampled_df, param_circuits, cycle_depths, opts)

def test_qsc_noobs_r1_phased_fsim_angles_from_gate_sqrt_iswap_s5_1():
    d = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP)
    assert d['theta_default'] == pytest.approx(-np.pi / 4)
    assert d['zeta_default'] == 0.0
    assert d['chi_default'] == 0.0
    assert d['gamma_default'] == 0.0
    assert d['phi_default'] == 0.0
    d_inv = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP_INV)
    assert d_inv['theta_default'] == pytest.approx(np.pi / 4)
    assert d_inv['zeta_default'] == 0.0

def test_qsc_noobs_r1_phased_fsim_angles_from_gate_fsim_and_phased_fsim_s5_2():
    theta, phi = (0.37, 0.73)
    fsim = cirq.FSimGate(theta=theta, phi=phi)
    d = phased_fsim_angles_from_gate(fsim)
    assert d['theta_default'] == pytest.approx(theta)
    assert d['phi_default'] == pytest.approx(phi)
    assert d['zeta_default'] == 0.0
    assert d['chi_default'] == 0.0
    assert d['gamma_default'] == 0.0
    pf = cirq.PhasedFSimGate(theta=0.11, zeta=0.22, chi=0.33, gamma=0.44, phi=0.55)
    d2 = phased_fsim_angles_from_gate(pf)
    assert d2['theta_default'] == pytest.approx(0.11)
    assert d2['zeta_default'] == pytest.approx(0.22)
    assert d2['chi_default'] == pytest.approx(0.33)
    assert d2['gamma_default'] == pytest.approx(0.44)
    assert d2['phi_default'] == pytest.approx(0.55)

def test_qsc_noobs_r1_phased_fsim_angles_from_gate_unknown_raises_s5_3():

    class WeirdGate(cirq.Gate):

        def _num_qubits_(self):
            return 2

        def _unitary_(self):
            return None
    with pytest.raises(ValueError, match='Unknown default angles'):
        phased_fsim_angles_from_gate(WeirdGate())

def test_qsc_noobs_r1_phased_fsim_angles_from_gate_iswap_pow_s5_4():
    g = cirq.ISwapPowGate(exponent=0.5)
    d = phased_fsim_angles_from_gate(g)
    u_ref = cirq.unitary(g)
    u_rec = _phased_fsim_unitary(d['theta_default'], d['zeta_default'], d['chi_default'], d['gamma_default'], d['phi_default'])
    np.testing.assert_allclose(u_rec, u_ref, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_try_defaults_from_unitary_returns_none_for_non_phased_s5_5():
    U = _random_unitary(4, seed=7)
    g = cirq.MatrixGate(U)
    assert _try_defaults_from_unitary(g) is None

def test_qsc_noobs_r1_options_iter_angles_and_characterization_s5_6():
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=True, characterize_gamma=False, characterize_phi=True, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    all_angles = list(opts._iter_angles())
    assert len(all_angles) == 5
    assert [a[2] for a in all_angles] == [THETA_SYMBOL, ZETA_SYMBOL, CHI_SYMBOL, GAMMA_SYMBOL, PHI_SYMBOL]
    assert [a[0] for a in all_angles] == [True, False, True, False, True]
    assert [a[1] for a in all_angles] == [0.1, 0.2, 0.3, 0.4, 0.5]
    char_angles = list(opts._iter_angles_for_characterization())
    assert len(char_angles) == 3
    assert [a[1] for a in char_angles] == [THETA_SYMBOL, CHI_SYMBOL, PHI_SYMBOL]
    assert [a[0] for a in char_angles] == [0.1, 0.3, 0.5]

def test_qsc_noobs_r1_options_initial_simplex_and_names_s5_7():
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=True, characterize_gamma=False, characterize_phi=False, theta_default=0.25, zeta_default=0.0, chi_default=-0.5, gamma_default=0.0, phi_default=0.0)
    simplex, names = opts.get_initial_simplex_and_names(initial_simplex_step_size=0.2)
    assert names == ['theta', 'chi']
    assert simplex.shape == (3, 2)
    np.testing.assert_allclose(simplex[0], [0.25, -0.5])
    np.testing.assert_allclose(simplex[1], [0.45, -0.5])
    np.testing.assert_allclose(simplex[2], [0.25, -0.3])

def test_qsc_noobs_r1_options_initial_simplex_missing_default_raises_s5_8():
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=False, characterize_gamma=False, characterize_phi=False, theta_default=None)
    with pytest.raises(ValueError, match='theta_default was not set'):
        opts.get_initial_simplex_and_names()

def test_qsc_noobs_r1_options_get_parameterized_gate_symbols_and_values_s5_9():
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=True, characterize_gamma=False, characterize_phi=True, theta_default=0.0, zeta_default=0.2, chi_default=0.0, gamma_default=0.4, phi_default=0.0)
    g = opts.get_parameterized_gate()
    assert isinstance(g, cirq.PhasedFSimGate)
    assert g.theta == THETA_SYMBOL
    assert g.zeta == 0.2
    assert g.chi == CHI_SYMBOL
    assert g.gamma == 0.4
    assert g.phi == PHI_SYMBOL

def test_qsc_noobs_r1_options_should_parameterize_s5_10():
    assert XEBPhasedFSimCharacterizationOptions.should_parameterize(cirq.PhasedFSimGate(theta=0.1).on(*cirq.LineQubit.range(2)))
    assert XEBPhasedFSimCharacterizationOptions.should_parameterize(cirq.ISwapPowGate(exponent=0.5).on(*cirq.LineQubit.range(2)))
    assert XEBPhasedFSimCharacterizationOptions.should_parameterize(cirq.FSimGate(theta=0.1, phi=0.2).on(*cirq.LineQubit.range(2)))
    assert not XEBPhasedFSimCharacterizationOptions.should_parameterize(cirq.CZ.on(*cirq.LineQubit.range(2)))

def test_qsc_noobs_r1_options_defaults_set_states_s5_11():
    none_set = XEBPhasedFSimCharacterizationOptions()
    assert none_set.defaults_set() is False
    all_set = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    assert all_set.defaults_set() is True
    partial = XEBPhasedFSimCharacterizationOptions(theta_default=0.1)
    with pytest.raises(ValueError, match='Some angles are set'):
        partial.defaults_set()

def test_qsc_noobs_r1_options_with_defaults_from_gate_and_sqrt_iswap_s5_12():
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=False, characterize_gamma=False, characterize_phi=False)
    new_opts = opts.with_defaults_from_gate(cirq.SQRT_ISWAP)
    assert new_opts.theta_default == pytest.approx(-np.pi / 4)
    assert new_opts.zeta_default == 0.0
    assert new_opts.characterize_theta is True
    assert new_opts.characterize_zeta is False
    sqrt_opts = SqrtISwapXEBOptions()
    assert sqrt_opts.theta_default == pytest.approx(-np.pi / 4)
    assert sqrt_opts.defaults_set() is True

def test_qsc_noobs_r1_options_json_dict_roundtrip_s5_13():
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    d = opts._json_dict_()
    assert d['theta_default'] == pytest.approx(0.1)
    assert d['phi_default'] == pytest.approx(0.5)
    assert d['characterize_theta'] is True

def test_qsc_noobs_r1_parameterize_circuit_with_target_gatefamily_s5_14():
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.Moment([cirq.CZ(q0, q1)]), cirq.Moment([cirq.SQRT_ISWAP(q0, q1)]))
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.0, zeta_default=0.0, chi_default=0.0, gamma_default=0.0, phi_default=0.0)
    gf = cirq.GateFamily(cirq.CZ)
    param_circuit = parameterize_circuit(circuit, opts, target_gatefamily=gf)
    m0_ops = list(param_circuit[0].operations)
    assert isinstance(m0_ops[0].gate, cirq.PhasedFSimGate)
    m1_ops = list(param_circuit[1].operations)
    assert isinstance(m1_ops[0].gate, cirq.PhasedFSimGate)

def test_qsc_noobs_r1_exponential_decay_exact_values_s5_15():
    depths = np.array([0, 1, 2, 3, 4])
    a = 0.9
    layer_fid = 0.85
    out = exponential_decay(depths, a, layer_fid)
    expected = a * layer_fid ** depths
    np.testing.assert_allclose(out, expected, rtol=1e-12, atol=1e-14)
    assert out[0] == pytest.approx(0.9)
    assert out[2] == pytest.approx(0.9 * 0.85 ** 2)
    assert out[4] == pytest.approx(0.9 * 0.85 ** 4)

def test_qsc_noobs_r1_fit_exponential_decays_recovers_parameters_s5_16():
    depths = np.arange(0, 8)
    a_true = 0.95
    fid_true = 0.9
    fids = exponential_decay(depths, a_true, fid_true)
    df = pd.DataFrame({'cycle_depth': depths, 'fidelity': fids, 'pair': ['q0_q1'] * len(depths)})
    fit_df = fit_exponential_decays(df)
    assert 'a' in fit_df.columns
    assert 'layer_fid' in fit_df.columns
    row = fit_df.iloc[0]
    assert row['a'] == pytest.approx(a_true, abs=0.001)
    assert row['layer_fid'] == pytest.approx(fid_true, abs=0.001)

def test_qsc_noobs_r1_fit_exponential_decays_insufficient_positive_points_s5_17():
    df = pd.DataFrame({'cycle_depth': [0, 1, 2], 'fidelity': [0.9, 0.0, -0.1], 'pair': ['q0_q1'] * 3})
    fit_df = fit_exponential_decays(df)
    row = fit_df.iloc[0]
    assert row['a'] == 0
    assert row['layer_fid'] == 0
    assert np.isinf(row['a_std'])
    assert np.isinf(row['layer_fid_std'])

def test_qsc_noobs_r1_benchmark_2q_xeb_fidelities_empty_cycle_depths_raises_s5_18():
    q0, q1 = cirq.LineQubit.range(2)
    circuits = [cirq.Circuit([cirq.Moment([cirq.SQRT_ISWAP(q0, q1)])])]
    sampled_df = _make_sampled_df_s5(circuits, [1])
    with pytest.raises(ValueError, match='non-empty'):
        benchmark_2q_xeb_fidelities(sampled_df, circuits, cycle_depths=[])

def test_qsc_noobs_r1_benchmark_2q_xeb_fidelities_missing_depth_raises_s5_19():
    q0, q1 = cirq.LineQubit.range(2)
    circuits = [cirq.Circuit([cirq.Moment([cirq.SQRT_ISWAP(q0, q1)])])]
    sampled_df = _make_sampled_df_s5(circuits, [1])
    with pytest.raises(ValueError, match='not available in `sampled_df`'):
        benchmark_2q_xeb_fidelities(sampled_df, circuits, cycle_depths=[1, 5])

# === Segment 6 ===
import numpy as np
import pandas as pd
import pytest
import sympy
import cirq
from cirq.experiments.xeb_fitting import benchmark_2q_xeb_fidelities, phased_fsim_angles_from_gate, XEBPhasedFSimCharacterizationOptions, SqrtISwapXEBOptions, parameterize_circuit, XEBCharacterizationResult, characterize_phased_fsim_parameters_with_xeb, characterize_phased_fsim_parameters_with_xeb_by_pair, exponential_decay, fit_exponential_decays, before_and_after_characterization, THETA_SYMBOL, ZETA_SYMBOL, CHI_SYMBOL, GAMMA_SYMBOL, PHI_SYMBOL
from cirq.experiments.xeb_fitting import _try_defaults_from_unitary

def _random_unitary_s6(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _phased_fsim_unitary_s6(theta, zeta, chi, gamma, phi):
    return cirq.unitary(cirq.PhasedFSimGate(theta=theta, zeta=zeta, chi=chi, gamma=gamma, phi=phi))

def _make_sampled_df_s6(circuits, cycle_depths, seed=42):
    """Build a synthetic sampled_df matching simulate_2q_xeb_circuits output format."""
    rng = np.random.default_rng(seed)
    rows = []
    for depth in cycle_depths:
        for i, _ in enumerate(circuits):
            probs = rng.dirichlet(np.ones(4))
            rows.append({'cycle_depth': depth, 'circuit_i': i, 'sampled_probs': probs})
    df = pd.DataFrame(rows).set_index(['cycle_depth', 'circuit_i'])
    return df

def _make_characterization_setup_s6():
    q0, q1 = cirq.LineQubit.range(2)
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=False, characterize_gamma=False, characterize_phi=False, theta_default=-np.pi / 4, zeta_default=0.0, chi_default=0.0, gamma_default=0.0, phi_default=0.0)
    circuits = [cirq.Circuit([cirq.Moment([cirq.SQRT_ISWAP(q0, q1)])]), cirq.Circuit([cirq.Moment([cirq.SQRT_ISWAP(q0, q1)]), cirq.Moment([cirq.SQRT_ISWAP(q0, q1)])])]
    param_circuits = [parameterize_circuit(c, opts) for c in circuits]
    cycle_depths = [1, 2]
    sampled_df = _make_sampled_df_s6(circuits, cycle_depths)
    sampled_df = sampled_df.reset_index()
    sampled_df['pair'] = 'q0_q1'
    return (sampled_df, param_circuits, cycle_depths, opts)

def test_qsc_noobs_r1_fit_exponential_decays_with_variance_and_layer_s6_1():
    depths = np.arange(0, 6)
    a_true = 0.9
    fid_true = 0.88
    fids = exponential_decay(depths, a_true, fid_true)
    df = pd.DataFrame({'cycle_depth': depths, 'fidelity': fids, 'fidelity_variance': np.full(len(depths), 0.0001), 'pair': ['q0_q1'] * len(depths), 'layer_i': [0] * len(depths), 'pair_i': [0] * len(depths)})
    fit_df = fit_exponential_decays(df)
    row = fit_df.iloc[0]
    assert row['a'] == pytest.approx(a_true, abs=0.001)
    assert row['layer_fid'] == pytest.approx(fid_true, abs=0.001)
    std_val = np.asarray(row['layer_fid_std']).reshape(-1)
    assert std_val.size >= 1
    assert np.all(std_val >= np.sqrt(0.0001) - 1e-12)

# === Segment 7 ===
import numpy as np
import pandas as pd
import pytest
import cirq
from cirq.experiments.xeb_fitting import benchmark_2q_xeb_fidelities, characterize_phased_fsim_parameters_with_xeb, characterize_phased_fsim_parameters_with_xeb_by_pair, XEBPhasedFSimCharacterizationOptions, SqrtISwapXEBOptions, parameterize_circuit, XEBCharacterizationResult, phased_fsim_angles_from_gate, THETA_SYMBOL, ZETA_SYMBOL, CHI_SYMBOL, GAMMA_SYMBOL, PHI_SYMBOL

def _make_xeb_data(seed: int=42, n_circuits: int=4, depths=(1, 2, 3)):
    """Build a small deterministic sampled_df + parameterized circuits for XEB fitting."""
    rng = np.random.default_rng(seed)
    q0, q1 = cirq.LineQubit.range(2)
    gate = cirq.PhasedFSimGate(theta=0.1, zeta=0.2, chi=0.3, gamma=0.4, phi=0.5)
    circuits = []
    for _ in range(n_circuits):
        c = cirq.Circuit([gate.on(q0, q1) for _ in range(max(depths))])
        circuits.append(c)
    rows = []
    for depth in depths:
        for ci in range(n_circuits):
            p = rng.random(4)
            p = p / p.sum()
            rows.append({'cycle_depth': depth, 'circuit_i': ci, 'pair': (q0, q1), 'sampled_probs': p})
    df = pd.DataFrame(rows)
    df = df.set_index(['cycle_depth', 'circuit_i'])
    return (df, circuits)

def test_qsc_noobs_r2_benchmark_2q_xeb_fidelities_invalid_cycle_depths_s7_1():
    """Boundary contract: empty or unavailable cycle_depths raise ValueError."""
    df, circuits = _make_xeb_data(seed=11, n_circuits=2, depths=(1, 2))
    with pytest.raises(ValueError):
        benchmark_2q_xeb_fidelities(sampled_df=df, circuits=circuits, cycle_depths=[])
    with pytest.raises(ValueError):
        benchmark_2q_xeb_fidelities(sampled_df=df, circuits=circuits, cycle_depths=[99])
