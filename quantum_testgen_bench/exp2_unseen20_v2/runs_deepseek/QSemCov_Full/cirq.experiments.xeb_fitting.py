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

def _make_sampled_df_for_characterization():
    """Build a small sampled_df with a single pair and a few cycle depths."""
    rng = np.random.default_rng(42)
    rows = []
    for cycle_depth in (1, 2, 3):
        for _ in range(4):
            pure = rng.random(4)
            pure = pure / pure.sum()
            sampled = rng.random(4)
            sampled = sampled / sampled.sum()
            rows.append({'cycle_depth': cycle_depth, 'pair': ('q0', 'q1'), 'pure_probs': pure, 'sampled_probs': sampled})
    df = pd.DataFrame(rows)
    df = df.set_index(['cycle_depth', 'pair'])
    return df

def test_qsc_r1_try_defaults_from_unitary_all_keys_s5_1():
    """Exercise every key returned by _try_defaults_from_unitary and assert exact values."""
    theta = 0.37
    zeta = 0.21
    chi = -0.13
    gamma = 0.09
    phi = -0.27
    gate = cirq.PhasedFSimGate(theta=theta, zeta=zeta, chi=chi, gamma=gamma, phi=phi)
    result = _try_defaults_from_unitary(gate)
    assert result is not None
    for k in ('theta_default', 'phi_default', 'gamma_default', 'zeta_default', 'chi_default'):
        assert k in result
    np.testing.assert_allclose(result['theta_default'], theta, atol=1e-06)
    np.testing.assert_allclose(result['zeta_default'], zeta, atol=1e-06)
    np.testing.assert_allclose(result['chi_default'], chi, atol=1e-06)
    np.testing.assert_allclose(result['gamma_default'], gamma, atol=1e-06)
    np.testing.assert_allclose(result['phi_default'], phi, atol=1e-06)
    u_ref = cirq.unitary(gate)
    u_rec = cirq.unitary(cirq.PhasedFSimGate(theta=result['theta_default'], zeta=result['zeta_default'], chi=result['chi_default'], gamma=result['gamma_default'], phi=result['phi_default']))
    np.testing.assert_allclose(u_rec, u_ref, atol=1e-06)

def test_qsc_r1_try_defaults_from_unitary_returns_none_for_unknown_s5_2():
    """A gate with no unitary (or non-PhasedFSim unitary) returns None."""

    class WeirdGate(cirq.Gate):

        def num_qubits(self):
            return 2

        def _unitary_(self):
            return None
    assert _try_defaults_from_unitary(WeirdGate()) is None

def test_qsc_r1_phased_fsim_angles_from_gate_sqrt_iswap_s5_3():
    """SQRT_ISWAP path: theta_default = -pi/4, all others 0."""
    res = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP)
    assert set(res.keys()) == {'theta_default', 'zeta_default', 'chi_default', 'gamma_default', 'phi_default'}
    np.testing.assert_allclose(res['theta_default'], -np.pi / 4, atol=1e-12)
    for k in ('zeta_default', 'chi_default', 'gamma_default', 'phi_default'):
        assert res[k] == 0.0

def test_qsc_r1_phased_fsim_angles_from_gate_sqrt_iswap_inv_s5_4():
    res = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP_INV)
    np.testing.assert_allclose(res['theta_default'], np.pi / 4, atol=1e-12)
    for k in ('zeta_default', 'chi_default', 'gamma_default', 'phi_default'):
        assert res[k] == 0.0

def test_qsc_r1_phased_fsim_angles_from_gate_fsim_s5_5():
    """FSimGate path: theta and phi set, others 0."""
    g = cirq.FSimGate(theta=0.31, phi=0.17)
    res = phased_fsim_angles_from_gate(g)
    np.testing.assert_allclose(res['theta_default'], 0.31, atol=1e-12)
    np.testing.assert_allclose(res['phi_default'], 0.17, atol=1e-12)
    for k in ('zeta_default', 'chi_default', 'gamma_default'):
        assert res[k] == 0.0

def test_qsc_r1_phased_fsim_angles_from_gate_phased_fsim_all_keys_s5_6():
    """PhasedFSimGate path: all five keys must be read and match exactly."""
    theta, zeta, chi, gamma, phi = (0.37, 0.21, -0.13, 0.09, -0.27)
    g = cirq.PhasedFSimGate(theta=theta, zeta=zeta, chi=chi, gamma=gamma, phi=phi)
    res = phased_fsim_angles_from_gate(g)
    assert set(res.keys()) == {'theta_default', 'zeta_default', 'chi_default', 'gamma_default', 'phi_default'}
    np.testing.assert_allclose(res['theta_default'], theta, atol=1e-12)
    np.testing.assert_allclose(res['zeta_default'], zeta, atol=1e-12)
    np.testing.assert_allclose(res['chi_default'], chi, atol=1e-12)
    np.testing.assert_allclose(res['gamma_default'], gamma, atol=1e-12)
    np.testing.assert_allclose(res['phi_default'], phi, atol=1e-12)

def test_qsc_r1_phased_fsim_angles_from_gate_unknown_raises_s5_7():

    class WeirdGate(cirq.Gate):

        def num_qubits(self):
            return 2

        def _unitary_(self):
            return None
    with pytest.raises(ValueError, match='Unknown default angles'):
        phased_fsim_angles_from_gate(WeirdGate())

def test_qsc_r1_fit_exponential_decays_no_variance_column_s5_8():
    """When fidelity_variance is absent, layer_fid_std = |layer_fid_std| from fit."""
    cycle_depths = np.array([1, 2, 3, 4, 5])
    fidelities = 0.9 * 0.85 ** cycle_depths
    df = pd.DataFrame({'pair': ['q0_q1'] * len(cycle_depths), 'cycle_depth': cycle_depths, 'fidelity': fidelities})
    result = fit_exponential_decays(df)
    row = result.loc['q0_q1']
    assert row['layer_fid_std'] >= 0
    np.testing.assert_allclose(row['layer_fid'], 0.85, rtol=0.01, atol=0.01)

def test_qsc_r1_exponential_decay_exact_s5_9():
    cycle_depths = np.array([0, 1, 2, 3])
    a = 0.8
    layer_fid = 0.9
    out = exponential_decay(cycle_depths, a, layer_fid)
    expected = a * layer_fid ** cycle_depths
    np.testing.assert_allclose(out, expected, rtol=1e-12)

def test_qsc_r1_options_iter_angles_all_five_s5_10():
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=True, characterize_gamma=True, characterize_phi=True, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    angles = list(opts._iter_angles())
    assert len(angles) == 5
    names = [sym.name for _, _, sym in angles]
    assert names == ['theta', 'zeta', 'chi', 'gamma', 'phi']
    defaults = [d for _, d, _ in angles]
    np.testing.assert_allclose(defaults, [0.1, 0.2, 0.3, 0.4, 0.5], atol=1e-12)

def test_qsc_r1_options_iter_angles_for_characterization_filters_s5_11():
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=True, characterize_gamma=False, characterize_phi=True, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    angles = list(opts._iter_angles_for_characterization())
    names = [sym.name for _, sym in angles]
    assert names == ['theta', 'chi', 'phi']
    defaults = [d for d, _ in angles]
    np.testing.assert_allclose(defaults, [0.1, 0.3, 0.5], atol=1e-12)

def test_qsc_r1_options_get_initial_simplex_and_names_exact_s5_12():
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=True, characterize_gamma=True, characterize_phi=True, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    simplex, names = opts.get_initial_simplex_and_names(initial_simplex_step_size=0.1)
    assert names == ['theta', 'zeta', 'chi', 'gamma', 'phi']
    assert simplex.shape == (6, 5)
    np.testing.assert_allclose(simplex[0], [0.1, 0.2, 0.3, 0.4, 0.5], atol=1e-12)
    for i in range(5):
        expected = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
        expected[i] += 0.1
        np.testing.assert_allclose(simplex[i + 1], expected, atol=1e-12)

def test_qsc_r1_options_get_initial_simplex_missing_default_raises_s5_13():
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=False, characterize_gamma=False, characterize_phi=False, theta_default=None)
    with pytest.raises(ValueError, match='theta_default was not set'):
        opts.get_initial_simplex_and_names()

def test_qsc_r1_options_get_parameterized_gate_symbols_s5_14():
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=True, characterize_gamma=False, characterize_phi=True, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    gate = opts.get_parameterized_gate()
    assert isinstance(gate, cirq.PhasedFSimGate)
    assert gate.theta == THETA_SYMBOL
    assert gate.zeta == 0.2
    assert gate.chi == CHI_SYMBOL
    assert gate.gamma == 0.4
    assert gate.phi == PHI_SYMBOL

def test_qsc_r1_options_defaults_set_semantics_s5_15():
    opts_none = XEBPhasedFSimCharacterizationOptions()
    assert opts_none.defaults_set() is False
    opts_all = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    assert opts_all.defaults_set() is True
    opts_partial = XEBPhasedFSimCharacterizationOptions(theta_default=0.1)
    with pytest.raises(ValueError, match='Some angles are set'):
        opts_partial.defaults_set()

def test_qsc_r1_options_with_defaults_from_gate_s5_16():
    opts = XEBPhasedFSimCharacterizationOptions()
    gate = cirq.PhasedFSimGate(theta=0.11, zeta=0.22, chi=0.33, gamma=0.44, phi=0.55)
    new_opts = opts.with_defaults_from_gate(gate)
    np.testing.assert_allclose(new_opts.theta_default, 0.11, atol=1e-12)
    np.testing.assert_allclose(new_opts.zeta_default, 0.22, atol=1e-12)
    np.testing.assert_allclose(new_opts.chi_default, 0.33, atol=1e-12)
    np.testing.assert_allclose(new_opts.gamma_default, 0.44, atol=1e-12)
    np.testing.assert_allclose(new_opts.phi_default, 0.55, atol=1e-12)

def test_qsc_r1_sqrt_iswap_options_defaults_s5_17():
    opts = SqrtISwapXEBOptions()
    np.testing.assert_allclose(opts.theta_default, -np.pi / 4, atol=1e-12)
    assert opts.zeta_default == 0.0
    assert opts.chi_default == 0.0
    assert opts.gamma_default == 0.0
    assert opts.phi_default == 0.0

def test_qsc_r1_parameterize_circuit_replaces_gates_s5_18():
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.PhasedFSimGate(theta=0.1, phi=0.2).on(q0, q1), cirq.X(q0))
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.0, zeta_default=0.0, chi_default=0.0, gamma_default=0.0, phi_default=0.0)
    new_circuit = parameterize_circuit(circuit, opts)
    ops_list = list(new_circuit.all_operations())
    phased_ops = [op for op in ops_list if isinstance(op.gate, cirq.PhasedFSimGate)]
    assert len(phased_ops) == 1
    assert phased_ops[0].gate.theta == THETA_SYMBOL
    x_ops = [op for op in ops_list if isinstance(op.gate, cirq.XPowGate)]
    assert len(x_ops) == 1

def test_qsc_r1_parameterize_circuit_with_target_gatefamily_s5_19():
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.PhasedFSimGate(theta=0.1, phi=0.2).on(q0, q1), cirq.ISwapPowGate(exponent=0.5).on(q0, q1))
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.0, zeta_default=0.0, chi_default=0.0, gamma_default=0.0, phi_default=0.0)
    gf = cirq.GateFamily(cirq.ISwapPowGate)
    new_circuit = parameterize_circuit(circuit, opts, target_gatefamily=gf)
    ops_list = list(new_circuit.all_operations())
    phased_ops = [op for op in ops_list if isinstance(op.gate, cirq.PhasedFSimGate)]
    assert len(phased_ops) == 2

def test_qsc_r1_benchmark_2q_xeb_fidelities_empty_cycle_depths_raises_s5_20():
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.PhasedFSimGate(theta=0.1, phi=0.2).on(q0, q1))
    rng = np.random.default_rng(42)
    pure = rng.random(4)
    pure = pure / pure.sum()
    sampled = rng.random(4)
    sampled = sampled / sampled.sum()
    df = pd.DataFrame([{'cycle_depth': 1, 'pair': ('q0', 'q1'), 'pure_probs': pure, 'sampled_probs': sampled}]).set_index(['cycle_depth', 'pair'])
    with pytest.raises(ValueError, match='non-empty'):
        benchmark_2q_xeb_fidelities(df, [circuit], cycle_depths=[])

def test_qsc_r1_benchmark_2q_xeb_fidelities_unknown_cycle_depth_raises_s5_21():
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.PhasedFSimGate(theta=0.1, phi=0.2).on(q0, q1))
    rng = np.random.default_rng(42)
    pure = rng.random(4)
    pure = pure / pure.sum()
    sampled = rng.random(4)
    sampled = sampled / sampled.sum()
    df = pd.DataFrame([{'cycle_depth': 1, 'pair': ('q0', 'q1'), 'pure_probs': pure, 'sampled_probs': sampled}]).set_index(['cycle_depth', 'pair'])
    with pytest.raises(ValueError, match='not available'):
        benchmark_2q_xeb_fidelities(df, [circuit], cycle_depths=[1, 99])

def test_qsc_r1_fit_exponential_decay_insufficient_positives_s5_22():
    from cirq.experiments.xeb_fitting import _fit_exponential_decay
    cycle_depths = np.array([1, 2, 3])
    fidelities = np.array([0.0, 0.0, 0.5])
    a, layer_fid, a_std, layer_fid_std = _fit_exponential_decay(cycle_depths, fidelities)
    assert a == 0
    assert layer_fid == 0
    assert a_std == np.inf
    assert layer_fid_std == np.inf

def test_qsc_r1_fit_exponential_decay_exact_recovery_s5_23():
    from cirq.experiments.xeb_fitting import _fit_exponential_decay
    cycle_depths = np.array([1, 2, 3, 4, 5, 6])
    a_true = 0.9
    layer_fid_true = 0.85
    fidelities = a_true * layer_fid_true ** cycle_depths
    a, layer_fid, a_std, layer_fid_std = _fit_exponential_decay(cycle_depths, fidelities)
    np.testing.assert_allclose(a, a_true, rtol=0.001, atol=0.001)
    np.testing.assert_allclose(layer_fid, layer_fid_true, rtol=0.001, atol=0.001)
    assert a_std >= 0
    assert layer_fid_std >= 0

def test_qsc_r1_xeb_characterization_result_dataclass_s5_24():
    df = pd.DataFrame({'a': [1, 2]})
    res = XEBCharacterizationResult(optimization_results={('q0', 'q1'): None}, final_params={('q0', 'q1'): {'theta': 0.1}}, fidelities_df=df)
    assert res.final_params['q0', 'q1']['theta'] == 0.1
    assert res.fidelities_df is df
    with pytest.raises(Exception):
        res.final_params = {}

def test_qsc_r1_symbols_are_sympy_s5_25():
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

# === Segment 6 ===
import numpy as np
import pandas as pd
import pytest
import sympy
import cirq
from cirq.experiments.xeb_fitting import benchmark_2q_xeb_fidelities, phased_fsim_angles_from_gate, XEBPhasedFSimCharacterizationOptions, SqrtISwapXEBOptions, parameterize_circuit, XEBCharacterizationResult, characterize_phased_fsim_parameters_with_xeb, characterize_phased_fsim_parameters_with_xeb_by_pair, exponential_decay, fit_exponential_decays, before_and_after_characterization, THETA_SYMBOL, ZETA_SYMBOL, CHI_SYMBOL, GAMMA_SYMBOL, PHI_SYMBOL
from cirq.experiments.xeb_fitting import _try_defaults_from_unitary

def _make_sampled_df_s6(circuits, cycle_depths, rng):
    """Build a sampled_df with pure_probs and sampled_probs for testing."""
    records = []
    for cycle_depth in cycle_depths:
        for i, circuit in enumerate(circuits):
            pure = rng.dirichlet(np.ones(4))
            sampled = rng.multinomial(1000, pure) / 1000.0
            records.append({'cycle_depth': cycle_depth, 'circuit_i': i, 'pure_probs': pure, 'sampled_probs': sampled})
    df = pd.DataFrame(records)
    df = df.set_index(['cycle_depth', 'circuit_i'])
    return df

def _make_characterization_inputs(seed=42):
    """Build sampled_df, parameterized_circuits, cycle_depths for characterization."""
    rng = np.random.default_rng(seed)
    q0, q1 = cirq.LineQubit.range(2)
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.0, zeta_default=0.0, chi_default=0.0, gamma_default=0.0, phi_default=0.0)
    base_circuit = cirq.Circuit([cirq.Moment(cirq.SQRT_ISWAP.on(q0, q1))])
    parameterized_circuits = [parameterize_circuit(base_circuit, opts)]
    cycle_depths = [1, 2]
    records = []
    for cycle_depth in cycle_depths:
        for i, circuit in enumerate(parameterized_circuits):
            pure = rng.dirichlet(np.ones(4))
            sampled = rng.multinomial(1000, pure) / 1000.0
            records.append({'cycle_depth': cycle_depth, 'circuit_i': i, 'pair': 'q0q1', 'pure_probs': pure, 'sampled_probs': sampled})
    df = pd.DataFrame(records).set_index(['cycle_depth', 'circuit_i'])
    return (df, parameterized_circuits, cycle_depths, opts)

def test_qsc_r2_try_defaults_from_unitary_all_five_keys_s6_1():
    """Exercise _try_defaults_from_unitary and assert all 5 keys with exact values."""
    theta = 0.37
    zeta = 0.21
    chi = -0.13
    gamma = 0.09
    phi = 0.44
    gate = cirq.PhasedFSimGate(theta=theta, zeta=zeta, chi=chi, gamma=gamma, phi=phi)
    result = _try_defaults_from_unitary(gate)
    assert result is not None
    assert set(result.keys()) == {'theta_default', 'phi_default', 'gamma_default', 'zeta_default', 'chi_default'}
    recovered = cirq.PhasedFSimGate(theta=result['theta_default'], zeta=result['zeta_default'], chi=result['chi_default'], gamma=result['gamma_default'], phi=result['phi_default'])
    np.testing.assert_allclose(cirq.unitary(recovered), cirq.unitary(gate), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(result['gamma_default'], gamma, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(result['phi_default'], phi, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(result['zeta_default'], zeta, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(result['chi_default'], chi, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(result['theta_default'], theta, rtol=1e-06, atol=1e-07)

def test_qsc_r2_try_defaults_from_unitary_returns_none_for_unknown_s6_2():
    """A gate whose unitary is not a PhasedFSimGate returns None."""

    class WeirdGate(cirq.Gate):

        def num_qubits(self):
            return 2

        def _unitary_(self):
            return np.eye(4, dtype=complex)

    class NonPhasedGate(cirq.Gate):

        def num_qubits(self):
            return 2

        def _unitary_(self):
            return cirq.unitary(cirq.CNOT)
    assert _try_defaults_from_unitary(NonPhasedGate()) is None

def test_qsc_r2_phased_fsim_angles_from_gate_all_five_keys_phased_fsim_s6_3():
    """L251: PhasedFSimGate branch returns all 5 keys with exact values."""
    theta, zeta, chi, gamma, phi = (0.37, 0.21, -0.13, 0.09, 0.44)
    gate = cirq.PhasedFSimGate(theta=theta, zeta=zeta, chi=chi, gamma=gamma, phi=phi)
    result = phased_fsim_angles_from_gate(gate)
    assert set(result.keys()) == {'theta_default', 'zeta_default', 'chi_default', 'gamma_default', 'phi_default'}
    assert result['theta_default'] == theta
    assert result['zeta_default'] == zeta
    assert result['chi_default'] == chi
    assert result['gamma_default'] == gamma
    assert result['phi_default'] == phi

def test_qsc_r2_phased_fsim_angles_from_gate_defaults_all_five_keys_s6_4():
    """L233: default dict has all 5 keys set to 0.0 for SQRT_ISWAP."""
    result = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP)
    assert set(result.keys()) == {'theta_default', 'zeta_default', 'chi_default', 'gamma_default', 'phi_default'}
    assert result['theta_default'] == -np.pi / 4
    assert result['zeta_default'] == 0.0
    assert result['chi_default'] == 0.0
    assert result['gamma_default'] == 0.0
    assert result['phi_default'] == 0.0

def test_qsc_r2_phased_fsim_angles_from_gate_sqrt_iswap_inv_s6_5():
    result = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP_INV)
    assert result['theta_default'] == np.pi / 4
    assert result['zeta_default'] == 0.0
    assert result['chi_default'] == 0.0
    assert result['gamma_default'] == 0.0
    assert result['phi_default'] == 0.0

def test_qsc_r2_phased_fsim_angles_from_gate_fsim_s6_6():
    gate = cirq.FSimGate(theta=0.5, phi=0.25)
    result = phased_fsim_angles_from_gate(gate)
    assert result['theta_default'] == 0.5
    assert result['phi_default'] == 0.25
    assert result['zeta_default'] == 0.0
    assert result['chi_default'] == 0.0
    assert result['gamma_default'] == 0.0

def test_qsc_r2_phased_fsim_angles_from_gate_unknown_raises_s6_7():

    class WeirdGate(cirq.Gate):

        def num_qubits(self):
            return 2

        def _unitary_(self):
            return cirq.unitary(cirq.CNOT)
    with pytest.raises(ValueError, match='Unknown default angles'):
        phased_fsim_angles_from_gate(WeirdGate())

def test_qsc_r2_phased_fsim_angles_from_gate_from_unitary_path_s6_8():
    """Exercise the from_unitary path (L260-262) with a PhasedFSimGate-like unitary."""
    theta, zeta, chi, gamma, phi = (0.37, 0.21, -0.13, 0.09, 0.44)
    ref = cirq.PhasedFSimGate(theta=theta, zeta=zeta, chi=chi, gamma=gamma, phi=phi)
    u = cirq.unitary(ref)

    class UnitaryGate(cirq.Gate):

        def num_qubits(self):
            return 2

        def _unitary_(self):
            return u
    result = phased_fsim_angles_from_gate(UnitaryGate())
    assert set(result.keys()) == {'theta_default', 'phi_default', 'gamma_default', 'zeta_default', 'chi_default'}
    recovered = cirq.PhasedFSimGate(theta=result['theta_default'], zeta=result['zeta_default'], chi=result['chi_default'], gamma=result['gamma_default'], phi=result['phi_default'])
    np.testing.assert_allclose(cirq.unitary(recovered), u, rtol=1e-06, atol=1e-07)

def test_qsc_r2_options_iter_angles_all_five_s6_9():
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    angles = list(opts._iter_angles())
    assert len(angles) == 5
    names = [sym.name for _, _, sym in angles]
    assert names == ['theta', 'zeta', 'chi', 'gamma', 'phi']
    defaults = [d for _, d, _ in angles]
    assert defaults == [0.1, 0.2, 0.3, 0.4, 0.5]

def test_qsc_r2_options_iter_angles_for_characterization_filters_s6_10():
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=True, characterize_gamma=False, characterize_phi=True, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    angles = list(opts._iter_angles_for_characterization())
    names = [sym.name for _, sym in angles]
    assert names == ['theta', 'chi', 'phi']
    defaults = [d for d, _ in angles]
    assert defaults == [0.1, 0.3, 0.5]

def test_qsc_r2_options_get_initial_simplex_and_names_exact_s6_11():
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    simplex, names = opts.get_initial_simplex_and_names(initial_simplex_step_size=0.1)
    assert names == ['theta', 'zeta', 'chi', 'gamma', 'phi']
    assert simplex.shape == (6, 5)
    np.testing.assert_allclose(simplex[0], [0.1, 0.2, 0.3, 0.4, 0.5])
    for i in range(5):
        expected = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
        expected[i] += 0.1
        np.testing.assert_allclose(simplex[i + 1], expected)

def test_qsc_r2_options_get_initial_simplex_missing_default_raises_s6_12():
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=None, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    with pytest.raises(ValueError, match='zeta_default was not set'):
        opts.get_initial_simplex_and_names()

def test_qsc_r2_options_get_parameterized_gate_symbols_s6_13():
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=True, characterize_gamma=False, characterize_phi=True, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    gate = opts.get_parameterized_gate()
    assert isinstance(gate, cirq.PhasedFSimGate)
    assert gate.theta == THETA_SYMBOL
    assert gate.zeta == 0.2
    assert gate.chi == CHI_SYMBOL
    assert gate.gamma == 0.4
    assert gate.phi == PHI_SYMBOL

def test_qsc_r2_options_defaults_set_partial_raises_s6_14():
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=None, chi_default=None, gamma_default=None, phi_default=None)
    with pytest.raises(ValueError, match='Some angles are set'):
        opts.defaults_set()

def test_qsc_r2_options_defaults_set_all_true_s6_15():
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    assert opts.defaults_set() is True

def test_qsc_r2_options_defaults_set_none_false_s6_16():
    opts = XEBPhasedFSimCharacterizationOptions()
    assert opts.defaults_set() is False

def test_qsc_r2_options_with_defaults_from_gate_phased_fsim_s6_17():
    opts = XEBPhasedFSimCharacterizationOptions()
    gate = cirq.PhasedFSimGate(theta=0.37, zeta=0.21, chi=-0.13, gamma=0.09, phi=0.44)
    new_opts = opts.with_defaults_from_gate(gate)
    assert new_opts.theta_default == 0.37
    assert new_opts.zeta_default == 0.21
    assert new_opts.chi_default == -0.13
    assert new_opts.gamma_default == 0.09
    assert new_opts.phi_default == 0.44

def test_qsc_r2_sqrt_iswap_options_defaults_s6_18():
    opts = SqrtISwapXEBOptions()
    assert opts.theta_default == -np.pi / 4
    assert opts.zeta_default == 0.0
    assert opts.chi_default == 0.0
    assert opts.gamma_default == 0.0
    assert opts.phi_default == 0.0

def test_qsc_r2_options_should_parameterize_s6_19():
    assert XEBPhasedFSimCharacterizationOptions.should_parameterize(cirq.PhasedFSimGate(theta=0.1).on(*cirq.LineQubit.range(2)))
    assert XEBPhasedFSimCharacterizationOptions.should_parameterize(cirq.ISWAP.on(*cirq.LineQubit.range(2)))
    assert XEBPhasedFSimCharacterizationOptions.should_parameterize(cirq.FSimGate(theta=0.1, phi=0.2).on(*cirq.LineQubit.range(2)))
    assert not XEBPhasedFSimCharacterizationOptions.should_parameterize(cirq.X.on(cirq.LineQubit(0)))

def test_qsc_r2_exponential_decay_exact_values_s6_20():
    cycle_depths = np.array([0, 1, 2, 3, 4])
    a = 0.9
    layer_fid = 0.95
    result = exponential_decay(cycle_depths, a, layer_fid)
    expected = a * layer_fid ** cycle_depths
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-14)
    assert result[0] == a

def test_qsc_r2_fit_exponential_decays_with_layer_i_s6_21():
    """Exercise the layer_i groupby branch (L707-708)."""
    cycle_depths = np.array([0, 1, 2, 3, 4])
    a_true = 0.9
    layer_fid_true = 0.85
    fidelities = a_true * layer_fid_true ** cycle_depths
    df = pd.DataFrame({'layer_i': [0] * len(cycle_depths), 'pair_i': [0] * len(cycle_depths), 'pair': ['q0q1'] * len(cycle_depths), 'cycle_depth': cycle_depths, 'fidelity': fidelities})
    result = fit_exponential_decays(df)
    assert len(result) == 1
    row = result.iloc[0]
    np.testing.assert_allclose(row['a'], a_true, rtol=0.01, atol=0.01)
    np.testing.assert_allclose(row['layer_fid'], layer_fid_true, rtol=0.01, atol=0.01)

def test_qsc_r2_fit_exponential_decays_insufficient_positives_s6_22():
    """When <=1 positive fidelity, returns 0,0,inf,inf."""
    df = pd.DataFrame({'pair': ['q0q1'] * 3, 'cycle_depth': [0, 1, 2], 'fidelity': [0.0, 0.0, 0.0]})
    result = fit_exponential_decays(df)
    row = result.loc['q0q1']
    assert row['a'] == 0
    assert row['layer_fid'] == 0
    assert row['a_std'] == np.inf
    assert row['layer_fid_std'] == np.inf

def test_qsc_r2_benchmark_2q_xeb_fidelities_empty_cycle_depths_raises_s6_23():
    rng = np.random.default_rng(42)
    q0, q1 = cirq.LineQubit.range(2)
    circuits = [cirq.Circuit([cirq.Moment(cirq.SQRT_ISWAP.on(q0, q1))])]
    sampled_df = _make_sampled_df_s6(circuits, [1, 2], rng)
    with pytest.raises(ValueError, match='non-empty'):
        benchmark_2q_xeb_fidelities(sampled_df, circuits, cycle_depths=[])

def test_qsc_r2_benchmark_2q_xeb_fidelities_missing_cycle_depths_raises_s6_24():
    rng = np.random.default_rng(42)
    q0, q1 = cirq.LineQubit.range(2)
    circuits = [cirq.Circuit([cirq.Moment(cirq.SQRT_ISWAP.on(q0, q1))])]
    sampled_df = _make_sampled_df_s6(circuits, [1, 2], rng)
    with pytest.raises(ValueError, match='not available'):
        benchmark_2q_xeb_fidelities(sampled_df, circuits, cycle_depths=[1, 2, 99])

# === Segment 7 ===
import numpy as np
import pandas as pd
import pytest
import sympy
import cirq
from cirq.experiments.xeb_fitting import benchmark_2q_xeb_fidelities, phased_fsim_angles_from_gate, XEBPhasedFSimCharacterizationOptions, SqrtISwapXEBOptions, parameterize_circuit, XEBCharacterizationResult, characterize_phased_fsim_parameters_with_xeb, characterize_phased_fsim_parameters_with_xeb_by_pair, exponential_decay, fit_exponential_decays, before_and_after_characterization, THETA_SYMBOL, ZETA_SYMBOL, CHI_SYMBOL, GAMMA_SYMBOL, PHI_SYMBOL
from cirq.experiments.xeb_fitting import _try_defaults_from_unitary

def _make_sampled_df_s7(circuits, cycle_depths, rng):
    records = []
    for cycle_depth in cycle_depths:
        for i, circuit in enumerate(circuits):
            pure = rng.dirichlet(np.ones(4))
            sampled = rng.multinomial(1000, pure) / 1000.0
            records.append({'cycle_depth': cycle_depth, 'circuit_i': i, 'pure_probs': pure, 'sampled_probs': sampled})
    df = pd.DataFrame(records)
    df = df.set_index(['cycle_depth', 'circuit_i'])
    return df

def _make_characterization_inputs_s7(seed=42):
    rng = np.random.default_rng(seed)
    q0, q1 = cirq.LineQubit.range(2)
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.0, zeta_default=0.0, chi_default=0.0, gamma_default=0.0, phi_default=0.0)
    base_circuit = cirq.Circuit([cirq.Moment(cirq.SQRT_ISWAP.on(q0, q1))])
    parameterized_circuits = [parameterize_circuit(base_circuit, opts)]
    cycle_depths = [1, 2]
    records = []
    for cycle_depth in cycle_depths:
        for i, circuit in enumerate(parameterized_circuits):
            pure = rng.dirichlet(np.ones(4))
            sampled = rng.multinomial(1000, pure) / 1000.0
            records.append({'cycle_depth': cycle_depth, 'circuit_i': i, 'pair': 'q0q1', 'pure_probs': pure, 'sampled_probs': sampled})
    df = pd.DataFrame(records).set_index(['cycle_depth', 'circuit_i'])
    return (df, parameterized_circuits, cycle_depths, opts)

def test_qsc_r2_fit_exponential_decays_per_pair_all_keys_s7_1():
    """L697: exercise _per_pair and assert all 6 record keys."""
    rng = np.random.default_rng(42)
    cycle_depths = np.array([0, 1, 2, 3, 4, 5])
    a_true = 0.95
    layer_fid_true = 0.9
    fidelities = a_true * layer_fid_true ** cycle_depths
    fidelities = fidelities + rng.normal(scale=0.0001, size=len(cycle_depths))
    df = pd.DataFrame({'pair': ['q0q1'] * len(cycle_depths), 'cycle_depth': cycle_depths, 'fidelity': fidelities, 'fidelity_variance': np.full(len(cycle_depths), 1e-06)})
    result = fit_exponential_decays(df)
    assert 'q0q1' in result.index
    row = result.loc['q0q1']
    for key in ['a', 'layer_fid', 'cycle_depths', 'fidelities', 'a_std', 'layer_fid_std']:
        assert key in row.index, f'missing key {key}'
    np.testing.assert_allclose(row['a'], a_true, rtol=0.01, atol=0.01)
    np.testing.assert_allclose(row['layer_fid'], layer_fid_true, rtol=0.01, atol=0.01)
    np.testing.assert_array_equal(row['cycle_depths'], cycle_depths)
    np.testing.assert_allclose(row['fidelities'], fidelities, rtol=1e-12)
    a_std = np.asarray(row['a_std'])
    layer_fid_std = np.asarray(row['layer_fid_std'])
    assert np.all(a_std >= 0)
    assert np.all(layer_fid_std >= 0)

def test_qsc_r2_phased_fsim_angles_from_gate_all_keys_s7_2():
    """L233/L251: exercise all 5 keys of phased_fsim_angles_from_gate with exact values."""
    theta = 0.3
    zeta = 0.4
    chi = 0.5
    gamma = 0.6
    phi = 0.7
    gate = cirq.PhasedFSimGate(theta=theta, zeta=zeta, chi=chi, gamma=gamma, phi=phi)
    angles = phased_fsim_angles_from_gate(gate)
    for key in ['theta_default', 'zeta_default', 'chi_default', 'gamma_default', 'phi_default']:
        assert key in angles, f'missing key {key}'
    np.testing.assert_allclose(angles['theta_default'], theta, atol=1e-06)
    np.testing.assert_allclose(angles['zeta_default'], zeta, atol=1e-06)
    np.testing.assert_allclose(angles['chi_default'], chi, atol=1e-06)
    np.testing.assert_allclose(angles['gamma_default'], gamma, atol=1e-06)
    np.testing.assert_allclose(angles['phi_default'], phi, atol=1e-06)
