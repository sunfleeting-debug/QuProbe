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

def _make_sampled_df_s5(circuits, cycle_depths, seed=42):
    """Build a minimal sampled_df for benchmark_2q_xeb_fidelities."""
    rng = np.random.default_rng(seed)
    rows = []
    for cd in cycle_depths:
        pure = rng.random(4)
        pure /= pure.sum()
        sampled = rng.random(4)
        sampled /= sampled.sum()
        rows.append({'cycle_depth': cd, 'pure_probs': pure, 'sampled_probs': sampled})
    df = pd.DataFrame(rows).set_index('cycle_depth')
    return df

def test_qsc_r1_try_defaults_from_unitary_all_five_keys_s5_1():
    """Exercise every key returned by _try_defaults_from_unitary (L220)."""
    theta = 0.37
    zeta = 0.21
    chi = -0.13
    gamma = 0.09
    phi = -0.27
    gate = cirq.PhasedFSimGate(theta=theta, zeta=zeta, chi=chi, gamma=gamma, phi=phi)
    result = _try_defaults_from_unitary(gate)
    assert result is not None
    assert set(result.keys()) == {'theta_default', 'phi_default', 'gamma_default', 'zeta_default', 'chi_default'}
    u_ref = cirq.unitary(gate)
    u_rec = cirq.unitary(cirq.PhasedFSimGate(theta=result['theta_default'], zeta=result['zeta_default'], chi=result['chi_default'], gamma=result['gamma_default'], phi=result['phi_default']))
    np.testing.assert_allclose(u_rec, u_ref, rtol=1e-06, atol=1e-07)

    def _wrap(x):
        return (x + np.pi) % (2 * np.pi) - np.pi
    assert np.isclose(_wrap(result['theta_default']), _wrap(theta), atol=1e-06)
    assert np.isclose(_wrap(result['zeta_default']), _wrap(zeta), atol=1e-06)
    assert np.isclose(_wrap(result['chi_default']), _wrap(chi), atol=1e-06)
    assert np.isclose(_wrap(result['gamma_default']), _wrap(gamma), atol=1e-06)
    assert np.isclose(_wrap(result['phi_default']), _wrap(phi), atol=1e-06)

def test_qsc_r1_try_defaults_from_unitary_returns_none_for_unknown_s5_2():
    """A gate whose unitary is not a PhasedFSimGate returns None."""
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph

    class _WeirdGate(cirq.Gate):

        def _num_qubits_(self):
            return 2

        def _unitary_(self):
            return U
    assert _try_defaults_from_unitary(_WeirdGate()) is None

def test_qsc_r1_phased_fsim_angles_from_gate_phased_fsim_all_keys_s5_3():
    """Exercise all 5 keys via the PhasedFSimGate branch (L251)."""
    theta = 0.41
    zeta = -0.22
    chi = 0.17
    gamma = -0.11
    phi = 0.29
    gate = cirq.PhasedFSimGate(theta=theta, zeta=zeta, chi=chi, gamma=gamma, phi=phi)
    d = phased_fsim_angles_from_gate(gate)
    assert set(d.keys()) == {'theta_default', 'zeta_default', 'chi_default', 'gamma_default', 'phi_default'}
    assert d['theta_default'] == theta
    assert d['zeta_default'] == zeta
    assert d['chi_default'] == chi
    assert d['gamma_default'] == gamma
    assert d['phi_default'] == phi

def test_qsc_r1_phased_fsim_angles_from_gate_defaults_all_keys_s5_4():
    """Exercise all 5 keys via the default-dict branch (L233)."""
    d = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP)
    assert set(d.keys()) == {'theta_default', 'zeta_default', 'chi_default', 'gamma_default', 'phi_default'}
    assert np.isclose(d['theta_default'], -np.pi / 4)
    assert d['zeta_default'] == 0.0
    assert d['chi_default'] == 0.0
    assert d['gamma_default'] == 0.0
    assert d['phi_default'] == 0.0
    d2 = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP_INV)
    assert np.isclose(d2['theta_default'], np.pi / 4)
    assert d2['zeta_default'] == 0.0
    assert d2['chi_default'] == 0.0
    assert d2['gamma_default'] == 0.0
    assert d2['phi_default'] == 0.0
    fsim = cirq.FSimGate(theta=0.5, phi=0.3)
    d3 = phased_fsim_angles_from_gate(fsim)
    assert d3['theta_default'] == 0.5
    assert d3['phi_default'] == 0.3
    assert d3['zeta_default'] == 0.0
    assert d3['chi_default'] == 0.0
    assert d3['gamma_default'] == 0.0

def test_qsc_r1_phased_fsim_angles_from_gate_via_unitary_all_keys_s5_5():
    """Exercise all 5 keys via the _try_defaults_from_unitary fallback path."""
    theta = 0.33
    zeta = 0.19
    chi = -0.15
    gamma = 0.07
    phi = -0.25
    inner = cirq.PhasedFSimGate(theta=theta, zeta=zeta, chi=chi, gamma=gamma, phi=phi)
    U = cirq.unitary(inner)

    class _WrappedGate(cirq.Gate):

        def _num_qubits_(self):
            return 2

        def _unitary_(self):
            return U
    d = phased_fsim_angles_from_gate(_WrappedGate())
    assert set(d.keys()) == {'theta_default', 'phi_default', 'gamma_default', 'zeta_default', 'chi_default'}
    u_rec = cirq.unitary(cirq.PhasedFSimGate(theta=d['theta_default'], zeta=d['zeta_default'], chi=d['chi_default'], gamma=d['gamma_default'], phi=d['phi_default']))
    np.testing.assert_allclose(u_rec, U, rtol=1e-06, atol=1e-07)

def test_qsc_r1_phased_fsim_angles_from_gate_unknown_raises_s5_6():
    """Unknown gate raises ValueError."""
    rng = np.random.default_rng(7)
    Z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph

    class _WeirdGate(cirq.Gate):

        def _num_qubits_(self):
            return 2

        def _unitary_(self):
            return U
    with pytest.raises(ValueError, match='Unknown default angles'):
        phased_fsim_angles_from_gate(_WeirdGate())

def test_qsc_r1_options_iter_angles_all_five_s5_7():
    """_iter_angles yields all 5 (characterize, default, symbol) tuples."""
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=True, characterize_gamma=True, characterize_phi=True, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    items = list(opts._iter_angles())
    assert len(items) == 5
    symbols = [s for _, _, s in items]
    assert symbols == [THETA_SYMBOL, ZETA_SYMBOL, CHI_SYMBOL, GAMMA_SYMBOL, PHI_SYMBOL]
    defaults = [d for _, d, _ in items]
    assert defaults == [0.1, 0.2, 0.3, 0.4, 0.5]
    chars = [c for c, _, _ in items]
    assert chars == [True, True, True, True, True]

def test_qsc_r1_options_iter_angles_for_characterization_filters_s5_8():
    """_iter_angles_for_characterization only yields characterized angles."""
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=True, characterize_gamma=False, characterize_phi=True, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    items = list(opts._iter_angles_for_characterization())
    assert len(items) == 3
    symbols = [s for _, s in items]
    assert symbols == [THETA_SYMBOL, CHI_SYMBOL, PHI_SYMBOL]
    defaults = [d for d, _ in items]
    assert defaults == [0.1, 0.3, 0.5]

def test_qsc_r1_options_get_initial_simplex_and_names_exact_s5_9():
    """Simplex has correct shape and exact values."""
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=True, characterize_gamma=True, characterize_phi=True, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    simplex, names = opts.get_initial_simplex_and_names(initial_simplex_step_size=0.1)
    assert names == ['theta', 'zeta', 'chi', 'gamma', 'phi']
    assert simplex.shape == (6, 5)
    np.testing.assert_allclose(simplex[0], [0.1, 0.2, 0.3, 0.4, 0.5])
    for i in range(5):
        expected = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
        expected[i] += 0.1
        np.testing.assert_allclose(simplex[i + 1], expected)

def test_qsc_r1_options_get_initial_simplex_missing_default_raises_s5_10():
    """Missing default for a characterized angle raises ValueError."""
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=False, characterize_gamma=False, characterize_phi=False, theta_default=None)
    with pytest.raises(ValueError, match='theta_default was not set'):
        opts.get_initial_simplex_and_names()

def test_qsc_r1_options_get_parameterized_gate_exact_s5_11():
    """Parameterized gate uses symbols for characterized angles and defaults otherwise."""
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=True, characterize_gamma=False, characterize_phi=True, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    gate = opts.get_parameterized_gate()
    assert isinstance(gate, cirq.PhasedFSimGate)
    assert gate.theta == THETA_SYMBOL
    assert gate.zeta == 0.2
    assert gate.chi == CHI_SYMBOL
    assert gate.gamma == 0.4
    assert gate.phi == PHI_SYMBOL

def test_qsc_r1_options_defaults_set_semantics_s5_12():
    """defaults_set returns True/False/raises appropriately."""
    opts_none = XEBPhasedFSimCharacterizationOptions()
    assert opts_none.defaults_set() is False
    opts_all = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    assert opts_all.defaults_set() is True
    opts_partial = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=None, chi_default=None, gamma_default=None, phi_default=None)
    with pytest.raises(ValueError, match='Some angles are set'):
        opts_partial.defaults_set()

def test_qsc_r1_options_with_defaults_from_gate_exact_s5_13():
    """with_defaults_from_gate populates all 5 defaults from a PhasedFSimGate."""
    theta = 0.31
    zeta = -0.17
    chi = 0.23
    gamma = -0.09
    phi = 0.13
    gate = cirq.PhasedFSimGate(theta=theta, zeta=zeta, chi=chi, gamma=gamma, phi=phi)
    opts = XEBPhasedFSimCharacterizationOptions().with_defaults_from_gate(gate)
    assert opts.theta_default == theta
    assert opts.zeta_default == zeta
    assert opts.chi_default == chi
    assert opts.gamma_default == gamma
    assert opts.phi_default == phi
    assert opts.defaults_set() is True

def test_qsc_r1_sqrt_iswap_options_exact_s5_14():
    """SqrtISwapXEBOptions sets theta_default to -pi/4 and others to 0."""
    opts = SqrtISwapXEBOptions()
    assert np.isclose(opts.theta_default, -np.pi / 4)
    assert opts.zeta_default == 0.0
    assert opts.chi_default == 0.0
    assert opts.gamma_default == 0.0
    assert opts.phi_default == 0.0
    assert opts.defaults_set() is True

def test_qsc_r1_options_should_parameterize_s5_15():
    """should_parameterize recognizes PhasedFSimGate, ISwapPowGate, FSimGate."""
    q = cirq.LineQubit.range(2)
    assert XEBPhasedFSimCharacterizationOptions.should_parameterize(cirq.PhasedFSimGate(theta=0.1, zeta=0.2, chi=0.3, gamma=0.4, phi=0.5).on(*q))
    assert XEBPhasedFSimCharacterizationOptions.should_parameterize(cirq.ISwapPowGate(exponent=0.5).on(*q))
    assert XEBPhasedFSimCharacterizationOptions.should_parameterize(cirq.FSimGate(theta=0.1, phi=0.2).on(*q))
    assert not XEBPhasedFSimCharacterizationOptions.should_parameterize(cirq.X(q[0]))

def test_qsc_r1_parameterize_circuit_replaces_gates_s5_16():
    """parameterize_circuit replaces PhasedFSim-like gates with parameterized gate."""
    q = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.PhasedFSimGate(theta=0.1, zeta=0.2, chi=0.3, gamma=0.4, phi=0.5).on(*q), cirq.X(q[0]))
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    new_circuit = parameterize_circuit(circuit, opts)
    ops_list = list(new_circuit.all_operations())
    assert len(ops_list) == 2
    pf_ops = [op for op in ops_list if isinstance(op.gate, cirq.PhasedFSimGate)]
    assert len(pf_ops) == 1
    gate = pf_ops[0].gate
    assert gate.theta == THETA_SYMBOL
    assert gate.zeta == ZETA_SYMBOL
    assert gate.chi == CHI_SYMBOL
    assert gate.gamma == GAMMA_SYMBOL
    assert gate.phi == PHI_SYMBOL
    x_ops = [op for op in ops_list if isinstance(op.gate, cirq.XPowGate)]
    assert len(x_ops) == 1

def test_qsc_r1_parameterize_circuit_with_target_gatefamily_s5_17():
    """target_gatefamily forces parameterization of matching ops."""
    q = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.ISwapPowGate(exponent=0.5).on(*q))
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    gf = cirq.GateFamily(cirq.ISwapPowGate)
    new_circuit = parameterize_circuit(circuit, opts, target_gatefamily=gf)
    ops_list = list(new_circuit.all_operations())
    assert len(ops_list) == 1
    assert isinstance(ops_list[0].gate, cirq.PhasedFSimGate)

def test_qsc_r1_exponential_decay_exact_s5_18():
    """exponential_decay returns a * layer_fid**cycle_depths exactly."""
    cycle_depths = np.array([0, 1, 2, 3, 4])
    a = 0.95
    layer_fid = 0.9
    result = exponential_decay(cycle_depths, a, layer_fid)
    expected = a * layer_fid ** cycle_depths
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-14)
    assert np.isclose(result[0], a)

def test_qsc_r1_fit_exponential_decay_recovers_parameters_s5_19():
    """_fit_exponential_decay recovers known a and layer_fid."""
    from cirq.experiments.xeb_fitting import _fit_exponential_decay
    cycle_depths = np.arange(0, 8)
    a_true = 0.97
    layer_fid_true = 0.93
    fidelities = exponential_decay(cycle_depths, a_true, layer_fid_true)
    a, layer_fid, a_std, layer_fid_std = _fit_exponential_decay(cycle_depths, fidelities)
    assert np.isclose(a, a_true, atol=0.0001)
    assert np.isclose(layer_fid, layer_fid_true, atol=0.0001)
    assert a_std >= 0
    assert layer_fid_std >= 0

def test_qsc_r1_fit_exponential_decay_insufficient_positives_s5_20():
    """_fit_exponential_decay returns (0,0,inf,inf) when <=1 positive fidelity."""
    from cirq.experiments.xeb_fitting import _fit_exponential_decay
    cycle_depths = np.array([0, 1, 2])
    fidelities = np.array([0.0, 0.0, 0.0])
    a, layer_fid, a_std, layer_fid_std = _fit_exponential_decay(cycle_depths, fidelities)
    assert a == 0
    assert layer_fid == 0
    assert np.isinf(a_std)
    assert np.isinf(layer_fid_std)

def test_qsc_r1_fit_exponential_decays_without_variance_column_s5_21():
    """When fidelity_variance is absent, layer_fid_std is just the fit std."""
    cycle_depths = np.arange(0, 6)
    fidelities = exponential_decay(cycle_depths, 0.95, 0.9)
    df = pd.DataFrame({'pair': ['q0_q1'] * len(cycle_depths), 'cycle_depth': cycle_depths, 'fidelity': fidelities})
    result = fit_exponential_decays(df)
    row = result.loc['q0_q1']
    assert 'layer_fid_std' in row.index
    assert row['layer_fid_std'] >= 0

def test_qsc_r1_fit_exponential_decays_with_layer_and_pair_i_s5_22():
    """Groupby includes layer_i and pair_i when present."""
    cycle_depths = np.arange(0, 5)
    fidelities = exponential_decay(cycle_depths, 0.94, 0.91)
    df = pd.DataFrame({'layer_i': [0] * len(cycle_depths), 'pair_i': [0] * len(cycle_depths), 'pair': ['q0_q1'] * len(cycle_depths), 'cycle_depth': cycle_depths, 'fidelity': fidelities})
    result = fit_exponential_decays(df)
    assert isinstance(result.index, pd.MultiIndex)
    assert result.index.names == ['layer_i', 'pair_i', 'pair']

def test_qsc_r1_benchmark_2q_xeb_fidelities_empty_cycle_depths_raises_s5_23():
    """Empty cycle_depths raises ValueError."""
    q = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.PhasedFSimGate(theta=0.1, zeta=0.2, chi=0.3, gamma=0.4, phi=0.5).on(*q))
    sampled_df = _make_sampled_df_s5([circuit], [0, 1])
    with pytest.raises(ValueError, match='non-empty'):
        benchmark_2q_xeb_fidelities(sampled_df, [circuit], cycle_depths=[])

def test_qsc_r1_benchmark_2q_xeb_fidelities_unknown_cycle_depth_raises_s5_24():
    """cycle_depths not in sampled_df raises ValueError."""
    q = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.PhasedFSimGate(theta=0.1, zeta=0.2, chi=0.3, gamma=0.4, phi=0.5).on(*q))
    sampled_df = _make_sampled_df_s5([circuit], [0, 1])
    with pytest.raises(ValueError, match='not available'):
        benchmark_2q_xeb_fidelities(sampled_df, [circuit], cycle_depths=[0, 1, 5])

def test_qsc_r1_xeb_characterization_result_fields_s5_25():
    """XEBCharacterizationResult stores its fields exactly."""
    df = pd.DataFrame({'a': [1, 2]})
    res = XEBCharacterizationResult(optimization_results={('q0', 'q1'): 'opt'}, final_params={('q0', 'q1'): {'theta': 0.5}}, fidelities_df=df)
    assert res.optimization_results['q0', 'q1'] == 'opt'
    assert res.final_params['q0', 'q1'] == {'theta': 0.5}
    pd.testing.assert_frame_equal(res.fidelities_df, df)

def test_qsc_r1_symbols_are_distinct_s5_26():
    """The five angle symbols are distinct sympy symbols with correct names."""
    assert THETA_SYMBOL.name == 'theta'
    assert ZETA_SYMBOL.name == 'zeta'
    assert CHI_SYMBOL.name == 'chi'
    assert GAMMA_SYMBOL.name == 'gamma'
    assert PHI_SYMBOL.name == 'phi'
    assert len({THETA_SYMBOL, ZETA_SYMBOL, CHI_SYMBOL, GAMMA_SYMBOL, PHI_SYMBOL}) == 5

# === Segment 6 ===
import numpy as np
import pandas as pd
import pytest
import sympy
import cirq
from cirq.experiments.xeb_fitting import benchmark_2q_xeb_fidelities, phased_fsim_angles_from_gate, XEBPhasedFSimCharacterizationOptions, SqrtISwapXEBOptions, parameterize_circuit, XEBCharacterizationResult, characterize_phased_fsim_parameters_with_xeb, characterize_phased_fsim_parameters_with_xeb_by_pair, exponential_decay, fit_exponential_decays, before_and_after_characterization, THETA_SYMBOL, ZETA_SYMBOL, CHI_SYMBOL, GAMMA_SYMBOL, PHI_SYMBOL
from cirq.experiments.xeb_fitting import _try_defaults_from_unitary

def _make_sampled_df_s6(circuits, cycle_depths, seed=42):
    """Build a minimal sampled_df for benchmark_2q_xeb_fidelities.

    The returned DataFrame is indexed by cycle_depth and has one row per
    (circuit, cycle_depth) combination.  For a single circuit we simply
    produce one row per cycle_depth.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for cd in cycle_depths:
        pure = rng.random(4)
        pure /= pure.sum()
        sampled = rng.random(4)
        sampled /= sampled.sum()
        rows.append({'cycle_depth': cd, 'pure_probs': pure, 'sampled_probs': sampled})
    df = pd.DataFrame(rows).set_index('cycle_depth')
    return df

def _make_long_circuit(q, n_moments, gate=None):
    """Build a 2-qubit circuit with n_moments of PhasedFSimGate."""
    if gate is None:
        gate = cirq.PhasedFSimGate(theta=0.1, zeta=0.2, chi=0.3, gamma=0.4, phi=0.5)
    moments = [cirq.Moment(gate.on(*q)) for _ in range(n_moments)]
    return cirq.Circuit(moments)

def test_qsc_r1_phased_fsim_angles_from_gate_all_keys_s6_1():
    """Exercise all 5 keys returned by phased_fsim_angles_from_gate.

    Uses a PhasedFSimGate whose angles are all non-trivial so that every
    default key is populated with a concrete value.
    """
    gate = cirq.PhasedFSimGate(theta=0.1, zeta=0.2, chi=0.3, gamma=0.4, phi=0.5)
    angles = phased_fsim_angles_from_gate(gate)
    for key in ['theta_default', 'zeta_default', 'chi_default', 'gamma_default', 'phi_default']:
        assert key in angles, f'missing key {key}'
    assert np.isclose(angles['theta_default'], 0.1)
    assert np.isclose(angles['zeta_default'], 0.2)
    assert np.isclose(angles['chi_default'], 0.3)
    assert np.isclose(angles['gamma_default'], 0.4)
    assert np.isclose(angles['phi_default'], 0.5)

def test_qsc_r1_try_defaults_from_unitary_all_keys_s6_2():
    """Exercise all 5 keys via _try_defaults_from_unitary on a unitary gate."""
    gate = cirq.PhasedFSimGate(theta=0.1, zeta=0.2, chi=0.3, gamma=0.4, phi=0.5)
    defaults = _try_defaults_from_unitary(gate)
    assert defaults is not None
    for key in ['theta_default', 'zeta_default', 'chi_default', 'gamma_default', 'phi_default']:
        assert key in defaults, f'missing key {key}'
    assert np.isclose(defaults['theta_default'], 0.1, atol=1e-06)
    assert np.isclose(defaults['zeta_default'], 0.2, atol=1e-06)
    assert np.isclose(defaults['chi_default'], 0.3, atol=1e-06)
    assert np.isclose(defaults['gamma_default'], 0.4, atol=1e-06)
    assert np.isclose(defaults['phi_default'], 0.5, atol=1e-06)

def test_qsc_r1_fit_exponential_decays_all_record_keys_s6_3():
    """Exercise all 6 record keys in _per_pair (L697)."""
    cycle_depths = np.arange(0, 6)
    a_true = 0.96
    layer_fid_true = 0.92
    fidelities = exponential_decay(cycle_depths, a_true, layer_fid_true)
    fidelity_variance = np.full_like(fidelities, 1e-06)
    df = pd.DataFrame({'pair': ['q0_q1'] * len(cycle_depths), 'cycle_depth': cycle_depths, 'fidelity': fidelities, 'fidelity_variance': fidelity_variance})
    result = fit_exponential_decays(df)
    assert 'q0_q1' in result.index
    row = result.loc['q0_q1']
    for key in ['a', 'layer_fid', 'cycle_depths', 'fidelities', 'a_std', 'layer_fid_std']:
        assert key in row.index, f'missing key {key}'
    assert np.isclose(row['a'], a_true, atol=0.0001)
    assert np.isclose(row['layer_fid'], layer_fid_true, atol=0.0001)
    np.testing.assert_allclose(row['cycle_depths'], cycle_depths)
    np.testing.assert_allclose(row['fidelities'], fidelities)
    assert np.ndim(row['a_std']) == 0
    assert row['a_std'] >= 0
    layer_fid_std = np.asarray(row['layer_fid_std'])
    assert layer_fid_std.shape == cycle_depths.shape
    assert np.all(layer_fid_std >= 0)
    assert np.all(np.isfinite(layer_fid_std))

def test_qsc_r1_before_and_after_characterization_joins_s6_4():
    """before_and_after_characterization joins pre/post fit results."""
    cycle_depths = np.arange(0, 5)
    fidelities_0 = exponential_decay(cycle_depths, 0.95, 0.9)
    fidelities_c = exponential_decay(cycle_depths, 0.98, 0.95)
    df_0 = pd.DataFrame({'pair': ['q0_q1'] * len(cycle_depths), 'cycle_depth': cycle_depths, 'fidelity': fidelities_0})
    df_c = pd.DataFrame({'pair': ['q0_q1'] * len(cycle_depths), 'cycle_depth': cycle_depths, 'fidelity': fidelities_c})
    result = XEBCharacterizationResult(optimization_results={}, final_params={'q0_q1': {'theta': 0.1, 'zeta': 0.2}}, fidelities_df=df_c)
    joined = before_and_after_characterization(df_0, result)
    assert 'q0_q1' in joined.index
    assert 'a_0' in joined.columns
    assert 'a_c' in joined.columns
    assert 'layer_fid_0' in joined.columns
    assert 'layer_fid_c' in joined.columns
    assert 'characterized_angles' in joined.columns
    assert 'theta' in joined.columns
    assert 'zeta' in joined.columns
    assert joined.loc['q0_q1', 'theta'] == 0.1
    assert joined.loc['q0_q1', 'zeta'] == 0.2

# === Segment 7 ===
import numpy as np
import pandas as pd
import pytest
import sympy
import cirq
from cirq.experiments.xeb_fitting import benchmark_2q_xeb_fidelities, phased_fsim_angles_from_gate, XEBPhasedFSimCharacterizationOptions, SqrtISwapXEBOptions, parameterize_circuit, XEBCharacterizationResult, characterize_phased_fsim_parameters_with_xeb, characterize_phased_fsim_parameters_with_xeb_by_pair, exponential_decay, fit_exponential_decays, before_and_after_characterization, THETA_SYMBOL, ZETA_SYMBOL, CHI_SYMBOL, GAMMA_SYMBOL, PHI_SYMBOL
from cirq.experiments.xeb_fitting import _try_defaults_from_unitary

def _make_sampled_df_and_circuits(seed=42, n_cycles=3):
    """Helper: build a small sampled_df + parameterized circuits for XEB fitting."""
    rng = np.random.default_rng(seed)
    q0, q1 = cirq.LineQubit.range(2)
    gate = cirq.PhasedFSimGate(theta=0.1, zeta=0.0, chi=0.0, gamma=0.0, phi=0.0)
    circuit = cirq.Circuit([gate.on(q0, q1) for _ in range(n_cycles)])
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=False, characterize_gamma=False, characterize_phi=False, theta_default=0.1, zeta_default=0.0, chi_default=0.0, gamma_default=0.0, phi_default=0.0)
    parameterized = parameterize_circuit(circuit, options)
    cycle_depths = list(range(1, n_cycles + 1))
    rows = []
    for cd in cycle_depths:
        sim = cirq.Simulator()
        res = sim.simulate(parameterized, param_resolver={'theta': 0.1})
        pure_probs = np.abs(res.final_state_vector) ** 2
        sampled = rng.choice(4, size=200, p=pure_probs)
        sampled_probs = np.bincount(sampled, minlength=4) / 200
        rows.append({'cycle_depth': cd, 'pair': (q0, q1), 'pure_probs': pure_probs, 'sampled_probs': sampled_probs})
    df = pd.DataFrame(rows).set_index(['cycle_depth', 'pair'])
    return (df, [parameterized], cycle_depths, options)

def test_qsc_r2_try_defaults_from_unitary_all_five_keys_s7_1():
    """L220: exercise all 5 keys of the returned dict from _try_defaults_from_unitary."""
    theta = 0.37
    zeta = 0.21
    chi = -0.13
    gamma = 0.09
    phi = 0.44
    gate = cirq.PhasedFSimGate(theta=theta, zeta=zeta, chi=chi, gamma=gamma, phi=phi)
    result = _try_defaults_from_unitary(gate)
    assert result is not None
    assert set(result.keys()) == {'theta_default', 'phi_default', 'gamma_default', 'zeta_default', 'chi_default'}
    u_ref = cirq.unitary(gate)
    u_rec = cirq.unitary(cirq.PhasedFSimGate(theta=result['theta_default'], phi=result['phi_default'], gamma=result['gamma_default'], zeta=result['zeta_default'], chi=result['chi_default']))
    np.testing.assert_allclose(u_rec, u_ref, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(result['theta_default'], theta, atol=1e-06)
    np.testing.assert_allclose(result['zeta_default'], zeta, atol=1e-06)
    np.testing.assert_allclose(result['chi_default'], chi, atol=1e-06)
    np.testing.assert_allclose(result['gamma_default'], gamma, atol=1e-06)
    np.testing.assert_allclose(result['phi_default'], phi, atol=1e-06)

def test_qsc_r2_phased_fsim_angles_from_gate_default_dict_keys_s7_2():
    """L233: exercise the default dict with all 5 keys via SQRT_ISWAP."""
    res = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP)
    assert set(res.keys()) == {'theta_default', 'zeta_default', 'chi_default', 'gamma_default', 'phi_default'}
    np.testing.assert_allclose(res['theta_default'], -np.pi / 4, atol=1e-12)
    np.testing.assert_allclose(res['zeta_default'], 0.0, atol=1e-12)
    np.testing.assert_allclose(res['chi_default'], 0.0, atol=1e-12)
    np.testing.assert_allclose(res['gamma_default'], 0.0, atol=1e-12)
    np.testing.assert_allclose(res['phi_default'], 0.0, atol=1e-12)

def test_qsc_r2_phased_fsim_angles_from_gate_sqrt_iswap_inv_s7_3():
    """L233: SQRT_ISWAP_INV branch."""
    res = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP_INV)
    np.testing.assert_allclose(res['theta_default'], np.pi / 4, atol=1e-12)
    np.testing.assert_allclose(res['zeta_default'], 0.0, atol=1e-12)
    np.testing.assert_allclose(res['chi_default'], 0.0, atol=1e-12)
    np.testing.assert_allclose(res['gamma_default'], 0.0, atol=1e-12)
    np.testing.assert_allclose(res['phi_default'], 0.0, atol=1e-12)

def test_qsc_r2_phased_fsim_angles_from_gate_fsim_s7_4():
    """L233: FSimGate branch."""
    g = cirq.FSimGate(theta=0.31, phi=0.17)
    res = phased_fsim_angles_from_gate(g)
    np.testing.assert_allclose(res['theta_default'], 0.31, atol=1e-12)
    np.testing.assert_allclose(res['phi_default'], 0.17, atol=1e-12)
    np.testing.assert_allclose(res['zeta_default'], 0.0, atol=1e-12)
    np.testing.assert_allclose(res['chi_default'], 0.0, atol=1e-12)
    np.testing.assert_allclose(res['gamma_default'], 0.0, atol=1e-12)

def test_qsc_r2_phased_fsim_angles_from_gate_phased_fsim_branch_s7_5():
    """L251: PhasedFSimGate branch returns all 5 keys with exact values."""
    g = cirq.PhasedFSimGate(theta=0.11, zeta=0.22, chi=0.33, gamma=0.44, phi=0.55)
    res = phased_fsim_angles_from_gate(g)
    assert set(res.keys()) == {'theta_default', 'zeta_default', 'chi_default', 'gamma_default', 'phi_default'}
    np.testing.assert_allclose(res['theta_default'], 0.11, atol=1e-12)
    np.testing.assert_allclose(res['zeta_default'], 0.22, atol=1e-12)
    np.testing.assert_allclose(res['chi_default'], 0.33, atol=1e-12)
    np.testing.assert_allclose(res['gamma_default'], 0.44, atol=1e-12)
    np.testing.assert_allclose(res['phi_default'], 0.55, atol=1e-12)

def test_qsc_r2_phased_fsim_angles_from_gate_from_unitary_s7_6():
    """L233: gate whose unitary matches PhasedFSimGate goes through _try_defaults_from_unitary."""
    inner = cirq.PhasedFSimGate(theta=0.2, zeta=0.1, chi=0.05, gamma=0.03, phi=0.07)
    u = cirq.unitary(inner)

    class Wrapper(cirq.Gate):

        def _num_qubits_(self):
            return 2

        def _unitary_(self):
            return u
    res = phased_fsim_angles_from_gate(Wrapper())
    assert set(res.keys()) == {'theta_default', 'zeta_default', 'chi_default', 'gamma_default', 'phi_default'}
    u_rec = cirq.unitary(cirq.PhasedFSimGate(theta=res['theta_default'], zeta=res['zeta_default'], chi=res['chi_default'], gamma=res['gamma_default'], phi=res['phi_default']))
    np.testing.assert_allclose(u_rec, u, rtol=1e-06, atol=1e-07)

def test_qsc_r2_fit_exponential_decays_record_keys_s7_7():
    """L697: exercise all 6 keys of the record dict in _per_pair."""
    cycle_depths = np.array([1, 2, 3, 4, 5])
    fidelities = 0.95 * 0.9 ** cycle_depths
    df = pd.DataFrame({'cycle_depth': cycle_depths, 'fidelity': fidelities, 'pair': ['p0'] * len(cycle_depths)})
    result = fit_exponential_decays(df)
    assert 'p0' in result.index
    row = result.loc['p0']
    for key in ['a', 'layer_fid', 'cycle_depths', 'fidelities', 'a_std', 'layer_fid_std']:
        assert key in row.index, f'missing key {key}'
    np.testing.assert_allclose(row['a'], 0.95, atol=0.001)
    np.testing.assert_allclose(row['layer_fid'], 0.9, atol=0.001)
    np.testing.assert_allclose(np.asarray(row['cycle_depths']), cycle_depths)
    np.testing.assert_allclose(np.asarray(row['fidelities']), fidelities)
    assert row['a_std'] >= 0
    assert row['layer_fid_std'] >= 0

def test_qsc_r2_fit_exponential_decays_with_layer_i_s7_8():
    """L707-708: exercise the layer_i groupby branch."""
    cycle_depths = np.array([1, 2, 3, 4])
    fidelities = 0.9 * 0.85 ** cycle_depths
    df = pd.DataFrame({'cycle_depth': cycle_depths, 'fidelity': fidelities, 'layer_i': [0] * len(cycle_depths), 'pair_i': [0] * len(cycle_depths), 'pair': ['p0'] * len(cycle_depths)})
    result = fit_exponential_decays(df)
    assert len(result) == 1
    row = result.iloc[0]
    np.testing.assert_allclose(row['a'], 0.9, atol=0.01)
    np.testing.assert_allclose(row['layer_fid'], 0.85, atol=0.01)

def test_qsc_r2_benchmark_2q_xeb_fidelities_empty_cycle_depths_raises_s7_9():
    """L83-84: empty cycle_depths raises ValueError."""
    q0, q1 = cirq.LineQubit.range(2)
    gate = cirq.PhasedFSimGate(theta=0.1, zeta=0.0, chi=0.0, gamma=0.0, phi=0.0)
    circuit = cirq.Circuit([gate.on(q0, q1)])
    df = pd.DataFrame({'cycle_depth': [1], 'pair': [(q0, q1)], 'pure_probs': [np.array([0.25, 0.25, 0.25, 0.25])], 'sampled_probs': [np.array([0.25, 0.25, 0.25, 0.25])]}).set_index(['cycle_depth', 'pair'])
    with pytest.raises(ValueError, match='non-empty'):
        benchmark_2q_xeb_fidelities(sampled_df=df, circuits=[circuit], cycle_depths=[])

def test_qsc_r2_benchmark_2q_xeb_fidelities_missing_cycle_depths_raises_s7_10():
    """L85-90: cycle_depths not in sampled_df raises ValueError."""
    q0, q1 = cirq.LineQubit.range(2)
    gate = cirq.PhasedFSimGate(theta=0.1, zeta=0.0, chi=0.0, gamma=0.0, phi=0.0)
    circuit = cirq.Circuit([gate.on(q0, q1)])
    df = pd.DataFrame({'cycle_depth': [1], 'pair': [(q0, q1)], 'pure_probs': [np.array([0.25, 0.25, 0.25, 0.25])], 'sampled_probs': [np.array([0.25, 0.25, 0.25, 0.25])]}).set_index(['cycle_depth', 'pair'])
    with pytest.raises(ValueError, match='not available'):
        benchmark_2q_xeb_fidelities(sampled_df=df, circuits=[circuit], cycle_depths=[1, 2, 3])

def test_qsc_r2_exponential_decay_exact_values_s7_11():
    """O4: exponential_decay exact formula check."""
    cycle_depths = np.array([0, 1, 2, 3])
    a = 0.9
    layer_fid = 0.8
    result = exponential_decay(cycle_depths, a, layer_fid)
    expected = a * layer_fid ** cycle_depths
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(result[0], a, atol=1e-12)

def test_qsc_r2_options_defaults_set_partial_raises_s7_12():
    """L371-374: partial defaults raise ValueError."""
    options = XEBPhasedFSimCharacterizationOptions(theta_default=0.1)
    with pytest.raises(ValueError, match='Some angles are set'):
        options.defaults_set()

def test_qsc_r2_options_defaults_set_all_true_s7_13():
    """L368-369: all defaults set returns True."""
    options = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    assert options.defaults_set() is True

def test_qsc_r2_options_defaults_set_none_false_s7_14():
    """L375: no defaults set returns False."""
    options = XEBPhasedFSimCharacterizationOptions()
    assert options.defaults_set() is False

def test_qsc_r2_options_get_initial_simplex_missing_default_raises_s7_15():
    """L333-334: missing default raises ValueError."""
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, theta_default=None)
    with pytest.raises(ValueError, match='theta_default was not set'):
        options.get_initial_simplex_and_names()

def test_qsc_r2_options_get_initial_simplex_exact_s7_16():
    """L338-345: exact simplex construction."""
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=False, characterize_gamma=False, characterize_phi=False, theta_default=0.5, zeta_default=0.0, chi_default=0.0, gamma_default=0.0, phi_default=0.0)
    simplex, names = options.get_initial_simplex_and_names(initial_simplex_step_size=0.1)
    assert names == ['theta']
    assert simplex.shape == (2, 1)
    np.testing.assert_allclose(simplex[0], [0.5], atol=1e-12)
    np.testing.assert_allclose(simplex[1], [0.6], atol=1e-12)

def test_qsc_r2_options_get_parameterized_gate_exact_s7_17():
    """L347-353: exact parameterized gate construction."""
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=True, characterize_gamma=False, characterize_phi=True, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    gate = options.get_parameterized_gate()
    assert isinstance(gate, cirq.PhasedFSimGate)
    assert gate.theta == THETA_SYMBOL
    assert gate.zeta == 0.2
    assert gate.chi == CHI_SYMBOL
    assert gate.gamma == 0.4
    assert gate.phi == PHI_SYMBOL

def test_qsc_r2_options_should_parameterize_s7_18():
    """L355-357: should_parameterize for various gates."""
    assert XEBPhasedFSimCharacterizationOptions.should_parameterize(cirq.PhasedFSimGate(theta=0.1).on(*cirq.LineQubit.range(2)))
    assert XEBPhasedFSimCharacterizationOptions.should_parameterize(cirq.ISwapPowGate().on(*cirq.LineQubit.range(2)))
    assert XEBPhasedFSimCharacterizationOptions.should_parameterize(cirq.FSimGate(theta=0.1, phi=0.2).on(*cirq.LineQubit.range(2)))
    assert not XEBPhasedFSimCharacterizationOptions.should_parameterize(cirq.X.on(cirq.LineQubit(0)))

def test_qsc_r2_sqrt_iswap_options_s7_19():
    """L398-402: SqrtISwapXEBOptions sets theta_default to -pi/4."""
    options = SqrtISwapXEBOptions()
    assert options.theta_default is not None
    np.testing.assert_allclose(options.theta_default, -np.pi / 4, atol=1e-12)
    np.testing.assert_allclose(options.zeta_default, 0.0, atol=1e-12)
    np.testing.assert_allclose(options.chi_default, 0.0, atol=1e-12)
    np.testing.assert_allclose(options.gamma_default, 0.0, atol=1e-12)
    np.testing.assert_allclose(options.phi_default, 0.0, atol=1e-12)

def test_qsc_r2_parameterize_circuit_with_gatefamily_s7_20():
    """L413-414: exercise the target_gatefamily branch."""
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit([cirq.PhasedFSimGate(theta=0.1).on(q0, q1), cirq.X.on(q0)])
    options = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.0, chi_default=0.0, gamma_default=0.0, phi_default=0.0)
    gate_family = cirq.GateFamily(cirq.PhasedFSimGate)
    result = parameterize_circuit(circuit, options, target_gatefamily=gate_family)
    ops_list = list(result.all_operations())
    assert any((isinstance(op.gate, cirq.PhasedFSimGate) for op in ops_list))
    assert any((op.gate == cirq.X for op in ops_list))

def test_qsc_r2_fit_exponential_decays_insufficient_positives_s7_21():
    """L647-651: insufficient positive fidelities returns zeros/inf."""
    cycle_depths = np.array([1, 2, 3])
    fidelities = np.array([0.0, 0.0, 0.5])
    df = pd.DataFrame({'cycle_depth': cycle_depths, 'fidelity': fidelities, 'pair': ['p0'] * len(cycle_depths)})
    result = fit_exponential_decays(df)
    row = result.loc['p0']
    assert row['a'] == 0
    assert row['layer_fid'] == 0
    assert np.isinf(row['a_std'])
    assert np.isinf(row['layer_fid_std'])

def test_qsc_r2_phased_fsim_angles_from_gate_roundtrip_unitary_s7_22():
    """O3: round-trip via unitary for a generic PhasedFSimGate."""
    g = cirq.PhasedFSimGate(theta=0.23, zeta=-0.11, chi=0.07, gamma=0.19, phi=-0.31)
    res = phased_fsim_angles_from_gate(g)
    u_ref = cirq.unitary(g)
    u_rec = cirq.unitary(cirq.PhasedFSimGate(theta=res['theta_default'], zeta=res['zeta_default'], chi=res['chi_default'], gamma=res['gamma_default'], phi=res['phi_default']))
    np.testing.assert_allclose(u_rec, u_ref, rtol=1e-06, atol=1e-07)

# === Segment 8 ===
import numpy as np
import pandas as pd
import pytest
import sympy
import cirq
from cirq.experiments.xeb_fitting import benchmark_2q_xeb_fidelities, phased_fsim_angles_from_gate, XEBPhasedFSimCharacterizationOptions, SqrtISwapXEBOptions, parameterize_circuit, XEBCharacterizationResult, characterize_phased_fsim_parameters_with_xeb, characterize_phased_fsim_parameters_with_xeb_by_pair, exponential_decay, fit_exponential_decays, before_and_after_characterization, THETA_SYMBOL, ZETA_SYMBOL, CHI_SYMBOL, GAMMA_SYMBOL, PHI_SYMBOL
from cirq.experiments.xeb_fitting import _try_defaults_from_unitary

def _make_sampled_df_and_circuits_s8(seed=42, n_cycles=3):
    """Helper: build a small sampled_df + parameterized circuits for XEB fitting."""
    rng = np.random.default_rng(seed)
    q0, q1 = cirq.LineQubit.range(2)
    gate = cirq.PhasedFSimGate(theta=0.1, zeta=0.0, chi=0.0, gamma=0.0, phi=0.0)
    circuit = cirq.Circuit([gate.on(q0, q1) for _ in range(n_cycles)])
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=False, characterize_gamma=False, characterize_phi=False, theta_default=0.1, zeta_default=0.0, chi_default=0.0, gamma_default=0.0, phi_default=0.0)
    parameterized = parameterize_circuit(circuit, options)
    cycle_depths = list(range(1, n_cycles + 1))
    rows = []
    for cd in cycle_depths:
        sim = cirq.Simulator()
        res = sim.simulate(parameterized, param_resolver={'theta': 0.1})
        pure_probs = np.abs(res.final_state_vector) ** 2
        sampled = rng.choice(4, size=200, p=pure_probs)
        sampled_probs = np.bincount(sampled, minlength=4) / 200
        rows.append({'cycle_depth': cd, 'pair': (q0, q1), 'pure_probs': pure_probs, 'sampled_probs': sampled_probs})
    df = pd.DataFrame(rows).set_index(['cycle_depth', 'pair'])
    return (df, [parameterized], cycle_depths, options)

def test_qsc_r2_try_defaults_from_unitary_returns_none_for_unknown_s8_1():
    """L220: non-PhasedFSim unitary returns None (no keys hit)."""

    class WeirdGate(cirq.Gate):

        def _num_qubits_(self):
            return 2

        def _unitary_(self):
            return cirq.unitary(cirq.CNOT)
    assert _try_defaults_from_unitary(WeirdGate()) is None

def test_qsc_r2_phased_fsim_angles_from_gate_unknown_raises_s8_2():
    """L233: unknown gate raises ValueError."""

    class WeirdGate(cirq.Gate):

        def _num_qubits_(self):
            return 2

        def _unitary_(self):
            return cirq.unitary(cirq.CNOT)
    with pytest.raises(ValueError, match='Unknown default angles'):
        phased_fsim_angles_from_gate(WeirdGate())

def test_qsc_r2_phased_fsim_angles_from_gate_exercises_all_keys_s8_3():
    """L233/L251: exercise all 5 keys via a real PhasedFSimGate."""
    gate = cirq.PhasedFSimGate(theta=0.1, zeta=0.2, chi=0.3, gamma=0.4, phi=0.5)
    angles = phased_fsim_angles_from_gate(gate)
    assert set(angles.keys()) == {'theta_default', 'zeta_default', 'chi_default', 'gamma_default', 'phi_default'}
    np.testing.assert_allclose(angles['theta_default'], 0.1, atol=1e-12)
    np.testing.assert_allclose(angles['zeta_default'], 0.2, atol=1e-12)
    np.testing.assert_allclose(angles['chi_default'], 0.3, atol=1e-12)
    np.testing.assert_allclose(angles['gamma_default'], 0.4, atol=1e-12)
    np.testing.assert_allclose(angles['phi_default'], 0.5, atol=1e-12)

def test_qsc_r2_try_defaults_from_unitary_exercises_all_keys_s8_4():
    """L220: exercise all 5 keys via a real PhasedFSimGate unitary."""
    gate = cirq.PhasedFSimGate(theta=0.1, zeta=0.2, chi=0.3, gamma=0.4, phi=0.5)
    defaults = _try_defaults_from_unitary(gate)
    assert defaults is not None
    assert set(defaults.keys()) == {'theta_default', 'zeta_default', 'chi_default', 'gamma_default', 'phi_default'}
    np.testing.assert_allclose(defaults['theta_default'], 0.1, atol=1e-06)
    np.testing.assert_allclose(defaults['zeta_default'], 0.2, atol=1e-06)
    np.testing.assert_allclose(defaults['chi_default'], 0.3, atol=1e-06)
    np.testing.assert_allclose(defaults['gamma_default'], 0.4, atol=1e-06)
    np.testing.assert_allclose(defaults['phi_default'], 0.5, atol=1e-06)

def test_qsc_r2_fit_exponential_decays_with_variance_s8_5():
    """L694-696: exercise the fidelity_variance branch and all output keys."""
    cycle_depths = np.array([1, 2, 3, 4])
    fidelities = 0.9 * 0.85 ** cycle_depths
    variances = np.array([0.01, 0.01, 0.01, 0.01])
    df = pd.DataFrame({'cycle_depth': cycle_depths, 'fidelity': fidelities, 'fidelity_variance': variances, 'pair': ['p0'] * len(cycle_depths)})
    result = fit_exponential_decays(df)
    for key in ['a', 'layer_fid', 'cycle_depths', 'fidelities', 'a_std', 'layer_fid_std']:
        assert key in result.columns, f'missing key {key}'
    row = result.loc['p0']
    assert np.all(np.asarray(row['layer_fid_std']) >= 0)
    assert np.all(np.asarray(row['a_std']) >= 0)
    np.testing.assert_allclose(row['a'], 0.9, atol=0.01)
    np.testing.assert_allclose(row['layer_fid'], 0.85, atol=0.01)
    np.testing.assert_array_equal(np.asarray(row['cycle_depths']), cycle_depths)
    np.testing.assert_allclose(np.asarray(row['fidelities']), fidelities, atol=1e-12)
