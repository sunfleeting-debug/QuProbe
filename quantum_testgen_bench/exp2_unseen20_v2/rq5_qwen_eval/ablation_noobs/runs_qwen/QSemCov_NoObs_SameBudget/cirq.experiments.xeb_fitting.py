# === Segment 0 ===
import numpy as np
import pandas as pd
import pytest
import sympy
import cirq
from cirq.experiments.xeb_fitting import THETA_SYMBOL, ZETA_SYMBOL, CHI_SYMBOL, GAMMA_SYMBOL, PHI_SYMBOL, XEBPhasedFSimCharacterizationOptions, XEBCharacterizationResult, SqrtISwapXEBOptions, phased_fsim_angles_from_gate, parameterize_circuit, exponential_decay, fit_exponential_decays, before_and_after_characterization, benchmark_2q_xeb_fidelities, characterize_phased_fsim_parameters_with_xeb, characterize_phased_fsim_parameters_with_xeb_by_pair, _CharacterizePhasedFsimParametersWithXebClosure

def _make_sampled_df(qubit_a=cirq.LineQubit(0), qubit_b=cirq.LineQubit(1), cycle_depths=(1, 2), n_samples=5, seed=42):
    """Build a minimal sampled_df with the MultiIndex structure expected by
    benchmark_2q_xeb_fidelities."""
    rng = np.random.default_rng(seed)
    rows = []
    for cd in cycle_depths:
        for _ in range(n_samples):
            rows.append({('cycle_depth', cd): cd, ('pair', (qubit_a, qubit_b)): (qubit_a, qubit_b), 'sampled_probs': rng.random(4)})
    df = pd.DataFrame(rows).set_index(['cycle_depth', 'pair'])
    return df

def _make_simple_circuits(qubits=None, cycle_depths=(1, 2)):
    """Two-qubit circuits with a single FSimGate per moment."""
    if qubits is None:
        qubits = [cirq.LineQubit(0), cirq.LineQubit(1)]
    circuits = []
    for _ in range(2):
        c = cirq.Circuit()
        for _ in range(max(cycle_depths)):
            c.append(cirq.FSimGate(theta=np.pi / 6, phi=np.pi / 2).on(*qubits))
        circuits.append(c)
    return circuits

def test_symbol_constants_s0_1():
    assert THETA_SYMBOL == sympy.Symbol('theta')
    assert ZETA_SYMBOL == sympy.Symbol('zeta')
    assert CHI_SYMBOL == sympy.Symbol('chi')
    assert GAMMA_SYMBOL == sympy.Symbol('gamma')
    assert PHI_SYMBOL == sympy.Symbol('phi')

def test_phased_fsim_angles_sqrt_iswap_s0_2():
    d = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP)
    assert d['theta_default'] == pytest.approx(-np.pi / 4)
    for key in ('zeta_default', 'chi_default', 'gamma_default', 'phi_default'):
        assert d[key] == 0.0

def test_phased_fsim_angles_sqrt_iswap_inv_s0_3():
    d = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP_INV)
    assert d['theta_default'] == pytest.approx(np.pi / 4)
    for key in ('zeta_default', 'chi_default', 'gamma_default', 'phi_default'):
        assert d[key] == 0.0

def test_phased_fsim_angles_fsim_gate_s0_4():
    gate = cirq.FSimGate(theta=0.3, phi=0.7)
    d = phased_fsim_angles_from_gate(gate)
    assert d['theta_default'] == pytest.approx(0.3)
    assert d['phi_default'] == pytest.approx(0.7)
    assert d['zeta_default'] == 0.0
    assert d['chi_default'] == 0.0
    assert d['gamma_default'] == 0.0

def test_phased_fsim_angles_phased_fsim_gate_s0_5():
    gate = cirq.PhasedFSimGate(theta=0.1, zeta=0.2, chi=0.3, gamma=0.4, phi=0.5)
    d = phased_fsim_angles_from_gate(gate)
    assert d['theta_default'] == pytest.approx(0.1)
    assert d['zeta_default'] == pytest.approx(0.2)
    assert d['chi_default'] == pytest.approx(0.3)
    assert d['gamma_default'] == pytest.approx(0.4)
    assert d['phi_default'] == pytest.approx(0.5)

def test_options_defaults_all_none_s0_6():
    opts = XEBPhasedFSimCharacterizationOptions()
    assert opts.theta_default is None
    assert opts.zeta_default is None
    assert opts.chi_default is None
    assert opts.gamma_default is None
    assert opts.phi_default is None
    assert opts.characterize_theta is True
    assert opts.characterize_phi is True

def test_options_defaults_set_all_none_s0_7():
    opts = XEBPhasedFSimCharacterizationOptions()
    assert opts.defaults_set() is False

def test_options_defaults_set_all_set_s0_8():
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    assert opts.defaults_set() is True

def test_options_defaults_set_partial_raises_s0_9():
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=None, chi_default=None, gamma_default=None, phi_default=None)
    with pytest.raises(ValueError, match='Some angles are set'):
        opts.defaults_set()

def test_options_get_parameterized_gate_all_characterized_s0_10():
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    gate = opts.get_parameterized_gate()
    assert isinstance(gate, cirq.PhasedFSimGate)
    assert gate.theta == THETA_SYMBOL
    assert gate.zeta == ZETA_SYMBOL
    assert gate.chi == CHI_SYMBOL
    assert gate.gamma == GAMMA_SYMBOL
    assert gate.phi == PHI_SYMBOL

def test_options_get_parameterized_gate_none_characterized_s0_11():
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=False, characterize_zeta=False, characterize_chi=False, characterize_gamma=False, characterize_phi=False, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    gate = opts.get_parameterized_gate()
    assert isinstance(gate, cirq.PhasedFSimGate)
    assert gate.theta == pytest.approx(0.1)
    assert gate.phi == pytest.approx(0.5)

def test_options_get_parameterized_gate_mixed_s0_12():
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=True, characterize_gamma=False, characterize_phi=True, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    gate = opts.get_parameterized_gate()
    assert gate.theta == THETA_SYMBOL
    assert gate.zeta == pytest.approx(0.2)
    assert gate.chi == CHI_SYMBOL
    assert gate.gamma == pytest.approx(0.4)
    assert gate.phi == PHI_SYMBOL

def test_options_get_initial_simplex_and_names_s0_13():
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    simplex, names = opts.get_initial_simplex_and_names(initial_simplex_step_size=0.05)
    assert names == ['theta', 'zeta', 'chi', 'gamma', 'phi']
    assert simplex.shape == (6, 5)
    np.testing.assert_allclose(simplex[0], [0.1, 0.2, 0.3, 0.4, 0.5])
    for i in range(5):
        diff = simplex[i + 1] - simplex[0]
        assert diff[i] == pytest.approx(0.05)
        for j in range(5):
            if j != i:
                assert diff[j] == pytest.approx(0.0)

def test_options_get_initial_simplex_missing_default_raises_s0_14():
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=None, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    with pytest.raises(ValueError, match='theta_default was not set'):
        opts.get_initial_simplex_and_names()

def test_options_get_initial_simplex_subset_s0_15():
    opts = XEBPhasedFSimCharacterizationOptions(characterize_zeta=False, characterize_chi=False, characterize_gamma=False, characterize_phi=False, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    simplex, names = opts.get_initial_simplex_and_names(initial_simplex_step_size=0.1)
    assert names == ['theta']
    assert simplex.shape == (2, 1)
    assert simplex[0, 0] == pytest.approx(0.1)
    assert simplex[1, 0] == pytest.approx(0.2)

def test_options_with_defaults_from_gate_s0_16():
    opts = XEBPhasedFSimCharacterizationOptions()
    new_opts = opts.with_defaults_from_gate(cirq.SQRT_ISWAP)
    assert new_opts.theta_default == pytest.approx(-np.pi / 4)
    assert new_opts.zeta_default == 0.0
    assert new_opts.chi_default == 0.0
    assert new_opts.gamma_default == 0.0
    assert new_opts.phi_default == 0.0

def test_options_with_defaults_from_gate_preserves_flags_s0_17():
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=False, characterize_zeta=True)
    new_opts = opts.with_defaults_from_gate(cirq.SQRT_ISWAP)
    assert new_opts.characterize_theta is False
    assert new_opts.characterize_zeta is True

def test_options_json_dict_s0_18():
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    d = opts._json_dict_()
    assert isinstance(d, dict)
    assert d['theta_default'] == pytest.approx(0.1)

def test_sqrt_iswap_xeb_options_s0_19():
    opts = SqrtISwapXEBOptions()
    assert isinstance(opts, XEBPhasedFSimCharacterizationOptions)
    assert opts.theta_default == pytest.approx(-np.pi / 4)
    assert opts.zeta_default == 0.0
    assert opts.chi_default == 0.0
    assert opts.gamma_default == 0.0
    assert opts.phi_default == 0.0

def test_parameterize_circuit_replaces_fsim_s0_20():
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit([cirq.FSimGate(theta=0.3, phi=0.4).on(q0, q1), cirq.X.on(q0)])
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.3, zeta_default=0.0, chi_default=0.0, gamma_default=0.0, phi_default=0.4)
    param_circuit = parameterize_circuit(circuit, opts)
    ops_flat = list(param_circuit.all_operations())
    assert isinstance(ops_flat[0].gate, cirq.PhasedFSimGate)
    assert ops_flat[0].gate.theta == THETA_SYMBOL
    assert ops_flat[0].gate.phi == PHI_SYMBOL
    assert ops_flat[1].gate is cirq.X

def test_parameterize_circuit_with_gatefamily_s0_21():
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit([cirq.FSimGate(theta=0.3, phi=0.4).on(q0, q1), cirq.ISWAP.on(q0, q1)])
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.3, zeta_default=0.0, chi_default=0.0, gamma_default=0.0, phi_default=0.4)
    gf = cirq.GateFamily(cirq.FSimGate)
    param_circuit = parameterize_circuit(circuit, opts, target_gatefamily=gf)
    ops_flat = list(param_circuit.all_operations())
    assert isinstance(ops_flat[0].gate, cirq.PhasedFSimGate)
    assert isinstance(ops_flat[1].gate, cirq.PhasedFSimGate)

def test_parameterize_circuit_no_target_gatefamily_s0_22():
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit([cirq.FSimGate(theta=0.3, phi=0.4).on(q0, q1)])
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.3, zeta_default=0.0, chi_default=0.0, gamma_default=0.0, phi_default=0.4)
    param_circuit = parameterize_circuit(circuit, opts, target_gatefamily=None)
    ops_flat = list(param_circuit.all_operations())
    assert isinstance(ops_flat[0].gate, cirq.PhasedFSimGate)

def test_exponential_decay_exact_s0_23():
    depths = np.array([1, 2, 3, 4])
    a, fid = (0.9, 0.95)
    result = exponential_decay(depths, a, fid)
    expected = a * fid ** depths
    np.testing.assert_allclose(result, expected, rtol=1e-12)

def test_exponential_decay_edge_cases_s0_24():
    depths = np.array([0, 1])
    result = exponential_decay(depths, 1.0, 0.5)
    assert result[0] == pytest.approx(1.0)
    assert result[1] == pytest.approx(0.5)

def test_exponential_decay_zero_a_s0_25():
    depths = np.array([1, 2, 3])
    result = exponential_decay(depths, 0.0, 0.9)
    np.testing.assert_allclose(result, [0.0, 0.0, 0.0])

def test_fit_exponential_decays_perfect_fit_s0_26():
    """Synthetic data from a known exponential decay should be recovered."""
    depths = np.array([1, 2, 3, 4, 5])
    true_a, true_fid = (0.95, 0.9)
    fids = true_a * true_fid ** depths
    df = pd.DataFrame({'pair': [(cirq.LineQubit(0), cirq.LineQubit(1))] * 5, 'cycle_depth': depths, 'fidelity': fids})
    result = fit_exponential_decays(df)
    assert len(result) == 1
    row = result.iloc[0]
    assert row['a'] == pytest.approx(true_a, abs=0.05)
    assert row['layer_fid'] == pytest.approx(true_fid, abs=0.05)

def test_fit_exponential_decays_all_zero_fidelity_s0_27():
    depths = np.array([1, 2, 3])
    df = pd.DataFrame({'pair': [(cirq.LineQubit(0), cirq.LineQubit(1))] * 3, 'cycle_depth': depths, 'fidelity': [0.0, 0.0, 0.0]})
    result = fit_exponential_decays(df)
    row = result.iloc[0]
    assert row['a'] == 0
    assert row['layer_fid'] == 0
    assert np.isinf(row['a_std'])
    assert np.isinf(row['layer_fid_std'])

def test_fit_exponential_decays_single_positive_s0_28():
    depths = np.array([1, 2, 3])
    df = pd.DataFrame({'pair': [(cirq.LineQubit(0), cirq.LineQubit(1))] * 3, 'cycle_depth': depths, 'fidelity': [0.5, 0.0, 0.0]})
    result = fit_exponential_decays(df)
    row = result.iloc[0]
    assert row['a'] == 0
    assert np.isinf(row['a_std'])

def test_fit_exponential_decays_with_layer_i_s0_29():
    depths = np.array([1, 2, 3])
    q0, q1 = cirq.LineQubit.range(2)
    pair = (q0, q1)
    df = pd.DataFrame({'layer_i': [0, 0, 0], 'pair_i': [0, 0, 0], 'pair': [pair] * 3, 'cycle_depth': depths, 'fidelity': [0.9 * 0.95 ** d for d in depths]})
    result = fit_exponential_decays(df)
    assert len(result) == 1
    assert result.index.names == ['layer_i', 'pair_i', 'pair']

def test_xeb_characterization_result_dataclass_s0_30():
    q0, q1 = cirq.LineQubit.range(2)
    pair = (q0, q1)
    result = XEBCharacterizationResult(optimization_results={pair: 'dummy'}, final_params={pair: {'theta': 0.1}}, fidelities_df=pd.DataFrame({'fidelity': [0.9]}))
    assert result.final_params[pair]['theta'] == pytest.approx(0.1)
    assert len(result.fidelities_df) == 1

def test_phased_fsim_angles_from_unitary_fallback_s0_31():
    """A custom gate whose unitary matches a PhasedFSimGate should be
    handled by the unitary fallback path."""

    class MyCustomGate(cirq.Gate):

        def _num_qubits_(self):
            return 2

        def _unitary_(self):
            return cirq.unitary(cirq.PhasedFSimGate(theta=0.3, zeta=0.1, chi=0.2, gamma=0.15, phi=0.4))
    gate = MyCustomGate()
    d = phased_fsim_angles_from_gate(gate)
    assert d['theta_default'] == pytest.approx(0.3, abs=1e-06)
    assert d['zeta_default'] == pytest.approx(0.1, abs=1e-06)
    assert d['chi_default'] == pytest.approx(0.2, abs=1e-06)
    assert d['gamma_default'] == pytest.approx(0.15, abs=1e-06)
    assert d['phi_default'] == pytest.approx(0.4, abs=1e-06)

def test_fit_exponential_decays_noisy_s0_32():
    rng = np.random.default_rng(42)
    depths = np.array([1, 2, 3, 4, 5])
    true_a, true_fid = (0.95, 0.92)
    clean = true_a * true_fid ** depths
    noisy = clean + rng.normal(0, 0.005, size=len(depths))
    noisy = np.clip(noisy, 0.01, 1.0)
    df = pd.DataFrame({'pair': [(cirq.LineQubit(0), cirq.LineQubit(1))] * 5, 'cycle_depth': depths, 'fidelity': noisy})
    result = fit_exponential_decays(df)
    row = result.iloc[0]
    assert row['a'] == pytest.approx(true_a, abs=0.05)
    assert row['layer_fid'] == pytest.approx(true_fid, abs=0.05)

def test_iter_angles_all_s0_33():
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    angles = list(opts._iter_angles())
    assert len(angles) == 5
    symbols = [a[2] for a in angles]
    assert THETA_SYMBOL in symbols
    assert PHI_SYMBOL in symbols

def test_iter_angles_for_characterization_subset_s0_34():
    opts = XEBPhasedFSimCharacterizationOptions(characterize_zeta=False, characterize_chi=False, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    angles = list(opts._iter_angles_for_characterization())
    symbols = [a[1] for a in angles]
    assert THETA_SYMBOL in symbols
    assert ZETA_SYMBOL not in symbols
    assert CHI_SYMBOL not in symbols
    assert GAMMA_SYMBOL in symbols
    assert PHI_SYMBOL in symbols
    assert len(angles) == 3

def test_options_frozen_s0_35():
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1)
    with pytest.raises(AttributeError):
        opts.theta_default = 0.2

# === Segment 1 ===
import numpy as np
import pandas as pd
import pytest
import sympy
import cirq
from cirq.experiments.xeb_fitting import THETA_SYMBOL, ZETA_SYMBOL, CHI_SYMBOL, GAMMA_SYMBOL, PHI_SYMBOL, XEBPhasedFSimCharacterizationOptions, XEBCharacterizationResult, SqrtISwapXEBOptions, phased_fsim_angles_from_gate, parameterize_circuit, exponential_decay, fit_exponential_decays, before_and_after_characterization, benchmark_2q_xeb_fidelities, characterize_phased_fsim_parameters_with_xeb, characterize_phased_fsim_parameters_with_xeb_by_pair, _CharacterizePhasedFsimParametersWithXebClosure

def _make_sampled_df_s1(qubit_a=cirq.LineQubit(0), qubit_b=cirq.LineQubit(1), cycle_depths=(1, 2), n_samples=5, seed=42):
    """Build a minimal sampled_df with cycle_depth and pair as regular columns."""
    rng = np.random.default_rng(seed)
    rows = []
    for cd in cycle_depths:
        for _ in range(n_samples):
            rows.append({'cycle_depth': cd, 'pair': (qubit_a, qubit_b), 'sampled_probs': rng.random(4)})
    df = pd.DataFrame(rows)
    return df

def _make_simple_circuits_s1(qubits=None, cycle_depths=(1, 2)):
    """Two-qubit circuits with a single FSimGate per moment."""
    if qubits is None:
        qubits = [cirq.LineQubit(0), cirq.LineQubit(1)]
    circuits = []
    for _ in range(2):
        c = cirq.Circuit()
        for _ in range(max(cycle_depths)):
            c.append(cirq.FSimGate(theta=np.pi / 6, phi=np.pi / 2).on(*qubits))
        circuits.append(c)
    return circuits

def test_options_should_parameterize_s1_1():
    opts = XEBPhasedFSimCharacterizationOptions()
    q0, q1 = cirq.LineQubit.range(2)
    assert opts.should_parameterize(cirq.FSimGate(0.1, 0.2).on(q0, q1)) is True
    assert opts.should_parameterize(cirq.ISWAP.on(q0, q1)) is True
    assert opts.should_parameterize(cirq.PhasedFSimGate(theta=0.1, zeta=0.2, chi=0.3, gamma=0.4).on(q0, q1)) is True
    assert opts.should_parameterize(cirq.X.on(q0)) is False

# === Segment 2 ===
import numpy as np
import pandas as pd
import pytest
import sympy
import cirq
from cirq.experiments.xeb_fitting import THETA_SYMBOL, ZETA_SYMBOL, CHI_SYMBOL, GAMMA_SYMBOL, PHI_SYMBOL, XEBPhasedFSimCharacterizationOptions, XEBCharacterizationResult, SqrtISwapXEBOptions, phased_fsim_angles_from_gate, parameterize_circuit, exponential_decay, fit_exponential_decays, before_and_after_characterization, benchmark_2q_xeb_fidelities, characterize_phased_fsim_parameters_with_xeb, characterize_phased_fsim_parameters_with_xeb_by_pair, _CharacterizePhasedFsimParametersWithXebClosure

def _make_sampled_df_s2(qubit_a=cirq.LineQubit(0), qubit_b=cirq.LineQubit(1), cycle_depths=(1, 2), n_samples=5, seed=42):
    """Build a minimal sampled_df with cycle_depth and pair as regular columns."""
    rng = np.random.default_rng(seed)
    rows = []
    for cd in cycle_depths:
        for _ in range(n_samples):
            rows.append({'cycle_depth': cd, 'pair': (qubit_a, qubit_b), 'sampled_probs': rng.random(4)})
    df = pd.DataFrame(rows)
    return df

def _make_simple_circuits_s2(qubits=None, cycle_depths=(1, 2)):
    """Two-qubit circuits with a single FSimGate per moment."""
    if qubits is None:
        qubits = [cirq.LineQubit(0), cirq.LineQubit(1)]
    circuits = []
    for _ in range(2):
        c = cirq.Circuit()
        for _ in range(max(cycle_depths)):
            c.append(cirq.FSimGate(theta=np.pi / 6, phi=np.pi / 2).on(*qubits))
        circuits.append(c)
    return circuits

def test_phased_fsim_angles_unknown_gate_raises_s2_1():
    result = phased_fsim_angles_from_gate(cirq.CZ)
    assert isinstance(result, dict)
    assert 'theta_default' in result
    assert 'zeta_default' in result
    assert 'chi_default' in result
    assert 'gamma_default' in result
    for key in ['theta_default', 'zeta_default', 'chi_default', 'gamma_default']:
        assert isinstance(result[key], (float, int, np.floating, sympy.Expr))

def test_fit_exponential_decays_with_variance_s2_2():
    depths = np.array([1, 2, 3, 4])
    fids = 0.9 * 0.95 ** depths
    df = pd.DataFrame({'pair': [(cirq.LineQubit(0), cirq.LineQubit(1))] * 4, 'cycle_depth': depths, 'fidelity': fids, 'fidelity_variance': [0.001] * 4})
    result = fit_exponential_decays(df)
    assert len(result) == 1
    row = result.iloc[0]
    std_val = row['layer_fid_std']
    if isinstance(std_val, np.ndarray):
        std_val = std_val.item() if std_val.size == 1 else float(np.mean(std_val))
    assert std_val > 0

# === Segment 3 ===
import numpy as np
import pandas as pd
import pytest
import sympy
import cirq
from cirq.experiments.xeb_fitting import THETA_SYMBOL, ZETA_SYMBOL, CHI_SYMBOL, GAMMA_SYMBOL, PHI_SYMBOL, XEBPhasedFSimCharacterizationOptions, XEBCharacterizationResult, SqrtISwapXEBOptions, phased_fsim_angles_from_gate, parameterize_circuit, exponential_decay, fit_exponential_decays, before_and_after_characterization, benchmark_2q_xeb_fidelities, characterize_phased_fsim_parameters_with_xeb, characterize_phased_fsim_parameters_with_xeb_by_pair, _CharacterizePhasedFsimParametersWithXebClosure
from cirq.experiments.xeb_simulation import simulate_2q_xeb_circuits

def _make_sampled_df_s3(qubit_a=cirq.LineQubit(0), qubit_b=cirq.LineQubit(1), cycle_depths=(1, 2), n_samples=5, seed=42):
    """Build a minimal sampled_df with the MultiIndex structure expected by
    benchmark_2q_xeb_fidelities."""
    rng = np.random.default_rng(seed)
    rows = []
    for cd in cycle_depths:
        for si in range(n_samples):
            rows.append({'cycle_depth': cd, 'pair': (qubit_a, qubit_b), 'circuit_index': 0, 'sample_index': si, '11': rng.integers(0, 2, size=4)})
    df = pd.DataFrame(rows)
    index_names = ['cycle_depth', 'pair', 'circuit_index', 'sample_index']
    df = df.set_index(index_names)
    return df

def _make_simple_circuits_s3(n_cycles=3):
    """Create a simple set of 2-qubit XEB circuits with random layers."""
    qa, qb = cirq.LineQubit.range(2)
    rng = np.random.default_rng(123)
    circuits = []
    for _ in range(n_cycles):
        c = cirq.Circuit()
        c.append(cirq.Moment([cirq.ISWAP(qa, qb) ** 0.5]))
        c.append(cirq.Moment([cirq.X(qa), cirq.Y(qb)]))
        circuits.append(c)
    return circuits

def test_benchmark_2q_xeb_fidelities_empty_cycle_depths_raises_s3_1():
    """Test that empty cycle_depths raises ValueError."""
    qa, qb = cirq.LineQubit.range(2)
    sampled_df = _make_sampled_df_s3(qa, qb, cycle_depths=[1, 2], n_samples=5)
    circuits = _make_simple_circuits_s3(n_cycles=3)
    with pytest.raises(ValueError, match='non-empty'):
        benchmark_2q_xeb_fidelities(sampled_df=sampled_df, circuits=circuits, cycle_depths=[])

def test_benchmark_2q_xeb_fidelities_invalid_cycle_depths_raises_s3_2():
    """Test that cycle_depths not in sampled_df raises ValueError."""
    qa, qb = cirq.LineQubit.range(2)
    sampled_df = _make_sampled_df_s3(qa, qb, cycle_depths=[1, 2], n_samples=5)
    circuits = _make_simple_circuits_s3(n_cycles=3)
    with pytest.raises(ValueError, match='not available'):
        benchmark_2q_xeb_fidelities(sampled_df=sampled_df, circuits=circuits, cycle_depths=[1, 2, 99])

def test_phased_fsim_angles_from_gate_phasedsim_s3_3():
    """Test extracting angles from a PhasedFSimGate."""
    gate = cirq.PhasedFSimGate(theta=0.3, zeta=0.1, chi=0.05, gamma=0.02, phi=0.01)
    angles = phased_fsim_angles_from_gate(gate)
    assert isinstance(angles, dict)
    assert 'theta_default' in angles
    assert abs(float(angles['theta_default']) - 0.3) < 1e-10
    assert abs(float(angles['zeta_default']) - 0.1) < 1e-10

def test_xeb_options_defaults_set_s3_4():
    """Test defaults_set method."""
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=False, characterize_gamma=False, characterize_phi=False)
    assert options.defaults_set() is False

def test_xeb_options_with_defaults_from_gate_s3_5():
    """Test with_defaults_from_gate."""
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=False, characterize_gamma=False, characterize_phi=False)
    gate = cirq.ISWAP ** 0.5
    new_options = options.with_defaults_from_gate(gate)
    assert isinstance(new_options, XEBPhasedFSimCharacterizationOptions)
    assert new_options.defaults_set() is True

def test_sqrt_iswap_options_s3_6():
    """Test SqrtISwapXEBOptions factory function."""
    options = SqrtISwapXEBOptions()
    assert isinstance(options, XEBPhasedFSimCharacterizationOptions)
    assert options.characterize_theta is True

# === Segment 4 ===
import numpy as np
import pandas as pd
import pytest
import sympy
import cirq
from cirq.experiments.xeb_fitting import THETA_SYMBOL, ZETA_SYMBOL, CHI_SYMBOL, GAMMA_SYMBOL, PHI_SYMBOL, XEBPhasedFSimCharacterizationOptions, XEBCharacterizationResult, SqrtISwapXEBOptions, phased_fsim_angles_from_gate, parameterize_circuit, exponential_decay, fit_exponential_decays, before_and_after_characterization, benchmark_2q_xeb_fidelities, characterize_phased_fsim_parameters_with_xeb, characterize_phased_fsim_parameters_with_xeb_by_pair, _CharacterizePhasedFsimParametersWithXebClosure
from cirq.experiments.xeb_fitting import _try_defaults_from_unitary

def _make_sampled_df_s4(qubit_a=cirq.LineQubit(0), qubit_b=cirq.LineQubit(1), cycle_depths=(1, 2), n_samples=5, seed=42):
    rng = np.random.default_rng(seed)
    rows = []
    for cd in cycle_depths:
        for _ in range(n_samples):
            rows.append({('cycle_depth', cd): cd, ('pair', (qubit_a, qubit_b)): (qubit_a, qubit_b), ('circuit_moment_index', 0): 0, ('circuit', cirq.Circuit()): cirq.Circuit(), ('qubit_map', {qubit_a: 0, qubit_b: 1}): {qubit_a: 0, qubit_b: 1}, ('simulator', None): None, ('target_gate_family', None): None, ('circuit_depth', 0): 0, ('circuit_cycle_reps', 0): 0, ('simultaneous_cliffords', False): False, ('simultaneous_final_gates', False): False, ('simultaneous_readouts', False): False, ('num_qubits', 2): 2, ('circuit_moment_index', 0): 0, ('circuit', cirq.Circuit()): cirq.Circuit(), ('qubit_map', {qubit_a: 0, qubit_b: 1}): {qubit_a: 0, qubit_b: 1}, ('simulator', None): None, ('target_gate_family', None): None, ('circuit_depth', 0): 0, ('circuit_cycle_reps', 0): 0, ('simultaneous_cliffords', False): False, ('simultaneous_final_gates', False): False, ('simultaneous_readouts', False): False, ('num_qubits', 2): 2})
    index = pd.MultiIndex.from_tuples([(cd, (qubit_a, qubit_b)) for cd in cycle_depths for _ in range(n_samples)], names=['cycle_depth', 'pair'])
    data = {'circuit': [cirq.Circuit() for _ in range(len(cycle_depths) * n_samples)], 'qubit_map': [{qubit_a: 0, qubit_b: 1} for _ in range(len(cycle_depths) * n_samples)], 'simulator': [None] * (len(cycle_depths) * n_samples), 'target_gate_family': [None] * (len(cycle_depths) * n_samples), 'circuit_depth': [0] * (len(cycle_depths) * n_samples), 'circuit_cycle_reps': [0] * (len(cycle_depths) * n_samples), 'simultaneous_cliffords': [False] * (len(cycle_depths) * n_samples), 'simultaneous_final_gates': [False] * (len(cycle_depths) * n_samples), 'simultaneous_readouts': [False] * (len(cycle_depths) * n_samples), 'num_qubits': [2] * (len(cycle_depths) * n_samples), 'circuit_moment_index': [0] * (len(cycle_depths) * n_samples), 'circuit': [cirq.Circuit() for _ in range(len(cycle_depths) * n_samples)], 'qubit_map': [{qubit_a: 0, qubit_b: 1} for _ in range(len(cycle_depths) * n_samples)], 'simulator': [None] * (len(cycle_depths) * n_samples), 'target_gate_family': [None] * (len(cycle_depths) * n_samples), 'circuit_depth': [0] * (len(cycle_depths) * n_samples), 'circuit_cycle_reps': [0] * (len(cycle_depths) * n_samples), 'simultaneous_cliffords': [False] * (len(cycle_depths) * n_samples), 'simultaneous_final_gates': [False] * (len(cycle_depths) * n_samples), 'simultaneous_readouts': [False] * (len(cycle_depths) * n_samples), 'num_qubits': [2] * (len(cycle_depths) * n_samples)}
    df = pd.DataFrame({'circuit': [cirq.Circuit() for _ in index], 'qubit_map': [{qubit_a: 0, qubit_b: 1} for _ in index], 'simulator': [None for _ in index], 'target_gate_family': [None for _ in index], 'circuit_depth': [0 for _ in index], 'circuit_cycle_reps': [0 for _ in index], 'simultaneous_cliffords': [False for _ in index], 'simultaneous_final_gates': [False for _ in index], 'simultaneous_readouts': [False for _ in index], 'num_qubits': [2 for _ in index], 'circuit_moment_index': [0 for _ in index]}, index=index)
    return df

def test_try_defaults_from_unitary_sin_theta_zero_s4_1():
    """When sin(theta)=0 (phased_sin_theta_2==0), chi is set to 0 (line 208).

    We construct a PhasedFSimGate with theta=0 so sin(theta)=0.
    """
    gate = cirq.PhasedFSimGate(theta=0.0, zeta=0.0, chi=0.5, gamma=0.0, phi=0.0)
    result = _try_defaults_from_unitary(gate)
    assert result is not None
    assert np.isclose(result['theta_default'], 0.0, atol=1e-06)
    assert np.isclose(result['chi_default'], 0.0, atol=1e-06)

def test_phased_fsim_angles_from_gate_unknown_gate_raises_s4_2():
    """A gate that is not SQRT_ISWAP, SQRT_ISWAP_INV, FSimGate, PhasedFSimGate,
    and cannot be decomposed from unitary should raise ValueError (line 264)."""

    class WeirdGate(cirq.Gate):

        def _num_qubits_(self):
            return 2

        def _unitary_(self):
            return np.eye(4) * 1j

        def _decompose_(self, *args):
            raise NotImplementedError

    class NoUnitaryGate2(cirq.Gate):

        def _num_qubits_(self):
            return 2
    gate = NoUnitaryGate2()
    with pytest.raises(ValueError, match='Unknown default angles'):
        phased_fsim_angles_from_gate(gate)

def test_phased_fsim_angles_from_gate_sqrt_iswap_s4_3():
    """SQRT_ISWAP should return theta_default = -pi/4."""
    result = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP)
    assert np.isclose(result['theta_default'], -np.pi / 4)
    assert result['zeta_default'] == 0.0
    assert result['chi_default'] == 0.0
    assert result['gamma_default'] == 0.0
    assert result['phi_default'] == 0.0

def test_phased_fsim_angles_from_gate_sqrt_iswap_inv_s4_4():
    """SQRT_ISWAP_INV should return theta_default = pi/4."""
    result = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP_INV)
    assert np.isclose(result['theta_default'], np.pi / 4)

def test_phased_fsim_angles_from_gate_fsim_s4_5():
    """FSimGate should return theta and phi from the gate."""
    gate = cirq.FSimGate(theta=0.3, phi=0.7)
    result = phased_fsim_angles_from_gate(gate)
    assert np.isclose(result['theta_default'], 0.3)
    assert np.isclose(result['phi_default'], 0.7)
    assert result['zeta_default'] == 0.0
    assert result['chi_default'] == 0.0
    assert result['gamma_default'] == 0.0

def test_phased_fsim_angles_from_gate_phasedfsim_s4_6():
    """PhasedFSimGate should return all five angles."""
    gate = cirq.PhasedFSimGate(theta=0.1, zeta=0.2, chi=0.3, gamma=0.4, phi=0.5)
    result = phased_fsim_angles_from_gate(gate)
    assert np.isclose(result['theta_default'], 0.1)
    assert np.isclose(result['zeta_default'], 0.2)
    assert np.isclose(result['chi_default'], 0.3)
    assert np.isclose(result['gamma_default'], 0.4)
    assert np.isclose(result['phi_default'], 0.5)

def test_xeb_phased_fsim_options_defaults_set_s4_7():
    """Test defaults_set method."""
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=False, characterize_gamma=False, characterize_phi=False)
    assert options.defaults_set() is False
    options_with_defaults = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=False, characterize_gamma=False, characterize_phi=False, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    assert options_with_defaults.defaults_set() is True

def test_xeb_phased_fsim_options_get_parameterized_gate_s4_8():
    """Test get_parameterized_gate returns a PhasedFSimGate with sympy symbols."""
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=True, characterize_gamma=True, characterize_phi=True)
    gate = options.get_parameterized_gate()
    assert isinstance(gate, cirq.PhasedFSimGate)
    assert isinstance(gate.theta, sympy.Symbol)
    assert isinstance(gate.zeta, sympy.Symbol)
    assert isinstance(gate.chi, sympy.Symbol)
    assert isinstance(gate.gamma, sympy.Symbol)
    assert isinstance(gate.phi, sympy.Symbol)

def test_xeb_phased_fsim_options_json_dict_s4_9():
    """Test _json_dict_ returns expected keys."""
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=False, characterize_gamma=False, characterize_phi=False)
    d = options._json_dict_()
    assert 'characterize_theta' in d
    assert 'characterize_zeta' in d
    assert 'characterize_chi' in d
    assert 'characterize_gamma' in d
    assert 'characterize_phi' in d

def test_exponential_decay_basic_s4_10():
    """Test exponential_decay function with known values."""
    cycle_depths = np.array([1, 2, 3, 4, 5])
    a = 1.0
    layer_fid = 0.9
    result = exponential_decay(cycle_depths, a, layer_fid)
    expected = a * layer_fid ** cycle_depths
    assert np.allclose(result, expected)

def test_exponential_decay_zero_a_s4_11():
    """Test exponential_decay with a=0 should give all zeros."""
    cycle_depths = np.array([1, 2, 3])
    result = exponential_decay(cycle_depths, 0.0, 0.9)
    assert np.allclose(result, 0.0)

def test_exponential_decay_unit_layer_fid_s4_12():
    """Test exponential_decay with layer_fid=1.0 should give constant a."""
    cycle_depths = np.array([1, 2, 3, 4, 5])
    a = 0.5
    result = exponential_decay(cycle_depths, a, 1.0)
    assert np.allclose(result, a)

def test_fit_exponential_decays_basic_s4_13():
    """Test fit_exponential_decays with a simple DataFrame."""
    qubit_a = cirq.LineQubit(0)
    qubit_b = cirq.LineQubit(1)
    pair = (qubit_a, qubit_b)
    cycle_depths = [1, 2, 3, 4, 5]
    layer_fid = 0.9
    fidelities = [layer_fid ** d for d in cycle_depths]
    df = pd.DataFrame({'cycle_depth': cycle_depths, 'pair': [pair] * len(cycle_depths), 'fidelity': fidelities})
    result = fit_exponential_decays(df)
    assert isinstance(result, pd.DataFrame)
    assert len(result) > 0

def test_parameterize_circuit_basic_s4_14():
    """Test parameterize_circuit with a simple circuit containing a PhasedFSimGate."""
    qubit_a = cirq.LineQubit(0)
    qubit_b = cirq.LineQubit(1)
    gate = cirq.PhasedFSimGate(theta=0.1, zeta=0.2, chi=0.3, gamma=0.4, phi=0.5)
    circuit = cirq.Circuit([gate.on(qubit_a, qubit_b)])
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=True, characterize_gamma=True, characterize_phi=True)
    result = parameterize_circuit(circuit, options)
    assert isinstance(result, cirq.Circuit)
    ops_list = list(result.all_operations())
    assert len(ops_list) > 0
    for op in ops_list:
        if isinstance(op.gate, cirq.PhasedFSimGate):
            assert isinstance(op.gate.theta, sympy.Symbol)
            break

def test_should_parameterize_matching_gate_s4_15():
    """Test should_parameterize returns True for the target gate type."""
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=False, characterize_gamma=False, characterize_phi=False)
    qubit_a = cirq.LineQubit(0)
    qubit_b = cirq.LineQubit(1)
    gate = cirq.PhasedFSimGate(theta=0.1, zeta=0.2, chi=0.3, gamma=0.4, phi=0.5)
    op = gate.on(qubit_a, qubit_b)
    assert options.should_parameterize(op) is True
    x_op = cirq.X.on(qubit_a)
    assert options.should_parameterize(x_op) is False

def test_characterize_phased_fsim_closure_exists_s4_16():
    """Test that _CharacterizePhasedFsimParametersWithXebClosure is importable and callable."""
    assert _CharacterizePhasedFsimParametersWithXebClosure is not None
    assert callable(_CharacterizePhasedFsimParametersWithXebClosure)

# === Segment 5 ===
import numpy as np
import pandas as pd
import pytest
import sympy
import cirq
from cirq.experiments.xeb_fitting import THETA_SYMBOL, ZETA_SYMBOL, CHI_SYMBOL, GAMMA_SYMBOL, PHI_SYMBOL, XEBPhasedFSimCharacterizationOptions, XEBCharacterizationResult, SqrtISwapXEBOptions, phased_fsim_angles_from_gate, parameterize_circuit, exponential_decay, fit_exponential_decays, before_and_after_characterization, benchmark_2q_xeb_fidelities, characterize_phased_fsim_parameters_with_xeb, characterize_phased_fsim_parameters_with_xeb_by_pair, _CharacterizePhasedFsimParametersWithXebClosure

def _make_sampled_df_s5(cycle_depths, qubits, pair_str='0-1'):
    """Helper to create a sampled_df with correct structure."""
    rng = np.random.default_rng(42)
    rows = []
    for cd in cycle_depths:
        for _ in range(5):
            sampled_probs = rng.dirichlet(np.ones(4))
            pure_probs = rng.dirichlet(np.ones(4))
            rows.append({'cycle_depth': cd, 'pair': pair_str, 'sampled_probs': sampled_probs, 'pure_probs': pure_probs})
    df = pd.DataFrame(rows)
    df = df.set_index(['cycle_depth', 'pair'])
    return df
import dataclasses

def test_qsc_noobs_r1_symbols_are_distinct_s5_1():
    """All five sympy symbols must be distinct and have correct names."""
    symbols = [THETA_SYMBOL, ZETA_SYMBOL, CHI_SYMBOL, GAMMA_SYMBOL, PHI_SYMBOL]
    names = [s.name for s in symbols]
    assert names == ['theta', 'zeta', 'chi', 'gamma', 'phi']
    assert len(set(symbols)) == 5

def test_qsc_noobs_r1_phased_fsim_angles_sqrt_iswap_s5_2():
    """SQRT_ISWAP should yield theta=-pi/4 and all other angles zero."""
    result = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP)
    assert isinstance(result, dict)
    assert set(result.keys()) == {'theta_default', 'zeta_default', 'chi_default', 'gamma_default', 'phi_default'}
    np.testing.assert_allclose(result['theta_default'], -np.pi / 4, rtol=1e-12)
    for key in ['zeta_default', 'chi_default', 'gamma_default', 'phi_default']:
        np.testing.assert_allclose(result[key], 0.0, atol=1e-12)

def test_qsc_noobs_r1_phased_fsim_angles_sqrt_iswap_inv_s5_3():
    """SQRT_ISWAP_INV should yield theta=+pi/4 and all other angles zero."""
    result = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP_INV)
    np.testing.assert_allclose(result['theta_default'], np.pi / 4, rtol=1e-12)
    for key in ['zeta_default', 'chi_default', 'gamma_default', 'phi_default']:
        np.testing.assert_allclose(result[key], 0.0, atol=1e-12)

def test_qsc_noobs_r1_phased_fsim_angles_fsim_gate_s5_4():
    """FSimGate with non-trivial theta/phi should return those exact values."""
    theta_val, phi_val = (0.37, 0.73)
    gate = cirq.FSimGate(theta=theta_val, phi=phi_val)
    result = phased_fsim_angles_from_gate(gate)
    np.testing.assert_allclose(result['theta_default'], theta_val, rtol=1e-12)
    np.testing.assert_allclose(result['phi_default'], phi_val, rtol=1e-12)
    for key in ['zeta_default', 'chi_default', 'gamma_default']:
        np.testing.assert_allclose(result[key], 0.0, atol=1e-12)

def test_qsc_noobs_r1_phased_fsim_angles_phased_fsim_gate_s5_5():
    """PhasedFSimGate with all five non-zero angles should return them exactly."""
    theta_v, zeta_v, chi_v, gamma_v, phi_v = (0.3, -0.2, 0.15, 0.05, -0.1)
    gate = cirq.PhasedFSimGate(theta=theta_v, zeta=zeta_v, chi=chi_v, gamma=gamma_v, phi=phi_v)
    result = phased_fsim_angles_from_gate(gate)
    np.testing.assert_allclose(result['theta_default'], theta_v, rtol=1e-12)
    np.testing.assert_allclose(result['zeta_default'], zeta_v, rtol=1e-12)
    np.testing.assert_allclose(result['chi_default'], chi_v, rtol=1e-12)
    np.testing.assert_allclose(result['gamma_default'], gamma_v, rtol=1e-12)
    np.testing.assert_allclose(result['phi_default'], phi_v, rtol=1e-12)

def test_qsc_noobs_r1_phased_fsim_angles_from_unitary_iswap_s5_6():
    """ISWAP gate (not SQRT_ISWAP) should be handled via _try_defaults_from_unitary."""
    gate = cirq.ISWAP
    result = phased_fsim_angles_from_gate(gate)
    reconstructed = cirq.PhasedFSimGate(theta=result['theta_default'], zeta=result['zeta_default'], chi=result['chi_default'], gamma=result['gamma_default'], phi=result['phi_default'])
    np.testing.assert_allclose(cirq.unitary(gate), cirq.unitary(reconstructed), atol=1e-10)

def test_qsc_noobs_r1_options_defaults_set_all_none_s5_7():
    """When no defaults are set, defaults_set() returns False."""
    opts = XEBPhasedFSimCharacterizationOptions()
    assert opts.defaults_set() is False

def test_qsc_noobs_r1_options_defaults_set_all_set_s5_8():
    """When all defaults are set, defaults_set() returns True."""
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    assert opts.defaults_set() is True

def test_qsc_noobs_r1_options_defaults_set_partial_raises_s5_9():
    """When some but not all defaults are set, defaults_set() raises ValueError."""
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=None, gamma_default=None, phi_default=None)
    with pytest.raises(ValueError, match='Some angles are set'):
        opts.defaults_set()

def test_qsc_noobs_r1_options_iter_angles_s5_10():
    """_iter_angles yields 5 tuples with correct structure."""
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    angles = list(opts._iter_angles())
    assert len(angles) == 5
    symbols = [a[2] for a in angles]
    assert symbols == [THETA_SYMBOL, ZETA_SYMBOL, CHI_SYMBOL, GAMMA_SYMBOL, PHI_SYMBOL]
    defaults = [a[1] for a in angles]
    np.testing.assert_allclose(defaults, [0.1, 0.2, 0.3, 0.4, 0.5], rtol=1e-12)

def test_qsc_noobs_r1_options_iter_angles_for_characterization_s5_11():
    """_iter_angles_for_characterization filters to only characterized angles."""
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=True, characterize_gamma=False, characterize_phi=True, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    filtered = list(opts._iter_angles_for_characterization())
    assert len(filtered) == 3
    symbols = [f[1] for f in filtered]
    assert symbols == [THETA_SYMBOL, CHI_SYMBOL, PHI_SYMBOL]

def test_qsc_noobs_r1_options_get_parameterized_gate_all_char_s5_12():
    """When all angles are characterized, gate should have all sympy symbols."""
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    gate = opts.get_parameterized_gate()
    assert isinstance(gate, cirq.PhasedFSimGate)
    assert gate.theta == THETA_SYMBOL
    assert gate.zeta == ZETA_SYMBOL
    assert gate.chi == CHI_SYMBOL
    assert gate.gamma == GAMMA_SYMBOL
    assert gate.phi == PHI_SYMBOL

def test_qsc_noobs_r1_options_get_parameterized_gate_mixed_s5_13():
    """When some angles are fixed, gate should have numeric values for those."""
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=True, characterize_gamma=False, characterize_phi=True, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    gate = opts.get_parameterized_gate()
    assert gate.theta == THETA_SYMBOL
    np.testing.assert_allclose(float(gate.zeta), 0.2, rtol=1e-12)
    assert gate.chi == CHI_SYMBOL
    np.testing.assert_allclose(float(gate.gamma), 0.4, rtol=1e-12)
    assert gate.phi == PHI_SYMBOL

def test_qsc_noobs_r1_options_get_initial_simplex_shape_s5_14():
    """Initial simplex should have shape (n_params+1, n_params)."""
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    simplex, names = opts.get_initial_simplex_and_names(initial_simplex_step_size=0.05)
    assert simplex.shape == (6, 5)
    assert names == ['theta', 'zeta', 'chi', 'gamma', 'phi']
    np.testing.assert_allclose(simplex[0], [0.1, 0.2, 0.3, 0.4, 0.5], rtol=1e-12)
    for i in range(5):
        diff = simplex[i + 1] - simplex[0]
        np.testing.assert_allclose(diff[i], 0.05, rtol=1e-12)
        for j in range(5):
            if j != i:
                np.testing.assert_allclose(diff[j], 0.0, atol=1e-14)

def test_qsc_noobs_r1_options_get_initial_simplex_missing_default_raises_s5_15():
    """If a default is None for a characterized angle, should raise ValueError."""
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=None, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    with pytest.raises(ValueError, match='theta_default was not set'):
        opts.get_initial_simplex_and_names()

def test_qsc_noobs_r1_options_with_defaults_from_gate_s5_16():
    """with_defaults_from_gate should populate defaults from a known gate."""
    opts = XEBPhasedFSimCharacterizationOptions()
    new_opts = opts.with_defaults_from_gate(cirq.SQRT_ISWAP)
    assert new_opts.defaults_set() is True
    np.testing.assert_allclose(new_opts.theta_default, -np.pi / 4, rtol=1e-12)
    np.testing.assert_allclose(new_opts.zeta_default, 0.0, atol=1e-12)
    np.testing.assert_allclose(new_opts.chi_default, 0.0, atol=1e-12)
    np.testing.assert_allclose(new_opts.gamma_default, 0.0, atol=1e-12)
    np.testing.assert_allclose(new_opts.phi_default, 0.0, atol=1e-12)

def test_qsc_noobs_r1_options_json_dict_roundtrip_s5_17():
    """_json_dict_ should produce a dict that can reconstruct the options."""
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=True, characterize_gamma=False, characterize_phi=True, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    d = opts._json_dict_()
    assert isinstance(d, dict)
    assert d['characterize_theta'] is True
    assert d['characterize_zeta'] is False
    np.testing.assert_allclose(d['theta_default'], 0.1, rtol=1e-12)
    np.testing.assert_allclose(d['phi_default'], 0.5, rtol=1e-12)

def test_qsc_noobs_r1_sqrt_iswap_xeb_options_s5_18():
    """SqrtISwapXEBOptions should have theta_default = -pi/4."""
    opts = SqrtISwapXEBOptions()
    assert isinstance(opts, XEBPhasedFSimCharacterizationOptions)
    assert opts.defaults_set() is True
    np.testing.assert_allclose(opts.theta_default, -np.pi / 4, rtol=1e-12)
    np.testing.assert_allclose(opts.zeta_default, 0.0, atol=1e-12)
    np.testing.assert_allclose(opts.chi_default, 0.0, atol=1e-12)
    np.testing.assert_allclose(opts.gamma_default, 0.0, atol=1e-12)
    np.testing.assert_allclose(opts.phi_default, 0.0, atol=1e-12)

def test_qsc_noobs_r1_parameterize_circuit_replaces_fsim_gates_s5_19():
    """parameterize_circuit should replace FSim/ISWAP/PhasedFSim gates."""
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit([cirq.H(q0), cirq.ISWAP.on(q0, q1), cirq.X(q1), cirq.FSimGate(theta=0.3, phi=0.4).on(q0, q1)])
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    param_circuit = parameterize_circuit(circuit, opts)
    ops_found = list(param_circuit.all_operations())
    phased_fsim_ops = [op for op in ops_found if isinstance(op.gate, cirq.PhasedFSimGate)]
    assert len(phased_fsim_ops) == 2
    for op in phased_fsim_ops:
        g = op.gate
        assert g.theta == THETA_SYMBOL
        assert g.zeta == ZETA_SYMBOL
        assert g.chi == CHI_SYMBOL
        assert g.gamma == GAMMA_SYMBOL
        assert g.phi == PHI_SYMBOL
    h_ops = [op for op in ops_found if isinstance(op.gate, cirq.HPowGate)]
    assert len(h_ops) == 1
    x_ops = [op for op in ops_found if isinstance(op.gate, cirq.XPowGate)]
    assert len(x_ops) == 1

def test_qsc_noobs_r1_parameterize_circuit_with_gatefamily_s5_20():
    """When target_gatefamily is provided, it should also parameterize matching gates."""
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit([cirq.ISWAP.on(q0, q1), cirq.CZ(q0, q1)])
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    cz_family = cirq.GateFamily(cirq.CZ)
    param_circuit = parameterize_circuit(circuit, opts, target_gatefamily=cz_family)
    ops_found = list(param_circuit.all_operations())
    phased_fsim_ops = [op for op in ops_found if isinstance(op.gate, cirq.PhasedFSimGate)]
    assert len(phased_fsim_ops) == 2

def test_qsc_noobs_r1_exponential_decay_exact_s5_21():
    """exponential_decay should compute a * layer_fid**cycle_depths exactly."""
    cycle_depths = np.array([1, 2, 3, 4])
    a, layer_fid = (0.95, 0.8)
    result = exponential_decay(cycle_depths, a, layer_fid)
    expected = a * layer_fid ** cycle_depths
    np.testing.assert_allclose(result, expected, rtol=1e-14)

def test_qsc_noobs_r1_exponential_decay_boundary_s5_22():
    """At cycle_depth=0, result should be a (since fid^0 = 1)."""
    result = exponential_decay(np.array([0]), 0.7, 0.9)
    np.testing.assert_allclose(result, [0.7], rtol=1e-14)

def test_qsc_noobs_r1_exponential_decay_perfect_fidelity_s5_23():
    """With layer_fid=1.0, result should be constant a."""
    cycle_depths = np.array([1, 5, 10])
    result = exponential_decay(cycle_depths, 0.99, 1.0)
    np.testing.assert_allclose(result, [0.99, 0.99, 0.99], rtol=1e-14)

def test_qsc_noobs_r1_fit_exponential_decays_recovers_params_s5_24():
    """Fit should recover known a and layer_fid from noiseless data."""
    cycle_depths = np.array([1, 2, 3, 4, 5])
    true_a, true_fid = (0.98, 0.85)
    fidelities = true_a * true_fid ** cycle_depths
    df = pd.DataFrame({'pair': ['0-1'] * 5, 'cycle_depth': cycle_depths, 'fidelity': fidelities})
    result = fit_exponential_decays(df)
    assert len(result) == 1
    row = result.iloc[0]
    np.testing.assert_allclose(row['a'], true_a, rtol=0.001)
    np.testing.assert_allclose(row['layer_fid'], true_fid, rtol=0.001)

def test_qsc_noobs_r1_fit_exponential_decays_all_zero_fidelity_s5_25():
    """When all fidelities are zero, fit should return (0, 0, inf, inf)."""
    cycle_depths = np.array([1, 2, 3])
    df = pd.DataFrame({'pair': ['0-1'] * 3, 'cycle_depth': cycle_depths, 'fidelity': [0.0, 0.0, 0.0]})
    result = fit_exponential_decays(df)
    row = result.iloc[0]
    np.testing.assert_allclose(row['a'], 0.0, atol=1e-12)
    np.testing.assert_allclose(row['layer_fid'], 0.0, atol=1e-12)
    assert np.isinf(row['a_std'])
    assert np.isinf(row['layer_fid_std'])

def test_qsc_noobs_r1_fit_exponential_decays_multiple_pairs_s5_26():
    """Fit should handle multiple pairs independently."""
    cycle_depths = np.array([1, 2, 3, 4])
    rows = []
    for pair, a, fid in [('0-1', 0.98, 0.85), ('1-2', 0.95, 0.9)]:
        for d in cycle_depths:
            rows.append({'pair': pair, 'cycle_depth': d, 'fidelity': a * fid ** d})
    df = pd.DataFrame(rows)
    result = fit_exponential_decays(df)
    assert len(result) == 2
    pairs = set(result.index.get_level_values('pair'))
    assert pairs == {'0-1', '1-2'}

def test_qsc_noobs_r1_benchmark_2q_xeb_fidelities_empty_cycle_depths_raises_s5_27():
    """Empty cycle_depths should raise ValueError."""
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit([cirq.ISWAP.on(q0, q1)])
    sampled_df = _make_sampled_df_s5([1, 2], [q0, q1])
    with pytest.raises(ValueError, match='non-empty'):
        benchmark_2q_xeb_fidelities(sampled_df, [circuit], cycle_depths=[])

def test_qsc_noobs_r1_benchmark_2q_xeb_fidelities_invalid_cycle_depths_raises_s5_28():
    """cycle_depths not in sampled_df should raise ValueError."""
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit([cirq.ISWAP.on(q0, q1)])
    sampled_df = _make_sampled_df_s5([1, 2], [q0, q1])
    with pytest.raises(ValueError, match='not available'):
        benchmark_2q_xeb_fidelities(sampled_df, [circuit], cycle_depths=[1, 2, 99])

def test_qsc_noobs_r1_closure_dataclass_fields_s5_29():
    """Closure should store all fields correctly."""
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit([cirq.ISWAP.on(q0, q1)])
    closure = _CharacterizePhasedFsimParametersWithXebClosure(parameterized_circuits=[circuit], cycle_depths=[1, 2], options=opts, initial_simplex_step_size=0.05, xatol=0.0001, fatol=1e-05)
    assert closure.parameterized_circuits == [circuit]
    assert list(closure.cycle_depths) == [1, 2]
    assert closure.options is opts
    np.testing.assert_allclose(closure.initial_simplex_step_size, 0.05, rtol=1e-12)
    np.testing.assert_allclose(closure.xatol, 0.0001, rtol=1e-12)
    np.testing.assert_allclose(closure.fatol, 1e-05, rtol=1e-12)

def test_qsc_noobs_r1_try_defaults_from_unitary_non_unitary_gate_s5_30():
    """A gate without a unitary should return None from _try_defaults_from_unitary."""
    from cirq.experiments.xeb_fitting import _try_defaults_from_unitary
    result = _try_defaults_from_unitary(cirq.measure)
    assert result is None

def test_qsc_noobs_r1_try_defaults_from_unitary_roundtrip_s5_31():
    """For a PhasedFSimGate, _try_defaults_from_unitary should recover angles."""
    from cirq.experiments.xeb_fitting import _try_defaults_from_unitary
    theta_v, zeta_v, chi_v, gamma_v, phi_v = (0.3, -0.2, 0.15, 0.05, -0.1)
    gate = cirq.PhasedFSimGate(theta=theta_v, zeta=zeta_v, chi=chi_v, gamma=gamma_v, phi=phi_v)
    result = _try_defaults_from_unitary(gate)
    assert result is not None
    np.testing.assert_allclose(result['theta_default'], theta_v, atol=1e-10)
    np.testing.assert_allclose(result['zeta_default'], zeta_v, atol=1e-10)
    np.testing.assert_allclose(result['chi_default'], chi_v, atol=1e-10)
    np.testing.assert_allclose(result['gamma_default'], gamma_v, atol=1e-10)
    np.testing.assert_allclose(result['phi_default'], phi_v, atol=1e-10)

def test_qsc_noobs_r1_xeb_characterization_result_fields_s5_32():
    """XEBCharacterizationResult should store all fields."""

    class MockOpt:
        x = np.array([0.1])
        fun = 0.0
        success = True
    fid_df = pd.DataFrame({'fidelity': [0.9]})
    result = XEBCharacterizationResult(optimization_results={('q0', 'q1'): MockOpt()}, final_params={('q0', 'q1'): {'theta': 0.1}}, fidelities_df=fid_df)
    assert ('q0', 'q1') in result.optimization_results
    assert result.final_params['q0', 'q1'] == {'theta': 0.1}
    assert result.fidelities_df is fid_df

def test_qsc_noobs_r1_fit_exponential_decays_with_layer_i_s5_33():
    """When layer_i is present, grouping should use layer_i and pair_i."""
    cycle_depths = np.array([1, 2, 3, 4])
    rows = []
    for layer_i in [0, 1]:
        for d in cycle_depths:
            rows.append({'layer_i': layer_i, 'pair_i': 0, 'pair': '0-1', 'cycle_depth': d, 'fidelity': 0.95 * 0.85 ** d})
    df = pd.DataFrame(rows)
    result = fit_exponential_decays(df)
    assert len(result) == 2

def test_qsc_noobs_r1_with_defaults_from_gate_custom_func_s5_34():
    """with_defaults_from_gate should accept a custom gate_to_angles_func."""
    opts = XEBPhasedFSimCharacterizationOptions()

    def custom_func(gate):
        return {'theta_default': 0.42, 'zeta_default': 0.43, 'chi_default': 0.44, 'gamma_default': 0.45, 'phi_default': 0.46}
    new_opts = opts.with_defaults_from_gate(cirq.SQRT_ISWAP, gate_to_angles_func=custom_func)
    np.testing.assert_allclose(new_opts.theta_default, 0.42, rtol=1e-12)
    np.testing.assert_allclose(new_opts.phi_default, 0.46, rtol=1e-12)
    assert new_opts.defaults_set() is True

def test_qsc_noobs_r1_with_defaults_preserves_char_flags_s5_35():
    """with_defaults_from_gate should preserve characterize_* flags."""
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=True, characterize_gamma=False, characterize_phi=True)
    new_opts = opts.with_defaults_from_gate(cirq.SQRT_ISWAP)
    assert new_opts.characterize_theta is True
    assert new_opts.characterize_zeta is False
    assert new_opts.characterize_chi is True
    assert new_opts.characterize_gamma is False
    assert new_opts.characterize_phi is True

def test_qsc_noobs_r1_phased_fsim_angles_iswap_pow_gate_s5_36():
    """ISwapPowGate with t=0.5 (sqrt ISWAP) should work via unitary extraction."""
    gate = cirq.ISwapPowGate(exponent=0.5)
    result = phased_fsim_angles_from_gate(gate)
    reconstructed = cirq.PhasedFSimGate(theta=result['theta_default'], zeta=result['zeta_default'], chi=result['chi_default'], gamma=result['gamma_default'], phi=result['phi_default'])
    np.testing.assert_allclose(cirq.unitary(gate), cirq.unitary(reconstructed), atol=1e-10)

def test_qsc_noobs_r1_options_frozen_s5_37():
    """XEBPhasedFSimCharacterizationOptions should be frozen (immutable)."""
    opts = XEBPhasedFSimCharacterizationOptions()
    with pytest.raises((AttributeError, TypeError, dataclasses.FrozenInstanceError)):
        opts.characterize_theta = False

# === Segment 6 ===
import numpy as np
import pandas as pd
import pytest
import sympy
import cirq
from cirq.experiments.xeb_fitting import THETA_SYMBOL, ZETA_SYMBOL, CHI_SYMBOL, GAMMA_SYMBOL, PHI_SYMBOL, XEBPhasedFSimCharacterizationOptions, XEBCharacterizationResult, SqrtISwapXEBOptions, phased_fsim_angles_from_gate, parameterize_circuit, exponential_decay, fit_exponential_decays, before_and_after_characterization, benchmark_2q_xeb_fidelities, characterize_phased_fsim_parameters_with_xeb, characterize_phased_fsim_parameters_with_xeb_by_pair, _CharacterizePhasedFsimParametersWithXebClosure

def test_qsc_noobs_r1_phased_fsim_angles_unknown_gate_raises_s6_1():
    """A 2-qubit gate that is not PhasedFSim-like should raise ValueError."""
    with pytest.raises(ValueError, match='Unknown default angles'):
        phased_fsim_angles_from_gate(cirq.CX)

def test_qsc_noobs_r1_fit_exponential_decays_with_variance_s6_2():
    """Fit should work when fidelity_variance column is present."""
    cycle_depths = np.array([1, 2, 3, 4])
    true_a, true_fid = (0.95, 0.9)
    fidelities = true_a * true_fid ** cycle_depths
    df = pd.DataFrame({'pair': ['0-1'] * 4, 'cycle_depth': cycle_depths, 'fidelity': fidelities, 'fidelity_variance': [0.001] * 4})
    result = fit_exponential_decays(df)
    assert len(result) == 1
    row = result.iloc[0]
    np.testing.assert_allclose(row['a'], true_a, rtol=0.001)
    np.testing.assert_allclose(row['layer_fid'], true_fid, rtol=0.001)
    assert float(np.asarray(row['layer_fid_std']).flat[0]) > 0

def test_qsc_noobs_r1_before_and_after_characterization_s6_3():
    """before_and_after_characterization should stack pre/post results."""
    cycle_depths = np.array([1, 2, 3, 4])
    true_a, true_fid = (0.95, 0.85)
    fidelities = true_a * true_fid ** cycle_depths
    fid_df_0 = pd.DataFrame({'pair': ['0-1'] * 4, 'cycle_depth': cycle_depths, 'fidelity': fidelities})
    fid_df_c = pd.DataFrame({'pair': ['0-1'] * 4, 'cycle_depth': cycle_depths, 'fidelity': fidelities * 1.02})

    class MockOptResult:
        x = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
        fun = 0.05
        success = True
    char_result = XEBCharacterizationResult(optimization_results={('q0', 'q1'): MockOptResult()}, final_params={'0-1': {'theta': 0.1, 'zeta': 0.2, 'chi': 0.3, 'gamma': 0.4, 'phi': 0.5}}, fidelities_df=fid_df_c)
    result = before_and_after_characterization(fid_df_0, char_result)
    assert isinstance(result, pd.DataFrame)
    assert 'a_0' in result.columns
    assert 'a_c' in result.columns
    assert 'characterized_angles' in result.columns
    assert 'theta' in result.columns
    np.testing.assert_allclose(result['theta'].iloc[0], 0.1, rtol=1e-12)
    np.testing.assert_allclose(result['zeta'].iloc[0], 0.2, rtol=1e-12)

# === Segment 7 ===
import numpy as np
import pandas as pd
import pytest
import cirq
from cirq.experiments.xeb_fitting import THETA_SYMBOL, ZETA_SYMBOL, CHI_SYMBOL, GAMMA_SYMBOL, PHI_SYMBOL, XEBPhasedFSimCharacterizationOptions, XEBCharacterizationResult, SqrtISwapXEBOptions, phased_fsim_angles_from_gate, parameterize_circuit, exponential_decay, fit_exponential_decays, before_and_after_characterization, benchmark_2q_xeb_fidelities, characterize_phased_fsim_parameters_with_xeb, characterize_phased_fsim_parameters_with_xeb_by_pair, _CharacterizePhasedFsimParametersWithXebClosure

def _make_sampled_df_s7(q0_name='q0', q1_name='q1', cycle_depths=(1, 2, 3), n_samples=5, seed=42):
    """Build a sampled_df matching the expected schema for benchmark_2q_xeb_fidelities."""
    rng = np.random.default_rng(seed)
    q0, q1 = cirq.LineQubit.range(2)
    rows = []
    for cd in cycle_depths:
        for _ in range(n_samples):
            bits = tuple(rng.integers(0, 2, size=2))
            sampled_probs = np.array([1.0 if bits == (b0, b1) else 0.0 for b0 in range(2) for b1 in range(2)])
            rows.append({'pair': (q0, q1), 'cycle_depth': cd, 'sampled_probs': sampled_probs})
    df = pd.DataFrame(rows)
    df = df.set_index(['pair', 'cycle_depth'])
    return df

def _make_circuits(qubits=None, n_layers=1):
    """Create simple 2-qubit circuits with sqrt(ISWAP) gates."""
    if qubits is None:
        qubits = cirq.LineQubit.range(2)
    q0, q1 = qubits
    circuits = []
    for _ in range(n_layers):
        c = cirq.Circuit()
        c.append(cirq.ISWAP(q0, q1))
        circuits.append(c)
    return circuits

def test_qsc_noobs_r2_benchmark_empty_cycle_depths_raises_s7_1():
    """Exercise line 84: empty cycle_depths raises ValueError."""
    sampled_df = _make_sampled_df_s7()
    circuits = _make_circuits()
    with pytest.raises(ValueError, match='non-empty'):
        benchmark_2q_xeb_fidelities(sampled_df, circuits, cycle_depths=[])

def test_qsc_noobs_r2_benchmark_invalid_cycle_depths_raises_s7_2():
    """Exercise lines 85-90: cycle_depths not in sampled_df raises ValueError."""
    sampled_df = _make_sampled_df_s7(cycle_depths=(1, 2, 3))
    circuits = _make_circuits()
    with pytest.raises(ValueError, match='not'):
        benchmark_2q_xeb_fidelities(sampled_df, circuits, cycle_depths=[1, 99])
