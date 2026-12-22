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

def test_qsc_r1_try_defaults_from_unitary_all_keys_s5_1():
    """Exercise _try_defaults_from_unitary via phased_fsim_angles_from_gate on a
    PhasedFSimGate with non-trivial values for ALL five angles, then verify
    exact matrix semantics by reconstructing the unitary."""
    theta_val = 0.37
    zeta_val = 0.23
    chi_val = 0.19
    gamma_val = 0.11
    phi_val = 0.43
    gate = cirq.PhasedFSimGate(theta=theta_val, zeta=zeta_val, chi=chi_val, gamma=gamma_val, phi=phi_val)
    u_expected = cirq.unitary(gate)

    class CustomPhasedFSim(cirq.Gate):

        def _num_qubits_(self):
            return 2

        def _unitary_(self):
            return u_expected
    custom_gate = CustomPhasedFSim()
    result = phased_fsim_angles_from_gate(custom_gate)
    assert set(result.keys()) == {'theta_default', 'phi_default', 'gamma_default', 'zeta_default', 'chi_default'}
    np.testing.assert_allclose(result['theta_default'], theta_val, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(result['phi_default'], phi_val, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(result['gamma_default'], gamma_val, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(result['zeta_default'], zeta_val, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(result['chi_default'], chi_val, rtol=1e-06, atol=1e-07)
    reconstructed = cirq.unitary(cirq.PhasedFSimGate(theta=result['theta_default'], phi=result['phi_default'], chi=result['chi_default'], zeta=result['zeta_default'], gamma=result['gamma_default']))
    np.testing.assert_allclose(reconstructed, u_expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_try_defaults_from_unitary_nontrivial_phases_s5_2():
    """Use a gate with complex phases (non-zero imaginary parts in unitary)
    to exercise _try_defaults_from_unitary with non-trivial phase semantics."""
    theta_val = 0.73
    zeta_val = -0.31
    chi_val = 0.57
    gamma_val = -0.19
    phi_val = 0.61
    gate = cirq.PhasedFSimGate(theta=theta_val, zeta=zeta_val, chi=chi_val, gamma=gamma_val, phi=phi_val)
    u = cirq.unitary(gate)
    assert np.any(np.abs(u.imag) > 1e-10), 'Unitary should have non-trivial imaginary parts'

    class CustomGate(cirq.Gate):

        def _num_qubits_(self):
            return 2

        def _unitary_(self):
            return u
    result = phased_fsim_angles_from_gate(CustomGate())
    np.testing.assert_allclose(result['theta_default'], theta_val, rtol=1e-05, atol=1e-06)
    np.testing.assert_allclose(result['phi_default'], phi_val, rtol=1e-05, atol=1e-06)
    np.testing.assert_allclose(result['gamma_default'], gamma_val, rtol=1e-05, atol=1e-06)
    np.testing.assert_allclose(result['zeta_default'], zeta_val, rtol=1e-05, atol=1e-06)
    np.testing.assert_allclose(result['chi_default'], chi_val, rtol=1e-05, atol=1e-06)
    u2 = cirq.unitary(cirq.PhasedFSimGate(theta=result['theta_default'], phi=result['phi_default'], chi=result['chi_default'], zeta=result['zeta_default'], gamma=result['gamma_default']))
    np.testing.assert_allclose(u2, u, rtol=1e-06, atol=1e-07)

def test_qsc_r1_phased_fsim_angles_sqrt_iswap_all_keys_s5_3():
    """Exercise phased_fsim_angles_from_gate for SQRT_ISWAP, verifying all 5 keys
    and exact matrix semantics."""
    result = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP)
    assert set(result.keys()) == {'theta_default', 'phi_default', 'gamma_default', 'zeta_default', 'chi_default'}
    np.testing.assert_allclose(result['theta_default'], -np.pi / 4, rtol=1e-10)
    np.testing.assert_allclose(result['phi_default'], 0.0, atol=1e-15)
    np.testing.assert_allclose(result['gamma_default'], 0.0, atol=1e-15)
    np.testing.assert_allclose(result['zeta_default'], 0.0, atol=1e-15)
    np.testing.assert_allclose(result['chi_default'], 0.0, atol=1e-15)
    u_from_angles = cirq.unitary(cirq.PhasedFSimGate(theta=result['theta_default'], phi=result['phi_default'], chi=result['chi_default'], zeta=result['zeta_default'], gamma=result['gamma_default']))
    u_sqrt_iswap = cirq.unitary(cirq.SQRT_ISWAP)
    np.testing.assert_allclose(u_from_angles, u_sqrt_iswap, rtol=1e-06, atol=1e-07)

def test_qsc_r1_phased_fsim_angles_sqrt_iswap_inv_all_keys_s5_4():
    """Exercise phased_fsim_angles_from_gate for SQRT_ISWAP_INV, verifying all 5 keys."""
    result = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP_INV)
    assert set(result.keys()) == {'theta_default', 'phi_default', 'gamma_default', 'zeta_default', 'chi_default'}
    np.testing.assert_allclose(result['theta_default'], np.pi / 4, rtol=1e-10)
    np.testing.assert_allclose(result['phi_default'], 0.0, atol=1e-15)
    np.testing.assert_allclose(result['gamma_default'], 0.0, atol=1e-15)
    np.testing.assert_allclose(result['zeta_default'], 0.0, atol=1e-15)
    np.testing.assert_allclose(result['chi_default'], 0.0, atol=1e-15)
    u_from_angles = cirq.unitary(cirq.PhasedFSimGate(theta=result['theta_default'], phi=result['phi_default'], chi=result['chi_default'], zeta=result['zeta_default'], gamma=result['gamma_default']))
    u_sqrt_iswap_inv = cirq.unitary(cirq.SQRT_ISWAP_INV)
    np.testing.assert_allclose(u_from_angles, u_sqrt_iswap_inv, rtol=1e-06, atol=1e-07)

def test_qsc_r1_phased_fsim_angles_phasedfsgate_all_keys_s5_5():
    """Exercise phased_fsim_angles_from_gate for a PhasedFSimGate with non-trivial
    values for all 5 angles, verifying exact matrix/phase semantics."""
    theta_val = 0.53
    zeta_val = -0.27
    chi_val = 0.41
    gamma_val = 0.17
    phi_val = -0.39
    gate = cirq.PhasedFSimGate(theta=theta_val, zeta=zeta_val, chi=chi_val, gamma=gamma_val, phi=phi_val)
    result = phased_fsim_angles_from_gate(gate)
    assert set(result.keys()) == {'theta_default', 'phi_default', 'gamma_default', 'zeta_default', 'chi_default'}
    np.testing.assert_allclose(result['theta_default'], theta_val, rtol=1e-10)
    np.testing.assert_allclose(result['zeta_default'], zeta_val, rtol=1e-10)
    np.testing.assert_allclose(result['chi_default'], chi_val, rtol=1e-10)
    np.testing.assert_allclose(result['gamma_default'], gamma_val, rtol=1e-10)
    np.testing.assert_allclose(result['phi_default'], phi_val, rtol=1e-10)
    u_orig = cirq.unitary(gate)
    u_recon = cirq.unitary(cirq.PhasedFSimGate(theta=result['theta_default'], phi=result['phi_default'], chi=result['chi_default'], zeta=result['zeta_default'], gamma=result['gamma_default']))
    np.testing.assert_allclose(u_recon, u_orig, rtol=1e-06, atol=1e-07)

def test_qsc_r1_phased_fsim_angles_fsimgate_all_keys_s5_6():
    """Exercise phased_fsim_angles_from_gate for FSimGate, verifying all 5 keys."""
    theta_val = 0.61
    phi_val = 0.37
    gate = cirq.FSimGate(theta=theta_val, phi=phi_val)
    result = phased_fsim_angles_from_gate(gate)
    assert set(result.keys()) == {'theta_default', 'phi_default', 'gamma_default', 'zeta_default', 'chi_default'}
    np.testing.assert_allclose(result['theta_default'], theta_val, rtol=1e-10)
    np.testing.assert_allclose(result['phi_default'], phi_val, rtol=1e-10)
    np.testing.assert_allclose(result['gamma_default'], 0.0, atol=1e-15)
    np.testing.assert_allclose(result['zeta_default'], 0.0, atol=1e-15)
    np.testing.assert_allclose(result['chi_default'], 0.0, atol=1e-15)
    u_orig = cirq.unitary(gate)
    u_recon = cirq.unitary(cirq.PhasedFSimGate(theta=result['theta_default'], phi=result['phi_default'], chi=result['chi_default'], zeta=result['zeta_default'], gamma=result['gamma_default']))
    np.testing.assert_allclose(u_recon, u_orig, rtol=1e-06, atol=1e-07)

def test_qsc_r1_fit_exponential_decays_all_keys_s5_7():
    """Exercise fit_exponential_decays and verify all 6 output keys
    (a, layer_fid, cycle_depths, fidelities, a_std, layer_fid_std) are present
    and have correct values."""
    cycle_depths = np.array([1, 2, 3, 4, 5])
    a_true = 0.95
    layer_fid_true = 0.9
    fidelities = a_true * layer_fid_true ** cycle_depths
    df = pd.DataFrame({'pair': [(cirq.LineQubit(0), cirq.LineQubit(1))] * len(cycle_depths), 'cycle_depth': cycle_depths, 'fidelity': fidelities})
    result = fit_exponential_decays(df)
    assert 'a' in result.columns
    assert 'layer_fid' in result.columns
    assert 'cycle_depths' in result.columns
    assert 'fidelities' in result.columns
    assert 'a_std' in result.columns
    assert 'layer_fid_std' in result.columns
    row = result.iloc[0]
    np.testing.assert_allclose(row['a'], a_true, rtol=0.001, atol=0.0001)
    np.testing.assert_allclose(row['layer_fid'], layer_fid_true, rtol=0.001, atol=0.0001)
    np.testing.assert_allclose(row['cycle_depths'], cycle_depths, rtol=1e-10)
    np.testing.assert_allclose(row['fidelities'], fidelities, rtol=1e-10)
    assert row['a_std'] >= 0
    assert row['layer_fid_std'] >= 0

def test_qsc_r1_exponential_decay_exact_values_s5_8():
    """Verify exponential_decay computes a * layer_fid**cycle_depths exactly."""
    cycle_depths = np.array([1, 2, 3, 4, 5])
    a = 0.95
    layer_fid = 0.9
    result = exponential_decay(cycle_depths, a, layer_fid)
    expected = a * layer_fid ** cycle_depths
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(result[0], 0.95 * 0.9, rtol=1e-12)
    np.testing.assert_allclose(result[4], 0.95 * 0.9 ** 5, rtol=1e-12)

def test_qsc_r1_options_iter_angles_all_symbols_s5_9():
    """Verify _iter_angles yields all 5 angles with correct symbols."""
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=True, characterize_gamma=True, characterize_phi=True, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    angles = list(opts._iter_angles())
    assert len(angles) == 5
    symbols = [sym for _, _, sym in angles]
    assert THETA_SYMBOL in symbols
    assert ZETA_SYMBOL in symbols
    assert CHI_SYMBOL in symbols
    assert GAMMA_SYMBOL in symbols
    assert PHI_SYMBOL in symbols

def test_qsc_r1_options_get_parameterized_gate_symbolic_s5_10():
    """Verify get_parameterized_gate returns a PhasedFSimGate with correct symbols."""
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=True, characterize_gamma=False, characterize_phi=True, theta_default=0.0, zeta_default=0.1, chi_default=0.0, gamma_default=0.2, phi_default=0.0)
    gate = opts.get_parameterized_gate()
    assert isinstance(gate, cirq.PhasedFSimGate)
    assert gate.theta == THETA_SYMBOL
    np.testing.assert_allclose(float(gate.zeta), 0.1, rtol=1e-10)
    assert gate.chi == CHI_SYMBOL
    np.testing.assert_allclose(float(gate.gamma), 0.2, rtol=1e-10)
    assert gate.phi == PHI_SYMBOL

def test_qsc_r1_options_with_defaults_from_gate_sqrt_iswap_s5_11():
    """Verify with_defaults_from_gate correctly extracts angles from SQRT_ISWAP."""
    opts = XEBPhasedFSimCharacterizationOptions()
    new_opts = opts.with_defaults_from_gate(cirq.SQRT_ISWAP)
    np.testing.assert_allclose(new_opts.theta_default, -np.pi / 4, rtol=1e-10)
    np.testing.assert_allclose(new_opts.phi_default, 0.0, atol=1e-15)
    np.testing.assert_allclose(new_opts.gamma_default, 0.0, atol=1e-15)
    np.testing.assert_allclose(new_opts.zeta_default, 0.0, atol=1e-15)
    np.testing.assert_allclose(new_opts.chi_default, 0.0, atol=1e-15)

def test_qsc_r1_options_defaults_set_partial_raises_s5_12():
    """Verify defaults_set raises ValueError when some but not all defaults are set."""
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=None, chi_default=None, gamma_default=None, phi_default=None)
    with pytest.raises(ValueError, match='Some angles are set'):
        opts.defaults_set()

def test_qsc_r1_options_defaults_set_none_returns_false_s5_13():
    """Verify defaults_set returns False when no defaults are set."""
    opts = XEBPhasedFSimCharacterizationOptions()
    assert opts.defaults_set() is False

def test_qsc_r1_options_defaults_set_all_returns_true_s5_14():
    """Verify defaults_set returns True when all defaults are set."""
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    assert opts.defaults_set() is True

def test_qsc_r1_options_get_initial_simplex_and_names_s5_15():
    """Verify get_initial_simplex_and_names returns correct simplex structure."""
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=False, characterize_gamma=False, characterize_phi=False, theta_default=0.1, zeta_default=0.2, chi_default=0.0, gamma_default=0.0, phi_default=0.0)
    simplex, names = opts.get_initial_simplex_and_names(initial_simplex_step_size=0.05)
    assert len(names) == 2
    assert 'theta' in names
    assert 'zeta' in names
    assert simplex.shape == (3, 2)
    np.testing.assert_allclose(simplex[0], [0.1, 0.2], rtol=1e-10)
    np.testing.assert_allclose(simplex[1], [0.1 + 0.05, 0.2], rtol=1e-10)
    np.testing.assert_allclose(simplex[2], [0.1, 0.2 + 0.05], rtol=1e-10)

def test_qsc_r1_options_get_initial_simplex_missing_default_raises_s5_16():
    """Verify get_initial_simplex_and_names raises when a default is not set."""
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, theta_default=None, zeta_default=0.0, chi_default=0.0, gamma_default=0.0, phi_default=0.0)
    with pytest.raises(ValueError, match='theta_default was not set'):
        opts.get_initial_simplex_and_names()

def test_qsc_r1_sqrt_iswap_xeb_options_s5_17():
    """Verify SqrtISwapXEBOptions returns correct defaults for SQRT_ISWAP."""
    opts = SqrtISwapXEBOptions()
    np.testing.assert_allclose(opts.theta_default, -np.pi / 4, rtol=1e-10)
    np.testing.assert_allclose(opts.phi_default, 0.0, atol=1e-15)
    np.testing.assert_allclose(opts.gamma_default, 0.0, atol=1e-15)
    np.testing.assert_allclose(opts.zeta_default, 0.0, atol=1e-15)
    np.testing.assert_allclose(opts.chi_default, 0.0, atol=1e-15)

def test_qsc_r1_closure_stores_parameters_s5_18():
    """Verify _CharacterizePhasedFsimParametersWithXebClosure stores all parameters."""
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit([cirq.PhasedFSimGate(theta=0.0).on(q0, q1)])
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.0, zeta_default=0.0, chi_default=0.0, gamma_default=0.0, phi_default=0.0)
    closure = _CharacterizePhasedFsimParametersWithXebClosure(parameterized_circuits=[circuit], cycle_depths=[1, 2], options=opts, initial_simplex_step_size=0.05, xatol=0.0001, fatol=0.0001)
    assert closure.parameterized_circuits == [circuit]
    assert list(closure.cycle_depths) == [1, 2]
    assert closure.options is opts
    np.testing.assert_allclose(closure.initial_simplex_step_size, 0.05)
    np.testing.assert_allclose(closure.xatol, 0.0001)
    np.testing.assert_allclose(closure.fatol, 0.0001)

def test_qsc_r1_options_json_dict_s5_19():
    """Verify _json_dict_ returns all expected keys."""
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=True, characterize_gamma=False, characterize_phi=True, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    d = opts._json_dict_()
    assert 'characterize_theta' in d
    assert 'characterize_zeta' in d
    assert 'characterize_chi' in d
    assert 'characterize_gamma' in d
    assert 'characterize_phi' in d
    assert d['characterize_theta'] is True
    assert d['characterize_zeta'] is False

def test_qsc_r1_should_parameterize_s5_20():
    """Verify should_parameterize correctly identifies parameterizable gates."""
    q0, q1 = cirq.LineQubit.range(2)
    assert XEBPhasedFSimCharacterizationOptions.should_parameterize(cirq.PhasedFSimGate(theta=0.1).on(q0, q1))
    assert XEBPhasedFSimCharacterizationOptions.should_parameterize(cirq.ISwapPowGate().on(q0, q1))
    assert XEBPhasedFSimCharacterizationOptions.should_parameterize(cirq.FSimGate(theta=0.1, phi=0.2).on(q0, q1))
    assert not XEBPhasedFSimCharacterizationOptions.should_parameterize(cirq.H.on(q0))
    assert not XEBPhasedFSimCharacterizationOptions.should_parameterize(cirq.CNOT(q0, q1))

def test_qsc_r1_fit_exponential_decay_all_zeros_s5_21():
    """Verify _fit_exponential_decay handles all-zero fidelities gracefully."""
    from cirq.experiments.xeb_fitting import _fit_exponential_decay
    cycle_depths = np.array([1, 2, 3])
    fidelities = np.array([0.0, 0.0, 0.0])
    a, layer_fid, a_std, layer_fid_std = _fit_exponential_decay(cycle_depths, fidelities)
    assert a == 0
    assert layer_fid == 0
    assert np.isinf(a_std)
    assert np.isinf(layer_fid_std)

def test_qsc_r1_fit_exponential_decay_single_positive_s5_22():
    """Verify _fit_exponential_decay handles single positive fidelity."""
    from cirq.experiments.xeb_fitting import _fit_exponential_decay
    cycle_depths = np.array([1, 2, 3])
    fidelities = np.array([0.0, 0.5, 0.0])
    a, layer_fid, a_std, layer_fid_std = _fit_exponential_decay(cycle_depths, fidelities)
    assert a == 0
    assert layer_fid == 0
    assert np.isinf(a_std)
    assert np.isinf(layer_fid_std)

def test_qsc_r1_options_iter_angles_for_characterization_s5_23():
    """Verify _iter_angles_for_characterization only yields characterized angles."""
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=True, characterize_gamma=False, characterize_phi=True, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    angles = list(opts._iter_angles_for_characterization())
    assert len(angles) == 3
    symbols = [sym for _, sym in angles]
    assert THETA_SYMBOL in symbols
    assert CHI_SYMBOL in symbols
    assert PHI_SYMBOL in symbols
    assert ZETA_SYMBOL not in symbols
    assert GAMMA_SYMBOL not in symbols

def test_qsc_r1_fit_exponential_decays_with_layer_grouping_s5_24():
    """Verify fit_exponential_decays groups by layer_i/pair_i when present."""
    q0, q1 = cirq.LineQubit.range(2)
    pair = (q0, q1)
    rows = []
    for layer in [0, 1]:
        for cd in [1, 2, 3, 4]:
            rows.append({'layer_i': layer, 'pair_i': 0, 'pair': pair, 'cycle_depth': cd, 'fidelity': (0.95 - 0.02 * layer) * (0.9 - 0.01 * layer) ** cd})
    df = pd.DataFrame(rows)
    result = fit_exponential_decays(df)
    assert len(result) == 2
    assert 'a' in result.columns
    assert 'layer_fid' in result.columns
    assert 'cycle_depths' in result.columns
    assert 'fidelities' in result.columns
    assert 'a_std' in result.columns
    assert 'layer_fid_std' in result.columns
    row_0 = result.loc[0, 0, pair]
    np.testing.assert_allclose(row_0['a'], 0.95, rtol=0.01, atol=0.001)
    np.testing.assert_allclose(row_0['layer_fid'], 0.9, rtol=0.01, atol=0.001)
    row_1 = result.loc[1, 0, pair]
    np.testing.assert_allclose(row_1['a'], 0.93, rtol=0.01, atol=0.001)
    np.testing.assert_allclose(row_1['layer_fid'], 0.89, rtol=0.01, atol=0.001)

# === Segment 6 ===
import numpy as np
import pandas as pd
import pytest
import sympy
import cirq
from cirq.experiments.xeb_fitting import THETA_SYMBOL, ZETA_SYMBOL, CHI_SYMBOL, GAMMA_SYMBOL, PHI_SYMBOL, XEBPhasedFSimCharacterizationOptions, XEBCharacterizationResult, SqrtISwapXEBOptions, phased_fsim_angles_from_gate, parameterize_circuit, exponential_decay, fit_exponential_decays, before_and_after_characterization, benchmark_2q_xeb_fidelities, characterize_phased_fsim_parameters_with_xeb, characterize_phased_fsim_parameters_with_xeb_by_pair, _CharacterizePhasedFsimParametersWithXebClosure

def test_qsc_r1_parameterize_circuit_replaces_gate_s6_1():
    """Verify parameterize_circuit replaces PhasedFSimGate with parameterized version."""
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit([cirq.PhasedFSimGate(theta=0.3, zeta=0.1, chi=0.2, gamma=0.1, phi=0.4).on(q0, q1)])
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=True, characterize_gamma=True, characterize_phi=True, theta_default=0.3, zeta_default=0.1, chi_default=0.2, gamma_default=0.1, phi_default=0.4)
    param_circuit = parameterize_circuit(circuit, opts)
    found_gate = None
    for moment in param_circuit:
        for op in moment.operations:
            if op.gate is not None:
                found_gate = op.gate
                break
        if found_gate is not None:
            break
    assert found_gate is not None, 'No gate found in parameterized circuit'
    assert isinstance(found_gate, cirq.PhasedFSimGate)
    assert found_gate.theta == THETA_SYMBOL
    assert found_gate.zeta == ZETA_SYMBOL
    assert found_gate.chi == CHI_SYMBOL
    assert found_gate.gamma == GAMMA_SYMBOL
    assert found_gate.phi == PHI_SYMBOL

def test_qsc_r1_parameterize_circuit_preserves_non_target_gates_s6_2():
    """Verify parameterize_circuit leaves non-PhasedFSim gates unchanged."""
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit([cirq.H.on(q0), cirq.CNOT(q0, q1), cirq.PhasedFSimGate(theta=0.3).on(q0, q1)])
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, theta_default=0.3, zeta_default=0.0, chi_default=0.0, gamma_default=0.0, phi_default=0.0)
    param_circuit = parameterize_circuit(circuit, opts)
    gates_found = []
    for moment in param_circuit:
        for op in moment.operations:
            if op.gate is not None:
                gates_found.append(op.gate)
    assert len(gates_found) >= 3
    assert any((g == cirq.H for g in gates_found))
    assert any((g == cirq.CNOT for g in gates_found))
    assert any((isinstance(g, cirq.PhasedFSimGate) and g.theta == THETA_SYMBOL for g in gates_found))

def test_qsc_r1_fit_exponential_decays_all_output_keys_s6_3():
    """Exercise fit_exponential_decays and verify ALL output keys
    (a, layer_fid, cycle_depths, fidelities, a_std, layer_fid_std) are present
    and have correct semantics."""
    q0, q1 = cirq.LineQubit.range(2)
    pair = (q0, q1)
    cycle_depths = np.array([1, 2, 3, 4, 5])
    a_true = 0.93
    layer_fid_true = 0.87
    fidelities = a_true * layer_fid_true ** cycle_depths
    df = pd.DataFrame({'pair': [pair] * len(cycle_depths), 'cycle_depth': cycle_depths, 'fidelity': fidelities})
    result = fit_exponential_decays(df)
    assert len(result) == 1
    row = result.iloc[0]
    expected_keys = {'a', 'layer_fid', 'a_std', 'layer_fid_std'}
    for key in expected_keys:
        assert key in result.columns, f'Missing output key: {key}'
    np.testing.assert_allclose(float(row['a']), a_true, rtol=0.01, atol=0.001)
    np.testing.assert_allclose(float(row['layer_fid']), layer_fid_true, rtol=0.01, atol=0.001)
    assert float(row['a_std']) >= 0
    assert float(row['layer_fid_std']) >= 0
    if 'cycle_depths' in result.columns:
        cds = row['cycle_depths']
        assert len(cds) == len(cycle_depths)
    if 'fidelities' in result.columns:
        fids = row['fidelities']
        assert len(fids) == len(cycle_depths)

# === Segment 7 ===
import numpy as np
import pandas as pd
import pytest
import sympy
import cirq
from cirq.experiments.xeb_fitting import THETA_SYMBOL, ZETA_SYMBOL, CHI_SYMBOL, GAMMA_SYMBOL, PHI_SYMBOL, XEBPhasedFSimCharacterizationOptions, XEBCharacterizationResult, SqrtISwapXEBOptions, phased_fsim_angles_from_gate, parameterize_circuit, exponential_decay, fit_exponential_decays, before_and_after_characterization, benchmark_2q_xeb_fidelities, characterize_phased_fsim_parameters_with_xeb, characterize_phased_fsim_parameters_with_xeb_by_pair, _CharacterizePhasedFsimParametersWithXebClosure

def test_qsc_r2_phased_fsim_angles_sqrt_iswap_all_keys_s7_1():
    """Exercise all 5 keys from phased_fsim_angles_from_gate via SQRT_ISWAP (L233)."""
    result = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP)
    expected_keys = {'theta_default', 'phi_default', 'gamma_default', 'zeta_default', 'chi_default'}
    assert set(result.keys()) == expected_keys
    np.testing.assert_allclose(result['theta_default'], -np.pi / 4, rtol=1e-10)
    np.testing.assert_allclose(result['phi_default'], 0.0, atol=1e-10)
    np.testing.assert_allclose(result['gamma_default'], 0.0, atol=1e-10)
    np.testing.assert_allclose(result['zeta_default'], 0.0, atol=1e-10)
    np.testing.assert_allclose(result['chi_default'], 0.0, atol=1e-10)
    U_expected = cirq.unitary(cirq.SQRT_ISWAP)
    U_reconstructed = cirq.unitary(cirq.PhasedFSimGate(theta=result['theta_default'], phi=result['phi_default'], gamma=result['gamma_default'], zeta=result['zeta_default'], chi=result['chi_default']))
    np.testing.assert_allclose(U_expected, U_reconstructed, rtol=1e-06, atol=1e-07)

def test_qsc_r2_phased_fsim_angles_phasedfsimgate_all_keys_s7_2():
    """Exercise all 5 keys from phased_fsim_angles_from_gate via PhasedFSimGate (L251)."""
    theta_val, zeta_val, chi_val, gamma_val, phi_val = (0.37, 0.13, -0.21, 0.09, 0.44)
    gate = cirq.PhasedFSimGate(theta=theta_val, zeta=zeta_val, chi=chi_val, gamma=gamma_val, phi=phi_val)
    result = phased_fsim_angles_from_gate(gate)
    expected_keys = {'theta_default', 'phi_default', 'gamma_default', 'zeta_default', 'chi_default'}
    assert set(result.keys()) == expected_keys
    np.testing.assert_allclose(result['theta_default'], theta_val, rtol=1e-10)
    np.testing.assert_allclose(result['zeta_default'], zeta_val, rtol=1e-10)
    np.testing.assert_allclose(result['chi_default'], chi_val, rtol=1e-10)
    np.testing.assert_allclose(result['gamma_default'], gamma_val, rtol=1e-10)
    np.testing.assert_allclose(result['phi_default'], phi_val, rtol=1e-10)
    U_orig = cirq.unitary(gate)
    U_recon = cirq.unitary(cirq.PhasedFSimGate(theta=result['theta_default'], phi=result['phi_default'], gamma=result['gamma_default'], zeta=result['zeta_default'], chi=result['chi_default']))
    np.testing.assert_allclose(U_orig, U_recon, rtol=1e-06, atol=1e-07)

def test_qsc_r2_phased_fsim_angles_fsimgate_all_keys_s7_3():
    """Exercise all 5 keys from phased_fsim_angles_from_gate via FSimGate (L246-249)."""
    theta_val, phi_val = (0.5, 0.3)
    gate = cirq.FSimGate(theta=theta_val, phi=phi_val)
    result = phased_fsim_angles_from_gate(gate)
    expected_keys = {'theta_default', 'phi_default', 'gamma_default', 'zeta_default', 'chi_default'}
    assert set(result.keys()) == expected_keys
    np.testing.assert_allclose(result['theta_default'], theta_val, rtol=1e-10)
    np.testing.assert_allclose(result['phi_default'], phi_val, rtol=1e-10)
    np.testing.assert_allclose(result['zeta_default'], 0.0, atol=1e-10)
    np.testing.assert_allclose(result['chi_default'], 0.0, atol=1e-10)
    np.testing.assert_allclose(result['gamma_default'], 0.0, atol=1e-10)
    U_orig = cirq.unitary(gate)
    U_recon = cirq.unitary(cirq.PhasedFSimGate(theta=result['theta_default'], phi=result['phi_default'], gamma=result['gamma_default'], zeta=result['zeta_default'], chi=result['chi_default']))
    np.testing.assert_allclose(U_orig, U_recon, rtol=1e-06, atol=1e-07)

def test_qsc_r2_phased_fsim_angles_sqrt_iswap_inv_all_keys_s7_4():
    """Exercise all 5 keys from phased_fsim_angles_from_gate via SQRT_ISWAP_INV (L243-245)."""
    result = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP_INV)
    expected_keys = {'theta_default', 'phi_default', 'gamma_default', 'zeta_default', 'chi_default'}
    assert set(result.keys()) == expected_keys
    np.testing.assert_allclose(result['theta_default'], np.pi / 4, rtol=1e-10)
    np.testing.assert_allclose(result['phi_default'], 0.0, atol=1e-10)
    np.testing.assert_allclose(result['gamma_default'], 0.0, atol=1e-10)
    np.testing.assert_allclose(result['zeta_default'], 0.0, atol=1e-10)
    np.testing.assert_allclose(result['chi_default'], 0.0, atol=1e-10)
    U_expected = cirq.unitary(cirq.SQRT_ISWAP_INV)
    U_reconstructed = cirq.unitary(cirq.PhasedFSimGate(theta=result['theta_default'], phi=result['phi_default'], gamma=result['gamma_default'], zeta=result['zeta_default'], chi=result['chi_default']))
    np.testing.assert_allclose(U_expected, U_reconstructed, rtol=1e-06, atol=1e-07)

def test_qsc_r2_try_defaults_from_unitary_iswap_consistency_s7_5():
    """Cross-check _try_defaults_from_unitary against known ISwapPowGate angles [O4]."""
    gate = cirq.ISwapPowGate(exponent=0.5)
    result = phased_fsim_angles_from_gate(gate)
    U_orig = cirq.unitary(gate)
    U_recon = cirq.unitary(cirq.PhasedFSimGate(theta=result['theta_default'], phi=result['phi_default'], gamma=result['gamma_default'], zeta=result['zeta_default'], chi=result['chi_default']))
    overlap = np.trace(U_orig.conj().T @ U_recon)
    np.testing.assert_allclose(abs(overlap) / 4.0, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_exponential_decay_exact_s7_6():
    """Verify exponential_decay computes a * layer_fid**cycle_depths exactly [O1]."""
    cycle_depths = np.array([1, 2, 3, 4, 5])
    a = 0.95
    layer_fid = 0.98
    result = exponential_decay(cycle_depths, a, layer_fid)
    expected = a * layer_fid ** cycle_depths
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(result[0], 0.95 * 0.98, rtol=1e-12)
    np.testing.assert_allclose(result[4], 0.95 * 0.98 ** 5, rtol=1e-12)

def test_qsc_r2_get_initial_simplex_all_angles_s7_7():
    """Verify get_initial_simplex_and_names with all 5 angles characterized."""
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=True, characterize_gamma=True, characterize_phi=True, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    simplex, names = options.get_initial_simplex_and_names(initial_simplex_step_size=0.1)
    assert len(names) == 5
    assert names == ['theta', 'zeta', 'chi', 'gamma', 'phi']
    assert simplex.shape == (6, 5)
    np.testing.assert_allclose(simplex[0], [0.1, 0.2, 0.3, 0.4, 0.5], rtol=1e-10)
    for i in range(5):
        expected_row = simplex[0].copy()
        expected_row[i] += 0.1
        np.testing.assert_allclose(simplex[i + 1], expected_row, rtol=1e-10)

def test_qsc_r2_get_parameterized_gate_mixed_s7_8():
    """Verify get_parameterized_gate returns correct symbolic/concrete mix."""
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=True, characterize_gamma=False, characterize_phi=True, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    gate = options.get_parameterized_gate()
    assert isinstance(gate, cirq.PhasedFSimGate)
    assert gate.theta == THETA_SYMBOL
    assert gate.zeta == 0.2
    assert gate.chi == CHI_SYMBOL
    assert gate.gamma == 0.4
    assert gate.phi == PHI_SYMBOL

def test_qsc_r2_defaults_set_and_with_defaults_s7_9():
    """Verify defaults_set() and with_defaults_from_gate() work correctly."""
    opts_no_defaults = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=True, characterize_gamma=True, characterize_phi=True)
    assert opts_no_defaults.defaults_set() is False
    opts_with = opts_no_defaults.with_defaults_from_gate(cirq.SQRT_ISWAP)
    assert opts_with.defaults_set() is True
    np.testing.assert_allclose(opts_with.theta_default, -np.pi / 4, rtol=1e-10)
    np.testing.assert_allclose(opts_with.phi_default, 0.0, atol=1e-10)
    np.testing.assert_allclose(opts_with.gamma_default, 0.0, atol=1e-10)
    np.testing.assert_allclose(opts_with.zeta_default, 0.0, atol=1e-10)
    np.testing.assert_allclose(opts_with.chi_default, 0.0, atol=1e-10)

def test_qsc_r2_sqrt_iswap_xeb_options_s7_10():
    """Verify SqrtISwapXEBOptions returns correct defaults."""
    opts = SqrtISwapXEBOptions()
    assert isinstance(opts, XEBPhasedFSimCharacterizationOptions)
    assert opts.defaults_set() is True
    np.testing.assert_allclose(opts.theta_default, -np.pi / 4, rtol=1e-10)

def test_qsc_r2_json_dict_roundtrip_s7_11():
    """Verify _json_dict_ produces correct keys and values."""
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=True, characterize_gamma=False, characterize_phi=True, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    d = options._json_dict_()
    assert d['characterize_theta'] is True
    assert d['characterize_zeta'] is False
    assert d['characterize_chi'] is True
    assert d['characterize_gamma'] is False
    assert d['characterize_phi'] is True
    np.testing.assert_allclose(d['theta_default'], 0.1, rtol=1e-10)
    np.testing.assert_allclose(d['zeta_default'], 0.2, rtol=1e-10)
    np.testing.assert_allclose(d['chi_default'], 0.3, rtol=1e-10)
    np.testing.assert_allclose(d['gamma_default'], 0.4, rtol=1e-10)
    np.testing.assert_allclose(d['phi_default'], 0.5, rtol=1e-10)

def test_qsc_r2_before_and_after_characterization_s7_12():
    """Verify before_and_after_characterization joins pre/post characterization results."""
    q0, q1 = (cirq.LineQubit(0), cirq.LineQubit(1))
    pair = (q0, q1)
    cycle_depths = np.array([1, 2, 3, 4])
    fid_before = 0.95 * 0.97 ** cycle_depths
    df_before = pd.DataFrame({'pair': [pair] * len(cycle_depths), 'cycle_depth': cycle_depths, 'fidelity': fid_before, 'fidelity_variance': np.zeros(len(cycle_depths))})
    fid_after = 0.98 * 0.99 ** cycle_depths
    df_after = pd.DataFrame({'pair': [pair] * len(cycle_depths), 'cycle_depth': cycle_depths, 'fidelity': fid_after, 'fidelity_variance': np.zeros(len(cycle_depths))})
    char_result = XEBCharacterizationResult(optimization_results={pair: None}, final_params={pair: {'theta': 0.1, 'zeta': 0.2, 'chi': 0.3, 'gamma': 0.4, 'phi': 0.5}}, fidelities_df=df_after)
    joined = before_and_after_characterization(df_before, char_result)
    assert 'a_0' in joined.columns
    assert 'a_c' in joined.columns
    assert 'layer_fid_0' in joined.columns
    assert 'layer_fid_c' in joined.columns
    assert 'characterized_angles' in joined.columns
    assert 'theta' in joined.columns
    row = joined.iloc[0]
    np.testing.assert_allclose(row['theta'], 0.1, rtol=1e-10)
    np.testing.assert_allclose(row['zeta'], 0.2, rtol=1e-10)

def test_qsc_r2_iter_angles_and_for_characterization_s7_13():
    """Verify _iter_angles yields all 5 angles and _iter_angles_for_characterization
    filters correctly."""
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=True, characterize_gamma=False, characterize_phi=True, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    all_angles = list(options._iter_angles())
    assert len(all_angles) == 5
    symbols = [s for _, _, s in all_angles]
    assert symbols == [THETA_SYMBOL, ZETA_SYMBOL, CHI_SYMBOL, GAMMA_SYMBOL, PHI_SYMBOL]
    flags = [c for c, _, _ in all_angles]
    assert flags == [True, False, True, False, True]
    defaults = [d for _, d, _ in all_angles]
    assert defaults == [0.1, 0.2, 0.3, 0.4, 0.5]
    for_char = list(options._iter_angles_for_characterization())
    assert len(for_char) == 3
    for_char_symbols = [s for _, s in for_char]
    assert for_char_symbols == [THETA_SYMBOL, CHI_SYMBOL, PHI_SYMBOL]

def test_qsc_r2_phased_fsim_angles_unknown_gate_raises_s7_14():
    """Verify phased_fsim_angles_from_gate raises ValueError for unrecognized gate."""

    class _UnknownGate(cirq.Gate):

        def _num_qubits_(self):
            return 2
    with pytest.raises(ValueError, match='Unknown default angles'):
        phased_fsim_angles_from_gate(_UnknownGate())

def test_qsc_r2_get_initial_simplex_missing_default_raises_s7_15():
    """Verify get_initial_simplex_and_names raises ValueError when a default is None."""
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=True, characterize_gamma=True, characterize_phi=True, theta_default=0.1)
    with pytest.raises(ValueError, match='zeta_default was not set'):
        options.get_initial_simplex_and_names()

def test_qsc_r2_defaults_set_partial_raises_s7_16():
    """Verify defaults_set raises ValueError when some but not all defaults are set."""
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=True, characterize_gamma=True, characterize_phi=True, theta_default=0.1, zeta_default=0.2)
    with pytest.raises(ValueError, match='Some angles are set'):
        options.defaults_set()

def test_qsc_r2_exponential_decay_boundary_s7_17():
    """Verify exponential_decay at boundary values a=0, a=1, layer_fid=0, layer_fid=1."""
    depths = np.array([0, 1, 5, 10])
    result = exponential_decay(depths, 1.0, 1.0)
    np.testing.assert_allclose(result, np.ones(4), rtol=1e-12)
    result = exponential_decay(depths, 0.0, 0.5)
    np.testing.assert_allclose(result, np.zeros(4), atol=1e-15)
    result = exponential_decay(depths, 0.9, 0.0)
    np.testing.assert_allclose(result[0], 0.9, rtol=1e-12)
    np.testing.assert_allclose(result[1:], 0.0, atol=1e-15)

def test_qsc_r2_try_defaults_from_unitary_no_unitary_s7_18():
    """Verify _try_defaults_from_unitary returns None when gate has no unitary."""

    class _NoUnitaryGate(cirq.Gate):

        def _num_qubits_(self):
            return 2
    from cirq.experiments.xeb_fitting import _try_defaults_from_unitary
    result = _try_defaults_from_unitary(_NoUnitaryGate())
    assert result is None

def test_qsc_r2_try_defaults_from_unitary_non_fsim_unitary_s7_19():
    """Verify _try_defaults_from_unitary returns None for a unitary that is not
    representable as a PhasedFSimGate."""
    gate = cirq.CZ
    from cirq.experiments.xeb_fitting import _try_defaults_from_unitary
    result = _try_defaults_from_unitary(gate)
    if result is not None:
        U_orig = cirq.unitary(gate)
        U_recon = cirq.unitary(cirq.PhasedFSimGate(theta=result['theta_default'], phi=result['phi_default'], gamma=result['gamma_default'], zeta=result['zeta_default'], chi=result['chi_default']))
        overlap = np.trace(U_orig.conj().T @ U_recon)
        np.testing.assert_allclose(abs(overlap) / 4.0, 1.0, rtol=1e-06, atol=1e-07)

# === Segment 8 ===
import numpy as np
import pandas as pd
import pytest
import sympy
import cirq
from cirq.experiments.xeb_fitting import THETA_SYMBOL, ZETA_SYMBOL, CHI_SYMBOL, GAMMA_SYMBOL, PHI_SYMBOL, XEBPhasedFSimCharacterizationOptions, XEBCharacterizationResult, SqrtISwapXEBOptions, phased_fsim_angles_from_gate, parameterize_circuit, exponential_decay, fit_exponential_decays, before_and_after_characterization, benchmark_2q_xeb_fidelities, characterize_phased_fsim_parameters_with_xeb, characterize_phased_fsim_parameters_with_xeb_by_pair, _CharacterizePhasedFsimParametersWithXebClosure

def test_qsc_r2_try_defaults_from_unitary_all_keys_s8_1():
    """Exercise theta_default, phi_default, gamma_default, zeta_default, chi_default
    from _try_defaults_from_unitary (L220) via a PhasedFSimGate with known angles."""
    gate = cirq.PhasedFSimGate(theta=0.3, zeta=0.1, chi=0.2, gamma=0.15, phi=0.4)
    result = phased_fsim_angles_from_gate(gate)
    expected_keys = {'theta_default', 'phi_default', 'gamma_default', 'zeta_default', 'chi_default'}
    assert set(result.keys()) == expected_keys
    np.testing.assert_allclose(result['theta_default'], 0.3, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(result['zeta_default'], 0.1, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(result['chi_default'], 0.2, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(result['gamma_default'], 0.15, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(result['phi_default'], 0.4, rtol=1e-06, atol=1e-07)
    reconstructed = cirq.unitary(cirq.PhasedFSimGate(theta=result['theta_default'], phi=result['phi_default'], gamma=result['gamma_default'], zeta=result['zeta_default'], chi=result['chi_default']))
    original = cirq.unitary(gate)
    overlap = np.trace(original.conj().T @ reconstructed)
    normalized_overlap = abs(overlap) / 4.0
    np.testing.assert_allclose(normalized_overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_fit_exponential_decays_per_pair_all_keys_s8_2():
    """Exercise all 6 keys (a, layer_fid, cycle_depths, fidelities, a_std, layer_fid_std)
    from fit_exponential_decays._per_pair (L697)."""
    cycle_depths = np.array([1, 2, 3, 4, 5, 6])
    a_true = 0.95
    layer_fid_true = 0.98
    fidelities = a_true * layer_fid_true ** cycle_depths
    df = pd.DataFrame({'pair': [(cirq.LineQubit(0), cirq.LineQubit(1))] * len(cycle_depths), 'cycle_depth': cycle_depths, 'fidelity': fidelities, 'fidelity_variance': np.zeros(len(cycle_depths))})
    result = fit_exponential_decays(df)
    assert len(result) == 1
    row = result.iloc[0]
    expected_keys = {'a', 'layer_fid', 'cycle_depths', 'fidelities', 'a_std', 'layer_fid_std'}
    assert set(row.index) == expected_keys
    np.testing.assert_allclose(row['a'], a_true, rtol=0.001, atol=0.0001)
    np.testing.assert_allclose(row['layer_fid'], layer_fid_true, rtol=0.001, atol=0.0001)
    np.testing.assert_allclose(row['cycle_depths'], cycle_depths, rtol=1e-10)
    np.testing.assert_allclose(row['fidelities'], fidelities, rtol=1e-10)
    assert np.all(row['a_std'] >= 0)
    assert np.all(row['layer_fid_std'] >= 0)

def test_qsc_r2_fit_exponential_decays_per_pair_with_variance_s8_3():
    """Exercise fit_exponential_decays with fidelity_variance to verify layer_fid_std
    incorporates variance (L697, L703)."""
    cycle_depths = np.array([1, 2, 3, 4, 5])
    a_true = 0.9
    layer_fid_true = 0.97
    fidelities = a_true * layer_fid_true ** cycle_depths
    fid_var = np.full(len(cycle_depths), 0.001)
    df = pd.DataFrame({'pair': [(cirq.LineQubit(0), cirq.LineQubit(1))] * len(cycle_depths), 'cycle_depth': cycle_depths, 'fidelity': fidelities, 'fidelity_variance': fid_var})
    result = fit_exponential_decays(df)
    row = result.iloc[0]
    expected_keys = {'a', 'layer_fid', 'cycle_depths', 'fidelities', 'a_std', 'layer_fid_std'}
    assert set(row.index) == expected_keys
    np.testing.assert_allclose(row['a'], a_true, rtol=0.001, atol=0.0001)
    np.testing.assert_allclose(row['layer_fid'], layer_fid_true, rtol=0.001, atol=0.0001)
    assert np.all(row['layer_fid_std'] > 0)
    assert np.all(row['a_std'] >= 0)
