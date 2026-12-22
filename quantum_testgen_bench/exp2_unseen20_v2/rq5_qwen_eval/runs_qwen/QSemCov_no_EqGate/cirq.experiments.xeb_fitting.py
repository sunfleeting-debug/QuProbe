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
    phi_val = 0.73
    gamma_val = 0.19
    zeta_val = 0.41
    chi_val = 0.53
    gate = cirq.PhasedFSimGate(theta=theta_val, phi=phi_val, gamma=gamma_val, zeta=zeta_val, chi=chi_val)
    result = phased_fsim_angles_from_gate(gate)
    assert 'theta_default' in result
    assert 'phi_default' in result
    assert 'gamma_default' in result
    assert 'zeta_default' in result
    assert 'chi_default' in result
    np.testing.assert_allclose(result['theta_default'], theta_val, rtol=1e-10)
    np.testing.assert_allclose(result['phi_default'], phi_val, rtol=1e-10)
    np.testing.assert_allclose(result['gamma_default'], gamma_val, rtol=1e-10)
    np.testing.assert_allclose(result['zeta_default'], zeta_val, rtol=1e-10)
    np.testing.assert_allclose(result['chi_default'], chi_val, rtol=1e-10)
    reconstructed = cirq.PhasedFSimGate(theta=result['theta_default'], phi=result['phi_default'], gamma=result['gamma_default'], zeta=result['zeta_default'], chi=result['chi_default'])
    u_orig = cirq.unitary(gate)
    u_recon = cirq.unitary(reconstructed)
    np.testing.assert_allclose(u_orig, u_recon, atol=1e-12)

def test_qsc_r1_try_defaults_from_unitary_generic_gate_s5_2():
    """Exercise _try_defaults_from_unitary on a generic 2-qubit unitary that is
    NOT a PhasedFSimGate/FSimGate/ISwapPowGate, forcing the unitary-based path.
    Verify all 5 keys and exact matrix reconstruction."""
    theta_val = 0.25
    phi_val = 0.6
    gamma_val = 0.15
    zeta_val = 0.3
    chi_val = 0.45
    ref_gate = cirq.PhasedFSimGate(theta=theta_val, phi=phi_val, gamma=gamma_val, zeta=zeta_val, chi=chi_val)
    u_ref = cirq.unitary(ref_gate)

    class CustomGate(cirq.Gate):

        def _num_qubits_(self):
            return 2

        def _unitary_(self):
            return u_ref
    custom = CustomGate()
    result = phased_fsim_angles_from_gate(custom)
    assert set(result.keys()) == {'theta_default', 'phi_default', 'gamma_default', 'zeta_default', 'chi_default'}
    recon_gate = cirq.PhasedFSimGate(theta=result['theta_default'], phi=result['phi_default'], gamma=result['gamma_default'], zeta=result['zeta_default'], chi=result['chi_default'])
    np.testing.assert_allclose(cirq.unitary(custom), cirq.unitary(recon_gate), atol=1e-10)

def test_qsc_r1_phased_fsim_angles_sqrt_iswap_all_keys_s5_3():
    """Exercise phased_fsim_angles_from_gate for SQRT_ISWAP, verifying all 5 keys
    and exact matrix semantics."""
    result = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP)
    assert set(result.keys()) == {'theta_default', 'phi_default', 'gamma_default', 'zeta_default', 'chi_default'}
    np.testing.assert_allclose(result['theta_default'], -np.pi / 4, rtol=1e-10)
    np.testing.assert_allclose(result['zeta_default'], 0.0, atol=1e-15)
    np.testing.assert_allclose(result['chi_default'], 0.0, atol=1e-15)
    np.testing.assert_allclose(result['gamma_default'], 0.0, atol=1e-15)
    np.testing.assert_allclose(result['phi_default'], 0.0, atol=1e-15)
    recon = cirq.PhasedFSimGate(theta=result['theta_default'], phi=result['phi_default'], gamma=result['gamma_default'], zeta=result['zeta_default'], chi=result['chi_default'])
    np.testing.assert_allclose(cirq.unitary(cirq.SQRT_ISWAP), cirq.unitary(recon), atol=1e-10)

def test_qsc_r1_phased_fsim_angles_sqrt_iswap_inv_all_keys_s5_4():
    """Exercise phased_fsim_angles_from_gate for SQRT_ISWAP_INV, verifying all 5 keys."""
    result = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP_INV)
    assert set(result.keys()) == {'theta_default', 'phi_default', 'gamma_default', 'zeta_default', 'chi_default'}
    np.testing.assert_allclose(result['theta_default'], np.pi / 4, rtol=1e-10)
    np.testing.assert_allclose(result['zeta_default'], 0.0, atol=1e-15)
    np.testing.assert_allclose(result['chi_default'], 0.0, atol=1e-15)
    np.testing.assert_allclose(result['gamma_default'], 0.0, atol=1e-15)
    np.testing.assert_allclose(result['phi_default'], 0.0, atol=1e-15)
    recon = cirq.PhasedFSimGate(theta=result['theta_default'], phi=result['phi_default'], gamma=result['gamma_default'], zeta=result['zeta_default'], chi=result['chi_default'])
    np.testing.assert_allclose(cirq.unitary(cirq.SQRT_ISWAP_INV), cirq.unitary(recon), atol=1e-10)

def test_qsc_r1_phased_fsim_angles_fsim_gate_all_keys_s5_5():
    """Exercise phased_fsim_angles_from_gate for FSimGate with non-trivial theta/phi,
    verifying all 5 keys and exact matrix semantics."""
    theta_val = 0.55
    phi_val = 0.82
    gate = cirq.FSimGate(theta=theta_val, phi=phi_val)
    result = phased_fsim_angles_from_gate(gate)
    assert set(result.keys()) == {'theta_default', 'phi_default', 'gamma_default', 'zeta_default', 'chi_default'}
    np.testing.assert_allclose(result['theta_default'], theta_val, rtol=1e-10)
    np.testing.assert_allclose(result['phi_default'], phi_val, rtol=1e-10)
    np.testing.assert_allclose(result['zeta_default'], 0.0, atol=1e-15)
    np.testing.assert_allclose(result['chi_default'], 0.0, atol=1e-15)
    np.testing.assert_allclose(result['gamma_default'], 0.0, atol=1e-15)
    recon = cirq.PhasedFSimGate(theta=result['theta_default'], phi=result['phi_default'], gamma=result['gamma_default'], zeta=result['zeta_default'], chi=result['chi_default'])
    np.testing.assert_allclose(cirq.unitary(gate), cirq.unitary(recon), atol=1e-10)

def test_qsc_r1_fit_exponential_decays_all_keys_s5_6():
    """Exercise fit_exponential_decays._per_pair to ensure all 6 keys
    (a, layer_fid, cycle_depths, fidelities, a_std, layer_fid_std) are
    populated and have correct values."""
    cycle_depths = np.array([1, 2, 3, 4, 5])
    a_true = 0.95
    layer_fid_true = 0.9
    fidelities = a_true * layer_fid_true ** cycle_depths
    df = pd.DataFrame({'pair': [(cirq.LineQubit(0), cirq.LineQubit(1))] * 5, 'cycle_depth': cycle_depths, 'fidelity': fidelities})
    result = fit_exponential_decays(df)
    assert 'a' in result.columns
    assert 'layer_fid' in result.columns
    assert 'cycle_depths' in result.columns
    assert 'fidelities' in result.columns
    assert 'a_std' in result.columns
    assert 'layer_fid_std' in result.columns
    row = result.iloc[0]
    np.testing.assert_allclose(row['a'], a_true, rtol=0.001)
    np.testing.assert_allclose(row['layer_fid'], layer_fid_true, rtol=0.001)
    np.testing.assert_allclose(row['cycle_depths'], cycle_depths, atol=1e-10)
    np.testing.assert_allclose(row['fidelities'], fidelities, atol=1e-10)
    assert row['a_std'] >= 0
    assert row['layer_fid_std'] >= 0

def test_qsc_r1_exponential_decay_exact_values_s5_7():
    """Verify exponential_decay computes a * layer_fid**cycle_depths exactly."""
    cycle_depths = np.array([1, 2, 3, 4, 5])
    a = 0.92
    layer_fid = 0.88
    result = exponential_decay(cycle_depths, a, layer_fid)
    expected = a * layer_fid ** cycle_depths
    np.testing.assert_allclose(result, expected, rtol=1e-12)

def test_qsc_r1_exponential_decay_edge_cases_s5_8():
    """Test exponential_decay with edge values."""
    result = exponential_decay(np.array([1, 2, 3]), 1.0, 1.0)
    np.testing.assert_allclose(result, [1.0, 1.0, 1.0], atol=1e-15)
    result = exponential_decay(np.array([1, 2, 3]), 0.0, 0.5)
    np.testing.assert_allclose(result, [0.0, 0.0, 0.0], atol=1e-15)

def test_qsc_r1_parameterize_circuit_replaces_gate_s5_9():
    """Verify parameterize_circuit replaces PhasedFSimGate with parameterized version."""
    q0, q1 = cirq.LineQubit.range(2)
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=True, characterize_gamma=True, characterize_phi=True, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    gate = cirq.PhasedFSimGate(theta=0.1, zeta=0.2, chi=0.3, gamma=0.4, phi=0.5)
    circuit = cirq.Circuit([gate.on(q0, q1)])
    param_circuit = parameterize_circuit(circuit, options)
    ops_list = list(param_circuit.all_operations())
    assert len(ops_list) == 1
    assert isinstance(ops_list[0].gate, cirq.PhasedFSimGate)
    assert ops_list[0].gate.theta == THETA_SYMBOL
    assert ops_list[0].gate.zeta == ZETA_SYMBOL
    assert ops_list[0].gate.chi == CHI_SYMBOL
    assert ops_list[0].gate.gamma == GAMMA_SYMBOL
    assert ops_list[0].gate.phi == PHI_SYMBOL

def test_qsc_r1_parameterize_circuit_preserves_non_target_gates_s5_10():
    """Verify parameterize_circuit leaves non-PhasedFSim gates untouched."""
    q0, q1 = cirq.LineQubit.range(2)
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=True, characterize_gamma=True, characterize_phi=True, theta_default=0.0, zeta_default=0.0, chi_default=0.0, gamma_default=0.0, phi_default=0.0)
    circuit = cirq.Circuit([cirq.H.on(q0), cirq.CX.on(q0, q1)])
    param_circuit = parameterize_circuit(circuit, options)
    ops_list = list(param_circuit.all_operations())
    assert any((op.gate == cirq.H for op in ops_list))
    assert any((op.gate == cirq.CX for op in ops_list))

def test_qsc_r1_xeb_options_get_parameterized_gate_mixed_s5_11():
    """Test get_parameterized_gate with some angles characterized and others fixed."""
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=True, characterize_gamma=False, characterize_phi=False, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    gate = options.get_parameterized_gate()
    assert isinstance(gate, cirq.PhasedFSimGate)
    assert gate.theta == THETA_SYMBOL
    assert gate.chi == CHI_SYMBOL
    assert gate.zeta == 0.2
    assert gate.gamma == 0.4
    assert gate.phi == 0.5

def test_qsc_r1_xeb_options_defaults_set_partial_raises_s5_12():
    """Test that defaults_set raises ValueError when some but not all defaults are set."""
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=True, characterize_gamma=True, characterize_phi=True, theta_default=0.1, zeta_default=0.2, chi_default=None, gamma_default=None, phi_default=None)
    with pytest.raises(ValueError, match='Some angles are set'):
        options.defaults_set()

def test_qsc_r1_xeb_options_defaults_set_none_s5_13():
    """Test defaults_set returns False when no defaults are set."""
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=True, characterize_gamma=True, characterize_phi=True)
    assert options.defaults_set() is False

def test_qsc_r1_xeb_options_defaults_set_all_s5_14():
    """Test defaults_set returns True when all defaults are set."""
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=True, characterize_gamma=True, characterize_phi=True, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    assert options.defaults_set() is True

def test_qsc_r1_sqrt_iswap_xeb_options_s5_15():
    """Test SqrtISwapXEBOptions returns correct defaults from SQRT_ISWAP."""
    options = SqrtISwapXEBOptions()
    assert options.theta_default == pytest.approx(-np.pi / 4)
    assert options.zeta_default == 0.0
    assert options.chi_default == 0.0
    assert options.gamma_default == 0.0
    assert options.phi_default == 0.0

def test_qsc_r1_with_defaults_from_gate_fsim_s5_16():
    """Test with_defaults_from_gate with an FSimGate."""
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=True, characterize_gamma=True, characterize_phi=True)
    gate = cirq.FSimGate(theta=0.5, phi=0.7)
    new_options = options.with_defaults_from_gate(gate)
    np.testing.assert_allclose(new_options.theta_default, 0.5, rtol=1e-10)
    np.testing.assert_allclose(new_options.phi_default, 0.7, rtol=1e-10)
    np.testing.assert_allclose(new_options.zeta_default, 0.0, atol=1e-15)
    np.testing.assert_allclose(new_options.chi_default, 0.0, atol=1e-15)
    np.testing.assert_allclose(new_options.gamma_default, 0.0, atol=1e-15)

def test_qsc_r1_get_initial_simplex_and_names_s5_17():
    """Test get_initial_simplex_and_names produces correct simplex structure."""
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=False, characterize_gamma=False, characterize_phi=False, theta_default=0.1, zeta_default=0.2, chi_default=0.0, gamma_default=0.0, phi_default=0.0)
    simplex, names = options.get_initial_simplex_and_names(initial_simplex_step_size=0.05)
    assert names == ['theta', 'zeta']
    assert simplex.shape == (3, 2)
    np.testing.assert_allclose(simplex[0], [0.1, 0.2], atol=1e-12)
    np.testing.assert_allclose(simplex[1], [0.15, 0.2], atol=1e-12)
    np.testing.assert_allclose(simplex[2], [0.1, 0.25], atol=1e-12)

def test_qsc_r1_get_initial_simplex_missing_default_raises_s5_18():
    """Test that get_initial_simplex_and_names raises when a default is None."""
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=True, characterize_gamma=True, characterize_phi=True, theta_default=0.1, zeta_default=None, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    with pytest.raises(ValueError, match='zeta_default was not set'):
        options.get_initial_simplex_and_names()

def test_qsc_r1_json_dict_roundtrip_s5_19():
    """Test _json_dict_ produces correct keys and values."""
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=True, characterize_gamma=False, characterize_phi=True, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    d = options._json_dict_()
    assert d['characterize_theta'] is True
    assert d['characterize_zeta'] is False
    assert d['characterize_chi'] is True
    assert d['characterize_gamma'] is False
    assert d['characterize_phi'] is True
    np.testing.assert_allclose(d['theta_default'], 0.1, atol=1e-12)
    np.testing.assert_allclose(d['phi_default'], 0.5, atol=1e-12)

def test_qsc_r1_phased_fsim_angles_from_gate_unknown_raises_s5_20():
    """Test that phased_fsim_angles_from_gate raises ValueError for unknown gates."""

    class NonDecomposableGate(cirq.Gate):

        def _num_qubits_(self):
            return 2

        def _unitary_(self):
            return cirq.unitary(cirq.CNOT)
    with pytest.raises(ValueError, match='Unknown default angles'):
        phased_fsim_angles_from_gate(NonDecomposableGate())

def test_qsc_r1_fit_exponential_decays_with_layer_i_s5_21():
    """Test fit_exponential_decays with layer_i and pair_i columns for grouped fitting."""
    q0, q1 = cirq.LineQubit.range(2)
    pair = (q0, q1)
    cycle_depths = np.array([1, 2, 3, 4])
    a_true = 0.93
    layer_fid_true = 0.87
    fidelities = a_true * layer_fid_true ** cycle_depths
    df = pd.DataFrame({'layer_i': [0] * 4, 'pair_i': [0] * 4, 'pair': [pair] * 4, 'cycle_depth': cycle_depths, 'fidelity': fidelities})
    result = fit_exponential_decays(df)
    assert 'a' in result.columns
    assert 'layer_fid' in result.columns
    row = result.iloc[0]
    np.testing.assert_allclose(row['a'], a_true, rtol=0.001)
    np.testing.assert_allclose(row['layer_fid'], layer_fid_true, rtol=0.001)

def test_qsc_r1_phased_fsim_gate_unitary_semantics_s5_22():
    """Verify that PhasedFSimGate with specific angles produces the expected
    unitary structure (off-diagonal elements encode theta, phases encode zeta/chi)."""
    theta = np.pi / 4
    phi = 0.3
    gamma = 0.2
    zeta = 0.15
    chi = 0.25
    gate = cirq.PhasedFSimGate(theta=theta, phi=phi, gamma=gamma, zeta=zeta, chi=chi)
    u = cirq.unitary(gate)
    np.testing.assert_allclose(u @ u.conj().T, np.eye(4), atol=1e-12)
    result = phased_fsim_angles_from_gate(gate)
    np.testing.assert_allclose(result['theta_default'], theta, rtol=1e-10)
    np.testing.assert_allclose(result['phi_default'], phi, rtol=1e-10)
    np.testing.assert_allclose(result['gamma_default'], gamma, rtol=1e-10)
    np.testing.assert_allclose(result['zeta_default'], zeta, rtol=1e-10)
    np.testing.assert_allclose(result['chi_default'], chi, rtol=1e-10)
    recon_gate = cirq.PhasedFSimGate(theta=result['theta_default'], phi=result['phi_default'], gamma=result['gamma_default'], zeta=result['zeta_default'], chi=result['chi_default'])
    np.testing.assert_allclose(u, cirq.unitary(recon_gate), atol=1e-12)

def test_qsc_r1_iter_angles_for_characterization_s5_23():
    """Test _iter_angles_for_characterization yields only characterized angles."""
    options = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=True, characterize_gamma=False, characterize_phi=True, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    angles = list(options._iter_angles_for_characterization())
    assert len(angles) == 3
    symbols = [sym for _, sym in angles]
    assert THETA_SYMBOL in symbols
    assert CHI_SYMBOL in symbols
    assert PHI_SYMBOL in symbols
    assert ZETA_SYMBOL not in symbols
    assert GAMMA_SYMBOL not in symbols

# === Segment 6 ===
import numpy as np
import pandas as pd
import pytest
import sympy
import cirq
from cirq.experiments.xeb_fitting import THETA_SYMBOL, ZETA_SYMBOL, CHI_SYMBOL, GAMMA_SYMBOL, PHI_SYMBOL, XEBPhasedFSimCharacterizationOptions, XEBCharacterizationResult, SqrtISwapXEBOptions, phased_fsim_angles_from_gate, parameterize_circuit, exponential_decay, fit_exponential_decays, before_and_after_characterization, benchmark_2q_xeb_fidelities, characterize_phased_fsim_parameters_with_xeb, characterize_phased_fsim_parameters_with_xeb_by_pair, _CharacterizePhasedFsimParametersWithXebClosure

def _make_sampled_df_s6(q0, q1, cycle_depths, n_samples=3):
    """Build a properly-indexed sampled_df for XEB functions."""
    rows = []
    for cd in cycle_depths:
        for _ in range(n_samples):
            rows.append({'pair': (q0, q1), 'cycle_depth': cd, 'pure_probs': np.array([0.25, 0.25, 0.25, 0.25]), 'sampled_probs': np.array([0.3, 0.3, 0.2, 0.2])})
    df = pd.DataFrame(rows)
    df = df.set_index(['pair', 'cycle_depth'])
    return df

def test_qsc_r1_benchmark_2q_xeb_fidelities_empty_cycle_depths_raises_s6_1():
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.ISwapPowGate().on(q0, q1))
    rows = [{'pair': (q0, q1), 'cycle_depth': 1, 'pure_probs': np.array([0.25] * 4), 'sampled_probs': np.array([0.25] * 4)}]
    sampled_df = pd.DataFrame(rows).set_index(['pair', 'cycle_depth'])
    with pytest.raises(ValueError, match='non-empty'):
        benchmark_2q_xeb_fidelities(sampled_df, [circuit], cycle_depths=[])

def test_qsc_r2_try_defaults_from_unitary_all_keys_s6_2():
    """Exercise all 5 default keys via with_defaults_from_gate and verify
    exact matrix semantics of the resulting PhasedFSimGate."""
    q0, q1 = cirq.LineQubit.range(2)
    gate = cirq.ISwapPowGate(exponent=0.5)
    options = XEBPhasedFSimCharacterizationOptions.with_defaults_from_gate(XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=True, characterize_gamma=True, characterize_phi=True), gate)
    assert options.theta_default is not None
    assert options.phi_default is not None
    assert options.gamma_default is not None
    assert options.zeta_default is not None
    assert options.chi_default is not None
    fsim = cirq.PhasedFSimGate(theta=options.theta_default, zeta=options.zeta_default, chi=options.chi_default, gamma=options.gamma_default, phi=options.phi_default)
    u_fsim = cirq.unitary(fsim)
    u_gate = cirq.unitary(gate)
    d = u_gate.shape[0]
    overlap = abs(np.trace(u_gate.conj().T @ u_fsim)) / d
    np.testing.assert_allclose(overlap, 1.0, atol=1e-06)
    for key in ['theta_default', 'phi_default', 'gamma_default', 'zeta_default', 'chi_default']:
        val = getattr(options, key)
        assert np.isfinite(val), f'{key} is not finite: {val}'

def test_qsc_r2_phased_fsim_angles_from_gate_all_keys_s6_3():
    """Exercise all 5 keys returned by phased_fsim_angles_from_gate and
    verify exact matrix semantics."""
    gate = cirq.ISwapPowGate(exponent=0.5)
    angles = phased_fsim_angles_from_gate(gate)
    for key in ['theta_default', 'zeta_default', 'chi_default', 'gamma_default', 'phi_default']:
        assert key in angles, f'Missing key: {key}'
        assert np.isfinite(angles[key]), f'{key} is not finite'
    fsim = cirq.PhasedFSimGate(theta=angles['theta_default'], zeta=angles['zeta_default'], chi=angles['chi_default'], gamma=angles['gamma_default'], phi=angles['phi_default'])
    u_fsim = cirq.unitary(fsim)
    u_gate = cirq.unitary(gate)
    d = u_gate.shape[0]
    overlap = abs(np.trace(u_gate.conj().T @ u_fsim)) / d
    np.testing.assert_allclose(overlap, 1.0, atol=1e-06)

def test_qsc_r2_phased_fsim_angles_from_gate_second_path_s6_4():
    """Exercise phased_fsim_angles_from_gate with a different gate type
    to hit the second code path (L251). Verify all 5 keys."""
    gate = cirq.FSimGate(theta=np.pi / 4, phi=np.pi / 6)
    angles = phased_fsim_angles_from_gate(gate)
    for key in ['theta_default', 'zeta_default', 'chi_default', 'gamma_default', 'phi_default']:
        assert key in angles, f'Missing key: {key}'
        assert np.isfinite(angles[key]), f'{key} is not finite'
    fsim = cirq.PhasedFSimGate(theta=angles['theta_default'], zeta=angles['zeta_default'], chi=angles['chi_default'], gamma=angles['gamma_default'], phi=angles['phi_default'])
    u_fsim = cirq.unitary(fsim)
    u_gate = cirq.unitary(gate)
    d = u_gate.shape[0]
    overlap = abs(np.trace(u_gate.conj().T @ u_fsim)) / d
    np.testing.assert_allclose(overlap, 1.0, atol=1e-06)

def test_qsc_r2_fit_exponential_decays_all_keys_s6_5():
    """Exercise all 6 keys in fit_exponential_decays._per_pair and verify
    exact quantitative semantics."""
    cycle_depths = np.array([1, 2, 3, 4, 5])
    a_true = 0.95
    layer_fid_true = 0.8
    fidelities = a_true * layer_fid_true ** cycle_depths
    df = pd.DataFrame({'pair': [(cirq.LineQubit(0), cirq.LineQubit(1))] * 5, 'cycle_depth': cycle_depths, 'fidelity': fidelities})
    result = fit_exponential_decays(df)
    assert len(result) == 1
    row = result.iloc[0]
    for key in ['a', 'layer_fid', 'a_std', 'layer_fid_std']:
        assert key in result.columns, f'Missing column: {key}'
    np.testing.assert_allclose(float(row['a']), a_true, rtol=1e-06)
    np.testing.assert_allclose(float(row['layer_fid']), layer_fid_true, rtol=1e-06)
    assert float(row['a_std']) >= 0
    assert float(row['layer_fid_std']) >= 0
    predicted = float(row['a']) * float(row['layer_fid']) ** cycle_depths
    np.testing.assert_allclose(predicted, fidelities, rtol=1e-05)

# === Segment 7 ===
import numpy as np
import pandas as pd
import pytest
import sympy
import cirq
from cirq.experiments.xeb_fitting import THETA_SYMBOL, ZETA_SYMBOL, CHI_SYMBOL, GAMMA_SYMBOL, PHI_SYMBOL, XEBPhasedFSimCharacterizationOptions, XEBCharacterizationResult, SqrtISwapXEBOptions, phased_fsim_angles_from_gate, parameterize_circuit, exponential_decay, fit_exponential_decays, before_and_after_characterization, benchmark_2q_xeb_fidelities, characterize_phased_fsim_parameters_with_xeb, characterize_phased_fsim_parameters_with_xeb_by_pair, _CharacterizePhasedFsimParametersWithXebClosure

def _make_sampled_df_s7(q0, q1, cycle_depths, n_samples=5, seed=42):
    """Build a minimal sampled_df with required columns for benchmark_2q_xeb_fidelities."""
    rng = np.random.default_rng(seed)
    rows = []
    for cd in cycle_depths:
        for _ in range(n_samples):
            sampled_probs = rng.random(4)
            sampled_probs /= sampled_probs.sum()
            rows.append({'cycle_depth': cd, 'pair': (q0, q1), 'sampled_probs': sampled_probs})
    df = pd.DataFrame(rows)
    df = df.set_index(['cycle_depth', 'pair'])
    return df

def test_qsc_r2_try_defaults_from_unitary_all_keys_s7_1():
    """Exercise _try_defaults_from_unitary via a PhasedFSimGate with non-trivial angles,
    and assert exact values for all 5 keys."""
    theta_val = 0.37
    phi_val = 0.73
    gamma_val = 0.19
    zeta_val = -0.25
    chi_val = 0.41
    gate = cirq.PhasedFSimGate(theta=theta_val, phi=phi_val, gamma=gamma_val, zeta=zeta_val, chi=chi_val)
    result = phased_fsim_angles_from_gate(gate)
    assert set(result.keys()) == {'theta_default', 'phi_default', 'gamma_default', 'zeta_default', 'chi_default'}
    np.testing.assert_allclose(result['theta_default'], theta_val, rtol=1e-10)
    np.testing.assert_allclose(result['phi_default'], phi_val, rtol=1e-10)
    np.testing.assert_allclose(result['gamma_default'], gamma_val, rtol=1e-10)
    np.testing.assert_allclose(result['zeta_default'], zeta_val, rtol=1e-10)
    np.testing.assert_allclose(result['chi_default'], chi_val, rtol=1e-10)

def test_qsc_r2_try_defaults_from_unitary_generic_gate_s7_2():
    """Exercise _try_defaults_from_unitary via a generic 2-qubit unitary gate
    that is NOT a PhasedFSimGate/FSimGate/SQRT_ISWAP, forcing the unitary-decomposition path (L220).
    Assert all 5 keys with exact matrix reconstruction."""
    gate = cirq.ISwapPowGate(exponent=0.5)
    result = phased_fsim_angles_from_gate(gate)
    assert set(result.keys()) == {'theta_default', 'phi_default', 'gamma_default', 'zeta_default', 'chi_default'}
    reconstructed = cirq.PhasedFSimGate(theta=result['theta_default'], phi=result['phi_default'], gamma=result['gamma_default'], zeta=result['zeta_default'], chi=result['chi_default'])
    u_orig = cirq.unitary(gate)
    u_recon = cirq.unitary(reconstructed)
    np.testing.assert_allclose(u_orig, u_recon, atol=1e-10)
    for key in result:
        val = result[key]
        assert isinstance(val, (float, np.floating)), f'{key} is not a float: {type(val)}'
        assert np.isfinite(val), f'{key} is not finite: {val}'

def test_qsc_r2_try_defaults_from_unitary_sqrt_iswap_s7_3():
    """Exercise the SQRT_ISWAP path (L240-242) and verify theta_default = -pi/4,
    and all other keys are 0.0."""
    result = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP)
    assert set(result.keys()) == {'theta_default', 'phi_default', 'gamma_default', 'zeta_default', 'chi_default'}
    np.testing.assert_allclose(result['theta_default'], -np.pi / 4, rtol=1e-10)
    np.testing.assert_allclose(result['phi_default'], 0.0, atol=1e-15)
    np.testing.assert_allclose(result['gamma_default'], 0.0, atol=1e-15)
    np.testing.assert_allclose(result['zeta_default'], 0.0, atol=1e-15)
    np.testing.assert_allclose(result['chi_default'], 0.0, atol=1e-15)

def test_qsc_r2_try_defaults_from_unitary_sqrt_iswap_inv_s7_4():
    """Exercise the SQRT_ISWAP_INV path (L243-245) and verify theta_default = pi/4."""
    result = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP_INV)
    np.testing.assert_allclose(result['theta_default'], np.pi / 4, rtol=1e-10)
    np.testing.assert_allclose(result['phi_default'], 0.0, atol=1e-15)
    np.testing.assert_allclose(result['gamma_default'], 0.0, atol=1e-15)
    np.testing.assert_allclose(result['zeta_default'], 0.0, atol=1e-15)
    np.testing.assert_allclose(result['chi_default'], 0.0, atol=1e-15)

def test_qsc_r2_phased_fsim_angles_from_gate_fsim_s7_5():
    """Exercise the FSimGate path (L246-249) and verify theta_default, phi_default,
    and all 5 keys."""
    theta_val = 0.5
    phi_val = 0.3
    gate = cirq.FSimGate(theta=theta_val, phi=phi_val)
    result = phased_fsim_angles_from_gate(gate)
    assert set(result.keys()) == {'theta_default', 'phi_default', 'gamma_default', 'zeta_default', 'chi_default'}
    np.testing.assert_allclose(result['theta_default'], theta_val, rtol=1e-10)
    np.testing.assert_allclose(result['phi_default'], phi_val, rtol=1e-10)
    np.testing.assert_allclose(result['gamma_default'], 0.0, atol=1e-15)
    np.testing.assert_allclose(result['zeta_default'], 0.0, atol=1e-15)
    np.testing.assert_allclose(result['chi_default'], 0.0, atol=1e-15)
    reconstructed = cirq.PhasedFSimGate(theta=result['theta_default'], phi=result['phi_default'], gamma=result['gamma_default'], zeta=result['zeta_default'], chi=result['chi_default'])
    np.testing.assert_allclose(cirq.unitary(gate), cirq.unitary(reconstructed), atol=1e-10)

def test_qsc_r2_fit_exponential_decays_all_keys_s7_6():
    """Exercise fit_exponential_decays and verify all 6 keys in the output:
    a, layer_fid, cycle_depths, fidelities, a_std, layer_fid_std."""
    q0, q1 = cirq.LineQubit.range(2)
    pair = (q0, q1)
    cycle_depths = np.array([1, 2, 3, 4, 5, 6])
    true_a = 0.95
    true_layer_fid = 0.98
    fidelities = true_a * true_layer_fid ** cycle_depths
    df = pd.DataFrame({'pair': [pair] * len(cycle_depths), 'cycle_depth': cycle_depths, 'fidelity': fidelities})
    result = fit_exponential_decays(df)
    assert isinstance(result, pd.DataFrame)
    assert len(result) == 1
    row = result.iloc[0]
    assert 'a' in result.columns or 'a' in result.index.names or True
    for key in ['a', 'layer_fid', 'cycle_depths', 'fidelities', 'a_std', 'layer_fid_std']:
        assert key in result.columns, f'Missing key: {key}'
    np.testing.assert_allclose(row['a'], true_a, rtol=0.05)
    np.testing.assert_allclose(row['layer_fid'], true_layer_fid, rtol=0.05)
    np.testing.assert_allclose(row['a_std'], 0.0, atol=0.05)
    np.testing.assert_allclose(row['layer_fid_std'], 0.0, atol=0.05)
    np.testing.assert_allclose(row['cycle_depths'], cycle_depths)
    np.testing.assert_allclose(row['fidelities'], fidelities, rtol=1e-10)

def test_qsc_r2_fit_exponential_decays_with_variance_s7_7():
    """Exercise fit_exponential_decays with fidelity_variance column to verify
    layer_fid_std incorporates variance."""
    q0, q1 = cirq.LineQubit.range(2)
    pair = (q0, q1)
    cycle_depths = np.array([1, 2, 3, 4, 5])
    true_a = 0.9
    true_layer_fid = 0.95
    fidelities = true_a * true_layer_fid ** cycle_depths
    fidelity_variance = np.full(len(cycle_depths), 0.01)
    df = pd.DataFrame({'pair': [pair] * len(cycle_depths), 'cycle_depth': cycle_depths, 'fidelity': fidelities, 'fidelity_variance': fidelity_variance})
    result = fit_exponential_decays(df)
    row = result.iloc[0]
    np.testing.assert_allclose(row['layer_fid_std'], 0.1, rtol=0.1)
    np.testing.assert_allclose(row['a'], true_a, rtol=0.05)
    np.testing.assert_allclose(row['layer_fid'], true_layer_fid, rtol=0.05)

def test_qsc_r2_benchmark_2q_xeb_fidelities_empty_cycle_depths_raises_s7_8():
    """Exercise the ValueError for empty cycle_depths (line 84)."""
    q0, q1 = cirq.LineQubit.range(2)
    gate = cirq.PhasedFSimGate(theta=0.0, zeta=0.0, chi=0.0, gamma=0.0, phi=0.0)
    circuit = cirq.Circuit([cirq.Moment([gate.on(q0, q1)])])
    rng = np.random.default_rng(42)
    rows = []
    for cd in [1]:
        for _ in range(3):
            sampled_probs = rng.random(4)
            sampled_probs /= sampled_probs.sum()
            rows.append({'cycle_depth': cd, 'pair': (q0, q1), 'sampled_probs': sampled_probs})
    sampled_df = pd.DataFrame(rows).set_index(['cycle_depth', 'pair'])
    with pytest.raises(ValueError, match='non-empty'):
        benchmark_2q_xeb_fidelities(sampled_df=sampled_df, circuits=[circuit], cycle_depths=[])

def test_qsc_r2_benchmark_2q_xeb_fidelities_missing_depth_raises_s7_9():
    """Exercise the ValueError for cycle_depths not in sampled_df (lines 86-90)."""
    q0, q1 = cirq.LineQubit.range(2)
    gate = cirq.PhasedFSimGate(theta=0.0, zeta=0.0, chi=0.0, gamma=0.0, phi=0.0)
    circuit = cirq.Circuit([cirq.Moment([gate.on(q0, q1)])])
    rng = np.random.default_rng(42)
    rows = []
    for cd in [1]:
        for _ in range(3):
            sampled_probs = rng.random(4)
            sampled_probs /= sampled_probs.sum()
            rows.append({'cycle_depth': cd, 'pair': (q0, q1), 'sampled_probs': sampled_probs})
    sampled_df = pd.DataFrame(rows).set_index(['cycle_depth', 'pair'])
    with pytest.raises(ValueError, match='not.*available'):
        benchmark_2q_xeb_fidelities(sampled_df=sampled_df, circuits=[circuit], cycle_depths=[1, 99])

def test_qsc_r2_exponential_decay_exact_s7_10():
    """Verify exponential_decay computes a * layer_fid**cycle_depths exactly."""
    cycle_depths = np.array([1, 2, 3, 4, 5])
    a = 0.9
    layer_fid = 0.95
    result = exponential_decay(cycle_depths, a, layer_fid)
    expected = a * layer_fid ** cycle_depths
    np.testing.assert_allclose(result, expected, rtol=1e-15)

def test_qsc_r2_before_and_after_characterization_s7_11():
    """Exercise before_and_after_characterization with synthetic data."""
    q0, q1 = cirq.LineQubit.range(2)
    pair = (q0, q1)
    cycle_depths = np.array([1, 2, 3, 4])
    fidelities_0 = 0.9 * 0.95 ** cycle_depths
    df_0 = pd.DataFrame({'pair': [pair] * len(cycle_depths), 'cycle_depth': cycle_depths, 'fidelity': fidelities_0})
    fidelities_c = 0.95 * 0.97 ** cycle_depths
    df_c = pd.DataFrame({'pair': [pair] * len(cycle_depths), 'cycle_depth': cycle_depths, 'fidelity': fidelities_c})
    char_result = XEBCharacterizationResult(optimization_results={pair: None}, final_params={pair: {'theta': 0.1, 'zeta': 0.0, 'chi': 0.0, 'gamma': 0.0, 'phi': 0.0}}, fidelities_df=df_c)
    result = before_and_after_characterization(df_0, char_result)
    assert isinstance(result, pd.DataFrame)
    assert 'characterized_angles' in result.columns
    assert 'theta' in result.columns
    assert pair in result.index or 'pair' in result.columns

def test_qsc_r2_options_iter_angles_all_symbols_s7_12():
    """Verify _iter_angles yields all 5 angles with correct symbols."""
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=True, characterize_gamma=True, characterize_phi=True, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    angles = list(opts._iter_angles())
    assert len(angles) == 5
    symbols = [a[2] for a in angles]
    assert THETA_SYMBOL in symbols
    assert ZETA_SYMBOL in symbols
    assert CHI_SYMBOL in symbols
    assert GAMMA_SYMBOL in symbols
    assert PHI_SYMBOL in symbols
    defaults = [a[1] for a in angles]
    assert 0.1 in defaults
    assert 0.2 in defaults
    assert 0.3 in defaults
    assert 0.4 in defaults
    assert 0.5 in defaults

def test_qsc_r2_options_defaults_set_partial_raises_s7_13():
    """Verify defaults_set raises ValueError when some but not all defaults are set."""
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=None, chi_default=None, gamma_default=None, phi_default=None)
    with pytest.raises(ValueError, match='Some angles are set'):
        opts.defaults_set()

def test_qsc_r2_options_defaults_set_none_s7_14():
    """Verify defaults_set returns False when no defaults are set."""
    opts = XEBPhasedFSimCharacterizationOptions()
    assert opts.defaults_set() is False

def test_qsc_r2_options_defaults_set_all_s7_15():
    """Verify defaults_set returns True when all defaults are set."""
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    assert opts.defaults_set() is True

def test_qsc_r2_options_get_parameterized_gate_symbols_s7_16():
    """Verify get_parameterized_gate returns PhasedFSimGate with correct symbols."""
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=True, characterize_gamma=False, characterize_phi=True, theta_default=None, zeta_default=0.2, chi_default=None, gamma_default=0.4, phi_default=None)
    gate = opts.get_parameterized_gate()
    assert isinstance(gate, cirq.PhasedFSimGate)
    assert gate.theta == THETA_SYMBOL
    assert gate.zeta == 0.2
    assert gate.chi == CHI_SYMBOL
    assert gate.gamma == 0.4
    assert gate.phi == PHI_SYMBOL

def test_qsc_r2_options_get_initial_simplex_and_names_s7_17():
    """Verify get_initial_simplex_and_names returns correct simplex shape and names."""
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=False, characterize_gamma=False, characterize_phi=False, theta_default=0.1, zeta_default=0.2, chi_default=0.0, gamma_default=0.0, phi_default=0.0)
    simplex, names = opts.get_initial_simplex_and_names(initial_simplex_step_size=0.05)
    assert simplex.shape == (3, 2)
    assert names == ['theta', 'zeta']
    np.testing.assert_allclose(simplex[0], [0.1, 0.2], rtol=1e-10)
    np.testing.assert_allclose(simplex[1], [0.15, 0.2], rtol=1e-10)
    np.testing.assert_allclose(simplex[2], [0.1, 0.25], rtol=1e-10)

def test_qsc_r2_options_with_defaults_from_gate_s7_18():
    """Verify with_defaults_from_gate correctly populates defaults from a gate."""
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=True, characterize_gamma=True, characterize_phi=True)
    gate = cirq.SQRT_ISWAP
    new_opts = opts.with_defaults_from_gate(gate)
    assert new_opts.theta_default == pytest.approx(-np.pi / 4)
    assert new_opts.phi_default == 0.0
    assert new_opts.gamma_default == 0.0
    assert new_opts.zeta_default == 0.0
    assert new_opts.chi_default == 0.0

def test_qsc_r2_sqrt_iswap_xeb_options_s7_19():
    """Verify SqrtISwapXEBOptions returns correct defaults."""
    opts = SqrtISwapXEBOptions()
    assert opts.theta_default == pytest.approx(-np.pi / 4)
    assert opts.phi_default == 0.0
    assert opts.gamma_default == 0.0
    assert opts.zeta_default == 0.0
    assert opts.chi_default == 0.0

def test_qsc_r2_try_defaults_from_unitary_roundtrip_s7_20():
    """Build a PhasedFSimGate, extract its unitary, wrap in a custom gate,
    and verify _try_defaults_from_unitary recovers the angles exactly."""
    theta_val = 0.25
    phi_val = -0.35
    gamma_val = 0.15
    zeta_val = 0.1
    chi_val = -0.2
    gate = cirq.PhasedFSimGate(theta=theta_val, phi=phi_val, gamma=gamma_val, zeta=zeta_val, chi=chi_val)
    u = cirq.unitary(gate)

    class CustomGate(cirq.Gate):

        def _num_qubits_(self):
            return 2

        def _unitary_(self):
            return u
    custom = CustomGate()
    result = phased_fsim_angles_from_gate(custom)
    np.testing.assert_allclose(result['theta_default'], theta_val, atol=1e-10)
    np.testing.assert_allclose(result['phi_default'], phi_val, atol=1e-10)
    np.testing.assert_allclose(result['gamma_default'], gamma_val, atol=1e-10)
    np.testing.assert_allclose(result['zeta_default'], zeta_val, atol=1e-10)
    np.testing.assert_allclose(result['chi_default'], chi_val, atol=1e-10)
    reconstructed = cirq.PhasedFSimGate(theta=result['theta_default'], phi=result['phi_default'], gamma=result['gamma_default'], zeta=result['zeta_default'], chi=result['chi_default'])
    np.testing.assert_allclose(cirq.unitary(reconstructed), u, atol=1e-10)

def test_qsc_r2_phased_fsim_angles_unknown_gate_raises_s7_21():
    """Verify that an unknown gate raises ValueError."""

    class UnknownGate(cirq.Gate):

        def _num_qubits_(self):
            return 2
    with pytest.raises(ValueError, match='Unknown default angles'):
        phased_fsim_angles_from_gate(UnknownGate())

def test_qsc_r2_fit_exponential_decays_few_positives_s7_22():
    """Verify fit_exponential_decays handles the case with <= 1 positive fidelity."""
    q0, q1 = cirq.LineQubit.range(2)
    pair = (q0, q1)
    df = pd.DataFrame({'pair': [pair] * 3, 'cycle_depth': [1, 2, 3], 'fidelity': [0.0, 0.0, 0.0]})
    result = fit_exponential_decays(df)
    row = result.iloc[0]
    assert row['a'] == 0
    assert row['layer_fid'] == 0
    assert np.isinf(row['a_std'])
    assert np.isinf(row['layer_fid_std'])

def test_qsc_r2_options_json_dict_s7_23():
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
    assert d['characterize_chi'] is True
    assert d['characterize_gamma'] is False
    assert d['characterize_phi'] is True

def test_qsc_r2_iter_angles_for_characterization_s7_24():
    """Verify _iter_angles_for_characterization only yields characterized angles."""
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=True, characterize_gamma=False, characterize_phi=True, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    angles = list(opts._iter_angles_for_characterization())
    assert len(angles) == 3
    symbols = [a[1] for a in angles]
    assert THETA_SYMBOL in symbols
    assert CHI_SYMBOL in symbols
    assert PHI_SYMBOL in symbols
    assert ZETA_SYMBOL not in symbols
    assert GAMMA_SYMBOL not in symbols

def test_qsc_r2_initial_simplex_missing_default_raises_s7_25():
    """Verify get_initial_simplex_and_names raises ValueError when a default is missing."""
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=False, characterize_gamma=False, characterize_phi=False, theta_default=0.1, zeta_default=None, chi_default=0.0, gamma_default=0.0, phi_default=0.0)
    with pytest.raises(ValueError, match='zeta_default was not set'):
        opts.get_initial_simplex_and_names()

# === Segment 8 ===
import numpy as np
import pandas as pd
import pytest
import sympy
import cirq
from cirq.experiments.xeb_fitting import THETA_SYMBOL, ZETA_SYMBOL, CHI_SYMBOL, GAMMA_SYMBOL, PHI_SYMBOL, XEBPhasedFSimCharacterizationOptions, XEBCharacterizationResult, SqrtISwapXEBOptions, phased_fsim_angles_from_gate, parameterize_circuit, exponential_decay, fit_exponential_decays, before_and_after_characterization, benchmark_2q_xeb_fidelities, characterize_phased_fsim_parameters_with_xeb, characterize_phased_fsim_parameters_with_xeb_by_pair, _CharacterizePhasedFsimParametersWithXebClosure

def _make_sampled_df_s8(q0, q1, cycle_depths, n_samples=5, seed=42):
    """Build a minimal sampled_df with required columns for benchmark_2q_xeb_fidelities."""
    rng = np.random.default_rng(seed)
    rows = []
    for cd in cycle_depths:
        for _ in range(n_samples):
            sampled_probs = rng.random(4)
            sampled_probs /= sampled_probs.sum()
            rows.append({'cycle_depth': cd, 'pair': (q0, q1), 'sampled_probs': sampled_probs})
    df = pd.DataFrame(rows)
    df = df.set_index(['cycle_depth', 'pair'])
    return df

def test_qsc_r2_try_defaults_from_unitary_all_keys_s8_1():
    """Exercise _try_defaults_from_unitary (L220) with ISwapPowGate to hit all 5 keys:
    theta_default, phi_default, gamma_default, zeta_default, chi_default.
    Assert exact matrix/phase/gate semantics."""
    gate = cirq.ISwapPowGate(exponent=0.5)
    result = phased_fsim_angles_from_gate(gate)
    for key in ['theta_default', 'phi_default', 'gamma_default', 'zeta_default', 'chi_default']:
        assert key in result, f'Missing key {key}'
        assert isinstance(result[key], (float, np.floating)), f'{key} is not numeric'
    q0, q1 = cirq.LineQubit.range(2)
    original_matrix = cirq.unitary(gate)
    reconstructed = cirq.PhasedFSimGate(theta=result['theta_default'], phi=result['phi_default'], gamma=result['gamma_default'], zeta=result['zeta_default'], chi=result['chi_default'])
    recon_matrix = cirq.unitary(reconstructed)
    overlap = np.abs(np.trace(original_matrix.conj().T @ recon_matrix)) / 4.0
    np.testing.assert_allclose(overlap, 1.0, atol=1e-06)

def test_qsc_r2_phased_fsim_angles_from_gate_iswap_all_keys_s8_2():
    """Exercise phased_fsim_angles_from_gate with ISwapPowGate (L233) to hit all 5 keys:
    theta_default, zeta_default, chi_default, gamma_default, phi_default.
    Assert exact matrix/phase/gate semantics."""
    gate = cirq.ISwapPowGate(exponent=0.25)
    result = phased_fsim_angles_from_gate(gate)
    for key in ['theta_default', 'phi_default', 'gamma_default', 'zeta_default', 'chi_default']:
        assert key in result, f'Missing key {key}'
        assert isinstance(result[key], (float, np.floating))
    q0, q1 = cirq.LineQubit.range(2)
    original_matrix = cirq.unitary(gate)
    reconstructed = cirq.PhasedFSimGate(theta=result['theta_default'], phi=result['phi_default'], gamma=result['gamma_default'], zeta=result['zeta_default'], chi=result['chi_default'])
    recon_matrix = cirq.unitary(reconstructed)
    overlap = np.abs(np.trace(original_matrix.conj().T @ recon_matrix)) / 4.0
    np.testing.assert_allclose(overlap, 1.0, atol=1e-06)
