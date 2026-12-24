from __future__ import annotations

# === Segment 0 ===
import numpy as np
import pandas as pd
import pytest
import sympy
import cirq
from cirq.experiments.xeb_fitting import THETA_SYMBOL, ZETA_SYMBOL, CHI_SYMBOL, GAMMA_SYMBOL, PHI_SYMBOL, benchmark_2q_xeb_fidelities, XEBCharacterizationOptions, phased_fsim_angles_from_gate, XEBPhasedFSimCharacterizationOptions, SqrtISwapXEBOptions, parameterize_circuit, XEBCharacterizationResult, characterize_phased_fsim_parameters_with_xeb, characterize_phased_fsim_parameters_with_xeb_by_pair, exponential_decay, fit_exponential_decays, before_and_after_characterization

def _make_sampled_df(circuits, cycle_depths, rng, pair=('q0', 'q1')):
    """Build a synthetic sampled_df matching the structure expected by
    benchmark_2q_xeb_fidelities: MultiIndex (cycle_depth, circuit_i) with
    columns 'pure_probs', 'sampled_probs', 'pair'."""
    rows = []
    index = []
    for depth in cycle_depths:
        for i in range(len(circuits)):
            pure = rng.random(4)
            pure = pure / pure.sum()
            sampled = rng.random(4)
            sampled = sampled / sampled.sum()
            rows.append({'pure_probs': pure, 'sampled_probs': sampled, 'pair': pair})
            index.append((depth, i))
    idx = pd.MultiIndex.from_tuples(index, names=['cycle_depth', 'circuit_i'])
    return pd.DataFrame(rows, index=idx)

def _make_simple_circuits(n=2, n_circuits=2):
    q0, q1 = cirq.LineQubit.range(2)
    gate = cirq.PhasedFSimGate(theta=0.1, zeta=0.2, chi=0.3, gamma=0.4, phi=0.5)
    circuits = []
    for _ in range(n_circuits):
        circuits.append(cirq.Circuit([gate.on(q0, q1), cirq.X(q0) ** 0.5, gate.on(q0, q1)]))
    return circuits

def test_phased_fsim_angles_from_sqrt_iswap_s0_1():
    d = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP)
    assert d['theta_default'] == pytest.approx(-np.pi / 4)
    assert d['zeta_default'] == 0.0
    assert d['chi_default'] == 0.0
    assert d['gamma_default'] == 0.0
    assert d['phi_default'] == 0.0

def test_phased_fsim_angles_from_sqrt_iswap_inv_s0_2():
    d = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP_INV)
    assert d['theta_default'] == pytest.approx(np.pi / 4)
    assert d['phi_default'] == 0.0

def test_phased_fsim_angles_from_fsim_gate_s0_3():
    g = cirq.FSimGate(theta=0.3, phi=0.7)
    d = phased_fsim_angles_from_gate(g)
    assert d['theta_default'] == pytest.approx(0.3)
    assert d['phi_default'] == pytest.approx(0.7)
    assert d['zeta_default'] == 0.0
    assert d['chi_default'] == 0.0
    assert d['gamma_default'] == 0.0

def test_phased_fsim_angles_from_phased_fsim_gate_s0_4():
    g = cirq.PhasedFSimGate(theta=0.1, zeta=0.2, chi=0.3, gamma=0.4, phi=0.5)
    d = phased_fsim_angles_from_gate(g)
    assert d == {'theta_default': pytest.approx(0.1), 'zeta_default': pytest.approx(0.2), 'chi_default': pytest.approx(0.3), 'gamma_default': pytest.approx(0.4), 'phi_default': pytest.approx(0.5)}

def test_phased_fsim_angles_from_unitary_fallback_s0_5():
    g = cirq.PhasedFSimGate(theta=0.2, zeta=0.1, chi=0.05, gamma=0.3, phi=0.4)

    class _Wrapped(cirq.Gate):

        def _num_qubits_(self):
            return 2

        def _unitary_(self):
            return cirq.unitary(g)
    d = phased_fsim_angles_from_gate(_Wrapped())
    assert d['theta_default'] == pytest.approx(0.2, abs=1e-06)
    assert d['zeta_default'] == pytest.approx(0.1, abs=1e-06)
    assert d['chi_default'] == pytest.approx(0.05, abs=1e-06)
    assert d['gamma_default'] == pytest.approx(0.3, abs=1e-06)
    assert d['phi_default'] == pytest.approx(0.4, abs=1e-06)

def test_options_defaults_set_false_when_none_s0_6():
    opts = XEBPhasedFSimCharacterizationOptions()
    assert opts.defaults_set() is False

def test_options_defaults_set_true_when_all_set_s0_7():
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    assert opts.defaults_set() is True

def test_options_defaults_set_partial_raises_s0_8():
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1)
    with pytest.raises(ValueError, match='Some angles are set'):
        opts.defaults_set()

def test_options_get_initial_simplex_and_names_s0_9():
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5, characterize_chi=False, characterize_phi=False)
    simplex, names = opts.get_initial_simplex_and_names(initial_simplex_step_size=0.25)
    assert names == ['theta', 'zeta', 'gamma']
    assert simplex.shape == (4, 3)
    np.testing.assert_allclose(simplex[0], [0.1, 0.2, 0.4])
    np.testing.assert_allclose(simplex[1], [0.35, 0.2, 0.4])
    np.testing.assert_allclose(simplex[2], [0.1, 0.45, 0.4])
    np.testing.assert_allclose(simplex[3], [0.1, 0.2, 0.65])

def test_options_get_initial_simplex_missing_default_raises_s0_10():
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1)
    with pytest.raises(ValueError, match='zeta_default was not set'):
        opts.get_initial_simplex_and_names()

def test_options_get_parameterized_gate_symbols_s0_11():
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5, characterize_chi=False)
    g = opts.get_parameterized_gate()
    assert isinstance(g, cirq.PhasedFSimGate)
    assert g.theta == THETA_SYMBOL
    assert g.zeta == ZETA_SYMBOL
    assert g.chi == 0.3
    assert g.gamma == GAMMA_SYMBOL
    assert g.phi == PHI_SYMBOL

def test_options_should_parameterize_s0_12():
    q0, q1 = cirq.LineQubit.range(2)
    assert XEBPhasedFSimCharacterizationOptions.should_parameterize(cirq.PhasedFSimGate(theta=0.1).on(q0, q1))
    assert XEBPhasedFSimCharacterizationOptions.should_parameterize(cirq.ISwapPowGate(exponent=0.5).on(q0, q1))
    assert XEBPhasedFSimCharacterizationOptions.should_parameterize(cirq.FSimGate(theta=0.1, phi=0.2).on(q0, q1))
    assert not XEBPhasedFSimCharacterizationOptions.should_parameterize(cirq.CZ.on(q0, q1))

def test_options_with_defaults_from_gate_s0_13():
    opts = XEBPhasedFSimCharacterizationOptions(characterize_chi=False)
    new_opts = opts.with_defaults_from_gate(cirq.SQRT_ISWAP)
    assert new_opts.theta_default == pytest.approx(-np.pi / 4)
    assert new_opts.characterize_chi is False
    assert new_opts.defaults_set() is True

def test_sqrt_iswap_xeb_options_s0_14():
    opts = SqrtISwapXEBOptions()
    assert opts.theta_default == pytest.approx(-np.pi / 4)
    assert opts.defaults_set() is True

def test_options_json_dict_roundtrip_s0_15():
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    d = opts._json_dict_()
    assert d['theta_default'] == pytest.approx(0.1)
    assert d['characterize_theta'] is True

def test_parameterize_circuit_replaces_gates_s0_16():
    q0, q1 = cirq.LineQubit.range(2)
    gate = cirq.PhasedFSimGate(theta=0.1, zeta=0.2, chi=0.3, gamma=0.4, phi=0.5)
    circuit = cirq.Circuit([gate.on(q0, q1), cirq.X(q0)])
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    param_circuit = parameterize_circuit(circuit, opts)
    ops_list = list(param_circuit.all_operations())
    assert len(ops_list) == 2
    assert isinstance(ops_list[0].gate, cirq.PhasedFSimGate)
    assert ops_list[0].gate.theta == THETA_SYMBOL
    assert ops_list[1].gate == cirq.X

def test_parameterize_circuit_with_target_gatefamily_s0_17():
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit([cirq.CZ.on(q0, q1)])
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    gf = cirq.GateFamily(cirq.CZ)
    param_circuit = parameterize_circuit(circuit, opts, target_gatefamily=gf)
    ops_list = list(param_circuit.all_operations())
    assert isinstance(ops_list[0].gate, cirq.PhasedFSimGate)

def test_benchmark_2q_xeb_fidelities_empty_cycle_depths_raises_s0_18():
    rng = np.random.default_rng(42)
    circuits = _make_simple_circuits(n_circuits=2)
    sampled_df = _make_sampled_df(circuits, [1, 2], rng)
    with pytest.raises(ValueError, match='non-empty'):
        benchmark_2q_xeb_fidelities(sampled_df, circuits, cycle_depths=[])

def test_benchmark_2q_xeb_fidelities_missing_cycle_depth_raises_s0_19():
    rng = np.random.default_rng(42)
    circuits = _make_simple_circuits(n_circuits=2)
    sampled_df = _make_sampled_df(circuits, [1, 2], rng)
    with pytest.raises(ValueError, match='not available'):
        benchmark_2q_xeb_fidelities(sampled_df, circuits, cycle_depths=[1, 2, 3])

def test_exponential_decay_values_s0_20():
    depths = np.array([0, 1, 2, 3])
    out = exponential_decay(depths, 0.9, 0.8)
    np.testing.assert_allclose(out, [0.9, 0.9 * 0.8, 0.9 * 0.8 ** 2, 0.9 * 0.8 ** 3])

def test_fit_exponential_decays_all_nonpositive_returns_inf_s0_21():
    depths = np.arange(1, 5)
    fids = np.array([-1.0, -2.0, -3.0, -4.0])
    df = pd.DataFrame({'cycle_depth': depths, 'fidelity': fids, 'pair': ['q0_q1'] * len(depths)})
    fit = fit_exponential_decays(df)
    row = fit.iloc[0]
    assert row['a'] == 0
    assert row['layer_fid'] == 0
    assert np.isinf(row['a_std'])
    assert np.isinf(row['layer_fid_std'])

# === Segment 1 ===
import numpy as np
import pandas as pd
import pytest
import sympy
import cirq
from cirq.experiments.xeb_fitting import THETA_SYMBOL, ZETA_SYMBOL, CHI_SYMBOL, GAMMA_SYMBOL, PHI_SYMBOL, benchmark_2q_xeb_fidelities, XEBCharacterizationOptions, phased_fsim_angles_from_gate, XEBPhasedFSimCharacterizationOptions, SqrtISwapXEBOptions, parameterize_circuit, XEBCharacterizationResult, characterize_phased_fsim_parameters_with_xeb, characterize_phased_fsim_parameters_with_xeb_by_pair, exponential_decay, fit_exponential_decays, before_and_after_characterization

def _make_sampled_df_s1(circuits, cycle_depths, rng, pair=('q0', 'q1')):
    """Build a synthetic sampled_df matching the structure expected by
    benchmark_2q_xeb_fidelities: MultiIndex (cycle_depth, circuit_i) with
    columns 'pure_probs', 'sampled_probs', 'pair'."""
    rows = []
    index = []
    for depth in cycle_depths:
        for i in range(len(circuits)):
            pure = rng.random(4)
            pure = pure / pure.sum()
            sampled = rng.random(4)
            sampled = sampled / sampled.sum()
            rows.append({'pure_probs': pure, 'sampled_probs': sampled, 'pair': pair})
            index.append((depth, i))
    idx = pd.MultiIndex.from_tuples(index, names=['cycle_depth', 'circuit_i'])
    return pd.DataFrame(rows, index=idx)

def _make_simple_circuits_s1(n=2, n_circuits=2):
    q0, q1 = cirq.LineQubit.range(2)
    gate = cirq.PhasedFSimGate(theta=0.1, zeta=0.2, chi=0.3, gamma=0.4, phi=0.5)
    circuits = []
    for _ in range(n_circuits):
        circuits.append(cirq.Circuit([gate.on(q0, q1), cirq.X(q0) ** 0.5, gate.on(q0, q1)]))
    return circuits

def test_fit_exponential_decays_recovers_parameters_s1_1():
    depths = np.arange(1, 8)
    a_true, fid_true = (0.95, 0.9)
    fids = exponential_decay(depths, a_true, fid_true)
    df = pd.DataFrame({'cycle_depth': depths, 'fidelity': fids, 'fidelity_variance': np.full_like(fids, 1e-06), 'pair': ['q0_q1'] * len(depths)})
    fit = fit_exponential_decays(df)
    assert 'a' in fit.columns
    assert 'layer_fid' in fit.columns
    row = fit.iloc[0]
    assert row['a'] == pytest.approx(a_true, abs=0.001)
    assert row['layer_fid'] == pytest.approx(fid_true, abs=0.001)
    assert np.all(np.asarray(row['layer_fid_std']) >= 0)

# === Segment 2 ===
import numpy as np
import pandas as pd
import pytest
import sympy
import cirq
from cirq.experiments.xeb_fitting import THETA_SYMBOL, ZETA_SYMBOL, CHI_SYMBOL, GAMMA_SYMBOL, PHI_SYMBOL, benchmark_2q_xeb_fidelities, XEBCharacterizationOptions, phased_fsim_angles_from_gate, XEBPhasedFSimCharacterizationOptions, SqrtISwapXEBOptions, parameterize_circuit, XEBCharacterizationResult, characterize_phased_fsim_parameters_with_xeb, characterize_phased_fsim_parameters_with_xeb_by_pair, exponential_decay, fit_exponential_decays, before_and_after_characterization

def _make_fidelities_df(pairs, cycle_depths, layer_fid, a=0.9, seed=42):
    """Build a synthetic fidelities dataframe with exponential decay data."""
    rng = np.random.default_rng(seed)
    rows = []
    for pair in pairs:
        for depth in cycle_depths:
            fid = a * layer_fid ** depth
            rows.append({'cycle_depth': depth, 'fidelity': fid + rng.normal(0, 0.0001), 'pair': pair})
    return pd.DataFrame(rows)

def test_phased_fsim_angles_from_gate_known_gates_s2_1():
    d = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP)
    assert d['theta_default'] == pytest.approx(-np.pi / 4)
    assert d['phi_default'] == 0.0
    assert d['zeta_default'] == 0.0
    assert d['chi_default'] == 0.0
    assert d['gamma_default'] == 0.0
    d = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP_INV)
    assert d['theta_default'] == pytest.approx(np.pi / 4)
    fsim = cirq.FSimGate(theta=0.3, phi=0.7)
    d = phased_fsim_angles_from_gate(fsim)
    assert d['theta_default'] == pytest.approx(0.3)
    assert d['phi_default'] == pytest.approx(0.7)
    assert d['zeta_default'] == 0.0
    pfsim = cirq.PhasedFSimGate(theta=0.1, zeta=0.2, chi=0.3, gamma=0.4, phi=0.5)
    d = phased_fsim_angles_from_gate(pfsim)
    assert d['theta_default'] == pytest.approx(0.1)
    assert d['zeta_default'] == pytest.approx(0.2)
    assert d['chi_default'] == pytest.approx(0.3)
    assert d['gamma_default'] == pytest.approx(0.4)
    assert d['phi_default'] == pytest.approx(0.5)

def test_fit_exponential_decays_with_layer_columns_s2_2():
    cycle_depths = np.arange(1, 8)
    rows = []
    for layer_i in range(2):
        for pair_i in range(2):
            pair = (f'q{layer_i}', f'q{pair_i}')
            for depth in cycle_depths:
                rows.append({'cycle_depth': int(depth), 'fidelity': 0.9 * 0.95 ** depth, 'pair': pair, 'layer_i': layer_i, 'pair_i': pair_i})
    df = pd.DataFrame(rows)
    result = fit_exponential_decays(df)
    assert set(result.index.names) == {'layer_i', 'pair_i', 'pair'}
    assert len(result) == 4
    for _, row in result.iterrows():
        assert row['a'] == pytest.approx(0.9, abs=0.01)
        assert row['layer_fid'] == pytest.approx(0.95, abs=0.01)
        assert len(row['cycle_depths']) == len(cycle_depths)
        assert len(row['fidelities']) == len(cycle_depths)

def test_fit_exponential_decays_without_layer_columns_s2_3():
    cycle_depths = np.arange(1, 8)
    df = _make_fidelities_df([('q0', 'q1'), ('q2', 'q3')], cycle_depths, layer_fid=0.9)
    result = fit_exponential_decays(df)
    assert list(result.index.names) == ['pair']
    assert len(result) == 2
    for _, row in result.iterrows():
        assert row['a'] == pytest.approx(0.9, abs=0.01)
        assert row['layer_fid'] == pytest.approx(0.9, abs=0.01)

# === Segment 3 ===
import numpy as np
import pandas as pd
import pytest
import sympy
import cirq
from cirq.experiments.xeb_fitting import THETA_SYMBOL, ZETA_SYMBOL, CHI_SYMBOL, GAMMA_SYMBOL, PHI_SYMBOL, benchmark_2q_xeb_fidelities, XEBCharacterizationOptions, phased_fsim_angles_from_gate, XEBPhasedFSimCharacterizationOptions, SqrtISwapXEBOptions, parameterize_circuit, XEBCharacterizationResult, characterize_phased_fsim_parameters_with_xeb, characterize_phased_fsim_parameters_with_xeb_by_pair, exponential_decay, fit_exponential_decays, before_and_after_characterization

def _make_fidelities_df_s3(pairs, depths, layer_fids, a=0.9, seed=42):
    """Build a fidelities dataframe with columns cycle_depth, layer_i, pair, fidelity."""
    rng = np.random.default_rng(seed)
    rows = []
    for pair in pairs:
        for layer_i, lf in enumerate(layer_fids):
            for d in depths:
                fid = a * lf ** d + rng.normal(0, 0.0001)
                rows.append({'cycle_depth': d, 'layer_i': layer_i, 'pair': pair, 'fidelity': fid})
    return pd.DataFrame(rows)

def test_phased_fsim_angles_from_gate_unknown_gate_raises_s3_1():

    class _NoUnitaryGate(cirq.Gate):

        def _num_qubits_(self):
            return 2

        def _unitary_(self):
            return NotImplemented
    with pytest.raises(ValueError, match='Unknown default angles'):
        phased_fsim_angles_from_gate(_NoUnitaryGate())

def test_phased_fsim_angles_from_gate_known_gates_s3_2():
    d = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP)
    assert d['theta_default'] == pytest.approx(-np.pi / 4)
    assert d['phi_default'] == 0.0
    assert d['zeta_default'] == 0.0
    assert d['chi_default'] == 0.0
    assert d['gamma_default'] == 0.0
    d = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP_INV)
    assert d['theta_default'] == pytest.approx(np.pi / 4)
    fsim = cirq.FSimGate(theta=0.3, phi=0.7)
    d = phased_fsim_angles_from_gate(fsim)
    assert d['theta_default'] == pytest.approx(0.3)
    assert d['phi_default'] == pytest.approx(0.7)
    assert d['zeta_default'] == 0.0
    pfsim = cirq.PhasedFSimGate(theta=0.1, zeta=0.2, chi=0.3, gamma=0.4, phi=0.5)
    d = phased_fsim_angles_from_gate(pfsim)
    assert d['theta_default'] == pytest.approx(0.1)
    assert d['zeta_default'] == pytest.approx(0.2)
    assert d['chi_default'] == pytest.approx(0.3)
    assert d['gamma_default'] == pytest.approx(0.4)
    assert d['phi_default'] == pytest.approx(0.5)

def test_phased_fsim_angles_from_gate_unitary_fallback_s3_3():
    gate = cirq.ISwapPowGate(exponent=0.5)
    d = phased_fsim_angles_from_gate(gate)
    assert set(d.keys()) == {'theta_default', 'phi_default', 'gamma_default', 'zeta_default', 'chi_default'}
    reconstructed = cirq.PhasedFSimGate(theta=d['theta_default'], phi=d['phi_default'], gamma=d['gamma_default'], zeta=d['zeta_default'], chi=d['chi_default'])
    np.testing.assert_allclose(cirq.unitary(gate), cirq.unitary(reconstructed), atol=1e-06)

def test_phased_fsim_angles_from_gate_unitary_fallback_zero_cos_sin_s3_4():
    gate_cos_zero = cirq.PhasedFSimGate(theta=np.pi / 2, zeta=0.3, chi=0.4, gamma=0.1, phi=0.2)
    d = phased_fsim_angles_from_gate(gate_cos_zero)
    assert d['theta_default'] == pytest.approx(np.pi / 2, abs=1e-06)
    gate_sin_zero = cirq.PhasedFSimGate(theta=0.0, zeta=0.3, chi=0.4, gamma=0.1, phi=0.2)
    d = phased_fsim_angles_from_gate(gate_sin_zero)
    assert d['theta_default'] == pytest.approx(0.0, abs=1e-06)

def test_phased_fsim_angles_from_gate_unitary_not_representable_s3_5():

    class _NonFSimGate(cirq.Gate):

        def _num_qubits_(self):
            return 2

        def _unitary_(self):
            return np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)
    with pytest.raises(ValueError, match='Unknown default angles'):
        phased_fsim_angles_from_gate(_NonFSimGate())

# === Segment 4 ===
import numpy as np
import pandas as pd
import pytest
import sympy
import cirq
from cirq.experiments.xeb_fitting import THETA_SYMBOL, ZETA_SYMBOL, CHI_SYMBOL, GAMMA_SYMBOL, PHI_SYMBOL, benchmark_2q_xeb_fidelities, XEBCharacterizationOptions, phased_fsim_angles_from_gate, XEBPhasedFSimCharacterizationOptions, SqrtISwapXEBOptions, parameterize_circuit, XEBCharacterizationResult, characterize_phased_fsim_parameters_with_xeb, characterize_phased_fsim_parameters_with_xeb_by_pair, exponential_decay, fit_exponential_decays, before_and_after_characterization
from cirq.experiments.xeb_fitting import _try_defaults_from_unitary

def _random_unitary(d, seed=42):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    return Q * ph

def _random_density(d, seed=42):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    rho = A @ A.conj().T
    return rho / np.trace(rho)

def _phased_fsim_unitary(theta, zeta, chi, gamma, phi):
    return cirq.unitary(cirq.PhasedFSimGate(theta=theta, zeta=zeta, chi=chi, gamma=gamma, phi=phi))

def _make_sampled_df_s4(circuits, cycle_depths, qubits, seed=42):
    """Build a synthetic sampled_df matching the expected schema."""
    rng = np.random.default_rng(seed)
    rows = []
    for depth in cycle_depths:
        for i, circuit in enumerate(circuits):
            sim = cirq.Simulator()
            sub = cirq.Circuit(circuit.moments[:depth]) if depth > 0 else cirq.Circuit()
            result = sim.simulate(sub, qubit_order=qubits)
            pure_probs = np.abs(result.final_state_vector) ** 2
            sampled = rng.multinomial(1000, pure_probs) / 1000.0
            rows.append({'layer_i': 0, 'pair_i': 0, 'pair': f'{qubits[0]},{qubits[1]}', 'cycle_depth': depth, 'circuit_i': i, 'pure_probs': pure_probs, 'sampled_probs': sampled})
    df = pd.DataFrame(rows)
    df = df.set_index(['layer_i', 'pair_i', 'cycle_depth', 'circuit_i'])
    return df

def test_qsc_noobs_r1_symbols_are_distinct_and_named_s4_1():
    syms = [THETA_SYMBOL, ZETA_SYMBOL, CHI_SYMBOL, GAMMA_SYMBOL, PHI_SYMBOL]
    names = [s.name for s in syms]
    assert names == ['theta', 'zeta', 'chi', 'gamma', 'phi']
    assert len(set(syms)) == 5
    expr = THETA_SYMBOL + 2 * ZETA_SYMBOL - CHI_SYMBOL * GAMMA_SYMBOL + PHI_SYMBOL
    assert expr.free_symbols == set(syms)

def test_qsc_noobs_r1_phased_fsim_angles_from_gate_sqrt_iswap_s4_2():
    d = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP)
    assert d['theta_default'] == pytest.approx(-np.pi / 4)
    for k in ('zeta_default', 'chi_default', 'gamma_default', 'phi_default'):
        assert d[k] == 0.0
    d_inv = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP_INV)
    assert d_inv['theta_default'] == pytest.approx(np.pi / 4)
    for k in ('zeta_default', 'chi_default', 'gamma_default', 'phi_default'):
        assert d_inv[k] == 0.0

def test_qsc_noobs_r1_phased_fsim_angles_from_gate_fsim_and_phased_fsim_s4_3():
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
    assert d2 == {'theta_default': 0.11, 'zeta_default': 0.22, 'chi_default': 0.33, 'gamma_default': 0.44, 'phi_default': 0.55}

def test_qsc_noobs_r1_phased_fsim_angles_from_gate_unitary_fallback_s4_4():
    U = _random_unitary(4, seed=7)
    gate = cirq.MatrixGate(U)
    with pytest.raises(ValueError, match='Unknown default angles'):
        phased_fsim_angles_from_gate(gate)

def test_qsc_noobs_r1_try_defaults_from_unitary_recovers_phased_fsim_s4_5():
    theta, zeta, chi, gamma, phi = (0.37, -0.21, 0.13, 0.29, -0.41)
    U = _phased_fsim_unitary(theta, zeta, chi, gamma, phi)
    gate = cirq.MatrixGate(U)
    defaults = _try_defaults_from_unitary(gate)
    assert defaults is not None
    U_rec = _phased_fsim_unitary(defaults['theta_default'], defaults['zeta_default'], defaults['chi_default'], defaults['gamma_default'], defaults['phi_default'])
    np.testing.assert_allclose(U_rec, U, rtol=1e-06, atol=1e-07)

def test_qsc_noobs_r1_try_defaults_from_unitary_returns_none_for_generic_s4_6():
    U = _random_unitary(4, seed=11)
    gate = cirq.MatrixGate(U)
    assert _try_defaults_from_unitary(gate) is None

def test_qsc_noobs_r1_try_defaults_from_unitary_returns_none_for_non_unitary_s4_7():
    assert _try_defaults_from_unitary(cirq.MeasurementGate(1, key='m')) is None

def test_qsc_noobs_r1_options_iter_angles_and_characterization_s4_8():
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=True, characterize_gamma=False, characterize_phi=True, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    all_angles = list(opts._iter_angles())
    assert len(all_angles) == 5
    assert [s for _, _, s in all_angles] == [THETA_SYMBOL, ZETA_SYMBOL, CHI_SYMBOL, GAMMA_SYMBOL, PHI_SYMBOL]
    assert [c for c, _, _ in all_angles] == [True, False, True, False, True]
    char_angles = list(opts._iter_angles_for_characterization())
    assert [s for _, s in char_angles] == [THETA_SYMBOL, CHI_SYMBOL, PHI_SYMBOL]
    assert [d for d, _ in char_angles] == [0.1, 0.3, 0.5]

def test_qsc_noobs_r1_options_defaults_set_partial_raises_s4_9():
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1)
    with pytest.raises(ValueError, match='Some angles are set'):
        opts.defaults_set()

def test_qsc_noobs_r1_options_defaults_set_all_and_none_s4_10():
    none_opts = XEBPhasedFSimCharacterizationOptions()
    assert none_opts.defaults_set() is False
    all_opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    assert all_opts.defaults_set() is True

def test_qsc_noobs_r1_options_get_initial_simplex_and_names_s4_11():
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=True, characterize_gamma=False, characterize_phi=True, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    simplex, names = opts.get_initial_simplex_and_names(initial_simplex_step_size=0.25)
    assert names == ['theta', 'chi', 'phi']
    assert simplex.shape == (4, 3)
    np.testing.assert_allclose(simplex[0], [0.1, 0.3, 0.5])
    np.testing.assert_allclose(simplex[1], [0.35, 0.3, 0.5])
    np.testing.assert_allclose(simplex[2], [0.1, 0.55, 0.5])
    np.testing.assert_allclose(simplex[3], [0.1, 0.3, 0.75])

def test_qsc_noobs_r1_options_get_initial_simplex_missing_default_raises_s4_12():
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True)
    with pytest.raises(ValueError, match='theta_default was not set'):
        opts.get_initial_simplex_and_names()

def test_qsc_noobs_r1_options_get_parameterized_gate_symbols_and_values_s4_13():
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=True, characterize_gamma=False, characterize_phi=True, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    gate = opts.get_parameterized_gate()
    assert isinstance(gate, cirq.PhasedFSimGate)
    assert gate.theta == THETA_SYMBOL
    assert gate.zeta == 0.2
    assert gate.chi == CHI_SYMBOL
    assert gate.gamma == 0.4
    assert gate.phi == PHI_SYMBOL

def test_qsc_noobs_r1_options_should_parameterize_s4_14():
    assert XEBPhasedFSimCharacterizationOptions.should_parameterize(cirq.PhasedFSimGate(theta=0.1).on(*cirq.LineQubit.range(2)))
    assert XEBPhasedFSimCharacterizationOptions.should_parameterize(cirq.ISwapPowGate(exponent=0.5).on(*cirq.LineQubit.range(2)))
    assert XEBPhasedFSimCharacterizationOptions.should_parameterize(cirq.FSimGate(theta=0.1, phi=0.2).on(*cirq.LineQubit.range(2)))
    assert not XEBPhasedFSimCharacterizationOptions.should_parameterize(cirq.X.on(cirq.LineQubit(0)))

def test_qsc_noobs_r1_options_with_defaults_from_gate_roundtrip_s4_15():
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=True, characterize_gamma=False, characterize_phi=True)
    gate = cirq.PhasedFSimGate(theta=0.11, zeta=0.22, chi=0.33, gamma=0.44, phi=0.55)
    new_opts = opts.with_defaults_from_gate(gate)
    assert new_opts.theta_default == pytest.approx(0.11)
    assert new_opts.zeta_default == pytest.approx(0.22)
    assert new_opts.chi_default == pytest.approx(0.33)
    assert new_opts.gamma_default == pytest.approx(0.44)
    assert new_opts.phi_default == pytest.approx(0.55)
    assert new_opts.characterize_theta is True
    assert new_opts.characterize_zeta is False
    assert new_opts.characterize_chi is True
    assert new_opts.characterize_gamma is False
    assert new_opts.characterize_phi is True

def test_qsc_noobs_r1_sqrt_iswap_xeb_options_s4_16():
    opts = SqrtISwapXEBOptions()
    assert isinstance(opts, XEBPhasedFSimCharacterizationOptions)
    assert opts.theta_default == pytest.approx(-np.pi / 4)
    assert opts.zeta_default == 0.0
    assert opts.chi_default == 0.0
    assert opts.gamma_default == 0.0
    assert opts.phi_default == 0.0
    assert opts.defaults_set() is True

def test_qsc_noobs_r1_parameterize_circuit_replaces_phased_fsim_s4_17():
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.Moment([cirq.X(q0)]), cirq.Moment([cirq.PhasedFSimGate(theta=0.1, zeta=0.2, chi=0.3, gamma=0.4, phi=0.5).on(q0, q1)]), cirq.Moment([cirq.Y(q1)]))
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=True, characterize_gamma=False, characterize_phi=True, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    new_circuit = parameterize_circuit(circuit, opts)
    assert new_circuit[0].operations[0] == cirq.X(q0)
    assert new_circuit[2].operations[0] == cirq.Y(q1)
    mid_op = new_circuit[1].operations[0]
    assert isinstance(mid_op.gate, cirq.PhasedFSimGate)
    assert mid_op.gate.theta == THETA_SYMBOL
    assert mid_op.gate.zeta == 0.2
    assert mid_op.gate.chi == CHI_SYMBOL
    assert mid_op.gate.gamma == 0.4
    assert mid_op.gate.phi == PHI_SYMBOL

def test_qsc_noobs_r1_exponential_decay_exact_values_s4_18():
    depths = np.array([0, 1, 2, 3, 4])
    a = 0.9
    layer_fid = 0.85
    out = exponential_decay(depths, a, layer_fid)
    expected = a * layer_fid ** depths
    np.testing.assert_allclose(out, expected, rtol=1e-12, atol=1e-12)
    assert out[0] == pytest.approx(a)
    assert np.all(np.diff(out) < 0)

def test_qsc_noobs_r1_fit_exponential_decays_recovers_parameters_s4_19():
    rng = np.random.default_rng(42)
    depths = np.arange(0, 10)
    a_true = 0.95
    fid_true = 0.9
    fids = exponential_decay(depths, a_true, fid_true)
    fids = fids + rng.normal(scale=0.0001, size=fids.shape)
    df = pd.DataFrame({'pair': ['q0,q1'] * len(depths), 'cycle_depth': depths, 'fidelity': fids, 'fidelity_variance': np.full(len(depths), 1e-06)})
    fit_df = fit_exponential_decays(df)
    assert len(fit_df) == 1
    row = fit_df.iloc[0]
    assert row['a'] == pytest.approx(a_true, abs=0.01)
    assert row['layer_fid'] == pytest.approx(fid_true, abs=0.01)
    np.testing.assert_allclose(row['cycle_depths'], depths)
    np.testing.assert_allclose(row['fidelities'], fids)

def test_qsc_noobs_r1_fit_exponential_decays_insufficient_positive_points_s4_20():
    df = pd.DataFrame({'pair': ['q0,q1'] * 3, 'cycle_depth': [0, 1, 2], 'fidelity': [0.5, 0.0, -0.1]})
    fit_df = fit_exponential_decays(df)
    row = fit_df.iloc[0]
    assert row['a'] == 0
    assert row['layer_fid'] == 0
    assert np.isinf(row['a_std'])
    assert np.isinf(row['layer_fid_std'])

def test_qsc_noobs_r1_fit_exponential_decays_with_layer_i_s4_21():
    depths = np.arange(0, 6)
    fids = exponential_decay(depths, 0.9, 0.8)
    df = pd.DataFrame({'layer_i': [0] * len(depths), 'pair_i': [0] * len(depths), 'pair': ['q0,q1'] * len(depths), 'cycle_depth': depths, 'fidelity': fids})
    fit_df = fit_exponential_decays(df)
    assert len(fit_df) == 1
    row = fit_df.iloc[0]
    assert row['a'] == pytest.approx(0.9, abs=0.01)
    assert row['layer_fid'] == pytest.approx(0.8, abs=0.01)

def test_qsc_noobs_r1_benchmark_2q_xeb_fidelities_empty_cycle_depths_raises_s4_22():
    q0, q1 = cirq.LineQubit.range(2)
    qubits = [q0, q1]
    gate = cirq.PhasedFSimGate(theta=0.37)
    circuit = cirq.Circuit(cirq.Moment([gate.on(q0, q1)]))
    sampled_df = _make_sampled_df_s4([circuit], [1], qubits, seed=42)
    with pytest.raises(ValueError, match='non-empty'):
        benchmark_2q_xeb_fidelities(sampled_df, [circuit], cycle_depths=[])

def test_qsc_noobs_r1_benchmark_2q_xeb_fidelities_missing_cycle_depth_raises_s4_23():
    q0, q1 = cirq.LineQubit.range(2)
    qubits = [q0, q1]
    gate = cirq.PhasedFSimGate(theta=0.37)
    circuit = cirq.Circuit(cirq.Moment([gate.on(q0, q1)]))
    sampled_df = _make_sampled_df_s4([circuit], [1], qubits, seed=42)
    with pytest.raises(ValueError, match='not available in `sampled_df`'):
        benchmark_2q_xeb_fidelities(sampled_df, [circuit], cycle_depths=[1, 5])

# === Segment 5 ===
import numpy as np
import pandas as pd
import pytest
import sympy
import cirq
from cirq.experiments.xeb_fitting import THETA_SYMBOL, ZETA_SYMBOL, CHI_SYMBOL, GAMMA_SYMBOL, PHI_SYMBOL, benchmark_2q_xeb_fidelities, XEBCharacterizationOptions, phased_fsim_angles_from_gate, XEBPhasedFSimCharacterizationOptions, SqrtISwapXEBOptions, parameterize_circuit, XEBCharacterizationResult, characterize_phased_fsim_parameters_with_xeb, characterize_phased_fsim_parameters_with_xeb_by_pair, exponential_decay, fit_exponential_decays, before_and_after_characterization

def _make_sampled_df_s5(circuits, cycle_depths, qubits, seed=42):
    """Build a synthetic sampled_df matching the expected schema."""
    rng = np.random.default_rng(seed)
    rows = []
    for depth in cycle_depths:
        for i, circuit in enumerate(circuits):
            sim = cirq.Simulator()
            sub = cirq.Circuit(circuit.moments[:depth]) if depth > 0 else cirq.Circuit()
            result = sim.simulate(sub, qubit_order=qubits)
            pure_probs = np.abs(result.final_state_vector) ** 2
            sampled = rng.multinomial(1000, pure_probs) / 1000.0
            rows.append({'layer_i': 0, 'pair_i': 0, 'pair': f'{qubits[0]},{qubits[1]}', 'cycle_depth': depth, 'circuit_i': i, 'pure_probs': pure_probs, 'sampled_probs': sampled})
    df = pd.DataFrame(rows)
    df = df.set_index(['layer_i', 'pair_i', 'cycle_depth', 'circuit_i'])
    return df

def _make_long_circuit(gate, q0, q1, n_cycles=6):
    """Build a circuit with enough moments to cover cycle_depths up to n_cycles."""
    moments = []
    for k in range(n_cycles):
        moments.append(cirq.Moment([gate.on(q0, q1)]))
        moments.append(cirq.Moment([cirq.X(q0) if k % 2 == 0 else cirq.Y(q1)]))
    return cirq.Circuit(moments)

def test_qsc_noobs_r1_options_json_dict_roundtrip_s5_1():
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    d = opts._json_dict_()
    assert d['characterize_theta'] is True
    assert d['characterize_zeta'] is False
    assert d['theta_default'] == pytest.approx(0.1)
    assert d['phi_default'] == pytest.approx(0.5)
    restored = cirq.read_json(json_text=cirq.to_json(opts))
    assert isinstance(restored, XEBPhasedFSimCharacterizationOptions)
    assert restored.characterize_theta is True
    assert restored.characterize_zeta is False
    assert restored.theta_default == pytest.approx(0.1)
    assert restored.phi_default == pytest.approx(0.5)

def test_qsc_noobs_r1_before_and_after_characterization_s5_2():
    depths = np.arange(0, 6)
    fids_0 = exponential_decay(depths, 0.9, 0.8)
    fids_c = exponential_decay(depths, 0.95, 0.9)
    df_0 = pd.DataFrame({'pair': ['q0,q1'] * len(depths), 'cycle_depth': depths, 'fidelity': fids_0})
    df_c = pd.DataFrame({'pair': ['q0,q1'] * len(depths), 'cycle_depth': depths, 'fidelity': fids_c})
    result = XEBCharacterizationResult(optimization_results={'q0,q1': None}, final_params={'q0,q1': {'theta': 0.37, 'zeta': 0.21}}, fidelities_df=df_c)
    joined = before_and_after_characterization(df_0, result)
    assert 'a_0' in joined.columns
    assert 'a_c' in joined.columns
    assert 'layer_fid_0' in joined.columns
    assert 'layer_fid_c' in joined.columns
    assert 'characterized_angles' in joined.columns
    assert 'theta' in joined.columns
    assert 'zeta' in joined.columns
    row = joined.loc['q0,q1']
    assert row['theta'] == pytest.approx(0.37)
    assert row['zeta'] == pytest.approx(0.21)
    assert row['characterized_angles'] == {'theta': 0.37, 'zeta': 0.21}
    assert row['layer_fid_c'] > row['layer_fid_0']
