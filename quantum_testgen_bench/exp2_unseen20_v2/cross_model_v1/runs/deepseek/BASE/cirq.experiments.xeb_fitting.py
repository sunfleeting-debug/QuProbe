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
