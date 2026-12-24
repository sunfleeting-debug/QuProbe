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

def _phased_fsim_unitary(theta, zeta, chi, gamma, phi):
    return cirq.unitary(cirq.PhasedFSimGate(theta=theta, zeta=zeta, chi=chi, gamma=gamma, phi=phi))

def _make_sampled_df_s4(circuits, cycle_depths, param_resolver=None, seed=42):
    """Build a synthetic sampled_df compatible with benchmark_2q_xeb_fidelities."""
    from cirq.experiments.xeb_simulation import simulate_2q_xeb_circuits
    sim_df = simulate_2q_xeb_circuits(circuits=circuits, cycle_depths=cycle_depths, param_resolver=param_resolver)
    rng = np.random.default_rng(seed)
    rows = []
    for (cycle_depth,), row in sim_df.iterrows():
        pure = np.asarray(row['pure_probs'], dtype=float)
        sampled = rng.multinomial(2000, pure / pure.sum()) / 2000.0
        rows.append({'cycle_depth': cycle_depth, 'pure_probs': pure, 'sampled_probs': sampled})
    df = pd.DataFrame(rows).set_index('cycle_depth')
    return df

def test_qsc_r1_try_defaults_from_unitary_all_five_keys_exact_s4_1():
    """Exercise all 5 keys of _try_defaults_from_unitary and verify exact gate semantics."""
    theta = 0.37
    zeta = 0.23
    chi = -0.41
    gamma = 0.19
    phi = 0.53
    gate = cirq.PhasedFSimGate(theta=theta, zeta=zeta, chi=chi, gamma=gamma, phi=phi)
    defaults = _try_defaults_from_unitary(gate)
    assert defaults is not None
    for key in ('theta_default', 'phi_default', 'gamma_default', 'zeta_default', 'chi_default'):
        assert key in defaults
    u_ref = cirq.unitary(gate)
    u_rec = _phased_fsim_unitary(defaults['theta_default'], defaults['zeta_default'], defaults['chi_default'], defaults['gamma_default'], defaults['phi_default'])
    overlap = abs(np.trace(u_ref.conj().T @ u_rec)) / u_ref.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.exp(1j * defaults['theta_default']), np.exp(1j * theta), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.exp(1j * defaults['phi_default']), np.exp(1j * phi), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.exp(1j * defaults['gamma_default']), np.exp(1j * gamma), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.exp(1j * defaults['zeta_default']), np.exp(1j * zeta), rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(np.exp(1j * defaults['chi_default']), np.exp(1j * chi), rtol=1e-06, atol=1e-07)

def test_qsc_r1_try_defaults_from_unitary_returns_none_for_non_phased_fsim_s4_2():
    """A generic non-PhasedFSim unitary should return None."""
    rng = np.random.default_rng(42)
    Z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    Q, R = np.linalg.qr(Z)
    ph = np.diag(R) / np.abs(np.diag(R))
    U = Q * ph

    class _GenericGate(cirq.Gate):

        def _num_qubits_(self):
            return 2

        def _unitary_(self):
            return U
    assert _try_defaults_from_unitary(_GenericGate()) is None

def test_qsc_r1_phased_fsim_angles_from_gate_phased_fsim_all_keys_s4_3():
    """Exercise all 5 keys of phased_fsim_angles_from_gate for PhasedFSimGate."""
    theta, zeta, chi, gamma, phi = (0.37, 0.23, -0.41, 0.19, 0.53)
    gate = cirq.PhasedFSimGate(theta=theta, zeta=zeta, chi=chi, gamma=gamma, phi=phi)
    defaults = phased_fsim_angles_from_gate(gate)
    assert defaults['theta_default'] == theta
    assert defaults['zeta_default'] == zeta
    assert defaults['chi_default'] == chi
    assert defaults['gamma_default'] == gamma
    assert defaults['phi_default'] == phi
    u_ref = cirq.unitary(gate)
    u_rec = _phased_fsim_unitary(defaults['theta_default'], defaults['zeta_default'], defaults['chi_default'], defaults['gamma_default'], defaults['phi_default'])
    np.testing.assert_allclose(u_rec, u_ref, rtol=1e-06, atol=1e-07)

def test_qsc_r1_phased_fsim_angles_from_gate_fsim_and_sqrt_iswap_s4_4():
    """Exercise FSimGate and SQRT_ISWAP branches with exact semantics."""
    fsim = cirq.FSimGate(theta=0.37, phi=0.73)
    defaults = phased_fsim_angles_from_gate(fsim)
    assert defaults['theta_default'] == 0.37
    assert defaults['phi_default'] == 0.73
    assert defaults['zeta_default'] == 0.0
    assert defaults['chi_default'] == 0.0
    assert defaults['gamma_default'] == 0.0
    d_sqrt = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP)
    np.testing.assert_allclose(d_sqrt['theta_default'], -np.pi / 4, rtol=1e-06, atol=1e-07)
    assert d_sqrt['phi_default'] == 0.0
    assert d_sqrt['zeta_default'] == 0.0
    assert d_sqrt['chi_default'] == 0.0
    assert d_sqrt['gamma_default'] == 0.0
    d_inv = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP_INV)
    np.testing.assert_allclose(d_inv['theta_default'], np.pi / 4, rtol=1e-06, atol=1e-07)

def test_qsc_r1_characterize_options_initial_simplex_and_names_s4_5():
    """Exercise get_initial_simplex_and_names and verify exact simplex structure."""
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=False, characterize_gamma=True, characterize_phi=False, theta_default=0.1, zeta_default=0.2, chi_default=0.0, gamma_default=0.3, phi_default=0.0)
    simplex, names = opts.get_initial_simplex_and_names(initial_simplex_step_size=0.25)
    assert names == ['theta', 'zeta', 'gamma']
    assert simplex.shape == (4, 3)
    np.testing.assert_allclose(simplex[0], [0.1, 0.2, 0.3], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(simplex[1], [0.35, 0.2, 0.3], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(simplex[2], [0.1, 0.45, 0.3], rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(simplex[3], [0.1, 0.2, 0.55], rtol=1e-06, atol=1e-07)

def test_qsc_r1_characterize_options_missing_default_raises_s4_6():
    """get_initial_simplex_and_names should raise if a characterized default is None."""
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=False, characterize_gamma=False, characterize_phi=False, theta_default=None)
    with pytest.raises(ValueError, match='theta_default was not set'):
        opts.get_initial_simplex_and_names()

def test_qsc_r1_characterize_options_defaults_set_partial_raises_s4_7():
    """defaults_set should raise when only some defaults are set."""
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=None, chi_default=None, gamma_default=None, phi_default=None)
    with pytest.raises(ValueError, match='Some angles are set'):
        opts.defaults_set()

def test_qsc_r1_characterize_options_defaults_set_all_and_none_s4_8():
    """defaults_set returns True when all set, False when none set."""
    none_opts = XEBPhasedFSimCharacterizationOptions()
    assert none_opts.defaults_set() is False
    all_opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    assert all_opts.defaults_set() is True

def test_qsc_r1_characterize_options_get_parameterized_gate_symbols_s4_9():
    """get_parameterized_gate should use symbols for characterized angles and defaults otherwise."""
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=True, characterize_gamma=False, characterize_phi=True, theta_default=0.0, zeta_default=0.2, chi_default=0.0, gamma_default=0.4, phi_default=0.0)
    gate = opts.get_parameterized_gate()
    assert isinstance(gate, cirq.PhasedFSimGate)
    assert gate.theta == THETA_SYMBOL
    assert gate.zeta == 0.2
    assert gate.chi == CHI_SYMBOL
    assert gate.gamma == 0.4
    assert gate.phi == PHI_SYMBOL

def test_qsc_r1_characterize_options_with_defaults_from_gate_s4_10():
    """with_defaults_from_gate should populate all five defaults from a PhasedFSimGate."""
    gate = cirq.PhasedFSimGate(theta=0.37, zeta=0.23, chi=-0.41, gamma=0.19, phi=0.53)
    opts = XEBPhasedFSimCharacterizationOptions().with_defaults_from_gate(gate)
    assert opts.theta_default == 0.37
    assert opts.zeta_default == 0.23
    assert opts.chi_default == -0.41
    assert opts.gamma_default == 0.19
    assert opts.phi_default == 0.53
    assert opts.defaults_set() is True

def test_qsc_r1_sqrt_iswap_xeb_options_s4_11():
    """SqrtISwapXEBOptions should set theta_default to -pi/4 and others to 0."""
    opts = SqrtISwapXEBOptions()
    np.testing.assert_allclose(opts.theta_default, -np.pi / 4, rtol=1e-06, atol=1e-07)
    assert opts.zeta_default == 0.0
    assert opts.chi_default == 0.0
    assert opts.gamma_default == 0.0
    assert opts.phi_default == 0.0

def test_qsc_r1_characterize_options_json_dict_s4_12():
    """_json_dict_ should include all dataclass fields."""
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    d = opts._json_dict_()
    assert d['theta_default'] == 0.1
    assert d['zeta_default'] == 0.2
    assert d['chi_default'] == 0.3
    assert d['gamma_default'] == 0.4
    assert d['phi_default'] == 0.5
    assert d['characterize_theta'] is True

def test_qsc_r1_should_parameterize_s4_13():
    """should_parameterize should accept PhasedFSimGate, ISwapPowGate, FSimGate."""
    q0, q1 = cirq.LineQubit.range(2)
    assert XEBPhasedFSimCharacterizationOptions.should_parameterize(cirq.PhasedFSimGate(theta=0.1).on(q0, q1))
    assert XEBPhasedFSimCharacterizationOptions.should_parameterize(cirq.ISwapPowGate(exponent=0.5).on(q0, q1))
    assert XEBPhasedFSimCharacterizationOptions.should_parameterize(cirq.FSimGate(theta=0.1, phi=0.2).on(q0, q1))
    assert not XEBPhasedFSimCharacterizationOptions.should_parameterize(cirq.CZ.on(q0, q1))

def test_qsc_r1_parameterize_circuit_replaces_gates_s4_14():
    """parameterize_circuit should replace PhasedFSim-like gates with the parameterized gate."""
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.PhasedFSimGate(theta=0.1, zeta=0.2, chi=0.3, gamma=0.4, phi=0.5).on(q0, q1), cirq.X(q0))
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.0, zeta_default=0.0, chi_default=0.0, gamma_default=0.0, phi_default=0.0)
    param_circuit = parameterize_circuit(circuit, opts)
    ops_list = list(param_circuit.all_operations())
    assert len(ops_list) == 2
    assert isinstance(ops_list[0].gate, cirq.PhasedFSimGate)
    assert ops_list[0].gate.theta == THETA_SYMBOL
    assert ops_list[0].gate.zeta == ZETA_SYMBOL
    assert ops_list[0].gate.chi == CHI_SYMBOL
    assert ops_list[0].gate.gamma == GAMMA_SYMBOL
    assert ops_list[0].gate.phi == PHI_SYMBOL
    assert ops_list[1].gate == cirq.X

def test_qsc_r1_parameterize_circuit_with_target_gatefamily_s4_15():
    """target_gatefamily should also parameterize matching gates."""
    q0, q1 = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.CZ.on(q0, q1))
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.0, zeta_default=0.0, chi_default=0.0, gamma_default=0.0, phi_default=0.0)
    gf = cirq.GateFamily(cirq.CZ)
    param_circuit = parameterize_circuit(circuit, opts, target_gatefamily=gf)
    ops_list = list(param_circuit.all_operations())
    assert isinstance(ops_list[0].gate, cirq.PhasedFSimGate)

def test_qsc_r1_fit_exponential_decays_without_variance_s4_16():
    """fit_exponential_decays should work without fidelity_variance column."""
    cycle_depths = np.array([1, 2, 3, 4, 5])
    fidelities = 0.95 * 0.9 ** cycle_depths
    df = pd.DataFrame({'cycle_depth': cycle_depths, 'fidelity': fidelities, 'pair': [('q0', 'q1')] * len(cycle_depths)})
    result = fit_exponential_decays(df)
    row = result.iloc[0]
    np.testing.assert_allclose(row['a'], 0.95, rtol=0.001, atol=0.0001)
    np.testing.assert_allclose(row['layer_fid'], 0.9, rtol=0.001, atol=0.0001)

def test_qsc_r1_fit_exponential_decays_with_layer_i_s4_17():
    """fit_exponential_decays should group by layer_i, pair_i, pair when present."""
    cycle_depths = np.array([1, 2, 3, 4, 5])
    fidelities = 0.95 * 0.9 ** cycle_depths
    df = pd.DataFrame({'cycle_depth': cycle_depths, 'fidelity': fidelities, 'layer_i': [0] * len(cycle_depths), 'pair_i': [0] * len(cycle_depths), 'pair': [('q0', 'q1')] * len(cycle_depths)})
    result = fit_exponential_decays(df)
    assert len(result) == 1
    row = result.iloc[0]
    np.testing.assert_allclose(row['a'], 0.95, rtol=0.001, atol=0.0001)
    np.testing.assert_allclose(row['layer_fid'], 0.9, rtol=0.001, atol=0.0001)

def test_qsc_r1_exponential_decay_exact_s4_18():
    """exponential_decay should compute a * layer_fid**cycle_depths exactly."""
    cycle_depths = np.array([0, 1, 2, 3])
    a = 0.95
    layer_fid = 0.9
    result = exponential_decay(cycle_depths, a, layer_fid)
    expected = a * layer_fid ** cycle_depths
    np.testing.assert_allclose(result, expected, rtol=1e-06, atol=1e-07)

def test_qsc_r1_phased_fsim_angles_from_gate_iswap_pow_s4_19():
    """ISwapPowGate should be handled via _try_defaults_from_unitary."""
    gate = cirq.ISwapPowGate(exponent=0.5)
    defaults = phased_fsim_angles_from_gate(gate)
    np.testing.assert_allclose(defaults['theta_default'], -np.pi / 4, rtol=1e-06, atol=1e-07)
    u_ref = cirq.unitary(gate)
    u_rec = _phased_fsim_unitary(defaults['theta_default'], defaults['zeta_default'], defaults['chi_default'], defaults['gamma_default'], defaults['phi_default'])
    overlap = abs(np.trace(u_ref.conj().T @ u_rec)) / u_ref.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_phased_fsim_angles_from_gate_generic_unitary_s4_20():
    """A generic PhasedFSim-like unitary should be recovered via _try_defaults_from_unitary."""
    theta, zeta, chi, gamma, phi = (0.37, 0.23, -0.41, 0.19, 0.53)
    u = _phased_fsim_unitary(theta, zeta, chi, gamma, phi)

    class _GenericGate(cirq.Gate):

        def _num_qubits_(self):
            return 2

        def _unitary_(self):
            return u
    defaults = phased_fsim_angles_from_gate(_GenericGate())
    u_rec = _phased_fsim_unitary(defaults['theta_default'], defaults['zeta_default'], defaults['chi_default'], defaults['gamma_default'], defaults['phi_default'])
    overlap = abs(np.trace(u.conj().T @ u_rec)) / u.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_characterize_options_iter_angles_s4_21():
    """_iter_angles should yield all five (characterize, default, symbol) tuples."""
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=True, characterize_gamma=False, characterize_phi=True, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    angles = list(opts._iter_angles())
    assert len(angles) == 5
    assert angles[0] == (True, 0.1, THETA_SYMBOL)
    assert angles[1] == (False, 0.2, ZETA_SYMBOL)
    assert angles[2] == (True, 0.3, CHI_SYMBOL)
    assert angles[3] == (False, 0.4, GAMMA_SYMBOL)
    assert angles[4] == (True, 0.5, PHI_SYMBOL)
    char_angles = list(opts._iter_angles_for_characterization())
    assert len(char_angles) == 3
    assert char_angles[0] == (0.1, THETA_SYMBOL)
    assert char_angles[1] == (0.3, CHI_SYMBOL)
    assert char_angles[2] == (0.5, PHI_SYMBOL)

def test_qsc_r1_characterize_options_abstract_base_s4_22():
    """XEBCharacterizationOptions is abstract and cannot be instantiated."""
    with pytest.raises(TypeError):
        XEBCharacterizationOptions()

# === Segment 5 ===
import numpy as np
import pandas as pd
import pytest
import sympy
import cirq
from cirq.experiments.xeb_fitting import THETA_SYMBOL, ZETA_SYMBOL, CHI_SYMBOL, GAMMA_SYMBOL, PHI_SYMBOL, benchmark_2q_xeb_fidelities, XEBCharacterizationOptions, phased_fsim_angles_from_gate, XEBPhasedFSimCharacterizationOptions, SqrtISwapXEBOptions, parameterize_circuit, XEBCharacterizationResult, characterize_phased_fsim_parameters_with_xeb, characterize_phased_fsim_parameters_with_xeb_by_pair, exponential_decay, fit_exponential_decays, before_and_after_characterization
from cirq.experiments.xeb_fitting import _try_defaults_from_unitary

def _phased_fsim_unitary_s5(theta, zeta, chi, gamma, phi):
    return cirq.unitary(cirq.PhasedFSimGate(theta=theta, zeta=zeta, chi=chi, gamma=gamma, phi=phi))

def _make_sampled_df_s5(circuits, cycle_depths, param_resolver=None, seed=42):
    """Build a synthetic sampled_df compatible with benchmark_2q_xeb_fidelities."""
    from cirq.experiments.xeb_simulation import simulate_2q_xeb_circuits
    sim_df = simulate_2q_xeb_circuits(circuits=circuits, cycle_depths=cycle_depths, param_resolver=param_resolver)
    rng = np.random.default_rng(seed)
    rows = []
    for (cycle_depth,), row in sim_df.iterrows():
        pure = np.asarray(row['pure_probs'], dtype=float)
        sampled = rng.multinomial(2000, pure / pure.sum()) / 2000.0
        rows.append({'cycle_depth': cycle_depth, 'pure_probs': pure, 'sampled_probs': sampled})
    df = pd.DataFrame(rows).set_index('cycle_depth')
    return df

def _make_repeated_circuit(gate, q0, q1, n_reps):
    """Circuit with n_reps applications of gate so cycle_depth up to n_reps is valid."""
    return cirq.Circuit([gate.on(q0, q1)] * n_reps)

def test_qsc_r1_phased_fsim_angles_from_gate_exact_semantics_s5_1():
    """Exercise all 5 keys returned by phased_fsim_angles_from_gate with exact semantics."""
    theta, zeta, chi, gamma, phi = (0.37, 0.23, -0.41, 0.19, 0.53)
    gate = cirq.PhasedFSimGate(theta=theta, zeta=zeta, chi=chi, gamma=gamma, phi=phi)
    angles = phased_fsim_angles_from_gate(gate)
    for key in ('theta_default', 'zeta_default', 'chi_default', 'gamma_default', 'phi_default'):
        assert key in angles
    np.testing.assert_allclose(angles['theta_default'], theta, atol=1e-08)
    np.testing.assert_allclose(angles['zeta_default'], zeta, atol=1e-08)
    np.testing.assert_allclose(angles['chi_default'], chi, atol=1e-08)
    np.testing.assert_allclose(angles['gamma_default'], gamma, atol=1e-08)
    np.testing.assert_allclose(angles['phi_default'], phi, atol=1e-08)
    rebuilt = cirq.PhasedFSimGate(theta=angles['theta_default'], zeta=angles['zeta_default'], chi=angles['chi_default'], gamma=angles['gamma_default'], phi=angles['phi_default'])
    np.testing.assert_allclose(cirq.unitary(rebuilt), cirq.unitary(gate), atol=1e-08)

def test_qsc_r1_try_defaults_from_unitary_exercises_all_keys_s5_2():
    """Exercise all 5 keys of _try_defaults_from_unitary with exact semantics."""
    theta, zeta, chi, gamma, phi = (0.37, 0.23, -0.41, 0.19, 0.53)
    gate = cirq.PhasedFSimGate(theta=theta, zeta=zeta, chi=chi, gamma=gamma, phi=phi)
    unitary = cirq.unitary(gate)
    defaults = _try_defaults_from_unitary(unitary)
    for key in ('theta_default', 'phi_default', 'gamma_default', 'zeta_default', 'chi_default'):
        assert key in defaults
    rebuilt = cirq.PhasedFSimGate(theta=defaults['theta_default'], zeta=defaults['zeta_default'], chi=defaults['chi_default'], gamma=defaults['gamma_default'], phi=defaults['phi_default'])
    u_rebuilt = cirq.unitary(rebuilt)
    overlap = abs(np.trace(unitary.conj().T @ u_rebuilt)) / unitary.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r1_fit_exponential_decays_all_keys_s5_3():
    """Exercise all 6 keys of fit_exponential_decays._per_pair and verify exact values."""
    cycle_depths = np.array([1, 2, 3, 4, 5])
    a_true = 0.95
    layer_fid_true = 0.9
    fidelities = a_true * layer_fid_true ** cycle_depths
    fidelity_variance = np.full_like(fidelities, 0.0001)
    df = pd.DataFrame({'cycle_depth': cycle_depths, 'fidelity': fidelities, 'fidelity_variance': fidelity_variance, 'pair': [('q0', 'q1')] * len(cycle_depths)})
    result = fit_exponential_decays(df)
    row = result.iloc[0]
    for key in ('a', 'layer_fid', 'cycle_depths', 'fidelities', 'a_std', 'layer_fid_std'):
        assert key in result.columns
    np.testing.assert_allclose(row['a'], a_true, rtol=0.001, atol=0.0001)
    np.testing.assert_allclose(row['layer_fid'], layer_fid_true, rtol=0.001, atol=0.0001)
    np.testing.assert_allclose(row['cycle_depths'], cycle_depths, rtol=1e-06, atol=1e-07)
    np.testing.assert_allclose(row['fidelities'], fidelities, rtol=1e-06, atol=1e-07)
    layer_fid_std = np.asarray(row['layer_fid_std'], dtype=float)
    assert np.all(layer_fid_std >= np.sqrt(0.0001) - 1e-09)

# === Segment 6 ===
import numpy as np
import pandas as pd
import pytest
import sympy
import cirq
from cirq.experiments.xeb_fitting import THETA_SYMBOL, ZETA_SYMBOL, CHI_SYMBOL, GAMMA_SYMBOL, PHI_SYMBOL, benchmark_2q_xeb_fidelities, XEBCharacterizationOptions, phased_fsim_angles_from_gate, XEBPhasedFSimCharacterizationOptions, SqrtISwapXEBOptions, parameterize_circuit, XEBCharacterizationResult, characterize_phased_fsim_parameters_with_xeb, characterize_phased_fsim_parameters_with_xeb_by_pair, exponential_decay, fit_exponential_decays, before_and_after_characterization
from cirq.experiments.xeb_fitting import _try_defaults_from_unitary

def _make_phased_fsim_gate(theta, zeta, chi, gamma, phi):
    return cirq.PhasedFSimGate(theta=theta, zeta=zeta, chi=chi, gamma=gamma, phi=phi)

def _make_sampled_df_s6(circuits, cycle_depths, param_resolver=None, seed=42):
    """Build a sampled_df compatible with benchmark_2q_xeb_fidelities."""
    rng = np.random.default_rng(seed)
    rows = []
    for i, circuit in enumerate(circuits):
        for depth in cycle_depths:
            probs = rng.random(4)
            probs = probs / probs.sum()
            samples = rng.choice(4, size=200, p=probs)
            rows.append({'layer_i': 0, 'pair_i': 0, 'pair': (cirq.GridQubit(0, 0), cirq.GridQubit(0, 1)), 'cycle_depth': depth, 'sampled_probs': probs, 'sampled_counts': np.bincount(samples, minlength=4)})
    df = pd.DataFrame(rows)
    df = df.set_index(['layer_i', 'pair_i', 'pair', 'cycle_depth'])
    return df

def _make_simple_2q_circuits(cycle_depths, gate=None):
    """Create simple 2-qubit circuits with a parameterized gate."""
    if gate is None:
        gate = cirq.PhasedFSimGate(theta=THETA_SYMBOL, zeta=ZETA_SYMBOL, chi=CHI_SYMBOL, gamma=GAMMA_SYMBOL, phi=PHI_SYMBOL)
    q0, q1 = (cirq.GridQubit(0, 0), cirq.GridQubit(0, 1))
    circuits = []
    for depth in cycle_depths:
        ops = []
        for _ in range(depth):
            ops.append(gate.on(q0, q1))
        circuits.append(cirq.Circuit(ops))
    return circuits

def test_qsc_r2_try_defaults_from_unitary_all_five_keys_s6_1():
    """Exercise all 5 keys returned by _try_defaults_from_unitary and verify exact semantics."""
    theta = 0.37
    zeta = 0.23
    chi = 0.11
    gamma = 0.19
    phi = 0.29
    gate = _make_phased_fsim_gate(theta, zeta, chi, gamma, phi)
    result = _try_defaults_from_unitary(gate)
    assert result is not None
    for key in ('theta_default', 'phi_default', 'gamma_default', 'zeta_default', 'chi_default'):
        assert key in result, f'Missing key {key}'
    np.testing.assert_allclose(result['zeta_default'], zeta, atol=1e-06)
    np.testing.assert_allclose(result['chi_default'], chi, atol=1e-06)
    np.testing.assert_allclose(result['gamma_default'], gamma, atol=1e-06)
    np.testing.assert_allclose(result['phi_default'], phi, atol=1e-06)
    recovered = _make_phased_fsim_gate(result['theta_default'], result['zeta_default'], result['chi_default'], result['gamma_default'], result['phi_default'])
    np.testing.assert_allclose(cirq.unitary(recovered), cirq.unitary(gate), atol=1e-06)

def test_qsc_r2_phased_fsim_angles_from_gate_phased_fsim_all_keys_s6_2():
    """Exercise all 5 keys of phased_fsim_angles_from_gate for a PhasedFSimGate."""
    theta, zeta, chi, gamma, phi = (0.37, 0.23, 0.11, 0.19, 0.29)
    gate = _make_phased_fsim_gate(theta, zeta, chi, gamma, phi)
    result = phased_fsim_angles_from_gate(gate)
    assert set(result.keys()) == {'theta_default', 'zeta_default', 'chi_default', 'gamma_default', 'phi_default'}
    np.testing.assert_allclose(result['theta_default'], theta, atol=1e-12)
    np.testing.assert_allclose(result['zeta_default'], zeta, atol=1e-12)
    np.testing.assert_allclose(result['chi_default'], chi, atol=1e-12)
    np.testing.assert_allclose(result['gamma_default'], gamma, atol=1e-12)
    np.testing.assert_allclose(result['phi_default'], phi, atol=1e-12)

def test_qsc_r2_phased_fsim_angles_from_gate_sqrt_iswap_s6_3():
    """SQRT_ISWAP should return theta_default = -pi/4 and all other defaults 0."""
    result = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP)
    assert set(result.keys()) == {'theta_default', 'zeta_default', 'chi_default', 'gamma_default', 'phi_default'}
    np.testing.assert_allclose(result['theta_default'], -np.pi / 4, atol=1e-12)
    for k in ('zeta_default', 'chi_default', 'gamma_default', 'phi_default'):
        np.testing.assert_allclose(result[k], 0.0, atol=1e-12)

def test_qsc_r2_phased_fsim_angles_from_gate_sqrt_iswap_inv_s6_4():
    """SQRT_ISWAP_INV should return theta_default = +pi/4 and all other defaults 0."""
    result = phased_fsim_angles_from_gate(cirq.SQRT_ISWAP_INV)
    np.testing.assert_allclose(result['theta_default'], np.pi / 4, atol=1e-12)
    for k in ('zeta_default', 'chi_default', 'gamma_default', 'phi_default'):
        np.testing.assert_allclose(result[k], 0.0, atol=1e-12)

def test_qsc_r2_phased_fsim_angles_from_gate_fsim_s6_5():
    """FSimGate should return theta_default and phi_default from the gate."""
    gate = cirq.FSimGate(theta=0.37, phi=0.73)
    result = phased_fsim_angles_from_gate(gate)
    np.testing.assert_allclose(result['theta_default'], 0.37, atol=1e-12)
    np.testing.assert_allclose(result['phi_default'], 0.73, atol=1e-12)
    for k in ('zeta_default', 'chi_default', 'gamma_default'):
        np.testing.assert_allclose(result[k], 0.0, atol=1e-12)

def test_qsc_r2_phased_fsim_angles_from_gate_unknown_raises_s6_6():
    """An unknown gate should raise ValueError."""
    with pytest.raises(ValueError, match='Unknown default angles'):
        phased_fsim_angles_from_gate(cirq.CNOT)

def test_qsc_r2_options_defaults_set_partial_raises_s6_7():
    """Setting only some defaults should raise ValueError from defaults_set."""
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1)
    with pytest.raises(ValueError, match='Some angles are set'):
        opts.defaults_set()

def test_qsc_r2_options_defaults_set_all_true_s6_8():
    """Setting all defaults should make defaults_set return True."""
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    assert opts.defaults_set() is True

def test_qsc_r2_options_defaults_set_none_false_s6_9():
    """No defaults set should return False."""
    opts = XEBPhasedFSimCharacterizationOptions()
    assert opts.defaults_set() is False

def test_qsc_r2_options_get_initial_simplex_and_names_s6_10():
    """Verify simplex shape, x0, and names for a subset of characterized angles."""
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=True, characterize_chi=False, characterize_gamma=True, characterize_phi=False, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    simplex, names = opts.get_initial_simplex_and_names(initial_simplex_step_size=0.1)
    assert names == ['theta', 'zeta', 'gamma']
    assert simplex.shape == (4, 3)
    np.testing.assert_allclose(simplex[0], [0.1, 0.2, 0.4], atol=1e-12)
    np.testing.assert_allclose(simplex[1], [0.2, 0.2, 0.4], atol=1e-12)
    np.testing.assert_allclose(simplex[2], [0.1, 0.3, 0.4], atol=1e-12)
    np.testing.assert_allclose(simplex[3], [0.1, 0.2, 0.5], atol=1e-12)

def test_qsc_r2_options_get_initial_simplex_missing_default_raises_s6_11():
    """Missing default for a characterized angle should raise ValueError."""
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, theta_default=None)
    with pytest.raises(ValueError, match='theta_default was not set'):
        opts.get_initial_simplex_and_names()

def test_qsc_r2_options_get_parameterized_gate_symbols_s6_12():
    """Verify get_parameterized_gate uses symbols for characterized angles and defaults otherwise."""
    opts = XEBPhasedFSimCharacterizationOptions(characterize_theta=True, characterize_zeta=False, characterize_chi=True, characterize_gamma=False, characterize_phi=True, theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    gate = opts.get_parameterized_gate()
    assert isinstance(gate, cirq.PhasedFSimGate)
    assert gate.theta == THETA_SYMBOL
    assert gate.zeta == 0.2
    assert gate.chi == CHI_SYMBOL
    assert gate.gamma == 0.4
    assert gate.phi == PHI_SYMBOL

def test_qsc_r2_options_with_defaults_from_gate_s6_13():
    """with_defaults_from_gate should populate all defaults from the gate."""
    opts = XEBPhasedFSimCharacterizationOptions()
    gate = _make_phased_fsim_gate(0.37, 0.23, 0.11, 0.19, 0.29)
    new_opts = opts.with_defaults_from_gate(gate)
    np.testing.assert_allclose(new_opts.theta_default, 0.37, atol=1e-06)
    np.testing.assert_allclose(new_opts.zeta_default, 0.23, atol=1e-06)
    np.testing.assert_allclose(new_opts.chi_default, 0.11, atol=1e-06)
    np.testing.assert_allclose(new_opts.gamma_default, 0.19, atol=1e-06)
    np.testing.assert_allclose(new_opts.phi_default, 0.29, atol=1e-06)
    assert new_opts.defaults_set() is True

def test_qsc_r2_sqrt_iswap_xeb_options_s6_14():
    """SqrtISwapXEBOptions should set theta_default = -pi/4 and others 0."""
    opts = SqrtISwapXEBOptions()
    np.testing.assert_allclose(opts.theta_default, -np.pi / 4, atol=1e-12)
    for attr in ('zeta_default', 'chi_default', 'gamma_default', 'phi_default'):
        np.testing.assert_allclose(getattr(opts, attr), 0.0, atol=1e-12)

def test_qsc_r2_options_should_parameterize_s6_15():
    """should_parameterize should accept PhasedFSimGate, ISwapPowGate, FSimGate."""
    assert XEBPhasedFSimCharacterizationOptions.should_parameterize(cirq.PhasedFSimGate(theta=0.1).on(cirq.LineQubit(0), cirq.LineQubit(1)))
    assert XEBPhasedFSimCharacterizationOptions.should_parameterize(cirq.ISWAP.on(cirq.LineQubit(0), cirq.LineQubit(1)))
    assert XEBPhasedFSimCharacterizationOptions.should_parameterize(cirq.FSimGate(theta=0.1, phi=0.2).on(cirq.LineQubit(0), cirq.LineQubit(1)))
    assert not XEBPhasedFSimCharacterizationOptions.should_parameterize(cirq.CNOT.on(cirq.LineQubit(0), cirq.LineQubit(1)))

def test_qsc_r2_parameterize_circuit_replaces_gates_s6_16():
    """parameterize_circuit should replace PhasedFSim-like gates with the parameterized gate."""
    q0, q1 = (cirq.LineQubit(0), cirq.LineQubit(1))
    circuit = cirq.Circuit([cirq.PhasedFSimGate(theta=0.1, zeta=0.2, chi=0.3, gamma=0.4, phi=0.5).on(q0, q1), cirq.X.on(q0)])
    opts = XEBPhasedFSimCharacterizationOptions(theta_default=0.1, zeta_default=0.2, chi_default=0.3, gamma_default=0.4, phi_default=0.5)
    param_circuit = parameterize_circuit(circuit, opts)
    x_ops = [op for op in param_circuit.all_operations() if op.gate == cirq.X]
    assert len(x_ops) == 1
    pfs_ops = [op for op in param_circuit.all_operations() if isinstance(op.gate, cirq.PhasedFSimGate)]
    assert len(pfs_ops) == 1
    assert pfs_ops[0].gate.theta == THETA_SYMBOL
    assert pfs_ops[0].gate.zeta == ZETA_SYMBOL
    assert pfs_ops[0].gate.chi == CHI_SYMBOL
    assert pfs_ops[0].gate.gamma == GAMMA_SYMBOL
    assert pfs_ops[0].gate.phi == PHI_SYMBOL

def test_qsc_r2_benchmark_2q_xeb_fidelities_empty_cycle_depths_raises_s6_17():
    """Empty cycle_depths should raise ValueError."""
    cycle_depths = [1, 2]
    circuits = _make_simple_2q_circuits(cycle_depths)
    sampled_df = _make_sampled_df_s6(circuits, cycle_depths)
    with pytest.raises(ValueError, match='non-empty'):
        benchmark_2q_xeb_fidelities(sampled_df, circuits, cycle_depths=[])

def test_qsc_r2_benchmark_2q_xeb_fidelities_missing_cycle_depths_raises_s6_18():
    """cycle_depths not in sampled_df should raise ValueError."""
    cycle_depths = [1, 2]
    circuits = _make_simple_2q_circuits(cycle_depths)
    sampled_df = _make_sampled_df_s6(circuits, cycle_depths)
    with pytest.raises(ValueError, match='not available'):
        benchmark_2q_xeb_fidelities(sampled_df, circuits, cycle_depths=[1, 2, 99])

def test_qsc_r2_fit_exponential_decays_without_variance_s6_19():
    """When fidelity_variance is absent, layer_fid_std should equal the fit std."""
    cycle_depths = np.array([1, 2, 3, 4, 5])
    fidelities = 0.95 * 0.9 ** cycle_depths
    df = pd.DataFrame({'pair': ['p0'] * len(cycle_depths), 'cycle_depth': cycle_depths, 'fidelity': fidelities})
    result = fit_exponential_decays(df)
    row = result.loc['p0']
    np.testing.assert_allclose(row['a'], 0.95, atol=0.001)
    np.testing.assert_allclose(row['layer_fid'], 0.9, atol=0.001)
    assert row['layer_fid_std'] >= 0

def test_qsc_r2_fit_exponential_decays_multiple_pairs_s6_20():
    """fit_exponential_decays should handle multiple pairs."""
    cycle_depths = np.array([1, 2, 3, 4])
    df = pd.DataFrame({'pair': ['p0'] * 4 + ['p1'] * 4, 'cycle_depth': np.tile(cycle_depths, 2), 'fidelity': np.concatenate([0.95 * 0.9 ** cycle_depths, 0.9 * 0.85 ** cycle_depths])})
    result = fit_exponential_decays(df)
    assert len(result) == 2
    np.testing.assert_allclose(result.loc['p0', 'layer_fid'], 0.9, atol=0.001)
    np.testing.assert_allclose(result.loc['p1', 'layer_fid'], 0.85, atol=0.001)

def test_qsc_r2_exponential_decay_exact_s6_21():
    """Verify exponential_decay computes a * layer_fid**cycle_depths exactly."""
    cycle_depths = np.array([0, 1, 2, 3])
    a = 0.95
    layer_fid = 0.9
    result = exponential_decay(cycle_depths, a, layer_fid)
    expected = a * layer_fid ** cycle_depths
    np.testing.assert_allclose(result, expected, atol=1e-12)

# === Segment 7 ===
import numpy as np
import pandas as pd
import pytest
import sympy
import cirq
from cirq.experiments.xeb_fitting import THETA_SYMBOL, ZETA_SYMBOL, CHI_SYMBOL, GAMMA_SYMBOL, PHI_SYMBOL, benchmark_2q_xeb_fidelities, XEBCharacterizationOptions, phased_fsim_angles_from_gate, XEBPhasedFSimCharacterizationOptions, SqrtISwapXEBOptions, parameterize_circuit, XEBCharacterizationResult, characterize_phased_fsim_parameters_with_xeb, characterize_phased_fsim_parameters_with_xeb_by_pair, exponential_decay, fit_exponential_decays, before_and_after_characterization
from cirq.experiments.xeb_fitting import _try_defaults_from_unitary

def _make_phased_fsim_gate_s7(theta, zeta, chi, gamma, phi):
    return cirq.PhasedFSimGate(theta=theta, zeta=zeta, chi=chi, gamma=gamma, phi=phi)

def _make_sampled_df_s7(circuits, cycle_depths, seed=42):
    """Build a sampled_df compatible with benchmark_2q_xeb_fidelities.

    The DataFrame is indexed by (layer_i, pair_i, pair, cycle_depth) and has
    one row per (circuit, cycle_depth) combination.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for i, circuit in enumerate(circuits):
        for depth in cycle_depths:
            probs = rng.random(4)
            probs = probs / probs.sum()
            samples = rng.choice(4, size=200, p=probs)
            rows.append({'layer_i': 0, 'pair_i': 0, 'pair': (cirq.GridQubit(0, 0), cirq.GridQubit(0, 1)), 'cycle_depth': depth, 'sampled_probs': probs, 'sampled_counts': np.bincount(samples, minlength=4)})
    df = pd.DataFrame(rows)
    df = df.set_index(['layer_i', 'pair_i', 'pair', 'cycle_depth'])
    return df

def _make_simple_2q_circuits_s7(cycle_depths, gate=None):
    """Create simple 2-qubit circuits with a parameterized gate.

    Each circuit has exactly `depth` layers of the parameterized gate, so the
    circuit is long enough for the corresponding cycle depth.
    """
    if gate is None:
        gate = cirq.PhasedFSimGate(theta=THETA_SYMBOL, zeta=ZETA_SYMBOL, chi=CHI_SYMBOL, gamma=GAMMA_SYMBOL, phi=PHI_SYMBOL)
    q0, q1 = (cirq.GridQubit(0, 0), cirq.GridQubit(0, 1))
    circuits = []
    for depth in cycle_depths:
        ops = []
        for _ in range(depth):
            ops.append(gate.on(q0, q1))
        circuits.append(cirq.Circuit(ops))
    return circuits

def _make_sampled_df_for_circuits(circuits, cycle_depths, pairs=None, seed=42):
    """Build a sampled_df with one row per (circuit, pair, cycle_depth)."""
    rng = np.random.default_rng(seed)
    if pairs is None:
        pairs = [(cirq.GridQubit(0, 0), cirq.GridQubit(0, 1))]
    rows = []
    for pair_i, pair in enumerate(pairs):
        for circuit_i, circuit in enumerate(circuits):
            for depth in cycle_depths:
                probs = rng.random(4)
                probs = probs / probs.sum()
                samples = rng.choice(4, size=200, p=probs)
                rows.append({'layer_i': 0, 'pair_i': pair_i, 'pair': pair, 'cycle_depth': depth, 'sampled_probs': probs, 'sampled_counts': np.bincount(samples, minlength=4)})
    df = pd.DataFrame(rows)
    df = df.set_index(['layer_i', 'pair_i', 'pair', 'cycle_depth'])
    return df

def test_qsc_r2_try_defaults_from_unitary_exercises_all_keys_s7_1():
    """Exercise every key returned by _try_defaults_from_unitary and check semantics."""
    gate = cirq.PhasedFSimGate(theta=0.1, zeta=0.2, chi=0.3, gamma=0.4, phi=0.5)
    defaults = _try_defaults_from_unitary(gate)
    assert defaults is not None
    for key in ('theta_default', 'phi_default', 'gamma_default', 'zeta_default', 'chi_default'):
        assert key in defaults
        assert isinstance(defaults[key], float)
    recovered = cirq.PhasedFSimGate(theta=defaults['theta_default'], zeta=defaults['zeta_default'], chi=defaults['chi_default'], gamma=defaults['gamma_default'], phi=defaults['phi_default'])
    u_ref = cirq.unitary(gate)
    u_rec = cirq.unitary(recovered)
    overlap = abs(np.trace(u_ref.conj().T @ u_rec)) / u_ref.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)

def test_qsc_r2_phased_fsim_angles_from_gate_exercises_all_keys_s7_2():
    """Exercise every key returned by phased_fsim_angles_from_gate and check semantics."""
    gate = cirq.PhasedFSimGate(theta=0.1, zeta=0.2, chi=0.3, gamma=0.4, phi=0.5)
    angles = phased_fsim_angles_from_gate(gate)
    for key in ('theta_default', 'zeta_default', 'chi_default', 'gamma_default', 'phi_default'):
        assert key in angles
        assert isinstance(angles[key], float)
    recovered = cirq.PhasedFSimGate(theta=angles['theta_default'], zeta=angles['zeta_default'], chi=angles['chi_default'], gamma=angles['gamma_default'], phi=angles['phi_default'])
    u_ref = cirq.unitary(gate)
    u_rec = cirq.unitary(recovered)
    overlap = abs(np.trace(u_ref.conj().T @ u_rec)) / u_ref.shape[0]
    np.testing.assert_allclose(overlap, 1.0, rtol=1e-06, atol=1e-07)
